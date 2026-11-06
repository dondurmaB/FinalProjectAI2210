"""Shared PyTorch training loop for the sequence models (GRU, Transformer).

    python -m src.train_seq --config configs/gru.yaml --run E058 --run E059   # runs from the config, in order
    python -m src.train_seq --config configs/gru.yaml --trial 3               # one random-search trial (fold 0)
    python -m src.train_seq --config configs/gru.yaml --smoke                 # pipeline + determinism check, no logging

Protocol (DECISIONS.md #24-#27):
* Training is causal next-event prediction at every position: one forward pass per sequence (or per
  history window) gives a prediction at every step, and the loss averages over all of them.
* Per fold, the training systems are split into inner-train and inner-validation with the same
  grouped split as LightGBM. Normalisation is fitted on inner-train, early stopping and the
  temperature on inner-validation (positions with prefix 90-220). Fold k's validation systems are
  only scored, at the frozen cutoffs, through src.evaluation.score_cutoff_predictions.
* Every run saves its predictions under results/predictions: <id>.parquet at the frozen cutoffs and
  <id>_inner.parquet at the inner-validation positions (the rows LightGBM's inner split predicts too).
* With --save-models (the final runs; generators always), every fold and seed model is saved under
  models/ with its normaliser statistics and temperature, for the test predictions (src/predict_test.py).
* Fixed seeds and deterministic kernels, so a run can be repeated exactly on the same hardware.
* A run that hits a CUDA out-of-memory error (the cluster's GPUs can be shared with other users' jobs)
  is restarted from scratch after 5 minutes, at most twice; the retries are recorded in its run JSON.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS; must be set before CUDA starts
# The cluster's GPUs can be shared with other processes, so allocate memory in growable segments.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import copy
import gc
import random
import time

import numpy as np
import pandas as pd
import torch
import yaml
from torch.nn import functional as F

from src.calibration import apply_temperature, fit_temperature, reliability_table
from src.data import OUTPUT_ROOT, add_next_event_target, load_train
from src.evaluation import paired_delta, score_cutoff_predictions
from src.experiment_log import load_run, log_experiment, run_json_path
from src.features import EVENTS
from src.models.generator import GeneratorGRU
from src.models.gru import GRUModel
from src.models.transformer import TransformerModel
from src.models.lgbm import inner_split
from src.seq_data import StepNormaliser, build_sequence_data
from src.validation import MAX_PREFIX, MIN_PREFIX, N_CUTOFFS, SEED, cutoff_examples, fold_of, load_splits

MODELS = {"gru": GRUModel, "transformer": TransformerModel, "generator": GeneratorGRU}
PRED_DIR = OUTPUT_ROOT / "results" / "predictions"
MODEL_DIR = OUTPUT_ROOT / "models"  # fold models (+ normaliser, temperature) for sampling and test predictions; git-ignored
INNER_FRAC = 0.1
STEPS_PER_CHUNK = 2 ** 18  # inference batch size, in steps (sequences x time); small, as the GPU may be shared
OOM_RETRIES, OOM_WAIT = 2, 300  # restarts after a CUDA out-of-memory error, and seconds to wait before each


# --- configuration -----------------------------------------------------------------------------

def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_spec(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_config(spec: dict, run_id: str) -> dict:
    """Config of a run: `base`, then the run it `extends` (recursively), then its own overrides."""
    run = spec["runs"][run_id]
    parent = run_config(spec, run["extends"]) if "extends" in run else spec["base"]
    return _merge(parent, {k: v for k, v in run.items() if k != "extends"})


def search_configs(spec: dict) -> list:
    """Random-search trials: trial 0 = base (unless include_base: false); then distinct seeded draws from
    spec['search']['space'].

    Space entries are lists (pick one) or {log_uniform: [lo, hi]}; keys are 'section.param', or a
    top-level key such as 'window'.
    """
    search = spec["search"]
    rng = np.random.default_rng(SEED)
    trials = [{}] if search.get("include_base", True) else []
    while len(trials) < search["n_trials"]:
        draw = {}
        for key, values in search["space"].items():
            if isinstance(values, dict):
                lo, hi = np.log10(values["log_uniform"])
                draw[key] = float(f"{10 ** rng.uniform(lo, hi):.2g}")
            else:
                draw[key] = values[int(rng.integers(len(values)))]
        if draw not in trials:
            trials.append(draw)
    configs = []
    for draw in trials:
        over = {}
        for key, v in draw.items():
            if "." in key:
                section, param = key.split(".")
                over.setdefault(section, {})[param] = v
            else:
                over[key] = v
        configs.append({"overrides": draw, "config": _merge(_merge(spec["base"], over), search.get("fixed", {}))})
    return configs


def trial_id(spec: dict, i: int) -> str:
    return f"E{spec['search']['first_id'] + i:03d}"


# --- determinism and devices --------------------------------------------------------------------

def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seeds everything; deterministic=False (smoke test only) measures what the deterministic kernels cost."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(deterministic)


def device_info(device: torch.device) -> dict:
    info = {"device": str(device), "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
            "cpu_threads": torch.get_num_threads()}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        info.update(gpu=torch.cuda.get_device_name(device), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                    gpu_memory_free_gb=round(free / 2 ** 30, 1), gpu_memory_total_gb=round(total / 2 ** 30, 1))
    return info


# --- windows and prediction ---------------------------------------------------------------------

def training_windows(lengths: np.ndarray, seq_idx: np.ndarray, window: int):
    """Overlapping windows (stride window // 2) that give every position of a sequence exactly one
    loss term, with at least window - stride earlier steps of context (fewer at the start).

    Returns arrays (seq, start, loss_from): the loss of a window counts positions >= loss_from.
    """
    stride = max(1, window // 2)
    seqs, starts, loss_from = [], [], []
    for i in seq_idx:
        last_target = lengths[i] - 2  # the last event has no next event
        start = 0
        while True:
            first = 0 if start == 0 else start + window - stride
            if first > last_target:
                break
            seqs.append(i), starts.append(start), loss_from.append(first)
            start += stride
    return np.array(seqs), np.array(starts), np.array(loss_from)


def _in_chunks(n: int, per_batch: int, run) -> None:
    """run(lo, hi) over [0, n) in chunks; after a CUDA out-of-memory error the chunk is halved and retried
    (the cluster's GPUs can be shared with other processes, so free memory varies)."""
    lo = 0
    while lo < n:
        hi = min(n, lo + per_batch)
        try:
            run(lo, hi)
        except torch.OutOfMemoryError:
            if per_batch == 1:
                raise
            per_batch = max(1, per_batch // 2)
            torch.cuda.empty_cache()
            continue
        lo = hi


@torch.no_grad()
def predict_log_proba(model, cat, num, seq_idx, pos, window: int, max_len: int) -> np.ndarray:
    """log p(next event) after step pos[i] of sequence seq_idx[i], using at most `window` steps of history
    (steps pos - window + 1 .. pos). With window >= max_len, one pass per sequence covers all its positions.
    cat and num stay in CPU memory; each chunk is moved to the model's device."""
    model.eval()
    device = next(model.parameters()).device
    out = np.empty((len(seq_idx), len(EVENTS)), dtype=np.float64)
    if window >= max_len:
        uniq = np.unique(seq_idx)

        def run(lo, hi):
            seqs = uniq[lo:hi]
            sel = np.nonzero(np.isin(seq_idx, seqs))[0]
            s = torch.as_tensor(seqs)
            logits = model.event_logits(model(cat[s].to(device), num[s].to(device)))
            local = torch.as_tensor(np.searchsorted(seqs, seq_idx[sel]), device=device)
            lp = F.log_softmax(logits[local, torch.as_tensor(pos[sel], device=device)].double(), dim=-1)
            out[sel] = lp.cpu().numpy()
        _in_chunks(len(uniq), max(1, STEPS_PER_CHUNK // max_len), run)
    else:
        start = np.maximum(pos - window + 1, 0)

        def run(lo, hi):
            s, st = torch.as_tensor(seq_idx[lo:hi]), torch.as_tensor(start[lo:hi])
            t = torch.clamp(st[:, None] + torch.arange(window), max=max_len - 1)
            logits = model.event_logits(model(cat[s[:, None], t].to(device), num[s[:, None], t].to(device)))
            last = torch.as_tensor(pos[lo:hi] - start[lo:hi], device=device)
            lp = F.log_softmax(logits[torch.arange(hi - lo, device=device), last].double(), dim=-1)
            out[lo:hi] = lp.cpu().numpy()
        _in_chunks(len(seq_idx), max(1, STEPS_PER_CHUNK // window), run)
    return out


@torch.no_grad()
def predict_gap_log_prob(model, cat, num, next_event, next_gap, seq_idx, pos, max_len: int) -> np.ndarray:
    """log p(gap before the true next event | history, that event) after step pos[i] of sequence seq_idx[i],
    for models with a gap head (the generator; full history only)."""
    model.eval()
    device = next(model.parameters()).device
    out = np.empty(len(seq_idx), dtype=np.float64)
    uniq = np.unique(seq_idx)

    def run(lo, hi):
        seqs = uniq[lo:hi]
        sel = np.nonzero(np.isin(seq_idx, seqs))[0]
        s = torch.as_tensor(seqs)
        lp = model.gap_log_prob(model(cat[s].to(device), num[s].to(device)), next_event[s].to(device), next_gap[s].to(device))
        local = torch.as_tensor(np.searchsorted(seqs, seq_idx[sel]), device=device)
        out[sel] = lp[local, torch.as_tensor(pos[sel], device=device)].double().cpu().numpy()
    _in_chunks(len(uniq), max(1, STEPS_PER_CHUNK // max_len), run)
    return out


def positions(lengths, seq_idx, lo_prefix=1, hi_prefix=None):
    """All (sequence, step) pairs with a next event and prefix length (step + 1) in [lo_prefix, hi_prefix]."""
    seqs, pos = [], []
    for i in seq_idx:
        top = lengths[i] - 2 if hi_prefix is None else min(lengths[i] - 2, hi_prefix - 1)
        p = np.arange(lo_prefix - 1, top + 1)
        seqs.append(np.full(len(p), i)), pos.append(p)
    return np.concatenate(seqs), np.concatenate(pos)


def mean_nll(log_proba, y) -> float:
    return float(-log_proba[np.arange(len(y)), y].mean())


# --- one fold -----------------------------------------------------------------------------------

def train_fold(cfg, data, fold, seed, train_idx, val_idx, device, log=print, max_epochs=None) -> dict:
    """Train on the training systems of one fold; return predictions for its validation systems."""
    start_time = time.time()
    rows = pd.DataFrame({"sequence_id": data.ids[train_idx]})
    is_tr, is_va = inner_split(rows, INNER_FRAC, SEED + 1000 * (fold + 1))  # the LightGBM inner split
    inner_tr, inner_va = train_idx[is_tr], train_idx[is_va]
    inputs, tr, mp = cfg["inputs"], cfg["train"], cfg["model_params"]
    window, T = int(cfg["window"]), data.max_len

    norm = StepNormaliser(sensors=inputs["sensors"], time=inputs["time"], lgbm_features=inputs["lgbm_features"])
    norm.fit(data, inner_tr)
    # The inputs stay in CPU memory and only batches go to the GPU, which may be shared with other processes.
    num = torch.as_tensor(norm.transform(data))
    cat = torch.as_tensor(data.cat)
    target = torch.as_tensor(data.target)
    next_gap = np.full_like(data.log_gap, np.nan)
    next_gap[:, :-1] = data.log_gap[:, 1:]  # the gap before the next event: a target, never an input
    next_gap = torch.as_tensor(next_gap)

    set_seed(SEED + 1000 * (fold + 1) + 100 * (seed + 1), deterministic=tr.get("deterministic", True))
    model = MODELS[cfg["model"]](n_num=num.shape[2], use_categoricals=inputs["categoricals"], **mp).to(device)
    has_gap = hasattr(model, "gap_nll")  # the generator: early stopping on event NLL + gap NLL
    if has_gap and window < T:
        raise ValueError("the generator is trained on the full history only")
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=tr["lr_patience"])
    gen = torch.Generator().manual_seed(SEED + seed)

    if window >= T:
        units, batch = inner_tr, tr["batch_size"]
    else:
        win_seq, win_start, win_from = training_windows(data.lengths, inner_tr, window)
        units, batch = np.arange(len(win_seq)), tr["batch_size"] * max(1, round(T / window))  # same steps per batch
        win_seq, win_start, win_from = (torch.as_tensor(a) for a in (win_seq, win_start, win_from))
    va_seq, va_pos = positions(data.lengths, inner_va, MIN_PREFIX, MAX_PREFIX)
    va_y = data.target[va_seq, va_pos]

    best = {"loss": np.inf, "epoch": 0, "state": None}
    history, step, warmup = [], 0, int(tr.get("warmup_steps", 0))
    for epoch in range(1, (max_epochs or tr["max_epochs"]) + 1):
        model.train()
        t0, total, count = time.time(), 0.0, 0
        order = units[torch.randperm(len(units), generator=gen).numpy()]
        for b in range(0, len(order), batch):
            if window >= T:
                s = torch.as_tensor(order[b:b + batch])
                c, x, y, g = cat[s], num[s], target[s], next_gap[s]
            else:
                u = torch.as_tensor(order[b:b + batch])
                s, t = win_seq[u][:, None], win_start[u][:, None] + torch.arange(window)
                tc = torch.clamp(t, max=T - 1)  # clamped steps are padding or the last row: target -1
                c, x, y, g = cat[s, tc], num[s, tc], target[s, tc], next_gap[s, tc]
                y = torch.where(t >= win_from[u][:, None], y, torch.full_like(y, -1))
            y = y.to(device)
            if step < warmup:  # linear warmup of the learning rate over the first `warmup` batches
                for group in opt.param_groups:
                    group["lr"] = tr["lr"] * (step + 1) / warmup
            step += 1
            loss = model.loss(model(c.to(device), x.to(device)), {"event": y, "log_gap": g.to(device)})
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
            opt.step()
            n = int((y >= 0).sum())
            total, count = total + loss.item() * n, count + n
        event_loss = mean_nll(predict_log_proba(model, cat, num, va_seq, va_pos, window, T), va_y)
        gap_loss = (-predict_gap_log_prob(model, cat, num, target, next_gap, va_seq, va_pos, T).mean()) if has_gap else 0.0
        val_loss = event_loss + gap_loss
        sched.step(val_loss)
        history.append({"epoch": epoch, "train_loss": total / count, "inner_val_loss": val_loss,
                        "lr": opt.param_groups[0]["lr"], "seconds": round(time.time() - t0, 1)}
                       | ({"inner_val_event_nll": event_loss, "inner_val_gap_nll": gap_loss} if has_gap else {}))
        log(f"  fold {fold} seed {seed} epoch {epoch:3d}  train {total / count:.4f}  inner-val {val_loss:.4f}  "
            + (f"(event {event_loss:.4f}, gap {gap_loss:.4f})  " if has_gap else "")
            + f"lr {opt.param_groups[0]['lr']:.1e}  {time.time() - t0:.0f}s")
        if val_loss < best["loss"]:
            best = {"loss": val_loss, "event": event_loss, "gap": gap_loss, "epoch": epoch,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        elif epoch - best["epoch"] >= tr["patience"]:
            break
    model.load_state_dict(best["state"])

    inner_lp = predict_log_proba(model, cat, num, va_seq, va_pos, window, T)
    temperature = fit_temperature(np.exp(inner_lp), va_y)
    inner_pred = proba_frame(data.ids[va_seq], va_pos + 1, inner_lp)
    all_seq, all_pos = positions(data.lengths, val_idx)
    all_lp = predict_log_proba(model, cat, num, all_seq, all_pos, window, T)
    return {"model": model, "cat": cat, "num": num, "best_epoch": best["epoch"], "epochs": len(history),
            "inner_val_logloss": best["event"], "temperature": temperature, "history": history, "inner_pred": inner_pred,
            "norm": norm, **({"inner_val_gap_nll": best["gap"]} if has_gap else {}),
            "all_positions_logloss": mean_nll(all_lp, data.target[all_seq, all_pos]),
            "n_inner_train": len(inner_tr), "n_inner_val": len(inner_va), "n_num_inputs": int(num.shape[2]),
            "n_params": sum(p.numel() for p in model.parameters()), "seconds": round(time.time() - start_time, 1)}


def proba_frame(sequence_id, prefix_len, log_proba) -> pd.DataFrame:
    """One row per prediction: sequence_id, prefix_len and one (renormalised) probability per event."""
    proba = np.exp(log_proba)
    proba /= proba.sum(axis=1, keepdims=True)
    return pd.concat([pd.DataFrame({"sequence_id": sequence_id, "prefix_len": prefix_len}),
                      pd.DataFrame(proba, columns=EVENTS)], axis=1)


def predict_cutoffs(fold_result, data, examples_k, window) -> pd.DataFrame:
    """Probabilities at the fold's frozen cutoffs (the model sees events 0..prefix_len-1)."""
    seq_idx = data.index_of(examples_k["sequence_id"].to_numpy())
    pos = examples_k["prefix_len"].to_numpy() - 1
    expected = examples_k["target"].map({e: i for i, e in enumerate(EVENTS)}).to_numpy()
    assert (data.target[seq_idx, pos] == expected).all(), "sequence arrays and cutoff examples disagree"
    lp = predict_log_proba(fold_result["model"], fold_result["cat"], fold_result["num"], seq_idx, pos, window, data.max_len)
    return proba_frame(examples_k["sequence_id"].to_numpy(), examples_k["prefix_len"].to_numpy(), lp)


# --- one experiment -----------------------------------------------------------------------------

def describe_inputs(cfg) -> str:
    i = cfg["inputs"]
    parts = ["event embedding"] + (["other categorical embeddings"] if i["categoricals"] else []) + \
            (["16 sensors + missing masks"] if i["sensors"] else []) + (["log gap"] if i["time"] else []) + \
            (["LightGBM history features"] if i["lgbm_features"] else [])
    return " + ".join(parts) + f"; history window {cfg['window']}"


def validation_text(folds) -> str:
    which = "fold 0 only (development)" if list(folds) == [0] else f"folds {list(folds)}"
    return (f"5-fold GroupKFold (seed {SEED}), {which}; {N_CUTOFFS} frozen cutoffs/system, prefix {MIN_PREFIX}-{MAX_PREFIX} "
            f"(data/splits/folds_cutoffs.csv); early stopping and temperature on the LightGBM inner 10% of "
            f"training-fold systems at prefix {MIN_PREFIX}-{MAX_PREFIX}; train on all positions")


def run_experiment(exp_id, cfg, data, splits, examples, device, notes="", log=print, verify=False, save_models=False,
                   oom_retries=()) -> dict:
    """Train and score one configuration on its folds and seeds; save its predictions and log it. With
    verify=True the run is a rerun of a logged experiment: instead of logging, its per-seed, per-fold
    scores must equal the logged ones exactly. With save_models=True (always for the generator) every
    fold and seed model is saved, see save_model. oom_retries: earlier attempts that ran out of GPU
    memory (run_with_oom_retry), recorded in the run JSON."""
    folds, seeds = list(cfg.get("folds", [0])), list(cfg.get("seeds", [0]))
    seq_fold = fold_of(splits).reindex(data.ids).to_numpy()
    window = int(cfg["window"])
    per_seed, fold_records, preds, inner_preds = {}, [], [], []
    start = time.time()
    for seed in seeds:
        raw, scaled = [], []
        for k in folds:
            log(f"{exp_id}: fold {k}, seed {seed}")
            res = train_fold(cfg, data, k, seed, np.nonzero(seq_fold != k)[0], np.nonzero(seq_fold == k)[0], device, log)
            pred = predict_cutoffs(res, data, examples[examples["fold"] == k], window)
            cal = pred.copy()
            cal[EVENTS] = apply_temperature(pred[EVENTS].to_numpy(), res["temperature"])
            raw.append(pred), scaled.append(cal)
            preds.append(pred.assign(fold=k, seed=seed, temperature=res["temperature"]))
            inner_preds.append(res["inner_pred"].assign(fold=k, seed=seed, temperature=res["temperature"]))
            fold_records.append({"seed": seed, "fold": k, **{key: v for key, v in res.items()
                                                             if key not in ("model", "cat", "num", "norm", "inner_pred")}})
            if save_models or cfg["model"] == "generator":
                save_model(exp_id, k, seed, res, cfg)
            del res
            if device.type == "cuda":
                torch.cuda.empty_cache()
        ex = examples[examples["fold"].isin(folds)]
        r = score_cutoff_predictions(pd.concat(raw, ignore_index=True), ex, EVENTS)
        c = score_cutoff_predictions(pd.concat(scaled, ignore_index=True), ex, EVENTS)
        per_seed[seed] = {"cutoff_per_fold": r["per_fold"], "calibrated_per_fold": c["per_fold"]}

    # Headline: per fold, the mean over seeds; the seed spread is the std of the seeds' fold-averaged scores.
    per_fold = {k: float(np.mean([per_seed[s]["cutoff_per_fold"][k] for s in seeds])) for k in folds}
    cal_fold = {k: float(np.mean([per_seed[s]["calibrated_per_fold"][k] for s in seeds])) for k in folds}
    seed_means = {s: float(np.mean(list(per_seed[s]["cutoff_per_fold"].values()))) for s in seeds}
    all_pos = {k: float(np.mean([r["all_positions_logloss"] for r in fold_records if r["fold"] == k])) for k in folds}
    pooled = pd.concat(preds, ignore_index=True)
    y = pooled[["sequence_id", "prefix_len"]].merge(examples, how="left")["target"]
    y = y.map({e: i for i, e in enumerate(EVENTS)}).to_numpy()
    proba, proba_cal = pooled[EVENTS].to_numpy(), pooled[EVENTS].to_numpy().copy()
    for idx in pooled.groupby(["seed", "fold"]).indices.values():
        proba_cal[idx] = apply_temperature(proba[idx], pooled["temperature"].iloc[idx[0]])
    _, ece_raw = reliability_table(proba, y)
    _, ece_cal = reliability_table(proba_cal, y)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    pooled.to_parquet(PRED_DIR / f"{exp_id}.parquet", index=False)
    # inner-validation predictions (uncalibrated, with each fold's temperature), e.g. for ensemble weights
    inner = pd.concat(inner_preds, ignore_index=True)
    inner.astype({e: np.float32 for e in EVENTS}).to_parquet(PRED_DIR / f"{exp_id}_inner.parquet", index=False)

    if verify:
        return verify_rerun(exp_id, per_seed, log)

    mean = float(np.mean(list(per_fold.values())))
    std = float(np.std(list(per_fold.values()), ddof=1)) if len(folds) > 1 else ""
    calib = paired_delta(per_fold, cal_fold) if len(folds) > 1 else {"delta": cal_fold[folds[0]] - per_fold[folds[0]]}
    seed_note = f"; seed spread {np.std(list(seed_means.values()), ddof=1):.4f} over {len(seeds)} seeds" if len(seeds) > 1 else ""
    log_experiment({
        "exp_id": exp_id, "model": cfg["model"], "features": describe_inputs(cfg), "validation": validation_text(folds),
        "hyperparameters": {k: cfg[k] for k in ("model_params", "inputs", "window", "train")},
        "val_logloss": float(np.mean(list(all_pos.values()))), "val_logloss_testlike": mean, "val_testlike_std": std,
        "test_logloss": "",
        "notes": f"{notes}{seed_note}; temperature scaling Δ {calib['delta']:+.4f}, ECE {ece_raw:.4f} -> {ece_cal:.4f}".lstrip("; "),
    }, details={
        "cutoff_per_fold": per_fold, "calibrated_per_fold": cal_fold, "all_positions_per_fold": all_pos,
        "per_seed": per_seed, "seed_means": seed_means, "folds": folds, "seeds": seeds,
        "ece_uncalibrated": ece_raw, "ece_temperature": ece_cal, "temperature_delta": calib,
        "fold_records": fold_records, "config": cfg, **device_info(device), "seconds": round(time.time() - start, 1),
        "oom_retries": list(oom_retries),
    })
    log(f"{exp_id}: cutoffs {mean:.4f} (folds {folds}, seeds {seeds}) | temperature Δ {calib['delta']:+.4f} | "
        f"ECE {ece_raw:.4f} -> {ece_cal:.4f} | {(time.time() - start) / 60:.1f} min")
    return {"per_fold": per_fold, "mean": mean}


def run_with_oom_retry(exp_id, cfg, data, splits, examples, device, notes="", log=print, retries=OOM_RETRIES, wait=OOM_WAIT,
                       **kwargs) -> dict:
    """run_experiment, restarted from scratch (same config, seeds and data) after a CUDA out-of-memory
    error, waiting `wait` seconds before each of at most `retries` restarts; then the error is raised."""
    failed = []
    while True:
        try:
            return run_experiment(exp_id, cfg, data, splits, examples, device, notes, log, oom_retries=failed, **kwargs)
        except torch.OutOfMemoryError as e:
            if len(failed) >= retries:
                raise
            failed.append({"attempt": len(failed) + 1, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                           "error": str(e).splitlines()[0][:500]})
        # outside the except block, so the failed attempt's tensors are no longer referenced by the traceback
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        log(f"{exp_id}: CUDA out of memory (attempt {len(failed)}); restarting from scratch in {wait} s")
        time.sleep(wait)


def model_path(exp_id: str, fold: int, seed: int):
    return MODEL_DIR / f"{exp_id}_fold{fold}_seed{seed}.pt"


def save_model(exp_id, fold, seed, res, cfg) -> None:
    """Weights, normaliser statistics, config and temperature of one fold-and-seed model."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": res["model"].state_dict(), "norm_stats": res["norm"].stats, "config": cfg,
                "temperature": res["temperature"]}, model_path(exp_id, fold, seed))


def load_model(exp_id: str, fold: int, seed: int, data, device="cpu"):
    """A model saved by save_model, and its inputs for `data`: (model, cat, num, checkpoint)."""
    ckpt = torch.load(model_path(exp_id, fold, seed), map_location=device, weights_only=False)
    cfg, inputs = ckpt["config"], ckpt["config"]["inputs"]
    norm = StepNormaliser(sensors=inputs["sensors"], time=inputs["time"], lgbm_features=inputs["lgbm_features"])
    norm.stats = ckpt["norm_stats"]
    num = torch.as_tensor(norm.transform(data))
    model = MODELS[cfg["model"]](n_num=num.shape[2], use_categoricals=inputs["categoricals"], **cfg["model_params"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), torch.as_tensor(data.cat), num, ckpt


def verify_rerun(exp_id, per_seed, log=print) -> dict:
    """Compare a rerun's per-seed, per-fold cutoff scores (raw and temperature-scaled) with the logged run."""
    logged = load_run(exp_id)["details"]["per_seed"]
    rows = [{"seed": s, "fold": k, "score": key, "logged": logged[str(s)][key][str(k)], "rerun": v}
            for s, d in per_seed.items() for key in ("cutoff_per_fold", "calibrated_per_fold") for k, v in d[key].items()]
    check = pd.DataFrame(rows).assign(difference=lambda t: t["rerun"] - t["logged"])
    log(check.to_string(float_format="{:.10f}".format))
    identical = bool((check["difference"] == 0).all())
    log(f"{exp_id} rerun: {'identical to' if identical else 'DIFFERENT from'} the logged scores "
        f"(max |difference| {check['difference'].abs().max():.2e}); predictions saved, nothing logged")
    if not identical:
        raise SystemExit(f"{exp_id}: the rerun does not reproduce the logged scores")
    return {"identical": identical}


# --- smoke test ---------------------------------------------------------------------------------

def smoke(cfg, data, splits, examples, device, epochs=2):
    """`epochs` epochs on fold 0, twice with deterministic kernels and once without: checks the pipeline end
    to end, that the deterministic run is bitwise repeatable, and what determinism costs. Nothing is logged."""
    seq_fold = fold_of(splits).reindex(data.ids).to_numpy()
    tr, va = np.nonzero(seq_fold != 0)[0], np.nonzero(seq_fold == 0)[0]
    preds, epoch_seconds = [], {}
    for attempt, deterministic in [(1, True), (2, True), (3, False)]:
        c = _merge(cfg, {"train": {"deterministic": deterministic}})
        res = train_fold(c, data, 0, 0, tr, va, device, max_epochs=epochs)
        preds.append(predict_cutoffs(res, data, examples[examples["fold"] == 0], int(cfg["window"])))
        secs = [h["seconds"] for h in res["history"]]
        epoch_seconds.setdefault(deterministic, []).extend(secs)
        print(f"attempt {attempt} (deterministic={deterministic}): fold total {res['seconds']:.0f}s, epochs {secs}s, "
              f"inner-val {res['inner_val_logloss']:.4f}, {res['n_params']:,} parameters, {res['n_num_inputs']} numeric inputs")
    s = score_cutoff_predictions(preds[0], examples[examples["fold"] == 0], EVENTS)
    same = np.array_equal(preds[0][EVENTS].to_numpy(), preds[1][EVENTS].to_numpy())
    det, fast = np.median(epoch_seconds[True]), np.median(epoch_seconds[False])
    print(f"fold-0 cutoff log loss after {epochs} epochs: {s['mean']:.4f} | deterministic repeats identical: {same}")
    print(f"median epoch: deterministic {det:.1f}s vs non-deterministic {fast:.1f}s ({det / fast:.2f}x)")
    print(device_info(device))
    if not same:
        raise SystemExit("not deterministic")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", action="append", default=[], help="run id from the config's `runs` (repeatable)")
    ap.add_argument("--trial", type=int, action="append", default=[], help="random-search trial number (repeatable)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-done", action="store_true", help="skip runs that already have a run JSON (e.g. after a timeout)")
    ap.add_argument("--save-models", action="store_true", help="save every fold and seed model (the final runs)")
    ap.add_argument("--verify", action="store_true",
                    help="rerun logged runs: save their predictions and require the logged scores, without logging")
    args = ap.parse_args()

    spec = load_spec(args.config)
    jobs = [(r, run_config(spec, r), spec["runs"][r].get("notes", "")) for r in args.run]
    for i in args.trial:
        t = search_configs(spec)[i]
        jobs.append((trial_id(spec, i), t["config"], f"random-search trial {i}: {t['overrides'] or 'base config'}"))
    configs = [c for _, c, _ in jobs] or [spec["base"]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device_info(device), flush=True)

    t0 = time.time()
    train = load_train()
    data = build_sequence_data(train, lgbm_features=any(c["inputs"]["lgbm_features"] for c in configs))
    splits = load_splits()
    examples = cutoff_examples(add_next_event_target(train), splits)
    del train
    print(f"data ready in {time.time() - t0:.0f}s: {len(data.ids)} sequences, max length {data.max_len}", flush=True)

    if args.smoke:
        smoke(spec["base"], data, splits, examples, device)
    for exp_id, cfg, notes in jobs:
        if args.skip_done and run_json_path(exp_id).exists():
            print(f"{exp_id}: already done, skipping")
            continue
        run_with_oom_retry(exp_id, cfg, data, splits, examples, device, notes, verify=args.verify, save_models=args.save_models)


if __name__ == "__main__":
    main()
