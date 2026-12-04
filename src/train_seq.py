"""Shared PyTorch training loop for the sequence models (GRU, Transformer, generator).

    python -m src.train_seq --config configs/gru.yaml --run E058 --run E059   # runs from the config, in order
    python -m src.train_seq --config configs/gru.yaml --trial 3               # one random-search trial (fold 0)
    python -m src.train_seq --config configs/gru.yaml --smoke                 # pipeline + determinism check, no logging

How one model is trained on one fold (train_fold):

1. The fold's training systems are split again into inner-train (90%) and inner-validation (10%),
   with the same grouped split as LightGBM.
2. The numeric inputs are standardised with statistics from inner-train only.
3. For up to max_epochs epochs:
   * shuffle the inner-train sequences (or history windows) and go through them in batches; for each
     batch: forward pass, loss, backward pass, gradient clipping, optimizer step;
   * compute the log loss on inner-validation, at test-like positions (prefix 90-220);
   * keep the weights of the best epoch so far, and stop when it has not improved for `patience` epochs.
4. A temperature is fitted on inner-validation, and the fold's validation systems are predicted.

Training is next-event prediction at every position: because the models are causal, one forward pass
over a sequence gives a prediction at every step, and the loss averages over all of them.
Fold k's validation systems are only scored, at the frozen cutoffs, through
src.evaluation.score_cutoff_predictions (DECISIONS.md #24-#27).

Outputs:
* every run saves its predictions under results/predictions: <id>.parquet at the frozen cutoffs and
  <id>_inner.parquet at the inner-validation positions (the rows LightGBM's inner split predicts too);
* with --save-models (the final runs; generators always), every fold and seed model is saved under
  models/ with its normaliser statistics and temperature, for the test predictions (src/predict_test.py).

Seeds are fixed and the kernels deterministic, so a run can be repeated exactly on the same hardware.
A run that hits a CUDA out-of-memory error (the cluster's GPUs can be shared with other users' jobs)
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
INNER_FRAC = 0.1  # share of the training systems used for inner validation
STEPS_PER_CHUNK = 2 ** 18  # inference batch size, in steps (sequences x time); small, as the GPU may be shared
OOM_RETRIES, OOM_WAIT = 2, 300  # restarts after a CUDA out-of-memory error, and seconds to wait before each


# --- configuration -----------------------------------------------------------------------------
# A config file (configs/*.yaml) has a `base` configuration, named `runs` that change parts of it,
# and an optional random `search`.

def _merge(base: dict, over: dict) -> dict:
    """A copy of `base` with the values of `over` on top; nested dicts are merged, not replaced.

    Example: _merge({"train": {"lr": 0.1, "patience": 6}}, {"train": {"lr": 0.01}})
             -> {"train": {"lr": 0.01, "patience": 6}}
    """
    out = copy.deepcopy(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_spec(path) -> dict:
    """Read a YAML config file."""
    with open(path) as f:
        return yaml.safe_load(f)


def run_config(spec: dict, run_id: str) -> dict:
    """The config of a named run: `base`, then the run it `extends` (recursively), then its own changes."""
    run = spec["runs"][run_id]
    parent = run_config(spec, run["extends"]) if "extends" in run else spec["base"]
    own_changes = {key: value for key, value in run.items() if key != "extends"}
    return _merge(parent, own_changes)


def search_configs(spec: dict) -> list:
    """The trials of a random hyperparameter search.

    Trial 0 is the base config (unless include_base: false); the other trials are distinct random
    draws (seeded, so always the same) from spec['search']['space']. A space entry is either a list
    (pick one value) or {log_uniform: [lo, hi]} (a value spread evenly on a log scale, rounded to 2
    significant digits). Keys look like 'section.param' (e.g. 'train.lr') or a top-level key such
    as 'window'. Returns a list of {"overrides": the drawn values, "config": the full config}.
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
        if draw not in trials:  # skip a draw that repeats an earlier trial
            trials.append(draw)

    configs = []
    for draw in trials:
        # Turn {"train.lr": 0.001, "window": 32} into {"train": {"lr": 0.001}, "window": 32}.
        over = {}
        for key, value in draw.items():
            if "." in key:
                section, param = key.split(".")
                over.setdefault(section, {})[param] = value
            else:
                over[key] = value
        configs.append({"overrides": draw, "config": _merge(_merge(spec["base"], over), search.get("fixed", {}))})
    return configs


def trial_id(spec: dict, i: int) -> str:
    """Experiment id of search trial i, e.g. E058 for trial 0 when first_id is 58."""
    return f"E{spec['search']['first_id'] + i:03d}"


# --- determinism and devices --------------------------------------------------------------------

def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed every random number generator, so a run can be repeated exactly.

    deterministic=False (smoke test only) allows faster, non-repeatable GPU kernels, to measure what
    determinism costs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(deterministic)


def device_info(device: torch.device) -> dict:
    """Software and hardware details, stored in the run JSON."""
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
    """Cut sequences into overlapping training windows when the model sees only `window` steps.

    Windows start every `stride = window // 2` steps. Each position of a sequence gets exactly one
    loss term: a window only counts the positions from `loss_from` on, so that every counted position
    has at least window - stride earlier steps of context (fewer at the very start of a sequence).

    Example with window 4 (stride 2) on a sequence with targets at positions 0..6:
        window starting at 0 counts positions 0, 1, 2, 3
        window starting at 2 counts positions 4, 5
        window starting at 4 counts positions 6

    Returns arrays (seq, start, loss_from), one entry per window.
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
            seqs.append(i)
            starts.append(start)
            loss_from.append(first)
            start += stride
    return np.array(seqs), np.array(starts), np.array(loss_from)


def _in_chunks(n: int, per_batch: int, run) -> None:
    """Call run(lo, hi) on consecutive chunks of [0, n).

    After a CUDA out-of-memory error the chunk size is halved and the chunk is retried (the cluster's
    GPUs can be shared with other processes, so the free memory varies).
    """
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
    """log p(next event) after step pos[i] of sequence seq_idx[i]: an array [n, 14].

    The model sees at most `window` steps of history (steps pos - window + 1 .. pos).
    * Full history (window >= max_len): one forward pass per sequence gives the predictions at all
      its positions at once; we pick out the requested ones.
    * Shorter window: one forward pass per requested position, over the window that ends there.
    cat and num stay in CPU memory; each chunk is moved to the model's device.
    """
    model.eval()  # dropout off
    device = next(model.parameters()).device
    out = np.empty((len(seq_idx), len(EVENTS)), dtype=np.float64)
    if window >= max_len:
        unique_seqs = np.unique(seq_idx)

        def run(lo, hi):
            chunk_seqs = unique_seqs[lo:hi]
            rows = np.nonzero(np.isin(seq_idx, chunk_seqs))[0]  # requested predictions in this chunk
            chunk = torch.as_tensor(chunk_seqs)
            logits = model.event_logits(model(cat[chunk].to(device), num[chunk].to(device)))  # [chunk, T, 14]
            row_in_chunk = torch.as_tensor(np.searchsorted(chunk_seqs, seq_idx[rows]), device=device)
            step = torch.as_tensor(pos[rows], device=device)
            out[rows] = F.log_softmax(logits[row_in_chunk, step].double(), dim=-1).cpu().numpy()
        _in_chunks(len(unique_seqs), max(1, STEPS_PER_CHUNK // max_len), run)
    else:
        start = np.maximum(pos - window + 1, 0)

        def run(lo, hi):
            chunk_seqs, chunk_starts = torch.as_tensor(seq_idx[lo:hi]), torch.as_tensor(start[lo:hi])
            # steps[i] = the window of prediction i (steps beyond the end are clamped to the last one)
            steps = torch.clamp(chunk_starts[:, None] + torch.arange(window), max=max_len - 1)
            logits = model.event_logits(model(cat[chunk_seqs[:, None], steps].to(device),
                                              num[chunk_seqs[:, None], steps].to(device)))
            last = torch.as_tensor(pos[lo:hi] - start[lo:hi], device=device)  # where pos sits inside its window
            out[lo:hi] = F.log_softmax(logits[torch.arange(hi - lo, device=device), last].double(), dim=-1).cpu().numpy()
        _in_chunks(len(seq_idx), max(1, STEPS_PER_CHUNK // window), run)
    return out


@torch.no_grad()
def predict_gap_log_prob(model, cat, num, next_event, next_gap, seq_idx, pos, max_len: int) -> np.ndarray:
    """log p(gap before the true next event | history, that event) after step pos[i] of sequence
    seq_idx[i], for models with a gap head (the generator; full history only)."""
    model.eval()
    device = next(model.parameters()).device
    out = np.empty(len(seq_idx), dtype=np.float64)
    unique_seqs = np.unique(seq_idx)

    def run(lo, hi):
        chunk_seqs = unique_seqs[lo:hi]
        rows = np.nonzero(np.isin(seq_idx, chunk_seqs))[0]
        chunk = torch.as_tensor(chunk_seqs)
        output = model(cat[chunk].to(device), num[chunk].to(device))
        gap_lp = model.gap_log_prob(output, next_event[chunk].to(device), next_gap[chunk].to(device))  # [chunk, T]
        row_in_chunk = torch.as_tensor(np.searchsorted(chunk_seqs, seq_idx[rows]), device=device)
        out[rows] = gap_lp[row_in_chunk, torch.as_tensor(pos[rows], device=device)].double().cpu().numpy()
    _in_chunks(len(unique_seqs), max(1, STEPS_PER_CHUNK // max_len), run)
    return out


def positions(lengths, seq_idx, lo_prefix=1, hi_prefix=None):
    """All (sequence, step) pairs that have a next event and a prefix length (step + 1) in
    [lo_prefix, hi_prefix]. Returns two arrays: sequence numbers and steps."""
    seqs, pos = [], []
    for i in seq_idx:
        top = lengths[i] - 2 if hi_prefix is None else min(lengths[i] - 2, hi_prefix - 1)
        steps = np.arange(lo_prefix - 1, top + 1)
        seqs.append(np.full(len(steps), i))
        pos.append(steps)
    return np.concatenate(seqs), np.concatenate(pos)


def mean_nll(log_proba, y) -> float:
    """Mean negative log-likelihood of the true classes y: the log loss."""
    return float(-log_proba[np.arange(len(y)), y].mean())


# --- one fold -----------------------------------------------------------------------------------

def _inner_split_indices(data, train_idx, fold):
    """The fold's inner-train and inner-validation systems: the same grouped split as LightGBM's."""
    rows = pd.DataFrame({"sequence_id": data.ids[train_idx]})
    is_train, is_val = inner_split(rows, INNER_FRAC, SEED + 1000 * (fold + 1))
    return train_idx[is_train], train_idx[is_val]


def _fold_tensors(inputs_cfg: dict, data, inner_train):
    """The normaliser (fitted on inner-train) and the inputs and targets of every system as tensors.

    Returns (norm, cat, num, target, next_gap). They stay in CPU memory: only batches are moved to
    the GPU, which may be shared with other processes.
    """
    norm = StepNormaliser(sensors=inputs_cfg["sensors"], time=inputs_cfg["time"],
                          lgbm_features=inputs_cfg["lgbm_features"])
    norm.fit(data, inner_train)
    num = torch.as_tensor(norm.transform(data))
    cat = torch.as_tensor(data.cat)
    target = torch.as_tensor(data.target)
    next_gap = np.full_like(data.log_gap, np.nan)
    next_gap[:, :-1] = data.log_gap[:, 1:]  # the gap before the next event: a target of the generator, never an input
    next_gap = torch.as_tensor(next_gap)
    return norm, cat, num, target, next_gap


class TrainingBatches:
    """Cuts the inner-train data into shuffled batches, in a new order every epoch.

    With the full history (window >= max_len) a training unit is a whole sequence. With a shorter
    window it is one history window (see training_windows), and a batch holds proportionally more
    windows, so that every batch contains about the same number of steps.
    """

    def __init__(self, cat, num, target, next_gap, lengths, inner_train, window: int, max_len: int, batch_size: int):
        self.cat, self.num, self.target, self.next_gap = cat, num, target, next_gap
        self.window, self.max_len = window, max_len
        if window >= max_len:
            self.units, self.batch_size = inner_train, batch_size
        else:
            win_seq, win_start, win_from = training_windows(lengths, inner_train, window)
            self.units = np.arange(len(win_seq))
            self.batch_size = batch_size * max(1, round(max_len / window))  # same number of steps per batch
            self.win_seq, self.win_start, self.win_from = (torch.as_tensor(a) for a in (win_seq, win_start, win_from))

    def epoch(self, generator):
        """Yield the batches of one epoch as (cat, num, target, next_gap), in a random order."""
        order = self.units[torch.randperm(len(self.units), generator=generator).numpy()]
        for b in range(0, len(order), self.batch_size):
            yield self._batch(order[b:b + self.batch_size])

    def _batch(self, units):
        if self.window >= self.max_len:
            seqs = torch.as_tensor(units)
            return self.cat[seqs], self.num[seqs], self.target[seqs], self.next_gap[seqs]
        units = torch.as_tensor(units)
        seqs = self.win_seq[units][:, None]
        steps = self.win_start[units][:, None] + torch.arange(self.window)
        clamped = torch.clamp(steps, max=self.max_len - 1)  # steps past the end are padding: their target is -1
        target = self.target[seqs, clamped]
        # Only positions from loss_from on count in this window (the earlier ones are counted elsewhere).
        target = torch.where(steps >= self.win_from[units][:, None], target, torch.full_like(target, -1))
        return self.cat[seqs, clamped], self.num[seqs, clamped], target, self.next_gap[seqs, clamped]


def _train_one_epoch(model, optimizer, batches: TrainingBatches, generator, device, train_cfg: dict, step: int):
    """One pass over the inner-train data. Returns (mean training loss per step, updated batch counter)."""
    model.train()  # dropout on
    warmup = int(train_cfg.get("warmup_steps", 0))
    total, count = 0.0, 0
    for cat, num, target, next_gap in batches.epoch(generator):
        target = target.to(device)
        if step < warmup:  # linear learning-rate warmup over the first `warmup` batches
            for group in optimizer.param_groups:
                group["lr"] = train_cfg["lr"] * (step + 1) / warmup
        step += 1
        output = model(cat.to(device), num.to(device))  # forward pass
        loss = model.loss(output, {"event": target, "log_gap": next_gap.to(device)})
        optimizer.zero_grad(set_to_none=True)
        loss.backward()  # gradients of the loss with respect to every weight
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])  # avoid exploding gradients
        optimizer.step()  # update the weights
        n = int((target >= 0).sum())  # steps in this batch that have a next event
        total, count = total + loss.item() * n, count + n
    return total / count, step


def _inner_val_losses(model, cat, num, target, next_gap, val_seq, val_pos, val_y, window, max_len, has_gap):
    """Inner-validation loss at test-like positions: (event log loss, gap NLL or 0 without a gap head)."""
    event_loss = mean_nll(predict_log_proba(model, cat, num, val_seq, val_pos, window, max_len), val_y)
    if not has_gap:
        return event_loss, 0.0
    gap_loss = -predict_gap_log_prob(model, cat, num, target, next_gap, val_seq, val_pos, max_len).mean()
    return event_loss, gap_loss


def train_fold(cfg, data, fold, seed, train_idx, val_idx, device, log=print, max_epochs=None) -> dict:
    """Train one model on the training systems of one fold, and predict its validation systems.

    Returns the trained model (with its weights from the best epoch), its inputs, the fitted
    temperature, the training history and summary numbers.
    """
    start_time = time.time()
    inputs, train_cfg, model_params = cfg["inputs"], cfg["train"], cfg["model_params"]
    window, max_len = int(cfg["window"]), data.max_len

    # 1. Inner split, and inputs normalised with inner-train statistics.
    inner_train, inner_val = _inner_split_indices(data, train_idx, fold)
    norm, cat, num, target, next_gap = _fold_tensors(inputs, data, inner_train)

    # 2. Model, optimizer and learning-rate schedule. The seed depends on the fold and the seed number,
    #    so every (fold, seed) pair starts from different, but repeatable, initial weights.
    set_seed(SEED + 1000 * (fold + 1) + 100 * (seed + 1), deterministic=train_cfg.get("deterministic", True))
    model = MODELS[cfg["model"]](n_num=num.shape[2], use_categoricals=inputs["categoricals"], **model_params).to(device)
    has_gap = hasattr(model, "gap_nll")  # the generator: early stopping on event NLL + gap NLL
    if has_gap and window < max_len:
        raise ValueError("the generator is trained on the full history only")
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    # Halve the learning rate when the inner-validation loss stops improving for lr_patience epochs.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=train_cfg["lr_patience"])
    shuffle_generator = torch.Generator().manual_seed(SEED + seed)  # the batch order of every epoch

    batches = TrainingBatches(cat, num, target, next_gap, data.lengths, inner_train, window, max_len,
                              train_cfg["batch_size"])
    val_seq, val_pos = positions(data.lengths, inner_val, MIN_PREFIX, MAX_PREFIX)  # test-like positions
    val_y = data.target[val_seq, val_pos]

    # 3. Epochs with early stopping: remember the best epoch's weights, stop after `patience` epochs
    #    without improvement.
    best = {"loss": np.inf, "epoch": 0, "state": None}
    history, step = [], 0
    for epoch in range(1, (max_epochs or train_cfg["max_epochs"]) + 1):
        epoch_start = time.time()
        train_loss, step = _train_one_epoch(model, optimizer, batches, shuffle_generator, device, train_cfg, step)
        event_loss, gap_loss = _inner_val_losses(model, cat, num, target, next_gap, val_seq, val_pos, val_y,
                                                 window, max_len, has_gap)
        val_loss = event_loss + gap_loss
        scheduler.step(val_loss)
        record = {"epoch": epoch, "train_loss": train_loss, "inner_val_loss": val_loss,
                  "lr": optimizer.param_groups[0]["lr"], "seconds": round(time.time() - epoch_start, 1)}
        if has_gap:
            record.update(inner_val_event_nll=event_loss, inner_val_gap_nll=gap_loss)
        history.append(record)
        log(f"  fold {fold} seed {seed} epoch {epoch:3d}  train {train_loss:.4f}  inner-val {val_loss:.4f}  "
            + (f"(event {event_loss:.4f}, gap {gap_loss:.4f})  " if has_gap else "")
            + f"lr {optimizer.param_groups[0]['lr']:.1e}  {time.time() - epoch_start:.0f}s")
        if val_loss < best["loss"]:
            best = {"loss": val_loss, "event": event_loss, "gap": gap_loss, "epoch": epoch,
                    "state": {name: weights.detach().clone() for name, weights in model.state_dict().items()}}
        elif epoch - best["epoch"] >= train_cfg["patience"]:
            break
    model.load_state_dict(best["state"])

    # 4. Temperature from inner validation, then predictions for every position of the validation systems.
    inner_lp = predict_log_proba(model, cat, num, val_seq, val_pos, window, max_len)
    temperature = fit_temperature(np.exp(inner_lp), val_y)
    inner_pred = proba_frame(data.ids[val_seq], val_pos + 1, inner_lp)
    all_seq, all_pos = positions(data.lengths, val_idx)
    all_lp = predict_log_proba(model, cat, num, all_seq, all_pos, window, max_len)
    return {"model": model, "cat": cat, "num": num, "best_epoch": best["epoch"], "epochs": len(history),
            "inner_val_logloss": best["event"], "temperature": temperature, "history": history, "inner_pred": inner_pred,
            "norm": norm, **({"inner_val_gap_nll": best["gap"]} if has_gap else {}),
            "all_positions_logloss": mean_nll(all_lp, data.target[all_seq, all_pos]),
            "n_inner_train": len(inner_train), "n_inner_val": len(inner_val), "n_num_inputs": int(num.shape[2]),
            "n_params": sum(p.numel() for p in model.parameters()), "seconds": round(time.time() - start_time, 1)}


def proba_frame(sequence_id, prefix_len, log_proba) -> pd.DataFrame:
    """One row per prediction: sequence_id, prefix_len and one (renormalised) probability per event."""
    proba = np.exp(log_proba)
    proba /= proba.sum(axis=1, keepdims=True)
    return pd.concat([pd.DataFrame({"sequence_id": sequence_id, "prefix_len": prefix_len}),
                      pd.DataFrame(proba, columns=EVENTS)], axis=1)


def predict_cutoffs(fold_result, data, examples_k, window) -> pd.DataFrame:
    """Probabilities at the fold's frozen cutoffs (the model sees events 0 .. prefix_len-1)."""
    seq_idx = data.index_of(examples_k["sequence_id"].to_numpy())
    pos = examples_k["prefix_len"].to_numpy() - 1  # the last observed step
    expected = examples_k["target"].map({e: i for i, e in enumerate(EVENTS)}).to_numpy()
    assert (data.target[seq_idx, pos] == expected).all(), "sequence arrays and cutoff examples disagree"
    lp = predict_log_proba(fold_result["model"], fold_result["cat"], fold_result["num"], seq_idx, pos, window, data.max_len)
    return proba_frame(examples_k["sequence_id"].to_numpy(), examples_k["prefix_len"].to_numpy(), lp)


# --- one experiment -----------------------------------------------------------------------------

def describe_inputs(cfg) -> str:
    """A short text of the model's inputs, for the experiment log."""
    inputs = cfg["inputs"]
    parts = ["event embedding"]
    if inputs["categoricals"]:
        parts.append("other categorical embeddings")
    if inputs["sensors"]:
        parts.append("16 sensors + missing masks")
    if inputs["time"]:
        parts.append("log gap")
    if inputs["lgbm_features"]:
        parts.append("LightGBM history features")
    return " + ".join(parts) + f"; history window {cfg['window']}"


def validation_text(folds) -> str:
    """A short text of the validation protocol, for the experiment log."""
    which = "fold 0 only (development)" if list(folds) == [0] else f"folds {list(folds)}"
    return (f"5-fold GroupKFold (seed {SEED}), {which}; {N_CUTOFFS} frozen cutoffs/system, prefix {MIN_PREFIX}-{MAX_PREFIX} "
            f"(data/splits/folds_cutoffs.csv); early stopping and temperature on the LightGBM inner 10% of "
            f"training-fold systems at prefix {MIN_PREFIX}-{MAX_PREFIX}; train on all positions")


def _score_seed(raw: list, scaled: list, examples, folds) -> dict:
    """Per-fold cutoff scores of one seed, without and with temperature scaling."""
    scored_examples = examples[examples["fold"].isin(folds)]
    raw_score = score_cutoff_predictions(pd.concat(raw, ignore_index=True), scored_examples, EVENTS)
    scaled_score = score_cutoff_predictions(pd.concat(scaled, ignore_index=True), scored_examples, EVENTS)
    return {"cutoff_per_fold": raw_score["per_fold"], "calibrated_per_fold": scaled_score["per_fold"]}


def _average_over_seeds(per_seed: dict, fold_records: list, folds, seeds):
    """Headline numbers: per fold, the mean over seeds.

    Returns (cutoff score per fold, temperature-scaled score per fold, each seed's mean over folds,
    all-positions score per fold).
    """
    per_fold = {k: float(np.mean([per_seed[s]["cutoff_per_fold"][k] for s in seeds])) for k in folds}
    cal_fold = {k: float(np.mean([per_seed[s]["calibrated_per_fold"][k] for s in seeds])) for k in folds}
    seed_means = {s: float(np.mean(list(per_seed[s]["cutoff_per_fold"].values()))) for s in seeds}
    all_pos = {k: float(np.mean([r["all_positions_logloss"] for r in fold_records if r["fold"] == k])) for k in folds}
    return per_fold, cal_fold, seed_means, all_pos


def _calibration_errors(pooled: pd.DataFrame, examples) -> tuple:
    """Expected calibration error of all cutoff predictions, before and after each fold model's temperature."""
    y = pooled[["sequence_id", "prefix_len"]].merge(examples, how="left")["target"]
    y = y.map({e: i for i, e in enumerate(EVENTS)}).to_numpy()
    proba, proba_cal = pooled[EVENTS].to_numpy(), pooled[EVENTS].to_numpy().copy()
    for rows in pooled.groupby(["seed", "fold"]).indices.values():  # each (seed, fold) model has its own temperature
        proba_cal[rows] = apply_temperature(proba[rows], pooled["temperature"].iloc[rows[0]])
    _, ece_raw = reliability_table(proba, y)
    _, ece_cal = reliability_table(proba_cal, y)
    return ece_raw, ece_cal


def _save_predictions(exp_id: str, pooled: pd.DataFrame, inner_preds: list) -> None:
    """Cutoff predictions (<id>.parquet) and inner-validation predictions (<id>_inner.parquet, uncalibrated,
    with each fold's temperature, e.g. to fit ensemble weights)."""
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    pooled.to_parquet(PRED_DIR / f"{exp_id}.parquet", index=False)
    inner = pd.concat(inner_preds, ignore_index=True)
    inner.astype({e: np.float32 for e in EVENTS}).to_parquet(PRED_DIR / f"{exp_id}_inner.parquet", index=False)


def run_experiment(exp_id, cfg, data, splits, examples, device, notes="", log=print, verify=False, save_models=False,
                   oom_retries=()) -> dict:
    """Train and score one configuration on all its folds and seeds, save its predictions and log it.

    verify=True: the run is a rerun of a logged experiment; instead of logging, its per-seed, per-fold
    scores must equal the logged ones exactly.
    save_models=True (always for the generator): every fold and seed model is saved (save_model).
    oom_retries: earlier attempts that ran out of GPU memory (run_with_oom_retry), recorded in the run JSON.
    """
    folds, seeds = list(cfg.get("folds", [0])), list(cfg.get("seeds", [0]))
    seq_fold = fold_of(splits).reindex(data.ids).to_numpy()
    window = int(cfg["window"])
    per_seed, fold_records, preds, inner_preds = {}, [], [], []
    start = time.time()

    # 1. One model per (seed, fold): train it and predict the fold's frozen cutoffs, without and with
    #    its temperature.
    for seed in seeds:
        raw, scaled = [], []
        for k in folds:
            log(f"{exp_id}: fold {k}, seed {seed}")
            train_idx, val_idx = np.nonzero(seq_fold != k)[0], np.nonzero(seq_fold == k)[0]
            res = train_fold(cfg, data, k, seed, train_idx, val_idx, device, log)
            pred = predict_cutoffs(res, data, examples[examples["fold"] == k], window)
            cal = pred.copy()
            cal[EVENTS] = apply_temperature(pred[EVENTS].to_numpy(), res["temperature"])
            raw.append(pred)
            scaled.append(cal)
            preds.append(pred.assign(fold=k, seed=seed, temperature=res["temperature"]))
            inner_preds.append(res["inner_pred"].assign(fold=k, seed=seed, temperature=res["temperature"]))
            not_recorded = ("model", "cat", "num", "norm", "inner_pred")
            fold_records.append({"seed": seed, "fold": k,
                                 **{key: value for key, value in res.items() if key not in not_recorded}})
            if save_models or cfg["model"] == "generator":
                save_model(exp_id, k, seed, res, cfg)
            del res
            if device.type == "cuda":
                torch.cuda.empty_cache()
        per_seed[seed] = _score_seed(raw, scaled, examples, folds)

    # 2. Headline numbers (per fold, the mean over seeds), calibration check, saved predictions.
    per_fold, cal_fold, seed_means, all_pos = _average_over_seeds(per_seed, fold_records, folds, seeds)
    pooled = pd.concat(preds, ignore_index=True)
    ece_raw, ece_cal = _calibration_errors(pooled, examples)
    _save_predictions(exp_id, pooled, inner_preds)

    if verify:
        return verify_rerun(exp_id, per_seed, log)

    # 3. One row in the experiment log, and the full record in experiments/runs/<id>.json.
    #    The seed spread is the std of the seeds' fold-averaged scores.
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
        # Outside the except block, so the failed attempt's tensors are no longer referenced by the traceback.
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        log(f"{exp_id}: CUDA out of memory (attempt {len(failed)}); restarting from scratch in {wait} s")
        time.sleep(wait)


# --- saved models -------------------------------------------------------------------------------

def model_path(exp_id: str, fold: int, seed: int):
    """Where the model of one experiment, fold and seed is saved."""
    return MODEL_DIR / f"{exp_id}_fold{fold}_seed{seed}.pt"


def save_model(exp_id, fold, seed, res, cfg) -> None:
    """Save the weights, normaliser statistics, config and temperature of one fold-and-seed model."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": res["model"].state_dict(), "norm_stats": res["norm"].stats, "config": cfg,
                "temperature": res["temperature"]}, model_path(exp_id, fold, seed))


def load_model(exp_id: str, fold: int, seed: int, data, device="cpu"):
    """A model saved by save_model, and its inputs for `data`: (model, cat, num, checkpoint)."""
    ckpt = torch.load(model_path(exp_id, fold, seed), map_location=device, weights_only=False)
    cfg, inputs = ckpt["config"], ckpt["config"]["inputs"]
    norm = StepNormaliser(sensors=inputs["sensors"], time=inputs["time"], lgbm_features=inputs["lgbm_features"])
    norm.stats = ckpt["norm_stats"]  # the statistics of the original inner-train systems, not refitted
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
    """`epochs` epochs on fold 0, twice with deterministic kernels and once without. Checks the pipeline
    end to end, that the deterministic run is bitwise repeatable, and what determinism costs.
    Nothing is logged."""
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

    # The jobs to run: (experiment id, config, notes) for every --run and every --trial.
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
