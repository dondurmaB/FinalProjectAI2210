"""Ensembles of the final models, with weights fitted on inner-validation predictions only.

    python -m src.ensemble --member LightGBM=E056 --member GRU=E082:T --member Transformer=E113:T
        # ":T" = the member is temperature-scaled (its per-fold, per-seed temperature, as reported)
    python -m src.ensemble --member LightGBM=E056 --member GRU=E082:T:avg --tag seedavg
        # ":avg" = the member's seeds averaged into one prediction per fold (src/seed_average.py);
        # ":logavg" = the same with log-probability averaging (normalised geometric mean)

For each combination of two or more members and each way of combining (DECISIONS #42):
* probability averaging: p = sum_m w_m p_m;
* log-probability averaging: p proportional to exp(sum_m w_m log p_m) (a weighted geometric mean);
the convex weights (w_m >= 0, sum 1) are fitted per fold, and per seed of the sequence models, by
minimising the log loss on that fold's inner-validation predictions (the inner 10% of its training
systems), so fold k's validation systems are only scored. Both losses are convex in w.

Scoring follows the sequence models' protocol: seed s of every sequence member is combined with seed s
of the others (LightGBM has one fit, used with every seed); each seed is scored at the frozen cutoffs and
the per-fold score is the mean over seeds. Single members are scored the same way, so they reproduce
their logged CV. Every ensemble is compared fold by fold with the best single member.

A seed-averaged member (":avg" or ":logavg") is one prediction per fold: the probabilities (or
log-probabilities) of its seeds, each temperature-scaled first if ":T", averaged per row with equal
weights, on the cutoffs and on the inner rows alike.

Output (results/tables under the output root): ensemble.csv, ensemble_weights.csv (with --tag X:
ensemble_X.csv, ensemble_weights_X.csv). With --first-id EN, every combination (not the single members)
is also logged as an experiment, EN, EN+1, ... in the order of the table (DECISIONS #47).
"""
import argparse
import itertools

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.calibration import apply_temperature
from src.data import OUTPUT_ROOT, add_next_event_target, load_train
from src.evaluation import paired_delta, score_cutoff_predictions
from src.experiment_log import load_run, log_experiment
from src.features import EVENTS
from src.validation import MAX_PREFIX, MIN_PREFIX, N_FOLDS, SEED, cutoff_examples, load_splits

PRED_DIR = OUTPUT_ROOT / "results" / "predictions"
TABLES = OUTPUT_ROOT / "results" / "tables"
KEYS = ["sequence_id", "prefix_len"]
METHODS = ("probability", "log-probability")
EPS = 1e-15
# Built from the constants in src/validation.py, so the experiment log cannot drift from the real protocol.
VALIDATION = (f"{N_FOLDS}-fold GroupKFold (seed {SEED}), folds {list(range(N_FOLDS))}; the members' frozen-cutoff "
              f"predictions (data/splits/folds_cutoffs.csv); weights and temperatures fitted on each fold's "
              f"inner-validation predictions only (inner 10% of training-fold systems, prefix {MIN_PREFIX}-{MAX_PREFIX})")


def next_id(exp_id: str, i: int) -> str:
    """The experiment id i places after exp_id, e.g. next_id("E151", 3) == "E154"."""
    return f"E{int(exp_id[1:]) + i:03d}"


def log_combination(exp_id: str, model: str, features: str, hyperparameters: dict, per_fold: dict, notes: str,
                    details: dict) -> None:
    """Log a combination of saved predictions (seed average, ensemble) like any cross-validated model."""
    v = list(per_fold.values())
    log_experiment({"exp_id": exp_id, "model": model, "features": features, "validation": VALIDATION,
                    "hyperparameters": hyperparameters, "val_logloss": "", "val_logloss_testlike": float(np.mean(v)),
                    "val_testlike_std": float(np.std(v, ddof=1)), "test_logloss": "", "notes": notes},
                   details={"cutoff_per_fold": per_fold, **details})


def combine(probas: list, w, method: str) -> np.ndarray:
    """Weighted combination of the members' [n, 14] probabilities, with weights w (w >= 0, sum 1).

    * "probability":     p = sum_m w_m p_m  (a weighted arithmetic mean).
    * "log-probability": p proportional to exp(sum_m w_m log p_m)  (a weighted geometric mean,
      renormalised). If one member is sure an event is unlikely, the geometric mean keeps that
      event unlikely; the arithmetic mean is more forgiving.
    """
    if method == "probability":
        return sum(wi * p for wi, p in zip(w, probas))
    log_p = sum(wi * np.log(np.clip(p, EPS, 1.0)) for wi, p in zip(w, probas))
    log_p -= log_p.max(axis=1, keepdims=True)  # for numerical stability, as in a softmax
    p = np.exp(log_p)
    return p / p.sum(axis=1, keepdims=True)


def fit_weights(probas: list, y: np.ndarray, method: str) -> np.ndarray:
    """The weights (w >= 0, sum 1) that minimise the log loss of combine(probas, w, method) on labels y.

    SLSQP is an optimiser that handles the bounds (0 <= w <= 1) and the constraint (sum = 1). The loss
    is convex in w, so any starting point leads to the best weights; we still try a few (equal weights,
    and each member alone) to guard against flat spots, and keep the best result.
    """
    m, rows = len(probas), np.arange(len(y))

    def nll(w):
        return -np.log(np.clip(combine(probas, w, method)[rows, y], EPS, 1.0)).mean()

    best = None
    for start in [np.full(m, 1 / m)] + list(np.eye(m)):
        res = minimize(nll, start, method="SLSQP", bounds=[(0.0, 1.0)] * m,
                       constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}], options={"ftol": 1e-12, "maxiter": 500})
        if best is None or res.fun < best.fun:
            best = res
    w = np.clip(best.x, 0.0, None)
    return w / w.sum()


def load_member(exp_id: str, scaled: bool, examples: pd.DataFrame, targets: pd.DataFrame, average: str | None = None) -> dict:
    """{seed: (cutoff frame, inner frame)}, each with KEYS, fold, target, y (code) and the 14 probabilities,
    sorted by fold and KEYS. LightGBM's single fit comes back under seed None, and so does the seed
    average (average = "probability" or "log-probability", as in combine). `targets`: the next event of every (sequence_id, prefix_len) of the training data."""
    code = {e: i for i, e in enumerate(EVENTS)}
    cut = pd.read_parquet(PRED_DIR / f"{exp_id}.parquet").drop(columns=["fold"], errors="ignore")
    inner = pd.read_parquet(PRED_DIR / f"{exp_id}_inner.parquet")
    out = {}
    for seed in (sorted(cut["seed"].unique()) if "seed" in cut else [None]):
        pick = lambda f: f if seed is None else f[f["seed"] == seed]
        # cutoffs: fold and target from the frozen examples; inner rows: their own fold (a system can be
        # in the inner split of several folds), target from the data
        frames = (examples[KEYS + ["fold", "target"]].merge(pick(cut), on=KEYS, how="inner", validate="one_to_one"),
                  pick(inner).merge(targets, on=KEYS, how="inner", validate="many_to_one"))
        assert len(frames[0]) == len(pick(cut)) and len(frames[1]) == len(pick(inner)), f"{exp_id}: unmatched predictions"
        pair = []
        for f in frames:
            p = f[EVENTS].to_numpy(dtype=float)
            p /= p.sum(axis=1, keepdims=True)
            if scaled:
                for idx in f.groupby("fold").indices.values():
                    p[idx] = apply_temperature(p[idx], float(f["temperature"].iloc[idx[0]]))
            f = f.assign(**{e: p[:, i] for i, e in enumerate(EVENTS)}, y=f["target"].map(code).to_numpy())
            pair.append(f.sort_values(["fold"] + KEYS).reset_index(drop=True))
        out[None if seed is None else int(seed)] = tuple(pair)
    return {None: average_seeds(list(out.values()), average)} if average else out


def average_seeds(per_seed: list, method: str = "probability") -> tuple:
    """(cutoff frame, inner frame) whose probabilities are the equal-weight combination of the seeds' frames."""
    pair = []
    for frames in zip(*per_seed):
        assert aligned(list(frames)), "seeds predict different rows"
        p = combine([f[EVENTS].to_numpy() for f in frames], np.full(len(frames), 1 / len(frames)), method)
        pair.append(frames[0].drop(columns=["seed", "temperature"], errors="ignore").assign(**{e: p[:, i] for i, e in enumerate(EVENTS)}))
    return tuple(pair)


def aligned(frames: list) -> bool:
    """True if all frames predict the same rows (sequence_id, prefix_len, fold) in the same order."""
    return all(f[KEYS + ["fold"]].equals(frames[0][KEYS + ["fold"]]) for f in frames[1:])


def fold_weights(inner: list, method: str) -> dict:
    """{fold: convex weights} fitted on each fold's rows of the members' (aligned) inner-validation frames."""
    assert aligned(inner), "members predict different rows"
    out = {}
    for k in sorted(inner[0]["fold"].unique()):
        ii = (inner[0]["fold"] == k).to_numpy()
        out[int(k)] = fit_weights([f.loc[ii, EVENTS].to_numpy() for f in inner], inner[0].loc[ii, "y"].to_numpy(), method)
    return out


def evaluate(names: tuple, members: dict, examples: pd.DataFrame, method: str | None):
    """Per-fold cutoff scores (mean over seeds) of one combination, and its weights per (seed, fold).
    method None = a single member."""
    seeds = sorted({s for n in names for s in members[n] if s is not None}) or [None]
    per_seed, weights = [], []
    for seed in seeds:
        parts = [members[n][seed if seed in members[n] else None] for n in names]
        cut, inner = [p[0] for p in parts], [p[1] for p in parts]
        assert aligned(cut) and aligned(inner), "members predict different rows"
        pred = cut[0][KEYS].copy()
        out = np.zeros((len(pred), len(EVENTS)))
        w_fold = fold_weights(inner, method) if method is not None else {}
        for k in sorted(cut[0]["fold"].unique()):
            ci = (cut[0]["fold"] == k).to_numpy()
            w = w_fold.get(int(k), np.ones(1))
            weights.append({"seed": seed, "fold": int(k), **dict(zip(names, w))})
            out[ci] = combine([f.loc[ci, EVENTS].to_numpy() for f in cut], w, method or "probability")
        pred[EVENTS] = out
        per_seed.append(score_cutoff_predictions(pred, examples, EVENTS)["per_fold"])
    per_fold = {k: float(np.mean([s[k] for s in per_seed])) for k in per_seed[0]}
    return per_fold, weights


def main():
    # 1. Which members: NAME=EXP_ID[:T][:avg|:logavg] per --member.
    ap = argparse.ArgumentParser(description="Ensembles of the final models, weights fitted on inner validation.")
    ap.add_argument("--member", action="append", required=True,
                    help="NAME=EXP_ID[:T][:avg|:logavg] (T: temperature-scaled; avg/logavg: seeds averaged)")
    ap.add_argument("--tag", default="", help="suffix of the output tables")
    ap.add_argument("--first-id", help="log each combination as an experiment, from this id on (e.g. E151)")
    args = ap.parse_args()
    spec = {}
    for m in args.member:
        name, rest = m.split("=")
        exp_id, *flags = rest.split(":")
        assert set(flags) <= {"T", "avg", "logavg"} and not {"avg", "logavg"} <= set(flags), f"bad flags in {m}"
        average = "probability" if "avg" in flags else "log-probability" if "logavg" in flags else None
        spec[name] = (exp_id, "T" in flags, average)

    # 2. Load every member's saved predictions (cutoffs and inner validation).
    train = add_next_event_target(load_train())
    examples = cutoff_examples(train, load_splits())
    targets = train.assign(prefix_len=train["event_index"] + 1)[KEYS + ["target"]]
    del train
    members = {}
    for name, (exp_id, scaled, average) in spec.items():
        members[name] = load_member(exp_id, scaled, examples, targets, average)
        print(f"{name} ({exp_id}{', temperature-scaled' if scaled else ''}{f', seeds averaged ({average})' if average else ''}): "
              f"seeds {list(members[name])}", flush=True)

    # 3. Each member alone. A single member must reproduce its logged score (a check that the saved
    #    predictions are read correctly).
    singles = {n: evaluate((n,), members, examples, None)[0] for n in members}
    for n, (exp_id, scaled, average) in spec.items():  # single members must reproduce their logged scores
        if average:
            print(f"{n}: CV {np.mean(list(singles[n].values())):.4f} (seed average, not logged)")
            continue
        logged = load_run(exp_id)["details"]["calibrated_per_fold" if scaled else "cutoff_per_fold"]
        diff = max(abs(singles[n][k] - logged[str(k)]) for k in singles[n])
        print(f"{n}: CV {np.mean(list(singles[n].values())):.4f}, max |difference| from the logged per-fold scores {diff:.1e}")
    best = min(singles, key=lambda n: np.mean(list(singles[n].values())))
    describe = lambda n: f"{n} {spec[n][0]}" + (" temperature-scaled" if spec[n][1] else "") + \
        (f", seeds averaged ({spec[n][2]})" if spec[n][2] else ", per seed" if list(members[n]) != [None] else "")
    # 4. Every combination of two or more members, with both combination methods; each is compared
    #    fold by fold with the best single member, and optionally logged as an experiment.
    rows, all_weights = [], []
    for n, per_fold in singles.items():
        rows.append({"members": n, "method": "single", "per_fold": per_fold})
    for r in range(2, len(members) + 1):
        for names in itertools.combinations(members, r):
            for method in METHODS:
                per_fold, weights = evaluate(names, members, examples, method)
                rows.append({"members": " + ".join(names), "method": method, "per_fold": per_fold})
                all_weights += [{"members": " + ".join(names), "method": method, **w} for w in weights]
                if args.first_id:
                    d = paired_delta(singles[best], per_fold)
                    log_combination(next_id(args.first_id, len(rows) - len(singles) - 1), "ensemble",
                                    " + ".join(describe(n) for n in names) + f"; {method} averaging",
                                    {"members": {n: spec[n][0] for n in names}, "member_temperature": {n: spec[n][1] for n in names},
                                     "seed_averaging": {n: spec[n][2] for n in names}, "combination": method,
                                     "weights": "convex, per fold (and per seed for per-seed members), fitted on inner validation"},
                                    per_fold, f"Δ vs {best} alone {d['delta']:+.4f} ± {d['delta_std']:.4f} "
                                    f"({d['same_sign_folds']}/{d['n_folds']} folds); table {'ensemble' + (f'_{args.tag}' if args.tag else '')}.csv",
                                    {"paired_delta_vs_best_single": {"reference": best, **d}, "weights": weights})
                print(f"{' + '.join(names)}, {method}: {np.mean(list(per_fold.values())):.4f}", flush=True)
    # 5. The results table and the fitted weights.
    table = []
    for row in rows:
        d = paired_delta(singles[best], row["per_fold"])
        table.append({"members": row["members"], "method": row["method"],
                      "CV log loss": np.mean(list(row["per_fold"].values())),
                      "std over folds": np.std(list(row["per_fold"].values()), ddof=1),
                      f"Δ vs {best}": d["delta"], "Δ std": d["delta_std"],
                      "folds agreeing": f"{d['same_sign_folds']}/{d['n_folds']}" if row["members"] != best else "",
                      **{f"fold {k}": v for k, v in row["per_fold"].items()}})
    table = pd.DataFrame(table)
    weights = pd.DataFrame(all_weights)
    TABLES.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    table.to_csv(TABLES / f"ensemble{suffix}.csv", index=False)
    weights.to_csv(TABLES / f"ensemble_weights{suffix}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        print(table)
        print(weights.groupby(["members", "method"]).agg(["mean", "min", "max"]).drop(columns=["seed", "fold"], errors="ignore"))


if __name__ == "__main__":
    main()
