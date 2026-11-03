"""Robustness check of the final ensemble (DECISIONS #47): temperatures and weights on separate halves.

    python -m src.ensemble_check     # -> results/tables/ensemble_check.csv; logs E167 and E168

The final ensemble (LightGBM + seed-averaged GRU, log-probability averaging) fits two things on the same
inner-validation rows of each fold: the GRU's per-seed temperatures and the ensemble weights. Here each
fold's inner-validation systems are split in two halves (seeded, by system): the temperatures are fitted
on one half, the weights on the other, and the ensemble is scored at the frozen cutoffs as usual. Both
assignments are run (temperatures on half A and weights on half B: E167; the reverse: E168) and compared
fold by fold with the standard fit (both on all inner rows).
"""
import numpy as np
import pandas as pd

from src.calibration import apply_temperature, fit_temperature
from src.data import add_next_event_target, load_train
from src.ensemble import KEYS, TABLES, aligned, combine, fit_weights, load_member, log_combination
from src.evaluation import paired_delta, score_cutoff_predictions
from src.features import EVENTS
from src.validation import SEED, cutoff_examples, load_splits

LGBM, GRU, METHOD = "E056", "E082", "log-probability"
FIRST_ID = 167


def halves(inner_k: pd.DataFrame, fold: int) -> np.ndarray:
    """Boolean mask of half A over a fold's inner rows: half of its systems, drawn at random (seeded)."""
    ids = np.sort(inner_k["sequence_id"].unique())
    a = np.random.default_rng(SEED + 7000 + fold).choice(ids, len(ids) // 2, replace=False)
    return inner_k["sequence_id"].isin(a).to_numpy()


def ensemble_fold(lgbm, gru, k, temp_rows, weight_rows):
    """Cutoff probabilities of fold k: GRU seeds scaled with temperatures fitted on temp_rows of the inner
    frame (None = their saved temperatures), log-averaged; weights fitted on weight_rows."""
    cut_l, inner_l = (f[f["fold"] == k] for f in lgbm[None])
    seeds_cut, seeds_inner = [], []
    for s, (cut, inner) in gru.items():
        cut, inner = cut[cut["fold"] == k], inner[inner["fold"] == k]
        assert aligned([cut, cut_l]) and aligned([inner, inner_l]), "members predict different rows"
        pc, pi = cut[EVENTS].to_numpy(), inner[EVENTS].to_numpy()
        t = float(cut["temperature"].iloc[0]) if temp_rows is None else fit_temperature(pi[temp_rows], inner["y"].to_numpy()[temp_rows])
        seeds_cut.append(apply_temperature(pc, t)), seeds_inner.append(apply_temperature(pi, t))
    eq = np.full(len(gru), 1 / len(gru))
    g_cut, g_inner = combine(seeds_cut, eq, METHOD), combine(seeds_inner, eq, METHOD)
    y = inner_l["y"].to_numpy()
    w = fit_weights([inner_l[EVENTS].to_numpy()[weight_rows], g_inner[weight_rows]], y[weight_rows], METHOD)
    return cut_l[KEYS].assign(**dict(zip(EVENTS, combine([cut_l[EVENTS].to_numpy(), g_cut], w, METHOD).T))), w


def main():
    train = add_next_event_target(load_train())
    examples = cutoff_examples(train, load_splits())
    targets = train.assign(prefix_len=train["event_index"] + 1)[KEYS + ["target"]]
    del train
    lgbm = load_member(LGBM, False, examples, targets)
    gru = load_member(GRU, False, examples, targets)  # raw, with each seed's saved temperature
    folds = sorted(int(k) for k in examples["fold"].unique())
    variants = {"standard": [], "temperatures A, weights B": [], "temperatures B, weights A": []}
    weights = []
    for k in folds:
        inner_k = lgbm[None][1][lgbm[None][1]["fold"] == k]
        a = halves(inner_k, k)
        everything = np.ones(len(a), bool)
        for name, (t_rows, w_rows) in {"standard": (None, everything), "temperatures A, weights B": (a, ~a),
                                       "temperatures B, weights A": (~a, a)}.items():
            pred, w = ensemble_fold(lgbm, gru, k, t_rows, w_rows)
            variants[name].append(pred)
            weights.append({"variant": name, "fold": k, "LightGBM": w[0], "GRU": w[1], "inner systems A": int(inner_k.loc[a, "sequence_id"].nunique())})
    scores = {n: score_cutoff_predictions(pd.concat(p, ignore_index=True), examples, EVENTS)["per_fold"] for n, p in variants.items()}
    rows = []
    for i, (name, per_fold) in enumerate(scores.items()):
        d = paired_delta(scores["standard"], per_fold)
        rows.append({"variant": name, "CV log loss": np.mean(list(per_fold.values())), "Δ vs standard": d["delta"],
                     "Δ std": d["delta_std"], "folds worse": sum(v > 0 for v in d["per_fold"].values()),
                     **{f"fold {k}": v for k, v in per_fold.items()}})
        if i > 0:
            log_combination(f"E{FIRST_ID + i - 1:03d}", "ensemble",
                            f"LightGBM {LGBM} + GRU {GRU} (temperature-scaled, seeds log-averaged), {METHOD}",
                            {"members": {"LightGBM": LGBM, "GRU": GRU}, "combination": METHOD, "check": name,
                             "split": "each fold's inner-validation systems halved at random (seeded)"},
                            per_fold, f"robustness check, {name}: Δ vs the standard fit {d['delta']:+.5f} ± {d['delta_std']:.5f}; "
                            "table ensemble_check.csv", {"paired_delta_vs_standard": d,
                                                         "weights": [w for w in weights if w["variant"] == name]})
    table = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / "ensemble_check.csv", index=False)
    pd.DataFrame(weights).to_csv(TABLES / "ensemble_check_weights.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.5f}".format):
        print(table)
        print(pd.DataFrame(weights))


if __name__ == "__main__":
    main()
