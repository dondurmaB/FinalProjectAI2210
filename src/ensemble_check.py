"""Robustness check of the ensemble (DECISIONS #47): temperatures and weights fitted on separate halves.

    python -m src.ensemble_check     # -> results/tables/ensemble_check.csv; logs E167 and E168

The question. The ensemble of LightGBM and the seed-averaged GRU fits two things in each fold:

1. one temperature per GRU seed (how confident its predictions should be, see src/calibration.py);
2. the two ensemble weights (how much we trust each model, see src/ensemble.py).

Both are fitted on the same rows, the fold's inner-validation rows. That could be a problem: a temperature
is chosen to make the GRU look good on exactly these rows, so on the same rows the GRU may look a little
better than it really is and receive too much weight.

The check. Split the inner-validation systems of each fold into two random halves, A and B, and give each
fit its own half:

    variant                      temperatures fitted on    weights fitted on    experiment
    standard                     all inner rows            all inner rows       (the normal ensemble, E160)
    temperatures A, weights B    half A                    half B               E167
    temperatures B, weights A    half B                    half A               E168

Every variant is scored at the same frozen cutoffs of the fold's validation systems, which no fit has
seen, and is compared fold by fold with the standard variant. If sharing the rows did harm, the separate
halves would score clearly better.

The result: they do not. The log loss changes by +0.00006 (E167) and -0.00003 (E168), while the ensemble
itself gains 0.0034 over the GRU alone. One or two numbers fitted on thousands of rows hardly overfit.

This check was made for the two-model ensemble. The final ensemble, E169, also has the Transformer
(src/ensemble_inclusion.py) and is fitted in the same way.

Output (results/tables under the output root): ensemble_check.csv (scores) and ensemble_check_weights.csv
(the fitted weights of every variant and fold).
"""
import numpy as np
import pandas as pd

from src.calibration import apply_temperature, fit_temperature
from src.data import add_next_event_target, load_train
from src.ensemble import KEYS, TABLES, aligned, combine, fit_weights, load_member, log_combination
from src.evaluation import paired_delta, score_cutoff_predictions
from src.features import EVENTS
from src.validation import SEED, cutoff_examples, load_splits

LGBM, GRU, METHOD = "E056", "E082", "log-probability"  # the two members, and how predictions are combined
FIRST_ID = 167  # the first split variant is logged as E167, the second as E168


def halves(inner_k: pd.DataFrame, fold: int) -> np.ndarray:
    """Which inner-validation rows of this fold belong to half A: True = half A, False = half B.

    We draw systems, not rows. Rows of one system are very similar, so if a system had rows in both halves,
    the halves would not be independent. Example with 4 systems of 2 rows each, where S1 and S4 are drawn:

        system   S1    S1    S2     S2     S3     S3     S4    S4
        mask     True  True  False  False  False  False  True  True
    """
    ids = np.sort(inner_k["sequence_id"].unique())
    # A fixed seed that differs per fold: the halves are random, but the same in every run of the script.
    a = np.random.default_rng(SEED + 7000 + fold).choice(ids, len(ids) // 2, replace=False)
    return inner_k["sequence_id"].isin(a).to_numpy()


def ensemble_fold(lgbm, gru, k, temp_rows, weight_rows):
    """Fit the ensemble of fold k on the given inner rows and predict the fold's cutoffs.

    lgbm, gru     the saved predictions, as returned by load_member: {seed: (cutoff frame, inner frame)}
    temp_rows     mask of the inner rows used to fit the temperatures; None = use the saved temperatures,
                  which were fitted on all inner rows when the GRU was trained
    weight_rows   mask of the inner rows used to fit the weights

    Returns (cutoff frame with the 14 ensemble probabilities, weights [LightGBM, GRU]).
    """
    # LightGBM has a single fit, stored under the seed None.
    cut_l, inner_l = (f[f["fold"] == k] for f in lgbm[None])
    # 1. Scale every GRU seed with its own temperature, on the cutoffs and on the inner rows.
    seeds_cut, seeds_inner = [], []
    for s, (cut, inner) in gru.items():
        cut, inner = cut[cut["fold"] == k], inner[inner["fold"] == k]
        assert aligned([cut, cut_l]) and aligned([inner, inner_l]), "members predict different rows"
        # pc, pi: probabilities [rows, 14 events] at the cutoffs and on the inner rows.
        pc, pi = cut[EVENTS].to_numpy(), inner[EVENTS].to_numpy()
        t = float(cut["temperature"].iloc[0]) if temp_rows is None else fit_temperature(pi[temp_rows], inner["y"].to_numpy()[temp_rows])
        seeds_cut.append(apply_temperature(pc, t)), seeds_inner.append(apply_temperature(pi, t))
    # 2. Average the scaled seeds with equal weights, so the GRU becomes one prediction per row.
    eq = np.full(len(gru), 1 / len(gru))
    g_cut, g_inner = combine(seeds_cut, eq, METHOD), combine(seeds_inner, eq, METHOD)
    # 3. Fit the two weights on the inner rows we may use, then apply them to the cutoffs.
    y = inner_l["y"].to_numpy()
    w = fit_weights([inner_l[EVENTS].to_numpy()[weight_rows], g_inner[weight_rows]], y[weight_rows], METHOD)
    return cut_l[KEYS].assign(**dict(zip(EVENTS, combine([cut_l[EVENTS].to_numpy(), g_cut], w, METHOD).T))), w


def main():
    """Score the three variants on every fold, compare them with the standard fit, and log E167 and E168."""
    # 1. The frozen validation examples, the true next events and the saved predictions of both members.
    train = add_next_event_target(load_train())
    examples = cutoff_examples(train, load_splits())
    targets = train.assign(prefix_len=train["event_index"] + 1)[KEYS + ["target"]]
    del train  # the full table is large and no longer needed
    lgbm = load_member(LGBM, False, examples, targets)
    gru = load_member(GRU, False, examples, targets)  # raw, with each seed's saved temperature

    # 2. For every fold: draw the halves, then fit and predict each variant.
    folds = sorted(int(k) for k in examples["fold"].unique())
    variants = {"standard": [], "temperatures A, weights B": [], "temperatures B, weights A": []}
    weights = []
    for k in folds:
        inner_k = lgbm[None][1][lgbm[None][1]["fold"] == k]
        a = halves(inner_k, k)  # a = half A, and ~a ("not a") = half B
        everything = np.ones(len(a), bool)  # a mask that keeps all rows
        for name, (t_rows, w_rows) in {"standard": (None, everything), "temperatures A, weights B": (a, ~a),
                                       "temperatures B, weights A": (~a, a)}.items():
            pred, w = ensemble_fold(lgbm, gru, k, t_rows, w_rows)
            variants[name].append(pred)
            weights.append({"variant": name, "fold": k, "LightGBM": w[0], "GRU": w[1], "inner systems A": int(inner_k.loc[a, "sequence_id"].nunique())})

    # 3. Put the folds of each variant together and score them: {variant: {fold: log loss}}.
    scores = {n: score_cutoff_predictions(pd.concat(p, ignore_index=True), examples, EVENTS)["per_fold"] for n, p in variants.items()}

    # 4. Compare with the standard fit (Δ > 0 = worse than the standard), and log the two split variants.
    rows = []
    for i, (name, per_fold) in enumerate(scores.items()):
        d = paired_delta(scores["standard"], per_fold)
        rows.append({"variant": name, "CV log loss": np.mean(list(per_fold.values())), "Δ vs standard": d["delta"],
                     "Δ std": d["delta_std"], "folds worse": sum(v > 0 for v in d["per_fold"].values()),
                     **{f"fold {k}": v for k, v in per_fold.items()}})
        if i > 0:  # variant 0 is the standard fit, which is already logged as E160
            log_combination(f"E{FIRST_ID + i - 1:03d}", "ensemble",
                            f"LightGBM {LGBM} + GRU {GRU} (temperature-scaled, seeds log-averaged), {METHOD}",
                            {"members": {"LightGBM": LGBM, "GRU": GRU}, "combination": METHOD, "check": name,
                             "split": "each fold's inner-validation systems halved at random (seeded)"},
                            per_fold, f"robustness check, {name}: Δ vs the standard fit {d['delta']:+.5f} ± {d['delta_std']:.5f}; "
                            "table ensemble_check.csv", {"paired_delta_vs_standard": d,
                                                         "weights": [w for w in weights if w["variant"] == name]})

    # 5. Write the tables.
    table = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / "ensemble_check.csv", index=False)
    pd.DataFrame(weights).to_csv(TABLES / "ensemble_check_weights.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.5f}".format):
        print(table)
        print(pd.DataFrame(weights))


if __name__ == "__main__":
    main()
