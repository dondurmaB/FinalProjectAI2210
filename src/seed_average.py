"""Seed averaging: does averaging the 3 seeds of a sequence model beat using one seed, and how to average?

    python -m src.seed_average E082 E113

The final GRU and Transformer runs train the same configuration 3 times per fold, with different random
seeds (different initial weights and batch order). The 3 models make partly different mistakes, so
averaging their predictions cancels some of them. It is an ensemble that needs no extra training.

There are two ways to average. Example with two seeds and two events, A and B:

                                 p(A)    p(B)
    seed 0                       0.90    0.10
    seed 1                       0.50    0.50
    probability averaging        0.70    0.30    the plain mean of each column
    log-probability averaging    0.75    0.25    sqrt(0.90 * 0.50) = 0.67 and sqrt(0.10 * 0.50) = 0.22,
                                                 divided by their sum so that they add up to 1

* Probability averaging (arithmetic mean): an event stays fairly likely if at least one seed believes in it.
* Log-probability averaging (normalised geometric mean): average log p, take exp, and rescale to sum 1.
  An event needs support from all seeds, so one seed that calls it unlikely pulls it down strongly.

Why averaging helps: log loss punishes a confident mistake much more than it rewards a little extra
confidence. If A really happens, the two seeds cost 0.11 and 0.69 (mean 0.40), the averages only 0.36 and
0.29. If B happens, the seeds cost 2.30 and 0.69 (mean 1.50), the averages 1.20 and 1.39. With both ways
the average is never worse than the mean cost of the seeds, but which way is better depends on the data.

So this script measures it. For each experiment, with raw and with temperature-scaled predictions (each
seed with its own per-fold temperature, then averaged), it compares per fold:

* single-seed mean: score each seed at the frozen cutoffs, then take the mean of the scores (this is the
  logged score of the experiment);
* seed average: average the seeds' predictions for every row first, then score once.

Δ is fold-paired (seed average - single-seed mean); negative = averaging helps. Nothing is fitted here.
The two ways of averaging are then compared fold by fold (log-probability - probability); the one that
is better in more folds is the averaging rule for the test predictions (DECISIONS #44).

Output (results/tables under the output root): seed_average.csv, seed_average_methods.csv (with --tag X:
seed_average_X.csv, seed_average_methods_X.csv). With --first-id EN, the temperature-scaled seed averages
are logged as experiments EN, EN+1, ... (for each experiment in the order given: probability, then
log-probability averaging; DECISIONS #47).
"""
import argparse

import numpy as np
import pandas as pd

from src.data import add_next_event_target, load_train
from src.ensemble import KEYS, METHODS, TABLES, average_seeds, evaluate, load_member, log_combination, next_id
from src.evaluation import paired_delta
from src.experiment_log import load_run
from src.validation import cutoff_examples, load_splits


def main():
    """Compare the seed averages of every experiment on the command line with its single-seed mean.

    The averaging itself is average_seeds in src/ensemble.py, and the scoring is evaluate in the same file,
    so the numbers here are computed exactly as in the ensembles.
    """
    ap = argparse.ArgumentParser(description="Seed-averaged predictions vs the single-seed mean.")
    ap.add_argument("exp_ids", nargs="+")
    ap.add_argument("--first-id", help="log the temperature-scaled seed averages as experiments, from this id on")
    ap.add_argument("--tag", default="", help="suffix of the output tables")
    args = ap.parse_args()

    # The frozen validation examples, and the true next event of every (sequence_id, prefix_len).
    train = add_next_event_target(load_train())
    examples = cutoff_examples(train, load_splits())
    targets = train.assign(prefix_len=train["event_index"] + 1)[KEYS + ["target"]]
    del train  # the full table is large and no longer needed
    rows, versus = [], []  # rows: seed average vs single seeds; versus: one way of averaging vs the other
    for exp_id in args.exp_ids:
        logged = load_run(exp_id)["details"]
        for scaled in (False, True):
            # {seed: (predictions at the frozen cutoffs, predictions on the inner-validation rows)}
            per_seed = load_member(exp_id, scaled, examples, targets)

            # The reference: {fold: mean over the seeds of their scores}. evaluate() expects named members;
            # there is only one here, so it gets the dummy name "m", and method None (nothing to combine).
            single = evaluate(("m",), {"m": per_seed}, examples, None)[0]
            # Safety check: the saved predictions must reproduce the score logged when the model was trained.
            want = logged["calibrated_per_fold" if scaled else "cutoff_per_fold"]
            assert max(abs(single[k] - want[str(k)]) for k in single) < 1e-9, f"{exp_id}: single-seed mean differs from the log"

            avg = {}  # {averaging method: {fold: score of the seed average}}
            for method in METHODS:
                # Average first, score once: the averaged prediction is one "model" without a seed (None).
                avg[method] = evaluate(("m",), {"m": {None: average_seeds(list(per_seed.values()), method)}}, examples, None)[0]
                d = paired_delta(single, avg[method])  # negative Δ = the seed average is better
                rows.append({"exp": exp_id, "temperature-scaled": scaled, "seeds": len(per_seed), "averaging": method,
                             "single-seed mean": np.mean(list(single.values())), "seed average": np.mean(list(avg[method].values())),
                             "Δ": d["delta"], "Δ std": d["delta_std"], "folds agreeing": f"{d['same_sign_folds']}/{d['n_folds']}",
                             **{f"Δ fold {k}": v for k, v in d["per_fold"].items()}})
                if args.first_id and scaled:
                    model = load_run(exp_id)["model"]
                    # The number of temperature-scaled rows so far gives the next id: first_id, first_id + 1, ...
                    log_combination(next_id(args.first_id, sum(r["temperature-scaled"] for r in rows) - 1), "seed average",
                                    f"{model} {exp_id}, its {len(per_seed)} seeds temperature-scaled, then {method} averaging",
                                    {"exp": exp_id, "seeds": sorted(per_seed), "temperature": True, "averaging": method},
                                    avg[method], f"Δ vs the single-seed mean {d['delta']:+.4f} ± {d['delta_std']:.4f} "
                                    f"({d['same_sign_folds']}/{d['n_folds']} folds); table seed_average.csv",
                                    {"single_seed_mean_per_fold": single, "paired_delta_vs_single_seed_mean": d})

            # Which way of averaging is better? Negative Δ = log-probability averaging has the lower loss.
            d = paired_delta(avg["probability"], avg["log-probability"])
            versus.append({"exp": exp_id, "temperature-scaled": scaled, "Δ log-probability - probability": d["delta"],
                           "Δ std": d["delta_std"], "folds where log-probability is better": sum(v < 0 for v in d["per_fold"].values()),
                           **{f"Δ fold {k}": v for k, v in d["per_fold"].items()}})

    table = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    table.to_csv(TABLES / f"seed_average{suffix}.csv", index=False)
    versus = pd.DataFrame(versus)
    versus.to_csv(TABLES / f"seed_average_methods{suffix}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.5f}".format):
        print(table)
        print(versus)


if __name__ == "__main__":
    main()
