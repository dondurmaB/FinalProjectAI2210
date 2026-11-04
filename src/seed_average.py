"""Seed averaging of the sequence-model finals: does averaging the 3 seeds' predictions beat one seed,
and is it better to average probabilities or log-probabilities?

    python -m src.seed_average E082 E113

For each experiment, raw and temperature-scaled (each seed with its own per-fold temperature, then
averaged), per fold:
* single-seed mean: each seed scored at the frozen cutoffs, then the mean over seeds (the logged score);
* seed average: the seeds' probabilities averaged per row (or their log-probabilities: a normalised
  geometric mean), then scored once.
Δ is fold-paired (seed average - single-seed mean); negative = averaging helps. No fitting is involved.
The two ways of averaging are then compared fold by fold (log-probability - probability); the one that
is better in more folds is the averaging rule for the test predictions (DECISIONS #44).

Output (results/tables under the output root): seed_average.csv, seed_average_methods.csv. With
--first-id EN, the temperature-scaled seed averages are logged as experiments EN, EN+1, ... (for each
experiment in the order given: probability, then log-probability averaging; DECISIONS #47).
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
    ap = argparse.ArgumentParser(description="Seed-averaged predictions vs the single-seed mean.")
    ap.add_argument("exp_ids", nargs="+")
    ap.add_argument("--first-id", help="log the temperature-scaled seed averages as experiments, from this id on")
    ap.add_argument("--tag", default="", help="suffix of the output tables")
    args = ap.parse_args()
    train = add_next_event_target(load_train())
    examples = cutoff_examples(train, load_splits())
    targets = train.assign(prefix_len=train["event_index"] + 1)[KEYS + ["target"]]
    del train
    rows, versus = [], []
    for exp_id in args.exp_ids:
        logged = load_run(exp_id)["details"]
        for scaled in (False, True):
            per_seed = load_member(exp_id, scaled, examples, targets)
            single = evaluate(("m",), {"m": per_seed}, examples, None)[0]
            want = logged["calibrated_per_fold" if scaled else "cutoff_per_fold"]
            assert max(abs(single[k] - want[str(k)]) for k in single) < 1e-9, f"{exp_id}: single-seed mean differs from the log"
            avg = {}
            for method in METHODS:
                avg[method] = evaluate(("m",), {"m": {None: average_seeds(list(per_seed.values()), method)}}, examples, None)[0]
                d = paired_delta(single, avg[method])
                rows.append({"exp": exp_id, "temperature-scaled": scaled, "seeds": len(per_seed), "averaging": method,
                             "single-seed mean": np.mean(list(single.values())), "seed average": np.mean(list(avg[method].values())),
                             "Δ": d["delta"], "Δ std": d["delta_std"], "folds agreeing": f"{d['same_sign_folds']}/{d['n_folds']}",
                             **{f"Δ fold {k}": v for k, v in d["per_fold"].items()}})
                if args.first_id and scaled:
                    model = load_run(exp_id)["model"]
                    log_combination(next_id(args.first_id, sum(r["temperature-scaled"] for r in rows) - 1), "seed average",
                                    f"{model} {exp_id}, its {len(per_seed)} seeds temperature-scaled, then {method} averaging",
                                    {"exp": exp_id, "seeds": sorted(per_seed), "temperature": True, "averaging": method},
                                    avg[method], f"Δ vs the single-seed mean {d['delta']:+.4f} ± {d['delta_std']:.4f} "
                                    f"({d['same_sign_folds']}/{d['n_folds']} folds); table seed_average.csv",
                                    {"single_seed_mean_per_fold": single, "paired_delta_vs_single_seed_mean": d})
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
