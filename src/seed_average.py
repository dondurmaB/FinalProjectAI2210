"""Seed averaging of the sequence-model finals: does averaging the 3 seeds' predictions beat one seed?

    python -m src.seed_average E082 E113

For each experiment, raw and temperature-scaled (each seed with its own per-fold temperature, then
averaged), per fold:
* single-seed mean: each seed scored at the frozen cutoffs, then the mean over seeds (the logged score);
* seed average: the seeds' probabilities averaged per row, then scored once.
Δ is fold-paired (seed average - single-seed mean); negative = averaging helps. No fitting is involved.

Output (results/tables under the output root): seed_average.csv.
"""
import argparse

import numpy as np
import pandas as pd

from src.data import add_next_event_target, load_train
from src.ensemble import KEYS, TABLES, average_seeds, evaluate, load_member
from src.evaluation import paired_delta
from src.experiment_log import load_run
from src.validation import cutoff_examples, load_splits


def main():
    ap = argparse.ArgumentParser(description="Seed-averaged predictions vs the single-seed mean.")
    ap.add_argument("exp_ids", nargs="+")
    args = ap.parse_args()
    train = add_next_event_target(load_train())
    examples = cutoff_examples(train, load_splits())
    targets = train.assign(prefix_len=train["event_index"] + 1)[KEYS + ["target"]]
    del train
    rows = []
    for exp_id in args.exp_ids:
        logged = load_run(exp_id)["details"]
        for scaled in (False, True):
            per_seed = load_member(exp_id, scaled, examples, targets)
            single = evaluate(("m",), {"m": per_seed}, examples, None)[0]
            want = logged["calibrated_per_fold" if scaled else "cutoff_per_fold"]
            assert max(abs(single[k] - want[str(k)]) for k in single) < 1e-9, f"{exp_id}: single-seed mean differs from the log"
            avg = evaluate(("m",), {"m": {None: average_seeds(list(per_seed.values()))}}, examples, None)[0]
            d = paired_delta(single, avg)
            rows.append({"exp": exp_id, "temperature-scaled": scaled, "seeds": len(per_seed),
                         "single-seed mean": np.mean(list(single.values())), "seed average": np.mean(list(avg.values())),
                         "Δ": d["delta"], "Δ std": d["delta_std"], "folds agreeing": f"{d['same_sign_folds']}/{d['n_folds']}",
                         **{f"Δ fold {k}": v for k, v in d["per_fold"].items()}})
    table = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / "seed_average.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        print(table)


if __name__ == "__main__":
    main()
