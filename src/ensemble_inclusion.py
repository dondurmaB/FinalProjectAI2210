"""The pre-registered inclusion rule for the second-round Transformer (DECISIONS #46).

    python -m src.ensemble_inclusion E146     # -> results/tables/ensemble_inclusion.csv; logs E169

The final ensemble is LightGBM + seed-averaged GRU (#47). The Transformer (seed-averaged) joins only if
adding it lowers the cutoff log loss by more than the seed noise in at least 4 of 5 folds; the seed noise
of fold k is the std of the Transformer's temperature-scaled cutoff score over its 3 seeds in that fold.
The outcome must agree with configs/final.yaml's ensemble, so the full run cannot silently change the
final model.
"""
import argparse

import numpy as np
import pandas as pd
import yaml

from src.data import REPO_ROOT, add_next_event_target, load_train
from src.ensemble import KEYS, TABLES, evaluate, load_member, log_combination
from src.evaluation import paired_delta
from src.experiment_log import load_run
from src.validation import cutoff_examples, load_splits

EXP_ID = "E169"
RULE = "log-probability"  # seed averaging (#44) and the ensemble's combination (#47)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("transformer", help="the second-round Transformer final, e.g. E146")
    args = ap.parse_args()
    train = add_next_event_target(load_train())
    examples = cutoff_examples(train, load_splits())
    targets = train.assign(prefix_len=train["event_index"] + 1)[KEYS + ["target"]]
    del train
    members = {"LightGBM": load_member("E056", False, examples, targets),
               "GRU": load_member("E082", True, examples, targets, RULE),
               "Transformer": load_member(args.transformer, True, examples, targets, RULE)}
    base, _ = evaluate(("LightGBM", "GRU"), members, examples, RULE)
    plus, weights = evaluate(("LightGBM", "GRU", "Transformer"), members, examples, RULE)
    per_seed = load_run(args.transformer)["details"]["per_seed"]
    noise = {k: float(np.std([per_seed[s]["calibrated_per_fold"][str(k)] for s in per_seed], ddof=1)) for k in base}
    d = paired_delta(base, plus)
    passed = {k: -d["per_fold"][k] > noise[k] for k in base}
    joins = sum(passed.values()) >= 4
    table = pd.DataFrame({"LightGBM + GRU": base, f"+ Transformer {args.transformer}": plus, "Δ": d["per_fold"],
                          "seed noise": noise, "improves by more than the noise": passed})
    table.index.name = "fold"
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / "ensemble_inclusion.csv")
    print(table.to_string(float_format="{:.5f}".format))
    print(f"{args.transformer} {'joins' if joins else 'does not join'} the final ensemble "
          f"({sum(passed.values())}/5 folds beyond the seed noise; Δ {d['delta']:+.5f} ± {d['delta_std']:.5f})")
    log_combination(EXP_ID, "ensemble", f"LightGBM E056 + GRU E082 + Transformer {args.transformer} (sequence models "
                    f"temperature-scaled, seeds log-averaged), {RULE}",
                    {"members": {"LightGBM": "E056", "GRU": "E082", "Transformer": args.transformer}, "combination": RULE},
                    plus, f"inclusion rule #46: Δ vs LightGBM + GRU {d['delta']:+.5f} ± {d['delta_std']:.5f}, "
                    f"{sum(passed.values())}/5 folds beyond the seed noise: {'joins' if joins else 'does not join'}",
                    {"lightgbm_gru_per_fold": base, "paired_delta": d, "seed_noise": noise, "joins": joins, "weights": weights})
    with open(REPO_ROOT / "configs" / "final.yaml") as f:
        chosen = yaml.safe_load(f)["ensemble"]["members"]
    if ("Transformer" in chosen) != joins:
        raise SystemExit(f"configs/final.yaml's ensemble {chosen} disagrees with the inclusion rule")


if __name__ == "__main__":
    main()
