"""The two Transformer rules, fixed before E146's results: which Transformer is test-scored (DECISIONS #49)
and whether the second-round Transformer joins the final ensemble (#46).

    python -m src.ensemble_inclusion E146 --compare E113
        # -> results/tables/transformer_choice.csv, ensemble_inclusion.csv; logs E169

Choice (#49): the Transformer with the lower 5-fold inner-validation log loss, computed as it is used
(per-seed temperatures, seeds log-averaged, log loss on each fold's inner rows, mean over folds).

The final ensemble is LightGBM + seed-averaged GRU (#47). The Transformer (seed-averaged) joins only if
adding it lowers the cutoff log loss by more than the seed noise in at least 4 of 5 folds; the seed noise
of fold k is the std of the Transformer's temperature-scaled cutoff score over its 3 seeds in that fold.
Both outcomes must agree with configs/final.yaml (the Transformer family's experiment, the ensemble's
members), so the full run cannot silently change the final model.
"""
import argparse

import numpy as np
import pandas as pd
import yaml

from src.data import REPO_ROOT, add_next_event_target, load_train
from src.ensemble import EPS, KEYS, TABLES, evaluate, load_member, log_combination
from src.features import EVENTS
from src.evaluation import paired_delta
from src.experiment_log import load_run
from src.validation import cutoff_examples, load_splits

EXP_ID = "E169"
RULE = "log-probability"  # seed averaging (#44) and the ensemble's combination (#47)


def inner_logloss(member: dict) -> dict:
    """{fold: log loss on that fold's inner-validation rows} of a seed-averaged member."""
    inner = member[None][1]
    p = inner[EVENTS].to_numpy()[np.arange(len(inner)), inner["y"].to_numpy()]
    return {int(k): float(v) for k, v in pd.Series(-np.log(np.clip(p, EPS, 1.0))).groupby(inner["fold"].to_numpy()).mean().items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("transformer", help="the second-round Transformer final, e.g. E146")
    ap.add_argument("--compare", required=True, help="the round-1 Transformer final, e.g. E113 (rule #49)")
    args = ap.parse_args()
    train = add_next_event_target(load_train())
    examples = cutoff_examples(train, load_splits())
    targets = train.assign(prefix_len=train["event_index"] + 1)[KEYS + ["target"]]
    del train
    members = {"LightGBM": load_member("E056", False, examples, targets),
               "GRU": load_member("E082", True, examples, targets, RULE),
               "Transformer": load_member(args.transformer, True, examples, targets, RULE)}
    first = load_member(args.compare, True, examples, targets, RULE)
    inner = {args.compare: inner_logloss(first), args.transformer: inner_logloss(members["Transformer"])}
    chosen = min(inner, key=lambda e: np.mean(list(inner[e].values())))
    d_inner = paired_delta(inner[args.compare], inner[args.transformer])
    choice = pd.DataFrame(inner)
    choice.index.name = "fold"
    TABLES.mkdir(parents=True, exist_ok=True)
    choice.to_csv(TABLES / "transformer_choice.csv")
    print(choice.to_string(float_format="{:.5f}".format))
    print(f"rule #49: {chosen} is the test-scored Transformer (inner-validation {args.transformer} - {args.compare}: "
          f"{d_inner['delta']:+.5f} ± {d_inner['delta_std']:.5f}, {d_inner['same_sign_folds']}/5 folds)")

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
                    {"lightgbm_gru_per_fold": base, "paired_delta": d, "seed_noise": noise, "joins": joins, "weights": weights,
                     "transformer_choice_rule_49": {"inner_logloss_per_fold": inner, "chosen": chosen, "paired_delta": d_inner}})
    with open(REPO_ROOT / "configs" / "final.yaml") as f:
        final = yaml.safe_load(f)
    if final["families"]["Transformer"]["exp"] != chosen:
        raise SystemExit(f"configs/final.yaml's Transformer family disagrees with rule #49 ({chosen})")
    if ("Transformer" in final["ensemble"]["members"]) != joins:
        raise SystemExit(f"configs/final.yaml's ensemble {final['ensemble']['members']} disagrees with the inclusion rule")


if __name__ == "__main__":
    main()
