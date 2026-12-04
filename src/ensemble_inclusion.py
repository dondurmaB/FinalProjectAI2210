"""Two decisions about the Transformer, made by rules that were fixed before the results were known.

    python -m src.ensemble_inclusion E146 --compare E113
        # -> results/tables/transformer_choice.csv, ensemble_inclusion.csv; logs E169

We trained two final Transformers: E113 (first round) and E146 (second round, with a wider search).
Choosing after looking at the scores makes it easy to fool oneself, so both rules were written down first
(DECISIONS #46 and #49), and this script only applies them.

Rule #49: which Transformer is scored on the test set?
    The one with the lower log loss on the inner-validation rows, as a mean over the 5 folds. Each model is
    measured the way it is used: every seed is temperature-scaled, then the seeds are log-averaged. The
    folds' scored cutoffs and the test set play no part in this choice.

Rule #46: does the second-round Transformer join the ensemble of LightGBM and the seed-averaged GRU?
    Only if it improves the score by more than luck could. Training the same Transformer with another random
    seed changes its score a little; the standard deviation over its 3 seeds is the "seed noise" of a fold.
    The Transformer joins if adding it lowers the cutoff log loss by more than the seed noise in at least
    4 of the 5 folds. Two folds from the result:

        fold   LightGBM + GRU   with E146   improvement   seed noise   passed?
        0      1.4258           1.4206      0.0052        0.0006       yes
        3      1.4359           1.4312      0.0047        0.0057       no: a gain, but smaller than the noise

The outcome: E146 is chosen (1.4314 against 1.4716 for E113) and it joins, with 4 of 5 folds passed. The
ensemble of all three models is E169, the final model (cross-validation log loss 1.4290).

At the end the script compares both outcomes with configs/final.yaml, which the test predictions are made
from, and stops with an error if they disagree. So a full rerun cannot silently change the final model.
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

EXP_ID = "E169"  # the three-model ensemble is logged under this id
RULE = "log-probability"  # seed averaging (#44) and the ensemble's combination (#47)


def inner_logloss(member: dict) -> dict:
    """{fold: log loss on that fold's inner-validation rows} of a seed-averaged member.

    The log loss of one row is -log(probability the model gave to the event that really happened): 0.5
    costs 0.69, 0.1 costs 2.30. The score of a fold is the mean over its rows.
    """
    inner = member[None][1]  # a seed average is stored under the seed None; [1] is its inner-validation frame
    # Row i, column y[i]: pick the probability of the true event from each row of the [rows, 14] table.
    p = inner[EVENTS].to_numpy()[np.arange(len(inner)), inner["y"].to_numpy()]
    # The clip avoids log(0), which is minus infinity.
    return {int(k): float(v) for k, v in pd.Series(-np.log(np.clip(p, EPS, 1.0))).groupby(inner["fold"].to_numpy()).mean().items()}


def main():
    """Apply rule #49, then rule #46, log the three-model ensemble and check configs/final.yaml."""
    ap = argparse.ArgumentParser()
    ap.add_argument("transformer", help="the second-round Transformer final, e.g. E146")
    ap.add_argument("--compare", required=True, help="the round-1 Transformer final, e.g. E113 (rule #49)")
    args = ap.parse_args()

    # 1. The frozen validation examples, the true next events and the saved predictions of the models.
    #    True = temperature-scaled; with RULE the 3 seeds come back as one averaged prediction.
    train = add_next_event_target(load_train())
    examples = cutoff_examples(train, load_splits())
    targets = train.assign(prefix_len=train["event_index"] + 1)[KEYS + ["target"]]
    del train  # the full table is large and no longer needed
    members = {"LightGBM": load_member("E056", False, examples, targets),
               "GRU": load_member("E082", True, examples, targets, RULE),
               "Transformer": load_member(args.transformer, True, examples, targets, RULE)}

    # 2. Rule #49: the Transformer with the lower mean inner-validation loss is the one scored on the test set.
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

    # 3. Rule #46: the cutoff scores per fold without the Transformer (base) and with it (plus). The weights
    #    are fitted on the inner-validation rows, so the cutoffs are only scored.
    base, _ = evaluate(("LightGBM", "GRU"), members, examples, RULE)
    plus, weights = evaluate(("LightGBM", "GRU", "Transformer"), members, examples, RULE)
    # The seed noise: in each fold, the standard deviation of the Transformer's own score over its seeds.
    per_seed = load_run(args.transformer)["details"]["per_seed"]
    noise = {k: float(np.std([per_seed[s]["calibrated_per_fold"][str(k)] for s in per_seed], ddof=1)) for k in base}
    d = paired_delta(base, plus)
    # d["per_fold"] is plus - base, so an improvement is negative; the minus sign turns it into a gain.
    passed = {k: -d["per_fold"][k] > noise[k] for k in base}
    joins = sum(passed.values()) >= 4

    # 4. Write the table and log the three-model ensemble, whatever the outcome of the rule.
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

    # 5. configs/final.yaml must record the same two outcomes; otherwise stop with an error.
    with open(REPO_ROOT / "configs" / "final.yaml") as f:
        final = yaml.safe_load(f)
    if final["families"]["Transformer"]["exp"] != chosen:
        raise SystemExit(f"configs/final.yaml's Transformer family disagrees with rule #49 ({chosen})")
    if ("Transformer" in final["ensemble"]["members"]) != joins:
        raise SystemExit(f"configs/final.yaml's ensemble {final['ensemble']['members']} disagrees with the inclusion rule")


if __name__ == "__main__":
    main()
