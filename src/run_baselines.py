"""Run the three reference baselines of the project brief end to end and log them (E001-E003).

    python -m src.run_baselines --config configs/baselines.yaml

A baseline is a simple model that shows what a score means. A log loss of 1.44 says little on its own; it
says more next to these three (the models themselves are in src/models/baselines.py):

    experiment  model                         what it looks at             test log loss
    E002        uniform                       nothing                      2.639 (= ln 14)
    E003        transition table              the current event type       1.807
    E001        template logistic regression  the current row only         1.753

Every step down the table adds information, and the loss falls. None of the three sees the history before
the current row, which is what LightGBM and the sequence models add.

They are also a sanity check of our own code: the brief gives approximate scores for these models, so if
ours were far away, the data loading or the scoring would be wrong.

For each model:
1. fit on the local training part (80% of the systems);
2. score the held-out 20% of the systems, on all rows and on test-like rows only;
3. fit again on all training data, and score the test set.

Two things differ from the rest of the project. The validation is the course template's single 20%
holdout, not our 5 folds (src/validation.py). And the test labels are read here, because the brief asks
for the test scores of these fixed models; nothing is tuned on them. The final models are scored on the
test set only by src/test_score.py.
"""
import argparse

import numpy as np
import pandas as pd
import yaml

from src.data import OUTPUT_ROOT, REPO_ROOT, add_next_event_target, load_test, load_test_labels, load_train, test_last_rows
from src.evaluation import multiclass_logloss
from src.experiment_log import log_experiment
from src.features import template_feature_columns
from src.models.baselines import TransitionTableModel, UniformModel, make_template_logreg, model_classes
from src.validation import group_holdout_split, testlike_mask

# What each model uses as input, in words, for the `features` column of the experiment log.
FEATURE_DESCRIPTIONS = {
    "uniform": "none",
    "transition_table": "current event_type",
    "template_logreg": "current row: 6 categoricals + raw numerics",
}


def build_model(name, params, categorical_cols, numeric_cols):
    """A new, unfitted baseline model, chosen by its name in the config file.

    params: the model's settings from the config, e.g. {"alpha": 1.0} for the transition table.
    The column lists are used only by the logistic regression, which treats categories and numbers
    differently.
    """
    if name == "uniform":
        return UniformModel()
    if name == "transition_table":
        return TransitionTableModel(**params)
    if name == "template_logreg":
        return make_template_logreg(categorical_cols, numeric_cols, **params)
    raise ValueError(f"Unknown model {name}")


def main():
    """Fit, score and log every model of the config file, then save results/tables/baselines.csv."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baselines.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(REPO_ROOT / args.config))
    np.random.seed(cfg["seed"])

    # One row per event with a known next event. The features are those of the course template.
    data = add_next_event_target(load_train())
    categorical_cols, numeric_cols = template_feature_columns(data)
    feature_cols = categorical_cols + numeric_cols

    # Hold out whole systems, so that no system is in both parts. "Test-like" rows are those with 90-250
    # observed events: the test histories are long too, and a long history is a different task from a short one.
    vcfg = cfg["validation"]
    train_idx, val_idx = group_holdout_split(data, vcfg["val_fraction"], cfg["seed"])
    train_local, val_local = data.iloc[train_idx], data.iloc[val_idx]
    val_testlike = val_local[testlike_mask(val_local, *vcfg["testlike_prefix"])]
    print(f"train rows {len(train_local):,} | val rows {len(val_local):,} | "
          f"val test-like rows {len(val_testlike):,} | val sequences {val_local['sequence_id'].nunique():,}")

    if cfg["evaluate_on_test"]:
        test_labels = load_test_labels()
        # Each test history stops just before the event to predict, so only its last row is used as input.
        test_last = test_last_rows(load_test(), test_labels)

    results = []
    for exp_id, mcfg in cfg["models"].items():
        # 1. Fit on the training part only.
        model = build_model(mcfg["name"], mcfg["params"], categorical_cols, numeric_cols)
        model.fit(train_local[feature_cols], train_local["target"])

        # 2. Score the held-out systems. `classes` gives the order of the probability columns.
        classes = model_classes(model)
        val_ll = multiclass_logloss(val_local["target"], model.predict_proba(val_local[feature_cols]), classes)
        val_tl_ll = multiclass_logloss(val_testlike["target"], model.predict_proba(val_testlike[feature_cols]), classes)

        # 3. Fit again, now on all training systems (more data), and score the test set. An empty string means
        #    "not scored" in the log.
        test_ll = ""
        if cfg["evaluate_on_test"]:
            model.fit(data[feature_cols], data["target"])
            test_ll = multiclass_logloss(test_labels["next_event"], model.predict_proba(test_last[feature_cols]),
                                         model_classes(model))

        # Print the scores and record the experiment.
        test_str = f"{test_ll:.4f}" if test_ll != "" else "-"
        print(f"{exp_id} {mcfg['name']:<17} val {val_ll:.4f} | val test-like {val_tl_ll:.4f} | test {test_str}")
        lo, hi = vcfg["testlike_prefix"]
        log_experiment({
            "exp_id": exp_id,
            "model": mcfg["name"],
            "features": FEATURE_DESCRIPTIONS[mcfg["name"]],
            "validation": f"{vcfg['scheme']} {vcfg['val_fraction']:.0%} seqs, seed {cfg['seed']}; test-like = prefix {lo}-{hi}",
            "hyperparameters": mcfg["params"],
            "val_logloss": val_ll,
            "val_logloss_testlike": val_tl_ll,
            "test_logloss": test_ll,
            "notes": "spec sanity-check baseline; test scored by design",
        })
        results.append({"exp_id": exp_id, "model": mcfg["name"], "val_logloss": val_ll,
                        "val_logloss_testlike": val_tl_ll, "test_logloss": test_ll})

    tables_dir = OUTPUT_ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).round(4).to_csv(tables_dir / "baselines.csv", index=False)


if __name__ == "__main__":
    main()
