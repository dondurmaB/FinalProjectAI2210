"""Run the spec's sanity-check baselines end to end and log them.

    python -m src.run_baselines --config configs/baselines.yaml

For each model: fit on the local training fold, score the validation fold (all rows and test-like
rows), refit on all training data, score the test set.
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

FEATURE_DESCRIPTIONS = {
    "uniform": "none",
    "transition_table": "current event_type",
    "template_logreg": "current row: 6 categoricals + raw numerics",
}


def build_model(name, params, categorical_cols, numeric_cols):
    if name == "uniform":
        return UniformModel()
    if name == "transition_table":
        return TransitionTableModel(**params)
    if name == "template_logreg":
        return make_template_logreg(categorical_cols, numeric_cols, **params)
    raise ValueError(f"Unknown model {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baselines.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(REPO_ROOT / args.config))
    np.random.seed(cfg["seed"])

    data = add_next_event_target(load_train())
    categorical_cols, numeric_cols = template_feature_columns(data)
    feature_cols = categorical_cols + numeric_cols

    vcfg = cfg["validation"]
    train_idx, val_idx = group_holdout_split(data, vcfg["val_fraction"], cfg["seed"])
    train_local, val_local = data.iloc[train_idx], data.iloc[val_idx]
    val_testlike = val_local[testlike_mask(val_local, *vcfg["testlike_prefix"])]
    print(f"train rows {len(train_local):,} | val rows {len(val_local):,} | "
          f"val test-like rows {len(val_testlike):,} | val sequences {val_local['sequence_id'].nunique():,}")

    if cfg["evaluate_on_test"]:
        test_labels = load_test_labels()
        test_last = test_last_rows(load_test(), test_labels)

    results = []
    for exp_id, mcfg in cfg["models"].items():
        model = build_model(mcfg["name"], mcfg["params"], categorical_cols, numeric_cols)
        model.fit(train_local[feature_cols], train_local["target"])
        classes = model_classes(model)
        val_ll = multiclass_logloss(val_local["target"], model.predict_proba(val_local[feature_cols]), classes)
        val_tl_ll = multiclass_logloss(val_testlike["target"], model.predict_proba(val_testlike[feature_cols]), classes)

        test_ll = ""
        if cfg["evaluate_on_test"]:
            model.fit(data[feature_cols], data["target"])
            test_ll = multiclass_logloss(test_labels["next_event"], model.predict_proba(test_last[feature_cols]),
                                         model_classes(model))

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
