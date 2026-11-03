"""Refit the final LightGBM (E056) and save its predictions, which the original run did not keep.

    python -m src.refit_lgbm      # -> results/predictions/E056.parquet and E056_inner.parquet under the output root,
                                  #    and the 5 fold boosters, models/E056_fold<k>.txt

E056.parquet: the frozen cutoffs of each scored fold. E056_inner.parquet: each fold's inner-validation
rows (prefix 90-220 of the inner 10% of training-fold systems), on which ensemble weights can be fitted
without touching fold k. Both are uncalibrated, as E056 is reported.

Same features, frozen folds, inner split, seeds and hyperparameters as E056 (read from its run record).
The refit's per-fold cutoff scores are printed next to the logged ones, so the saved predictions are
known to be E056's. Nothing is logged. Used by notebooks/06_error_analysis.ipynb (GRU vs LightGBM).
"""
import warnings

import pandas as pd

from src.data import OUTPUT_ROOT, load_train
from src.evaluation import run_cv
from src.experiment_log import load_run
from src.features import CATEGORICAL_FEATURES, FEATURE_GROUPS, feature_table, group_columns
from src.models.lgbm import lgbm_fit_predict
from src.tune_lgbm import SEARCH_SPACE
from src.validation import load_splits

EXP_ID = "E056"
MODEL_DIR = OUTPUT_ROOT / "models"  # as in src.train_seq


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # NaN arithmetic at sequence starts is intended
    run = load_run(EXP_ID)
    hp = run["hyperparameters"]
    params = {**{k: hp[k] for k in SEARCH_SPACE}, "learning_rate": hp["learning_rate"]}  # as in notebook 03b
    table = feature_table(load_train())
    cols = group_columns(table.columns, FEATURE_GROUPS)
    inner = []
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    res = run_cv(lgbm_fit_predict(cols, CATEGORICAL_FEATURES, params=params, early_stopping_rounds=hp["early_stopping_rounds"],
                                  inner_preds=inner, save_models=MODEL_DIR / EXP_ID),
                 table, load_splits(), all_positions=False)
    logged = {int(k): v for k, v in run["details"]["cutoff_per_fold"].items()}
    check = pd.DataFrame({"logged": logged, "refit": res["cutoff"]["per_fold"]})
    check["difference"] = check["refit"] - check["logged"]
    print(check.to_string(float_format="{:.6f}".format))
    out = OUTPUT_ROOT / "results" / "predictions" / f"{EXP_ID}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    res["pred"].to_parquet(out, index=False)
    inner = pd.concat(inner, ignore_index=True)
    inner.to_parquet(out.with_name(f"{EXP_ID}_inner.parquet"), index=False)
    print(f"{EXP_ID} refit: cutoffs {res['cutoff']['mean']:.4f}, {len(inner):,} inner-validation rows | "
          f"{res['seconds'] / 60:.0f} min -> {out.parent}")


if __name__ == "__main__":
    main()
