"""Refit the final LightGBM (E056) and save its predictions, which the original run did not keep.

    python -m src.refit_lgbm      # -> results/predictions/E056.parquet and E056_inner.parquet under the output root,
                                  #    and the 5 fold boosters, models/E056_fold<k>.txt

E056 was trained in notebooks/03b_lightgbm_tuning.ipynb, which logged its scores but saved neither the
models nor the predictions. Later steps need both: the ensemble (src/ensemble.py) combines predictions,
and the test predictions (src/predict_test.py) need the models. So this script trains the same model again.

How we know it is the same model: nothing is chosen here. The hyperparameters are read from E056's run
record (experiments/runs/E056.json), and the features, frozen folds, inner split and seeds are the same.
The script prints the new per-fold cutoff scores next to the logged ones; the differences should be
practically zero. Nothing is logged.

What is saved:

* E056.parquet: the predictions at the frozen cutoffs of each scored fold.
* E056_inner.parquet: the predictions on each fold's inner-validation rows (prefix 90-220 of the inner 10%
  of the training-fold systems). Ensemble weights can be fitted on them without touching fold k.
* E056_fold<k>.txt: the trained model ("booster") of fold k, cut at its best iteration.

Both prediction files are uncalibrated (no temperature scaling), as E056 is reported (DECISIONS #22).
Also used by notebooks/06_error_analysis.ipynb (GRU vs LightGBM).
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
    """Train E056 again from its run record, compare it with the logged scores, and save its outputs."""
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # NaN arithmetic at sequence starts is intended

    # 1. The hyperparameters of E056: the searched ones plus its learning rate. All other parameters are the
    #    defaults, which lgbm_fit_predict fills in.
    run = load_run(EXP_ID)
    hp = run["hyperparameters"]
    params = {**{k: hp[k] for k in SEARCH_SPACE}, "learning_rate": hp["learning_rate"]}  # as in notebook 03b

    # 2. The same cross-validation as the original run, but this time keep the outputs: `inner` collects the
    #    inner-validation predictions of every fold, and save_models writes each fold's booster to disk.
    table = feature_table(load_train())
    cols = group_columns(table.columns, FEATURE_GROUPS)
    inner = []
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    res = run_cv(lgbm_fit_predict(cols, CATEGORICAL_FEATURES, params=params, early_stopping_rounds=hp["early_stopping_rounds"],
                                  inner_preds=inner, save_models=MODEL_DIR / EXP_ID),
                 table, load_splits(), all_positions=False)

    # 3. Check against the original run. JSON stores the fold numbers as text, so turn them back into ints.
    logged = {int(k): v for k, v in run["details"]["cutoff_per_fold"].items()}
    check = pd.DataFrame({"logged": logged, "refit": res["cutoff"]["per_fold"]})
    check["difference"] = check["refit"] - check["logged"]
    print(check.to_string(float_format="{:.6f}".format))

    # 4. Save the predictions.
    out = OUTPUT_ROOT / "results" / "predictions" / f"{EXP_ID}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    res["pred"].to_parquet(out, index=False)
    inner = pd.concat(inner, ignore_index=True)
    inner.to_parquet(out.with_name(f"{EXP_ID}_inner.parquet"), index=False)
    print(f"{EXP_ID} refit: cutoffs {res['cutoff']['mean']:.4f}, {len(inner):,} inner-validation rows | "
          f"{res['seconds'] / 60:.0f} min -> {out.parent}")


if __name__ == "__main__":
    main()
