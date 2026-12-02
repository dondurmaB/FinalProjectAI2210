#!/usr/bin/env bash
# Regenerate every reported result from the raw CSVs, stopping at the first error.
#   ./run_all.sh                  all stages in order (see STAGES)
#   ./run_all.sh validation       one or more named stages
#   ./run_all.sh final            only the final models, the test predictions and the test score (FINAL)
# Expects the Python environment from requirements.txt to be active.
set -euo pipefail
cd "$(dirname "$0")"
STAGES=(checksums tests eda validation lightgbm lgbm_search lgbm_tuning lgbm_predictions
        gru_search gru_final gru_ablations generator transformer_search transformer_final transformer_ablations
        transformer_search2 transformer_final2 generation_eval generation_stress
        seed_average ensemble ensemble_check ensemble_inclusion error_analysis test_predictions test_score baselines report_tables
        presentation_figures)
FINAL=(checksums tests lgbm_predictions gru_final transformer_final2 test_predictions test_score baselines)
# On the cluster both are a chain of jobs (python3 jobs/run_all_chain.py --mode full|final), CPU stages on ws-ia and
# GPU stages on gpu; each stage reads only what earlier stages saved.

run_notebook() {  # executed copies go to $EVENTFLOW_OUTPUT_DIR/notebooks if set (cluster), else in place
    if [ -n "${EVENTFLOW_OUTPUT_DIR:-}" ]; then
        mkdir -p "$EVENTFLOW_OUTPUT_DIR/notebooks"
        jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
            --output-dir "$EVENTFLOW_OUTPUT_DIR/notebooks" "notebooks/$1.ipynb"
    else
        jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "notebooks/$1.ipynb"
    fi
}
stage_checksums() {
    if command -v sha256sum >/dev/null; then (cd data && sha256sum -c CHECKSUMS.sha256)
    else (cd data && shasum -a 256 -c CHECKSUMS.sha256); fi
}
stage_tests()      { python -m pytest -q tests; }
stage_eda()        { run_notebook 01_eda; }
stage_validation() { run_notebook 02_validation; }
stage_lightgbm()   { run_notebook 03_lightgbm; }
stage_lgbm_search() {  # sequential here; on the cluster jobs/03b_lgbm_search.sbatch runs the trials as an array
    for trial in $(seq 0 23); do python -m src.tune_lgbm --trial "$trial"; done
}
stage_lgbm_tuning() { run_notebook 03b_lightgbm_tuning; }
stage_lgbm_predictions() { python -m src.refit_lgbm; }  # E056's cutoff + inner-validation predictions, fold boosters
stage_gru_search() {  # needs a GPU; on the cluster: jobs/04_gru_search.sbatch
    python -m src.train_seq --config configs/gru.yaml $(for i in $(seq 0 23); do printf -- '--trial %d ' "$i"; done)
}
stage_gru_final() {  # E082, 5 folds x 3 seeds (~26 GPU-minutes); saves its predictions and fold models
    python -m src.train_seq --config configs/gru.yaml --run E082 --save-models
}
stage_gru_ablations() {  # E083-E088 (~1.3 GPU-hours)
    python -m src.train_seq --config configs/gru.yaml $(printf -- '--run E%03d ' $(seq 83 88))
}
stage_transformer_search() {  # needs a GPU; on the cluster: jobs/05_transformer_search.sbatch
    python -m src.train_seq --config configs/transformer.yaml $(for i in $(seq 0 23); do printf -- '--trial %d ' "$i"; done)
}
stage_transformer_final() {  # E113, 5 folds x 3 seeds (~1.3 GPU-hours); saves its predictions and fold models
    python -m src.train_seq --config configs/transformer.yaml --run E113 --save-models
}
stage_transformer_ablations() {  # E114-E119 (~2.5 GPU-hours)
    python -m src.train_seq --config configs/transformer.yaml $(printf -- '--run E%03d ' $(seq 114 119))
}
stage_transformer_search2() {  # second round, DECISIONS #46 (E122-E145, fold 0)
    python -m src.train_seq --config configs/transformer_round2.yaml $(for i in $(seq 0 23); do printf -- '--trial %d ' "$i"; done)
}
stage_transformer_final2() { python -m src.train_seq --config configs/transformer_round2.yaml --run E146 --save-models; }
stage_generator() { python -m src.train_seq --config configs/generator.yaml --run E120 --run E121; }  # fold 0, saved
stage_generation_eval() { python -m src.generate --fold 0 --run E120 --run E121 --sweep E120; }
stage_generation_stress() { python -m src.generate --fold 0 --stress E120; }  # 100-event rollouts (GENERATION_NOTES.md)
stage_error_analysis() { run_notebook 06_error_analysis; }  # E056, E082, E146 predictions; E148 and E169 records
stage_seed_average() {  # logs E147-E150, and E170-E171 for the second-round Transformer
    python -m src.seed_average E082 E113 --first-id E147
    python -m src.seed_average E146 --first-id E170 --tag round2
}
# Note: the `ensemble` stage below still uses the round-1 Transformer E113 on purpose (E151-E166 were run
# before E146 existed). The final ensemble is E169, made by the `ensemble_inclusion` stage (DECISIONS #47-#51).
stage_ensemble() {  # per-seed members, then seed-averaged members (DECISIONS #44)
    python -m src.ensemble --member LightGBM=E056 --member GRU=E082:T --member Transformer=E113:T --first-id E151
    python -m src.ensemble --member LightGBM=E056 --member GRU=E082:T:logavg --member Transformer=E113:T:logavg \
        --tag seedavg --first-id E159  # logs E151-E166
}
stage_ensemble_check() { python -m src.ensemble_check; }  # temperatures and weights on separate inner halves; E167-E168
stage_ensemble_inclusion() { python -m src.ensemble_inclusion E146 --compare E113; }  # rules #49 and #46; E169
stage_test_predictions() { python -m src.predict_test; }  # saved fold models -> test predictions; reads no labels
stage_test_score() { python -m src.test_score; }  # the only stage that reads the test labels, once
stage_baselines() { python -m src.run_baselines --config configs/baselines.yaml; }  # the spec's test-set baselines, E001-E003
stage_report_tables() { python -m src.report_tables; }  # tables and figures from everything above
stage_presentation_figures() { python -m src.presentation_figures; }  # slide figures from the same records

if [ $# -eq 0 ]; then set -- "${STAGES[@]}"; elif [ "$*" = final ]; then set -- "${FINAL[@]}"; fi
for stage in "$@"; do
    echo "=== $stage ($(date '+%F %T'))"
    "stage_$stage"
done
echo "=== done ($(date '+%F %T'))"
