# Code tour

How the data flows from the three CSVs to the test score, and what every module and notebook does.
Stage names are those of `run_all.sh`; E-numbers are rows of `experiments/experiment_log.csv`, each
with a full record in `experiments/runs/<id>.json`.

## The flow in one picture

```
data/eventflow_train.csv ──► 01_eda (findings, figures)
        │
        ▼
02_validation ──► data/splits/folds_cutoffs.csv  (5 grouped folds, 5 frozen test-like cutoffs per system)
        │                         │
        │                         ├──► every model is scored on exactly these cutoffs
        ▼                         │    (src/evaluation.score_cutoff_predictions)
src/features.py ──► 03_lightgbm, 03b_lightgbm_tuning, src/tune_lgbm.py ──► LightGBM E056
        │                                                                     │ src/refit_lgbm.py
src/seq_data.py ──► src/train_seq.py (+ src/models/gru.py, transformer.py) ──► GRU E082, Transformer E146
        │                                                                     │ (per-fold, per-seed models,
        │                                                                     │  temperatures, predictions)
        │           src/seed_average.py, src/ensemble.py, ensemble_check.py, ensemble_inclusion.py
        │                     (seed averaging, ensemble weights on inner-validation rows only)
        │                                                                     │
        │                                         configs/final.yaml ──► src/predict_test.py
        │                                                                     │  (reads data/eventflow_test.csv)
        │                                                                     ▼
        │                                                     src/test_score.py (reads the test labels, once)
        │                                                                     │
        └──► src/models/generator.py, src/generate.py, src/generation_eval.py (generator branch, fold 0)
                                                                              ▼
                                         src/report_tables.py ──► results/tables/report_*, figures/report_*
```

## Run modes

| Command | What runs | Where |
|---|---|---|
| `./run_all.sh` | every stage of `STAGES`, in order, in one process | anywhere (GPU needed for the sequence models in reasonable time) |
| `./run_all.sh <stage> …` | the named stages only | anywhere |
| `./run_all.sh final` | `FINAL`: checksums, tests, `lgbm_predictions`, `gru_final`, `transformer_final2`, `test_predictions`, `test_score`, `baselines` | anywhere |
| `python3 jobs/run_all_chain.py --mode full` | all stages as a chain of Slurm jobs linked by `afterok` (CPU stages on ws-ia, GPU stages on gpu): about 10 GPU-hours, 118 CPU-hours, 11.5 h | Slurm cluster, from an empty `outputs/` |
| `python3 jobs/run_all_chain.py --mode final` | the `FINAL` stages as 4 jobs: about 1.4 GPU-hours, 19 CPU-hours, 2 h | Slurm cluster, from an empty `outputs/` |

Options of the chain: `--dry-run` (print the plan only), `--from <job>` (resume after a failure),
`--gpu-exclude <nodes>`, `--after <job ids>`. Cluster jobs write every output to the git-ignored
`outputs/` (`EVENTFLOW_OUTPUT_DIR`, set by `jobs/env.sh`, which also builds `.venv` from
`requirements.txt` on first use). Code reads outputs there first, then the tracked copies.

## Stages in order, and where each experiment id is created

| Stage | Code | Creates | Reads |
|---|---|---|---|
| `checksums` | `sha256sum -c data/CHECKSUMS.sha256` | – | the CSVs |
| `tests` | `pytest tests` | – | synthetic data |
| `eda` | `notebooks/01_eda.ipynb` | `eda_summary.json`, `eda_*.png` | train, test inputs |
| `validation` | `notebooks/02_validation.ipynb` | `folds_cutoffs.csv`; **E004–E012** (baselines on the frozen folds, training-position and cutoff checks) | train, test prefix lengths |
| `lightgbm` | `notebooks/03_lightgbm.ipynb` | **E013–E031** (defaults, 25%-row feature ablations, E014 full rows, E031 prefix ≥ 30), `lgbm_ablation_*.csv`, `lgbm_group_gain.png` | train, folds |
| `lgbm_search` | `src/tune_lgbm.py --trial k` (cluster: an array job) | **E032–E055** run JSONs (24 trials) | train, folds |
| `lgbm_tuning` | `notebooks/03b_lightgbm_tuning.ipynb` | E032–E055 log rows, **E056** (final LightGBM), **E057** (with temperature), `lgbm_search.csv`, `lgbm_calibration.*` | the trial JSONs |
| `lgbm_predictions` | `src/refit_lgbm.py` | E056's cutoff and inner predictions, 5 fold boosters (nothing logged) | E056's run record |
| `gru_search` | `src/train_seq.py --config configs/gru.yaml --trial k` | **E058–E081** (fold 0) | train, folds |
| `gru_final` | `train_seq --run E082 --save-models` | **E082** (5 folds × 3 seeds), models, predictions | `configs/gru.yaml` |
| `gru_ablations` | `train_seq --run E083 … E088` | **E083–E088** | |
| `generator` | `train_seq --config configs/generator.yaml` | **E120** (8-component gap mixture), **E121** (single log-normal), fold 0, saved models | |
| `transformer_search` | `train_seq --config configs/transformer.yaml --trial k` | **E089–E112** (fold 0) | |
| `transformer_final` | `train_seq --run E113 --save-models` | **E113** | |
| `transformer_ablations` | `train_seq --run E114 … E119` | **E114–E119** | |
| `transformer_search2` | `train_seq --config configs/transformer_round2.yaml --trial k` | **E122–E145** (fold 0) | |
| `transformer_final2` | `train_seq --run E146 --save-models` | **E146** | |
| `generation_eval` | `src/generate.py --run E120 --run E121 --sweep E120` | `generation_diagnostics_fold0.csv`, examples, event-head table | generator models |
| `generation_stress` | `src/generate.py --stress E120` | `generation_stress_*` (100-event rollouts) | |
| `seed_average` | `src/seed_average.py` | **E147–E150** (E082, E113), **E170–E171** (E146) | saved predictions |
| `ensemble` | `src/ensemble.py` | **E151–E158** (per-seed members), **E159–E166** (seed-averaged members) | saved predictions |
| `ensemble_check` | `src/ensemble_check.py` | **E167–E168** (temperatures and weights on separate halves) | |
| `ensemble_inclusion` | `src/ensemble_inclusion.py E146 --compare E113` | **E169** (final ensemble); checks `configs/final.yaml` | inner predictions |
| `error_analysis` | `notebooks/06_error_analysis.ipynb` | `e082_*` and `e169_*` tables and figures | E056, E082, E146 predictions; E148 and E169 run records |
| `test_predictions` | `src/predict_test.py` | `results/predictions/test/*.parquet`, `test_ensemble_weights.csv` | saved fold models, test inputs (no labels) |
| `test_score` | `src/test_score.py` | `test_scores.csv`; the lock `outputs/.test_scored` | **test labels** (once) |
| `baselines` | `src/run_baselines.py --config configs/baselines.yaml` | **E001–E003** (spec baselines, test scored by design) | train, test, labels |
| `report_tables` | `src/report_tables.py` | `report_*.csv`, `report_*.png` | run records, other stages' tables |
| `presentation_figures` | `src/presentation_figures.py` | `results/figures/presentation/*.png` (slides) | run records, other stages' tables |

## Modules (`src/`)

**Data and validation**
- `data.py`: loads the CSVs (from `data/` or `EVENTFLOW_DATA_DIR`), adds the next-event target, gives
  each test sequence's last row; defines `OUTPUT_ROOT` (outputs go to `EVENTFLOW_OUTPUT_DIR` if set).
- `validation.py`: 5-fold `GroupKFold` by system; weighted sampling of 5 cutoffs per validation system
  so pooled prefix lengths are uniform on 90–220; saves and loads `data/splits/folds_cutoffs.csv`;
  the grouped inner split. Output: the folds file used by everything else.
- `evaluation.py`: multiclass log loss; `score_cutoff_predictions`, the one scoring path every
  model goes through; `run_cv` for sklearn-style models; `paired_delta` for fold-paired comparisons.
- `experiment_log.py`: writes and reads the experiment log and run JSONs (records the git commit, host
  and Slurm job).

**Features and LightGBM**
- `features.py`: the 8 feature groups (current, position, lags, counts, recency, time, sensors,
  missing), each computed from rows ≤ t only; `feature_table` for training rows. Used by notebook 03,
  `tune_lgbm.py`, `refit_lgbm.py`, `predict_test.py` and (optionally) the GRU (E083).
- `models/lgbm.py`: LightGBM multiclass as a `run_cv` adapter, early-stopped on the inner split.
- `models/baselines.py`: the spec's uniform, transition-table and template logistic-regression models.
- `tune_lgbm.py`: one random-search trial per call (E032–E055), ranked by the inner score.
- `refit_lgbm.py`: refits E056 from its run record and saves its predictions and fold boosters;
  checks the refit against the logged fold scores.
- `run_baselines.py`: the spec's baselines end to end, including their test scores (E001–E003).

**Sequence models**
- `seq_data.py`: per-step inputs (event and categorical codes, raw sensors with missing masks, log
  gap, optional LightGBM features), padded per sequence; `StepNormaliser` fitted on inner-train only.
- `models/sequence.py`: the interface the training loop expects (`forward`, `event_logits`, `loss`),
  and the step-embedding helpers shared by the GRU, the Transformer and the generator
  (`make_step_embeddings`, `embed_step_inputs`).
- `models/gru.py`: embeddings + linear mixing + unidirectional GRU + linear head.
- `models/transformer.py`: the same inputs + learned position embeddings, pre-LayerNorm causal
  blocks; `positions=False` for the ablation.
- `train_seq.py`: the shared training loop: configs and random search, windows, early stopping and
  learning-rate halving on the inner split, temperature fitting, cutoff and inner predictions, saved
  models, deterministic seeds, out-of-memory retry, smoke test. Creates all GRU, Transformer and
  generator experiments. `train_fold` reads as four steps: inner split and normalisation; model,
  optimizer and schedule; epochs with early stopping (`TrainingBatches`, `_train_one_epoch`,
  `_inner_val_losses`); temperature and predictions.
- `calibration.py`: fitting and applying a temperature; reliability tables (ECE).

**Combining models and the test set**
- `seed_average.py`: seed averaging (probability vs log-probability), and the averaging rule (#44).
- `ensemble.py`: convex ensemble weights per fold on inner-validation predictions; both averaging
  methods; every combination logged.
- `ensemble_check.py`: robustness check with temperatures and weights on separate halves.
- `ensemble_inclusion.py`: the pre-registered Transformer rules (#49 choice, #46 inclusion); fails if
  `configs/final.yaml` disagrees.
- `predict_test.py`: test predictions from the saved fold models, per `configs/final.yaml`. Reads
  no labels.
- `test_score.py`: the one-time test evaluation, with its lock.

**Generator**
- `models/generator.py`: GRU on events + log gaps with a censored mixture-of-log-normals gap head.
- `generate.py`: ancestral sampling of continuations (GRU state carried step to step), the
  temperature sweep, examples, and the 100-event stress test.
- `generation_eval.py`: the diagnostics (marginal, ordering, diversity, memorisation, timing), the
  two references (real vs real, transition sampler), per 10-event block.

**Reporting**
- `report_tables.py`: one table and figure per report section from the run records; the final models
  come from `configs/final.yaml`.

## Notebooks

| Notebook | What it does | Report tables and figures |
|---|---|---|
| `01_eda.ipynb` | columns and roles, lengths, classes and transitions, n-gram history value, missing values, gaps and burstiness, information per variable, sensor redundancy | `eda_summary.json`; `eda_lengths.png`, `eda_transition_matrix.png` (Figure 1), `eda_time_gaps.png`, `eda_sensor_correlation.png` |
| `02_validation.ipynb` | folds and frozen cutoffs, why the weighting, baselines re-scored (E004–E012), whether validation tracks the test | `folds_cutoffs.csv`, `validation_baselines.csv`, `val_cutoff_lengths.png`, `val_loss_by_position.png` |
| `03_lightgbm.ipynb` | feature groups, leakage check, defaults, LightGBM vs baselines, feature-group ablations | `lgbm_vs_baselines.csv`, `lgbm_ablation_*.csv` (→ `report_2`), `lgbm_group_gain.png` |
| `03b_lightgbm_tuning.ipynb` | search table, final LightGBM E056, calibration E057 | `lgbm_search.csv`, `lgbm_calibration.*` |
| `06_error_analysis.ipynb` | final GRU per class, confusions, loss by position and gap, worst examples, GRU vs LightGBM per class; section 6: the final ensemble E169 per class, by last event, worst cases, calibration, and fold-paired against the seed-averaged GRU E148 | `e082_*` tables, `e082_loss_by_class.png` (Figure 2), `e082_confusion.png`, `e082_loss_by_position_gap.png`; `e169_*` tables, `e169_loss_by_class.png`, `e169_vs_e148_per_class.png` |

Executed copies of the notebooks go to `outputs/notebooks/` on the cluster.

## Configs

- `configs/baselines.yaml`: the spec's baselines.
- `configs/gru.yaml`, `transformer.yaml`, `transformer_round2.yaml`, `generator.yaml`: base configuration,
  search space and named runs (E-ids) for each sequence-model family.
- `configs/final.yaml`: the final family members (E056, E082, E146), temperatures, the averaging rule
  and the final ensemble. Read by `predict_test.py`, `ensemble_inclusion.py` and `report_tables.py`.

## Tests (`tests/`)

| Test | What it guards |
|---|---|
| `test_no_leakage.py` | features for row t don't change when later rows are removed; position features are absolute; the checker catches a leaky feature |
| `test_seq_model.py` | sequence inputs use only past rows; outputs are causal; the normaliser fits only on given sequences; training windows cover each position once |
| `test_predictions.py` | LightGBM and the sequence models predict the same inner rows; a rerun must reproduce the logged scores |
| `test_ensemble.py` | ensemble combinations are distributions; weights match a grid search; seed averages pair up correctly |
| `test_predict_test.py` | saved models reproduce their predictions; the test-prediction path on synthetic data, without labels; the test score runs only once |
| `test_generator.py` | gap likelihood (censoring, normalisation), sampling, step-by-step rollouts = full pass |
| `test_generation_eval.py` | the generation diagnostics |
| `test_search_configs.py` | round 1 still draws the configurations it ran; round 2 draws 24 new ones |
| `test_experiment_log.py` | logging to `outputs/` leaves the tracked records untouched |
| `test_oom_retry.py` | a run retried after out-of-memory gives the clean result |

## Cluster job scripts (`jobs/`)

`run_all_chain.py` and `stage.sbatch` run the stages above. The numbered `*.sbatch` scripts are the
single-stage jobs used during development (for example `04_gru_runs.sbatch E082`); `env.sh` sets up the
environment for all of them.
