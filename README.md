# EventFlow: Temporal Event Prediction (AI2210)

Predict a probability distribution over the 14 possible next events of a system, given its
chronological event history. Metric: multiclass log loss (lower is better).

Reference test scores: uniform ≈ 2.64, previous-event transition table ≈ 1.81,
template logistic regression ≈ 1.75.

**The final results are at the git tag `v1.0-final`** (on `main`). The numbers in the report are
listed in `REPORT_NUMBERS.md`, and how they were reached in `DECISIONS.md`.

## Data

The CSVs are not committed. Download the EventFlow release from the course LMS and place the
three files in `data/`:

```
data/eventflow_train.csv
data/eventflow_test.csv
data/eventflow_test_labels.csv
```

Another location can be used by setting `EVENTFLOW_DATA_DIR`. Verify you have the same data version:

```bash
(cd data && sha256sum -c CHECKSUMS.sha256)   # macOS without sha256sum: shasum -a 256 -c CHECKSUMS.sha256
```

## Setup

For local runs. On a Slurm cluster, skip this: the jobs build `.venv` themselves (see below).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Quick check (a few minutes, CPU only).** With the environment active and the CSVs in `data/`:

```bash
python -m pytest tests -q   # 61 tests: leakage and causality, ensembles, test-prediction dry run, generator
```

On a laptop CPU (macOS, Python 3.12.7) all 61 tests pass in about a minute the first time and about
15 seconds after that. They use small synthetic data, plus the real training data for the leakage
checks. The full pipeline below takes hours, and the sequence models need a GPU.

## Reproducing results

With the environment active, one command regenerates everything from the raw CSVs, executing the
numbered notebooks headless and stopping at the first error:

```bash
./run_all.sh                       # every stage below, in order
./run_all.sh validation lightgbm   # or only some stages
```

| Stage | What it does | Writes |
|---|---|---|
| `checksums` | verifies the three CSVs against `data/CHECKSUMS.sha256` | – |
| `tests` | `pytest tests` (leakage, causality, ensembles, test-prediction dry run, generator) | – |
| `eda` | `notebooks/01_eda.ipynb` | `results/figures/eda_*`, `results/tables/eda_summary.json` |
| `validation` | `notebooks/02_validation.ipynb`: folds, frozen cutoffs, baselines | `data/splits/folds_cutoffs.csv`, E004–E012 |
| `lightgbm` | `notebooks/03_lightgbm.ipynb`: features, LightGBM, ablations | E013–E031, `results/tables/lgbm_*` |
| `lgbm_search` | `src/tune_lgbm.py`: 24-trial LightGBM search | E032–E055 |
| `lgbm_tuning` | `notebooks/03b_lightgbm_tuning.ipynb`: search table, final LightGBM, calibration | E056–E057 |
| `lgbm_predictions` | `src/refit_lgbm.py`: E056's predictions and fold models | `results/predictions/E056*`, `models/` |
| `gru_search` | `src/train_seq.py`: 24-trial GRU search on fold 0 (needs a GPU) | E058–E081 |
| `gru_final` | the final GRU, 5 folds × 3 seeds, models saved | E082 |
| `gru_ablations` | GRU ablations | E083–E088 |
| `generator` | the two generators (fold 0) | E120–E121 |
| `transformer_search` | 24-trial Transformer search on fold 0 | E089–E112 |
| `transformer_final` | round-1 Transformer final | E113 |
| `transformer_ablations` | Transformer ablations | E114–E119 |
| `transformer_search2` | second-round Transformer search (DECISIONS #46) | E122–E145 |
| `transformer_final2` | the final Transformer, models saved | E146 |
| `generation_eval` | `src/generate.py`: rollouts and diagnostics against both references | `results/tables/generation_*` |
| `generation_stress` | 100-event rollouts (`GENERATION_NOTES.md`) | `results/tables/generation_stress_*` |
| `seed_average` | `src/seed_average.py` | E147–E150, E170–E171 |
| `ensemble` | `src/ensemble.py` | E151–E166 |
| `ensemble_check` | `src/ensemble_check.py` | E167–E168 |
| `ensemble_inclusion` | `src/ensemble_inclusion.py`: the final ensemble (DECISIONS #46, #49) | E169 |
| `error_analysis` | `notebooks/06_error_analysis.ipynb`: the final GRU (E082) and the final ensemble (E169) | `results/tables/e082_*`, `e169_*`, `results/figures/e082_*`, `e169_*` |
| `test_predictions` | `src/predict_test.py`: test predictions from the saved fold models (no labels) | `results/predictions/test/` |
| `test_score` | `src/test_score.py`: scores the test predictions, once | `results/tables/test_scores.csv` |
| `baselines` | `src/run_baselines.py`: the spec's baselines on the test set | E001–E003 |
| `report_tables` | `src/report_tables.py` | `results/tables/report_*`, `results/figures/report_*` |
| `presentation_figures` | `src/presentation_figures.py` | `results/figures/presentation/` |

`docs/CODE_TOUR.md` explains every module and stage in more detail.

Each experiment adds a row to `experiments/experiment_log.csv` and writes
`experiments/runs/<id>.json`, which records the host and Slurm job that produced it. The three
spec sanity-check baselines on the test set (E001–E003) come from
`python -m src.run_baselines --config configs/baselines.yaml`.

**From a fresh clone of the final version** (on a Slurm cluster; the commands run on the login node,
the jobs do the work). The repository is private: clone with an account or deploy key that has access.
On mbzuai-hpc the deploy key's host alias is `github-eventflow` (see below).

```bash
git clone --branch v1.0-final https://github.com/dondurmaB/FinalProjectAI2210.git FinalProjectAI2210
#   on mbzuai-hpc: git clone --branch v1.0-final git@github-eventflow:dondurmaB/FinalProjectAI2210.git FinalProjectAI2210
cd FinalProjectAI2210
cp /path/to/eventflow_*.csv data/                     # the three CSVs (see Data)
(cd data && sha256sum -c CHECKSUMS.sha256)           # all three must say OK
mkdir -p logs
python3 jobs/run_all_chain.py --mode final --dry-run   # print the plan
python3 jobs/run_all_chain.py --mode final             # final models, test predictions and test score
python3 jobs/run_all_chain.py --mode full              # or: every reported experiment (~11.5 h)
```

- **Skip the Setup section on the cluster.** The first job builds `.venv` itself (`jobs/env.sh`). The
  cluster's `python3` has no `ensurepip`, so `python3.12 -m venv .venv` from Setup fails there. The build
  downloads about 3 GB (torch and its CUDA libraries) and runs inside the first job, whose limit is
  1 hour. On a slow network, build it first with `sbatch jobs/00_env_check.sbatch` (it also runs the
  checksums and tests) and start the chain with `--after <that job id>`.
- **What `--mode final` took** from a fresh clone at `v1.0-final` (2026-11-09, jobs 285628–285631):
  prep 17 min (including the 16-min venv build), GRU and Transformer finals 31 min on one GPU, LightGBM
  refit 89 min, test predictions, score and baselines 2 min; queue waits come on top.
- **Where the results are:** `outputs/results/tables/test_scores.csv` (the expected values are in
  [Results](#results): ensemble 1.4414, GRU 1.4507, Transformer 1.4510, LightGBM 1.4788),
  `outputs/results/tables/baselines.csv` (E001–E003) and the run records `outputs/experiments/runs/`
  (E082, E146, E001–E003; E056's refit prints its per-fold scores next to the logged ones in its job
  log). The fresh-clone run reproduced every one of these to within 1e-8, and the ensemble weights
  (`test_ensemble_weights.csv`) to within 1e-6. The tracked records in `experiments/` are never changed
  by a cluster run.
- Both modes start from an empty `outputs/` (a fresh clone has none) and need the CSVs only: `--mode
  final` refits the final models from their committed run records. The test score can be computed once
  per `outputs/` folder (the lock `outputs/.test_scored`), so run the two modes in separate clones or
  empty `outputs/` in between.
- Without Slurm, `./run_all.sh final` or `./run_all.sh` runs the same stages in one process, after
  Setup (the sequence models need a GPU to finish in reasonable time). The partitions in
  `jobs/run_all_chain.py` (`ws-ia`, `gpu`) are those of the MBZUAI cluster; change them for another cluster.

**On the MBZUAI cluster**, submit from the repo root. The jobs build `.venv` from
`requirements.txt` on first use:

```bash
mkdir -p logs
python3 jobs/run_all_chain.py --mode full --dry-run   # print the plan: jobs, partitions, estimates, dependencies
python3 jobs/run_all_chain.py --mode full             # the whole pipeline as a chain of jobs, from an empty outputs/
python3 jobs/run_all_chain.py --mode full --from finish   # resume after a failure: that job and everything after it
sbatch run_all.sbatch validation      # named stages as one job
sbatch jobs/04_gru_runs.sbatch E082   # named GRU runs from configs/gru.yaml
```

The chain (`jobs/run_all_chain.py`, DECISIONS #48) has two modes. Each prints its plan before
submitting, and refuses to start unless `outputs/` is empty. Estimates are from the recorded run times
of the logged experiments, without queue waits:

| Mode | What it runs | GPU | CPU (cores × hours) | End to end |
|---|---|---|---|---|
| `--mode full` | every reported experiment (E001–E171), the generator and its stress test, the ensembles, the test predictions and score, the results tables | ~10 GPU-hours | ~118 CPU-hours | ~11.5 h |
| `--mode final` | the final models only (LightGBM E056 refit from its run record, GRU E082, Transformer E146), the test predictions, the test score and the test-set baselines E001–E003 | ~1.4 GPU-hours | ~19 CPU-hours | ~2 h |

Locally, `./run_all.sh final` runs the same stages as `--mode final` in one process.

**How code and results move.** Code is edited and committed on a laptop and pushed to GitHub; the
cluster clone (`~/FinalProjectAI2210`) only pulls, then submits. Cluster jobs write every output
(experiment log and run records, tables, figures, predictions, executed notebooks) to the git-ignored
`outputs/` folder (`EVENTFLOW_OUTPUT_DIR`, set in `jobs/env.sh`), so the cluster checkout never changes.
The outputs are copied back and committed on the laptop:

```bash
git push origin <branch>                                              # laptop
ssh mbzuai-hpc "cd ~/FinalProjectAI2210 && git pull --ff-only && sbatch jobs/<job>.sbatch"
rsync -a --exclude models/ --exclude results/predictions/ --exclude .test_scored mbzuai-hpc:FinalProjectAI2210/outputs/ ./  # results back, then commit them
```

Without `EVENTFLOW_OUTPUT_DIR` (e.g. a local `./run_all.sh`), outputs are written into the repo directly.

The repository is private; the cluster pulls with a read-only deploy key through the SSH host alias
`github-eventflow` (remote `git@github-eventflow:dondurmaB/FinalProjectAI2210.git`; check with
`ssh -T git@github-eventflow`). The cluster never pushes. GPU jobs are limited to 1 GPU per user, so
GPU runs execute one after another inside a job.

## Known issues

- **Shared GPUs on the cluster.** A GPU allocated to a job can also be in use by another user's job.
  In the final run, trial E128 of the round-2 Transformer search failed on gpu-04 with a CUDA
  out-of-memory error: another process held 27.85 GiB of the 31.5 GiB, and ours held 3.5 GiB (job 278362).
  So `src/train_seq.py` restarts a run that runs out of GPU memory from scratch after 5 minutes, with
  the same config and seeds, at most twice, and records each retry in the run JSON (`oom_retries`).
  Runs are deterministic, so a retried run gives the same result as a clean one
  (`tests/test_oom_retry.py`). `jobs/run_all_chain.py --gpu-exclude <nodes>` keeps the GPU jobs off
  given nodes.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Reusable code: data loading, targets, validation splits, features, models, evaluation, generation |
| `configs/` | Experiment configs (YAML); `final.yaml` names the final models and ensemble |
| `DECISIONS.md`, `REPORT_NUMBERS.md`, `GENERATION_NOTES.md` | Every design decision with its reason; every number for the report; the generator stress test |
| `notebooks/` | Numbered exploration and analysis notebooks |
| `experiments/experiment_log.csv`, `experiments/runs/` | One row per experiment; the full record of each run (config, per-fold scores, commit, Slurm job) |
| `results/` | Figures and tables used in the report; `results/figures/presentation/` for the slides |
| `run_all.sh`, `run_all.sbatch` | Full pipeline locally, or named stages as one cluster job |
| `jobs/` | `run_all_chain.py` (the pipeline as a chain of Slurm jobs) and `stage.sbatch`; development job scripts; `jobs/env.sh` sets up the environment for all of them |
| `tests/` | Leakage and causality tests, ensembles, the test-prediction dry run, the generator and its diagnostics |
| `docs/` | Project spec and course template; `CODE_TOUR.md` (how the code fits together), `ORAL_PREP.md`, `SUBMISSION_CHECKLIST.md`, `CODE_REVIEW.md` |

## Reading the code

A suggested order for a first read. Every module starts with a docstring that says what it does and
why; `docs/CODE_TOUR.md` has the full map.

1. `src/data.py`: the raw files and the next-event target.
2. `src/validation.py`: grouped folds and test-like cutoffs.
3. `src/evaluation.py`: log loss and the one scoring path every model goes through.
4. `src/features.py`, then `src/models/lgbm.py`: the classical model on engineered history features.
5. `src/seq_data.py`, `src/models/sequence.py`, `src/models/gru.py`, `src/models/transformer.py`, then
   `src/train_seq.py`: the two deep models and their shared training loop.
6. `src/calibration.py`, then `src/ensemble.py`: temperature scaling and the final ensemble.
7. `src/models/generator.py`, `src/generate.py`, then `src/generation_eval.py`: the generative analysis.

## Rules we follow

- No pretrained models or external learned APIs; everything is trained from scratch.
- `eventflow_test_labels.csv` is used only for final evaluation (plus the three sanity-check
  baselines). It is never used for training, tuning or model selection. The `test_logloss` column
  of the experiment log stays empty for every other experiment.
- Features for event *t* use only rows ≤ *t* of the same sequence.
- Learned preprocessing is fitted on the training fold only.
- Validation splits are grouped by `sequence_id`.
- Fixed seeds; everything runs from the raw CSVs.

## Results

Test log loss (900 sequences, scored once; standard error about 0.043), next to the cross-validated
score of the same prediction rule. All numbers, with their experiment ids, are in `REPORT_NUMBERS.md`.

| Model | CV log loss | Test log loss |
|---|---|---|
| Uniform (baseline) | 2.6391 | 2.6391 |
| Transition table (baseline) | 1.7820 | 1.8071 |
| Template logistic regression (baseline) | 1.7326 | 1.7525 |
| LightGBM (E056) | 1.4807 | 1.4788 |
| GRU, 3 seeds averaged (E082 → E148) | 1.4362 | 1.4507 |
| Transformer, 3 seeds averaged (E146 → E171) | 1.4442 | 1.4510 |
| **Final ensemble** (LightGBM + GRU + Transformer, E169) | **1.4290** | **1.4414** |
