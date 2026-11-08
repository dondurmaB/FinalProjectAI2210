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

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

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
| `tests` | `pytest tests` (feature leakage tests) | – |
| `eda` | `notebooks/01_eda.ipynb` | `results/figures/eda_*`, `results/tables/eda_summary.json` |
| `validation` | `notebooks/02_validation.ipynb`: folds, frozen cutoffs, baselines | `data/splits/folds_cutoffs.csv`, E004–E012 |
| `lightgbm` | `notebooks/03_lightgbm.ipynb`: features, LightGBM, ablations | E013–E031, `results/tables/lgbm_*` |
| `lgbm_search` | `src/tune_lgbm.py`: 24-trial LightGBM search | E032–E055 |
| `lgbm_tuning` | `notebooks/03b_lightgbm_tuning.ipynb`: search table, final LightGBM, calibration | E056–E057 |
| `gru_search` | `src/train_seq.py`: 24-trial GRU search on fold 0 (needs a GPU) | E058–E081 |

Each experiment adds a row to `experiments/experiment_log.csv` and writes
`experiments/runs/<id>.json`, which records the host and Slurm job that produced it. The three
spec sanity-check baselines on the test set (E001–E003) come from
`python -m src.run_baselines --config configs/baselines.yaml`.

**From a fresh clone of the final version** (on a Slurm cluster; the commands run on the login node,
the jobs do the work; the repository is private, so clone with an account or deploy key that has access):

```bash
git clone https://github.com/dondurmaB/FinalProjectAI2210.git && cd FinalProjectAI2210
git checkout v1.0-final
# put the three CSVs in data/ (see Data), then:
mkdir -p logs
python3 jobs/run_all_chain.py --mode final --dry-run   # print the plan
python3 jobs/run_all_chain.py --mode final             # final models, test predictions and test score (~2 h)
python3 jobs/run_all_chain.py --mode full              # or: every reported experiment (~11.5 h)
```

Both modes start from an empty `outputs/` (a fresh clone has none) and need the CSVs only: `--mode
final` refits the final models from their committed run records. The test score can be computed once
per `outputs/` folder (the lock `outputs/.test_scored`), so run the two modes in separate clones or
empty `outputs/` in between. Without Slurm, `./run_all.sh final` or `./run_all.sh` runs the same stages
in one process (the sequence models need a GPU to finish in reasonable time). The partitions in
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
| `configs/` | Experiment configs (YAML) |
| `notebooks/` | Numbered exploration and analysis notebooks |
| `experiments/experiment_log.csv` | One row per experiment |
| `results/` | Figures and tables used in the report |
| `run_all.sh`, `run_all.sbatch` | Full pipeline, locally or as one cluster job |
| `jobs/` | One cluster job script per stage; `jobs/env.sh` sets up the environment for all of them |
| `tests/` | Leakage tests for the feature pipeline and the sequence-model inputs |
| `docs/` | Project spec and course template |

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

_To be filled in._
