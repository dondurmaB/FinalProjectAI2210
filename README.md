# EventFlow: Temporal Event Prediction (AI2210)

Predict a probability distribution over the 14 possible next events of a system, given its
chronological event history. Metric: multiclass log loss (lower is better).

Reference test scores: uniform ≈ 2.64, previous-event transition table ≈ 1.81,
template logistic regression ≈ 1.75.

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

```bash
python -m src.run_baselines --config configs/baselines.yaml   # uniform, transition table, template LR
```

_Full pipeline: `run_all.sh` will execute the numbered notebooks in `notebooks/` in order (features,
models, final predictions, rollouts). To be added._

On the MBZUAI cluster the same commands run through `slurm/run.sbatch`, which creates the venv on
first use:

```bash
sbatch slurm/run.sbatch python -m src.run_baselines --config configs/baselines.yaml
```

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Reusable code: data loading, targets, validation splits, features, models, evaluation, generation |
| `configs/` | Experiment configs (YAML) |
| `notebooks/` | Numbered exploration and analysis notebooks |
| `experiments/experiment_log.csv` | One row per experiment |
| `results/` | Figures and tables used in the report |
| `slurm/` | Batch scripts for the cluster |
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
