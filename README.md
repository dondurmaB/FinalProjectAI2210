# EventFlow: Temporal Event Prediction (AI2210)

**Team BoP:** Beibarys Myrzash (25011101), Nurtore Arynuruly (25011154).

Predict the next event of a simulated system from its observed history. The output is a probability distribution over 14 event types. We compare LightGBM, a GRU and a causal Transformer, then combine their predictions. A separate GRU generates future events and waiting times.

## Report and repository

- **Final report:** [EventFlow_Final_Report_8pages.pdf](docs/EventFlow_Final_Report_8pages.pdf), 9 PDF pages: cover + 8 pages including references.
- **Repository:** https://github.com/dondurmaB/FinalProjectAI2210
- **Final model configuration:** [configs/final.yaml](configs/final.yaml).
- **Submission details:** [SUBMISSION.md](SUBMISSION.md).

## Run locally

Use Python 3.12. From this folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If your existing Python environment already has the pinned dependencies, activate it instead. On macOS, LightGBM may also need the OpenMP runtime (`brew install libomp` if loading LightGBM reports that it is missing).

Put the course CSVs in `data/`:

```text
data/eventflow_train.csv
data/eventflow_test.csv
data/eventflow_test_labels.csv
```

These files are already present in the owner's local working folder. They are excluded from the submission ZIP and Git; other users obtain the same dataset from the course LMS. Checksums and the fixed validation splits are included.

```bash
./run_local.sh              # verify the CSV checksums and run the 62 tests
./run_local.sh final        # train final models, predict test, then score
./run_local.sh all          # reproduce all experiments and generation analyses
./run_local.sh eda          # an individual stage, e.g. exploratory analysis
```

`run_local.sh` writes new run outputs to `outputs/`, preserving the supplied experiment records and notebooks. It uses the active Python environment and does not install packages. The existing `run_all.sh` remains the underlying pipeline; running it directly without `EVENTFLOW_OUTPUT_DIR` writes into the project itself.

Sequence training selects CUDA if available, otherwise CPU. The current code does not select Apple MPS. Tests run on CPU, but full model training can be slow on a laptop; use an NVIDIA GPU for substantial retraining. Saved model weights are not bundled: `final` rebuilds them from the recorded settings. It does not include generator training; `all` does.

The final test score is written to `outputs/results/tables/test_scores.csv`. The scorer refuses a repeat evaluation once `outputs/.test_scored` exists. Use a separate output directory for a deliberate independent reproduction, rather than overwriting a previous run:

```bash
EVENTFLOW_OUTPUT_DIR="$PWD/outputs_second_run" ./run_local.sh final
```

## Run on a Slurm cluster

```bash
mkdir -p logs
python3 jobs/run_all_chain.py --mode final --dry-run
python3 jobs/run_all_chain.py --mode final
# Or reproduce every experiment and analysis:
python3 jobs/run_all_chain.py --mode full
```

Run each mode from a separate fresh checkout with the data files and an empty `outputs/` directory. The jobs create their Python environment automatically. The partition names (`ws-ia`, `gpu`) are specific to the original MBZUAI cluster. [docs/CODE_TOUR.md](docs/CODE_TOUR.md) lists all pipeline stages, modules and experiment IDs.

## Results

Lower multiclass log loss is better. CV uses five folds grouped by system, with five fixed evaluation cutoffs per system; development uses an inner split. Test scores use 900 separate systems.

| Model | CV log loss | Test log loss |
|---|---:|---:|
| Uniform | 2.6391 | 2.6391 |
| Transition table | 1.7820 | 1.8071 |
| Template logistic regression | 1.7326 | 1.7525 |
| LightGBM (E056) | 1.4807 | 1.4788 |
| GRU, combined seeds (E082 → E148) | 1.4362 | 1.4507 |
| Transformer, combined seeds (E146 → E171) | 1.4442 | 1.4510 |
| **Final ensemble (E169)** | **1.4290** | **1.4414** |

The final rule combines predictions in log-probability space. Test prediction also averages the saved fold models. Test labels are used only for final scoring and the specified baseline sanity checks, not for training or selection. Learned preprocessing uses training systems only; inputs never use later events.

## Files

| Path | Purpose |
|---|---|
| `src/`, `configs/` | Models, training, evaluation, generation and settings |
| `notebooks/` | Executed exploration and analysis notebooks |
| `tests/` | Checks for leakage, causality, probability alignment and reproducibility |
| `experiments/` | Experiment log and 171 complete run records |
| `results/tables/`, `results/figures/` | Reported results, diagnostics and presentation figures |
| `data/splits/`, `data/CHECKSUMS.sha256` | Fixed validation questions and dataset checksums |
| `docs/` | Final PDF, its HTML/CSS source and code tour |
| `DECISIONS.md`, `REPORT_NUMBERS.md`, `GENERATION_NOTES.md`, `PLAN.md` | Design history, evidence and generation protocol; historical notes retain their original context |
| `study_materials/` | Local-only study guides, oral preparation, course brief and archived drafts; excluded from submission |

To rebuild the submission ZIP after editing files:

```bash
python scripts/prepare_submission.py
```

The ZIP contains one `EventFlow/` folder and a SHA-256 file manifest. It excludes raw data, saved predictions, model checkpoints, study material, caches, local settings and Git history. Existing local data and predictions remain available in this working folder. The PDF is ready to submit; rebuilding it is optional and uses `docs/report_8p/build.sh` (Google Chrome on macOS and Python with `pypdf`).
