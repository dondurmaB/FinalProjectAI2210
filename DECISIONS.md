# DECISIONS

Agreed 2026-10-28. One line of justification each; details in `PLAN.md`.

| # | Topic | Decision | Why |
|---|---|---|---|
| 1 | Team | Solo for now (Beibarys owns everything); module split in PLAN.md if members join | Spec requires 2–3 members, so team status must be confirmed with the instructor |
| 2 | Time | Deadline more than 4 weeks away; 5–10 h/week (about 25–50 h in total) | Enough for the full plan if the GRU and Transformer share one training loop |
| 3 | Compute | mbzuai-hpc via `sbatch`; deep models on a GPU, everything else on CPU nodes | Already set up and working; the Mac only edits code and runs git |
| 4 | Language and framework | Python 3.12, PyTorch (version pinned after a GPU driver check), LightGBM, scikit-learn | 3.12 is the cluster default; PyTorch is the course default and makes custom sampling loops easy |
| 5 | Workflow | Numbered notebooks are the main workflow; shared functions live in `src/` and are imported | Notebooks carry the story for the report and oral exam; `src/` avoids copying code between them |
| 6 | Reproducibility | `run_all.sh` executes the notebooks in order with `nbconvert` (plus an sbatch wrapper); fixed seeds | One command regenerates everything from the raw CSVs, with no manual steps |
| 7 | Tracking | `experiments/experiment_log.csv` (one row per experiment) plus `experiments/runs/<id>.json` (full config, per-fold scores) | Lives in git, readable by graders, and every report number traces back to a row |
| 8 | Validation | 5-fold CV grouped by `sequence_id`; score 5 frozen cutoffs per validation sequence (`data/splits/folds_cutoffs.csv`), weighted so pooled prefix lengths are uniform on 90–220; deep tuning on fold 0, final comparison on all 5 folds | Matches the test task (every system counts equally; prefix-length distribution matches the test, KS p = 0.89) and is less noisy than one split |
| 8b | Training positions | Train on all positions of the training-fold systems; "prefix ≥ 30 only" is kept as an ablation | Dropping the warm-up helps position-blind baselines by only 0.003–0.006; history features need the data |
| 9 | Models | LightGBM on engineered history features; GRU; causal Transformer | Classical vs learned summary, then recurrence vs attention: three genuinely different ways to use the history |
| 10 | Generation | Event + time gap: a GRU with an event softmax and a log-normal mixture over the gap; ancestral sampling; event-only as fallback | Gap length depends on the event type (EDA), and it enables the timing diagnostic |
| 11 | Data | CSVs stay out of git; README says where to put them; `data/CHECKSUMS.sha256` for verification | The 439 MB train file exceeds GitHub's 100 MB limit, and graders already have the data |
| 12 | Publishing | Push to a `setup` branch; the owner creates or merges `main` | Never push to `main` directly |
| 13 | Test labels | Scored only for the three sanity baselines (E001–E003). From E004 on, no experiment is scored on the test set; it is used once, at the end of the project, for the final model of each family | Spec §3.1; keeps model selection honest |
| 13b | Test inputs | The cutoff weighting (#8) used the *prefix lengths of the test inputs* only, to confirm that they are uniform on 90–220; no test labels or test features were used | Lets the report state exactly what test information shaped validation |
| 16 | Position features | Only absolute position is allowed (events seen, elapsed time). Nothing may depend on total sequence length or later events; `tests/test_no_leakage.py` enforces this | A relative position or "events remaining" would be unknowable at a real cutoff |
| 17 | No tuning on the scored fold | Early stopping (and later temperature scaling) is fitted on an inner 10% of the training-fold systems, grouped by `sequence_id`, at test-like positions; fold k's validation set is used only for its score; boosting rounds per fold are logged | Otherwise the reported CV score would be optimistically biased by the selection |
| 18 | Paired reporting | Comparisons report the mean per-fold Δ log loss vs a reference ± its std, and in how many of the 5 folds the change goes the same way | Every model is scored on the same examples, so paired differences remove most of the noise |
| 19 | LightGBM ablation budget | Ablations train on a fixed, seeded 25% of the inner-train rows; one full-feature run on 100% of the rows measures the cost | About 90 fits are needed; rows of the same system are highly correlated |
| 20 | LightGBM tuning | Random search with 24 trials (E032–E055; trial 0 = defaults) on all rows at learning rate 0.1; ranked by the inner-validation score, not by the scored folds | Keeps the reported CV score free of selection bias; inner and reported rankings agree (Spearman 0.96) |
| 21 | Final LightGBM (E056) | Trial 14 config (15 leaves, min 1000 rows per leaf, feature fraction 0.9, no bagging, L2 7.2), refitted at learning rate 0.03: CV 1.4807 ± 0.0044, −0.006 vs defaults (5/5 folds) | Best inner-validation score; the smaller learning rate adds a further consistent gain |
| 22 | LightGBM calibration | No temperature scaling for LightGBM: fitted T is 0.99–1.00 in every fold and changes the score by < 0.0001; ECE is 0.006 | Already calibrated, because it is trained and early-stopped on log loss. Re-check for the deep models |
| 23 | Cluster limits | The ws-ia QOS allows 24 CPUs and 2 running jobs per user: arrays use 12 CPUs × 2 tasks | Measured on 2026-10-29 (`QOSMaxCpuPerUserLimit`) |
| 14 | AI-use disclosure | Handled by the owner according to the course policy | Owner's choice |
| 15 | Local runs | While mbzuai-hpc was unreachable, E004–E031 ran locally on CPU (Python 3.12.7, versions in `requirements.txt`; host LM007585 in their run JSON) | Owner's instruction, 2026-10-29 |
| 15b | Where things run | From 2026-10-30, all training and notebook execution runs on mbzuai-hpc via Slurm (`run_all.sbatch`, `jobs/*.sbatch`). The Mac edits code, runs quick checks, pushes, and syncs `experiments/` and `results/` back. Jobs needing a GPU or more than a few CPU hours need the owner's OK first | Owner's instruction; one reproducible environment for every reported number |

## TODO when mbzuai-hpc is reachable again

- [x] Verify the data and a clean install on the cluster: `sbatch jobs/00_env_check.sbatch` (checksums, `pip install -r requirements.txt`, imports, tests).
- [x] GPU driver check: `sbatch jobs/gpu_check.sbatch` (needs the owner's OK: GPU job), then pin `torch` in `requirements.txt` to a build that supports that driver. Done 2026-10-29: RTX 5000 Ada, driver 570.195 (CUDA 12.8) → `torch==2.9.1` (cu128), CUDA verified in job 253985.
