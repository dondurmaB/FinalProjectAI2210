# Code review: suggested improvements

Suggestions, ordered from most to least useful. Done so far: 6, 7, 8, 11 and 13, and most of 2; each of
these has a note that starts with "Done" or "Partly done". The others are open. None of them changes a
reported number.

## Structure

1. **Split `src/train_seq.py` (585 lines).** It holds config merging and random search, the training
   loop, prediction, model saving and loading, the out-of-memory retry and the smoke test. Suggested
   modules: `seq_config.py` (load_spec, run_config, search_configs, trial_id), `seq_train.py` (train_fold,
   run_experiment, the retry), `seq_io.py` (save_model, load_model, proba_frame). The tests import
   `src.train_seq` names, so keep re-exports there.
2. **Shorten the three longest functions:** `train_seq.train_fold` (93 lines), `train_seq.run_experiment`
   (77) and `ensemble.main` (74). The epoch loop, the early-stopping bookkeeping and the temperature step
   in `train_fold` are natural helpers.
   **Partly done:** in `src/train_seq.py` the epoch, the inner-validation losses, the batches, the scoring
   and the saving are helpers now (`_train_one_epoch`, `_inner_val_losses`, `TrainingBatches`, `_score_seed`,
   `_save_predictions` and others), and both functions read as numbered steps. `ensemble.main` has numbered
   steps too, but it is still one long function.
3. **One source for experiment ids.** Ids are written in several places: the stages of `run_all.sh`
   (`--run E082`, `--member Transformer=E113:T`, `--first-id E151`), the dictionaries at the top of
   `src/report_tables.py` (`BASELINES`, `ABLATIONS`, `LGBM_ADD`, `LGBM_REMOVE`) and `configs/final.yaml`.
   A `configs/report.yaml` read by both would remove the risk of the docs and tables drifting apart (as
   `report_3` did before DECISIONS #54).
4. **Retire the development job scripts.** `jobs/` has 22 single-purpose `.sbatch` files from
   development next to `stage.sbatch` and `run_all_chain.py`, which now cover everything. Move them to
   `jobs/dev/` so a reader sees only the two entry points.
5. **Move experiment code out of the notebooks.** Notebooks 02, 03 and 03b create experiments
   (E004–E031, E056–E057) in their cells. The narrative belongs in notebooks, but the experiment loops
   would be easier to test and rerun as `src/` functions the notebooks call (as `src/tune_lgbm.py`
   already does for the search).

## Duplication

6. **"Output root first, then the tracked copy"** is reimplemented in `src/report_tables.py` (two
   loops) and `src/presentation_figures.py` (`table()`, the examples file). A `results_path(name)` in
   `src/data.py` would serve both, and `experiment_log.py`'s overlay logic too.
   **Done:** `results_path()` in `src/data.py`, used by both scripts. `experiment_log.py` keeps its own
   logic, because it reads `experiments/`, not `results/`.
7. **Plot style:** `_axes()`, the ink and grid colours and the model colours are defined in both
   `report_tables.py` and `presentation_figures.py`. A small `src/plot_style.py` would keep the report and
   slide figures consistent.
   **Done:** `src/plot_style.py` (the colours and `style_axes()`), used by both scripts.
8. **The fold seed (2210)** is a constant in `src/validation.py`, a literal inside a description string in
   `src/ensemble.py` (`VALIDATION`), and in `configs/baselines.yaml`. Build the string from
   `validation.SEED`.
   **Done:** `VALIDATION` in `src/ensemble.py` is built from the constants of `src/validation.py`, and
   `configs/baselines.yaml` notes that its seed is the same value.

## Robustness and tooling

9. **Use `logging` instead of `print`** (about 40 calls in `src/`). Levels and timestamps would make the
   cluster logs easier to read; job logs today rely on `run_all.sh`'s stage markers for timing.
10. **Lint and type-check in the `tests` stage:** add a `ruff` and `mypy` configuration (most functions
    already have type hints) and run them before `pytest`.
11. **Tests for the reporting code.** `report_tables.py` and `presentation_figures.py` are only exercised
    by full runs. A smoke test that builds every table and figure from the tracked results into a
    temporary folder would catch breakage in seconds.
    **Done:** `tests/test_reporting.py`.
12. **Pin the whole environment.** `requirements.txt` pins direct dependencies only; transitive ones
    (`jupyter_core`, `nbclient`, CUDA wheels) float. A lock file (`pip freeze` from the cluster's `.venv`)
    next to it would make a rebuild exact.
13. **The `ensemble` stage still uses round 1's Transformer (E113)** for E151–E166, by design (those
    experiments came before E146). A comment in `run_all.sh` pointing to `ensemble_inclusion` (E169) as the
    final ensemble would save a reader the detour through DECISIONS #47–#51.
    **Done:** the note above `stage_ensemble` in `run_all.sh`.
