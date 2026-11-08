# Night report 2 (2026-11-08 → 2026-11-09)

Kept up to date during the night; times are cluster time (UTC+4).

## 1. Summary

- **A (history rewrite): done.** Co-author lines removed from all 90 commits, hash references updated,
  both branches force-pushed, Mac and cluster re-synced, `main` pushed, tag `v1.0-final` pushed.
- **B (fresh-clone reproduction):** running (jobs 285628–285631, submitted 00:10).
- **C–F: done** (`docs/ORAL_PREP.md`, `docs/CODE_TOUR.md`, 7 presentation figures and their script,
  `docs/SUBMISSION_CHECKLIST.md`, `docs/CODE_REVIEW.md`), committed to `validation-and-lgbm` only.

## 2. A: the history rewrite

| What | Old | New |
|---|---|---|
| final run, first part (jobs 278355–278361) | `1f3dc79` | `10312c2` |
| final run, resumed part (jobs 280762–280765) | `05406f5` | `9804ebf` |
| `setup` | `3bc34e8` | `c49eb25` |
| `validation-and-lgbm` before the rewrite | `5cbe9e3` | `c3ea96a` |
| hash-reference commit = final commit = `main` | – | `2878d78` |
| tag `v1.0-final` (annotated; tag object `c0261f4`) | – | points to `2878d78` |

Steps, in order:

1. Cancelled my test job 285255 (it was waiting for a ws-ia slot). Your jobs were no longer in the queue.
2. Test suite on the Mac against the rewritten clone: **61 passed** (Python 3.12.7, torch 2.9.1). The
   code is identical to `5cbe9e3`, which passed on the cluster in job 285158 (61 passed). The rewritten
   tip tree is byte-identical to `5cbe9e3`'s, and the reference commit changes no code.
3. Backup before the rewrite: `~/eventflow-before-rewrite.bundle` on the Mac (complete history, verified).
4. `git filter-repo --message-callback` removed `Co-Authored-By: Claude …` from 86 commits; the root
   commit had one, so every hash changed. One commit (`2878d78`) then replaced 350 old hashes in 175
   files (`experiments/experiment_log.csv`, the 171 run JSONs, `DECISIONS.md`, `NIGHT_REPORT.md`,
   `REPORT_NUMBERS.md`) using filter-repo's commit map. No old hash is left at the tip.
5. Force-pushed with explicit leases: `setup` `3bc34e8 → c49eb25`, `validation-and-lgbm` `5cbe9e3 → 2878d78`.
6. Mac repository: fetched and reset `validation-and-lgbm`, `setup` and `main` to the rewritten
   history; untracked and ignored files (`data/`) kept. 0 co-author lines in all 91 commits.
7. Cluster: `git checkout -B validation-and-lgbm origin/validation-and-lgbm` (at `2878d78`); removed
   `refs/rewrite/validation-and-lgbm`.
8. `main` fast-forwarded to `validation-and-lgbm` (`setup` is its ancestor) and pushed; tag
   `v1.0-final` created on `main` and pushed.

Left as they are: older commits still name old hashes in their own snapshot files (only the tip was
updated, by design), including 3 in `setup`'s copy of the experiment log; cluster job logs under
`logs/` and the main checkout's `outputs/` name the old commits.

## 3. B: fresh-clone reproduction

Running.

## 4. C–F: documents and figures

All on `validation-and-lgbm` (commits after the tag; `main` and the tag are unchanged).

- **C, `docs/ORAL_PREP.md`:** 12 sections, about 60 questions with short answers and evidence (E-ids,
  tables, DECISIONS numbers): data and EDA, the metric, validation, features, models, tuning and
  fairness, calibration/seed averaging/ensemble, test results, error analysis, the generator,
  limitations, trick questions. Every number was checked against `REPORT_NUMBERS.md` and the tables.
- **D, `docs/CODE_TOUR.md`:** the data flow, the run modes, every stage with the experiment ids it
  creates, every `src/` module, notebook, config and test.
- **E, `results/figures/presentation/`:** `pipeline.png`, `model_comparison.png` (CV and test, baselines
  included, zoom with ±1 test SE), `ablations.png` (GRU and Transformer side by side),
  `rollout_TR01084.png`, `rollout_TR01401.png`, `rollout_TR04730.png` (the 3 unselected examples of
  `REPORT_NUMBERS.md` §8), `generator_diagnostics.png`. Made by `src/presentation_figures.py` from the
  tracked tables and run records (nothing trained); new stage `presentation_figures` in `run_all.sh`,
  after `report_tables`. Event strips use 3 colour families plus grey (validated colour-blind safe for
  any neighbouring pair) and a 2-letter code in every cell.
- **F, `docs/SUBMISSION_CHECKLIST.md`:** spec §4, §6, §7.6, §9 (and §8.2) requirement by requirement.
  Gaps found:
  1. the report PDF is not written yet;
  2. **the error analysis covers GRU E082, not the final ensemble E169** (§4.3 asks for the final model);
  3. the repository is private: the teaching team needs access and the URL must be submitted;
  4. team size (spec: 2–3 students; DECISIONS #1: solo, to confirm with the instructor);
  5. the AI-use disclosure (DECISIONS #14).
- **F, `docs/CODE_REVIEW.md`:** 13 suggestions (split `train_seq.py`, one source for experiment ids,
  retire the development job scripts, shared output-path and plot-style helpers, logging, lint/type
  checks, tests for the reporting code, a lock file). None made.

## 5. Compute, failures and how they were handled

- Job 285255 (test suite on the cluster): cancelled before it started, as instructed.

## 6. Needs my decision

(none yet)

## 7. Cluster queue at the end, and the last pushed commit

(filled in at the end)
