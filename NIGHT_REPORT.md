# Night report, 2026-11-02 → 03

Kept up to date during the night; the last section shows the state at the last update.

## 1. Summary

- Done: E056 refit, notebook 06 with the GRU-vs-LightGBM section.
- In progress: Transformer search (job 269492).
- Current best model by local CV: GRU E082, 1.4454 (temperature-scaled), 5 folds × 3 seeds.

## 2. Results

### CPU 1. E056 refit and notebook 06 (done)

- The refit (job 269491) reproduces E056's logged fold scores (differences below 1e-14) and saved
  `E056.parquet` (cutoffs) and `E056_inner.parquet` (239,859 inner-validation rows, 5 folds).
- Notebook 06 section 5 filled in and executed (job 269600, commit `725eb07`): the GRU beats LightGBM
  on all 14 true next events, Δ −0.035 overall, 4–5/5 folds per class.
  - Largest per-example gains: CONTROL_ALERT −0.11, EMERGENCY_STOP −0.10, COMPONENT_REPLACED −0.09,
    COOLING_ACTIVATED −0.07.
  - Largest contributions to the total: COOLING_FAULT, MAINTENANCE_CHECK, EMERGENCY_STOP,
    COMPONENT_REPLACED, RECOVERY (−0.004 to −0.005 each); no single class explains the gain.
  - Smallest gains: TEMP_WARNING −0.012 (4/5), RECOVERY −0.013. No trend with cutoff position.
- Your wording changes and the limitation paragraph are in (`ad87bd7`).

## 3. Compute used

| Job | What | Resources | Wall time | Use |
|---|---|---|---|---|
| 269480 | Transformer search, 1st submission (failed on its first batch) | 1 GPU | < 1 min | ~0.0 GPU-h |
| 269492 | Transformer search E089–E112 | 1 GPU, 8 CPUs | running | |
| 269491 | E056 refit (cutoff + inner-validation predictions) | 16 CPUs | 68 min | 18.1 CPU-h |
| 269591, 269600 | notebook 06 (twice: wording, then section 5 text) | 4 CPUs | 1 min each | 0.1 CPU-h |

## 4. Failures

- **269480 (before the night):** the learning-rate warmup loop overwrote the next-gap batch variable (my bug,
  from the generator commit); only the Transformer uses warmup. Fixed in `2968a20` with a test that fails
  without the fix; resubmitted as 269492.

## 5. Needs my decision

(filled in as they come up)

## 6. Cluster queue

Jobs not submitted by me, seen tonight:
- 23:12: none in the queue.
- 22:08 (before the night): 269478, 269489 `dof-eval-natural` and 269479 `dof-noise-floor` (ws-ia).
- 23:17: 269583 `dof-eval-split`, ws-ia, 4 CPUs, ws-l1-008 (running; gone by 23:20).
- 23:30: 269605 `mossy-check`, ws-ia, 8 CPUs, ws-l1-014 (running).
