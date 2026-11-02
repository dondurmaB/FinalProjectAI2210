# Night report, 2026-11-02 → 03

Kept up to date during the night; the last section shows the state at the last update.

## 1. Summary

- In progress: Transformer search (job 269492), E056 refit (job 269491).
- Current best model by local CV: GRU E082, 1.4454 (temperature-scaled), 5 folds × 3 seeds.

## 2. Results

(filled in as tasks finish)

## 3. Compute used

| Job | What | Resources | Wall time | Use |
|---|---|---|---|---|
| 269480 | Transformer search, 1st submission (failed on its first batch) | 1 GPU | < 1 min | ~0.0 GPU-h |
| 269492 | Transformer search E089–E112 | 1 GPU, 8 CPUs | running | |
| 269491 | E056 refit (cutoff + inner-validation predictions) | 16 CPUs | running | |

## 4. Failures

- **269480 (before the night):** the learning-rate warmup loop overwrote the next-gap batch variable (my bug,
  from the generator commit); only the Transformer uses warmup. Fixed in `2968a20` with a test that fails
  without the fix; resubmitted as 269492.

## 5. Needs my decision

(filled in as they come up)

## 6. Cluster queue

Jobs not submitted by me, seen tonight:
- 23:12: none in the queue.
- 23:17: 269583 `dof-eval-split`, ws-ia, 4 CPUs, ws-l1-008 (running).
