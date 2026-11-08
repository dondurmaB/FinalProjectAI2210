# Night report 2 (2026-11-08 → 2026-11-09)

Kept up to date during the night; times are cluster time (UTC+4).

## 1. Summary

- **A (history rewrite): done.** Co-author lines removed from all 90 commits, hash references updated,
  both branches force-pushed, Mac and cluster re-synced, `main` pushed, tag `v1.0-final` pushed.
- **B (fresh-clone reproduction):** running (jobs 285628–285631, submitted 00:10).
- **C–F:** in progress.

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

In progress.

## 5. Compute, failures and how they were handled

- Job 285255 (test suite on the cluster): cancelled before it started, as instructed.

## 6. Needs my decision

(none yet)

## 7. Cluster queue at the end, and the last pushed commit

(filled in at the end)
