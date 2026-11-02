# Night report, 2026-11-02 → 03

Kept up to date during the night; the last section shows the state at the last update.

## 1. Summary

- Done: E056 refit, notebook 06 with the GRU-vs-LightGBM section, Transformer search, Transformer final E113
  (1.4957, worse than LightGBM and the GRU).
- Done: E082 rerun (identical scores).
- Done: ensembles (best: LightGBM + GRU [+ Transformer], log-probability averaging, −0.0075 vs GRU).
- In progress: GPU chain 269614 (E082 rerun) → 269615 (ablations) → 269616 (generators).
- Current best model by local CV: GRU E082, 1.4454 (temperature-scaled), 5 folds × 3 seeds.

## 2. Results

### GPU 1. Transformer search E089–E112 (done, job 269492, 87 min)

Fold 0, seed 0, same protocol as the GRU search; ranked by the inner-validation score.

| Rank | Run | d_model × layers, heads, ff, dropout | lr, wd, batch | Params | Inner-val | Fold-0 cutoff | with T |
|---|---|---|---|---|---|---|---|
| 1 | E091 (trial 2) | 192 × 6, 4, 4, 0.3 | 7.9e-4, 0, 32 | 2.74 M | 1.4836 | 1.4919 | 1.4839 |
| 2 | E096 | 128 × 3, 4, 2, 0.1 | 1.9e-3, 0.01, 64 | 0.44 M | 1.4849 | 1.4925 | 1.4910 |
| 3 | E105 | 64 × 6, 2, 2, 0.0 | 8e-4, 0.01, 32 | 0.22 M | 1.4933 | 1.5003 | 1.4994 |
| 4 | E090 | 256 × 6, 2, 2, 0.2 | 5e-4, 0, 128 | 3.26 M | 1.4938 | 1.5082 | 1.5017 |
| 5 | E097 | 128 × 6, 8, 4, 0.3 | 8e-4, 0, 128 | 1.23 M | 1.4968 | 1.5029 | 1.5002 |

- **Fold-0 cutoff scores for comparison:** GRU E066 (the GRU search winner) 1.4378, and E082 seed 0
  is identical; LightGBM E056 1.4765. The best Transformer is **+0.054 behind the GRU and +0.015
  behind LightGBM** on fold 0. Across all 24 trials the scores span 1.492–1.595, against 1.436–1.455
  for the GRU search: every Transformer trial is worse than every GRU trial.
- **Ranking:** the inner-validation and fold-0 cutoff rankings agree (Spearman 0.98).
- **Patterns:**
  - Deeper is better: 4 of the top 5 have 6 layers.
  - With batch 32 or 64, a learning rate around 5e-4 to 2e-3 works; the lowest learning rates
    (1e-4, E095, E103, E104, E107) are the bottom 4–5.
  - Size alone does not help: the 2nd-best has 0.44 M parameters, the 4th 3.3 M.
- **No overfitting:** at the best epoch, the training loss (with dropout on) is above or close to
  the inner-validation loss in every top trial. Best epochs come late (26–43 of 60), mostly after the
  learning rate has been halved several times, and the inner-validation loss creeps down until the
  rate is near zero. It looks like slow optimisation / under-fitting, not over-fitting. I did not tune
  further (not in tonight's scope).
- **Calibration of E091:** overconfident. Temperature T = 1.11, ECE 0.042 → 0.011, and scaling lowers
  the fold-0 cutoff loss by 0.008 (the GRU's scaling gained 0.0002). The pre-registered rule
  (scaling only if it helps in ≥ 4/5 folds) is applied to E113.
- **Final config, by the pre-approved rule:** E113 = E091's configuration, 5 folds × 3 seeds;
  ablations E114–E119 as in decision #39.

### GPU 2. Transformer final E113 (done, job 269613, 76 min)

E091's configuration, 5 folds × 3 seeds (fold 0 seed 0 reproduces E091 exactly).

| Fold | 0 | 1 | 2 | 3 | 4 | CV |
|---|---|---|---|---|---|---|
| E113 uncalibrated (3-seed mean) | 1.4895 | 1.5130 | 1.4948 | 1.5001 | 1.5029 | 1.5001 ± 0.0089 |
| E113 temperature-scaled | 1.4852 | 1.5088 | 1.4907 | 1.4942 | 1.4996 | **1.4957 ± 0.0090** |

- **Temperature rule (≥ 4/5 folds):** scaling helps in 5/5 folds (−0.0044 on average), so the
  Transformer is reported temperature-scaled, like the GRU. T = 1.05–1.11 in every fold and seed
  (overconfident); ECE 0.031 → 0.007.
- **vs GRU E082 (1.4454):** **+0.050 ± 0.005, worse in 5/5 folds** (per fold +0.045 to +0.055).
- **vs LightGBM E056 (1.4807):** **+0.015 ± 0.006, worse in 5/5 folds**.
- **Seed noise:** the std over seeds of a fold's score is 0.0039 for the Transformer vs 0.0018 for the
  GRU (seed means 1.5026 / 1.4976 / 1.5000). The GRU–Transformer gap is about 13× the Transformer's seed noise.
- Best epochs 17–29; no sign of over-fitting (as in the search).
- `run_all.sh` has the `transformer_final` stage; predictions (cutoff + inner validation) saved.

### GPU 3. E082 rerun (done, job 269614, ~14 min)

- Reproduces every logged per-seed, per-fold score of E082 exactly (raw and temperature-scaled; max
  |difference| 0), on gpu-01 rather than the original gpu-03. Saved `E082.parquet` and
  `E082_inner.parquet`; nothing re-logged.

### CPU 2. Ensembles (done, job 269733, `src/ensemble.py`)

Convex weights fitted per fold (and per seed of the sequence models) on that fold's inner-validation
predictions only; scored at the frozen cutoffs; seed s of the GRU paired with seed s of the
Transformer, LightGBM's single fit used with every seed, per-fold score = mean over seeds (the
protocol of the headline numbers). GRU and Transformer enter temperature-scaled, LightGBM uncalibrated,
as reported. The three single models reproduce their logged CV exactly (check in the job log).
Reference = the best single model, GRU E082 (1.4454).

| Members | Averaging | CV | Δ vs GRU | Δ std | Folds | Mean weights (LGBM / GRU / TF) |
|---|---|---|---|---|---|---|
| LightGBM + GRU | probability | 1.4392 | −0.0061 | 0.0009 | 5/5 | 0.24 / 0.76 / – |
| LightGBM + GRU | log-probability | 1.4378 | −0.0075 | 0.0010 | 5/5 | 0.29 / 0.71 / – |
| GRU + Transformer | probability | 1.4428 | −0.0025 | 0.0009 | 5/5 | – / 0.84 / 0.16 |
| GRU + Transformer | log-probability | 1.4425 | −0.0029 | 0.0008 | 5/5 | – / 0.81 / 0.19 |
| LightGBM + GRU + Transformer | probability | 1.4391 | −0.0063 | 0.0010 | 5/5 | 0.22 / 0.73 / 0.05 |
| LightGBM + GRU + Transformer | log-probability | 1.4376 | −0.0077 | 0.0010 | 5/5 | 0.26 / 0.68 / 0.06 |
| LightGBM + Transformer | log-probability | 1.4653 | +0.0200 | 0.0021 | 5/5 (worse) | 0.57 / – / 0.43 |

- **Log-probability vs probability averaging:** log-probability is better in every combination:
  −0.0014 (5/5) for LightGBM + GRU and for all three; −0.0004 (4/5) for GRU + Transformer.
- **Adding the Transformer to LightGBM + GRU:** −0.0002 ± 0.0002, 3/5 folds, i.e. within noise; it gets
  6% of the weight (0.01–0.09 across folds and seeds).
- **Weights are stable:** across folds and seeds, LightGBM's weight in LightGBM + GRU (log) is
  0.26–0.31.
- Tables: `results/tables/ensemble.csv` (per-fold scores), `ensemble_weights.csv` (per fold and seed).
- I have not picked a winner; see "Needs my decision".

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
| 269492 | Transformer search E089–E112 | 1 GPU, 8 CPUs | 88 min | 1.47 GPU-h |
| 269613 | Transformer final E113 | 1 GPU, 8 CPUs | 77 min | 1.28 GPU-h |
| 269614 | E082 rerun with verification | 1 GPU, 8 CPUs | ~14 min | 0.24 GPU-h |
| 269733 | Ensembles | 4 CPUs | ~4 min | 0.3 CPU-h |
| 269615 | Transformer ablations E114–E119 | 1 GPU | queued | (est. 2.5 GPU-h) |
| 269616 | Generators E120 (B), E121 (A), fold 0 | 1 GPU | queued | (est. 0.2 GPU-h) |
| 269491 | E056 refit (cutoff + inner-validation predictions) | 16 CPUs | 68 min | 18.1 CPU-h |
| 269591, 269600 | notebook 06 (twice: wording, then section 5 text) | 4 CPUs | 1 min each | 0.1 CPU-h |

## 4. Failures

- **269480 (before the night):** the learning-rate warmup loop overwrote the next-gap batch variable (my bug,
  from the generator commit); only the Transformer uses warmup. Fixed in `2968a20` with a test that fails
  without the fix; resubmitted as 269492.

## 5. Needs my decision

- **Ensemble choice.** Whether to report an ensemble as the final model, and which: LightGBM + GRU
  (log-probability) gains −0.0075 over the GRU in 5/5 folds; adding the Transformer adds only −0.0002
  (3/5). Not decided by me.
- **Ensemble protocol detail.** The GRU's and Transformer's temperatures and the ensemble weights are
  both fitted on the same inner-validation rows. That never touches the scored fold, but it is a
  second use of the inner split; a stricter variant would fit the weights on uncalibrated predictions.
  Tell me if you want that variant.
- **Logging the ensembles as experiments.** The ensemble results live in `results/tables/` only and
  have no E-ids in `experiment_log.csv`. Say if you want them logged (e.g. E122+).

## 6. Cluster queue

Jobs not submitted by me, seen tonight:
- 23:12: none in the queue.
- 22:08 (before the night): 269478, 269489 `dof-eval-natural` and 269479 `dof-noise-floor` (ws-ia).
- 23:17: 269583 `dof-eval-split`, ws-ia, 4 CPUs, ws-l1-008 (running; gone by 23:20).
- 23:30: 269605 `mossy-check`, ws-ia, 8 CPUs, ws-l1-014 (running).
