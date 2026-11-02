# Night report, 2026-11-02 → 03

Kept up to date during the night; the last section shows the state at the last update.

## 1. Summary

**Everything on tonight's list finished; nothing failed during the night.** Budgets used: about
5.5 of 9 GPU-hours and 19 of 30 CPU-hours.

- **Transformer:** search done; the final E113 (trial 2's configuration, 5 folds × 3 seeds) scores
  **1.4957** (temperature-scaled, rule applied: 5/5 folds). That is worse than the GRU by 0.050 and worse
  than LightGBM by 0.015, in 5/5 folds both. Ablations: **the shorter the window, the better the
  Transformer** (window 32: −0.044, 5/5); removing position embeddings also helps (−0.012).
- **GRU:** E082 rerun reproduces every logged score exactly; its inner-validation predictions are saved.
- **Ensembles:** LightGBM + GRU by log-probability averaging is **1.4378, −0.0075 vs the GRU (5/5
  folds)**; adding the Transformer adds −0.0002 (3/5). No winner picked.
- **Generator (fold 0):** the 8-component mixture at T = 1 matches the real-vs-real floor on every
  diagnostic, with no memorisation beyond the real level; the single log-normal misses the gap
  distribution (4.7× the floor). Event heads are no worse than E088.
- **Error analysis:** the GRU beats LightGBM on all 14 classes (notebook 06, executed).
- **Results tables and figures:** `results/tables/report_*.csv` (sections 1–6) and
  `results/figures/report_{3,4,6}_*.png`.
- **Current best single model by local CV:** GRU E082, 1.4454 (temperature-scaled). Best number
  overall: the LightGBM + GRU (+ Transformer) ensembles, 1.4376–1.4378 (decision is yours).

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

### GPU 4. Transformer ablations E114–E119 (done, job 269615, ~2.5 h)

Seed-matched: seed 0, 5 folds, fold-paired against E113's seed-0 run (CV 1.5026 uncalibrated). The
noise yardstick is the per-fold std over E113's 3 seeds (0.0039 on average). Δ > 0 = the ablation is
worse. Uncalibrated scores, as for the GRU ablations; temperature-scaled Δ in the last column.

| Ablation | Run | CV | Δ vs E113 seed 0 | Δ std | Folds agreeing | Folds with \|Δ\| > seed std | Δ (both scaled) |
|---|---|---|---|---|---|---|---|
| − sensors | E114 | 1.5059 | +0.0033 | 0.0063 | 4/5 | 2/5 | +0.0040 (3/5) |
| − time gaps | E115 | 1.5091 | +0.0065 | 0.0061 | 5/5 | 2/5 | +0.0070 (4/5) |
| window 32 | E116 | **1.4582** | **−0.0444** | 0.0034 | 5/5 | 5/5 | −0.0419 (5/5) |
| window 128 | E117 | 1.4890 | −0.0136 | 0.0071 | 5/5 | 5/5 | −0.0134 (5/5) |
| events + gaps only | E118 | 1.5060 | +0.0034 | 0.0069 | 3/5 | 2/5 | +0.0050 (4/5) |
| − position embeddings | E119 | 1.4902 | −0.0124 | 0.0061 | 5/5 | 4/5 | −0.0101 (5/5) |

Side by side with the GRU (Δ vs its own final's seed-0 run, uncalibrated):

| Ablation | GRU Δ (folds, > seed noise) | Transformer Δ (folds, > seed noise) |
|---|---|---|
| − sensors | +0.0128 (5/5, 5/5) | +0.0033 (4/5, 2/5) |
| − time gaps | +0.0143 (5/5, 5/5) | +0.0065 (5/5, 2/5) |
| window 32 | +0.0139 (5/5, 5/5) | **−0.0444 (5/5, 5/5)** |
| window 128 | +0.0005 (3/5, 2/5) | **−0.0136 (5/5, 5/5)** |
| events + gaps only | +0.0129 (5/5, 5/5) | +0.0034 (3/5, 2/5) |
| − position embeddings | – | **−0.0124 (5/5, 4/5)** |
| + LightGBM features | +0.0009 (2/5, 3/5; 3 seeds) | not run (#39) |

- **The Transformer gets better the less history it sees.** Window 32 is better than window 128,
  which is better than the full history, every fold, far beyond seed noise. The GRU is the reverse:
  window 32 costs it +0.014. Removing the learned position embeddings also helps (−0.012, 5/5).
  Together this suggests that the full-history Transformer handles long, absolutely-positioned
  inputs badly; it does not use the extra history the way the GRU does.
- **Window 32 Transformer (E116), uncalibrated 1.4582:** better than LightGBM (1.4807) and within
  ~0.013 of the GRU (1.4454 scaled / 1.4456 raw). But this is an ablation, chosen after seeing the
  scored folds, so it cannot replace E113 under our protocol (see "Needs my decision").
- **Inputs matter less to the Transformer than to the GRU:** removing sensors, time gaps, or both
  categoricals and sensors changes it by +0.003 to +0.007, mostly within seed noise (2/5 folds above
  it); the same removals cost the GRU +0.013 to +0.014 in 5/5 folds.
- All ablations remain overconfident (temperature helps by 0.003–0.005 in each).

### GPU 5–6. Generators and their diagnostics (done; training job 269616, rollouts job 269824)

**Training (fold 0, seed 0, events + log gaps only, early stopping on event NLL + gap NLL):**

| Run | Gap head | Fold-0 cutoff log loss (event head) | Δ vs E088 (same inputs, no gap head) | Inner-val gap NLL | Best epoch |
|---|---|---|---|---|---|
| E088 | none | 1.4549 | – | – | – |
| E120 (B) | 8 log-normals, censored | 1.4510 | −0.0039 | **1.127** | 49 |
| E121 (A) | 1 log-normal, censored | 1.4530 | −0.0019 | 1.158 | 45 |

- Modelling the gap does not cost event prediction; both are slightly better than E088 on fold 0
  (one fold, one seed: no fold agreement can be given, and the GRU's seed noise per fold is ~0.002).
- The mixture fits the gaps better than a single log-normal (gap NLL −0.031 nats per event).

**Rollouts:** fold 0's 1,300 validation prefixes, 10 rollouts × 30 events each, ancestral sampling.
Scored exactly like the references: each rollout of the half-B prefixes against half A's real
continuations, mean (± std) over the 10 rollouts. Gaps compared on the clipped scale. Steps 1–30
(per-block numbers in `results/tables/generation_diagnostics_fold0.csv`):

| Diagnostic (1–30) | Real B vs A (floor) | Transition sampler | **B, T = 1** | A, T = 1 | B, T = 0.8 | B, T = 1.2 |
|---|---|---|---|---|---|---|
| JS marginal | 0.0020 | 0.0019 | 0.0014 | 0.0008 | 0.0060 | 0.0033 |
| JS bigram | 0.0062 | 0.0064 | 0.0058 | 0.0049 | 0.0161 | 0.0132 |
| JS trigram | 0.0531 | 0.0889 | **0.0530** ± 0.0017 | 0.0518 | 0.0642 | 0.0679 |
| transition L1 | 0.092 | 0.102 | 0.093 | 0.087 | 0.167 | 0.186 |
| distinct-4 | 0.287 | 0.315 | 0.279 ± 0.003 | 0.278 | 0.204 | 0.351 |
| verbatim 10-gram share | 0.319 | 0.142 | **0.311** ± 0.007 | 0.312 | 0.446 | 0.199 |
| longest match (mean) | 12.98 | 10.56 | 12.95 | 12.95 | 14.70 | 11.35 |
| W1 log gap | 0.0146 | 0.0246 | **0.0079** ± 0.0018 | 0.0680 | 0.0174 | 0.0128 |
| W1 burst length | 0.0117 | 0.0520 | **0.0130** ± 0.0064 | 0.0318 | 0.0184 | 0.0160 |
| duplicate rate, steps 1–10 | – | 0.006 | 0.033 | 0.036 | 0.090 | 0.009 |

- **B at T = 1 sits at the real-vs-real floor on every event diagnostic**, including the trigram JS
  and distinct-4 that separate the transition sampler from real data (sampler 0.089 / 0.315).
- **No memorisation beyond real data:** its 10-gram overlap with training (0.311) and longest match
  (12.95) equal the real level (0.319, 12.98).
- **Timing: the mixture matters.** B's log-gap and burst distances are at the floor; A's single
  log-normal is 4.7× the floor on log gaps (0.068) and 2.7× on bursts, and worse for every common
  event type (per-event W1 0.065–0.081 vs B's 0.014–0.053). A and B are equal on event diagnostics,
  as expected (same event head).
- **Temperature sweep (B):** T = 0.8 loses diversity (distinct-4 0.20) and copies more (10-gram 0.45,
  above the real 0.32); T = 1.2 is more diverse (0.35) and copies less (0.20), but its transitions
  drift (L1 0.19). T = 1 is the closest to real data on every diagnostic.
- **One caveat:** rollouts of the same prefix repeat each other's first 10 events 3.3% of the time
  (sampler 0.6%). There is no real reference for this one.
- PLAN §6 listed the sweep as T = 0.7/1.3; I used your 0.8/1.2.
- Five random (not selected) examples: `results/tables/generation_examples_fold0.md`.

### CPU 3. Results tables and figures (done, job 269826, `src/report_tables.py`)

One table per report section, built from the run records (no prose):

| File | Contents |
|---|---|
| `report_1_baselines.csv` | uniform, transition table, template LR on the frozen folds |
| `report_2_lgbm_ablations.csv` | feature groups added to the current row / removed from all (25% rows), paired Δ |
| `report_3_model_comparison.csv` + figure | baselines, LightGBM, GRU, Transformer: CV ± fold std, Δ vs LightGBM and vs the best, temperature use, seed noise |
| `report_4_seq_ablations.csv` + figure | GRU and Transformer ablations side by side: Δ, folds agreeing, folds above seed noise |
| `report_5_ensemble*.csv` | ensembles: per-fold scores; weights per fold and seed |
| `report_6_generator_*.csv/.md` + figure | diagnostics per horizon block, event heads vs E088, 5 example continuations |

`run_all.sh` does not run `src/report_tables.py` yet (it would go last); I left `run_all.sh`
otherwise untouched, as asked.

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

Totals: **GPU ≈ 5.5 h** (budget 9), **CPU ≈ 19 h** (budget 30). Wall times from the job logs
(`sacct` was unavailable: its database refused connections all night).

| Job | What | Resources | Wall time | Use |
|---|---|---|---|---|
| 269480 | Transformer search, 1st submission (failed on its first batch) | 1 GPU | < 1 min | ~0.0 GPU-h |
| 269492 | Transformer search E089–E112 | 1 GPU, 8 CPUs | 88 min | 1.47 GPU-h |
| 269613 | Transformer final E113 | 1 GPU, 8 CPUs | 77 min | 1.28 GPU-h |
| 269614 | E082 rerun with verification | 1 GPU, 8 CPUs | ~14 min | 0.24 GPU-h |
| 269733 | Ensembles | 4 CPUs | ~4 min | 0.3 CPU-h |
| 269615 | Transformer ablations E114–E119 | 1 GPU, 8 CPUs | ~2.5 h | 2.50 GPU-h |
| 269616 | Generators E120 (B), E121 (A), fold 0 | 1 GPU, 8 CPUs | ~3 min | 0.05 GPU-h |
| 269824 | Generator rollouts + diagnostics | 4 CPUs | ~4 min | 0.3 CPU-h |
| 269826 | Results tables and figures | 1 CPU | < 1 min | ~0 |
| 269491 | E056 refit (cutoff + inner-validation predictions) | 16 CPUs | 68 min | 18.1 CPU-h |
| 269591, 269600 | notebook 06 (twice: wording, then section 5 text) | 4 CPUs | 1 min each | 0.1 CPU-h |

## 4. Failures

- **During the night: none.** Every job finished on its first submission.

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
- **The Transformer's window.** The window-32 ablation (E116, 1.4582) beats the final E113 (1.5001)
  by 0.044 in 5/5 folds, and it beats LightGBM. Under our protocol the final stays E113 (selected by
  the inner-validation search, which only searched full-history models). Options: (a) keep E113 and
  report the window result as an ablation finding; (b) treat the window as a hyperparameter and run a
  new, pre-registered search over it on the inner split (costs GPU time; it is tuning beyond
  tonight's list, so I did not do it).

## 6. Cluster queue

**At the end (03:53):** the queue is empty: no jobs of mine and none of yours. Last results commit: `8c2c658`; this report line is in the commit right after it (the last push of the night).

Jobs not submitted by me, seen tonight (none were touched):
- 23:12: none in the queue.
- 22:08 (before the night): 269478, 269489 `dof-eval-natural` and 269479 `dof-noise-floor` (ws-ia).
- 23:17: 269583 `dof-eval-split`, ws-ia, 4 CPUs, ws-l1-008 (running; gone by 23:20).
- 23:30: 269605 `mossy-check`, ws-ia, 8 CPUs, ws-l1-014 (running).
