# Numbers for the report

All numbers come from the final reproducibility run: `python3 jobs/run_all_chain.py --mode full` from an
empty `outputs/` (jobs 278355–278361 at commit `10312c2`, then 280762–280765 at `9804ebf`; DECISIONS #52,
#53). Every regenerated CV number equals the logged one to within 2e-8 (ensemble weights to within 1.7e-6).
Log loss throughout; lower is better. Δ = new − reference, so a negative Δ means the new model is better.
Fold-paired Δ: mean over the 5 frozen folds ± the std of the per-fold Δ, and the number of folds that agree
with the sign of the mean.

## 1. Test scores (scored once, `results/tables/test_scores.csv`, `baselines.csv`)

900 test sequences, each scored at its last observed event. SE = standard error of the mean over the
900 sequences. The CV score is the one of the same prediction rule. For the sequence models that is the
3 seeds temperature-scaled and log-averaged (DECISIONS #44). The test prediction also averages the
5 fold models (#45).

| Model | Run (CV) | CV log loss | Test log loss | SE (test) | Test − CV |
|---|---|---|---|---|---|
| Uniform (baseline) | E004 / E002 | 2.6391 | 2.6391 | – | 0.0000 |
| Transition table (baseline) | E005 / E003 | 1.7820 | 1.8071 | – | +0.0251 |
| Template logistic regression (baseline) | E006 / E001 | 1.7326 | 1.7525 | – | +0.0199 |
| LightGBM | E056 | 1.4807 | 1.4788 | 0.0430 | −0.0019 |
| GRU (seed-averaged) | E148 | 1.4362 | 1.4507 | 0.0435 | +0.0145 |
| Transformer E146 (seed-averaged) | E171 | 1.4442 | 1.4510 | 0.0433 | +0.0068 |
| **Final ensemble** (LightGBM + GRU + Transformer) | E169 | **1.4290** | **1.4414** | 0.0430 | +0.0124 |

Unrounded test scores: LightGBM 1.478811, GRU 1.450726, Transformer 1.451046, ensemble 1.441373.

- The baselines' test scores come from `src/run_baselines.py` (E001–E003). They are fitted on all
  training data, as the spec asks, and score each test sequence's last row, like the other models. Their
  CV column is the same model on the frozen 5-fold cutoffs (E004–E006). Their own 20% holdout
  (test-like rows) gave 1.7300 (logistic regression), 2.6391 (uniform) and 1.7753 (transition table).
- The uniform baseline is ln 14 = 2.6391 on any data.
- Every Test − CV gap is at most 0.35 test standard errors.
- The test ranking matches the CV ranking: ensemble < GRU < Transformer < LightGBM < baselines.
  GRU and Transformer are 0.0003 apart on the test set, where SE is 0.043.
- Test-time ensemble weights per fold are in `results/tables/test_ensemble_weights.csv`: LightGBM
  0.09–0.13, GRU 0.50–0.58, Transformer 0.33–0.41.

## 2. E146, seed-averaged CV score

| | CV log loss | std over folds | Δ vs single-seed mean | Folds |
|---|---|---|---|---|
| E146, single-seed mean, temperature-scaled | 1.4575 | | | |
| E146, 3 seeds log-averaged (E171, the rule used) | **1.4442** | 0.0085 | −0.0132 ± 0.0005 | 5/5 |
| E146, 3 seeds probability-averaged (E170) | 1.4444 | 0.0087 | −0.0130 ± 0.0004 | 5/5 |

Raw (not temperature-scaled): single-seed mean 1.4607; log-averaged 1.4464. Table:
`results/tables/report_5_seed_average_round2.csv`.

## 3. Transformers against LightGBM E056 (fold-paired)

LightGBM E056: CV 1.4807 ± 0.0044 (uncalibrated, as reported).

| Model | CV log loss | Δ vs E056 | Folds agreeing | Per-fold Δ (folds 0–4) |
|---|---|---|---|---|
| E113, mean of 3 seeds, raw | 1.5001 | +0.0194 ± 0.0056 | 5/5 | +0.0130, +0.0256, +0.0160, +0.0176, +0.0249 |
| E113, mean of 3 seeds, temperature-scaled | 1.4957 | +0.0150 ± 0.0060 | 5/5 | +0.0087, +0.0214, +0.0119, +0.0116, +0.0216 |
| E113, seed-averaged (E150) | 1.4824 | +0.0017 ± 0.0058 | 3/5 | −0.0057, +0.0071, −0.0014, +0.0005, +0.0081 |
| E146, mean of 3 seeds, raw | 1.4607 | −0.0200 ± 0.0065 | 5/5 | −0.0282, −0.0121, −0.0218, −0.0232, −0.0147 |
| E146, mean of 3 seeds, temperature-scaled | 1.4575 | −0.0232 ± 0.0050 | 5/5 | −0.0298, −0.0171, −0.0240, −0.0255, −0.0196 |
| E146, seed-averaged (E171) | 1.4442 | −0.0364 ± 0.0051 | 5/5 | −0.0433, −0.0306, −0.0376, −0.0383, −0.0322 |

For comparison: GRU E082, temperature-scaled, −0.0353 ± 0.0029 (5/5); seed-averaged (E148) −0.0444 ±
0.0030 (5/5); final ensemble E169 −0.0516 ± 0.0033 (5/5).

## 4. Transformer round-1 ablations against E113 (fold-paired)

Each ablation is one seed (seed 0), so it is compared with E113's seed-0 run on the same folds, raw
(`results/tables/report_4_seq_ablations.csv`). The last column counts the folds where |Δ| exceeds E113's
seed std in that fold.

| Ablation | Run | CV log loss | Δ vs E113 | Folds agreeing | Folds with \|Δ\| > seed std |
|---|---|---|---|---|---|
| No sensors (and no sensor missing masks) | E114 | 1.5059 | +0.0033 ± 0.0063 | 4/5 | 2/5 |
| No time gaps | E115 | 1.5091 | +0.0065 ± 0.0061 | 5/5 | 2/5 |
| History window 128 (from 256) | E117 | 1.4890 | −0.0136 ± 0.0071 | 5/5 | 5/5 |
| Events + time gaps only | E118 | 1.5060 | +0.0034 ± 0.0069 | 3/5 | 2/5 |

Also in the same table: window 32, E116: 1.4582, −0.0444 ± 0.0034 (5/5, 5/5). No position
embeddings, E119: 1.4902, −0.0124 ± 0.0061 (5/5, 4/5).

## 5. Generator event head against E088

Fold 0, seed 0, frozen cutoffs (`results/tables/report_6_generator_event_heads.csv`). E088 is the GRU with
the generator's inputs (events + log gaps) and no gap head.

| Run | Gap head | Cutoff log loss | Δ vs E088 | Inner-val gap NLL | Best epoch |
|---|---|---|---|---|---|
| E088 | none | 1.4549 | 0 | – | – |
| E120 (variant B) | 8-component censored log-normal mixture | 1.4510 | −0.0039 | 1.1271 | 49 |
| E121 (variant A) | single censored log-normal | 1.4530 | −0.0019 | 1.1581 | 45 |

These are single-fold, single-seed differences. E082's seed std per fold is about 0.002, so they are
within about 2 seed stds.

## 6. Generator diagnostics (fold 0, 30-event continuations, temperature 1)

Fold 0's held-out systems are split in two halves. The generator continues each half-B system's prefix
(10 rollouts), and the rollouts are scored against half A's real continuations over steps 1–30.
"Real vs real" is the floor: half B's real continuations against half A's (one draw). For
distinct 4-grams and 10-gram overlap the entries are the statistic itself, and the target is the real
value. Mean ± std over the 10 rollouts (`results/tables/report_6_generator_diagnostics.csv`).

| Metric (steps 1–30) | Real vs real | Transition sampler | Mixture B (E120) | Single log-normal A (E121) |
|---|---|---|---|---|
| Event-frequency JS | 0.0020 | 0.0019 ± 0.0005 | 0.0014 ± 0.0005 | 0.0008 ± 0.0004 |
| Trigram JS | 0.0531 | 0.0889 ± 0.0017 | 0.0530 ± 0.0017 | 0.0518 ± 0.0011 |
| Distinct 4-grams | 0.2868 | 0.3145 ± 0.0043 | 0.2785 ± 0.0034 | 0.2778 ± 0.0060 |
| 10-gram overlap with training | 0.3193 | 0.1415 ± 0.0090 | 0.3112 ± 0.0068 | 0.3121 ± 0.0094 |
| Burst-length W1 | 0.0117 | 0.0520 ± 0.0074 | 0.0130 ± 0.0064 | 0.0318 ± 0.0076 |
| Log-gap W1 | 0.0146 | 0.0246 ± 0.0041 | 0.0079 ± 0.0018 | 0.0680 ± 0.0032 |

Per 10-event block, and further metrics (bigram JS, transition L1, distinct 1–3, verbatim 5-grams,
longest match, gaps per event type, duplicate rate): same table.

The 100-event stress test is in `GENERATION_NOTES.md` and `results/tables/report_6_generator_stress*.csv`.

## 7. Temperature sweep (E120, steps 1–30)

| Metric (steps 1–30) | Real vs real | T = 0.8 | T = 1.0 | T = 1.2 |
|---|---|---|---|---|
| Event-frequency JS | 0.0020 | 0.0060 ± 0.0011 | 0.0014 ± 0.0005 | 0.0033 ± 0.0006 |
| Trigram JS | 0.0531 | 0.0642 ± 0.0022 | 0.0530 ± 0.0017 | 0.0679 ± 0.0018 |
| Transition L1 | 0.0920 | 0.1674 ± 0.0091 | 0.0925 ± 0.0075 | 0.1859 ± 0.0100 |
| Distinct 4-grams | 0.2868 | 0.2044 ± 0.0042 | 0.2785 ± 0.0034 | 0.3506 ± 0.0055 |
| 10-gram overlap with training | 0.3193 | 0.4461 ± 0.0076 | 0.3112 ± 0.0068 | 0.1986 ± 0.0049 |
| Longest match with training, mean | 12.98 | 14.70 ± 0.12 | 12.95 ± 0.08 | 11.35 ± 0.10 |
| Burst-length W1 | 0.0117 | 0.0184 ± 0.0112 | 0.0130 ± 0.0064 | 0.0160 ± 0.0058 |
| Log-gap W1 | 0.0146 | 0.0174 ± 0.0040 | 0.0079 ± 0.0018 | 0.0128 ± 0.0041 |
| Duplicate rollouts, steps 1–10 | – | 0.0899 | 0.0332 | 0.0088 |

T = 1 is at the floor on ordering and diversity. T = 0.8 is more repetitive (fewer distinct
4-grams, more copying from training, 9% duplicate rollouts). T = 1.2 is more diverse than real data and
worse on ordering (trigram JS, transition L1 about twice the floor).

## 8. Representative rollouts (E120, temperature 1)

These are the first 3 of the 5 random fold-0 prefixes in
`results/tables/report_6_generation_examples.md`. The prefixes were not selected. Each event is
followed by the gap before it, in time units. Event names are abbreviated to their first 4 letters per
word.

````
## System TR01084, prefix 96

```
last 10 prefix events: MAIN_CHEC(0.96) COOL_FAUL(0.23) EMER_STOP(1.18) COOL_FAUL(0.66) COOL_FAUL(1.04) COOL_FAUL(1.13) MAIN_CHEC(0.99) EMER_STOP(0.28) MAIN_CHEC(1.09) ROUT_CHEC(0.51)
real:        VIBR_WARN(1.53) VIBR_WARN(0.94) MAIN_CHEC(0.49) TEMP_WARN(1.91) MAIN_CHEC(0.47) TEMP_WARN(1.37) COOL_FAUL(0.56) MAIN_CHEC(0.99) EMER_STOP(0.42) TEMP_WARN(0.46) MAIN_CHEC(1.19) MAIN_CHEC(0.96) RECO(1.70) RECO(5.22) RECO(2.02) RECO(1.03) COMP_REPL(0.66) RECO(1.25) RECO(1.18) RECO(1.71) RECO(1.07) RECO(0.60) RECO(0.42) RECO(1.07) RECO(1.23) RECO(1.05) LOAD_DECR(1.16) RECO(0.41) LOAD_INCR(0.63) LOAD_INCR(2.90)
generated 1: MAIN_CHEC(1.24) COMP_REPL(1.82) RECO(0.70) RECO(0.09) RECO(2.08) RECO(1.78) RECO(1.07) RECO(0.10) RECO(1.46) RECO(0.67) RECO(0.31) MAIN_CHEC(0.65) RECO(0.61) RECO(1.28) RECO(1.38) RECO(1.04) RECO(1.30) SENS_RESE(0.89) RECO(0.18) RECO(1.72) RECO(0.69) LOAD_INCR(0.85) COOL_ACTI(0.19) COMP_REPL(1.09) RECO(1.10) ROUT_CHEC(2.24) LOAD_INCR(1.68) LOAD_DECR(0.40) RECO(0.30) LOAD_INCR(0.78)
generated 2: VIBR_WARN(3.97) TEMP_WARN(0.21) MAIN_CHEC(1.27) TEMP_WARN(0.52) TEMP_WARN(1.88) COOL_ACTI(0.27) VIBR_WARN(0.47) TEMP_WARN(1.11) TEMP_WARN(0.18) COOL_FAUL(0.20) COOL_FAUL(1.64) MAIN_CHEC(1.19) COOL_FAUL(2.13) COOL_FAUL(0.27) COOL_FAUL(0.56) COOL_FAUL(0.51) COOL_FAUL(1.02) COOL_FAUL(0.72) COOL_FAUL(0.34) COOL_FAUL(0.44) MAIN_CHEC(0.18) COOL_FAUL(1.17) COOL_FAUL(0.25) COOL_FAUL(3.17) TEMP_WARN(0.97) COOL_FAUL(1.70) TEMP_WARN(0.73) EMER_STOP(1.31) MAIN_CHEC(2.20) COOL_FAUL(0.34)
generated 3: MAIN_CHEC(0.59) VIBR_WARN(1.91) VIBR_WARN(0.98) VIBR_WARN(0.66) LOAD_DECR(1.26) VIBR_WARN(0.59) TEMP_WARN(0.49) TEMP_WARN(0.55) TEMP_WARN(1.08) TEMP_WARN(0.82) MAIN_CHEC(0.88) TEMP_WARN(0.24) TEMP_WARN(1.48) TEMP_WARN(2.29) COMP_REPL(1.37) TEMP_WARN(0.46) TEMP_WARN(0.44) TEMP_WARN(0.40) TEMP_WARN(0.61) TEMP_WARN(1.18) TEMP_WARN(0.79) CONT_ALER(0.89) TEMP_WARN(1.83) MAIN_CHEC(0.63) TEMP_WARN(2.08) EMER_STOP(1.52) MAIN_CHEC(0.82) TEMP_WARN(2.36) COOL_ACTI(1.15) COOL_FAUL(0.14)
```
## System TR01401, prefix 93

```
last 10 prefix events: RECO(1.59) RECO(0.07) RECO(0.83) RECO(0.39) COOL_FAUL(2.07) RECO(0.16) VIBR_WARN(1.18) TEMP_WARN(0.48) COOL_FAUL(1.66) COOL_FAUL(0.81)
real:        COOL_FAUL(0.31) COOL_FAUL(0.45) COOL_FAUL(0.40) COOL_FAUL(0.30) MAIN_CHEC(0.25) TEMP_WARN(0.71) COOL_FAUL(1.21) TEMP_WARN(0.96) COOL_FAUL(0.23) MAIN_CHEC(0.46) TEMP_WARN(0.50) VIBR_WARN(0.43) VIBR_WARN(1.25) TEMP_WARN(0.22) VIBR_WARN(1.67) EMER_STOP(0.27) MAIN_CHEC(1.09) VIBR_WARN(1.11) EMER_STOP(1.34) VIBR_WARN(0.39) MAIN_CHEC(0.58) MAIN_CHEC(0.11) MAIN_CHEC(0.86) VIBR_WARN(0.39) COOL_ACTI(0.88) PRES_WARN(0.39) TEMP_WARN(0.50) TEMP_WARN(1.11) COOL_FAUL(0.73) MAIN_CHEC(0.25)
generated 1: COOL_FAUL(0.13) COOL_FAUL(0.43) COOL_FAUL(0.54) COOL_FAUL(0.69) MAIN_CHEC(0.30) TEMP_WARN(1.61) TEMP_WARN(2.10) EMER_STOP(1.04) TEMP_WARN(2.06) VIBR_WARN(1.62) MAIN_CHEC(0.31) COOL_FAUL(0.33) MAIN_CHEC(0.69) VIBR_WARN(0.62) TEMP_WARN(0.24) TEMP_WARN(0.82) VIBR_WARN(0.41) TEMP_WARN(0.39) TEMP_WARN(0.29) MAIN_CHEC(0.38) TEMP_WARN(0.40) TEMP_WARN(0.34) EMER_STOP(1.00) MAIN_CHEC(0.35) VIBR_WARN(0.79) COMP_REPL(0.60) MAIN_CHEC(1.35) COMP_REPL(1.06) COOL_ACTI(1.18) MAIN_CHEC(0.92)
generated 2: COOL_FAUL(0.21) COOL_FAUL(0.85) COOL_FAUL(0.79) COOL_ACTI(1.56) LOAD_DECR(0.71) COOL_FAUL(0.08) MAIN_CHEC(0.22) TEMP_WARN(2.28) MAIN_CHEC(0.48) COOL_FAUL(0.78) TEMP_WARN(0.26) COOL_ACTI(0.62) TEMP_WARN(0.55) VIBR_WARN(0.52) TEMP_WARN(0.64) COOL_FAUL(0.98) COOL_FAUL(0.45) TEMP_WARN(0.15) COOL_FAUL(0.30) COOL_FAUL(0.58) COOL_FAUL(0.50) COOL_FAUL(0.25) COOL_FAUL(0.34) COOL_FAUL(0.15) COOL_FAUL(0.35) CONT_ALER(0.54) MAIN_CHEC(0.09) COOL_FAUL(0.45) VIBR_WARN(0.62) MAIN_CHEC(1.24)
generated 3: COOL_FAUL(0.55) COOL_FAUL(0.30) COOL_FAUL(0.62) TEMP_WARN(0.97) COOL_ACTI(0.51) MAIN_CHEC(0.16) MAIN_CHEC(0.37) SENS_RESE(0.85) TEMP_WARN(0.91) COOL_ACTI(1.93) TEMP_WARN(0.76) TEMP_WARN(0.44) TEMP_WARN(0.43) EMER_STOP(0.55) VIBR_WARN(0.11) MAIN_CHEC(0.50) MAIN_CHEC(0.36) MAIN_CHEC(0.51) MAIN_CHEC(1.07) RECO(1.10) RECO(1.65) RECO(0.59) ROUT_CHEC(0.32) COOL_FAUL(0.77) COOL_FAUL(0.13) RECO(0.85) RECO(0.40) RECO(0.70) RECO(0.43) RECO(2.12)
```

## System TR04730, prefix 117

```
last 10 prefix events: RECO(1.59) RECO(0.74) RECO(1.05) RECO(0.96) RECO(0.97) RECO(0.05) RECO(2.55) SENS_RESE(0.74) TEMP_WARN(0.86) COOL_ACTI(2.83)
real:        LOAD_INCR(0.83) PRES_WARN(0.84) MAIN_CHEC(0.59) LOAD_INCR(0.42) LOAD_DECR(0.89) CONT_ALER(2.54) MAIN_CHEC(0.42) TEMP_WARN(1.50) VIBR_WARN(0.78) COOL_ACTI(1.45) TEMP_WARN(1.61) TEMP_WARN(0.60) COOL_ACTI(0.96) VIBR_WARN(0.71) MAIN_CHEC(0.77) VIBR_WARN(1.58) VIBR_WARN(0.31) VIBR_WARN(0.38) COOL_ACTI(0.45) MAIN_CHEC(0.43) TEMP_WARN(1.24) VIBR_WARN(0.66) VIBR_WARN(0.30) VIBR_WARN(0.61) TEMP_WARN(2.47) TEMP_WARN(0.33) MAIN_CHEC(0.65) COOL_ACTI(2.02) COOL_FAUL(1.07) LOAD_INCR(1.38)
generated 1: TEMP_WARN(2.85) VIBR_WARN(2.11) MAIN_CHEC(2.28) VIBR_WARN(2.54) VIBR_WARN(1.57) COOL_FAUL(0.71) COOL_FAUL(0.49) COOL_FAUL(2.46) COOL_FAUL(0.92) COOL_FAUL(0.81) COOL_FAUL(1.40) LOAD_DECR(1.83) COOL_FAUL(1.44) COOL_FAUL(4.42) MAIN_CHEC(2.42) COOL_FAUL(1.49) COOL_FAUL(1.29) COOL_FAUL(0.56) COOL_FAUL(1.43) EMER_STOP(0.17) MAIN_CHEC(0.24) COOL_FAUL(1.21) COOL_FAUL(0.55) MAIN_CHEC(1.92) COOL_FAUL(3.11) COOL_FAUL(1.49) EMER_STOP(3.02) EMER_STOP(2.20) COOL_FAUL(1.23) EMER_STOP(0.36)
generated 2: MAIN_CHEC(2.43) EMER_STOP(0.95) COOL_ACTI(1.14) TEMP_WARN(1.62) MAIN_CHEC(1.91) COOL_ACTI(2.86) COOL_FAUL(0.87) EMER_STOP(0.95) COOL_FAUL(1.27) COOL_FAUL(0.79) COOL_FAUL(0.29) COOL_FAUL(1.53) COOL_FAUL(2.47) COOL_FAUL(0.71) COOL_FAUL(0.84) COOL_FAUL(2.06) COOL_FAUL(0.54) MAIN_CHEC(0.56) COOL_FAUL(0.83) MAIN_CHEC(0.91) COOL_FAUL(0.90) COOL_FAUL(0.28) COOL_FAUL(0.55) COOL_FAUL(1.33) COOL_FAUL(1.23) COOL_FAUL(3.67) COOL_FAUL(1.58) MAIN_CHEC(1.42) MAIN_CHEC(0.55) LOAD_DECR(2.33)
generated 3: MAIN_CHEC(2.48) VIBR_WARN(0.65) TEMP_WARN(0.76) COOL_FAUL(0.10) VIBR_WARN(1.50) MAIN_CHEC(0.29) LOAD_INCR(0.72) COOL_FAUL(1.04) VIBR_WARN(0.99) MAIN_CHEC(0.87) COOL_FAUL(3.69) TEMP_WARN(2.01) COOL_FAUL(2.40) COOL_FAUL(0.21) COOL_FAUL(0.70) COOL_FAUL(1.62) COOL_ACTI(0.11) MAIN_CHEC(1.22) COOL_FAUL(1.44) COOL_FAUL(3.43) COOL_FAUL(3.43) COOL_FAUL(2.15) COOL_FAUL(0.81) COOL_FAUL(2.12) TEMP_WARN(1.68) TEMP_WARN(1.26) COOL_FAUL(0.51) COOL_FAUL(1.15) MAIN_CHEC(1.80) COOL_FAUL(2.64)
```
````

## 9. Figures for the report

From `results/figures/`:

- **Figure 1 (event frequencies or transition matrix):** `eda_transition_matrix.png`. There is no
  event-frequency figure.
- **Figure 2 (log loss per class):** `e082_loss_by_class.png` (GRU E082 against LightGBM E056 per next
  event; numbers in `results/tables/e082_vs_e056_per_class.csv`).

Others that may fit: `report_3_model_comparison.png` (CV per model), `report_4_seq_ablations.png`,
`report_6_generator_diagnostics.png`, `e082_loss_by_position_gap.png`, `val_loss_by_position.png`, and for
the final ensemble (§10) `e169_loss_by_class.png` and `e169_vs_e148_per_class.png`.

`report_3_model_comparison.csv` and its figure take the final models from `configs/final.yaml` (#54),
so they list E146 as the Transformer: 1.4575 CV, the mean of its 3 seeds, temperature-scaled (job
285158). The test-score table compares with the seed-averaged CV instead (E171, 1.4442), because the
test predictions average the seeds.

## 10. Error analysis of the final ensemble (E169, CV predictions)

Notebook 06, section 6 (job 286439; DECISIONS #55). The ensemble is rebuilt from its members' saved
cutoff and inner-validation predictions with `src/ensemble.py`'s functions; its per-fold scores equal
E169's logged ones (to 1e-9) and the refitted weights equal the logged weights. Compared with the
seed-averaged GRU E148, the GRU as it enters the ensemble. Tables: `results/tables/e169_*.csv`.

**Overall.** E169 1.4290 vs E148 1.4362: Δ −0.0072, 5/5 folds (per fold −0.0080, −0.0061, −0.0063,
−0.0086, −0.0069). Top-1 accuracy 0.539 vs 0.537.

**By group of true next events** (fold-paired Δ = E169 − E148; contribution = share × Δ):

| Group | Share of examples | Share of E169's loss | E148 loss | E169 loss | Δ | Folds | Contribution |
|---|---|---|---|---|---|---|---|
| Rare: CONTROL_ALERT, ROUTINE_CHECK, PRESSURE_WARNING, SENSOR_RESET, LOAD_DECREASE (< 2% each) | 6.4% | 16.0% | 3.580 | 3.563 | −0.0171 ± 0.0121 | 5/5 | −0.0011 |
| Warning/check: MAINTENANCE_CHECK, VIBRATION_WARNING, TEMP_WARNING | 36.7% | 39.1% | 1.523 | 1.520 | −0.0035 ± 0.0038 | 4/5 | −0.0013 |
| Other six events | 56.9% | 45.0% | 1.138 | 1.130 | −0.0084 ± 0.0014 | 5/5 | −0.0048 |

**Per true next event**, sorted by Δ (members seed-averaged as in the ensemble; LightGBM uncalibrated):

| True next event | Share | LightGBM | GRU (E148) | Transformer (E171) | E169 | Δ E169 − E148 | Folds E169 worse |
|---|---|---|---|---|---|---|---|
| SENSOR_RESET | 1.3% | 3.180 | 3.124 | 3.056 | 3.086 | −0.0367 ± 0.0194 | 0/5 |
| COOLING_ACTIVATED | 4.5% | 2.277 | 2.197 | 2.142 | 2.168 | −0.0308 ± 0.0268 | 1/5 |
| LOAD_DECREASE | 1.9% | 3.334 | 3.287 | 3.239 | 3.257 | −0.0306 ± 0.0220 | 1/5 |
| PRESSURE_WARNING | 1.4% | 3.808 | 3.741 | 3.696 | 3.716 | −0.0249 ± 0.0211 | 1/5 |
| COMPONENT_REPLACED | 4.7% | 2.591 | 2.493 | 2.448 | 2.470 | −0.0233 ± 0.0097 | 0/5 |
| LOAD_INCREASE | 3.4% | 2.849 | 2.802 | 2.775 | 2.780 | −0.0218 ± 0.0178 | 1/5 |
| VIBRATION_WARNING | 11.1% | 1.564 | 1.525 | 1.510 | 1.509 | −0.0158 ± 0.0102 | 0/5 |
| COOLING_FAULT | 9.1% | 1.099 | 1.030 | 1.020 | 1.019 | −0.0123 ± 0.0110 | 1/5 |
| RECOVERY | 30.9% | 0.471 | 0.452 | 0.463 | 0.446 | −0.0053 ± 0.0030 | 0/5 |
| TEMP_WARNING | 11.6% | 1.494 | 1.472 | 1.498 | 1.467 | −0.0043 ± 0.0079 | 2/5 |
| CONTROL_ALERT | 0.8% | 4.381 | 4.254 | 4.279 | 4.261 | +0.0051 ± 0.0229 | 2/5 |
| MAINTENANCE_CHECK | 14.0% | 1.612 | 1.565 | 1.618 | 1.572 | +0.0071 ± 0.0098 | 3/5 |
| EMERGENCY_STOP | 4.3% | 2.484 | 2.372 | 2.453 | 2.397 | +0.0250 ± 0.0215 | 5/5 |
| ROUTINE_CHECK | 0.9% | 4.034 | 3.966 | 4.071 | 3.995 | +0.0276 ± 0.0183 | 5/5 |

- **Largest gains per example** are on mid-rare events where the Transformer beats the GRU:
  SENSOR_RESET, COOLING_ACTIVATED, LOAD_DECREASE, PRESSURE_WARNING, COMPONENT_REPLACED (−0.023 to
  −0.037). The Transformer is worse overall (1.4442) but better than the GRU on 8 of the 14 events.
- **Largest gains in total:** VIBRATION_WARNING −0.0018, RECOVERY −0.0016, COOLING_ACTIVATED −0.0014,
  COOLING_FAULT and COMPONENT_REPLACED −0.0011 each.
- **On four events the ensemble beats all three members:** VIBRATION_WARNING, COOLING_FAULT, RECOVERY
  and TEMP_WARNING.
- **Does it lose?** On four events on average:
  - consistently on ROUTINE_CHECK (+0.028) and EMERGENCY_STOP (+0.025), worse in 5/5 folds each;
  - within the fold noise on MAINTENANCE_CHECK (+0.007, 3/5) and CONTROL_ALERT (+0.005, 2/5).
- **Why it loses there:** on these four events both LightGBM and the Transformer are worse than the
  GRU, and the weights are one set per fold (GRU 0.50–0.58), not per event.
- **The losses are small next to the gains:** they add up to +0.0024, against −0.0097 from the other
  ten events. 22 of the 70 (event, fold) cells are worse.
- **Per example:** the ensemble is worse on 51.2% of the examples (by +0.071 on average) and better on
  the rest (by −0.090).
- **Last observed event:** the ensemble is better after 13 of the 14 events. After CONTROL_ALERT it is
  worse: +0.014, 4/5 folds, 237 examples. Loss after RECOVERY 1.02; after a rare event 1.85–2.07, as for
  the GRU.

**Unchanged from the GRU (notebook 06, sections 1–5).**
- The rare events are predicted at their base rate: the largest gap between mean predicted probability
  and frequency over the 14 events is 0.0027. When CONTROL_ALERT, ROUTINE_CHECK or PRESSURE_WARNING
  occurs, the ensemble never ranks it first.
- The warning/check events stay at about 1.5.
- **Worst 1%** (325 examples): 86% are also in E148's worst 1%, and 60% have a rare true event.
  - They are confident mistakes: entropy 1.28 vs 1.45 on average; mean p(true) 0.004.
  - The transitions are rare in training too: median p(true | last event) 1.4%; 27% have
    p(true | last event) below 1%.
  - In the eight worst cases every member gives the true event at most 0.004.
- **Calibration:**
  - Top-class accuracy is within 0.012 of the confidence in every band from 0–0.2 to 0.98–1.0.
  - Expected calibration error 0.0053, against 0.0066 for E148.

**For the report:** the GRU's error analysis (Figure 2) describes the final model's failure modes too.
The ensemble adds a broad, consistent gain of 0.007 on top of the GRU, mostly from the Transformer on
mid-rare and warning events. It gives part of that back on ROUTINE_CHECK and EMERGENCY_STOP.
