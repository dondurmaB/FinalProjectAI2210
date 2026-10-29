# PLAN: EventFlow

Starting direction, based on the spec and `notebooks/01_eda.ipynb`. Choices were settled on
2026-10-28 and are recorded in `DECISIONS.md`; this file matches them.

## 1. Validation strategy

**Problem with the template split.** It scores every row of the held-out sequences. Most of those
rows sit at positions the test never asks about (prefix < 90 or > 250), and the next-event mix
depends on position (EDA §3). A model can win there and lose on the test.

**Proposal: 5-fold grouped CV with test-like cutoffs.**
- Split the 6,500 training sequences into 5 folds by `sequence_id` (seeded shuffle). No system is
  ever in both train and validation.
- Training uses every row of the training-fold sequences, because more supervision is cheap and
  does not leak.
- Validation scores only test-like prediction points. In each validation sequence, draw R = 5
  cutoffs from its valid range [90, min(220, length − 1)], and predict the event right after each
  cutoff. Cutoff lengths are weighted so that, pooled over all systems, they are uniform on 90–220
  like the test prefixes (KS p = 0.89). Plain per-system uniform sampling would skew them early
  (median 129 vs 155), because 77% of systems are shorter than 221 events. See
  `notebooks/02_validation.ipynb`.
  The 900 test prefixes span 90–220 (median 155, close to uniform). The spec's upper bound of 250
  is never reached. Every training sequence has 120–250 events, so all of them have valid cutoffs.
  The draw is seeded and frozen in a file, so every model is scored on the same points.
- Test cutoffs look random with respect to event type: the last test event's distribution matches
  training at the same positions (JS 0.0017, about the sampling noise for 900 samples). Random
  cutoffs are therefore a faithful imitation.
- The headline number is the mean over folds (± std). The all-rows score is kept as a secondary
  column, because it is less noisy and good for quick checks.
- For deep models, tune on fold 0 only, then confirm the chosen config on all 5 folds.

**Does local validation track the test?** The first check already looks reasonable. On the
template's single split, scored at positions 90–250, the baselines give 1.730 (LR) and 1.775
(transition table), against 1.753 and 1.807 on the test set: about 0.02–0.03 optimistic, within
one standard error. The full check is to score the three reference baselines with this exact
protocol. Their CV scores should land within about 0.04 of the published test scores
(2.64 / 1.81 / 1.75). That tolerance is roughly 1 standard error of a 900-sample log-loss mean.
We also report the spread of the CV score over bootstrap resamples of 900 validation points. Any
two models that differ by less than that spread are reported as tied. The test set is scored once
per final model, at the end.

## 2. Feature engineering

These features are for the classical model. The sequence models get raw per-step inputs instead.
Every feature at row t is computed from rows ≤ t of the same sequence: rolling windows end at t,
expanding statistics use cumulative sums, and fill-forward only looks back. Scalers and encoders
are fitted on the training fold.

**Expected to matter most (EDA evidence):**
1. **Event history beyond the last event.** The previous event adds 0.11 nats of information about
   the next event on top of the current one, the largest extra signal in the data. n-gram tables
   go 1.775 (1 event) → 1.675 (2) → 1.651 (3), then get worse at 4–5 events because the counts
   become too sparse. Features: lags 1–5 of the event type; counts of each event type in the last
   10/30 events and since the start; events and time since the last occurrence of each type. These
   reach further back than a count table can without running out of data.
2. **Sensors as trends and as deviations from the system's own normal.** Coolant flow, vibration,
   efficiency and temperature each add 0.015–0.03 nats beyond the event type. 20–48% of each
   sensor's variance is between systems, so a reading is more informative relative to that system's
   running mean (expanding z-score). Vibration, pressure and control signal drift upward along the
   sequence and coolant flow and efficiency drift down (|r| 0.1–0.2), so we add deltas and slopes over
   the last 5/20 events.
3. **Local event rate.** Mean of the last 10 gaps: 0.014 nats; last gap: 0.008 nats. Events are
   slightly *more regular* than Poisson (burstiness −0.16) and gaps cluster only mildly (lag-1
   autocorrelation 0.10), so we expect modest gains.
4. **Position** (`event_index`, 0.018 nats). Mostly a warm-up effect in the first ~30 events, which
   is outside the test range.

**Expected to help little; kept only as ablations ("what didn't help" in the report):**
- *Missingness indicators.* About 1.5% per sensor, uniform across event types and systems, not
  persistent in time (P(missing | previous missing) ≈ base rate), and MI with the next event ≈ 0.
  This looks like missing completely at random. Plan: impute from the past (forward fill) or let
  LightGBM handle NaN.
- *System context.* `device_family`, `firmware_channel`, `shift_code`, `operator_group`: ≤ 0.001
  nats. `subsystem` is a deterministic function of the event type (0 extra).
- *Noise channels.* `telemetry_ch_1–4`, `ambient_index`, `acoustic_level`: ≈ 0 information.
- *Redundant probes.* Vibration A/B r = 0.80, temperature A/B r = 0.61. Averaging each pair reduces
  noise. Their disagreement (|z| > 5 in 0.6% of rows, with episodes 25× more likely to persist than
  chance) is a candidate "temporarily unreliable" flag.

## 3. Models

| # | Model | How it uses the data | Strengths | Weaknesses |
|---|---|---|---|---|
| C1 | **LightGBM** (multiclass) on engineered history features at each prediction point | One row = a fixed-size summary of the prefix (§2) | Strong on tabular data, handles NaN natively, fast to tune, interpretable via feature importance | History only through features we design; window sizes are hand-picked |
| D1 | **GRU** over the event sequence | Per step: event + categorical embeddings, sensors + missing-value masks, log time gap. Causal, so a single pass predicts the next event at every position (teacher forcing) | Learns its own summary of the whole history; cheap per step; natural autoregressive generator | Information from early events fades in a fixed-size state; slow to train sequentially |
| D2 | **Causal Transformer** (decoder-only, masked self-attention, time-aware positional encoding) | Same per-step inputs as D1, attends directly to any earlier event in a context window | Direct access to distant events and motifs; parallel training | Needs more data and regularisation; quadratic in context length, so the window is capped (e.g. 256) |

C1 against D1/D2 is "hand-made summary vs learned summary". D1 against D2 is "recurrent state vs
attention". The order-k Markov table (EDA §3) is kept as an extra reference point, not as one of
the three compared models.

## 4. Tuning and experiment tracking

- Every run is defined by a YAML file in `configs/` and logged as one row of
  `experiments/experiment_log.csv` by `src/experiment_log.py` (id, git commit, features,
  validation, hyperparameters, CV mean/std, notes).
- Same folds, same frozen cutoff points, same seed list for every model.
- Equal-ish budget: random search with about 30 trials per model family on fold 0, on the main
  hyperparameters only. LightGBM: leaves, learning rate, min child samples, feature/bagging
  fraction. GRU/Transformer: hidden size, layers, dropout, learning rate, context length.
- Early stopping uses an inner split of the training fold, never the validation fold.
- Deep models: the final config is run with 3 seeds and we report mean ± std.

## 5. Ablations and error analysis

One factor at a time, on the final pipeline, with the CV protocol:
- **Features (C1):** drop each group: sensors, missingness indicators, time gaps, windowed counts,
  time-since-last-event-X, system context. Also history length 1 / 5 / 20 / full.
- **Sequence models:** context truncated to 8 / 32 / 128 / 256 events; no time input; no sensors
  (events only); Transformer without the time encoding.
- **Error analysis:** per-class log loss and confusion, loss by prefix length, by device
  family/firmware, around missing or unreliable sensor episodes, reliability diagrams, and the 20
  worst sequences inspected by hand.

## 6. Generative analysis

- **Generator:** reduced D1 (GRU) on events + log time gaps only, because sensors are unknown after
  the first generated step. Two heads: a softmax over the next event and a log-normal mixture over
  the next gap.
- **Sampling:** ancestral sampling at temperature 1.0 (the main setting), compared with T = 0.7
  and top-p = 0.9. No greedy decoding.
- **Setup:** 300 held-out validation sequences, cut at a test-like position, each with at least 50
  real events after the cut. 10 rollouts × 50 steps per prefix.
- **Diagnostics** (generated vs real continuations, each reported at horizons 1–10 / 11–25 / 26–50):
  1. *Marginal:* JS divergence between event-frequency distributions.
  2. *Ordering:* JS divergence of bigram and trigram distributions, plus the L1 distance between
     transition matrices.
  3. *Diversity/memorisation:* distinct-n, the duplicate rate among the 10 rollouts of a prefix,
     and the normalised edit distance from each rollout to its nearest training subsequence.
  4. *Timing:* Wasserstein distance on log gaps, and the burst-length distribution.
- **References:** a first-order Markov sampler (does the model learn more than local
  transitions?) and real-vs-real (two disjoint sets of real continuations) as the noise floor.

## 7. Calibration

- Select every model on log loss, never on accuracy (early stopping included).
- Temperature scaling: one scalar T fitted on an inner split of the training fold, then applied to
  the validation fold. We report before/after.
- A probability floor (ε = 1e-4, then renormalise) as a safety net against a single −log(0).
- Average seeds/folds for the final predictions; averaging probabilities reduces overconfidence.
- Reliability diagrams and expected calibration error in the error analysis.

## 8. Milestones

1. Setup, baselines, EDA, plan (done).
2. Validation harness (folds + frozen test-like cutoffs) and baselines re-scored with it.
3. Feature pipeline + LightGBM; feature ablations.
4. GRU; then the Transformer.
5. Tuning under equal budgets; final 5-fold comparison; calibration.
6. Generative analysis.
7. One test evaluation of the final models; error analysis; report and slides; oral-exam rehearsal.

Currently solo, so one person owns everything. Rough budget at 5–10 h/week over more than 4 weeks:
milestones 2–3 in week 1, milestone 4 in weeks 2–3, milestones 5–6 in week 4, milestone 7 in the
final week. If teammates join, split as **A**: validation harness, features, LightGBM, ablations
· **B**: GRU, generation study · **C**: Transformer, calibration, error analysis. Everyone still
reviews and must be able to explain all of it.

**Workflow** (DECISIONS #5–6): one numbered notebook per stage: `02_validation`,
`03_lightgbm`, `04_gru`, `05_transformer`, `06_ablations`, `07_generation`, `08_final_test`.
Shared code lives in `src/`, and `run_all.sh` executes the notebooks in order on the cluster.
