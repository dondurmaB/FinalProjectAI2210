# Oral exam preparation

Questions an examiner is likely to ask, part by part, each with a short answer and the evidence behind
it. Numbers are cross-validated log loss on the frozen folds unless marked "test"; lower is better.
Δ means "new minus reference", so a negative Δ is an improvement. "5/5" means the change went the same
way in all five folds. Sources: `REPORT_NUMBERS.md`, `DECISIONS.md` (#n below), `experiments/experiment_log.csv`
(E-numbers), `results/tables/`.

---

## 1. The data and what the EDA found

**Q: What does the data look like?**
6,500 training systems with complete histories of 120–250 events, and 900 test systems cut off
somewhere between event 90 and 220. Every row is one event: its type (14 classes), a timestamp,
categorical context (subsystem, severity, shift, operator group, device family, firmware channel) and
16 sensor readings. The task is the probability of each of the 14 possible next events.
*Evidence:* `results/tables/eda_summary.json`; training lengths: median 185 (5%–95%: 126–244); test
prefixes: median 155 (96–212).

**Q: Which events are common, and does that matter?**
RECOVERY is the next event about 31% of the time, then MAINTENANCE_CHECK (14%), TEMP_WARNING (12%),
VIBRATION_WARNING (11%) and COOLING_FAULT (9%). Five classes are under 1.5% each (CONTROL_ALERT,
ROUTINE_CHECK, SENSOR_RESET, PRESSURE_WARNING, LOAD_DECREASE). Rare classes are where the models are most
uncertain, and a confident miss there is expensive in log loss.
*Evidence:* `results/tables/e082_vs_e056_per_class.csv` (`share` column).

**Q: What carries information about the next event?**
Mostly the event history. Given the current event, knowing the previous one adds 0.11 bits about the
next event; the best sensor adds 0.03 bits, and the other categoricals almost nothing. An n-gram model
gets better up to order 3 (1.651) and then worse (order 4: 1.705, order 5: 1.792), so longer history
helps but can't simply be enumerated: it needs summarising. That's what motivated the history features
and the sequence models.
*Evidence:* `eda_summary.json`: `info_beyond_event`, `ngram_logloss_testlike`.

**Q: What about the sensors, missing values and "unreliable" readings?**
Each sensor is missing about 1.6% of the time, at random: missingness tells you nothing about the next
event (mutual information 0.0001 bits). The probes come in redundant pairs (vibration 0.80
correlation, temperature 0.61), and the two probes disagree strongly in about 0.6% of rows. Six
sensors (ambient, acoustic, four telemetry channels) look like noise, so the engineered sensor
features use the other 10.
*Evidence:* `eda_summary.json` (`missing`, `top_sensor_correlations`, `probe_disagreement_*`);
`src/features.py` (`SIGNAL_SENSORS`).

**Q: What about timing?**
The median gap between events is about 0.96 time units, and the recorded gaps are clipped to
[0.05, 7.5]. Consecutive gaps are only weakly related (lag-1 autocorrelation of log gaps 0.10), and the
gap length depends on the event type. That's why the generator models the gap conditioned on the
next event.
*Evidence:* `eda_summary.json` (`gap_median`, `log_gap_lag1_autocorr`); #10, #41.

---

## 2. The metric

**Q: Why log loss and not accuracy?**
The task asks for a probability distribution, and log loss scores the whole distribution: it is the
average of −log(probability given to the true event). Accuracy only looks at the top guess, so it
can't tell a calibrated 40% from an overconfident 99%. Log loss also punishes confident mistakes
hard, so calibration matters.
*Evidence:* spec §3.1.

**Q: What does a log loss of 1.44 mean in plain terms?**
exp(−1.44) ≈ 0.24: on average (geometric mean) the model gives the true next event about a 24% chance,
against 7% (1/14) for uniform guessing, whose log loss is ln 14 = 2.64. Another way: e^1.44 ≈ 4.2, so
the model is as uncertain as choosing among about 4 equally likely events instead of 14. Its top
guess is right about 53% of the time.
*Evidence:* test ensemble 1.4414; GRU accuracy 0.52–0.56 per position bin (`e082_loss_by_position.csv`).

**Q: Why is ~1.44 the floor? Can't a better model get much lower?**
The events look genuinely random given the history: even the best models stay near 1.43 in CV, and
the three model families, built in very different ways, end up within 0.04 of each other. We can't
prove what the irreducible loss is, but each extra gain got smaller and smaller (ensemble vs best
single model: −0.007).

---

## 3. Validation

**Q: Why a grouped split by system and not a time split?**
The test set consists of *different systems*, not a later period of the same systems. So the question
is "how well do we predict a system we have never seen?", and grouping by `sequence_id` answers exactly
that: no system is ever on both sides. Each system has its own clock starting near 0, so there's no
shared calendar to split on.
*Evidence:* #8; `src/validation.py`.

**Q: Why score only "test-like cutoffs" instead of every row?**
The test asks only about positions 90–220, and the next-event mix depends on position (early in a
history is different). Scoring every row would reward models that are good at positions the test
never asks about. So each validation system is scored at 5 frozen cutoffs in its valid range.
*Evidence:* #8; `data/splits/folds_cutoffs.csv`; `PLAN.md` §1.

**Q: Why are the cutoffs weighted?**
77% of systems are shorter than 221 events, so drawing each system's cutoffs uniformly from its own
range would pile them up early (median 129 instead of the test's 155). Weighting the draw makes the
pooled prefix lengths uniform on 90–220, like the test (Kolmogorov–Smirnov p = 0.89). We used only the
test *prefix lengths* for this, never test labels.
*Evidence:* #8, #13b; `notebooks/02_validation.ipynb`; `val_cutoff_lengths.png`.

**Q: Did you check that validation tracks the test?**
Yes, with the three spec baselines: their CV scores (2.639, 1.782, 1.733) are close to their published
test scores (2.64, 1.81, 1.75). The sensitivity checks E007–E012 (training positions, cutoff scheme)
moved the baselines by at most 0.006.
*Evidence:* E004–E006, E007–E012; `report_1_baselines.csv`.

**Q: What is the "inner split" and why do you need it?**
Inside each training fold we hold out 10% of the training systems (grouped). Everything that is
*fitted to validation data* uses that inner part: early stopping, temperatures, ensemble weights and
the ranking of tuning trials. Fold k's own validation systems are only ever used for the reported
score, so the CV number isn't biased by selection.
*Evidence:* #17, #27; `src/models/lgbm.py` (`inner_split`).

**Q: Five folds, five cutoffs each: aren't those examples correlated?**
Yes, cutoffs from the same system are correlated, which is why we never treat them as independent for
significance. We compare models fold by fold on identical examples and report how many of the 5 folds
agree, rather than claiming a p-value.
*Evidence:* #18.

---

## 4. Features (LightGBM)

**Q: What features did you build, and which ones mattered?**
Eight groups, each computed only from rows up to the current one: current row, position, lags (last
5 events), counts (event shares in the last 10/50 events and since the start), recency (events and
time since each event type last occurred), time (gap statistics, event rate), sensors (deviation from
the system's own past, trend, probe disagreement) and missing-value counts. Recency is the most
important: added to the current row alone it improves 1.723 → 1.535 (Δ −0.188), and removing it from
the full set costs +0.043, by far the largest removal effect.
*Evidence:* E013–E031; `report_2_lgbm_ablations.csv`.

**Q: Why does recency matter so much?**
Recency compresses the *whole* history into 28 numbers: how long ago each event type last
happened, in events and in time. The EDA showed that longer history helps, but enumerating it
(n-grams) overfits beyond order 3. Recency, together with counts, gives the model long memory without
that blow-up. Lags alone become almost redundant once recency and counts are there (removing lags:
+0.003).
*Evidence:* E019 vs E015; E027 vs E013; E025.

**Q: What didn't help?**
Missing-value flags (add: −0.0002, 3/5 folds; remove: +0.0009, 3/5): consistent with the EDA finding
that missingness is random. Position features help very little (add −0.005, remove +0.0004). Sensors
help on their own (add −0.041) but add little once the history is there (remove +0.003). And
giving the GRU our LightGBM features didn't help (E083: +0.0009, 2/5 folds).
*Evidence:* E016, E022, E024, E029, E030, E083.

**Q: Caveat on those numbers?**
The feature ablations train on a fixed 25% of rows to keep 90 fits affordable, so their absolute
scores are about 0.02 worse than the full model (E013 1.508 vs E014 1.486). Only the paired Δs between
them should be compared.
*Evidence:* #19.

**Q: How do you know the features don't leak the future?**
Every feature for row t uses rows ≤ t of the same system only, and nothing depends on the total
length. `tests/test_no_leakage.py` checks this by recomputing features on truncated sequences and
requiring identical values.
*Evidence:* #16; `tests/test_no_leakage.py`.

---

## 5. The models

**Q: How does each model use the data?**
- **LightGBM**: one row per prediction point, with hand-made history features; gradient-boosted trees
  output 14 class probabilities. The history only enters through our features.
- **GRU**: reads the raw sequence step by step (event embedding, other categoricals, standardised
  sensors with missing masks, log gap) and keeps a learned hidden state; the state at step t predicts
  event t+1.
- **Transformer**: the same per-step inputs, but each step *attends* to the previous steps in a window
  (causal mask) instead of carrying a state, with learned position embeddings.
Both deep models predict every position in one pass and are trained on all positions.
*Evidence:* #9, #24, #26, #38; `src/models/`.

**Q: Why these three?**
They're three genuinely different ways to use history: a summary we design (LightGBM), a summary the
network learns sequentially (GRU), and direct access to past steps (attention). That spans the
classical vs deep requirement and the recurrence vs attention question.
*Evidence:* #9; spec §4.2.

**Q: Why does the GRU beat LightGBM?**
The GRU learns its own summary of the history and uses all of it, including raw sensor sequences.
It beats LightGBM by 0.035 (5/5 folds), and it's better on every one of the 14 classes, most on rare,
hard ones (CONTROL_ALERT −0.11, EMERGENCY_STOP −0.10). Feeding it our features adds nothing (E083), so
it already captures what they encode and more.
*Evidence:* #34; `e082_vs_e056_per_class.csv`; E083.

**Q: Why did the Transformer need a short window?**
With the full history (window 256), the first Transformer (E113, 1.4957 temperature-scaled) was even
worse than LightGBM. The ablation with a 32-event window was much better (E116: −0.044, 5/5 folds), so
the second search round included the window, and its winner uses 32 events (E146: 1.4575; seed-averaged
1.4442). Our explanation, not proven: most of the signal is recent, and with a long window the attention
has many irrelevant positions to fit with only ~5,000 training systems per fold. The GRU behaves the
opposite way (window 32 hurts it: +0.014), probably because its state already fades old information gradually.
*Evidence:* E113, E116, E086, E146; #46.

**Q: What is the position-embedding interaction?**
At full history, removing position embeddings *helped* (E119: −0.012, 5/5). In round 2 at window 32,
the best trials all *kept* them (with: mean inner-validation 1.452; without: 1.542). So whether
positions help depends on the window: in a short window the embedding says how much context a step
has, while at full history it encodes the absolute event index, which the model may overfit. Our
one-factor-at-a-time ablations couldn't detect this, and we report it as a limitation.
*Evidence:* #50.

**Q: Strengths and weaknesses of each?**
LightGBM: fast, robust, already calibrated (T ≈ 1), interpretable features; but limited to the
summaries we design. GRU: best single model, stable over seeds (per-fold seed std 0.0018); but
sequential, so slower to train, and harder to interpret. Transformer: the most flexible; but sensitive
to window and positions, needed a second search round, and is less stable over seeds (E113 0.0039).

---

## 6. Tuning and fair comparison

**Q: How did you tune, and was it fair across models?**
Each family got the same budget: 24 random-search trials, ranked by the inner-validation score, never
by the scored folds. LightGBM searched on all 5 folds because one trial was cheap; the deep models on
fold 0. The chosen configuration then ran on all 5 folds with 3 seeds.
*Evidence:* #20, #27, #38; E032–E055, E058–E081, E089–E112.

**Q: The Transformer got a second search round. Isn't that unfair to the GRU?**
Partly, and we say so. Round 2 (E122–E145, another 24 trials) was pre-registered before it ran, with
its inclusion rule fixed in advance, and was motivated by round 1's ablations showing the window
mattered more than any searched hyperparameter. The GRU never got a second round; with more time it
should get the same.
*Evidence:* #46.

**Q: Does ranking by the inner split give the same answer as ranking by CV?**
For LightGBM, where we have both for all 24 trials, the rankings agree (Spearman 0.96). So the inner
split is a faithful selection signal.
*Evidence:* #20; `lgbm_search.csv`.

**Q: How big is seed noise, and how do you handle it?**
Retraining the same GRU with a different seed moves a fold's score by about 0.002 (Transformer E113:
0.004; E146: 0.0025). Final models use 3 seeds. Ablations use seed 0 and are compared with the final's
seed-0 run, and an effect counts as real only if it exceeds the seed std in most folds.
*Evidence:* #28, #39; `report_4_seq_ablations.csv` (last column).

**Q: Why fold-paired comparisons?**
Scores vary between folds with a std of 0.004–0.009 (some folds are harder), which is bigger than many effects
we care about. Since every model is scored on exactly the same examples, the per-fold *difference*
cancels that, and its std is often 0.001–0.003.
*Evidence:* #18; e.g. GRU vs LightGBM Δ −0.035 ± 0.003, 5/5.

---

## 7. Calibration, seed averaging and the ensemble

**Q: What is temperature scaling, and did it help?**
It divides the logits by one number T, fitted on the inner split: T > 1 makes the model less
confident. It never changes the ranking of classes, only confidence. The rule was fixed in advance
(apply only if it helps in ≥ 4 of 5 folds). It helped the Transformers clearly (E113: Δ −0.0044, ECE
0.031 → 0.008), the GRU slightly (Δ −0.0002, ECE 0.0095 → 0.0073), and LightGBM not at all (T ≈ 1).
*Evidence:* #22, #32; E057, E082, E113, E146.

**Q: What does seed averaging do?**
Averaging the predictions of the 3 seeds is a free ensemble: GRU 1.4454 → 1.4362, Transformer E146
1.4575 → 1.4442, both 5/5 folds. Different seeds make different mistakes, and averaging smooths
out overconfident ones.
*Evidence:* #44; E148, E171.

**Q: Probability averaging or log-probability averaging?**
Probability averaging is an arithmetic mean; log-probability averaging is a normalised geometric mean.
We fixed a rule in advance ("whichever wins in more folds") and log-probability won in 5/5 folds for
both models, though only by 0.0002. It's applied to seeds, folds and the ensemble.
*Evidence:* #44; `seed_average_methods.csv`.

**Q: How is the ensemble built?**
Per fold, convex weights for LightGBM, the seed-averaged GRU and the seed-averaged E146 are fitted on
that fold's inner-validation predictions, then the ensemble is scored on the untouched fold. LightGBM
+ GRU gives 1.4328 (E160); adding E146 gives 1.4290 (E169), and E146 joined only because it passed a
rule fixed in advance: better by more than its seed noise in ≥ 4 of 5 folds (it did in 4/5).
*Evidence:* #46, #47, #51.

**Q: Isn't the ensemble overfitting the inner split?**
It fits just 2 free weights per fold on thousands of inner-validation rows, and it is scored on folds
it never saw. We also refitted temperatures and weights on separate halves of the inner systems:
the score moved by less than 0.0001 (E167: +0.00006, E168: −0.00003). And on the test set its gap to CV
(+0.012) is in line with the single models'.
*Evidence:* E167, E168; `ensemble_check.csv`.

**Q: Why does LightGBM still get weight when the GRU is better?**
Because it makes *different* mistakes. Its test-time weight is small (0.09–0.13), against GRU
0.50–0.58 and Transformer 0.33–0.41, but it still lowers the loss.
*Evidence:* `test_ensemble_weights.csv`.

---

## 8. Test results

**Q: What are the final test scores?**
Ensemble 1.4414; GRU 1.4507; Transformer E146 1.4510; LightGBM 1.4788; logistic regression 1.7525;
transition table 1.8071; uniform 2.6391. The test ranking matches the CV ranking. The test set was
scored once, by one script, with a lock file that stops a second run.
*Evidence:* `REPORT_NUMBERS.md` §1; `test_scores.csv`; #45.

**Q: Your test scores are worse than CV (ensemble +0.012). Is something wrong?**
No. With 900 test sequences, the standard error of a test score is about 0.043, so every gap is under
0.35 SE. All models are scored on the same 900 sequences, so they move together: even the untuned
baselines are +0.02 worse, which says this test sample is a little harder than average. The selected
models also carry a small, expected optimism from being chosen on CV.
*Evidence:* `REPORT_NUMBERS.md` §1.

**Q: Is the GRU really better than the Transformer?**
On CV the seed-averaged GRU is about 0.008 better (1.4362 vs 1.4442). On the test set they're 0.0003
apart with SE 0.043: indistinguishable. We call the GRU the best single model on CV evidence only.

---

## 9. Error analysis

**Q: Where does the final GRU fail?**
On rare events: it predicts them near their base rate, so when they happen it pays 3–4 nats (e.g.
CONTROL_ALERT 4.27, ROUTINE_CHECK 3.97). On common, regular events it's good (RECOVERY 0.46). The
error doesn't depend much on position (1.40–1.49 across bins from 90 to 220); it's slightly
higher after long gaps (1.40 in the shortest gap decile vs 1.47 in the longest).
*Evidence:* notebook 06; `e082_per_class.csv`, `e082_loss_by_position.csv`, `e082_loss_by_latest_gap.csv`;
`e082_loss_by_class.png`.

**Q: And the final ensemble? Where does it gain over the GRU, and does it ever lose?**
Its failure modes are the GRU's: rare events at their base rate, the warning/check events at about 1.5,
and 86% of its worst 1% are the GRU's worst 1% too. It beats the seed-averaged GRU by 0.007 in 5/5
folds. The biggest gains per example are on mid-rare events where the Transformer is better than the
GRU (SENSOR_RESET −0.037, COOLING_ACTIVATED −0.031). It loses consistently on ROUTINE_CHECK (+0.028) and
EMERGENCY_STOP (+0.025), 5/5 folds each, where both other members are worse than the GRU. The weights
are one set per fold, not per event. Those losses add up to +0.002, against −0.010 of gains. Its
calibration is slightly better (ECE 0.005 vs 0.007).
*Evidence:* notebook 06 section 6; `REPORT_NUMBERS.md` §10; `e169_vs_e148_per_class.csv`,
`e169_vs_e148_per_class.png`.

---

## 10. The generator

**Q: How does the generator work?**
A GRU over events and log gaps only (no sensors, which we couldn't know after the first generated
step). It outputs the next event's distribution and, given that event, a mixture of 8 log-normals for
the gap before it. We sample the event, then the gap, feed both back, and repeat: ancestral sampling at
temperature 1, no greedy decoding, no top-k.
*Evidence:* #35, #41; E120; `src/models/generator.py`, `src/generate.py`.

**Q: Why a mixture of log-normals, and what is "censoring"?**
Gaps are positive and skewed, so modelling the log gap is natural; a mixture can have several peaks.
The recorded gaps are clipped to [0.05, 7.5], so 0.27% sit exactly at 0.05. We treat those as
"somewhere ≤ 0.05" (the probability mass beyond the bound) rather than an exact value, which stops
a component collapsing onto the bound. When sampling, we clamp to the same bounds, so generated
data has the same pile-ups (0.29% at the lower bound, real 0.29%).
*Evidence:* #41; `GENERATION_NOTES.md` item 8.

**Q: Does the gap head hurt next-event prediction?**
No, it helps slightly: the generator's event head scores 1.4510 vs 1.4549 for the same GRU without a gap
head (E088), on fold 0 with one seed, so within noise.
*Evidence:* `report_6_generator_event_heads.csv`.

**Q: How did you evaluate it?**
1,300 held-out fold-0 systems, one prefix each, 10 rollouts of 30 events per prefix (13,000
continuations). We compare with real continuations on: event frequencies (marginal JS), trigram JS and
transition matrix (ordering), distinct n-grams and duplicate rate (diversity), verbatim n-grams and
longest match with training (memorisation), and gap and burst-length distributions (timing).
*Evidence:* #35, #40; `src/generation_eval.py`.

**Q: What are the two references, and why do you need them?**
"Real vs real" compares two random halves of the real continuations: the noise floor a perfect
generator would hit. A first-order transition sampler is a weak generator that gets frequencies and
bigrams right but not longer order. Without them a JS of 0.05 means nothing; with them, we can say
it's at the floor (0.053) and far better than the sampler (0.089).
*Evidence:* #40.

**Q: What does it get right?**
At temperature 1, over 30 events, the generator is at the real-vs-real floor on ordering (trigram JS
0.0530 vs 0.0531), memorisation (10-gram overlap 0.311 vs 0.319), bursts (W1 0.013 vs 0.012) and
gaps (0.008 vs 0.015). The transition sampler fails on trigrams (0.089) and memorisation (0.14). Over
100 events, ordering stays at the floor in every block: errors don't compound.
*Evidence:* `REPORT_NUMBERS.md` §6; `GENERATION_NOTES.md` item 9.

**Q: Where does it fail?**
Small, consistent failures: rare events are under-generated (SENSOR_RESET −13 to −16%); rollouts of
the same prefix are too alike early on (4.1% duplicates in steps 1–10 vs 0.5% for the sampler);
slightly lower 4-gram diversity over 100 events (0.222 vs 0.230); the event mix drifts after about 50
events; and the gap before specific events (RECOVERY, VIBRATION_WARNING) is off even though gaps
overall are right.
*Evidence:* `GENERATION_NOTES.md`.

**Q: Is it memorising the training data?**
No more than real data does. Real held-out continuations already share 32% of their 10-grams with
training systems, because the systems are similar. The generator's 31% matches that, and its longest
exact match (17.6 events) matches real data's (17.7). Memorisation would mean overlap *above* that
level.
*Evidence:* #40; `GENERATION_NOTES.md` item 6.

**Q: What happens if you change the sampling temperature?**
T = 0.8 makes it repetitive (fewer distinct 4-grams, 0.204; more copying, 0.446; 9% duplicate
rollouts). T = 1.2 is more diverse than real data but worse on ordering (transition L1 about twice the
floor). T = 1 is the sweet spot.
*Evidence:* `REPORT_NUMBERS.md` §7.

**Q: Why is matching event frequencies not enough?**
The transition sampler matches frequencies as well as real data does (JS 0.0019 vs 0.0020) and is
still a bad generator: wrong trigrams, and too few long runs (in 100-event rollouts, only 36% of its
continuations have a run of 10 or more, against 65% of real ones). Ordering metrics are what separate a real generator from a Markov chain.
*Evidence:* #40; `GENERATION_NOTES.md` item 5.

---

## 11. Limitations, and what we'd do with more time

- **Generator on one fold and one seed;** its references are one draw. More folds would give error bars.
- **Ablations are single-seed** and the LightGBM ones use 25% of the rows (#19).
- **One-factor-at-a-time ablations miss interactions:** window × position embeddings (#50).
- **Unequal second round:** the Transformer got 48 trials, the GRU 24.
- **Rare events stay hard:** the models predict them near their base rate.
- **No paired significance test on the test set:** differences between the top models are well within
  one test SE.
- **The sensor comparison between GRU and LightGBM isn't like-for-like** (#36).

With more time: a second GRU search round, a factorial window × positions experiment, the generator on
all 5 folds with several seeds, a paired bootstrap on the test predictions, and a generator that also
forecasts sensors (so it could use them after step 1).

---

## 12. Likely "trick" questions

**Q: Did you ever look at the test set?**
At the test *inputs*, yes, in two documented ways: their prefix lengths (to match the cutoff
distribution) and the distribution of their last observed event (to check that random cutoffs
imitate the test, JS 0.0017). The test *labels* were read only by the spec's baselines (E001–E003)
and once by the final scoring script, which locks itself. No model, feature, hyperparameter or
ensemble weight was chosen with the test set.
*Evidence:* #13, #13b, #45; `src/test_score.py`.

**Q: Why not ARIMA (or another classical time-series model)?**
ARIMA predicts a continuous number from its own past values with linear dynamics. Our target is a
*category* (14 events) at irregular times, and we need a full probability distribution. The
categorical counterparts of classical time-series models are Markov/n-gram models, which we used as
baselines (transition table 1.782; best n-gram order 3: 1.651).

**Q: Why not a Hawkes process?**
It's a good classical model for *when* events happen, and a natural extension for timing. But the
graded task is *which* event comes next, and we have rich context (sensors, categoricals) that a
plain Hawkes process doesn't use. We'd consider it for the generator's timing.

**Q: Did you use any pretrained model?**
No. Every learned parameter was trained from scratch on the training data; the vocabularies are fixed
lists from the data description.
*Evidence:* spec §8.2; `README.md` "Rules we follow".

**Q: Couldn't you have tuned on the scored folds by accident?**
Every selection (trials, temperatures, weights, the Transformer choice) uses the inner split only,
and the rules for the second-round Transformer were written down before it ran.
*Evidence:* #17, #46, #49.

**Q: How do I know your numbers are real?**
Every number traces to an experiment row and a JSON record with the commit and Slurm job. A full
rerun from an empty output folder reproduced every CV number to within 2e-8, and `--mode final`
reproduces the test predictions from a fresh clone.
*Evidence:* #53; `REPORT_NUMBERS.md` header.

**Q: Why five cutoffs per system and not one?**
More scored examples per fold means less noise, at no risk: the cutoffs are frozen and shared by all
models. The weighting keeps the pooled distribution like the test's.

**Q: What would happen if you trained only on positions ≥ 90?**
We tested it on the baselines: it helps them by only 0.003–0.006, and history features and sequence
models need the early events anyway, so we train on all positions.
*Evidence:* #8b; E007–E010.

**Q: What did you personally do?** (asked individually)
Prepare your own answer: which parts you implemented, and which decisions you made or argued for
(see `DECISIONS.md` for dates and owners).
