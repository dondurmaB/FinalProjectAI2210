# Generator stress test: 100-event rollouts (fold 0)

Generator: E120 (variant B, GRU + 8-component censored log-normal gap head), temperature 1, ancestral
sampling. Prefixes: one test-like prefix per fold-0 system with at least 100 real events after it
(prefix uniform on 90 … length − 100): **622 systems**, 10 rollouts of 100 events each. Scored like the
30-event evaluation (DECISIONS #35, #40), per 10-event block and over all 100 events, next to the
real-vs-real floor (half B vs half A of the same 622 systems) and the first-order transition-table
sampler. Job 275608, `src/generate.py --stress E120`.

Tables (`results/tables/`): `generation_stress_fold0.csv` (every diagnostic per block, mean and std over
the 10 rollouts), `generation_stress_extras_fold0.csv` (runs, loops, bursts, gaps at the clip bounds),
`generation_stress_events_fold0.csv` (event shares per horizon part), `generation_stress_examples_fold0.md`
(5 random prefixes, not selected).

**How to read the floor.** The real-vs-real floor is one draw (one half B against one half A), so in a
single 10-event block it is noisy: blocks where the generator is "below the floor" are noise, and a
generator value within about one rollout std of the floor is at the floor.

## Summary

Over 100 events, E120 stays at the real-vs-real floor on ordering (trigram JS, transition L1),
memorisation (verbatim n-grams, longest exact match), the overall gap distribution and burst lengths.
Nothing degrades steadily with the horizon. The failure modes below are all small, and several are
within the noise of the comparison, but they are consistent enough to report.

## Failure modes

1. **Rare events are under-generated (small).** Share of all events, generated vs real:
   - SENSOR_RESET: steps 1–50: 1.34% vs 1.54% (−13%); steps 51–100: 1.28% vs 1.52% (−16%).
   - PRESSURE_WARNING: steps 1–10: 1.27% vs 1.56% (−19%); steps 1–50: −6%.
   - ROUTINE_CHECK: steps 1–50: −10%.
   - CONTROL_ALERT: steps 51–100: 0.80% vs 0.93% (−14%).

   For a 1.5% event, the real share's standard error is about 5% relative or more, because events
   within a system are correlated. Only SENSOR_RESET's gap is clearly beyond it (about 3 SE). It is the
   same direction as the event model's weakness on rare classes: it predicts them near their base rate
   (notebook 06).

2. **The event mix drifts slightly after about 50 events.** RECOVERY falls from 32.2% of real events in
   steps 1–50 to 29.9% in steps 51–100. The generator stays flat or rises slightly (30.9% → 31.6%). In
   blocks 51–60 and 71–80 the marginal JS (0.0046, 0.0032) rises to the transition sampler's level
   (0.0039, 0.0030), against a floor of 0.0014–0.0016. In blocks 1–50 it is at or below the floor.

   Over all 100 events the marginal is still at the floor (JS 0.0004 vs 0.0003). The real decline may
   be an end-of-sequence effect: these continuations reach the last recorded events. The generator
   is not told how many events a system has left.

3. **Early rollouts are more alike than they should be.** Share of rollouts identical to another
   rollout of the same prefix:
   - generator: 4.1% in steps 1–10, 2.0% in steps 11–20, about 1% later;
   - transition sampler: 0.5%, 0.3%, …

   Straight after the prefix, the model often continues the current regime (a run of RECOVERY, say)
   with high confidence. This matches the 30-event evaluation (duplicate rate 0.033 in steps 1–10).

4. **Slightly lower 4-gram diversity.** Distinct-4 over 100 events is 0.222, against 0.230 for real data
   and 0.254 for the sampler, which is about 3 rollout stds. It is below the floor in 7 of 10 blocks.
   Distinct-1 to distinct-3 are at the floor. This is the same mild concentration as items 3 and 5.

5. **Repetitive loops: a slight excess, not runaway.** Real systems have long runs, mostly of RECOVERY,
   and the generator reproduces them. The transition sampler cannot: only 36% of its continuations
   have a run of 10 or more.

   | | Real | E120 |
   |---|---|---|
   | Continuations with a same-event run of 10 or more | 64.6% | 65.9% |
   | Continuations with a period-2–4 loop of 12 or more events | 41.6% | 43.5% |
   | Longest run, mean | 11.1 | 11.2 |
   | Longest run, 95th percentile | 17 | 17 |

   The period-2–4 measure includes same-event runs. No rollout gets stuck in a loop beyond what real
   systems show.

6. **Long motifs and memorisation: no excess.**

   | | Real | E120 | Sampler |
   |---|---|---|---|
   | Longest exact match with a training system, mean | 17.7 | 17.6 | 13.9 |
   | Longest exact match with a training system, max | 27 | 26.7 | |
   | Share of 10-grams found verbatim in training | 0.307 | 0.312 | 0.138 |

   In single blocks the verbatim 10-gram share is up to 0.05 above the one-draw floor (61–70: 0.321 vs
   0.274), but other blocks are below it. The generator reuses real motifs at the real rate, and no
   longer ones.

7. **Timing: the gap before specific event types is off, even though gaps overall are right.**
   - Overall log-gap W1 is 0.009 against a floor of 0.012 (sampler 0.027).
   - Burst lengths are right: W1 0.014 vs 0.018; longest burst mean 2.75 vs 2.73; 95th percentile 5 vs 5.
   - But the gap before RECOVERY is 2.2× the floor (W1 0.018 vs 0.008, sampler 0.022), and the gap
     before VIBRATION_WARNING is 1.7× (0.032 vs 0.019).
   - TEMP_WARNING, COOLING_FAULT and MAINTENANCE_CHECK are at or below the floor.

   So the mixture gap head's conditioning on the next event is imperfect for the most common event,
   even though the pooled distribution is right. Burst-length W1 is above the floor in a few single
   blocks (1–10: 0.050 vs 0.037; 21–30: 0.071 vs 0.039; 61–70: 0.104 vs 0.088), within 1–1.5 rollout
   stds.

8. **Clipped gaps: no artefact.**

   | | Real | Generator |
   |---|---|---|
   | Gaps at the lower bound (0.05) | 0.29% | 0.29% |
   | Gaps at the upper bound (7.5) | 0.03% | 0.03% |

   The censored likelihood (#41) puts the right mass on the bounds.

9. **No compounding error in ordering.** Trigram JS stays at the floor in every block, from 1–10 to
   91–100 (0.162–0.178, floor 0.160–0.189; sampler 0.20–0.22). Transition L1 is also at the floor
   throughout. The errors above do not accumulate into incoherent sequences.

## Limits of this test

- One fold, one generator seed. The floor is a single draw.
- Systems with 100 or more events left after a test-like prefix are the longer ones (622 of fold 0's
  1,300). So steps 51–100 sit near the end of long sequences, which is where item 2 shows up.
