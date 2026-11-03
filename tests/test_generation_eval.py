"""Generation diagnostics (src.generation_eval) on tiny sequences whose answers are known."""
import numpy as np

from src.generation_eval import (BLOCKS, GAP_BOUNDS, Continuations, NgramIndex, TransitionSampler, burst_lengths, diagnostics,
                                 distinct_n, duplicate_rate, evaluation_prefixes, js_divergence, longest_match,
                                 ngram_codes, ngram_counts, real_continuations, transition_l1, verbatim_share)


def random_continuations(n=40, horizon=30, seed=0):
    rng = np.random.default_rng(seed)
    return Continuations(prev=rng.integers(0, 14, n), events=rng.integers(0, 14, (n, horizon)),
                         log_gaps=rng.normal(size=(n, horizon)).astype(np.float32), prefix=np.arange(n))


def test_identical_sets_have_zero_distance():
    c = random_continuations()
    index = NgramIndex(c.events, np.full(len(c.events), 30))
    out = diagnostics(c, c, index, burst_threshold=0.0, top_events=[0, 1])
    for (metric, _), value in out.items():
        if metric.startswith(("js_", "transition_l1", "w1_")):
            assert abs(value) < 1e-12, metric


def test_gaps_are_compared_on_the_clipped_scale():
    """Generated gaps outside the recorded range score as if they had been clipped to it."""
    ref = random_continuations(seed=1)
    gen = random_continuations(seed=2)
    gen.log_gaps = gen.log_gaps * 3  # many beyond log 0.05 = -3.0 and log 7.5 = 2.0
    clipped = Continuations(gen.prev, gen.events, np.clip(gen.log_gaps, *np.log(GAP_BOUNDS)), gen.prefix)
    index = NgramIndex(ref.events, np.full(len(ref.events), 30))
    a, b = (diagnostics(g, ref, index, burst_threshold=-0.5, top_events=[0, 1]) for g in (gen, clipped))
    assert ((gen.log_gaps < np.log(GAP_BOUNDS[0])) | (gen.log_gaps > np.log(GAP_BOUNDS[1]))).any()
    assert all(a[key] == b[key] or (np.isnan(a[key]) and np.isnan(b[key])) for key in a)


def test_js_divergence_bounds():
    assert js_divergence(np.array([1.0, 0, 0]), np.array([0, 0, 1.0])) == 1.0  # disjoint: 1 bit
    assert js_divergence(np.array([2.0, 2]), np.array([1.0, 1])) == 0.0         # same proportions
    assert np.isclose(js_divergence(np.array([1.0, 0]), np.array([1.0, 1])), 0.5 * np.log2(4 / 3) + 0.25 * np.log2(1 / 1.5) + 0.25 * 1)


def test_first_bigram_starts_at_the_prefix():
    events = np.array([[3, 4, 5]])
    np.testing.assert_array_equal(ngram_codes(events, 2, 0, 3, prev=np.array([7])), [[7 * 14 + 3, 3 * 14 + 4, 4 * 14 + 5]])
    np.testing.assert_array_equal(ngram_codes(events, 2, 0, 3), [[3 * 14 + 4, 4 * 14 + 5]])  # inside only
    np.testing.assert_array_equal(ngram_codes(events, 3, 1, 3, prev=np.array([7])), [[(7 * 14 + 3) * 14 + 4, (3 * 14 + 4) * 14 + 5]])


def test_transition_l1():
    c = Continuations(np.array([0, 0]), np.array([[1, 0], [1, 0]]), np.zeros((2, 2)), np.arange(2))
    d = Continuations(np.array([0, 0]), np.array([[2, 0], [1, 0]]), np.zeros((2, 2)), np.arange(2))
    a, b = ngram_counts(c, 2, 0, 2), ngram_counts(d, 2, 0, 2)
    assert transition_l1(a, a) == 0.0
    # d's bigrams: 0>2, 2>0, 0>1, 1>0. Row 2 is missing from c, so rows 0 and 1 count, weighted 2:1 by d.
    # Row 0: [0, 1, 0] vs [0, 1/2, 1/2] -> L1 1; row 1: both go to 0 -> 0. Total 2/3.
    assert np.isclose(transition_l1(a, b), 2 / 3)


def test_distinct_n_and_duplicates():
    same = Continuations(np.zeros(4, int), np.tile([1, 2, 1, 2], (4, 1)), np.zeros((4, 4)), np.array([0, 0, 1, 1]))
    assert distinct_n(same, 1, 0, 4) == 2 / 16
    assert distinct_n(same, 2, 0, 4) == 2 / 12  # (1,2) and (2,1)
    assert duplicate_rate(same, 0, 4) == 1.0
    mixed = Continuations(np.zeros(3, int), np.array([[1, 2], [1, 2], [3, 4]]), np.zeros((3, 2)), np.zeros(3, int))
    assert np.isclose(duplicate_rate(mixed, 0, 2), 2 / 3)
    assert duplicate_rate(mixed, 1, 2) == 2 / 3  # on step 2 alone: 2, 2, 4
    other = Continuations(np.zeros(3, int), np.array([[1, 2], [1, 2], [3, 4]]), np.zeros((3, 2)), np.arange(3))
    assert duplicate_rate(other, 0, 2) == 0.0  # identical rollouts of different prefixes are not duplicates


def test_memorisation():
    train = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, -1, -1], [5, 5, 5, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]])
    index = NgramIndex(train, np.array([12, 4]))
    copied = Continuations(np.zeros(1, int), np.array([[2, 3, 4, 5, 6, 7, 8, 9, 10, 11]]), np.zeros((1, 10)), np.zeros(1, int))
    assert longest_match(copied, index)[0] == 10
    assert verbatim_share(copied, index, 5, 0, 10) == 1.0
    assert verbatim_share(copied, index, 10, 0, 10) == 1.0
    novel = Continuations(np.zeros(1, int), np.array([[13, 13, 12, 13, 12, 12, 13, 12, 12, 13]]), np.zeros((1, 10)), np.zeros(1, int))
    assert longest_match(novel, index)[0] == 0 and verbatim_share(novel, index, 5, 0, 10) == 0.0
    # 5,5,5,5 exists, 5,5,5,5,5 does not; padding (-1) must never match
    mixed = Continuations(np.zeros(1, int), np.array([[5, 5, 5, 5, 5, 13, 13, 13, 13, 13]]), np.zeros((1, 10)), np.zeros(1, int))
    assert longest_match(mixed, index)[0] == 4


def test_burst_lengths():
    gaps = np.array([[-1, -1, 1, -1, -1, -1], [1, 1, 1, 1, 1, 1], [-1, 1, -1, 1, -1, 1]])
    np.testing.assert_array_equal(burst_lengths(gaps, 0.0), [2, 3, 1, 1, 1])


def test_prefixes_leave_a_full_horizon():
    lengths = np.array([120, 121, 200, 250] * 50)
    p = evaluation_prefixes(lengths, horizon=30, min_prefix=90, seed=0)
    assert (p >= 90).all() and (p <= lengths - 30).all() and (p[lengths == 120] == 90).all()
    events = np.tile(np.arange(250) % 14, (len(lengths), 1))
    gaps = np.tile(np.arange(250, dtype=float), (len(lengths), 1))
    real = real_continuations(events, gaps, np.arange(len(lengths)), p, horizon=30)
    np.testing.assert_array_equal(real.prev, (p - 1) % 14)
    np.testing.assert_array_equal(real.log_gaps[:, 0], p)


def test_transition_sampler_follows_the_chain():
    events = np.array([[0, 1, 0, 1, 0, 1, -1], [1, 0, 1, 0, -1, -1, -1]])
    gaps = np.array([[np.nan, 1, 2, 1, 2, 1, np.nan], [np.nan, 2, 1, 2, np.nan, np.nan, np.nan]], dtype=np.float32)
    s = TransitionSampler().fit(events, gaps, np.array([6, 4]))
    ev, lg = s.sample(np.array([0, 1, 0]), 8, np.random.default_rng(0))
    np.testing.assert_array_equal(ev[0], [1, 0] * 4)
    np.testing.assert_array_equal(ev[1], [0, 1] * 4)
    assert (lg[ev == 1] == 1).all() and (lg[ev == 0] == 2).all()  # gap drawn from that event's gaps
    assert set(BLOCKS) == {"1-10", "11-20", "21-30", "1-30"}


def test_longest_periodic_stretches():
    from src.generation_eval import longest_periodic
    ev = np.array([[1, 1, 1, 2, 3, 4, 5, 6],     # run of 3
                   [1, 2, 1, 2, 1, 2, 7, 8],     # ABABAB: 6
                   [1, 2, 3, 4, 5, 6, 7, 8]])
    assert list(longest_periodic(ev, 1)) == [3, 1, 1]
    assert list(longest_periodic(ev, 2)) == [3, 6, 1]


def test_stress_blocks_score_a_100_event_horizon():
    from src.generation_eval import STRESS_BLOCKS, Continuations, NgramIndex, diagnostics, stress_extras
    rng = np.random.default_rng(0)
    ev, gaps = rng.integers(0, 14, (40, 100)), rng.normal(0, 1, (40, 100))
    c = Continuations(rng.integers(0, 14, 40), ev, gaps, np.arange(40))
    out = diagnostics(c.take(np.arange(20)), c.take(np.arange(20, 40)), NgramIndex(ev, np.full(40, 100)), -1.0,
                      [0, 1], STRESS_BLOCKS)
    assert ("js_marginal", "91-100") in out and ("longest_match_mean", "1-100") in out and ("verbatim_10gram", "41-50") in out
    extras = stress_extras(c, -1.0)
    assert 0 <= extras["share of gaps at the lower bound 0.05"] <= 1 and extras["longest same-event run, mean"] >= 1
