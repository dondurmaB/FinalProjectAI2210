"""Evaluation of generated continuations (PLAN.md §6, DECISIONS #35).

How do we know whether generated sequences are realistic? We compare them with what really happened
next in held-out systems, on several different aspects. Getting the overall event counts right is not
enough: a generator that produces realistic counts in an unrealistic order is a bad generator, so
some diagnostics look at the order of events (bigrams and trigrams), some at variety (is it just
repeating itself or copying the training data?) and some at timing.

A continuation is the H = 30 events after a prefix, with the log gap before each of them. Generated
continuations are compared with the real continuations of held-out systems, per horizon block
(steps 1-10, 11-20, 21-30, and all 30), on five diagnostics:

1. marginal: JS divergence of event frequencies;
2. ordering: JS divergence of bigram and trigram frequencies, and the L1 distance between transition
   matrices (each continuation's first bigram starts at the last prefix event);
3. diversity: distinct-n (distinct n-grams / all n-grams, n = 1-4) and, per prefix, the duplicate rate
   of its rollouts;
4. memorisation: the share of 5- and 10-grams found verbatim in a training system, and the longest
   exact match between a continuation and any training system;
5. timing: Wasserstein-1 distance between log gaps (overall and per common event type) and between
   burst lengths (runs of gaps shorter than the training fold's 20th-percentile gap). The recorded gaps
   are clipped to [0.05, 7.5], so generated gaps are clipped to the same range before any comparison
   (a no-op for the generator with censored gaps, whose samples are already clamped).

Two references give each number its scale: real vs real (halves A and B of the held-out systems: the
noise floor of a perfect generator) and a first-order transition-table sampler (a weak generator).
Both are scored like a generator: one rollout per half-B system against half A's real continuations,
repeated over the rollouts. JS divergences are in bits (0 = identical, 1 = disjoint).

Run the references:  python -m src.generation_eval   (fold 0; CPU, about a minute)
"""
import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from src.data import OUTPUT_ROOT, load_train
from src.features import EVENTS
from src.seq_data import build_sequence_data
from src.validation import MIN_PREFIX, SEED, fold_of, load_splits

N_EVENTS = len(EVENTS)
HORIZON = 30
N_ROLLOUTS = 10
BLOCKS = {"1-10": (0, 10), "11-20": (10, 20), "21-30": (20, 30), "1-30": (0, 30)}
STRESS_HORIZON = 100  # the stress test (GENERATION_NOTES.md): 100-event rollouts, 10-event blocks
STRESS_BLOCKS = {f"{lo + 1}-{lo + 10}": (lo, lo + 10) for lo in range(0, STRESS_HORIZON, 10)} | {"1-100": (0, STRESS_HORIZON)}
DISTINCT_N = (1, 2, 3, 4)
VERBATIM_N = (5, 10)
BURST_QUANTILE = 0.2
N_TOP_EVENTS = 5  # per-event-type gap distances for the most common types
HASH_BASE = np.uint64(0x9E3779B97F4A7C15)  # odd; n-gram hashes are polynomials in it modulo 2**64
GAP_BOUNDS = (0.05, 7.5)  # every recorded gap lies in this range (DECISIONS #41)


@dataclass
class Continuations:
    """A set of n continuations (real or generated), each H events long."""
    prev: np.ndarray      # [n] last prefix event (code 0..13)
    events: np.ndarray    # [n, H] event codes
    log_gaps: np.ndarray  # [n, H] log gap before each event
    prefix: np.ndarray    # [n] which prefix (system) the continuation follows

    def take(self, rows) -> "Continuations":
        """Only the continuations in `rows`."""
        return Continuations(self.prev[rows], self.events[rows], self.log_gaps[rows], self.prefix[rows])

    def clipped(self) -> "Continuations":
        """The same continuations with log gaps on the recorded scale, log 0.05..log 7.5."""
        return Continuations(self.prev, self.events, np.clip(self.log_gaps, *np.log(GAP_BOUNDS)), self.prefix)


# --- Prefixes, real continuations, splits ---

def event_codes(data) -> np.ndarray:
    """[n_seq, T] event codes 0..13 from SequenceData, -1 at padding."""
    return data.cat[:, :, 0] - 1


def evaluation_prefixes(lengths: np.ndarray, horizon: int = HORIZON, min_prefix: int = MIN_PREFIX,
                        seed: int = SEED) -> np.ndarray:
    """One prefix length per system, uniform on [min_prefix, L - horizon]: test-like prefixes that leave
    exactly `horizon` real events after the cut."""
    lengths = np.asarray(lengths)
    assert (lengths - horizon >= min_prefix).all(), "a system is too short for this horizon"
    return np.random.default_rng(seed).integers(min_prefix, lengths - horizon + 1)


def real_continuations(events, log_gaps, seq_idx, prefix_len, horizon: int = HORIZON) -> Continuations:
    """The real events prefix_len .. prefix_len + horizon - 1 of each system (and the gaps before them)."""
    cols = np.asarray(prefix_len)[:, None] + np.arange(horizon)
    rows = np.asarray(seq_idx)[:, None]
    return Continuations(prev=events[seq_idx, np.asarray(prefix_len) - 1], events=events[rows, cols],
                         log_gaps=log_gaps[rows, cols], prefix=np.arange(len(seq_idx)))


def halves(n: int, seed: int = SEED + 1):
    """Random split of n prefixes into halves A and B (index arrays)."""
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(perm[: n // 2]), np.sort(perm[n // 2:])


# --- n-grams ---

def ngram_codes(events: np.ndarray, n: int, lo: int, hi: int, prev: np.ndarray | None = None) -> np.ndarray:
    """Exact codes (base 14) of the n-grams that end at steps lo..hi-1 (0-based) of each continuation, as
    [n_cont, n_grams]. With `prev`, the continuation is preceded by the last prefix event, so the first
    bigram starts there; without it, n-grams lie entirely inside the continuation.

    Base 14 turns an n-gram into one unique number, like digits: the trigram (a, b, c) of event codes
    gets the code a * 14**2 + b * 14 + c. Counting n-grams is then just counting numbers (np.bincount).
    """
    ext = events if prev is None else np.concatenate([np.asarray(prev)[:, None], events], axis=1)
    off = 0 if prev is None else 1
    first = max(lo, n - 1 - off)  # the n-gram ending at step s starts at column s + off - n + 1 >= 0
    code = np.zeros((len(ext), max(hi - first, 0)), dtype=np.int64)
    for j in range(n):
        code = code * N_EVENTS + ext[:, first + off - n + 1 + j: hi + off - n + 1 + j]
    return code


def ngram_hashes(events: np.ndarray, n: int) -> np.ndarray:
    """[n_seq, T - n + 1] polynomial hashes of every n-gram starting at each column (padding included).

    The same idea as ngram_codes, but with a large odd base and arithmetic that wraps around at 2**64,
    so that long n-grams (n = 10) still fit in one 64-bit number. Two different n-grams can in principle
    get the same hash, but with 2**64 possible values that is negligible here.
    """
    T = events.shape[1]
    h = np.zeros((len(events), T - n + 1), dtype=np.uint64)
    for j in range(n):
        h = h * HASH_BASE + (events[:, j: T - n + 1 + j] + 1).astype(np.uint64)
    return h


class NgramIndex:
    """Hashes of every n-gram of the training systems' event sequences, built lazily for n = 1, 2, ...
    (each from the previous one), to look up whether an n-gram occurs verbatim in a training system."""

    def __init__(self, events: np.ndarray, lengths: np.ndarray):
        self.events, self.lengths = events, np.asarray(lengths)
        self._h, self._n, self.sets = np.zeros(events.shape, dtype=np.uint64), 0, {}

    def hashes(self, n: int) -> np.ndarray:
        """Sorted unique hashes of all n-grams that lie inside a training system."""
        T = self.events.shape[1]
        while self._n < n:
            k = self._n = self._n + 1
            self._h = self._h[:, : T - k + 1] * HASH_BASE + (self.events[:, k - 1:] + 1).astype(np.uint64)
            valid = np.arange(T - k + 1)[None, :] + k <= self.lengths[:, None]
            self.sets[k] = np.unique(self._h[valid])
        return self.sets[n]

    def contains(self, hashes: np.ndarray, n: int) -> np.ndarray:
        """True where an n-gram hash occurs in the training systems (binary search in the sorted table)."""
        table = self.hashes(n)
        pos = np.minimum(np.searchsorted(table, hashes), len(table) - 1)
        return table[pos] == hashes


# --- Diagnostics ---

def js_divergence(a: np.ndarray, b: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits between two count (or probability) vectors.

    JS(P, Q) = KL(P || M) / 2 + KL(Q || M) / 2, with M = (P + Q) / 2 the average distribution.
    Unlike the plain KL divergence it is symmetric and always finite: 0 bits = identical distributions,
    1 bit = no overlap at all.
    """
    p, q = a / a.sum(), b / b.sum()
    m = (p + q) / 2

    def kl(x):
        nz = x > 0
        return float((x[nz] * np.log2(x[nz] / m[nz])).sum())
    return 0.5 * kl(p) + 0.5 * kl(q)


def ngram_counts(c: Continuations, n: int, lo: int, hi: int) -> np.ndarray:
    """How often each of the 14**n possible n-grams occurs in the block (index = the n-gram's code)."""
    return np.bincount(ngram_codes(c.events, n, lo, hi, prev=c.prev).ravel(), minlength=N_EVENTS ** n)


def transition_l1(bigram_a: np.ndarray, bigram_b: np.ndarray) -> float:
    """L1 distance between the rows of two transition matrices, averaged with weights = how often each
    previous event occurs in b (the reference); rows missing from either side are skipped."""
    A, B = bigram_a.reshape(N_EVENTS, N_EVENTS), bigram_b.reshape(N_EVENTS, N_EVENTS)
    rows = (A.sum(1) > 0) & (B.sum(1) > 0)
    PA, PB = A[rows] / A[rows].sum(1, keepdims=True), B[rows] / B[rows].sum(1, keepdims=True)
    w = B[rows].sum(1) / B[rows].sum()
    return float((w * np.abs(PA - PB).sum(1)).sum())


def distinct_n(c: Continuations, n: int, lo: int, hi: int) -> float:
    """Distinct n-grams / all n-grams, over all continuations (depends on their number: compare equal sizes).

    Example: the bigrams of A B A B A are AB, BA, AB, BA: 2 distinct out of 4, so distinct-2 = 0.5.
    A generator that keeps repeating itself has a low value.
    """
    codes = ngram_codes(c.events, n, lo, hi).ravel()
    return len(np.unique(codes)) / len(codes)


def duplicate_rate(c: Continuations, lo: int, hi: int) -> float:
    """Share of continuations identical (on steps lo..hi-1) to another continuation of the same prefix."""
    key = np.concatenate([c.prefix[:, None], c.events[:, lo:hi]], axis=1)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return float((counts[inverse.ravel()] > 1).mean())


def verbatim_share(c: Continuations, index: NgramIndex, n: int, lo: int, hi: int) -> float:
    """Share of the continuation n-grams ending in the block that occur verbatim in a training system."""
    h = ngram_hashes(c.events, n)[:, max(lo - n + 1, 0): hi - n + 1]
    return float(index.contains(h, n).mean())


def longest_match(c: Continuations, index: NgramIndex) -> np.ndarray:
    """Per continuation, the length of its longest run of events that occurs verbatim in a training system.
    If an n-gram matches, so do its (n-1)-grams, so the scan over n stops once nothing matches."""
    best = np.zeros(len(c.events), dtype=int)
    alive = np.arange(len(c.events))
    for n in range(1, c.events.shape[1] + 1):
        found = index.contains(ngram_hashes(c.events[alive], n), n).any(axis=1)
        best[alive[found]] = n
        alive = alive[found]
        if len(alive) == 0:
            break
    return best


def burst_lengths(log_gaps: np.ndarray, threshold: float) -> np.ndarray:
    """Lengths of the maximal runs of consecutive gaps below `threshold` (log scale), within each row.

    Mark short gaps with 1, pad each row with a 0 on both sides and take differences between
    neighbours: +1 marks where a run starts and -1 where it has just ended, so a run's length is
    end - start. Example: short = [0, 1, 1, 0, 1] -> runs of length 2 and 1.
    """
    short = np.asarray(log_gaps) < threshold
    padded = np.pad(short.astype(np.int8), ((0, 0), (1, 1)))
    edges = np.diff(padded, axis=1)
    starts, ends = np.nonzero(edges == 1), np.nonzero(edges == -1)
    return ends[1] - starts[1]  # row-major order pairs each start with its end


def full_block(blocks: dict) -> str:
    """The name of the widest block (e.g. "1-30"): the whole continuation."""
    return max(blocks, key=lambda b: blocks[b][1] - blocks[b][0])


def diagnostics(gen: Continuations, ref: Continuations, index: NgramIndex, burst_threshold: float,
                top_events, blocks: dict = BLOCKS) -> dict:
    """Every diagnostic of `gen`, as {(metric, block): value}. Distances are against `ref` (real
    continuations); distinct-n, verbatim shares, longest match and burst means describe `gen` alone.
    Gaps are compared on the recorded, clipped scale."""
    gen, ref, out, full = gen.clipped(), ref.clipped(), {}, full_block(blocks)
    for block, (lo, hi) in blocks.items():
        counts = {n: (ngram_counts(gen, n, lo, hi), ngram_counts(ref, n, lo, hi)) for n in (1, 2, 3)}
        out["js_marginal", block] = js_divergence(*counts[1])
        out["js_bigram", block] = js_divergence(*counts[2])
        out["js_trigram", block] = js_divergence(*counts[3])
        out["transition_l1", block] = transition_l1(*counts[2])
        for n in DISTINCT_N:
            out[f"distinct_{n}", block] = distinct_n(gen, n, lo, hi)
        for n in VERBATIM_N:
            if hi - lo >= n:
                out[f"verbatim_{n}gram", block] = verbatim_share(gen, index, n, lo, hi)
        out["w1_log_gap", block] = wasserstein_distance(gen.log_gaps[:, lo:hi].ravel(), ref.log_gaps[:, lo:hi].ravel())
        bg, br = burst_lengths(gen.log_gaps[:, lo:hi], burst_threshold), burst_lengths(ref.log_gaps[:, lo:hi], burst_threshold)
        out["w1_burst_length", block] = wasserstein_distance(bg, br) if len(bg) and len(br) else np.nan
        out["mean_burst_length", block] = float(bg.mean()) if len(bg) else 0.0
        out["short_gap_share", block] = float((gen.log_gaps[:, lo:hi] < burst_threshold).mean())
    match = longest_match(gen, index)
    out["longest_match_mean", full], out["longest_match_max", full] = float(match.mean()), float(match.max())
    for e in top_events:
        g, r = gen.log_gaps[gen.events == e], ref.log_gaps[ref.events == e]
        out[f"w1_log_gap[{EVENTS[e]}]", full] = wasserstein_distance(g, r) if len(g) and len(r) else np.nan
    return out


def longest_periodic(events: np.ndarray, period: int) -> np.ndarray:
    """Per row, the length of the longest stretch with events[t] == events[t - period] throughout, counted
    with its first period events (period 1: the longest run of one event; 2: e.g. ABABAB...)."""
    same = events[:, period:] == events[:, :-period]
    padded = np.pad(same.astype(np.int8), ((0, 0), (1, 1)))
    edges = np.diff(padded, axis=1)
    best = np.zeros(len(events), dtype=int)
    rows_s, starts = np.nonzero(edges == 1)
    _, ends = np.nonzero(edges == -1)
    np.maximum.at(best, rows_s, ends - starts)
    return np.where(best > 0, best + period, 1)


def stress_extras(c: Continuations, burst_threshold: float) -> dict:
    """Per-continuation failure-mode statistics (loops, runs, bursts, gaps at the clip bounds), as means,
    95th percentiles and shares, on the clipped gap scale."""
    c = c.clipped()
    run = longest_periodic(c.events, 1)
    loop = np.max([longest_periodic(c.events, p) for p in (2, 3, 4)], axis=0)
    bursts = [burst_lengths(g[None, :], burst_threshold) for g in c.log_gaps]
    max_burst = np.array([b.max() if len(b) else 0 for b in bursts])
    lo, hi = np.log(GAP_BOUNDS)
    return {"longest same-event run, mean": run.mean(), "longest same-event run, p95": np.quantile(run, 0.95),
            "share with a same-event run >= 10": (run >= 10).mean(),
            "longest period-2..4 loop, mean": loop.mean(), "longest period-2..4 loop, p95": np.quantile(loop, 0.95),
            "share with a period-2..4 loop >= 12": (loop >= 12).mean(),
            "longest burst, mean": max_burst.mean(), "longest burst, p95": np.quantile(max_burst, 0.95),
            "share of gaps at the lower bound 0.05": (c.log_gaps <= lo + 1e-6).mean(),
            "share of gaps at the upper bound 7.5": (c.log_gaps >= hi - 1e-6).mean()}


def event_shares(c: Continuations, lo: int, hi: int) -> np.ndarray:
    """The share of each event type among the events of the block."""
    return np.bincount(c.events[:, lo:hi].ravel(), minlength=N_EVENTS) / c.events[:, lo:hi].size


# --- Weak reference ---

class TransitionSampler:
    """First-order Markov chain over events with the training systems' transition frequencies. The gap
    before a sampled event is drawn from the training log gaps before events of that type."""

    def fit(self, events: np.ndarray, log_gaps: np.ndarray, lengths: np.ndarray) -> "TransitionSampler":
        valid = np.arange(events.shape[1])[None, :] < np.asarray(lengths)[:, None]
        pair = valid[:, 1:]
        counts = np.zeros((N_EVENTS, N_EVENTS))
        np.add.at(counts, (events[:, :-1][pair], events[:, 1:][pair]), 1)
        marginal = np.bincount(events[valid], minlength=N_EVENTS).astype(float)
        counts[counts.sum(1) == 0] = marginal  # a never-seen previous event falls back to the marginal
        self.cdf = np.cumsum(counts / counts.sum(1, keepdims=True), axis=1)
        self.gaps = [log_gaps[:, 1:][pair & (events[:, 1:] == e)] for e in range(N_EVENTS)]
        return self

    def sample(self, prev: np.ndarray, horizon: int, rng: np.random.Generator):
        """`horizon` events after each previous event in `prev`, with their log gaps.

        Each event is drawn by inverse-CDF sampling: draw u uniformly in [0, 1) and take the first
        event whose cumulative transition probability exceeds u.
        """
        events = np.empty((len(prev), horizon), dtype=np.int64)
        log_gaps = np.empty((len(prev), horizon), dtype=np.float32)
        cur = np.asarray(prev)
        for t in range(horizon):
            u = rng.random(len(cur))
            cur = np.minimum((u[:, None] > self.cdf[cur]).sum(1), N_EVENTS - 1)
            events[:, t] = cur
            for e in np.unique(cur):
                rows = cur == e
                log_gaps[rows, t] = self.gaps[e][rng.integers(0, len(self.gaps[e]), rows.sum())]
        return events, log_gaps


# --- Reference table ---

def summarise(rollouts: list) -> pd.DataFrame:
    """Mean and std over rollouts of {(metric, block): value} dicts."""
    frame = pd.DataFrame(rollouts)
    return pd.DataFrame({"mean": frame.mean(), "std": frame.std(ddof=1)})


def score_sampler(sample, real: Continuations, a: np.ndarray, b: np.ndarray, index, threshold, top_events,
                  n_rollouts: int = N_ROLLOUTS, seed: int = SEED + 2, blocks: dict = BLOCKS):
    """Score a sampler the way PLAN §6 scores the generator. sample(rows, rng) -> (events, log_gaps) for
    the prefixes `rows` of `real`. Returns (per-metric mean/std over rollouts, duplicate rate per block)."""
    rng = np.random.default_rng(seed)
    ref_a = real.take(a)
    rows = np.repeat(np.arange(len(real.prev)), n_rollouts)  # n_rollouts per prefix, for every prefix
    ev, gaps = sample(rows, rng)
    gen = Continuations(real.prev[rows], ev, gaps, rows)
    in_b = np.isin(rows, b)
    per_rollout = []
    for r in range(n_rollouts):
        pick = np.flatnonzero(in_b)[r::n_rollouts]  # rollout r of every half-B prefix
        per_rollout.append(diagnostics(gen.take(pick), ref_a, index, threshold, top_events, blocks))
    dup = {block: duplicate_rate(gen, lo, hi) for block, (lo, hi) in blocks.items()}
    return summarise(per_rollout), dup


@dataclass
class FoldSetup:
    """What every sampler on one fold is scored with: the held-out prefixes and their real continuations,
    halves A and B, the training n-gram index, the burst threshold and the most common event types."""
    events: np.ndarray
    prefix: np.ndarray
    real: Continuations
    a: np.ndarray
    b: np.ndarray
    index: "NgramIndex"
    threshold: float
    top_events: np.ndarray
    horizon: int = HORIZON
    blocks: dict = None

    def score(self, sample, n_rollouts: int = N_ROLLOUTS, seed: int = SEED + 2):
        """score_sampler on this fold's prefixes (see there)."""
        return score_sampler(sample, self.real, self.a, self.b, self.index, self.threshold, self.top_events,
                             n_rollouts, seed, self.blocks or BLOCKS)


def fold_setup(data, train_idx: np.ndarray, val_idx: np.ndarray, seed: int = SEED, horizon: int = HORIZON,
               blocks: dict = BLOCKS) -> FoldSetup:
    """Everything needed to score samplers on one fold (see FoldSetup): one test-like prefix per held-out
    system, the real continuations after it, halves A and B, the training n-gram index, the burst
    threshold (20th percentile of the training gaps) and the five most common event types."""
    events = event_codes(data)
    tr_ev, tr_gap, tr_len = events[train_idx], data.log_gap[train_idx], data.lengths[train_idx]
    valid = np.arange(events.shape[1])[None, :] < tr_len[:, None]
    prefix = evaluation_prefixes(data.lengths[val_idx], horizon=horizon, seed=seed)
    a, b = halves(len(val_idx), seed=seed + 1)
    return FoldSetup(events=events, prefix=prefix, real=real_continuations(events, data.log_gap, val_idx, prefix, horizon),
                     horizon=horizon, blocks=blocks,
                     a=a, b=b, index=NgramIndex(tr_ev, tr_len),
                     threshold=float(np.quantile(tr_gap[:, 1:][valid[:, 1:]], BURST_QUANTILE)),
                     top_events=np.argsort(-np.bincount(tr_ev[valid], minlength=N_EVENTS))[:N_TOP_EVENTS])


def reference_table(data, train_idx: np.ndarray, val_idx: np.ndarray, n_rollouts: int = N_ROLLOUTS,
                    seed: int = SEED, horizon: int = HORIZON, blocks: dict = BLOCKS) -> pd.DataFrame:
    """Both references on one fold: real vs real (B against A) and the transition sampler (one rollout
    per B prefix against A, mean ± std over rollouts). For the absolute metrics (distinct-n, verbatim
    shares, longest match, burst means) the real column is half B's own value: the natural level."""
    fs = fold_setup(data, train_idx, val_idx, seed, horizon, blocks)
    real = fs.real
    floor = diagnostics(real.take(fs.b), real.take(fs.a), fs.index, fs.threshold, fs.top_events, blocks)
    sampler = TransitionSampler().fit(fs.events[train_idx], data.log_gap[train_idx], data.lengths[train_idx])
    weak, dup = fs.score(lambda rows, rng: sampler.sample(real.prev[rows], horizon, rng), n_rollouts, seed + 2)
    table = pd.DataFrame({"real B vs A": pd.Series(floor), "transition sampler": weak["mean"], "transition sampler std": weak["std"]})
    for block, value in dup.items():
        table.loc[("duplicate_rate", block), "transition sampler"] = value
    table.index.names = ["metric", "block"]
    table.attrs.update(burst_threshold_log_gap=fs.threshold, n_a=len(fs.a), n_b=len(fs.b), n_rollouts=n_rollouts)
    return table


def fold_indices(data, fold: int):
    """Array positions of the fold's training systems and of its held-out systems."""
    folds = fold_of(load_splits()).reindex(data.ids).to_numpy()
    return np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()
    data = build_sequence_data(load_train())
    train_idx, val_idx = fold_indices(data, args.fold)
    table = reference_table(data, train_idx, val_idx)
    out = OUTPUT_ROOT / "results" / "tables" / f"generation_references_fold{args.fold}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out)
    with pd.option_context("display.width", 200, "display.max_rows", 200, "display.float_format", "{:.4f}".format):
        print(table)
    print({k: v for k, v in table.attrs.items()}, "->", out)


if __name__ == "__main__":
    main()
