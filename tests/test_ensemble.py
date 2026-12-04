"""Ensemble weights (src.ensemble) on small cases with known answers."""
import numpy as np
import pandas as pd

from src.ensemble import KEYS, average_seeds, combine, evaluate, fit_weights
from src.evaluation import score_cutoff_predictions
from src.features import EVENTS


def probas(n, seed, sharp):
    """Predictions that put `sharp` of the mass on the true class y, the rest spread at random."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 14, n)
    noise = rng.dirichlet(np.ones(14), n) * (1 - sharp)
    noise[np.arange(n), y] += sharp
    return y, noise


def test_combinations_are_distributions_and_reduce_to_a_member():
    _, a = probas(50, 0, 0.5)
    _, b = probas(50, 1, 0.2)
    for method in ("probability", "log-probability"):
        assert np.allclose(combine([a, b], [0.3, 0.7], method).sum(1), 1)
        assert np.allclose(combine([a, b], [1.0, 0.0], method), a)


def test_weights_go_to_the_informative_member():
    y, good = probas(2000, 0, 0.6)
    rng = np.random.default_rng(5)
    useless = rng.dirichlet(np.ones(14), len(y))  # knows nothing about y
    for method in ("probability", "log-probability"):
        w = fit_weights([useless, good], y, method)
        assert np.isclose(w.sum(), 1) and (w >= 0).all() and w[1] > 0.9


def test_weights_match_a_grid_search():
    y, a = probas(1500, 2, 0.3)
    b = 0.5 * a + 0.5 * np.random.default_rng(3).dirichlet(np.ones(14), len(y))
    c = np.roll(a, 1, axis=0)  # mostly wrong
    for method in ("probability", "log-probability"):
        nll = lambda w: -np.log(combine([a, b, c], w, method)[np.arange(len(y)), y]).mean()
        grid = [np.array([i, j, 100 - i - j]) / 100 for i in range(101) for j in range(101 - i)]
        assert nll(fit_weights([a, b, c], y, method)) <= min(map(nll, grid)) + 1e-6


def frame(keys, y, p, fold):
    return pd.concat([keys.reset_index(drop=True), pd.DataFrame(p, columns=EVENTS)], axis=1).assign(
        fold=fold, target=[EVENTS[i] for i in y], y=y)


def test_single_member_reproduces_its_score_and_seeds_pair_up():
    n = 400
    keys = pd.DataFrame({"sequence_id": np.repeat(np.arange(n // 4), 4), "prefix_len": np.tile([90, 120, 150, 200], n // 4)})
    fold = keys["sequence_id"].to_numpy() % 2
    y, _ = probas(n, 9, 0.0)
    members = {}
    for i, (name, seeds) in enumerate((("lgbm", [None]), ("gru", [0, 1]))):
        members[name] = {}
        for s in seeds:
            p = probas(n, 10 * i + (s or 0), 0.4)[1]  # random, plus extra mass on the true class
            p[np.arange(n), y] += 0.3
            p /= p.sum(1, keepdims=True)
            members[name][s] = (frame(keys, y, p, fold), frame(keys, y, p, fold))
    examples = members["gru"][0][0][KEYS + ["fold", "target"]]
    per_fold, _ = evaluate(("lgbm",), members, examples, None)
    want = score_cutoff_predictions(members["lgbm"][None][0][KEYS + EVENTS], examples, EVENTS)["per_fold"]
    assert per_fold == want
    per_fold, weights = evaluate(("lgbm", "gru"), members, examples, "probability")
    assert len(weights) == 4 and {w["seed"] for w in weights} == {0, 1}  # 2 seeds x 2 folds, LightGBM with each


def test_seed_average_is_the_row_mean_and_pairs_with_lightgbm():
    n = 200
    keys = pd.DataFrame({"sequence_id": np.repeat(np.arange(n // 4), 4), "prefix_len": np.tile([90, 120, 150, 200], n // 4)})
    fold = keys["sequence_id"].to_numpy() % 2
    y, lgbm = probas(n, 1, 0.3)
    seeds = [probas(n, 20 + s, 0.4)[1] for s in range(3)]
    gru = {s: (frame(keys, y, p, fold).assign(seed=s, temperature=1.0),) * 2 for s, p in enumerate(seeds)}
    avg = average_seeds(list(gru.values()))
    assert np.allclose(avg[0][EVENTS].to_numpy(), np.mean(seeds, axis=0)) and "seed" not in avg[0]
    geo = np.exp(np.mean(np.log(seeds), axis=0))
    assert np.allclose(average_seeds(list(gru.values()), "log-probability")[0][EVENTS].to_numpy(), geo / geo.sum(1, keepdims=True))
    members = {"lgbm": {None: (frame(keys, y, lgbm, fold),) * 2}, "gru": {None: avg}}
    examples = avg[0][KEYS + ["fold", "target"]]
    _, weights = evaluate(("lgbm", "gru"), members, examples, "log-probability")
    assert [w["seed"] for w in weights] == [None, None]  # one fit per fold
