"""Generator (src.models.generator, src.generate): the mixture gap likelihood against numerical checks,
sampling, and step-by-step rollouts against a full forward pass."""
import math

import numpy as np
import pytest
import torch
from scipy.stats import norm as normal

from src.generate import sample_continuations, time_inputs
from src.models.generator import GeneratorGRU, MixtureGapHead
from src.seq_data import StepNormaliser, build_sequence_data
from tests.test_seq_model import synthetic

BOUNDS = (0.05, 7.5)


def random_params(n=5, k=8, seed=0, min_sigma=0.05, bounds=None):
    torch.manual_seed(seed)
    head = MixtureGapHead(d_state=12, n_components=k, min_sigma=min_sigma, gap_bounds=bounds).double()
    params = head(torch.randn(n, 12, dtype=torch.float64), torch.randint(0, 14, (n,)))
    return head.requires_grad_(False), tuple(x.detach() for x in params)


def numpy_mixture(params):
    logw, mu, sigma = (x.detach().numpy() for x in params)
    return np.exp(logw), mu, sigma


def test_log_prob_matches_a_direct_mixture():
    head, params = random_params()
    w, mu, sigma = numpy_mixture(params)
    y = torch.linspace(-4, 3, 7, dtype=torch.float64)[:, None].expand(7, 5)
    got = head.log_prob(tuple(x.unsqueeze(0).expand(7, -1, -1) for x in params), y).numpy()
    want = np.log((w[None] * normal.pdf(y.numpy()[..., None], mu[None], sigma[None])).sum(-1))
    np.testing.assert_allclose(got, want, rtol=1e-10)


def test_density_integrates_to_one():
    head, params = random_params(n=3)
    y = torch.linspace(-20, 20, 400_001, dtype=torch.float64)
    for i in range(3):
        p = head.log_prob(tuple(x[i].expand(len(y), -1) for x in params), y).exp().numpy()
        assert abs(np.trapezoid(p, y.numpy()) - 1) < 1e-6


def test_censored_likelihood_puts_the_tails_on_the_bounds():
    head, params = random_params(n=3, bounds=BOUNDS)
    w, mu, sigma = numpy_mixture(params)
    lo, hi = math.log(BOUNDS[0]), math.log(BOUNDS[1])
    for i in range(3):
        at = lambda v: head.log_prob(tuple(x[i:i + 1] for x in params), torch.tensor([v], dtype=torch.float64)).item()
        assert np.isclose(at(lo), np.log((w[i] * normal.cdf(lo, mu[i], sigma[i])).sum()), rtol=1e-10)
        assert np.isclose(at(hi), np.log((w[i] * normal.sf(hi, mu[i], sigma[i])).sum()), rtol=1e-10)
        y = torch.linspace(lo + 1e-5, hi - 1e-5, 200_001, dtype=torch.float64)
        inside = np.trapezoid(head.log_prob(tuple(x[i].expand(len(y), -1) for x in params), y).exp().numpy(), y.numpy())
        # point masses + density = 1 (the 1e-5 left out at each end of the integral costs about 2e-6)
        assert abs(math.exp(at(lo)) + inside + math.exp(at(hi)) - 1) < 1e-5


def test_spread_has_a_floor():
    head = MixtureGapHead(d_state=4, n_components=3, min_sigma=0.05)
    with torch.no_grad():
        head.net[-1].bias[6:] = -50.0  # push the raw spread far down
    _, _, sigma = head(torch.zeros(2, 4), torch.zeros(2, dtype=torch.long))
    assert (sigma >= 0.05).all()


@pytest.mark.parametrize("bounds", [None, BOUNDS])
def test_samples_are_positive_gaps_from_the_mixture(bounds):
    head, params = random_params(n=1, bounds=bounds)
    many = tuple(x.expand(200_000, -1) for x in params)
    y = head.sample(many, generator=torch.Generator().manual_seed(0)).numpy()
    gaps = np.exp(y)
    assert np.isfinite(gaps).all() and (gaps > 0).all()
    w, mu, sigma = numpy_mixture(params)
    for q in (-1.5, -0.5, 0.5):  # empirical CDF vs the mixture's CDF
        assert abs((y <= q).mean() - (w[0] * normal.cdf(q, mu[0], sigma[0])).sum()) < 0.005
    if bounds:
        assert gaps.min() >= BOUNDS[0] - 1e-9 and gaps.max() <= BOUNDS[1] + 1e-9


def small_generator(data, seed=0, bounds=None):
    norm = StepNormaliser(sensors=False, time=True).fit(data, np.arange(len(data.ids)))
    torch.manual_seed(seed)
    model = GeneratorGRU(n_num=norm.transform(data).shape[2], event_dim=8, d_input=16, hidden=16, layers=2,
                         n_components=3, gap_hidden=8, gap_bounds=bounds).eval()
    return model, norm


def test_time_inputs_match_the_normaliser():
    data = build_sequence_data(synthetic())
    model, norm = small_generator(data)
    want = norm.transform(data)
    got = time_inputs(norm.stats, torch.as_tensor(data.log_gap)).numpy()
    valid = np.arange(data.max_len)[None, :] < data.lengths[:, None]
    np.testing.assert_allclose(got[valid], want[valid], rtol=0, atol=1e-6)


@pytest.mark.parametrize("bounds", [None, BOUNDS])
def test_rollouts_match_a_full_pass(bounds):
    """Step-by-step sampling with a carried state gives the logits of one pass over prefix + continuation."""
    data = build_sequence_data(synthetic(n_seq=4, min_len=30, max_len=40))
    model, norm = small_generator(data, bounds=bounds)
    seq, prefix, H, R = np.arange(4), np.array([12, 20, 7, 25]), 6, 3
    ev, lg, logits = sample_continuations(model, norm.stats, data, seq, prefix, horizon=H, n_rollouts=R, seed=1,
                                          return_logits=True)
    assert ev.shape == (12, H) and (np.exp(lg) > 0).all() and ((ev >= 0) & (ev < 14)).all()
    for row in range(len(ev)):
        i, p = seq[row // R], prefix[row // R]
        cat = np.concatenate([data.cat[i, :p, :1], ev[row][:, None] + 1])[None]
        log_gap = np.concatenate([data.log_gap[i, :p], lg[row]])[None]
        with torch.no_grad():
            full, _ = model(torch.as_tensor(cat), time_inputs(norm.stats, torch.as_tensor(log_gap)))
        np.testing.assert_allclose(logits[row], full[0, p - 1: p - 1 + H].numpy(), atol=1e-5)
    again = sample_continuations(model, norm.stats, data, seq, prefix, horizon=H, n_rollouts=R, seed=1)
    np.testing.assert_array_equal(again[0], ev), np.testing.assert_array_equal(again[1], lg)  # reproducible


def test_loss_is_event_ce_plus_gap_nll():
    data = build_sequence_data(synthetic(n_seq=3))
    model, norm = small_generator(data)
    cat, num = torch.as_tensor(data.cat[:, :, :1]), torch.as_tensor(norm.transform(data))
    nxt = np.full_like(data.log_gap, np.nan)
    nxt[:, :-1] = data.log_gap[:, 1:]
    batch = {"event": torch.as_tensor(data.target), "log_gap": torch.as_tensor(nxt)}
    out = model(cat, num)
    valid = data.target >= 0
    lp = model.gap_log_prob(out, batch["event"], torch.nan_to_num(batch["log_gap"])).detach().numpy()
    ce = torch.nn.functional.cross_entropy(out[0][torch.as_tensor(valid)], batch["event"][torch.as_tensor(valid)]).item()
    assert np.isclose(model.loss(out, batch).item(), ce - lp[valid].mean(), rtol=1e-5)


def test_saved_generator_reloads_and_is_scored_like_the_references(tmp_path, monkeypatch):
    import src.generate as gen
    from src.generation_eval import N_ROLLOUTS, fold_setup
    data = build_sequence_data(synthetic(n_seq=24, min_len=125, max_len=140))
    model, norm = small_generator(data, bounds=BOUNDS)
    cfg = {"model_params": {"event_dim": 8, "d_input": 16, "hidden": 16, "layers": 2, "n_components": 3,
                            "gap_hidden": 8, "gap_bounds": list(BOUNDS)}}
    torch.save({"state_dict": model.state_dict(), "norm_stats": norm.stats, "config": cfg}, tmp_path / "E999_fold0_seed0.pt")
    monkeypatch.setattr(gen, "MODEL_DIR", tmp_path)
    loaded, stats = gen.load_generator("E999", 0)
    train_idx, val_idx = np.arange(12), np.arange(12, 24)
    fs = fold_setup(data, train_idx, val_idx)
    ev, lg = gen.sample_continuations(loaded, stats, data, val_idx, fs.prefix, seed=3)
    again = gen.sample_continuations(model, norm.stats, data, val_idx, fs.prefix, seed=3)
    np.testing.assert_array_equal(ev, again[0])  # the reloaded model samples exactly like the trained one
    summary, dup = fs.score(lambda rows, rng: (ev, lg))
    assert ev.shape == (len(val_idx) * N_ROLLOUTS, 30) and np.isfinite(summary["mean"][("js_marginal", "1-30")])
    text = gen.examples_markdown(fs, val_idx, data, (ev, lg), "test")
    assert text.count("## System") == gen.N_EXAMPLES and text.count("generated 3:") == gen.N_EXAMPLES
