"""Generator: a GRU over events and time gaps that predicts the next event and the gap before it.

p(next event, next gap | history) = p(event | history) · p(gap | history, event)  (DECISIONS #35)

The event part is the GRU classifier with E088's inputs (event embedding + log gap). The gap part is a
mixture of K normals over the log gap (a mixture of K log-normals over the gap), whose weights, means
and spreads come from the GRU state and an embedding of the next event. Each spread is at least
`min_sigma`, so no component can collapse onto a single value.

The recorded gaps are clipped to [0.05, 7.5] (0.27% and 0.04% of them sit exactly on a bound). With
`gap_bounds`, a log gap on a bound counts as censored: its likelihood is the mixture's probability mass
beyond the bound, and sampled gaps are clamped to the bounds, which reproduces those point masses.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from src.features import EVENTS
from src.models.gru import GRUModel

LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


class MixtureGapHead(nn.Module):
    def __init__(self, d_state: int, n_components: int = 8, event_dim: int = 16, hidden: int = 64,
                 min_sigma: float = 0.05, gap_bounds=None):
        super().__init__()
        self.k, self.min_sigma = n_components, min_sigma
        self.bounds = None if gap_bounds is None else tuple(math.log(b) for b in gap_bounds)
        self.event = nn.Embedding(len(EVENTS), event_dim)
        self.net = nn.Sequential(nn.Linear(d_state + event_dim, hidden), nn.GELU(), nn.Linear(hidden, 3 * n_components))
        with torch.no_grad():  # start with means spread evenly inside the typical log gaps (-2.5..1.5), spreads near 0.5
            self.net[-1].bias[n_components:2 * n_components] = torch.linspace(-2.5, 1.5, n_components + 2)[1:-1]
            self.net[-1].bias[2 * n_components:] = math.log(math.expm1(0.5))

    def forward(self, state: torch.Tensor, next_event: torch.Tensor):
        """state [..., d_state], next_event [...] codes 0..13 -> (log weights, means, spreads), each [..., K]."""
        raw = self.net(torch.cat([state, self.event(next_event.clamp(min=0))], dim=-1))
        logits, mu, s = raw.split(self.k, dim=-1)
        return F.log_softmax(logits, dim=-1), mu, self.min_sigma + F.softplus(s)

    def log_prob(self, params, y: torch.Tensor) -> torch.Tensor:
        """log density of the log gap y (log probability for a censored value on a bound)."""
        logw, mu, sigma = params
        z = (y.unsqueeze(-1) - mu) / sigma
        out = torch.logsumexp(logw - 0.5 * z ** 2 - torch.log(sigma) - LOG_SQRT_2PI, dim=-1)
        if self.bounds is not None:
            lo, hi = self.bounds
            # log P(Y <= lo) and log P(Y >= hi); log_ndtr is accurate far into the tails
            low = torch.logsumexp(logw + torch.special.log_ndtr((lo - mu) / sigma), dim=-1)
            high = torch.logsumexp(logw + torch.special.log_ndtr((mu - hi) / sigma), dim=-1)
            out = torch.where(y <= lo + 1e-6, low, torch.where(y >= hi - 1e-6, high, out))
        return out

    def sample(self, params, generator=None) -> torch.Tensor:
        """One log gap per row: pick a component by its weight, then draw from that normal."""
        logw, mu, sigma = params
        flat = logw.reshape(-1, self.k)
        comp = torch.multinomial(flat.exp(), 1, generator=generator).reshape(logw.shape[:-1])
        m, s = (x.gather(-1, comp.unsqueeze(-1)).squeeze(-1) for x in (mu, sigma))
        y = m + s * torch.randn(m.shape, generator=generator, device=m.device)
        return y if self.bounds is None else y.clamp(*self.bounds)


class GeneratorGRU(GRUModel):
    """GRU on events + log gaps with a next-event head and a mixture gap head. forward returns
    (event logits, GRU states); the gap head is applied in loss() with the true next event."""

    def __init__(self, n_num: int, use_categoricals: bool = False, n_components: int = 8, min_sigma: float = 0.05,
                 gap_event_dim: int = 16, gap_hidden: int = 64, gap_bounds=None, **gru_params):
        if use_categoricals:
            raise ValueError("the generator sees events and gaps only: set inputs.categoricals to false")
        super().__init__(n_num, use_categoricals=False, **gru_params)
        self.gap = MixtureGapHead(self.gru.hidden_size, n_components, gap_event_dim, gap_hidden, min_sigma, gap_bounds)

    def encode(self, cat, num, state=None, lengths=None):
        """GRU states for every step (and the final state); with `lengths`, padded steps are skipped so the
        final state is the state after each sequence's own last step."""
        x = self.input(torch.cat([self.embeddings[0](cat[:, :, 0]), num], dim=-1))
        if lengths is None:
            return self.gru(x, state)
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, final = self.gru(packed, state)
        return nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=cat.shape[1])[0], final

    def forward(self, cat, num):
        out, _ = self.encode(cat, num)
        return self.head(out), out

    def event_logits(self, output):
        return output[0]

    def gap_log_prob(self, output, next_event, next_log_gap):
        """[B, T] log p(gap before the next event | history, next event)."""
        return self.gap.log_prob(self.gap(output[1], next_event), next_log_gap)

    def gap_nll(self, output, batch: dict) -> torch.Tensor:
        """Mean gap NLL over the steps with a next event and a gap."""
        event, gap = batch["event"], batch["log_gap"]
        valid = (event >= 0) & torch.isfinite(gap)
        return -self.gap_log_prob(output, event, torch.where(valid, gap, torch.zeros_like(gap)))[valid].mean()

    def loss(self, output, batch: dict):
        return super().loss(output, batch) + self.gap_nll(output, batch)
