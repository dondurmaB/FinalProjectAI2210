"""Generator: a GRU that predicts the next event *and* the time gap before it (DECISIONS #35).

To generate a continuation we need both what happens next and when. The model splits this into two
parts:

    p(next event, next gap | history) = p(event | history) * p(gap | history, event)

* The event part is the GRU classifier, with E088's inputs (event embedding + log gap only, because
  sensor readings are not available for generated steps).
* The gap part is a "mixture density" head: the log gap follows a mixture of K normal distributions
  (so the gap follows a mixture of K log-normals). A mixture can have several peaks, e.g. one for
  quick follow-up events and one for long quiet periods. The weights, means and spreads of the K
  components are computed from the GRU state and an embedding of the next event, so the gap can
  depend on which event comes next. Each spread is at least `min_sigma`, so no component can
  collapse onto a single value.

The recorded gaps are clipped to [0.05, 7.5] (0.27% and 0.04% of them sit exactly on a bound). With
`gap_bounds`, a log gap on a bound counts as "censored" (we only know it was at least that extreme):
its likelihood is the mixture's probability mass beyond the bound, and sampled gaps are clamped to
the bounds, which reproduces those point masses.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from src.features import EVENTS
from src.models.gru import GRUModel

LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)  # the constant log(sqrt(2*pi)) in the normal density


class MixtureGapHead(nn.Module):
    """Predicts a mixture of K normal distributions over the log gap before the next event."""

    def __init__(self, d_state: int, n_components: int = 8, event_dim: int = 16, hidden: int = 64,
                 min_sigma: float = 0.05, gap_bounds=None):
        super().__init__()
        self.k, self.min_sigma = n_components, min_sigma
        self.bounds = None if gap_bounds is None else tuple(math.log(b) for b in gap_bounds)
        self.event = nn.Embedding(len(EVENTS), event_dim)
        # Outputs 3 numbers per component: a weight logit, a mean and a (raw) spread.
        self.net = nn.Sequential(nn.Linear(d_state + event_dim, hidden), nn.GELU(), nn.Linear(hidden, 3 * n_components))
        # A sensible starting point: means spread evenly over the typical log gaps (-2.5 .. 1.5) and
        # spreads near 0.5. softplus(log(expm1(0.5))) = 0.5, see forward().
        with torch.no_grad():
            self.net[-1].bias[n_components:2 * n_components] = torch.linspace(-2.5, 1.5, n_components + 2)[1:-1]
            self.net[-1].bias[2 * n_components:] = math.log(math.expm1(0.5))

    def forward(self, state: torch.Tensor, next_event: torch.Tensor):
        """state [..., d_state], next_event [...] codes 0..13  ->  (log weights, means, spreads), each [..., K]."""
        raw = self.net(torch.cat([state, self.event(next_event.clamp(min=0))], dim=-1))
        weight_logits, means, raw_spreads = raw.split(self.k, dim=-1)
        log_weights = F.log_softmax(weight_logits, dim=-1)  # the K weights are positive and sum to 1
        spreads = self.min_sigma + F.softplus(raw_spreads)  # softplus > 0, so every spread > min_sigma
        return log_weights, means, spreads

    def log_prob(self, params, y: torch.Tensor) -> torch.Tensor:
        """log density of the log gap y under the mixture (a log probability for censored values).

        For one component:  log N(y; mean, spread) = -z^2 / 2 - log(spread) - log(sqrt(2 pi)),
        with z = (y - mean) / spread. For the mixture we need log(sum_k w_k N_k); logsumexp computes
        log(sum(exp(...))) without overflow or underflow.
        """
        log_weights, means, spreads = params
        z = (y.unsqueeze(-1) - means) / spreads
        out = torch.logsumexp(log_weights - 0.5 * z ** 2 - torch.log(spreads) - LOG_SQRT_2PI, dim=-1)
        if self.bounds is not None:
            lo, hi = self.bounds
            # log P(Y <= lo) and log P(Y >= hi); log_ndtr (log of the normal CDF) stays accurate far
            # into the tails, where the plain CDF would round to 0.
            low = torch.logsumexp(log_weights + torch.special.log_ndtr((lo - means) / spreads), dim=-1)
            high = torch.logsumexp(log_weights + torch.special.log_ndtr((means - hi) / spreads), dim=-1)
            out = torch.where(y <= lo + 1e-6, low, torch.where(y >= hi - 1e-6, high, out))
        return out

    def sample(self, params, generator=None) -> torch.Tensor:
        """Draw one log gap per row: first pick a component by its weight, then draw from that normal."""
        log_weights, means, spreads = params
        flat_weights = log_weights.reshape(-1, self.k).exp()
        component = torch.multinomial(flat_weights, 1, generator=generator).reshape(log_weights.shape[:-1])
        # The mean and spread of the chosen component of each row.
        mean = means.gather(-1, component.unsqueeze(-1)).squeeze(-1)
        spread = spreads.gather(-1, component.unsqueeze(-1)).squeeze(-1)
        y = mean + spread * torch.randn(mean.shape, generator=generator, device=mean.device)
        return y if self.bounds is None else y.clamp(*self.bounds)


class GeneratorGRU(GRUModel):
    """A GRU on events + log gaps with two heads: next event (classifier) and next gap (mixture).

    forward returns (event logits, GRU states); the gap head needs the true next event, so it is
    applied in loss() (during training) or after sampling the event (during generation).
    """

    def __init__(self, n_num: int, use_categoricals: bool = False, n_components: int = 8, min_sigma: float = 0.05,
                 gap_event_dim: int = 16, gap_hidden: int = 64, gap_bounds=None, **gru_params):
        if use_categoricals:
            raise ValueError("the generator sees events and gaps only: set inputs.categoricals to false")
        super().__init__(n_num, use_categoricals=False, **gru_params)
        self.gap = MixtureGapHead(self.gru.hidden_size, n_components, gap_event_dim, gap_hidden, min_sigma, gap_bounds)

    def encode(self, cat, num, state=None, lengths=None):
        """GRU states for every step, and the final state.

        state: a GRU state to continue from (used when generating one step at a time).
        lengths: the real length of each sequence. Padded steps are then skipped ("packing"), so the
        final state is the state after each sequence's own last step, not after its padding.
        """
        x = self.input(torch.cat([self.embeddings[0](cat[:, :, 0]), num], dim=-1))
        if lengths is None:
            return self.gru(x, state)
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, final = self.gru(packed, state)
        out = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=cat.shape[1])[0]
        return out, final

    def forward(self, cat, num):
        out, _ = self.encode(cat, num)
        return self.head(out), out

    def event_logits(self, output):
        return output[0]

    def gap_log_prob(self, output, next_event, next_log_gap):
        """[B, T] log p(gap before the next event | history, next event)."""
        gru_states = output[1]
        return self.gap.log_prob(self.gap(gru_states, next_event), next_log_gap)

    def gap_nll(self, output, batch: dict) -> torch.Tensor:
        """Mean negative log-likelihood of the gaps, over the steps that have a next event and a gap."""
        event, gap = batch["event"], batch["log_gap"]
        valid = (event >= 0) & torch.isfinite(gap)
        safe_gap = torch.where(valid, gap, torch.zeros_like(gap))  # placeholder 0 where the gap is unused
        return -self.gap_log_prob(output, event, safe_gap)[valid].mean()

    def loss(self, output, batch: dict):
        """Event cross-entropy + gap negative log-likelihood: the generator learns both at once."""
        return super().loss(output, batch) + self.gap_nll(output, batch)
