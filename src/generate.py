"""Ancestral sampling of continuations from the generator (PLAN.md §6).

After a prefix, every step draws the next event from the model's event distribution (temperature 1
unless asked otherwise), then the gap before it from the mixture gap head given that event, and
feeds both back as the next step's input. No greedy decoding, no top-k or top-p.

The GRU state is carried from step to step, so a rollout costs one GRU step per generated event; a
test checks that this gives exactly the predictions of a full pass over prefix + continuation.
"""
import numpy as np
import torch
from torch.nn import functional as F

from src.generation_eval import HORIZON, N_ROLLOUTS
from src.seq_data import Z_CLIP
from src.validation import SEED


def time_inputs(norm_stats: dict, log_gap: torch.Tensor) -> torch.Tensor:
    """The numeric input of steps with these raw log gaps, built as StepNormaliser builds it when time is
    the only numeric input: the standardised, clipped log gap, then its missing flag (1 only at a
    system's first event)."""
    if set(norm_stats) != {"time"}:
        raise ValueError("the generator's numeric input must be the log gap alone")
    mean, std, has_nan = (np.asarray(v) for v in norm_stats["time"])
    z = ((log_gap - float(mean[0])) / float(std[0])).clamp(-Z_CLIP, Z_CLIP)
    missing = torch.isnan(z)
    parts = [torch.where(missing, torch.zeros_like(z), z)] + ([missing.to(z.dtype)] if has_nan[0] else [])
    return torch.stack(parts, dim=-1).float()


@torch.no_grad()
def sample_continuations(model, norm_stats: dict, data, seq_idx, prefix_len, horizon: int = HORIZON,
                         n_rollouts: int = N_ROLLOUTS, seed: int = SEED, temperature: float = 1.0,
                         prefixes_per_batch: int = 256, return_logits: bool = False):
    """n_rollouts continuations of `horizon` events after each prefix (events 0..prefix_len-1 of system
    seq_idx[i]). Returns (events [n * R, H] codes, log gaps [n * R, H]); the R rollouts of a prefix are
    consecutive rows. `temperature` divides the event logits only. With return_logits, also the event
    logits each step sampled from [n * R, H, 14] (for tests)."""
    model.eval()
    device = next(model.parameters()).device
    gen = torch.Generator(device=device).manual_seed(seed)
    seq_idx, prefix_len = np.asarray(seq_idx), np.asarray(prefix_len)
    events, gaps, all_logits = [], [], []
    for lo in range(0, len(seq_idx), prefixes_per_batch):
        s, p = seq_idx[lo:lo + prefixes_per_batch], prefix_len[lo:lo + prefixes_per_batch]
        T = int(p.max())
        cat = torch.as_tensor(data.cat[s, :T, :1]).to(device)
        num = time_inputs(norm_stats, torch.as_tensor(data.log_gap[s, :T])).to(device)
        lengths = torch.as_tensor(p)
        out, state = model.encode(cat, num, lengths=lengths)
        last = out[torch.arange(len(s), device=device), lengths.to(device) - 1].repeat_interleave(n_rollouts, dim=0)
        state = state.repeat_interleave(n_rollouts, dim=1)
        ev, lg, lt = [], [], []
        for _ in range(horizon):
            logits = model.head(last)
            e = torch.multinomial(F.softmax(logits / temperature, dim=-1), 1, generator=gen).squeeze(-1)
            g = model.gap.sample(model.gap(last, e), generator=gen)
            ev.append(e), lg.append(g), lt.append(logits)
            o, state = model.encode((e + 1)[:, None, None], time_inputs(norm_stats, g)[:, None, :], state=state)
            last = o[:, 0]
        events.append(torch.stack(ev, 1).cpu()), gaps.append(torch.stack(lg, 1).cpu()), all_logits.append(torch.stack(lt, 1).cpu())
    out = (torch.cat(events).numpy(), torch.cat(gaps).numpy())
    return out + (torch.cat(all_logits).numpy(),) if return_logits else out
