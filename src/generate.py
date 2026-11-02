"""Ancestral sampling of continuations from the generator (PLAN.md §6).

After a prefix, every step draws the next event from the model's event distribution (temperature 1
unless asked otherwise), then the gap before it from the mixture gap head given that event, and
feeds both back as the next step's input. No greedy decoding, no top-k or top-p.

The GRU state is carried from step to step, so a rollout costs one GRU step per generated event; a
test checks that this gives exactly the predictions of a full pass over prefix + continuation.

    python -m src.generate --fold 0 --run E120 --run E121 --sweep E120
        # every diagnostic for each generator at temperature 1 next to both references; the --sweep runs
        # also at the event temperatures of SWEEP; 5 example continuations; the event heads vs E088

Outputs (results/tables under the output root): generation_diagnostics_fold{k}.csv,
generation_examples_fold{k}.md, generator_event_head_fold{k}.csv.
"""
import argparse

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from src.data import OUTPUT_ROOT, load_train
from src.experiment_log import load_run
from src.features import EVENTS
from src.generation_eval import HORIZON, N_ROLLOUTS, fold_indices, fold_setup, reference_table
from src.models.generator import GeneratorGRU
from src.seq_data import Z_CLIP, build_sequence_data
from src.validation import SEED

MODEL_DIR = OUTPUT_ROOT / "models"
TABLES = OUTPUT_ROOT / "results" / "tables"
SWEEP = (0.8, 1.2)  # event temperatures of the side analysis (owner's choice, 2026-11-02)
GRU_REFERENCE = "E088"  # the GRU with the generator's inputs and no gap head
N_EXAMPLES, N_EXAMPLE_ROLLOUTS, N_EXAMPLE_HISTORY = 5, 3, 10
SHORT = {e: "_".join(w[:4] for w in e.split("_")) for e in EVENTS}  # COOLING_FAULT -> COOL_FAUL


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


def load_generator(exp_id: str, fold: int, seed: int = 0, device="cpu"):
    """The generator saved by src.train_seq for one fold and seed, and its normaliser statistics."""
    ckpt = torch.load(MODEL_DIR / f"{exp_id}_fold{fold}_seed{seed}.pt", map_location=device, weights_only=False)
    n_num = time_inputs(ckpt["norm_stats"], torch.zeros(1)).shape[-1]
    model = GeneratorGRU(n_num=n_num, **ckpt["config"]["model_params"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt["norm_stats"]


def event_head_table(runs, fold: int) -> pd.DataFrame:
    """Each generator's event head at fold k's frozen cutoffs next to the GRU with the same inputs (seed 0)."""
    ref = load_run(GRU_REFERENCE)["details"]["per_seed"]["0"]["cutoff_per_fold"][str(fold)]
    rows = [{"run": GRU_REFERENCE, "gap head": "none", "cutoff log loss": ref, "Δ vs " + GRU_REFERENCE: 0.0}]
    for r in runs:
        rec = load_run(r)["details"]
        fr = [f for f in rec["fold_records"] if f["fold"] == fold and f["seed"] == 0][0]
        score = rec["per_seed"]["0"]["cutoff_per_fold"][str(fold)]
        rows.append({"run": r, "gap head": f"{rec['config']['model_params']['n_components']} log-normal(s)",
                     "cutoff log loss": score, "Δ vs " + GRU_REFERENCE: score - ref,
                     "inner-val gap NLL": fr["inner_val_gap_nll"], "best epoch": fr["best_epoch"]})
    return pd.DataFrame(rows)


def examples_markdown(fs, val_idx, data, generated: dict, label: str, seed: int = SEED) -> str:
    """N_EXAMPLES prefixes drawn at random from half B: the last prefix events, the real continuation and
    the first N_EXAMPLE_ROLLOUTS generated ones (event, then the gap before it in brackets)."""
    ev, lg = generated
    picks = np.sort(np.random.default_rng(seed).choice(fs.b, N_EXAMPLES, replace=False))
    show = lambda e, g: " ".join(f"{SHORT[EVENTS[x]]}({np.exp(y):.2f})" for x, y in zip(e, g))
    out = [f"# Example continuations, fold 0, {label}\n",
           "Event (gap before it, in time units). Prefixes drawn at random from half B, not selected.\n"]
    for i in picks:
        s, p = val_idx[i], fs.prefix[i]
        out += [f"## System {data.ids[s]}, prefix {p}\n", "```",
                f"last {N_EXAMPLE_HISTORY} prefix events: "
                + show(fs.events[s, p - N_EXAMPLE_HISTORY:p], data.log_gap[s, p - N_EXAMPLE_HISTORY:p]),
                "real:        " + show(fs.real.events[i], fs.real.log_gaps[i])]
        for r in range(N_EXAMPLE_ROLLOUTS):
            row = i * N_ROLLOUTS + r
            out.append(f"generated {r + 1}: " + show(ev[row], lg[row]))
        out += ["```", ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description="Roll out generators on a fold's held-out prefixes and score them.")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--run", action="append", required=True, help="generator run id (repeatable)")
    ap.add_argument("--sweep", action="append", default=[], help="run id to also sample at the SWEEP temperatures")
    args = ap.parse_args()
    TABLES.mkdir(parents=True, exist_ok=True)
    data = build_sequence_data(load_train())
    train_idx, val_idx = fold_indices(data, args.fold)
    fs = fold_setup(data, train_idx, val_idx)
    table = reference_table(data, train_idx, val_idx)
    for exp_id in args.run:
        model, stats = load_generator(exp_id, args.fold)
        for temperature in (1.0,) + (SWEEP if exp_id in args.sweep else ()):
            generated = sample_continuations(model, stats, data, val_idx, fs.prefix, seed=SEED + 2, temperature=temperature)
            expected_rows = np.repeat(np.arange(len(val_idx)), N_ROLLOUTS)

            def sample(rows, rng, generated=generated):
                assert np.array_equal(rows, expected_rows)  # rollouts of a prefix are consecutive rows
                return generated

            summary, dup = fs.score(sample)
            name = f"{exp_id} T={temperature:g}"
            table[name], table[name + " std"] = summary["mean"], summary["std"]
            for block, value in dup.items():
                table.loc[("duplicate_rate", block), name] = value
            if temperature == 1.0 and exp_id == args.run[0]:
                (TABLES / f"generation_examples_fold{args.fold}.md").write_text(
                    examples_markdown(fs, val_idx, data, generated, f"{exp_id}, temperature 1"))
            print(f"{name}: done", flush=True)
    table.to_csv(TABLES / f"generation_diagnostics_fold{args.fold}.csv")
    heads = event_head_table(args.run, args.fold)
    heads.to_csv(TABLES / f"generator_event_head_fold{args.fold}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 300, "display.max_columns", 20,
                           "display.float_format", "{:.4f}".format):
        print(table[[c for c in table.columns if not c.endswith("std")]])
        print(heads)


if __name__ == "__main__":
    main()
