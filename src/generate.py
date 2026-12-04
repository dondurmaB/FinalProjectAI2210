"""Generating event continuations with the generator, and scoring them (PLAN.md §6).

"Ancestral sampling": start from a real held-out prefix, then repeat for `horizon` steps:

1. ask the model for the probabilities of the next event and draw one event at random from them
   (temperature 1 unless asked otherwise);
2. draw the gap before that event from the mixture gap head, given the event;
3. append (event, gap) to the history and feed it back as the next step's input.

We sample instead of always taking the most likely event ("greedy" decoding): greedy decoding would
produce the same, overly regular continuation every time. Sampling several continuations per prefix
shows both the typical behaviour and the variety. No top-k or top-p tricks are used.

The GRU state is carried from step to step, so a rollout costs one GRU step per generated event; a
test checks that this gives exactly the predictions of a full pass over prefix + continuation.

    python -m src.generate --fold 0 --run E120 --run E121 --sweep E120
        # every diagnostic for each generator at temperature 1 next to both references; the --sweep runs
        # also at the event temperatures of SWEEP; 5 example continuations; the event heads vs E088

    python -m src.generate --fold 0 --stress E120
        # stress test: 100-event rollouts after prefixes of the fold's systems with >= 100 events left,
        # every diagnostic per 10-event block next to both references, plus failure-mode statistics

Outputs (results/tables under the output root): generation_diagnostics_fold{k}.csv,
generation_examples_fold{k}.md, generator_event_head_fold{k}.csv; with --stress,
generation_stress_fold{k}.csv, generation_stress_extras_fold{k}.csv, generation_stress_events_fold{k}.csv
and generation_stress_examples_fold{k}.md (read in GENERATION_NOTES.md).
"""
import argparse

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from src.data import OUTPUT_ROOT, load_train
from src.experiment_log import load_run
from src.features import EVENTS
from src.generation_eval import (HORIZON, N_ROLLOUTS, STRESS_BLOCKS, STRESS_HORIZON, Continuations, TransitionSampler,
                                 event_shares, fold_indices, fold_setup, reference_table, stress_extras)
from src.models.generator import GeneratorGRU
from src.seq_data import Z_CLIP, build_sequence_data
from src.validation import MIN_PREFIX, SEED

MODEL_DIR = OUTPUT_ROOT / "models"
TABLES = OUTPUT_ROOT / "results" / "tables"
SWEEP = (0.8, 1.2)  # event temperatures of the side analysis (owner's choice, 2026-11-02)
GRU_REFERENCE = "E088"  # the GRU with the generator's inputs and no gap head
N_EXAMPLES, N_EXAMPLE_ROLLOUTS, N_EXAMPLE_HISTORY = 5, 3, 10
SHORT = {e: "_".join(w[:4] for w in e.split("_")) for e in EVENTS}  # COOLING_FAULT -> COOL_FAUL


def format_events(events, log_gaps) -> str:
    """Events with the gap before each one, e.g. "TEMP_WARN(0.85) COOL_ACTI(1.20)"."""
    return " ".join(f"{SHORT[EVENTS[event]]}({np.exp(log_gap):.2f})" for event, log_gap in zip(events, log_gaps))


def time_inputs(norm_stats: dict, log_gap: torch.Tensor) -> torch.Tensor:
    """The numeric input of steps with these raw log gaps, built exactly as StepNormaliser builds it
    when time is the only numeric input: the standardised, clipped log gap, then its missing flag
    (1 only at a system's first event). Generated gaps must be fed back in the same form."""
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
    rng = torch.Generator(device=device).manual_seed(seed)
    seq_idx, prefix_len = np.asarray(seq_idx), np.asarray(prefix_len)
    events, gaps, all_logits = [], [], []
    for lo in range(0, len(seq_idx), prefixes_per_batch):
        batch_seqs = seq_idx[lo:lo + prefixes_per_batch]
        batch_prefix = prefix_len[lo:lo + prefixes_per_batch]
        longest = int(batch_prefix.max())

        # 1. Read the real prefixes (event type and log gap only) and keep the GRU output and state
        #    after each prefix's own last event.
        cat = torch.as_tensor(data.cat[batch_seqs, :longest, :1]).to(device)
        num = time_inputs(norm_stats, torch.as_tensor(data.log_gap[batch_seqs, :longest])).to(device)
        lengths = torch.as_tensor(batch_prefix)
        out, state = model.encode(cat, num, lengths=lengths)
        last = out[torch.arange(len(batch_seqs), device=device), lengths.to(device) - 1]

        # 2. Copy every prefix n_rollouts times (rows i*R .. i*R+R-1 belong to prefix i), so the
        #    rollouts of one prefix can go their own ways.
        last = last.repeat_interleave(n_rollouts, dim=0)
        state = state.repeat_interleave(n_rollouts, dim=1)

        # 3. Generate one step at a time: draw an event, draw its gap, feed both back into the GRU.
        step_events, step_gaps, step_logits = [], [], []
        for _ in range(horizon):
            logits = model.head(last)
            probabilities = F.softmax(logits / temperature, dim=-1)
            event = torch.multinomial(probabilities, 1, generator=rng).squeeze(-1)
            log_gap = model.gap.sample(model.gap(last, event), generator=rng)
            step_events.append(event)
            step_gaps.append(log_gap)
            step_logits.append(logits)
            # The new step's input: event code + 1 (code 0 is padding) and the normalised log gap.
            out, state = model.encode((event + 1)[:, None, None], time_inputs(norm_stats, log_gap)[:, None, :], state=state)
            last = out[:, 0]
        events.append(torch.stack(step_events, 1).cpu())
        gaps.append(torch.stack(step_gaps, 1).cpu())
        all_logits.append(torch.stack(step_logits, 1).cpu())
    result = (torch.cat(events).numpy(), torch.cat(gaps).numpy())
    return result + (torch.cat(all_logits).numpy(),) if return_logits else result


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
    out = [f"# Example continuations, fold 0, {label}\n",
           "Event (gap before it, in time units). Prefixes drawn at random from half B, not selected.\n"]
    for i in picks:
        s, p = val_idx[i], fs.prefix[i]
        out += [f"## System {data.ids[s]}, prefix {p}\n", "```",
                f"last {N_EXAMPLE_HISTORY} prefix events: "
                + format_events(fs.events[s, p - N_EXAMPLE_HISTORY:p], data.log_gap[s, p - N_EXAMPLE_HISTORY:p]),
                "real:        " + format_events(fs.real.events[i], fs.real.log_gaps[i])]
        for r in range(N_EXAMPLE_ROLLOUTS):
            row = i * N_ROLLOUTS + r
            out.append(f"generated {r + 1}: " + format_events(ev[row], lg[row]))
        out += ["```", ""]
    return "\n".join(out)


def stress_test(exp_id: str, fold: int, data, train_idx, val_idx) -> None:
    """100-event rollouts (temperature 1, N_ROLLOUTS per prefix) after one test-like prefix of every held-out
    system with at least STRESS_HORIZON events after it, scored per 10-event block like the 30-event
    evaluation, next to both references; plus failure-mode statistics and event shares."""
    keep = val_idx[data.lengths[val_idx] - STRESS_HORIZON >= MIN_PREFIX]
    fs = fold_setup(data, train_idx, keep, horizon=STRESS_HORIZON, blocks=STRESS_BLOCKS)
    table = reference_table(data, train_idx, keep, horizon=STRESS_HORIZON, blocks=STRESS_BLOCKS)
    model, stats = load_generator(exp_id, fold)
    ev, lg = sample_continuations(model, stats, data, keep, fs.prefix, horizon=STRESS_HORIZON, seed=SEED + 2)
    rows = np.repeat(np.arange(len(keep)), N_ROLLOUTS)
    summary, dup = fs.score(lambda r, rng: (ev, lg))
    name = f"{exp_id} T=1"
    table[name], table[name + " std"] = summary["mean"], summary["std"]
    for block, value in dup.items():
        table.loc[("duplicate_rate", block), name] = value
    table.attrs.update(n_systems=len(keep))
    table.to_csv(TABLES / f"generation_stress_fold{fold}.csv")

    sampler = TransitionSampler().fit(fs.events[train_idx], data.log_gap[train_idx], data.lengths[train_idx])
    sev, slg = sampler.sample(fs.real.prev[rows], STRESS_HORIZON, np.random.default_rng(SEED + 2))
    conts = {"real": fs.real, name: Continuations(fs.real.prev[rows], ev, lg, rows),
             "transition sampler": Continuations(fs.real.prev[rows], sev, slg, rows)}
    extras = pd.DataFrame({k: stress_extras(c, fs.threshold) for k, c in conts.items()})
    extras.to_csv(TABLES / f"generation_stress_extras_fold{fold}.csv")
    shares = {}
    for k, c in conts.items():
        for part, (lo, hi) in {"1-10": (0, 10), "1-50": (0, 50), "51-100": (50, 100)}.items():
            shares[f"{k} {part}"] = event_shares(c, lo, hi)
    events = pd.DataFrame(shares, index=EVENTS).sort_values("real 1-50", ascending=False)
    events.to_csv(TABLES / f"generation_stress_events_fold{fold}.csv")
    picks = np.sort(np.random.default_rng(SEED).choice(len(keep), N_EXAMPLES, replace=False))
    text = [f"# 100-event continuations, fold {fold}, {exp_id} at temperature 1\n",
            "Event (gap before it). Prefixes drawn at random, not selected.\n"]
    for i in picks:
        text += [f"## System {data.ids[keep[i]]}, prefix {fs.prefix[i]}\n", "```", "real:        " + format_events(fs.real.events[i], fs.real.log_gaps[i])]
        text += [f"generated {r + 1}: " + format_events(ev[i * N_ROLLOUTS + r], lg[i * N_ROLLOUTS + r]) for r in range(2)] + ["```", ""]
    (TABLES / f"generation_stress_examples_fold{fold}.md").write_text("\n".join(text))
    with pd.option_context("display.width", 250, "display.max_rows", 400, "display.max_columns", 20,
                           "display.float_format", "{:.4f}".format):
        print(f"{len(keep)} systems with >= {STRESS_HORIZON} events after a test-like prefix")
        print(table[[c for c in table.columns if not c.endswith("std")]])
        print(extras)
        print(events)


def main():
    ap = argparse.ArgumentParser(description="Roll out generators on a fold's held-out prefixes and score them.")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--run", action="append", default=[], help="generator run id (repeatable)")
    ap.add_argument("--sweep", action="append", default=[], help="run id to also sample at the SWEEP temperatures")
    ap.add_argument("--stress", help="generator run id for the 100-event stress test")
    args = ap.parse_args()
    TABLES.mkdir(parents=True, exist_ok=True)
    data = build_sequence_data(load_train())
    train_idx, val_idx = fold_indices(data, args.fold)
    if args.stress:
        stress_test(args.stress, args.fold, data, train_idx, val_idx)
    if not args.run:
        return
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
