"""Figures for the presentation slides, from the run records and the results tables; trains nothing.

    python -m src.presentation_figures    # -> results/figures/presentation/*.png under the output root

1. pipeline.png: data -> validation -> models -> seed averaging and ensemble -> test, plus the
   generator branch;
2. model_comparison.png: CV and test log loss per model, baselines included;
3. ablations.png: the shared GRU and Transformer ablations side by side (fold-paired Δ vs each final's
   seed-0 run);
4. rollout_<system>.png: 3 example rollouts as event strips (prefix, real continuation, generated ones);
5. generator_diagnostics.png: the generator against the two references (real vs real, transition sampler).

One style for all: 16:9, large type for a projector, recessive axes, text in neutral ink. Model colours
are the categorical slots used by the report figures (GRU blue, Transformer orange, LightGBM aqua);
events are grouped into three coloured families plus grey for RECOVERY, each cell labelled with its
code, so colour never carries identity alone.
"""
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

from src.data import OUTPUT_ROOT, REPO_ROOT
from src.experiment_log import load_run
from src.features import EVENTS

OUT = OUTPUT_ROOT / "results" / "figures" / "presentation"
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
NEUTRAL, NEUTRAL_BOX = "#c3c2b7", "#f0efec"
MODEL = {"GRU": BLUE, "Transformer": ORANGE, "LightGBM": AQUA}
SIZE = (13.33, 7.5)

plt.rcParams.update({
    "font.size": 18, "axes.titlesize": 20, "axes.labelsize": 18, "xtick.labelsize": 16, "ytick.labelsize": 17,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": MUTED,
})


def table(name: str, **kwargs) -> pd.DataFrame:
    """A results table, from the output root first, then the tracked copy."""
    for root in (OUTPUT_ROOT, REPO_ROOT):
        path = root / "results" / "tables" / name
        if path.exists():
            return pd.read_csv(path, **kwargs)
    raise FileNotFoundError(name)


def _axes(ax, grid="x"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, length=0)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


# 1. Pipeline ------------------------------------------------------------------------------------------

def _box(ax, x, y, w, h, title, body, accent=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", facecolor=NEUTRAL_BOX,
                                edgecolor=NEUTRAL, linewidth=1.5))
    if accent:
        ax.add_patch(Rectangle((x, y), 0.09, h, facecolor=accent, edgecolor="none"))
    ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=17, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 0.65, body, ha="center", va="top", fontsize=13, color=MUTED, linespacing=1.35)


def _arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=2, mutation_scale=18,
                                                        shrinkA=0, shrinkB=0))


def pipeline():
    fig, ax = plt.subplots(figsize=SIZE)
    ax.set_xlim(0, 13.33)
    ax.set_ylim(0, 7.5)
    ax.axis("off")
    ax.text(0.15, 7.05, "From the raw event logs to the test score", fontsize=21, fontweight="bold", color=INK)
    top, h = 3.9, 2.5
    mid = top + h / 2
    _box(ax, 0.15, top, 2.0, h, "Data", "6,500 training\nsystems\n900 test\nprefixes\n14 event types")
    _box(ax, 2.5, top, 2.45, h, "Validation", "5 folds by system\n5 test-like cutoffs\nper system\n(prefix 90–220)\ninner 10% split")
    models = [("LightGBM", "history features (E056)"), ("GRU", "learned summary (E082)"),
              ("Transformer", "32-event window (E146)")]
    for i, (name, body) in enumerate(models):
        y = top + h - 0.8 - i * 0.85
        ax.add_patch(FancyBboxPatch((5.35, y), 3.0, 0.75, boxstyle="round,pad=0,rounding_size=0.1", facecolor=NEUTRAL_BOX,
                                    edgecolor=NEUTRAL, linewidth=1.5))
        ax.add_patch(Rectangle((5.35, y), 0.09, 0.75, facecolor=MODEL[name], edgecolor="none"))
        ax.text(5.6, y + 0.5, name, va="center", fontsize=16, fontweight="bold", color=INK)
        ax.text(5.6, y + 0.2, body, va="center", fontsize=12.5, color=MUTED)
        _arrow(ax, 4.95, mid, 5.35, y + 0.375)
        _arrow(ax, 8.35, y + 0.375, 8.75, mid)
    _box(ax, 8.75, top, 2.4, h, "Ensemble", "temperature scaling\n3 seeds averaged\nweights fitted on\nthe inner split")
    _box(ax, 11.5, top, 1.7, h, "Test", "scored once\nensemble\n1.4414\n(CV 1.4290)")
    _arrow(ax, 2.15, mid, 2.5, mid)
    _arrow(ax, 11.15, mid, 11.5, mid)
    # generator branch
    gy, gh = 0.4, 2.5
    ax.text(0.15, gy + gh / 2, "Generative\nanalysis\n(fold 0)", fontsize=17, fontweight="bold", color=INK, va="center")
    _box(ax, 2.5, gy, 2.45, gh, "Generator", "GRU on events +\ngaps only (E120)\nevent softmax +\nlog-normal mixture")
    _box(ax, 5.35, gy, 3.0, gh, "Rollouts", "1,300 held-out prefixes\n10 × 30 events each\nsampled, not greedy")
    _box(ax, 8.75, gy, 4.45, gh, "Diagnostics", "frequencies · ordering (trigrams)\ndiversity · memorisation · timing\nagainst real vs real (the floor)\nand a transition sampler")
    _arrow(ax, 3.725, top, 3.725, gy + gh)
    _arrow(ax, 4.95, gy + gh / 2, 5.35, gy + gh / 2)
    _arrow(ax, 8.35, gy + gh / 2, 8.75, gy + gh / 2)
    save(fig, "pipeline.png")


# 2. Model comparison ---------------------------------------------------------------------------------

def model_comparison():
    test = table("test_scores.csv").set_index("prediction")
    base = table("baselines.csv").set_index("exp_id")
    rows = [  # name, CV run, test log loss, test SE, colour
        ("Uniform", "E004", base.loc["E002", "test_logloss"], np.nan, NEUTRAL),
        ("Transition table", "E005", base.loc["E003", "test_logloss"], np.nan, NEUTRAL),
        ("Logistic regression", "E006", base.loc["E001", "test_logloss"], np.nan, NEUTRAL),
        ("LightGBM", "E056", *test.loc["LightGBM", ["test log loss", "standard error"]], AQUA),
        ("Transformer", "E171", *test.loc["Transformer", ["test log loss", "standard error"]], ORANGE),
        ("GRU", "E148", *test.loc["GRU", ["test log loss", "standard error"]], BLUE),
        ("Ensemble", "E169", *test.loc["ensemble", ["test log loss", "standard error"]], INK),
    ]
    df = pd.DataFrame(rows, columns=["model", "run", "test", "se", "colour"])
    df["cv"] = [load_run(r)["val_logloss_testlike"] for r in df["run"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=SIZE, gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.42})
    for ax, part, zoom in ((ax1, df, False), (ax2, df.iloc[3:].reset_index(drop=True), True)):
        y = np.arange(len(part))
        if zoom:
            ax.errorbar(part["test"], y - 0.12, xerr=part["se"], fmt="none", ecolor=GRID, elinewidth=6, capsize=0, zorder=1)
        ax.scatter(part["cv"], y + 0.12, s=150, facecolors=SURFACE, edgecolors=part["colour"], linewidths=2.5, zorder=3)
        ax.scatter(part["test"], y - 0.12, s=150, color=part["colour"], edgecolors=SURFACE, linewidths=2, zorder=3)
        ax.set_yticks(y, part["model"])
        ax.set_ylim(-0.6, len(part) - 0.4)
        _axes(ax)
        if zoom:
            for i, r in part.iterrows():
                ax.annotate(f"{r['test']:.4f}", (r["test"], i - 0.12), xytext=(0, -24), textcoords="offset points",
                            ha="center", fontsize=14, color=MUTED)
            ax.set_xlim(1.38, 1.54)
            ax.set_title("The four final models (zoom)\n", loc="left", color=INK)
            ax.text(0, 1.03, "grey: ±1 standard error of the test score", transform=ax.transAxes,
                    fontsize=13, color=MUTED)
        else:
            ax.set_xlim(1.3, 2.75)
            ax.set_title("All models\n", loc="left", color=INK)
    ax1.scatter([], [], s=150, facecolors=SURFACE, edgecolors=MUTED, linewidths=2.5, label="CV (5 folds)")
    ax1.scatter([], [], s=150, color=MUTED, label="test (scored once)")
    ax1.legend(frameon=False, loc="upper right", fontsize=15, labelcolor=INK)
    fig.supxlabel("log loss (lower is better)", color=MUTED, fontsize=17)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.86, bottom=0.13)
    save(fig, "model_comparison.png")


# 3. Ablations -----------------------------------------------------------------------------------------

def ablations():
    t = table("report_4_seq_ablations.csv")
    t = t.iloc[::-1].reset_index(drop=True)  # first ablation at the top
    fig, axes = plt.subplots(1, 2, figsize=SIZE, sharey=True, sharex=True, gridspec_kw={"wspace": 0.06})
    label = {"GRU": "Δ vs E082, seed 0", "Transformer": "Δ vs E113, seed 0"}
    notable = {("GRU", "window 32"), ("Transformer", "window 32"), ("Transformer", "− position embeddings"),
               ("Transformer", "window 128")}
    for ax, fam in zip(axes, ("GRU", "Transformer")):
        ax.axvline(0, color=MUTED, linewidth=1.5)
        for i, r in t.iterrows():
            d = r[f"{fam} Δ"]
            if pd.isna(d):
                ax.text(0.003, i, "not run", va="center", fontsize=14, color=MUTED)
                continue
            ax.errorbar(d, i, xerr=r[f"{fam} Δ std"], fmt="o", ms=11, color=MODEL[fam], ecolor=MODEL[fam], elinewidth=2.5,
                        capsize=0, mec=SURFACE, mew=2)
            if (fam, r["ablation"]) in notable:
                ax.annotate(f"{d:+.3f}".replace("-", "−"), (d, i), xytext=(0, 13), textcoords="offset points", ha="center",
                            fontsize=14, color=INK)
        ax.set_title(f"{fam}: {label[fam]}", loc="left", color=INK, fontsize=18)
        _axes(ax)
    axes[0].set_yticks(range(len(t)), t["ablation"])
    fig.supxlabel("Δ log loss, fold-paired, ± std over folds   (< 0: the change helps;  > 0: it hurts)",
                  color=MUTED, fontsize=16)
    fig.subplots_adjust(left=0.3, right=0.98, top=0.9, bottom=0.14)
    save(fig, "ablations.png")


# 4. Rollouts as event strips --------------------------------------------------------------------------

CODES = {"RECOVERY": "RE", "TEMP_WARNING": "TW", "VIBRATION_WARNING": "VW", "PRESSURE_WARNING": "PW",
         "CONTROL_ALERT": "CT", "COOLING_FAULT": "CF", "EMERGENCY_STOP": "ES", "MAINTENANCE_CHECK": "MC",
         "ROUTINE_CHECK": "RC", "SENSOR_RESET": "SR", "COMPONENT_REPLACED": "CR", "LOAD_INCREASE": "L+",
         "LOAD_DECREASE": "L−", "COOLING_ACTIVATED": "CA"}
FAMILIES = [  # name, colour, events
    ("warnings, faults, stops", ORANGE, ["TEMP_WARNING", "VIBRATION_WARNING", "PRESSURE_WARNING", "CONTROL_ALERT",
                                         "COOLING_FAULT", "EMERGENCY_STOP"]),
    ("checks and repairs", BLUE, ["MAINTENANCE_CHECK", "ROUTINE_CHECK", "SENSOR_RESET", "COMPONENT_REPLACED"]),
    ("operations", AQUA, ["LOAD_INCREASE", "LOAD_DECREASE", "COOLING_ACTIVATED"]),
    ("recovery", NEUTRAL, ["RECOVERY"]),
]
COLOUR = {e: c for _, c, evs in FAMILIES for e in evs}
ABBREV = {"_".join(w[:4] for w in e.split("_")): e for e in EVENTS}  # as written in the examples file


def read_examples() -> dict:
    """{system: (prefix length, {row name: [events]})} from generation_examples_fold0.md."""
    for root in (OUTPUT_ROOT, REPO_ROOT):
        path = root / "results" / "tables" / "generation_examples_fold0.md"
        if path.exists():
            break
    out, system = {}, None
    for line in path.read_text().splitlines():
        m = re.match(r"## System (\S+), prefix (\d+)", line)
        if m:
            system = m.group(1)
            out[system] = (int(m.group(2)), {})
            continue
        m = re.match(r"(last 10 prefix events|real|generated \d+):\s+(.*)", line)
        if m and system:
            out[system][1][m.group(1)] = [ABBREV[t.split("(")[0]] for t in m.group(2).split()]
    return out


def _strip(ax, events, x0, y, alpha=1.0):
    for k, e in enumerate(events):
        ax.add_patch(Rectangle((x0 + k, y), 1, 0.8, facecolor=COLOUR[e], edgecolor=SURFACE, linewidth=2, alpha=alpha))
        ax.text(x0 + k + 0.5, y + 0.4, CODES[e], ha="center", va="center", fontsize=10.5, color=INK, alpha=alpha)


def rollout(system, prefix_len, rows):
    names = ["real", "generated 1", "generated 2", "generated 3"]
    fig, ax = plt.subplots(figsize=SIZE)
    n_prefix = len(rows["last 10 prefix events"])
    ys = {name: 4.6 - 1.15 * i for i, name in enumerate(names)}
    for name in names:
        _strip(ax, rows["last 10 prefix events"], -n_prefix, ys[name], alpha=0.35)
        _strip(ax, rows[name], 0, ys[name])
        ax.text(-n_prefix - 0.4, ys[name] + 0.4, name, ha="right", va="center", fontsize=17,
                color=INK, fontweight="bold" if name == "real" else "normal")
    ax.plot([0, 0], [ys[names[-1]] - 0.1, ys[names[0]] + 0.9], color=INK, linewidth=2.5)
    ax.text(-n_prefix / 2, 5.65, f"last {n_prefix} prefix events (faded)", ha="center", fontsize=15, color=MUTED)
    ax.text(15, 5.65, "next 30 events: real, then 3 sampled continuations", ha="center", fontsize=15, color=MUTED)
    ax.set_title(f"System {system}, cut after event {prefix_len}  (generator E120, temperature 1, not selected)",
                 loc="left", color=INK, fontsize=18)
    # legend: families and codes
    x = -n_prefix - 7
    for i, (fam, colour, evs) in enumerate(FAMILIES):
        y = 0.55 - 0.42 * i
        ax.add_patch(Rectangle((x, y - 0.15), 0.7, 0.3, facecolor=colour, edgecolor="none"))
        codes = ", ".join(f"{CODES[e]} {e.lower().replace('_', ' ')}" for e in evs)
        ax.text(x + 1.0, y, f"{fam}: {codes}", va="center", fontsize=12.5, color=INK)
    ax.set_xlim(-n_prefix - 7.2, 30.3)
    ax.set_ylim(-1.2, 6.1)
    ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.02)
    save(fig, f"rollout_{system}.png")


# 5. Generator diagnostics -----------------------------------------------------------------------------

GEN_METRICS = [  # metric, title, what the floor means
    ("js_trigram", "Trigram JS (ordering)", "lower is better"),
    ("transition_l1", "Transition L1 (ordering)", "lower is better"),
    ("distinct_4", "Distinct 4-grams (diversity)", "target: real value"),
    ("verbatim_10gram", "10-grams seen in training", "target: real value"),
    ("w1_burst_length", "Burst-length W1 (timing)", "lower is better"),
    ("w1_log_gap", "Log-gap W1 (timing)", "lower is better"),
]


def generator_diagnostics():
    d = table("generation_diagnostics_fold0.csv", index_col=[0, 1]).xs("1-30", level=1)
    fig, axes = plt.subplots(2, 3, figsize=SIZE)
    rows = [("transition sampler", "transition\nsampler", MUTED), ("E120 T=1", "generator\n(E120)", BLUE)]
    for ax, (metric, title, note) in zip(axes.ravel(), GEN_METRICS):
        r = d.loc[metric]
        ax.axvline(r["real B vs A"], color=INK, linestyle="--", linewidth=2)
        for i, (col, _, colour) in enumerate(rows):
            ax.errorbar(r[col], i, xerr=r[f"{col} std"], fmt="o", ms=12, color=colour, ecolor=colour, elinewidth=2.5,
                        capsize=0, mec=SURFACE, mew=2)
        ax.set_yticks(range(len(rows)), [lbl for _, lbl, _ in rows] if ax in axes[:, 0] else [""] * len(rows),
                      fontsize=15)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        lo = min(r["real B vs A"], *(r[c] - r[f"{c} std"] for c, _, _ in rows))
        hi = max(r["real B vs A"], *(r[c] + r[f"{c} std"] for c, _, _ in rows))
        pad = (hi - lo) * 0.12 or 0.01
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_title(f"{title}\n", color=INK, fontsize=16, loc="left")
        ax.text(0, 1.04, note, transform=ax.transAxes, fontsize=13, color=MUTED)
        _axes(ax)
        ax.tick_params(axis="x", labelsize=13)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    fig.suptitle("Generated vs real continuations: fold 0, 1,300 prefixes × 10 rollouts × 30 events\n"
                 "dashed line: real vs real, the floor a perfect generator would reach", color=INK, fontsize=17,
                 x=0.01, ha="left")
    fig.subplots_adjust(left=0.12, right=0.98, top=0.78, bottom=0.07, hspace=0.75, wspace=0.12)
    save(fig, "generator_diagnostics.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline()
    model_comparison()
    ablations()
    examples = read_examples()
    for system in list(examples)[:3]:
        rollout(system, *examples[system])
    generator_diagnostics()
    print(f"figures written to {OUT}")


if __name__ == "__main__":
    main()
