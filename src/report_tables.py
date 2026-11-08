"""Collect the reported results into one table (and figure) per report section, from the run records.

    python -m src.report_tables      # -> results/tables/report_*.csv, results/figures/report_*.png

Reads experiments/runs/*.json and tables written by other stages; trains nothing. Every number is a
cutoff log loss on the frozen folds (5 folds unless the table says otherwise); Δ are fold-paired
(src.evaluation.paired_delta), negative = better. Sections without results yet are skipped.
"""
import shutil

import numpy as np
import pandas as pd
import yaml

from src.data import OUTPUT_ROOT, REPO_ROOT
from src.evaluation import paired_delta
from src.experiment_log import load_run, run_json_path

TABLES = OUTPUT_ROOT / "results" / "tables"
FIGURES = OUTPUT_ROOT / "results" / "figures"

BASELINES = {"uniform": "E004", "transition table": "E005", "template logistic regression": "E006"}
# The final model of each family and whether it is reported temperature-scaled: those of configs/final.yaml,
# the same models as the test predictions (the Transformer is E146 under rule #49).
FINALS = {name: (f["exp"], f["temperature"]) for name, f in
          yaml.safe_load((REPO_ROOT / "configs" / "final.yaml").read_text())["families"].items()}
# shared ablations: (GRU run, Transformer run); seed-matched against each final's seed-0 run. The
# Transformer ablations were run against round 1's E113 (DECISIONS #39), so they stay compared with E113.
ABLATIONS = {"− sensors": ("E084", "E114"), "− time gaps": ("E085", "E115"), "window 32": ("E086", "E116"),
             "window 128": ("E087", "E117"), "events + gaps only": ("E088", "E118"),
             "+ LightGBM features (3 seeds)": ("E083", None),
             "− position embeddings": (None, "E119")}
LGBM_ADD = {"current row only (reference)": "E015", "+ position": "E016", "+ lags": "E017", "+ counts": "E018",
            "+ recency": "E019", "+ time": "E020", "+ sensors": "E021", "+ missing flags": "E022"}
LGBM_REMOVE = {"all features (reference)": "E013", "− current": "E023", "− position": "E024", "− lags": "E025",
               "− counts": "E026", "− recency": "E027", "− time": "E028", "− sensors": "E029", "− missing flags": "E030"}


def exists(exp_id) -> bool:
    return exp_id is not None and run_json_path(exp_id).exists()


def folds(exp_id, key="cutoff_per_fold", seed=None) -> dict:
    d = load_run(exp_id)["details"]
    if seed is not None:
        d = d["per_seed"][str(seed)]
    return {int(k): float(v) for k, v in d[key].items()}


def uses_temperature(exp_id) -> bool:
    """The pre-registered rule (DECISIONS #32): temperature scaling only if it lowers the cutoff loss in
    at least 4 of the 5 folds."""
    raw, cal = folds(exp_id), folds(exp_id, "calibrated_per_fold")
    return sum(cal[k] < raw[k] for k in raw) >= 4


def reported(exp_id, scaled) -> dict:
    if scaled is None:
        scaled = uses_temperature(exp_id)
    return folds(exp_id, "calibrated_per_fold" if scaled else "cutoff_per_fold")


def seed_std(exp_id) -> float:
    """Mean over folds of the std over seeds of the per-fold score: the seed noise of one fold's score."""
    per_seed = pd.DataFrame({s: folds(exp_id, seed=s) for s in load_run(exp_id)["details"]["seeds"]})
    return float(per_seed.std(axis=1, ddof=1).mean())


def delta_cols(ref: dict, new: dict, label: str) -> dict:
    if ref == new:  # the reference itself
        return {f"Δ vs {label}": 0.0, f"Δ std ({label})": np.nan, f"folds agreeing ({label})": ""}
    d = paired_delta(ref, new)
    return {f"Δ vs {label}": d["delta"], f"Δ std ({label})": d["delta_std"],
            f"folds agreeing ({label})": f"{d['same_sign_folds']}/{d['n_folds']}"}


def summary(per_fold: dict) -> dict:
    v = list(per_fold.values())
    return {"CV log loss": float(np.mean(v)), "std over folds": float(np.std(v, ddof=1))}


def model_comparison() -> pd.DataFrame:
    rows = []
    finals = {n: (e, s) for n, (e, s) in FINALS.items() if exists(e)}
    lgbm = reported(*finals["LightGBM"])
    best = min(finals, key=lambda n: np.mean(list(reported(*finals[n]).values())))
    for name, exp_id in BASELINES.items():
        rows.append({"model": name, "run": exp_id, **summary(folds(exp_id)), **delta_cols(lgbm, folds(exp_id), "LightGBM")})
    for name, (exp_id, scaled) in finals.items():
        pf, rec = reported(exp_id, scaled), load_run(exp_id)
        seeds = rec["details"].get("seeds", [0])
        rows.append({"model": name, "run": exp_id, **summary(pf), **delta_cols(lgbm, pf, "LightGBM"),
                     **delta_cols(reported(*finals[best]), pf, f"best ({best})"),
                     "temperature scaling": "yes" if (scaled or (scaled is None and uses_temperature(exp_id))) else "no",
                     "seeds": len(seeds), "seed std per fold": seed_std(exp_id) if len(seeds) > 1 else np.nan})
    return pd.DataFrame(rows)


def seq_ablations() -> pd.DataFrame:
    rows = []
    for what, runs in ABLATIONS.items():
        row = {"ablation": what}
        for family, final, exp_id in (("GRU", "E082", runs[0]), ("Transformer", "E113", runs[1])):
            if not (exists(exp_id) and exists(final)):
                continue
            three_seeds = len(load_run(exp_id)["details"]["seeds"]) > 1
            ref = folds(final) if three_seeds else folds(final, seed=0)
            new = folds(exp_id)
            d = paired_delta(ref, new)
            noise = pd.DataFrame({s: folds(final, seed=s) for s in load_run(final)["details"]["seeds"]}).std(axis=1, ddof=1)
            row |= {f"{family} run": exp_id, f"{family} CV": np.mean(list(new.values())), f"{family} Δ": d["delta"],
                    f"{family} Δ std": d["delta_std"], f"{family} folds agreeing": f"{d['same_sign_folds']}/5",
                    f"{family} folds with |Δ| > seed std": f"{sum(abs(d['per_fold'][k]) > noise[k] for k in new)}/5"}
        if len(row) > 1:
            rows.append(row)
    return pd.DataFrame(rows)


def lgbm_ablations() -> pd.DataFrame:
    rows = []
    for direction, runs in (("add to the current row", LGBM_ADD), ("remove from all features", LGBM_REMOVE)):
        ref_id = next(iter(runs.values()))
        for what, exp_id in runs.items():
            pf = folds(exp_id)
            rows.append({"direction": direction, "feature group": what, "run": exp_id, **summary(pf),
                         **delta_cols(folds(ref_id), pf, "reference")})
    out = pd.DataFrame(rows)
    out.attrs["note"] = "25% of the inner-train rows (DECISIONS #19)"
    return out


# Figure style: categorical slots in a fixed order (GRU blue, Transformer orange, LightGBM aqua), text
# in neutral ink, recessive grid; static PNGs for the report.
SERIES = {"GRU": "#2a78d6", "Transformer": "#eb6834", "LightGBM": "#1baf7a"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _axes(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def model_figure(table: pd.DataFrame):
    """CV log loss of each model, best at the top (the fold spread, ≤ 0.007, is in the table)."""
    import matplotlib.pyplot as plt
    t = table.sort_values("CV log loss", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(t) + 1.2))
    for i, r in t.iterrows():
        color = SERIES.get(r["model"], MUTED)
        ax.scatter([r["CV log loss"]], [i], s=60, color=color, edgecolors="white", linewidths=2, zorder=3)
        ax.annotate(f"{r['CV log loss']:.4f}", (r["CV log loss"], i), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=8, color=MUTED)
    ax.set_yticks(range(len(t)), [f"{m} ({e})" for m, e in zip(t["model"], t["run"])])
    ax.set_xlabel("cutoff log loss, mean over the 5 folds (lower is better)", color=MUTED)
    _axes(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "report_3_model_comparison.png", dpi=200)
    plt.close(fig)


def ablation_figure(table: pd.DataFrame):
    """Fold-paired Δ of each shared ablation vs its family's final (± std over folds), GRU and Transformer."""
    import matplotlib.pyplot as plt
    fams = [f for f in ("GRU", "Transformer") if f"{f} Δ" in table]
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(table) + 1.4))
    offset = {"GRU": -0.15, "Transformer": 0.15} if len(fams) == 2 else {fams[0]: 0.0}
    for f in fams:
        rows = table[table[f"{f} Δ"].notna()]
        y = rows.index.to_numpy() + offset[f]
        ax.errorbar(rows[f"{f} Δ"], y, xerr=rows[f"{f} Δ std"], fmt="o", ms=6, color=SERIES[f], ecolor=SERIES[f],
                    elinewidth=2, capsize=0, label=f, mec="white", mew=1.5)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(range(len(table)), table["ablation"])
    ax.invert_yaxis()
    ax.set_xlabel("Δ log loss vs the final model, fold-paired (± std over folds)\n> 0 = the ablation is worse", color=MUTED)
    _axes(ax)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(FIGURES / "report_4_seq_ablations.png", dpi=200)
    plt.close(fig)


GEN_METRICS = {"js_trigram": "JS trigram", "distinct_4": "distinct-4", "verbatim_10gram": "verbatim 10-gram share",
               "transition_l1": "transition L1", "w1_log_gap": "W1 log gap", "w1_burst_length": "W1 burst length"}


def generator_figure(table: pd.DataFrame):
    """Key diagnostics (steps 1-30) of each sampler at T = 1, ± std over rollouts; the dashed line is the
    real-vs-real level, the target."""
    import matplotlib.pyplot as plt
    samplers = [c for c in ("transition sampler", "E120 T=1", "E121 T=1") if c in table]
    names = {"transition sampler": "transition sampler", "E120 T=1": "B: 8 log-normals", "E121 T=1": "A: 1 log-normal"}
    fig, axes = plt.subplots(2, 3, figsize=(10, 4.6))
    for ax, (metric, label) in zip(axes.ravel(), GEN_METRICS.items()):
        row = table.loc[(metric, "1-30")]
        ax.axvline(row["real B vs A"], color=MUTED, linestyle="--", linewidth=1)
        for i, c in enumerate(samplers):
            ax.errorbar(row[c], i, xerr=row.get(c + " std", 0), fmt="o", ms=6, color=SERIES["GRU"], elinewidth=2,
                        capsize=0, mec="white", mew=1.5)
        ax.set_yticks(range(len(samplers)), [names[c] for c in samplers] if ax in axes[:, 0] else [""] * len(samplers))
        ax.set_ylim(len(samplers) - 0.5, -0.5)
        ax.set_title(label, color=INK, fontsize=10)
        _axes(ax)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Generated vs real continuations, fold 0 (dashed: real vs real)", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "report_6_generator_diagnostics.png", dpi=200)
    plt.close(fig)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    tables = {
        "report_1_baselines": pd.DataFrame([{"model": n, "run": e, **summary(folds(e))} for n, e in BASELINES.items()]),
        "report_2_lgbm_ablations": lgbm_ablations(),
        "report_3_model_comparison": model_comparison(),
        "report_4_seq_ablations": seq_ablations(),
    }
    for name, table in tables.items():
        table.to_csv(TABLES / f"{name}.csv", index=False)
    model_figure(tables["report_3_model_comparison"])
    if len(tables["report_4_seq_ablations"]):
        ablation_figure(tables["report_4_seq_ablations"])
    # tables written by other stages, copied under the report's names when they exist
    for src, dst in (("ensemble.csv", "report_5_ensemble.csv"), ("ensemble_weights.csv", "report_5_ensemble_weights.csv"),
                     ("ensemble_seedavg.csv", "report_5_ensemble_seedavg.csv"),
                     ("ensemble_weights_seedavg.csv", "report_5_ensemble_weights_seedavg.csv"),
                     ("seed_average.csv", "report_5_seed_average.csv"), ("ensemble_check.csv", "report_5_ensemble_check.csv"),
                     ("ensemble_inclusion.csv", "report_5_ensemble_inclusion.csv"),
                     ("transformer_choice.csv", "report_5_transformer_choice.csv"),
                     ("seed_average_round2.csv", "report_5_seed_average_round2.csv"), ("test_scores.csv", "report_7_test_scores.csv"),
                     ("generation_diagnostics_fold0.csv", "report_6_generator_diagnostics.csv"),
                     ("generator_event_head_fold0.csv", "report_6_generator_event_heads.csv"),
                     ("generation_examples_fold0.md", "report_6_generation_examples.md"),
                     ("generation_stress_fold0.csv", "report_6_generator_stress.csv"),
                     ("generation_stress_extras_fold0.csv", "report_6_generator_stress_extras.csv"),
                     ("generation_stress_events_fold0.csv", "report_6_generator_stress_events.csv")):
        for root in (OUTPUT_ROOT, REPO_ROOT):
            if (root / "results" / "tables" / src).exists():
                shutil.copyfile(root / "results" / "tables" / src, TABLES / dst)
                break
    for root in (OUTPUT_ROOT, REPO_ROOT):
        gen = root / "results" / "tables" / "generation_diagnostics_fold0.csv"
        if gen.exists():
            generator_figure(pd.read_csv(gen, index_col=[0, 1]))
            break
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        for name, table in tables.items():
            print(f"\n{name}\n{table}")


if __name__ == "__main__":
    main()
