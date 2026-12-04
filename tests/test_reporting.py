"""Smoke test of the reporting code: src.report_tables and src.presentation_figures run from start to end
and write every table and figure of the report and the slides.

A smoke test only asks "does it run, and do the files appear?"; it does not check the numbers in them. Both
scripts read the tracked results and train nothing, so this takes seconds. The outputs go to a temporary
folder, so the files in results/ are never touched."""
import os
import subprocess
import sys

from src.data import REPO_ROOT

TABLES = [
    "report_1_baselines.csv", "report_2_lgbm_ablations.csv", "report_3_model_comparison.csv", "report_4_seq_ablations.csv",
    "report_5_ensemble.csv", "report_5_ensemble_check.csv", "report_5_ensemble_inclusion.csv",
    "report_5_ensemble_seedavg.csv", "report_5_ensemble_weights.csv", "report_5_ensemble_weights_seedavg.csv",
    "report_5_seed_average.csv", "report_5_seed_average_round2.csv", "report_5_transformer_choice.csv",
    "report_6_generation_examples.md", "report_6_generator_diagnostics.csv", "report_6_generator_event_heads.csv",
    "report_6_generator_stress.csv", "report_6_generator_stress_events.csv", "report_6_generator_stress_extras.csv",
    "report_7_test_scores.csv",
]
REPORT_FIGURES = ["report_3_model_comparison.png", "report_4_seq_ablations.png", "report_6_generator_diagnostics.png"]
SLIDE_FIGURES = ["pipeline.png", "model_comparison.png", "ablations.png", "rollout_TR01084.png", "rollout_TR01401.png",
                 "rollout_TR04730.png", "generator_diagnostics.png"]


def run_module(module: str, output_dir) -> None:
    """Run `python -m module` with its outputs in output_dir, and fail with its error text if it crashes.

    A separate process, because src.data reads EVENTFLOW_OUTPUT_DIR only once, when it is first imported.
    MPLBACKEND=Agg lets matplotlib draw into files without a screen.
    """
    env = dict(os.environ, EVENTFLOW_OUTPUT_DIR=str(output_dir), MPLBACKEND="Agg")
    result = subprocess.run([sys.executable, "-m", module], cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, f"{module} failed:\n{result.stderr}"


def assert_written(folder, names) -> None:
    """Every named file exists in the folder and is not empty."""
    missing = [name for name in names if not (folder / name).exists() or (folder / name).stat().st_size == 0]
    assert not missing, f"missing or empty in {folder}: {missing}"


def test_all_tables_and_figures_are_written(tmp_path):
    # The same order as in run_all.sh: the slides read one of the tables that report_tables writes.
    run_module("src.report_tables", tmp_path)
    assert_written(tmp_path / "results" / "tables", TABLES)
    assert_written(tmp_path / "results" / "figures", REPORT_FIGURES)
    run_module("src.presentation_figures", tmp_path)
    assert_written(tmp_path / "results" / "figures" / "presentation", SLIDE_FIGURES)
