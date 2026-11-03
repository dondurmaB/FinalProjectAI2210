#!/usr/bin/env python3
"""The full pipeline on the cluster as a chain of Slurm jobs (DECISIONS #48). Run on the login node,
from the repo root (standard library only):

    python3 jobs/run_all_chain.py                 # everything, from an empty outputs/
    python3 jobs/run_all_chain.py --from finish   # resume: that job and everything after it
    python3 jobs/run_all_chain.py --dry-run       # print the sbatch commands only

Each job runs a group of run_all.sh stages (jobs/stage.sbatch) and starts only after the jobs it needs
have succeeded (--dependency=afterok). CPU stages run on ws-ia, GPU stages on gpu, one GPU job at a time,
and no job asks for more than 6 hours. Every stage reads only what earlier stages saved under outputs/,
so after a failure the chain resumes from the failed job with --from. Needs the owner's OK.
"""
import argparse
import subprocess
import sys
from pathlib import Path

CPU = ["--partition=ws-ia"]
GPU = ["--partition=gpu", "--gres=gpu:1", "--cpus-per-task=8", "--mem=48G"]
# name: (stages, sbatch resources, jobs it needs). In dependency order; "array" = the LightGBM search array.
JOBS = {
    "prep": (["checksums", "tests", "eda", "validation"], CPU + ["--cpus-per-task=4", "--mem=32G", "--time=01:00:00"], []),
    "lightgbm": (["lightgbm"], CPU + ["--cpus-per-task=12", "--mem=32G", "--time=04:00:00"], ["prep"]),
    "lgbm_search": ("array", [], ["lightgbm"]),  # jobs/03b_lgbm_search.sbatch: 24 tasks, 2 at a time, 12 CPUs, 3 h each
    "lgbm_final": (["lgbm_tuning", "lgbm_predictions"], CPU + ["--cpus-per-task=12", "--mem=48G", "--time=06:00:00"], ["lgbm_search"]),
    "gru": (["gru_search", "gru_final", "gru_ablations", "generator"], GPU + ["--time=05:00:00"], ["prep"]),
    "transformer": (["transformer_search", "transformer_final"], GPU + ["--time=05:00:00"], ["gru"]),
    "transformer_ablations": (["transformer_ablations"], GPU + ["--time=04:00:00"], ["transformer"]),
    "transformer_search2": (["transformer_search2"], GPU + ["--time=05:00:00"], ["transformer_ablations"]),
    "transformer_final2": (["transformer_final2"], GPU + ["--time=05:00:00"], ["transformer_search2"]),
    "finish": (["generation_eval", "generation_stress", "error_analysis", "seed_average", "ensemble", "ensemble_check", "ensemble_inclusion",
                "test_predictions", "test_score", "report_tables"],
               CPU + ["--cpus-per-task=4", "--mem=32G", "--time=04:00:00"], ["lgbm_final", "transformer_final2"]),
}


def downstream(start: str) -> list:
    """`start` and every job that needs it, directly or not, in chain order."""
    keep = {start}
    for name, (_, _, needs) in JOBS.items():
        if keep & set(needs):
            keep.add(name)
    return [n for n in JOBS if n in keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", choices=list(JOBS), help="resume: submit this job and everything after it")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    outputs = Path("outputs")
    if args.start is None and outputs.exists() and any(outputs.iterdir()):
        sys.exit("outputs/ is not empty: rsync and commit the previous results, empty outputs/ by hand, then rerun")
    ids = {}
    for name in downstream(args.start or "prep"):
        stages, resources, needs = JOBS[name]
        deps = [ids[n] for n in needs if n in ids]  # jobs before --from already succeeded
        cmd = ["sbatch", "--parsable", f"--job-name=ef-{name.replace('_', '-')}", "--output=logs/%x-%j.out"]
        cmd += [f"--dependency=afterok:{':'.join(deps)}"] if deps else []
        cmd += ["jobs/03b_lgbm_search.sbatch"] if stages == "array" else resources + ["jobs/stage.sbatch", *stages]
        if args.dry_run:
            print(" ".join(cmd))
            ids[name] = f"<{name}>"
            continue
        ids[name] = subprocess.check_output(cmd, text=True).strip().split(";")[0]
        print(f"{name}: job {ids[name]}" + (f" after {', '.join(deps)}" if deps else ""), flush=True)


if __name__ == "__main__":
    main()
