#!/usr/bin/env python3
"""The pipeline on the cluster as a chain of Slurm jobs (DECISIONS #48). Run on the login node, from the
repo root (standard library only):

    python3 jobs/run_all_chain.py --mode full                # every reported experiment, from an empty outputs/
    python3 jobs/run_all_chain.py --mode final               # only the final models, test predictions and test score
    python3 jobs/run_all_chain.py --mode full --from finish  # resume: that job and everything after it
    python3 jobs/run_all_chain.py --mode full --dry-run      # print the plan and the sbatch commands only
    options: --gpu-exclude gpu-04 (keep the GPU jobs off these nodes), --after 12345 (the first jobs also
    wait for these jobs to succeed, e.g. a test job)

Each job runs a group of run_all.sh stages (jobs/stage.sbatch) and starts only after the jobs it needs
have succeeded (--dependency=afterok). CPU stages run on ws-ia, GPU stages on gpu, one GPU job at a time,
and no job asks for more than 6 hours. Every stage reads only what earlier stages saved under outputs/
(or the tracked run records), so after a failure the chain resumes from the failed job with --from.
The plan (partition, resources, estimated hours and dependencies of every job, and the totals) is printed
before anything is submitted. Needs the owner's OK.
"""
import argparse
import subprocess
import sys
from pathlib import Path

CPU = ["--partition=ws-ia"]
GPU = ["--partition=gpu", "--gres=gpu:1", "--cpus-per-task=8", "--mem=48G"]
ARRAY_PARALLEL = 2  # the LightGBM search array runs 2 tasks at a time (ws-ia QOS)
# name: (stages, sbatch resources, jobs it needs, estimated hours). In dependency order; "array" = the
# LightGBM search array, whose estimate is summed over its tasks. Estimates: the recorded run times of
# the logged experiments plus about 10%, without queue waits.
FULL = {
    "prep": (["checksums", "tests", "eda", "validation"], CPU + ["--cpus-per-task=4", "--mem=32G", "--time=01:00:00"], [], 0.4),
    "lightgbm": (["lightgbm"], CPU + ["--cpus-per-task=12", "--mem=32G", "--time=04:00:00"], ["prep"], 1.6),
    "lgbm_search": ("array", [], ["lightgbm"], 5.0),  # jobs/03b_lgbm_search.sbatch: 24 tasks, 2 at a time, 12 CPUs, 3 h each
    "lgbm_final": (["lgbm_tuning", "lgbm_predictions"], CPU + ["--cpus-per-task=12", "--mem=48G", "--time=06:00:00"],
                   ["lgbm_search"], 2.8),
    "gru": (["gru_search", "gru_final", "gru_ablations", "generator"], GPU + ["--time=05:00:00"], ["prep"], 2.3),
    "transformer": (["transformer_search", "transformer_final"], GPU + ["--time=05:00:00"], ["gru"], 3.0),
    "transformer_ablations": (["transformer_ablations"], GPU + ["--time=04:00:00"], ["transformer"], 2.7),
    "transformer_search2": (["transformer_search2"], GPU + ["--time=05:00:00"], ["transformer_ablations"], 1.1),
    "transformer_final2": (["transformer_final2"], GPU + ["--time=05:00:00"], ["transformer_search2"], 0.9),
    "finish": (["generation_eval", "generation_stress", "seed_average", "ensemble", "ensemble_check", "ensemble_inclusion",
                "error_analysis", "test_predictions", "test_score", "baselines", "report_tables", "presentation_figures"],
               CPU + ["--cpus-per-task=4", "--mem=32G", "--time=04:00:00"], ["lgbm_final", "transformer_final2"], 1.0),
}
# The final models of configs/final.yaml from their tracked run records (E056's hyperparameters, the
# named E082 and E146 configs), then the test predictions and the test score.
FINAL = {
    "prep": (["checksums", "tests"], CPU + ["--cpus-per-task=4", "--mem=32G", "--time=01:00:00"], [], 0.2),
    "lgbm_final": (["lgbm_predictions"], CPU + ["--cpus-per-task=12", "--mem=48G", "--time=04:00:00"], ["prep"], 1.4),
    "sequence_finals": (["gru_final", "transformer_final2"], GPU + ["--time=04:00:00"], ["prep"], 1.4),
    "finish": (["test_predictions", "test_score", "baselines"], CPU + ["--cpus-per-task=4", "--mem=32G", "--time=02:00:00"],
               ["lgbm_final", "sequence_finals"], 0.4),
}
MODES = {"full": FULL, "final": FINAL}
ARRAY = {"partition": "ws-ia", "cpus": 12, "gpus": 0, "time": "03:00:00 per task"}


def resources(spec):
    if spec == []:
        return ARRAY
    opts = dict(o.lstrip("-").split("=", 1) for o in spec)
    return {"partition": opts["partition"], "cpus": int(opts["cpus-per-task"]), "gpus": int("gres" in opts), "time": opts["time"]}


def plan(jobs: dict, names: list) -> str:
    """The jobs to submit with their partition, resources, estimate and dependencies, and the totals."""
    lines, done, gpu_h, cpu_h = [], {}, 0.0, 0.0
    for name in names:
        stages, spec, needs, hours = jobs[name]
        r = resources(spec)
        wall = hours / ARRAY_PARALLEL if stages == "array" else hours
        done[name] = max([done.get(n, 0.0) for n in needs], default=0.0) + wall
        if r["gpus"]:
            gpu_h += hours
        else:
            cpu_h += hours * r["cpus"]
        what = "24 LightGBM search trials (E032-E055)" if stages == "array" else " ".join(stages)
        lines.append(f"{name:22s} {r['partition']:6s} {r['cpus']:2d} CPU {r['gpus']} GPU  limit {r['time']:17s} "
                     f"est {hours:4.1f} h  after {', '.join(n for n in needs if n in names) or '-':32s} {what}")
    lines.append(f"total: {gpu_h:.1f} GPU-hours, {cpu_h:.0f} CPU-hours (cores x hours), "
                 f"about {max(done.values()):.1f} h end to end without queue waits")
    return "\n".join(lines)


def downstream(jobs: dict, start: str) -> list:
    """`start` and every job that needs it, directly or not, in chain order."""
    keep = {start}
    for name, (_, _, needs, _) in jobs.items():
        if keep & set(needs):
            keep.add(name)
    return [n for n in jobs if n in keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=list(MODES), help="full: every reported experiment; final: the final models only")
    ap.add_argument("--from", dest="start", help="resume: submit this job and everything after it")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--gpu-exclude", help="nodes the GPU jobs must not run on, e.g. gpu-04 (sbatch --exclude)")
    ap.add_argument("--after", default="", help="job ids (colon-separated) the first jobs also wait for")
    args = ap.parse_args()
    jobs = MODES[args.mode]
    if args.start is not None and args.start not in jobs:
        sys.exit(f"--from: {args.start} is not a job of --mode {args.mode} ({', '.join(jobs)})")
    outputs = Path("outputs")
    if args.start is None and outputs.exists() and any(outputs.iterdir()):
        sys.exit("outputs/ is not empty: rsync and commit the previous results, empty outputs/ by hand, then rerun")
    names = downstream(jobs, args.start or next(iter(jobs)))
    print(plan(jobs, names), flush=True)
    ids = {}
    for name in names:
        stages, spec, needs, _ = jobs[name]
        deps = [ids[n] for n in needs if n in ids]  # jobs before --from already succeeded
        deps += [j for j in args.after.split(":") if j] if not any(n in ids for n in needs) else []
        cmd = ["sbatch", "--parsable", f"--job-name=ef-{name.replace('_', '-')}", "--output=logs/%x-%j.out"]
        cmd += [f"--dependency=afterok:{':'.join(deps)}"] if deps else []
        cmd += [f"--exclude={args.gpu_exclude}"] if args.gpu_exclude and resources(spec)["gpus"] else []
        cmd += ["jobs/03b_lgbm_search.sbatch"] if stages == "array" else spec + ["jobs/stage.sbatch", *stages]
        if args.dry_run:
            print(" ".join(cmd))
            ids[name] = f"<{name}>"
            continue
        ids[name] = subprocess.check_output(cmd, text=True).strip().split(";")[0]
        print(f"{name}: job {ids[name]}" + (f" after {', '.join(deps)}" if deps else ""), flush=True)


if __name__ == "__main__":
    main()
