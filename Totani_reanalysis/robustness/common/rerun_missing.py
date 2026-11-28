#!/usr/bin/env python3
"""List the tasks of a run_r2 manifest whose result file is missing and that are not queued or running, and
print the qsub lines that rerun only those (contiguous ranges, 36 h, 8 GB). Run on the cluster from the mini repo
root. Safe: run_r2.qsub skips any task whose result already exists.

    python3 jobs/rerun_missing.py jobs/r2_manifest_ENV_item3.tsv --job 8231
    python3 jobs/rerun_missing.py jobs/r2_manifest_SIDE_7806.tsv --job 7806

--job: the job ID the manifest was submitted under (several allowed). Tasks of those jobs that qstat still shows
(running or waiting) are left out. Without --job nothing is excluded, so only use it once qstat is empty for them.
"""
import argparse
import subprocess
from pathlib import Path


def live_tasks(jobs):
    out = subprocess.run(["qstat", "-g", "d"], capture_output=True, text=True).stdout.splitlines()
    live = set()
    for line in out:
        f = line.split()
        if len(f) < 5 or f[0] not in jobs:
            continue
        t = f[-1]
        for part in t.split(","):
            if "-" in part:
                rng, _, step = part.partition(":")
                a, b = map(int, rng.split("-"))
                live.update(range(a, b + 1, int(step or 1)))
            elif part.isdigit():
                live.add(int(part))
    return live


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("--job", action="append", default=[])
    ap.add_argument("--name", default="r2_rerun")
    a = ap.parse_args()
    rows = [l.rstrip("\n").split("\t") for l in open(a.manifest) if l.strip() and not l.startswith("#")]
    live = live_tasks(set(a.job)) if a.job else set()
    missing, running = [], []
    for i, (cfg, k, run) in enumerate(rows, 1):
        out = Path("Totani_reanalysis/mcmc/pixelwise_r2") / run.strip() / f"mcmc_results_k{int(k):02d}.npz"
        if out.exists():
            continue
        (running if i in live else missing).append(i)
        print(f"task {i:3d}  {run.strip()} k{int(k):02d}  {'queued or running' if i in live else 'MISSING'}")
    print(f"\n{len(rows)} tasks, {len(missing)} to rerun, {len(running)} still queued or running")
    ranges, s = [], None
    for i in missing:
        if s is None:
            s = p = i
        elif i == p + 1:
            p = i
        else:
            ranges.append((s, p)); s = p = i
    if s is not None:
        ranges.append((s, p))
    for s, p in ranges:
        print(f"qsub -N {a.name} -v MANIFEST={a.manifest} -t {s}-{p} -l h_rt=36:0:0 -l mem=8G jobs/run_r2.qsub")


if __name__ == "__main__":
    main()
