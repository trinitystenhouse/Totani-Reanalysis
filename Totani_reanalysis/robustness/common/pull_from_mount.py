"""Copy new or changed r2 results and logs from the sshfs mount into $R2_CACHE, probing files by name
(directory listings over the mount can be stale). Re-runnable; stops cleanly after --budget seconds."""
import argparse, os, shutil, sys, time
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--mount", required=True); ap.add_argument("--cache", required=True)
ap.add_argument("--runs", default="r2_"); ap.add_argument("--jobs", default="")
ap.add_argument("--max-task", type=int, default=120); ap.add_argument("--budget", type=float, default=160)
a = ap.parse_args()
t0 = time.time(); M = Path(a.mount); C = Path(a.cache)
src = M / "Totani_reanalysis/mcmc/pixelwise_r2"
copied = skipped = 0
def newer(s, d):
    try:
        ss = s.stat()
    except FileNotFoundError:
        return None
    try:
        ds = d.stat()
        return ss.st_size != ds.st_size or ss.st_mtime > ds.st_mtime + 1
    except FileNotFoundError:
        return True
done = True
for run in sorted(os.listdir(src)):
    if not any(run.startswith(p) for p in a.runs.split(",")):
        continue
    for k in range(13):
        if time.time() - t0 > a.budget:
            done = False; break
        s = src / run / f"mcmc_results_k{k:02d}.npz"; d = C / run / s.name
        n = newer(s, d)
        if n:
            d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(s, d); copied += 1
        elif n is False:
            skipped += 1
    if not done:
        break
logs = 0
if done and a.jobs:
    L = M / "logs"; CL = C / "logs"; CL.mkdir(exist_ok=True)
    for spec in a.jobs.split(","):
        prefix, jid = spec.split(":")
        for t in range(1, a.max_task + 1):
            if time.time() - t0 > a.budget:
                done = False; break
            s = L / f"{prefix}.o{jid}.{t}"
            n = newer(s, CL / s.name)
            if n:
                shutil.copy2(s, CL / s.name); logs += 1
        if not done:
            break
print(f"copied {copied} result files, {skipped} unchanged, {logs} logs, {'complete' if done else 'BUDGET HIT, run again'} ({time.time()-t0:.0f} s)")
