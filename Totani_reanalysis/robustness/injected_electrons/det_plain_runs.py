#!/usr/bin/env python3
"""Plain (no electron template) 13-bin fit for any envelope member, 24 Nov 2026.

Generalises ie_report.run_plain (which is fig6 only). Same recipe: take the member's coherent config, drop the hardic_*
label, drop init_values and fix_labels, write to hardic_coherent/<member>/<tag>/plain. Skips if all 13 bins exist.
Usage: det_plain_runs.py MEMBER TAG
"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "systematics"))
import hardic_coherent_fit as hc  # noqa: E402


def main(member: str, tag: str) -> None:
    out = hc.run_dir(tag, 0.0, member).parent / "plain"
    if all((out / f"global_fit_k{k:02d}.npz").exists() for k in range(13)):
        print("exists, skipping", out)
        return
    p = hc.write_config(tag, 0.0, member)
    c = json.load(open(p))
    c["labels"] = [l for l in c["labels"] if not l.startswith("hardic_")]
    c.pop("init_values", None)
    c.pop("fix_labels", None)
    c["global_dir"] = c["mcmc_dir"] = f"../../hardic_coherent/{member}/{tag}/plain"
    c["name"] += "_plain"
    p2 = p.with_name(p.stem + "_plain.json")
    json.dump(c, open(p2, "w"), indent=2)
    env = dict(os.environ, PYTHONPATH=f"{hc.REPO}/shared:{hc.REPO}:" + os.environ.get("PYTHONPATH", ""))
    subprocess.run([sys.executable, str(hc.RUN), "--config", str(p2.relative_to(hc.MCMC))], check=True, cwd=hc.MCMC, env=env)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
