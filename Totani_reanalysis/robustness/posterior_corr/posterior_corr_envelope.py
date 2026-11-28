#!/usr/bin/env python3
"""Posterior correlation of the halo with ICS, gas and every bubble structure, across the envelope (13 Nov 2026).

For every gated, admissible envelope member (envelope/DM_FITS.json, GIEM and the published-geometry Cholis rows out as in
the ranges) and every bin with a chain in r2cache: r(halo, X) for X in ICS, gas, isotropic, point sources, Loop I A and B, our positive and negative bubbles, the
Cholis Flat, Inner and Cocoons. The flat bubble-interior component is read from the interior fits (bubble_interior/,
our outline): the baseline (r2_bint_fbflat_halo) and the 11 members of BINTENV (r2_bintenv_<m>_halo). Burn-in and the
correlation are systematics/posterior_covariance.py's (detect_burnin, corr_from_chain), unchanged.
Output posterior_corr/CORR_ENV.json, cached per file in _cache.json so a cut-off run resumes.
Statistical only, template-level.
    python3 robustness/posterior_corr/posterior_corr_envelope.py
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROB = HERE.parent; TR = ROB.parent
sys.path.insert(0, str(TR / "systematics"))
from posterior_covariance import detect_burnin, corr_from_chain  # noqa: E402
CACHE_DIR = Path(os.environ.get("HALO_LOCAL_DATA") or TR.parents[1] / "local_data") / "r2cache"
BINT = {"fig6/ours": "r2_bint_fbflat_halo"}
for m in "so_z6 sa0 sa0_f98 sa0_r12 sa100 sa100_f98 sa100_r12 sa50 sa50_f98 sa50_r12 sa50std".split():
    BINT[f"{m}/ours"] = f"r2_bintenv_{m}_halo"


def role(label):
    l = label.lower()
    if l.startswith("nfw"): return "halo"
    if l.startswith("ics"): return "ICS"
    if l.startswith("gas"): return "gas"
    if l == "iso": return "iso"
    if l == "ps": return "ps"
    if l.startswith("loopa"): return "loopA"
    if l.startswith("loopb"): return "loopB"
    if l.startswith("fb_pos"): return "bubbles_pos"
    if l.startswith("fb_neg"): return "bubbles_neg"
    if l == "fb_flat": return "interior_flat"
    if "flat" in l and ("chz" in l or "cholis" in l): return "cholis_flat"
    if "inner" in l: return "cholis_inner"
    if "cocoon" in l: return "cholis_cocoons"
    return None


def corr_file(path):
    d = np.load(path, allow_pickle=True)
    ch, lp = np.asarray(d["chain"], float), np.asarray(d["logprob"], float)
    labs = [str(x) for x in d["labels"]]
    nd, _ = detect_burnin(lp)
    c = corr_from_chain(ch, nd)[0]
    h = [i for i, l in enumerate(labs) if role(l) == "halo"][0]
    out = {}
    for i, l in enumerate(labs):
        r = role(l)
        if r and r != "halo":
            out[r] = None if not np.isfinite(c[h, i]) else float(c[h, i])
    return {"r": out, "E_GeV": float(d["Ectr_mev"]) / 1e3, "n_discard": nd}


def main():
    dm = json.loads((ROB / "envelope" / "DM_FITS.json").read_text())
    mem = [(m["id"], m["halo_run"], m["family"]) for m in dm["members"] if not m["inadmissible"]]
    cp = HERE / "_cache.json"
    cache = json.loads(cp.read_text()) if cp.exists() else {}
    t0 = time.time()
    jobs = [(i, run, "halo_alone") for i, run, _ in mem] + [(i, run, "with_interior") for i, run in BINT.items()]
    for mid, run, kind in jobs:
        for k in range(13):
            key = f"{run}|{k}"
            if key in cache: continue
            p = CACHE_DIR / run / f"mcmc_results_k{k:02d}.npz"
            cache[key] = corr_file(p) if p.exists() else None
            cp.write_text(json.dumps(cache))
            if time.time() - t0 > 150:
                print("time budget: rerun to continue"); return 3
    fam = {i: f for i, _, f in mem}
    rows = []
    for mid, run, kind in jobs:
        rows.append({"member": mid, "fit": kind, "run": run, "is3d": str(fam.get(mid, "")).startswith("v57"),
                     "bins": {f"k{k:02d}": cache.get(f"{run}|{k}") for k in range(13)}})
    (HERE / "CORR_ENV.json").write_text(json.dumps({"caveat": "statistical only, template-level", "rows": rows}, indent=1) + "\n")
    print("rows", len(rows)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
