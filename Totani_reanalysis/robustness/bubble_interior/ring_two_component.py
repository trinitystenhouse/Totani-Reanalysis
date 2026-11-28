#!/usr/bin/env python3
"""Ring profile of the 10-40 GeV excess for the rho^2 halo alone and for the rho^2 halo plus the uniform bubble interior
(BINT_ring_profile.json). Written 17 Nov 2026 for the two-component panel of paper Fig. 3. Stored chains only (r2cache),
no cluster, no new fit.

For each run, per bin k04-k06 (10-40 GeV): excess = counts minus every fitted component except the halo (and the
interior, when it is in the fit), at the posterior-median coefficients. Rings of 5 deg in the angle psi from the Galactic
centre, cos(b)-weighted mean, ring error = ring scatter / sqrt(N): the method of morphology/plot_angular_profile_vs_models.py
and ring_profile/a6_ring_profile.py (same `ring_profile` function, same edges, same ROI). The model rings are the ring means
of the fitted halo component, of the fitted interior component and of their sum, summed over the three bins in the same way.

Check: the halo-alone run r2_mask_default has the fig6 template set, so its excess ring profile should reproduce
ring_profile/A6_ring_profile.json results.band.profiles.c. The comparison is stored under `check_vs_A6_c`.

    python3 robustness/bubble_interior/ring_two_component.py [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROB = HERE.parent
sys.path.insert(0, str(ROB / "residuals"))
sys.path.insert(0, str(ROB.parent / "morphology"))
sys.path.insert(0, str(ROB.parents[1]))
import residuals as rs  # noqa: E402
from plot_angular_profile_vs_models import ring_profile  # noqa: E402

HALO = "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf"
BAND = (4, 5, 6)
EDGES = np.linspace(10.0, 70.0, 13)
RUNS = {"halo_alone": ("r2_mask_default", (HALO,)), "halo_plus_interior": ("r2_bint_fbflat_halo", (HALO, "fb_flat"))}


def one(run: str, signal: tuple[str, ...]) -> dict:
    cfg = rs.load_config(rs.rpaths.YEAR2 / "cluster_run_tree", run)
    sky = rs.Sky(cfg)
    bms = {k: rs.bin_model(sky, cfg, rs.rpaths.CACHE / run, k, "median", keep_components=True) for k in BAND}
    mask = np.logical_and.reduce([bms[k].mask for k in BAND])
    tot = {}
    for name, labs in (("excess", None), ("halo", (HALO,)), ("interior", ("fb_flat",)), ("signal", signal)):
        s = np.zeros_like(sky.lon)
        for k in BAND:
            b = bms[k]
            if name == "excess":
                part = b.data - sum(v for lab, v in b.components.items() if lab not in signal)
            else:
                part = sum(b.components[lab] for lab in labs if lab in b.components) if any(l in b.components for l in labs) else np.zeros_like(b.data)
            s = s + np.where(np.isfinite(part), part, 0.0)
        tot[name] = s
    ctr, val, err = ring_profile(tot["excess"], mask, sky.lon, sky.lat, EDGES)
    out = {"run": run, "ring_centres_deg": ctr.tolist(), "excess": val.tolist(), "excess_err": err.tolist()}
    for name in ("halo", "interior", "signal"):
        _, v, _ = ring_profile(tot[name], mask, sky.lon, sky.lat, EDGES)
        out[name] = v.tolist()
    ok = np.isfinite(val) & np.isfinite(err) & (err > 0)
    resid = (val - np.array(out["signal"])) / err
    out["chi2_over_rings"] = float(np.sum(resid[ok] ** 2) / ok.sum())
    out["n_rings"] = int(ok.sum())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "BINT_ring_profile.json")
    a = ap.parse_args(argv)
    res = {k: one(run, sig) for k, (run, sig) in RUNS.items()}
    a6 = json.loads((ROB / "ring_profile" / "A6_ring_profile.json").read_text())["results"]["band"]
    c = np.array(a6["profiles"]["c"]["val"], float)
    mine = np.array(res["halo_alone"]["excess"], float)
    res["check_vs_A6_c"] = {"max_abs_diff_over_err": float(np.nanmax(np.abs(mine - c) / np.array(a6["profiles"]["c"]["err"], float))),
                            "max_rel_diff": float(np.nanmax(np.abs(mine / c - 1.0)))}
    res["note"] = ("Ring means of counts per pixel summed over k04-k06, statistical errors only (ring scatter / sqrt N). "
                   "excess = counts minus all fitted components except the signal components, at posterior medians.")
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print("wrote", a.out)
    print(json.dumps({k: res[k] for k in ("check_vs_A6_c",)}, indent=1))
    for k in ("halo_alone", "halo_plus_interior"):
        print(k, "chi2/rings", res[k]["chi2_over_rings"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
