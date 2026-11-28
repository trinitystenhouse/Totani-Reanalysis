#!/usr/bin/env python3
"""
WW:ZZ channel-mix check for the published WW:ZZ = 2:1 annihilation fit.

The published 2:1 point (m = 587 GeV, sigma v = 1.057e-24 cm^3/s, R = 4.19,
results/pppc_mass_scan/global_fig6/WWZZ/) was made with

    python run_pppc_mass_scan.py --fit global_fig6 --channels WWZZ \
        --halo-reference global_rho2 --mass-min 20 --mass-max 2000 --n-masses 200

with the mix hard-coded as 2/3 WW + 1/3 ZZ in
figures/plot_pppc_mass_scan._pppc_dnde_from_table (the spectral-only path).
A tree-level calculation for a pure-gauge scalar doublet in the heavy-mass limit
gives WW/ZZ = 2 c_W^4 instead, i.e. 1.18 (MS-bar s_W^2 = 0.2312) to 1.21
(on-shell s_W^2 = 1 - m_W^2/m_Z^2 = 0.223 for m_W = 80.37 GeV).

This driver reruns exactly the same scan (same script, data, halo reference,
mass grid, dSph limits) with only the WW fraction changed. It replaces
`_pppc_dnde_from_table` in the already imported plot_pppc_mass_scan module by a
wrapper that builds the WWZZ spectrum as f_WW * WW + (1 - f_WW) * ZZ, with
f_WW = r / (1 + r), and passes every other channel through unchanged. No shared
file is edited. Then it calls run_pppc_mass_scan.main() as the published run did.

Usage
-----
    python robustness/ww_zz_ratio/run_wwzz_ratio.py run --ratio 1.18 --out DIR [scan args]
    python robustness/ww_zz_ratio/run_wwzz_ratio.py all       # every run below
    python robustness/ww_zz_ratio/run_wwzz_ratio.py compare   # writes WWZZ_ratio.json

`--ratio 2` must reproduce the published 2:1 numbers exactly (validation).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOTANI = HERE.parents[1]                      # .../Totani_reanalysis
REPO = TOTANI.parent                          # .../the repository
SCANS = HERE / "scans"
PUBLISHED = TOTANI / "results" / "pppc_mass_scan" / "global_fig6" / "WWZZ"

# The published scan settings (grid read back from the published npz:
# 200 points, linear, 20 to 2000 GeV).
PUBLISHED_ARGS = [
    "--fit", "global_fig6",
    "--channels", "WWZZ",
    "--halo-reference", "global_rho2",
    "--mass-min", "20", "--mass-max", "2000", "--n-masses", "200",
]
# Supplementary 1 GeV grid around the minimum, to resolve shifts below the
# ~10 GeV spacing of the published grid. Labelled supplementary everywhere.
FINE_ARGS = [
    "--fit", "global_fig6",
    "--channels", "WWZZ",
    "--halo-reference", "global_rho2",
    "--mass-min", "450", "--mass-max", "750", "--n-masses", "301",
]

RATIOS = {"2p00": 2.0, "1p21": 1.21, "1p18": 1.18}

# Files whose state defines the computation (several carry uncommitted edits,
# so the md5 is the provenance, not a commit).
CODE_FILES = [
    TOTANI / "run_pppc_mass_scan.py",
    TOTANI / "figures" / "plot_pppc_mass_scan.py",
    TOTANI / "core" / "dsph_limits_multi.py",
    TOTANI / "core" / "spectral_reshaping.py",
    HERE / "run_wwzz_ratio.py",
]


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ww_fraction(ratio: float) -> float:
    if not ratio > 0.0:
        raise ValueError("WW/ZZ ratio must be positive")
    return ratio / (1.0 + ratio)


def patch_mix(ratio: float) -> None:
    """Install the f_WW wrapper in the plot_pppc_mass_scan module."""
    import plot_pppc_mass_scan as pp  # resolved through run_pppc_mass_scan's sys.path

    original = pp._pppc_dnde_from_table
    f_ww = ww_fraction(ratio)

    def _mixed(E_GeV, mass_GeV, channel):
        key = str(channel).strip().lower().replace("_", "").replace("-", "")
        if key in ("wwzz", "ewdoublet", "doublet"):
            return f_ww * original(E_GeV, mass_GeV, "WW") + (1.0 - f_ww) * original(E_GeV, mass_GeV, "ZZ")
        return original(E_GeV, mass_GeV, channel)

    pp._pppc_dnde_from_table = _mixed
    print(f"[wwzz_ratio] WW/ZZ = {ratio:g}, f_WW = {f_ww:.6f}, f_ZZ = {1.0 - f_ww:.6f}")


def cmd_run(ratio: float, out: Path, scan_args: list[str]) -> None:
    sys.path.insert(0, str(TOTANI))
    sys.path.insert(0, str(REPO))             # for shared.paths
    import run_pppc_mass_scan as scan  # sets sys.path for figures/, core/

    patch_mix(ratio)
    sys.argv = ["run_pppc_mass_scan.py", *scan_args, "--output-dir", str(out)]
    scan.main()


def cmd_all() -> None:
    for tag, ratio in RATIOS.items():
        for grid, args in (("published_grid", PUBLISHED_ARGS), ("fine_grid", FINE_ARGS)):
            out = SCANS / grid / f"ratio_{tag}"
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "run",
                 "--ratio", repr(ratio), "--out", str(out), "--", *args],
                check=True,
            )


def _best(npz_path: Path) -> dict:
    d = np.load(npz_path)
    chi2 = np.asarray(d["spectral_chi2"], float)
    i = int(np.nanargmin(chi2))
    m = np.asarray(d["masses_GeV"], float)
    return {
        "mass_GeV": round(float(m[i]), 3),
        "sigmav_cm3_s": float(d["sigmav_best"][i]),
        "chi2": round(float(chi2[i]), 4),
        "ndof": int(d["spectral_ndof"][i]),
        "R": round(float(d["tensions"][i]), 4),
        "sigmav_dsph_cm3_s": float(d["sigmav_dsph"][i]),
        "grid_spacing_GeV": round(float(np.median(np.diff(m))), 3),
        "channel": str(d["channel"]),
        "dsph_limit_source": str(d["dsph_limit_source"]),
        "halo_reference": str(d["spectral_reference"]),
        "npz": str(npz_path.relative_to(REPO)),
        "npz_md5": md5(npz_path),
        "summary_md5": md5(npz_path.with_name("mass_scan_summary.txt")),
    }


def cmd_compare() -> None:
    out = {
        "description": (
            "WW:ZZ mix check of the WW:ZZ = 2:1 annihilation fit. Spectral-only PPPC fit of "
            "one normalisation per mass to the global_rho2 halo spectrum (global_fig6 preset), "
            "Hoof et al. 2020 WW dSph limit for every mix, as in the published run. Statistical "
            "only, within the published (fig6, 2D) foreground model."
        ),
        "published_2to1": _best(PUBLISHED / "mass_scan_results.npz"),
        "ratios": {},
        "code_md5": {str(p.relative_to(REPO)): md5(p) for p in CODE_FILES},
    }
    for tag, ratio in RATIOS.items():
        entry = {"WW_over_ZZ": ratio, "f_WW": round(ww_fraction(ratio), 6)}
        for grid in ("published_grid", "fine_grid"):
            npz = SCANS / grid / f"ratio_{tag}" / "WWZZ" / "mass_scan_results.npz"
            entry[grid] = _best(npz) if npz.exists() else None
        out["ratios"][tag] = entry

    rep = out["ratios"]["2p00"]["published_grid"]
    pub = out["published_2to1"]
    out["validation_2to1_reproduces_published"] = bool(
        rep is not None
        and rep["mass_GeV"] == pub["mass_GeV"]
        and abs(rep["sigmav_cm3_s"] / pub["sigmav_cm3_s"] - 1.0) < 1e-5
        and abs(rep["chi2"] - pub["chi2"]) < 1e-3
        and abs(rep["R"] - pub["R"]) < 1e-4
    )
    path = HERE / "WWZZ_ratio.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    print(f"wrote {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--ratio", type=float, required=True, help="WW/ZZ branching ratio")
    r.add_argument("--out", type=Path, required=True, help="output dir (channel subdir added)")
    r.add_argument("scan_args", nargs=argparse.REMAINDER, help="args for run_pppc_mass_scan after --")
    sub.add_parser("all")
    sub.add_parser("compare")
    a = p.parse_args()
    if a.cmd == "run":
        scan_args = [x for x in a.scan_args if x != "--"] or PUBLISHED_ARGS
        cmd_run(a.ratio, a.out, scan_args)
    elif a.cmd == "all":
        cmd_all()
    else:
        cmd_compare()


if __name__ == "__main__":
    main()
