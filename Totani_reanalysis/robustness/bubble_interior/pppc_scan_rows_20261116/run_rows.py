#!/usr/bin/env python3
"""Registry B (16 Nov 2026): halo-alone bubble-interior rows through the PPPC mass-scan code.

Feeds the halo spectra of r2_mask_default (control), r2_bint_fbflat_halo and r2_bint_chzflatE_halo (the same runs and the
same halo coefficients that BINT_dm_fits.json used, read with robustness/common/halo_spectrum.load_run, all 13 bins) into
figures/plot_pppc_mass_scan._fit_pppc_reference_spectrum, the function run_pppc_mass_scan._reference_spectral_profile calls
for every mass. Masses are the published linear 200-point grid, 20 to 2000 GeV. dSph limit: dsph_limits.dsph_upper_limit,
source "hoof", as the scan uses. Writes only next to this script.

    python run_rows.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TR = HERE.parents[2]
# rpaths.CACHE = $HALO_LOCAL_DATA/r2cache, and env.sh puts the cache at halo-excess/r2/r2cache (R2_CACHE)
os.environ.setdefault("HALO_LOCAL_DATA", str(TR.parent / "r2"))
for p in (TR, TR / "core", TR / "figures", TR / "robustness" / "common", TR / "mcmc"):
    sys.path.insert(0, str(p))

import halo_spectrum as HS  # noqa: E402
from core.totani_data_loader import HaloSpectrum  # noqa: E402
from dsph_limits import dsph_upper_limit  # noqa: E402
import plot_pppc_mass_scan as PP  # noqa: E402

RUNS = ("r2_mask_default", "r2_bint_fbflat_halo", "r2_bint_chzflatE_halo")
CHANNELS = ("bb", "WW")
MASSES = np.linspace(20.0, 2000.0, 200)


def halo_from_run(run: str) -> HaloSpectrum:
    rec = HS.load_run(run, list(range(13)))
    iso = np.asarray(rec["iso_target_e2"], float)
    phi, p16, p84 = (np.asarray(rec[k], float) * iso for k in ("f_p50", "f_p16", "f_p84"))
    lo = np.maximum(phi - p16, 0.0)
    hi = np.maximum(p84 - phi, 0.0)
    E = np.asarray(rec["E_GeV"], float)
    nan = np.full_like(phi, np.nan)
    return HaloSpectrum(E_bins_MeV=E * 1e3, E_bins_GeV=E, phi=phi, phi_p16=p16, phi_p84=p84, phi_err_lo=lo,
                        phi_err_hi=hi, phi_err_sym=0.5 * (lo + hi), iso_target_e2=iso, f_nfw_p50=nan, f_nfw_p16=nan,
                        f_nfw_p84=nan, nfw_label="halo", mcmc_dir=str(rec["source_dir"][0]), n_loaded=13)


def scan(halo, channel):
    rows = [PP._fit_pppc_reference_spectrum(halo, float(m), channel) for m in MASSES]
    chi2 = np.array([r["chi2"] for r in rows])
    i = int(np.nanargmin(chi2))
    r = rows[i]
    lim = float(dsph_upper_limit(float(MASSES[i]), channel, source="hoof"))
    return {"m_GeV": float(MASSES[i]), "sigmav_cm3s": float(r["sigmav"]), "chi2": float(r["chi2"]),
            "ndof": int(r["ndof"]), "chi2_nu": float(r["chi2"]) / int(r["ndof"]), "dsph_limit_cm3s": lim,
            "R": float(r["sigmav"]) / lim, "grid_index": i}


def published_control():
    """Control: the published pixelwise halo spectrum, loaded exactly as run_pppc_mass_scan loads it for
    --fit pixelwise_global_fig6 (halo_reference auto), against the stored scan files."""
    halo, _, ref = PP._load_reference_halo_spectrum("auto", fit="pixelwise_global_fig6")
    res = {"reference": ref, "mcmc_dir": str(halo.mcmc_dir)}
    for ch in CHANNELS:
        new = scan(halo, ch)
        z = np.load(TR / "results" / "pppc_mass_scan" / "pixelwise_global_fig6" / ch / "mass_scan_results.npz")
        i = int(np.nanargmax(z["total_lnL"]))
        new["stored_scan"] = {"m_GeV": float(z["masses_GeV"][i]), "sigmav_cm3s": float(z["sigmav_best"][i]),
                              "R": float(z["tensions"][i]), "chi2": float(z["spectral_chi2"][i])}
        res[ch] = new
    return res


def main():
    ctl = published_control()
    for ch in CHANNELS:
        print("CONTROL published", ch, ctl[ch])
    out = {run: {ch: scan(halo_from_run(run), ch) for ch in CHANNELS} for run in RUNS}
    out["control_published_pixelwise"] = ctl
    (HERE / "pppc_scan_rows.json").write_text(json.dumps(out, indent=1) + "\n")
    cur = json.loads((TR / "robustness" / "bubble_interior" / "BINT_dm_fits.json").read_text())
    for run in RUNS:
        for ch in CHANNELS:
            n, c = out[run][ch], cur[run][ch]
            print(f"{run:24s} {ch:3s} scan: m={n['m_GeV']:.2f} sv={n['sigmav_cm3s']:.4e} R={n['R']:.4f} "
                  f"chi2/nu={n['chi2_nu']:.4f} | BINT: m={c['m_GeV']:.2f} sv={c['sigmav_cm3s']:.4e} R={c['R']:.4f} "
                  f"chi2/nu={c['chi2_nu']:.4f}")


if __name__ == "__main__":
    main()
