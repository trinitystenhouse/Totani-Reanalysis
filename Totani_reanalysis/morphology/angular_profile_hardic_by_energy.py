#!/usr/bin/env python3
r"""
angular_profile_hardic_by_energy.py
====================================
The per-energy-bin version of the hard-IC ring-profile contest (2026-09-06,
item 3 of the post-conference list). Sec. III B's argument that the halo morphology
does not drift with energy (p = 2.8, 2.7, 3.4) has only been made against NFW
powers; this runs the same contest bin by bin with the injected-electron
templates included, so the leptonic competitor faces the same test.

For each energy bin k in --bins, and on the same pixelwise no-halo residual
`angular_profile_hardic.py` uses, fit amplitude + offset for every morphology
(NFW rho^1 / rho^2 / rho^2.5, isotropic, each --tags hard-IC template at THAT
bin's energy) and tabulate chi2/dof. A template whose chi2/dof is best in the
band bins but worsens sharply outside them is doing what a cooling population
should; a template that beats NFW in every bin is a genuine morphological
degeneracy at all energies.

Usage (repo root):
    python3 Totani_reanalysis/morphology/angular_profile_hardic_by_energy.py \
        --tags burst_l bulge_burst_m bulge_burst_l scan_t10_g22
Output: Totani_reanalysis/results/posterior-covariance/angular_profile_hardic_by_energy.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import angular_profile_hardic as aph  # noqa: E402

ECTR_GEV = [1.51, 2.55, 4.31, 7.28, 12.29, 20.76, 35.06, 59.22, 100.02, 168.93, 285.33, 481.93, 814.00]
EDGES_GEV = [1.16, 1.96, 3.32, 5.61, 9.47, 16.0, 27.0, 45.6, 77.0, 130.0, 219.6, 370.8, 626.2, 1058.0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bins", nargs="+", type=int, default=[2, 3, 4, 5, 6, 7, 8])
    ap.add_argument("--tags", nargs="+", default=["burst_l", "cmbonly_burst_m", "bulge_burst_m", "bulge_burst_l"])
    ap.add_argument("--fitdir", type=Path, default=aph.FITDIR)
    ap.add_argument("--no-psf", action="store_true")
    ap.add_argument("--outfile", type=Path,
                    default=aph._REANALYSIS / "results" / "posterior-covariance" / "angular_profile_hardic_by_energy.txt")
    a = ap.parse_args(argv)

    hdr = fits.getheader(aph.COUNTS)
    L, B = aph._lonlat(hdr)
    edges = np.linspace(10.0, 70.0, 13)
    names = ["NFW rho^1", "NFW rho^2", "NFW rho^2.5", "isotropic"] + [f"hard-IC {t}" for t in a.tags]
    table = {}
    for k in a.bins:
        emin, emax = EDGES_GEV[k] * 1.001, EDGES_GEV[k + 1] * 0.999  # select exactly bin k
        exc, mask, bins = aph.excess_map(a.fitdir, emin, emax)
        if list(bins) != [k]:
            print(f"  warning: bin selection for k{k:02d} returned {bins}")
        ctr, val, err = aph.ring_profile(exc, mask, L, B, edges)
        row = {}
        for name, p in {"NFW rho^2": 2.0, "NFW rho^1": 1.0, "NFW rho^2.5": 2.5, "isotropic": None}.items():
            m = np.ones_like(ctr) if p is None else np.array([aph.nfw_los(x, p) for x in ctr])
            row[name] = aph.fit_amp_offset(m, val, err)[2]
        for t in a.tags:
            band = aph.hardic_band_map(t, bins, psf=not a.no_psf)
            if band is None:
                row[f"hard-IC {t}"] = np.nan; continue
            _, mv, _ = aph.ring_profile(band, mask, L, B, edges)
            row[f"hard-IC {t}"] = aph.fit_amp_offset(mv, val, err)[2]
        table[k] = row
        print(f"k{k:02d} {ECTR_GEV[k]:7.2f} GeV  " + "  ".join(f"{n.split()[-1]}={row[n]:6.2f}" for n in names))

    lines = ["# Ring-profile chi2/dof per energy bin, pixelwise no-halo residual, amplitude+offset free",
             f"# residual: {a.fitdir}", "",
             "bin  E[GeV]  " + "  ".join(f"{n:>22s}" for n in names)]
    for k in a.bins:
        lines.append(f"k{k:02d} {ECTR_GEV[k]:7.2f}  " + "  ".join(f"{table[k][n]:22.2f}" for n in names))
    lines += ["", "# best morphology per bin:"]
    for k in a.bins:
        best = min((n for n in names if np.isfinite(table[k][n])), key=lambda n: table[k][n])
        lines.append(f"k{k:02d} {ECTR_GEV[k]:7.2f}  {best}  ({table[k][best]:.2f})")
    a.outfile.parent.mkdir(parents=True, exist_ok=True)
    a.outfile.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-len(a.bins) - 1:])); print("wrote", a.outfile)


if __name__ == "__main__":
    main()
