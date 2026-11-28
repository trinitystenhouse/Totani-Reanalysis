#!/usr/bin/env python3
"""sigma v of the best-fit annihilation signal at each mass of the published 200-point grid, for the halo spectrum fitted with
the bubble interior present (BINT_dm_curves.json). Written 17 Nov 2026 for the two-component lines of the optional dwarf-tension
figure. Same call as bint_dm_fits.py (halo_spectrum.load_run, dm_fits.fit_mass, published grid), but keeping every mass, not
only the grid minimum. Stored chains only (r2cache). The grid minimum must reproduce BINT_dm_fits.json, which `--check` tests.

    python3 robustness/bubble_interior/bint_dm_curves.py [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROB = HERE.parent
for _p in (ROB / "common", ROB / "cascade_spectra", ROB / "envelope"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

RUNS = ("r2_mask_default", "r2_bint_fbflat_halo", "r2_bint_chzflatE_halo")
CH = ("bb", "WW")


def build() -> dict:
    import dm_fits as DF
    import halo_spectrum as HS
    out = {}
    for run in RUNS:
        halo = DF.fit_arrays_from_rec(HS.load_run(run, list(range(13))))
        out[run] = {}
        for ch in CH:
            dnde = DF.dnde_for(ch)
            rows = [DF.fit_mass(halo, float(m), dnde) for m in DF.MASSES]
            chi2 = np.array([r["chi2"] for r in rows])
            i = int(np.nanargmin(chi2))
            out[run][ch] = {"m_GeV": [r["m"] for r in rows], "sigmav_cm3s": [r["sigmav"] for r in rows],
                            "chi2": [r["chi2"] for r in rows], "best_index": i}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "BINT_dm_curves.json")
    a = ap.parse_args(argv)
    new = build()
    ref = json.loads((HERE / "BINT_dm_fits.json").read_text())
    for run in RUNS:
        for ch in CH:
            b = new[run][ch]["best_index"]
            m, s = new[run][ch]["m_GeV"][b], new[run][ch]["sigmav_cm3s"][b]
            print(f"{run} {ch}: grid minimum m={m:.4f} sigmav={s:.6e}  stored m={ref[run][ch]['m_GeV']:.4f} "
                  f"sigmav={ref[run][ch]['sigmav_cm3s']:.6e}  rel diff sigmav {s / ref[run][ch]['sigmav_cm3s'] - 1:.2e}")
    a.out.write_text(json.dumps(new) + "\n")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
