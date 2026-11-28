#!/usr/bin/env python3
"""DM fits to the halo spectrum with the bubble interior present (BINT_dm_fits.json), NOTES sec. 32g.

The 8 Nov 2026 file was written by an inline call, not a script. This script makes the same call so the file can be
regenerated: for each run, all 13 bins, robustness/envelope/dm_fits.fit_all (published 200-point grid, grid minimum,
WW/ZZ = 1.21, Hoof et al. 2020 dSph limits) on the halo spectrum of robustness/common/halo_spectrum.load_run, keeping
m, sigma v, chi^2/nu and R per channel.

Validation (16 Nov 2026, NOTES sec. 38): run before the unit-factor fix, it reproduced every value of the stored 8 Nov file to
1e-12 relative, the last-digit noise of the floating-point sums (`--check`). Statistical only, template-level.

    python3 robustness/bubble_interior/bint_dm_fits.py [--out PATH] [--check PATH]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROB = HERE.parent
for _p in (ROB / "common", ROB / "cascade_spectra", ROB / "envelope"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

RUNS = ("r2_mask_default", "r2_bint_fbflat_halo", "r2_bint_chzflatE_halo")
KEYS = ("m_GeV", "sigmav_cm3s", "chi2_nu", "R")


def build() -> dict:
    import dm_fits as DF
    import halo_spectrum as HS
    out = {}
    for run in RUNS:
        rec = HS.load_run(run, list(range(13)))
        fits = DF.fit_all(DF.fit_arrays_from_rec(rec))
        out[run] = {ch: {k: fits[ch][k] for k in KEYS} for ch in DF.CHANNELS}
    return out


def compare(new: dict, ref: dict, rtol: float = 1e-12) -> list[str]:
    """Every key of ref whose relative difference exceeds rtol (1e-12 absorbs last-digit summation noise)."""
    diffs = []
    for run, chs in ref.items():
        for ch, vals in chs.items():
            for k, v in vals.items():
                w = new[run][ch][k]
                if abs(w / v - 1.0) > rtol:
                    diffs.append(f"{run} {ch} {k}: {v!r} -> {w!r} (ratio {w / v:.9f})")
    return diffs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None, help="write the result here (default: do not write)")
    ap.add_argument("--check", type=Path, default=None, help="compare with this stored file and list differences")
    a = ap.parse_args(argv)
    new = build()
    if a.check is not None:
        d = compare(new, json.loads(a.check.read_text()))
        print("agrees to 1e-12 relative with " + str(a.check) if not d else "\n".join(d))
    if a.out is not None:
        a.out.write_text(json.dumps(new, indent=1) + "\n")
        print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
