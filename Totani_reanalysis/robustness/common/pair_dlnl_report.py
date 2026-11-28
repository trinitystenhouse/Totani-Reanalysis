#!/usr/bin/env python3
"""2 Delta lnL between pairs of fits on the same pixels, per energy bin and over 10-40 GeV,
plus the halo coefficient of the first fit of each pair. Written to a JSON the registry reads.

    python3 robustness/common/pair_dlnl_report.py --pair ii=r2_cholis_ii_data:r2_cholis_ii_nohalo_data \
        --pair published=fig6:fig4 --bins 3-7 --out robustness/cholis_bubbles/A8N_significance.json

Statistic: 2 (loglike_ml(A) - loglike_ml(B)), validated 26 Oct 2026 against the published fig6 vs
fig4 values (926.8 over 10-40 GeV). The Wilks equivalent is given for one extra parameter per bin
and is only meaningful where the halo coefficient is unbounded (it is in these fits). A diagnostic
within the stated foreground model, statistical only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2, norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import money_plot as M  # noqa: E402


def wilks_sigma(x: float, dof: int) -> float:
    p = chi2.sf(max(x, 0.0), dof)
    return float(norm.isf(p / 2)) if p > 0 else float("inf")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", action="append", required=True, help="name=RUN_A:RUN_B (A has the halo)")
    ap.add_argument("--bins", default="3-7")
    ap.add_argument("--halo-label", default=M.HALO)
    ap.add_argument("--pair-halo", action="append", default=[], metavar="NAME=LABEL",
                    help="halo label of the first fit of that pair, where it differs from --halo-label "
                         "(the Sun-position fits, whose halo template carries R08.5)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    lo, hi = map(int, a.bins.split("-"))
    bins = list(range(lo, hi + 1))
    pair_halo = dict(x.split("=", 1) for x in a.pair_halo)
    res = {"statistic": "2 (loglike_ml(A) - loglike_ml(B)), per bin", "bins": bins, "pairs": {}}
    for spec in a.pair:
        name, runs = spec.split("=", 1)
        ra, rb = runs.split(":")
        d = M.two_dlnl(ra, rb, bins)
        band = [d[k] for k in M.BAND if k in d]
        label = pair_halo.get(name, a.halo_label)
        halo = {f"k{k:02d}": [float(x) for x in c] for k in bins if (c := M.coef(ra, k, label)) is not None}
        res["pairs"][name] = {
            "A": ra, "B": rb,
            "per_bin": {f"k{k:02d}": round(v, 2) for k, v in d.items()},
            "missing": [f"k{k:02d}" for k in bins if k not in d],
            "band_10_40": round(sum(band), 2) if len(band) == 3 else None,
            "band_10_40_wilks_sigma": round(wilks_sigma(sum(band), 3), 1) if len(band) == 3 else None,
            "all_bins": round(sum(d.values()), 2) if d else None,
            "halo_p16_p50_p84_of_A": halo,
            **({"halo_label_of_A": label} if name in pair_halo else {}),
        }
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v["band_10_40"], v["missing"]) for k, v in res["pairs"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
