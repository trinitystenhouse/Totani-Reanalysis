#!/usr/bin/env python3
"""Per-bin 2 Delta lnL of the CHZ single-normalisation data cells (24 Nov 2026).

Where does each cell's preference for a non-zero injected amplitude theta come from? For each data cell of
CHZ_CONSTNORM_STAGE2.json this writes 2 [lnL(theta) - lnL(0)] per energy bin at theta = theta_best, 0.3 and 1, from
the same per-bin likelihood surfaces and methods as the stage-2 reader (ie_chz_constnorm_read.load_cell_surfaces and
lnl_matrix), with the same skipped bin (k12, where both injected templates predict zero counts). It also writes the
sums over k00-k03 (1.5-7.3 GeV centres 1.5, 2.6, 4.3, 7.3), k04-k06 (the 10-40 GeV band) and k07 and above, and
checks that the per-bin values add up to the stored totals. Deterministic, no sampling.

First written as a read-only check by the checker agent (24 Nov 2026), made a producer so that the bin attribution can
be quoted and registered.

Usage (fermi env, from this folder): python3 chz_perbin_dlnl.py [--cache $R2_CACHE] [--out CHZ_PERBIN_DLNL.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ie_chz_constnorm_read as R  # noqa: E402

SKIP = (12,)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=Path(os.environ.get("R2_CACHE", "")))
    ap.add_argument("--out", type=Path, default=HERE / "CHZ_PERBIN_DLNL.json")
    a = ap.parse_args(argv)
    stage2 = HERE / "CHZ_CONSTNORM_STAGE2.json"
    res = json.loads(stage2.read_text())
    out = {"what": __doc__.strip().splitlines()[0], "stage2": str(stage2.name),
           "stage2_md5": hashlib.md5(stage2.read_bytes()).hexdigest(), "skipped_bins": list(SKIP), "cells": {}}
    ok = True
    for key, cell in res["cells"].items():
        m, t = key.rsplit("_", 1)
        surfs = R.load_cell_surfaces(a.cache, R.run_data(m, t), R.inj_label(t), 1.0,
                                     bins=[k for k in R.ALL_BINS if k not in SKIP])
        methods = {int(k[1:]): v for k, v in cell["methods"].items()}
        tb = float(cell["theta_best"])
        idx = [k for k, s in enumerate(surfs) if s is not None]
        L, _ = R.lnl_matrix(surfs, methods, [0.0, tb, 0.3, 1.0])
        d = 2.0 * (L - L[:, [0]])
        row = {"theta_best": tb, "bins": idx}
        for j, lab in ((1, "at_theta_best"), (2, "at_0.3"), (3, "at_1")):
            per = {f"k{k:02d}": round(float(v), 3) for k, v in zip(idx, d[:, j])}
            row[lab] = {"per_bin": per,
                        "k00_k03": round(float(sum(v for k, v in zip(idx, d[:, j]) if k <= 3)), 3),
                        "k04_k06_10_40GeV": round(float(sum(v for k, v in zip(idx, d[:, j]) if 4 <= k <= 6)), 3),
                        "k07_up": round(float(sum(v for k, v in zip(idx, d[:, j]) if k >= 7)), 3),
                        "total": round(float(d[:, j].sum()), 3)}
        stored = {"at_theta_best": cell.get("two_dlnl_at_theta_best"), "at_0.3": cell["two_dlnl"].get("0.3"),
                  "at_1": cell["two_dlnl"].get("1")}
        for lab, s in stored.items():
            if s is not None and abs(row[lab]["total"] - float(s)) > 0.02:
                ok = False
                row.setdefault("mismatch", {})[lab] = {"stored": s, "recomputed": row[lab]["total"]}
        out["cells"][key] = row
        print(f"{key}: theta_best {tb:.3f}  best vs 0 total {row['at_theta_best']['total']:+.2f} "
              f"(k00-k03 {row['at_theta_best']['k00_k03']:+.2f}, 10-40 GeV {row['at_theta_best']['k04_k06_10_40GeV']:+.2f}, "
              f"k07+ {row['at_theta_best']['k07_up']:+.2f})")
    out["totals_match_stage2"] = ok
    out["script_md5"] = hashlib.md5(Path(__file__).read_bytes()).hexdigest()
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print("totals match stage 2:", ok, "->", a.out)
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
