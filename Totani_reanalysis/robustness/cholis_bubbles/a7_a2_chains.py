#!/usr/bin/env python3
"""A7 per-region ratios for the independent latitude-band fits (A2), from the chains (5 Nov 2026).

A7_cholis.json computed the A2 ratios from split-normal draws on the stored 16/50/84 percentiles, because the chains were
unreachable on 21 Oct. This recomputes them from the cleaned chains (money_plot.load: stranded leading steps dropped).
The regions are separate fits, so their posteriors are independent: draws are paired at random, n per bin, and band
values are sums of the per-bin draws. Regions as A7: c = full ROI (published pixelwise fig6), d = |b| 20-60,
e = |b| 30-60, ours10_20 = |b| 10-20. Writes A7_A2_chains.json. Statistical only, template-level, fig6 foreground.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import money_plot as M  # noqa: E402

RUN = {"c": "fig6", "d": "r2_data_lat20_60", "e": "r2_data_lat30_60", "ours10_20": "r2_data_lat10_20"}
BANDS = {"2-10": (1, 2, 3), "10-40": (4, 5, 6)}
N, SEED = 20000, 20261105


def pct(x):
    return [float(v) for v in np.percentile(x, [16, 50, 84])]


def draws(run, k, rng):
    r = M.load(run, k)
    if r is None or r["chain"] is None or M.HALO not in r["labels"]:
        return None
    h = r["chain"][:, r["labels"].index(M.HALO)]
    return h[rng.integers(0, h.size, N)]


def main():
    rng = np.random.default_rng(SEED)
    samp = {roi: {k: draws(run, k, rng) for k in range(13)} for roi, run in RUN.items()}
    out = {"method": __doc__.strip().split("\n\n")[1], "runs": RUN, "n": N, "seed": SEED, "per_bin": {}, "band": {}}
    pairs = [("d", "c"), ("e", "c"), ("d", "ours10_20"), ("e", "ours10_20"), ("c", "ours10_20")]
    for k in range(13):
        row = {}
        for x, ref in pairs:
            if samp[x][k] is not None and samp[ref][k] is not None:
                row[f"{x}/{ref}"] = pct(samp[x][k] / samp[ref][k])
        if row:
            out["per_bin"][f"k{k:02d}"] = row
    for band, ks in BANDS.items():
        if all(samp[r][k] is not None for r in RUN for k in ks):
            tot = {r: sum(samp[r][k] for k in ks) for r in RUN}
            out["band"][band] = {f"{x}/{ref}": pct(tot[x] / tot[ref]) for x, ref in pairs}
    old = json.loads((HERE / "A7_cholis.json").read_text())["A2"]["band"]
    out["compare_percentile_approximation"] = {b: {key: {"chains": out["band"][b][key], "approx_21oct": old[b].get(key)}
                                                   for key in out["band"].get(b, {}) if key in old.get(b, {})} for b in BANDS}
    (HERE / "A7_A2_chains.json").write_text(json.dumps(out, indent=1) + "\n")
    for b, v in out["compare_percentile_approximation"].items():
        for key, x in v.items():
            print(f"{b:6s} {key:14s} chains {np.round(x['chains'], 3)}  approx {np.round(x['approx_21oct'], 3) if x['approx_21oct'] else None}")


if __name__ == "__main__":
    main()
