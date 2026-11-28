#!/usr/bin/env python3
"""Dark-matter fits of every DM_FITS member over ONE common bin set (5 Nov 2026).

DM_FITS.json fits each member over the bins it has (k00-k12 for most, k03-k07 for the public-map and re-derived Cholis
rows), so masses are not compared like for like. Here every member is refitted over k03-k07 (7.3-59 GeV, the set every
member has), with dm_fits.py's own code (fit_arrays_from_rec, fit_all: published prompt PPPC spectra, the published linear
mass grid and its grid minimum, the same dSph limits). Bins dropped there as unconverged are dropped here too.
Writes DM_COMMON_BINS.json and .md. Statistical only, template-level. Supplementary to DM_FITS.json, which stands.
    python3 robustness/envelope/dm_common_bins.py     (from Totani_reanalysis/)
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dm_fits as dm  # noqa: E402

COMMON = (3, 4, 5, 6, 7)
CHANNELS = ("bb", "WW")


def main():
    src = json.loads((HERE / "DM_FITS.json").read_text())
    rg = json.loads((HERE / "RANGES_2D_3D.json").read_text())
    head = set(rg["headline_2d"]["halo_k05"]["members"])
    three = set(rg["additional_check_3d"]["halo_k05"]["members"])
    load = dm.default_loader()
    import time
    t0 = time.time()
    part = HERE / "DM_COMMON_BINS.partial.json"
    done = {r["id"]: r for r in json.loads(part.read_text())} if part.exists() else {}
    rows = []
    for m in src["members"]:
        if m["id"] in done:
            rows.append(done[m["id"]])
            continue
        if time.time() - t0 > float(sys.argv[1] if len(sys.argv) > 1 else 1e9):
            part.write_text(json.dumps(rows, indent=1) + "\n")
            print(f"time budget hit after {len(rows)} members: run again to continue")
            return
        rec = load(m["halo_run"], list(range(13)), strict=False)
        halo = dm.fit_arrays_from_rec(rec, bins=COMMON, drop=tuple(m.get("bins_dropped_unconverged", [])))
        if halo["E"].size < 3:
            continue
        f = dm.fit_all(halo, channels=CHANNELS)
        rows.append({"id": m["id"], "group": "2D headline" if m["id"] in head else ("3D" if m["id"] in three else "outside"),
                     "bins": [int(k) for k in halo["k"]],
                     "fits": {c: {k: f[c].get(k) for k in ("m_GeV", "sigmav_cm3s", "chi2", "ndof", "chi2_nu", "R", "at_grid_edge")}
                              for c in CHANNELS},
                     "all_bins": {c: {k: m["fits"].get(c, {}).get(k) for k in ("m_GeV", "chi2_nu", "R")} for c in CHANNELS}})
        b = rows[-1]["fits"]["bb"]
        print(f"{m['id']:28s} bb m {b['m_GeV']:6.1f} (all bins {rows[-1]['all_bins']['bb']['m_GeV']:.1f})  chi2/nu {b['chi2_nu']:.2f}  R {b['R']:.2f}")
    if part.exists():
        part.unlink(missing_ok=True) if False else None
    rng = {}
    for grp in ("2D headline", "3D"):
        for c in CHANNELS:
            xs = [r for r in rows if r["group"] == grp]
            if xs:
                ms = [r["fits"][c]["m_GeV"] for r in xs]; Rs = [r["fits"][c]["R"] for r in xs]
                rng[f"{grp} {c}"] = {"m": [min(ms), max(ms)], "R": [min(Rs), max(Rs)], "n": len(xs)}
    out = {"bins": list(COMMON), "note": __doc__.strip().split("\n\n")[0], "members": rows, "ranges": rng}
    (HERE / "DM_COMMON_BINS.json").write_text(json.dumps(out, indent=1) + "\n")
    L = ["# Dark-matter fits over one common bin set (k03-k07, 7.3-59 GeV)", "", out["note"], "",
         "| member | group | bb m (GeV) | bb chi2/nu | R_bb | bb m, all bins | WW m (GeV) | R_WW |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        b, w = r["fits"]["bb"], r["fits"]["WW"]
        L.append(f"| {r['id']} | {r['group']} | {b['m_GeV']:.0f} | {b['chi2_nu']:.2f} | {b['R']:.2f} | {r['all_bins']['bb']['m_GeV'] or float('nan'):.0f} | {w['m_GeV']:.0f} | {w['R']:.2f} |")
    L += ["", "## Ranges", ""] + [f"- {k}: m {v['m'][0]:.0f}-{v['m'][1]:.0f} GeV, R {v['R'][0]:.2f}-{v['R'][1]:.2f} ({v['n']} members)" for k, v in rng.items()]
    (HERE / "DM_COMMON_BINS.md").write_text("\n".join(L) + "\n")
    print(json.dumps(rng, indent=1))


if __name__ == "__main__":
    main()
