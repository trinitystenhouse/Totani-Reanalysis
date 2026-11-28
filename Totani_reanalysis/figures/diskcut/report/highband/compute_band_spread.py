#!/usr/bin/env python3
"""Band-split pixelwise dlnL and model spread across the disk-cut scan.

Recomputes, entirely from mcmc/pixelwise_diskcut npz pairs (no deterministic
fallback), the quantities the draft quotes from the deterministic scan:
  * summed 2[lnL(halo) - lnL(nohalo)] per band, per (parent, profile, cut)
  * the spread across the 15 foreground models at each cut
  * the posterior-median halo amplitude and its spread across models
Bands follow results/global-systematics/diskcut_scan.txt:
  GCE  1.16-4.4 GeV  k00-k02   (pixelwise at every cut since 13 Oct 2026)
  halo 10-40 GeV     k04-k06
  high 40-200 GeV    k07-k09   (NEW: pixelwise at every cut)
"""
import sys, json, statistics
from collections import defaultdict
from pathlib import Path
import numpy as np

REPO = Path("Totani_reanalysis").resolve()
sys.path.insert(0, str(REPO / "systematics"))
import diskcut_pixelwise_report as R

SCAN = REPO / "mcmc" / "pixelwise_diskcut"
BANDS = {"gce": [0,1,2], "halo": [4,5,6], "high": [7,8,9]}
PROFS = ("rho2", "rho2p5")

runs = sorted(p.name for p in SCAN.glob("*_bcut*_rho2*") if p.is_dir())
parents, cuts = set(), set()
for r in runs:
    m = R.RUN_RE.match(r)
    if m:
        parents.add(m["parent"]); cuts.add(int(m["cut"]))
parents, cuts = sorted(parents), sorted(cuts)

dl = defaultdict(dict)     # (parent,prof,cut) -> band -> summed 2dlnL
amp = {}                   # (parent,prof,cut,k) -> posterior median coeff
missing = []
for parent in parents:
    for prof in PROFS:
        for c in cuts:
            run = f"{parent}_bcut{c}_{prof}"
            if not (SCAN/run).is_dir():
                continue
            for band, ks in BANDS.items():
                vals = []
                for k in ks:
                    v = R.px_dlnl(SCAN, run, k)
                    if np.isfinite(v):
                        vals.append(v)
                    else:
                        missing.append((run, k))
                dl[(parent,prof,c)][band] = (sum(vals), len(vals), len(ks))
            for k in (5,7,8,9):
                f = SCAN/run/f"mcmc_results_k{k:02d}.npz"
                if f.exists():
                    pct, _ebin = R.posterior_halo(f)
                    amp[(parent,prof,c,k)] = float(pct[1])

lines = []
A = lines.append
A("# Pixelwise band-split dlnL and model spread, disk-cut scan")
A("")
A("Regenerated from mcmc/pixelwise_diskcut only (k00-k09). Every value is a")
A("pixelwise MCMC halo/no-halo pair, 2[lnL(halo) - lnL(nohalo)] summed over the")
A("band bins. No deterministic fit enters any number in this file.")
A("")
A("Bands: GCE 1.16-4.4 GeV (k00-k02), halo 10-40 GeV (k04-k06), high 40-200 GeV (k07-k09).")
A("The GCE band is pixelwise for all 15 parents since the 13 Oct 2026 low-bin")
A("runs, so its model spread is quoted alongside the high band.")
A("")
A(f"parents {len(parents)}  cuts {cuts}  profiles {list(PROFS)}")
A("")
A("## Summed 2 dlnL per band")
A("")
A("| parent | profile | cut | GCE (n/N) | halo (n/N) | high (n/N) |")
A("|---|---|---|---|---|---|")
for parent in parents:
    for prof in PROFS:
        for c in sorted(cuts, reverse=True):
            d = dl.get((parent,prof,c))
            if not d: continue
            def cell(b):
                s,n,N = d[b]
                return "--" if n==0 else f"{s:.1f} ({n}/{N})"
            A(f"| {parent} | {prof} | {c} | {cell('gce')} | {cell('halo')} | {cell('high')} |")
A("")
A("## Model spread at each cut (max/min across the 15 parents)")
A("")
A("Spread of the summed GCE- and high-band 2 dlnL, and of the posterior-median halo")
A("amplitude at 20.8 GeV, across the foreground models at a fixed cut.")
A("")
A("| cut | profile | GCE-band dlnL spread | high-band dlnL spread | amplitude spread at 20.8 GeV |")
A("|---|---|---|---|---|")
spread = {}
for c in sorted(cuts, reverse=True):
    for prof in PROFS:
        hv = [dl[(p,prof,c)]["high"][0] for p in parents
              if (p,prof,c) in dl and dl[(p,prof,c)]["high"][1]==3]
        av = [amp[(p,prof,c,5)] for p in parents if (p,prof,c,5) in amp]
        gv = [dl[(p,prof,c)]["gce"][0] for p in parents
              if (p,prof,c) in dl and dl[(p,prof,c)]["gce"][1]==3]
        gs = max(gv)/min(gv) if gv and min(gv)>0 else float("nan")
        hs = max(hv)/min(hv) if hv and min(hv)>0 else float("nan")
        as_ = max(av)/min(av) if av and min(av)>0 else float("nan")
        spread[(c,prof)] = (hs, as_, len(hv), len(av))
        A(f"| {c} | {prof} | {gs:.3f} (n={len(gv)}) | {hs:.3f} (n={len(hv)}) | {as_:.3f} (n={len(av)}) |")
A("")
A("## Sign check: does the high-band gain stay positive in all models?")
A("")
neg = [(p,prof,c) for (p,prof,c),d in dl.items() if d["high"][1]==3 and d["high"][0] <= 0]
A(f"(parent, profile, cut) with non-positive summed high-band 2 dlnL: {len(neg)}")
for n in neg[:20]:
    A(f"  {n}")
A("")
A(f"bins with no pixelwise pair: {len(missing)}")
for m in sorted(set(missing))[:20]:
    A(f"  {m[0]} k{m[1]:02d}")
out = Path("Totani_reanalysis/figures/diskcut/report/highband/band_spread.md")
out.write_text("\n".join(lines) + "\n")
print(f"wrote {out}")
print()
print("KEY NUMBERS")
for prof in PROFS:
    for c in (9,1):
        hs, as_, nh, na = spread[(c,prof)]
        print(f"  cut {c} {prof:7s}: high-band dlnL spread {hs:.3f} (n={nh}), "
              f"amplitude spread at 20.8 GeV {as_:.3f} (n={na})")
# pooled across both profiles, amplitude spread
for c in (9,1):
    av = [amp[(p,prof,c,5)] for p in parents for prof in PROFS if (p,prof,c,5) in amp]
    print(f"  cut {c} pooled amplitude spread at 20.8 GeV: {max(av)/min(av):.3f} (n={len(av)})")
print(f"  bins with no pixelwise pair: {len(missing)}")
