"""Inventory of r2 runs in r2cache: bins present, N/tau per bin (from the latest log that saved it)."""
import re, sys, os, glob, json
from pathlib import Path
C = Path(sys.argv[1]); pat = sys.argv[2] if len(sys.argv) > 2 else "."
AUT = re.compile(r"autocorr status: ([^\n(]*?)\s*\(min N/tau=([-+0-9.eE]+|nan|inf)\)")
SAV = re.compile(r"Results saved to: \S*/pixelwise_r2/([^/\s]+)/mcmc_results_k(\d\d)\.npz")
best = {}
for f in (C / "logs").iterdir():
    try:
        t = f.read_text(errors="ignore")
    except Exception:
        continue
    s = SAV.findall(t)
    if not s:
        continue
    a = AUT.findall(t)
    nt = None
    if a:
        try: nt = float(a[-1][1])
        except ValueError: nt = None
    run, k = s[-1]
    m = f.stat().st_mtime
    key = (run, int(k))
    if key not in best or m > best[key][1]:
        best[key] = (nt, m, f.name)
rows = []
for d in sorted(C.iterdir()):
    if not d.is_dir() or not d.name.startswith("r2_") or not re.search(pat, d.name):
        continue
    ks = sorted(int(p.stem[-2:]) for p in d.glob("mcmc_results_k??.npz"))
    if not ks:
        rows.append((d.name, "", "", ""))
        continue
    nts = {k: best.get((d.name, k), (None,))[0] for k in ks}
    low = [k for k, v in nts.items() if v is None or v < 50]
    rows.append((d.name, ",".join(f"{k:02d}" for k in ks),
                 f"{min([v for v in nts.values() if v is not None], default=float('nan')):.0f}",
                 ("N/tau<50 or unknown: " + ",".join(f"k{k:02d}({'?' if nts[k] is None else round(nts[k])})" for k in low)) if low else "all >= 50"))
for r in rows:
    print(" | ".join(map(str, r)))
