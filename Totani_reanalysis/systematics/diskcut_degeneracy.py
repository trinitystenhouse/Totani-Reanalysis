#!/usr/bin/env python3
r"""Does lowering the latitude cut destroy the halo, or just make it degenerate?

THE QUESTION
------------
Totani used |b| >= 10 deg precisely because the inner latitudes are where the
diffuse model is least trustworthy. Our pixelwise disk-cut scan shows the halo
coefficient at 20.8 GeV falling to ~0.44 of its |b|>=9 value by |b|>=1 (rho^2)
and ~0.21 (rho^2.5). Two readings of that are observationally different:

  (A) the halo is not there, and the high-latitude fit was picking up
      something the inner-latitude data contradict; or
  (B) the halo is there, but at low cut it becomes degenerate with templates
      whose own mismodelling is worst in the inner Galaxy, so the fit splits
      the same flux differently without the total changing.

(A) and (B) make different predictions about the POSTERIOR, not just the
median, and that is what this script tests.

WHAT SEPARATES THEM
-------------------
Under (B) three things happen together as the cut drops:

  1. r(halo, ICS) and r(halo, bubbles) grow in magnitude. The halo is not
     independently measurable any more.
  2. The halo's fractional uncertainty grows. A degenerate direction is a
     poorly constrained one.
  3. The competitor's coefficient RISES as the halo's falls, and the sum of
     the two is closer to conserved than either part.

Under (A) the halo falls while the competitors stay put, the correlations do
NOT grow, and the halo's error bar stays tight. A tight posterior on a small
number is a measurement of absence. A loose posterior on a small number is a
loss of information.

Point 3 is the sharpest and the most easily overstated. Template coefficients
are normalisations of differently shaped templates, so "halo + ICS" is not a
physical flux sum and its conservation is suggestive, not probative. It is
reported here as a ratio to its own cut-9 value so the reader can see whether
the total moves less than the parts, and nothing stronger is claimed.

METHOD
------
Per (parent, cut, profile, bin): burn-in detected from the logprob trace with
the same detect_burnin as posterior_covariance.py, so these numbers are
comparable with the ones in Sec. III E. Correlations are Pearson over the
flattened post-burn-in chain.

Usage
-----
    python3 systematics/diskcut_degeneracy.py
    python3 systematics/diskcut_degeneracy.py --bin 5 --profile rho2
    python3 systematics/diskcut_degeneracy.py --parents baseline_rho2 iem_so_z6_bubbles_reextracted
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REAN = HERE.parent
sys.path.insert(0, str(HERE))
from posterior_covariance import detect_burnin  # noqa: E402

ECTR = [1.51, 2.55, 4.31, 7.28, 12.29, 20.76, 35.06, 59.22,
        100.02, 168.93, 285.33, 481.93, 814.00]
RUN_RE = re.compile(r"^(?P<parent>.+)_bcut(?P<cut>\d+)_(?P<prof>rho2|rho2p5)$")

# Short names, matching posterior_covariance.py so the two reports read alike.
SHORT = {"gas_psf": "gas", "gas": "gas", "iso": "iso", "ps": "PS",
         "loopA_psf": "LoopA", "loopA": "LoopA", "loopB_psf": "LoopB",
         "loopB": "LoopB", "ics_psf": "ICS", "ics": "ICS",
         "fb_pos": "bub+", "fb_neg": "bub-"}
# The templates the halo could plausibly trade flux with: smooth and centrally
# concentrated. PS and the Loop I pair are neither, and are reported only in
# the summed-square figure.
COMPETITORS = ("ICS", "bub+", "gas", "iso")


def short(lab):
    lab = str(lab)
    return "halo" if lab.startswith("nfw_") else SHORT.get(lab, lab)


def load(run_dir, k):
    f = run_dir / f"mcmc_results_k{k:02d}.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=True)
    if "chain" not in z.files or "logprob" not in z.files:
        return None
    chain, lp = np.asarray(z["chain"], float), np.asarray(z["logprob"], float)
    nb = detect_burnin(lp)[0]   # returns (n_discard, diagnostics)
    c = chain[nb:]
    if c.shape[0] < 20:
        return None
    names = [short(l) for l in z["labels"]]
    flat = c.reshape(-1, c.shape[-1])
    return names, flat


def stats(names, flat):
    """Correlation matrix, medians and fractional widths for one fit."""
    if "halo" not in names:
        return None
    h = names.index("halo")
    sd = flat.std(axis=0)
    ok = sd > 0
    corr = np.full((len(names), len(names)), np.nan)
    if ok.sum() > 1:
        sub = np.corrcoef(flat[:, ok], rowvar=False)
        idx = np.where(ok)[0]
        for a, ia in enumerate(idx):
            for b, ib in enumerate(idx):
                corr[ia, ib] = sub[a, b]
    med = np.median(flat, axis=0)
    p16, p84 = np.percentile(flat, [16, 84], axis=0)
    frac = np.where(np.abs(med) > 0, (p84 - p16) / 2.0 / np.abs(med), np.nan)
    r = corr[h]
    others = [i for i in range(len(names)) if i != h]
    sumsq = float(np.nansum(r[others] ** 2))
    return dict(names=names, corr=corr, med=med, frac=frac, halo=h,
                r=r, sumsq=sumsq)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", type=Path,
                   default=REAN / "mcmc" / "pixelwise_diskcut")
    p.add_argument("--out", type=Path,
                   default=REAN / "figures" / "diskcut" / "report" / "diskcut_degeneracy.md")
    p.add_argument("--bin", type=int, default=5, help="energy bin, default 5 (20.8 GeV)")
    p.add_argument("--profile", default="rho2", choices=("rho2", "rho2p5"))
    p.add_argument("--parents", nargs="+", default=None)
    p.add_argument("--ref-cut", type=int, default=9)
    a = p.parse_args(argv)

    runs = {}
    for d in sorted(a.results_dir.iterdir()):
        m = RUN_RE.match(d.name)
        if not m or m.group("prof") != a.profile:
            continue
        if a.parents and m.group("parent") not in a.parents:
            continue
        runs.setdefault(m.group("parent"), {})[int(m.group("cut"))] = d

    L = [f"# Halo degeneracy against the inner latitude cut",
         "",
         f"Bin k{a.bin:02d} ({ECTR[a.bin]:.1f} GeV), profile {a.profile}, "
         f"pixelwise posteriors, burn-in detected from the logprob trace.",
         "",
         "`sum r^2` is the summed squared correlation of the halo with every other "
         "template, the same quantity Sec. III E reports as 0.397 at the peak bin of "
         "the published fit. A value approaching 1 means the halo normalisation is "
         "almost entirely determined by the other components.",
         "",
         "`halo` and `ICS` columns are posterior medians as a ratio to this parent's "
         f"cut {a.ref_cut} value. `h+I` is the same ratio for their sum, which is NOT "
         "a physical flux sum (the templates have different shapes) and is shown only "
         "to indicate whether the total moves less than the parts.",
         ""]

    agg = {}
    for parent in sorted(runs):
        cuts = sorted(runs[parent], reverse=True)
        ref = a.ref_cut if a.ref_cut in cuts else max(cuts)
        base = load(runs[parent][ref], a.bin)
        if base is None:
            continue
        bs = stats(*base)
        if bs is None:
            continue
        names = bs["names"]
        ic = names.index("ICS") if "ICS" in names else None
        h0 = bs["med"][bs["halo"]]
        i0 = bs["med"][ic] if ic is not None else np.nan

        L += [f"## {parent}", "",
              "| cut | halo | ICS | h+I | " +
              " | ".join(f"r(halo,{c})" for c in COMPETITORS) +
              " | sum r^2 | halo frac |",
              "|---|---|---|---|" + "---|" * (len(COMPETITORS) + 2)]
        for cut in cuts:
            got = load(runs[parent][cut], a.bin)
            if got is None:
                L.append(f"| {cut} | -- | | | | | | | | |")
                continue
            s = stats(*got)
            if s is None:
                continue
            hm = s["med"][s["halo"]]
            im = s["med"][ic] if ic is not None else np.nan
            tot = (hm + im) / (h0 + i0) if ic is not None else np.nan
            cells = []
            for c in COMPETITORS:
                cells.append(f"{s['r'][names.index(c)]:+.2f}" if c in names else "--")
            L.append(f"| {cut} | {hm/h0:.2f} | {im/i0:.2f} | {tot:.2f} | "
                     + " | ".join(cells)
                     + f" | {s['sumsq']:.3f} | {s['frac'][s['halo']]:.3f} |")
            agg.setdefault(cut, []).append(
                (s["r"][names.index("ICS")] if "ICS" in names else np.nan,
                 s["sumsq"], s["frac"][s["halo"]], hm / h0,
                 im / i0 if ic is not None else np.nan))
        L.append("")

    if agg:
        L += ["## Across all parents", "",
              "| cut | median r(halo,ICS) | median sum r^2 | median halo frac | "
              "median halo | median ICS |", "|---|---|---|---|---|---|"]
        for cut in sorted(agg, reverse=True):
            v = np.array(agg[cut], float)
            L.append(f"| {cut} | {np.nanmedian(v[:,0]):+.2f} | {np.nanmedian(v[:,1]):.3f} "
                     f"| {np.nanmedian(v[:,2]):.3f} | {np.nanmedian(v[:,3]):.2f} "
                     f"| {np.nanmedian(v[:,4]):.2f} |")
        L.append("")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L[-16:]))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
