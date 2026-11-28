#!/usr/bin/env python3
r"""
diskcut_pixelwise_report.py
============================
Posterior answer to "does the disk cut get rid of the excess?"  across the foreground grid. Reads the pixelwise MCMC results the
the cluster disk-cut scan produced (jobs/build_diskcut_scan.py in the
cluster_run_tree mini repo), one mcmc_results_k??.npz per
(parent, cut, profile, bin), and reports per (parent, profile):

  * posterior median and 16/84 of the halo coefficient in every run bin, as a
    ratio to the same parent's cut = 10 value (the published ROI), so 1.0 is
    "unchanged" and the deterministic scan's 0.68 at 1 deg has an error bar
  * the peak bin of the posterior-median halo spectrum (E^2 dN/dE proxy:
    theta_halo x template band flux is not needed for the peak because the
    template's spectral shape is flat by construction; the peak is the bin
    where theta_halo is largest, which is how the deterministic scan defined it)
  * d lnL from the DETERMINISTIC halo/no-halo pairs (global_systematics), the
    MCMC does not re-derive this

The low bins k00-k02 (1.5-4.3 GeV, 13 Oct 2026) need care: at the reference
cut the halo coefficient there is small and in several parents negative at
k00, so a ratio to it is meaningless. Ratio cells whose reference median is
not positive at >= MIN_REF_SIGMA are printed as n/a, and every (parent,
profile) also gets an absolute-coefficient table so those bins are still read.

Burn-in is detected from the logprob trace exactly as posterior_covariance.py
does (same detect_burnin, same defaults), so numbers are comparable.

Usage (repo root, fermi env):
    python3 Totani_reanalysis/systematics/diskcut_pixelwise_report.py
    python3 Totani_reanalysis/systematics/diskcut_pixelwise_report.py --results-dir Totani_reanalysis/mcmc/pixelwise_diskcut
Writes
    Totani_reanalysis/figures/diskcut/report/diskcut_pixelwise_report.md
    Totani_reanalysis/figures/diskcut/report/diskcut_pixelwise_ratio.pdf
    Totani_reanalysis/figures/diskcut/report/diskcut_pixelwise_spectrum.pdf
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REANALYSIS = HERE.parent
sys.path.insert(0, str(HERE))
from posterior_covariance import detect_burnin  # noqa: E402

ECTR_GEV = [1.51, 2.55, 4.31, 7.28, 12.29, 20.76, 35.06, 59.22, 100.02, 168.93, 285.33, 481.93, 814.00]
RUN_RE = re.compile(r"^(?P<parent>.+)_bcut(?P<cut>\d+)_(?P<prof>rho2|rho2p5)$")
LOW_BINS = (0, 1, 2)
MIN_REF_SIGMA = 2.0  # reference median must exceed this many half-widths for a ratio


def halo_index(labels):
    for i, l in enumerate(labels):
        if str(l).startswith("nfw_"):
            return i
    raise KeyError("no nfw_ label")


def posterior_halo(path, tol_sigma=10.0):
    d = np.load(path, allow_pickle=True)
    labels = [str(x) for x in d["labels"]]
    j = halo_index(labels)
    chain, logprob = np.asarray(d["chain"], float), np.asarray(d["logprob"], float)
    n_discard, _ = detect_burnin(logprob, tol_sigma=tol_sigma)
    s = chain[n_discard:, :, j].ravel()
    return np.percentile(s, [16, 50, 84]), int(d["energy_bin"]) if "energy_bin" in d.files else None


def det_dlnl(gs_dir, run, k):
    """2[lnL(halo) - lnL(nohalo)] from the deterministic scan, or nan."""
    parent_cut = run.rsplit("_", 1)[0]
    try:
        a = float(np.load(gs_dir / run / f"global_fit_k{k:02d}.npz", allow_pickle=True)["loglike_ml"])
        b = float(np.load(gs_dir / f"{parent_cut}_nohalo" / f"global_fit_k{k:02d}.npz", allow_pickle=True)["loglike_ml"])
        return 2.0 * (a - b)
    except Exception:
        return float("nan")


def px_dlnl(results_dir, run, k):
    """2[lnL(halo) - lnL(nohalo)] from the PIXELWISE MCMC pair, or nan.

    loglike_ml is the maximum-likelihood value the sampler recorded, so this is
    the like-for-like replacement for det_dlnl and carries no prior
    normalisation. The pixelwise no-halo arrays (15 Sep 2026 for k03-k06,
    later for k00-k02 and k07-k09) cover every cut, so anything missing
    returns nan and falls back.
    """
    parent_cut = run.rsplit("_", 1)[0]
    try:
        a = float(np.load(results_dir / run / f"mcmc_results_k{k:02d}.npz", allow_pickle=True)["loglike_ml"])
        b = float(np.load(results_dir / f"{parent_cut}_nohalo" / f"mcmc_results_k{k:02d}.npz", allow_pickle=True)["loglike_ml"])
        return 2.0 * (a - b)
    except Exception:
        return float("nan")


def dlnl_value(results_dir, gs_dir, run, k, source="auto"):
    """(value, "px" | "det" | "none") under the requested preference.

    Measured over all 1074 k03-k06 pairs the two agree to a median ratio of
    1.050, flat in cut, profile and bin (k00-k02: 1.048, 16-84 0.88-1.12;
    k07-k09: 1.03, 0.99-1.09; pairs with det > 25), so mixing them within one table shifts a
    deterministic entry by about 5% and does not distort any trend. The halo
    AMPLITUDE is a different matter entirely: there the deterministic path is
    1.5 to 2x wrong at low cuts, which is why the coefficient columns in this
    report have always been pixelwise.
    """
    if source in ("auto", "pixelwise"):
        v = px_dlnl(results_dir, run, k)
        if np.isfinite(v):
            return v, "px"
        if source == "pixelwise":
            return float("nan"), "none"
    if source in ("auto", "deterministic"):
        v = det_dlnl(gs_dir, run, k)
        if np.isfinite(v):
            return v, "det"
    return float("nan"), "none"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", type=Path, default=REANALYSIS / "mcmc" / "pixelwise_diskcut")
    ap.add_argument("--global-dir", type=Path, default=REANALYSIS / "mcmc" / "global_systematics")
    ap.add_argument("--outdir", type=Path, default=REANALYSIS / "figures" / "diskcut" / "report")
    ap.add_argument("--ref-cut", type=int, default=10,
                    help="cut whose posterior median normalises the ratio (10 = published ROI). "
                         "If that cut was not run, the largest run cut is used and said so.")
    ap.add_argument("--tol-sigma", type=float, default=10.0)
    ap.add_argument("--dlnl-source", choices=("auto", "pixelwise", "deterministic"),
                    default="auto",
                    help="auto (default) takes each bin from the pixelwise MCMC "
                         "pair and falls back to the deterministic scan. "
                         "deterministic reproduces the pre-15-Sep-2026 tables.")
    a = ap.parse_args(argv)

    runs = sorted(p for p in a.results_dir.glob("*_bcut*_rho2*") if p.is_dir())
    if not runs:
        raise SystemExit(f"no runs under {a.results_dir}")

    # data[(parent, prof)][cut][k] = (p16, p50, p84)
    data = defaultdict(lambda: defaultdict(dict))
    dlnl = defaultdict(lambda: defaultdict(dict))
    src_count = defaultdict(int)
    n_files = 0
    for r in runs:
        m = RUN_RE.match(r.name)
        if not m:
            continue
        parent, cut, prof = m["parent"], int(m["cut"]), m["prof"]
        for f in sorted(r.glob("mcmc_results_k*.npz")):
            k = int(re.search(r"k(\d\d)", f.name).group(1))
            try:
                pct, _ = posterior_halo(f, a.tol_sigma)
            except Exception as e:
                print(f"   skip {f}: {e}")
                continue
            data[(parent, prof)][cut][k] = pct
            v, src = dlnl_value(a.results_dir, a.global_dir, r.name, k, a.dlnl_source)
            dlnl[(parent, prof)][cut][k] = v
            src_count[src] += 1
            n_files += 1
    print(f"read {n_files} bins across {len(data)} (parent, profile) pairs")
    print("  dlnL provenance: " + ", ".join(f"{k} {v}" for k, v in sorted(src_count.items())))

    a.outdir.mkdir(parents=True, exist_ok=True)
    md = a.outdir / "diskcut_pixelwise_report.md"
    lines = ["# Disk-cut scan, pixelwise posteriors", "",
             "Halo coefficient posterior (median, 16-84) per bin as a ratio to the reference cut's median. "
             "`peak` is the bin with the largest posterior-median coefficient. `dlnL` is "
             "2[lnL(halo) - lnL(nohalo)] summed over the run bins, taken from the pixelwise "
             "MCMC pair where one exists and from the deterministic scan otherwise "
             f"(`--dlnl-source {a.dlnl_source}`; provenance counts are printed on the console).",
             "",
             "Note that dlnL and the coefficient answer different questions. Over all 1074 "
             "pairs the pixelwise and deterministic dlnL agree to a median ratio of 1.050, "
             "flat in cut, profile and bin. The halo coefficient does not: the deterministic "
             "path is 1.5 to 2x wrong at low cuts. Amplitude is what answers whether the "
             "feature survives a lower cut, and dlnL is not.", "",
             f"Ratio cells read n/a where the reference median is not positive at >= {MIN_REF_SIGMA:g} "
             "half-widths (mostly k00, where the halo coefficient at the reference cut is ~0 or "
             "negative); the absolute-coefficient table under each ratio table covers those bins. "
             "`dlnL` sums all run bins, `dlnL k00-02` is the part of it from the low bins, so "
             "`dlnL - dlnL k00-02` is comparable with reports that only ran k03 and up.", ""]
    summary_rows = []
    for (parent, prof) in sorted(data):
        cuts = sorted(data[(parent, prof)], reverse=True)
        ref = a.ref_cut if a.ref_cut in cuts else cuts[0]
        note = "" if ref == a.ref_cut else f" (reference cut {a.ref_cut} not run, using {ref})"
        ks = sorted(data[(parent, prof)][ref])
        hdr = "| cut | " + " | ".join(f"k{k:02d} {ECTR_GEV[k]:.1f} GeV" for k in ks)
        lines += [f"## {parent}, {prof}{note}", "", hdr + " | peak | dlnL | dlnL k00-02 |",
                  "|---|" + "---|" * (len(ks) + 3)]
        abs_lines = ["", "Absolute halo coefficient, median +- half 16-84 width:", "",
                     hdr + " |", "|---|" + "---|" * len(ks)]
        for cut in cuts:
            row = data[(parent, prof)][cut]
            cells, abs_cells, peak_k, peak_v = [], [], None, -np.inf
            for k in ks:
                if k not in row:
                    cells.append("--"); abs_cells.append("--"); continue
                p16, p50, p84 = row[k]
                abs_cells.append(f"{p50:+.3f} +- {(p84 - p16) / 2:.3f}")
                q16, r50, q84 = data[(parent, prof)][ref][k]
                if r50 > 0 and r50 >= MIN_REF_SIGMA * (q84 - q16) / 2:
                    cells.append(f"{p50 / r50:.2f} ({p16 / r50:.2f}-{p84 / r50:.2f})")
                else:
                    cells.append("n/a")
                if p50 > peak_v:
                    peak_v, peak_k = p50, k
            dl = np.nansum([dlnl[(parent, prof)][cut].get(k, np.nan) for k in row])
            dl_low = np.nansum([dlnl[(parent, prof)][cut].get(k, np.nan) for k in row if k in LOW_BINS])
            lines.append(f"| {cut} | " + " | ".join(cells) + f" | {ECTR_GEV[peak_k]:.1f} | {dl:.0f} | {dl_low:.0f} |")
            abs_lines.append(f"| {cut} | " + " | ".join(abs_cells) + " |")
            if 5 in row and 5 in data[(parent, prof)][ref]:
                summary_rows.append((parent, prof, cut, row[5][1] / data[(parent, prof)][ref][5][1],
                                     ECTR_GEV[peak_k],
                                     row[2][1] / row[5][1] if 2 in row else np.nan))
        lines += abs_lines + [""]

    # one-paragraph verdict at the top of the summary
    lines += ["## Summary at 20.8 GeV (k05)", "",
              "`k02/k05` is the posterior-median coefficient at 4.3 GeV over that at 20.8 GeV in the same "
              "fit: below 1 the halo spectrum still rises to 20 GeV, above 1 it has turned over.", "",
              "| parent | profile | cut | ratio to ref | peak GeV | k02/k05 |", "|---|---|---|---|---|---|"]
    for parent, prof, cut, ratio, peak, lo_hi in sorted(summary_rows):
        lines.append(f"| {parent} | {prof} | {cut} | {ratio:.2f} | {peak:.1f} | {lo_hi:.2f} |")
    md.write_text("\n".join(lines) + "\n")
    print("wrote", md)

    # figure: ratio at k05 vs cut, one line per parent, panel per profile
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        profs = sorted({p for _, p in data})
        fig, axes = plt.subplots(1, len(profs), figsize=(5.5 * len(profs), 4), squeeze=False)
        for ax, prof in zip(axes[0], profs):
            for (parent, pp) in sorted(data):
                if pp != prof or 5 not in next(iter(data[(parent, pp)].values())):
                    continue
                cuts = sorted(data[(parent, pp)])
                ref = a.ref_cut if a.ref_cut in cuts else max(cuts)
                r50 = data[(parent, pp)][ref][5][1]
                xs, ys, lo, hi = [], [], [], []
                for c in cuts:
                    if 5 in data[(parent, pp)][c]:
                        p16, p50, p84 = data[(parent, pp)][c][5]
                        xs.append(c); ys.append(p50 / r50); lo.append(p16 / r50); hi.append(p84 / r50)
                lw = 2.5 if parent == "baseline_rho2" else 1
                ax.plot(xs, ys, "-o", lw=lw, ms=3, label=parent.replace("_bubbles_reextracted", ""))
                ax.fill_between(xs, lo, hi, alpha=0.08)
            ax.axhline(1, color="k", lw=0.5)
            ax.set_xlabel("inner latitude cut |b|_min [deg]"); ax.set_ylabel("halo coefficient at 20.8 GeV / reference")
            ax.set_title(prof); ax.invert_xaxis(); ax.legend(fontsize=6, ncol=2)
        fig.tight_layout()
        pdf = a.outdir / "diskcut_pixelwise_ratio.pdf"
        fig.savefig(pdf); print("wrote", pdf)

        # figure: absolute halo-coefficient spectrum at a few cuts, baseline line
        # with 16-84 band, IEM spread (min-max of medians) as a lighter band
        show_cuts = [c for c in (9, 6, 3, 1) if any(c in data[key] for key in data)]
        fig, axes = plt.subplots(1, len(profs), figsize=(5.5 * len(profs), 4), squeeze=False)
        for ax, prof in zip(axes[0], profs):
            for i, c in enumerate(show_cuts):
                col = f"C{i}"
                base = data.get(("baseline_rho2", prof), {}).get(c, {})
                ks = sorted(base)
                if ks:
                    e = [ECTR_GEV[k] for k in ks]
                    ax.plot(e, [base[k][1] for k in ks], "-o", color=col, ms=3, lw=2, label=f"|b| > {c} deg")
                    ax.fill_between(e, [base[k][0] for k in ks], [base[k][2] for k in ks], color=col, alpha=0.25)
                iem = [data[key][c] for key in data if key[1] == prof and key[0] != "baseline_rho2" and c in data[key]]
                ks_i = sorted(set.intersection(*(set(r) for r in iem))) if iem else []
                if ks_i:
                    meds = np.array([[r[k][1] for k in ks_i] for r in iem])
                    ax.fill_between([ECTR_GEV[k] for k in ks_i], meds.min(0), meds.max(0), color=col, alpha=0.08)
            ax.axhline(0, color="k", lw=0.5)
            ax.set_xscale("log"); ax.set_xlabel("E [GeV]"); ax.set_ylabel("halo coefficient (posterior median)")
            ax.set_title(f"{prof}: baseline (line, 16-84), 14 IEMs (light band)"); ax.legend(fontsize=7)
        fig.tight_layout()
        pdf = a.outdir / "diskcut_pixelwise_spectrum.pdf"
        fig.savefig(pdf); print("wrote", pdf)
    except Exception as e:  # pragma: no cover
        print("figure skipped:", e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
