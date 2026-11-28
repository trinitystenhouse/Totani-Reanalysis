#!/usr/bin/env python3
r"""Per-variant halo spectra across the inner-latitude cut scan, PIXELWISE MCMC.

The pixelwise counterpart of make_diskcut_likelihood_panels.py. One panel per
foreground variant; within a panel

    y            halo E^2 dN/dE at the poles, posterior median with 16-84 bars
    x            energy, over every bin the scan ran (k00-k09, 1.5-169 GeV
                 since the 13 Oct 2026 low-bin runs; the 30 Sep version was k03-k09)
    colour       inner latitude cut, |b| >= 1 ... 9 deg
    reference    the PUBLISHED pixelwise |b| >= 10 baseline for the same profile
                 (fig6 rho^2, fig5 rho^2.5), line plus 16-84 band, in every panel

One figure PER PROFILE, not one figure with both. Drawn together on a shared
axis the rho^2.5 family sat at a third of the rho^2 amplitude and its nine cuts
were squeezed into the bottom quarter of every panel, unreadable. Split, each
profile gets the full panel height and its own y range, and the marker-fill
encoding that distinguished the two is no longer needed.

Paper figure by default (--style paper, FULL_W). The y axis is SHARED within a
figure, so a single rotated label at the left edge serves all fifteen panels
and the inner tick labels go, which is what buys the space back.

Why this figure and not the likelihood one
-------------------------------------------
The likelihood panels need a no-halo fit at every (variant, cut). The pixelwise
scan has none yet, and the deterministic no-halo fits CANNOT stand in: for the
same halo fit, pixelwise minus deterministic lnL has a median of -4991 over the
1074 run bins (range -8270 to +4052) -- the two runs differ in pixel set and
constant terms. A mixed-method dlnL would carry a ~5000 offset under a signal
of a few hundred. make_diskcut_likelihood_panels.py --fitroot
mcmc/pixelwise_diskcut produces the pixelwise dlnL version once those no-halo
fits exist.

Inputs, verified rather than assumed
------------------------------------
* mcmc/pixelwise_diskcut/<parent>_bcut<cut>_<rho2|rho2p5>/mcmc_results_k??.npz:
  15 parents x cuts 1-9 x 2 profiles = 270 runs, bins k03-k06. Four runs are
  short a bin; they plot with a gap and are listed on stdout.
* The published pixelwise baseline fits (pixelwise_mcmc_results_fig6 for rho^2,
  fig5 for rho^2.5) carry the IDENTICAL template list and halo template as the
  scan runs, so they are a valid |b| >= 10 reference and share its conversion.
* Flux: E^2 dN/dE = theta_halo x iso_target_e2, read per file, exactly as
  core/totani_data_loader.load_halo_spectrum converts. No external factor.
* Percentiles come from the CHAIN after burn-in removal with
  posterior_covariance.detect_burnin (same defaults as diskcut_pixelwise_report
  .py), not from the stored f_p16/f_p84, which are taken over the untrimmed
  chain. The detector flags 8 of 1074 files at > 25% burn-in; their trimmed
  medians agree with the stored ones to < 0.3%, so it is being conservative,
  but the files are listed on stdout.

Read-only: writes one figure, touches no results file.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent          # Totani_reanalysis/figures
_REAN = _HERE.parent                             # Totani_reanalysis
sys.path.insert(0, str(_REAN.parent))
sys.path.insert(0, str(_REAN / "systematics"))
from helpers.plot_style import (  # noqa: E402
    add_style_argument,
    apply_plot_style,
    current_savefig_kwargs,
    get_cmap_colors,
    normalise_plot_style,
    scaled_figsize,
    style_sizing,
    theme_ink,
)
from posterior_covariance import detect_burnin  # noqa: E402

SCAN = _REAN / "mcmc" / "pixelwise_diskcut"
PUBLISHED = {"rho2": _REAN / "mcmc/fit_results/pixelwise_mcmc/pixelwise_mcmc_results_fig6",
             "rho2p5": _REAN / "mcmc/fit_results/pixelwise_mcmc/pixelwise_mcmc_results_fig5"}
STEM = "f_diskcut_pixelwise_panels"   # + _rho2 / _rho2p5

PROFILES = ("rho2", "rho2p5")
PROF_LABEL = {"rho2": r"NFW $\rho^{2}$", "rho2p5": r"NFW $\rho^{2.5}$"}
HALO_BAND = (10.0, 40.0)
RUN_RE = re.compile(r"^(?P<parent>.+)_bcut(?P<cut>\d+)_(?P<prof>rho2|rho2p5)$")
BASE = "baseline_rho2"
BURN_FLAG = 0.25

FULL_W, PRINT_H = 7.05, 8.0
DPI = 200
SRC = {"sl": "Lorimer", "ss": "SNR", "sy": "Yusifov", "so": "OB stars"}


def pretty(parent: str) -> str:
    if parent == BASE:
        return "baseline"
    m = re.match(r"iem_(s[lsyo])_z(\d+)(.*)_bubbles_reextracted$", parent)
    if not m:
        return parent
    bits = [f"{SRC.get(m.group(1), m.group(1))}, $z_h$={m.group(2)}"]
    extra = m.group(3)
    if "r20" in extra:
        bits.append("R=20")
    if "tinf" in extra:
        bits.append(r"$T_S$=$10^5$")
    if "c5" in extra:
        bits.append("E(B$-$V)=5")
    return ", ".join(bits)


def posterior_flux(path: Path):
    """(E_GeV, p16, p50, p84) of the halo E^2 dN/dE, burn-in trimmed, + burn frac."""
    z = np.load(path, allow_pickle=True)
    labels = [str(x) for x in z["labels"]]
    j = next(i for i, l in enumerate(labels) if l.startswith("nfw"))
    logprob = np.asarray(z["logprob"], float)
    n_discard, _ = detect_burnin(logprob)
    theta = np.asarray(z["chain"], float)[n_discard:, :, j].ravel()
    e2 = float(np.asarray(z["iso_target_e2"]).ravel()[0])
    p16, p50, p84 = np.percentile(theta, [16, 50, 84]) * e2
    return float(z["Ectr_mev"]) / 1e3, p16, p50, p84, n_discard / logprob.shape[0], labels


def collect():
    data, burn_flags, labels_seen = {}, [], {}
    for run in sorted(p for p in SCAN.iterdir() if p.is_dir()):
        m = RUN_RE.match(run.name)
        if not m:
            continue
        rows = []
        for f in sorted(run.glob("mcmc_results_k*.npz")):
            E, lo, mid, hi, burn, labs = posterior_flux(f)
            rows.append((E, lo, mid, hi))
            # Keyed by PARENT as well as profile. The grid variants carry their
            # own gas/ICS template labels, so a list keyed on profile alone held
            # whichever variant was read last and the baseline-reference check
            # compared the published baseline against a grid model's templates.
            labels_seen[(m["parent"], m["prof"])] = labs
            if burn > BURN_FLAG:
                burn_flags.append((burn, run.name, f.name))
        if rows:
            data.setdefault(m["parent"], {})[(int(m["cut"]), m["prof"])] = np.array(sorted(rows))
    return data, burn_flags, labels_seen


def published_reference(prof: str, labels_scan):
    d = PUBLISHED[prof]
    rows = []
    for f in sorted(d.glob("mcmc_results_k*.npz")):
        E, lo, mid, hi, _burn, labs = posterior_flux(f)
        if labels_scan is not None and labs != labels_scan:
            raise SystemExit(f"{d.name} template list differs from the scan runs; "
                             "it is not a valid |b|>=10 reference")
        rows.append((E, lo, mid, hi))
    return np.array(sorted(rows))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_style_argument(ap, default="paper")
    ap.add_argument("--profile", choices=("rho2", "rho2p5", "both"), default="both")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    style = normalise_plot_style(args.style, default="paper")

    data, burn_flags, labels_seen = collect()
    if not data:
        raise SystemExit(f"no pixelwise disk-cut runs under {SCAN}")
    parents = sorted(data, key=lambda p: (p != BASE, p))
    cuts = sorted({c for p in data for (c, _) in data[p]})

    runs = sum(len(v) for v in data.values())
    nbins = {len(a) for p in data for a in data[p].values()}
    short = [(p, c, pr, len(a)) for p in data for (c, pr), a in data[p].items()
             if len(a) < max(nbins)]
    print(f"parents {len(parents)}  cuts {cuts}  runs {runs}  bins/run {sorted(nbins)}")
    if short:
        print(f"runs short of bins ({len(short)}):")
        for s_ in short:
            print(f"   {s_[0]} bcut{s_[1]} {s_[2]}  ({s_[3]} bins)")
    if burn_flags:
        print(f"burn-in > {BURN_FLAG:.0%} of chain ({len(burn_flags)} files):")
        for b, r, f in sorted(burn_flags, reverse=True):
            print(f"   {b:.2f}  {r} {f}")

    profiles = PROFILES if args.profile == "both" else (args.profile,)
    for prof in profiles:
        if (BASE, prof) not in labels_seen:
            print(f"skip {prof}: no {BASE} runs to validate the reference against")
            continue
        ref = published_reference(prof, labels_seen[(BASE, prof)])
        print(f"{prof}: reference {PUBLISHED[prof].name} (template list identical: yes)")
        _draw(style, prof, data, parents, cuts, ref, args.out_dir)


def _draw(style, prof, data, parents, cuts, ref, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    apply_plot_style(style, cmap_name="plasma")
    _fs = style_sizing(style)["fontsize"]
    colour = dict(zip(sorted(cuts), get_cmap_colors(cmap_name="plasma", n=len(cuts),
                                                    start=0.08, end=0.92)))
    accent = plt.get_cmap("plasma")(0.5)
    ref_ink = theme_ink("0.35")

    series = {p: {c: data[p][(c, prof)] for c in cuts if (c, prof) in data[p]}
              for p in parents}
    Emin = min(a[:, 0].min() for p in series for a in series[p].values())
    Emax = max(a[:, 0].max() for p in series for a in series[p].values())
    rsel = (ref[:, 0] >= Emin * 0.9) & (ref[:, 0] <= Emax * 1.1)

    # One y range for the whole figure, from this profile's data AND its
    # reference band, with headroom above for the panel labels (the reference
    # peaks at 20.8 GeV in the upper right, where the labels sit).
    ymax = max(max(a[:, 3].max() for a in series[p].values()) for p in series)
    ymax = max(ymax, ref[rsel, 3].max())
    # The floor follows the data: at 1.5 GeV the halo coefficient is negative
    # at high cuts (and in the published reference), and a floor at 0 hid it.
    ymin = min(min(a[:, 1].min() for a in series[p].values()) for p in series)
    ymin = min(0.0, ymin, ref[rsel, 1].min())
    ylim = (ymin - 0.05 * (ymax - ymin) if ymin < 0 else 0.0, ymax * 1.26)

    ncol = 3
    nrow = int(np.ceil(len(parents) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=scaled_figsize(FULL_W, PRINT_H),
                             sharex=True, sharey=True)
    fig.set_layout_engine("none")       # trinity style sets autolayout
    axes = np.atleast_1d(axes).reshape(-1)
    _bc, _ba = ((theme_ink("0.15"), 0.30) if style != "paper"
                else (theme_ink("0.85"), 0.35))

    for ax, parent in zip(axes, parents):
        ax.axvspan(*HALO_BAND, color=_bc, alpha=_ba, lw=0, zorder=0)
        ax.fill_between(ref[rsel, 0], ref[rsel, 1], ref[rsel, 3],
                        color=theme_ink("0.55"), alpha=0.22, lw=0, zorder=1.5)
        ax.plot(ref[rsel, 0], ref[rsel, 2], "-", color=ref_ink, lw=1.2, zorder=2)
        for c in sorted(cuts):
            a = series[parent].get(c)
            if a is None:
                continue
            ax.errorbar(a[:, 0], a[:, 2], yerr=[a[:, 2] - a[:, 1], a[:, 3] - a[:, 2]],
                        ls="-", lw=0.9, marker="o", ms=2.8, color=colour[c],
                        ecolor=colour[c], elinewidth=0.6, capsize=0,
                        mfc=colour[c], mec=colour[c], mew=0.6, zorder=4)
        ax.set_xscale("log")
        ax.set_xlim(Emin * 0.82, Emax * 1.22)
        ax.set_ylim(*ylim)
        if ylim[0] < 0:
            ax.axhline(0.0, color=theme_ink("0.4"), lw=0.6, zorder=1)
        ax.grid(alpha=0.13, which="both")
        ax.set_axisbelow(True)
        ax.tick_params(direction="in", which="both", top=True, right=True)
        is_base = parent == BASE
        ax.text(0.96, 0.93, pretty(parent), transform=ax.transAxes, ha="right",
                va="top", fontsize=_fs - 2.5, zorder=8,
                color=accent if is_base else None,
                fontweight="bold" if is_base else "normal")
        if is_base:
            for side in ax.spines.values():
                side.set_color(accent)
                side.set_linewidth(1.4)
    for ax in axes[len(parents):]:
        ax.set_visible(False)

    ticks = [t for t in (2.0, 5.0, 10.0, 20.0, 50.0, 100.0) if Emin * 0.82 <= t <= Emax * 1.22]
    for ax in axes[:len(parents)]:
        ax.xaxis.set_major_locator(mticker.FixedLocator(ticks))
        ax.xaxis.set_major_formatter(mticker.FixedFormatter([f"{t:g}" for t in ticks]))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _p: f"{v*1e5:g}"))
    for i, ax in enumerate(axes[:len(parents)]):
        if i >= len(parents) - ncol:
            ax.set_xlabel(r"$E$ [GeV]")

    left = 0.085
    handles = [Line2D([0], [0], color=ref_ink, lw=0.9, marker="o", ms=2.8, mfc=ref_ink),
               Line2D([0], [0], color=ref_ink, lw=1.2),
               Patch(facecolor=theme_ink("0.55"), alpha=0.22, lw=0)]
    labels = [f"{PROF_LABEL[prof]}, pixelwise, by cut",
              r"baseline, $|b|\geq10\degree$ (published)", "its 16$-$84% band"]
    leg = fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(left, 0.004),
                     ncol=1, frameon=True, fontsize=_fs - 1.5, handlelength=2.2,
                     borderpad=0.35, labelspacing=0.25)
    leg.get_frame().set_edgecolor(theme_ink("0.7"))
    leg.get_frame().set_facecolor(theme_ink("white"))

    corder = sorted(cuts)
    cax = fig.add_axes([0.60, 0.035, 0.39, 0.013])
    cax.imshow(np.arange(len(corder))[None, :], aspect="auto", interpolation="nearest",
               cmap=ListedColormap([colour[c] for c in corder]))
    cax.set_yticks([])
    cax.set_xticks(np.arange(len(corder)))
    cax.set_xticklabels([str(c) for c in corder], fontsize=_fs - 2.0)
    cax.set_xlabel(r"inner latitude cut, $|b|\geq$ [deg]", fontsize=_fs - 1.5)
    cax.tick_params(length=0)
    for side in cax.spines.values():
        side.set_color(theme_ink("0.4"))

    # Bottom margin MEASURED from the legend, not a fixed fraction. The legend
    # is set in points, so the strip it needs changes with the style: at a
    # fixed bottom=0.11 it sat on the bottom-left panel's "E [GeV]" in paper
    # and on its tick labels too in conference. Reserve the legend's real
    # height plus room for one row of tick labels and the x-axis label.
    fig.canvas.draw()
    fig_h_px = fig.get_figheight() * fig.dpi
    key_top = max(leg.get_window_extent().y1, cax.get_window_extent().y1) / fig_h_px
    label_room = 3.1 * _fs / 72.0 / fig.get_figheight()
    bottom = key_top + label_room
    fig.subplots_adjust(left=left, right=0.99, top=0.99, bottom=bottom,
                        wspace=0.05, hspace=0.05)
    # ONE y label for all fifteen panels, centred on the grid: the axis is
    # shared, so a per-panel label would say the same thing fifteen times.
    fig.text(0.012, 0.5 * (bottom + 0.99),
             r"$E^2\,dN/dE$ at the poles [$10^{-5}$ MeV cm$^{-2}$ s$^{-1}$ sr$^{-1}$]",
             rotation=90, ha="left", va="center")

    stem = f"{STEM}_{prof}"
    outdir = out_dir or (_REAN / "figures" / "diskcut" /
                         ("conference" if style != "paper" else "paper"))
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{stem}.{ext}", dpi=DPI, **current_savefig_kwargs())
    got = [t.get_text() for t in cax.get_xticklabels() if t.get_text()]
    assert got == [str(c) for c in corder], f"key labels {got} != cuts {corder}"
    plt.close(fig)
    w, h = scaled_figsize(FULL_W, PRINT_H)
    print(f"   style {style}: wrote {outdir / stem}.png / .pdf  ({w:.2f} x {h:.2f} in)")


if __name__ == "__main__":
    main()
