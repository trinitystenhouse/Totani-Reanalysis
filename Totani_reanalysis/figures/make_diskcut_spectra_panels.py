#!/usr/bin/env python3
r"""Per-variant halo SPECTRA panels across the inner-latitude cut scan.

The spectra counterpart of make_diskcut_likelihood_panels.py, built to the same
construction. One panel per foreground variant; within a panel

    y            halo E^2 dN/dE at the poles, posterior median with 16-84 bars
    x            energy, over every bin the scan ran (k00-k09, 1.5-169 GeV
                 since the 13 Oct 2026 low-bin runs)
    colour       the inner latitude cut, |b| >= 1 ... 9 deg
    reference    the baseline's own envelope over all cuts, the published
                 |b| >= 10 pixelwise fit, and the disk-INCLUDED |b| >= 0 fit,
                 all drawn into EVERY panel

ONE FIGURE PER PROFILE. rho^2 and rho^2.5 get separate 15-panel figures
(_rho2, _rho2p5), so each family has every panel to itself. --overlay draws
them together in one figure with the f9 filled/open encoding instead.

Two choices differ from the likelihood figure, each because the data says so
---------------------------------------------------------------------------
1. SHARED y, not per-panel autoscale. The likelihood panels use sharey=False
   because their amplitudes span ~12x (OB stars reaches 2047 where the baseline
   reaches 177) and a shared axis flattened the quiet panels. Here, within one
   profile, the peak flux varies by only 1.1x across the fifteen variants
   (rho^2: 3.55 to 3.93e-5), so free autoscale would blow 10% differences up
   into panels that look unrelated. Measured, not assumed; --free-y overrides.

   The range is NOT shared between the two profile figures. Shared, the whole
   rho^2.5 family sat in the bottom quarter of every panel, since it runs at
   0.28-0.30 of the rho^2 flux -- the very compression the split avoids.

2. The y range is data-driven rather than anchored at zero, but it never dips
   below zero: the flux is positive (lowest p16 is 0.21e-5), so a negative
   stretch of axis would be empty and misleading.

On the rho^2.5 amplitude
------------------------
make_diskcut_pixelwise_panels.py splits the profiles too, its docstring citing
rho^2.5 sitting at "a third of the rho^2 amplitude". Measured over the halo
parameter of all 1074 run bins, that is exactly right: the ratio of median flux,
rho^2.5 over rho^2, is 0.28-0.30 for every one of the fifteen parents (rho^2
spans 1.41-3.93e-5, rho^2.5 spans 0.23-1.36e-5).

Read the stored f_p16/f_p50/f_p84 with a bare .ravel()[0] and you get 1.00-1.03
instead, because element 0 is the FIRST template, not the halo. That is the
wrong parameter and it briefly produced the opposite conclusion here. Take the
percentile at the index whose label starts with "nfw", which is what
pix.posterior_flux does and why this script imports it rather than re-reading
the files.

--overlay nudges the families by 1.8% in log E so the filled/open markers stay
separable where they cross. That is a per-PROFILE nudge, not the per-cut dodge
tried earlier, which sheared each cut off its own energy and drew diagonal
streaks.

The |b| >= 0 (disk-included) reference
-------------------------------------
The pixelwise scan runs cuts 1-9 only; it has no cut-0 fit, so |b| >= 0 cannot
be drawn as a tenth coloured curve. It IS available as a baseline fit, though:
pixelwise_fig6_w_disk / fig5_w_disk set include_disk=True, which leaves
--exclude-disk off, so base_pixelwise.json's disk_cut=10 is never applied
(run_global_fit.py gates the |b| mask on args.exclude_disk) and the ROI runs
down to |b|=0. write_diskcut_scan_configs.py:96 records the same equivalence
for the scan's own cut 0. Their template lists are identical to the scan runs,
checked here, so they are valid references and share the flux conversion.

It is drawn DOTTED, in every panel, so it stays distinct from the |b| >= 10
line whichever style that takes (solid for rho^2, dashed for rho^2.5). It is a
BASELINE fit, not one per variant, which is why it is a reference curve rather
than fifteen. The same curve cannot be added to the dlnL panels: that needs a
no-halo fit at the same cut, and no disk-included pixelwise no-halo run exists.

Flux conversion, burn-in trimming and the published-reference template guard are
IMPORTED from make_diskcut_pixelwise_panels rather than restated, so this figure
cannot drift from the accepted one. Read-only: runs no fits, touches no results
file.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent          # Totani_reanalysis/figures
_REAN = _HERE.parent                             # Totani_reanalysis
sys.path.insert(0, str(_REAN.parent))
sys.path.insert(0, str(_HERE))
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
# The data layer -- posterior_flux (chain, burn-in trimmed, x iso_target_e2),
# collect, published_reference with its template-list guard, and pretty().
import make_diskcut_pixelwise_panels as pix  # noqa: E402

STEM = "f_diskcut_pixelwise_spectra_panels"
# The disk-INCLUDED |b| >= 0 pixelwise fits. fig6 is rho^2 and fig5 rho^2.5,
# the same mapping pix.PUBLISHED uses for the |b| >= 10 pair.
_PIXW = _REAN / "mcmc" / "fit_results" / "pixelwise_mcmc"
W_DISK = {"rho2": _PIXW / "pixelwise_mcmc_results_fig6_w_disk",
          "rho2p5": _PIXW / "pixelwise_mcmc_results_fig5_w_disk"}
FULL_W, PRINT_H = 7.05, 8.6
DPI = 200
NUDGE = 0.018            # fractional shift in E, --overlay only


def _baseline_envelope(data, profiles):
    """(E, lo, hi) spanning every baseline cut of these profiles, per bin."""
    acc = {}
    for (_c, prof), a in data[pix.BASE].items():
        if prof not in profiles:
            continue
        for E, lo, _mid, hi in a:
            e = acc.setdefault(round(float(E), 6), [np.inf, -np.inf])
            e[0] = min(e[0], float(lo))
            e[1] = max(e[1], float(hi))
    if not acc:
        return None, None, None
    E = np.array(sorted(acc))
    return E, np.array([acc[k][0] for k in E]), np.array([acc[k][1] for k in E])


def _w_disk_reference(prof, labels_scan):
    """(E, p16, p50, p84) rows for the disk-included |b| >= 0 baseline fit."""
    d = W_DISK[prof]
    if not d.is_dir():
        raise SystemExit(f"no disk-included |b|>=0 run at {d}")
    rows = []
    for f in sorted(d.glob("mcmc_results_k*.npz")):
        E, lo, mid, hi, _burn, labs = pix.posterior_flux(f)
        # Same guard the |b|>=10 reference gets: a different template list
        # would mean a different model, not a different cut.
        if labels_scan is not None and labs != labels_scan:
            raise SystemExit(f"{d.name} template list differs from the scan "
                             "runs; it is not a valid |b|>=0 reference")
        rows.append((E, lo, mid, hi))
    if not rows:
        raise SystemExit(f"no mcmc_results_k*.npz under {d}")
    return np.array(sorted(rows))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_style_argument(ap, default="paper")
    ap.add_argument("--profile", choices=("both", "rho2", "rho2p5"), default="both",
                    help="'both' (default) writes ONE FIGURE PER PROFILE; name "
                         "one to write only that figure.")
    ap.add_argument("--overlay", action="store_true",
                    help="draw both families in a single figure with the f9 "
                         "filled/open encoding, instead of one figure each.")
    ap.add_argument("--free-y", action="store_true",
                    help="per-panel autoscale. Off by default: the peak flux "
                         "spans only a factor 1.2 across variants, so a free "
                         "axis magnifies 20%% differences into unrelated panels.")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    style = normalise_plot_style(args.style, default="paper")

    data, burn_flags, labels_seen = pix.collect()
    if not data:
        raise SystemExit(f"no pixelwise disk-cut runs under {pix.SCAN}")
    profiles = pix.PROFILES if args.profile == "both" else (args.profile,)
    parents = sorted(data, key=lambda p: (p != pix.BASE, p))
    cuts = sorted({c for p in data for (c, pr) in data[p] if pr in profiles})

    refs, wrefs = {}, {}
    for prof in profiles:
        if (pix.BASE, prof) not in labels_seen:
            raise SystemExit(f"no {pix.BASE} {prof} runs to validate the reference")
        refs[prof] = pix.published_reference(prof, labels_seen[(pix.BASE, prof)])
        wrefs[prof] = _w_disk_reference(prof, labels_seen[(pix.BASE, prof)])
        print(f"{prof}: |b|>=10 reference {pix.PUBLISHED[prof].name} "
              f"(template list identical: yes)")
        print(f"{prof}: |b|>= 0 reference {W_DISK[prof].name} "
              f"(template list identical: yes)")

    n_curve = sum(1 for p in parents for (c, pr) in data[p] if pr in profiles)
    print(f"parents               : {len(parents)}")
    print(f"cuts                  : {cuts}")
    print(f"profiles              : {list(profiles)}")
    print(f"curves (parent,cut,profile): {n_curve} of "
          f"{len(parents)*len(cuts)*len(profiles)}")
    if burn_flags:
        print(f"burn-in > {pix.BURN_FLAG:.0%} of chain ({len(burn_flags)} files)")

    if args.overlay:
        _draw(style, args, data, parents, cuts, profiles, refs, wrefs)
    else:
        for prof in profiles:
            _draw(style, args, data, parents, cuts, (prof,), refs, wrefs)


def _energy_span(data, parents, profiles):
    vals = [a[:, 0] for p in parents for (c, pr), a in data[p].items()
            if pr in profiles]
    return min(v.min() for v in vals), max(v.max() for v in vals)


def _profile_ylim(data, parents, profiles, refs, wrefs):
    """y range for the profile(s) THIS figure draws, and no others."""
    Emin, Emax = _energy_span(data, parents, profiles)
    ylo = min(a[:, 1].min() for p in parents for (c, pr), a in data[p].items()
              if pr in profiles)
    yhi = max(a[:, 3].max() for p in parents for (c, pr), a in data[p].items()
              if pr in profiles)
    # Both references count: the disk-included one sits BELOW every scan cut,
    # so leaving it out of the range would clip it off the bottom.
    for pr in profiles:
        for r in (refs[pr], wrefs[pr]):
            s = (r[:, 0] >= Emin * 0.9) & (r[:, 0] <= Emax * 1.1)
            ylo = min(ylo, r[s, 1].min())
            yhi = max(yhi, r[s, 3].max())
    span = yhi - ylo
    # Headroom above for the panel labels, which sit top right. The floor
    # follows the data: since the k00-k02 runs the 1.5 GeV halo coefficient is
    # negative at high cuts, and clamping at zero cut those points off.
    return (min(0.0, ylo - 0.10 * span) if ylo < 0 else max(0.0, ylo - 0.10 * span),
            yhi + 0.34 * span)


def _draw(style, args, data, parents, cuts, profiles, refs, wrefs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    apply_plot_style(style, cmap_name="plasma")
    _fs = style_sizing(style)["fontsize"]
    colour = dict(zip(cuts, get_cmap_colors(cmap_name="plasma", n=len(cuts),
                                            start=0.08, end=0.92)))
    accent = plt.get_cmap("plasma")(0.5)
    ref_ink = theme_ink("0.35")

    series = {p: {(c, pr): a for (c, pr), a in data[p].items() if pr in profiles}
              for p in parents}
    Emin, Emax = _energy_span(data, parents, profiles)
    base_E, base_lo, base_hi = _baseline_envelope(data, profiles)
    rsel = {pr: (refs[pr][:, 0] >= Emin * 0.9) & (refs[pr][:, 0] <= Emax * 1.1)
            for pr in profiles}
    wsel = {pr: (wrefs[pr][:, 0] >= Emin * 0.9) & (wrefs[pr][:, 0] <= Emax * 1.1)
            for pr in profiles}
    ylim = _profile_ylim(data, parents, profiles, refs, wrefs)
    print(f"   [{'+'.join(profiles)}] y range (x1e-5): "
          f"{ylim[0]*1e5:.2f} to {ylim[1]*1e5:.2f}")

    ncol = 3
    nrow = int(np.ceil(len(parents) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=scaled_figsize(FULL_W, PRINT_H),
                             sharex=True, sharey=not args.free_y)
    fig.set_layout_engine("none")      # trinity style sets autolayout
    axes = np.atleast_1d(axes).reshape(-1)
    _bc, _ba = ((theme_ink("0.15"), 0.30) if style != "paper"
                else (theme_ink("0.85"), 0.35))

    # Symmetric about the true energy, so neither family is drawn
    # systematically hot or cold in E. A single profile is never shifted.
    shift = {pr: (1.0 + NUDGE * (i - (len(profiles) - 1) / 2.0) * 2.0)
             for i, pr in enumerate(profiles)} if len(profiles) > 1 else \
            {pr: 1.0 for pr in profiles}

    for ax, parent in zip(axes, parents):
        ax.axvspan(*pix.HALO_BAND, color=_bc, alpha=_ba, lw=0, zorder=0)
        # Baseline reference in every panel: the band is "where the baseline
        # sits across the whole cut scan", the line "where it sits at the
        # published cut". Same pairing the likelihood panels use.
        if base_E is not None:
            ax.fill_between(base_E, base_lo, base_hi, color=theme_ink("0.55"),
                            alpha=0.22, lw=0, zorder=1.5, label="_nolegend_")
        for pr in profiles:
            r, s = refs[pr], rsel[pr]
            ax.plot(r[s, 0], r[s, 2], ls="-" if pr == "rho2" else "--",
                    color=ref_ink, lw=1.0, zorder=2, label="_nolegend_")
            # DOTTED, so it reads as a third thing next to the |b|>=10 line
            # whichever style that takes (solid rho^2, dashed rho^2.5).
            w, ws = wrefs[pr], wsel[pr]
            ax.plot(w[ws, 0], w[ws, 2], ls=":", color=ref_ink, lw=1.3,
                    zorder=2.2, label="_nolegend_")
        for c in cuts:
            for pr in profiles:
                a = series[parent].get((c, pr))
                if a is None:
                    continue
                filled = pr == "rho2"
                ax.errorbar(a[:, 0] * shift[pr], a[:, 2],
                            yerr=[a[:, 2] - a[:, 1], a[:, 3] - a[:, 2]],
                            ls="-" if filled else "--",
                            marker="o" if filled else "s",
                            ms=3.0, lw=0.95, color=colour[c],
                            ecolor=colour[c], elinewidth=0.6, capsize=0,
                            mfc=colour[c] if filled else theme_ink("white"),
                            mec=colour[c], mew=0.7,
                            zorder=4 if filled else 3)
        ax.set_xscale("log")
        ax.set_xlim(Emin * 0.80, Emax * 1.24)
        if not args.free_y:
            ax.set_ylim(*ylim)
        if ax.get_ylim()[0] < 0:
            ax.axhline(0.0, color=theme_ink("0.4"), lw=0.6, zorder=1)
        ax.grid(alpha=0.13, which="both")
        ax.set_axisbelow(True)
        ax.tick_params(direction="in", which="both", top=True, right=True)
        is_base = parent == pix.BASE
        ax.text(0.96, 0.93, pix.pretty(parent), transform=ax.transAxes,
                ha="right", va="top", fontsize=_fs - 3.5, zorder=8,
                color=accent if is_base else None,
                fontweight="bold" if is_base else "normal")
        if is_base:
            for side in ax.spines.values():
                side.set_color(accent)
                side.set_linewidth(1.6)
            ax.text(0.96, 0.835, "reference", transform=ax.transAxes,
                    ha="right", va="top", fontsize=_fs - 4.5, zorder=8,
                    color=accent)
    for ax in axes[len(parents):]:
        ax.set_visible(False)

    ticks = [t for t in (2.0, 5.0, 10.0, 20.0, 50.0, 100.0) if Emin * 0.80 <= t <= Emax * 1.24]
    for ax in axes[:len(parents)]:
        ax.xaxis.set_major_locator(mticker.FixedLocator(ticks))
        ax.xaxis.set_major_formatter(
            mticker.FixedFormatter([f"{t:g}" for t in ticks]))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda v, _p: f"{v*1e5:g}"))
    for i, ax in enumerate(axes[:len(parents)]):
        if i >= len(parents) - ncol:
            ax.set_xlabel(r"$E$ [GeV]", fontsize=_fs - 1.5)
        if args.free_y and i % ncol == 0:
            ax.set_ylabel(r"$E^2\,dN/dE$ [$10^{-5}$]", fontsize=_fs - 2.5)

    left = 0.085
    handles, labels = [], []
    for pr in profiles:
        filled = pr == "rho2"
        handles.append(Line2D([0], [0], color=ref_ink, lw=0.95,
                              ls="-" if filled else "--",
                              marker="o" if filled else "s", ms=3.0,
                              mfc=ref_ink if filled else theme_ink("white"),
                              mec=ref_ink, mew=0.7))
        labels.append(f"{pix.PROF_LABEL[pr]}, by cut")
    # The reference line is drawn dashed for rho^2.5, so its swatch matches.
    _ref_ls = "-" if (len(profiles) > 1 or profiles[0] == "rho2") else "--"
    handles += [Line2D([0], [0], color=ref_ink, lw=1.0, ls=_ref_ls),
                Line2D([0], [0], color=ref_ink, lw=1.3, ls=":"),
                Patch(facecolor=theme_ink("0.55"), alpha=0.22, lw=0)]
    labels += [r"baseline, $|b|\geq10\degree$ (published)",
               r"baseline, $|b|\geq0\degree$ (disk included)",
               "baseline, all cuts"]
    leg = fig.legend(handles, labels, loc="lower left",
                     bbox_to_anchor=(left, 0.008), ncol=2, frameon=True,
                     fontsize=_fs - 3.0, handlelength=2.4, columnspacing=1.4)
    leg.get_frame().set_edgecolor(theme_ink("0.7"))
    leg.get_frame().set_facecolor(theme_ink("white"))

    cax = fig.add_axes([0.60, 0.026, 0.385, 0.012])
    # A plain Axes with imshow, NOT a Colorbar: a Colorbar re-installs its own
    # locator on every draw and silently resets ticks set through either API.
    cax.imshow(np.arange(len(cuts))[None, :], aspect="auto",
               cmap=ListedColormap([colour[c] for c in cuts]),
               interpolation="nearest")
    cax.set_yticks([])
    cax.set_xticks(np.arange(len(cuts)))
    cax.set_xticklabels([str(c) for c in cuts], fontsize=_fs - 4.0)
    cax.set_xlabel(r"inner latitude cut, $|b|\geq$ [deg]", fontsize=_fs - 3.0)
    cax.tick_params(length=0)
    for side in cax.spines.values():
        side.set_color(theme_ink("0.4"))

    # MEASURED bottom margin: the legend and colourbar are sized in POINTS, so
    # on the larger conference canvas they grow while a fixed figure fraction
    # does not, and the legend lands on the bottom row's "E [GeV]".
    fig.canvas.draw()
    fig_w_px = fig.get_figwidth() * fig.dpi
    fig_h_px = fig.get_figheight() * fig.dpi
    # Keep the colourbar clear of the LEGEND, measured not assumed. The fourth
    # key (|b|>=0) widened the legend, and at the fixed x0=0.60 its translucent
    # frame covered the first cut cells -- visibly on the conference canvas,
    # where a points-sized legend is proportionally wider. Same failure mode as
    # the fixed bottom margin below: a figure fraction versus a points-sized box.
    leg_right = leg.get_window_extent().x1 / fig_w_px
    x0 = max(0.60, leg_right + 0.03)
    cax.set_position([x0, 0.026, max(0.18, 0.985 - x0), 0.012])
    fig.canvas.draw()
    print(f"   [{'+'.join(profiles)}] legend right edge {leg_right:.3f} "
          f"-> colourbar x0 {x0:.3f}")
    key_top = max(leg.get_window_extent().y1, cax.get_window_extent().y1) / fig_h_px
    label_room = 3.1 * _fs / 72.0 / fig.get_figheight()
    bottom = min(0.30, key_top + label_room)
    fig.subplots_adjust(left=left, right=0.99, top=0.99, bottom=bottom,
                        wspace=0.05 if not args.free_y else 0.28, hspace=0.05)
    if not args.free_y:
        # ONE label for all fifteen panels: the axis is shared, so a per-panel
        # label would say the same thing fifteen times.
        fig.text(0.012, 0.5 * (bottom + 0.99),
                 r"$E^2\,dN/dE$ at the poles "
                 r"[$10^{-5}$ MeV cm$^{-2}$ s$^{-1}$ sr$^{-1}$]",
                 rotation=90, ha="left", va="center")

    stem = STEM if len(profiles) > 1 else f"{STEM}_{profiles[0]}"
    outdir = args.out_dir or (_REAN / "figures" / "diskcut" /
                              ("conference" if style != "paper" else "paper"))
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{stem}.{ext}", dpi=DPI, **current_savefig_kwargs())
    # Assert AFTER the save: a pre-save draw passed while the written file was
    # still wrong when this check was first added to the sibling figure.
    got = [t.get_text() for t in cax.get_xticklabels() if t.get_text()]
    assert got == [str(c) for c in cuts], f"key labels {got} != cuts {cuts}"
    plt.close(fig)
    w, h = scaled_figsize(FULL_W, PRINT_H)
    print(f"   [{'+'.join(profiles)}] style {style}: wrote {outdir / stem}.png "
          f"/ .pdf  ({w:.2f} x {h:.2f} in @ {DPI} dpi)")


if __name__ == "__main__":
    main()
