#!/usr/bin/env python3
r"""Per-variant f9-style likelihood panels across the inner-latitude cut scan.

One panel per foreground variant. Within a panel:

    y            per-bin  dlnL = lnL(halo fit) - lnL(no-halo fit) at the SAME cut
    x            energy
    colour       the inner latitude cut, |b| >= 1 ... 10 deg
    marker fill  NFW rho^2 filled / rho^2.5 open, the same encoding f9 uses for
                 cellwise vs pixelwise

ONE FIGURE PER PROFILE by default (_rho2, _rho2p5), so each family gets all
fifteen panels to itself and its own baseline reference. --overlay draws both
in a single figure with the filled/open encoding, which is how this figure was
originally built.

Read-only: reads the deterministic fits under mcmc/global_systematics that
run_diskcut_scan.sh produced, and writes one figure. It runs no fits and
touches no results file.

No new fits are required. Every one of the 14 GALPROP grid variants already has
a no-halo counterpart at the published cut -- it is the `<parent>_bcut10_nohalo`
directory the disk-cut scan created -- so dlnL is defined for all 15 parents at
all 10 cuts without refitting anything. Verified before this script was written.

The pathological-value guard is the reason the earlier grid figure was unusable
-------------------------------------------------------------------------------
The deterministic fit floors the model at a small positive value. In the top
energy bins that floor binds (the scan logged 3033 `FLOOR BINDS` warnings) and
the reported log-likelihood runs away: 47 of 6201 per-bin entries exceed 1e9 in
magnitude, worst case -4.66e21, ALL of them in k12 (814 GeV). Plotted unmasked
on a shared axis they compress every real value -- which spans 0 to ~1949 --
onto zero, which is exactly what f_diskcut_dlnl_grid14.png shows. They are
dropped here and counted in the printed summary rather than silently hidden.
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

FITROOT = _REAN / "mcmc" / "global_systematics"
STEM = "f_diskcut_likelihood_panels"

PROFILES = ("rho2", "rho2p5")
PROF_LABEL = {"rho2": r"NFW $\rho^{2}$", "rho2p5": r"NFW $\rho^{2.5}$"}
HALO_BAND = (10.0, 40.0)
NBINS = 13
PATHOLOGICAL = 1.0e9      # |lnL| above this is a floored-bin runaway, not a fit

FULL_W, PRINT_H = 7.05, 8.6      # print inches; scaled_figsize applies the style
DPI = 200

# Human labels for the GALPROP axes, as in the systematics section.
SRC = {"sl": "Lorimer", "ss": "SNR", "sy": "Yusifov", "so": "OB stars"}


def pretty(parent: str) -> str:
    if parent == "baseline_rho2":
        return "baseline"
    m = re.match(r"iem_(s[lsyo])_z(\d+)(.*)_bubbles_reextracted$", parent)
    if not m:
        return parent
    src, zh, extra = SRC.get(m.group(1), m.group(1)), m.group(2), m.group(3)
    bits = [f"{src}, $z_h$={zh}"]
    if "r20" in extra:
        bits.append("R=20")
    if "tinf" in extra:
        bits.append(r"$T_S$=$10^5$")
    if "c5" in extra:
        bits.append("E(B$-$V)=5")
    return ", ".join(bits)


def _has_txt(name: str) -> bool:
    # EVERY npz needs its txt, not just any. The 13 Oct 2026 low-bin pull
    # (k00-k02) shipped npz only, into directories whose k03+ carry a txt;
    # "any" sent those pairs down the txt path, which skips a bin without a
    # txt, and silently dropped the three low bins from 14 of 15 parents.
    d = FITROOT / name
    npz = list(d.glob("mcmc_results_k*.npz")) if d.is_dir() else []
    return bool(npz) and all(f.with_suffix(".txt").exists() for f in npz)


def _lnl_by_bin(name: str, source: str = "txt"):
    """(E_GeV, lnL) for one fit directory, pathological bins dropped.

    source="txt" reads the full-precision 'Log-likelihood (ML)' line;
    source="npz" reads loglike_ml out of the npz instead.

    The npz path exists because the pixelwise no-halo runs ship NO .txt at all
    (0 of 540 bin files), only the npz. That is safe HERE and it was measured,
    not assumed: on the 1074 halo bin-files that carry both, npz minus txt has
    median 0.0000 and worst case 0.030. fig18 warns the npz copy is float32 and
    too coarse, but that was at |lnL| ~ 1.8e7 where the ulp is 2.0; these runs
    span 9.6e4 to 5.3e5, where it is 0.06 -- negligible against a dlnL of tens
    to hundreds. The caller keeps a PAIR on one source so a difference is never
    taken across two.
    """
    d = FITROOT / name
    if not d.is_dir():
        return None, 0
    E, L, dropped = [], [], 0
    for k in range(NBINS):
        npz = d / f"mcmc_results_k{k:02d}.npz"
        if not npz.exists():
            continue
        v = np.nan
        if source == "txt":
            txt = d / f"mcmc_results_k{k:02d}.txt"
            if not txt.exists():
                continue
            for line in txt.open():
                m = re.search(r"Log-likelihood \(ML\):\s*([+-]?\S+)", line)
                if m:
                    v = float(m.group(1))
                    break
        else:
            z = np.load(npz, allow_pickle=True)
            if "loglike_ml" not in z.files:
                continue
            v = float(np.asarray(z["loglike_ml"]).ravel()[0])
        if not np.isfinite(v):
            continue
        if abs(v) > PATHOLOGICAL:
            dropped += 1
            continue
        E.append(float(np.load(npz, allow_pickle=True)["Ectr_mev"]) / 1e3)
        L.append(v)
    if not E:
        return None, dropped
    o = np.argsort(E)
    return (np.array(E)[o], np.array(L)[o]), dropped


def collect():
    """{parent: {(cut, profile): (E, dlnL)}} plus the parent and cut lists."""
    pat = re.compile(r"(.+)_bcut(\d+)_(rho2|rho2p5|nohalo)$")
    parents, cuts = set(), set()
    for d in FITROOT.iterdir():
        m = pat.match(d.name) if d.is_dir() else None
        if m:
            parents.add(m.group(1))
            cuts.add(int(m.group(2)))
    parents = sorted(parents, key=lambda p: (p != "baseline_rho2", p))
    cuts = sorted(cuts)

    out, n_drop, n_pair, missing = {}, 0, 0, []
    sources = {}
    for p in parents:
        out[p] = {}
        for c in cuts:
            # One source per PAIR. txt only if every member of the pair has it,
            # otherwise npz for all of them -- never one side from each.
            members = [f"{p}_bcut{c}_nohalo"] + [f"{p}_bcut{c}_{q}" for q in PROFILES]
            # Decide the source from the members that EXIST. _has_txt is False
            # both for "directory has no .txt" and for "directory is not there
            # at all", and conflating them demoted good pairs: the ICS variants
            # have no rho2p5 run, so its absence dragged their nohalo+rho2 pair
            # -- which do carry full-precision .txt -- onto the npz path.
            present = [m for m in members if (FITROOT / m).is_dir()]
            if not present:
                # No runs AT ALL at this (parent, cut) -- e.g. the ICS variants,
                # which exist only at cuts {1,5,9,10}. Nothing to read and
                # nothing to miss, so it is neither counted as a source (which
                # made 14 phantom "npz" groups) nor reported as a missing fit.
                continue
            src = "txt" if all(_has_txt(m) for m in present) else "npz"
            sources[src] = sources.get(src, 0) + 1
            nh, d0 = _lnl_by_bin(f"{p}_bcut{c}_nohalo", src)
            n_drop += d0
            if nh is None:
                missing.append(f"{p}_bcut{c}_nohalo")
                continue
            for prof in PROFILES:
                hf, d1 = _lnl_by_bin(f"{p}_bcut{c}_{prof}", src)
                n_drop += d1
                if hf is None:
                    missing.append(f"{p}_bcut{c}_{prof}")
                    continue
                # Only bins surviving in BOTH fits can give a difference.
                common = np.intersect1d(hf[0], nh[0])
                if common.size == 0:
                    continue
                hi = np.searchsorted(hf[0], common)
                ni = np.searchsorted(nh[0], common)
                d = hf[1][hi] - nh[1][ni]
                # fig18 (_delta_lnl_overlay_series) guards the DIFFERENCE at
                # 1e6; this script guards each side at 1e9. Apply both, so the
                # construction matches the published figure exactly.
                ok = np.isfinite(d) & (np.abs(d) < 1.0e6)
                out[p][(c, prof)] = (common[ok], d[ok])
                n_pair += 1
    return out, parents, cuts, n_drop, n_pair, missing, sources


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_style_argument(ap, default="conference")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--fitroot", type=Path, default=None,
                    help="directory of <parent>_bcut<cut>_<rho2|rho2p5|nohalo> runs "
                         "(default mcmc/global_systematics, the deterministic scan). "
                         "Point at mcmc/pixelwise_diskcut once the pixelwise no-halo "
                         "fits exist. Never mix: pixelwise and deterministic lnL for "
                         "the same halo fit differ by ~5000.")
    ap.add_argument("--stem", default=None,
                    help="output stem; defaults to f_diskcut_likelihood_panels, or "
                         "f_diskcut_pixelwise_likelihood_panels with --fitroot pointing "
                         "at the pixelwise scan")
    ap.add_argument("--ylim-pct", type=float, default=100.0,
                    help="upper y limit as a percentile over all panels. 100 "
                         "clips nothing, which matters because the panels that "
                         "run highest (SNR, OB stars) are the result -- at 99.5 "
                         "their low-cut curves ran off the top of the axes.")
    ap.add_argument("--profile", choices=("both", "rho2", "rho2p5"), default="both",
                    help="'both' (default) writes ONE FIGURE PER PROFILE; name "
                         "one to write only that figure.")
    ap.add_argument("--overlay", action="store_true",
                    help="draw both families in a single figure with the f9 "
                         "filled/open encoding, instead of one figure each.")
    ap.add_argument("--keep-partial", action="store_true",
                    help="keep parents that have no runs for one of the profile "
                         "families. Off by default: the ICS morphology variants "
                         "have no rho2p5 run and only cuts {1,5,9,10}, so they "
                         "arrive as near-empty panels in a grid whose key "
                         "advertises both families.")
    args = ap.parse_args(argv)
    style = normalise_plot_style(args.style, default="conference")
    profiles = PROFILES if args.profile == "both" else (args.profile,)
    global FITROOT, STEM
    if args.fitroot is not None:
        FITROOT = (args.fitroot if args.fitroot.is_absolute()
                   else (_REAN / args.fitroot))
        if "pixelwise" in FITROOT.name:
            STEM = "f_diskcut_pixelwise_likelihood_panels"
    if args.stem:
        STEM = args.stem

    data, parents, cuts, n_drop, n_pair, missing, sources = collect()
    print(f"lnL source by (parent,cut) group : {sources}")
    if not parents:
        raise SystemExit(f"no disk-cut fits found under {FITROOT}")

    # A parent with no runs at all for one profile family cannot be read against
    # the others here, and shows up as a sparse panel. Dropping it is a display
    # decision, so it is reported and reversible, never silent.
    partial = [p for p in parents
               if any(not any(k[1] == q for k in data[p]) for q in profiles)]
    if partial and not args.keep_partial:
        print(f"partial parents dropped    : {len(partial)}  {sorted(partial)}")
        for p in partial:
            data.pop(p, None)
        parents = [p for p in parents if p not in partial]
        missing = [m for m in missing
                   if not any(m.startswith(f"{p}_bcut") for p in partial)]
        # n_pair counted every curve collect() built, including the dropped
        # parents' -- recount so "curves X of Y" describes the figure written.
        n_pair = sum(len(data[p]) for p in parents)
        if not parents:
            raise SystemExit("every parent was partial; pass --keep-partial")

    if n_pair == 0:
        # Refuse rather than write an empty figure. Pointed at the pixelwise
        # scan before its no-halo fits exist, the previous behaviour was a
        # panel grid with nothing in it and "0 of 270" buried in stdout.
        raise SystemExit(
            f"no halo/no-halo pairs under {FITROOT}: {len(missing)} fits missing, "
            f"e.g. {missing[:2]}. dlnL needs a no-halo fit at every (parent, cut).")
    allv = np.concatenate([v for p in parents for (_E, v) in data[p].values()])
    ytop = float(np.percentile(allv, args.ylim_pct)) * 1.06
    ybot = min(0.0, float(np.percentile(allv, 0.5)))

    print(f"parents               : {len(parents)}")
    print(f"cuts                  : {cuts}")
    print(f"curves (parent,cut,profile): {n_pair} of {len(parents)*len(cuts)*2}")
    print(f"pathological bins dropped  : {n_drop}  (|lnL| > {PATHOLOGICAL:g})")
    if missing:
        print(f"missing fits          : {len(missing)}  e.g. {missing[:3]}")
    print(f"dlnL range (kept)     : {allv.min():.1f} to {allv.max():.1f}")
    print(f"y limits ({args.ylim_pct:g} pct)   : {ybot:.1f} to {ytop:.1f}")

    print(f"profiles drawn        : {list(profiles)}"
          f"{' (overlaid)' if args.overlay else ' (one figure each)'}")
    if args.overlay:
        _draw(style, args, data, parents, cuts, PROFILES)
    else:
        for _prof in profiles:
            _draw(style, args, data, parents, cuts, (_prof,))


def _draw(style, args, data, parents, cuts, profiles):
    """Draw and write ONE figure for the given profile family (or both)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    from matplotlib.lines import Line2D
    from matplotlib.colors import ListedColormap

    apply_plot_style(style, cmap_name="plasma")
    _fs = style_sizing(style)["fontsize"]

    # Colour ramp over the cut. Deepest cut (|b|>=1, most disk included) at the
    # bright end, the published |b|>=10 at the dark end, so the published fit
    # reads as the anchor and the excursions brighten away from it.
    ramp = get_cmap_colors(cmap_name="plasma", n=len(cuts), start=0.08, end=0.92)
    # |b|>=10, the published cut, takes the BRIGHT end. It is the anchor every
    # other curve is an excursion from, so it has to be the most legible line
    # in the panel; previously it sat at the dark end and disappeared.
    colour = dict(zip(sorted(cuts), ramp))
    # Accent for the baseline panel's frame and label: taken off the plasma
    # ramp's pink, the same accent the rest of the deck uses.
    accent = plt.get_cmap("plasma")(0.5)

    # Baseline reference curves, computed once and drawn in every panel. Taken
    # from the SAME family this figure draws, so the rho^2.5 figure is not
    # silently measured against a rho^2 baseline.
    base_key = "baseline_rho2"
    ref_prof = profiles[0] if len(profiles) == 1 else "rho2"
    base_E = base_lo = base_hi = base_pub = None
    if base_key in data and data[base_key]:
        grids = [data[base_key][(c, ref_prof)] for c in cuts
                 if (c, ref_prof) in data[base_key]]
        if grids:
            base_E = grids[0][0]
            M = np.vstack([np.interp(base_E, E, v) for E, v in grids])
            base_lo, base_hi = M.min(axis=0), M.max(axis=0)
            pub = data[base_key].get((max(cuts), ref_prof))
            base_pub = np.interp(base_E, pub[0], pub[1]) if pub else M[-1]

    ncol = 3
    nrow = int(np.ceil(len(parents) / ncol))
    # sharey=False, deliberately. Shared, the axis is set by the loudest panel
    # (OB stars at |b|>=1 reaches 2047) and the published-cut curve -- which
    # spans 0 to 177 and IS the f9 shape, dip at 2.6 GeV then a 7-21 GeV
    # plateau -- occupied 8% of the panel height and read as a flat line. Each
    # panel now autoscales so each one looks like f9; the baseline reference
    # drawn INTO every panel is what keeps them comparable without a shared
    # axis.
    fig, axes = plt.subplots(nrow, ncol, figsize=scaled_figsize(FULL_W, PRINT_H),
                             sharex=True, sharey=False)
    fig.set_layout_engine("none")     # trinity style sets autolayout; see below
    axes = np.atleast_1d(axes).reshape(-1)

    for ax, parent in zip(axes, parents):
        # On a dark ground the wash has to be a LIGHT overlay: theme_ink maps
        # the print grey to #262626, which over the slide composites to a ~2%
        # lift. Same treatment the rest of the deck's signal bands use.
        _bc, _ba = ((theme_ink("0.15"), 0.30) if style != "paper"
                    else (theme_ink("0.85"), 0.35))
        ax.axvspan(*HALO_BAND, color=_bc, alpha=_ba, lw=0, zorder=0)
        ax.axhline(0.0, color=theme_ink("0.5"), lw=0.75, ls=":", zorder=1)

        # BASELINE REFERENCE, repeated in every panel. The baseline has its own
        # panel (top left), but comparing a variant against it across the page
        # is exactly the comparison this figure exists to support, so it is
        # drawn behind each variant too.
        #
        # As an ENVELOPE over the ten cuts plus the published-cut curve, not as
        # twenty more lines: each panel already carries 20 coloured curves, and
        # overlaying the baseline's 20 would double that and bury the variant.
        # The band answers "where does baseline sit across the whole scan" and
        # the solid line answers "where does it sit at the published cut".
        if base_lo is not None:
            ax.fill_between(base_E, base_lo, base_hi, color=theme_ink("0.55"),
                            alpha=0.22, lw=0, zorder=1.5,
                            label="_nolegend_")
            ax.plot(base_E, base_pub,
                    ls="-" if ref_prof == "rho2" else "--",
                    color=theme_ink("0.35"), lw=1.0,
                    zorder=2, label="_nolegend_")
        for c in sorted(cuts, reverse=True):
            for prof in profiles:
                q = data[parent].get((c, prof))
                if q is None:
                    continue
                E, d = q
                filled = prof == "rho2"
                ax.plot(E, d,
                        ls="-" if filled else "--",
                        marker="o" if filled else "s",
                        ms=3.4, lw=1.15,
                        color=colour[c],
                        mfc=colour[c] if filled else theme_ink("white"),
                        mec=colour[c], mew=0.8,
                        zorder=4 if filled else 3)
        ax.set_xscale("log")
        ax.set_xlim(1.0, 1000.0)
        ax.grid(alpha=0.13, which="both")
        ax.set_axisbelow(True)
        ax.tick_params(direction="in", which="both", top=True, right=True)
        # Upper RIGHT: every curve falls steeply above ~30 GeV, so that
        # corner is empty in all 15 panels, whereas the upper left is where
        # the SNR and OB-star curves peak and the label sat on the data.
        is_base = parent == base_key
        ax.text(0.97, 0.94, pretty(parent), transform=ax.transAxes,
                ha="right", va="top", fontsize=_fs - 3.5, zorder=8,
                color=accent if is_base else None,
                fontweight="bold" if is_base else "normal")
        if is_base:
            # The baseline gets a coloured frame as well as a coloured label.
            # It is the panel every other panel is measured against, and with
            # 15 near-identical panels a word alone is easy to miss.
            for side in ax.spines.values():
                side.set_color(accent)
                side.set_linewidth(1.6)
            ax.text(0.97, 0.845, "reference", transform=ax.transAxes,
                    ha="right", va="top", fontsize=_fs - 4.5, zorder=8,
                    color=accent)
    for ax in axes[len(parents):]:
        ax.set_visible(False)

    for ax in axes[:len(parents)]:
        ax.set_ylim(bottom=0.0)
        ax.tick_params(labelleft=True)
    # Blank the trailing 10^3 on every column but the last: it butts against
    # the next panel's 10^0 across the seam and the pair reads as one number.
    #
    # Explicit FIXED ticks, not set_xticklabels() after a draw. On a log axis
    # that call assigns the label list positionally against whatever ticks the
    # LogLocator happens to have produced, so the decades came out mislabelled
    # -- the first attempt put "10^3" a third of the way along the axis.
    decades = [1.0, 10.0, 100.0, 1000.0]
    dlabels = [r"$10^{0}$", r"$10^{1}$", r"$10^{2}$", r"$10^{3}$"]
    for i, ax in enumerate(axes[:len(parents)]):
        ax.xaxis.set_major_locator(mticker.FixedLocator(decades))
        last_col = (i % ncol == ncol - 1)
        ax.xaxis.set_major_formatter(mticker.FixedFormatter(
            dlabels if last_col else dlabels[:-1] + [""]))
        # FixedLocator drops the minor decade ticks; put them back.
        ax.xaxis.set_minor_locator(
            mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=99))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    for i, ax in enumerate(axes[:len(parents)]):
        # LEFT COLUMN ONLY. Fifteen copies of the same label bought nothing and
        # cost width; worse, on the conference canvas the label collided with
        # the 4-digit tick numbers of the loud panels (OB stars, SNR z_h=4) and
        # rendered as overlapping glyphs. The tick NUMBERS stay on every panel
        # -- sharey is off, so each panel's scale really is its own.
        if i % ncol == 0:
            ax.set_ylabel(r"$\Delta\ln\mathcal{L}$", fontsize=_fs - 2.5)
        if i >= len(parents) - ncol:
            ax.set_xlabel(r"$E$ [GeV]", fontsize=_fs - 1.5)

    # Two keys, as f9 does: one for the encoding, one for the ramp. The cut is a
    # ten-step ordered quantity, so it gets a colourbar rather than ten legend
    # rows, which would be taller than a panel.
    # wspace 0.28, not 0.06: with sharey off every panel carries its own y tick
    # labels, and at the shared-axis spacing they overprinted the neighbouring
    # panel's axis.
    fig.subplots_adjust(left=0.075, right=0.988, top=0.985, bottom=0.105,
                        wspace=0.28, hspace=0.08)
    handles = []
    for _p in profiles:
        _f = _p == "rho2"
        handles.append(Line2D([0], [0], color=theme_ink("0.35"), lw=1.15,
                              ls="-" if _f else "--",
                              marker="o" if _f else "s", ms=3.4,
                              mfc=theme_ink("0.35") if _f else theme_ink("white"),
                              mec=theme_ink("0.35"), mew=0.8))
    from matplotlib.patches import Patch
    # The reference line is drawn dashed on the rho^2.5 figure, so match it.
    handles += [Line2D([0], [0], color=theme_ink("0.35"), lw=1.0,
                       ls="-" if ref_prof == "rho2" else "--"),
                Patch(facecolor=theme_ink("0.55"), alpha=0.22, lw=0)]
    # The reference cut is whatever the scan's largest cut IS -- 10 for the
    # deterministic scan, 9 for the pixelwise one, which has no |b|>=10 run.
    # Hardcoding 10 mislabelled the pixelwise reference line.
    labels = [PROF_LABEL[p] for p in profiles] + [
        rf"baseline, $|b|\geq{max(cuts)}\degree$", "baseline, all cuts"]
    leg = fig.legend(handles, labels,
                     loc="lower left", bbox_to_anchor=(0.085, 0.008), ncol=2,
                     frameon=True, fontsize=_fs - 3.0, handlelength=2.4,
                     columnspacing=1.4)
    leg.get_frame().set_edgecolor(theme_ink("0.7"))
    leg.get_frame().set_facecolor(theme_ink("white"))

    cax = fig.add_axes([0.60, 0.026, 0.385, 0.012])
    order = sorted(cuts)
    # A plain Axes with imshow, NOT a Colorbar. A Colorbar re-installs its own
    # locator on every draw, so ticks set through either the axis or the
    # Colorbar API were silently reset by the savefig re-draw -- the assert
    # below passed on the pre-save draw while the written PNG still showed 11
    # labels across 10 colour blocks. A normal Axes keeps the ticks it is given.
    cax.imshow(np.arange(len(order))[None, :], aspect="auto",
               cmap=ListedColormap([colour[c] for c in order]),
               interpolation="nearest")
    cax.set_yticks([])
    cax.set_xticks(np.arange(len(order)))
    cax.set_xticklabels([str(c) for c in order], fontsize=_fs - 4.0)
    cax.set_xlabel(r"inner latitude cut, $|b|\geq$ [deg]", fontsize=_fs - 3.0)
    cax.tick_params(length=0)
    for side in cax.spines.values():
        side.set_color(theme_ink("0.4"))

    # MEASURED bottom margin, not the fixed 0.105 fraction. The legend and the
    # colourbar are sized in POINTS, so on the larger conference canvas they
    # grow while a margin expressed as a figure fraction does not -- the taller
    # slide legend sat on top of the bottom-left panel's "E [GeV]". Measure the
    # key block and reserve the x-title's own height above it.
    fig.canvas.draw()
    fig_h_px = fig.get_figheight() * fig.dpi
    key_top = max(leg.get_window_extent().y1,
                  cax.get_window_extent().y1) / fig_h_px
    label_room = 3.1 * _fs / 72.0 / fig.get_figheight()
    fig.subplots_adjust(bottom=min(0.30, key_top + label_room))

    outdir = args.out_dir or (_REAN / "figures" / "diskcut" /
                              ("conference" if style != "paper" else "paper"))
    outdir.mkdir(parents=True, exist_ok=True)
    stem = STEM if len(profiles) > 1 else f"{STEM}_{profiles[0]}"
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{stem}.{ext}", dpi=DPI, **current_savefig_kwargs())
    # Check AFTER the save: the earlier version asserted on a pre-save draw,
    # which passed while the written file was still wrong.
    _t = [t.get_text() for t in cax.get_xticklabels() if t.get_text()]
    assert _t == [str(c) for c in order], \
        f"key labels {_t} do not match the {len(order)} cuts {order}"
    plt.close(fig)
    w, h = scaled_figsize(FULL_W, PRINT_H)
    print(f"\n[{'+'.join(profiles)}] style {style}")
    print(f"wrote {outdir / stem}.png / .pdf  ({w:.2f} x {h:.2f} in @ {DPI} dpi)")


if __name__ == "__main__":
    main()
