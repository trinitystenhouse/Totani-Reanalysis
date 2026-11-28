#!/usr/bin/env python3
r"""
Disk-cut scan report: where does the halo template earn its likelihood?

For every (parent, cut, profile) written by mcmc/write_diskcut_scan_configs.py,
form the per-bin

    d lnL(E) = lnL[halo fit](E) - lnL[no-halo fit](E)

against the no-halo fit AT THE SAME CUT (same pixels; differencing across
different ROIs is meaningless), then integrate it separately over

    GCE band   1.16 - 4.4 GeV
    halo band  10 - 40 GeV

and report both against the inner latitude cut. That is Fig. 2 panel (d) turned
into a scan.

READING IT
----------
    halo-band d lnL flat as the cut drops   the halo is not a product of the cut
    halo-band collapses at the same cut
      in every foreground model             the GCE entering the ROI
    collapses earlier in ss / so models     the centrally concentrated cosmic-ray
                                            source distributions, i.e. foreground
    GCE-band grows while halo-band falls    one template switching jobs, which is
                                            expected with no GCE template in the fit

Per-bin log-likelihoods come from mcmc_results_k??.txt ("Log-likelihood (ML)"),
which the deterministic path writes at full precision. The npz copy is float32
and far too coarse for a d lnL of order tens.

Usage
-----
    python3 systematics/diskcut_scan_report.py
    python3 systematics/diskcut_scan_report.py --plot
    python3 systematics/diskcut_scan_report.py --panels     # per-config (c)/(d) figures
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
FITROOTS = [REPO / "mcmc" / "global_systematics",
            REPO / "mcmc" / "fit_results" / "pixelwise_mcmc"]
PLOTROOTS = [REPO / "figures" / "plots_global_systematics",
             REPO / "figures" / "systematics" / "plots_global_systematics"]
GCE_BAND = (1.16, 4.4)
HALO_BAND = (10.0, 40.0)
# Above the signal band. Per ROI photon this is the MOST informative range in
# the disk-excluded pixelwise fit -- about 2.2x the halo band -- but it holds
# 0.4% of the photons, so it contributes only ~11% of the total d lnL and is
# easy to miss in a raw per-bin plot. It is also where the statistics are
# thinnest and residual foreground mismodelling has the most room, so the
# question this column exists to answer is whether the gain is stable across
# the 14 GALPROP variants or is one or two models carrying it.
HIGH_BAND = (40.0, 200.0)
PROFILES = ("rho2", "rho2p5")
PRETTY = {"rho2": r"NFW $\rho^2$", "rho2p5": r"NFW $\rho^{2.5}$"}
# one colour per GALPROP variant, one marker per halo profile
VARIANT_COLOURS = ["#D6488F", "#E0A81C", "#7B4FA8", "#2E8B6B", "#C4562E"]
# One hue per halo profile, matching Fig. 2 (rho^2 gold, rho^2.5 pink).
# Shade within a hue encodes the latitude cut. There is deliberately NO
# disk-included / disk-excluded marker: the whole figure varies the cut
# continuously, so a binary split on the same axis is redundant.
PROFILE_HUES = {"rho2": "#C8901A", "rho2p5": "#C4407F"}
# 7x2 reading order: grouped by cosmic-ray source distribution, then z_h
GRID_ORDER = [f"iem_{t}_bubbles_reextracted" for t in (
    "sl_z4", "sl_z6", "sl_z8", "sl_z10", "sl_z6_r20", "sl_z6_tinf", "sl_z6_c5",
    "ss_z4", "ss_z6", "ss_z10", "sy_z4", "sy_z6", "sy_z10", "so_z6")]
PROFILE_MARKERS = ("^", "o")   # rho^2 triangle, rho^2.5 circle
# Reject pathological per-bin d lnL. Same threshold the published
# _delta_lnl_overlay_series uses. Only ever fires in the 814 GeV top bin.
LNL_SANITY = 1.0e6


# Decode a grid-variant name into its GALPROP parameters, for the panel
# annotations. Confirmed against the GALDEF filenames shipped with the grid,
# e.g. galdef_54_Lorimer_z6kpc_R30kpc_Ts150K_EBV2mag.
SRC = {"sl": "Lorimer", "ss": "SNR", "sy": "Yusifov", "so": "OB stars"}
# The grid model that IS the published baseline (matches baseline_rho2 to 0.31%).
BASELINE = "iem_sl_z6_bubbles_reextracted"


def galprop_params(name):
    """('OB stars', 6, 30, '150 K', 2) -> annotation lines. Defaults R=30,
    T_S=150 K, E(B-V)=2 unless the name carries r20 / tinf / c5."""
    s = name.replace("_bubbles_reextracted", "")
    parts = s.split("_")
    src = SRC.get(parts[1], parts[1]) if len(parts) > 1 else "?"
    zh = next((p[1:] for p in parts if p.startswith("z") and p[1:].isdigit()), "?")
    R = 20 if "r20" in parts else 30
    Ts = r"$10^5$ K" if "tinf" in parts else "150 K"
    ebv = 5 if "c5" in parts else 2
    return src, zh, R, Ts, ebv


def galprop_label(name):
    src, zh, R, Ts, ebv = galprop_params(name)
    tag = "  \u2605 BASELINE" if name == BASELINE else ""
    return (f"{src}{tag}\n"
            rf"$z_h$={zh} kpc, $R$={R} kpc" "\n"
            rf"$T_S$={Ts}, E(B$-$V)={ebv}")


def _shade_ramp(hex_colour, n, lo=0.42, hi=1.0):
    """n shades of one hue, light (widest ROI) to full (tightest cut)."""
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(hex_colour)
    if n == 1:
        return [(r, g, b)]
    return [tuple(1 - f * (1 - c) for c in (r, g, b))
            for f in np.linspace(lo, hi, n)]


def _lnl_txt(path):
    if not path.exists():
        return np.nan
    for line in path.open():
        m = re.search(r"Log-likelihood \(ML\):\s*([+-]?\S+)", line)
        if m:
            return float(m.group(1))
    return np.nan


def loglike_by_bin(name):
    """(E_GeV, lnL) for one fit directory name, or (empty, empty)."""
    for root in FITROOTS:
        d = root / name
        if not d.is_dir():
            continue
        E, L = [], []
        for k in range(13):
            npz, txt = d / f"mcmc_results_k{k:02d}.npz", d / f"mcmc_results_k{k:02d}.txt"
            if not npz.exists():
                continue
            v = _lnl_txt(txt)
            if not np.isfinite(v):
                continue
            E.append(float(np.load(npz, allow_pickle=True)["Ectr_mev"]) / 1000.0)
            L.append(v)
        if E:
            o = np.argsort(E)
            return np.array(E)[o], np.array(L)[o]
    return np.array([]), np.array([])


def halo_flux(name):
    """(E_GeV, halo coefficient) from the deterministic coefficient table."""
    for root in PLOTROOTS:
        f = root / name / "mcmc_global_f_ml.txt"
        if f.exists():
            d = np.loadtxt(f)
            hdr = f.open().readline().split()[1:]
            if "nfw" in hdr:
                return d[:, 0], d[:, hdr.index("nfw")]
    return np.array([]), np.array([])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path,
                   default=REPO / "results" / "global-systematics" / "diskcut_scan.txt")
    p.add_argument("--plot", action="store_true")
    p.add_argument("--grid", action="store_true",
                   help="7x2 grid, one panel per GALPROP variant, one legend")
    p.add_argument("--ylim", type=float, default=None,
                   help="cap the grid y-axis. The grid shares one axis set by "
                        "the |b|>=1 curves (~1950), so the |b|>=10 curve is "
                        "compressed to a few percent of the panel and looks "
                        "flat next to f9_likelihood_profiles, whose axis tops "
                        "out near 190. Use --ylim 250 to compare with f9.")
    p.add_argument("--panels", action="store_true",
                   help="also write a (c)/(d) two-panel figure per parent")
    a = p.parse_args(argv)

    # discover what ran
    found = {}
    for root in FITROOTS:
        if not root.exists():
            continue
        for d in root.iterdir():
            m = re.match(r"(.+)_bcut(\d+(?:p\d+)?)_(rho2|rho2p5|nohalo)$", d.name)
            if m:
                found.setdefault(m.group(1), {}).setdefault(
                    float(m.group(2).replace("p", ".")), set()).add(m.group(3))
    if not found:
        raise SystemExit(
            "No *_bcut*_* fits found. Run:\n"
            "  python3 mcmc/write_diskcut_scan_configs.py --runner run_diskcut_scan.sh\n"
            "  ./run_diskcut_scan.sh")

    lines = ["# Disk-cut scan: d lnL of the halo template against a no-halo fit",
             "# at the SAME cut, split by energy band.",
             f"#   GCE band  {GCE_BAND[0]}-{GCE_BAND[1]} GeV",
             f"#   halo band {HALO_BAND[0]}-{HALO_BAND[1]} GeV",
             f"#   high band {HIGH_BAND[0]}-{HIGH_BAND[1]} GeV",
             "# No GCE template is in any of these fits. Below ~10 deg only the halo",
             "# can absorb the inner-Galaxy excess, so a rising GCE-band d lnL is the",
             "# expected behaviour of an under-specified model.", ""]
    curves = {}
    dropped_bins = []

    for parent in sorted(found):
        lines.append(f"=== {parent} ===")
        lines.append(f"{'|b|min':>7} {'profile':>8} {'dlnL GCE':>10} {'dlnL halo':>10} "
                     f"{'halo/ref':>9} {'dlnL high':>10} {'high/ref':>9} {'peak GeV':>9}")
        ref = {}
        ref_hi = {}
        rows = []
        for cut in sorted(found[parent], reverse=True):
            Eb, Lb = loglike_by_bin(f"{parent}_bcut{f'{cut:g}'.replace('.','p')}_nohalo")
            if Eb.size == 0:
                lines.append(f"{cut:7.0f} {'':>8} [no-halo fit missing, cut skipped]")
                continue
            base = {round(float(e), 6): v for e, v in zip(Eb, Lb)}
            for prof in PROFILES:
                nm = f"{parent}_bcut{f'{cut:g}'.replace('.','p')}_{prof}"
                Eh, Lh = loglike_by_bin(nm)
                if Eh.size == 0:
                    continue
                # Guard, same threshold as _delta_lnl_overlay_series in
                # make_paper_results_figures.py. In practice this only ever
                # fires in the 814 GeV top bin, whose pixel occupancy is 0.011%:
                # the no-halo fit fails there under aggressive cuts and returns
                # |d lnL| ~ 1e20. Both halo profiles then differ from the same
                # broken baseline by the same amount, which is the tell. The bin
                # is outside the signal band, so nothing is lost by dropping it.
                E, d, dropped = [], [], []
                for e, v in zip(Eh, Lh):
                    k = round(float(e), 6)
                    if k not in base:
                        continue
                    val = v - base[k]
                    if not np.isfinite(val):
                        continue
                    if abs(val) >= LNL_SANITY:
                        dropped.append(float(e))
                        continue
                    E.append(e); d.append(val)
                if dropped:
                    dropped_bins.append((parent, cut, prof, dropped))
                E, d = np.array(E), np.array(d)
                g = float(d[(E >= GCE_BAND[0]) & (E <= GCE_BAND[1])].sum())
                h = float(d[(E >= HALO_BAND[0]) & (E <= HALO_BAND[1])].sum())
                hi = float(d[(E >= HIGH_BAND[0]) & (E <= HIGH_BAND[1])].sum())
                # Cuts are walked from 10 downwards, so the first row seen is
                # the published cut and becomes the reference for both ratios.
                ref.setdefault(prof, h)
                ref_hi.setdefault(prof, hi)
                Ef, yf = halo_flux(nm)
                pk = np.nan
                if Ef.size:
                    b = (Ef >= HALO_BAND[0]) & (Ef <= HALO_BAND[1])
                    pk = float(Ef[b][int(np.argmax(yf[b]))])
                rows.append((cut, prof, g, h, h / ref[prof] if ref[prof] else np.nan,
                             pk, E, d, hi,
                             hi / ref_hi[prof] if ref_hi[prof] else np.nan))
        for cut, prof, g, h, r, pk, _, _, hi, hr in rows:
            mark = "   <- published cut" if cut == 10 else ""
            lines.append(f"{cut:7.0f} {prof:>8} {g:10.1f} {h:10.1f} {r:9.3f} "
                         f"{hi:10.1f} {hr:9.3f} {pk:9.2f}{mark}")
        lines.append("")
        curves[parent] = rows

    # ---- cross-variant stability of the high band -------------------------
    # The paper reads per-bin d lnL as a template-level diagnostic, not a
    # significance, so the only defensible test of the 40-200 GeV gain is
    # whether it survives the foreground model grid. One or two variants
    # carrying it would mean residual mismodelling, not a halo.
    lines.append("=== 40-200 GeV band across the GALPROP variants ===")
    lines.append("# d lnL summed over 40-200 GeV. 'n>0' counts variants with a")
    lines.append("# positive gain: if that is not all of them the band is not robust.")
    lines.append(f"{'|b|min':>7} {'profile':>8} {'n>0/n':>8} {'min':>8} "
                 f"{'median':>8} {'max':>8} {'spread':>7}")
    for cut in sorted({x[0] for rr in curves.values() for x in rr}, reverse=True):
        for prof in PROFILES:
            v = np.array([x[8] for p in sorted(curves)
                          for x in curves[p] if x[0] == cut and x[1] == prof],
                         float)
            v = v[np.isfinite(v)]
            if v.size == 0:
                continue
            spread = (v.max() / v.min()) if v.min() > 0 else np.nan
            mark = "   <- published cut" if cut == 10 else ""
            lines.append(f"{cut:7.0f} {prof:>8} {int((v > 0).sum()):4d}/{v.size:<3d} "
                         f"{v.min():8.1f} {float(np.median(v)):8.1f} {v.max():8.1f} "
                         f"{spread:7.2f}{mark}")
    lines.append("")

    if dropped_bins:
        lines.append("# DROPPED BINS (|d lnL| >= %g), fit failures, not physics:" % LNL_SANITY)
        from collections import Counter
        cnt = Counter(round(e, 1) for _, _, _, ds in dropped_bins for e in ds)
        for E_, n_ in sorted(cnt.items()):
            lines.append(f"#   {E_:g} GeV : {n_} of the 300 (parent, cut, profile) curves")
        lines.append("")
    txt = "\n".join(lines) + "\n"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(txt)
    print(txt)
    print(f"wrote {a.out}")

    if not (a.plot or a.panels or a.grid):
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir = REPO / "figures" / "diskcut" / "paper"
    outdir.mkdir(parents=True, exist_ok=True)

    if a.plot:
        n = len(curves)
        fig, axes = plt.subplots(1, n, figsize=(4.1 * n, 3.5), dpi=160, sharey=True)
        axes = np.atleast_1d(axes)
        for ax, (parent, rows) in zip(axes, curves.items()):
            for prof, ls in zip(PROFILES, ("-", "--")):
                r = [x for x in rows if x[1] == prof]
                if not r:
                    continue
                c = [x[0] for x in r]
                ax.plot(c, [x[3] for x in r], ls, marker="o", ms=4, lw=1.8,
                        color="tab:orange", label=f"{PRETTY[prof]}, halo band")
                ax.plot(c, [x[2] for x in r], ls, marker="s", ms=4, lw=1.8,
                        color="tab:purple", alpha=.85,
                        label=f"{PRETTY[prof]}, GCE band")
            ax.axvline(10, color="0.6", ls=":", lw=1.0)
            ax.set_title(parent.replace("_bubbles_reextracted", ""), fontsize=8.5)
            ax.set_xlabel(r"$|b|_{\rm min}$ [deg]")
            ax.grid(alpha=.22)
            ax.invert_xaxis()
        axes[0].set_ylabel(r"$\sum_{\rm band}\Delta\ln L$   (halo $-$ no-halo)")
        axes[-1].legend(fontsize=6.5, frameon=True)
        fig.tight_layout()
        fig.savefig(outdir / "f_diskcut_dlnl_scan.png", bbox_inches="tight")
        fig.savefig(outdir / "f_diskcut_dlnl_scan.pdf", bbox_inches="tight")
        print(f"wrote {outdir/'f_diskcut_dlnl_scan'}.png / .pdf")

    if a.grid:
        # 7 x 2 grid, one panel per GALPROP variant.
        #   hue    halo profile, gold rho^2 / pink rho^2.5
        #   shade  latitude cut, light |b|>=1 to saturated |b|>=10
        grid = [p for p in GRID_ORDER if p in curves]
        if not grid:
            print("[grid] none of the 14 grid variants are present, skipping")
        else:
            ncol = 2
            nrow = int(np.ceil(len(grid) / ncol))
            fig, axes = plt.subplots(nrow, ncol, figsize=(9.4, 2.05 * nrow),
                                     dpi=170, sharex=True, sharey=True)
            axes = np.atleast_1d(axes).reshape(-1)
            allcuts = sorted({x[0] for p in grid for x in curves[p]})
            ramp = {pr: dict(zip(allcuts, _shade_ramp(h, len(allcuts))))
                    for pr, h in PROFILE_HUES.items()}
            for ax, parent in zip(axes, grid):
                rows = curves[parent]
                ax.axvspan(*GCE_BAND, color="0.55", alpha=.09, zorder=0)
                ax.axvspan(*HALO_BAND, color="0.35", alpha=.07, zorder=0)
                ax.axhline(0, color="0.55", lw=.7, ls=":", zorder=1)
                for cut in allcuts:
                    for prof in PROFILES:
                        q = [x for x in rows if x[0] == cut and x[1] == prof]
                        if not q:
                            continue
                        _, _, _, _, _, _, E, d = q[0]
                        ax.plot(E, d, ls="-", lw=1.25, color=ramp[prof][cut],
                                zorder=3, solid_capstyle="round")
                ax.set_xscale("log")
                ax.grid(alpha=.16)
                ax.set_axisbelow(True)
                ax.text(0.025, 0.95, galprop_label(parent), transform=ax.transAxes,
                        fontsize=6.3, va="top", ha="left", linespacing=1.35,
                        bbox=dict(boxstyle="round,pad=0.32",
                                  fc="#FFF6DC" if parent == BASELINE else "white",
                                  ec="#B8860B" if parent == BASELINE else "0.78",
                                  lw=1.2 if parent == BASELINE else .5, alpha=.95))
            for ax in axes[len(grid):]:
                ax.set_visible(False)
            for ax in axes[len(grid) - ncol:len(grid)]:
                ax.set_xlabel(r"$E$ [GeV]", fontsize=8.5)
            for k in range(0, len(grid), ncol):
                axes[k].set_ylabel(r"$\Delta\ln L$", fontsize=8.5)
            for ax in axes:
                ax.tick_params(labelsize=7.5)
            if a.ylim is not None:
                axes[0].set_ylim(top=a.ylim)   # shared, so one call is enough
                fig.text(0.5, 0.040, f"y-axis capped at {a.ylim:g}; the "
                         "lowest cuts run off the top",
                         ha="center", fontsize=6.8, color="0.45", style="italic")

            from matplotlib.lines import Line2D
            handles, labels = [], []
            for prof in PROFILES:
                handles.append(Line2D([], [], color=PROFILE_HUES[prof], lw=2.6))
                labels.append(PRETTY[prof])
            for cut in allcuts:
                handles.append((Line2D([], [], color=ramp["rho2"][cut], lw=2.6),
                                Line2D([], [], color=ramp["rho2p5"][cut], lw=2.6)))
                labels.append(rf"$|b|\geq{cut:g}^\circ$")
            from matplotlib.legend_handler import HandlerTuple
            fig.legend(handles, labels, loc="lower center",
                       bbox_to_anchor=(0.5, -0.012), ncol=6, fontsize=7.4,
                       frameon=True, framealpha=.95, handlelength=2.4,
                       columnspacing=1.3, labelspacing=0.45,
                       handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)})
            fig.suptitle("Halo likelihood improvement vs inner latitude cut, "
                         "across the 14-model interstellar-emission grid",
                         fontsize=10.5, y=0.998)
            fig.text(0.5, 0.052, "shade encodes the latitude cut, in both colours",
                     ha="center", fontsize=7, color="0.4", style="italic")
            fig.tight_layout(rect=(0, 0.062, 1, 0.985))
            stem = outdir / ("f_diskcut_dlnl_grid14_zoom" if a.ylim else "f_diskcut_dlnl_grid14")
            fig.savefig(f"{stem}.png", bbox_inches="tight")
            fig.savefig(f"{stem}.pdf", bbox_inches="tight")
            print(f"wrote {stem}.png / .pdf")

    if a.panels:
        # One figure per GALPROP variant. Everything in that variant's colour,
        # marker separates the halo profile, shade separates the ROI.
        for i, (parent, rows) in enumerate(curves.items()):
            base = VARIANT_COLOURS[i % len(VARIANT_COLOURS)]
            cuts = sorted({x[0] for x in rows})
            shades = _shade_ramp(base, len(cuts))
            fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=170)
            ax.axvspan(*GCE_BAND, color="0.55", alpha=.11, zorder=0)
            ax.axvspan(*HALO_BAND, color=base, alpha=.10, zorder=0)
            ax.axhline(0, color="0.55", lw=.8, ls=":", zorder=1)
            for cut, sh in zip(cuts, shades):
                for prof, mk in zip(PROFILES, PROFILE_MARKERS):
                    r = [x for x in rows if x[0] == cut and x[1] == prof]
                    if not r:
                        continue
                    _, _, _, _, _, _, E, d = r[0]
                    ax.plot(E, d, marker=mk, ls="-", ms=4.5, lw=1.5, color=sh,
                            mec="white", mew=.5, zorder=3,
                            label=rf"$|b|\geq{cut:g}^\circ$" if prof == PROFILES[0] else None)
            ax.set_xscale("log")
            ax.set_xlabel(r"$E$ [GeV]")
            ax.set_ylabel(r"$\Delta\ln L$   (halo fit $-$ no-halo fit)")
            ax.set_title(parent.replace("_bubbles_reextracted", ""), fontsize=11)
            ax.grid(alpha=.2)
            ax.set_axisbelow(True)
            # band labels along the bottom, clear of the legends at the top right
            for xf, lab, col in ((0.015, "GCE band", "0.42"),
                                 (0.615, "halo band", base)):
                ax.text(xf, 0.015, lab, transform=ax.transAxes, fontsize=7.2,
                        color=col, va="bottom", style="italic")
            roi_leg = ax.legend(fontsize=6.8, frameon=True, ncol=2, loc="upper right",
                                title="ROI", title_fontsize=7, handlelength=1.4,
                                columnspacing=1.0, labelspacing=0.32,
                                borderpad=0.45, framealpha=0.92)
            ax.add_artist(roi_leg)
            from matplotlib.lines import Line2D
            ax.legend(handles=[Line2D([], [], marker=m, ls="-", color=base,
                                      mec="white", ms=6, label=PRETTY[p])
                               for p, m in zip(PROFILES, PROFILE_MARKERS)],
                      fontsize=7.5, frameon=True, loc="lower right")
            fig.tight_layout()
            stem = outdir / f"f_diskcut_dlnl_{parent}"
            fig.savefig(f"{stem}.png", bbox_inches="tight")
            fig.savefig(f"{stem}.pdf", bbox_inches="tight")
            print(f"wrote {stem}.png / .pdf")


if __name__ == "__main__":
    main()
