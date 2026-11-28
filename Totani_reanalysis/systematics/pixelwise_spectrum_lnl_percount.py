#!/usr/bin/env python3
r"""Published Fig. f_disk_spectrum_and_lnl, plus a per-photon third panel.

WHY THIS EXISTS
---------------
Panel (d) of the published figure plots raw per-bin delta-lnL. Disk-included,
that peaks near 4 GeV, which invites the reading that the halo template earns
its likelihood at low energy -- where the pole spectrum in panel (c) shows no
halo at all. That reading is wrong, and the reason is exposure, not physics:
a Poisson likelihood scales with the number of photons, and the ROI holds
~23x more photons at 1.5 GeV than at 21 GeV (disk-excluded). A tiny per-photon
pull at 1.5 GeV therefore outweighs a large one at 21 GeV.

Panel (e) divides that out: delta-lnL per 10^4 ROI photons, over the SAME
pixels the fit used, with the energy-dependent point-source mask applied.

WHAT PANEL (e) ACTUALLY SHOWS -- READ BEFORE QUOTING IT
-------------------------------------------------------
It is NOT a monotonic rise across the band. Disk-excluded rho^2 goes

    0.29  0.11  0.64  8.3  18.5 | 40  41  61  51  88  80  21  51
    <--- rises ~2 dex --------> | <--- flat, scatter only ------>
     1.5 GeV -> 12 GeV            21 GeV -> 800 GeV

so the honest statement is: the leverage climbs by about two orders of
magnitude up to ~20 GeV and is then UNIFORM to several hundred GeV. Quoting an
endpoint ratio (1.5 GeV vs 170 GeV) implies a trend that is not in the data.

In the small-signal limit delta-lnL/N ~ f^2/2 with f the halo's fractional
share of the ROI photons, so a flat panel (e) at ~50 per 10^4 means f is
roughly energy-independent at ~10% above 20 GeV. The 20 GeV peak in panel (c)
is a peak in the halo's own flux, not in its fractional weight.

The last two or three bins carry <600 photons each. They are noise; the figure
shades them out rather than trusting them.

COUNTS PROVENANCE
-----------------
Built here, not reused from the disk-cut scan cache, because the pixelwise
fits apply mask_sources_combined_edep.fits (energy-dependent, ~2-5% of pixels)
and the scan cache does not. ROI is |l| <= 60, |b| <= 60 with disk_cut 10
(excluded) or include_disk (0), i.e. exactly base_pixelwise.json.

Usage
-----
    python3 systematics/pixelwise_spectrum_lnl_percount.py            # figure
    python3 systematics/pixelwise_spectrum_lnl_percount.py --table    # numbers
    python3 systematics/pixelwise_spectrum_lnl_percount.py --rebuild-counts
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import make_paper_results_figures as M  # noqa: E402

DATA = REPO.parent / "fermi_data" / "totani" / "processed"
COUNTS_CACHE = REPO / "results" / "global-systematics" / "pixelwise_roi_counts_masked.npz"
OUTDIR = REPO / "figures" / "diskcut" / "paper"

# Below this the per-photon ratio is a handful of events divided by a
# near-zero delta-lnL. Shaded out, not deleted.
N_TRUST = 1000.0


def build_counts():
    """ROI photons per energy bin, point-source-masked, for both disk variants."""
    from astropy.io import fits
    from astropy.wcs import WCS

    with fits.open(DATA / "counts_ccube_1000to1000000.fits") as h:
        c = h[0].data.astype(float)
        w = WCS(h[0].header).celestial
        eb = h["EBOUNDS"].data
        # E_MIN/E_MAX are keV in this dataset; the fits report GeV.
        E = np.sqrt(np.array(eb["E_MIN"], float) * np.array(eb["E_MAX"], float)) / 1.0e6

    nE, ny, nx = c.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    lon, lat = w.all_pix2world(xx, yy, 0)
    lon = np.where(lon > 180.0, lon - 360.0, lon)
    keep = fits.getdata(DATA / "templates" / "mask_sources_combined_edep.fits").astype(bool)
    roi = (np.abs(lon) <= 60.0) & (np.abs(lat) <= 60.0)

    out = {}
    for cut, tag in ((10.0, "excl"), (0.0, "incl")):
        sel = roi & (np.abs(lat) >= cut)
        out[tag] = np.array([c[k][sel & keep[k]].sum() for k in range(nE)])
        print(f"  {tag}: {int(sel.sum())} pixels, {out[tag][0]:.4g} photons in the lowest bin")

    COUNTS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(COUNTS_CACHE, E=E, **out)
    print(f"wrote {COUNTS_CACHE}")
    return E, out


def load_counts():
    if not COUNTS_CACHE.exists():
        return build_counts()
    z = np.load(COUNTS_CACHE)
    E = np.asarray(z["E"], float)
    if E.max() > 1.0e4:          # cache written before the keV->GeV fix
        E = E / 1.0e3
    return E, {t: np.asarray(z[t], float) for t in ("excl", "incl")}


def series():
    """(fig_n, with_disk) -> (E, delta-lnL, N, per-1e4) for the four fits."""
    Ec, N = load_counts()
    out = {}
    for fig_n in (6, 5):
        for wd in (False, True):
            E, dl, _ = M._delta_lnl_overlay_series(fig_n, pixelwise=True, with_disk=wd)
            E = np.asarray(E, float)
            n = N["incl" if wd else "excl"][[int(np.argmin(np.abs(Ec - e))) for e in E]]
            out[(fig_n, wd)] = (E, np.asarray(dl, float), n, 1.0e4 * np.asarray(dl, float) / n)
    return out


def table(data):
    for (fig_n, wd), (E, dl, n, r) in data.items():
        prof = "rho^2  " if fig_n == 6 else "rho^2.5"
        print(f"\n--- NFW {prof}  disk {'included' if wd else 'excluded'} ---")
        print(f"{'E [GeV]':>9} {'dlnL':>9} {'N':>10} {'per 1e4':>9}")
        for e, d, ni, ri in zip(E, dl, n, r):
            flag = "  (low N)" if ni < N_TRUST else ""
            print(f"{e:9.2f} {d:9.2f} {ni:10.0f} {ri:9.2f}{flag}")
        ok = n >= N_TRUST
        hi = ok & (E >= 20.0)
        if hi.sum() > 1:
            print(f"  above 20 GeV, trusted bins: median {np.median(r[hi]):.1f}, "
                  f"spread {r[hi].min():.1f}-{r[hi].max():.1f} per 1e4  "
                  f"-> halo fraction f ~ {np.sqrt(2*np.median(r[hi])/1e4):.3f}")


def figure(data, outdir=OUTDIR):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    cols = M.get_cmap_colors(cmap_name="plasma", n=5, start=0.18, end=0.86)
    profiles = [(6, r"$\rho^{2}$", cols[4]), (5, r"$\rho^{2.5}$", cols[0])]
    variants = [(False, "-", lambda c: M._ink("white"), "disk excl."),
                (True, "--", lambda c: c, "disk incl.")]

    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=M._figsize(M.FULL_W, 3.0))

    for fig_n, plab, col in profiles:
        nfw_label = next(q["label"] for q in M.FIG8_PANELS if int(q["fig"]) == fig_n)
        for wd, ls, mfc_of, _ in variants:
            mk = "^" if wd else "o"
            h = M.load_halo_spectrum(M.pixelwise_dir(fig_n, wd),
                                     nfw_label=nfw_label, central_stat="f_p50")
            M._plot_halo_points(axA, h, color=col, marker=mk, label=None,
                                mfc=mfc_of(col), x_shift=1.06 if wd else 1.0,
                                zorder=5 if wd else 6)
            E, dl, n, r = data[(fig_n, wd)]
            axB.plot(E, dl, ls=ls, marker=mk, ms=4.0, lw=1.5, color=col,
                     mfc=mfc_of(col), mec=col, zorder=5 if wd else 6)
            ok = n >= N_TRUST
            axC.plot(E[ok], r[ok], ls=ls, marker=mk, ms=4.0, lw=1.5, color=col,
                     mfc=mfc_of(col), mec=col, zorder=5 if wd else 6)
            axC.plot(E[~ok], np.abs(r[~ok]), ls="", marker=mk, ms=3.4, lw=0,
                     color=col, mfc="none", mec=col, alpha=0.35, zorder=3)

    rho2 = next(q for q in M.FIG8_PANELS if int(q["fig"]) == 6)
    axA.set_ylim(*rho2["ylim"])
    axA.set_yticks(rho2["yticks"])
    axA.set_ylabel(r"$E^2\,\mathrm{d}N/\mathrm{d}E$ at poles"
                   "\n" r"[MeV cm$^{-2}$ s$^{-1}$ sr$^{-1}$]")
    axA.set_title("(c) Pole spectrum")
    M._mathtext_sci_axis(axA, "y")

    axB.set_ylabel(r"$\ln(L)-\ln(L_{\rm no\text{-}halo})$")
    axB.set_title("(d) Halo likelihood")

    axC.set_ylabel(r"$\Delta\ln L$ per $10^{4}$ ROI photons")
    axC.set_title("(e) Halo likelihood per photon")
    axC.set_yscale("log")

    # The low-count tail, shaded rather than cropped so the reader can see
    # where the ratio stops meaning anything. Onset is the first bin below
    # N_TRUST in the disk-EXCLUDED fits, which is the sparser of the two.
    E6, _, n6, _ = data[(6, False)]
    bad = E6[n6 < N_TRUST]
    if bad.size:
        axC.axvspan(float(bad.min()) / 1.15, 1000.0, color=M._ink("0.5"),
                    alpha=0.11, lw=0, zorder=0)
        axC.text(float(bad.min()) * 1.1, 0.03, r"$<10^{3}$ photons",
                 transform=axC.get_xaxis_transform(), rotation=90,
                 ha="left", va="bottom", fontsize=M.ANNOT_FS,
                 color=M._ink("0.42"), zorder=2)

    for ax in (axA, axB, axC):
        if ax is not axC:
            ax.axhline(0.0, color=M._ink("0.5"), lw=0.7, ls=":")
        ax.axvspan(*M.GCE_BAND, lw=0, zorder=0,
                   **M._wash(M.GCE_BAND_COLOR, 0.16, slide_contrast=1.8))
        ax.axvspan(*M.HALO_BAND, lw=0, zorder=0,
                   **M._wash(M.HALO_BAND_COLOR, 0.22, slide_contrast=2.2))
        ax.set_xscale("log")
        ax.set_xlim(1.0, 1000.0)
        ax.set_xlabel(M.XLAB)
        ax.grid(alpha=0.13, which="both")
        ax.tick_params(direction="in", which="both", top=True, right=True)
        at_bottom = ax is axA
        y_lab, va = (0.03, "bottom") if at_bottom else (0.965, "top")
        for (lo, hi), lab, col in ((M.GCE_BAND, "GCE", M.GCE_BAND_COLOR),
                                   (M.HALO_BAND, "halo", M.HALO_BAND_COLOR)):
            ax.text(np.sqrt(lo * hi), y_lab, lab,
                    transform=ax.get_xaxis_transform(), ha="center", va=va,
                    fontsize=M.ANNOT_FS, color=col, zorder=2)

    handles = [Line2D([0], [0], color=c, lw=2.0, marker="o", ms=4.6, mfc=c, mec=c)
               for _, _, c in profiles]
    labels = [f"NFW {lab}" for _, lab, _ in profiles]
    handles += [Line2D([0], [0], color=M._ink("0.35"), lw=1.6, ls=ls,
                       marker="^" if wd else "o", ms=4.6,
                       mfc=M._ink("0.35") if wd else M._ink("white"),
                       mec=M._ink("0.35"), mew=0.9)
                for wd, ls, _, _ in variants]
    labels += [v[3] for v in variants]
    leg = M._style_legend(axB.legend(handles, labels, loc="upper right",
                                     borderpad=0.3, labelspacing=0.25,
                                     fontsize=M.ANNOT_FS, handletextpad=0.4,
                                     handlelength=2.0, **M.LEGEND_KW), zorder=20)
    leg.get_frame().set_alpha(0.93)

    fig.tight_layout()
    return M._save(fig, Path(outdir), "f_disk_spectrum_lnl_percount")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", action="store_true", help="print the numbers too")
    p.add_argument("--rebuild-counts", action="store_true")
    p.add_argument("--outdir", type=Path, default=OUTDIR)
    a = p.parse_args(argv)

    if a.rebuild_counts:
        build_counts()
    data = series()
    if a.table:
        table(data)
    out = figure(data, a.outdir)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
