#!/usr/bin/env python3
r"""
f_disk_spectrum_and_lnl, remade per GALPROP variant with every disk cut on it.

Reproduces the two-panel published figure

    (c) pole spectrum   E^2 dN/dE at the Galactic poles
    (d) halo likelihood ln L - ln L(no halo)

for each of the 14 interstellar-emission grid models, with the inner latitude
cut swept from |b| >= 0 (the disk-included configuration) to |b| >= 10 (the
published ROI) drawn on the same axes.

Encoding
--------
    colour   halo profile, gold rho^2 / purple rho^2.5, as in the published figure
    shade    inner latitude cut, light |b| >= 0 to saturated |b| >= 10

Panel (c) uses the repo's own load_halo_spectrum, so the units and the pole
normalisation match the published figure exactly. Panel (d) differences each
halo fit against the no-halo fit AT THE SAME CUT.

WHERE PANEL (d) GETS ITS NUMBERS
--------------------------------
Per bin, the halo/no-halo difference is taken from the PIXELWISE MCMC pair
(mcmc/pixelwise_diskcut, loglike_ml in the npz) wherever both members exist,
and from the deterministic scan otherwise. Pixelwise points are drawn with a
marker; deterministic points are line only. Use --lnl-source to force either.

The pixelwise no-halo arrays cover k00-k09 at every cut (k03-k06 from 15 Sep
2026, k07-k09 and the k00-k02 low bins since), so panel (d) is pixelwise from
1.5 to 169 GeV; only k10-k12 and the cut 0 / cut 10 rows stay deterministic.

Measured over all 1074 pairs, pixelwise/deterministic d lnL has a median of
1.050 and is FLAT in cut (1.044 to 1.066 from cut 1 to cut 9), in profile and
in bin. So the deterministic approximation biases d lnL by a uniform ~5% and
does not distort its shape. This is NOT true of the halo amplitude, which the
deterministic path gets wrong by 1.5 to 2x at low cuts. Amplitude is the
quantity that answers "does the feature survive"; d lnL is not.

Below ~10 GeV the two paths genuinely diverge, 0.68-0.77 over 2.5-7.3 GeV and a
factor ~2 in the lowest bin, disk included, and those bins have no pixelwise
pair. The GCE-band peak lands in the right bin (4.31 GeV) but its HEIGHT is not
reliable. Quote it as a trend.

Usage
-----
    python3 systematics/diskcut_spectrum_lnl_figs.py
    python3 systematics/diskcut_spectrum_lnl_figs.py --parents iem_so_z6_bubbles_reextracted
    python3 systematics/diskcut_spectrum_lnl_figs.py --combined     # one tall stacked file
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
import sys
sys.path.insert(0, str(REPO))

FITROOT = REPO / "mcmc" / "global_systematics"
PXROOT = REPO / "mcmc" / "pixelwise_diskcut"

# {(cut, prof): array of "px" / "det", parallel to the E_lnl array}. Filled by
# collect(), read by draw() to mark which points are posterior quantities.
SRC: dict = {}
LNL_SOURCE = "auto"
GCE_BAND = (1.16, 4.4)
HALO_BAND = (10.0, 40.0)

LABELS = {
    "rho2":   "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno",
    "rho2p5": "nfw_NFW_g1_rho2.5_rs21_R08_rvir402_ns2048_normpole_pheno",
}
PRETTY = {"rho2": r"NFW $\rho^{2}$", "rho2p5": r"NFW $\rho^{2.5}$"}
# gold and purple, matching the published f_disk_spectrum_and_lnl
HUES = {"rho2": "#E8A317", "rho2p5": "#5B2D8E"}
GRID_ORDER = [f"iem_{t}_bubbles_reextracted" for t in (
    "sl_z4", "sl_z6", "sl_z8", "sl_z10", "sl_z6_r20", "sl_z6_tinf", "sl_z6_c5",
    "ss_z4", "ss_z6", "ss_z10", "sy_z4", "sy_z6", "sy_z10", "so_z6")]
SRC = {"sl": "Lorimer", "ss": "SNR", "sy": "Yusifov", "so": "OB stars"}
# The grid model that IS the published baseline: Lorimer z_h=6, R=30, T_S=150 K,
# E(B-V)=2. Verified against baseline_rho2 at cut 10, agreeing to 0.31% across
# the signal band.
BASELINE = "iem_sl_z6_bubbles_reextracted"
LNL_SANITY = 1.0e6

# Photon counts in the ROI per (cut, energy bin), cached by make_roi_counts().
# Needed for panel (e): d lnL is a counts-weighted quantity, and there are ~47x
# more photons at 1.5 GeV than at 20.8 GeV, so the raw d lnL peaks at low energy
# purely on statistical weight. Dividing it out shows where the halo template is
# actually informative per photon, which is the opposite end of the band.
COUNTS_CACHE = REPO / "results" / "global-systematics" / "roi_counts_by_cut.npz"


def galprop_label(name):
    p = name.replace("_bubbles_reextracted", "").split("_")
    src = SRC.get(p[1], p[1])
    zh = next((x[1:] for x in p if x.startswith("z") and x[1:].isdigit()), "?")
    R = 20 if "r20" in p else 30
    Ts = r"$10^5$ K" if "tinf" in p else "150 K"
    ebv = 5 if "c5" in p else 2
    tag = "  \u2605 BASELINE" if name == BASELINE else ""
    return (f"{src}, " rf"$z_h$={zh} kpc" f"{tag}" "\n"
            rf"$R$={R} kpc, $T_S$={Ts}, E(B$-$V)={ebv}")


def roi_counts(cut):
    """Photons in the ROI at this inner latitude cut, per energy bin."""
    if not COUNTS_CACHE.exists():
        raise SystemExit(
            f"missing {COUNTS_CACHE}\nRun make_roi_counts() first:\n"
            "  python3 -c \"import sys;sys.path.insert(0,'systematics');"
            "import diskcut_spectrum_lnl_figs as m;m.make_roi_counts()\"")
    z = np.load(COUNTS_CACHE)
    key = str(int(cut))
    if key not in z:
        return None
    return np.asarray(z[key], float)


def make_roi_counts(cuts=range(0, 11)):
    """Build the counts cache from the counts cube. Run once."""
    from astropy.io import fits
    from astropy.wcs import WCS
    f = REPO.parent / "fermi_data" / "totani" / "processed" / "counts_ccube_1000to1000000.fits"
    h = fits.open(f)
    d = h[0].data
    w = WCS(h[0].header, naxis=2)
    nz, ny, nx = d.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    lon, lat = w.wcs_pix2world(xx, yy, 0)
    lon = np.where(lon > 180, lon - 360, lon)
    roi = (np.abs(lon) <= 60) & (np.abs(lat) <= 60)
    out = {str(int(c)): np.array([float(d[k][roi & (np.abs(lat) >= c)].sum())
                                  for k in range(nz)]) for c in cuts}
    COUNTS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(COUNTS_CACHE, **out)
    print(f"wrote {COUNTS_CACHE}")


def shades(hex_colour, n, lo=0.32, hi=1.0):
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(hex_colour)
    return [tuple(1 - f * (1 - c) for c in (r, g, b)) for f in np.linspace(lo, hi, n)]


def _lnl(path):
    if not path.exists():
        return np.nan
    for line in path.open():
        m = re.search(r"Log-likelihood \(ML\):\s*([+-]?\S+)", line)
        if m:
            return float(m.group(1))
    return np.nan


def loglike_by_bin(name, root=None):
    """{E_GeV: lnL_ML} for one run directory.

    Reads loglike_ml straight out of the npz, which every fit writes, and only
    falls back to parsing the .txt sidecar if that key is absent. The pixelwise
    no-halo runs have no .txt at all, so npz-first is what makes them usable.
    """
    d = (FITROOT if root is None else root) / name
    if not d.is_dir():
        return {}
    out = {}
    for k in range(13):
        npz = d / f"mcmc_results_k{k:02d}.npz"
        if not npz.exists():
            continue
        z = np.load(npz, allow_pickle=True)
        v = float(z["loglike_ml"]) if "loglike_ml" in z.files else _lnl(
            d / f"mcmc_results_k{k:02d}.txt")
        if np.isfinite(v):
            out[round(float(z["Ectr_mev"]) / 1000.0, 6)] = v
    return out


def pole_spectrum(name, prof):
    from make_paper_results_figures import load_halo_spectrum
    d = FITROOT / name
    if not d.is_dir():
        return None
    try:
        s = load_halo_spectrum(d, nfw_label=LABELS[prof], central_stat="f_ml")
    except Exception:
        return None
    return np.asarray(s.E_bins_GeV, float), np.asarray(s.phi, float)


def collect(parent, cuts):
    """{(cut, prof): (E_spec, phi, E_lnl, dlnl)}, and fills SRC in parallel.

    Per bin the difference is taken from the pixelwise MCMC pair where both
    members exist, and from the deterministic scan otherwise. See the module
    docstring for why the two are interchangeable for d lnL and emphatically
    not for the halo amplitude.
    """
    out = {}
    SRC.clear()   # draw() is called per parent immediately after collect()
    want_px = LNL_SOURCE in ("auto", "pixelwise")
    want_det = LNL_SOURCE in ("auto", "deterministic")
    for cut in cuts:
        t = f"{cut:g}"
        nohalo = f"{parent}_bcut{t}_nohalo"
        base_det = loglike_by_bin(nohalo) if want_det else {}
        base_px = loglike_by_bin(nohalo, PXROOT) if want_px else {}
        for prof in LABELS:
            nm = f"{parent}_bcut{t}_{prof}"
            spec = pole_spectrum(nm, prof)
            hal_det = loglike_by_bin(nm) if want_det else {}
            hal_px = loglike_by_bin(nm, PXROOT) if want_px else {}
            if spec is None or not (hal_det or hal_px):
                continue
            E, dl, src = [], [], []
            for e in sorted(set(hal_det) | set(hal_px)):
                for tag, hal, bas in (("px", hal_px, base_px),
                                      ("det", hal_det, base_det)):
                    if e in hal and e in bas and abs(hal[e] - bas[e]) < LNL_SANITY:
                        E.append(e); dl.append(hal[e] - bas[e]); src.append(tag)
                        break
            if not E:
                continue
            out[(cut, prof)] = (spec[0], spec[1], np.array(E), np.array(dl))
            SRC[(cut, prof)] = np.array(src)
    return out


def draw(axc, axd, data, cuts, ramp, axe=None):
    for ax in [x for x in (axc, axd, axe) if x is not None]:
        ax.axvspan(*GCE_BAND, color="#E8A317", alpha=.13, zorder=0)
        ax.axvspan(*HALO_BAND, color="#5B2D8E", alpha=.11, zorder=0)
        ax.axhline(0, color="0.5", lw=.7, ls=":", zorder=1)
        ax.set_xscale("log")
        ax.grid(alpha=.16)
        ax.set_axisbelow(True)
    for cut in cuts:
        for prof in LABELS:
            if (cut, prof) not in data:
                continue
            Es, phi, El, dl = data[(cut, prof)]
            c = ramp[prof][cut]
            axc.plot(Es, phi, "-", lw=1.3, color=c, zorder=3)
            axd.plot(El, dl, "-", lw=1.3, color=c, zorder=3)
            # mark the bins that came from the pixelwise MCMC pair
            s = SRC.get((cut, prof))
            px = np.asarray(s) == "px" if s is not None else np.zeros(len(El), bool)
            if px.any():
                axd.plot(El[px], dl[px], "o", ms=3.0, mfc=c, mec="0.25",
                         mew=.45, ls="none", zorder=4)
            if axe is not None:
                N = roi_counts(cut)
                if N is not None and len(N) == len(Es):
                    idx = [int(np.argmin(np.abs(Es - e))) for e in El]
                    pc = 1e4 * dl / N[idx]
                    axe.plot(El, pc, "-", lw=1.3, color=c, zorder=3)
                    if px.any():
                        axe.plot(El[px], pc[px], "o", ms=3.0, mfc=c, mec="0.25",
                                 mew=.45, ls="none", zorder=4)
    axc.set_ylabel(r"$E^2\,\mathrm{d}N/\mathrm{d}E$ at poles"
                   "\n" r"[MeV cm$^{-2}$ s$^{-1}$ sr$^{-1}$]", fontsize=8)
    axd.set_ylabel(r"$\ln(L)-\ln(L_{\mathrm{no\ halo}})$", fontsize=8)
    if axe is not None:
        axe.set_ylabel(r"$\Delta\ln L$ per $10^4$ photons", fontsize=8)
        axe.set_yscale("log")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--parents", nargs="+", default=None)
    p.add_argument("--outdir", type=Path, default=REPO / "figures" / "diskcut" / "paper" / "by_variant")
    p.add_argument("--per-count", action="store_true",
                   help="add panel (e): d lnL per 10^4 photons in the ROI. The "
                        "raw d lnL peaks at low energy only because ~47x more "
                        "photons live there; per photon the leverage rises with "
                        "energy by a factor 100-230.")
    p.add_argument("--combined", action="store_true",
                   help="one tall stacked file instead of 14 separate ones")
    p.add_argument("--lnl-source", choices=("auto", "pixelwise", "deterministic"),
                   default="auto",
                   help="auto (default) takes each bin from the pixelwise MCMC "
                        "pair where both members exist and the deterministic "
                        "scan otherwise. pixelwise drops every bin with no "
                        "pixelwise no-halo partner, which is everything outside "
                        "k03-k06. deterministic reproduces the pre-15-Sep-2026 "
                        "figures exactly.")
    a = p.parse_args(argv)

    global LNL_SOURCE
    LNL_SOURCE = a.lnl_source

    found = sorted({m.group(1) for d in FITROOT.iterdir()
                    if (m := re.match(r"(.+)_bcut\d+_(?:rho2|rho2p5|nohalo)$", d.name))})
    parents = a.parents or [x for x in GRID_ORDER if x in found]
    if not parents:
        raise SystemExit("no scan fits found; run ./run_diskcut_scan.sh first")
    cuts = sorted({int(m.group(1)) for d in FITROOT.iterdir()
                   if (m := re.match(rf"{re.escape(parents[0])}_bcut(\d+)_", d.name))})
    ramp = {pr: dict(zip(cuts, shades(h, len(cuts)))) for pr, h in HUES.items()}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    a.outdir.mkdir(parents=True, exist_ok=True)

    handles = ([Line2D([], [], color=HUES[p_], lw=2.6, label=PRETTY[p_]) for p_ in LABELS]
               + [Line2D([], [], color=ramp["rho2p5"][c], lw=2.6,
                         label=rf"$|b|\geq{c}^\circ$") for c in cuts])

    if a.combined:
        ncol = 3 if a.per_count else 2
        fig, axes = plt.subplots(len(parents), ncol,
                                 figsize=(4.8 * ncol, 2.0 * len(parents)),
                                 dpi=170, sharex=True)
        for row, parent in enumerate(parents):
            d = collect(parent, cuts)
            draw(axes[row, 0], axes[row, 1], d, cuts, ramp,
                 axe=axes[row, 2] if a.per_count else None)
            axes[row, 0].text(0.03, 0.95, galprop_label(parent), fontsize=6.2,
                              transform=axes[row, 0].transAxes, va="top",
                              bbox=dict(boxstyle="round,pad=0.3",
                                        fc="#FFF6DC" if parent == BASELINE else "white",
                                        ec="#B8860B" if parent == BASELINE else "0.78",
                                        lw=1.1 if parent == BASELINE else .5, alpha=.95))
        for ax in axes[-1]:
            ax.set_xlabel(r"$E$ [GeV]")
        axes[0, 0].set_title("(c) Pole spectrum", fontsize=10)
        axes[0, 1].set_title("(d) Halo likelihood", fontsize=10)
        if a.per_count:
            axes[0, 2].set_title("(e) Halo likelihood per photon", fontsize=10)
        fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=7.2,
                   frameon=True, bbox_to_anchor=(0.5, -0.004))
        fig.tight_layout(rect=(0, 0.028, 1, 1))
        out = a.outdir / ("f_diskcut_spectrum_lnl_percount_all14" if a.per_count
                          else "f_diskcut_spectrum_lnl_all14")
        fig.savefig(f"{out}.png", bbox_inches="tight")
        fig.savefig(f"{out}.pdf", bbox_inches="tight")
        print(f"wrote {out}.png / .pdf")
        return 0

    for parent in parents:
        d = collect(parent, cuts)
        if not d:
            print(f"[skip] {parent}: no data")
            continue
        ncol = 3 if a.per_count else 2
        fig, axs = plt.subplots(1, ncol, figsize=(4.6 * ncol, 3.5), dpi=170)
        axc, axd = axs[0], axs[1]
        axe = axs[2] if a.per_count else None
        draw(axc, axd, d, cuts, ramp, axe=axe)
        axc.set_title("(c) Pole spectrum", fontsize=10.5)
        axd.set_title("(d) Halo likelihood", fontsize=10.5)
        if axe is not None:
            axe.set_title("(e) Halo likelihood per photon", fontsize=10.5)
        for ax in axs:
            ax.set_xlabel(r"$E$ [GeV]")
        fig.suptitle(galprop_label(parent).replace("\n", " · "), fontsize=10, y=1.005)
        fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=7.2,
                   frameon=True, bbox_to_anchor=(0.5, -0.10))
        fig.tight_layout()
        stem = "f_diskcut_spectrum_lnl_percount_" if a.per_count else "f_diskcut_spectrum_lnl_"
        out = a.outdir / f"{stem}{parent.replace('_bubbles_reextracted','')}"
        fig.savefig(f"{out}.png", bbox_inches="tight")
        fig.savefig(f"{out}.pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {out.name}.png / .pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
