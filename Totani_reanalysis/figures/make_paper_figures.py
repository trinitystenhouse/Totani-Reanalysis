#!/usr/bin/env python3
r"""
Generate the three result figures referenced by the paper (main.tex), in the
shared "paper" plot style, as PDFs:

  f1_cellwise_spectrum.pdf          -- cellwise 10deg NFW-rho^2 halo (this work),
                                       reproducing the Totani halo.
  f2_global_vs_totani_profiles.pdf  -- global (pixel-level, this work) vs cellwise
                                       for gamma = 2.5, 2, 1.
  f3_disk_toggle.pdf                -- global gamma=2 halo with the disk EXCLUDED
                                       (20 GeV halo) vs INCLUDED (few-GeV peak).

Data provenance (validated tables already on disk):
  cellwise (Totani-proxy) : plots_fig{5,6,7}_10deg/mcmc_fig{N}_f_ml.txt
  global  (this work)      : plots_global_fig{5,6,7}/mcmc_global_f_ml.txt
  global, disk included    : plots_global_fig6_w_disk/mcmc_global_f_ml.txt
The "nfw" column is the halo E^2 dN/dE at the poles [MeV cm^-2 s^-1 sr^-1].
The cellwise fit is this work's reproduction of Totani's method and is used as the
Totani reference throughout the pipeline (no separate digitised published curve exists).

Run: python make_paper_figures.py   [--copy-to /path/to/overleaf/paper_plots]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent           # .../Totani_reanalysis/figures
_REAN = _HERE.parent                                # .../Totani_reanalysis
_DMP = _HERE.parent.parent                          # .../the repository
sys.path.insert(0, str(_DMP))
sys.path.insert(0, str(_DMP / "shared"))

from helpers.plot_style import (  # noqa: E402
    add_style_argument,
    apply_plot_style as _apply_shared_style,
    current_savefig_kwargs,
    get_cmap_colors,
    normalise_plot_style,
    plasma_color,
    scaled_figsize,
    style_sizing,
    theme_ink,
)
from figure_layout import route  # noqa: E402  figures/<analysis>/<paper|conference>/

# profile -> (global dir, cellwise dir, cellwise table tag)
PROFILES = {
    2.5: ("plots_global_fig5", "plots_fig5_10deg", 5),
    2.0: ("plots_global_fig6", "plots_fig6_10deg", 6),
    1.0: ("plots_global_fig7", "plots_fig7_10deg", 7),
}
DISK_INCL_DIR = "plots_global_fig6_w_disk"   # gamma=2, disk included (few-GeV peak)

GLOBAL_C = "#1b1bbf"     # this work, global pixel-level
CELL_C = "#d95f02"       # cellwise (Totani-proxy)
DISK_C = "#6a3d9a"       # disk-included few-GeV component
YLABEL = r"$E^2\,dN/dE$  [MeV cm$^{-2}$ s$^{-1}$ sr$^{-1}$]"
XLABEL = r"$E$ [GeV]"


def _load(table: Path):
    a = np.genfromtxt(table, names=True, comments="#")
    E = np.asarray(a["E_GeV"], float)
    y = np.asarray(a["nfw"], float)
    lo = np.asarray(a["nfw_err_lo"], float) if "nfw_err_lo" in a.dtype.names else np.zeros_like(y)
    hi = np.asarray(a["nfw_err_hi"], float) if "nfw_err_hi" in a.dtype.names else np.zeros_like(y)
    return E, y, np.vstack([lo, hi])


def cellwise(fig_tag):
    return _load(_HERE / f"plots_fig{fig_tag}_10deg" / f"mcmc_fig{fig_tag}_f_ml.txt")


def global_fit(dirname):
    return _load(_HERE / dirname / "mcmc_global_f_ml.txt")


def _style():
    try:
        from helpers.plot_style import apply_plot_style
        apply_plot_style("paper", base_fontsize=10, linewidth=1.5, n_colors=8, cmap_name="plasma")
    except Exception as exc:  # pragma: no cover
        print("  (style fallback:", exc, ")")


def _decorate(ax, *, title=None):
    ax.set_xscale("log")
    ax.axhline(0.0, color="0.6", lw=0.8, zorder=0)
    ax.axvline(20.0, color="0.75", lw=0.8, ls=":", zorder=0)
    ax.grid(True, which="both", alpha=0.15)
    if title:
        ax.set_title(title, fontsize=9)


def fig1(outdir):
    import matplotlib.pyplot as plt
    E, y, err = cellwise(6)
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    ax.errorbar(E, y, yerr=err, fmt="o-", color=CELL_C, lw=1.8, ms=4.5, capsize=2,
                label=r"cellwise $10^\circ$ (this work)")
    _decorate(ax)
    ax.set_xlabel(XLABEL); ax.set_ylabel(YLABEL)
    ax.legend(fontsize=8, frameon=False)
    return _save(fig, outdir, "f1_cellwise_spectrum")


def fig2(outdir):
    import matplotlib.pyplot as plt
    order = [(2.5, r"NFW-$\rho^{2.5}$"), (2.0, r"NFW-$\rho^{2}$"), (1.0, r"NFW-$\rho^{1}$")]
    fig, axes = plt.subplots(3, 1, figsize=(3.4, 7.2), sharex=True)
    for ax, (g, lab) in zip(axes, order):
        gdir, _, ctag = PROFILES[g]
        Ec, yc, ec = cellwise(ctag)
        Eg, yg, eg = global_fit(gdir)
        ax.errorbar(Ec, yc, yerr=ec, fmt="s--", color=CELL_C, lw=1.5, ms=4, capsize=2,
                    label="cellwise (Totani-style)")
        ax.errorbar(Eg, yg, yerr=eg, fmt="o-", color=GLOBAL_C, lw=1.7, ms=4, capsize=2,
                    label="global (this work)")
        _decorate(ax, title=lab)
        ax.set_ylabel(YLABEL, fontsize=9)
    axes[0].legend(fontsize=8, frameon=False)
    axes[-1].set_xlabel(XLABEL)
    return _save(fig, outdir, "f2_global_vs_totani_profiles")


def fig3(outdir):
    import matplotlib.pyplot as plt
    Ex, yx, ex = global_fit(PROFILES[2.0][0])    # disk excluded -> 20 GeV halo
    Ei, yi, ei = global_fit(DISK_INCL_DIR)        # disk included -> few-GeV peak
    Ec, yc, ec = cellwise(6)                        # cellwise reference
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    ax.errorbar(Ec, yc, yerr=ec, fmt="s:", color=CELL_C, lw=1.3, ms=3.5, capsize=2,
                alpha=0.8, label="cellwise (Totani-style)")
    ax.errorbar(Ex, yx, yerr=ex, fmt="o-", color=GLOBAL_C, lw=1.8, ms=4.5, capsize=2,
                label=r"global, disk excl. (20 GeV halo)")
    ax.errorbar(Ei, yi, yerr=ei, fmt="^-", color=DISK_C, lw=1.8, ms=4.5, capsize=2,
                label=r"global, disk incl. (few-GeV)")
    _decorate(ax)
    ax.set_xlabel(XLABEL); ax.set_ylabel(YLABEL)
    ax.legend(fontsize=7.5, frameon=False)
    return _save(fig, outdir, "f3_disk_toggle")


def _save_new(fig, outdir, stem, style):
    """Save a shared-style figure as PDF+PNG, transparent/dark per `style`."""
    import matplotlib.pyplot as plt
    outdir = route(outdir, stem)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = outdir / f"{stem}.{ext}"
        fig.savefig(p, dpi=200, **current_savefig_kwargs())
        paths.append(p)
    plt.close(fig)
    print(f"saved {paths[0]}  (style={style})")
    return paths[0]


# ============================================================================
# Three extra figures, reproduced from data on disk because the ad hoc scripts
# that first drew them are not in the repo. Rendered in the shared paper /
# conference style (helpers.plot_style), unlike fig1-fig3 above which
# keep their own long-standing style call untouched.
# ============================================================================

# ---- 1. disk-cut scan: does the halo amplitude collapse as the cut tightens? -
DISKCUT_ROOT = _REAN / "figures" / "plots_global_systematics"
# Flux-ratio band from the brief ("12-36 GeV halo flux"); the peak-bin search
# uses the wider 10-40 GeV signal band used throughout the pipeline. Over the
# 13 fixed bin centres the two select the same three bins (12.29, 20.76,
# 35.06 GeV), so this is a naming distinction, not a numerical one.
DISKCUT_FLUX_BAND = (12.0, 36.0)
DISKCUT_PEAK_BAND = (10.0, 40.0)
DISKCUT_PUBLISHED_CUT = 10
# Only cuts 0-10 exist on disk (mcmc/write_diskcut_scan_configs.py only ever
# scanned |b|_min DOWN from the published 10 deg to 0). The original ad hoc
# figure also showed cuts 15 and 20 (a widening of the cut beyond the
# published value); no fit directories for those cuts exist anywhere in the
# repo, so they are omitted here rather than fabricated.
DISKCUT_CUTS = list(range(0, 11))
DISKCUT_VARIANTS = [
    ("baseline_rho2", "baseline"),
    ("iem_sl_z6_bubbles_reextracted", r"Lorimer $z_h=6$"),
    ("iem_so_z6_bubbles_reextracted", r"OB-star $z_h=6$"),
]


def _diskcut_halo_spectrum(parent, cut):
    f = DISKCUT_ROOT / f"{parent}_bcut{cut}_rho2" / "mcmc_global_f_ml.txt"
    if not f.exists():
        raise SystemExit(f"missing disk-cut scan input: {f}")
    a = np.genfromtxt(f, names=True, comments="#")
    return np.asarray(a["E_GeV"], float), np.asarray(a["nfw"], float)


def fig_diskcut_scan(outdir, style):
    """Halo amplitude and peak bin vs inner latitude cut, three foreground
    variants. Reproduces f_diskcut_scan_rho2.pdf's two panels from the
    per-cut global fits under figures/plots_global_systematics/."""
    import matplotlib.pyplot as plt

    ratio_of = {}
    peak_of = {}
    for parent, _label in DISKCUT_VARIANTS:
        ratios, peaks = [], []
        for cut in DISKCUT_CUTS:
            E, y = _diskcut_halo_spectrum(parent, cut)
            fb = (E >= DISKCUT_FLUX_BAND[0]) & (E <= DISKCUT_FLUX_BAND[1])
            pb = (E >= DISKCUT_PEAK_BAND[0]) & (E <= DISKCUT_PEAK_BAND[1])
            ratios.append(float(y[fb].sum()))
            peaks.append(float(E[pb][int(np.argmax(y[pb]))]))
        ref = ratios[DISKCUT_CUTS.index(DISKCUT_PUBLISHED_CUT)]
        ratio_of[parent] = [r / ref for r in ratios]
        peak_of[parent] = peaks

    fs = style_sizing(style)["fontsize"]
    colours = get_cmap_colors(cmap_name="plasma", n=len(DISKCUT_VARIANTS),
                              start=0.10, end=0.85)
    fig, axes = plt.subplots(1, 2, figsize=scaled_figsize(7.05, 3.1))
    shade_c, shade_a = ((theme_ink("0.85"), 0.35) if style == "paper"
                        else (theme_ink("0.15"), 0.30))
    for ax in axes:
        ax.axvspan(0, DISKCUT_PUBLISHED_CUT, color=shade_c, alpha=shade_a, lw=0, zorder=0)
        ax.axvline(DISKCUT_PUBLISHED_CUT, color=theme_ink("0.4"), lw=1.0, ls="--", zorder=1)
        ax.set_xlabel(r"inner latitude cut  $|b|_{\rm min}$  [deg]")
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)

    for (parent, label), colour in zip(DISKCUT_VARIANTS, colours):
        axes[0].plot(DISKCUT_CUTS, ratio_of[parent], "-o", ms=4.2, lw=1.7,
                     color=colour, label=label)
        axes[1].plot(DISKCUT_CUTS, peak_of[parent], "-o", ms=4.2, lw=1.7,
                     color=colour, label=label)
    axes[0].axhline(1.0, color=theme_ink("0.6"), lw=0.8, ls=":", zorder=1)
    axes[0].set_ylabel(
        f"{DISKCUT_FLUX_BAND[0]:g}"r"$-$"f"{DISKCUT_FLUX_BAND[1]:g} GeV halo flux / its "
        rf"value at $|b|\geq{DISKCUT_PUBLISHED_CUT:g}\degree$", fontsize=fs - 1.5)
    axes[0].set_title("The halo amplitude does not collapse", fontsize=fs)
    axes[0].text(0.03, 0.05, "no GCE template in the fit", transform=axes[0].transAxes,
                fontsize=fs - 3.5, style="italic", color=theme_ink("0.4"))
    axes[0].legend(fontsize=fs - 3.0, frameon=False)
    axes[1].set_ylabel("peak bin of the recovered halo spectrum  [GeV]", fontsize=fs - 1.5)
    axes[1].set_title("Only the OB-star model switches jobs", fontsize=fs)
    fig.tight_layout()
    return _save_new(fig, outdir, "f_diskcut_scan_reproduction", style)


# ---- 2. coherent single-normalisation electron fit: halo with/without a ----
# ---- fixed-theta electron population held in every bin --------------------
HARDIC_TEMPLATES_DIR = _DMP / "fermi_data" / "totani" / "processed" / "templates"
HARDIC_COUNTS_PATH = _DMP / "fermi_data" / "totani" / "processed" / "counts_ccube_1000to1000000.fits"
HARDIC_EXPO_PATH = _DMP / "fermi_data" / "totani" / "processed" / "expcube_1000to1000000.fits"
HARDIC_BASELINE_DIR = _REAN / "mcmc" / "fit_results" / "quick_global" / "global_fit_results_fig6"
HARDIC_COHERENT_DIR = _REAN / "mcmc" / "hardic_coherent"
HARDIC_ONLY_DIR = _REAN / "mcmc" / "hardic_only"
FIG4_NOHALO_DIR = _REAN / "mcmc" / "fit_results" / "quick_global" / "global_fit_results_fig4"
NFW_LABEL = "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno"
NFW_TEMPLATE = HARDIC_TEMPLATES_DIR / f"mu_{NFW_LABEL}_psf_counts.fits"
NBINS = 13

# Which (tag, theta) pairs to draw. This is an explicit choice, not "the best
# theta by likelihood" -- every theta on the grid fits WORSE than theta=0 for
# both tags (2 dlnL negative throughout), so "best" is trivially theta=0 and
# would draw nothing informative. These are the same two tags and the same
# thetas as the ad hoc hardic_coherent_halo_spectrum.png (whose generating
# script is not in the repo): bulge_burst_l at its highest available theta,
# and scan_t3_g22 (a 3 Myr burst) at two thetas spanning its available grid.
HARDIC_COHERENT_SHOW = [
    ("bulge_burst_l", 1.0, "bulge_burst_l"),
    ("scan_t3_g22", 1.0, "3 Myr burst"),
    ("scan_t3_g22", 3.0, "3 Myr burst"),
]


def _thtag(th):
    return "th" + f"{th:g}".replace(".", "p")


def _hardic_geometry():
    """(counts cube, Ectr [MeV], dE [MeV], ROI mask, per-bin exposure*omega*dE)."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from totani_helpers.totani_io import (
        read_counts_and_ebounds, read_exposure, resample_exposure_logE,
        pixel_solid_angle_map,
    )
    counts, hdr, _Emin, _Emax, Ectr, dE = read_counts_and_ebounds(str(HARDIC_COUNTS_PATH))
    expo, E_exp = read_exposure(str(HARDIC_EXPO_PATH))
    if expo.shape[0] != len(Ectr):
        expo = resample_exposure_logE(expo, E_exp, Ectr)
    w = WCS(hdr).celestial
    omega = pixel_solid_angle_map(w, hdr["NAXIS2"], hdr["NAXIS1"], 0.125)
    z0 = np.load(HARDIC_BASELINE_DIR / "global_fit_k05.npz", allow_pickle=True)
    mask = z0["mask_2d"].astype(bool)
    denom = np.array([np.sum(expo[k][mask] * omega[mask] * dE[k]) for k in range(NBINS)])
    return counts, Ectr, dE, mask, denom


HARDIC_BASELINE_TABLE = _REAN / "figures" / "plots_hardic_only" / "_baseline_halo"
_POLE_CORR = {}


def _pole_correction(denom, Ectr, mask):
    """Per-bin factor that puts the ROI-sum conversion on the same footing as
    every other halo spectrum in the paper and the talks: the mcmc_plotter
    tables (plot_style "totani", exclude_disk_in_plot, ext mask) that label
    the axis "E^2 dN/dE at galactic poles". The factor is
    table_nfw[k] / theta_nfw[k] divided by this module's own ROI-sum
    conversion for the unit NFW template, so any residual mask or ROI
    convention difference (a few per cent) is removed bin by bin and the
    same factor applies to every template. Falls back to 1 if the baseline
    table is missing.
    """
    key = (float(denom[5]), float(mask.sum()))
    if key in _POLE_CORR:
        return _POLE_CORR[key]
    corr = np.ones(NBINS)
    ftab = HARDIC_BASELINE_TABLE / "mcmc_global_f_ml.txt"
    ctab = HARDIC_BASELINE_TABLE / "fit_coefficients_mcmc_global_f_ml.txt"
    if ftab.exists() and ctab.exists():
        with open(ftab) as fh:
            cols = fh.readline().lstrip("#").split()
        flux = np.loadtxt(ftab)[:, cols.index("nfw")]
        with open(ctab) as fh:
            ccols = fh.readline().lstrip("#").split()
        theta = np.loadtxt(ctab)[:, ccols.index("nfw")]
        roi = _hardic_conv_roi(NFW_TEMPLATE, denom, Ectr, mask)
        ok = np.abs(theta) > 1e-3
        corr[ok] = (flux[ok] / theta[ok]) / roi[ok]
        corr[~ok] = np.median(corr[ok])
    _POLE_CORR[key] = corr
    return corr


def _hardic_conv_roi(template_path, denom, Ectr, mask):
    """Unit-template-coefficient -> ROI-mean E^2 dN/dE [MeV cm^-2 s^-1 sr^-1]."""
    from astropy.io import fits
    if not template_path.exists():
        raise SystemExit(f"missing template: {template_path}")
    d = fits.getdata(str(template_path))
    tsum = np.array([np.sum(np.asarray(d[k], float)[mask]) for k in range(NBINS)])
    return tsum / denom * Ectr ** 2


def _hardic_conv(template_path, denom, Ectr, mask):
    """Unit-template-coefficient -> E^2 dN/dE on the paper's "at galactic
    poles" axis, in units of 1e-4 MeV cm^-2 s^-1 sr^-1 (the halo peaks near
    2 on this scale, as in every other spectrum figure)."""
    return _hardic_conv_roi(template_path, denom, Ectr, mask) * _pole_correction(denom, Ectr, mask) * 1e4


def _hardic_load(fit_dir):
    """{k: (loglike_ml, halo_theta_ml, halo_theta_std)} from global_fit_k*.npz."""
    out = {}
    for k in range(NBINS):
        f = fit_dir / f"global_fit_k{k:02d}.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        labs = [str(l) for l in z["labels"]]
        ih = next((i for i, l in enumerate(labs) if l.startswith("nfw")), None)
        if ih is None:
            continue
        out[k] = (float(z["loglike_ml"]), float(z["theta_ml"][ih]), float(z["theta_std"][ih]))
    return out


def fig_hardic_coherent(outdir, style):
    """Halo spectrum with/without a coherent single-energy electron population.

    Reproduces the combined figures/plots_hardic_only/hardic_coherent_halo_
    spectrum.png (generating script not in the repo): the plain halo fit,
    the halo re-fitted alongside each fixed-theta electron template, and the
    electron components themselves, converted to ROI-mean E^2 dN/dE exactly
    as systematics/hardic_coherent_fit.py's report() does.
    """
    import matplotlib.pyplot as plt

    counts, Ectr, _dE, mask, denom = _hardic_geometry()
    E_gev = Ectr / 1e3
    conv_h = _hardic_conv(NFW_TEMPLATE, denom, Ectr, mask)

    A = _hardic_load(HARDIC_BASELINE_DIR)
    if len(A) < NBINS:
        raise SystemExit(f"incomplete baseline fit: {HARDIC_BASELINE_DIR}")
    ll0 = sum(A[k][0] for k in range(NBINS))
    h0 = np.array([A[k][1] for k in range(NBINS)])
    e0 = np.array([A[k][2] for k in range(NBINS)])

    fs = style_sizing(style)["fontsize"]
    fig, ax = plt.subplots(figsize=scaled_figsize(6.2, 4.2))
    ax.axvspan(10, 40, color=plasma_color(0.55), alpha=0.15, lw=0, zorder=0)
    ax.axhline(0, color=theme_ink("0.5"), lw=0.7, zorder=1)
    ax.errorbar(E_gev, h0 * conv_h, e0 * conv_h, fmt="o-", color=plasma_color(0.15),
               ms=4.5, lw=1.8, capsize=2, zorder=3,
               label="halo, no coherent electron population")

    palette = get_cmap_colors(cmap_name="plasma", n=len(HARDIC_COHERENT_SHOW) + 1,
                              start=0.35, end=0.95)[1:]
    hc_conv_cache = {}
    for (tag, theta, label), colour in zip(HARDIC_COHERENT_SHOW, palette):
        d = HARDIC_COHERENT_DIR / tag / _thtag(theta)
        r = _hardic_load(d)
        if len(r) < NBINS:
            raise SystemExit(f"incomplete coherent fit: {d}")
        ll = sum(r[k][0] for k in range(NBINS))
        hb = np.array([r[k][1] for k in range(NBINS)])
        eb = np.array([r[k][2] for k in range(NBINS)])
        ax.errorbar(E_gev, hb * conv_h, eb * conv_h, fmt="s--", color=colour,
                   ms=4.5, lw=1.5, capsize=2, zorder=3,
                   label=rf"halo with {label}, $\theta$={theta:g} "
                         rf"($2\Delta\ln L$={2 * (ll - ll0):+.0f})")
        if tag not in hc_conv_cache:
            hc_conv_cache[tag] = _hardic_conv(
                HARDIC_TEMPLATES_DIR / f"mu_hardic_{tag}_psf_counts.fits", denom, Ectr, mask)
        ax.plot(E_gev, theta * hc_conv_cache[tag], ":", color=colour, lw=1.7, zorder=2,
               label=rf"electron component, {label}, $\theta$={theta:g}")

    ax.set_xscale("log")
    ax.set_xlim(1.2, 1000)
    ax.set_xlabel(r"$E$ [GeV]")
    ax.set_ylabel(r"$E^2\,\mathrm{d}N/\mathrm{d}E$ at galactic poles  [$10^{-4}$ MeV cm$^{-2}$ s$^{-1}$ sr$^{-1}$]",
                 fontsize=fs - 1.5)
    ax.set_title("Halo spectrum with a single-energy electron population held in the fit",
                fontsize=fs)
    ax.legend(fontsize=fs - 4.0, frameon=False)
    fig.tight_layout()
    return _save_new(fig, outdir, "f_hardic_coherent_halo_spectrum", style)


# ---- 3. halo-shaped residual left after a bulge-only (no-halo) fit --------
RESIDUAL_TAGS = [
    ("bulge_burst_l", "bulge_burst_l only"),
    ("bulge_burst_m", "bulge_burst_m only"),
    ("scan_t10_g22", "scan_t10_g22 only (10 Myr)"),
]
_PSF_LABEL_PREFIXES = ("nfw", "hardic")
_PSF_LABELS_EXACT = ("gas", "ics", "loopA", "loopB")


def _hardic_template_map(label, k):
    from astropy.io import fits
    is_psf = label.startswith(_PSF_LABEL_PREFIXES) or label in _PSF_LABELS_EXACT
    cands = []
    if is_psf:
        cands.append(HARDIC_TEMPLATES_DIR / f"mu_{label}_psf_counts.fits")
    cands.append(HARDIC_TEMPLATES_DIR / f"mu_{label}_counts.fits")
    for p in cands:
        if p.exists():
            d = fits.getdata(str(p))
            return np.asarray(d[k] if np.ndim(d) == 3 else d, float)
    hits = sorted(HARDIC_TEMPLATES_DIR.glob(f"mu_{label}*counts.fits"))
    if not hits:
        raise SystemExit(f"no counts template for label {label!r} in {HARDIC_TEMPLATES_DIR}")
    d = fits.getdata(str(hits[0]))
    return np.asarray(d[k] if np.ndim(d) == 3 else d, float)


def _fit_labels_and_fml(fit_dir, k):
    f = fit_dir / f"mcmc_results_k{k:02d}.npz"
    if not f.exists():
        raise SystemExit(f"missing coefficient file: {f}")
    z = np.load(f, allow_pickle=True)
    return [str(l) for l in z["labels"]], np.asarray(z["f_ml"], float)


def _model_map(fit_dir, k):
    labels, fml = _fit_labels_and_fml(fit_dir, k)
    m = None
    for lab, c in zip(labels, fml):
        t = c * _hardic_template_map(lab, k)
        m = t if m is None else m + t
    return m


def _rho2_projected_residual(fit_dir, counts, nfw_by_k, mask, conv_h):
    """Per-bin (data - model), projected onto the unit NFW rho^2 template by
    least squares (a matched filter), then converted to ROI-mean E^2 dN/dE by
    the same normalisation the halo coefficient itself uses. This is an
    explicit choice made to reproduce the missing ad hoc script's "rho^2-
    projected residual" axis: no generating code for that figure survives in
    the repo, so the projection is defined here rather than assumed.
    """
    out = np.zeros(NBINS)
    for k in range(NBINS):
        resid = counts[k] - _model_map(fit_dir, k)
        nt = nfw_by_k[k]
        den = float(np.sum(nt[mask] ** 2))
        amp = float(np.sum(resid[mask] * nt[mask])) / den if den else np.nan
        out[k] = amp * conv_h[k]
    return out


HARDIC_COHERENT_ALL = [
    ("bulge_burst_l", "bulge ISRF burst, 6 kpc", [0.1, 0.3, 1.0]),
    ("scan_t3_g22", "3 Myr burst, bulge ISRF", [0.3, 1.0, 3.0, 10.0]),
]


def fig_hardic_coherent_all(outdir, style):
    """Every coherent-fit theta on one graph, one panel per template.

    Solid lines: the halo spectrum re-fitted with the electron template held
    at theta (x1e52 erg) in every bin, coloured from small to large theta.
    Dotted lines: the fixed electron component itself. theta = 0 is the plain
    halo fit. The legend carries 2 dlnL relative to theta = 0, summed over the
    13 bins. Data: mcmc/hardic_coherent/<tag>/th<theta>/global_fit_k*.npz.
    """
    import matplotlib.pyplot as plt

    counts, Ectr, _dE, mask, denom = _hardic_geometry()
    E_gev = Ectr / 1e3
    conv_h = _hardic_conv(NFW_TEMPLATE, denom, Ectr, mask)
    A = _hardic_load(HARDIC_BASELINE_DIR)
    ll0 = sum(A[k][0] for k in range(NBINS))
    h0 = np.array([A[k][1] for k in range(NBINS)])
    e0 = np.array([A[k][2] for k in range(NBINS)])

    fs = style_sizing(style)["fontsize"]
    fig, axes = plt.subplots(1, len(HARDIC_COHERENT_ALL), figsize=scaled_figsize(11.0, 4.3), sharey=True)
    for ax, (tag, label, thetas) in zip(np.atleast_1d(axes), HARDIC_COHERENT_ALL):
        thetas = [t for t in thetas if (HARDIC_COHERENT_DIR / tag / _thtag(t) / "global_fit_k12.npz").exists()]
        conv_c = _hardic_conv(HARDIC_TEMPLATES_DIR / f"mu_hardic_{tag}_psf_counts.fits", denom, Ectr, mask)
        ax.axvspan(10, 40, color=plasma_color(0.55), alpha=0.15, lw=0, zorder=0)
        ax.axhline(0, color=theme_ink("0.5"), lw=0.7, zorder=1)
        ax.errorbar(E_gev, h0 * conv_h, e0 * conv_h, fmt="o-",
                    color=("#222222" if style == "paper" else "#F2EFF7"),
                    ms=4.0, lw=1.8, capsize=2, zorder=4, label=r"halo, $\theta = 0$")
        palette = get_cmap_colors(cmap_name="plasma", n=len(thetas), start=0.15, end=0.9)
        for theta, colour in zip(thetas, palette):
            r = _hardic_load(HARDIC_COHERENT_DIR / tag / _thtag(theta))
            ll = sum(r[k][0] for k in range(NBINS))
            hb = np.array([r[k][1] for k in range(NBINS)])
            eb = np.array([r[k][2] for k in range(NBINS)])
            ax.errorbar(E_gev, hb * conv_h, eb * conv_h, fmt="s-", color=colour, ms=3.5, lw=1.4,
                        capsize=1.5, zorder=3,
                        label=rf"halo, $\theta$ = {theta:g}  ($2\Delta\ln L$ = {2 * (ll - ll0):+.0f})")
            ax.plot(E_gev, theta * conv_c, ":", color=colour, lw=1.6, zorder=2)
        ax.set_xscale("log")
        ax.set_xlim(1.2, 1000)
        ax.set_xlabel(r"$E$ [GeV]")
        ax.set_title(f"{label}: dotted = electron component at each " + r"$\theta$", fontsize=fs - 1)
        ax.legend(fontsize=fs - 4.0, frameon=False, loc="lower right")
    np.atleast_1d(axes)[0].set_ylabel(r"$E^2\,\mathrm{d}N/\mathrm{d}E$ at galactic poles  [$10^{-4}$ MeV cm$^{-2}$ s$^{-1}$ sr$^{-1}$]",
                                      fontsize=fs - 1.5)
    fig.suptitle(r"Coherent electron population held at fixed $\theta$ ($\times 10^{52}$ erg) in all 13 bins",
                 fontsize=fs)
    fig.tight_layout()
    return _save_new(fig, outdir, "f_hardic_coherent_all_theta", style)


def fig_hardic_residual(outdir, style):
    """Halo-shaped residual left after a bulge-only (halo-removed) fit.

    Reproduces figures/plots_hardic_only/hardic_only_halo_shaped_residual.png
    (generating script not in the repo). Left panel: rho^2-projected residual
    spectrum for the no-halo/no-injected fit and each halo-removed hard-IC
    tag, against the halo reference. Right panel: the spectrum each template
    is actually assigned, free per bin.
    """
    import matplotlib.pyplot as plt
    from astropy.io import fits

    counts, Ectr, _dE, mask, denom = _hardic_geometry()
    E_gev = Ectr / 1e3
    conv_h = _hardic_conv(NFW_TEMPLATE, denom, Ectr, mask)
    nfw_cube = fits.getdata(str(NFW_TEMPLATE))
    nfw_by_k = [np.asarray(nfw_cube[k], float) for k in range(NBINS)]

    A = _hardic_load(HARDIC_BASELINE_DIR)
    if len(A) < NBINS:
        raise SystemExit(f"incomplete baseline fit: {HARDIC_BASELINE_DIR}")
    halo_ref = np.array([A[k][1] for k in range(NBINS)]) * conv_h

    if not (FIG4_NOHALO_DIR / "mcmc_results_k05.npz").exists():
        raise SystemExit(f"missing no-halo/no-injected fit: {FIG4_NOHALO_DIR}")
    resid_nohalo = _rho2_projected_residual(FIG4_NOHALO_DIR, counts, nfw_by_k, mask, conv_h)
    # Reference curve for the LEFT panel: the same rho^2-projected residual,
    # but computed on the fit that actually HAS the halo template (fig6). It
    # should sit near zero -- the halo already explains the excess -- and
    # that near-zero line is what calibrates how much residual the halo-
    # removed fits still carry. It is not the halo's own recovered flux
    # (that curve is `halo_ref`, used in the RIGHT panel instead).
    resid_halo_included = _rho2_projected_residual(HARDIC_BASELINE_DIR, counts, nfw_by_k,
                                                    mask, conv_h)

    fs = style_sizing(style)["fontsize"]
    fig, axes = plt.subplots(1, 2, figsize=scaled_figsize(7.05, 3.3))
    for ax in axes:
        ax.axvspan(10, 40, color=plasma_color(0.55), alpha=0.13, lw=0, zorder=0)
        ax.axhline(0, color=theme_ink("0.5"), lw=0.7, zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(1.2, 1000)
        ax.set_xlabel(r"$E$ [GeV]")
        ax.grid(alpha=0.18)
        ax.set_axisbelow(True)

    axes[0].plot(E_gev, resid_nohalo, "o-", color=plasma_color(0.15), ms=4.2, lw=1.7,
                zorder=3, label="no halo, no injected")

    palette = get_cmap_colors(cmap_name="plasma", n=len(RESIDUAL_TAGS), start=0.35, end=0.92)
    hc_curves = []
    for (tag, label), colour in zip(RESIDUAL_TAGS, palette):
        fit_dir = HARDIC_ONLY_DIR / tag
        if not (fit_dir / "mcmc_results_k05.npz").exists():
            raise SystemExit(f"missing hardic_only fit: {fit_dir}")
        resid = _rho2_projected_residual(fit_dir, counts, nfw_by_k, mask, conv_h)
        axes[0].plot(E_gev, resid, "o-", color=colour, ms=4.2, lw=1.7, zorder=3, label=label)

        labs0, _ = _fit_labels_and_fml(fit_dir, 5)
        hc_label = next(l for l in labs0 if l.startswith("hardic"))
        theta = np.zeros(NBINS)
        for k in range(NBINS):
            labs, fml = _fit_labels_and_fml(fit_dir, k)
            theta[k] = fml[labs.index(hc_label)]
        conv_c = _hardic_conv(HARDIC_TEMPLATES_DIR / f"mu_{hc_label}_psf_counts.fits",
                              denom, Ectr, mask)
        hc_curves.append((label, colour, theta * conv_c))

    axes[0].plot(E_gev, resid_halo_included, "o-",
                color=(theme_ink("0.55") if style != "paper" else "0.35"),
                ms=3.6, lw=1.3, alpha=0.9, zorder=2, label=r"halo $\rho^2$ (reference)")
    axes[0].set_ylabel(r"$\rho^2$-projected residual at galactic poles" "\n" r"[$10^{-4}$ MeV cm$^{-2}$ s$^{-1}$ sr$^{-1}$]", fontsize=fs - 2.5)
    axes[0].set_title("Halo-shaped residual left after each fit", fontsize=fs)
    axes[0].legend(fontsize=fs - 4.0, frameon=False)

    axes[1].plot(E_gev, halo_ref, "o-", color=plasma_color(0.15), ms=4.2, lw=1.7, zorder=3,
                label=r"halo $\rho^2$ (fig6 co-fit)")
    for label, colour, y in hc_curves:
        axes[1].plot(E_gev, y, "o-", color=colour, ms=4.2, lw=1.7, zorder=3,
                    label=f"{label.split(' only')[0]}, halo removed")
    axes[1].set_ylabel(r"fitted component at galactic poles" "\n" r"[$10^{-4}$ MeV cm$^{-2}$ s$^{-1}$ sr$^{-1}$]", fontsize=fs - 2.5)
    axes[1].set_title("Spectrum each template is assigned (free per bin)", fontsize=fs)
    axes[1].legend(fontsize=fs - 4.0, frameon=False)

    fig.tight_layout()
    return _save_new(fig, outdir, "f_hardic_only_halo_shaped_residual", style)


def _save(fig, outdir, stem):
    fig.tight_layout()
    outdir = route(outdir, stem)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = outdir / f"{stem}.{ext}"
        fig.savefig(p, dpi=220, bbox_inches="tight")
        paths.append(p)
    import matplotlib.pyplot as plt
    plt.close(fig)
    print("saved", paths[0])
    return paths[0]


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=_HERE / "paper_figures")
    ap.add_argument("--copy-to", type=Path, default=None,
                    help="also copy the three PDFs into this directory (e.g. overleaf paper_plots)")
    add_style_argument(ap, default="paper")
    args = ap.parse_args(argv)

    _style()
    pdfs = [fig1(args.out_dir), fig2(args.out_dir), fig3(args.out_dir)]

    # Extra figures (disk-cut scan, hardic coherent fit, hardic residual),
    # rendered in the shared paper/conference style AFTER fig1-fig3 are drawn
    # and saved, so switching --style never touches fig1-fig3's own long-
    # standing appearance or output location.
    style = normalise_plot_style(args.style, default="paper")
    _apply_shared_style(style, cmap_name="plasma")
    new_outdir = (_REAN / "figures" / "conference_figs") if style != "paper" \
        else (_REAN / "figures" / "paper_figures")
    fig_diskcut_scan(new_outdir, style)
    fig_hardic_coherent(new_outdir, style)
    fig_hardic_coherent_all(new_outdir, style)
    fig_hardic_residual(new_outdir, style)

    if args.copy_to:
        args.copy_to.mkdir(parents=True, exist_ok=True)
        for p in pdfs:
            shutil.copy2(p, args.copy_to / p.name)
            print("copied ->", args.copy_to / p.name)


if __name__ == "__main__":
    main()
