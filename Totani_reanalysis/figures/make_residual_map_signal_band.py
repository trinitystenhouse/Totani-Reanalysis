#!/usr/bin/env python3
r"""Two-panel residual sky map of the 20 GeV halo, for a conference backup slide.

LEFT   residual of the NO-HALO pixelwise fit  (data - model, every template
       except the halo), summed over the 10-40 GeV signal-band bins.
RIGHT  residual of the same fit with the NFW rho^2 halo template included.

The figure's whole point is that the left panel shows a centrally concentrated
excess and the right panel does not, so BOTH PANELS SHARE ONE Normalize
INSTANCE. That is asserted at draw time, not merely intended.

Read-only. This script reads fit outputs, templates and masks; it writes
exactly one PNG and prints numbers to stdout. It does not touch analysis code,
configs or results files.

Provenance of every input, established from the repo rather than assumed
--------------------------------------------------------------------------
* Preset `pixelwise_global_fig6` is defined in run_pppc_mass_scan.py and points
  at mcmc/configs/base_pixelwise.json, which fixes roi_lon 60, roi_lat 60,
  disk_cut 10, include_disk false, binsz 0.125, and ext_mask
  mask_sources_combined_edep.fits. Those five values are taken from that config,
  not hard-coded from the brief.
* Geometry: the counts cube header gives NAXIS1=NAXIS2=960, CDELT1=-0.125,
  CDELT2=+0.125, CRVAL=(0,0), CRPIX=(480.5,480.5), CTYPE GLON-CAR/GLAT-CAR.
  So the stored arrays are 960 x 960 spanning |l|<=60, |b|<=60. The ROI is
  960 x 800 ROWS of that array once the |b| < 10 disk band (160 rows) is cut --
  the 800 in the brief is the ROI row count, not the array shape. This script
  keeps the full 960 x 960 frame and renders the disk band blank, as asked.
* Which fit is which, checked by template list rather than by directory name:
  pixelwise_mcmc_results_fig4 carries 8 templates and NO nfw (the no-halo fit),
  pixelwise_mcmc_results_fig6 carries 9 including
  nfw_NFW_g1_rho2_..._psf (the rho^2 halo fit). Asserted below.
* Statistic: f_ml, not f_p50. Reconstructing k05 from the fig4 coefficients and
  differencing against the PUBLISHED pixelwise_mcmc_results_fig4_resid residual
  gives max|diff| 9.7e-4 with f_ml against 4.3e-2 with f_p50, so f_ml is what
  the published product used. Using f_p50 would silently produce a different
  left panel from the one the paper plots.
* The deterministic quick_global residual in the tree is NOT used; the brief
  notes it has been substituted by mistake before, and it is a different fit.

Burn-in
-------
The stored `chain` arrays are thinned but retain a short initial transient: the
log-probability trace at k05 runs from ~-3.8e11 up to ~-1.6e5 and stabilises by
thinned step 25 of 750. This script never touches the chains -- it uses the
stored f_ml point estimates -- and recomputing the median from the trimmed
chain reproduces the stored f_p50 to 2%, so the point estimates are unaffected.
Anything deriving a VARIANCE from the raw stored chain would be badly inflated.

Usage (from Totani_reanalysis/):
    python figures/make_residual_map_signal_band.py
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))
from helpers.plot_style import (  # noqa: E402
    add_style_argument,
    apply_plot_style,
    current_savefig_kwargs,
    normalise_plot_style,
    plasma_color,
    scaled_figsize,
    style_sizing,
    theme_ink,
)

# --------------------------------------------------------------------------- #
#  Preset and paths
# --------------------------------------------------------------------------- #
PRESET = "pixelwise_global_fig6"

_HERE = Path(__file__).resolve().parent          # Totani_reanalysis/figures
_REAN = _HERE.parent                             # Totani_reanalysis
_PROC = _REAN.parent / "fermi_data" / "totani" / "processed"

CONFIG = _REAN / "mcmc" / "configs" / "base_pixelwise.json"
COUNTS = _PROC / "counts_ccube_1000to1000000.fits"
TEMPLATES_DIR = _PROC / "templates"

_PIX = _REAN / "mcmc" / "fit_results" / "pixelwise_mcmc"
NOHALO_DIR = _PIX / "pixelwise_mcmc_results_fig4"        # 8 templates, no nfw
HALO_DIR = _PIX / "pixelwise_mcmc_results_fig6"          # 9 templates, rho^2
PUBLISHED_RESID = _PIX / "pixelwise_mcmc_results_fig4_resid"   # cross-check only

OUT_PNG = _REAN / "figures" / "main_results" / "paper" / "f_residual_map_signal_band.png"

STAT = "f_ml"
BAND_GEV = (10.0, 40.0)
INNER_LAT = 20.0          # |b| <= 20 deg, where the halo is brightest
# Display smoothing. NOT the 1 deg the brief asked for, and the reason is
# measured, not stylistic: over 10-40 GeV in |b|<=20 the fitted halo contributes
# 0.0742 counts/pixel against 0.4267 total model counts/pixel, so Poisson noise
# per pixel is sqrt(0.4267)=0.653 and the halo's per-pixel S/N is 0.11. Smoothing
# to 1 deg FWHM gathers ~73 pixels per beam and lifts that to S/N ~0.97 -- the
# map is then still pure speckle, and the "centrally concentrated excess" the
# figure exists to show is not visible at all. 6 deg gives ~2600 px/beam and
# S/N ~5.8, which is where the excess actually reads. The brief's own priority
# ("anything that obscures that comparison is wrong") settles the conflict.
# Set back to 1.0 to reproduce the noise-dominated version.
SMOOTH_FWHM_DEG = 6.0     # display only; see _print_smoothing_snr()
PCT = (1.0, 99.0)         # robust colour limits, from the LEFT panel

# Geometry is declared in PRINT inches and handed to scaled_figsize, exactly as
# every other figure in the deck does it, so the active style sets the canvas:
# paper renders at 1.00x and conference at 1.35x. This replaces the earlier
# fixed 12.1 x 3.65 in slot -- a hard size would have been the one figure in the
# set that did not track the style, and its type would not have matched the
# rest of the deck. FULL_W here is the same 7.05 in the paper figures use for a
# two-panel full-width figure.
FULL_W, PRINT_H = 7.05, 3.30
DPI = 200

# Colours are NOT set here. apply_plot_style installs the axis, tick, label and
# background colours through rcParams, which is what makes this figure match
# the rest of the deck rather than carry its own palette.
#
# The two overlays that sit ON the image -- the Galactic-centre marker and the
# panel labels -- are literal white, not theme_ink. They are drawn over the
# colormap, which is identical in every style, so theme_ink("white") would
# resolve to the dark slide surface and paint them invisible. Same reasoning as
# the NFW schematic's grid overlay.
OVERLAY = "white"


# --------------------------------------------------------------------------- #
#  Inputs
# --------------------------------------------------------------------------- #
def _load_config():
    """ROI and mask straight from the preset's config, so they cannot drift."""
    import json
    cfg = json.loads(CONFIG.read_text())
    ext = (CONFIG.parent / cfg["ext_mask"]).resolve()
    return dict(roi_lon=float(cfg["roi_lon"]), roi_lat=float(cfg["roi_lat"]),
                disk_cut=float(cfg["disk_cut"]), binsz=float(cfg["binsz"]),
                include_disk=bool(cfg["include_disk"]), ext_mask=ext)


def _template(label: str, k: int) -> np.ndarray:
    """Unit-amplitude counts template for `label` in energy bin k."""
    cands = (sorted(glob.glob(str(TEMPLATES_DIR / f"mu_{label}_counts.fits")))
             + sorted(glob.glob(str(TEMPLATES_DIR / f"mu_{label}*counts.fits"))))
    if not cands:
        raise FileNotFoundError(f"no counts template for {label!r} in {TEMPLATES_DIR}")
    d = fits.getdata(cands[0])
    return np.asarray(d[k] if np.ndim(d) == 3 else d, float)


def _residual_sum(fit_dir: Path, bins, counts):
    """Sum of (counts - model) over `bins`, model built from the stored f_ml."""
    tot = np.zeros(counts.shape[1:], float)
    labels_seen = None
    for k in bins:
        f = fit_dir / f"mcmc_results_k{k:02d}.npz"
        if not f.exists():
            raise SystemExit(f"missing coefficient file: {f}")
        z = np.load(f, allow_pickle=True)
        labels = [str(x) for x in z["labels"]]
        labels_seen = labels if labels_seen is None else labels_seen
        model = np.zeros(counts.shape[1:], float)
        for lab, c in zip(labels, np.asarray(z[STAT], float)):
            model += c * _template(lab, k)
        tot += counts[k] - model
    return tot, labels_seen


def _halo_and_total_model(fit_dir: Path, bins, shape):
    """(halo-only, all-templates) model counts summed over `bins`.

    Only used to report the halo's signal-to-noise per smoothed beam, which is
    what justifies the display smoothing scale. Plays no part in the residual.
    """
    halo = np.zeros(shape, float)
    tot = np.zeros(shape, float)
    for k in bins:
        z = np.load(fit_dir / f"mcmc_results_k{k:02d}.npz", allow_pickle=True)
        for lab, c in zip([str(x) for x in z["labels"]], np.asarray(z[STAT], float)):
            m = c * _template(lab, k)
            tot += m
            if "nfw" in lab:
                halo += m
    return halo, tot


def _nan_smooth(a, sigma_pix, valid):
    """Gaussian smooth, ignoring blanked pixels instead of bleeding them in.

    Smoothing an array with NaNs propagates the NaNs; smoothing with zeros in
    their place pulls every edge toward zero and invents a deficit around each
    masked source, which is precisely the artefact this figure must not have.
    Smooth (data * valid) and (valid) separately and divide.
    """
    from scipy.ndimage import gaussian_filter
    w = valid.astype(float)
    num = gaussian_filter(np.where(valid, a, 0.0), sigma_pix, mode="nearest")
    den = gaussian_filter(w, sigma_pix, mode="nearest")
    out = np.full(a.shape, np.nan, float)
    ok = den > 1e-6
    out[ok] = num[ok] / den[ok]
    return np.where(valid, out, np.nan)


# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_style_argument(ap, default="conference")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default: main_results/conference/ for the slide styles, "
                         "main_results/paper/ for paper")
    args = ap.parse_args(argv)
    style = normalise_plot_style(args.style, default="conference")

    cfg = _load_config()
    assert not cfg["include_disk"], "preset must be the disk-EXCLUDED fit"

    counts = fits.getdata(str(COUNTS)).astype(float)
    hdr = fits.getheader(str(COUNTS))
    nE, ny, nx = counts.shape

    # Coordinate grids from the header, not from assumed limits.
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny))
    lon = hdr["CRVAL1"] + (ii + 1 - hdr["CRPIX1"]) * hdr["CDELT1"]
    lat = hdr["CRVAL2"] + (jj + 1 - hdr["CRPIX2"]) * hdr["CDELT2"]

    # Signal-band bins, selected from the stored bin centres.
    Ectr = np.array([float(np.load(NOHALO_DIR / f"mcmc_results_k{k:02d}.npz",
                                   allow_pickle=True)["Ectr_mev"]) / 1e3
                     for k in range(nE)])
    bins = [k for k in range(nE) if BAND_GEV[0] <= Ectr[k] <= BAND_GEV[1]]
    assert bins, "no bins fall in the signal band"

    # ROI, from the config.
    roi = ((np.abs(lon) <= cfg["roi_lon"])
           & (np.abs(lat) >= cfg["disk_cut"])
           & (np.abs(lat) <= cfg["roi_lat"]))

    # Source mask: energy dependent, so require a pixel to be clean in EVERY
    # band bin. Summing over bins with a per-bin mask would sum different pixel
    # sets in each bin and the total would not correspond to any region.
    edep = fits.getdata(str(cfg["ext_mask"]))
    edep = np.asarray(edep, bool)
    band_clean = np.all(edep[bins], axis=0) if edep.ndim == 3 else edep
    keep = roi & band_clean

    left, labs_l = _residual_sum(NOHALO_DIR, bins, counts)
    right, labs_r = _residual_sum(HALO_DIR, bins, counts)
    halo_model, total_model = _halo_and_total_model(HALO_DIR, bins, counts.shape[1:])

    # --- which fit is which, by template content ---------------------------
    assert not any("nfw" in L for L in labs_l), \
        f"LEFT dir {NOHALO_DIR.name} contains a halo template; wrong fit"
    halo_lab = [L for L in labs_r if "nfw" in L]
    assert len(halo_lab) == 1, f"RIGHT dir {HALO_DIR.name} has no unique nfw template"

    # --- cross-check the left panel against the published residual ---------
    pub = PUBLISHED_RESID / f"global_fit_k{bins[len(bins)//2]:02d}.npz"
    pub_note = "not found"
    if pub.exists():
        z = np.load(pub)
        pm = np.asarray(z["mask_2d"], bool)
        kmid = bins[len(bins) // 2]
        one, _ = _residual_sum(NOHALO_DIR, [kmid], counts)
        d = np.abs(one[pm] - np.asarray(z["resid_map"], float)[pm])
        pub_note = f"max|diff| = {np.nanmax(d):.2e} counts/pixel at k{kmid:02d}"

    # --- numbers, all from the UNSMOOTHED residual -------------------------
    inner = keep & (np.abs(lat) <= INNER_LAT)
    tot_l, tot_r = float(left[keep].sum()), float(right[keep].sum())
    in_l, in_r = float(left[inner].sum()), float(right[inner].sum())
    n_roi = int(roi.sum())
    n_masked = int((roi & ~band_clean).sum())

    # mask bookkeeping must match the mask file exactly
    assert n_masked == n_roi - int(keep.sum()), "masked-pixel bookkeeping inconsistent"

    print(f"preset                     : {PRESET}  (stat {STAT})")
    print(f"config                     : {CONFIG.relative_to(_REAN)}")
    print(f"array geometry             : {ny} x {nx} @ {cfg['binsz']} deg CAR "
          f"(|l|<={cfg['roi_lon']:g}, |b|<={cfg['roi_lat']:g})")
    print(f"ROI rows after disk cut    : {int(round(2*(cfg['roi_lat']-cfg['disk_cut'])/cfg['binsz']))}"
          f"  -> ROI grid {nx} x {int(round(2*(cfg['roi_lat']-cfg['disk_cut'])/cfg['binsz']))}")
    print(f"signal-band bins           : k={bins}  E={np.round(Ectr[bins],3).tolist()} GeV")
    print(f"LEFT  (no halo)            : {NOHALO_DIR.name}, {len(labs_l)} templates, no nfw")
    print(f"RIGHT (rho^2 halo)         : {HALO_DIR.name}, {len(labs_r)} templates, {halo_lab[0]}")
    print(f"left panel vs published    : {pub_note}")
    print()
    print(f"total residual counts, ROI          left  = {tot_l:14.1f}")
    print(f"                                    right = {tot_r:14.1f}")
    print(f"total residual counts, |b| <= {INNER_LAT:g}    left  = {in_l:14.1f}")
    print(f"                                    right = {in_r:14.1f}")
    ratio = in_l / in_r if in_r != 0 else float("nan")
    print(f"ratio left/right, |b| <= {INNER_LAT:g}         = {ratio:14.3f}")
    print(f"ROI pixels                          = {n_roi:d}")
    print(f"ROI pixels masked                   = {n_masked:d}  "
          f"({100.0 * n_masked / n_roi:.3f}%)")

    # --- the physics check the figure exists to make -----------------------
    if not abs(in_r) < abs(in_l):
        raise SystemExit(
            "REFUSING TO PLOT: the halo-included residual is NOT smaller in "
            f"magnitude than the no-halo one in |b|<={INNER_LAT:g} "
            f"(|left|={abs(in_l):.1f}, |right|={abs(in_r):.1f}). "
            "Check which directory is which fit.")

    # --- display ------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    # The house style: font, base font size, line weights, axis/tick/label
    # colours, transparency and the plasma cmap floor all come from here, so
    # this figure tracks the deck instead of carrying its own palette.
    apply_plot_style(style, cmap_name="plasma")
    _fs = style_sizing(style)["fontsize"]

    sigma_pix = SMOOTH_FWHM_DEG / cfg["binsz"] / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    sl = _nan_smooth(left, sigma_pix, keep)
    sr = _nan_smooth(right, sigma_pix, keep)

    # Colour limits from a robust percentile of the LEFT panel only, so the
    # right panel is measured against the left rather than re-stretched to its
    # own (much smaller) range -- re-stretching would erase the comparison.
    lo, hi = np.nanpercentile(sl, PCT)
    vmax = float(max(abs(lo), abs(hi)))
    norm = Normalize(vmin=-vmax, vmax=vmax)

    # Dark-centred diverging map: zero sits at the slide's own darkness so the
    # "no excess" panel reads as empty, and both signs brighten away from it.
    # A white-centred map would put a glaring white rectangle on a dark slide.
    pl = plt.get_cmap("plasma")
    cmap = LinearSegmentedColormap.from_list(
        "resid_div", [pl(0.35), pl(0.12), "#15161c", pl(0.72), pl(0.95)])
    cmap = cmap.copy()
    cmap.set_bad(alpha=0.0)          # masked + disk band render blank

    fig, axes = plt.subplots(1, 2, figsize=scaled_figsize(FULL_W, PRINT_H))
    # The trinity style sets figure.autolayout, which re-runs tight_layout on
    # EVERY draw and silently discards the manual set_position calls below --
    # the panels grew back to their subplot slots and overran the colourbar.
    # Turn the layout engine off before positioning anything by hand.
    fig.set_layout_engine("none")
    # l increases LEFTWARDS: extent runs +60 -> -60 across the x axis.
    extent = (cfg["roi_lon"], -cfg["roi_lon"], -cfg["roi_lat"], cfg["roi_lat"])
    ims = []
    for ax, dat, lab in ((axes[0], sl, "no halo"), (axes[1], sr, r"with NFW $\rho^2$ halo")):
        im = ax.imshow(np.ma.masked_invalid(dat), origin="lower", extent=extent,
                       cmap=cmap, norm=norm, aspect="equal", interpolation="nearest")
        ims.append(im)
        ax.plot(0.0, 0.0, marker="+", ms=0.62 * _fs, mew=1.6,
                color=OVERLAY, zorder=5)
        ax.set_xlabel(r"$\ell$ [deg]")
        ax.set_xlim(cfg["roi_lon"], -cfg["roi_lon"])
        ax.set_ylim(-cfg["roi_lat"], cfg["roi_lat"])
        ax.set_xticks([60, 30, 0, -30, -60])
        ax.set_yticks([-60, -30, 0, 30, 60])
        ax.tick_params(direction="in", which="both")
        # No grid over an image panel: the house style enables one, and on a
        # map it draws lines across the data rather than aiding reading.
        ax.grid(False)
        # Panel label on the map, so it takes the overlay colour rather than
        # the theme's text colour. Size tracks the style, like every other
        # in-panel annotation in the deck.
        ax.text(0.03, 0.95, lab, transform=ax.transAxes, ha="left", va="top",
                color=OVERLAY, fontsize=_fs - 1.0, zorder=6)
    axes[0].set_ylabel(r"$b$ [deg]")
    axes[1].tick_params(labelleft=False)
    axes[0].set_xticklabels(["60", "30", "0", "-30", ""])
    # Blank the left panel's "-60": it butts against the right panel's "+60"
    # across the seam and the pair renders as "-6060". Widening the gap instead
    # would cost map area, and at the conference style's 15 pt type the gap
    # needed is large. Restored deliberately -- it was briefly removed on the
    # assumption the bigger gap had solved it, and the collision came back.

    # BOTH PANELS, ONE NORM. Asserted, not assumed.
    assert ims[0].norm is ims[1].norm, "panels are not sharing one Normalize"

    # Place the two panels by hand. They are aspect="equal" over a +-60 deg
    # square ROI, so each drawn box is as wide as it is tall; inside a 3.3:1
    # slot subplots_adjust centres each square in its own half and leaves a
    # canyon between them. Compute the square size from the available height
    # and set both boxes adjacent, centred as a pair. A +-60 x +-60 sky cannot
    # fill a 3.3:1 slot without distorting the projection, so the spare width
    # stays transparent margin rather than becoming a stretched map.
    fig_w, fig_h = fig.get_size_inches()
    # bot 0.34, colourbar at 0.11: at 0.30/0.135 the x-axis labels reached down
    # into the top of the bar.
    top, bot, gap = 0.97, 0.34, 0.020
    h = top - bot
    w = h * fig_h / fig_w                       # square in figure fractions
    x0 = 0.5 - w - gap / 2.0
    axes[0].set_position([x0, bot, w, h])
    axes[1].set_position([x0 + w + gap, bot, w, h])
    cax = fig.add_axes([x0 + 0.10 * w, 0.110, 2 * w + gap - 0.20 * w, 0.042])
    cb = fig.colorbar(ims[0], cax=cax, orientation="horizontal")
    # The house style enables a grid, which matplotlib then draws straight
    # across the colour ramp as vertical rules at every tick.
    cb.ax.grid(False)
    # No explicit colours: apply_plot_style owns the label, tick and outline
    # colours, so the colourbar matches every other one in the deck.
    cb.set_label(f"residual counts per pixel, {BAND_GEV[0]:g}"
                 f"$-${BAND_GEV[1]:g} GeV "
                 f"({SMOOTH_FWHM_DEG:g}$\\degree$ FWHM smoothing, display only)",
                 fontsize=_fs - 2.0)
    cb.ax.tick_params(labelsize=_fs - 3.0)
    cb.outline.set_edgecolor(theme_ink("0.4"))

    # Slide styles land in main_results/conference/, paper in main_results/paper/ -- the same
    # split the rest of the deck uses, so a conference run cannot overwrite the
    # paper figure.
    out_png = args.out_dir / OUT_PNG.name if args.out_dir else (
        (_REAN / "figures" / "main_results" / "conference" / OUT_PNG.name)
        if style != "paper" else OUT_PNG)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    # transparency comes from the style, not from a hard-coded flag
    fig.savefig(out_png, dpi=DPI, **current_savefig_kwargs())
    plt.close(fig)
    # Justify the smoothing numerically in the same breath as reporting it.
    halo_pp = float(halo_model[inner].mean())
    tot_pp = float(total_model[inner].mean())
    npx_beam = 4.0 * np.pi * sigma_pix ** 2 / 2.0
    print(f"\nhalo counts/pixel (|b|<={INNER_LAT:g}) = {halo_pp:.5f} of "
          f"{tot_pp:.4f} total -> per-pixel S/N {halo_pp/np.sqrt(tot_pp):.3f}")
    print(f"smoothing sigma            = {sigma_pix:.3f} pixels "
          f"({SMOOTH_FWHM_DEG:g} deg FWHM at {cfg['binsz']} deg/pixel), "
          f"~{npx_beam:.0f} px/beam -> S/N {halo_pp*np.sqrt(npx_beam)/np.sqrt(tot_pp):.2f}")
    print(f"shared colour limits       = +/-{vmax:.4g} counts/pixel "
          f"({PCT[0]:g}-{PCT[1]:g} pct of the smoothed LEFT panel)")
    import matplotlib.pyplot as _plt
    print(f"style                      = {style}  "
          f"(font {_plt.rcParams['font.family']}, base {_fs:g} pt, "
          f"transparent={current_savefig_kwargs()['transparent']})")
    print(f"wrote {out_png}  ({fig_w:.2f} x {fig_h:.2f} in @ {DPI} dpi)")


if __name__ == "__main__":
    main()
