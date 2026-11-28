#!/usr/bin/env python3
"""Digitise Porter, Johannesson & Moskalenko 2017 (ApJ 846, 67, arXiv:1708.00816) Fig. 8.

What Fig. 8 shows (caption and Sec. 3.3 of the paper, page 13 of the arXiv v1 PDF):
- 3 x 3 Mollweide all-sky maps, Galactic coordinates, (l, b) = (0, 0) at the centre.
- Columns: 10.6 MeV, 1.2 GeV, 79 GeV (the paper's exact planes, from the panel titles of
  Fig. 11, are 10.579315 MeV, 1184.057105 MeV and 78456.78606 MeV).
- Top row: total intensity (pi0 + bremsstrahlung + IC), SA0 source density with the Std ISRF
  (the 2D ISRF of Ackermann et al. 2012), log colour scale, MeV^-1 cm^-2 s^-1 sr^-1.
- Centre row: (SA50 - SA0) / SA0, both with the Std ISRF. Bottom row: (SA100 - SA0) / SA0.
  Linear colour scale -0.3 to +0.3 (jet). The caption says SA100 has features beyond the
  scale near the GC and at l ~ +-30-45 deg, so saturated pixels are censored, not values.
- The gas is the standard 2D (ring) model (paper footnote 9), and the code is GALPROP v56.
  Fig. 8 therefore has NO R12 ISRF and NO 3D gas. R12 enters only in Figs. 10-12.

Each panel is embedded in the PDF as a lossless 1015 x 508 RGB raster (no graticule in the
raster, white outside the ellipse) with a separate 816 x 32 colour-bar raster. This script
reads those rasters (extract with `pdfimages -f 13 -l 13 -png 1708.00816.pdf <prefix>`),
maps every colour to the nearest point of the colour bar's RGB path, inverts the Mollweide
projection and bins onto HEALPix.

Digitisation error (printed per panel): one colour-bar level is 0.6/N_levels in fractional
residual (N_levels is about 253, so 0.0024). Values carry +-half a level. Pixels whose colour
is more than 3 RGB units from the bar path are counted and dropped (none in Fig. 8: all
panel colours lie within 1.6 units). Pixels at either end of
the bar are censored (|value| >= 0.3 - one level). Panel resolution is 360/1013 deg per pixel
along the equator. The colour-bar end labels are taken as exactly -0.3 and +0.3, as printed.

Orientation check (--check-ref): the top 1.2 GeV panel is compared with a GALPROP v54 HEALPix
map at the same energy, for l increasing to the left (astronomical convention) and for the
mirror image. The correct orientation must correlate clearly better. Run it once.

Outputs (outside git, the figure is the authors' work): HEALPix FITS of the six residual panels
and a JSON summary of region statistics.
"""
import argparse
import json
import os
import sys

import numpy as np

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    sys.exit("Pillow is required (pip install pillow)")

ENERGIES_MEV = (10.579315, 1184.057105, 78456.78606)
ENERGY_LABELS = ("10.6MeV", "1.2GeV", "79GeV")
# pdfimages order on page 13 (checked 21 Oct 2026 against the rendered page):
# 0,2,4 top row maps, 6,8,10 centre row (SA50), 12,14,16 bottom row (SA100),
# each followed by its colour bar (odd numbers).
PANELS = {
    "SA50": (6, 8, 10),
    "SA100": (12, 14, 16),
}
TOP = (0, 2, 4)
# Top-row log colour-bar ranges, read off the rendered page 13 tick labels.
TOP_LOG_RANGE = ((-6.0, -3.0), (-10.0, -7.0), (-14.0, -11.0))

REGIONS = {
    "roi_l60_b10_60": lambda l, b: (np.abs(l) <= 60) & (np.abs(b) >= 10) & (np.abs(b) <= 60),
    "inner_ring_l20_50_b10_30": lambda l, b: (np.abs(l) >= 20) & (np.abs(l) <= 50) & (np.abs(b) >= 10) & (np.abs(b) <= 30),
    "gc_cap_l10_b10_20": lambda l, b: (np.abs(l) < 10) & (np.abs(b) >= 10) & (np.abs(b) < 20),
    "outer_l90_180_b10": lambda l, b: (np.abs(l) >= 90) & (np.abs(b) >= 10),
    "high_lat_b60": lambda l, b: np.abs(b) >= 60,
    "all_b10": lambda l, b: np.abs(b) >= 10,
}


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.int32)


def colourbar_levels(cb, vmin, vmax):
    """Distinct colours along the bar and the value at the centre of each colour's run."""
    row = cb[cb.shape[0] // 2]
    n = row.shape[0]
    if not np.all(cb == row[None, :, :]):
        raise RuntimeError("colour bar rows differ, not a pure horizontal bar")
    x = vmin + (np.arange(n) + 0.5) / n * (vmax - vmin)
    keys = row[:, 0] * 65536 + row[:, 1] * 256 + row[:, 2]
    uniq, inv = np.unique(keys, return_inverse=True)
    vals = np.array([x[inv == k].mean() for k in range(uniq.size)])
    halfw = np.array([0.5 * (inv == k).sum() * (vmax - vmin) / n for k in range(uniq.size)])
    rgb = np.stack([uniq // 65536, (uniq // 256) % 256, uniq % 256], axis=1)
    return rgb, vals, halfw


def mollweide_inverse(shape, flip=False):
    """(l, b) in deg for each raster pixel and the inside-ellipse mask.

    The ellipse is fitted from the non-white extent of the panel (1..1013 x 1..506 in all
    nine panels of Fig. 8). l increases to the left unless flip=True.
    """
    ny, nx = shape
    return _moll(ny, nx, flip)


def _moll(ny, nx, flip, x0=1, x1=None, y0=1, y1=None):
    x1 = nx - 2 if x1 is None else x1
    y1 = ny - 2 if y1 is None else y1
    xc, yc = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    a, bb = 0.5 * (x1 - x0 + 1), 0.5 * (y1 - y0 + 1)
    jj, ii = np.meshgrid(np.arange(nx), np.arange(ny))
    X = (jj - xc) / a
    Y = (yc - ii) / bb
    inside = X ** 2 + Y ** 2 <= 1.0
    Yc = np.clip(Y, -1, 1)
    th = np.arcsin(Yc)
    lat = np.degrees(np.arcsin(np.clip((2 * th + np.sin(2 * th)) / np.pi, -1, 1)))
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = np.degrees(np.pi * X / np.cos(th))
    lon = lam if flip else -lam
    inside &= np.abs(lam) <= 180.0
    return lon, lat, inside


def decode(img, cb, vmin, vmax, tol=3.0):
    """Value of each raster pixel from the colour bar.

    The panel rasters use colours that sit within 1.6 RGB units of the bar but are not
    always identical to a bar sample (separate 8-bit renderings of the same colour map,
    checked 21 Oct 2026 on all six residual panels). Each distinct panel colour is matched
    to the nearest point of the bar's RGB path, densified 10x by linear interpolation.
    Colours further than `tol` RGB units from the path are rejected (NaN).

    Returns value map, accepted mask, white (background) mask, distance per pixel.
    """
    row = cb[cb.shape[0] // 2].astype(float)
    n = row.shape[0]
    t = np.linspace(0, n - 1, 10 * n)
    path = np.stack([np.interp(t, np.arange(n), row[:, c]) for c in range(3)], axis=1)
    tval = vmin + (t + 0.5) / n * (vmax - vmin)
    flat = img.reshape(-1, 3)
    uniq, inv = np.unique(flat, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    d2 = ((uniq[:, None, :].astype(float) - path[None, :, :]) ** 2).sum(-1)
    k = d2.argmin(axis=1)
    dist = np.sqrt(d2[np.arange(uniq.shape[0]), k])
    uval = np.where(dist <= tol, tval[k], np.nan)
    white_u = np.all(uniq == 255, axis=1)
    uval[white_u] = np.nan
    shape = img.shape[:2]
    val = uval[inv].reshape(shape)
    return val, np.isfinite(val), white_u[inv].reshape(shape), dist[inv].reshape(shape)


def to_healpix(lon, lat, val, nside):
    import healpy as hp
    ok = np.isfinite(val)
    pix = hp.ang2pix(nside, lon[ok], lat[ok], lonlat=True)
    s = np.bincount(pix, weights=val[ok], minlength=hp.nside2npix(nside))
    c = np.bincount(pix, minlength=hp.nside2npix(nside))
    m = np.full(hp.nside2npix(nside), np.nan)
    m[c > 0] = s[c > 0] / c[c > 0]
    return m


def write_map_inplace(path, m):
    """healpy.write_map via a temporary file, then truncate-and-write the target.

    The Cowork mount forbids unlink, so overwrite=True (which deletes first) fails there.
    """
    import tempfile
    import healpy as hp
    with tempfile.TemporaryDirectory() as td:
        tmp = os.path.join(td, "m.fits")
        hp.write_map(tmp, m, coord="G", dtype=np.float64,
                     extra_header=[("SOURCE", "Porter+2017 Fig.8 digitised"), ("QUANT", "(SAx-SA0)/SA0")])
        with open(tmp, "rb") as f:
            data = f.read()
    with open(path, "wb") as f:
        f.write(data)


def region_stats(lon, lat, val, sat):
    out = {}
    for name, sel in REGIONS.items():
        r = sel(lon, lat) & np.isfinite(val)
        v = val[r]
        if v.size == 0:
            out[name] = None
            continue
        out[name] = {
            "n_raster_pixels": int(v.size),
            "mean": float(np.mean(v)),
            "median": float(np.median(v)),
            "p16": float(np.percentile(v, 16)),
            "p84": float(np.percentile(v, 84)),
            "frac_saturated": float(np.mean(sat[r])),
        }
    return out


def check_orientation(prefix, ref_path):
    """Correlate the top 1.2 GeV panel with a v54 HEALPix map (pi0 or total) at 1.2 GeV."""
    import healpy as hp
    from astropy.io import fits
    with fits.open(ref_path) as h:
        spec = np.asarray(h["SKYMAP"].data["Spectra"], dtype=float)
        en = h["ENERGIES"].data
        E = np.asarray(en[en.columns.names[0]], dtype=float)
        nside = int(h["SKYMAP"].header["NSIDE"])
        nest = str(h["SKYMAP"].header["ORDERING"]).strip().upper() == "NESTED"
    k = np.searchsorted(E, ENERGIES_MEV[1])
    w = np.log(ENERGIES_MEV[1] / E[k - 1]) / np.log(E[k] / E[k - 1])
    ref = np.exp((1 - w) * np.log(spec[:, k - 1]) + w * np.log(spec[:, k]))
    img = load_rgb("%s-%03d.png" % (prefix, TOP[1]))
    cb = load_rgb("%s-%03d.png" % (prefix, TOP[1] + 1))
    v, exact, _, _ = decode(img, cb, *TOP_LOG_RANGE[1])
    res = {}
    for flip in (False, True):
        lon, lat, inside = mollweide_inverse(v.shape, flip=flip)
        ok = inside & exact & np.isfinite(v)
        pix = hp.ang2pix(nside, lon[ok], lat[ok], lonlat=True, nest=nest)
        r = np.log10(ref[pix])
        res["flip" if flip else "l_increases_left"] = float(np.corrcoef(v[ok], r)[0, 1])
        if not flip:
            res["median_log10_digitised_minus_ref"] = float(np.median(v[ok] - r))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", required=True, help="pdfimages prefix, e.g. fig8/p13 (files fig8/p13-000.png ...)")
    ap.add_argument("--outdir", required=True, help="output folder (keep it outside git)")
    ap.add_argument("--nside", type=int, default=64)
    ap.add_argument("--check-ref", default=None, help="v54 HEALPix skymap (.gz) for the orientation check")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    import healpy as hp

    summary = {"source": "Porter, Johannesson & Moskalenko 2017, ApJ 846, 67, Fig. 8 (arXiv:1708.00816v1 p. 13)",
               "quantity": "(SAx - SA0)/SA0, total intensity, Std ISRF, 2D gas, GALPROP v56",
               "energies_MeV": ENERGIES_MEV, "panels": {}}
    if args.check_ref:
        summary["orientation_check"] = check_orientation(args.prefix, args.check_ref)
        print("orientation check:", summary["orientation_check"])
        oc = summary["orientation_check"]
        if not oc["l_increases_left"] > oc["flip"] + 0.05:
            sys.exit("Orientation check FAILED: l-increases-left does not beat the mirror image clearly")

    for model, idxs in PANELS.items():
        for e_lab, idx in zip(ENERGY_LABELS, idxs):
            img = load_rgb("%s-%03d.png" % (args.prefix, idx))
            cb = load_rgb("%s-%03d.png" % (args.prefix, idx + 1))
            rgb, vals, halfw = colourbar_levels(cb, -0.3, 0.3)
            v, exact, white, dist = decode(img, cb, -0.3, 0.3)
            lon, lat, inside = mollweide_inverse(v.shape)
            use = inside & ~white
            n_use = int(use.sum())
            n_nomatch = int((use & ~exact).sum())
            v = np.where(use & exact, v, np.nan)
            step = float(np.median(np.diff(np.sort(vals))))
            sat = np.isfinite(v) & (np.abs(v) >= 0.3 - 1.5 * step)
            key = "%s_%s" % (model, e_lab)
            m = to_healpix(lon[np.isfinite(v)], lat[np.isfinite(v)], v[np.isfinite(v)], args.nside)
            write_map_inplace(os.path.join(args.outdir, "fig8_%s_nside%d.fits" % (key, args.nside)), m)
            summary["panels"][key] = {
                "pdf_image_index": idx,
                "n_colour_levels": int(vals.size),
                "level_step": step,
                "quantisation_halfwidth": 0.5 * step,
                "n_pixels_in_ellipse": n_use,
                "frac_colour_rejected": n_nomatch / max(n_use, 1),
                "rgb_distance_p99": float(np.percentile(dist[use], 99)),
                "frac_saturated": float(np.mean(sat[np.isfinite(v)])),
                "regions": region_stats(lon, lat, v, sat),
            }
            p = summary["panels"][key]
            print("%-14s levels=%d step=%.4f no-match=%.4f saturated=%.4f  ROI mean=%+.3f median=%+.3f"
                  % (key, p["n_colour_levels"], step, p["frac_colour_rejected"], p["frac_saturated"],
                     p["regions"]["roi_l60_b10_60"]["mean"], p["regions"]["roi_l60_b10_60"]["median"]))
    with open(os.path.join(args.outdir, "fig8_digitised_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("wrote", args.outdir)


if __name__ == "__main__":
    main()
