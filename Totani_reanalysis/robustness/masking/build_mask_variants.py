#!/usr/bin/env python3
r"""
Build the point-source mask variants for the mask stress test (the scope note, test C)
and record their statistics.

Every variant is a 4FGL-DR4 point-source keep-mask from mcmc/mask_point_sources.py, ANDed with
mask_extended_sources.fits, written to
fermi_data/totani/processed/templates/mask_r2C_<name>.fits (1 = keep, 0 = masked).

Checks made here (scope Sec. 4):
  - `default` rebuilt with the current code equals the published mask_sources_combined_edep.fits
    bit for bit (data array and file md5),
  - the masked ROI fraction rises monotonically down the threshold sequence at fixed radius
    (t3e9_r1 -> t1e9_r1 -> t3e10_r1 -> all_r1), in every energy bin.

Statistics written to robustness/masking/C_masks.json: point sources selected (whole cone and inside
the ROI), masked ROI fraction per energy bin, data counts removed per bin, file md5, and the
R68(E) values the energy-dependent masks use.

ROI as in the fit (run_mcmc.py): pixel centres with |l| <= 60, |b| <= 60, |b| >= 10.

Usage (from Totani_reanalysis/):
    python3 robustness/masking/build_mask_variants.py              # build all, then check
    python3 robustness/masking/build_mask_variants.py --only all_r1
    python3 robustness/masking/build_mask_variants.py --stats-only  # re-read existing masks
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "Totani_reanalysis" / "mcmc"))
from mask_point_sources import _lat_r68_deg, build_combined_mask  # noqa: E402

PROC = REPO / "fermi_data" / "totani" / "processed"
TDIR = PROC / "templates"
COUNTS = PROC / "counts_ccube_1000to1000000.fits"
PSC = REPO / "fermi_data" / "totani" / "templates" / "gll_psc_v35.fit"
EXT_MASK = TDIR / "mask_extended_sources.fits"
PUBLISHED = TDIR / "mask_sources_combined_edep.fits"
OUT_JSON = HERE / "C_masks.json"

ROI_LON, ROI_LAT, DISK_CUT = 60.0, 60.0, 10.0

# name -> build_point_source_mask kwargs. Fixed in the scope note Sec. 3 on 20 Oct.
VARIANTS = {
    "default":     dict(flux_threshold=3e-9, energy_dependent=True, psf_radius_factor=2.0),
    "t3e9_r1":     dict(flux_threshold=3e-9, radius_deg=1.0),
    "t1e9_r1":     dict(flux_threshold=1e-9, radius_deg=1.0),
    "t3e10_r1":    dict(flux_threshold=3e-10, radius_deg=1.0),
    "t3e10_rflux": dict(flux_threshold=3e-10, radius_deg=1.0, scale_radius_with_flux=True, max_radius_deg=2.0),
    "all_r1":      dict(flux_threshold=0.0, radius_deg=1.0),
    "all_edep3":   dict(flux_threshold=0.0, energy_dependent=True, psf_radius_factor=3.0),
}
THRESHOLD_SEQUENCE = ["t3e9_r1", "t1e9_r1", "t3e10_r1", "all_r1"]


def mask_path(name: str) -> Path:
    return TDIR / f"mask_r2C_{name}.fits"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def roi_and_grid():
    with fits.open(COUNTS) as h:
        hdr = h[0].header
        counts = np.asarray(h[0].data, float)
        eb = h["EBOUNDS"].data
        ectr_gev = np.sqrt(np.asarray(eb["E_MIN"], float) * np.asarray(eb["E_MAX"], float)) / 1e6  # keV -> GeV
    wcs = WCS(hdr).celestial
    ny, nx = counts.shape[1:]
    yy, xx = np.mgrid[:ny, :nx]
    lon, lat = wcs.pixel_to_world_values(xx, yy)
    lon = ((lon + 180.0) % 360.0) - 180.0
    roi = (np.abs(lon) <= ROI_LON) & (np.abs(lat) <= ROI_LAT) & (np.abs(lat) >= DISK_CUT)
    return counts, ectr_gev, roi


def catalogue_selection(kw: dict):
    """Sources selected in the 90 deg cone and inside the ROI box, as build_point_source_mask does."""
    with fits.open(PSC) as f:
        cat = f[1].data
    glon = ((np.asarray(cat["GLON"], float) + 180.0) % 360.0) - 180.0
    glat = np.asarray(cat["GLAT"], float)
    flux = np.asarray(cat["Flux1000"], float)
    sel = np.isfinite(flux) & (flux >= float(kw["flux_threshold"]))
    # angular separation from the GC, same 90 deg cone as the mask builder
    cos_sep = np.cos(np.deg2rad(glat)) * np.cos(np.deg2rad(glon))
    sel &= np.rad2deg(np.arccos(np.clip(cos_sep, -1, 1))) <= 90.0
    in_roi = (np.abs(glon) <= ROI_LON) & (np.abs(glat) <= ROI_LAT) & (np.abs(glat) >= DISK_CUT)
    return int(sel.sum()), int((sel & in_roi).sum())


def mask_stats(name: str, counts: np.ndarray, roi: np.ndarray, ectr_gev: np.ndarray) -> dict:
    path = mask_path(name)
    keep = fits.getdata(path).astype(bool)
    if keep.ndim == 2:
        keep = np.broadcast_to(keep[None], counts.shape)
    n_cone, n_roi = catalogue_selection(VARIANTS[name])
    frac = [float(np.mean(~keep[k][roi])) for k in range(counts.shape[0])]
    removed = [float(counts[k][roi & ~keep[k]].sum()) for k in range(counts.shape[0])]
    total = [float(counts[k][roi].sum()) for k in range(counts.shape[0])]
    return {
        "file": f"fermi_data/totani/processed/templates/{path.name}",
        "md5": md5(path),
        "ndim": int(fits.getdata(path).ndim),
        "kwargs": VARIANTS[name],
        "n_sources_cone90": n_cone,
        "n_sources_in_roi": n_roi,
        "Ectr_gev": [round(float(e), 4) for e in ectr_gev],
        "masked_roi_fraction": frac,
        "counts_removed": removed,
        "counts_roi_total": total,
    }


def check_default() -> dict:
    a = fits.getdata(mask_path("default"))
    b = fits.getdata(PUBLISHED)
    same_data = a.shape == b.shape and a.dtype == b.dtype and bool(np.array_equal(a, b))
    return {
        "published": f"fermi_data/totani/processed/templates/{PUBLISHED.name}",
        "published_md5": md5(PUBLISHED),
        "rebuild_md5": md5(mask_path("default")),
        "data_identical": same_data,
        "file_identical": md5(PUBLISHED) == md5(mask_path("default")),
    }


def check_monotonic(stats: dict) -> dict:
    fr = np.array([stats[n]["masked_roi_fraction"] for n in THRESHOLD_SEQUENCE])
    ok = bool(np.all(np.diff(fr, axis=0) > 0))
    return {"sequence": THRESHOLD_SEQUENCE, "strictly_increasing_every_bin": ok}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=list(VARIANTS), default=None)
    ap.add_argument("--stats-only", action="store_true", help="do not rebuild, re-read existing masks")
    a = ap.parse_args(argv)

    names = a.only or list(VARIANTS)
    if not a.stats_only:
        for name in names:
            print(f"=== {name}")
            build_combined_mask(str(COUNTS), str(PSC), str(EXT_MASK), str(mask_path(name)),
                                gc_radius_deg=90.0, **VARIANTS[name])

    counts, ectr_gev, roi = roi_and_grid()
    out = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    out.setdefault("variants", {})
    for name in VARIANTS:
        if mask_path(name).exists():
            out["variants"][name] = mask_stats(name, counts, roi, ectr_gev)
    out["roi"] = {"lon": ROI_LON, "lat": ROI_LAT, "disk_cut": DISK_CUT, "n_pixels": int(roi.sum())}
    out["r68_deg"] = {"Ectr_gev": [round(float(e), 4) for e in ectr_gev],
                      "r68": [round(float(r), 4) for r in _lat_r68_deg(ectr_gev * 1e3)],
                      "note": "mask_point_sources._lat_r68_deg(E_MeV); radius floored at 0.3 deg per plane"}
    out["catalogue"] = {"file": "fermi_data/totani/templates/gll_psc_v35.fit", "md5": md5(PSC)}

    failed = False
    if mask_path("default").exists():
        out["check_default_rebuild"] = check_default()
        failed |= not out["check_default_rebuild"]["data_identical"]
    if all(n in out["variants"] for n in THRESHOLD_SEQUENCE):
        out["check_monotonic"] = check_monotonic(out["variants"])
        failed |= not out["check_monotonic"]["strictly_increasing_every_bin"]
    OUT_JSON.write_text(json.dumps(out, indent=1) + "\n")

    print(f"\nwrote {OUT_JSON.relative_to(REPO)}")
    print(f"{'name':12s} {'n_roi':>6s} " + " ".join(f"{e:>7.1f}" for e in ectr_gev[3:8]) + "   (masked ROI %, k03-k07)")
    for name, s in out["variants"].items():
        print(f"{name:12s} {s['n_sources_in_roi']:6d} " + " ".join(f"{100 * f:7.2f}" for f in s["masked_roi_fraction"][3:8]))
    for key in ("check_default_rebuild", "check_monotonic"):
        if key in out:
            print(key, out[key])
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
