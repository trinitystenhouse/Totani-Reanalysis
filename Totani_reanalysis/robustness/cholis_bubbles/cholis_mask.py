#!/usr/bin/env python3
r"""
The "4FGLDR4 mask" of Cholis, Hu & Zhong (2026), Sec. III C and Table I, rebuilt on our grid
(cholis_bubbles/the scope note, Sec. 3).

Their rule: every point and extended source of 4FGL-DR4 is masked with a radius that depends on
the energy bin and on the source TS, r_s for TS < 49 and r_l for TS >= 49 (their Table I).

Our choices where their rule does not fix the answer (recorded in the output header and JSON):
  - catalogue: gll_psc_v35.fit (4FGL-DR4), all 7195 rows, point and extended alike, at the
    catalogue position
  - TS: 4FGL-DR4 has no TS column, so TS = Signif_Avg^2, i.e. TS >= 49 <=> Signif_Avg >= 7.
    One row has no Signif_Avg; it is treated as TS >= 49 (the larger radius)
  - energy: each of our 13 bins takes the radii of their bin that contains our bin's
    geometric-mean energy
  - pixels: a pixel is masked if its centre is within the radius, and the pixel containing the
    source is always masked (their smallest radius, 0.053 deg, is below our half-pixel of
    0.0625 deg, so a centre-only rule would sometimes mask nothing)
  - variant `ext`: the same, ANDed with our extended-source footprint mask
    (mask_extended_sources.fits), as a check of how much the extended-source treatment matters

Output (1 = keep, 0 = masked), (13, 960, 960) uint8 on the counts-cube grid:
  fermi_data/totani/processed/templates/mask_cholis4fgl_edep.fits
  fermi_data/totani/processed/templates/mask_cholis4fgl_edep_ext.fits
and cholis_bubbles/C3D_masks.json (radii per bin, sources by class, masked fraction of ROI c).

Usage (from anywhere):  python3 cholis_mask.py [--check-only]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PROC = REPO / "fermi_data/totani/processed"
TDIR = PROC / "templates"
COUNTS = PROC / "counts_ccube_1000to1000000.fits"
PSC = REPO / "fermi_data/totani/templates/gll_psc_v35.fit"
EXT_MASK = TDIR / "mask_extended_sources.fits"
OUT = {"literal": TDIR / "mask_cholis4fgl_edep.fits", "ext": TDIR / "mask_cholis4fgl_edep_ext.fits"}
OUT_JSON = HERE / "C3D_masks.json"

# Their Table I: (E_min, E_max) GeV, r_s (TS < 49), r_l (TS >= 49), deg.
TABLE_I = [
    (0.275, 0.357, 1.125, 3.75), (0.357, 0.464, 0.975, 3.25), (0.464, 0.603, 0.788, 2.63),
    (0.603, 0.784, 0.600, 2.00), (0.784, 1.02, 0.450, 1.50), (1.02, 1.32, 0.375, 1.25),
    (1.32, 1.72, 0.300, 1.00), (1.72, 2.24, 0.225, 0.750), (2.24, 2.91, 0.188, 0.625),
    (2.91, 3.78, 0.162, 0.540), (3.78, 4.91, 0.125, 0.417), (4.91, 10.8, 0.100, 0.333),
    (10.8, 23.7, 0.060, 0.200), (23.7, 51.9, 0.053, 0.175), (51.9, 114.0, 0.053, 0.175),
    (114.0, 928.0, 0.053, 0.175),
]
TS_SPLIT_SIGNIF = 7.0  # sqrt(49)


def radii_for(ectr_gev: np.ndarray) -> list[tuple[int, float, float]]:
    out = []
    for e in ectr_gev:
        hit = [i for i, (lo, hi, _, _) in enumerate(TABLE_I) if lo <= e < hi]
        if len(hit) != 1:
            raise ValueError(f"no Table I bin for E = {e:.3f} GeV")
        i = hit[0]
        out.append((i, TABLE_I[i][2], TABLE_I[i][3]))
    return out


def grid():
    with fits.open(COUNTS) as h:
        hdr = h[0].header.copy()
        eb = h["EBOUNDS"].data
        emin = np.asarray(eb["E_MIN"], float) / 1e6
        emax = np.asarray(eb["E_MAX"], float) / 1e6
    w = WCS(hdr).celestial
    return hdr, w, int(hdr["NAXIS2"]), int(hdr["NAXIS1"]), emin, emax


def unit(l_deg, b_deg):
    l, b = np.radians(l_deg), np.radians(b_deg)
    return np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)], axis=-1)


def catalogue():
    with fits.open(PSC) as h:
        d = h[1].data
        glon = np.asarray(d["GLON"], float)
        glat = np.asarray(d["GLAT"], float)
        sig = np.asarray(d["Signif_Avg"], float)
        ext = np.array([str(x).strip() != "" for x in d["Extended_Source_Name"]])
    high = ~np.isfinite(sig) | (sig >= TS_SPLIT_SIGNIF)
    return glon, glat, high, ext, int((~np.isfinite(sig)).sum())


def build_keep(w, ny, nx, radii, glon, glat, high) -> np.ndarray:
    """(nE, ny, nx) bool keep-mask."""
    yy, xx = np.mgrid[:ny, :nx]
    lg, bg = w.pixel_to_world_values(xx, yy)
    pix = unit(np.asarray(lg), np.asarray(bg))                      # (ny, nx, 3)
    src = unit(glon, glat)                                          # (ns, 3)
    xs, ys = w.world_to_pixel_values(glon, glat)
    own_i, own_j = np.rint(ys).astype(int), np.rint(xs).astype(int)
    on_grid = (own_i >= 0) & (own_i < ny) & (own_j >= 0) & (own_j < nx)
    binsz = abs(float(w.wcs.cdelt[1]))
    keep = np.ones((len(radii), ny, nx), bool)
    rmax = max(max(r[1], r[2]) for r in radii)
    pad = int(np.ceil(rmax / binsz)) + 3                            # rows (latitude)
    # columns: a radius r spans r / cos(b) in longitude on the CAR grid
    cosb = np.cos(np.radians(np.clip(np.abs(glat) + rmax, 0.0, 89.0)))
    padj = np.ceil(rmax / (binsz * cosb)).astype(int) + 3
    for s in range(len(glon)):
        if on_grid[s]:
            i0, j0 = own_i[s], own_j[s]
        else:  # near the grid: clip the box to the grid edge closest to the source
            i0, j0 = int(np.clip(own_i[s], 0, ny - 1)), int(np.clip(own_j[s], 0, nx - 1))
        i1, i2 = max(i0 - pad, 0), min(i0 + pad + 1, ny)
        j1, j2 = max(j0 - padj[s], 0), min(j0 + padj[s] + 1, nx)
        if (abs(i0 - own_i[s]) > pad) or (abs(j0 - own_j[s]) > padj[s]):
            continue  # further from the grid than the largest radius (approximate in pixels; checked below)
        cosd = pix[i1:i2, j1:j2] @ src[s]
        sep = np.degrees(np.arccos(np.clip(cosd, -1.0, 1.0)))
        for k, (_, rs, rl) in enumerate(radii):
            r = rl if high[s] else rs
            keep[k, i1:i2, j1:j2] &= sep > r
            if on_grid[s]:
                keep[k, own_i[s], own_j[s]] = False
    return keep


def roi_c(w, ny, nx):
    yy, xx = np.mgrid[:ny, :nx]
    l, b = w.pixel_to_world_values(xx, yy)
    l = (np.asarray(l) + 180.0) % 360.0 - 180.0
    b = np.asarray(b)
    return (np.abs(l) <= 60) & (np.abs(b) <= 60) & (np.abs(b) >= 10)


def check_discs(keep, w, ny, nx, radii, glon, glat, high, n=300, seed=1) -> dict:
    """Brute force on a random sample of sources: every pixel centre within the radius is masked."""
    yy, xx = np.mgrid[:ny, :nx]
    lg, bg = w.pixel_to_world_values(xx, yy)
    pix = unit(np.asarray(lg), np.asarray(bg))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(glon), size=min(n, len(glon)), replace=False)
    bad = 0
    for s in idx:
        sep = np.degrees(np.arccos(np.clip(pix @ unit(glon[s], glat[s]), -1.0, 1.0)))
        for k, (_, rs, rl) in enumerate(radii):
            bad += int((keep[k] & (sep <= (rl if high[s] else rs))).sum())
    return {"sources_checked": int(len(idx)), "unmasked_pixels_inside_radius": bad, "pass": bad == 0}


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def write(path: Path, keep: np.ndarray, hdr, note: str) -> None:
    h = fits.Header()
    for k in ("CTYPE1", "CRPIX1", "CRVAL1", "CDELT1", "CUNIT1", "CTYPE2", "CRPIX2", "CRVAL2", "CDELT2", "CUNIT2"):
        if k in hdr:
            h[k] = hdr[k]
    h["COMMENT"] = "Keep-mask (1=keep, 0=masked): Cholis, Hu & Zhong 2026 Table I radii, 4FGL-DR4 (gll_psc_v35)"
    h["COMMENT"] = note
    h["CHZTSSIG"] = (TS_SPLIT_SIGNIF, "Signif_Avg split (TS = Signif_Avg^2 = 49)")
    fits.HDUList([fits.PrimaryHDU(keep.astype(np.uint8), header=h)]).writeto(path, overwrite=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-only", action="store_true", help="re-read the written masks and report")
    a = ap.parse_args(argv)
    hdr, w, ny, nx, emin, emax = grid()
    ectr = np.sqrt(emin * emax)
    radii = radii_for(ectr)
    glon, glat, high, ext, n_nan = catalogue()
    if not a.check_only:
        keep = build_keep(w, ny, nx, radii, glon, glat, high)
        write(OUT["literal"], keep, hdr, "all sources at catalogue position, radii only (their stated rule)")
        extm = fits.getdata(EXT_MASK).astype(bool)
        if extm.ndim == 2:
            extm = np.broadcast_to(extm, keep.shape)
        write(OUT["ext"], keep & extm, hdr, "as mask_cholis4fgl_edep.fits, ANDed with mask_extended_sources.fits")
    roi = roi_c(w, ny, nx)
    res = {"catalogue": PSC.name, "n_sources": int(len(glon)), "n_extended": int(ext.sum()),
           "n_ts_ge_49": int(high.sum()), "n_ts_lt_49": int((~high).sum()),
           "n_no_signif_treated_as_high": n_nan,
           "rules": __doc__.split("Our choices")[1].split("Output")[0].strip(),
           "bins": [], "files": {}}
    masks = {k: fits.getdata(p).astype(bool) for k, p in OUT.items()}
    for k in range(len(ectr)):
        i, rs, rl = radii[k]
        res["bins"].append({"k": k, "E_GeV": [float(emin[k]), float(emax[k])], "their_bin": i,
                            "r_s": rs, "r_l": rl,
                            **{f"masked_frac_roi_c_{n}": float(1 - m[k][roi].mean()) for n, m in masks.items()}})
    for n, p in OUT.items():
        res["files"][p.name] = md5(p)
    res["check_discs"] = check_discs(masks["literal"], w, ny, nx, radii, glon, glat, high)
    print("check_discs", res["check_discs"])
    OUT_JSON.write_text(json.dumps(res, indent=1) + "\n")
    for r in res["bins"]:
        print(r["k"], r["E_GeV"], r["their_bin"], r["r_s"], r["r_l"],
              round(r["masked_frac_roi_c_literal"], 4), round(r["masked_frac_roi_c_ext"], 4))
    print(res["files"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
