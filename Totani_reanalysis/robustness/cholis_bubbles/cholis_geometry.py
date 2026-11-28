#!/usr/bin/env python3
r"""
Geometric templates of the Cholis, Hu & Zhong (2026) Fermi Bubble model, built from their geometry
with our own code (cholis_bubbles/the scope note, Stage T), so the geometry can be varied and
re-derived on any foreground.

Components (their Sec. V and App. B):
  flat     Flat Bubbles: uniform intensity on the sky inside an edge outline. An outline is a list
           of (b_lo, b_hi, l_edge) strips, one entry for each side of each strip (their App. B
           format, a8_cholis_templates.EDGES_E for edges E). Two transforms for scans:
           l_scale (both edges times a factor) and l_shift (both edges moved in l)
  cocoons  a pair of uniform-emissivity spheroids, semi-axis a along the unit axis
           n = (sin t cos p, sin t sin p, cos t) (pitch t, yaw p), semi-axis b across it, centres at
           +-z0 n. The south one (centre at -z0 n) has emissivity ratio eps_S/eps_N times the north
  inner    Inner Bubbles: two spheroids, semi-axis a along Z, b along X and Y, centres (0, 0, +-z0),
           equal emissivity, set to zero outside the Flat Bubble outline
Galactocentric frame: X from the Sun to the Galactic Centre, Z to the north Galactic pole, Y to
l = +90, the Sun at (-r_sun, 0, 0) with r_sun = 8.5 kpc (their convention, a8_cholis_templates.COCOON).
A uniform-emissivity volume gives an intensity proportional to the line-of-sight chord length,
computed exactly (ray-spheroid intersection), averaged over n_sub x n_sub points per pixel.

Spectrum: one free normalisation per energy bin in every fit, so the template's spectral shape only
matters inside a bin. Each template is given E^-2 photon spectrum, normalised so that 1 kpc of path
(ellipsoids) or the flat intensity has E^2 dN/dE = 1e-7 GeV cm^-2 s^-1 sr^-1. Fitted coefficients
are therefore in units of that reference. Fluxes are reported from coefficient x template, as their
Table IX, never from the coefficient alone.

Subcommands
  build    write mu_<label>_counts.fits and _psf_counts.fits for one geometry
  gate-t   Stage T gate: our templates at their published geometry against their public maps
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "common"))
import a8_cholis_templates as a8  # noqa: E402

R_SUN = 8.5
REF_E2F = 1e-7       # GeV cm^-2 s^-1 sr^-1 at the reference path or flat intensity
REF_INDEX = 2.0      # photon index of the reference spectrum


# ----------------------------------------------------------------------------- geometry

@dataclass
class Spheroids:
    a: float                 # kpc, semi-axis along the symmetry axis
    b: float                 # kpc, semi-axis across it
    z0: float                # kpc, centres at +-z0 n
    pitch: float = 0.0       # deg
    yaw: float = 0.0         # deg
    south_over_north: float = 1.0

    def axis(self) -> np.ndarray:
        t, p = np.radians(self.pitch), np.radians(self.yaw)
        return np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])


@dataclass
class Outline:
    """Either edge rows (their App. B format, the default: edges E) or closed polygons in (l, b) deg
    (one per hemisphere: Su et al. 2010 Table 1, or the hand outline read off Totani's Fig. 1)."""
    rows: list = field(default_factory=lambda: list(a8.EDGES_E))
    l_scale: float = 1.0
    l_shift: float = 0.0
    name: str = "E"
    polygons: list | None = None


# Su, Slatyer & Finkbeiner 2010 (ApJ 724, 1044, arXiv:1005.5480) Table 1, "North bubble" and "South
# bubble" (l, b) deg, in their order (closed paths). Ref. [19] of Cholis, Hu & Zhong (2026).
# Transcribed 27 Oct 2026 from the arXiv PDF, page 15 (pdftotext -layout), every vertex checked.
SU2010_NORTH = [(0.0, 0.0), (-9.9, 5.0), (-14.2, 10.0), (-14.5, 15.0), (-17.0, 20.0), (-22.3, 25.0),
                (-22.6, 30.0), (-21.1, 35.0), (-19.9, 40.0), (-13.6, 45.0), (-3.0, 50.0), (1.5, 50.0),
                (8.7, 45.0), (12.3, 40.0), (15.4, 35.0), (17.0, 30.0), (18.3, 25.0), (18.5, 20.0),
                (18.4, 15.0), (16.0, 10.0), (12.0, 5.0)]
SU2010_SOUTH = [(5.5, -5.0), (10.7, -10.0), (12.9, -15.0), (15.0, -20.0), (16.3, -25.0), (16.0, -30.0),
                (15.5, -35.0), (15.0, -40.0), (15.0, -45.0), (10.6, -50.0), (3.7, -52.5), (-6.3, -53.5),
                (-13.8, -50.0), (-21.8, -45.0), (-25.3, -40.0), (-26.7, -35.0), (-26.3, -30.0),
                (-25.6, -25.0), (-23.0, -20.0), (-18.8, -15.0), (-13.8, -10.0)]


def su2010_outline() -> "Outline":
    return Outline(name="Su2010", polygons=[SU2010_NORTH, SU2010_SOUTH])


def hand_outline(vdir: Path | None = None) -> "Outline":
    """Our hand outline (9 vertices per hemisphere read off Totani 2025 Fig. 1), the flat outline of our
    own bubble templates (fermi_data/totani/templates/bubble_vertices_{north,south}.txt)."""
    vdir = vdir or (HERE.parents[2] / "fermi_data/totani/templates")
    polys = [np.loadtxt(vdir / f"bubble_vertices_{h}.txt", comments="#").tolist() for h in ("north", "south")]
    return Outline(name="hand", polygons=polys)


COCOONS_PUBLISHED = Spheroids(a=2.0, b=1.0, z0=3.5, pitch=35.0, yaw=-29.0, south_over_north=10.0)
INNER_PUBLISHED = Spheroids(a=2.5, b=4.3, z0=6.2)


def directions(l_deg: np.ndarray, b_deg: np.ndarray) -> np.ndarray:
    l, b = np.radians(l_deg), np.radians(b_deg)
    return np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)], axis=-1)


def chord(d: np.ndarray, centre: np.ndarray, n: np.ndarray, a: float, b: float,
          sun=np.array([-R_SUN, 0.0, 0.0])) -> np.ndarray:
    """Length (kpc) of the part of each ray sun + s d (s >= 0) inside the spheroid
    |x_perp|^2 / b^2 + (x.n)^2 / a^2 <= 1 about `centre`."""
    p = sun - centre
    k = 1.0 / a ** 2 - 1.0 / b ** 2
    dn = d @ n
    pn = p @ n
    A = 1.0 / b ** 2 + k * dn ** 2
    B = (d @ p) / b ** 2 + k * pn * dn
    C = (p @ p) / b ** 2 + k * pn ** 2 - 1.0
    disc = B ** 2 - A * C
    out = np.zeros(d.shape[:-1])
    ok = disc > 0
    sq = np.sqrt(np.where(ok, disc, 0.0))
    s1 = (-B - sq) / A
    s2 = (-B + sq) / A
    s1 = np.maximum(s1, 0.0)
    out = np.where(ok & (s2 > s1), s2 - s1, 0.0)
    return out


def spheroid_pair(l_deg, b_deg, g: Spheroids) -> np.ndarray:
    d = directions(l_deg, b_deg)
    n = g.axis()
    north = chord(d, g.z0 * n, n, g.a, g.b)
    south = chord(d, -g.z0 * n, n, g.a, g.b)
    return north + g.south_over_north * south


def _side_edge(b_deg, rows, positive: bool, o: Outline) -> np.ndarray:
    """Edge longitude on one side at each latitude (NaN where no row of that side covers b).
    The two sides have their own latitude strips in their App. B (they do not always pair)."""
    e = np.full(np.shape(b_deg), np.nan)
    for blo, bhi, le in rows:
        if (le > 0) != positive:
            continue
        e = np.where((b_deg >= blo) & (b_deg < bhi), le * o.l_scale + o.l_shift, e)
    return e


def outline_mask(l_deg, b_deg, o: Outline) -> np.ndarray:
    """True inside the outline: between the negative-side and positive-side edges at that latitude
    (edge rows), or inside any of the polygons."""
    if o.polygons is not None:
        from matplotlib.path import Path as MPath
        # l_scale and l_shift act on the outline, so map the sky point back onto the unscaled polygon
        pts = np.column_stack([(np.ravel(l_deg) - o.l_shift) / o.l_scale, np.ravel(b_deg)])
        m = np.zeros(len(pts), bool)
        for poly in o.polygons:
            m |= MPath(np.asarray(poly, float), closed=False).contains_points(pts)
        return m.reshape(np.shape(l_deg))
    hi = _side_edge(b_deg, o.rows, True, o)
    lo = _side_edge(b_deg, o.rows, False, o)
    ok = np.isfinite(hi) & np.isfinite(lo)
    return ok & (l_deg >= np.where(ok, lo, 0)) & (l_deg <= np.where(ok, hi, 0))


def sub_pixel_lonlat(w, ny: int, nx: int, n_sub: int):
    """(n_sub^2, ny, nx) longitudes and latitudes of sub-pixel centres."""
    off = (np.arange(n_sub) + 0.5) / n_sub - 0.5
    yy, xx = np.mgrid[:ny, :nx]
    ls, bs = [], []
    for dy in off:
        for dx in off:
            l, b = w.pixel_to_world_values(xx + dx, yy + dy)
            ls.append((np.asarray(l) + 180.0) % 360.0 - 180.0)
            bs.append(np.asarray(b))
    return np.array(ls), np.array(bs)


COMPONENT_KEYS = ("flat", "cocoons", "inner")


def sky_maps(w, ny, nx, cocoons: Spheroids, inner: Spheroids, outline: Outline, n_sub: int = 3,
             inner_outline: Outline | None = None, components=COMPONENT_KEYS) -> dict:
    """Intensity maps in reference units: flat (0/1 fraction of pixel inside `outline`), cocoons and
    inner (mean chord in kpc, inner clipped at sub-pixel level to `inner_outline`, default `outline`;
    their Inner Bubbles are clipped to edges E even when the Flat Bubble edges are varied, Sec. V A)."""
    inner_outline = outline if inner_outline is None else inner_outline
    ls, bs = sub_pixel_lonlat(w, ny, nx, n_sub)
    out = {k: np.zeros((ny, nx)) for k in components}
    for l, b in zip(ls, bs):
        if "flat" in out:
            out["flat"] += outline_mask(l, b, outline)
        if "cocoons" in out:
            out["cocoons"] += spheroid_pair(l, b, cocoons)
        if "inner" in out:
            out["inner"] += spheroid_pair(l, b, inner) * outline_mask(l, b, inner_outline)
    k = float(n_sub * n_sub)
    return {key: v / k for key, v in out.items()}


# ----------------------------------------------------------------------------- spectra and counts

def ref_photon_flux(emin, emax) -> np.ndarray:
    """Photon flux per bin (cm^-2 s^-1 sr^-1) of the reference spectrum E^2 dN/dE = REF_E2F at all E
    for index 2 (dN/dE = REF_E2F / E^2, integral = REF_E2F (1/Emin - 1/Emax))."""
    if REF_INDEX != 2.0:
        raise NotImplementedError
    return REF_E2F * (1.0 / np.asarray(emin) - 1.0 / np.asarray(emax))


def counts_cubes(maps: dict, emin, emax, factor) -> dict:
    """Counts per pixel per bin: map x reference photon flux x (exposure x solid angle)."""
    phi = ref_photon_flux(emin, emax)
    return {k: v[None] * phi[:, None, None] * factor for k, v in maps.items()}


def _outline_rec(o: Outline) -> dict:
    return {"name": o.name, "l_scale": o.l_scale, "l_shift": o.l_shift}


def geom_tag(cocoons: Spheroids, inner: Spheroids, outline: Outline, inner_outline: Outline | None = None) -> str:
    d = {"c": asdict(cocoons), "i": asdict(inner), "o": _outline_rec(outline)}
    if inner_outline is not None and _outline_rec(inner_outline) != _outline_rec(outline):
        d["io"] = _outline_rec(inner_outline)   # absent when equal, so tags of earlier builds are unchanged
    return hashlib.md5(json.dumps(d, sort_keys=True).encode()).hexdigest()[:8]


def template_cubes(cocoons: Spheroids, inner: Spheroids, outline: Outline, *, inner_outline: Outline | None = None,
                   components=COMPONENT_KEYS, bins=None, n_sub: int = 3, psf: bool = True) -> dict:
    """In memory: {component: counts cube (len(bins), ny, nx)}, PSF-folded if psf, for the scans."""
    import psf_utils
    w, ny, nx, emin, emax, hdr = a8.our_grid()
    bins = list(range(len(emin))) if bins is None else list(bins)
    fac = a8.counts_factor(w, ny, nx, hdr, emin, emax)[bins]
    maps = sky_maps(w, ny, nx, cocoons, inner, outline, n_sub, inner_outline, components)
    cubes = counts_cubes(maps, emin[bins], emax[bins], fac)
    if not psf:
        return cubes
    ectr_mev, binsz = psf_utils._read_ectr_mev_and_binsz(str(a8.COUNTS))
    ectr = np.asarray(ectr_mev)[bins]
    return {k: psf_utils.convolve_cube_with_psf(c, ectr, binsz, kind="king", gamma=2.5, rmax_factor=6.0,
                                                conserve=True, verbose=False).astype(float)
            for k, c in cubes.items()}


LABEL_STEM = {"flat": "chz_flat", "cocoons": "chz_cocoons", "inner": "chz_inner"}


def labels(tag: str) -> dict:
    """Template labels, avoiding every substring the fitter treats specially (nfw, fb, ics, iso, ps,
    gas, loop), so the components get non-negative bounds, as theirs."""
    return {k: f"{v}_{tag}" for k, v in LABEL_STEM.items()}


# ----------------------------------------------------------------------------- Stage T gate

def degrade_to_their_grid(our_map: np.ndarray, w_ours, ny, nx) -> np.ndarray:
    """Average our 0.125 deg map into their 0.25 deg pixels (exact 2x2 nesting), on their grid."""
    idx = a8.regrid_index(w_ours, ny, nx)
    out = np.zeros((a8.THEIR_N, a8.THEIR_N))
    cnt = np.zeros_like(out)
    np.add.at(out, idx, our_map)
    np.add.at(cnt, idx, 1.0)
    with np.errstate(invalid="ignore"):
        return np.where(cnt > 0, out / np.where(cnt > 0, cnt, 1), np.nan)


def gate_t(zdir: Path, n_sub: int = 3, k_their: int = 24, tol: float = 0.02, frac: float = 0.05) -> dict:
    """Scope Sec. 4 (fixed 27 Oct): with their published parameters, each of our templates, degraded
    to their grid and normalised like theirs over |l|, |b| <= 60, matches their public map to within
    `tol` (median absolute fractional difference over pixels where their map exceeds `frac` of its
    maximum), and the footprints (map > 0) agree outside a one-pixel band at the edge."""
    from scipy import ndimage
    w, ny, nx, emin, emax, hdr = a8.our_grid()
    maps = sky_maps(w, ny, nx, COCOONS_PUBLISHED, INNER_PUBLISHED, Outline(), n_sub)
    lt, bt = a8._their_lonlat()
    roi = (np.abs(lt) <= 60) & (np.abs(bt) <= 60)
    res = {"criterion": "the scope note Sec. 4 (fixed 2026-10-27)", "their_bin": int(k_their),
           "their_E_GeV": float(a8.THEIR_CTR_GEV[k_their]), "components": {}}
    ok_all = True
    for key, comp in (("flat", "flatE"), ("cocoons", "cocoons"), ("inner", "inner")):
        fname, m, _ = a8.COMPONENTS[comp]
        theirs = a8.read_their_map(zdir / fname, m)[k_their]
        ours = degrade_to_their_grid(maps[key], w, ny, nx)
        sel = roi & np.isfinite(ours)
        t = theirs[sel] / theirs[sel].sum()
        o = ours[sel] / ours[sel].sum()
        big = t > frac * t.max()
        dev = np.abs(o[big] / t[big] - 1.0)
        ft, fo = np.zeros_like(theirs, bool), np.zeros_like(theirs, bool)
        ft[sel], fo[sel] = t > 0, o > 0
        band = ndimage.binary_dilation(ft, iterations=1) & ~ndimage.binary_erosion(ft, iterations=1)
        mism = (ft ^ fo) & ~band & sel
        r = {"median_abs_frac_diff": float(np.median(dev)), "p90_abs_frac_diff": float(np.percentile(dev, 90)),
             "n_pixels_compared": int(big.sum()), "footprint_mismatch_outside_edge_band": int(mism.sum()),
             "footprint_pixels_theirs": int(ft.sum())}
        r["pass"] = bool(r["median_abs_frac_diff"] <= tol and r["footprint_mismatch_outside_edge_band"] == 0)
        ok_all &= r["pass"]
        res["components"][key] = r
    res["pass"] = bool(ok_all)
    return res


# ----------------------------------------------------------------------------- main

def build(cocoons: Spheroids, inner: Spheroids, outline: Outline, out_dir: Path, n_sub: int = 3,
          psf: bool = True, inner_outline: Outline | None = None) -> dict:
    from astropy.io import fits
    import psf_utils
    w, ny, nx, emin, emax, hdr = a8.our_grid()
    fac = a8.counts_factor(w, ny, nx, hdr, emin, emax)
    maps = sky_maps(w, ny, nx, cocoons, inner, outline, n_sub, inner_outline)
    cubes = counts_cubes(maps, emin, emax, fac)
    tag = geom_tag(cocoons, inner, outline, inner_outline)
    labs = labels(tag)
    ectr_mev, binsz = psf_utils._read_ectr_mev_and_binsz(str(a8.COUNTS))
    rec = {"tag": tag, "cocoons": asdict(cocoons), "inner": asdict(inner),
           "outline": _outline_rec(outline),
           "inner_outline": _outline_rec(inner_outline or outline),
           "reference": f"E^-{REF_INDEX:g}, E^2 dN/dE = {REF_E2F:g} GeV cm^-2 s^-1 sr^-1 per kpc (or flat)",
           "templates": {}}
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, cube in cubes.items():
        versions = [(False, cube)]
        if psf:
            versions.append((True, psf_utils.convolve_cube_with_psf(cube, ectr_mev, binsz, kind="king", gamma=2.5,
                                                                     rmax_factor=6.0, conserve=True,
                                                                     verbose=False).astype(float)))
        for folded, c in versions:
            name = f"mu_{labs[key]}{'_psf' if folded else ''}_counts.fits"
            h = fits.Header()
            for kk in ("CTYPE1", "CRVAL1", "CRPIX1", "CDELT1", "CUNIT1", "CTYPE2", "CRVAL2", "CRPIX2", "CDELT2", "CUNIT2"):
                if kk in hdr:
                    h[kk] = hdr[kk]
            h["BUNIT"] = "counts"
            h["CHZGEOM"] = (tag, "cholis_geometry.py geometry tag")
            h["CHZCOMP"] = key
            hd = fits.HDUList([fits.PrimaryHDU(c.astype("f4"), header=h)])
            with fits.open(a8.COUNTS) as hc:
                hd.append(hc["EBOUNDS"].copy())
            hd.writeto(out_dir / name, overwrite=True)
            rec["templates"][name] = a8.md5(out_dir / name)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("gate-t")
    p.add_argument("--zenodo-dir", type=Path, default=a8.ZEN_DIR)
    p.add_argument("--n-sub", type=int, default=3)
    p.add_argument("--their-bin", type=int, default=24)
    p.add_argument("--out", type=Path, default=HERE / "C3D_rederive.json")
    p = sub.add_parser("build")
    for g, d in (("cocoon", COCOONS_PUBLISHED), ("inner", INNER_PUBLISHED)):
        for f, v in asdict(d).items():
            p.add_argument(f"--{g}-{f.replace('_', '-')}", type=float, default=v)
    p.add_argument("--l-scale", type=float, default=1.0)
    p.add_argument("--l-shift", type=float, default=0.0)
    p.add_argument("--out-dir", type=Path, default=a8.TDIR)
    p.add_argument("--n-sub", type=int, default=3)
    p.add_argument("--no-psf", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "gate-t":
        r = gate_t(a.zenodo_dir, a.n_sub, a.their_bin)
        print(json.dumps(r, indent=1))
        a8.merge_json(a.out, {"gate_t": r})
        return 0 if r["pass"] else 1
    c = Spheroids(a.cocoon_a, a.cocoon_b, a.cocoon_z0, a.cocoon_pitch, a.cocoon_yaw, a.cocoon_south_over_north)
    i = Spheroids(a.inner_a, a.inner_b, a.inner_z0, a.inner_pitch, a.inner_yaw, a.inner_south_over_north)
    rec = build(c, i, Outline(l_scale=a.l_scale, l_shift=a.l_shift), a.out_dir, a.n_sub, psf=not a.no_psf)
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
