#!/usr/bin/env python3
r"""
A8: the Fermi-bubble templates of Cholis, Hu & Zhong (2026, arXiv:2610.10695) in our pixelwise
fit (the scope note Sec. 3 and its dated A8 validation addition, NOTES sec. 17).

Their maps (Zenodo record 23199004, CC BY 4.0, ZENODO.zip md5 a32330cae216f6f47bbb719e095c108b)
are FITS primary HDUs, float64 (38, 560, 560), E^2 dPhi/dE in GeV cm^-2 s^-1 sr^-1, on a 0.25 deg
CAR grid over 140 x 140 deg centred on the GC, 38 log energy bins from 43.9 MeV to 928 GeV
(edges below, from their README). The headers carry no WCS and their EMIN/EMAX keywords are wrong.
Pixel convention (from their App. B edges-E table, checked in tests/test_a8_orientation.py):
row i is b = -70 + 0.25 (i + 0.5), column j is l = -70 + 0.25 (j + 0.5). So their longitude
INCREASES with column, the reverse of our grid (CDELT1 = -0.125). Here that convention is written
as a WCS (their_wcs: CDELT1 = +0.25), and every map is moved onto our grid through the two WCSs.

Conversion of one component to expected counts on our grid (mu_<label>_counts.fits), in order:
 1. Energy. Their values are read as E^2 dPhi/dE sampled at their bin centres (geometric means of
    the README edges). Between centres, log(E^2 dPhi/dE) is linear in log E (a power law per
    segment). Where either neighbour is zero the segment is linear in log E instead, so support
    edges go to zero rather than to NaN. Above their last centre (814 GeV) the last segment is
    extended (power-law extrapolation, clipped at zero), which is needed only for our top bin
    (626-1058 GeV, their maps stop at 928 GeV). dPhi/dE = F / E^2 is integrated over each of our
    13 bins (EBOUNDS of counts_ccube_1000to1000000.fits) with 8-point Gauss-Legendre in ln E on
    each sub-interval between their centres, so every sub-interval is a single power law.
    Result: photons cm^-2 s^-1 sr^-1 per our bin, on their grid.
 2. Grid. Each of our pixel centres is converted to (l, b) with our WCS, then to their pixel with
    their_wcs, and takes that pixel's value. Our 0.125 deg pixels nest exactly 2 x 2 inside their
    0.25 deg pixels (both grids have pixel edges on multiples of 0.125 / 0.25 deg from l, b = 0),
    so this nearest-parent lookup is the exact area-weighted reprojection of an intensity. It is
    equivalent to reversing their column order, cropping to |l|, |b| <= 60 and repeating every
    pixel 2 x 2 (asserted in tests/test_a8_conversion.py). Every lookup is checked to land within
    half a source pixel of the target centre.
 3. Counts. mu = Phi x exposure x pixel solid angle, with the exposure interpolated in log E to
    our bin centres (totani_io.resample_exposure_logE) and the solid angle from
    totani_io.pixel_solid_angle_map, the same functions run_mcmc.py uses for its denominator. This
    is the convention of Totani_paper_check/make_templates/build_giem_template.py (dN/dE x expo x
    omega x dE), with the bin integral of step 1 in place of dN/dE(E_ctr) x dE. The ratio of the
    two is reported per bin by `build`.
 4. PSF. psf_utils.convolve_cube_with_psf(kind king, gamma 2.5, rmax_factor 6, conserve=True),
    the kernel of every published _psf template, gives mu_<label>_psf_counts.fits.
Each component keeps its own published spectrum, so coefficient 1 is their fitted normalisation.
In the fits every component has a free, non-negative coefficient per bin, so only the morphology
(and the within-bin spectral weighting) is taken from them.

Subcommands
  extract  check ZENODO.zip against its md5 and extract the maps used here (no other member)
  build    convert the components (and print checks and md5s)
  mock     Asimov counts cube for the A8 validation (model (ii), fig6 f_ml, their components at 1)
  seeds    init seed directories for fits (i), (ii), (iii)
  orient   orientation checks through our WCS, printed and written as JSON
  report   Asimov gates, then (only if both pass) the data summary, A8_cholis_templates.json

Their maps are read here only through numpy/astropy. Run with `python -I` (isolated mode) so
that nothing in the directory holding them can be imported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
import os
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "Totani_reanalysis" / "mcmc"))
sys.path.insert(0, str(REPO / "shared"))
sys.path.insert(0, str(HERE))
import psf_utils  # noqa: E402
from totani_helpers.totani_io import (  # noqa: E402
    pixel_solid_angle_map,
    read_exposure,
    resample_exposure_logE,
)

PROC = REPO / "fermi_data/totani/processed"
TDIR = PROC / "templates"
COUNTS = PROC / "counts_ccube_1000to1000000.fits"
EXPO = PROC / "expcube_1000to1000000.fits"
MASK = TDIR / "mask_sources_combined_edep.fits"
ZEN_DIR = REPO / "fermi_data/cholis_zenodo"
ZIP_MD5 = "a32330cae216f6f47bbb719e095c108b"
GSYS = REPO / "Totani_reanalysis/mcmc/global_systematics"
FIG6_SEED = GSYS / "r2_fig6_seed"
A5_SEED = GSYS / "r2_lonlat_seed_fig6"
HALO = "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf"

# component key -> (file in the Zenodo zip, md5 of that file, template label stem)
# The labels avoid every substring the fitter treats specially (nfw, fb_neg, fb, ics, iso, ps,
# gas, loop), so they get non-negative bounds and the Totani-style default init.
COMPONENTS = {
    "flatE": ("Bubbles_Edges_Alternative_E_flux_140x140_E_50-814009_MeV_Cartesian.fits",
              "5f35c3671426cade2969aee30a2302d3", "cholis_flatE"),
    "inner": ("BubblesInner_with_Boundaries_EmissStoN_1_a_2p5kpc_b_4p3kpc_x0_6p2kpc_pitch_0deg_"
              "yaw_0deg_flux_140x140_E_50-814009_MeV_Cartesian.fits",
              "0652a61a716bfc97b12759865fef37f5", "cholis_inner"),
    "cocoons": ("Cocoons_EmissStoN_10_a_2p0kpc_b_1p0kpc_x0_3p5kpc_pitch_35deg_yaw_-29deg_flux_"
                "140x140_E_50-814009_MeV_Cartesian.fits",
                "761f439d984df342a2b7e372792300d4", "cholis_cocoons"),
}
# Used only by the orientation checks (not fitted).
EXTRA = {
    "combined": ("Combined_Bubbles_and_Cocoons_BestFit_flux_140x140_E_50-814009_MeV_Cartesian.fits",
                 "9b94842173272e77a3bfc4a46a4cbc42"),
    "loop_dim": ("LoopI_Dim_Shell_flux_140x140_E_50-814009_MeV_Cartesian.fits",
                 "8d9286b10772a9838f9e3f9c9409aa40"),
    "loop_bright": ("LoopI_Bright_Shell_flux_140x140_E_50-814009_MeV_Cartesian.fits",
                    "b0b21a7d30596723c317b4fccfd0d7eb"),
}
LABELS = {k: v[2] for k, v in COMPONENTS.items()}
PSF_LABELS = [f"{v[2]}_psf" for v in COMPONENTS.values()]

# Their 38 energy bins, edges in GeV (README of the Zenodo record).
THEIR_EDGES_GEV = np.array([
    0.0438587, 0.0570013, 0.074082, 0.0962812, 0.125133, 0.162629, 0.211362, 0.274698,
    0.357014, 0.463995, 0.603034, 0.783737, 1.01859, 1.32382, 1.72051, 2.23607, 2.90612,
    3.77696, 4.90875, 6.37969, 8.2914, 10.776, 14.0051, 18.2018, 23.6561, 30.7448, 39.9576,
    51.9312, 67.4927, 87.7174, 114.002, 148.164, 192.562, 250.265, 325.258, 422.724, 549.396,
    714.027, 927.989])
THEIR_CTR_GEV = np.sqrt(THEIR_EDGES_GEV[:-1] * THEIR_EDGES_GEV[1:])
THEIR_N = 560
THEIR_BINSZ = 0.25
GL_X, GL_W = np.polynomial.legendre.leggauss(8)

# Asimov truth for the A8 validation (scope addition of 2026-10-21)
TRUTH = {4: 0.35339, 5: 0.39684, 6: 0.30031}
CHOLIS_TRUTH = 1.0
A5_PIECES = ["b00_20_l00_20", "b00_20_l20_40", "b00_20_l40_180",
             "b20_90_l00_20", "b20_90_l20_40", "b20_90_l40_180"]
A5_LABELS = [f"nfw_rho2split_{t}_psf" for t in A5_PIECES]


# ----------------------------------------------------------------------------- basics

def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def their_wcs() -> WCS:
    """Their grid as a WCS: l increases with column (CDELT1 > 0), b with row."""
    w = WCS(naxis=2)
    w.wcs.ctype = ["GLON-CAR", "GLAT-CAR"]
    w.wcs.crval = [0.0, 0.0]
    w.wcs.crpix = [(THEIR_N + 1) / 2.0, (THEIR_N + 1) / 2.0]
    w.wcs.cdelt = [THEIR_BINSZ, THEIR_BINSZ]
    return w


def our_grid(counts: Path = COUNTS):
    with fits.open(counts) as h:
        hdr = h[0].header.copy()
        eb = h["EBOUNDS"].data
        emin = np.asarray(eb["E_MIN"], float) / 1e6  # keV -> GeV
        emax = np.asarray(eb["E_MAX"], float) / 1e6
    w = WCS(hdr).celestial
    return w, int(hdr["NAXIS2"]), int(hdr["NAXIS1"]), emin, emax, hdr


def lonlat(w: WCS, ny: int, nx: int):
    yy, xx = np.mgrid[:ny, :nx]
    l, b = w.pixel_to_world_values(xx, yy)
    return (np.asarray(l) + 180.0) % 360.0 - 180.0, np.asarray(b)


def read_their_map(path: Path, expect_md5: str | None = None) -> np.ndarray:
    if expect_md5 is not None:
        got = md5(path)
        if got != expect_md5:
            raise ValueError(f"{path.name}: md5 {got} != {expect_md5}")
    with fits.open(path, memmap=False) as h:
        if len(h) != 1:
            raise ValueError(f"{path.name}: expected a primary HDU only, found {len(h)} HDUs")
        d = np.asarray(h[0].data, dtype=np.float64)
    if d.shape != (len(THEIR_CTR_GEV), THEIR_N, THEIR_N):
        raise ValueError(f"{path.name}: shape {d.shape}")
    if not np.all(np.isfinite(d)) or d.min() < 0:
        raise ValueError(f"{path.name}: non-finite or negative values")
    return d


# ----------------------------------------------------------------------------- energy

def _interp_e2f(F: np.ndarray, E: float) -> np.ndarray:
    """E^2 dPhi/dE at energy E (GeV) from the (38, ...) cube F sampled at THEIR_CTR_GEV.
    Log-log linear between centres, linear in log E where a neighbour is zero, the end segments
    extended beyond the first and last centres (clipped at zero)."""
    lc = np.log(THEIR_CTR_GEV)
    x = np.log(E)
    i = int(np.clip(np.searchsorted(lc, x) - 1, 0, len(lc) - 2))
    t = (x - lc[i]) / (lc[i + 1] - lc[i])
    a, b = F[i], F[i + 1]
    pos = (a > 0) & (b > 0)
    out = np.clip((1.0 - t) * a + t * b, 0.0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        ll = np.exp((1.0 - t) * np.log(np.where(pos, a, 1.0)) + t * np.log(np.where(pos, b, 1.0)))
    return np.where(pos, ll, out)


def integrate_bins(F: np.ndarray, emin: np.ndarray, emax: np.ndarray) -> np.ndarray:
    """Photon flux (cm^-2 s^-1 sr^-1) in each [emin, emax] (GeV) bin from E^2 dPhi/dE samples."""
    out = np.zeros((len(emin),) + F.shape[1:])
    for k, (lo, hi) in enumerate(zip(emin, emax)):
        cuts = [lo] + [c for c in THEIR_CTR_GEV if lo < c < hi] + [hi]
        for a, b in zip(cuts[:-1], cuts[1:]):
            ua, ub = np.log(a), np.log(b)
            for xg, wg in zip(GL_X, GL_W):
                u = 0.5 * (ub - ua) * xg + 0.5 * (ub + ua)
                E = np.exp(u)
                # dPhi/dE dE = (F / E^2) E du = F / E du
                out[k] += 0.5 * (ub - ua) * wg * _interp_e2f(F, E) / E
    return out


# ----------------------------------------------------------------------------- grid

def regrid_index(w_tgt: WCS, ny: int, nx: int, w_src: WCS | None = None, n_src: int = THEIR_N):
    """(row, col) of the source pixel containing each target pixel centre, through both WCSs.
    Asserts that every target centre lies inside the source pixel it is given."""
    w_src = w_src or their_wcs()
    l, b = lonlat(w_tgt, ny, nx)
    xs, ys = w_src.world_to_pixel_values(l, b)
    j = np.rint(xs).astype(int)
    i = np.rint(ys).astype(int)
    if j.min() < 0 or i.min() < 0 or j.max() >= n_src or i.max() >= n_src:
        raise ValueError("target grid extends beyond the source grid")
    ls, bs = w_src.pixel_to_world_values(j, i)
    ls = (np.asarray(ls) + 180.0) % 360.0 - 180.0
    half = 0.5 * abs(w_src.wcs.cdelt[0])
    dl, db = np.abs(ls - l), np.abs(np.asarray(bs) - b)
    if dl.max() >= half or db.max() >= half:
        raise AssertionError(f"lookup off by {dl.max():.4f}, {db.max():.4f} deg")
    return i, j


def to_our_grid(cube: np.ndarray, idx) -> np.ndarray:
    i, j = idx
    return cube[..., i, j]


# ----------------------------------------------------------------------------- build

def convert(path: Path, expect_md5: str | None, w: WCS, ny: int, nx: int, emin, emax, idx=None):
    """Their map -> photon flux per our bin on our grid, (13, ny, nx), cm^-2 s^-1 sr^-1."""
    F = read_their_map(path, expect_md5)
    phi = integrate_bins(F, emin, emax)
    return to_our_grid(phi, idx if idx is not None else regrid_index(w, ny, nx))


def counts_factor(w: WCS, ny: int, nx: int, hdr, emin, emax):
    """exposure x pixel solid angle, (13, ny, nx), cm^2 s sr (the run_mcmc.py convention)."""
    binsz = abs(float(hdr["CDELT2"]))
    omega = pixel_solid_angle_map(w, ny, nx, binsz)
    expo_raw, e_expo = read_exposure(str(EXPO))
    ectr_mev = 1e3 * np.sqrt(emin * emax)
    expo = resample_exposure_logE(expo_raw, e_expo, ectr_mev)
    return np.asarray(expo, float) * omega[None]


def _out_header(hdr, key: str, folded: bool):
    h = fits.Header()
    for k in ("CTYPE1", "CRVAL1", "CRPIX1", "CDELT1", "CUNIT1", "CTYPE2", "CRVAL2", "CRPIX2",
              "CDELT2", "CUNIT2"):
        if k in hdr:
            h[k] = hdr[k]
    h["BUNIT"] = "counts"
    h["CHZCOMP"] = (key, "Cholis, Hu & Zhong 2026 component")
    h["CHZSRC"] = (COMPONENTS[key][0][:32], "Zenodo 23199004 file")
    h["CHZMD5"] = (COMPONENTS[key][1], "md5 of the source map")
    h["EINTERP"] = ("loglog", "log-log E2F, integrated per bin")
    h["REGRID"] = ("nested", "parent pixel via both WCSs, 2x2 nesting")
    if folded:
        h["PSFCONV"] = (True, "folded with psf_utils king g=2.5 rmax=6 conserve")
    return h


def cmd_extract(a) -> int:
    z = Path(a.zip)
    got = md5(z)
    if got != ZIP_MD5:
        print(f"ZENODO.zip md5 {got} != {ZIP_MD5}", file=sys.stderr)
        return 1
    a.zenodo_dir.mkdir(parents=True, exist_ok=True)
    want = {v[0]: v[1] for v in COMPONENTS.values()}
    want.update({v[0]: v[1] for v in EXTRA.values()})
    with zipfile.ZipFile(z) as zf:
        names = {Path(n).name: n for n in zf.namelist() if not Path(n).name.startswith("._")}
        for fname, m in want.items():
            if fname not in names:
                print(f"missing in zip: {fname}", file=sys.stderr)
                return 1
            out = a.zenodo_dir / fname  # written under our own name, never the member path
            with zf.open(names[fname]) as src, open(out, "wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
            if md5(out) != m:
                print(f"md5 mismatch after extraction: {fname}", file=sys.stderr)
                return 1
            print(f"extracted {fname}  md5 {m}")
    return 0


def cmd_build(a) -> int:
    w, ny, nx, emin, emax, hdr = our_grid()
    idx = regrid_index(w, ny, nx)
    fac = counts_factor(w, ny, nx, hdr, emin, emax)
    ectr = np.sqrt(emin * emax)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    kw = dict(kind="king", gamma=2.5, rmax_factor=6.0, conserve=True, verbose=False)
    ectr_mev, binsz = psf_utils._read_ectr_mev_and_binsz(str(COUNTS))
    record = {"units": "templates in counts per pixel per bin (photon flux x exposure x pixel solid angle)",
              "energy": "E^2 dPhi/dE log-log interpolated between their bin centres, dPhi/dE integrated "
                        "over each of our bins (Gauss-Legendre per power-law segment), extrapolated above 814 GeV",
              "regrid": "nearest parent pixel through both WCSs, exact 2x2 nesting of 0.125 in 0.25 deg pixels, "
                        "their l increases with column, ours decreases",
              "psf": "psf_utils king gamma 2.5 rmax 6 conserve=True",
              "components": {}}
    for key in a.components.split(","):
        fname, m, label = COMPONENTS[key]
        F = read_their_map(a.zenodo_dir / fname, m)
        phi_src = integrate_bins(F, emin, emax)
        phi = to_our_grid(phi_src, idx)
        mu = phi * fac
        psf = psf_utils.convolve_cube_with_psf(mu, ectr_mev, binsz, **kw).astype(float)
        # checks
        roi_src = _roi_mask_their(60.0)
        omega_src = _omega_their()
        tot_src = (phi_src[:, roi_src] * omega_src[roi_src]).sum(axis=1)
        omega = pixel_solid_angle_map(w, ny, nx, binsz)
        tot_ours = (phi * omega[None]).sum(axis=(1, 2))
        # centre-value convention (build_giem_template.py): F(E_ctr) / E_ctr^2 x dE
        cv = np.array([(_interp_e2f(F, e) / e ** 2 * (hi - lo))[roi_src].sum()
                       for e, lo, hi in zip(ectr, emin, emax)])
        bin_int = phi_src[:, roi_src].sum(axis=1)
        print(f"{key}: label {label}")
        print("  flux in |l|,|b|<=60, ours / theirs per bin: "
              + " ".join(f"{x:.4f}" for x in tot_ours / np.where(tot_src > 0, tot_src, 1)))
        print("  bin integral / centre-value x dE per bin: "
              + " ".join(f"{x:.4f}" for x in bin_int / np.where(cv > 0, cv, 1)))
        print(f"  PSF fold: total counts folded / raw per bin: "
              + " ".join(f"{x:.4f}" for x in psf.sum(axis=(1, 2)) / mu.sum(axis=(1, 2))))
        rec = {"label": label, "source": fname, "source_md5": m,
               "flux_ours_over_theirs": (tot_ours / np.where(tot_src > 0, tot_src, 1)).tolist(),
               "bin_integral_over_centre_value": (bin_int / np.where(cv > 0, cv, 1)).tolist(),
               "psf_total_ratio": (psf.sum(axis=(1, 2)) / mu.sum(axis=(1, 2))).tolist()}
        for folded, cube in ((False, mu), (True, psf)):
            out = a.out_dir / f"mu_{label}{'_psf' if folded else ''}_counts.fits"
            hdul = fits.HDUList([fits.PrimaryHDU(cube.astype("f4"), header=_out_header(hdr, key, folded))])
            with fits.open(COUNTS) as hc:
                hdul.append(hc["EBOUNDS"].copy())
            hdul.writeto(out, overwrite=True)
            rec["md5_psf" if folded else "md5_raw"] = md5(out)
            print(f"  wrote {out.name}  md5 {rec['md5_psf' if folded else 'md5_raw']}")
        record["components"][key] = rec
    if a.json:
        merge_json(a.json, {"conversion": record})
    return 0


def _their_lonlat():
    c = -70.0 + THEIR_BINSZ * (np.arange(THEIR_N) + 0.5)
    w = their_wcs()
    yy, xx = np.mgrid[:THEIR_N, :THEIR_N]
    l, b = w.pixel_to_world_values(xx, yy)
    l = (np.asarray(l) + 180.0) % 360.0 - 180.0
    assert np.allclose(l[0], c) and np.allclose(np.asarray(b)[:, 0], c)
    return l, np.asarray(b)


def _roi_mask_their(half: float):
    l, b = _their_lonlat()
    return (np.abs(l) < half) & (np.abs(b) < half)


def _omega_their():
    _, b = _their_lonlat()
    d = np.radians(THEIR_BINSZ)
    return d * d * np.cos(np.radians(b))


# ----------------------------------------------------------------------------- mock, seeds

def _seed(dirpath: Path, k: int):
    """labels and f_ml of a seed directory (the published fig6 f_ml, or the A5 pieces)."""
    f = dirpath / f"global_fit_k{k:02d}.npz"   # the order run_mcmc.py tries them in
    if not f.exists():
        f = dirpath / f"mcmc_results_k{k:02d}.npz"
    d = np.load(f, allow_pickle=True)
    return [str(x) for x in d["labels"]], np.asarray(d["f_ml"], float)


def table9_coefficients(zdir: Path) -> np.ndarray:
    """(13, 3) coefficients that rebuild their Combined map (Table IX normalisations) from the
    three single-component maps, per our energy bin, by least squares on our grid. The single
    maps share one spectral shape, so these carry the relative normalisations of their fit."""
    w, ny, nx, emin, emax, _ = our_grid()
    idx = regrid_index(w, ny, nx)
    comps = [convert(zdir / v[0], v[1], w, ny, nx, emin, emax, idx) for v in COMPONENTS.values()]
    comb = convert(zdir / EXTRA["combined"][0], EXTRA["combined"][1], w, ny, nx, emin, emax, idx)
    out = np.zeros((len(emin), len(comps)))
    for k in range(len(emin)):
        A = np.stack([c[k].ravel() for c in comps], axis=1)
        coef, *_ = np.linalg.lstsq(A, comb[k].ravel(), rcond=None)
        r = np.abs(comb[k].ravel() - A @ coef).max() / max(comb[k].max(), 1e-300)
        # Their Table IX coefficients change between their energy groups, so where one of our
        # bins spans two groups the bin-integrated Combined map is only nearly a combination.
        if r > 5e-2:
            raise ValueError(f"Combined map is not a combination of the three at k={k} (resid {r:.1e})")
        print(f"  table9 k{k:02d}: " + " ".join(f"{c:.4f}" for c in coef) + f"  max resid / max {r:.1e}")
        out[k] = coef
    return out


def cmd_mock(a) -> int:
    with fits.open(COUNTS) as h:
        shape = h[0].data.shape
        hdr = h[0].header.copy()
        extra = [x.copy() for x in h[1:]]
    if a.truth == "table9":
        coefs = table9_coefficients(a.zenodo_dir)
    else:
        coefs = np.full((shape[0], len(PSF_LABELS)), CHOLIS_TRUTH)
    cube = np.zeros(shape)
    rows = []
    for k in range(shape[0]):
        labels, f = _seed(a.fig6_seed, k)
        terms = [(l, v, a.templates_dir) for l, v in zip(labels, f) if l not in ("fb_pos", "fb_neg")]
        terms += [(l, float(c), a.cholis_dir or a.templates_dir) for l, c in zip(PSF_LABELS, coefs[k])]
        for lab, v, d in terms:
            cube[k] += v * np.asarray(fits.getdata(d / f"mu_{lab}_counts.fits")[k], float)
        rows.append((k, {l: v for l, v, _ in terms}))
    nneg = int((cube < 0).sum())
    if nneg:
        print(f"negative pixels in mock: {nneg}, clipped")
        cube = np.clip(cube, 0, None)
    hdr["MOCKTYPE"] = f"asimov_cholis_ii_{a.truth}"
    hdr["MOCKSRC"] = f"r2_fig6_seed f_ml + cholis ({a.truth}), no fb_pos/fb_neg"
    hdr["NNEGCLIP"] = nneg
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(cube.astype(np.float32), header=hdr), *extra]).writeto(a.out, overwrite=True)
    with open(a.out.with_suffix(".truth.txt"), "w") as fh:
        fh.write(f"# A8 Asimov truth ({a.truth}): fig6 f_ml (r2_fig6_seed) without fb_pos/fb_neg, "
                 "plus their three components\n# k " + " ".join(rows[0][1]) + "\n")
        for k, t in rows:
            fh.write(f"{k} " + " ".join(f"{v:.8e}" for v in t.values()) + "\n")
    print(f"wrote {a.out}  md5 {md5(a.out)}")
    for k in TRUTH:
        assert abs(rows[k][1][HALO] - TRUTH[k]) < 5e-6, (k, rows[k][1][HALO])
    print("their coefficients at k04-k06:", {k: [round(float(c), 4) for c in coefs[k]] for k in TRUTH})
    return 0


def seed_rows(model: str, k: int, fig6_seed: Path = FIG6_SEED, a5_seed: Path = A5_SEED):
    """Labels and init values for fit (i), (ii) or (iii) at bin k."""
    if model == "iii":
        labels, f = _seed(a5_seed, k)
    else:
        labels, f = _seed(fig6_seed, k)
    if model in ("ii", "iii"):
        keep = [(l, v) for l, v in zip(labels, f) if l not in ("fb_pos", "fb_neg")]
    else:
        keep = list(zip(labels, f))
    keep += [(l, CHOLIS_TRUTH) for l in PSF_LABELS]
    return [l for l, _ in keep], np.array([v for _, v in keep])


def cmd_seeds(a) -> int:
    for model in ("i", "ii", "iii"):
        d = a.out_root / f"r2_cholis_seed_{model}"
        d.mkdir(parents=True, exist_ok=True)
        for k in range(13):
            labels, f = seed_rows(model, k, a.fig6_seed, a.a5_seed)
            np.savez(d / f"mcmc_results_k{k:02d}.npz", labels=np.array(labels, dtype=object), f_ml=f)
        print(f"{d.name}: {labels}")
    return 0


# ----------------------------------------------------------------------------- orientation

# Their App. B, edges E: (b_lo, b_hi, l_edge), the l_edge sign giving the side of the bubble.
EDGES_E = [
    (5.0, 5.5, 4.0), (5.0, 5.5, -7.9), (-5.5, -5.0, 5.5), (-5.5, -5.0, -3.5), (5.5, 6.5, 8.0),
    (5.5, 6.5, -10.2), (-6.5, -5.5, 6.5), (-6.5, -5.5, -3.5), (6.5, 7.5, 12.0), (6.5, 7.5, -12.0),
    (-7.5, -6.5, 7.5), (-7.5, -6.5, -5.0), (7.5, 9.0, 14.0), (7.5, 9.0, -13.2), (-9.0, -7.5, 8.1),
    (-9.0, -7.5, -6.9), (9.0, 10.0, 15.2), (9.0, 10.0, -14.4), (-10.0, -9.0, 9.4),
    (-10.0, -9.0, -10.0), (10.0, 11.5, 16.5), (10.0, 11.5, -16.5), (-11.5, -10.0, 10.7),
    (-11.5, -10.0, -13.8), (11.5, 12.5, 17.5), (11.5, 12.5, -17.5), (-12.5, -11.5, 11.2),
    (-12.5, -11.5, -15.5), (12.5, 14.0, 18.1), (12.5, 14.0, -18.1), (-14.0, -12.5, 11.8),
    (-14.0, -12.5, -16.3), (14.0, 15.0, 18.7), (14.0, 15.0, -18.7), (-15.0, -14.0, 12.3),
    (-15.0, -14.0, -17.5), (15.0, 16.5, 19.3), (15.0, 16.5, -19.3), (-16.5, -15.0, 12.9),
    (-16.5, -15.0, -18.5), (16.5, 17.5, 19.9), (16.5, 17.5, -19.9), (-17.5, -16.5, 13.4),
    (-17.5, -16.5, -19.0), (17.5, 20.0, 20.0), (17.5, 20.0, -20.4), (-20.0, -17.5, 14.0),
    (-19.0, -17.5, -19.8), (20.0, 22.5, 20.1), (20.0, 22.5, -20.9), (-21.0, -20.0, 14.5),
    (-20.0, -19.0, -20.5), (22.5, 24.0, 19.9), (22.5, 24.0, -21.2), (-22.0, -21.0, 15.1),
    (-21.0, -20.0, -21.5), (24.0, 25.0, 19.8), (24.0, 25.0, -22.0), (-23.0, -22.0, 15.5),
    (-22.0, -21.0, -22.0), (25.0, 26.0, 19.5), (25.0, 26.0, -22.5), (-24.0, -23.0, 15.9),
    (-23.0, -22.0, -22.5), (26.0, 27.0, 19.2), (26.0, 27.0, -22.7), (-25.0, -24.0, 16.3),
    (-24.0, -23.0, -23.0), (27.0, 28.0, 18.9), (27.0, 28.0, -22.9), (-27.0, -25.0, 16.6),
    (-25.0, -24.0, -23.5), (28.0, 29.0, 18.6), (28.0, 29.0, -23.0), (-29.0, -27.0, 16.9),
    (-26.0, -25.0, -24.0), (29.0, 30.0, 18.5), (29.0, 30.0, -23.2), (-30.0, -29.0, 17.3),
    (-27.0, -26.0, -24.3), (30.0, 31.0, 18.2), (30.0, 30.5, -23.4), (-31.0, -30.0, 17.5),
    (-28.0, -27.0, -24.5), (31.0, 32.0, 17.9), (30.5, 32.5, -23.5), (-32.0, -31.0, 17.8),
    (-29.0, -28.0, -24.7), (32.0, 33.0, 17.6), (32.5, 33.5, -23.4), (-33.0, -32.0, 18.0),
    (-30.0, -29.0, -24.8), (33.0, 34.0, 17.3), (33.5, 34.5, -23.3), (-34.0, -33.0, 18.2),
    (-31.0, -30.0, -24.9), (34.0, 35.0, 16.9), (34.5, 35.0, -23.1), (-35.0, -34.0, 18.4),
    (-33.0, -31.0, -25.0), (35.0, 36.0, 16.5), (35.0, 36.0, -22.5), (-36.0, -35.0, 18.5),
    (-35.0, -33.0, -24.9), (36.0, 37.0, 15.9), (36.0, 37.0, -22.3), (-37.0, -36.0, 18.4),
    (-36.0, -35.0, -24.8), (37.0, 38.0, 15.3), (37.0, 38.0, -22.0), (-38.0, -37.0, 18.2),
    (-37.0, -36.0, -24.7), (38.0, 39.0, 14.5), (38.0, 39.0, -21.7), (-39.0, -38.0, 18.0),
    (-39.0, -37.0, -24.4), (39.0, 40.0, 13.8), (39.0, 40.0, -21.1), (-40.0, -39.0, 17.8),
    (-40.0, -39.0, -24.2), (40.0, 41.0, 12.9), (40.0, 41.0, -20.5), (-41.0, -40.0, 17.5),
    (-41.0, -40.0, -24.0), (41.0, 42.0, 12.3), (41.0, 42.0, -19.4), (-42.0, -41.0, 17.3),
    (-42.0, -41.0, -23.8), (42.0, 43.0, 11.5), (42.0, 43.0, -18.8), (-43.0, -42.0, 17.0),
    (-43.0, -42.0, -23.2), (43.0, 44.0, 11.1), (43.0, 44.0, -17.7), (-44.0, -43.0, 16.7),
    (-44.0, -43.0, -22.0), (44.0, 45.0, 10.2), (44.0, 45.0, -16.5), (-45.0, -44.0, 16.3),
    (-45.0, -44.0, -21.0), (45.0, 46.0, 8.3), (45.0, 46.0, -14.8), (-46.0, -45.0, 15.8),
    (-46.0, -45.0, -20.4), (46.0, 47.0, 6.7), (46.0, 47.0, -13.2), (-47.0, -46.0, 15.3),
    (-47.0, -46.0, -19.8), (47.0, 48.0, 5.5), (47.0, 48.0, -12.0), (-48.0, -47.0, 14.6),
    (-48.0, -47.0, -18.8), (48.0, 49.0, 4.0), (48.0, 49.0, -10.0), (-49.0, -48.0, 13.9),
    (-49.0, -48.0, -17.8), (49.0, 50.0, 1.5), (49.0, 50.0, -7.0), (-50.0, -49.0, 12.8),
    (-50.0, -49.0, -15.8), (-51.0, -50.0, 11.2), (-51.0, -50.0, -14.8), (-52.0, -51.0, 10.6),
    (-52.0, -51.0, -13.8), (-53.0, -52.0, 8.9), (-53.0, -52.0, -12.0), (-54.0, -53.0, 7.2),
    (-54.0, -53.0, -10.1), (-55.0, -54.0, 3.7), (-55.0, -54.0, -6.3),
]

# Cocoons, their Table VII and Sec. V: axis n = (sin t cos p, sin t sin p, cos t), pitch t = 35,
# yaw p = -29 deg, centres at +-z0 n, z0 = 3.5 kpc, galactocentric X from the Sun to the GC, Z to
# the north pole, Y completing a right-handed set (so Y points to l = +90), Sun at (-8.5, 0, 0).
COCOON = {"pitch": 35.0, "yaw": -29.0, "z0": 3.5, "sun_x": -8.5}


def cocoon_centres_lb():
    t, p = np.radians(COCOON["pitch"]), np.radians(COCOON["yaw"])
    n = np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])
    out = {}
    for name, s in (("north", 1.0), ("south", -1.0)):
        r = s * COCOON["z0"] * n - np.array([COCOON["sun_x"], 0.0, 0.0])
        out[name] = (float(np.degrees(np.arctan2(r[1], r[0]))),
                     float(np.degrees(np.arctan2(r[2], np.hypot(r[0], r[1])))))
    return out


def edge_rows(plane: np.ndarray, w: WCS, ny: int, nx: int, rows=EDGES_E, tol=0.35):
    """For each edges-E entry, the support edge on that side in our pixel rows inside the inner
    half of its b range, through our WCS. Returns a list of dicts with the offset in deg."""
    l, b = lonlat(w, ny, nx)
    bcol, lrow = b[:, 0], l[0]
    out = []
    for blo, bhi, le in rows:
        q = 0.25 * (bhi - blo)
        sel = np.where((bcol > blo + q) & (bcol < bhi - q) & (np.abs(bcol) <= 60))[0]
        for i in sel:
            on = plane[i] > 0
            side = on & ((lrow > 0) if le > 0 else (lrow < 0))
            if not side.any():
                out.append({"b": float(bcol[i]), "l_edge": le, "found": None, "ok": False})
                continue
            found = float(lrow[side].max() if le > 0 else lrow[side].min())
            out.append({"b": float(bcol[i]), "l_edge": le, "found": found,
                        "off": found - le, "ok": bool(abs(found - le) <= tol)})
    return out


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def flip_l(plane: np.ndarray, w: WCS, ny: int, nx: int) -> np.ndarray:
    """The same map with l -> -l, built through our WCS (the alternative orientation)."""
    l, b = lonlat(w, ny, nx)
    x, y = w.world_to_pixel_values(-l, b)
    return plane[np.rint(y).astype(int), np.rint(x).astype(int)]


def orientation_summary(zdir: Path, k: int = 5) -> dict:
    """Every orientation check on one of our energy bins, for the converted map and its l flip."""
    w, ny, nx, emin, emax, _ = our_grid()
    idx = regrid_index(w, ny, nx)
    sl = slice(k, k + 1)
    conv = {key: convert(zdir / v[0], v[1], w, ny, nx, emin[sl], emax[sl], idx)[0]
            for key, v in COMPONENTS.items()}
    for key in ("loop_dim", "loop_bright"):
        conv[key] = convert(zdir / EXTRA[key][0], EXTRA[key][1], w, ny, nx, emin[sl], emax[sl], idx)[0]
    l, b = lonlat(w, ny, nx)
    res = {"k": k}
    for name, fl in (("as_converted", False), ("flipped", True)):
        m = {key: (flip_l(v, w, ny, nx) if fl else v) for key, v in conv.items()}
        e = edge_rows(m["flatE"], w, ny, nx)
        r = {"edges_rows": len(e), "edges_ok": sum(x["ok"] for x in e),
             "edges_max_abs_off": max(abs(x.get("off", 99)) for x in e)}
        fbm = fits.getdata(TDIR / "fb_flat_mask.fits").astype(bool)
        if fbm.ndim == 3:
            fbm = fbm[k]
        r["jaccard_fb_flat_mask"] = jaccard(fbm, m["flatE"] > 0)
        c = m["cocoons"]
        s = b < 0
        r["cocoon_south_centroid_l"] = float((c[s] * l[s]).sum() / c[s].sum())
        r["cocoon_south_centroid_b"] = float((c[s] * b[s]).sum() / c[s].sum())
        r["cocoon_south_over_north_flux"] = float(c[s].sum() / c[~s].sum())
        ip = np.unravel_index(np.argmax(np.where(s, c, 0)), c.shape)
        r["cocoon_south_peak_lb"] = [float(l[ip]), float(b[ip])]
        for key, ours in (("loop_dim", "loopA"), ("loop_bright", "loopB")):
            ref = fits.getdata(TDIR / f"mu_{ours}_counts.fits")[k].astype(float)
            roi = (np.abs(b) >= 10)
            r[f"corr_{key}_vs_our_{ours}"] = float(np.corrcoef(m[key][roi], ref[roi])[0, 1])
        res[name] = r
    res["cocoon_centres_predicted_lb"] = cocoon_centres_lb()
    return res


def merge_json(path: Path, updates: dict) -> None:
    """Update top-level keys of the A8 output JSON, keeping the others."""
    d = json.loads(path.read_text()) if path.exists() else {}
    d.update(updates)
    path.write_text(json.dumps(d, indent=1, default=float) + "\n")


def cmd_orient(a) -> int:
    r = orientation_summary(a.zenodo_dir, a.k)
    print(json.dumps(r, indent=1))
    if a.out:
        merge_json(a.out, {"orientation": r})
    return 0


# ----------------------------------------------------------------------------- report

RUNS = Path(os.environ.get("HALO_LOCAL_DATA") or HERE.parents[2].parent / "local_data") / "r2cache"  # local copy of Totani_reanalysis/mcmc/pixelwise_r2 (as a5b_shape)


def _clean(run: Path, k: int):
    import a5b_shape
    return a5b_shape.load_clean(run, k)


def pulls(run: Path, labels: list[str]):
    """Halo or piece pulls against TRUTH at k04-k06 from load_clean chains."""
    rows, ok = [], True
    for k, truth in TRUTH.items():
        b = _clean(run, k)
        if b is None:
            rows.append({"k": k, "missing": True})
            ok = False
            continue
        row = {"k": k, "truth": truth, "dropped_steps": b["dropped_steps"], "pieces": {}}
        for lab in labels:
            x = b["chain"][:, b["labels"].index(lab)]
            p16, p50, p84 = np.percentile(x, [16, 50, 84])
            z = (p50 - truth) / (0.5 * (p84 - p16))
            row["pieces"][lab] = {"p16": p16, "p50": p50, "p84": p84, "pull": z, "within_1sigma": bool(abs(z) <= 1)}
            ok &= bool(abs(z) <= 1)
        rows.append(row)
    return {"pass": bool(ok), "bins": rows}


def cmd_report(a) -> int:
    root = a.runs
    gate_ii = pulls(root / "r2_cholis_ii_asimov", [HALO])
    gate_iii = pulls(root / "r2_cholis_iii_asimov", A5_LABELS)
    diag_i = pulls(root / "r2_cholis_i_asimov", [HALO])
    diag_t9 = {"ii": pulls(root / "r2_cholis_ii_asimov_t9", [HALO]),
               "iii": pulls(root / "r2_cholis_iii_asimov_t9", A5_LABELS)}
    out = {"criterion": "the scope note, A8 validation addition of 2026-10-21",
           "statistics": "statistical only, template-level, within the fig6 foreground model",
           "asimov": {"gate_ii": gate_ii, "gate_iii": gate_iii, "diagnostic_i": diag_i,
                      "diagnostic_table9": diag_t9}}
    passed = gate_ii["pass"] and gate_iii["pass"]
    out["asimov_pass"] = passed
    print(f"gate (ii): {'PASS' if gate_ii['pass'] else 'FAIL'}   gate (iii): {'PASS' if gate_iii['pass'] else 'FAIL'}")
    for g in (gate_ii, gate_iii, diag_i, diag_t9["ii"], diag_t9["iii"]):
        for row in g["bins"]:
            if row.get("missing"):
                print(f"  k{row['k']:02d} missing")
                continue
            print(f"  k{row['k']:02d} " + "  ".join(f"{lab.replace('nfw_rho2split_', '')[:16]} {v['p50']:.3f} ({v['pull']:+.2f})"
                                            for lab, v in row["pieces"].items()))
    if not passed:
        print("Asimov gate not passed: data results are not read (scope addition of 2026-10-21).")
        if a.out:
            merge_json(a.out, {"fits": out})
        return 2
    out["data"] = data_summary(root, a.fig6)
    if a.out:
        merge_json(a.out, {"fits": out})
    return 0


def data_summary(root: Path, fig6: Path) -> dict:
    """Halo at each bin relative to fig6, the A5 pieces, the Cholis coefficients, 2 Delta lnL."""
    d = {}
    f6 = {}
    for k in range(13):
        f = fig6 / f"mcmc_results_k{k:02d}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True)
            labs = [str(x) for x in z["labels"]]
            f6[k] = {"halo_p50": float(z["f_p50"][labs.index(HALO)]), "lnL": float(z["loglike_ml"])}
    for model, run, ks in (("i", "r2_cholis_i_data", range(3, 8)), ("ii", "r2_cholis_ii_data", range(3, 8)),
                           ("iii", "r2_cholis_iii_data", range(13))):
        rows = {}
        for k in ks:
            b = _clean(root / run, k)
            if b is None:
                continue
            z = np.load(root / run / f"mcmc_results_k{k:02d}.npz", allow_pickle=True)
            r = {"E_GeV": b["E"], "lnL": b["lnL"], "dropped_steps": b["dropped_steps"]}
            for lab in b["labels"]:
                if lab == HALO or lab.startswith("nfw_rho2split_") or lab.startswith("cholis_") or lab in ("ics_psf", "iso", "fb_pos", "fb_neg"):
                    r[lab] = [float(v) for v in np.percentile(b["chain"][:, b["labels"].index(lab)], [16, 50, 84])]
            if HALO in b["labels"] and k in f6:
                x = b["chain"][:, b["labels"].index(HALO)]
                r["halo_over_fig6"] = [float(v) for v in np.percentile(x / f6[k]["halo_p50"], [16, 50, 84])]
            if k in f6:
                r["two_dlnL_vs_fig6"] = 2.0 * (b["lnL"] - f6[k]["lnL"])
            rows[f"k{k:02d}"] = r
        d[model] = rows
    # A5 piece ratios to the |b| 10-20, |l| < 20 piece, joint, 10-40 GeV (k04-k06)
    import a5b_shape
    tags, S = a5b_shape.band_samples(root / "r2_cholis_iii_data", (4, 5, 6))
    if S is not None:
        d["iii_band_10_40"] = {t: [float(v) for v in np.percentile(S[:, j], [16, 50, 84])] for j, t in enumerate(tags)}
        d["iii_ratio_10_40_joint"] = {t: [float(v) for v in np.percentile(S[:, j] / S[:, 0], [16, 50, 84])]
                                      for j, t in enumerate(tags[1:], 1)}
    return d


# ----------------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("extract")
    p.add_argument("--zip", required=True)
    p.add_argument("--zenodo-dir", type=Path, default=ZEN_DIR)
    p = sub.add_parser("build")
    p.add_argument("--zenodo-dir", type=Path, default=ZEN_DIR)
    p.add_argument("--out-dir", type=Path, default=TDIR)
    p.add_argument("--components", default=",".join(COMPONENTS))
    p.add_argument("--json", type=Path, default=None, help="merge the conversion record into this JSON")
    p = sub.add_parser("mock")
    p.add_argument("--templates-dir", type=Path, default=TDIR)
    p.add_argument("--cholis-dir", type=Path, default=None, help="where mu_cholis_* are (default --templates-dir)")
    p.add_argument("--truth", choices=["one", "table9"], default="one",
                   help="their coefficients: 1.0 (the gate mock) or their Table IX values (diagnostic)")
    p.add_argument("--zenodo-dir", type=Path, default=ZEN_DIR, help="for --truth table9")
    p.add_argument("--out", type=Path, default=PROC / "mock_r2/asimov_cholis_ii_counts.fits")
    p.add_argument("--fig6-seed", type=Path, default=FIG6_SEED)
    p = sub.add_parser("seeds")
    p.add_argument("--out-root", type=Path, default=GSYS)
    p.add_argument("--fig6-seed", type=Path, default=FIG6_SEED)
    p.add_argument("--a5-seed", type=Path, default=A5_SEED)
    p = sub.add_parser("orient")
    p.add_argument("--zenodo-dir", type=Path, default=ZEN_DIR)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--out", type=Path, default=None, help="merge the result into this JSON (key orientation)")
    p = sub.add_parser("report")
    p.add_argument("--runs", type=Path, default=RUNS)
    p.add_argument("--fig6", type=Path, default=REPO / "pixelwise_mcmc/pixelwise_mcmc_results_fig6")
    p.add_argument("--out", type=Path, default=HERE.parent / "cholis_bubbles" / "A8_cholis_templates.json")
    a = ap.parse_args(argv)
    return {"extract": cmd_extract, "build": cmd_build, "mock": cmd_mock, "seeds": cmd_seeds,
            "orient": cmd_orient, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
