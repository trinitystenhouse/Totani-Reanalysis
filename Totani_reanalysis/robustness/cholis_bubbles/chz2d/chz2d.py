#!/usr/bin/env python3
r"""
Cholis, Hu & Zhong (2026, arXiv:2610.10695) re-derived in 2D in THEIR setup (the scope note,
dated addition of 28 Oct 2026, "Stage C2D"). Their published numbers (Tables V, VII, VIII, IX) were
obtained at 0.1 deg on CLEAN FRONT data from 0.275 GeV. Our earlier Stage C used their 0.25 deg / 1 deg
public maps on our 0.125 deg ULTRACLEANVETO data from 1.16 GeV, which is not their analysis. This
module rebuilds their analysis as stated in the paper and reproduces their numbers there, before any
3D re-derivation.

Their setup (paper Sec. III and Table I), reproduced here:
  data     Pass 8, CLEAN (evclass 256), FRONT (evtype 1), mission weeks 9-882 (4 Aug 2008 - 29 Apr
           2025), zmax 100 deg, DATA_QUAL==1, LAT_CONFIG==1, |ROCK_ANGLE| < 52 deg, IRF P8R3_CLEAN_V3
  binning  16 energy bins 0.275-928 GeV (their Table I edges), 120 x 120 deg centred on the GC,
           Cartesian 0.1 deg pixels (1200 x 1200, CAR, Galactic)
  ROI      ROI c: |l| <= 60, 10 <= |b| <= 60
  mask     4FGL-DR4, r_s (TS < 49) / r_l (TS >= 49) by bin (their Table I), plus |b| < 10
  model    Pi0+Bremss (one coefficient) and ICS of SL_Z6_R20_T100000_C5 (Ackermann et al. 2012 grid),
           isotropic (Ackermann 2015 model A), Loop I Dim / Bright shells (their Sec. II C, E^-2.4),
           Flat Bubbles (edges E, App. B Table XI, or Su et al. 2010 = their Ref. [19]), Cocoons (Table
           VII), Inner Bubbles (Table VIII, clipped to edges E), HLE (gNFW gamma = 1, rs = 20 kpc,
           rho_sun = 0.4 GeV cm^-3 at 8.5 kpc, rho^2 along the line of sight). Every template is
           PSF-convolved (their Sec. II F), one free non-negative coefficient per template per bin
  penalties  their Eq. 5: isotropic (model A) and Bubbles (Ackermann 2014 Table 2, on the Flat
           Bubbles). Loop I: width not published, no penalty (as Stage C, recorded)
  fit      deterministic Poisson maximum likelihood per bin (theirs: dynesty + NUTS; the best-fit
           -2 ln L is what Tables V, VII, VIII quote, so ML is the matching statistic)

How the templates are built (choices that are ours, recorded in every output's sidecar JSON):
  - every component is a function of direction, evaluated at HEALPix pixel centres (nside 2048 for
    the sharp-edged bubble components, 1024 for the smooth ones), multiplied by its spectrum and by
    the exposure (gtexpcube2, all-sky 0.25 deg, at the 8 log sub-bins of each bin), giving counts per
    sr per sub-bin
  - PSF: gtpsf for P8R3_CLEAN_V3 FRONT, averaged over (l, b) = (0, +30) and (0, -30); per bin the
    sub-bin PSFs are weighted by that template's counts in each sub-bin; convolution on the sphere
    (beam window from the radial profile, healpy smoothing), so the CAR distortion at high |b| does
    not enter
  - CAR pixel counts = mean of the (smoothed) HEALPix map over 3 x 3 sub-points x pixel solid angle
  - GALPROP maps (HEALPix nside 128, 38 energies 50 MeV - 814 GeV) interpolated log-log in E and
    bilinearly on the sphere. Above 814 GeV (top sub-bins of their last bin) extrapolated as a power
    law from the last two energies (flagged in the sidecar)
  - isotropic: model A band intensities, E^-2 within each band (the same rule as the penalties), so
    coefficient 1 = model A exactly; beyond the table, the last band's E^2 dN/dE held flat
  - bubble components and HLE: E^-2 within each bin, reference E^2 dN/dE = 1e-7 GeV cm^-2 s^-1 sr^-1
    per unit (flat: inside the outline; ellipsoids: per kpc of chord; HLE: per J / J(b = 90 deg))

Subcommands
  ebins            write the gtbindef text files (16 bins and the 128 sub-bins), MeV
  check-products   check the gt* products against this setup (grid, bins, exposure, PSF), JSON
  templates --name build one template (mu_<name>_counts.fits and _psf_counts.fits + sidecar JSON)
  mask             their 4FGL-DR4 Table I mask on the 0.1 deg grid
  fit              the model set of their Tables V, VII, VIII and Sec. V B (deterministic ML)
  report           validation against their published numbers (criteria in SCOPE, dated 28 Oct)

Paths: CHZ2D_ROOT (default <repo>/fermi_data/chz2d) holds products/, templates/, results/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CB = HERE.parent                                  # robustness/cholis_bubbles
REPO = HERE.parents[3]                            # the repository (or the cluster mini repo)
sys.path.insert(0, str(CB))
sys.path.insert(1, str(CB.parent / "common"))

# ----------------------------------------------------------------------------- their setup

EDGES_GEV = np.array([0.275, 0.357, 0.464, 0.603, 0.784, 1.02, 1.32, 1.72, 2.24, 2.91, 3.78, 4.91,
                      10.8, 23.7, 51.9, 114.0, 928.0])          # their Table I
NBIN = len(EDGES_GEV) - 1
N_SUB_E = 8                                                      # log sub-bins per bin
NPIX, BINSZ = 1200, 0.1                                          # 120 x 120 deg, 0.1 deg CAR
EXPO_NX, EXPO_NY, EXPO_BINSZ = 1440, 720, 0.25                   # all-sky exposure grid
SELECTION = {
    "evclass": 256, "evtype": 1, "zmax": 100.0, "irfs": "P8R3_CLEAN_V3",
    "filter": "(DATA_QUAL==1)&&(LAT_CONFIG==1)&&(ABS(ROCK_ANGLE)<52)",
    "week_first": 9, "week_last": 882,
    "emin_mev": 275.0, "emax_mev": 928000.0,
    "gtselect_cone": {"ra": 266.4051, "dec": -28.936175, "rad": 90.0},
}
PSF_DIRECTIONS_LB = [(0.0, 30.0), (0.0, -30.0)]
REF_E2F = 1e-7                                                   # GeV cm^-2 s^-1 sr^-1

# Their Table IX, E^2 dPhi/dE averaged over ROI c, 1e-8 GeV cm^-2 s^-1 sr^-1: (value, +2sig, -2sig),
# rows = their 16 bins. Transcribed 28 Oct 2026 from arXiv:2610.10695v1 (pdftotext -layout, page 24),
# every row checked against the layout text. A lower error of 0 means the value sits at zero.
TABLE_IX = {
    "flat": [(0, .08, 0), (0, .09, 0), (0, .09, 0), (0, .12, 0), (0, .81, 0), (.12, 1.37, .12),
             (1.38, 2.47, 1.38), (3.76, 2.50, 2.11), (5.49, 2.35, 1.98), (7.03, 2.66, 2.06),
             (8.93, 2.57, 2.21), (11.19, 2.08, 1.72), (11.92, 1.85, 1.65), (10.20, 1.35, 1.69),
             (6.58, 1.51, 1.69), (1.44, .42, .44)],
    "inner": [(5.53, .70, 1.47), (6.18, .65, 1.44), (6.60, .68, 1.35), (6.61, .55, 1.23), (7.08, .62, 1.25),
              (7.53, .57, 1.11), (6.89, .74, 1.31), (5.73, .69, 1.35), (5.26, .83, 1.37), (3.78, .97, 1.48),
              (3.31, .99, 1.51), (2.78, .77, 1.11), (1.23, .94, 1.23), (.59, 1.07, .59), (.94, 1.31, .94),
              (.01, .28, .01)],
    "cocoons": [(1.30, .30, .25), (1.53, .30, .26), (1.62, .30, .27), (1.74, .31, .27), (1.85, .31, .24),
                (1.89, .31, .24), (2.09, .28, .22), (1.90, .29, .21), (1.99, .31, .25), (2.01, .35, .25),
                (2.14, .34, .33), (1.90, .27, .21), (1.73, .34, .23), (1.63, .37, .35), (.88, .43, .36),
                (.13, .13, .13)],
}

# Their published -2 Delta ln L (ROI c, SL_Z6_R20_T100000_C5, all bins), with the models of `fit`
# whose difference reproduces each. Sign: negative = the first model fits better.
PUBLISHED = {
    "V1_edges_7par": {"value": -444.0, "a": "m7_E_hle", "b": "m7_su_hle",
                      "source": "Table V, edges E vs Ref. [19], Flat Bubbles & HLE (gamma = 1)"},
    "V2_edges_8par": {"value": -572.0, "a": "m8_E_final", "b": "m8_su_final",
                      "source": "Table V, edges E vs Ref. [19], Flat & Inner Bubbles & Cocoons"},
    "V3_cocoons": {"value": -3998.0, "a": "m8_E_hle_coc", "b": "m7_E_hle",
                   "source": "Table VII and Sec. V B, adding the Cocoons to Flat (E) & HLE"},
    "V4_inner_for_hle": {"value": -5018.0, "a": "m8_E_final", "b": "m8_E_hle_coc",
                         "source": "Table VIII, Inner Bubbles replacing the HLE (gamma = 1), Cocoons and edges E in both"},
    "V5_hle_on_final": {"value": -120.0, "a": "m9_E_final_hle", "b": "m8_E_final",
                        "source": "Sec. V B text, 'only 2 Delta ln L ~ 120' for the HLE added to the final model"},
}

# Foregrounds: their 2D model, or one of our GALPROP v57 3D models (d3_pipeline.GP_RUN run names; HEALPix
# output of gp_prod.qsub under CHZ2D_GP_OUT/<run>/, read and unit-checked by galprop_v57_io)
FG_2D = "slz6r20"
GP_RUN_3D = {"sa50_r12": "3Dgas_50_arms_final_nf_R12", "sa50_f98": "3Dgas_50_arms_final_nf_F98",
             "sa0_r12": "3Dgas_0_arms_final_nf_R12", "sa100_r12": "3Dgas_100_arms_final_nf_R12",
             "sa0_f98": "3Dgas_0_arms_final_nf_F98", "sa100_f98": "3Dgas_100_arms_final_nf_F98",
             "sa0": "3Dgas_0_arms_final_nf", "sa50": "3Dgas_50_arms_final_nf", "sa100": "3Dgas_100_arms_final_nf",
             "sa50std": "3Dgas_50_arms_std_final_nf"}
V57_PREFIX = {"pi0": "pi0_decay_healpix_57_", "bremss": "bremss_healpix_57_", "ics": "ics_isotropic_healpix_57_"}
FOREGROUNDS = [FG_2D] + list(GP_RUN_3D)
SHARED = ["iso_modelA", "loopI_dim", "loopI_bright"]
MODEL_EXTRA = {
    "m7_su_hle": ["chz_flat_Su2010", "hle_g1"],
    "m7_E_hle": ["chz_flat_E", "hle_g1"],
    "m8_E_hle_coc": ["chz_flat_E", "hle_g1", "chz_cocoons_pub"],
    "m8_E_final": ["chz_flat_E", "chz_inner_pub", "chz_cocoons_pub"],
    "m8_su_final": ["chz_flat_Su2010", "chz_inner_pub", "chz_cocoons_pub"],
    "m9_E_final_hle": ["chz_flat_E", "chz_inner_pub", "chz_cocoons_pub", "hle_g1"],
}


def base_for(fg: str) -> list[str]:
    if fg not in FOREGROUNDS:
        raise KeyError(f"foreground {fg}, known {FOREGROUNDS}")
    return [f"gas_{fg}", f"ics_{fg}"] + SHARED


def models_for(fg: str) -> dict:
    return {m: base_for(fg) + extra for m, extra in MODEL_EXTRA.items()}


def templates_for(fg: str) -> list[str]:
    """Templates a foreground needs built: all of them for the 2D model; for a 3D model only its gas
    and ICS (the geometric components, isotropic and Loop I are foreground-independent)."""
    if fg == FG_2D:
        return sorted({t for v in models_for(fg).values() for t in v})
    return [f"gas_{fg}", f"ics_{fg}"]


BASE = base_for(FG_2D)
MODELS = models_for(FG_2D)
FLAT_OF = {m: next(t for t in v if t.startswith("chz_flat")) for m, v in MODEL_EXTRA.items()}
TEMPLATES = templates_for(FG_2D)
SMOOTH_NSIDE, SHARP_NSIDE = 1024, 2048

# HLE (their Sec. II G, Eq. 3): gNFW, gamma = 1, rs = 20 kpc, rho(8.5 kpc) = 0.4 GeV cm^-3
HLE = {"gamma": 1.0, "rs": 20.0, "r_sun": 8.5, "rho_sun": 0.4}
# Loop I (their Sec. II C, Eqs. 1-2): shell 1 = Dim, shell 2 = Bright
LOOP = {"loopI_dim": {"l": 341.0, "b": 3.0, "d": 78.0, "rin": 62.0, "rout": 81.0, "A": 1.0e-8},
        "loopI_bright": {"l": 332.0, "b": 37.0, "d": 95.0, "rin": 58.0, "rout": 82.0, "A": 3.0e-8}}
LOOP_INDEX, LOOP_E0 = 2.4, 7.0


def root() -> Path:
    return Path(os.environ.get("CHZ2D_ROOT", REPO / "fermi_data" / "chz2d"))


def paths() -> dict:
    r = root()
    p = r / "products"
    return {"root": r, "products": p, "templates": r / "templates", "results": r / "results",
            "ccube": p / "ccube_chz2d.fits", "expcube": p / "expcube_chz2d_allsky.fits",
            "psf": [p / f"psf_chz2d_{tag}.fits" for tag in ("north_fine", "north_wide", "south_fine", "south_wide")],
            "mask": r / "templates" / "mask_chz2d_4fgl.fits",
            "galprop": Path(os.environ.get("CHZ2D_GALPROP", REPO / "fermi_data/totani/galprop_iem_grid/"
                                                            "SL_Z6_R20_T100000_C5/OUTPUT")),
            "psc": Path(os.environ.get("CHZ2D_PSC", REPO / "fermi_data/totani/templates/gll_psc_v35.fit"))}


def sub_edges_gev() -> np.ndarray:
    """(NBIN, N_SUB_E + 1) log-spaced sub-bin edges per bin."""
    return np.array([np.geomspace(EDGES_GEV[k], EDGES_GEV[k + 1], N_SUB_E + 1) for k in range(NBIN)])


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float) + "\n")


# ----------------------------------------------------------------------------- spectra

def ref_dnde(E_gev):
    """dN/dE (ph cm^-2 s^-1 sr^-1 GeV^-1) of the E^-2 reference, E^2 dN/dE = REF_E2F."""
    return REF_E2F / np.asarray(E_gev, float) ** 2


def iso_dnde(E_gev, table=None):
    """Ackermann et al. 2015 model A: per band photon flux I with E^-2 inside the band (the rule of
    cholis_penalties.to_bin), so dN/dE = I / (1/lo - 1/hi) / E^2. Outside the table: the nearest band's
    E^2 dN/dE held flat."""
    if table is None:
        import cholis_penalties as cp
        table = cp.load_tables()["isotropic"]
    lo, hi, I = table["emin"], table["emax"], table["I"]
    e2f = I / (1.0 / lo - 1.0 / hi)
    E = np.atleast_1d(np.asarray(E_gev, float))
    idx = np.clip(np.searchsorted(hi, E, side="right"), 0, len(lo) - 1)
    return e2f[idx] / E ** 2


def loop_dnde(E_gev, A: float):
    return A * (np.asarray(E_gev, float) / LOOP_E0) ** (-LOOP_INDEX)


def bin_photon_flux(dnde, lo: float, hi: float, n: int = 24) -> float:
    """Integral of dnde over [lo, hi] GeV: Gauss-Legendre in log E on each piece between the
    function's own break energies (attribute `breaks`, e.g. the model A band edges), so piecewise
    spectra are integrated exactly."""
    br = np.asarray(getattr(dnde, "breaks", []), float)
    cuts = np.unique(np.r_[lo, br[(br > lo) & (br < hi)], hi])
    x, w = np.polynomial.legendre.leggauss(n)
    tot = 0.0
    for a, b in zip(cuts[:-1], cuts[1:]):
        la, lb = np.log(a), np.log(b)
        E = np.exp(0.5 * (lb - la) * x + 0.5 * (lb + la))
        tot += 0.5 * (lb - la) * float(np.sum(w * dnde(E) * E))
    return tot


def e2f_flat(phi: float, lo: float, hi: float) -> float:
    """Bin photon flux -> E^2 dN/dE taken flat across the bin (the Stage C3 / Table IX convention)."""
    return phi / (1.0 / lo - 1.0 / hi)


# ----------------------------------------------------------------------------- spatial models

def hp_lonlat(nside: int, pix=None):
    import healpy as hp
    pix = np.arange(hp.nside2npix(nside)) if pix is None else pix
    th, ph = hp.pix2ang(nside, pix)
    l = (np.degrees(ph) + 180.0) % 360.0 - 180.0
    return l, 90.0 - np.degrees(th)


def _ray_sphere(mu, d, R):
    """Length of the ray s >= 0 (from the observer, direction at angle with cos = mu to the centre)
    inside a sphere of radius R whose centre is at distance d."""
    disc = (mu * d) ** 2 - d ** 2 + R ** 2
    sq = np.sqrt(np.maximum(disc, 0.0))
    s1, s2 = np.maximum(mu * d - sq, 0.0), np.maximum(mu * d + sq, 0.0)
    return np.where(disc > 0, s2 - s1, 0.0)


def shell_chord(l_deg, b_deg, l0, b0, d, rin, rout):
    """Path length (pc) along the line of sight (s >= 0 only) through a spherical shell (rin, rout)
    centred at distance d towards (l0, b0). Exact for an observer inside the shell's outer sphere,
    which is the case for shell 1 (d = 78 pc < r_out = 81 pc). The formula in
    Totani_paper_check/make_templates/build_loopI_template.py takes the full chord through the sphere
    (both sides of the observer). Inside ROI c the two agree for shell 2 and differ by under 3% in shape
    for shell 1 (correlation 0.992, checked 28 Oct), so the published loopA/loopB are not affected in
    practice; outside the ROI the old formula also puts a mirror image at the antipode."""
    l, b, l0r, b0r = map(np.radians, (l_deg, b_deg, l0, b0))
    mu = np.clip(np.sin(b) * np.sin(b0r) + np.cos(b) * np.cos(b0r) * np.cos(l - l0r), -1.0, 1.0)
    return np.maximum(_ray_sphere(mu, d, rout) - _ray_sphere(mu, d, rin), 0.0)


def gnfw_rho(r, gamma=HLE["gamma"], rs=HLE["rs"], r_sun=HLE["r_sun"], rho_sun=HLE["rho_sun"]):
    f = lambda x: (x / rs) ** (-gamma) * (1.0 + x / rs) ** (gamma - 3.0)  # noqa: E731
    return rho_sun * f(np.asarray(r, float)) / f(r_sun)


def hle_profile(psi_deg: np.ndarray, smax: float = 200.0, n: int = 20000) -> np.ndarray:
    """J(psi) = int rho^2 ds (GeV^2 cm^-6 kpc), on a log grid in s from the Sun (psi >= 0.01 deg)."""
    from scipy.integrate import simpson
    s = np.concatenate([[0.0], np.geomspace(1e-4, smax, n)])
    out = np.empty(len(psi_deg))
    R = HLE["r_sun"]
    for i, ps in enumerate(np.radians(psi_deg)):
        r = np.sqrt(R ** 2 + s ** 2 - 2.0 * R * s * np.cos(ps))
        out[i] = simpson(gnfw_rho(np.maximum(r, 1e-6)) ** 2, x=s)
    return out


_HLE_TAB: dict = {}


def hle_map(l_deg, b_deg):
    """J(psi) / J(90 deg) (dimensionless), interpolated in log J on a psi grid."""
    if "psi" not in _HLE_TAB:
        psi = np.concatenate([np.geomspace(0.01, 10.0, 400), np.linspace(10.05, 180.0, 800)])
        _HLE_TAB["psi"], _HLE_TAB["lj"] = psi, np.log(hle_profile(psi))
        _HLE_TAB["j90"] = float(np.exp(np.interp(90.0, psi, _HLE_TAB["lj"])))
    cospsi = np.cos(np.radians(b_deg)) * np.cos(np.radians(l_deg))
    psi = np.degrees(np.arccos(np.clip(cospsi, -1.0, 1.0)))
    return np.exp(np.interp(np.maximum(psi, 0.01), _HLE_TAB["psi"], _HLE_TAB["lj"])) / _HLE_TAB["j90"]


# 5 Nov 2026, cause-2 test: their PUBLIC maps (Zenodo 23199004) in place of our renderings of the same published
# geometry. Their release has Flat E, Inner, Cocoons and the two Loop I shells, but no Su 2010 map, so the Su 2010
# outline stays our rendering. Each map is 140 x 140 deg CAR at 0.25 deg (Inner and Cocoons on 1 deg pixels), l
# increasing with column (a8_cholis_templates.their_wcs), one spectral shape for every plane, so the spatial pattern is
# the sum over planes. Normalisation (so coefficients and penalties mean what they mean for our renderings): Flat E =
# 1 on its plateau (as chz_flat_E), Inner and Cocoons = our rendering's total inside their 140 deg box (free
# coefficients, no penalty), Loop I = our rendered shell's total inside the box (coefficient 1 = their Eqs. 1-2 spectrum).
PUBMAP = {"pubmap_flatE": ("Bubbles_Edges_Alternative_E_flux_140x140_E_50-814009_MeV_Cartesian.fits", "chz_flat_E", "plateau"),
          "pubmap_inner": ("BubblesInner_with_Boundaries_EmissStoN_1_a_2p5kpc_b_4p3kpc_x0_6p2kpc_pitch_0deg_yaw_0deg_flux_"
                           "140x140_E_50-814009_MeV_Cartesian.fits", "chz_inner_pub", "total"),
          "pubmap_cocoons": ("Cocoons_EmissStoN_10_a_2p0kpc_b_1p0kpc_x0_3p5kpc_pitch_35deg_yaw_-29deg_flux_140x140_E_50-"
                             "814009_MeV_Cartesian.fits", "chz_cocoons_pub", "total"),
          "pubmap_loop_dim": ("LoopI_Dim_Shell_flux_140x140_E_50-814009_MeV_Cartesian.fits", "loopI_dim", "total"),
          "pubmap_loop_bright": ("LoopI_Bright_Shell_flux_140x140_E_50-814009_MeV_Cartesian.fits", "loopI_bright", "total")}
PUBMAP_N, PUBMAP_BINSZ = 560, 0.25
# label substitutions for CHZ2D_PUBMAPS (comma list of: flatE, inner, cocoons, loop)
PUBMAP_SUBS = {"flatE": {"chz_flat_E": "pubmap_flatE"}, "inner": {"chz_inner_pub": "pubmap_inner"},
               "cocoons": {"chz_cocoons_pub": "pubmap_cocoons"},
               "loop": {"loopI_dim": "pubmap_loop_dim", "loopI_bright": "pubmap_loop_bright"}}


def pubmap_component(name: str):
    from astropy.io import fits
    fname, ours, norm = PUBMAP[name]
    zdir = Path(os.environ.get("CHZ2D_ZENODO", REPO / "fermi_data" / "cholis_zenodo"))
    with fits.open(zdir / fname, memmap=False) as h:
        F = np.asarray(h[0].data, float)
    if F.ndim != 3 or F.shape[1:] != (PUBMAP_N, PUBMAP_N) or not np.isfinite(F).all() or F.min() < 0:
        raise ValueError(f"{fname}: unexpected shape {F.shape} or values")
    S = F.sum(axis=0)

    def look(l, b):
        lw = (np.asarray(l, float) + 180.0) % 360.0 - 180.0
        col = np.floor(lw / PUBMAP_BINSZ + PUBMAP_N / 2.0).astype(int)
        row = np.floor(np.asarray(b, float) / PUBMAP_BINSZ + PUBMAP_N / 2.0).astype(int)
        ok = (col >= 0) & (col < PUBMAP_N) & (row >= 0) & (row < PUBMAP_N)
        out = np.zeros(np.shape(lw))
        out[ok] = S[row[ok], col[ok]]
        return out
    if norm == "plateau":
        scale = 1.0 / float(np.median(S[S > 0.5 * S.max()]))
    else:
        import healpy as hp
        nside = 256
        l, b = hp_lonlat(nside)
        lw = (l + 180.0) % 360.0 - 180.0
        box = (np.abs(lw) < 0.5 * PUBMAP_N * PUBMAP_BINSZ) & (np.abs(b) < 0.5 * PUBMAP_N * PUBMAP_BINSZ)
        fo, _ = geometry_component(ours)
        scale = float(fo(l[box], b[box]).sum()) / max(float(look(l[box], b[box]).sum()), 1e-300)  # totals inside their 140 deg box
    return (lambda l, b: look(l, b) * scale), {"public_map": fname, "normalised_as": f"{ours} ({norm})", "scale": scale}


def geometry_component(name: str, P: dict | None = None):
    """(spatial function of (l, b) arrays, description) for the energy-independent components."""
    import cholis_geometry as cg
    if name in PUBMAP:
        return pubmap_component(name)
    if name.startswith(("chz_cocoons_scan_", "chz_inner_scan_")):
        comp, fg = name[4:].split("_scan_")
        return scan_geometry_component(fg, comp, P or paths())
    E = cg.Outline()                      # edges E, their App. B / Table XI
    if name == "chz_flat_E":
        return (lambda l, b: cg.outline_mask(l, b, E).astype(float)), {"outline": "E (App. B)"}
    if name == "chz_flat_Su2010":
        su = cg.su2010_outline()
        return (lambda l, b: cg.outline_mask(l, b, su).astype(float)), {"outline": "Su et al. 2010 Table 1 (Ref. [19])"}
    if name == "chz_cocoons_pub":
        g = cg.COCOONS_PUBLISHED
        return (lambda l, b: cg.spheroid_pair(l, b, g)), {"cocoons": cg.asdict(g), "unit": "kpc of chord"}
    if name == "chz_inner_pub":
        g = cg.INNER_PUBLISHED
        return (lambda l, b: cg.spheroid_pair(l, b, g) * cg.outline_mask(l, b, E)), \
            {"inner": cg.asdict(g), "clipped_to": "edges E", "unit": "kpc of chord"}
    if name in LOOP:
        p = LOOP[name]
        return (lambda l, b: shell_chord(l, b, p["l"], p["b"], p["d"], p["rin"], p["rout"]) / (p["rout"] - p["rin"])), \
            {"shell": p, "unit": "chord / shell thickness"}
    if name == "iso_modelA":
        return (lambda l, b: np.ones(np.shape(l))), {"unit": "1"}
    if name == "hle_g1":
        return hle_map, {"hle": HLE, "unit": "J / J(psi = 90 deg)"}
    raise KeyError(name)


def spectrum_of(name: str):
    if name in PUBMAP:
        return spectrum_of(PUBMAP[name][1])
    if name in ("chz_flat_E", "chz_flat_Su2010", "chz_cocoons_pub", "chz_inner_pub", "hle_g1") or "_scan_" in name:
        return ref_dnde, "E^-2, E^2 dN/dE = 1e-7 GeV cm^-2 s^-1 sr^-1 per unit"
    if name == "iso_modelA":
        import cholis_penalties as cp
        t = cp.load_tables()["isotropic"]
        f = lambda E: iso_dnde(E, t)  # noqa: E731
        f.breaks = np.r_[t["emin"], t["emax"][-1]]
        return f, "Ackermann 2015 model A, E^-2 within its bands"
    if name in LOOP:
        A = LOOP[name]["A"]
        return (lambda E: loop_dnde(E, A)), f"{A:g} (E / 7 GeV)^-2.4 GeV^-1 cm^-2 s^-1 sr^-1 per unit"
    raise KeyError(name)


# ----------------------------------------------------------------------------- GALPROP maps

def read_galprop(path: Path):
    from astropy.io import fits
    with fits.open(path) as h:
        hdr = h["SKYMAP"].header
        spec = np.asarray(h["SKYMAP"].data["Spectra"], np.float64)       # dN/dE, MeV^-1
        en = h["ENERGIES"].data
        E = np.asarray(en[en.columns.names[0]], float)                    # MeV
    if str(hdr["ORDERING"]).strip().upper() != "RING":
        raise ValueError(f"{path}: ORDERING {hdr['ORDERING']}, expected RING")
    return spec, E / 1e3, int(hdr["NSIDE"])


class GalpropComponent:
    """dN/dE (GeV^-1) of gas (pi0 + bremss) or ICS at arbitrary target pixels and energies, for the 2D
    model (v54 files) or a v57 3D model."""

    FILES = {"gas_slz6r20": ("pi0_decay_healpix_54_Lorimer_z6kpc_R20kpc_Ts100000K_EBV5mag.gz",
                             "bremss_healpix_54_Lorimer_z6kpc_R20kpc_Ts100000K_EBV5mag.gz"),
             "ics_slz6r20": ("ics_isotropic_healpix_54_Lorimer_z6kpc_R20kpc_Ts100000K_EBV5mag.gz",)}

    @staticmethod
    def is_galprop(name: str) -> bool:
        return name.startswith(("gas_", "ics_")) and name.split("_", 1)[1] in FOREGROUNDS

    def __init__(self, name: str, P: dict):
        kind, fg = name.split("_", 1)
        self.fg, self.files, self.nest = fg, [], False
        parts = []
        if fg == FG_2D:
            for f in self.FILES[name]:
                s, e, n = read_galprop(P["galprop"] / f)
                self.files.append({"file": f, "md5": md5(P["galprop"] / f)})
                parts.append((s, e, n))
        else:
            sys.path.insert(0, str(REPO / "Totani_paper_check" / "make_templates"))
            import galprop_v57_io as gio
            units = os.environ.get("CHZ2D_V57_UNITS", "dnde")
            d = Path(os.environ.get("CHZ2D_GP_OUT", Path("galprop/runs/out"))) / GP_RUN_3D[fg]
            for comp in (("pi0", "bremss") if kind == "gas" else ("ics",)):
                hits = sorted(d.glob(V57_PREFIX[comp] + "*.gz")) or sorted(d.glob(V57_PREFIX[comp] + "*"))
                if len(hits) != 1:
                    raise SystemExit(f"{d}: expected one {V57_PREFIX[comp]}* file, found {[h.name for h in hits]}")
                sm = gio.read_skymap(str(hits[0]))
                spec = gio.to_dnde(sm, units)                         # MeV^-1, units checked by slope
                self.nest = sm["ordering"] == "NESTED"
                self.files.append({"file": str(hits[0]), "md5": md5(hits[0]), "units": units,
                                   "ordering": sm["ordering"], "layout": sm["layout"]})
                parts.append((spec, sm["E_mev"] / 1e3, sm["nside"]))
        spec, E, nside = parts[0]
        for s2, e2, n2 in parts[1:]:
            if n2 != nside or not np.allclose(e2, E):
                raise ValueError("GALPROP components on different grids")
            spec = spec + s2
        self.lspec = np.log(np.maximum(spec * 1e3, 1e-300))   # GeV^-1
        self.lE = np.log(E)
        self.E = E
        self.nside = nside
        self.extrapolated = []

    def at_energy(self, E_gev: float) -> np.ndarray:
        x = np.log(E_gev)
        if x > self.lE[-1]:
            self.extrapolated.append(float(E_gev))
            i = len(self.lE) - 2
        elif x < self.lE[0]:
            self.extrapolated.append(float(E_gev))
            i = 0
        else:
            i = int(np.clip(np.searchsorted(self.lE, x) - 1, 0, len(self.lE) - 2))
        t = (x - self.lE[i]) / (self.lE[i + 1] - self.lE[i])
        return np.exp((1 - t) * self.lspec[:, i] + t * self.lspec[:, i + 1])


# ----------------------------------------------------------------------------- exposure and PSF

class Exposure:
    """gtexpcube2 all-sky CAR cube, bilinear on the sky (wrapping in l), log-linear in E."""

    def __init__(self, path: Path):
        from astropy.io import fits
        with fits.open(path) as h:
            self.cube = np.asarray(h[0].data, np.float64)
            hd = h[0].header
            en = h["ENERGIES"].data
            self.E = np.asarray(en[en.columns.names[0]], float) / 1e3   # MeV -> GeV
        self.crpix = (hd["CRPIX1"], hd["CRPIX2"])
        self.crval = (hd["CRVAL1"], hd["CRVAL2"])
        self.cdelt = (hd["CDELT1"], hd["CDELT2"])
        if not (str(hd["CTYPE1"]).startswith("GLON") and str(hd["CTYPE1"]).endswith("CAR")):
            raise ValueError(f"exposure CTYPE1 {hd['CTYPE1']}, expected GLON-CAR")
        nx = self.cube.shape[2]
        if abs(abs(self.cdelt[0]) * nx - 360.0) > 1e-6:
            raise ValueError("exposure cube is not all-sky in longitude")
        self.lE = np.log(self.E)
        self._coords = None
        self._planes: dict = {}

    def set_points(self, l_deg, b_deg):
        dl = ((np.asarray(l_deg) - self.crval[0] + 180.0) % 360.0) - 180.0
        x = dl / self.cdelt[0] + self.crpix[0] - 1.0
        y = (np.asarray(b_deg) - self.crval[1]) / self.cdelt[1] + self.crpix[1] - 1.0
        y = np.clip(y, 0.0, self.cube.shape[1] - 1.0)   # no wrapping across the poles
        self._coords = np.vstack([y, x])
        self._planes = {}

    def _plane(self, j: int) -> np.ndarray:
        from scipy.ndimage import map_coordinates
        if j not in self._planes:
            if len(self._planes) > 2:
                self._planes.pop(next(iter(self._planes)))
            # 'grid-wrap' wraps the longitude axis; latitude stays inside [-90, 90] by construction
            self._planes[j] = map_coordinates(self.cube[j], self._coords, order=1, mode="grid-wrap")
        return self._planes[j]

    def at_energy(self, E_gev: float) -> np.ndarray:
        x = np.log(E_gev)
        if x < self.lE[0] - 1e-9 or x > self.lE[-1] + 1e-9:
            raise ValueError(f"E = {E_gev} GeV outside the exposure planes [{self.E[0]}, {self.E[-1]}]")
        j = int(np.clip(np.searchsorted(self.lE, x) - 1, 0, len(self.lE) - 2))
        t = (x - self.lE[j]) / (self.lE[j + 1] - self.lE[j])
        a, b = self._plane(j), self._plane(j + 1)
        return np.exp((1 - t) * np.log(np.maximum(a, 1e-30)) + t * np.log(np.maximum(b, 1e-30)))


def read_gtpsf(path: Path):
    """(E GeV, theta deg, psf (nE, ntheta) sr^-1) from a gtpsf output file."""
    from astropy.io import fits
    with fits.open(path) as h:
        names = {x.name.upper(): x for x in h}
        p = names["PSF"].data
        cols = {c.upper(): c for c in p.columns.names}
        E = np.asarray(p[cols["ENERGY"]], float) / 1e3
        psf = np.asarray(p[cols["PSF"]], float)
        t = names["THETA"].data
        th = np.asarray(t[t.columns.names[0]], float)
    return E, th, psf


class PSF:
    """Direction-averaged PSF on a merged theta grid (fine table below its edge, wide table above)."""

    def __init__(self, files):
        if len(files) % 2:
            raise ValueError("PSF files come in (fine, wide) pairs, one pair per direction")
        tabs = []
        for fine, wide in zip(files[0::2], files[1::2]):
            Ef, tf, pf = read_gtpsf(fine)
            Ew, tw, pw = read_gtpsf(wide)
            if not np.allclose(Ef, Ew):
                raise ValueError("fine and wide gtpsf energies differ")
            cut = tf[-1] * 0.98
            th = np.concatenate([tf[tf <= cut], tw[tw > cut]])
            ps = np.concatenate([pf[:, tf <= cut], pw[:, tw > cut]], axis=1)
            tabs.append((Ef, th, ps))
        E0, th0, _ = tabs[0]
        for E, th, _ in tabs[1:]:
            if not (np.allclose(E, E0) and np.allclose(th, th0)):
                raise ValueError("PSF tables of the two directions on different grids")
        self.E, self.theta = E0, th0
        self.psf = np.mean([t[2] for t in tabs], axis=0)
        self.lE = np.log(self.E)

    def at_energy(self, E_gev: float) -> np.ndarray:
        x = np.log(E_gev)
        j = int(np.clip(np.searchsorted(self.lE, x) - 1, 0, len(self.lE) - 2))
        t = np.clip((x - self.lE[j]) / (self.lE[j + 1] - self.lE[j]), 0.0, 1.0)
        a, b = np.maximum(self.psf[j], 1e-300), np.maximum(self.psf[j + 1], 1e-300)
        return np.exp((1 - t) * np.log(a) + t * np.log(b))

    def containment(self, prof: np.ndarray, frac: float = 0.68) -> float:
        th = np.radians(self.theta)
        from scipy.integrate import cumulative_trapezoid
        c = cumulative_trapezoid(2 * np.pi * prof * np.sin(th), th, initial=0.0)
        return float(np.interp(frac * c[-1], c, self.theta))


def beam_window(prof: np.ndarray, theta_deg: np.ndarray, lmax: int) -> np.ndarray:
    """b_l = 2 pi int prof(theta) P_l(cos theta) sin theta dtheta, normalised to b_0 = 1 (healpy's
    beam2bl recursion, vectorised over theta)."""
    from scipy.integrate import trapezoid
    th = np.radians(theta_deg)
    x, w = np.cos(th), prof * np.sin(th)
    bl = np.zeros(lmax + 1)
    p0, p1 = np.ones_like(x), x.copy()
    bl[0] = trapezoid(w * p0, th)
    if lmax >= 1:
        bl[1] = trapezoid(w * p1, th)
    for l in range(2, lmax + 1):
        p2 = (x * p1 * (2 * l - 1) - p0 * (l - 1)) / l
        bl[l] = trapezoid(w * p2, th)
        p0, p1 = p1, p2
    return bl / bl[0]


def choose_lmax(r68_deg: float, nside: int) -> int:
    """Multipoles needed for a PSF of 68% radius r68: up to where the beam is ~1e-6 (Gaussian estimate,
    sigma ~ r68 / 1.5), at least 64, at most 3 nside - 1."""
    sig = np.radians(max(r68_deg, 1e-3)) / 1.5
    l = int(np.ceil(np.sqrt(2.0 * np.log(1e6)) / sig))
    return int(np.clip(l, 64, 3 * nside - 1))


# ----------------------------------------------------------------------------- the CAR grid

class Grid:
    def __init__(self, ccube: Path):
        from astropy.io import fits
        from astropy.wcs import WCS
        with fits.open(ccube) as h:
            self.hdr = h[0].header.copy()
            eb = h["EBOUNDS"].data
            self.emin = np.asarray(eb["E_MIN"], float) / 1e6       # keV -> GeV
            self.emax = np.asarray(eb["E_MAX"], float) / 1e6
            self.ebounds = h["EBOUNDS"].copy()
        self.w = WCS(self.hdr).celestial
        self.ny, self.nx = int(self.hdr["NAXIS2"]), int(self.hdr["NAXIS1"])
        self.binsz = abs(float(self.hdr["CDELT2"]))

    def check(self) -> list[str]:
        bad = []
        if (self.nx, self.ny) != (NPIX, NPIX):
            bad.append(f"grid {self.nx} x {self.ny}, expected {NPIX} x {NPIX}")
        if abs(self.binsz - BINSZ) > 1e-9 or abs(abs(float(self.hdr["CDELT1"])) - BINSZ) > 1e-9:
            bad.append(f"pixel size {self.hdr['CDELT1']}, {self.hdr['CDELT2']}, expected {BINSZ}")
        if len(self.emin) != NBIN or not np.allclose(np.r_[self.emin, self.emax[-1]], EDGES_GEV, rtol=1e-4):
            bad.append(f"energy edges {np.r_[self.emin, self.emax[-1]].round(4).tolist()} differ from their Table I")
        for k in ("CTYPE1", "CTYPE2"):
            if not str(self.hdr[k]).endswith("CAR") or "GL" not in str(self.hdr[k]):
                bad.append(f"{k} = {self.hdr[k]}, expected GLON/GLAT-CAR")
        return bad

    def lonlat(self, dx: float = 0.0, dy: float = 0.0):
        yy, xx = np.mgrid[:self.ny, :self.nx]
        l, b = self.w.pixel_to_world_values(xx + dx, yy + dy)
        return (np.asarray(l) + 180.0) % 360.0 - 180.0, np.asarray(b)

    def omega(self) -> np.ndarray:
        """Exact CAR pixel solid angle (sr)."""
        _, b = self.lonlat()
        h = np.radians(self.binsz) / 2.0
        br = np.radians(b)
        return np.radians(self.binsz) * (np.sin(br + h) - np.sin(br - h))

    def roi_c(self) -> np.ndarray:
        l, b = self.lonlat()
        return (np.abs(l) <= 60.0) & (np.abs(b) >= 10.0) & (np.abs(b) <= 60.0)


def sample_car(grid: Grid, hmap: np.ndarray, n_sub: int = 3) -> np.ndarray:
    """Mean of a HEALPix map over n_sub x n_sub points inside each CAR pixel (bilinear on the sphere)."""
    import healpy as hp
    off = (np.arange(n_sub) + 0.5) / n_sub - 0.5
    acc = np.zeros((grid.ny, grid.nx))
    for dy in off:
        for dx in off:
            l, b = grid.lonlat(dx, dy)
            acc += hp.get_interp_val(hmap, np.radians(90.0 - b), np.radians(l % 360.0))
    return acc / n_sub ** 2


# ----------------------------------------------------------------------------- template builder

def build_template(name: str, P: dict, nside: int | None = None, n_sub_pix: int = 3,
                   chunk: int = 1 << 22, log=print) -> dict:
    import healpy as hp
    from astropy.io import fits
    t0 = time.time()
    grid = Grid(P["ccube"])
    bad = grid.check()
    if bad:
        raise SystemExit("ccube does not match their setup: " + "; ".join(bad))
    is_gp = GalpropComponent.is_galprop(name)
    nside = nside or (SHARP_NSIDE if name.startswith("chz_") else SMOOTH_NSIDE)
    npix = hp.nside2npix(nside)
    log(f"[{name}] nside {nside} ({hp.nside2resol(nside, arcmin=True) / 60:.4f} deg), {npix} pixels")
    l, b = hp_lonlat(nside)
    expo = Exposure(P["expcube"])
    expo.set_points(l, b)
    psf = PSF(P["psf"])
    if is_gp:
        gp = GalpropComponent(name, P)
        th, ph = np.radians(90.0 - b), np.radians(l % 360.0)
        ipix, iw = hp.get_interp_weights(gp.nside, th, ph, nest=gp.nest)
        spatial, meta = None, {"galprop": gp.files}
        spec_desc = "GALPROP dN/dE, log-log in E"
    else:
        fn, meta = geometry_component(name, P)
        spatial = np.empty(npix)
        for i in range(0, npix, chunk):
            spatial[i:i + chunk] = fn(l[i:i + chunk], b[i:i + chunk])
        if not np.all(np.isfinite(spatial)) or spatial.min() < 0:
            raise ValueError(f"{name}: spatial map not finite and non-negative")
        dnde, spec_desc = spectrum_of(name)
    del l, b
    om_hp = hp.nside2pixarea(nside)
    om_car = grid.omega()
    roi = grid.roi_c()
    sub = sub_edges_gev()
    nopsf = np.zeros((NBIN, grid.ny, grid.nx), np.float32)
    withpsf = np.zeros((NBIN, grid.ny, grid.nx), np.float32)
    per_bin = []
    for k in range(NBIN):
        dens = np.zeros(npix)
        wts, prof = [], np.zeros_like(psf.theta)
        phi_ref = 0.0
        for s in range(N_SUB_E):
            e1, e2 = sub[k, s], sub[k, s + 1]
            ec, dlog = np.sqrt(e1 * e2), np.log(e2 / e1)
            if is_gp:
                f = gp.at_energy(ec)                               # nside_gp map, GeV^-1
                d = (f[ipix] * iw).sum(axis=0) * ec * dlog          # photons cm^-2 s^-1 sr^-1
            else:
                d = spatial * bin_photon_flux(dnde, e1, e2)          # exact sub-bin photon flux
            d = d * expo.at_energy(ec)                             # counts sr^-1
            w = float(d.sum() * om_hp)
            dens += d
            wts.append(w)
            prof += w * psf.at_energy(ec)
        if not is_gp:
            phi_ref = bin_photon_flux(dnde, EDGES_GEV[k], EDGES_GEV[k + 1])
        prof /= max(sum(wts), 1e-300)
        r68 = psf.containment(prof)
        lmax = choose_lmax(r68, nside)
        bl = beam_window(prof, psf.theta, lmax)
        sm = hp.smoothing(dens, beam_window=bl, lmax=lmax, iter=1)
        nopsf[k] = sample_car(grid, dens, n_sub_pix) * om_car
        withpsf[k] = sample_car(grid, sm, n_sub_pix) * om_car
        rec = {"k": k, "E_GeV": [float(EDGES_GEV[k]), float(EDGES_GEV[k + 1])],
               "counts_allsky": float(sum(wts)), "counts_car_nopsf": float(nopsf[k].sum()),
               "counts_car_psf": float(withpsf[k].sum()), "counts_roi_c_psf": float(withpsf[k][roi].sum()),
               "psf_r68_deg": r68, "lmax": lmax, "sub_bin_weights": [w / max(sum(wts), 1e-300) for w in wts]}
        if not is_gp:
            rec["ref_photon_flux_per_unit"] = phi_ref
        per_bin.append(rec)
        log(f"[{name}] k{k:02d} {EDGES_GEV[k]:.3f}-{EDGES_GEV[k + 1]:.3f} GeV  r68 {r68:.3f} deg  lmax {lmax}  "
            f"CAR counts {rec['counts_car_nopsf']:.4g} -> {rec['counts_car_psf']:.4g}  ({time.time() - t0:.0f} s)")
    # ROI c average E^2 dN/dE per unit coefficient (Table IX convention: flat across the bin, all ROI c
    # pixels, solid-angle weighted, masked directions included as in their Fig. 15)
    if not is_gp:
        car_spatial = sample_car(grid, spatial, n_sub_pix)
        mean_sp = float((car_spatial * om_car)[roi].sum() / om_car[roi].sum())
        for rec in per_bin:
            lo, hi = rec["E_GeV"]
            rec["roi_c_mean_spatial"] = mean_sp
            rec["roi_c_e2f_per_unit"] = mean_sp * e2f_flat(rec["ref_photon_flux_per_unit"], lo, hi)
    out_dir = P["templates"]
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for tag, cube in (("", nopsf), ("_psf", withpsf)):
        h = fits.Header()
        for key in ("CTYPE1", "CRPIX1", "CRVAL1", "CDELT1", "CUNIT1", "CTYPE2", "CRPIX2", "CRVAL2", "CDELT2", "CUNIT2"):
            if key in grid.hdr:
                h[key] = grid.hdr[key]
        h["BUNIT"] = "counts"
        h["CHZNAME"] = name
        h["CHZPSF"] = (bool(tag), "PSF-convolved on the sphere (gtpsf CLEAN FRONT)")
        h["CHZNSIDE"] = nside
        p = out_dir / f"mu_{name}{tag}_counts.fits"
        fits.HDUList([fits.PrimaryHDU(cube, header=h), grid.ebounds.copy()]).writeto(p, overwrite=True)
        files[p.name] = md5(p)
    side = {"name": name, "nside": nside, "n_sub_pix": n_sub_pix, "n_sub_energy": N_SUB_E,
            "spectrum": spec_desc, "meta": meta, "bins": per_bin, "files": files,
            "inputs": {"ccube": md5(P["ccube"]), "expcube": md5(P["expcube"]),
                       "psf": {Path(p).name: md5(p) for p in P["psf"]}},
            "galprop_extrapolated_GeV": sorted(set(gp.extrapolated)) if is_gp else [],
            "seconds": time.time() - t0}
    write_json(out_dir / f"mu_{name}.json", side)
    log(f"[{name}] done in {side['seconds']:.0f} s: {files}")
    return side


# ----------------------------------------------------------------------------- mask

def build_mask(P: dict) -> dict:
    import cholis_mask as cm
    from astropy.io import fits
    grid = Grid(P["ccube"])
    bad = grid.check()
    if bad:
        raise SystemExit("ccube does not match their setup: " + "; ".join(bad))
    radii = [(k, cm.TABLE_I[k][2], cm.TABLE_I[k][3]) for k in range(NBIN)]
    for k in range(NBIN):
        lo, hi = cm.TABLE_I[k][:2]
        if not (np.isclose(lo, EDGES_GEV[k]) and np.isclose(hi, EDGES_GEV[k + 1])):
            raise ValueError(f"cholis_mask.TABLE_I row {k} {lo}-{hi} != EDGES_GEV")
    cm.PSC = P["psc"]
    glon, glat, high, ext, n_nan = cm.catalogue()
    keep = cm.build_keep(grid.w, grid.ny, grid.nx, radii, glon, glat, high)
    _, b = grid.lonlat()
    keep &= (np.abs(b) >= 10.0)[None]
    P["mask"].parent.mkdir(parents=True, exist_ok=True)
    cm.write(P["mask"], keep, grid.hdr, "Cholis et al. 2026 Table I radii on their 16 bins, 0.1 deg; |b| < 10 masked")
    roi = grid.roi_c()
    chk = cm.check_discs(keep, grid.w, grid.ny, grid.nx, radii, glon, glat, high, n=200)
    res = {"file": P["mask"].name, "md5": md5(P["mask"]), "catalogue": P["psc"].name, "md5_catalogue": md5(P["psc"]),
           "n_sources": int(len(glon)), "n_ts_ge_49": int(high.sum()), "n_no_signif_treated_as_high": n_nan,
           "masked_frac_roi_c": [float(1 - keep[k][roi].mean()) for k in range(NBIN)], "check_discs": chk}
    write_json(P["results"] / "chz2d_mask.json", res)
    print(json.dumps(res, indent=1))
    return res


# ----------------------------------------------------------------------------- fits

def load_template(P: dict, name: str):
    from astropy.io import fits
    cube = np.asarray(fits.getdata(P["templates"] / f"mu_{name}_psf_counts.fits"), float)
    side = json.loads((P["templates"] / f"mu_{name}.json").read_text())
    return cube, side


def penalties(k: int, labels: list[str], flat: str, sides: dict) -> dict:
    """Their Eq. 5 terms as {label: (c0, s_lo, s_hi)} in coefficient units."""
    import cholis_penalties as cp
    tabs = cp.load_tables()
    lo, hi = float(EDGES_GEV[k]), float(EDGES_GEV[k + 1])
    out = {}
    m = cp.to_bin(tabs["isotropic"], lo, hi)
    if m is not None and "iso_modelA" in labels:
        Iref = sides["iso_modelA"]["bins"][k]["ref_photon_flux_per_unit"]
        out["iso_modelA"] = tuple(v / Iref for v in m)
    m = cp.to_bin(tabs["bubbles"], lo, hi)
    if m is not None and flat in labels:
        Iref = sides[flat]["bins"][k]["ref_photon_flux_per_unit"]
        out[flat] = tuple(v / Iref for v in m)
    # 5 Nov 2026 sensitivity check (not their method as published: the width is not given). With CHZ2D_LOOPI_SIGMA set,
    # each Loop I shell gets a Gaussian penalty on its coefficient centred on 1 (= their Eqs. 1-2 spectrum, which the
    # templates carry at coefficient 1) with that fractional width. Unset: no Loop I penalty (the default, as before).
    sig = os.environ.get("CHZ2D_LOOPI_SIGMA")
    if sig:
        for n in ("loopI_dim", "loopI_bright"):
            if n in labels:
                out[n] = (1.0, float(sig), float(sig))
    return out


def run_fits(P: dict, models=None, bins=None, fg: str = FG_2D) -> dict:
    from astropy.io import fits
    import cholis_stagec as cs
    MODELS = models_for(fg)  # noqa: N806 (shadows the 2D table for this foreground)
    models = models or list(MODELS)
    bins = list(range(NBIN)) if bins is None else bins
    grid = Grid(P["ccube"])
    bad = grid.check()
    if bad:
        raise SystemExit("ccube does not match their setup: " + "; ".join(bad))
    counts = np.asarray(fits.getdata(P["ccube"]), float)
    keep = fits.getdata(P["mask"]).astype(bool)
    roi = grid.roi_c()
    subs = {}
    for key in filter(None, os.environ.get("CHZ2D_PUBMAPS", "").split(",")):
        subs.update(PUBMAP_SUBS[key.strip()])
    if subs and not os.environ.get("CHZ2D_TAG"):
        raise SystemExit("CHZ2D_PUBMAPS set without CHZ2D_TAG: refusing to overwrite the as-published fits")
    MODELS = {m: [subs.get(t, t) for t in v] for m, v in MODELS.items()}  # noqa: N806
    flat_of = {m: subs.get(FLAT_OF[m], FLAT_OF[m]) for m in MODELS}
    names = sorted({t for m in models for t in MODELS[m]})
    cubes, sides = {}, {}
    for n in names:
        cubes[n], sides[n] = load_template(P, n)
    out = {"foreground": fg, "setup": {"selection": SELECTION, "edges_GeV": EDGES_GEV.tolist(), "binsz": BINSZ,
                     "ccube_md5": md5(P["ccube"]), "mask_md5": md5(P["mask"]),
                     "templates": {n: sides[n]["files"] for n in names}}, "models": {}}
    for m in models:
        labels = MODELS[m]
        rows, tot = [], 0.0
        for k in bins:
            s = roi & keep[k]
            d = counts[k][s]
            Pm = np.stack([cubes[n][k][s] for n in labels])
            pen = penalties(k, labels, flat_of[m], sides)
            r = cs.fit_bin(d, Pm, labels, pen)
            r["k"] = k
            r["n_pix"] = int(s.sum())
            r["n_counts"] = float(d.sum())
            r["penalties"] = {kk: list(v) for kk, v in pen.items()}
            # Table IX convention: coefficient x template ROI c mean E^2 dN/dE per unit
            r["e2f_roi_c_1e-8"] = {n: (r["theta"][j] * sides[n]["bins"][k]["roi_c_e2f_per_unit"] / 1e-8,
                                       r["err"][j] * sides[n]["bins"][k]["roi_c_e2f_per_unit"] / 1e-8)
                                   for j, n in enumerate(labels) if "roi_c_e2f_per_unit" in sides[n]["bins"][k]}
            rows.append(r)
            tot += r["m2lnL"]
            print(f"{m} k{k:02d} -2lnL {r['m2lnL']:.2f} ok {r['success']}  "
                  + " ".join(f"{n}={t:.3g}" for n, t in zip(labels, r["theta"])))
        out["models"][m] = {"labels": labels, "bins": rows, "m2lnL_total": tot,
                            "all_converged": all(r["success"] for r in rows)}
    tag = os.environ.get("CHZ2D_TAG", "")
    if subs:
        out["label_substitutions"] = subs
    if os.environ.get("CHZ2D_LOOPI_SIGMA"):
        out["loopI_penalty_sigma"] = float(os.environ["CHZ2D_LOOPI_SIGMA"])
        if not tag:
            raise SystemExit("CHZ2D_LOOPI_SIGMA set without CHZ2D_TAG: refusing to overwrite the as-published fits")
    write_json(P["results"] / f"chz2d_fits_{fg}{'_' + tag if tag else ''}.json", out)
    return out


# ----------------------------------------------------------------------------- validation

def validate(fits_res: dict) -> dict:
    """Against their published numbers. Criteria as fixed in the scope note (28 Oct addition)."""
    M = fits_res["models"]
    res = {"likelihood": {}, "table_ix": {}, "criteria": "the scope note, Stage C2D (28 Oct 2026)"}
    for key, p in PUBLISHED.items():
        if p["a"] not in M or p["b"] not in M:
            continue
        ours = M[p["a"]]["m2lnL_total"] - M[p["b"]]["m2lnL_total"]
        theirs = p["value"]
        ok = (np.sign(ours) == np.sign(theirs)) and abs(ours) >= 0.5 * abs(theirs)
        res["likelihood"][key] = {"ours": ours, "theirs": theirs, "ratio": ours / theirs, "pass": bool(ok),
                                  "source": p["source"], "converged": M[p["a"]]["all_converged"] and M[p["b"]]["all_converged"]}
    if "m8_E_final" in M:
        mf = M["m8_E_final"]
        sb = fits_res.get("label_substitutions", {})
        comp = {c: sb.get(l, l) for c, l in {"flat": "chz_flat_E", "inner": "chz_inner_pub", "cocoons": "chz_cocoons_pub"}.items()}
        rows, n_ok, n = [], 0, 0
        for r in mf["bins"]:
            k = r["k"]
            for c, lab in comp.items():
                v, e1 = r["e2f_roi_c_1e-8"][lab]
                tv, tup, tdn = TABLE_IX[c][k]
                side = tup if v > tv else tdn
                comb = float(np.hypot(side, 2.0 * e1))
                ok = abs(v - tv) <= comb
                n += 1
                n_ok += int(ok)
                rows.append({"k": k, "component": c, "ours": v, "ours_2sig": 2 * e1, "theirs": tv,
                             "their_2sig_side": side, "combined": comb, "pass": bool(ok)})
        res["table_ix"] = {"rows": rows, "n_pass": n_ok, "n": n, "pass": n_ok == n}
    res["pass_all"] = all(v["pass"] for v in res["likelihood"].values()) and res.get("table_ix", {}).get("pass", False)
    return res


# ----------------------------------------------------------------------------- geometry scan (re-derivation)

class FastRenderer:
    """The template pipeline of build_template at lower resolution, for geometry scans: spatial map
    evaluated at nside_eval = 2 nside and averaged down to nside (anti-aliased edges), exposure planes
    and the CAR sampling weights precomputed once and shared by every geometry, PSF per bin weighted by
    the template's own sub-bin counts, smoothing on the sphere. Only DIFFERENCES between geometries are
    interpreted (scope Sec. 6 rule); the production templates at the chosen geometry come from
    build_template."""

    def __init__(self, P: dict, nside: int = 512, n_sub_pix: int = 2, log=print):
        import healpy as hp
        self.P, self.nside, self.log = P, nside, log
        self.grid = Grid(P["ccube"])
        self.npix = hp.nside2npix(nside)
        l, b = hp_lonlat(nside)
        ex = Exposure(P["expcube"])
        ex.set_points(l, b)
        sub = sub_edges_gev()
        self.sub = sub
        self.expo = np.empty((NBIN, N_SUB_E, self.npix), np.float32)
        for k in range(NBIN):
            for si in range(N_SUB_E):
                self.expo[k, si] = ex.at_energy(np.sqrt(sub[k, si] * sub[k, si + 1]))
        del ex, l, b
        self.psf = PSF(P["psf"])
        self.om_hp = hp.nside2pixarea(nside)
        self.om_car = self.grid.omega().astype(np.float32)
        off = (np.arange(n_sub_pix) + 0.5) / n_sub_pix - 0.5
        self.wts = []
        for dy in off:
            for dx in off:
                gl, gb = self.grid.lonlat(dx, dy)
                self.wts.append(hp.get_interp_weights(nside, np.radians(90.0 - gb.ravel()), np.radians(gl.ravel() % 360.0)))
        self.l2, self.b2 = hp_lonlat(2 * nside)

    def spatial(self, fn, chunk: int = 1 << 22) -> np.ndarray:
        import healpy as hp
        m = np.empty(len(self.l2))
        for i in range(0, len(m), chunk):
            m[i:i + chunk] = fn(self.l2[i:i + chunk], self.b2[i:i + chunk])
        return hp.ud_grade(m, self.nside, order_in="RING", order_out="RING")

    def _sample(self, hmap: np.ndarray) -> np.ndarray:
        acc = np.zeros(self.grid.ny * self.grid.nx)
        for pix, w in self.wts:
            acc += (hmap[pix] * w).sum(axis=0)
        return (acc / len(self.wts)).reshape(self.grid.ny, self.grid.nx)

    def render(self, smap: np.ndarray, dnde=ref_dnde) -> np.ndarray:
        """PSF-folded counts cube (NBIN, ny, nx) for spatial map smap (nside) x spectrum dnde."""
        import healpy as hp
        out = np.zeros((NBIN, self.grid.ny, self.grid.nx), np.float32)
        for k in range(NBIN):
            dens = np.zeros(self.npix)
            wts, prof = [], np.zeros_like(self.psf.theta)
            for si in range(N_SUB_E):
                e1, e2 = self.sub[k, si], self.sub[k, si + 1]
                d = smap * bin_photon_flux(dnde, e1, e2) * self.expo[k, si]
                w = float(d.sum() * self.om_hp)
                dens += d
                wts.append(w)
                prof += w * self.psf.at_energy(np.sqrt(e1 * e2))
            if sum(wts) <= 0:
                continue
            prof /= sum(wts)
            lmax = choose_lmax(self.psf.containment(prof), self.nside)
            sm = hp.smoothing(dens, beam_window=beam_window(prof, self.psf.theta, lmax), lmax=lmax, iter=1)
            out[k] = self._sample(sm) * self.om_car
        return out


def geometry_fns(cocoons, inner, outline=None, inner_outline=None):
    import cholis_geometry as cg
    o = outline or cg.Outline()
    io = inner_outline or cg.Outline()
    return {"flat": lambda l, b: cg.outline_mask(l, b, o).astype(float),
            "cocoons": lambda l, b: cg.spheroid_pair(l, b, cocoons),
            "inner": lambda l, b: cg.spheroid_pair(l, b, inner) * cg.outline_mask(l, b, io)}


# ----------------------------------------------------------------------------- the geometry scan (Stage G rule)
#
# The scan follows the rule now in force for Stage G (the scope note, "Stage G rule change" and "Stage G coarse results
# and refinement", 28 Oct 2026, and the 29 Oct per-outline decision), ported here around callbacks so that it is tested
# without data. The rule helpers are cholis_stagec's own (PARAMS, grid, G_LIMITS, _next_edge_value, _is_at_limit, OUTLINES),
# imported, not copied. The loops below mirror cholis_stagec.stage_g and refine_g, which are tied to Stage G's own data and
# so cannot be called from here.

def _stagec():
    import cholis_stagec as cs
    return cs


def _is_old_rule_file(st: dict) -> bool:
    """A finished file written by the 27 Oct scan (fixed grids, two passes): it has no `rule` key."""
    return bool(st.get("finished")) and "rule" not in st


def coarse_scan(st: dict, geom: dict, ctx, save, log, *, passes: int, max_passes: int, extend_edges: bool) -> dict:
    """cholis_stagec.stage_g's coordinate-wise scan. Each parameter in turn on its 7-point grid (their value +-50%, angles
    +-30 deg; cocoon.ratio also at 1), set to the best grid point, the others held. extend_edges (28 Oct rule): where the best
    point sits on a grid edge the grid is extended past it in the same step until the best value is interior or a limit
    (G_LIMITS) is reached, the limit itself joining the grid once when a full step would cross it. Passes continue until
    one moves no parameter by more than one step (at least `passes`, at most max_passes). extend_edges False is the 27 Oct
    rule: fixed grids, `passes` passes. ctx supplies evaluate(geom, comp, field, value) -> (-2lnL, converged) and
    recommit(geom). Returns the final geometry; state, history and position are kept in st and saved after every parameter."""
    import numpy as _np
    from dataclasses import replace as _replace
    cs = _stagec()
    names = list(cs.PARAMS)
    st.setdefault("grids", {})
    max_passes = max_passes if extend_edges else passes
    p0, i0 = st["position"]
    ps = p0
    while ps < max_passes:
        for i in range(i0 if ps == p0 else 0, len(names)):
            name = names[i]
            comp, field, value, kind = cs.PARAMS[name]
            g0 = list(cs.grid(value, kind))
            step = g0[1] - g0[0]
            g = sorted(set(round(x, 9) for x in g0 + st["grids"].get(name, [])))
            extra = [1.0] if name == "cocoon.ratio" else []
            now = getattr(geom[comp], field)
            prof = []

            def evaluate(v):
                f, ok = ctx.evaluate(geom, comp, field, float(v))
                prof.append({"value": float(v), "m2lnL": f, "converged": ok})
                log(f"scan pass {ps + 1} {name} = {v:.4g}: -2lnL {f:.2f}{'' if ok else ' (not converged)'}")

            for v in [x for x in extra if x not in g] + g:
                evaluate(v)
            lo, hi = cs.G_LIMITS[field]
            while extend_edges:
                on = sorted((x for x in prof if any(_np.isclose(x["value"], gv) for gv in g)), key=lambda x: x["value"])
                j = int(_np.argmin([x["m2lnL"] for x in on]))
                nv = cs._next_edge_value(g, j, len(on), step, lo, hi)
                if nv is None:
                    break
                g = sorted(g + [nv])
                st["grids"][name] = sorted(set(st["grids"].get(name, []) + [nv]))
                log(f"scan pass {ps + 1} {name}: best on the grid edge, extending to {nv:.4g}")
                if not any(_np.isclose(x["value"], nv) for x in prof):
                    evaluate(nv)
            on = sorted((x for x in prof if any(_np.isclose(x["value"], gv) for gv in g)), key=lambda x: x["value"])
            j = int(_np.argmin([x["m2lnL"] for x in on]))
            best = on[j]["value"]
            cur_idx = int(_np.argmin(_np.abs(_np.array([x["value"] for x in on]) - now)))
            edge = j in (0, len(on) - 1)
            at_limit = edge and extend_edges and cs._is_at_limit(best, lo, hi)
            st["history"].append({"pass": ps + 1, "param": name, "from": float(now), "to": float(best),
                                  "steps_moved": abs(j - cur_idx), "at_edge": edge and not at_limit, "at_limit": at_limit,
                                  "grid": [x["value"] for x in on], "profile": prof})
            geom[comp] = _replace(geom[comp], **{field: float(best)})
            ctx.recommit(geom)
            st["geometry"] = {"cocoons": cg_asdict(geom["cocoons"]), "inner": cg_asdict(geom["inner"])}
            st["position"] = [ps, i + 1] if i + 1 < len(names) else [ps + 1, 0]
            save()
        this = [h for h in st["history"] if h["pass"] == ps + 1]
        ps += 1
        if extend_edges and ps >= 2 and all(h["steps_moved"] <= 1 for h in this):
            break
    return geom


def refine_scan(st: dict, geom: dict, ctx, save, log, *, scale: float, max_passes: int) -> dict:
    """cholis_stagec.refine_g's loop: every parameter rescanned on a 7-point grid centred on its current value with step =
    coarse step x scale (1/3), extended at edges by the limit rule, passes until one moves no parameter by more than one fine
    step (at least two), at most max_passes. State under st["refine"]."""
    import numpy as _np
    from dataclasses import replace as _replace
    cs = _stagec()
    rf = st["refine"]
    names = list(cs.PARAMS)
    p0, i0 = rf["position"]
    ps = p0
    while ps < max_passes:
        for i in range(i0 if ps == p0 else 0, len(names)):
            name = names[i]
            comp, field, value, kind = cs.PARAMS[name]
            coarse = cs.grid(value, kind)
            step = round(float(coarse[1] - coarse[0]) * scale, 9)
            now = float(getattr(geom[comp], field))
            lo, hi = cs.G_LIMITS[field]
            g = [round(now + k * step, 9) for k in range(-3, 4)]
            g = [v for v in g if (lo is None or v >= lo - 1e-9) and (hi is None or v <= hi + 1e-9)]
            if lo is not None and g[0] - step < lo - 1e-9 and g[0] > lo + 1e-9:
                g = [round(float(lo), 9)] + g
            if hi is not None and g[-1] + step > hi + 1e-9 and g[-1] < hi - 1e-9:
                g = g + [round(float(hi), 9)]
            prof = []

            def evaluate(v):
                f, ok = ctx.evaluate(geom, comp, field, float(v))
                prof.append({"value": float(v), "m2lnL": f, "converged": ok})
                log(f"refine pass {ps + 1} {name} = {v:.4g}: -2lnL {f:.2f}{'' if ok else ' (not converged)'}")

            for v in g:
                evaluate(v)
            while True:
                on = sorted(prof, key=lambda x: x["value"])
                g = [x["value"] for x in on]
                j = int(_np.argmin([x["m2lnL"] for x in on]))
                nv = cs._next_edge_value(g, j, len(on), step, lo, hi)
                if nv is None:
                    break
                log(f"refine pass {ps + 1} {name}: best on the grid edge, extending to {nv:.4g}")
                evaluate(nv)
            on = sorted(prof, key=lambda x: x["value"])
            vals = _np.array([x["value"] for x in on])
            j = int(_np.argmin([x["m2lnL"] for x in on]))
            best = float(vals[j])
            moved = int(round(abs(best - now) / step))
            rf["history"].append({"pass": ps + 1, "param": name, "from": now, "to": best, "step": step, "steps_moved": moved,
                                  "at_limit": cs._is_at_limit(best, lo, hi), "grid": vals.tolist(), "profile": prof})
            geom[comp] = _replace(geom[comp], **{field: best})
            ctx.recommit(geom)
            st["geometry"] = {"cocoons": cg_asdict(geom["cocoons"]), "inner": cg_asdict(geom["inner"])}
            rf["position"] = [ps, i + 1] if i + 1 < len(names) else [ps + 1, 0]
            save()
        this = [h for h in rf["history"] if h["pass"] == ps + 1]
        ps += 1
        if ps >= 2 and all(h["steps_moved"] <= 1 for h in this):
            break
    return geom


def cg_asdict(x):
    import cholis_geometry as cg
    return cg.asdict(x)


COARSE_KEYS = ("geometry", "m2lnL_final", "delta_final_minus_published", "converged", "passes_run", "params_at_edge",
               "params_at_limit", "edges_m2lnL", "edges_delta_vs_Su2010")


def drive_scan(st: dict, out: Path, ctx_factory, log=print, *, passes: int = 2, max_passes: int = 6, extend_edges: bool = True,
               refine: bool = True, scale: float = 1.0 / 3.0, refine_max_passes: int = 4, outline: str = "E",
               resume: bool = False, published=None) -> dict:
    """The C2D geometry scan under the Stage G rule: the coarse scan (28 Oct edge extension) then, if refine, the refinement.
    ctx_factory(outline_name, geom) -> ctx with evaluate(geom, comp, field, value), recommit(geom), m2_final() and edges().
    outline != "E" runs the refinement only, from the coarse geometry already in st (the 29 Oct decision: every outline is
    refined from the same coarse geometry and compared best against best). Checkpointed after every parameter, resumable."""
    import cholis_geometry as cg
    save = lambda: write_json(out, st)       # noqa: E731
    if _is_old_rule_file(st):
        if not resume:
            log(f"{out} finished under the 27 Oct rule (use --resume to continue under the 28 Oct rule)")
            return st
        st["finished"] = False
        st["resumed_from"] = {k: st.pop(k) for k in COARSE_KEYS[1:] + ("converged",) if k in st}
        st["position"] = [max([h["pass"] for h in st["history"]] or [0]), 0]
    refine_done = bool(st.get("refine", {}).get("finished"))
    if st.get("finished") and (not refine or refine_done) and not resume:
        log(f"{out} finished already")
        return st
    geom = {"cocoons": cg.Spheroids(**st["geometry"]["cocoons"]), "inner": cg.Spheroids(**st["geometry"]["inner"])}
    st["rule"] = ("28 Oct 2026: edge extension, passes until no parameter moves > 1 step (min %d, max %d), then refinement at "
                  "the coarse step x %.4g (max %d passes)" % (passes, max_passes, scale, refine_max_passes)) if extend_edges else \
        "27 Oct 2026: fixed grids, %d passes" % passes
    st["max_passes"] = max_passes if extend_edges else passes
    st["outline"] = outline
    if not st.get("coarse_done") and outline == "E":
        ctx = ctx_factory("E", geom)
        if "m2lnL_published" not in st and published is not None:
            st["m2lnL_published"], st["published_converged"] = published()
            save()
            log(f"scan: published geometry -2lnL {st['m2lnL_published']:.2f}")
        geom = coarse_scan(st, geom, ctx, save, log, passes=passes, max_passes=max_passes, extend_edges=extend_edges)
        last_pass = max(h["pass"] for h in st["history"])
        last = [h for h in st["history"] if h["pass"] == last_pass]
        st["passes_run"] = last_pass
        st["converged"] = bool(last) and all(h["steps_moved"] <= 1 for h in last)
        st["params_at_edge"] = [h["param"] for h in last if h.get("at_edge")]
        st["params_at_limit"] = [h["param"] for h in last if h.get("at_limit")]
        st["m2lnL_final"], st["final_converged"] = ctx.m2_final()
        if "m2lnL_published" in st:
            st["delta_final_minus_published"] = st["m2lnL_final"] - st["m2lnL_published"]
        edges = ctx.edges()
        st["edges_m2lnL"] = edges
        st["edges_delta_vs_Su2010"] = {k: v - edges["Su2010"] for k, v in edges.items()}
        st["coarse_done"] = True
        st["finished"] = not refine
        save()
        log(f"scan done (coarse): {st['passes_run']} passes, converged {st['converged']}, at edge {st['params_at_edge']}, "
            f"at limit {st['params_at_limit']}")
    if refine and not refine_done:
        rf = st.get("refine")
        if rf is None:
            st["coarse"] = {k: st[k] for k in COARSE_KEYS if k in st}
            st["refine"] = rf = {"rule": f"28 Oct 2026 (evening): fine grids (coarse step x {scale:.4g}) centred on the coarse result, "
                                         f"limit rule, passes until no move > 1 fine step (max {refine_max_passes})",
                                 "scale": scale, "max_passes": refine_max_passes, "history": [], "position": [0, 0], "finished": False}
        st["finished"] = False
        geom = {"cocoons": cg.Spheroids(**st["geometry"]["cocoons"]), "inner": cg.Spheroids(**st["geometry"]["inner"])}
        ctx = ctx_factory(outline, geom)
        geom = refine_scan(st, geom, ctx, save, log, scale=scale, max_passes=refine_max_passes)
        last_pass = max(h["pass"] for h in rf["history"])
        last = [h for h in rf["history"] if h["pass"] == last_pass]
        rf["passes_run"] = last_pass
        rf["converged"] = all(h["steps_moved"] <= 1 for h in last)
        rf["params_at_limit"] = [h["param"] for h in last if h["at_limit"]]
        st["m2lnL_final"], st["final_converged"] = ctx.m2_final()
        if "m2lnL_published" in st:
            st["delta_final_minus_published"] = st["m2lnL_final"] - st["m2lnL_published"]
        cm2 = st["coarse"].get("m2lnL_final")
        rf["delta_refined_minus_coarse"] = (st["m2lnL_final"] - cm2) if cm2 is not None and cm2 == cm2 else None
        edges = ctx.edges()
        st["edges_m2lnL"] = edges
        st["edges_delta_vs_Su2010"] = {k: v - edges["Su2010"] for k, v in edges.items()}
        rf["finished"] = True
        st["finished"] = True
        save()
        log(f"scan done (refined, outline {outline}): {rf['passes_run']} passes, converged {rf['converged']}, "
            f"at limit {rf['params_at_limit']}, -2lnL refined - coarse {rf['delta_refined_minus_coarse']}")
    return st


def outline_start_state(main_st: dict, main_name: str, outline: str) -> dict:
    """State file of a per-outline refinement (29 Oct decision): started from the SAME coarse geometry as E, so every outline is
    refined from the same start and the outlines are compared best against best (each file's m2lnL_final)."""
    g0 = (main_st.get("coarse") or main_st)["geometry"]
    st0 = {k: main_st[k] for k in ("foreground", "setup", "nside", "bins", "m2lnL_published", "published_converged") if k in main_st}
    st0.update({"geometry": g0, "history": main_st.get("history", []), "grids": main_st.get("grids", {}), "coarse_done": True,
                "finished": True, "rule": main_st.get("rule", ""), "outline": outline,
                "started_from": f"{main_name} coarse geometry (E-optimised coarse scan)", "m2lnL_final": float("nan"),
                "position": [0, 0]})
    return st0


def scan_geometry(P: dict, fg: str = FG_2D, nside: int = 512, passes: int = 2, log=print, *, max_passes: int = 6,
                  extend_edges: bool = True, refine: bool = True, outline: str = "E", resume: bool = False) -> dict:
    """Re-derive their Cocoon and Inner Bubble geometry in THEIR setup (0.1 deg, CLEAN FRONT, 16 bins, their mask and
    penalties) on foreground fg, with the Stage G rule now in force (see drive_scan): coarse scan with edge extension, at
    least `passes` and at most `max_passes` passes, then the refinement at the coarse step / 3 (coarse result kept under
    "coarse"). Their final model (Flat + Inner + Cocoons, no HLE), all 16 bins summed. The edges family (E, Su et al.
    2010, our hand outline) is evaluated at the final geometry. outline E|Su2010|hand: the Flat outline used during the
    refinement and the one the Inner Bubbles are clipped to; Su2010 and hand write chz2d_scan_<fg>_<outline>.json,
    started from the SAME coarse geometry as E (29 Oct decision, compared best against best). extend_edges False is the
    27 Oct rule (fixed grids, `passes` passes). Checkpointed after every parameter (results/chz2d_scan_<fg>.json)."""
    from dataclasses import replace
    from astropy.io import fits
    import cholis_geometry as cg
    cs = _stagec()
    main_out = P["results"] / f"chz2d_scan_{fg}.json"
    if outline != "E":
        out = main_out.with_name(main_out.stem + f"_{outline}.json")
        if not out.exists():
            ms = json.loads(main_out.read_text()) if main_out.exists() else None
            if ms is None or not ms.get("coarse_done"):
                raise SystemExit(f"{main_out}: the coarse scan has not finished (run `scan` with --outline E first)")
            write_json(out, outline_start_state(ms, main_out.name, outline))
    else:
        out = main_out
    st = json.loads(out.read_text()) if out.exists() else None
    if st and not resume and (_is_old_rule_file(st) or (st.get("finished") and (not refine or st.get("refine", {}).get("finished")))):
        log(f"{out} finished already" + (" under the 27 Oct rule (use --resume to continue under the 28 Oct rule)" if _is_old_rule_file(st) else ""))
        return st
    R = FastRenderer(P, nside=nside, log=log)
    counts = np.asarray(fits.getdata(P["ccube"]), float)
    keep = fits.getdata(P["mask"]).astype(bool)
    roi = R.grid.roi_c()
    sel = [roi & keep[k] for k in range(NBIN)]
    data = [counts[k][sel[k]] for k in range(NBIN)]
    base = base_for(fg)
    sides, bcube = {}, {}
    for n in base:
        c, sides[n] = load_template(P, n)
        bcube[n] = [c[k][sel[k]] for k in range(NBIN)]
    flat_ref = [bin_photon_flux(ref_dnde, EDGES_GEV[k], EDGES_GEV[k + 1]) for k in range(NBIN)]
    sides["scan_flat"] = {"bins": [{"ref_photon_flux_per_unit": f} for f in flat_ref]}

    def sel_cube(cube):
        return [cube[k][sel[k]] for k in range(NBIN)]

    def m2(cubes: dict) -> tuple[float, bool]:
        labels = base + ["scan_flat", "scan_inner", "scan_cocoons"]
        tot, ok = 0.0, True
        for k in range(NBIN):
            Pm = np.stack([bcube[n][k] for n in base] + [cubes[c][k] for c in ("flat", "inner", "cocoons")])
            r = cs.fit_bin(data[k], Pm, labels, penalties(k, labels, "scan_flat", sides))
            tot += r["m2lnL"]
            ok &= r["success"]
        return tot, ok

    class Ctx:
        def __init__(self, oname, geom):
            self.O = cs.OUTLINES[oname]()
            self.recommit(geom)

        def comp(self, name, g):
            fns = geometry_fns(g["cocoons"], g["inner"], outline=self.O, inner_outline=self.O)
            return sel_cube(R.render(R.spatial(fns[name])))

        def recommit(self, geom):
            self.cur = {c: self.comp(c, geom) for c in ("flat", "cocoons", "inner")}
            self.geom = dict(geom)

        def evaluate(self, geom, cname, field, v):
            gg = dict(geom)
            gg[cname] = replace(geom[cname], **{field: float(v)})
            cubes = dict(self.cur)
            cubes[cname] = self.comp(cname, gg)
            return m2(cubes)

        def m2_final(self):
            return m2(self.cur)

        def edges(self):
            res = {}
            for oname, ofn in cs.OUTLINES.items():
                fns = geometry_fns(self.geom["cocoons"], self.geom["inner"], outline=ofn())
                cubes = dict(self.cur)
                cubes["flat"] = sel_cube(R.render(R.spatial(fns["flat"])))
                res[oname], _ = m2(cubes)
            return res

    if st is None:
        st = {"foreground": fg, "setup": "their setup: 0.1 deg, CLEAN FRONT, weeks 9-882 (minus weeks HEASARC does not have), 16 bins, their mask",
              "nside": nside, "passes": passes, "bins": "all 16",
              "geometry": {"cocoons": cg.asdict(cg.COCOONS_PUBLISHED), "inner": cg.asdict(cg.INNER_PUBLISHED)},
              "history": [], "position": [0, 0], "finished": False}

    def published():
        pub = {"cocoons": cg.COCOONS_PUBLISHED, "inner": cg.INNER_PUBLISHED}
        O = cs.OUTLINES["E"]()
        fns = geometry_fns(pub["cocoons"], pub["inner"], outline=O, inner_outline=O)
        cubes = {c: sel_cube(R.render(R.spatial(fns[c]))) for c in ("flat", "cocoons", "inner")}
        return m2(cubes)

    return drive_scan(st, out, lambda oname, geom: Ctx(oname, geom), log, passes=passes, max_passes=max_passes,
                      extend_edges=extend_edges, refine=refine, outline=outline, resume=resume, published=published)


def scan_geometry_component(fg: str, comp: str, P: dict):
    """(spatial fn, meta) for the production template of a re-derived component: chz_<comp>_scan_<fg>."""
    import cholis_geometry as cg
    st = json.loads((P["results"] / f"chz2d_scan_{fg}.json").read_text())
    if not st.get("finished"):
        raise SystemExit(f"scan for {fg} not finished")
    coc, inn = cg.Spheroids(**st["geometry"]["cocoons"]), cg.Spheroids(**st["geometry"]["inner"])
    return geometry_fns(coc, inn)[comp], {"rederived_in": f"their setup, foreground {fg}", "geometry": st["geometry"]}


# ----------------------------------------------------------------------------- products check

def check_products(P: dict) -> dict:
    from astropy.io import fits
    out = {"root": str(P["root"]), "problems": []}
    g = Grid(P["ccube"])
    out["problems"] += g.check()
    counts = np.asarray(fits.getdata(P["ccube"]), float)
    roi = g.roi_c()
    out["counts_roi_c"] = [float(counts[k][roi].sum()) for k in range(NBIN)]
    ex = Exposure(P["expcube"])
    sub = sub_edges_gev()
    if ex.E[0] > sub[0, 0] * (1 + 1e-6) or ex.E[-1] < sub[-1, -1] * (1 - 1e-6):
        out["problems"].append(f"exposure planes {ex.E[0]}-{ex.E[-1]} GeV do not cover {sub[0, 0]}-{sub[-1, -1]}")
    if np.any(ex.cube <= 0):
        out["problems"].append(f"exposure has {(ex.cube <= 0).sum()} non-positive pixels")
    l, b = g.lonlat()
    ex.set_points(l.ravel(), b.ravel())
    out["exposure_roi_median_cm2s"] = {f"{e:.3f}": float(np.median(ex.at_energy(e).reshape(l.shape)[roi]))
                                       for e in (0.3, 1.0, 10.0, 100.0)}
    psf = PSF(P["psf"])
    from scipy.integrate import trapezoid
    th = np.radians(psf.theta)
    norms = [float(trapezoid(2 * np.pi * psf.psf[j] * np.sin(th), th)) for j in range(len(psf.E))]
    out["psf_norm_range"] = [min(norms), max(norms)]
    if min(norms) < 0.97 or max(norms) > 1.03:
        out["problems"].append(f"PSF normalisation {min(norms):.3f}-{max(norms):.3f} (theta range too small?)")
    out["psf_r68_deg"] = {f"{e:.3f}": psf.containment(psf.at_energy(e)) for e in (0.3, 1.0, 10.0, 100.0)}
    out["md5"] = {"ccube": md5(P["ccube"]), "expcube": md5(P["expcube"]), **{Path(p).name: md5(p) for p in P["psf"]}}
    write_json(P["results"] / "chz2d_products.json", out)
    print(json.dumps(out, indent=1))
    return out


# ----------------------------------------------------------------------------- CLI

def write_ebins(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    e = EDGES_GEV * 1e3
    (out_dir / "ebins_chz2d.txt").write_text("".join(f"{e[i]:.6f} {e[i + 1]:.6f}\n" for i in range(NBIN)))
    s = sub_edges_gev().ravel() * 1e3
    s = np.unique(np.round(s, 6))
    (out_dir / "ebins_chz2d_sub.txt").write_text("".join(f"{s[i]:.6f} {s[i + 1]:.6f}\n" for i in range(len(s) - 1)))
    print(f"wrote {out_dir}/ebins_chz2d.txt ({NBIN} bins) and ebins_chz2d_sub.txt ({len(s) - 1} sub-bins)")


def valid_template(name: str) -> bool:
    if name in PUBMAP:
        return True
    if name in templates_for(FG_2D) or GalpropComponent.is_galprop(name):
        return True
    for c in ("cocoons", "inner"):
        if name.startswith(f"chz_{c}_scan_") and name.split("_scan_")[1] in FOREGROUNDS:
            return True
    return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ebins")
    sub.add_parser("check-products")
    t = sub.add_parser("templates")
    t.add_argument("--name", required=True, help="a template name, or 'list' (with --foreground)")
    t.add_argument("--foreground", default=FG_2D, choices=FOREGROUNDS)
    t.add_argument("--nside", type=int, default=None)
    t.add_argument("--n-sub-pix", type=int, default=3)
    sub.add_parser("mask")
    f = sub.add_parser("fit")
    f.add_argument("--foreground", default=FG_2D, choices=FOREGROUNDS)
    f.add_argument("--models", nargs="*", default=None, choices=list(MODEL_EXTRA))
    f.add_argument("--bins", nargs="*", type=int, default=None)
    r = sub.add_parser("report")
    r.add_argument("--foreground", default=FG_2D, choices=FOREGROUNDS)
    sc = sub.add_parser("scan")
    sc.add_argument("--foreground", default=FG_2D, choices=FOREGROUNDS)
    sc.add_argument("--nside", type=int, default=512)
    sc.add_argument("--passes", type=int, default=2, help="minimum passes (the 27 Oct rule: exactly this many)")
    sc.add_argument("--max-passes", type=int, default=6, help="coarse scan: most passes under the 28 Oct rule")
    sc.add_argument("--rule", choices=["28oct", "27oct"], default="28oct",
                    help="28oct (default, the Stage G rule in force): edge extension and refinement. 27oct: fixed grids, --passes passes")
    sc.add_argument("--no-refine", action="store_true", help="stop after the coarse scan")
    sc.add_argument("--outline", choices=["E", "Su2010", "hand"], default="E",
                    help="Flat outline used in the refinement, Inner clipped to it. Su2010 and hand start from the E coarse geometry")
    sc.add_argument("--resume", action="store_true", help="continue a finished 27 Oct file under the 28 Oct rule")
    a = ap.parse_args(argv)
    P = paths()
    if a.cmd == "ebins":
        write_ebins(P["products"])
    elif a.cmd == "check-products":
        r = check_products(P)
        return 1 if r["problems"] else 0
    elif a.cmd == "templates":
        if a.name == "list":
            print("\n".join(templates_for(a.foreground)))
            return 0
        if not valid_template(a.name):
            raise SystemExit(f"unknown template {a.name}")
        build_template(a.name, P, a.nside, a.n_sub_pix)
    elif a.cmd == "mask":
        build_mask(P)
    elif a.cmd == "fit":
        run_fits(P, a.models, a.bins, a.foreground)
    elif a.cmd == "scan":
        scan_geometry(P, a.foreground, a.nside, a.passes, max_passes=a.max_passes, extend_edges=a.rule == "28oct",
                      refine=(not a.no_refine) and a.rule == "28oct", outline=a.outline, resume=a.resume)
    elif a.cmd == "report":
        tag = os.environ.get("CHZ2D_TAG", "")
        sfx = "_" + tag if tag else ""
        fr = json.loads((P["results"] / f"chz2d_fits_{a.foreground}{sfx}.json").read_text())
        if a.foreground != FG_2D:
            # their published numbers are 2D; on 3D the same differences are the 2D -> 3D effect in their setup
            M = fr["models"]
            res = {"foreground": a.foreground, "differences": {
                k: {"m2lnL_a_minus_b": M[p["a"]]["m2lnL_total"] - M[p["b"]]["m2lnL_total"], "published_2D": p["value"],
                    "source": p["source"]} for k, p in PUBLISHED.items() if p["a"] in M and p["b"] in M}}
            write_json(P["results"] / f"chz2d_differences_{a.foreground}.json", res)
            for k, v in res["differences"].items():
                print(f"{k:20s} {a.foreground}: {v['m2lnL_a_minus_b']:9.1f}   (published 2D {v['published_2D']:.0f})")
            return 0
        res = validate(fr)
        if "loopI_penalty_sigma" in fr:
            res["loopI_penalty_sigma"] = fr["loopI_penalty_sigma"]
        write_json(P["results"] / f"chz2d_validation{sfx}.json", res)
        for kk, v in res["likelihood"].items():
            print(f"{kk:20s} ours {v['ours']:9.1f}  theirs {v['theirs']:8.1f}  ratio {v['ratio']:.2f}  "
                  f"{'PASS' if v['pass'] else 'FAIL'}{'' if v['converged'] else ' (not all bins converged)'}")
        if res.get("table_ix"):
            ti = res["table_ix"]
            print(f"Table IX: {ti['n_pass']}/{ti['n']} within 2 sigma combined  {'PASS' if ti['pass'] else 'FAIL'}")
        print("ALL PASS" if res["pass_all"] else "NOT ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
