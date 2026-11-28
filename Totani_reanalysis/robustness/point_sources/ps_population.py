#!/usr/bin/env python3
r"""
Synthetic point-source populations for test B (faint-source injection),
robustness/point_sources/the scope note. Parameters are read from data/dnds_params.yaml, where
every number carries its table or section reference.

Populations
-----------
- ``zechlin``  : Zechlin et al. 2016b (arXiv:1605.04256) Table 2 dN/dS in the 10.4-50 GeV band
                 (the band that contains the 20.8 GeV signal bin), drawn in that band. The
                 normalisation is not printed in the paper and is derived from the printed Fps
                 (see dnds_params.yaml). Isotropic.
- ``manconi``  : Manconi et al. 2020 (arXiv:1912.01622) Sec. IV A MBPL in 1-10 GeV, drawn in that
                 band. S0 is not printed, the inferred value of dnds_params.yaml is used. Isotropic.
- ``msp``      : Calore, Di Mauro & Donato 2014 (arXiv:1406.2706) disc MSP population (Eq. 17
                 positions, Eqs. 1, 2, 18, 19 luminosities, Eq. 14 spectra), normalised so that the
                 mean unresolved 0.1-100 GeV intensity at |b| >= 10 equals their upper edge
                 1.32e-8 ph cm^-2 s^-1 sr^-1 (Sec. 5.1).

Extragalactic spectra are power laws with Gamma ~ N(mean, sigma) (yaml ``spectra``), truncated
to ``Gamma_clip`` by redrawing. A source is "resolved" and dropped when its 1-10 GeV photon flux
is >= S_det (yaml ``detection_threshold``, Eckner et al. 2025).

Units: S [cm^-2 s^-1] in a stated band, dN/dS [sr^-1 (cm^-2 s^-1)^-1], E in GeV.

CLI (from Totani_reanalysis/):
    python3 robustness/point_sources/ps_population.py summary            # derived normalisations and checks
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]                       # Totani_reanalysis/
PARAMS = REPO / "data" / "dnds_params.yaml"
DEG2_PER_SR = (180.0 / np.pi) ** 2
KPC_CM = 3.0856775814913673e21
GEV_ERG = 1.602176634e-3

# Seed convention (recorded in NOTES sec. 18): realisation r of model m uses
# np.random.default_rng(np.random.SeedSequence([BASE_SEED, MODEL_ID[m], r])).
BASE_SEED = 20261021
MODEL_ID = {"none": 0, "zechlin": 1, "manconi": 2, "msp": 3, "zechlin_x10": 4, "manconi_x10": 5}


def load_params(path: Path = PARAMS) -> dict:
    """The yaml, or its JSON mirror (same stem) where PyYAML is missing (the cluster venv). The mirror
    is written by ``ps_population.py mirror`` and tests/test_ps_population.py checks it is equal."""
    try:
        import yaml
    except ImportError:
        return json.loads(Path(path).with_suffix(".json").read_text())
    with open(path) as fh:
        return yaml.safe_load(fh)


def write_mirror(path: Path = PARAMS) -> Path:
    out = Path(path).with_suffix(".json")
    out.write_text(json.dumps(load_params(path), indent=1) + "\n")
    return out


def central(v):
    """Central value of a [central, +err, -err] entry (or a bare number)."""
    if v is None:
        return None
    return float(v[0]) if isinstance(v, (list, tuple)) else float(v)


def rng_for(model: str, realisation: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([BASE_SEED, MODEL_ID[model], int(realisation)]))


# ---------------------------------------------------------------------------
# Broken power law with analytic integrals and exact inverse-CDF sampling
# ---------------------------------------------------------------------------

def _int_pow(p: float, a: float, b: float) -> float:
    """Integral of S^p from a to b (a may be 0 when p > -1)."""
    if abs(p + 1.0) < 1e-12:
        return float(np.log(b / a))
    if a == 0.0:
        if p <= -1.0:
            return np.inf
        return b ** (p + 1.0) / (p + 1.0)
    return (b ** (p + 1.0) - a ** (p + 1.0)) / (p + 1.0)


@dataclass
class BrokenPowerLaw:
    """dN/dS = A (S/S0)^-n1 above the first break, continuous across the breaks.

    breaks  : descending break fluxes [Sb1, Sb2, ...]
    indices : [n1, n2, ...], one more than the breaks
    Smin, Smax : support of the distribution (Smin may be 0 if the last index < 1)
    """
    A: float
    S0: float
    breaks: Sequence[float]
    indices: Sequence[float]
    Smin: float = 0.0
    Smax: float = 1e-6
    band: Tuple[float, float] = (1.0, 10.0)
    label: str = ""
    _seg: List[Tuple[float, float, float, float]] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self):
        br = [float(x) for x in self.breaks]
        idx = [float(x) for x in self.indices]
        if len(idx) != len(br) + 1:
            raise ValueError("need len(indices) == len(breaks) + 1")
        if any(b2 >= b1 for b1, b2 in zip(br[:-1], br[1:])):
            raise ValueError("breaks must be strictly descending")
        edges = [self.Smax] + br + [self.Smin]
        # segment i: (lo, hi, n, c) with dN/dS = c * S^-n on (lo, hi]
        c = self.A * self.S0 ** idx[0]
        seg = []
        for i, n in enumerate(idx):
            hi, lo = edges[i], edges[i + 1]
            if i > 0:
                Sb = edges[i]
                c = c * Sb ** (-idx[i - 1]) / Sb ** (-n)
            if hi > lo:
                seg.append((lo, hi, n, c))
        self._seg = seg

    def dnds(self, S):
        S = np.asarray(S, float)
        out = np.zeros_like(S)
        for lo, hi, n, c in self._seg:
            m = (S > lo) & (S <= hi)
            out[m] = c * S[m] ** (-n)
        return out

    def moment(self, k: int, S1: float = 0.0, S2: Optional[float] = None) -> float:
        """Integral of S^k dN/dS over [S1, S2] (per sr)."""
        S2 = self.Smax if S2 is None else S2
        tot = 0.0
        for lo, hi, n, c in self._seg:
            a, b = max(lo, S1), min(hi, S2)
            if b > a:
                tot += c * _int_pow(k - n, a, b)
        return tot

    def N_above(self, S: float) -> float:
        return self.moment(0, S, None)

    def intensity(self, S1: float = 0.0, S2: Optional[float] = None) -> float:
        return self.moment(1, S1, S2)

    def scaled(self, f: float) -> "BrokenPowerLaw":
        return BrokenPowerLaw(self.A * f, self.S0, self.breaks, self.indices, self.Smin, self.Smax,
                              self.band, self.label)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw n fluxes exactly from dN/dS (inverse CDF within each segment)."""
        w = np.array([c * _int_pow(-nn, lo, hi) for lo, hi, nn, c in self._seg])
        p = w / w.sum()
        iseg = rng.choice(len(self._seg), size=n, p=p)
        u = rng.random(n)
        S = np.empty(n)
        for i, (lo, hi, nn, c) in enumerate(self._seg):
            m = iseg == i
            if not np.any(m):
                continue
            q = 1.0 - nn
            if abs(q) < 1e-12:
                S[m] = lo * np.exp(u[m] * np.log(hi / lo))
            else:
                a = 0.0 if lo == 0.0 else lo ** q
                S[m] = (a + u[m] * (hi ** q - a)) ** (1.0 / q)
        return S


def zechlin_band(par: dict, name: str, Scut: float = 1e-6) -> BrokenPowerLaw:
    """Zechlin 2016b band, normalised to the printed Fps (derived, not printed)."""
    b = next(x for x in par["zechlin2016b"]["bands"] if x["name"] == name)
    if b["Sb1"] is None:
        breaks, idx = [b["Snd"]], [central(b["n1"]), -10.0]
    else:
        breaks, idx = [central(b["Sb1"]), b["Snd"]], [central(b["n1"]), central(b["n2"]), -10.0]
    unit = BrokenPowerLaw(1.0, float(b["S0"]), breaks, idx, 0.0, Scut, (b["Emin_GeV"], b["Emax_GeV"]), name)
    A = central(b["Fps"]) / unit.intensity()
    return unit.scaled(A)


def manconi_mbpl(par: dict, Scut: float = 1e-6) -> BrokenPowerLaw:
    m = par["manconi2020"]
    S0 = m["S0"]["printed"] if m["S0"]["printed"] is not None else m["S0"]["inferred"]
    return BrokenPowerLaw(central(m["A_S"]), float(S0),
                          [central(m["Sb1"]), central(m["Sb2"]), central(m["Sb3"])],
                          [central(m["n1"]), central(m["n2"]), central(m["n3"]), central(m["n4"])],
                          0.0, Scut, (1.0, 10.0), "manconi")


# ---------------------------------------------------------------------------
# Spectra
# ---------------------------------------------------------------------------

def pl_band_integral(G, E1, E2):
    """Integral of E^-G from E1 to E2 (vectorised in G), GeV."""
    G = np.asarray(G, float)
    q = 1.0 - G
    out = np.empty_like(G)
    lg = np.abs(q) < 1e-9
    out[lg] = np.log(E2 / E1)
    out[~lg] = (E2 ** q[~lg] - E1 ** q[~lg]) / q[~lg]
    return out


def pl_flux_in_band(S_ref, G, ref_band, band):
    """Photon flux in ``band`` of a power law with index G and flux S_ref in ``ref_band``."""
    return np.asarray(S_ref, float) * pl_band_integral(G, *band) / pl_band_integral(G, *ref_band)


def draw_gamma(n, rng, mean, sigma, clip):
    G = rng.normal(mean, sigma, n)
    bad = (G < clip[0]) | (G > clip[1])
    while np.any(bad):
        G[bad] = rng.normal(mean, sigma, int(bad.sum()))
        bad = (G < clip[0]) | (G > clip[1])
    return G


_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy 1.x (fermi env, the cluster) has only trapz
_CHUNK = 20000                                          # sources per PLEC integration chunk (memory)


def _plec_moment(K, G, Ecut, E1, E2, p, E0=1.0):
    """K * integral of E^p (E/E0)^-G exp(-E/Ecut) dE over [E1, E2] GeV (257-point log grid), in chunks."""
    E = np.logspace(np.log10(E1), np.log10(E2), 257)
    lnE = np.log(E)
    G, Ecut = np.atleast_1d(np.asarray(G, float)), np.atleast_1d(np.asarray(Ecut, float))
    out = np.empty(G.size)
    for i in range(0, G.size, _CHUNK):
        g, ec = G[i:i + _CHUNK, None], Ecut[i:i + _CHUNK, None]
        f = (E[None, :] / E0) ** (-g) * np.exp(-E[None, :] / ec) * E[None, :] ** (p + 1.0)
        out[i:i + _CHUNK] = _trapz(f, lnE, axis=1)
    return np.asarray(K) * out


def plec_band_flux(K, G, Ecut, E1, E2, E0=1.0):
    """Photon flux in [E1, E2] GeV of K (E/E0)^-G exp(-E/Ecut), vectorised over sources."""
    return _plec_moment(K, G, Ecut, E1, E2, 0.0, E0)


def plec_energy_flux(K, G, Ecut, E1, E2, E0=1.0):
    return _plec_moment(K, G, Ecut, E1, E2, 1.0, E0)   # GeV cm^-2 s^-1


# ---------------------------------------------------------------------------
# Populations
# ---------------------------------------------------------------------------

@dataclass
class Population:
    """One realisation. Per-source spectrum: kind 'pl' (G, S_ref in ref_band) or 'plec' (K, G, Ecut)."""
    model: str
    seed: Tuple[int, int, int]
    glon: np.ndarray
    glat: np.ndarray
    kind: str
    ref_band: Tuple[float, float]
    S_ref: np.ndarray
    G: np.ndarray
    S_1_10: np.ndarray
    K: Optional[np.ndarray] = None
    Ecut: Optional[np.ndarray] = None
    S_det: float = 1e-10
    meta: dict = field(default_factory=dict)

    @property
    def n(self):
        return int(self.glon.size)

    @property
    def unresolved(self):
        return self.S_1_10 < self.S_det

    def flux_in_band(self, E1, E2, sel=None):
        sel = np.ones(self.n, bool) if sel is None else sel
        if self.kind == "pl":
            return pl_flux_in_band(self.S_ref[sel], self.G[sel], self.ref_band, (E1, E2))
        return plec_band_flux(self.K[sel], self.G[sel], self.Ecut[sel], E1, E2)

    def subset(self, sel):
        kw = {}
        for k in ("glon", "glat", "S_ref", "G", "S_1_10", "K", "Ecut"):
            v = getattr(self, k)
            kw[k] = None if v is None else v[sel]
        return Population(self.model, self.seed, kw["glon"], kw["glat"], self.kind, self.ref_band,
                          kw["S_ref"], kw["G"], kw["S_1_10"], kw["K"], kw["Ecut"], self.S_det, dict(self.meta))

    def save(self, path: Path):
        d = {k: getattr(self, k) for k in ("glon", "glat", "S_ref", "G", "S_1_10")}
        if self.kind == "plec":
            d["K"], d["Ecut"] = self.K, self.Ecut
        np.savez_compressed(path, model=self.model, seed=np.array(self.seed), kind=self.kind,
                            ref_band=np.array(self.ref_band), S_det=self.S_det,
                            meta=json.dumps(self.meta), **d)

    @classmethod
    def load(cls, path: Path) -> "Population":
        z = np.load(path, allow_pickle=False)
        kind = str(z["kind"])
        return cls(str(z["model"]), tuple(int(x) for x in z["seed"]), z["glon"], z["glat"], kind,
                   tuple(float(x) for x in z["ref_band"]), z["S_ref"], z["G"], z["S_1_10"],
                   z["K"] if kind == "plec" else None, z["Ecut"] if kind == "plec" else None,
                   float(z["S_det"]), json.loads(str(z["meta"])))


def box_solid_angle(lon_half, lat_half):
    return 2.0 * np.deg2rad(lon_half) * 2.0 * np.sin(np.deg2rad(lat_half))


def draw_isotropic(dnds: BrokenPowerLaw, rng, *, par: dict, lon_half=60.0, lat_half=60.0,
                   scale=1.0, S_det=None, model="zechlin", realisation=0) -> Population:
    """Isotropic population in the box |l| <= lon_half, |b| <= lat_half (the counts-cube footprint)."""
    sp = par["spectra"]
    S_det = par["detection_threshold"]["S_det_baseline"] if S_det is None else S_det
    omega = box_solid_angle(lon_half, lat_half)
    n = int(rng.poisson(scale * dnds.N_above(dnds.Smin) * omega))
    glon = rng.uniform(-lon_half, lon_half, n)
    glat = np.rad2deg(np.arcsin(rng.uniform(-np.sin(np.deg2rad(lat_half)), np.sin(np.deg2rad(lat_half)), n)))
    S = dnds.sample(n, rng)
    G = draw_gamma(n, rng, sp["Gamma_mean"], sp["Gamma_sigma"], sp["Gamma_clip"])
    S110 = pl_flux_in_band(S, G, dnds.band, tuple(par["detection_threshold"]["S_det_band_GeV"]))
    return Population(model, (BASE_SEED, MODEL_ID.get(model, 0), int(realisation)), glon, glat, "pl",
                      tuple(dnds.band), S, G, S110, S_det=float(S_det),
                      meta={"dnds": dnds.label, "scale": scale, "omega_sr": omega,
                            "lon_half": lon_half, "lat_half": lat_half})


def _msp_draw_galaxy(n, rng, par):
    """Calore 2014 disc MSPs: positions, luminosities, spectra. Returns dict (all sky)."""
    m = par["msp_calore2014"]
    r = np.abs(rng.normal(0.0, m["sigma_r_kpc"], n))            # Eq. 17: exp(-r^2/2 sigma_r^2) per dr
    phi = rng.uniform(0.0, 2.0 * np.pi, n)
    z = rng.laplace(0.0, m["z0_kpc"], n)                         # exp(-|z|/z0)
    X, Y = r * np.cos(phi), r * np.sin(phi)
    dx, dy = X + m["r_sun_kpc"], Y                               # Eq. 4, Sun at (-r_sun, 0, 0)
    d = np.sqrt(dx ** 2 + dy ** 2 + z ** 2)
    glon = np.rad2deg(np.arctan2(dy, dx))
    glat = np.rad2deg(np.arcsin(z / d))
    logB = rng.normal(*m["logB_G"], n)
    logP = rng.normal(*m["logP_s"], n)
    B, P = 10.0 ** logB, 10.0 ** logP
    Pdot = float(m["Pdot_coeff_used"]) * B ** 2 / P               # Eq. 1 (coefficient: see yaml Pdot_eq1_note)
    Edot = 4.0 * np.pi ** 2 * 1e45 * Pdot / P ** 3              # Eq. 2, erg/s
    eta = 10.0 ** rng.uniform(np.log10(m["eta_range"][0]), np.log10(m["eta_range"][1]), n)
    L = eta * Edot                                               # Eq. 18, alpha = 1
    Sg = L / (4.0 * np.pi * (d * KPC_CM) ** 2) / GEV_ERG         # Eq. 19, GeV cm^-2 s^-1 in 0.1-100 GeV
    G = rng.normal(*m["Gamma"], n)
    Ecut = 10.0 ** rng.normal(*m["log10_Ecut_MeV"], n) / 1e3     # GeV
    K = Sg / plec_energy_flux(np.ones(n), G, Ecut, 0.1, 100.0)
    return dict(glon=glon, glat=glat, d=d, K=K, G=G, Ecut=Ecut)


def calore_St_erg(glat_deg):
    """Approximate 2FPC sensitivity S_t(b) [erg cm^-2 s^-1, 0.1-100 GeV energy flux] used by
    Calore et al. 2014 (Sec. 4.2). Only two points are quoted in their text (7e-12 at |b| = 5,
    3.2e-12 at |b| = 30). Linear in |b| between them, constant outside. An approximation."""
    b = np.abs(np.asarray(glat_deg, float))
    return np.interp(b, [5.0, 30.0], [7.0e-12, 3.2e-12])


def msp_normalisation(par, rng=None, n_cal=400000, S_det=None) -> dict:
    """Number of Galactic MSPs N_MSP for the Calore 2014 upper-edge population.

    Baseline ('calore'): N_MSP such that the mean unresolved 0.1-100 GeV intensity at |b| >= 10,
    with 'unresolved' defined as in Calore 2014 (energy flux below their S_t(b), approximated by
    calore_St_erg), equals their upper edge 1.32e-8 ph cm^-2 s^-1 sr^-1 (Sec. 5.1). In the
    injection a source is then dropped when its 1-10 GeV photon flux is >= S_det, as for the
    other models. The alternative 'sdet' normalises the intensity below S_det instead (more
    sources, many of which would be resolved). Calibration sample has a fixed seed."""
    rng = rng or np.random.default_rng(np.random.SeedSequence([BASE_SEED, MODEL_ID["msp"], 999999]))
    S_det = par["detection_threshold"]["S_det_baseline"] if S_det is None else S_det
    g = _msp_draw_galaxy(n_cal, rng, par)
    S110 = plec_band_flux(g["K"], g["G"], g["Ecut"], 1.0, 10.0)
    F01 = plec_band_flux(g["K"], g["G"], g["Ecut"], 0.1, 100.0)
    Eflux_erg = plec_energy_flux(g["K"], g["G"], g["Ecut"], 0.1, 100.0) * GEV_ERG
    hi = np.abs(g["glat"]) >= 10.0
    omega10 = 4.0 * np.pi * (1.0 - np.sin(np.deg2rad(10.0)))
    unres_cal = Eflux_erg < calore_St_erg(g["glat"])
    unres_det = S110 < S_det
    target = par["msp_calore2014"]["I_unres_b10_upper"]
    I_cal = float(np.sum(F01[hi & unres_cal]) / n_cal / omega10)
    I_det = float(np.sum(F01[hi & unres_det]) / n_cal / omega10)
    N = target / I_cal
    N_alt = target / I_det
    b2 = np.abs(g["glat"]) >= 2.0
    return {"N_MSP": N, "method": "calore_St", "target_I_0p1_100": target, "n_cal": n_cal,
            "S_det": S_det,
            "expected_detected_calore_St_b_ge_2": float(np.sum((~unres_cal) & b2) / n_cal * N),
            "calore_detected_b_ge_2_for_their_mean": 39,
            "expected_resolved_Sdet_b_ge_2": float(np.sum((~unres_det) & b2) / n_cal * N),
            "expected_unresolved_Sdet_b_ge_10": float(np.sum(unres_det & hi) / n_cal * N),
            "I_unres_Sdet_b_ge_10_0p1_100": float(np.sum(F01[hi & unres_det]) / n_cal / omega10 * N),
            "N_MSP_alt_sdet_normalised": N_alt}


def draw_msp(rng, *, par, N_MSP, lon_half=60.0, lat_half=60.0, S_det=None, realisation=0) -> Population:
    S_det = par["detection_threshold"]["S_det_baseline"] if S_det is None else S_det
    n = int(rng.poisson(N_MSP))
    g = _msp_draw_galaxy(n, rng, par)
    sel = (np.abs(g["glon"]) <= lon_half) & (np.abs(g["glat"]) <= lat_half)
    for k in g:
        g[k] = g[k][sel]
    S110 = plec_band_flux(g["K"], g["G"], g["Ecut"], 1.0, 10.0)
    return Population("msp", (BASE_SEED, MODEL_ID["msp"], int(realisation)), g["glon"], g["glat"], "plec",
                      (1.0, 10.0), S110, g["G"], S110, g["K"], g["Ecut"], float(S_det),
                      meta={"N_MSP_galaxy": N_MSP, "n_galaxy_drawn": n, "lon_half": lon_half, "lat_half": lat_half})


def empty_population(par: dict, S_det=None) -> Population:
    """No sources (scope_B Sec. 9 check 3)."""
    S_det = par["detection_threshold"]["S_det_baseline"] if S_det is None else S_det
    z = np.zeros(0)
    return Population("none", (BASE_SEED, MODEL_ID["none"], 0), z, z, "pl", (1.0, 10.0), z, z, z,
                      S_det=float(S_det), meta={"empty": True})


def draw_model(model: str, realisation: int, par: dict, *, S_det=None, msp_norm=None) -> Population:
    """Spatial models of the scope: (i) 'zechlin' or 'manconi' isotropic, (ii) 'msp',
    (iii) 'zechlin_x10' / 'manconi_x10'."""
    rng = rng_for(model, realisation)
    if model.startswith("zechlin"):
        dn = zechlin_band(par, "z4")
    elif model.startswith("manconi"):
        dn = manconi_mbpl(par)
    elif model == "msp":
        norm = msp_norm or msp_normalisation(par, S_det=S_det)
        return draw_msp(rng, par=par, N_MSP=norm["N_MSP"], S_det=S_det, realisation=realisation)
    else:
        raise ValueError(model)
    scale = 10.0 if model.endswith("_x10") else 1.0
    return draw_isotropic(dn, rng, par=par, scale=scale, S_det=S_det, model=model, realisation=realisation)


# ---------------------------------------------------------------------------
# Summary: derived normalisations and the C_P cross-check
# ---------------------------------------------------------------------------

def summary(par: dict) -> dict:
    out = {"zechlin_bands": {}}
    for b in par["zechlin2016b"]["bands"]:
        dn = zechlin_band(par, b["name"])
        cp = dn.moment(2, 0.0, b["S_th_fix"])
        out["zechlin_bands"][b["name"]] = {
            "band_GeV": [b["Emin_GeV"], b["Emax_GeV"]],
            "A_S_derived_at_S0": dn.A, "S0": dn.S0,
            "Fps_printed": central(b["Fps"]), "Fps_model": dn.intensity(),
            "CP_Sth_fix_printed": b["CP_Sth_fix"], "CP_Sth_fix_model": cp,
            "CP_ratio_model_over_printed": cp / central(b["CP_Sth_fix"]),
            "N_above_Sth_fix_per_deg2": dn.N_above(b["S_th_fix"]) / DEG2_PER_SR,
            "S2dNdS_at_1e-10_per_deg2": float(dn.dnds(1e-10) * 1e-20 / DEG2_PER_SR),
            "Fps_Scut_inf_over_Scut_1e-6": zechlin_band(par, b["name"], Scut=1e-2).intensity() / dn.intensity(),
        }
    mc = manconi_mbpl(par)
    out["manconi"] = {"S0_used": mc.S0, "Fps_model_1_10": mc.intensity(),
                      "S2dNdS_at_1e-9_per_deg2": float(mc.dnds(1e-9) * 1e-18 / DEG2_PER_SR),
                      "I_below_1e-10": mc.intensity(0.0, 1e-10)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["summary", "mirror"])
    ap.add_argument("--params", type=Path, default=PARAMS)
    a = ap.parse_args(argv)
    par = load_params(a.params)
    if a.cmd == "mirror":
        print(write_mirror(a.params))
    elif a.cmd == "summary":
        s = summary(par)
        s["msp_normalisation"] = msp_normalisation(par)
        print(json.dumps(s, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
