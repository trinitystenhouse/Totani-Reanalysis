#!/usr/bin/env python3
r"""
WP4: one-step cascade annihilation, chi chi -> phi phi, phi -> SM, fitted to the
published pixelwise NFW-rho^2 halo spectrum, with dSph limits for the same spectra.

Steps (each fits in one short local call, results cached in robustness/cascade_spectra/wp4_cache/):

  python robustness/cascade_spectra/wp4_cascade.py validate_fit    # prompt bb / WW scan vs the published scan
  python robustness/cascade_spectra/wp4_cascade.py validate_dsph   # SED stacking vs the McDaniel 2024 TS profiles
  python robustness/cascade_spectra/wp4_cascade.py fit             # cascade fits to the halo spectrum
  python robustness/cascade_spectra/wp4_cascade.py dsph [labels]   # stacked dSph limits for prompt and cascade spectra
  python robustness/cascade_spectra/wp4_cascade.py energy          # photon and e+- energy fractions (ICS sizing)
  python robustness/cascade_spectra/wp4_cascade.py report          # WP4_cascade.json and the figure

Physics
-------
Mediator-frame spectra (per phi decay, photon energy E0 in MeV):
  * FSR, exact tree level, for a scalar coupled to a fermion pair (Yukawa) and to a
    charged-pion pair (contact), Coogan, Morrison & Profumo 2019 (hazma, arXiv:1907.11846),
    written out below. Both reduce to the universal eikonal factor as E0 -> 0, and the
    fermion one to the Altarelli-Parisi form of Mardon et al. 2009 (arXiv:0901.2926) as
    m_f/m_phi -> 0 (tests/test_wp4_cascade.py).
  * Decay photons from hazma 2.2: mu -> e nu nu gamma, pi0 -> gamma gamma (box),
    pi+- -> mu nu (gamma) -> ..., each at E = m_phi/2.
Boost to the chi chi frame (phi energy m_chi, gamma = m_chi/m_phi, isotropic decay):
    dN/dE = 2 x (1 / (2 gamma beta)) * Int_{E/(gamma(1+beta))}^{E gamma(1+beta)} dE0/E0 dN/dE0,
equivalent to dN/dx1 = (2/beta) Int_{2x1/(1+beta)}^{2x1/(1-beta)} dx0/x0 dN/dx0 with
x1 = E/m_chi, x0 = 2E0/m_phi, which is Eq. (3) of Elor, Rodd, Slatyer & Xue 2016
(arXiv:1511.08787) at m_phi/m_chi -> 0 (checked in the tests).
  * Dark photon (kinetically mixed vector, the s-wave light-mediator case): all open channels from
    hazma 2.2 KineticMixingGeV (vector form factors, Herwig4DM), branching-ratio weighted, tabulated
    once per m_phi in wp4_cache/darkphoton_frame_*.npz.
dSph limits: the tabulated machinery (core/dsph_limits_multi.py, Hoof et al. 2020) has bb, WW and
tautau only, so every spectrum here (prompt and cascade) is folded through the McDaniel et al. 2024
bin-by-bin SED likelihoods (dSphs/, benchmark sample), J profiled with its log-normal prior, stacked
TS, 95% one-sided. The stacking is checked against the release's own bb TS profiles (validate_dsph).
Neglected: ICS and bremsstrahlung of the e+- from mu and pi+- decays (as the prompt PPPC
fits neglect the secondary emission of their e+-), phi polarisation (decay taken isotropic),
electroweak corrections in the cascade (irrelevant at sub-GeV m_phi).

Halo convention: identical to figures/plot_pppc_mass_scan._fit_pppc_reference_spectrum,
dN/dE at the bin centres, one weighted least-squares normalisation, sigma v = norm * 1e-25.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent            # robustness/cascade_spectra
TR = HERE.parents[1]                                  # Totani_reanalysis
REPO = TR.parent                                  # the repository
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(TR))

CACHE = HERE / "wp4_cache"
OUT_JSON = HERE / "WP4_cascade.json"
FIG_DIR = HERE / "figures"
HALO_DIR = REPO / "pixelwise_mcmc" / "pixelwise_mcmc_results_fig6"
PPPC_TABLE = TR / "data" / "AtProduction_gammas.dat"
PUBLISHED_SCAN = TR / "results" / "pppc_mass_scan" / "pixelwise_global_fig6"
DSPH_ROOT = REPO / "dSphs"

# ------------------------------------------------------------------ constants
ALPHA_EM = 1.0 / 137.035999
M_E, M_MU, M_PI, M_PI0 = 0.51099895, 105.6583755, 139.57039, 134.9768   # MeV
SIGMA_V_REF = 1e-25
THERMAL_RELIC = 2.2e-26
V_HALO_OVER_C = 1.0e-3
GEV2_TO_CM3S = 0.389379e-27 * 2.99792458e10      # 1 GeV^-2 in cm^3 s^-1
P_ANN_MAX = 3.2e-28                              # Planck bound on f_eff sigma v / m [cm^3 s^-1 GeV^-1], paper Sec. IV C
# Pole J, exactly as figures/plot_pppc_mass_scan._pppc_reference_pole_flux. The unit conversion is core/astro_units.py
# (16 Nov 2026, NOTES sec. 38: the hand-typed conversion before that date made J 1.0109 times too high).
from core.astro_units import j_msun2_kpc5_to_gev2_cm5  # noqa: E402
J_POLE = j_msun2_kpc5_to_gev2_cm5(8.93e14)     # GeV^2 cm^-5
RANGES = {"le7.3": (0.0, 7.5), "10-40": (10.0, 40.0), "40-200": (40.0, 200.0), "gt200": (200.0, 1e9)}


# ============================================================ mediator frame
def _x_and_mu(E0, Q, m):
    x = 2.0 * np.asarray(E0, float) / Q
    return x, m / Q


def fsr_scalar_fermions(E0, Q, mf, charge=1.0):
    """Exact FSR dN/dE0 [MeV^-1] per decay, scalar (Yukawa) -> f fbar gamma, both legs."""
    x, mu = _x_and_mu(E0, Q, mf)
    out = np.zeros_like(x)
    ok = (x > 0) & (1.0 - x > 4.0 * mu ** 2)
    xx = x[ok]
    r = np.sqrt(1.0 - 4.0 * mu ** 2 / (1.0 - xx))
    L = np.log((1.0 + r) / (1.0 - r))
    val = 2.0 * ALPHA_EM * charge ** 2 * (
        -2.0 * (1.0 - xx) * (1.0 - 4.0 * mu ** 2) * r
        + ((xx + 4.0 * mu ** 2) ** 2 - 2.0 * (xx - 1.0 + 6.0 * mu ** 2)) * L
    ) / (np.pi * Q * xx * (1.0 - 4.0 * mu ** 2) ** 1.5)
    out[ok] = np.maximum(val, 0.0)
    return out


def fsr_ap_fermions(E0, Q, mf):
    """Altarelli-Parisi FSR (Mardon et al. 2009), both legs, dN/dE0 [MeV^-1]."""
    x, mu = _x_and_mu(E0, Q, mf)
    out = np.zeros_like(x)
    ok = (x > 0) & (x < 1)
    xx = x[ok]
    val = ALPHA_EM / np.pi * (1 + (1 - xx) ** 2) / xx * (np.log((1 - xx) / mu ** 2) - 1.0)
    out[ok] = np.maximum(val, 0.0) * 2.0 / Q
    return out


def fsr_scalar_pions(E0, Q, mpi=M_PI):
    """Exact FSR dN/dE0 [MeV^-1] per decay, scalar (contact) -> pi+ pi- gamma."""
    x, mu = _x_and_mu(E0, Q, mpi)
    out = np.zeros_like(x)
    ok = (x > 0) & (1.0 - x > 4.0 * mu ** 2)
    xx = x[ok]
    r = np.sqrt(1.0 - 4.0 * mu ** 2 / (1.0 - xx))
    L = np.log((1.0 + r) / (1.0 - r))
    val = 4.0 * ALPHA_EM * (-(1.0 - xx) * r + (1.0 - xx - 2.0 * mu ** 2) * L) / (
        np.pi * Q * xx * np.sqrt(1.0 - 4.0 * mu ** 2))
    out[ok] = np.maximum(val, 0.0)
    return out


def _hazma():
    import hazma.spectra as hs
    return hs


def phi_frame_dnde(E0, m_phi, channel, *, fsr="exact"):
    """Photon dN/dE0 [MeV^-1] per phi decay in the phi rest frame. E0, m_phi in MeV."""
    E0 = np.asarray(E0, float)
    hs = _hazma()
    if channel == "mumu":
        f = fsr_scalar_fermions(E0, m_phi, M_MU) if fsr == "exact" else fsr_ap_fermions(E0, m_phi, M_MU)
        return f + 2.0 * np.asarray(hs.dnde_photon_muon(E0, m_phi / 2.0), float)
    if channel == "ee":
        return fsr_scalar_fermions(E0, m_phi, M_E)
    if channel == "mumu_fsr_only":
        return fsr_scalar_fermions(E0, m_phi, M_MU)
    if channel == "pi0pi0":
        return 2.0 * np.asarray(hs.dnde_photon_neutral_pion(E0, m_phi / 2.0), float)
    if channel == "pipi":
        return fsr_scalar_pions(E0, m_phi) + 2.0 * np.asarray(hs.dnde_photon_charged_pion(E0, m_phi / 2.0), float)
    if channel == "pipi_scalar":
        # CP-even scalar: isospin Gamma(pi+pi-) = 2 Gamma(pi0pi0), times the s-wave phase space beta_pi.
        bc = np.sqrt(1 - 4 * M_PI ** 2 / m_phi ** 2)
        bn = np.sqrt(1 - 4 * M_PI0 ** 2 / m_phi ** 2)
        wc, wn = 2 * bc / (2 * bc + bn), bn / (2 * bc + bn)
        return wc * phi_frame_dnde(E0, m_phi, "pipi") + wn * phi_frame_dnde(E0, m_phi, "pi0pi0")
    if channel == "darkphoton":
        return darkphoton_frame_dnde(E0, m_phi)
    raise ValueError(channel)


_DP = {}


def darkphoton_model(m_phi):
    """hazma 2.2 KineticMixingGeV (vector form factors of Plehn, Reimitz & Richardson, Herwig4DM).

    chi chi -> V* -> f at sqrt(s) = m_phi with a heavy V gives the angle-integrated photon spectrum of an
    on-shell V of mass m_phi decaying to f, weighted by its branching ratios (the s-channel current is the
    same, and the angle-integrated energy spectrum of a spin-1 decay does not depend on its polarisation).
    """
    from hazma.vector_mediator import KineticMixingGeV
    key = round(float(m_phi), 6)
    if key not in _DP:
        _DP[key] = KineticMixingGeV(mx=0.45 * m_phi, mv=50.0 * m_phi, gvxx=1.0, eps=1e-3)
    return _DP[key]


def darkphoton_branching(m_phi):
    """Branching ratios of an on-shell kinetically mixed V of mass m_phi [MeV] (hazma partial widths)."""
    from hazma.vector_mediator import KineticMixingGeV
    pw = KineticMixingGeV(mx=50.0 * m_phi, mv=m_phi, gvxx=1.0, eps=1e-3).partial_widths()
    tot = sum(float(v) for k, v in pw.items() if k != "x x")
    return {k: float(v) / tot for k, v in pw.items() if k != "x x" and float(v) > 0}


def darkphoton_frame_dnde(E0, m_phi, n_tab=600):
    """Tabulated (cached in wp4_cache/) version of darkphoton_frame_dnde_direct, log-log interpolated."""
    E0 = np.asarray(E0, float)
    p = CACHE / f"darkphoton_frame_{float(m_phi):.0f}MeV.npz"
    if p.exists():
        z = np.load(p)
        Et, ft, br = z["E0"], z["dnde"], None
    else:
        Et = np.geomspace(1e-7 * m_phi, 0.5 * m_phi, n_tab)
        ft = darkphoton_frame_dnde_direct(Et, m_phi)
        br = darkphoton_branching(m_phi)
        CACHE.mkdir(exist_ok=True)
        np.savez(p, E0=Et, dnde=ft, br_names=np.array(list(br)), br_values=np.array(list(br.values())))
    pos = ft > 0
    out = np.zeros_like(E0)
    ok = (E0 >= Et[0]) & (E0 <= Et[pos][-1])
    out[ok] = np.exp(np.interp(np.log(E0[ok]), np.log(Et[pos]), np.log(ft[pos])))
    return out


def darkphoton_frame_dnde_direct(E0, m_phi):
    """Continuum photon dN/dE0 [MeV^-1] per V decay in the V frame, all open channels, BR weighted.
    Includes FSR on e, mu, pi+- and the decay photons of mu, pi, K, eta. Lines (V -> pi0 gamma, eta gamma,
    BR < 1e-2 at the masses used here) are not included."""
    import warnings
    E0 = np.atleast_1d(np.asarray(E0, float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp = darkphoton_model(m_phi).spectra(E0, float(m_phi))
    return np.nan_to_num(np.asarray(sp["total"], float), nan=0.0, posinf=0.0, neginf=0.0)


# ===================================================================== boost
class Cascade:
    """One-step cascade photon yield per annihilation, cached on a fine E0 grid."""

    def __init__(self, m_phi_GeV, channel, *, n=40000, fsr="exact"):
        """channel: a name known to phi_frame_dnde, or a callable f(E0_MeV) -> dN/dE0 [MeV^-1]."""
        self.m_phi = float(m_phi_GeV) * 1e3                      # MeV
        self.channel = channel
        lo = 1e-7 * self.m_phi
        self.lnE0 = np.linspace(np.log(lo), np.log(self.m_phi / 2.0), n)
        if callable(channel):
            f = np.asarray(channel(np.exp(self.lnE0)), float)
        else:
            f = phi_frame_dnde(np.exp(self.lnE0), self.m_phi, channel, fsr=fsr)
        self.f0 = f
        # G(u) = Int_{u_min}^{u} f(e^t) dt
        self.G = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(self.lnE0))])

    def _G(self, u):
        return np.interp(u, self.lnE0, self.G, left=0.0, right=self.G[-1])

    def dnde_per_phi_MeV(self, E_MeV, m_chi_MeV):
        g = m_chi_MeV / self.m_phi
        if g <= 1.0:
            return np.zeros_like(np.asarray(E_MeV, float))
        b = np.sqrt(1.0 - 1.0 / g ** 2)
        k = g * (1.0 + b)                     # 1 / (gamma (1 - beta)) = gamma (1 + beta)
        lnE = np.log(np.asarray(E_MeV, float))
        return (self._G(lnE + np.log(k)) - self._G(lnE - np.log(k))) / (2.0 * g * b)

    def dnde(self, E_GeV, m_chi_GeV):
        """dN/dE [GeV^-1] per annihilation (two mediators)."""
        E = np.asarray(E_GeV, float)
        return 2.0 * 1e3 * self.dnde_per_phi_MeV(E * 1e3, m_chi_GeV * 1e3)


# ============================================================== prompt PPPC
_PPPC = {}
PPPC_COL = {"bb": "b", "WW": "W", "tautau": r"\[Tau]"}


def pppc_dnde(E_GeV, m, channel):
    """Same interpolation as figures/plot_pppc_mass_scan._pppc_dnde_from_table."""
    if "t" not in _PPPC:
        with PPPC_TABLE.open() as fh:
            cols = fh.readline().split()
        _PPPC["t"] = (cols, np.loadtxt(PPPC_TABLE, skiprows=1))
    cols, v = _PPPC["t"]
    masses, lx, y = v[:, cols.index("mDM")], v[:, cols.index("Log[10,x]")], v[:, cols.index(PPPC_COL[channel])]
    E = np.asarray(E_GeV, float)
    lxt = np.log10(E / float(m))
    um = np.unique(masses)
    sp = []
    for mm in um:
        s = masses == mm
        o = np.argsort(lx[s])
        sp.append(np.interp(lxt, lx[s][o], y[s][o], left=0.0, right=0.0))
    sp = np.asarray(sp)
    d = np.array([np.interp(np.log10(float(m)), np.log10(um), sp[:, i]) for i in range(E.size)])
    return d / (E * np.log(10.0))


# ===================================================================== halo
def load_halo():
    from core.totani_data_loader import load_halo_spectrum
    h = load_halo_spectrum(str(HALO_DIR))
    E, phi, sig = h.to_fit_arrays(positive_only=True, err_mode="sym")
    return dict(E=np.asarray(E, float), phi=np.asarray(phi, float), sig=np.asarray(sig, float),
                E_all=np.asarray(h.E_bins_GeV, float), phi_all=np.asarray(h.phi, float),
                lo_all=np.asarray(h.phi_err_lo, float), hi_all=np.asarray(h.phi_err_hi, float))


def pole_flux_ref(E, m, dnde_func):
    """E^2 dN/dE at the poles [MeV cm^-2 s^-1 sr^-1] for sigma v = SIGMA_V_REF."""
    norm_ref = 1000.0 * SIGMA_V_REF * J_POLE / (8.0 * np.pi * m ** 2)
    return norm_ref * E ** 2 * dnde_func(E, m)


def fit_mass(halo, m, dnde_func):
    E, phi, sig = halo["E"], halo["phi"], halo["sig"]
    t = pole_flux_ref(E, m, dnde_func)
    den = np.sum((t / sig) ** 2)
    if not np.isfinite(den) or den <= 0:
        return dict(m=m, chi2=np.nan, norm=np.nan, sigmav=np.nan)
    A = float(np.sum(phi * t / sig ** 2) / den)
    if A < 0:
        return dict(m=m, chi2=np.nan, norm=np.nan, sigmav=np.nan)
    res = (A * t - phi) / sig
    out = dict(m=float(m), chi2=float(np.sum(res ** 2)), norm=A, sigmav=A * SIGMA_V_REF,
               ndof=int(E.size) - 1, pulls=res.tolist())
    out["chi2_by_range"] = {k: dict(chi2=float(np.sum(res[(E >= a) & (E < b)] ** 2)),
                                    n=int(np.count_nonzero((E >= a) & (E < b))))
                            for k, (a, b) in RANGES.items()}
    return out


def scan(halo, masses, dnde_func, refine=True):
    rows = [fit_mass(halo, m, dnde_func) for m in masses]
    chi2 = np.array([r["chi2"] for r in rows])
    i = int(np.nanargmin(chi2))
    best = rows[i]
    if refine and 0 < i < len(masses) - 1:
        from scipy.optimize import minimize_scalar
        f = lambda lm: fit_mass(halo, float(np.exp(lm)), dnde_func)["chi2"]
        r = minimize_scalar(f, bounds=(np.log(masses[i - 1]), np.log(masses[i + 1])), method="bounded",
                            options=dict(xatol=1e-4))
        cand = fit_mass(halo, float(np.exp(r.x)), dnde_func)
        if cand["chi2"] <= best["chi2"]:
            best = cand
    # Delta chi2 = 1 mass interval on the grid (profile over the normalisation)
    ok = np.isfinite(chi2) & (chi2 <= best["chi2"] + 1.0)
    best["m_1sigma_grid"] = [float(np.min(np.asarray(masses)[ok])), float(np.max(np.asarray(masses)[ok]))] if ok.any() else None
    return best, np.asarray(masses, float), chi2, np.array([r["sigmav"] for r in rows])


# ===================================================================== dSph
BENCHMARK = ['Aquarius_2', 'Bootes_2', 'Canes_V1', 'Canes_V2', 'Carina', 'Carina_2', 'Carina_3',
             'Berenices', 'Draco', 'Eridanus_2', 'Fornax', 'Hercules', 'Horologium_1', 'Hydrus_1',
             'Leo_1', 'Leo_2', 'Leo_4', 'Leo_5', 'Pegasus_3', 'Phoenix_2', 'Pisces_2', 'Reticulum_2',
             'Sagittarius_2', 'Segue_1', 'Sextans', 'Tucana_2', 'Tucana_4', 'Ursa_Major_1',
             'Ursa_Major_2', 'Ursa_Minor', 'Bootes_4', 'Centaurus_1', 'Cetus_2', 'Cetus_3',
             'Columba_1', 'Draco_2', 'Grus_1', 'Grus_2', 'Pictor_1', 'Pictor_2', 'Reticulum_3',
             'Tucana_5']   # McDaniel et al. 2024 release notebook, "benchmark" sample
LOG_SV = np.arange(-32.0, -17.0 + 1e-9, 0.01)
DLOGJ = np.arange(-300, 301) * 0.01                # par0 in [1e-3, 1e3], as the release notebook


def load_dwarfs(sample=BENCHMARK):
    import pandas as pd
    from astropy.io import fits
    cat = pd.read_csv(DSPH_ROOT / "dSphs.csv").set_index("name")
    out = []
    for n in sample:
        d = fits.open(DSPH_ROOT / "dSphs" / "SEDs" / f"{n}_sed.fits")[1].data
        flux = np.asarray(d["norm_scan"], float) * np.asarray(d["ref_dnde"], float)[:, None]
        out.append(dict(name=n, e_ref=np.asarray(d["e_ref"], float), flux=flux,
                        dll=np.asarray(d["dloglike_scan"], float),
                        J=10.0 ** float(cat.loc[n, "log10_J"]), sJ=float(cat.loc[n, "J_sigma"])))
    return out


def _bin_lnl(fluxval, fx, ll, mode):
    v = np.interp(fluxval, fx, ll)            # clips at the scan ends ("clip", release notebook)
    if mode == "extrap":
        hi = fluxval > fx[-1]
        if np.any(hi):
            slope = (ll[-1] - ll[-2]) / (fx[-1] - fx[-2])
            v = np.where(hi, ll[-1] + slope * (fluxval - fx[-1]), v)
    return v


def dwarf_ts(dw, dnde_E, m, mode="clip", prior=True):
    """TS(sigma v) on LOG_SV for one dwarf. dnde_E: dN/dE [GeV^-1] at dw['e_ref']."""
    F = 0.5 / (4 * np.pi * m ** 2) * dw["J"] * dnde_E * 1e-3          # per unit sigma v, MeV^-1 cm^-2 s^-1
    pad = len(DLOGJ) // 2
    lsv = np.concatenate([LOG_SV[0] - 0.01 * np.arange(pad, 0, -1), LOG_SV, LOG_SV[-1] + 0.01 * np.arange(1, pad + 1)])
    s = 10.0 ** lsv
    Lam = np.zeros_like(s)
    for k in range(len(F)):
        Lam += _bin_lnl(s * F[k], dw["flux"][k], dw["dll"][k], mode)
    L0 = sum(_bin_lnl(np.array([0.0]), dw["flux"][k], dw["dll"][k], mode)[0] for k in range(len(F)))
    if not prior:
        return 2.0 * (Lam[pad:pad + len(LOG_SV)] - L0)
    best = np.full(len(LOG_SV), -np.inf)
    for j, dj in enumerate(DLOGJ):
        cand = Lam[j:j + len(LOG_SV)] - dj ** 2 / (2 * dw["sJ"] ** 2)
        np.maximum(best, cand, out=best)
    return 2.0 * (best - L0)


def stacked_ul(dwarfs, dnde_func, masses, mode="clip", coeff=2.71):
    uls = np.full(len(masses), np.nan)
    ts_max = np.full(len(masses), np.nan)
    for i, m in enumerate(masses):
        TS = np.zeros(len(LOG_SV))
        for dw in dwarfs:
            TS += dwarf_ts(dw, np.asarray(dnde_func(dw["e_ref"] / 1e3, m), float), m, mode)
        imax = int(np.argmax(TS))
        ts_max[i] = TS[imax]
        cut = TS[imax] - coeff
        right = np.where(TS[imax:] < cut)[0]
        if right.size == 0:
            continue
        j = imax + right[0]
        x0, x1, y0, y1 = LOG_SV[j - 1], LOG_SV[j], TS[j - 1], TS[j]
        uls[i] = 10.0 ** (x0 + (cut - y0) * (x1 - x0) / (y1 - y0))
    return uls, ts_max


def release_get_ul(z, xs, ys, coeff=2.71):
    """get_UL of the McDaniel release notebook (cell 18), z shape (n_sv, n_mass)."""
    from scipy import interpolate
    ULs = []
    for i, _ in enumerate(xs):
        mi = z[:, i].argmax()
        f = interpolate.interp1d(z[:, i][mi:], ys[mi:], bounds_error=False, fill_value="extrapolate")
        ULs.append(min(ys) if z[:, i].min() > z[:, i].max() - coeff else float(f(z[:, i].max() - coeff)))
    return np.asarray(ULs)


# ============================================================ particle model
def alpha_relic(m_chi):
    """Dark coupling fixed by the relic abundance, sigma v_0 = pi alpha^2 / m^2 = THERMAL_RELIC
    (chi chi -> phi phi, O(1) spin and Sommerfeld-at-freeze-out factors dropped)."""
    return float(m_chi) * np.sqrt(THERMAL_RELIC / GEV2_TO_CM3S / np.pi)


def sommerfeld_available(m_chi, m_phi):
    """Saturated non-resonant enhancement in the paper's O(1) estimate, S ~ pi alpha / v_sat with
    v_sat = max(v_halo, m_phi / m_chi), at the relic coupling. Compare with the required boost."""
    return np.pi * alpha_relic(m_chi) / max(V_HALO_OVER_C, float(m_phi) / float(m_chi))


def f_eff_critical(m_chi, sigmav):
    """Largest f_eff for which sigma v at the halo (= at recombination, enhancement saturated) passes Planck."""
    return P_ANN_MAX * float(m_chi) / float(sigmav)


# ================================================================ channels
M_PHI_BENCH = 0.6
SPECTRA = {
    # label: (kind, channel, m_phi GeV)
    "mumu_0.6": ("cascade", "mumu", 0.6),
    "pi0pi0_0.6": ("cascade", "pi0pi0", 0.6),
    "pipi_0.6": ("cascade", "pipi", 0.6),
    "pipi_scalar_0.6": ("cascade", "pipi_scalar", 0.6),
    "ee_0.6": ("cascade", "ee", 0.6),
    "mumu_1.0": ("cascade", "mumu", 1.0),
    "pi0pi0_1.0": ("cascade", "pi0pi0", 1.0),
    "mumu_2.0": ("cascade", "mumu", 2.0),
    "pi0pi0_2.0": ("cascade", "pi0pi0", 2.0),
    "darkphoton_0.6": ("cascade", "darkphoton", 0.6),
    "darkphoton_1.0": ("cascade", "darkphoton", 1.0),
    "darkphoton_2.0": ("cascade", "darkphoton", 2.0),
}
_CASC = {}


def dnde_for(label):
    if label in ("bb", "WW"):
        return lambda E, m: pppc_dnde(E, m, label)
    kind, ch, mphi = SPECTRA[label]
    if label not in _CASC:
        _CASC[label] = Cascade(mphi, ch)
    c = _CASC[label]
    return lambda E, m: c.dnde(E, m)


def mass_grid(label):
    if label in ("bb", "WW"):
        return np.load(PUBLISHED_SCAN / label / "mass_scan_results.npz")["masses_GeV"].astype(float)
    mphi = SPECTRA[label][2]
    return np.geomspace(max(2.0, 1.05 * mphi), 3000.0, 400)


# ================================================================= commands
def _save(name, obj):
    CACHE.mkdir(exist_ok=True)
    (CACHE / f"{name}.json").write_text(json.dumps(obj, indent=1))


def _load(name):
    p = CACHE / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def cmd_validate_fit():
    from core.dsph_limits_multi import dsph_upper_limit
    halo = load_halo()
    out = {}
    for ch in ("bb", "WW"):
        z = np.load(PUBLISHED_SCAN / ch / "mass_scan_results.npz", allow_pickle=True)
        masses = z["masses_GeV"].astype(float)
        best, m, chi2, sv = scan(halo, masses, dnde_for(ch), refine=False)
        pub_chi2 = np.asarray(z["spectral_chi2"], float)
        pub_sv = np.asarray(z["sigmav_best"], float)
        ib = int(np.nanargmin(pub_chi2))
        R = best["sigmav"] / dsph_upper_limit(best["m"], ch, "hoof")
        out[ch] = dict(m=best["m"], sigmav=best["sigmav"], chi2=best["chi2"], ndof=best["ndof"],
                       chi2_nu=best["chi2"] / best["ndof"], R_hoof=R, chi2_by_range=best["chi2_by_range"],
                       published=dict(m=float(masses[ib]), sigmav=float(pub_sv[ib]), chi2=float(pub_chi2[ib])),
                       max_rel_diff_chi2=float(np.nanmax(np.abs(chi2 / pub_chi2 - 1))),
                       max_rel_diff_sigmav=float(np.nanmax(np.abs(sv / pub_sv - 1))))
        print(ch, json.dumps(out[ch], indent=None)[:600])
    _save("validate_fit", out)


def cmd_validate_dsph(mode="clip"):
    """Stack the release's precomputed bb Jprior TS profiles and compare with our SED stacking."""
    mass_vec, sv_vec = np.logspace(0, 4, 40), np.logspace(-28, -22, 60)
    summed = sum(np.load(DSPH_ROOT / "dSphs" / "TS_profiles" / f"{n}_Jprior_bb.npy") for n in BENCHMARK)
    ul_rel = release_get_ul(summed.T, mass_vec, sv_vec)
    sel = np.where((mass_vec >= 10) & (mass_vec <= 3000))[0][::3]
    dw = load_dwarfs()
    ul_ours, _ = stacked_ul(dw, dnde_for("bb"), mass_vec[sel], mode=mode)
    from core.dsph_limits_multi import dsph_upper_limit
    rows = [dict(m=float(mass_vec[i]), ul_release=float(ul_rel[i]), ul_ours=float(u),
                 ratio=float(u / ul_rel[i]), hoof=float(dsph_upper_limit(mass_vec[i], "bb", "hoof")))
            for i, u in zip(sel, ul_ours)]
    for r in rows:
        print(r)
    _save(f"validate_dsph_{mode}", rows)


def cmd_fit():
    halo = load_halo()
    res = _load("fits") or {}
    for label in ["bb", "WW"] + list(SPECTRA):
        # prompt channels on the published 200-point grid, no refinement, to match the paper
        best, m, chi2, sv = scan(halo, mass_grid(label), dnde_for(label), refine=label not in ("bb", "WW"))
        best["chi2_nu"] = best["chi2"] / best["ndof"]
        best["scan"] = dict(m=m.tolist(), chi2=chi2.tolist(), sigmav=sv.tolist())
        res[label] = best
        print(f"{label:16s} m={best['m']:8.2f} GeV  sv={best['sigmav']:.3e}  chi2/nu={best['chi2']:.2f}/{best['ndof']}"
              f" = {best['chi2_nu']:.2f}  ranges={ {k: round(v['chi2'], 1) for k, v in best['chi2_by_range'].items()} }")
    _save("fits", res)


def cmd_dsph(labels, mode="clip"):
    fits = _load("fits")
    dw = load_dwarfs()
    res = _load(f"dsph_{mode}") or {}
    for label in labels:
        f = dnde_for(label)
        mb = fits[label]["m"]
        grid = np.geomspace(max(5.0, 1.2 * SPECTRA[label][2]) if label in SPECTRA else 10.0, 3000.0, 24)
        ul_grid, _ = stacked_ul(dw, f, grid, mode=mode)
        ul_b, tsm = stacked_ul(dw, f, [mb], mode=mode)
        res[label] = dict(m_best=mb, ul_at_best=float(ul_b[0]), ts_max_at_best=float(tsm[0]),
                          grid_m=grid.tolist(), grid_ul=ul_grid.tolist())
        print(label, mb, ul_b[0], fits[label]["sigmav"] / ul_b[0])
        _save(f"dsph_{mode}", res)


def cmd_energy():
    """Fraction of the mediator energy carried by prompt/decay photons and by e+- (dark photon), to size
    the neglected ICS. e- assumed to mirror e+ (C-symmetric final states)."""
    import warnings
    out = {}
    for mphi in (600.0, 1000.0, 2000.0):
        m = darkphoton_model(mphi)
        Ee = np.geomspace(M_E * 1.0001, mphi / 2, 400)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sp = np.asarray(m.positron_spectra(Ee, mphi)["total"], float)
            lines = m.positron_lines(mphi)
        integ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        e_pos = integ(Ee * np.nan_to_num(sp), Ee) / mphi + sum(v["bf"] * v["energy"] for v in lines.values()) / mphi
        g = np.geomspace(1e-7 * mphi, mphi / 2, 600)
        e_gam = integ(g * darkphoton_frame_dnde(g, mphi), g) / mphi
        out[f"{mphi / 1e3:.1f}"] = dict(photon_energy_fraction=float(e_gam), epm_energy_fraction=float(2 * e_pos))
        print(mphi, out[f"{mphi / 1e3:.1f}"])
    _save("energy_fractions", out)


def _deterministic_R_anchor(ch):
    z = np.load(TR / "results" / "pppc_mass_scan" / "global_fig6" / ch / "mass_scan_results.npz", allow_pickle=True)
    i = int(np.nanargmax(np.asarray(z["total_lnL"], float)))
    return round(float(z["tensions"][i]), 3)


def cmd_report():
    from core.dsph_limits_multi import dsph_upper_limit
    fits, ds, vf = _load("fits"), _load("dsph_clip"), _load("validate_fit")
    dse = _load("dsph_extrap") or {}
    vd = _load("validate_dsph_clip")
    ef = _load("energy_fractions")
    # The deterministic (global_fig6) anchors of the dwarf ratio, read from the published scan at its best fit and
    # rounded to 3 decimals. Until 16 Nov 2026 typed as 5.121 and 4.073, which the pre-fix scan files reproduce
    # exactly. They now follow the unit-factor fix (NOTES sec. 38).
    R_paper = {ch: _deterministic_R_anchor(ch) for ch in ("bb", "WW")}
    band = {"bb": (1.6, 9.8), "WW": (1.2, 7.7)}
    out = dict(description="WP4: one-step cascade chi chi -> phi phi fits to the pixelwise NFW-rho^2 halo spectrum",
               halo_spectrum=str(HALO_DIR.relative_to(REPO)), validation_fit=vf, validation_dsph=vd,
               conventions=dict(J_pole_GeV2_cm5=J_POLE, sigma_v_ref=SIGMA_V_REF, thermal_relic=THERMAL_RELIC,
                                v_halo_over_c=V_HALO_OVER_C, energy_ranges_GeV=RANGES,
                                dsph="McDaniel et al. 2024 SEDs, benchmark sample (42), J profiled with log-normal prior, "
                                     "stacked TS, 95% one-sided (2.71)"),
               darkphoton_energy_fractions=ef, spectra={})
    for label, f in fits.items():
        row = {k: f[k] for k in ("m", "sigmav", "chi2", "ndof", "chi2_nu", "chi2_by_range", "m_1sigma_grid")}
        d = ds.get(label)
        if d:
            row["dsph_ul_sed"] = d["ul_at_best"]
            row["R_sed"] = f["sigmav"] / d["ul_at_best"]
            if label in dse:
                row["R_sed_extrap"] = f["sigmav"] / dse[label]["ul_at_best"]
        if label in ("bb", "WW"):
            row["dsph_ul_hoof"] = dsph_upper_limit(f["m"], label, "hoof")
            row["R_hoof"] = f["sigmav"] / row["dsph_ul_hoof"]
        if d and "bb" in ds:
            # mass-matched calibration of the SED stacking to the Hoof et al. table used in the paper:
            # UL_cal(m) = UL_SED,label(m) x UL_Hoof,bb(m) / UL_SED,bb(m), log-log interpolated in m
            gm, gu = np.asarray(ds["bb"]["grid_m"]), np.asarray(ds["bb"]["grid_ul"])
            ul_sed_bb = float(np.exp(np.interp(np.log(f["m"]), np.log(gm), np.log(gu))))
            cal = dsph_upper_limit(f["m"], "bb", "hoof") / ul_sed_bb
            row["hoof_over_sed_bb_at_m"] = cal
            row["R_hoof_calibrated_bb"] = f["sigmav"] / (d["ul_at_best"] * cal)
        B = f["sigmav"] / THERMAL_RELIC
        row["boost_required"] = B
        row["m_phi_floor_GeV"] = f["m"] * V_HALO_OVER_C
        row["alpha_chi_at_floor"] = B * V_HALO_OVER_C / np.pi
        row["sigmav_over_m"] = f["sigmav"] / f["m"]
        row["alpha_relic"] = alpha_relic(f["m"])
        row["f_eff_critical_cmb"] = f_eff_critical(f["m"], f["sigmav"])
        # prompt channels: mediator at the floor m_chi v_halo, as in the paper
        mphi_s = SPECTRA[label][2] if label in SPECTRA else f["m"] * V_HALO_OVER_C
        row["S_available_relic"] = sommerfeld_available(f["m"], mphi_s)
        row["S_available_over_required"] = row["S_available_relic"] / B
        row["coulomb_regime_alpha_m_over_mphi"] = row["alpha_relic"] * f["m"] / mphi_s
        if label in SPECTRA:
            mphi = SPECTRA[label][2]
            row["m_phi_GeV"] = mphi
            row["v_sat_over_c"] = mphi / f["m"]
            # paper's O(1) saturation estimate: S_sat ~ pi alpha / v_sat once v_sat >= v_halo
            row["alpha_chi_at_m_phi"] = B * max(mphi / f["m"], V_HALO_OVER_C) / np.pi
            if label.startswith("darkphoton"):
                z = np.load(CACHE / f"darkphoton_frame_{mphi * 1e3:.0f}MeV.npz")
                row["darkphoton_BR"] = {str(k): float(v) for k, v in zip(z["br_names"], z["br_values"]) if v >= 1e-3}
        out["spectra"][label] = row
    for ref in ("bb", "WW"):
        Rs = out["spectra"][ref].get("R_sed")
        for label, row in out["spectra"].items():
            if "R_sed" in row and Rs:
                row.setdefault("R_scaled_to_paper", {})[ref] = R_paper[ref] * row["R_sed"] / Rs
    OUT_JSON.write_text(json.dumps(out, indent=1))
    make_figure(fits, ds)
    for k, r in out["spectra"].items():
        print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in r.items() if a not in ("chi2_by_range",)})


def make_figure(fits, ds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        from helpers.plot_style import apply_plot_style
        apply_plot_style("paper")
    except Exception:
        pass
    halo = load_halo()
    show = [("bb", r"prompt $b\bar b$", "C0", "-"), ("WW", r"prompt $W^+W^-$", "C1", "-"),
            ("mumu_0.6", r"$\phi\to\mu^+\mu^-$", "C2", "--"), ("pipi_0.6", r"$\phi\to\pi^+\pi^-$", "C4", "--"),
            ("darkphoton_0.6", r"dark photon (BR mix)", "C5", "-."), ("pi0pi0_0.6", r"$\phi\to\pi^0\pi^0$", "C3", ":")]
    fig, ax = plt.subplots(1, 2, figsize=(7.05, 3.9))
    E = halo["E_all"]
    ok = halo["phi_all"] > 0
    ax[0].errorbar(E[ok], halo["phi_all"][ok], yerr=[halo["lo_all"][ok], halo["hi_all"][ok]], fmt="o", color="k",
                   ms=3.5, label=r"halo, NFW-$\rho^2$")
    Eg = np.geomspace(1.0, 1000.0, 400)
    for lab, name, c, ls in show:
        f = fits[lab]
        y = f["norm"] * pole_flux_ref(Eg, f["m"], dnde_for(lab))
        ax[0].plot(Eg, y, ls=ls, color=c, lw=1.4,
                   label=f"{name}, {f['m']:.0f} GeV, " + r"$\chi^2/\nu$" + f"={f['chi2_nu']:.1f}")
    ax[0].set(xscale="log", yscale="log", ylim=(1e-6, 1e-4), xlabel=r"$E$ [GeV]",
              ylabel=r"$E^2\,dN/dE$ [MeV cm$^{-2}$ s$^{-1}$ sr$^{-1}$]")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6, loc="lower center", ncol=4, frameon=False)
    for lab, name, c, ls in show:
        d = ds.get(lab)
        if not d:
            continue
        gm, gu = np.asarray(d["grid_m"]), np.asarray(d["grid_ul"])
        ax[1].plot(gm, gu, ls=ls, color=c, lw=1.2)
        ax[1].plot([fits[lab]["m"]], [fits[lab]["sigmav"]], "*", color=c, ms=9, mec="k", mew=0.5)
    ax[1].axhline(THERMAL_RELIC, color="0.5", lw=0.8, ls=(0, (1, 1)))
    ax[1].set(xscale="log", yscale="log", xlabel=r"$m_\chi$ [GeV]", ylabel=r"$\langle\sigma v\rangle$ [cm$^3$ s$^{-1}$]",
              xlim=(5, 3000))
    ax[1].text(0.03, 0.97, "lines: stacked dSph 95% UL (same spectrum)\nstars: halo best fit", transform=ax[1].transAxes,
               va="top", fontsize=6)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"wp4_cascade.{ext}", dpi=200)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    args = sys.argv[2:]
    mode = "extrap" if "--extrap" in args else "clip"
    args = [a for a in args if not a.startswith("--")]
    if cmd == "validate_fit":
        cmd_validate_fit()
    elif cmd == "validate_dsph":
        cmd_validate_dsph(mode)
    elif cmd == "fit":
        cmd_fit()
    elif cmd == "dsph":
        cmd_dsph(args or ["bb", "WW"] + list(SPECTRA), mode)
    elif cmd == "energy":
        cmd_energy()
    elif cmd == "report":
        cmd_report()
    else:
        raise SystemExit(__doc__)
