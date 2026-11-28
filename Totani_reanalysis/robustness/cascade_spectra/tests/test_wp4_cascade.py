"""Limiting-case checks for the one-step cascade spectra of wp4_cascade.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import wp4_cascade as W  # noqa: E402


def _line(E_star, width_frac=1e-4, n_ph=2.0):
    s = width_frac * E_star
    return lambda E0: n_ph * np.exp(-0.5 * ((E0 - E_star) / s) ** 2) / (np.sqrt(2 * np.pi) * s)


def test_line_boosts_to_box():
    """phi -> gamma gamma (a line at m_phi/2) must give the textbook box per annihilation:
    flat between m_chi (1 -+ beta)/2 with height 4 / (m_chi beta) [Ibarra et al. 2012]."""
    m_phi, m_chi = 0.6, 3.0                                     # GeV, gamma = 5
    # the line sits 10 widths below the top of the mediator-frame grid (E0 <= m_phi / 2), so it is
    # not truncated, and the box height carries its exact position k = 0.999
    k = 0.999
    c = W.Cascade(m_phi, _line(m_phi * 1e3 / 2 * k), n=400000)
    b = np.sqrt(1 - (m_phi / m_chi) ** 2)
    lo, hi = k * m_chi * (1 - b) / 2, k * m_chi * (1 + b) / 2
    E = np.linspace(lo, hi, 50)[5:-5]
    assert np.allclose(c.dnde(E, m_chi), 4.0 / (k * m_chi * b), rtol=2e-3)
    assert np.all(c.dnde(np.array([0.8 * lo, 1.2 * hi]), m_chi) < 1e-6)


def test_elor_eq3_at_small_epsilon():
    """At m_phi/m_chi -> 0 the exact boost reduces to Elor et al. 2016 Eq. (3):
    dN/dx1 = 2 Int_{x1}^1 dx0/x0 dN/dx0, x1 = E/m_chi, x0 = 2E0/m_phi."""
    m_phi, m_chi = 0.6, 600.0
    c = W.Cascade(m_phi, "mumu")
    Q = m_phi * 1e3
    dndx0 = lambda x0: W.phi_frame_dnde(np.array([x0 * Q / 2]), Q, "mumu")[0] * Q / 2
    for x1 in (0.02, 0.1, 0.3, 0.6, 0.9):
        ref = 2 * quad(lambda x0: dndx0(x0) / x0, x1, 1.0, limit=400, points=[0.5])[0]
        got = c.dnde(np.array([x1 * m_chi]), m_chi)[0] * m_chi
        assert abs(got / ref - 1) < 5e-3, (x1, got, ref)


def test_no_boost_limit():
    """gamma -> 1 returns twice the mediator-frame spectrum (two mediators at rest)."""
    m_phi = 0.6
    c = W.Cascade(m_phi, "mumu")
    m_chi = m_phi * (1 + 1e-8)
    E = np.array([5.0, 20.0, 100.0, 250.0]) * 1e-3              # GeV
    want = 2 * 1e3 * W.phi_frame_dnde(E * 1e3, m_phi * 1e3, "mumu")
    assert np.allclose(c.dnde(E, m_chi), want, rtol=1e-3)


def test_pi0_cascade_counts_and_energy():
    """pi0 pi0: 2 mediators x 2 pi0 x 2 photons x BR(pi0 -> gg) photons, carrying all of 2 m_chi
    times the same BR; and the eps -> 0 analytic form 2 Int dx0/x0 of a flat box."""
    m_phi, m_chi = 0.6, 100.0
    c = W.Cascade(m_phi, "pi0pi0", n=200000)
    E = np.geomspace(1e-4, m_chi, 200001)
    y = c.dnde(E, m_chi)
    N = np.trapezoid(y, E) if hasattr(np, "trapezoid") else np.trapz(y, E)
    Etot = np.trapezoid(E * y, E) if hasattr(np, "trapezoid") else np.trapz(E * y, E)
    br = N / 8.0
    assert 0.985 < br < 0.990                                  # PDG BR(pi0 -> gamma gamma) = 0.988
    assert abs(Etot / (2 * m_chi * br) - 1) < 2e-3
    bp = np.sqrt(1 - (2 * W.M_PI0 / (m_phi * 1e3)) ** 2)
    a, b = (1 - bp) / 2, (1 + bp) / 2
    for x1 in (0.01, 0.2, 0.5, 0.9):
        ref = 2 * br * 4.0 / (b - a) * np.log(b / max(x1, a))
        got = c.dnde(np.array([x1 * m_chi]), m_chi)[0] * m_chi
        assert abs(got / ref - 1) < 5e-3, (x1, got, ref)


def test_boost_matches_hazma():
    import hazma.spectra as hs
    m_phi, beta = 600.0, 0.8
    g = 1 / np.sqrt(1 - beta ** 2)
    c = W.Cascade(m_phi / 1e3, "mumu")
    E = np.geomspace(5.0, 0.9 * g * (1 + beta) * m_phi / 2, 12)
    mine = c.dnde_per_phi_MeV(E, g * m_phi)
    ref = hs.dnde_boost(lambda e: W.phi_frame_dnde(e, m_phi, "mumu"), E, beta=beta, method="quad")
    assert np.allclose(mine, ref, rtol=5e-3)


def test_fsr_limits():
    """Exact FSR -> eikonal soft limit (both channels) and -> Altarelli-Parisi log as m_f -> 0."""
    Q = 600.0
    for f, m in ((W.fsr_scalar_fermions, W.M_MU), (W.fsr_scalar_pions, W.M_PI)):
        e = 1e-4 * Q
        b = np.sqrt(1 - 4 * m ** 2 / Q ** 2)
        eik = 4 * W.ALPHA_EM / (np.pi * Q * (2 * e / Q)) * ((1 - 2 * m ** 2 / Q ** 2) / b * np.log((1 + b) / (1 - b)) - 1)
        assert abs(f(np.array([e]), Q, m)[0] / eik - 1) < 1e-3
    mf = 1e-4 * Q
    x = np.array([0.1, 0.4, 0.7])
    ex = W.fsr_scalar_fermions(x * Q / 2, Q, mf)
    ap = W.fsr_ap_fermions(x * Q / 2, Q, mf)
    # both carry the same leading log and differ by the non-log term only
    nonlog = W.ALPHA_EM / np.pi / x * ((1 + (1 - x) ** 2) - 2 * (1 - x)) * 2 / Q
    assert np.allclose(ex - ap, nonlog, rtol=2e-3, atol=0)


def test_darkphoton_mumu_soft_limit():
    """hazma's vector-current mu mu spectrum and the scalar one used here share the universal soft
    (eikonal) limit; the dark-photon branching ratios at 0.6 GeV contain no pi0 pi0 (C forbids it)."""
    import warnings
    Q = 600.0
    m = W.darkphoton_model(Q)
    E = np.array([1e-3, 1e-2]) * Q
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vec = np.asarray(m.spectrum_funcs()["mu mu"](E, Q), float)
    sca = W.phi_frame_dnde(E, Q, "mumu")
    assert np.allclose(vec, sca, rtol=2e-2)
    br = W.darkphoton_branching(Q)
    assert "pi0 pi0" not in br and abs(sum(br.values()) - 1) < 1e-9


def test_particle_model_reproduces_paper_bb():
    """At the published bb point (716 GeV, 9.87e-25 since the 16 Nov 2026 unit-factor fix, 9.76e-25 before) the
    relic coupling gives a saturated enhancement of the size of the required boost (~45), and the CMB holds with
    f_eff = 0.21 (paper Sec. IV C)."""
    m, sv = 716.48, 9.8678e-25
    B = sv / W.THERMAL_RELIC
    S = W.sommerfeld_available(m, m * W.V_HALO_OVER_C)
    assert 0.01 < W.alpha_relic(m) < 0.02
    assert 0.8 < S / B < 2.0
    assert 0.21 < W.f_eff_critical(m, sv) < 0.26          # bb sits ~10% below the bound
