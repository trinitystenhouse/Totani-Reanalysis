"""Tests for ps_population.py (the scope note Sec. 5, the scope note Sec. 5)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ps_population as pp  # noqa: E402

PAR = pp.load_params()


def _bpl():
    return pp.BrokenPowerLaw(2.0e9, 5e-9, [1e-8, 5e-10, 2e-13], [2.45, 2.03, 1.83, -0.32], 0.0, 1e-6)


def test_continuity_at_breaks():
    for dn in (_bpl(), pp.zechlin_band(PAR, "z4"), pp.manconi_mbpl(PAR), pp.zechlin_band(PAR, "z5")):
        for lo, hi, n, c in dn._seg[:-1]:
            left, right = dn.dnds(np.array([lo * (1 + 1e-9)]))[0], dn.dnds(np.array([lo * (1 - 1e-9)]))[0]
            assert right == pytest.approx(left, rel=1e-6)


def test_normalisation_at_S0():
    dn = _bpl()
    # S0 = 5e-9 lies in the second segment, so dN/dS(S0) = A (Sb1/S0)^-n1 (S0/Sb1)^-n2
    expect = 2.0e9 * (1e-8 / 5e-9) ** -2.45 * (5e-9 / 1e-8) ** -2.03
    assert dn.dnds(np.array([5e-9]))[0] == pytest.approx(expect, rel=1e-12)
    dn1 = pp.BrokenPowerLaw(3.0, 1e-9, [1e-12], [2.5, 1.5], 0.0, 1e-6)
    assert dn1.dnds(np.array([1e-9]))[0] == pytest.approx(3.0, rel=1e-12)


def test_moments_against_quadrature():
    dn = _bpl()
    S = np.logspace(-16, -6, 400001)
    for k, S1 in ((0, 1e-12), (1, 0.0), (2, 0.0)):
        m = S >= S1
        num = np.trapz(S[m] ** k * dn.dnds(S[m]) * S[m], np.log(S[m]))
        assert dn.moment(k, S1) == pytest.approx(num, rel=2e-4)


def test_zechlin_normalised_to_printed_Fps():
    for b in PAR["zechlin2016b"]["bands"]:
        dn = pp.zechlin_band(PAR, b["name"])
        assert dn.intensity() == pytest.approx(pp.central(b["Fps"]), rel=1e-10)
        assert dn.band == (b["Emin_GeV"], b["Emax_GeV"])


def test_drawn_N_above_matches_analytic():
    """N(>S) of a sample against the analytic integral of dN/dS, within Poisson error (fixed seed)."""
    dn = pp.manconi_mbpl(PAR)
    rng = np.random.default_rng(12345)
    omega = 0.5
    n = int(rng.poisson(dn.N_above(0.0) * omega))
    S = dn.sample(n, rng)
    for Sc in (1e-13, 1e-12, 1e-11, 1e-10, 1e-9):
        expect = dn.N_above(Sc) * omega
        got = int(np.sum(S > Sc))
        assert abs(got - expect) <= 4.0 * np.sqrt(max(expect, 1.0)), (Sc, got, expect)


def test_sample_respects_support_and_segments():
    dn = pp.zechlin_band(PAR, "z4")
    S = dn.sample(200000, np.random.default_rng(7))
    assert S.min() >= dn.Smin and S.max() <= dn.Smax
    # fraction above the first break against the analytic fraction
    sb1 = dn._seg[0][0]
    frac = dn.N_above(sb1) / dn.N_above(0.0)
    assert np.mean(S > sb1) == pytest.approx(frac, abs=5 * np.sqrt(frac / 200000) + 1e-6)


def test_band_integral_gamma2_analytic():
    # Gamma = 2: integral of E^-2 from E1 to E2 is 1/E1 - 1/E2
    assert pp.pl_band_integral(np.array([2.0]), 1.0, 10.0)[0] == pytest.approx(0.9, rel=1e-12)
    # flux in 10-100 GeV of a source with S = 1 in 1-10 GeV, Gamma = 2: (0.1 - 0.01) / 0.9 = 0.1
    assert pp.pl_flux_in_band(1.0, np.array([2.0]), (1.0, 10.0), (10.0, 100.0))[0] == pytest.approx(0.1)
    # Gamma = 1 branch (log)
    assert pp.pl_band_integral(np.array([1.0]), 1.0, np.e)[0] == pytest.approx(1.0)


def test_plec_against_pl_limit():
    # Ecut -> infinity, Gamma = 2: photon flux in 1-10 GeV with K = 1 at E0 = 1 GeV is 0.9
    f = pp.plec_band_flux(np.array([1.0]), np.array([2.0]), np.array([1e12]), 1.0, 10.0)[0]
    assert f == pytest.approx(0.9, rel=1e-4)
    e = pp.plec_energy_flux(np.array([1.0]), np.array([2.0]), np.array([1e12]), 1.0, 10.0)[0]
    assert e == pytest.approx(np.log(10.0), rel=1e-4)


def test_gamma_draw_clipped_and_seeded():
    rng = np.random.default_rng(1)
    G = pp.draw_gamma(50000, rng, 2.23, 0.30, (1.0, 3.5))
    assert G.min() >= 1.0 and G.max() <= 3.5
    assert G.mean() == pytest.approx(2.23, abs=0.01)
    a = pp.draw_model("zechlin", 3, PAR)
    b = pp.draw_model("zechlin", 3, PAR)
    assert np.array_equal(a.S_ref, b.S_ref) and np.array_equal(a.glon, b.glon)
    assert a.seed == (pp.BASE_SEED, pp.MODEL_ID["zechlin"], 3)


def test_isotropic_geometry_and_x10():
    a = pp.draw_model("zechlin", 0, PAR)
    assert np.all(np.abs(a.glon) <= 60) and np.all(np.abs(a.glat) <= 60)
    dn = pp.zechlin_band(PAR, "z4")
    expect = dn.N_above(0.0) * pp.box_solid_angle(60, 60)
    assert abs(a.n - expect) <= 5 * np.sqrt(expect)
    x = pp.draw_model("zechlin_x10", 0, PAR)
    assert x.n == pytest.approx(10 * expect, rel=5 / np.sqrt(10 * expect) + 1e-3)
    # sin(b) uniform: half the sources at |b| below asin(sin(60)/2)
    bmid = np.rad2deg(np.arcsin(np.sin(np.deg2rad(60)) / 2))
    assert np.mean(np.abs(a.glat) < bmid) == pytest.approx(0.5, abs=5 / np.sqrt(a.n))


def test_unresolved_flag_and_empty(tmp_path):
    p = pp.draw_model("manconi", 0, PAR)
    assert np.all(p.S_1_10[p.unresolved] < p.S_det)
    assert np.allclose(p.S_1_10, p.S_ref)          # Manconi is drawn in 1-10 GeV
    e = pp.empty_population(PAR)
    assert e.n == 0 and e.unresolved.size == 0
    p.save(tmp_path / "p.npz")
    q = pp.Population.load(tmp_path / "p.npz")
    assert np.array_equal(q.S_ref, p.S_ref) and q.seed == p.seed and q.kind == "pl"


def test_msp_population_geometry_and_cutoff():
    par = PAR
    rng = np.random.default_rng(3)
    g = pp._msp_draw_galaxy(20000, rng, par)
    # Sun at 8.5 kpc: the population is disc-like, concentrated at low |b|
    assert np.median(np.abs(g["glat"])) < 15.0
    assert np.all(g["Ecut"] > 0) and np.all(g["K"] > 0)
    norm = pp.msp_normalisation(par, n_cal=40000)
    assert norm["N_MSP"] > 0
    m = pp.draw_msp(np.random.default_rng(5), par=par, N_MSP=norm["N_MSP"])
    assert m.kind == "plec" and np.all(np.abs(m.glon) <= 60)
    # PLEC flux in 1-10 GeV equals the stored S_1_10
    f = m.flux_in_band(1.0, 10.0)
    assert np.allclose(f, m.S_1_10, rtol=1e-10)


def test_json_mirror_equals_yaml():
    mirror = pp.PARAMS.with_suffix(".json")
    assert mirror.exists(), "run: python3 robustness/point_sources/ps_population.py mirror"
    import json
    assert json.loads(mirror.read_text()) == PAR
