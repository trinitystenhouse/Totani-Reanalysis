"""spectral_joint.py: spectral models, likelihood surfaces, the joint fit on synthetic per-bin likelihoods, config
generation, the submit script dry run, the criteria logic, and V2 pinned as a regression fixture.

Run from Totani_reanalysis/ with the conda env fermi:
    python -m pytest robustness/spectral_joint/tests -q
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import spectral_joint as S  # noqa: E402

ECTR = np.array([1.51, 2.55, 4.31, 7.28, 12.29, 20.76, 35.06, 59.22, 100.0, 168.9, 285.3, 481.9, 814.0])
RNG = np.random.default_rng(20261113)


# ----------------------------------------------------------------------------------------------- spectral models

def test_pulsar_units_and_limits():
    # E^2 dN/dE at E = 1 GeV is N exp(-1 / E_c), in the units of N
    assert S.pulsar_e2dnde(1.0, 3.0e-6, 1.0, 2.5) == pytest.approx(3.0e-6 * np.exp(-1 / 2.5))
    # alpha = 2 is flat in E^2 dN/dE below the cutoff
    E = np.array([0.01, 0.1, 1.0])
    assert S.pulsar_e2dnde(E, 1.0, 2.0, 1e12) == pytest.approx(np.ones(3), rel=1e-9)
    # E_c -> infinity gives the power law E^(2 - alpha)
    assert S.pulsar_e2dnde(10.0, 1.0, 0.9, 1e12) == pytest.approx(10.0 ** 1.1, rel=1e-9)
    # exponential suppression above the cutoff, linear in N
    assert S.pulsar_e2dnde(50.0, 1.0, 1.0, 2.5) < 1e-6 * S.pulsar_e2dnde(5.0, 1.0, 1.0, 2.5) * 50.0
    assert S.pulsar_e2dnde(7.0, 4.0, 1.3, 3.0) == pytest.approx(4.0 * S.pulsar_e2dnde(7.0, 1.0, 1.3, 3.0))


def test_inner_truth_normalisation_at_the_reference_bin():
    f_ref, E_ref = 0.036127, 2.5504
    N, a = S.inner_truth(ECTR, f_ref, E_ref)
    assert float(S.pulsar_e2dnde(E_ref, N, 1.0, 2.5)) == pytest.approx(f_ref * S.ISO, rel=1e-12)
    assert a.shape == ECTR.shape and np.all(a > 0)
    assert a[0] / a[2] == pytest.approx((ECTR[0] / ECTR[2]) * np.exp(-(ECTR[0] - ECTR[2]) / 2.5))   # alpha = 1


def test_bb_spectrum_is_the_wp4_pole_flux_and_linear_in_sigmav():
    W = S._wp4()
    E = ECTR[3:9]
    ref = W.pole_flux_ref(E, 700.0, lambda e, m: W.pppc_dnde(e, m, "bb"))
    assert S.bb_pole_e2dnde(E, 700.0) == pytest.approx(ref)
    assert S.bb_pole_e2dnde(E, 700.0, 3e-25) == pytest.approx(3.0 * ref)
    assert np.all(ref > 0)
    # the published linear 200-point grid, 9.95 GeV step
    g = S.mass_grid()
    assert g.size == 200 and g[0] == 20.0 and g[-1] == 2000.0 and np.allclose(np.diff(g), 1980 / 199)


# ----------------------------------------------------------------------------------------------- surfaces

def test_gaussian_surface_reproduces_a_known_2d_gaussian():
    from scipy.stats import multivariate_normal
    mu = np.array([2.0e-6, 3.0e-5])
    sd = np.array([4.0e-7, 2.0e-6])
    rho = -0.6
    cov = np.array([[sd[0] ** 2, rho * sd[0] * sd[1]], [rho * sd[0] * sd[1], sd[1] ** 2]])
    x = RNG.multivariate_normal(mu, cov, size=200000)
    s = S.Surface(x, k=5, E_GeV=20.76)
    assert s.mean == pytest.approx(mu, rel=2e-2, abs=0)
    assert s.std == pytest.approx(sd, rel=1e-2)
    assert s.cov[0, 1] / (s.std[0] * s.std[1]) == pytest.approx(rho, abs=5e-3)
    pts = mu + RNG.normal(size=(50, 2)) * sd
    mvn = multivariate_normal(mu, cov)
    want = mvn.logpdf(pts) - mvn.logpdf(mu)
    assert s.gauss(pts) == pytest.approx(want, rel=1e-2, abs=0.02)
    assert s.gauss(s.mean) == pytest.approx(0.0, abs=1e-12)
    # profile over h is the marginal in a, and h*(a) is the conditional mean
    a = mu[0] + 1.3 * sd[0]
    lp, hs = s.prof("gauss", a)
    assert lp == pytest.approx(-0.5 * 1.3 ** 2, abs=0.02)
    assert hs == pytest.approx(mu[1] + rho * sd[1] / sd[0] * (a - mu[0]), rel=2e-2)


def test_kde_agrees_with_the_gaussian_for_gaussian_samples_and_differs_for_skewed_ones():
    x = RNG.multivariate_normal([0.0, 0.0], [[1.0, 0.5], [0.5, 2.0]], size=40000)
    s = S.Surface(x, 1, 3.0)
    for pt in ([0.0, 0.0], [0.5, -0.5], [-1.0, 1.0]):
        assert abs(s.gauss(np.array(pt)) - s.kde(np.array(pt))) < 0.5
    sk = np.column_stack([RNG.gamma(2.0, 1.0, 60000), RNG.normal(size=60000)])   # strongly skewed in a
    t = S.Surface(sk, 2, 3.0)
    far = np.array([t.mean[0] + 3.5 * t.std[0], 0.0])
    assert abs(t.gauss(far) - t.kde(far)) > 0.5


def _dual_like_surface(n=30000, seed=11):
    """A correlated (a, h) surface shaped like a b0 dual bin (corr -0.85, a about 11 sigma below zero)."""
    rng = np.random.default_rng(seed)
    sd = np.array([2.1e-7, 1.5e-6])
    rho = -0.85
    cov = np.array([[sd[0] ** 2, rho * sd[0] * sd[1]], [rho * sd[0] * sd[1], sd[1] ** 2]])
    return S.Surface(rng.multivariate_normal([-2.34e-6, 2.69e-5], cov, n), 5, 20.76), sd, rho


def test_kde_likelihood_far_off_the_mean_is_finite_and_falls_with_no_floor():
    """Fix of 16 Nov 2026: off the KDE grid the 'kde' likelihood used to be a constant -60. A point 10 sigma off the
    mean must now score finite and strictly below a point 7 sigma off, in 2D and in 1D."""
    s, sd, rho = _dual_like_surface()
    m = s.mean
    for direction in (np.array([1.0, 0.0]), np.array([-1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0])):
        l7, l10, l15 = (float(s.kde(m + z * direction * s.std)) for z in (7.0, 10.0, 15.0))
        assert np.isfinite([l7, l10, l15]).all()
        assert l10 < l7 - 1.0 and l15 < l10 - 1.0                  # strictly lower, no flat floor
        # beyond the KDE the shape is the Gaussian one: along a ray the offset to the Gaussian is a constant
        g7, g10 = float(s.gauss(m + 7.0 * direction * s.std)), float(s.gauss(m + 10.0 * direction * s.std))
        assert (l10 - g10) == pytest.approx(l7 - g7, abs=1e-9)
        assert abs(l10 - g10) < 1.5                                  # anchored on a KDE that matches the Gaussian
    # a = 0 at about 11 sigma, the M0 point of a b0 bin
    assert float(s.kde(np.array([0.0, m[1]]))) < float(s.kde(np.array([m[0] / 2, m[1]])))
    # continuous across the anchor ellipse r = KDE_MATCH_R
    u = s.chol @ np.array([np.cos(0.7), np.sin(0.7)])
    R = s.KDE_MATCH_R
    assert float(s.kde(m + (R - 1e-6) * u)) == pytest.approx(float(s.kde(m + (R + 1e-6) * u)), abs=1e-4)
    # one dimension (the V2 surfaces)
    one = S.Surface(np.random.default_rng(3).normal(3e-5, 2e-6, size=(50000, 1)), 4, 12.3, names=("h",))
    v7, v10 = (float(one.kde(np.array([3e-5 + z * 2e-6]))) for z in (7.0, 10.0))
    assert np.isfinite([v7, v10]).all() and v10 < v7 - 1.0
    assert float(one.kde(np.array([3e-5 - 10 * 2e-6]))) < float(one.kde(np.array([3e-5 - 7 * 2e-6]))) - 1.0


def test_kde_profile_over_h_at_a_far_off_a_is_peaked_not_flat():
    """At a far-off a (the M0 point a = 0 in a b0 bin, about 11 sigma away) the likelihood must still depend on h,
    peaked near the conditional mean, and prof() must be the maximum over h of kde() and fall further out."""
    s, sd, rho = _dual_like_surface()
    a_far = 0.0
    h = s.mean[1] + np.linspace(-12.0, 12.0, 2401) * s.std[1]
    f = s.kde(np.column_stack([np.full_like(h, a_far), h]))
    assert np.all(np.isfinite(f))
    assert f.max() - f.min() > 10.0                                    # not flat in h
    assert np.sum(f >= f.max() - 1e-9) <= 2                            # a single peak, not a plateau
    h_cond = s.mean[1] + s.cov[0, 1] / s.cov[0, 0] * (a_far - s.mean[0])
    sd_cond = s.std[1] * np.sqrt(1.0 - rho ** 2)
    pa, hs = s.prof("kde", a_far)
    assert np.isfinite(pa) and abs(hs - h_cond) < 0.5 * sd_cond         # the halo follows the a-h correlation
    hb = s.mean[1] + np.linspace(-12.0, 12.0, 48001) * s.std[1]
    brute = float(s.kde(np.column_stack([np.full_like(hb, a_far), hb])).max())
    assert float(pa) == pytest.approx(brute, abs=2e-3)
    pg, _ = s.prof("gauss", a_far)
    assert abs(float(pa) - float(pg)) < 1.5                            # about -60 here, and not because of a floor
    # the profile keeps falling: further off is strictly worse, on both sides and beyond the profile table
    zs = np.array([-30.0, -15.0, -11.0, -8.0, 8.0, 11.0, 15.0, 30.0])
    p = s.prof("kde", s.mean[0] + zs * s.std[0])[0]
    assert np.all(np.isfinite(p))
    assert p[0] < p[1] < p[2] < p[3] and p[4] > p[5] > p[6] > p[7]
    # array and scalar calls agree
    assert float(s.prof("kde", np.array([a_far]))[0][0]) == pytest.approx(float(pa))


def test_acceptance_rule_chooses_kde_only_where_the_two_disagree():
    good = S.Surface(RNG.multivariate_normal([0, 0], np.eye(2), 40000), 0, 1.0)
    sk = np.column_stack([RNG.gamma(2.0, 1.0, 60000), RNG.normal(size=60000)])
    bad = S.Surface(sk, 1, 2.0)
    far = np.array([bad.mean[0] + 3.5 * bad.std[0], 0.0])
    methods, rec = S.decide_methods([good, bad], lambda m: {0: np.array([0.3, 0.2]), 1: far})
    assert methods == {0: "gauss", 1: "kde"} and rec["converged"]
    assert rec["per_bin"][0]["accepted_gauss"] and not rec["per_bin"][1]["accepted_gauss"]


# ----------------------------------------------------------------------------------------------- the joint fit

def synth_surfaces(a_true, h_true, rel_a=0.15, rel_h=0.06, rho=-0.5, shift=None, n=30000, floor_a=1.5e-7, floor_h=5e-7):
    """Per-bin Gaussian likelihood surfaces whose mean is the truth (Asimov) or the truth plus a shift in sigma units."""
    out = []
    for k, (a, h) in enumerate(zip(a_true, h_true)):
        sa, sh = max(abs(a) * rel_a, floor_a), max(abs(h) * rel_h, floor_h)
        cov = np.array([[sa ** 2, rho * sa * sh], [rho * sa * sh, sh ** 2]])
        z = RNG.normal(size=(n, 2))
        z -= z.mean(axis=0)
        z = z @ np.linalg.inv(np.linalg.cholesky(np.cov(z, rowvar=False))).T      # exactly identity covariance
        z = z @ np.linalg.cholesky(cov).T                                          # exactly the target covariance, mean zero
        sh_ = np.zeros(2) if shift is None else np.array(shift[k]) * np.array([sa, sh])
        out.append(S.Surface(z + np.array([a, h]) + sh_, k, ECTR[k], meta=dict(f_p50=[0, 0])))
    return out


@pytest.fixture(scope="module")
def truth():
    N, a = S.inner_truth(ECTR, 0.036127, 2.5504)
    h = np.array([-0.111, 0.055, 0.108, 0.311, 0.353, 0.397, 0.300, 0.264, 0.176, 0.159, 0.095, 0.040, 0.047]) * S.ISO
    return dict(N=N, a=a * S.ISO, h=h)


def test_joint_fit_recovers_injected_parameters_from_asimov_surfaces(truth):
    surfs = synth_surfaces(truth["a"], truth["h"])
    J = S.Joint(surfs)
    m1 = J.fit_m1()
    assert m1["alpha"] == pytest.approx(1.0, abs=2e-3)
    assert m1["Ec_GeV"] == pytest.approx(2.5, rel=5e-3)
    assert m1["N_e2dnde"] == pytest.approx(truth["N"], rel=5e-3)
    assert m1["h_e2dnde"] == pytest.approx(truth["h"], rel=2e-3)             # the halo is recovered in every bin
    # Asimov: every surface peaks at the truth, so M1 sits on the reference and M0 pays the inner component
    assert abs(m1["lnl"]) < 1e-3
    m0 = J.fit_m0()
    assert m0["lnl"] < -25.0
    assert 2 * (m1["lnl"] - m0["lnl"]) > 50.0


def test_profile_errors_bracket_the_truth_for_a_noisy_realisation(truth):
    shift = RNG.normal(size=(13, 2)) * 0.8
    surfs = synth_surfaces(truth["a"], truth["h"], shift=shift)
    J = S.Joint(surfs)
    m1 = J.fit_m1()
    err = J.errors_m1(m1)
    for name, val, tru in (("alpha", m1["alpha"], 1.0), ("Ec_GeV", m1["Ec_GeV"], 2.5), ("N", m1["N_e2dnde"], truth["N"])):
        p = S.pull(val, tru, err[name])
        assert p is not None and abs(p) < 3.5, (name, val, tru, err[name], p)
    he = J.halo_bin_error(m1, 5)
    assert he["lo"] is not None and he["hi"] is not None and he["lo"] > 0
    # an unconstrained-halo bin: the profile error is at least the conditional posterior width
    assert he["lo"] >= 0.5 * surfs[5].std[1]


def test_no_inner_component_gives_no_preference(truth):
    a0 = np.zeros(13)
    surfs = synth_surfaces(a0, truth["h"], rel_a=1.0, floor_a=3.0e-7)
    J = S.Joint(surfs)
    m1, m0 = J.fit_m1(), J.fit_m0()
    assert 2 * (m1["lnl"] - m0["lnl"]) < 1.0
    assert abs(m0["lnl"]) < 1e-6
    # halo with the inner component in stays within 10 per cent of M0 (R3 logic), by construction here
    band = [4, 5, 6]
    assert np.sum(m1["h_e2dnde"][band]) / np.sum(m0["h_e2dnde"][band]) == pytest.approx(1.0, abs=0.01)


def test_m2_recovers_a_bbar_halo_and_the_inner_component(truth):
    grid = S.mass_grid()
    m_true = float(grid[58])
    sv_true = 9.0e-25
    h = S.bb_pole_e2dnde(ECTR, m_true, sv_true)
    surfs = synth_surfaces(truth["a"], h)
    J = S.Joint(surfs)
    res = J.fit_m2(masses=grid[54:63], m1=J.fit_m1())
    assert res["m_GeV"] == pytest.approx(m_true)
    assert res["sigmav"] == pytest.approx(sv_true, rel=1e-3)
    assert float(np.exp(res["sol"]["theta"][2])) == pytest.approx(2.5, rel=1e-2)
    off = J.fit_m2(masses=grid[54:63], inner_off=True)
    assert off["lnl"] < res["lnl"] - 25.0                     # the inner component is wanted when it is injected


def _legacy_m2_nll(J, masses, m1):
    """The pre-16 Nov fit_m2 start set (M1 best fit and two fixed starts per mass), kept here only to show that the
    regression fixtures below catch the defect."""
    mu_h = np.array([J.surfs[k].mean[-1] for k in J.idx])
    var_h = np.array([J.surfs[k].cov[-1, -1] for k in J.idx])
    out = []
    for m in masses:
        t = S.bb_pole_e2dnde(J.E, m)
        n0 = max(float(np.sum(mu_h * t / var_h) / np.sum(t ** 2 / var_h)), 1e-6)
        b = J.BOUNDS_M1 + [(0.0, 50.0 * n0 + 1.0)]
        out.append(min(S._lbfgs(lambda p: -J.lnl_m2(p, t), np.array(s0, float), b)[1]
                       for s0 in (np.r_[m1["theta"], n0], [0.01, 1.0, np.log(2.5), n0], [1.0, 1.5, np.log(10.0), n0])))
    return np.array(out)


def _assert_neighbour_consistent(J, res):
    """No mass can be improved by starting from a neighbouring mass's solution (the property the fix guarantees)."""
    for i, m in enumerate(res["masses"]):
        t = S.bb_pole_e2dnde(J.E, m)
        mu_h = np.array([J.surfs[k].mean[-1] for k in J.idx])
        var_h = np.array([J.surfs[k].cov[-1, -1] for k in J.idx])
        n0 = max(float(np.sum(mu_h * t / var_h) / np.sum(t ** 2 / var_h)), 1e-6)
        b = J.BOUNDS_M1 + [(0.0, 50.0 * n0 + 1.0)]
        for j in (i - 1, i + 1):
            if 0 <= j < len(res["masses"]):
                s = res["sols"][j]
                f = J._fit_m2_at(t, b, np.r_[s["theta"], s["n_h"]])[1]
                assert f >= res["nll"][i] - 1e-6, (m, f, res["nll"][i])


def test_m2_scan_escapes_the_local_minimum_that_three_starts_fell_into(monkeypatch):
    """fit_m2 fix (16 Nov 2026): a synthetic b5-like case (inner positive at low energy and negative at 7-60 GeV,
    corr -0.95) on which the old three-start scan sits 30 in lnL above the optimum at 418 GeV. The fixed scan must
    reach it and be consistent with its neighbours."""
    rng = np.random.default_rng(101)
    monkeypatch.setattr(sys.modules[__name__], "RNG", rng)
    grid = S.mass_grid()
    N, a = S.inner_truth(ECTR, 0.036127, 2.5504)
    a_true = (a * S.ISO).copy()
    a_true[3:8] = -np.array([0.6, 0.8, 0.8, 0.5, 0.3]) * 1e-5 * rng.uniform(0.5, 1.5)
    h = S.bb_pole_e2dnde(ECTR, float(grid[rng.integers(40, 120)]), 8e-25)
    surfs = synth_surfaces(a_true, h, rel_a=0.2, rel_h=0.15, rho=-0.95, floor_a=1e-6, floor_h=3e-6, n=4000)
    J = S.Joint(surfs)
    m1 = J.fit_m1()
    ms = grid[40:60:4]
    new = J.fit_m2(masses=ms, m1=m1)
    old = _legacy_m2_nll(J, ms, m1)
    assert new["converged"]
    assert np.all(new["nll"] <= old + 1e-6)                    # never worse than the old start set
    assert float(np.max(old - new["nll"])) > 5.0              # and the fixture does exercise the defect
    _assert_neighbour_consistent(J, new)


def test_m2_b5_profile_is_smooth_and_neighbour_consistent_on_the_real_chains():
    """fit_m2 fix on the real |b| >= 5 dual chains, over 806-1194 GeV (the old scan jumped by 110 in 2 Delta lnL
    between 985 and 1005 GeV). Tolerance fixed before the production rerun: no neighbour warm start improves any mass,
    and the second difference of 2 Delta lnL between neighbouring grid masses is at most 5 (the scratch multistart
    rescan of 16 Nov gave 3.9 over the whole b5 grid)."""
    run_dir = S.runs_dir(S.run_name("b5", "dual"))
    fitp = HERE / "FIT_b5.json"
    if not (run_dir / "mcmc_results_k00.npz").exists() or not fitp.exists():
        pytest.skip("b5 dual chains or FIT_b5.json not present (set HALO_LOCAL_DATA so that rpaths finds the r2cache)")
    surfs, _ = S.load_surfaces(run_dir, (S.HALO25, S.HALO2))
    J = S.Joint(surfs)
    J.set_methods({int(k): v for k, v in json.loads(fitp.read_text())["methods"].items()})
    m1 = J.fit_m1()
    ms = S.mass_grid()[79:120]
    new = J.fit_m2(masses=ms, m1=m1)
    assert new["converged"]
    d = 2.0 * (new["nll"] - new["nll"].min())
    assert float(np.max(np.abs(np.diff(d, 2)))) <= 5.0
    old = _legacy_m2_nll(J, ms, m1)
    assert float(np.max(old - new["nll"])) > 5.0              # the old start set fails here
    _assert_neighbour_consistent(J, new)


def test_m2_profile_in_fit_jsons_is_smooth():
    """The stored production M2 profiles (fit_roi writes them since the fit_m2 fix): at b5 the second difference of
    2 Delta lnL between neighbouring grid masses is at most 5 (tolerance fixed before the rerun). b0 is checked for
    being written and converged only, because its profile is steep below 100 GeV."""
    for roi in ("b0", "b5"):
        p = HERE / f"FIT_{roi}.json"
        if not p.exists():
            pytest.skip(f"FIT_{roi}.json not present")
        m2 = json.loads(p.read_text()).get("M2") or {}
        if "profile" not in m2:
            pytest.skip(f"FIT_{roi}.json predates the fit_m2 fix")
        assert m2["scan_converged"] is True
        if roi == "b5":
            d = np.array(m2["profile"]["two_dlnl"], float)
            assert float(np.max(np.abs(np.diff(d, 2)))) <= 5.0


def test_v2_machinery_on_a_synthetic_one_dimensional_surface():
    grid = S.mass_grid()
    m_true, sv_true = float(grid[70]), 1.0e-24
    h = S.bb_pole_e2dnde(ECTR, m_true, sv_true)
    surfs = []
    for k in range(13):
        sd = max(0.1 * h[k], 5e-7)
        x = RNG.normal(size=(20000, 1))
        x = (x - x.mean()) / x.std() * sd + h[k]
        surfs.append(S.Surface(x, k, ECTR[k], names=("h",), meta=dict(f_p50=[1.0])))
    J = S.Joint(surfs)
    f = J.fit_m2(masses=grid[60:80], inner_off=True)
    assert f["m_GeV"] == pytest.approx(m_true) and f["sigmav"] == pytest.approx(sv_true, rel=1e-3)
    assert -2 * f["lnl"] < 1e-3


# ----------------------------------------------------------------------------------------------- criteria and gates

def _fake_fit(two_dlnl, alpha, ec, ea=(0.2, 0.2), ee=(0.5, 0.5), ratio=1.0):
    return dict(two_dlnl_M1_over_M0=two_dlnl, two_dlnl_ref_minus_M1=12.0, halo_band_ratio_M1_over_M0=ratio,
                M0=dict(lnl=-40.0), M1=dict(alpha=alpha, Ec_GeV=ec, errors=dict(alpha=dict(lo=ea[0], hi=ea[1]),
                                                                            Ec_GeV=dict(lo=ee[0], hi=ee[1]))))


def test_criteria_r1_to_r4_exactly_as_written():
    ok = S.evaluate_criteria(_fake_fit(25.0, 0.95, 2.5), _fake_fit(18.0, 1.05, 2.9))
    assert ok["R1"]["passed"] is True                                  # exactly 25 passes (>= 25)
    assert ok["R2"]["passed"] is True and ok["R3"]["b0"]["passed"] is True
    low = S.evaluate_criteria(_fake_fit(24.99, 0.95, 2.5), _fake_fit(18.0, 0.95, 2.5))
    assert low["R1"]["passed"] is False and low["R1"]["verdict"] == "not required"
    unstable = S.evaluate_criteria(_fake_fit(60.0, 0.5, 2.5), _fake_fit(30.0, 1.5, 2.5))
    assert unstable["R1"]["passed"] and unstable["R2"]["passed"] is False and "cut-dependent" in unstable["R2"]["verdict"]
    deg = S.evaluate_criteria(_fake_fit(60.0, 1.0, 2.5, ratio=0.89), _fake_fit(30.0, 1.0, 2.5, ratio=1.10))
    assert deg["R3"]["b0"]["passed"] is False and "degenerate" in deg["R3"]["b0"]["verdict"]
    assert deg["R3"]["b5"]["passed"] is True                           # |1.10 - 1| = 0.10 is within 10 per cent
    assert ok["R4"]["b0"]["two_dlnl_reference_minus_M1"] == 12.0 and "threshold" in ok["R4"]["b0"]["note"]


def test_combined_sigma_uses_the_error_facing_the_other_value():
    # |b0 - b5| = 0.6. b0 is above b5, so b0 contributes its LOWER error and b5 its UPPER error: hypot(0.5, 0.5) = 0.71
    assert S._combined_ok(1.0, dict(lo=0.5, hi=0.01), 0.4, dict(lo=0.01, hi=0.5)) is True
    # the same errors on the wrong sides give hypot(0.01, 0.01) and fail
    assert S._combined_ok(1.0, dict(lo=0.01, hi=0.5), 0.4, dict(lo=0.5, hi=0.01)) is False
    assert S._combined_ok(None, None, 0.4, dict(lo=1, hi=1)) is None


def test_report_refuses_to_read_results_before_both_gates_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "HERE", tmp_path)
    (tmp_path / "V2.json").write_text(json.dumps({"pass": True}))
    S.cmd_report(None)
    out = json.loads((tmp_path / "SPECTRAL_JOINT.json").read_text())
    assert "not evaluated" in out["R1_R4"] and out["V1"] is None and out["V2"]["passed"] is True
    assert "R1" not in out


def test_v1_pull_logic_and_evaluation(truth):
    surfs = synth_surfaces(truth["a"], truth["h"])
    J = S.Joint(surfs)
    m1 = J.fit_m1()
    err = J.errors_m1(m1)
    fit = dict(bins=list(range(13)), E_GeV=ECTR, M1=dict(N_e2dnde=m1["N_e2dnde"], alpha=m1["alpha"], Ec_GeV=m1["Ec_GeV"],
                                                         errors=err, h_e2dnde=m1["h_e2dnde"],
                                                         h_errors=[dict(lo=1.0, hi=1.0)] * 13))
    tr = dict(N_pole_e2dnde=truth["N"], alpha=1.0, Ec_GeV=2.5, h_true_e2dnde=truth["h"])
    v1 = S.evaluate_v1(fit, tr)
    assert v1["pass"] is True and all(h["ok"] for h in v1["halo"])
    tr_bad = dict(tr, alpha=1.0 + 5 * (err["alpha"]["hi"] or 0.2))
    assert S.evaluate_v1(fit, tr_bad)["pass"] is False


def test_crossing_finds_the_delta_chi2_equal_one_points_of_a_parabola():
    f = lambda x: 0.5 * ((x - 3.0) / 0.7) ** 2
    r = S._crossing(f, 3.0, 0.0, -10.0, 10.0)
    assert r["lo"] == pytest.approx(0.7, rel=1e-4) and r["hi"] == pytest.approx(0.7, rel=1e-4)
    r = S._crossing(f, 3.0, 0.0, 2.9, 3.4)        # both limits inside the interval: crossing not reached
    assert r["hi"] is None and r["at_upper"] is True


# ----------------------------------------------------------------------------------------------- configs

def test_pixelwise_configs_labels_negative_keys_roi_and_mcmc_dir():
    base = json.loads((HERE.parents[1] / "mcmc" / "configs" / "base_pixelwise.json").read_text())
    assert base["pixelwise"] is True                                   # base_pixelwise.json is used unchanged
    for roi, (inc, cut) in {"b0": (True, 0.0), "b5": (False, 5.0)}.items():
        for fit in S.FITS:
            c = S.pixelwise_config(roi, fit)
            run = f"r2_spj_{roi}_{fit}"
            assert c["base_config"] == "base_pixelwise.json"
            assert c["mcmc_dir"] == f"../pixelwise_r2/{run}" and c["init_from_dir"] == f"../global_systematics/{run}"
            assert c["include_disk"] is inc and c["disk_cut"] == cut and c["roi_lat"] == 60.0
            nfw = [l for l in c["labels"] if l.startswith("nfw_")]
            assert nfw == {"dual": [S.HALO25, S.HALO2], "rho2": [S.HALO2], "rho2p5": [S.HALO25], "nohalo": []}[fit]
            assert c["labels"][:6] == S.FG_PSF and c["labels"][-2:] == ["fb_pos", "fb_neg"]
            assert c["negative_keys"] == (["fb_neg"] if fit == "nohalo" else ["nfw", "fb_neg"])
            assert "counts" not in c
    m = S.pixelwise_config("b0", "dual", mock=True)
    assert m["mcmc_dir"] == "../pixelwise_r2/r2_spj_mock_b0_dual" and m["counts"].endswith("spj_asimov_b0_counts.fits")


def test_foreground_labels_match_the_baseline_diskcut_config():
    p = Path(os.environ.get("HALO_LOCAL_DATA", "local_data")) / "cluster_run_tree/Totani_reanalysis/mcmc/configs/diskcut_baseline_rho2_bcut1_rho2.json"
    if not p.exists():
        pytest.skip("staging mirror not present")
    ref = json.loads(p.read_text())
    c = S.pixelwise_config("b5", "rho2")
    assert c["labels"] == ref["labels"] and c["negative_keys"] == ref["negative_keys"] and c["base_config"] == ref["base_config"]
    assert [k for k in ref if k not in ("_comment", "name", "mcmc_dir", "init_from_dir", "disk_cut")] == \
           [k for k in c if k not in ("_comment", "name", "mcmc_dir", "init_from_dir", "disk_cut")]


def test_seed_configs_are_twins_of_the_dual_template():
    tmpl = json.loads((HERE.parents[1] / "mcmc" / "configs" / "gce_global_nfw25_nfw2_w_disk.json").read_text())
    d = S.seed_config("b0", "dual", template=tmpl)
    assert d["labels"] == tmpl["labels"] and d["include_disk"] is True and d["base_config"] == tmpl["base_config"]
    assert d["global_dir"] == "../global_systematics/r2_spj_b0_dual"
    t5 = S.seed_config("b5", "rho2", template=tmpl)
    assert t5["include_disk"] is False and t5["disk_cut"] == 5.0 and t5["negative_keys"] == ["nfw", "fb_neg"]
    assert [l for l in t5["labels"] if l.startswith("nfw_")] == [S.HALO2[:-4]]
    assert S.seed_config("b5", "nohalo", template=tmpl)["negative_keys"] == ["fb_neg"]
    assert S.seed_config("b0", "dual", mock=True, template=tmpl)["counts"].endswith("spj_asimov_b0_counts.fits")


def test_manifest_has_117_tasks_mock_first_and_every_bin():
    rows = S.manifest_rows()
    assert len(rows) == 117 and all(r[2] == "r2_spj_mock_b0_dual" for r in rows[:13])
    runs = {}
    for c, k, r in rows:
        runs.setdefault(r, []).append(k)
    assert len(runs) == 9 and all(v == list(range(13)) for v in runs.values())
    assert all(c == f"Totani_reanalysis/mcmc/configs/{r}.json" for c, k, r in rows)


def test_cluster_generator_writes_the_same_configs_as_spectral_joint(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("make_spj", HERE / "jobs" / "make_spectral_joint.py")
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "jobs").mkdir()
    assert mk.main() == 0
    for roi, fit, mock in S.all_runs():
        run = S.run_name(roi, fit, mock)
        got = json.loads((tmp_path / "Totani_reanalysis/mcmc/configs" / f"{run}.json").read_text())
        assert got == S.pixelwise_config(roi, fit, mock)
    assert (tmp_path / "jobs/r2_manifest_SPJ.tsv").read_text() == S.manifest_text()


def test_committed_manifest_matches_the_generator():
    assert (HERE / "r2_manifest_SPJ.tsv").read_text() == S.manifest_text()


def test_submit_script_dry_run_with_stand_in_qsub():
    mirror = Path(os.environ.get("HALO_LOCAL_DATA", "local_data")) / "cluster_run_tree"
    if not (mirror / "jobs" / "submit_spectral_joint.sh").exists():
        pytest.skip("staging mirror not present")
    r = subprocess.run(["bash", str(HERE / "jobs" / "dryrun_submit.sh"), str(mirror).replace(" ", "\\ ")],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "FAIL" not in r.stdout
    # the repo copies of the job scripts are the ones staged
    for f in ("make_spectral_joint.py", "submit_spectral_joint.sh"):
        assert (HERE / "jobs" / f).read_text() == (mirror / "jobs" / f).read_text()


# ----------------------------------------------------------------------------------------------- V2 regression fixture

# sigma v re-pinned 16 Nov 2026 for the unit-factor fix (NOTES sec. 38): pre-fix 9.6476e-25 times K = 1.010863
V2_PIN = dict(m_GeV=706.5327, sigmav=9.7524e-25, bins=list(range(1, 13)), ndof=11)


def test_v2_published_pixelwise_rho2_chains_pinned():
    """V2 (SCOPE Sec. 5): the b-bbar halo fit to the published pixelwise rho^2 chains with the inner component off must
    give m within one 9.95 GeV grid step of 716.48 GeV and sigma v within 5 per cent of 9.8678e-25 (9.7617e-25 before
    the 16 Nov 2026 unit-factor fix, NOTES sec. 38). It passes at the
    boundary: the best grid point is the one adjacent to the published one. Pinned so that nothing drifts silently."""
    import halo_spectrum as HS
    try:
        HS.run_dir("fig6")
    except FileNotFoundError:
        pytest.skip("published fig6 chains not present")
    res = S.run_v2("fig6")
    r, c = res["result"], res["criteria"]
    assert res["pass"] is True
    assert c["m_within_one_grid_step"]["ok"] and c["sigmav_within_5pc"]["ok"]
    assert c["m_within_one_grid_step"]["diff_in_grid_steps"] <= 1.0 + 1e-9
    assert abs(r["sigmav_cm3s"] / 9.8678e-25 - 1.0) < 0.05
    assert r["m_GeV"] == pytest.approx(V2_PIN["m_GeV"], abs=1e-3)
    assert r["sigmav_cm3s"] == pytest.approx(V2_PIN["sigmav"], rel=2e-3)
    assert res["bins_used"] == V2_PIN["bins"] and res["ndof"] == V2_PIN["ndof"]
    assert r["chi2"] == pytest.approx(78.4, abs=0.6)
    # the published-convention code reproduces the published scan bit for bit
    xc = res["cross_check_published_convention"]
    assert xc["m_GeV"] == pytest.approx(716.4824, abs=1e-3) and xc["sigmav_cm3s"] == pytest.approx(9.8678e-25, rel=1e-4)


def test_v2_json_on_disk_agrees_with_the_pin():
    p = HERE / "V2.json"
    if not p.exists():
        pytest.skip("V2.json not written yet")
    v = json.loads(p.read_text())
    assert v["pass"] is True and v["result"]["m_GeV"] == pytest.approx(V2_PIN["m_GeV"], abs=1e-3)
    assert v["result"]["sigmav_cm3s"] == pytest.approx(V2_PIN["sigmav"], rel=2e-3)


# ----------------------------------------------------------------------------------------------- chain files

def test_load_surfaces_reads_stage1_style_chains_with_burn_in_and_physical_units(tmp_path):
    rng = np.random.default_rng(7)
    steps, nw = 400, 64
    for k in (0, 1):
        ch = rng.normal(size=(steps, nw, 4)) * 1e-7 + 1e-6
        mean_a, mean_h = 0.04 + 0.01 * k, 0.30
        ch[:, :, 0] = rng.normal(mean_a, 0.006, size=(steps, nw))
        ch[:, :, 1] = rng.normal(mean_h, 0.02, size=(steps, nw))
        ch[:60, :, 0] += 5.0                                          # a burn-in transient the detector must remove
        lp = -0.5 * rng.chisquare(4, size=(steps, nw))
        lp[:60] -= 400.0
        np.savez(tmp_path / f"mcmc_results_k{k:02d}.npz", labels=np.array([S.HALO25, S.HALO2, "fb_pos", "fb_neg"]),
                 chain=ch, logprob=lp, iso_target_e2=np.array(1e-4), Ectr_mev=np.array(ECTR[k] * 1e3),
                 f_p50=np.array([mean_a, mean_h, 0.0, 0.0]), loglike_ml=np.array(-1.5))
    surfs, _ = S.load_surfaces(tmp_path, (S.HALO25, S.HALO2), bins=[0, 1])
    assert surfs[2] is None and surfs[0].d == 2
    s = surfs[1]
    assert s.meta["n_discard"] >= 60 and s.E == pytest.approx(ECTR[1])
    assert s.mean == pytest.approx(np.array([0.05, 0.30]) * 1e-4, rel=2e-2)       # coefficient x iso_target_e2
    assert s.std == pytest.approx(np.array([0.006, 0.02]) * 1e-4, rel=5e-2)
    with pytest.raises(FileNotFoundError):
        S.load_surfaces(tmp_path, (S.HALO25, S.HALO2), bins=[0, 5])
    one, _ = S.load_surfaces(tmp_path, (S.HALO2,), bins=[0])
    assert one[0].d == 1 and one[0].mean[0] == pytest.approx(0.30e-4, rel=2e-2)
