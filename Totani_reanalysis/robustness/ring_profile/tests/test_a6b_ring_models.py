"""Tests for a6b_ring_models.py (the scope note). The validation numbers are pinned."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import a6_ring_profile as a6  # noqa: E402
import a6b_ring_models as a6b  # noqa: E402

needs_data = pytest.mark.skipif(
    not (a6.COUNTS.exists() and (a6.FITDIR / "global_fit_k05.npz").exists()
         and (a6.TDIR / "mu_hardic_bulge_burst_l_psf_counts.fits").exists()),
    reason="counts, fig4 residual or hard-IC templates not present")


def test_candidate_map():
    assert a6b.INJ == {"inj6": "bulge_burst_l", "inj3": "bulge_burst_m", "cmb": "cmbonly_burst_m"}
    assert set(a6b.PUBLISHED) == set(a6b.CANDS)
    assert a6b.OWN["rho2"][0].name == "pixelwise_mcmc_results_fig6"
    assert a6b.OWN["rho25"][0].name == "pixelwise_mcmc_results_fig5"
    assert a6b.OWN["rho1"][0].name == "pixelwise_mcmc_results_fig7"
    assert a6b.OWN["iso"][0].name == "pixelwise_mcmc_results_fig4"


@pytest.fixture(scope="module")
def published_contest():
    sky = a6.Sky("p50")
    exc, m = a6.excess_fig4(sky, a6.BAND)
    ctr, v, e = a6.rings(exc, m, sky.L, sky.B)
    return a6b.contest(v, e, ctr, m, sky, a6.BAND)


@needs_data
@pytest.mark.parametrize("cand,expect", [("iso", 29.10), ("rho1", 15.22), ("rho2", 6.96),
                                         ("rho25", 4.93), ("inj6", 3.42), ("inj3", 8.41),
                                         ("cmb", 4.88)])
def test_validation_pinned(published_contest, cand, expect):
    """Version a reproduces the published chi2/nu (paper Sec. III B and III F)."""
    assert abs(published_contest[cand]["chi2nu_off"] - expect) < 0.006
    assert abs(published_contest[cand]["chi2nu_off"] - a6b.PUBLISHED[cand]) <= a6b.TOL


@needs_data
def test_validation_passes(published_contest):
    ok, _ = a6b.validate(published_contest)
    assert ok
    assert published_contest["rank_off"][0] == "inj6"


def test_contest_prefers_true_shape():
    """Noiseless rho^2 rings: rho^2 wins with chi2/nu ~ 0 and the p scan returns 2."""
    ctr = 0.5 * (a6.EDGES[1:] + a6.EDGES[:-1])
    val = 2.0 * a6.los(ctr, 2.0) / a6.los(ctr, 2.0)[0] + 0.03
    err = np.full(ctr.size, 0.01)
    out = a6b.contest(val, err, ctr, None, None, a6.BAND, cands=["iso", "rho1", "rho2", "rho25"])
    assert out["rank_off"][0] == "rho2"
    assert out["rho2"]["chi2nu_off"] < 1e-6
    assert abs(out["p_best_off"]["p"] - 2.0) <= 0.021
