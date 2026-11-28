"""Tests for a7_cholis.py (the scope note)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import a7_cholis as a7  # noqa: E402


def test_los_matches_ring_profile_model():
    """Our l.o.s. integral with the fig6 halo parameters has the shape of the ring-profile model."""
    # Totani_reanalysis/morphology (robustness/ moved one level down in 9e2a313, this path did not follow)
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "morphology"))
    from plot_angular_profile_vs_models import nfw_los
    psi = np.array([12.0, 20.0, 30.0, 45.0, 60.0])
    ours = a7.los(psi, 1.0, 21.0, 8.0, smax=402.0)
    ref = np.array([nfw_los(p, 2.0, ns=200000) for p in psi])
    r = ours / ref
    assert np.allclose(r / r[0], 1.0, rtol=2e-3)


def test_geometry_gate_pins():
    """a-e reproduce their ratios, f-h do not (scope deviation of 2026-10-21)."""
    g = a7.geometry_check()
    assert g["pass_a_e"] and not g["pass"]
    want = {"g1.0_a/b": 0.981, "g1.0_a/c": 1.462, "g1.0_a/d": 2.019, "g1.0_a/e": 2.597,
            "g1.0_f/g": 2.241, "g1.0_f/h": 4.222}
    for k, v in want.items():
        assert abs(g["ratios"][k]["got"] - v) < 2e-3


def test_split_normal_percentiles():
    rng = np.random.default_rng(1)
    x = a7.split_normal(0.8, 1.0, 1.5, 400000, rng)
    assert np.allclose(np.percentile(x, [16, 50, 84]), [0.8, 1.0, 1.5], atol=4e-3)


@pytest.fixture(scope="module")
def sky():
    if not a7.DNDE.exists():
        pytest.skip("fig6 rho^2 template not present")
    return a7.template_sky()


@pytest.mark.parametrize("split", ["A1", "A5"])
def test_piece_weights_tile_each_roi(sky, split):
    """The pieces tile the sky, so their weights in each ROI sum to the template in that ROI."""
    I, co, wsa = sky
    _, rois, W = a7.piece_weights(split, I, co, wsa)
    for j, r in enumerate(rois):
        tot = float((I * wsa)[a7.roi_mask(r, co["absb"], co["absl"])].sum())
        assert np.isclose(W[:, j].sum(), tot, rtol=1e-6)


def test_uniform_coefficients_give_unit_ratio(sky):
    """Equal piece coefficients (one rho^2 halo) give c_d / c_c = 1 exactly."""
    I, co, wsa = sky
    _, rois, W = a7.piece_weights("A5", I, co, wsa)
    c = np.full(W.shape[0], 0.4)
    cX = {r: c @ W[:, j] / W[:, j].sum() for j, r in enumerate(rois)}
    assert np.isclose(cX["d"] / cX["c"], 1.0, rtol=1e-12)


def test_closure_on_asimov(sky):
    if not (a7.RUNS / "r2_split_asimov").exists():
        pytest.skip("r2cache Asimov chains not present")
    assert a7.closure_check(*sky)["pass"]
