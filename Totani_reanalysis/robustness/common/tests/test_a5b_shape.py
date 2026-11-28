"""Tests for the sphericity statistic in a5b_shape.py (the scope note Sec. 2)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import a5b_shape as A  # noqa: E402


def _weights(lo, hi):
    w = np.zeros(len(A.PSI_BINS) - 1)
    w[lo:hi] = 1.0
    return w


def test_shape_factor_flat_and_power():
    w = _weights(29, 31)  # psi 29.5 and 30.5
    assert np.allclose(A.shape_factor(w, 0.0), 1.0)
    want = 0.5 * ((29.5 / 30) ** 2 + (30.5 / 30) ** 2)
    assert np.allclose(A.shape_factor(w, 2.0), want)


def test_power_law_fit_recovers_truth():
    """Noise-free shells built from c0 (psi/30)^s give back (c0, s) to the grid step."""
    ws = [_weights(10, 20), _weights(20, 30), _weights(30, 45), _weights(45, 75)]
    c0, s = 1.2, 0.3
    C = np.array([[c0 * A.shape_factor(w, s)[0] for w in ws]])
    G = np.stack([A.shape_factor(w, A.S_GRID) for w in ws], axis=1)
    c0_hat, s_hat, chi2 = A.fit_power_law(C, G, np.diag([0.01] * 4))
    assert abs(s_hat[0] - s) <= 0.002 and abs(c0_hat[0] - c0) < 1e-3 and chi2[0] < 1e-6


def test_load_clean_drops_leading_junk(tmp_path):
    rng = np.random.default_rng(0)
    nstep, nw = 30, 4
    chain = rng.normal(1.0, 0.1, (nstep, nw, 2))
    lp = np.full((nstep, nw), -100.0)
    lp[:5, 1] = -1e13
    np.savez(tmp_path / "mcmc_results_k05.npz", labels=np.array(["a", "b"], dtype=object), chain=chain,
             logprob=lp, f_p16=np.zeros(2), f_p50=np.zeros(2), f_p84=np.zeros(2), loglike_ml=-100.0,
             Ectr_mev=20000.0)
    b = A.load_clean(tmp_path, 5)
    assert b["dropped_steps"] == 5 and b["chain"].shape == ((nstep - 5) * nw, 2)
