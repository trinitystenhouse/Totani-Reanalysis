"""Tests for a6_ring_profile.py (the scope note)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import a6_ring_profile as a6  # noqa: E402

CTR = 0.5 * (a6.EDGES[1:] + a6.EDGES[:-1])


@pytest.mark.parametrize("p_true", [1.6, 2.0, 2.8])
@pytest.mark.parametrize("offset", [True, False])
def test_scan_recovers_power(p_true, offset):
    """Noiseless rings A x rho^p l.o.s. (+ C when the offset is fitted) return p on the grid."""
    val = 3.0 * a6.los(CTR, p_true) / a6.los(CTR, p_true)[0] + (0.05 if offset else 0.0)
    err = 0.01 * np.ones_like(val)
    r = a6.scan_p(CTR, val, err, offset)
    assert abs(r["p"] - p_true) <= 0.021
    assert r["chi2nu_best"] < 1e-6
    if not offset:
        assert r["C_best"] == 0.0


def test_no_offset_fit_is_exact_least_squares():
    rng = np.random.default_rng(3)
    m = rng.random(12) + 0.1
    d = 2.5 * m + rng.normal(0, 0.01, 12)
    e = np.full(12, 0.01)
    A, c = a6.fit_amp(m, d, e)
    A_ref = np.linalg.lstsq((m / e)[:, None], d / e, rcond=None)[0][0]
    assert np.isclose(A, A_ref, rtol=1e-12)


def test_offset_fit_matches_published_function():
    m = a6.los(CTR, 2.0); d = 1e-4 * m - 0.01
    e = np.full(CTR.size, 1e-3)
    assert a6.fit(m, d, e, True) == a6.fit_amp_offset(m, d, e)
