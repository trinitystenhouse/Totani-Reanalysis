"""Synthetic tests for compare_ie_consistency.py (17 Nov 2026). No real template is read."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_ie_consistency as c  # noqa: E402

NB, NY, NX = 10, 24, 40


def _cube(seed=0, tilt=0.0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:NY, 0:NX]
    blob = np.exp(-(((xx - 20) / 6.0) ** 2 + ((yy - 12) / 4.0) ** 2))
    cube = np.empty((NB, NY, NX))
    for k in range(NB):
        cube[k] = (1.0 + 0.01 * rng.random((NY, NX))) * blob * 10.0 ** (-0.3 * k + tilt * k)
    return cube


ROI = np.ones((NY, NX), dtype=bool)
ROI[:, :3] = False


def test_identical_passes():
    a = _cube()
    r = c.compare(a, a.copy(), ROI, list(range(9)))
    assert r["pass"] and r["band_shape"]["tv"] == pytest.approx(0.0, abs=1e-12)
    assert r["band_total_ratio_abs"] == pytest.approx(1.0)


def test_overall_scale_is_not_a_failure_but_is_reported():
    a = _cube()
    r = c.compare(a, 3.0 * a, ROI, list(range(9)))
    assert r["pass"]
    assert r["band_total_ratio_abs"] == pytest.approx(3.0)
    assert r["per_bin"]["2"]["ratio_abs"] == pytest.approx(3.0)


def test_displaced_map_fails_shape():
    a = _cube()
    b = np.roll(a, 12, axis=2)
    r = c.compare(a, b, ROI, list(range(9)))
    assert not r["pass_shape_tv"] and not r["pass"]


def test_spectral_tilt_fails_spectrum_only():
    a = _cube()
    r = c.compare(a, _cube(tilt=0.15), ROI, list(range(9)))
    assert r["pass_shape_r"] and not r["pass_spectrum"]
    assert 0 in r["spectrum_failing_bins"] or 8 in r["spectrum_failing_bins"]


def test_only_listed_bins_are_judged():
    a = _cube()
    b = a.copy()
    b[9] *= 5.0          # a badly wrong bin outside the compared set must not matter
    assert c.compare(a, b, ROI, list(range(9)))["pass"]
    assert not c.compare(a, b, ROI, list(range(10)))["pass"]


def test_band_must_be_inside_compared_bins():
    a = _cube()
    with pytest.raises(ValueError):
        c.compare(a, a, ROI, [0, 1, 2, 3])


def test_shape_mismatch_and_empty_bins_raise():
    a = _cube()
    with pytest.raises(ValueError):
        c.compare(a, a[:5], ROI, [4, 5, 6])
    with pytest.raises(ValueError):
        c.compare(a, a, ROI, [])


def test_nan_pixels_are_zeroed_not_propagated():
    a = _cube()
    b = a.copy()
    b[5, 10, 10] = np.nan
    r = c.compare(a, b, ROI, list(range(9)))
    assert np.isfinite(r["band_shape"]["tv"])


def test_passed_bins_counts_from_bottom_without_gap():
    # fig6 step-test pattern (NOTES 32f): within 1% to k08, then 1.015 ...
    ratios = [1.001] * 9 + [1.015, 1.029, 1.060, 1.243]
    assert c.passed_bins(ratios) == list(range(9))
    assert c.passed_bins([1.0, 1.05, 1.0]) == [0]
    assert c.passed_bins([1.05]) == []


def test_parse_bins():
    assert c.parse_bins("0-3,5") == [0, 1, 2, 3, 5]
