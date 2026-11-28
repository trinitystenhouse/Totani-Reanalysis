"""Tests of the Cholis penalty conversion and of the linear prior in mcmc_helper. No data files."""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "mcmc"))
import cholis_penalties as cp  # noqa: E402
import cholis_mask as cm  # noqa: E402


def test_tables_load_and_units():
    t = cp.load_tables()
    b = t["bubbles"]
    # first Bubbles row: E2F 1.85e-7 flat over 0.10-0.14 GeV
    assert b["I"][0] == pytest.approx(1.85e-7 * (1 / 0.10 - 1 / 0.14))
    assert len(b["I"]) == 25 and len(t["isotropic"]["I"]) == 25
    assert np.all(t["isotropic"]["stat_hi"] >= t["isotropic"]["stat_lo"])


def test_to_bin_identity_and_split():
    t = cp.load_tables()["isotropic"]
    I, lo, hi = cp.to_bin(t, 1.1, 1.6)                       # exactly one band
    assert (I, lo, hi) == pytest.approx((1.1e-7, 0.1e-7, 0.1e-7))
    I2, _, _ = cp.to_bin(t, 1.1, 2.3)                        # two whole bands add
    assert I2 == pytest.approx(1.1e-7 + 6.0e-8)
    Ih, _, _ = cp.to_bin(t, 1.1, 1.6 ** 0.5 * 1.1 ** 0.5)    # part of a band, E^-2 weighting
    a, b = 1.1, (1.6 * 1.1) ** 0.5
    assert Ih == pytest.approx(1.1e-7 * (1 / a - 1 / b) / (1 / 1.1 - 1 / 1.6))
    assert cp.to_bin(t, 400.0, 700.0) is None                 # beyond the table: no penalty


def test_bubbles_errors_combine():
    t = cp.load_tables()["bubbles"]
    I, lo, hi = cp.to_bin(t, 1.13, 1.60)
    k = 1e-7 * (1 / 1.13 - 1 / 1.60)
    assert I == pytest.approx(4.53 * k)
    assert hi == pytest.approx(np.hypot(7.49 - 4.53, 0.17) * k)
    assert lo == pytest.approx(np.hypot(4.53 - 3.99, 0.17) * k)


def test_linear_prior_in_helper():
    import mcmc_helper as mh
    obj = mh._LogProbCallable.__new__(mh._LogProbCallable)
    obj.labels_l = ["iso", "x"]
    obj.f_init = np.ones(2)
    obj.iso_prior_sigma_dex = None
    obj.nonstable_prior_sigma_dex = None
    obj.component_priors = {"iso": {"kind": "linear", "center": 2.0, "sigma_lo": 0.5, "sigma_hi": 1.0}}
    assert obj.logprior_gaussian(np.array([2.0, 0.0])) == pytest.approx(0.0)
    assert obj.logprior_gaussian(np.array([3.0, 0.0])) == pytest.approx(-0.5)
    assert obj.logprior_gaussian(np.array([1.5, 0.0])) == pytest.approx(-0.5)


def test_mask_radii_table():
    r = cm.radii_for(np.array([1.5, 4.3, 20.8, 99.0, 800.0]))
    assert [x[0] for x in r] == [6, 10, 12, 14, 15]
    assert r[2][1:] == (0.060, 0.200)
    with pytest.raises(ValueError):
        cm.radii_for(np.array([0.2]))
