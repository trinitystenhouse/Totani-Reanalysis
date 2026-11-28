"""Conversion maths of a8_cholis_templates.py (energy integral, grid mapping), no external maps."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import a8_cholis_templates as A  # noqa: E402

HAVE_COUNTS = A.COUNTS.exists()


def test_their_edges_match_readme_ratio():
    r = A.THEIR_EDGES_GEV[1:] / A.THEIR_EDGES_GEV[:-1]
    assert len(A.THEIR_CTR_GEV) == 38
    assert np.allclose(r, 1.2996566, rtol=2e-5)
    assert abs(A.THEIR_CTR_GEV[0] - 0.05) < 1e-4 and abs(A.THEIR_CTR_GEV[-1] - 814.008) < 0.01


def test_their_wcs_is_the_stated_convention():
    """Row i is b = -70 + 0.25 (i + 0.5), column j is l = -70 + 0.25 (j + 0.5)."""
    w = A.their_wcs()
    for i, j in ((0, 0), (0, 559), (279, 280), (559, 13)):
        l, b = w.pixel_to_world_values(j, i)
        l = (float(l) + 180) % 360 - 180
        assert abs(l - (-70 + 0.25 * (j + 0.5))) < 1e-9 and abs(float(b) - (-70 + 0.25 * (i + 0.5))) < 1e-9


@pytest.mark.parametrize("s", [0.0, 0.7, 2.3])
def test_bin_integral_of_a_power_law_is_exact(s):
    """E^2 dPhi/dE = A E^-s gives Phi = A (lo^-(1+s) - hi^-(1+s)) / (1+s) over [lo, hi]."""
    F = (3.0 * A.THEIR_CTR_GEV ** -s)[:, None]
    lo, hi = np.array([1.16187, 9.456, 626.33]), np.array([1.96244, 15.9715, 1057.9])
    got = A.integrate_bins(F, lo, hi)[:, 0]
    want = 3.0 * (lo ** -(1 + s) - hi ** -(1 + s)) / (1 + s)
    assert np.allclose(got, want, rtol=1e-10)


def test_zero_neighbour_is_finite_and_non_negative():
    F = np.ones((38, 3))
    F[20:, 1] = 0.0          # support ends inside the band
    F[:, 2] = 0.0
    phi = A.integrate_bins(F, np.array([5.0, 9.0, 30.0]), np.array([9.0, 12.0, 60.0]))
    assert np.all(np.isfinite(phi)) and phi.min() >= 0
    assert phi[2, 1] == 0 and np.all(phi[:, 2] == 0) and phi[0, 1] > 0


@pytest.mark.skipif(not HAVE_COUNTS, reason="counts cube not present")
def test_wcs_lookup_equals_flip_crop_repeat():
    """Through both WCSs, our grid takes their columns in reverse order (l increases with their
    column, decreases with ours), cropped to |l|, |b| <= 60, each pixel repeated 2 x 2."""
    w, ny, nx, *_ = A.our_grid()
    idx = A.regrid_index(w, ny, nx)
    X = np.random.default_rng(1).random((A.THEIR_N, A.THEIR_N))
    want = np.repeat(np.repeat(X[40:520, 40:520][:, ::-1], 2, axis=0), 2, axis=1)
    assert np.array_equal(A.to_our_grid(X, idx), want)


@pytest.mark.skipif(not HAVE_COUNTS, reason="counts cube not present")
def test_lookup_lands_in_the_right_place():
    """A single bright pixel of theirs at known (l, b) appears at that (l, b) in our WCS."""
    w, ny, nx, *_ = A.our_grid()
    idx = A.regrid_index(w, ny, nx)
    for lt, bt in ((30.125, -20.375), (-45.375, 50.125)):
        X = np.zeros((A.THEIR_N, A.THEIR_N))
        X[int(round((bt + 70) / 0.25 - 0.5)), int(round((lt + 70) / 0.25 - 0.5))] = 1.0
        Y = A.to_our_grid(X, idx)
        l, b = A.lonlat(w, ny, nx)
        assert Y.sum() == 4
        assert np.allclose(l[Y > 0].mean(), lt) and np.allclose(b[Y > 0].mean(), bt)


def _fake_run(d: Path, labels, centre, k, rng):
    d.mkdir(parents=True, exist_ok=True)
    nstep, nw = 40, 8
    chain = centre[None, None, :] + 0.02 * rng.standard_normal((nstep, nw, len(labels)))
    flat = chain.reshape(-1, len(labels))
    p16, p50, p84 = np.percentile(flat, [16, 50, 84], axis=0)
    np.savez(d / f"mcmc_results_k{k:02d}.npz", labels=np.array(labels, dtype=object), chain=chain,
             logprob=np.full((nstep, nw), -10.0), f_p16=p16, f_p50=p50, f_p84=p84, loglike_ml=-5.0,
             Ectr_mev=20757.0)


@pytest.mark.parametrize("offset,want", [(0.0, 0), (0.1, 2)])
def test_report_reads_no_data_unless_the_gate_passes(tmp_path, monkeypatch, offset, want):
    """Gate runs with the truth (pass) or 5 sigma off it (fail). On a fail the data summary must
    not be called and the exit code is 2."""
    rng = np.random.default_rng(0)
    for k, t in A.TRUTH.items():
        _fake_run(tmp_path / "r2_cholis_ii_asimov", [A.HALO], np.array([t + offset]), k, rng)
        _fake_run(tmp_path / "r2_cholis_iii_asimov", A.A5_LABELS, np.full(6, t), k, rng)
    called = []
    monkeypatch.setattr(A, "data_summary", lambda *a, **kw: called.append(1) or {})
    rc = A.main(["report", "--runs", str(tmp_path), "--out", str(tmp_path / "out.json")])
    assert rc == want
    assert bool(called) == (want == 0)
