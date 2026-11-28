"""Tests for inject_population.py (the scope note Sec. 5, the scope note Sec. 5 and 9)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import inject_population as ip  # noqa: E402
import ps_population as pp  # noqa: E402

needs_data = pytest.mark.skipif(not (ip.COUNTS.exists() and ip.EXPO.exists()),
                                reason="counts cube or exposure not present")


@pytest.fixture(scope="module")
def geom():
    return ip.Geometry()


def _single(glon, glat, S110=1e-9, G=2.0):
    a = np.array
    return pp.Population("zechlin", (0, 0, 0), a([glon]), a([glat]), "pl", (1.0, 10.0), a([S110]),
                         a([G]), a([S110]), S_det=1e-6)


@needs_data
@pytest.mark.parametrize("k", [2, 5, 9])
def test_single_source_counts_recovered_after_folding(geom, k):
    pop = _single(20.0, 35.0)
    src = ip.source_counts_cube(pop, geom, bins=[k])[k]
    iy, ix, ok = geom.pixels(pop.glon, pop.glat)
    assert ok[0]
    expect = pp.pl_flux_in_band(1e-9, np.array([2.0]), (1.0, 10.0),
                                (geom.Emin_GeV[k], geom.Emax_GeV[k]))[0] * geom.expo[k][iy[0], ix[0]]
    assert src.sum() == pytest.approx(expect, rel=0.01)
    # the kernel spreads the counts: the peak pixel holds less than the total
    assert src.max() < src.sum()
    # centroid at the source pixel
    yy, xx = np.indices(src.shape)
    assert (src * yy).sum() / src.sum() == pytest.approx(iy[0], abs=0.05)
    assert (src * xx).sum() / src.sum() == pytest.approx(ix[0], abs=0.05)


@needs_data
def test_unfolded_counts_exact(geom):
    pop = _single(-10.0, -25.0, S110=3e-10, G=2.5)
    k = 5
    src = ip.source_counts_cube(pop, geom, bins=[k], fold=False)[k]
    iy, ix, _ = geom.pixels(pop.glon, pop.glat)
    F = pp.pl_flux_in_band(3e-10, np.array([2.5]), (1.0, 10.0), (geom.Emin_GeV[k], geom.Emax_GeV[k]))[0]
    assert np.count_nonzero(src) == 1
    assert src[iy[0], ix[0]] == pytest.approx(F * geom.expo[k][iy[0], ix[0]], rel=1e-12)


@needs_data
def test_resolved_sources_dropped(geom):
    pop = _single(0.0, 30.0, S110=1e-9)
    pop.S_det = 1e-10                         # the source is resolved
    src = ip.source_counts_cube(pop, geom, bins=[5])
    assert not np.any(src[5])


def test_zero_sources_bit_identical():
    rng = np.random.default_rng(0)
    for dtype in (">f4", ">i4", "<f8"):
        base = (rng.random((3, 8, 9)) * 10).astype(dtype)
        src = {k: np.zeros((8, 9)) for k in range(3)}
        out = ip.inject(base, src, np.random.default_rng(1))
        assert out.dtype == base.dtype and out.tobytes() == base.tobytes()
        assert out is not base


def test_inject_adds_poisson_and_noise_free():
    base = np.zeros((2, 4, 4), ">f4")
    lam = np.full((4, 4), 1e3)
    out = ip.inject(base, {1: lam}, np.random.default_rng(2))
    assert np.all(out[0] == 0) and abs(out[1].sum() - 16e3) < 5 * np.sqrt(16e3)
    exact = ip.inject(base, {1: lam}, None, poisson=False)
    assert np.allclose(exact[1], 1e3)
    a = ip.inject(base, {1: lam}, ip.poisson_rng("zechlin", 4))
    b = ip.inject(base, {1: lam}, ip.poisson_rng("zechlin", 4))
    assert np.array_equal(a, b)


@needs_data
def test_build_empty_population_bit_identical(tmp_path, geom):
    out = tmp_path / "zero.fits"
    meta = ip.build("none", 0, "a", out, geom=geom)
    assert meta["n_total"] == 0
    with fits.open(out) as h, fits.open(ip.ASIMOV) as h0:
        assert h[0].data.dtype == h0[0].data.dtype
        assert h[0].data.tobytes() == h0[0].data.tobytes()
        assert [x.name for x in h] == [x.name for x in h0]
        assert h[0].header["FSMODEL"] == "none"
    assert json.loads(out.with_suffix(".meta.json").read_text())["injected_counts_per_bin"]["5"] == 0.0


@needs_data
def test_fit_config_uses_published_pixelwise_setup(tmp_path):
    cfg = ip.fit_config(tmp_path / "c.fits", tmp_path / "out")
    assert cfg["ext_mask"].endswith("mask_sources_combined_edep.fits")
    assert cfg["mask_bright_ps"] is False and cfg["psf_labels"] == []
    assert all(l.endswith("_psf") for l in cfg["labels"] if l.split("_")[0] in ("gas", "ics", "loopA", "loopB", "nfw"))
    assert "base_config" not in cfg and "plot_configs" not in cfg
    for key in ("expo", "templates_dir", "ext_mask"):
        assert Path(cfg[key]).is_absolute() and Path(cfg[key]).exists()


@needs_data
def test_roi_mask(geom):
    roi = ip.roi_mask(geom)
    assert roi.shape == geom.shape and roi.dtype == bool
    ny, nx = geom.shape[1:]
    yy, xx = np.mgrid[0:ny, 0:nx]
    _, b = geom.wcs.pixel_to_world_values(xx, yy)
    assert not np.any(roi[:, np.abs(b) < 10.0])
    # the edep mask removes more sky at low energy (wider PSF)
    assert roi[0].sum() < roi[8].sum()


def test_tags():
    assert ip.tag_for("none", None) == "ref_asimov"
    assert ip.tag_for("zechlin", 5e-11) == "zechlin_sdet5em11"
    assert ip.tag_for("msp", None, "b") == "msp_data"
