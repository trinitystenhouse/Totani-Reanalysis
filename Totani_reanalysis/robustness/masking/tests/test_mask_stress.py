"""Tests for the mask stress test builder (the scope note Sec. 5).

Run from Totani_reanalysis/:  python -m pytest robustness/masking/tests/test_mask_stress.py
Needs the counts cube, 4FGL catalogue and extended-source mask, skips otherwise. About a minute.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_mask_variants as bmv  # noqa: E402
from mask_point_sources import build_combined_mask, build_point_source_mask  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (bmv.COUNTS.exists() and bmv.PSC.exists() and bmv.EXT_MASK.exists() and bmv.PUBLISHED.exists()),
    reason="Fermi data products not present",
)


@pytest.fixture(scope="module")
def roi():
    return bmv.roi_and_grid()[2]


def _frac(keep, roi):
    return float(np.mean(~keep[roi]))


def test_default_rebuild_bit_identical(tmp_path):
    out = tmp_path / "default.fits"
    build_combined_mask(str(bmv.COUNTS), str(bmv.PSC), str(bmv.EXT_MASK), str(out),
                        gc_radius_deg=90.0, **bmv.VARIANTS["default"])
    assert np.array_equal(fits.getdata(out), fits.getdata(bmv.PUBLISHED))
    assert bmv.md5(out) == bmv.md5(bmv.PUBLISHED)


def test_masked_fraction_monotonic_in_threshold(roi):
    fr = [_frac(build_point_source_mask(str(bmv.COUNTS), str(bmv.PSC), flux_threshold=t,
                                        radius_deg=1.0, verbose=False)[0], roi)
          for t in (1e-8, 3e-9, 1e-9, 3e-10)]
    assert all(b > a for a, b in zip(fr, fr[1:])), fr


def test_masked_fraction_monotonic_in_radius(roi):
    fr = [_frac(build_point_source_mask(str(bmv.COUNTS), str(bmv.PSC), flux_threshold=1e-9,
                                        radius_deg=r, verbose=False)[0], roi)
          for r in (0.5, 1.0, 2.0)]
    assert all(b > a for a, b in zip(fr, fr[1:])), fr


def test_zero_threshold_masks_every_catalogue_source_in_cone():
    keep, info = build_point_source_mask(str(bmv.COUNTS), str(bmv.PSC), flux_threshold=0.0,
                                         radius_deg=0.3, verbose=False)
    with fits.open(bmv.PSC) as f:
        cat = f[1].data
    glon = np.asarray(cat["GLON"], float)
    glat = np.asarray(cat["GLAT"], float)
    flux = np.asarray(cat["Flux1000"], float)
    l = ((glon + 180.0) % 360.0) - 180.0
    sep = np.rad2deg(np.arccos(np.clip(np.cos(np.deg2rad(glat)) * np.cos(np.deg2rad(l)), -1, 1)))
    in_cone = sep <= 90.0
    assert np.all(np.isfinite(flux[in_cone])), "a source in the cone has no Flux1000 and would be skipped"
    assert info["n_selected"] == int(in_cone.sum())

    wcs = WCS(fits.getheader(bmv.COUNTS)).celestial
    ny, nx = keep.shape
    x, y = wcs.world_to_pixel_values(glon[in_cone], glat[in_cone])
    ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
    on_map = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    assert on_map.any()
    assert not keep[iy[on_map], ix[on_map]].any(), "a catalogue source pixel was left unmasked"
