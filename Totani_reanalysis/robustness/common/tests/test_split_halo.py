"""Tests for make_split_halo_templates.py (the scope note Sec. 2 and 4)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_split_halo_templates as msh  # noqa: E402

SPLITS = {
    "A1": ("absb", [0, 20, 40, 90.1], None),
    "A4": ("psi", [0, 20, 30, 45, 180.1], None),
    "A5": ("absb_absl", [0, 20, 90.1], [0, 20, 40, 180.1]),
    "NS": ("b_absl_ns", [0, 20, 90.1], [0, 20, 180.1]),
}
needs_counts = pytest.mark.skipif(not msh.COUNTS.exists(), reason="counts cube not present")


@pytest.fixture(scope="module")
def wcs_and_coords():
    hdr = fits.getheader(msh.COUNTS)
    w = WCS(hdr).celestial
    return w, msh.sky_coords(w, hdr["NAXIS2"], hdr["NAXIS1"])


def test_labels():
    tags = {k: [s["tag"] for s in msh.piece_specs(*v)] for k, v in SPLITS.items()}
    assert tags["A1"] == ["b00_20", "b20_40", "b40_90"]
    assert tags["A4"] == ["psi00_20", "psi20_30", "psi30_45", "psi45_180"]
    assert tags["A5"] == ["b00_20_l00_20", "b00_20_l20_40", "b00_20_l40_180",
                          "b20_90_l00_20", "b20_90_l20_40", "b20_90_l40_180"]
    assert tags["NS"] == ["bin", "bN_l00_20", "bN_l20_180", "bS_l00_20", "bS_l20_180"]
    assert all(msh.piece_label(t).startswith("nfw") for v in tags.values() for t in v)


@needs_counts
@pytest.mark.parametrize("name", SPLITS)
def test_pieces_tile_the_sky(name, wcs_and_coords):
    """Every pixel is in exactly one piece, so the raw pieces sum to any parent exactly,
    and each raw piece is zero outside its range."""
    _, coords = wcs_and_coords
    specs = msh.piece_specs(*SPLITS[name])
    masks = np.stack([msh.piece_mask(s, coords) for s in specs])
    assert np.all(masks.sum(axis=0) == 1)
    parent = np.random.default_rng(1).random((2,) + masks.shape[1:])
    pieces = [parent * m[None] for m in masks]
    assert np.array_equal(sum(pieces), parent)
    for spec, piece in zip(specs, pieces):
        outside = np.ones(masks.shape[1:], bool)
        for var, lo, hi in spec["cuts"]:
            outside &= (coords[var] >= lo) & (coords[var] < hi)
        assert np.all(piece[:, ~outside] == 0)


@needs_counts
@pytest.mark.parametrize("pix", [(0, 0), (959, 959), (480, 480), (100, 700)])
def test_psi_against_astropy(pix, wcs_and_coords):
    """psi, |b| and |l| match an independent astropy separation from the GC."""
    w, coords = wcs_and_coords
    x, y = pix
    l, b = w.pixel_to_world_values(x, y)
    c = SkyCoord(l=l, b=b, unit="deg", frame="galactic")
    gc = SkyCoord(l=0, b=0, unit="deg", frame="galactic")
    assert coords["psi"][y, x] == pytest.approx(c.separation(gc).deg, abs=1e-9)
    assert coords["absb"][y, x] == pytest.approx(abs(float(b)), abs=1e-12)
    assert coords["absl"][y, x] == pytest.approx(abs(c.l.wrap_at("180d").deg), abs=1e-9)


def test_hand_values():
    """Two pixels checked by hand: the map corner (l, b) = (59.9375, -59.9375) has
    cos psi = cos^2(59.9375 deg), psi = 75.47 deg, and l = 300.0625 wraps to |l| = 59.9375."""
    hdr = fits.Header({"NAXIS": 2, "NAXIS1": 960, "NAXIS2": 960, "CTYPE1": "GLON-CAR", "CTYPE2": "GLAT-CAR",
                       "CRPIX1": 480.5, "CRPIX2": 480.5, "CRVAL1": 0.0, "CRVAL2": 0.0,
                       "CDELT1": -0.125, "CDELT2": 0.125})
    c = msh.sky_coords(WCS(hdr), 960, 960)
    assert c["psi"][0, 0] == pytest.approx(np.degrees(np.arccos(np.cos(np.radians(59.9375)) ** 2)), abs=1e-9)
    assert c["psi"][0, 0] == pytest.approx(75.47, abs=0.01)
    assert c["absl"][959, 959] == pytest.approx(59.9375)
    assert c["absb"][959, 959] == pytest.approx(59.9375)


A1_FILES = [msh.TDIR / f"mu_nfw_rho2split_{t}{s}_counts.fits"
            for t in ("b00_20", "b20_40", "b40_90") for s in ("", "_psf")]


@pytest.mark.skipif(not all(f.exists() for f in A1_FILES), reason="A1 templates not present")
def test_a1_regression(tmp_path):
    """The default build reproduces the A1 templates. Raw pieces and all headers are
    byte-identical. The folded pieces match to float32 rounding: repeated runs of the
    A1 code itself differ from the 19 Oct files at ~7e-8 (the working notes (not distributed) sec. 9 saw the same
    on the cluster), while the generaliser is byte-identical to the A1 code run in the same
    environment."""
    assert msh.main(["--out-dir", str(tmp_path)]) == 0
    for ref in A1_FILES:
        new = tmp_path / ref.name
        if "_psf" not in ref.name:
            assert new.read_bytes() == ref.read_bytes(), ref.name
            continue
        with fits.open(ref) as a, fits.open(new) as b:
            assert a[0].header == b[0].header
            da, db = a[0].data.astype(float), b[0].data.astype(float)
        sig = da > 1e-6 * da.max()
        assert np.max(np.abs(da[sig] - db[sig]) / da[sig]) < 1e-6, ref.name


@needs_counts
def test_ns_hemispheres(wcs_and_coords):
    """The N-S pieces sit in the right hemisphere and the inner piece is |b| < 20."""
    _, coords = wcs_and_coords
    specs = {s["tag"]: s for s in msh.piece_specs(*SPLITS["NS"])}
    b = coords["b"]
    assert np.all(b[msh.piece_mask(specs["bN_l00_20"], coords)] >= 20)
    assert np.all(b[msh.piece_mask(specs["bS_l20_180"], coords)] < -20)
    assert np.all(coords["absb"][msh.piece_mask(specs["bin"], coords)] < 20 + 1e-9)
    assert np.all(coords["absl"][msh.piece_mask(specs["bS_l00_20"], coords)] < 20)
