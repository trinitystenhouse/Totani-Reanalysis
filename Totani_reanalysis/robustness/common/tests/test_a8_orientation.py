"""Orientation of the Cholis, Hu & Zhong (2026) maps on our grid (the scope note, A8).

Their maps carry no WCS. A longitude flip would put their bubble features on the wrong side of
the sky and nothing else in the fit would catch it, so the converted maps are checked against
facts that do not depend on their pixel convention, each against the l-flipped alternative.
Every position is taken through the WCS of counts_ccube_1000to1000000.fits.

The maps are not in the repo. Point CHOLIS_ZENODO_DIR at the extracted files (or put them in
fermi_data/cholis_zenodo). Run with `python -I -m pytest`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import a8_cholis_templates as A  # noqa: E402

ZDIR = Path(os.environ.get("CHOLIS_ZENODO_DIR", A.ZEN_DIR))
HAVE = A.COUNTS.exists() and all((ZDIR / v[0]).exists() for v in A.COMPONENTS.values())
pytestmark = pytest.mark.skipif(not HAVE, reason="Zenodo 23199004 maps or counts cube not present")
K = 5  # 20.8 GeV


@pytest.fixture(scope="module")
def maps():
    w, ny, nx, emin, emax, _ = A.our_grid()
    idx = A.regrid_index(w, ny, nx)
    sl = slice(K, K + 1)
    out = {key: A.convert(ZDIR / v[0], v[1], w, ny, nx, emin[sl], emax[sl], idx)[0]
           for key, v in A.COMPONENTS.items()}
    for key in ("loop_dim", "loop_bright"):
        v = A.EXTRA[key]
        out[key] = A.convert(ZDIR / v[0], v[1], w, ny, nx, emin[sl], emax[sl], idx)[0]
    l, b = A.lonlat(w, ny, nx)
    return {"m": out, "w": w, "ny": ny, "nx": nx, "l": l, "b": b}


def _flip(M, plane):
    return A.flip_l(plane, M["w"], M["ny"], M["nx"])


# The three rows of their App. B named in the A8 brief: (b_lo, b_hi, l_min, l_max)
NAMED_ROWS = [(49.0, 50.0, -7.0, 1.5), (-55.0, -54.0, -6.3, 3.7), (5.0, 5.5, -7.9, 4.0)]


@pytest.mark.parametrize("row", NAMED_ROWS)
def test_named_edge_rows(maps, row):
    blo, bhi, lmin, lmax = row
    rows = [(blo, bhi, lmin), (blo, bhi, lmax)]
    got = A.edge_rows(maps["m"]["flatE"], maps["w"], maps["ny"], maps["nx"], rows=rows)
    assert got and all(x["ok"] for x in got), got
    flipped = A.edge_rows(_flip(maps, maps["m"]["flatE"]), maps["w"], maps["ny"], maps["nx"], rows=rows)
    assert not any(x["ok"] for x in flipped), flipped


def test_full_edges_table(maps):
    """All of App. B. The converted map follows the table to 0.35 deg except on the southern
    l < 0 edge between b = -16.5 and -35, where the map lies 0.7-1.6 deg further from l = 0 than
    the table (a property of their map, recorded in NOTES sec. 17, A8). Flipped, almost nothing
    matches."""
    e = A.edge_rows(maps["m"]["flatE"], maps["w"], maps["ny"], maps["nx"])
    bad = [x for x in e if not x["ok"]]
    sw = [x for x in bad if x["l_edge"] < 0 and -35.0 < x["b"] < -16.5]
    assert len(e) > 700
    assert len(bad) - len(sw) <= 2, [x for x in bad if x not in sw]
    assert all(-1.6 < x["off"] < 0 for x in sw)            # wider than the table, never narrower
    assert np.median([abs(x["off"]) for x in e]) < 0.2
    f = A.edge_rows(_flip(maps, maps["m"]["flatE"]), maps["w"], maps["ny"], maps["nx"])
    assert sum(x["ok"] for x in f) < 0.15 * len(f)
    assert np.median([abs(x.get("off", 99)) for x in f]) > 2.0


def test_southern_cocoon_at_positive_longitude(maps):
    """Their Sec. V: the Southern Cocoon is on the positive-longitude side. Their Table VII
    geometry (pitch 35, yaw -29 deg, z0 3.5 kpc, Sun at 8.5 kpc) puts its centre at l = +8.2,
    b = -22.8. The southern peak of the converted map must be within 1 deg of it."""
    l, b, c = maps["l"], maps["b"], maps["m"]["cocoons"]
    ls, bs = A.cocoon_centres_lb()["south"]
    assert ls > 0 and bs < 0
    s = b < 0
    for plane, want_pos in ((c, True), (_flip(maps, c), False)):
        cen = (plane[s] * l[s]).sum() / plane[s].sum()
        assert (cen > 2.0) if want_pos else (cen < -2.0)
        ip = np.unravel_index(np.argmax(np.where(s, plane, 0)), plane.shape)
        d = np.hypot(l[ip] - ls, b[ip] - bs)
        assert (d < 1.0) if want_pos else (d > 10.0)
    assert c[s].sum() > 5 * c[~s].sum()       # emissivity S/N = 10, and the south one is nearer


def test_overlap_with_our_bubble_outline(maps):
    """Our fb_flat_mask (geometric Su et al. outline) overlaps their Flat Bubbles better unflipped."""
    fbm = fits.getdata(A.TDIR / "fb_flat_mask.fits").astype(bool)
    fb = maps["m"]["flatE"] > 0
    j0 = A.jaccard(fbm, fb)
    j1 = A.jaccard(fbm, _flip(maps, maps["m"]["flatE"]) > 0)
    assert j0 > 0.7 and j0 - j1 > 0.08, (j0, j1)


@pytest.mark.parametrize("theirs,ours", [("loop_dim", "loopA"), ("loop_bright", "loopB")])
def test_loop_I_matches_our_shells(maps, theirs, ours):
    """Their Loop I shells use the same Wolleben (2007) geometry as our loopA / loopB, which our
    builder places from (l, b) of the shell centres. Correlation over |b| >= 10."""
    ref = fits.getdata(A.TDIR / f"mu_{ours}_counts.fits")[K].astype(float)
    roi = np.abs(maps["b"]) >= 10
    r0 = np.corrcoef(maps["m"][theirs][roi], ref[roi])[0, 1]
    r1 = np.corrcoef(_flip(maps, maps["m"][theirs])[roi], ref[roi])[0, 1]
    assert r0 > 0.6 and r0 - r1 > 0.25, (r0, r1)


def test_latitude_not_flipped(maps):
    """A b flip is excluded too: the northern bubble ends near b = 50, the southern near -55."""
    l, b, f = maps["l"], maps["b"], maps["m"]["flatE"]
    on = f > 0
    assert b[on].max() < 50.6 and b[on].min() < -54.0
