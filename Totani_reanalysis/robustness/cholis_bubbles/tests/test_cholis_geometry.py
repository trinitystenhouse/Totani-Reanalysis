"""Unit tests of cholis_geometry.py (analytic chord lengths, outline, labels). No data files needed."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cholis_geometry as g  # noqa: E402

Z = np.array([0.0, 0.0, 1.0])


def test_sphere_through_centre():
    d = g.directions(np.array([0.0]), np.array([0.0]))
    assert g.chord(d, np.zeros(3), Z, 1.0, 1.0)[0] == pytest.approx(2.0)


def test_spheroid_axes():
    d = g.directions(np.array([0.0]), np.array([0.0]))  # ray along +X through the centre
    assert g.chord(d, np.zeros(3), Z, 2.0, 1.0)[0] == pytest.approx(2.0)                     # across: 2b
    assert g.chord(d, np.zeros(3), np.array([1.0, 0, 0]), 2.0, 1.0)[0] == pytest.approx(4.0)  # along: 2a


def test_behind_and_inside_sun():
    d = g.directions(np.array([0.0]), np.array([0.0]))
    assert g.chord(d, np.array([-10.0, 0, 0]), Z, 0.5, 0.5)[0] == 0.0
    assert g.chord(d, np.array([-g.R_SUN, 0, 0]), Z, 1.0, 1.0)[0] == pytest.approx(1.0)


def test_offset_ray_matches_circle_geometry():
    # sphere radius 1 at the GC, ray at angle th from the GC: chord = 2 sqrt(1 - (R sin th)^2)
    th = np.radians(3.0)
    d = g.directions(np.array([3.0]), np.array([0.0]))
    want = 2 * np.sqrt(1 - (g.R_SUN * np.sin(th)) ** 2)
    assert g.chord(d, np.zeros(3), Z, 1.0, 1.0)[0] == pytest.approx(want, rel=1e-10)


def test_pair_south_ratio():
    sp = g.Spheroids(1.0, 1.0, 3.0, south_over_north=10.0)
    n = g.spheroid_pair(np.array([0.0]), np.array([np.degrees(np.arctan2(3, g.R_SUN))]), sp)[0]
    s = g.spheroid_pair(np.array([0.0]), np.array([-np.degrees(np.arctan2(3, g.R_SUN))]), sp)[0]
    assert s == pytest.approx(10 * n)


def test_published_cocoon_axis():
    n = g.COCOONS_PUBLISHED.axis()
    assert np.linalg.norm(n) == pytest.approx(1.0)
    assert n[2] == pytest.approx(np.cos(np.radians(35)))
    assert n[1] < 0  # yaw -29 deg: toward l < 0


def test_outline_edges_and_transforms():
    o = g.Outline()
    l = np.array([-20.0, 0.0, 16.4, 16.6])
    b = np.full(4, 10.5)  # strip 10-11.5: edges -16.5, +16.5
    assert g.outline_mask(l, b, o).tolist() == [False, True, True, False]
    assert not g.outline_mask(np.array([0.0]), np.array([0.0]), o)[0]  # plane not covered
    assert g.outline_mask(np.array([17.5]), np.array([10.5]), g.Outline(l_shift=1.5))[0]
    assert g.outline_mask(np.array([17.5]), np.array([10.5]), g.Outline(l_scale=1.1))[0]


def test_labels_avoid_fitter_keywords():
    for lab in g.labels("abcd1234").values():
        for bad in ("nfw", "fb", "ics", "iso", "ps", "gas", "loop"):
            assert bad not in lab


def test_reference_flux():
    phi = g.ref_photon_flux(np.array([1.0]), np.array([2.0]))
    assert phi[0] == pytest.approx(g.REF_E2F * 0.5)
