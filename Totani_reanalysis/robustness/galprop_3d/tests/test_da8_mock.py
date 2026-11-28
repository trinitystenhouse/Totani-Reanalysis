"""Tests for da8_mock.py (the scope note Sec. 4)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import da8_configs as dc  # noqa: E402
import da8_fake as fk  # noqa: E402
import da8_mock as dm  # noqa: E402


def _setup(tmp_path, a8_bins=(3, 4, 5, 6, 7)):
    root, a8runs = tmp_path / "root", tmp_path / "r2cache"
    fk.fake_seeds(root)
    m = fk.filled_models({"sa50": "own/sa50"})
    own_labels = ["gas_v57_sa50_psf", "iso", "ps", "loopA_psf", "loopB_psf", "ics_v57_sa50_psf", dc.HALO]
    for k in range(13):
        fk.write_fml(root / "own/sa50", k, own_labels, [2.0, 0.8, 0.7, 2e-13, 3e-14, 0.9, 0.12])
    for k in a8_bins:
        fk.write_fml(a8runs / "r2_cholis_ii_data", k, dc.CHOLIS, [0.8, 0.07, 1.9])
    return root, a8runs, m


def test_terms_follow_config_order_and_sources(tmp_path):
    root, a8runs, m = _setup(tmp_path)
    rows = dm.mock_terms("sa50", root, a8runs, "a8data", 13, m)
    assert [l for l, _, _ in rows[5]] == dc.labels_for("ii", "sa50", m)
    t = {l: (v, s) for l, v, s in rows[5]}
    assert t[dc.HALO][0] == fk.a8.TRUTH[5] and "fig6" in t[dc.HALO][1]       # truth, not the own fit's 0.12
    assert t["gas_v57_sa50_psf"] == (2.0, "own fit f_ml")
    assert [t[l][0] for l in dc.CHOLIS] == [0.8, 0.07, 1.9]
    assert [v for l, v, _ in rows[0] if l in dc.CHOLIS] == [0.0, 0.0, 0.0]   # outside A8's k03-k07
    one = dm.mock_terms("sa50", root, a8runs, "one", 13, m)
    assert all(v == 1.0 for r in one for l, v, _ in r if l in dc.CHOLIS)


def test_missing_A8_fit_in_a_gate_bin_is_an_error(tmp_path):
    root, a8runs, m = _setup(tmp_path, a8_bins=(3, 4, 6, 7))
    with pytest.raises(ValueError, match="k05"):
        dm.mock_terms("sa50", root, a8runs, "a8data", 13, m)


def test_cube_is_the_ordered_sum(tmp_path):
    rng = np.random.default_rng(2)
    shape = (2, 4, 5)
    tpl = {}
    for lab in ("a", "b", "c"):
        tpl[lab] = tmp_path / f"mu_{lab}_counts.fits"
        fits.PrimaryHDU(rng.random(shape).astype(np.float32)).writeto(tpl[lab])
    rows = [[("a", 1.5, ""), ("b", 0.5, ""), ("c", 2.0, "")], [("a", 0.0, ""), ("b", 1.0, ""), ("c", 3.0, "")]]
    cube = dm.build_cube(rows, shape, lambda lab: tpl[lab])
    for k, terms in enumerate(rows):
        want = sum(v * fits.getdata(tpl[l])[k].astype(float) for l, v, _ in terms)
        assert np.array_equal(cube[k], want)


A8_BUILD = os.environ.get("A8_BUILD_DIR")


@pytest.mark.skipif(not A8_BUILD or not (dc.MIRROR / dc.GSYS_REL / "r2_fig6_seed").exists(),
                    reason="set A8_BUILD_DIR to a local A8 build (mu_cholis_* and asimov_cholis_ii_one.fits)")
def test_stand_in_reproduces_the_A8_gate_mock(tmp_path):
    """With the 2012 stand-in and their components at 1.0 the cube equals A8's gate mock exactly."""
    out = tmp_path / "m.fits"
    assert dm.main(["--root", str(dc.MIRROR), "--model", "base2012", "--cholis", "one",
                    "--cholis-dir", A8_BUILD, "--out", str(out)]) == 0
    assert np.array_equal(fits.getdata(out), fits.getdata(Path(A8_BUILD) / "asimov_cholis_ii_one.fits"))
