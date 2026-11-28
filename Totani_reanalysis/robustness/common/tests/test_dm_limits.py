"""Gates G1-G11 of robustness/cholis_bubbles/the scope note on published inputs only.

    python3 -m pytest robustness/common/tests/test_dm_limits.py            # G5 skipped (slow)
    DM_LIMITS_G5=1 python3 -m pytest robustness/common/tests/test_dm_limits.py
"""
import os
from pathlib import Path

import numpy as np
import pytest

import dm_limits as D
import halo_spectrum as HS


@pytest.fixture(scope="module")
def val():
    return D.validate(run_g5=os.environ.get("DM_LIMITS_G5") == "1")


def _gates(val, prefix):
    g = [c for c in val["checks"] if c["gate"].startswith(prefix)]
    assert g, f"no gate {prefix}"
    return g


@pytest.mark.parametrize("prefix", ["G1 ", "G2 ", "G3 ", "G4 ", "G6 ", "G7 ", "G8 ", "G10 ", "G11 "])
def test_gate(val, prefix):
    for c in _gates(val, prefix):
        assert c["passed"], c


@pytest.mark.skipif(os.environ.get("DM_LIMITS_G5") != "1", reason="slow, set DM_LIMITS_G5=1")
def test_g5(val):
    for c in _gates(val, "G5 "):
        assert c["passed"], c


def test_g9_recorded(val):
    (c,) = _gates(val, "G9 ")
    assert c.get("record_only")


def test_partial_loader_keeps_bin_index():
    r = HS.load_run("r2_cholis_ii_data", "3-7")
    assert [k for k in range(13) if np.isfinite(r["f_p50"][k])] == [3, 4, 5, 6, 7]


def test_missing_bin_is_an_error():
    with pytest.raises(FileNotFoundError):
        HS.load_run("r2_cholis_ii_data", "2-7")


def test_no_halo_run_refused():
    with pytest.raises(ValueError):
        HS.load_run("r2_cholis_ii_nohalo_data", "3-7")


def test_published_folders_refused(tmp_path):
    for p in (D.RP.REAN / "results" / "global-systematics" / "x.txt",
              D.RP.REAN / "results" / "pppc_mass_scan" / "x" / "y.npz",
              D.RP.REAN / "figures" / "paper_plots" / "x.pdf"):
        with pytest.raises(SystemExit):
            D._safe_out(p)


def test_no_overwrite(tmp_path):
    p = tmp_path / "a.json"
    p.write_text("{}")
    with pytest.raises(SystemExit):
        D._safe_out(p)


def test_fit_refuses_without_validation(tmp_path):
    with pytest.raises(SystemExit):
        D.require_validation(tmp_path / "missing.json")


def test_feff_reader():
    assert abs(D.feff("bb", 716.48) - 0.21) < 0.02
    assert abs(D.feff("WW", 557.29) - 0.18) < 0.02
    mix = D.feff("WWZZ", 600.0)
    assert min(D.feff("WW", 600.0), 0) <= mix


def test_j_only_band():
    lo, hi = D.j_only_band(1.0)                       # halo J leg only since 26 Nov 2026
    assert np.isclose(lo, np.exp(-np.log(1.48))) and np.isclose(hi, 1.48)
    lo, hi = D.j_only_band(1.0, dwarf_leg=True)       # the retired two-leg band
    s = np.hypot(np.log(1.48), np.log(1.537))
    assert np.isclose(lo, np.exp(-s)) and np.isclose(hi, np.exp(s))


def test_wwzz_default_is_two_cw4_on_shell():
    assert D.WWZZ_RATIO_DEFAULT == 1.21 and D.WWZZ_RATIO == 1.21
    import plot_pppc_mass_scan as P
    E = np.array([7.28, 12.29, 20.76, 35.06, 59.22])
    f = 1.21 / 2.21
    got = D.dnde_func("WWZZ")(E, 600.0)
    want = f * P._pppc_dnde_from_table(E, 600.0, "WW") + (1 - f) * P._pppc_dnde_from_table(E, 600.0, "ZZ")
    assert np.allclose(got, want, rtol=1e-12)
    cols = dict(D.wwzz_feff_cols())
    assert np.isclose(cols["W^+ W^-"], f) and np.isclose(cols["Z^0 Z^0"], 1 - f)


def test_wwzz_ratio_two_is_the_old_path(monkeypatch):
    import plot_pppc_mass_scan as P
    monkeypatch.setattr(D, "WWZZ_RATIO", 2.0)
    E = np.array([7.28, 12.29, 20.76, 35.06, 59.22])
    assert np.array_equal(D.dnde_func("WWZZ")(E, 600.0), np.asarray(P._pppc_dnde_from_table(E, 600.0, "WWZZ"), float))
    assert D.wwzz_feff_cols() == [("W^+ W^-", 2.0 / 3.0), ("Z^0 Z^0", 1.0 / 3.0)]


def test_fit_refuses_a_validation_at_another_ratio(tmp_path, monkeypatch):
    import json
    v = {"all_pass": True, "g5_run": True, "code_md5": D._md5(D.THIS),
         "halo_spectrum_md5": D._md5(D.COMMON / "halo_spectrum.py"), "wwzz_ratio": 2.0}
    p = tmp_path / "v.json"
    p.write_text(json.dumps(v))
    with pytest.raises(SystemExit):
        D.require_validation(p)
    monkeypatch.setattr(D, "WWZZ_RATIO", 2.0)
    assert D.require_validation(p)["wwzz_ratio"] == 2.0
