"""Tests for a5c_report.py (the scope note Sec. 5)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import a5b_shape as A  # noqa: E402
import a5c_report as R  # noqa: E402

RUNS = A.RUNS
COLS = ["ics_lsplit_l00_20_psf", "ics_lsplit_l20_40_psf", "ics_lsplit_l40_180_psf"]
needs_cache = pytest.mark.skipif(not all((RUNS / r).exists() for r in ("r2_psi_data", "r2_lonlat_data")),
                                 reason="cached A4 / A5 chains not present")


def test_chunked_power_law_is_identical():
    rng = np.random.default_rng(1)
    C = rng.normal(1.2, 0.1, (5003, 4))
    G = rng.uniform(0.5, 1.5, (len(A.S_GRID), 4))
    cov = np.diag([0.01, 0.02, 0.03, 0.04])
    full = R._fit_power_law_full(C, G, cov)
    chunk = R.fit_power_law_chunked(C, G, cov, chunk=777)
    for a, b in zip(full, chunk):
        assert np.array_equal(a, b)
    assert A.fit_power_law is R.fit_power_law_chunked


def test_ics_tags():
    assert R.ics_tags(["iso", "ics_lsplit_l00_20_psf", "ics_lsplit_l20_40_psf"]) == ["l00_20", "l20_40"]
    assert R.ics_tags(["iso", "ics_psf"]) == ["all"]
    assert R.ics_label("all") == "ics_psf" and R.ics_label("l00_20") == "ics_lsplit_l00_20_psf"


def _band(p, pulls, ratios):
    tags = ["b00_20_l00_20", "b00_20_l20_40", "b00_20_l40_180", "b20_90_l00_20", "b20_90_l20_40", "b20_90_l40_180"]
    return {"p_total_cov": p, "pieces": {t: {"pull_total": q, "obs_over_pred": [0, r, 0]}
                                         for t, q, r in zip(tags, pulls, ratios)}}


def test_reading_rule():
    surv = R.reading(_band(1e-4, [-1, -3, -2.5, 0.3, -4, -1], [0.8, 0.4, 0.3, 1.0, 0.4, 0.5]))
    assert surv["outcome"].startswith("|l| structure survives")
    # only two outer pulls below -2: not enough
    assert R.reading(_band(1e-4, [-1, -3, -1.5, 0.3, -4, -1], [0.8, 0.4, 0.3, 1.0, 0.4, 0.5]))["outcome"] == "inconclusive"
    # one outer piece above its prediction
    assert R.reading(_band(1e-4, [-1, -3, -2.5, 0.3, -4, -3], [0.8, 0.4, 0.3, 1.0, 0.4, 1.1]))["outcome"] == "inconclusive"
    art = R.reading(_band(0.3, [-1, -1.5, 0.2, 0.3, 1.9, -0.5], [0.9, 0.8, 1.0, 1.0, 1.2, 0.9]))
    assert art["outcome"] == "consistent with an ICS longitude artefact"
    assert R.reading(_band(0.3, [-1, -2.1, 0.2, 0.3, 1.9, -0.5], [0.9, 0.8, 1.0, 1.0, 1.2, 0.9]))["outcome"] == "inconclusive"
    assert R.reading(None)["outcome"] == "not available"


def test_fallback_rule():
    r = {"ics": {"bins": {4: {"on_bound": []}, 5: {"on_bound": ["l40_180"]}, 7: {"on_bound": ["l00_20"]}}},
         "asimov": {"pass": True}}
    fb = R.fallback(r)
    assert fb["triggered"] and fb["ics_columns_on_bound_k04_k06"] == {5: ["l40_180"]} and not fb["asimov_failed"]
    r["ics"]["bins"][5]["on_bound"] = []
    assert not R.fallback(r)["triggered"]
    r["asimov"]["pass"] = False
    assert R.fallback(r)["triggered"]


def _split_ics_copy(src: Path, dst: Path, ks):
    """An A5c-shaped run made from an A5 run: ics_psf replaced by three identical copies."""
    dst.mkdir(parents=True)
    for k in ks:
        if not (src / f"mcmc_results_k{k:02d}.npz").exists():
            continue  # A5 data k12 was stopped by the outage
        d = dict(np.load(src / f"mcmc_results_k{k:02d}.npz", allow_pickle=True))
        labs = [str(x) for x in d["labels"]]
        i = labs.index("ics_psf")
        rep = lambda a, ax: np.concatenate([np.take(a, range(i), axis=ax)] + [np.take(a, [i], axis=ax)] * 3
                                           + [np.take(a, range(i + 1, len(labs)), axis=ax)], axis=ax)
        d["labels"] = np.array(labs[:i] + COLS + labs[i + 1:], dtype=object)
        for key in ("f_ml", "f_p16", "f_p50", "f_p84"):
            d[key] = rep(np.asarray(d[key]), 0)
        d["chain"] = rep(np.asarray(d["chain"]), -1)
        np.savez(dst / f"mcmc_results_k{k:02d}.npz", **d)


@needs_cache
def test_report_path_on_cached_a5_chains(tmp_path):
    """The A5c code path end to end, on an A5c-shaped copy of the cached A5 chains. The halo
    numbers must equal the A5 ones (NOTES secs. 13 and 15) and every ICS column ratio is 1."""
    runs = tmp_path / "runs"
    runs.mkdir()
    for r in ("r2_psi_data", "r2_psi_asimov", "r2_lonlat_data", "r2_lonlat_asimov"):
        if (RUNS / r).exists():
            (runs / r).symlink_to(RUNS / r)
    _split_ics_copy(RUNS / "r2_lonlat_data", runs / "r2_icssplit_data", range(13))
    if (RUNS / "r2_lonlat_asimov").exists():
        _split_ics_copy(RUNS / "r2_lonlat_asimov", runs / "r2_icssplit_asimov", (4, 5, 6))
    r = R.report(runs, "r2_icssplit_data", "r2_icssplit_asimov", "r2_psi", "r2_lonlat", None,
                 bands=("10-40", "k05"))
    assert r["ics_columns"] == ["l00_20", "l20_40", "l40_180"]
    for band in r["ics"]["bands"].values():
        for v in band["ratio_joint"].values():
            assert np.allclose(v, 1.0)
    sph = r["sphericity"]["bands"]["10-40"]
    assert round(sph["chi2_a5_cov"], 1) == 86.2 and round(sph["chi2_total_cov"], 1) == 85.1
    got = r["halo"]["bands"]["10-40"]["ratios"]["joint"]
    for t, (lo, med, hi) in R.A5_EXPECT_JOINT_10_40.items():
        assert all(abs(round(x, 2) - e) <= 0.01 for x, e in zip(got[t], (lo, med, hi)))
    assert all(abs(v) < 1e-12 for v in r["halo_clean"]["10-40"]["shift_from_a5_in_a5c_sigma"].values())
    assert r["two_dlnL"]["vs_a5"]["10-40"] == 0.0
    assert r["reading"]["outcome"].startswith("|l| structure survives")
    if "asimov" in r:
        assert r["asimov"]["ics_pass"] and r["asimov"]["halo_pass"]
        assert all(len(row["columns"]) == 3 for row in r["asimov"]["ics"]["bins"])
