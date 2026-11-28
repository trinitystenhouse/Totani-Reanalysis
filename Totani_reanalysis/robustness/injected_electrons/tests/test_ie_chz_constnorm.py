"""Tests for ie_chz_constnorm.py (17 Nov 2026). Synthetic configs, templates and fits, nothing real is read or run."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ie_chz_constnorm as cc  # noqa: E402
import ie_two_setups as t2  # noqa: E402

HALO = cc.HALO
LABELS = ["gas_psf", "iso", HALO, "chz_flat_44c35636_psf", "chz_inner_44c35636_psf"]


def _root(tmp_path, nbins_seed=13):
    cfg = tmp_path / t2.CFG_REL
    cfg.mkdir(parents=True)
    (tmp_path / "jobs").mkdir()
    for m in cc.MEMBERS:
        halo, nohalo, _a, _m = t2.MEMBERS[m]
        seed = f"seed_{m}"
        (cfg / f"{halo}.json").write_text(json.dumps({"labels": LABELS, "negative_keys": ["nfw"],
                                                      "mcmc_dir": f"../pixelwise_r2/{halo}",
                                                      "init_from_dir": f"../global_systematics/{seed}", "counts": "x.fits"}))
        (cfg / f"{nohalo}.json").write_text(json.dumps({"labels": [x for x in LABELS if x != HALO], "negative_keys": ["fb_neg"]}))
        sd = tmp_path / cc.GSYS_REL / seed
        sd.mkdir(parents=True)
        for k in range(nbins_seed):
            np.savez(sd / f"mcmc_results_k{k:02d}.npz", labels=np.array(LABELS, dtype=object), f_ml=np.full(len(LABELS), 0.1 + k))
    return tmp_path


def test_manifests_counts_and_names(tmp_path):
    r = _root(tmp_path)
    assert cc.main(["--root", str(r), "configs"]) == 0
    rd = lambda tag: [l for l in (r / "jobs" / f"r2_manifest_IECHZ_{tag}.tsv").read_text().splitlines() if not l.startswith("#")]
    gate, data, val = rd("gate"), rd("data"), rd("val")
    assert (len(gate), len(data), len(val)) == (12, 52, 18)
    assert all(l.split("\t")[2].endswith("_asimov") for l in gate)
    assert not any(l.split("\t")[2].endswith("_asimov") for l in data + val)
    assert {l.split("\t")[1] for l in gate} == {"4", "5", "6"} and {l.split("\t")[1] for l in val} == {"1", "3", "5"}
    assert len({l.split("\t")[2] for l in data}) == 4 and "_chz" in data[0]


def test_configs_are_sign_free_with_halo_and_mock(tmp_path):
    r = _root(tmp_path)
    cc.main(["--root", str(r), "configs"])
    c = json.loads((r / t2.CFG_REL / "r2_iec_fig6_chz_H_L6_hs.json").read_text())
    tpl = t2.TEMPLATES["L6"]
    assert c["labels"][-1] == tpl and HALO in c["labels"] and tpl in c["negative_keys"]
    assert c["init_from_dir"] == "../global_systematics/seed_fig6_chz" and "component_bounds" not in c
    g = json.loads((r / t2.CFG_REL / "r2_iec_sa50r12_chz_H_M3_asimov.json").read_text())
    assert g["counts"].endswith("asimov_ie_chz_sa50r12_chz_counts.fits") and t2.TEMPLATES["M3"] in g["negative_keys"]
    v = json.loads((r / t2.CFG_REL / "r2_iecv_sa50r12_chz_H_L6_th0p3.json").read_text())
    lo, hi = v["component_bounds"][tpl]
    assert lo < 0.3 < hi and "PROVISIONAL" in v["_comment"]
    # the member table of ie_two_setups is left as it was
    assert t2.MEMBERS["fig6_chz"][3] is None


def test_mock_rows_truth_and_no_injected():
    fml = [{l: 0.5 for l in LABELS} for _ in range(13)]
    rows = cc.mock_rows(LABELS, fml)
    for k in range(13):
        d = dict(rows[k])
        assert set(d) == set(LABELS)
        assert d[HALO] == (cc.TRUTH[k] if k in cc.TRUTH else 0.5)
        assert d["gas_psf"] == 0.5
    with pytest.raises(SystemExit):
        cc.mock_rows(LABELS + ["extra"], fml)


def test_build_cube():
    rows = [[("a", 2.0), ("b", 1.0)], [("a", 0.0), ("b", 3.0)]]
    planes = {"a": np.ones((3, 4)), "b": np.full((3, 4), 5.0)}
    cube = cc.build_cube(rows, (2, 3, 4), lambda lab, k: planes[lab])
    assert np.allclose(cube[0], 7.0) and np.allclose(cube[1], 15.0)


def test_truth_matches_a8_when_importable():
    common = Path(__file__).resolve().parents[2] / "common"
    sys.path.insert(0, str(common))
    try:
        import a8_cholis_templates as a8
    except Exception:
        pytest.skip("a8_cholis_templates not importable here")
    assert a8.TRUTH == cc.TRUTH and a8.HALO == cc.HALO


def test_check_reports_missing(tmp_path, capsys):
    r = _root(tmp_path, nbins_seed=12)
    assert cc.main(["--root", str(r), "check"]) == 1
    out = capsys.readouterr().out
    assert "seed" in out and "mock" in out and "manifest" in out
