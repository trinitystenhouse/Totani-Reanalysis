"""Tests for da8_configs.py (the scope note)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import da8_configs as dc  # noqa: E402
import da8_fake as fk  # noqa: E402

A8_ROOT = dc.default_root()
HAVE_A8 = (A8_ROOT / dc.CFG_REL / "r2_cholis_ii_data.json").exists()


@pytest.mark.skipif(not HAVE_A8, reason="A8 configs not present")
def test_stage1_regression_equals_A8_except_name_and_output_dir():
    """Scope Sec. 4: base2012 configs equal r2_cholis_{i,ii,iii}_data.json except name and mcmc_dir
    (and the _comment string, which run_mcmc_from_config never reads)."""
    r = dc.regress(A8_ROOT)
    assert r["pass"]
    for v in ("i", "ii", "iii"):
        assert set(r[v]["differ"]) <= {"name", "mcmc_dir", "_comment"}
        cfg = dc.make_config(v, "base2012")
        ref = json.loads((A8_ROOT / dc.CFG_REL / f"r2_cholis_{v}_data.json").read_text())
        assert cfg["labels"] == ref["labels"] and cfg["init_from_dir"] == ref["init_from_dir"]
        assert list(cfg) == list(ref)                     # same key order too


@pytest.mark.skipif(not HAVE_A8, reason="A8 configs not present")
@pytest.mark.parametrize("v", ["ii", "iii"])
def test_stand_in_asimov_configs_match_A8_but_for_the_mock(v):
    cfg = dc.make_config(v, "base2012", "asimov")
    ref = json.loads((A8_ROOT / dc.CFG_REL / f"r2_cholis_{v}_asimov.json").read_text())
    assert set(dc.compare(cfg, ref)["differ"]) <= {"name", "mcmc_dir", "_comment", "counts"}


def test_stage2_placeholders_are_refused(tmp_path):
    with pytest.raises(dc.Stage2Missing):
        dc.validate_model("sa50")
    assert dc.main(["--root", str(tmp_path), "configs"]) == 3
    assert not (tmp_path / dc.CFG_REL).exists()


@pytest.mark.parametrize("role,bad", [("gas", "gas_fb_v57_psf"), ("ics", "ics_v57"), ("gas", "nfw_gas_psf"),
                                      ("fb_neg", "bubbles_neg_v57"), ("fb_pos", "fb_neg_v57")])
def test_label_rules(role, bad):
    m = fk.filled_models()
    m["sa50"][role] = bad
    m["sa50"]["templates"][bad] = "0" * 32
    with pytest.raises(ValueError):
        dc.validate_model("sa50", m)


def test_missing_template_md5_is_refused():
    m = fk.filled_models()
    m["sa50"]["templates"].pop(m["sa50"]["gas"])
    with pytest.raises(ValueError, match="md5"):
        dc.validate_model("sa50", m)


def test_plan_gate_first_and_task_counts(tmp_path):
    rows = dc.plan()
    n = 6 + 5 * len(dc.MODELS_3D) + 5 + 13
    assert len(rows) == n == 74
    assert [(r[2], r[1]) for r in rows[:6]] == [("r2_cholis3d_asimov_ii", k) for k in (4, 5, 6)] + \
                                               [("r2_cholis3d_asimov_iii", k) for k in (4, 5, 6)]
    runs = [r[2] for r in rows]
    for m in dc.MODELS_3D:
        assert runs.count(f"r2_cholis3d_ii_{m}") == 5
    assert runs.count(f"r2_cholis3d_i_{dc.SPLIT_MODEL}") == 5 and runs.count(f"r2_cholis3d_iii_{dc.SPLIT_MODEL}") == 13
    # priority order of the (ii) runs (26 Oct 2026): headline tier first
    ii = list(dict.fromkeys(r for r in runs if r.startswith("r2_cholis3d_ii_")))
    assert ii == [f"r2_cholis3d_ii_{m}" for m in dc.MODELS_3D] and dc.MODELS_3D[:3] == ("sa50_r12", "sa50_f98", "sa0_r12")
    m = fk.filled_models()
    dc.write_configs(tmp_path, dc.config_specs(), m)
    p = dc.write_manifest(tmp_path, rows)
    body = [l.split("\t") for l in p.read_text().splitlines() if not l.startswith("#")]
    assert len(body) == 74
    for cfg, k, run in body:
        c = json.loads((tmp_path / cfg).read_text())
        assert c["mcmc_dir"] == f"../pixelwise_r2/{run}" and 0 <= int(k) <= 12


def test_3d_config_differs_from_stand_in_only_in_the_roles():
    m = fk.filled_models()
    for v in ("i", "ii", "iii"):
        a, b = dc.make_config(v, "sa50", "data", m), dc.make_config(v, "base2012", "data", m)
        assert set(dc.compare(a, b)["differ"]) <= {"name", "mcmc_dir", "_comment", "init_from_dir", "labels"}
        rmap = dc.role_map("sa50", m)
        assert a["labels"] == [rmap.get(l, l) for l in b["labels"]]
        assert a["init_from_dir"] == f"../global_systematics/r2_cholis3d_seed_{v}_sa50"
    asim = dc.make_config("ii", "sa50", "asimov", m)
    assert asim["counts"].endswith("mock_r2/asimov_cholis3d_ii_sa50_counts.fits")


def test_seeds_rename_roles_and_take_values_in_order_of_preference(tmp_path):
    root, a8runs = tmp_path / "root", tmp_path / "r2cache"
    fk.fake_seeds(root)
    m = fk.filled_models({"sa50": "own/sa50"})
    own_labels = ["gas_v57_sa50_psf", "iso", "ps", "loopA_psf", "loopB_psf", "ics_v57_sa50_psf", dc.HALO,
                  "fb_pos_v57_sa50", "fb_neg_v57_sa50"]
    for k in range(13):
        fk.write_fml(root / "own/sa50", k, own_labels, [2.0, 0.8, 0.7, 2e-13, 3e-14, 0.9, 0.33, 1.1, 0.9])
    fk.write_fml(a8runs / "r2_cholis_ii_data", 5, ["gas_psf", dc.HALO] + dc.CHOLIS, [9, 9, 0.8, 0.07, 1.9])
    labels, f, src = dc.seed_rows_3d("ii", "sa50", 5, root, a8runs, m)
    assert labels == dc.labels_for("ii", "sa50", m)
    val = dict(zip(labels, f))
    assert val["gas_v57_sa50_psf"] == 2.0 and val["ics_v57_sa50_psf"] == 0.9    # own fit, not fig6 or A8
    assert val[dc.HALO] == 0.33 and src[dc.HALO] == "own_fit"
    assert [val[l] for l in dc.CHOLIS] == [0.8, 0.07, 1.9]                       # A8 data fit
    labels0, f0, src0 = dc.seed_rows_3d("ii", "sa50", 0, root, a8runs, m)
    assert [dict(zip(labels0, f0))[l] for l in dc.CHOLIS] == [1.0, 1.0, 1.0]     # no A8 fit at k00
    li, fi, _ = dc.seed_rows_3d("iii", "sa50", 5, root, a8runs, m)
    assert li == dc.labels_for("iii", "sa50", m)
    di = dict(zip(li, fi))
    assert not any(l.startswith("fb_") for l in li)                              # (iii) drops fb templates
    assert all(di[l] == fk.a8.TRUTH[5] for l in dc.A5_LABELS)                    # A5 seed pieces
    dirs = dc.write_seeds(root, "sa50", ["i", "ii", "iii"], a8runs, m)
    for d in dirs:
        assert len(list(d.glob("mcmc_results_k*.npz"))) == 13 and (d / "provenance.json").exists()
        z = np.load(d / "mcmc_results_k05.npz", allow_pickle=True)
        assert set(z.files) == {"labels", "f_ml"}


def test_template_md5_list(tmp_path):
    m = fk.filled_models()
    (tmp_path / "jobs").mkdir()
    p = dc.write_template_md5(tmp_path, ["sa50"], m)
    lines = p.read_text().splitlines()
    assert len(lines) == 4 and all(l.startswith("0" * 32 + "  fermi_data/totani/processed/templates/mu_") for l in lines)
    assert dc.write_template_md5(tmp_path, ["base2012"], m).read_text() == ""


def test_tiers_stage_separately():
    t1 = dc.plan(dc.TIERS[1], headline=True)
    assert len(t1) == 6 + 15 + 5 + 13 and t1[0][2] == "r2_cholis3d_asimov_ii"
    t2 = dc.plan(dc.TIERS[2], headline=False)
    assert len(t2) == 15 and not any("asimov" in r[2] or "_i_" in r[2] or "_iii_" in r[2] for r in t2)
    assert set(dc.TIERS[1]) | set(dc.TIERS[2]) | set(dc.TIERS[3]) == set(dc.MODELS_3D)
    assert dc.config_specs(dc.TIERS[3], headline=False) == [("ii", m, "data") for m in dc.TIERS[3]]
