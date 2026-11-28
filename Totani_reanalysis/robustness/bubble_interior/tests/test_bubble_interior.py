import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bubble_interior as bi  # noqa: E402


def test_configs_and_manifest(tmp_path):
    c = tmp_path / bi.CFG_REL
    c.mkdir(parents=True)
    (tmp_path / "jobs").mkdir()
    for run, labs, neg in (("r2_mask_default", ["gas_psf", bi.HALO, "fb_pos", "fb_neg"], ["nfw", "fb_neg"]),
                           ("r2_fig4_edep", ["gas_psf", "fb_pos", "fb_neg"], ["fb_neg"])):
        (c / f"{run}.json").write_text(json.dumps({"labels": labs, "negative_keys": neg}))

    class A:
        root = tmp_path
    assert bi.cmd_configs(A) == 0
    lines = [l for l in (tmp_path / "jobs" / "r2_manifest_BINT.tsv").read_text().splitlines() if not l.startswith("#")]
    assert len(lines) == 58 and lines[0].split("\t")[2] == "r2_bint_fbflat_asimov"
    cfg = json.loads((c / "r2_bint_chzflatE_halo.json").read_text())
    assert cfg["labels"][-1] == "chz_flat_44c35636_psf" and "chz_flat_44c35636_psf" in cfg["negative_keys"]
    a = json.loads((c / "r2_bint_fbflat_asimov.json").read_text())
    assert a["counts"].endswith("asimov_fig6_counts.fits") and bi.HALO in a["labels"]
    n = json.loads((c / "r2_bint_fbflat_nohalo.json").read_text())
    assert bi.HALO not in n["labels"] and n["labels"][-1] == "fb_flat"


def test_psi_configs(tmp_path):
    c = tmp_path / bi.CFG_REL
    c.mkdir(parents=True)
    (tmp_path / "jobs").mkdir()
    labs = ["gas_psf"] + bi.PSI_PIECES + ["fb_pos", "fb_neg"]
    (c / "r2_psi_data.json").write_text(json.dumps({"labels": labs, "negative_keys": ["nfw", "fb_neg"]}))
    (c / "r2_psi_asimov.json").write_text(json.dumps({"labels": labs, "negative_keys": ["nfw", "fb_neg"], "counts": "mock.fits"}))

    class A:
        root = tmp_path
    assert bi.cmd_configs_psi(A) == 0
    lines = [l for l in (tmp_path / "jobs" / "r2_manifest_BINTPSI.tsv").read_text().splitlines() if not l.startswith("#")]
    assert len(lines) == 32 and lines[0].split("\t")[2] == "r2_bint_fbflat_psi_asimov"
    a = json.loads((c / "r2_bint_chzflatE_psi_asimov.json").read_text())
    assert a["counts"] == "mock.fits" and a["labels"][-1] == "chz_flat_44c35636_psf"


def test_env_members_and_task_count():
    import bubble_interior as bi
    assert len(bi.ENV_MEMBERS) == 11
    assert bi.ENV_MEMBERS["so_z6"][2] is None          # null-mock gate, stated as weaker in the scope note
    n = sum(len(bi.GATE_BINS) + 2 * len(bi.ALL) for _ in bi.ENV_MEMBERS)
    assert n == 319
