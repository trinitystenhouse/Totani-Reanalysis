"""Tests for ie_envelope.py configs (B8b, 1 Nov 2026)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ie_envelope as ie  # noqa: E402

MEMBER = {"base_config": "base_pixelwise.json", "mcmc_dir": "../pixelwise_r2/M", "init_from_dir": "../g/s",
          "negative_keys": ["nfw", "fb_neg"], "_comment": "x",
          "labels": ["gas_psf", "iso", "ps", "ics_psf", "nfw_NFW_g1_psf", "fb_pos", "fb_neg"]}


def _root(tmp_path):
    cfg = tmp_path / ie.CFG_REL
    cfg.mkdir(parents=True)
    (tmp_path / "jobs").mkdir()
    t = tmp_path / ie.TPL_REL
    t.mkdir(parents=True)
    (t / f"mu_{ie.PIPETEST_LABEL}_counts.fits").write_text("")
    for run, _ in ie.MEMBERS.values():
        c = dict(MEMBER, mcmc_dir=f"../pixelwise_r2/{run}")
        (cfg / f"{run}.json").write_text(json.dumps(c))
    return tmp_path


def test_states(tmp_path):
    r = _root(tmp_path)
    ie.main(["--root", str(r), "configs", "--variant", "own"])
    noh = json.loads((r / ie.CFG_REL / "r2_ie_sa50r12_chzb_noh_own.json").read_text())
    h = json.loads((r / ie.CFG_REL / "r2_ie_sa50r12_chzb_h_own.json").read_text())
    assert not any(ie.is_halo(x) for x in noh["labels"]) and noh["negative_keys"] == ["fb_neg"]
    assert any(ie.is_halo(x) for x in h["labels"]) and h["negative_keys"] == ["nfw", "fb_neg"]
    for c in (noh, h):
        assert c["labels"][-1] == "ie57_sa50_r12_own_psf"
        assert c["init_from_dir"] == "../pixelwise_r2/r2_chzb_44c35636_ii_sa50_r12"
        assert c["negative_keys"]  # never empty: an empty list hangs the runner
    rows = [l for l in (r / "jobs" / "r2_manifest_IE_own.tsv").read_text().splitlines() if not l.startswith("#")]
    assert len(rows) == 104 and len({l.split("\t")[2] for l in rows}) == 8


def test_pipetest_and_models(tmp_path):
    r = _root(tmp_path)
    ie.main(["--root", str(r), "configs", "--pipetest"])
    rows = [l for l in (r / "jobs" / "r2_manifest_IET.tsv").read_text().splitlines() if not l.startswith("#")]
    assert len(rows) == 8 and all(l.split("\t")[1] == "5" for l in rows)
    ie.main(["--root", str(r), "configs", "--variant", "large"])
    c = json.loads((r / ie.CFG_REL / "r2_ie_fig6_chzb_h_large.json").read_text())
    assert c["labels"][-1] == "ie57_baseline2012_large_psf"


def test_electron_never_negative():
    bad = dict(MEMBER, negative_keys=["nfw", "ie57"])
    with pytest.raises(SystemExit):
        ie.make_config(bad, "M", "m", "h", "ie57_x_own_psf", "r")
