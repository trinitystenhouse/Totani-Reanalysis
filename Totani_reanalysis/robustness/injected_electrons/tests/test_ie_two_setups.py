"""Tests for ie_two_setups.py configs (17 Nov 2026). Synthetic base configs, nothing is run."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ie_two_setups as t2  # noqa: E402

HALO = "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf"
OURS = {"labels": ["gas_psf", "iso", "ps", "ics_psf", HALO, "fb_pos", "fb_neg"], "negative_keys": ["nfw", "fb_neg"],
        "mcmc_dir": "../pixelwise_r2/X", "init_from_dir": "../g/s"}
OURS_NOH = {"labels": [x for x in OURS["labels"] if x != HALO], "negative_keys": ["fb_neg"], "mcmc_dir": "../pixelwise_r2/Y"}
CHZ = {"labels": ["gas_psf", "iso", "ps", "ics_psf", HALO, "chz_flat_44c35636_psf", "chz_inner_44c35636_psf"],
       "negative_keys": ["nfw"], "mcmc_dir": "../pixelwise_r2/Z"}


def _root(tmp_path, with_sa50_asimov=True):
    cfg = tmp_path / t2.CFG_REL
    cfg.mkdir(parents=True)
    (tmp_path / "jobs").mkdir()
    for m, (halo, nohalo, asim, _mock) in t2.MEMBERS.items():
        chz = m in t2.CHZ_MEMBERS
        (cfg / f"{halo}.json").write_text(json.dumps(CHZ if chz else OURS))
        noh = dict(CHZ, labels=[x for x in CHZ["labels"] if x != HALO], negative_keys=["fb_neg"]) if chz else OURS_NOH
        (cfg / f"{nohalo}.json").write_text(json.dumps(noh))
        if asim and with_sa50_asimov:
            (cfg / f"{asim}.json").write_text(json.dumps(dict(OURS, counts="mock.fits")))
    return tmp_path


def _man(r, tag="IE2"):
    return [l for l in (r / "jobs" / f"r2_manifest_{tag}.tsv").read_text().splitlines() if not l.startswith("#")]


def _cfg(r, run):
    return json.loads((r / t2.CFG_REL / f"{run}.json").read_text())


def test_counts_and_gate_first(tmp_path):
    r = _root(tmp_path)
    assert t2.main(["--root", str(r), "configs"]) == 0
    rows = _man(r)
    # 16 member-setup-template combinations x 3 states x 13 bins, plus 12 gate combinations (4 CHZ gates have no mock) x 3 bins
    assert len(rows) == 16 * 3 * 13 + 12 * 3
    assert rows[0].split("\t")[2].endswith("_asimov") and rows[35].split("\t")[2].endswith("_asimov")
    assert not rows[36].split("\t")[2].endswith("_asimov")
    missing = (r / "jobs" / "r2_manifest_IE2_missing_gates.txt").read_text().split()
    assert len(missing) == 4 and all("chz" in m for m in missing)
    assert len({l.split("\t")[2] for l in rows}) == 16 * 3 + 12


def test_chz_members_have_no_interior_setup(tmp_path):
    r = _root(tmp_path)
    t2.main(["--root", str(r), "configs"])
    runs = {l.split("\t")[2] for l in _man(r)}
    assert not any(("fig6_chz_IO" in x or "fig6_chz_IE" in x or "sa50r12_chz_IO" in x or "sa50r12_chz_IE" in x) for x in runs)
    assert "r2_ie2_fig6_ours_IE_M3_noh" in runs and "r2_ie2_sa50r12_chz_H_L6_hs" in runs


def test_states(tmp_path):
    r = _root(tmp_path)
    t2.main(["--root", str(r), "configs"])
    tpl = t2.TEMPLATES["L6"]
    h, noh, hs = (_cfg(r, f"r2_ie2_fig6_ours_H_L6_{s}") for s in ("h", "noh", "hs"))
    assert any(t2.is_halo(x) for x in h["labels"]) and h["labels"][-1] == tpl and tpl not in " ".join(h["negative_keys"])
    assert not any(t2.is_halo(x) for x in noh["labels"]) and noh["labels"][-1] == tpl and noh["negative_keys"] == ["fb_neg"]
    assert tpl in hs["negative_keys"] and any(t2.is_halo(x) for x in hs["labels"])
    for c in (h, noh, hs):
        assert c["negative_keys"] and "component_bounds" not in c
    a = _cfg(r, "r2_ie2_sa50r12_ours_H_L6_asimov")
    assert a["counts"] == "mock.fits" and tpl in a["negative_keys"]
    a6 = _cfg(r, "r2_ie2_fig6_ours_H_M3_asimov")
    assert a6["counts"].endswith("asimov_fig6_counts.fits")


def test_interior_setups(tmp_path):
    r = _root(tmp_path)
    t2.main(["--root", str(r), "configs"])
    io = _cfg(r, "r2_ie2_fig6_ours_IO_L6_h")
    assert io["labels"][-2:] == ["fb_flat", t2.TEMPLATES["L6"]] and "fb_flat" in io["negative_keys"]
    assert io["init_from_dir"] == "../pixelwise_r2/r2_bint_fbflat_halo"
    ie_noh = _cfg(r, "r2_ie2_fig6_ours_IE_M3_noh")
    assert ie_noh["labels"][-2:] == ["chz_flat_44c35636_psf", t2.TEMPLATES["M3"]]
    assert not any(t2.is_halo(x) for x in ie_noh["labels"]) and ie_noh["init_from_dir"] == "../pixelwise_r2/r2_bint_chzflatE_nohalo"
    # sa50 R12 outline E has no earlier interior run: it is seeded from the member's own run
    s = _cfg(r, "r2_ie2_sa50r12_ours_IE_L6_h")
    assert s["init_from_dir"] == "../pixelwise_r2/r2_g3d_own_sa50_r12"
    assert _cfg(r, "r2_ie2_sa50r12_ours_IO_L6_h")["init_from_dir"] == "../pixelwise_r2/r2_bintenv_sa50_r12_halo"
    # the interior config of the asimov gate keeps the interior label and the mock
    ia = _cfg(r, "r2_ie2_fig6_ours_IO_L6_asimov")
    assert "fb_flat" in ia["labels"] and ia["counts"].endswith("asimov_fig6_counts.fits")


def test_validation_configs(tmp_path):
    r = _root(tmp_path)
    t2.main(["--root", str(r), "configs", "--validation"])
    rows = _man(r, "IE2V")
    assert len(rows) == 9
    c = _cfg(r, "r2_ie2v_fig6_ours_H_L6_th0p3")
    lo, hi = c["component_bounds"][t2.TEMPLATES["L6"]]
    assert lo < 0.3 < hi and hi - lo < 0.01 and "PROVISIONAL" in c["_comment"]
    z = _cfg(r, "r2_ie2v_fig6_ours_H_L6_th0")["component_bounds"][t2.TEMPLATES["L6"]]
    assert z[0] < 0 < z[1]


def test_electron_sign_guard(tmp_path):
    r = _root(tmp_path)
    p = r / t2.CFG_REL / "r2_mask_default.json"
    p.write_text(json.dumps(dict(OURS, negative_keys=["nfw", "hardic"])))
    with pytest.raises(SystemExit):
        t2.make_config(r, "fig6_ours", "H", "L6", "h")


def test_missing_base_stops(tmp_path):
    r = _root(tmp_path)
    (r / t2.CFG_REL / "r2_fig4_edep.json").unlink()
    with pytest.raises(SystemExit):
        t2.make_config(r, "fig6_ours", "H", "L6", "noh")
