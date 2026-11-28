"""Tests for d3_pipeline.py: the D3 own fits on GALPROP v57 3D foregrounds and the bubble ladder."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest
from astropy.io import fits

import a8_cholis_templates as a8
import d3_pipeline as d3
import da8_configs as dc
import da8_fake as fk


def registered(models=None):
    """MODELS with every 3D row filled by the d3 label rule (as `register` would)."""
    m = copy.deepcopy(dc.MODELS if models is None else models)
    for name in dc.MODELS_3D:
        labs = d3.labels_of(name)
        m[name].update(labs)
        m[name]["templates"] = {lab: "0" * 32 for lab in labs.values()}
        m[name]["own_fit_seed"] = m[name]["own_fit_run"] = f"own/{name}"
    return m


def test_label_rule_passes_the_da8_checks():
    m = registered()
    for name in dc.MODELS_3D:
        dc.validate_model(name, m)
        assert dc.role_map(name, m)["gas_psf"] == f"gas_v57_{name}_psf"


def test_register_writes_registry_and_da8_reads_it(tmp_path):
    tdir, reg = tmp_path / "tpl", tmp_path / "d3_models.json"
    tdir.mkdir()
    for lab in d3.labels_of("sa50_r12").values():
        (tdir / f"mu_{lab}_counts.fits").write_bytes(lab.encode())
    row = d3.register("sa50_r12", tdir, reg)
    assert row["templates"]["fb_pos_v57_sa50_r12"] == dc.md5(tdir / "mu_fb_pos_v57_sa50_r12_counts.fits")
    assert row["own_fit_run"].endswith("pixelwise_r2/r2_g3d_own_sa50_r12")
    m = dc.load_registered(copy.deepcopy(dc.MODELS), reg)
    dc.validate_model("sa50_r12", m)
    with pytest.raises(dc.Stage2Missing):
        dc.validate_model("sa50_f98", m)
    reg.write_text(json.dumps({"base2012": row}))
    with pytest.raises(ValueError):
        dc.load_registered(copy.deepcopy(dc.MODELS), reg)


def test_register_refuses_missing_template(tmp_path):
    with pytest.raises(SystemExit):
        d3.register("sa50_r12", tmp_path, tmp_path / "r.json")


def test_own_config_is_the_fig6_setup_with_roles_swapped():
    m = registered()
    base = d3.make_config("base2012", "own", m)
    assert base["labels"] == d3.FIG6_LABELS                      # the published fig6 labels, in order
    assert base["ext_mask"].endswith("mask_sources_combined_edep.fits")
    assert base["negative_keys"] == ["nfw", "fb_neg"] and base["base_config"] == "base_pixelwise.json"
    assert "counts" not in base
    own = d3.make_config("sa50_r12", "own", m)
    assert own["labels"] == ["gas_v57_sa50_r12_psf", "iso", "ps", "loopA_psf", "loopB_psf", "ics_v57_sa50_r12_psf",
                             dc.HALO, "fb_pos_v57_sa50_r12", "fb_neg_v57_sa50_r12"]
    assert own["mcmc_dir"] == "../pixelwise_r2/r2_g3d_own_sa50_r12"
    assert own["init_from_dir"] == "../global_systematics/r2_g3d_seed_own_sa50_r12"
    for k in ("ext_mask", "include_disk", "disk_cut", "roi_lat", "negative_keys", "energy_bin_workers"):
        assert own[k] == base[k]
    nh = d3.make_config("sa50_r12", "nohalo", m)
    assert dc.HALO not in nh["labels"] and len(nh["labels"]) == 8
    asim = d3.make_config("sa50_r12", "asimov", m)
    assert asim["counts"].endswith("mock_r2/asimov_g3d_own_sa50_r12_counts.fits")


def test_seeds_are_fig6_fml_renamed(tmp_path, monkeypatch):
    m = registered()
    monkeypatch.setattr(dc, "MODELS", m)
    fk.fake_seeds(tmp_path)
    dirs = d3.write_seeds(tmp_path, "sa50_r12", m)
    assert [d.name for d in dirs] == ["r2_g3d_seed_own_sa50_r12", "r2_g3d_seed_nohalo_sa50_r12"]
    own = dc._fml(dirs[0], 5)
    fig6 = dc._fml(tmp_path / dc.GSYS_REL / "r2_fig6_seed", 5)
    assert own["gas_v57_sa50_r12_psf"] == fig6["gas_psf"] and own[dc.HALO] == fig6[dc.HALO]
    assert own["fb_neg_v57_sa50_r12"] == fig6["fb_neg"]
    assert dc.HALO not in dc._fml(dirs[1], 5)


def test_plan_priority_order_and_counts():
    rows = d3.plan(dc.TIERS[1])
    assert len(rows) == 3 * (13 + 5)
    order = list(dict.fromkeys(r[2] for r in rows))
    assert order == ["r2_g3d_own_sa50_r12", "r2_g3d_nohalo_sa50_r12", "r2_g3d_own_sa50_f98",
                     "r2_g3d_nohalo_sa50_f98", "r2_g3d_own_sa0_r12", "r2_g3d_nohalo_sa0_r12"]
    assert [k for _, k, r in rows if r == "r2_g3d_nohalo_sa50_r12"] == [3, 4, 5, 6, 7]
    assert [r[1] for r in d3.gate_plan(["sa50_r12"])] == [4, 5, 6]


def test_gate_mock_terms_halo_at_truth(tmp_path):
    m = registered()
    fk.fake_seeds(tmp_path)
    labs = d3.own_labels("sa50_r12", "own", m)
    for k in range(13):
        fk.write_fml(tmp_path / "own/sa50_r12", k, labs, [2.0, 0.8, 0.7, 2e-13, 3e-14, 0.9, 0.12, 1.1, 0.9])
    rows = d3.mock_terms("sa50_r12", tmp_path, m)
    for k, t in a8.TRUTH.items():
        d = {l: (v, s) for l, v, s in rows[k]}
        assert d[dc.HALO][0] == pytest.approx(t) and d["gas_v57_sa50_r12_psf"] == (2.0, "own fit f_ml")
    with pytest.raises(SystemExit):
        d3.mock_terms("sa50_f98", tmp_path, m)
    (tmp_path / "own/sa50_r12/mcmc_results_k00.npz").unlink()          # a plane the gate never fits
    rows = d3.mock_terms("sa50_r12", tmp_path, m)
    assert dict((l, s) for l, _, s in rows[0])["gas_v57_sa50_r12_psf"].startswith("fig6 f_ml (own fit missing")
    (tmp_path / "own/sa50_r12/mcmc_results_k05.npz").unlink()          # a gate plane: refused
    with pytest.raises(SystemExit):
        d3.mock_terms("sa50_r12", tmp_path, m)


def _mask_file(path, arr):
    h = fits.Header()
    h.update(CTYPE1="GLON-CAR", CTYPE2="GLAT-CAR", CDELT1=-1.0, CDELT2=1.0, CRPIX1=60.5, CRPIX2=60.5,
             CRVAL1=0.0, CRVAL2=0.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(arr.astype(np.uint8), header=h).writeto(path)


def test_compare_bubbles_iou(tmp_path, monkeypatch):
    work, tpl = tmp_path / "work", tmp_path / "tpl"
    monkeypatch.setattr(d3, "TEMPLATES", tpl)
    ref = np.zeros((120, 120), bool)
    ref[70:110, 40:80] = True                      # north lobe, 40 x 40
    neg = np.zeros_like(ref)
    neg[10:50, 40:80] = True
    _mask_file(tpl / "fb_pos_mask.fits", ref)
    _mask_file(tpl / "fb_neg_mask.fits", neg)
    shifted = np.zeros_like(ref)
    shifted[70:110, 60:100] = True                 # half overlap: IoU 1/3
    for v, (p, n) in {"iem_sl_z6": (ref, neg), "v57_sa50_r12": (shifted, neg)}.items():
        _mask_file(work / v / "fb_pos_mask.fits", p)
        _mask_file(work / v / "fb_neg_mask.fits", n)
    r = d3.compare_bubbles(["sa50_r12", "sa50_f98"], work, tmp_path / "o.json", tmp_path / "f.pdf")
    assert r["rows"]["totani_repro"]["pos"]["iou_vs_totani_repro"] == 1.0
    assert r["rows"]["iem_sl_z6"]["pos"]["iou_vs_totani_repro"] == 1.0
    assert r["rows"]["sa50_r12"]["pos"]["iou_vs_totani_repro"] == pytest.approx(1 / 3)
    assert r["rows"]["sa50_r12"]["neg"]["iou_vs_totani_repro"] == 1.0
    assert "missing" in r["rows"]["sa50_f98"]["pos"] and "missing" in r["rows"]["base2012v57"]["pos"]
    assert r["rows"]["sa50_r12"]["pos"]["b_max_north_deg"] > 40
    assert (tmp_path / "f.pdf").stat().st_size > 0 and json.loads((tmp_path / "o.json").read_text())


def test_templates_cmds_find_exactly_one_file(tmp_path):
    for p in ("pi0_decay_healpix_57_x.gz", "bremss_healpix_57_x.gz", "ics_isotropic_healpix_57_x.gz",
              "bremss_H2R_ring_1_healpix_57_x.gz"):
        (tmp_path / p).write_bytes(b"")
    cmds = d3.templates_cmds("sa50_r12", tmp_path, "dnde", 128, "RING", None, tmp_path / "out")
    conv = cmds[0]
    assert conv[conv.index("--tag") + 1] == "v57_sa50_r12"
    assert conv[conv.index("--bremss-file") + 1].endswith("bremss_healpix_57_x.gz")
    assert cmds[1][-1].endswith("mu_gas_v57_sa50_r12_psf_counts.fits")
    (tmp_path / "ics_isotropic_healpix_57_y.gz").write_bytes(b"")
    with pytest.raises(SystemExit):
        d3.templates_cmds("sa50_r12", tmp_path, "dnde", 128, "RING", None)


def test_cli_refuses_unregistered_tier(capsys):
    assert d3.main(["configs", "--tier", "1"]) == 3
    assert "refused" in capsys.readouterr().out
