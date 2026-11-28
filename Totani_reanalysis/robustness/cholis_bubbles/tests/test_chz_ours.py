"""chz_ours.py configs, seeds and gate mock on a tiny fake mini repo."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chz_ours as co  # noqa: E402

TAG = co.PUBLISHED_TAG


def fake_root(tmp: Path, model: str = "sa50_r12"):
    r = tmp / "mini"
    h = fits.Header()
    h["CTYPE1"], h["CTYPE2"] = "GLON-CAR", "GLAT-CAR"
    h["CRPIX1"] = h["CRPIX2"] = 10.5
    h["CRVAL1"] = h["CRVAL2"] = 0.0
    h["CDELT1"], h["CDELT2"] = -6.0, 6.0
    eb = fits.BinTableHDU.from_columns([fits.Column("E_MIN", "E", array=np.arange(1.0, 14.0) * 1e6),
                                        fits.Column("E_MAX", "E", array=np.arange(2.0, 15.0) * 1e6)], name="EBOUNDS")
    cnt = r / "fermi_data/totani/processed/counts_ccube_1000to1000000.fits"
    cnt.parent.mkdir(parents=True)
    fits.HDUList([fits.PrimaryHDU(np.zeros((13, 20, 20), np.float32), header=h), eb]).writeto(cnt)
    tdir = r / co.TPL_REL
    tdir.mkdir(parents=True)
    ref_run, ref_seed = co.reference_run(model)
    labels = ["gas_v57_x_psf", "iso", co.a8.HALO] + list(co.PUBLIC.values())
    rng = np.random.default_rng(1)
    for lab in labels + [f"{v}{s}" for v in co.builder_labels(TAG).values() for s in ("",)] + \
            [v[:-4] for v in co.builder_labels(TAG).values()]:
        scale = 2.0 if lab.startswith("cholis") else 1.0
        fits.PrimaryHDU(rng.uniform(1, 2, (13, 20, 20)) * scale).writeto(tdir / f"mu_{lab}_counts.fits", overwrite=True)
    cfg = {"_comment": "ref", "base_config": "base_pixelwise.json", "name": "x", "mcmc_dir": "x",
           "init_from_dir": f"../global_systematics/{ref_seed}", "negative_keys": ["nfw", "fb_neg"], "labels": labels}
    (r / co.CFG_REL).mkdir(parents=True)
    (r / co.CFG_REL / f"{ref_run}.json").write_text(json.dumps(cfg))
    d = r / co.RUNS_REL / ref_run
    d.mkdir(parents=True)
    for k in range(13):
        np.savez(d / f"mcmc_results_k{k:02d}.npz", labels=np.array(labels, dtype=object),
                 f_ml=np.array([1.1, 0.9, 0.3, 0.6, 0.2, 1.5]))
    (r / "jobs").mkdir()
    return r, labels


def test_configs_seeds_and_gate(tmp_path):
    r, labels = fake_root(tmp_path)
    class A: pass
    a = A(); a.root, a.tag, a.model = r, TAG, "sa50_r12"
    assert co.cmd_configs(a) == 0
    rn = co.run_names(TAG, "sa50_r12")
    data = json.loads((r / co.CFG_REL / f"{rn['data']}.json").read_text())
    noh = json.loads((r / co.CFG_REL / f"{rn['nohalo']}.json").read_text())
    bl = co.builder_labels(TAG)
    assert data["labels"] == ["gas_v57_x_psf", "iso", co.a8.HALO, bl["flat"], bl["inner"], bl["cocoons"]]
    assert co.a8.HALO not in noh["labels"] and "nfw" not in noh["negative_keys"] and "fb_neg" in noh["negative_keys"]
    z = np.load(r / co.GSYS_REL / rn["seed"] / "mcmc_results_k05.npz", allow_pickle=True)
    f = dict(zip(z["labels"], z["f_ml"]))
    # public templates are 2x the builder ones -> builder seed = public f_ml x ~2
    assert f[bl["flat"]] == pytest.approx(0.6 * 2.0, rel=0.05)
    assert f["gas_v57_x_psf"] == pytest.approx(1.1)
    man = (r / "jobs" / f"r2_manifest_CHZB_{TAG[:8]}_sa50_r12.tsv").read_text().splitlines()
    assert len([l for l in man if not l.startswith("#")]) == 10
    # gate: needs the data fit at k04-k06
    with pytest.raises(SystemExit):
        co.cmd_gate(a)
    d = r / co.RUNS_REL / rn["data"]
    d.mkdir(parents=True)
    for k in (4, 5, 6):
        np.savez(d / f"mcmc_results_k{k:02d}.npz", labels=np.array(data["labels"], dtype=object),
                 f_ml=np.array([1.0, 1.0, 0.5, 0.5, 0.5, 0.5]))
    assert co.cmd_gate(a) == 0
    mock = fits.getdata(r / co.MOCK_REL / f"asimov_{rn['asimov']}_counts.fits")
    tdir = r / co.TPL_REL
    want = sum(c * fits.getdata(tdir / f"mu_{l}_counts.fits")[5] for l, c in
               zip(data["labels"], [1.0, 1.0, co.TRUTH[5], 0.5, 0.5, 0.5]))
    assert np.allclose(mock[5], want, rtol=1e-5)
    acfg = json.loads((r / co.CFG_REL / f"{rn['asimov']}.json").read_text())
    assert acfg["counts"].endswith(f"asimov_{rn['asimov']}_counts.fits") and acfg["labels"] == data["labels"]


def test_published_tag():
    assert co.PUBLISHED_TAG == "44c35636"


# ----------------------------------------------------------------------------- envelope reference fallback

NEW = "fb69381f"


def fake_envelope_root(tmp: Path, model: str = "sa50_f98"):
    """Mini repo with no r2_cholis3d_ii_<model>: only the envelope item 3 fit with the published builder set."""
    r = tmp / "mini"
    r2, _ = fake_root(tmp, "sa50_r12")
    run, seed = co.envelope_reference(model)
    old = co.builder_labels(TAG)
    labels = ["gas_v57_x_psf", "iso", co.a8.HALO] + [old[c] for c in ("flat", "inner", "cocoons")]
    tdir = r / co.TPL_REL
    rng = np.random.default_rng(2)
    for lab in list(co.builder_labels(NEW).values()):
        for base in (lab, lab[:-4]):
            fits.PrimaryHDU(rng.uniform(1, 2, (13, 20, 20))).writeto(tdir / f"mu_{base}_counts.fits", overwrite=True)
    for lab in old.values():                      # published-geometry builder templates, 2x the new ones
        for base in (lab, lab[:-4]):
            fits.PrimaryHDU(rng.uniform(2, 4, (13, 20, 20))).writeto(tdir / f"mu_{base}_counts.fits", overwrite=True)
    cfg = {"_comment": "env", "base_config": "base_pixelwise.json", "name": "x", "mcmc_dir": "x",
           "init_from_dir": f"../global_systematics/{seed}", "negative_keys": ["nfw"], "labels": labels}
    (r / co.CFG_REL / f"{run}.json").write_text(json.dumps(cfg))
    d = r / co.RUNS_REL / run
    d.mkdir(parents=True)
    for k in range(13):
        np.savez(d / f"mcmc_results_k{k:02d}.npz", labels=np.array(labels, dtype=object),
                 f_ml=np.array([1.1, 0.9, 0.3, 0.6, 0.2, 1.5]))
    return r, labels


def test_resolve_reference(tmp_path):
    r, _ = fake_root(tmp_path)                    # has the public fit of sa50_r12
    assert co.resolve_reference(r, "sa50_r12")["kind"] == "public"
    assert co.resolve_reference(r, "fig6")["kind"] == "public"
    assert co.resolve_reference(r, "sa50_f98")["kind"] == "envelope"            # no r2_cholis3d_ii_sa50_f98
    assert co.resolve_reference(r, "sa50_f98")["run"] == f"r2_env_sa50_f98_chzb{TAG}_halo"
    assert co.resolve_reference(r, "sa50_r12", "envelope")["kind"] == "envelope"
    assert co.resolve_reference(r, "sa50_f98", "public")["kind"] == "public"
    with pytest.raises(SystemExit):
        co.resolve_reference(r, "fig6", "envelope")
    with pytest.raises(SystemExit):
        co.resolve_reference(r, "sa50_f98", "nonsense")


def test_configs_from_envelope_reference(tmp_path):
    r, old_labels = fake_envelope_root(tmp_path)
    class A: pass
    a = A(); a.root, a.tag, a.model, a.reference = r, NEW, "sa50_f98", "auto"
    assert co.cmd_configs(a) == 0
    rn = co.run_names(NEW, "sa50_f98")
    data = json.loads((r / co.CFG_REL / f"{rn['data']}.json").read_text())
    noh = json.loads((r / co.CFG_REL / f"{rn['nohalo']}.json").read_text())
    new = co.builder_labels(NEW)
    assert data["labels"] == ["gas_v57_x_psf", "iso", co.a8.HALO, new["flat"], new["inner"], new["cocoons"]]
    assert not any(TAG in l for l in data["labels"])
    assert co.a8.HALO not in noh["labels"] and "nfw" not in noh["negative_keys"]
    assert data["init_from_dir"].endswith(rn["seed"]) and "envelope" not in data["init_from_dir"]
    assert "published-geometry builder components" in data["_comment"]
    z = np.load(r / co.GSYS_REL / rn["seed"] / "mcmc_results_k05.npz", allow_pickle=True)
    f = dict(zip(z["labels"], z["f_ml"]))
    # old templates are 2x the new ones in the ROI sum -> seed = reference f_ml x ~2 (flux preserved)
    assert f[new["flat"]] == pytest.approx(0.6 * 2.0, rel=0.35)
    tdir = r / co.TPL_REL
    from astropy.io import fits as F
    old = co.builder_labels(TAG)
    for c, i in (("flat", 3), ("inner", 4), ("cocoons", 5)):
        sa = F.getdata(tdir / f"mu_{old[c]}_counts.fits")[5]
        sb = F.getdata(tdir / f"mu_{new[c]}_counts.fits")[5]
        ratio = sa.sum() / sb.sum()
        assert ratio == pytest.approx(f[new[c]] / [0.6, 0.2, 1.5][i - 3], rel=0.35)
    assert f["gas_v57_x_psf"] == pytest.approx(1.1)
    man = (r / "jobs" / f"r2_manifest_CHZB_{NEW}_sa50_f98.tsv").read_text().splitlines()
    assert len([l for l in man if not l.startswith("#")]) == 10


def test_public_path_unchanged_when_public_present(tmp_path):
    r, _ = fake_root(tmp_path)
    class A: pass
    a = A(); a.root, a.tag, a.model = r, TAG, "sa50_r12"      # no .reference attribute: default auto
    assert co.cmd_configs(a) == 0
    data = json.loads((r / co.CFG_REL / f"{co.run_names(TAG, 'sa50_r12')['data']}.json").read_text())
    assert "public maps" in data["_comment"]


def test_predict_tag_matches_build_geometry():
    stage_g = Path(__file__).resolve().parents[1] / "stage_g"
    for m, tag in (("sa50_r12", "a179500e"), ("sa50_f98", "fb69381f"), ("sa0_r12", "33177cef")):
        assert co.predict_tag(stage_g / f"stage_g_v57_{m}.json") == tag
