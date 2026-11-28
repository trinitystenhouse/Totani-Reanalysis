import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import r085_3d as R  # noqa: E402
import da8_configs as dc  # noqa: E402

M = "sa50_r12"


def ours_cfg(kind="own"):
    labs = [f"gas_v57_{M}_psf", "iso", "ps", "loopA_psf", "loopB_psf", f"ics_v57_{M}_psf"]
    labs += ([R.HALO80] if kind != "nohalo" else []) + [f"fb_pos_v57_{M}", f"fb_neg_v57_{M}"]
    return {"base_config": "base_pixelwise.json", "name": f"pixelwise_r2_g3d_{kind}_{M}",
            "mcmc_dir": f"../pixelwise_r2/r2_g3d_{kind}_{M}", "init_from_dir": f"../global_systematics/r2_g3d_seed_{kind}_{M}",
            "negative_keys": ["nfw", "fb_neg"], "labels": labs}


def test_defaults_untouched():
    assert R.HALO80 == dc.HALO and "R08_" in R.HALO80 and "R08.5" in R.HALO85 and R.HALO80 != R.HALO85
    assert R.RHO25_80 != R.RHO25_85


def test_transform_only_swaps_what_depends_on_r0():
    c = ours_cfg()
    t = R.transform_config(c, f"r2_g3d_own_{M}", M, True)
    assert [l for l in t["labels"] if l not in c["labels"]] == [R.HALO85, f"fb_pos_v57_{M}_R085", f"fb_neg_v57_{M}_R085"]
    assert t["labels"][:6] == c["labels"][:6] and len(t["labels"]) == len(c["labels"])
    assert t["name"].endswith("_R085") and t["mcmc_dir"].endswith("_R085") and t["init_from_dir"].endswith("_R085")
    same = {k for k in c if k not in ("labels", "name", "mcmc_dir", "init_from_dir")}
    assert all(t[k] == c[k] for k in same)
    assert c == ours_cfg()          # the input is not mutated


def test_nohalo_twin_only_gets_the_bubbles():
    t = R.transform_config(ours_cfg("nohalo"), f"r2_g3d_nohalo_{M}", M, True, halo=False)
    assert R.HALO85 not in t["labels"] and t["labels"][-2:] == [f"fb_pos_v57_{M}_R085", f"fb_neg_v57_{M}_R085"]


def test_cholis_swaps_the_halo_only():
    c = {"init_from_dir": "../global_systematics/s", "labels": ["gas_psf", R.HALO80, "chz_flat_x_psf"], "name": "n", "mcmc_dir": "d"}
    t = R.transform_config(c, "r2_chzb_x", None, False)
    assert t["labels"] == ["gas_psf", R.HALO85, "chz_flat_x_psf"]


def test_refuses_missing_duplicate_or_repeated():
    c = ours_cfg()
    with pytest.raises(ValueError):
        R.transform_config(ours_cfg("nohalo"), "x", M, True)            # no halo to swap
    c["labels"].append(R.HALO80)
    with pytest.raises(ValueError):
        R.transform_config(c, "x", M, True)                             # two halos
    with pytest.raises(ValueError):
        R.new_run("r2_x_R085")


def test_seed_relabel(tmp_path):
    src = tmp_path / "seed"
    src.mkdir()
    for k in (3, 4):
        np.savez(src / f"mcmc_results_k{k:02d}.npz", labels=np.array(["a", R.HALO80, f"fb_pos_v57_{M}"], dtype=object),
                 f_ml=np.array([1.0, 0.35, 0.5]))
    assert R.relabel_seed(src, tmp_path / "dst", R.label_map(M, True)) == 2
    z = np.load(tmp_path / "dst/mcmc_results_k04.npz", allow_pickle=True)
    assert [str(x) for x in z["labels"]] == ["a", R.HALO85, f"fb_pos_v57_{M}_R085"] and list(z["f_ml"]) == [1.0, 0.35, 0.5]
    with pytest.raises(FileNotFoundError):
        R.relabel_seed(tmp_path / "empty", tmp_path / "d2", {})


def test_member_end_to_end(tmp_path):
    root = tmp_path
    (root / R.CFG).mkdir(parents=True)
    (root / R.GSYS).mkdir(parents=True)
    for kind in ("own", "nohalo"):
        json.dump(ours_cfg(kind), open(root / R.CFG / f"r2_g3d_{kind}_{M}.json", "w"))
        d = root / R.GSYS / f"r2_g3d_seed_{kind}_{M}"
        d.mkdir()
        labs = ours_cfg(kind)["labels"]
        np.savez(d / "mcmc_results_k05.npz", labels=np.array(labs, dtype=object), f_ml=np.ones(len(labs)))
    rows = R.ours_member(root, M)
    assert len(rows) == 18 and rows[0].endswith(f"r2_g3d_own_{M}_R085") and rows[-1].split("\t")[1] == "7"
    assert (root / R.CFG / f"r2_g3d_own_{M}_R085.json").exists()
    assert not (root / R.CFG / f"r2_g3d_own_{M}.json").read_text().count("R085")      # the original is untouched
    p = R.write_manifest(root, "m.tsv", rows, "h")
    assert len(p.read_text().splitlines()) == 19
    with pytest.raises(SystemExit):
        R.write_json(root / R.CFG / f"r2_g3d_own_{M}_R085.json", {"different": 1})   # never overwrites


def test_source_bins(tmp_path):
    (tmp_path / "jobs").mkdir()
    (tmp_path / "jobs/a.tsv").write_text("# c\tb\tr\ncfg\t3\trun_a\ncfg\t5\trun_a\ncfg\t4\trun_b\n")
    assert R.source_bins(tmp_path, "run_a") == (3, 5)
    with pytest.raises(SystemExit):
        R.source_bins(tmp_path, "nope")


def test_plan_counts():
    p = R.plan()
    assert set(p) == set(dc.MODELS_3D) and len(p) == 10
    assert p["sa50_r12"] == {"ours_fits": 18, "gate": 3, "cholis_fits": 18}
    assert p["sa100"]["cholis_fits"] == 0
    assert list(p)[:3] == ["sa50_r12", "sa50_f98", "sa0_r12"]


def test_bubble_background_is_the_only_component_that_changes():
    import d3_pipeline as d3
    a, b = d3.bubble_components(M), R.bubble_components_85(M)
    assert [x for x, y in zip(a, b) if x != y] == [d3._rb().RHO25] and R.RHO25_85 in b
    assert len(a) == len(b)


def test_every_cholis_halo_fit_has_an_unchanged_nohalo_twin():
    for runs in R.CHOLIS.values():
        for r in runs:
            assert r in R.CHOLIS_NOHALO and "nohalo" in R.CHOLIS_NOHALO[r]


def _cube(path, scale, n=40):
    from astropy.io import fits
    from astropy.wcs import WCS
    w = WCS(naxis=2)
    w.wcs.ctype = ["GLON-CAR", "GLAT-CAR"]
    w.wcs.crval = [0, 0]
    w.wcs.crpix = [n / 2 + 0.5, n / 2 + 0.5]
    w.wcs.cdelt = [-3.0, 3.0]
    yy, xx = np.mgrid[0:n, 0:n]
    base = 1.0 + 0.1 * np.sin(xx / 5.0) + 0.1 * np.cos(yy / 7.0)
    cube = np.stack([base * scale, base * scale * 2, base])
    h = w.to_header()
    fits.PrimaryHDU(cube.astype("float32"), header=h).writeto(path, overwrite=True)


def test_roi_stats_and_validation_criterion(tmp_path):
    t = tmp_path / R.TPL
    t.mkdir(parents=True)
    _cube(t / "a.fits", 1.0)
    _cube(t / "b.fits", 1.005)
    _cube(t / "mask_sources_combined_edep.fits", 1.0)
    s = R.roi_stats(tmp_path, "a.fits", "b.fits")
    assert [round(b["sum_ratio"], 3) for b in s["bins"]] == [1.005, 1.005, 1.0]
    assert abs(s["bins"][0]["pix_ratio_p5_p50_p95"][1] - 1.005) < 1e-4
    # a pure rescaling has shape ratio 1 (revised criterion, 30 Oct): normalisation is not tested
    for b in s["bins"]:
        if b["shape_ratio_p5_p50_p95"]:
            assert all(abs(x - 1) < 1e-6 for x in b["shape_ratio_p5_p50_p95"])   # float32 maps


def test_validation_fails_when_not_run(tmp_path):
    (tmp_path / R.TPL).mkdir(parents=True)
    assert R.validation_ok(tmp_path) is False
