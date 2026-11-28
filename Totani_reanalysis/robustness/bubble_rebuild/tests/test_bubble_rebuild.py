"""bubble_rebuild.py: sky filling, task list, config label rewiring."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bubble_rebuild as br  # noqa: E402


def test_build_sky_fills_only_high_latitude():
    lat = np.array([[-20.0, -5.0, 0.0, 5.0, 20.0]])
    data = np.full((2, 1, 5), 7.0)
    truth = np.full((2, 1, 5), 3.0)
    out = br.build_sky(data, truth, lat)
    assert (out[:, 0, [0, 4]] == 3.0).all() and (out[:, 0, 1:4] == 7.0).all()
    p = br.build_sky(data, truth, lat, seed=[1, 2, 3])
    assert (p[:, 0, 1:4] == 7.0).all()


def test_tasks_and_manifest_size():
    t = br.rebuild_tasks()
    assert t[0] == (None, None) and len(t) == 1 + 3 * (1 + br.N_POISSON)
    assert len(br.fit_rows()) * len(br.FIT_BINS) + 3 == 291


def test_fit_config_rewires_bubbles(tmp_path):
    cdir = tmp_path / br.CFG_REL
    cdir.mkdir(parents=True)
    for run, labs, neg in (("r2_mask_default", ["gas_psf", br.HALO, "fb_pos", "fb_neg"], ["nfw", "fb_neg"]),
                           ("r2_fig4_edep", ["gas_psf", "fb_pos", "fb_neg"], ["fb_neg"])):
        (cdir / f"{run}.json").write_text(json.dumps({"labels": labs, "negative_keys": neg}))
    run, cfg = br.fit_config(tmp_path, "null_chz", 3, "rebuilt", "halo")
    assert run == "r2_brb_null_chz_p03_rebuilt_halo"
    assert cfg["labels"][-2:] == ["fb_pos_brb_null_chz_p03", "fb_neg_brb_null_chz_p03"]
    assert "fb_neg_brb_null_chz_p03" in cfg["negative_keys"] and "nfw" in cfg["negative_keys"]
    assert cfg["counts"].endswith("brb_null_chz_p03_counts.fits")
    run, cfg = br.fit_config(tmp_path, "inj_ours", None, "fixed", "nohalo")
    assert cfg["labels"][-2:] == ["fb_pos", "fb_neg"] and run.endswith("asimov_fixed_nohalo")
