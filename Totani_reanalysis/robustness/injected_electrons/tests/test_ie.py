"""Member config builder (labels, negative keys, fixed label, start restart) and the report on synthetic npz files."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ie_report as ie  # noqa: E402

hc = ie.hc
BASE = json.load(open(hc.cofit_config("bulge_burst_l")))["labels"]


def test_member_labels_fig6_is_the_published_set():
    assert hc.member_labels("fig6", BASE) == (BASE, ["nfw", "fb_neg"])


def test_member_labels_cholis_swaps_bubbles_and_drops_fb_neg_key():
    labs, neg = hc.member_labels("fig6_chz", BASE)
    assert "fb_pos" not in labs and "fb_neg" not in labs and neg == ["nfw"]
    chz = [l for l in labs if l.startswith("chz_")]
    assert chz == ["chz_flat_44c35636_psf", "chz_inner_44c35636_psf", "chz_cocoons_44c35636_psf"]
    assert "hardic_bulge_burst_l" in labs and len(labs) == len(BASE) + 1


def test_member_labels_3d_uses_model_templates():
    labs, neg = hc.member_labels("sa50_r12_ours", BASE)
    assert {"gas_v57_sa50_r12_psf", "ics_v57_sa50_r12_psf", "fb_pos_v57_sa50_r12", "fb_neg_v57_sa50_r12"} <= set(labs)
    assert neg == ["nfw", "fb_neg"]
    labs2, neg2 = hc.member_labels("sa50_r12_chz", BASE)
    assert "gas_v57_sa50_r12_psf" in labs2 and "chz_flat_44c35636_psf" in labs2 and neg2 == ["nfw"]
    with pytest.raises(SystemExit):
        hc.member_labels("nope", BASE)


def test_write_config_member_fixes_the_template_and_defaults_unchanged(tmp_path, monkeypatch):
    p = hc.write_config("bulge_burst_l", 0.0, "fig6_chz")
    try:
        c = json.load(open(p))
        assert c["fix_labels"] == ["hardic_bulge_burst_l"] and c["init_values"] == {"hardic_bulge_burst_l": 0.0}
        assert c["global_dir"].endswith("hardic_coherent/fig6_chz/bulge_burst_l/th0")
        p2 = hc.write_config("bulge_burst_l", 1.0, "fig6_chz", 0.8)
        c2 = json.load(open(p2))
        assert c2["init_scale_from_dir"][0].endswith("fig6_chz/bulge_burst_l/th1") and c2["init_scale_from_dir"][1] == 0.8
        assert c2["global_dir"].endswith("th1_s0p8")
    finally:
        for q in (p, locals().get("p2")):
            if q:
                Path(q).unlink(missing_ok=True)
    pl = hc.write_config("bulge_burst_l", 0.3)                      # the published layout
    try:
        c = json.load(open(pl))
        assert c["global_dir"] == "../../hardic_coherent/bulge_burst_l/th0p3" and "init_scale_from_dir" not in c
        assert c["labels"] == BASE
    finally:
        pl.unlink()


def fake_run(lnls, halo=0.4):
    return {k: {"lnl": lnls[k], "halo": halo, "halo_std": 0.05, "labels": [], "theta": np.zeros(1)} for k in range(13)}


def test_table_readings_and_noise():
    r0 = fake_run([-100.0] * 13, 0.4)
    runs = {0.0: r0, 0.1: fake_run([-100.5] * 13, 0.38), 1.0: fake_run([-102.0] * 13, 0.3)}
    tab = ie.coherent_table(runs, r0)
    assert [r["theta"] for r in tab] == [0.0, 0.1, 1.0]
    assert tab[1]["two_dlnL"] == pytest.approx(-13.0) and tab[1]["halo_ratio_band"] == pytest.approx(0.95)
    rd = ie.ie_readings(tab, noise=2.0)
    assert rd["best_theta"] == 0.0 and rd["IE1_pass"] and rd["IE2_reading"].startswith("halo survives")
    runs[0.3] = fake_run([-99.0] * 13, 0.2)                          # data prefer electrons: IE1 fails
    rd = ie.ie_readings(ie.coherent_table(runs, r0), noise=2.0)
    assert rd["best_theta"] == 0.3 and not rd["IE1_pass"] and "absorbs" in rd["IE2_reading"]
    n = ie.noise_from_starts({"a": r0, "b": fake_run([-100.0] * 12 + [-101.0])})
    assert n["sum_spread"] == pytest.approx(1.0) and n["per_bin_spread"][12] == pytest.approx(1.0)


def test_member_report_refused_without_confirmation():
    with pytest.raises(SystemExit):
        ie.main(["member", "fig6_chz"])
