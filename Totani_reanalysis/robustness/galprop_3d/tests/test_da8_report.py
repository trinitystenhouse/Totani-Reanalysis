"""Tests for da8_report.py (the scope note Secs. 4 and 5)."""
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
import da8_report as dr  # noqa: E402

T = fk.a8.TRUTH


def _gate_runs(tmp_path, offset=0.0, ntau=60.0, drop_log=None):
    rng = np.random.default_rng(0)
    task = 0
    for v, labels in (("ii", [dc.HALO]), ("iii", dc.A5_LABELS)):
        run = dc.run_name(v, dc.GATE_MODEL, "asimov")
        for k, t in T.items():
            fk.fake_run(tmp_path / run, labels, np.full(len(labels), t + offset), k, rng)
            task += 1
            if (run, k) != drop_log:
                fk.fake_log(tmp_path / "logs", task, run, k, ntau)
    return str(tmp_path / "logs" / "r2_latband.o1.*")


@pytest.mark.parametrize("offset,ntau,logs,drop,want", [
    (0.0, 60.0, True, None, 0),                                  # pass
    (0.1, 60.0, True, None, 2),                                  # pulls 5 sigma off
    (0.0, 40.0, True, None, 2),                                  # N/tau below 50
    (0.0, 60.0, False, None, 2),                                 # convergence not checked
    (0.0, 60.0, True, ("r2_cholis3d_asimov_iii", 6), 2),         # one gate task without a log
])
def test_no_data_read_unless_the_gate_passes(tmp_path, monkeypatch, offset, ntau, logs, drop, want):
    glob = _gate_runs(tmp_path, offset, ntau, drop)
    called = []
    monkeypatch.setattr(dr, "data_summary", lambda *a, **kw: called.append(1) or {"ii": {}})
    monkeypatch.setattr(dr, "figure", lambda *a, **kw: None)
    monkeypatch.setattr(dc, "MODELS", fk.filled_models())
    argv = ["--runs", str(tmp_path), "--out", str(tmp_path / "out.json")] + (["--logs", glob] if logs else [])
    assert dr.main(argv) == want
    assert bool(called) == (want == 0)
    g = json.loads((tmp_path / "out.json").read_text())["fits"]["gate"]
    assert g["pass"] == (want == 0)


def test_data_summary_ratios_dlnL_and_peak(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    H = dc.SPLIT_MODEL                                    # the headline model (SA50, R12 ISRF)
    runs, root = tmp_path / "r2cache", tmp_path / "root"
    m = fk.filled_models({x: f"own/{x}" for x in dc.MODELS_3D})
    monkeypatch.setattr(dc, "MODELS", m)
    for k in dc.II_BINS:
        h = 0.4 if k == 5 else 0.3
        fk.fake_run(runs / f"r2_cholis3d_ii_{H}", [dc.HALO] + dc.CHOLIS, [h, 0.8, 0.05, 1.9], k, rng, lnL=-100.0, sd=0.002)
        fk.fake_run(runs / "r2_cholis_ii_data", [dc.HALO] + dc.CHOLIS, [2 * h, 0.8, 0.07, 1.9], k, rng, sd=0.002)
        fk.fake_run(root / f"own/{H}", [dc.HALO], [h / 2], k, rng, lnL=-130.0, sd=0.002)
    for k in dc.III_BINS:
        c = 0.5 if k == 5 else 0.3
        fk.fake_run(runs / f"r2_cholis3d_iii_{H}", dc.A5_LABELS + dc.CHOLIS, [c] + [0.6] * 5 + [0.8, 0.05, 1.9], k, rng, sd=0.002)
    res = dr.data_summary(runs, runs, root, [H], None, 0)
    b = res["ii"][H]["bins"]["k05"]
    assert abs(b["halo_over_A8_ii"][1] - 0.5) < 0.01 and abs(b["halo_over_own_fit"][1] - 2.0) < 0.05
    assert b["two_dlnL_vs_own_fit"] == pytest.approx(60.0)
    assert res["ii"][H]["two_dlnL_vs_own_fit_sum_k03_k07"] == pytest.approx(300.0)
    assert res["ii"][H]["galdef"].startswith("galdef_56_3Dgas_50")             # model named
    iii = res["iii"][H]
    assert iii["peak_20p8"]["argmax_k"] == "k05" and iii["peak_20p8"]["P_local_max_at_k05"] > 0.99
    assert iii["peak_20p8_A8"] == {"available": False}
    assert abs(iii["ratio_10_40_joint"]["b20_90_l00_20"][1] - 1.8 / 1.1) < 0.02
    assert iii["sphericity"]["available"] is False
    dr.figure(res, tmp_path / "f.pdf")
    assert (tmp_path / "f.pdf").stat().st_size > 0


def test_report_reuses_A8_pulls_unchanged():
    assert dr.a8.pulls.__module__ == "a8_cholis_templates" and dr.a8.TRUTH == {4: 0.35339, 5: 0.39684, 6: 0.30031}
