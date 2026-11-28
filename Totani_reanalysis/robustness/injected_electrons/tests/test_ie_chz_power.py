"""Tests for the CHZ power test (21 Nov 2026): power mocks, configs and manifest, check, and the PROPOSED pass rule. Synthetic data only."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ie_chz_constnorm as cc  # noqa: E402
import ie_chz_constnorm_read as rd  # noqa: E402
import ie_two_setups as t2  # noqa: E402
from test_ie_chz_constnorm import _root  # noqa: E402
from test_ie_chz_constnorm_read import INJ, _write_chain, _write_log  # noqa: E402


def _rd(r):
    return [l for l in (r / cc.POWER_MANIFEST).read_text().splitlines() if not l.startswith("#")]


def test_power_manifest_default_26_and_sa50_52(tmp_path):
    r = _root(tmp_path)
    assert cc.main(["--root", str(r), "power-configs"]) == 0
    rows = _rd(r)
    assert len(rows) == 26
    assert {l.split("\t")[2] for l in rows} == {"r2_iec_fig6_chz_H_L6_pw", "r2_iec_fig6_chz_H_M3_pw"}
    assert {int(l.split("\t")[1]) for l in rows} == set(range(13))
    cc.main(["--root", str(r), "power-configs", "--members", "fig6_chz+sa50r12_chz"])
    assert len(_rd(r)) == 52
    cc.main(["--root", str(r), "power-configs", "--members", "fig6_chz,sa50r12_chz"])
    assert len(_rd(r)) == 52
    with pytest.raises(SystemExit):
        cc.parse_members("nonsense")


def test_power_config_is_sign_free_points_at_power_mock_and_leaves_others(tmp_path):
    r = _root(tmp_path)
    cc.main(["--root", str(r), "power-configs", "--members", "sa50r12_chz"])
    c = json.loads((r / t2.CFG_REL / "r2_iec_sa50r12_chz_H_M3_pw.json").read_text())
    tpl = t2.TEMPLATES["M3"]
    assert c["counts"].endswith("asimov_iepw_sa50r12_chz_M3_counts.fits")
    assert c["labels"][-1] == tpl and tpl in c["negative_keys"] and cc.HALO in c["labels"] and "component_bounds" not in c
    assert c["init_from_dir"] == "../global_systematics/seed_sa50r12_chz" and c["mcmc_dir"].endswith("r2_iec_sa50r12_chz_H_M3_pw")
    assert "POWER test" in c["_comment"] and "0.3" in c["_comment"]
    # the gate config of the same member still points at its zero-truth mock, and the shared member table is restored
    cc.main(["--root", str(r), "configs"])
    g = json.loads((r / t2.CFG_REL / "r2_iec_sa50r12_chz_H_M3_asimov.json").read_text())
    assert g["counts"].endswith("asimov_ie_chz_sa50r12_chz_counts.fits")
    assert t2.MEMBERS["sa50r12_chz"][3] is None


def test_power_mock_cube_adds_theta_template_in_every_bin():
    rows = [[("a", 2.0)] for _ in range(3)]
    cube = cc.power_mock_cube(rows, (3, 2, 2), lambda lab, k: np.ones((2, 2)), lambda k: np.full((2, 2), k + 1.0), 0.3)
    for k in range(3):
        assert np.allclose(cube[k], 2.0 + 0.3 * (k + 1))
    zero = cc.power_mock_cube(rows, (3, 2, 2), lambda lab, k: np.ones((2, 2)), lambda k: np.zeros((2, 2)), 0.3)
    assert np.allclose(zero, 2.0)


def test_check_power_reports_missing_mocks_then_clean(tmp_path, capsys):
    r = _root(tmp_path)
    assert cc.main(["--root", str(r), "check", "--power"]) == 1       # nothing built yet
    out = capsys.readouterr().out
    assert "manifest" in out and "mock" in out and "config r2_iec_fig6_chz_H_L6_pw" in out
    cc.main(["--root", str(r), "power-configs"])
    (r / cc.TPL_REL).mkdir(parents=True)
    for tpl in t2.TEMPLATES.values():
        (r / cc.TPL_REL / f"mu_{tpl}_counts.fits").write_bytes(b"x")
    capsys.readouterr()
    assert cc.main(["--root", str(r), "check", "--power"]) == 1
    out = capsys.readouterr().out
    assert [l for l in out.splitlines() if l.startswith("  ")] and all("mock " in l for l in out.splitlines() if l.startswith("  "))
    # a manifest built for one member does not satisfy a two-member submission
    assert cc.main(["--root", str(r), "check", "--power", "--members", "fig6_chz+sa50r12_chz"]) == 1
    assert "rerun power-configs" in capsys.readouterr().out


def _power_cache(cache, inj_mu, inj_sd=0.1, cells=(("fig6_chz", "L6"), ("fig6_chz", "M3")), ntau=80.0):
    for m, t in cells:
        run = cc.run_power(m, t)
        for k in rd.ALL_BINS:
            _write_chain(cache, run, k, INJ[t], 0.4, inj_mu, inj_sd, seed=2000 + k)
            _write_log(cache, run, k, ntau)
    return cache


def _gate_json(path, ok=True):
    path.write_text(json.dumps({"cells": {f"{m}_{t}": {"pass": ok} for m in rd.MEMBERS for t in rd.TEMPLATES}}))
    return path


def test_power_read_recovers_0p3_and_passes(tmp_path):
    c = _power_cache(tmp_path / "c", inj_mu=0.3)
    out = tmp_path / "p.json"
    assert rd.main(["stage2", "--power", "--cache", str(c), "--gate-json", str(_gate_json(tmp_path / "g.json")), "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["schema"] == "ie_chz_power/1" and res["power_pass"] and len(res["cells"]) == 2 and "PROPOSED" in res["power_rule"]
    for cell in res["cells"].values():
        assert cell["theta_best"] == pytest.approx(0.3, abs=0.02)
        lo, hi = cell["interval68"]
        assert lo <= 0.3 <= hi
        assert cell["power"]["population_would_have_been_seen"] and cell["power"]["interval_contains_injected"]
        assert not cell["reading"]["disfavoured"]            # the data rule must not call a present population "not required"
    assert "PROVISIONAL" in res["status"] and "significance" in res["caveat"]


def test_power_read_fails_when_population_lost_or_biased(tmp_path):
    out = tmp_path / "p.json"
    g = str(_gate_json(tmp_path / "g.json"))
    # recovered flux is zero although 0.3 was injected: theta_best 0, interval excludes 0.3, would not have been seen
    c0 = _power_cache(tmp_path / "c0", inj_mu=0.0)
    assert rd.main(["stage2", "--power", "--cache", str(c0), "--gate-json", g, "--out", str(out)]) == 3
    res = json.loads(out.read_text())
    assert not res["power_pass"] and all(not v["power"]["pass"] for v in res["cells"].values())
    assert all(v["reading"]["disfavoured"] for v in res["cells"].values())      # this is the failure mode the test exists to catch
    # recovered flux biased high
    c1 = _power_cache(tmp_path / "c1", inj_mu=0.6)
    assert rd.main(["stage2", "--power", "--cache", str(c1), "--gate-json", g, "--out", str(out)]) == 3
    # a weak signal, 0.3 recovered but errors so large that 2 lnL(best vs 0) is below the floor
    c2 = _power_cache(tmp_path / "c2", inj_mu=0.3, inj_sd=3.0)
    assert rd.main(["stage2", "--power", "--cache", str(c2), "--gate-json", g, "--out", str(out)]) == 3
    assert not any(v["power"]["population_would_have_been_seen"] for v in json.loads(out.read_text())["cells"].values())


def test_power_read_refuses_failed_gate_and_non_converged(tmp_path):
    out = tmp_path / "p.json"
    c = _power_cache(tmp_path / "c", inj_mu=0.3)
    assert rd.main(["stage2", "--power", "--cache", str(c), "--gate-json", str(_gate_json(tmp_path / "g.json", ok=False)), "--out", str(out)]) == 2
    assert json.loads(out.read_text())["cells"] == {}
    c2 = _power_cache(tmp_path / "c2", inj_mu=0.3, ntau=10.0)
    assert rd.main(["stage2", "--power", "--cache", str(c2), "--gate-json", str(_gate_json(tmp_path / "g2.json")), "--out", str(out)]) == 3


def test_data_stage2_default_unchanged_by_power_option(tmp_path):
    # without --power the default members, run names and output file are those of the data test
    assert cc.run_power("fig6_chz", "L6") != cc.run_data("fig6_chz", "L6")
    assert cc.parse_members(None) == ("fig6_chz",) and set(cc.MEMBERS) == {"fig6_chz", "sa50r12_chz"}
