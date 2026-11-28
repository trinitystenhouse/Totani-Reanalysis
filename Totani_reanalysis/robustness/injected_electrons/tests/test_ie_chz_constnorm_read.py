"""Tests for ie_chz_constnorm_read.py (17 Nov 2026). Synthetic chains only, no real result is read."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ie_chz_constnorm_read as rd  # noqa: E402

HALO = rd.HALO
INJ = {t: rd.inj_label(t) for t in rd.TEMPLATES}
LABELS_OF = lambda t: ["gas_psf", HALO, INJ[t]]


def _write_chain(cache, run, k, inj, halo_mu, inj_mu, inj_sd, halo_sd=0.05, rho=0.3, seed=0, nsteps=400, nwalk=32):
    rng = np.random.default_rng(seed + 97 * k)
    cov = np.array([[halo_sd ** 2, rho * halo_sd * inj_sd], [rho * halo_sd * inj_sd, inj_sd ** 2]])
    x = rng.multivariate_normal([halo_mu, inj_mu], cov, size=(nsteps, nwalk))
    gas = rng.normal(1.0, 0.01, size=(nsteps, nwalk, 1))
    chain = np.concatenate([gas, x], axis=2)                       # labels: gas_psf, halo, injected
    lp = -0.5 * rng.chisquare(3, size=(nsteps, nwalk))
    labels = ["gas_psf", HALO, inj]
    q = np.percentile(chain.reshape(-1, 3), [16, 50, 84], axis=0)
    d = Path(cache) / run
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / f"mcmc_results_k{k:02d}.npz", chain=chain, logprob=lp, labels=np.array(labels, dtype=object), Ectr_mev=1000.0 * (k + 1),
             iso_target_e2=1e-4, f_p16=q[0], f_p50=q[1], f_p84=q[2], f_ml=q[1], loglike_ml=-1.0)


def _write_log(cache, run, k, ntau, name=None):
    d = Path(cache) / "logs"
    d.mkdir(parents=True, exist_ok=True)
    (d / (name or f"{run}.o1.{k}")).write_text(f"task {k + 1}: {run}  bin k={k}\nautocorr status: converged (min N/tau={ntau})\n")


def _gate_cache(tmp_path, inj_mu=0.0, ntau=80.0, halo_off=0.0):
    for m in rd.MEMBERS:
        for t in rd.TEMPLATES:
            run = rd.run_gate(m, t)
            for k in rd.GATE_BINS:
                _write_chain(tmp_path, run, k, INJ[t], rd.TRUTH[k] + halo_off, inj_mu, 0.2, seed=k)
                _write_log(tmp_path, run, k, ntau)
    return tmp_path


def _data_cache(tmp_path, inj_mu, inj_sd=0.3, ntau=80.0, cells=None):
    for m in rd.MEMBERS:
        for t in rd.TEMPLATES:
            if cells and (m, t) not in cells:
                continue
            run = rd.run_data(m, t)
            for k in rd.ALL_BINS:
                _write_chain(tmp_path, run, k, INJ[t], 0.4, inj_mu, inj_sd, seed=1000 + k)
                _write_log(tmp_path, run, k, ntau)
    return tmp_path


def test_gate_passes_on_truth(tmp_path):
    c = _gate_cache(tmp_path / "c")
    assert rd.main(["gate", "--cache", str(c), "--out", str(tmp_path / "g.json")]) == 0
    g = json.loads((tmp_path / "g.json").read_text())
    assert g["pass"] and len(g["cells"]) == 4 and all(len(v["bins"]) == 3 for v in g["cells"].values())


def test_gate_fails_on_wrong_halo_injected_ntau_and_missing(tmp_path):
    out = str(tmp_path / "g.json")
    assert rd.main(["gate", "--cache", str(_gate_cache(tmp_path / "a", halo_off=0.5)), "--out", out]) == 2     # halo far from truth
    assert rd.main(["gate", "--cache", str(_gate_cache(tmp_path / "b", inj_mu=1.0)), "--out", out]) == 2       # injected flux present
    assert rd.main(["gate", "--cache", str(_gate_cache(tmp_path / "c", ntau=10.0)), "--out", out]) == 2        # not converged
    assert rd.main(["gate", "--cache", str(tmp_path / "empty"), "--out", out]) == 2                              # nothing pulled


def test_stage2_null_theta_best_zero(tmp_path):
    c = _data_cache(tmp_path / "c", inj_mu=0.0, cells={("fig6_chz", "L6")})
    surfs = rd.load_cell_surfaces(c, rd.run_data("fig6_chz", "L6"), INJ["L6"], 1.0)
    r = rd.stage2_cell(surfs)
    assert r["theta_best"] <= 0.01
    assert r["two_dlnl"]["0"] == pytest.approx(0.0, abs=1e-9)
    assert r["two_dlnl"]["1"] < -100                       # 13 bins, sd 0.3: about -13 / 0.09 x ... , far beyond the floor
    assert r["reading"]["rule1_theta_best_le_0p05"] and r["reading"]["disfavoured"]
    assert r["reading"]["rule2_noise_floor_only"] and r["n_tau_ok"]


def test_stage2_recovers_injected_flux(tmp_path):
    c = _data_cache(tmp_path / "c", inj_mu=0.5, inj_sd=0.1, cells={("fig6_chz", "L6")})
    surfs = rd.load_cell_surfaces(c, rd.run_data("fig6_chz", "L6"), INJ["L6"], 1.0)
    r = rd.stage2_cell(surfs)
    assert r["theta_best"] == pytest.approx(0.5, abs=0.02)
    assert not r["reading"]["rule1_theta_best_le_0p05"] and not r["reading"]["disfavoured"]
    assert r["two_dlnl"]["0.3"] > 0 and r["two_dlnl"]["0.1"] > 0      # data prefer 0.3 and 0.1 over 0 when the truth is 0.5
    assert r["two_dlnl_at_theta_best"] > 100


def test_unit_conversion_scales_theta(tmp_path):
    c = _data_cache(tmp_path / "c", inj_mu=0.5, inj_sd=0.1, cells={("fig6_chz", "L6")})
    surfs = rd.load_cell_surfaces(c, rd.run_data("fig6_chz", "L6"), INJ["L6"], 2.0)    # coefficient 0.5 is theta 0.25
    assert rd.stage2_cell(surfs)["theta_best"] == pytest.approx(0.25, abs=0.02)


def test_stage2_refuses_without_passed_gate_and_stamps_provisional(tmp_path):
    c = _data_cache(tmp_path / "c", inj_mu=0.0)
    out = tmp_path / "s.json"
    assert rd.main(["stage2", "--cache", str(c), "--out", str(out), "--gate-json", str(tmp_path / "nogate.json")]) == 2
    assert json.loads(out.read_text())["cells"] == {}
    gate = tmp_path / "g.json"
    gate.write_text(json.dumps({"cells": {f"{m}_{t}": {"pass": True} for m in rd.MEMBERS for t in rd.TEMPLATES}}))
    assert rd.main(["stage2", "--cache", str(c), "--out", str(out), "--gate-json", str(gate)]) == 0
    s = json.loads(out.read_text())
    assert len(s["cells"]) == 4 and "PROVISIONAL" in s["status"] and "significance" in s["caveat"]


def test_pull_list_and_md5log(tmp_path):
    man = tmp_path / "m.tsv"
    man.write_text("# head\ncfg.json\t4\trunA\ncfg.json\t5\trunA\n")
    lf = tmp_path / "files.txt"
    assert rd.main(["pull-list", "--manifest", str(man), "--out", str(lf)]) == 0
    assert lf.read_text().split() == ["runA/mcmc_results_k04.npz", "runA/mcmc_results_k05.npz"]
    (tmp_path / "cache" / "runA").mkdir(parents=True)
    (tmp_path / "cache" / "runA" / "mcmc_results_k04.npz").write_bytes(b"x")
    assert rd.main(["md5log", "--cache", str(tmp_path / "cache"), "--files-from", str(lf), "--log", str(tmp_path / "md5.log")]) == 1   # k05 missing
    assert "runA/mcmc_results_k04.npz" in (tmp_path / "md5.log").read_text()
