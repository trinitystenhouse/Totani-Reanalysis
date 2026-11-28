"""null_mocks.py on a synthetic sky: truth reproduces the fit model, Poisson mean, configs, gate and refusal."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "residuals" / "tests"))
import null_mocks as nm  # noqa: E402
import test_residuals as tr  # noqa: E402

rs = nm.rs
NOHALO = ["gas_psf", "iso"]


def fake(tmp: Path):
    r, cache, model, cfg = tr.make_root(tmp)
    cdir = r / rs.CFG_REL
    nohalo = {**cfg, "labels": NOHALO}
    halo = {**cfg, "labels": tr.LABELS}
    for run in list(nm.GEN_RUN.values()) + [nm.FITTERS[f]["nohalo"] for f in nm.FITTERS]:
        (cdir / f"{run}.json").write_text(json.dumps(nohalo))
    for f in nm.FITTERS:
        (cdir / f"{nm.FITTERS[f]['halo']}.json").write_text(json.dumps(halo))
    fml = np.array([1.3, 0.7], np.float32)
    for run in list(nm.GEN_RUN.values()):
        (cache / run).mkdir(parents=True, exist_ok=True)
        for k in range(tr.NE):
            np.savez(cache / run / f"mcmc_results_k{k:02d}.npz", labels=np.array(NOHALO, dtype=object), f_ml=fml,
                     f_p50=fml, loglike_ml=np.float32(0))
    cnt = r / nm.COUNTS_REL
    cnt.parent.mkdir(parents=True, exist_ok=True)
    (r / "fermi_data/proc/counts.fits").replace(cnt)
    (r / "jobs").mkdir()
    # the fake templates live under fermi_data/proc; point the configs there
    for p in cdir.glob("*.json"):
        c = json.loads(p.read_text())
        c["counts"] = "../../../fermi_data/totani/processed/counts_ccube_1000to1000000.fits"
        p.write_text(json.dumps(c))
    return r, cache


def test_truth_reproduces_the_fit_model_and_keeps_data_outside_mask(tmp_path):
    r, cache = fake(tmp_path)
    planes, cfg, sky = nm.truth_planes(r, cache, "sa50_r12", (5,))
    truth, mask, data = planes[5]
    want = sum(f * fits.getdata(Path(cfg["templates_dir"]) / f"mu_{l}_counts.fits")[5] for f, l in zip((1.3, 0.7), NOHALO))
    assert np.allclose(truth, want, rtol=1e-5)
    cube, _ = nm.build_mock(fits.getdata(r / nm.COUNTS_REL).astype(float), planes)
    assert np.allclose(cube[5][mask], truth[mask]) and np.array_equal(cube[5][~mask], data[~mask])
    assert np.array_equal(cube[2], fits.getdata(r / nm.COUNTS_REL)[2])      # unplanned planes are the data


def test_poisson_mock_has_the_right_mean_and_seed_is_reproducible(tmp_path):
    r, cache = fake(tmp_path)
    planes, _, _ = nm.truth_planes(r, cache, "sa0_r12", (5,))
    truth, mask, _ = planes[5]
    data = fits.getdata(r / nm.COUNTS_REL).astype(float)
    a, _ = nm.build_mock(data, planes, poisson_seed=[nm.SEED_BASE, 1, 0])
    b, _ = nm.build_mock(data, planes, poisson_seed=[nm.SEED_BASE, 1, 0])
    c, _ = nm.build_mock(data, planes, poisson_seed=[nm.SEED_BASE, 1, 1])
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert a[5][mask].mean() == pytest.approx(truth[mask].mean(), rel=0.01)
    assert np.all(a[5][mask] == np.round(a[5][mask]))


def test_generator_with_a_halo_is_refused(tmp_path):
    r, cache = fake(tmp_path)
    p = r / rs.CFG_REL / f"{nm.GEN_RUN['giem']}.json"
    c = json.loads(p.read_text())
    c["labels"] = tr.LABELS
    p.write_text(json.dumps(c))
    with pytest.raises(SystemExit):
        nm.truth_planes(r, cache, "giem", (5,))


class A:
    pass


def test_configs_and_manifests_task_counts(tmp_path):
    r, cache = fake(tmp_path)
    a = A(); a.root = r
    counts = {}
    for stage in ("gate", "1"):
        a.stage = stage
        nm.cmd_configs(a)
        man = (r / "jobs" / f"r2_manifest_NULL{'G' if stage == 'gate' else '1'}.tsv").read_text().splitlines()
        counts[stage] = len([l for l in man if not l.startswith("#")])
    assert counts == {"gate": 6, "1": 100}
    c = json.loads((r / rs.CFG_REL / "r2_null1_giem_chz_halo.json").read_text())
    assert c["counts"].endswith("null_giem_asimov_counts.fits") and c["labels"] == tr.LABELS
    a.stage, a.pairs = "2", tmp_path / "pairs.json"
    a.pairs.write_text(json.dumps({"pairs": [["giem", "ours"], ["sa50_r12", "chz"]]}))
    nm.cmd_configs(a)
    man = (r / "jobs" / "r2_manifest_NULL2.tsv").read_text().splitlines()
    assert len([l for l in man if not l.startswith("#")]) == 600
    assert (r / rs.CFG_REL / "r2_null2_giem_p49_ours_nohalo.json").exists()


def test_mask_mismatch_between_generator_and_fitter_is_refused():
    with pytest.raises(SystemExit):
        nm.check_same_mask({"roi_lat": 60, "ext_mask": "a"}, {"roi_lat": 60, "ext_mask": "b"}, "x")


def _put(cache: Path, run: str, k: int, p50: float, sig: float, ll: float = 0.0):
    d = cache / run
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / f"mcmc_results_k{k:02d}.npz", labels=np.array(["gas_psf", "nfw_halo_psf"], dtype=object),
             f_p16=np.array([1.0, p50 - sig], np.float32), f_p50=np.array([1.0, p50], np.float32),
             f_p84=np.array([1.0, p50 + sig], np.float32), loglike_ml=np.float32(ll))


def test_gate_logic(tmp_path):
    cache = tmp_path / "c"
    ntau = {}
    for f in nm.FITTERS:
        run = nm.run_name("gate", None, f, "halo")
        for k in nm.BAND:
            _put(cache, run, k, 0.01, 0.05)
            ntau[(run, k)] = 80.0
    assert nm.gate_logic(cache, ntau)["pass"]
    _put(cache, nm.run_name("gate", None, "ours", "halo"), 5, 0.2, 0.05)           # 4 sigma
    g = nm.gate_logic(cache, ntau)
    assert not g["pass"] and not g["ours"]["pass"] and g["chz"]["pass"]
    ntau[(nm.run_name("gate", None, "chz", "halo"), 4)] = None                       # unknown N/tau
    assert not nm.gate_logic(cache, ntau)["chz"]["pass"]
    ntau[(nm.run_name("gate", None, "chz", "halo"), 4)] = 49.0
    assert not nm.gate_logic(cache, ntau)["chz"]["pass"]


def test_report_and_select_refuse_before_the_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(nm, "HERE", tmp_path)
    with pytest.raises(SystemExit):
        nm.require_gate()
    (tmp_path / "gate.json").write_text(json.dumps({"pass": False}))
    with pytest.raises(SystemExit):
        nm.require_gate()
    (tmp_path / "gate.json").write_text(json.dumps({"pass": True}))
    nm.require_gate()


def test_select_pairs_and_report_stage1(tmp_path, monkeypatch):
    monkeypatch.setattr(nm, "HERE", tmp_path)
    (tmp_path / "gate.json").write_text(json.dumps({"pass": True}))
    cache = tmp_path / "c"
    amp = {p: 0.01 * i for i, p in enumerate(nm.pairs())}
    for (g, f), v in amp.items() if False else amp.items():
        for k in nm.STAGE1_BINS:
            _put(cache, nm.run_name("1", g, f, "halo"), k, v, 0.01, ll=10.0)
            _put(cache, nm.run_name("1", g, f, "nohalo"), k, 0.0, 0.01, ll=4.0)
    a = A(); a.cache, a.pairs, a.stage = cache, tmp_path / "pairs.json", "1"
    nm.cmd_select(a)
    sel = json.loads(a.pairs.read_text())["pairs"]
    top = [max((p for p in amp if p[1] == f), key=lambda p: amp[p]) for f in nm.FITTERS]   # one per fitter (29 Oct)
    assert [tuple(x) for x in sel] == top
    nm.cmd_report(a)
    rep = json.loads((tmp_path / "null_stage1_report.json").read_text())
    assert rep["max_induced_halo_10_40"] == pytest.approx(max(amp.values()))
    for f in nm.FITTERS:
        assert rep["max_induced_halo_10_40_by_fitter"][f] == pytest.approx(max(v for p, v in amp.items() if p[1] == f))
    assert rep["pairs"][0]["per_bin"]["k05"]["two_dlnl"] == pytest.approx(12.0)


def test_criterion():
    assert nm.exceeds_null(0.4, 0.02, 0.3, 100, 50)
    assert not nm.exceeds_null(0.4, 0.06, 0.3, 100, 50)          # within 2 sigma of the largest induced
    assert not nm.exceeds_null(0.4, 0.02, 0.3, 40, 50)           # below the Poisson 95th percentile
