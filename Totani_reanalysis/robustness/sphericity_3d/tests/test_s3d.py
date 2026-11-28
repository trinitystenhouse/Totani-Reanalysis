"""s3d.py: configs, manifests, gate mock, report refusal, and R1 / R2 on synthetic chains."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import s3d  # noqa: E402

co = s3d.co
HALO = s3d.HALO
BASE_LABELS = ["gas_psf", "iso", "ps", "loopA_psf", "loopB_psf", "ics_psf", HALO, "fb_pos", "fb_neg"]
SHAPE = (13, 4, 4)


def fake(tmp: Path, bins_done=range(13)):
    """A tiny mini repo: a base single-halo config, its fit and seed, every template, for all four combinations."""
    r = tmp / "mini"
    for d in (co.CFG_REL, co.TPL_REL, co.MOCK_REL, co.RUNS_REL, co.GSYS_REL, Path("fermi_data/totani/processed"), Path("jobs")):
        (r / d).mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(np.zeros(SHAPE, np.float32)).writeto(r / "fermi_data/totani/processed/counts_ccube_1000to1000000.fits")
    labels = set(BASE_LABELS)
    for sp in s3d.PIECES:
        labels |= set(s3d.piece_labels(sp))
    for i, lab in enumerate(sorted(labels)):
        fits.PrimaryHDU(np.full(SHAPE, 1.0 + i, np.float32)).writeto(r / co.TPL_REL / f"mu_{lab}_counts.fits")
    for combo, c in s3d.COMBOS.items():
        cfg = {"_comment": "base", "base_config": "base_pixelwise.json", "name": f"pixelwise_{c['base']}",
               "mcmc_dir": f"../pixelwise_r2/{c['base']}", "init_from_dir": f"../global_systematics/{c['base']}_seed",
               "include_disk": False, "disk_cut": 10.0, "roi_lat": 60.0, "negative_keys": ["nfw", "fb_neg"],
               "energy_bin_workers": 1, "mcmc_workers": 1, "progress": False, "labels": list(BASE_LABELS)}
        (r / co.CFG_REL / f"{c['base']}.json").write_text(json.dumps(cfg))
        run = r / co.RUNS_REL / c["base"]
        run.mkdir(parents=True, exist_ok=True)
        for k in bins_done:
            np.savez(run / f"mcmc_results_k{k:02d}.npz", labels=np.array(BASE_LABELS, dtype=object),
                     f_ml=fml(k))
    return r


def fml(k):
    return 0.5 + 0.1 * np.arange(len(BASE_LABELS)) + 0.01 * k


def test_piece_labels_match_the_template_builder():
    import a5b_shape as a5b
    import make_split_halo_templates as msh
    want = {"absb": [t["tag"] for t in msh.piece_specs("absb", [0, 20, 40, 90.1])],
            "psi": [t["tag"] for t in msh.piece_specs(*a5b.SPLITS["A4"])],
            "lonlat": [t["tag"] for t in msh.piece_specs(*a5b.SPLITS["A5"])]}
    assert s3d.PIECES == want
    assert all(l.startswith("nfw") and l.endswith("_psf") for sp in s3d.PIECES for l in s3d.piece_labels(sp))


def test_run_names():
    assert s3d.run_name("s1", "psi", "data") == "r2_s3d_s1_psi_data"
    assert s3d.run_name("s3", "lonlat", "asimov") == "r2_s3d_s3_lonlat_asimov"
    assert s3d.run_name("s2", "lonlat", "data") == "r2_env_sa50_r12_chzb44c35636_split"      # envelope item 2
    assert s3d.run_name("s4", "lonlat", "asimov") == "r2_env_fig6_chzb44c35636_split_asimov"
    assert s3d.COMBOS["s3"]["base"] == "r2_chzb_a179500e_ii_sa50_r12"
    assert s3d.COMBOS["s4"]["base_gate"] == "r2_chzb_44c35636_ii_asimov_fig6"
    assert s3d.splits_of("s1") == ["absb", "psi", "lonlat"] and s3d.splits_of("s4") == ["absb", "psi"]


def test_config_parity(tmp_path):
    """Each data config differs from its base only in the halo labels, name, output and seed dirs, comment."""
    r = fake(tmp_path)
    class A: root, combos = r, None
    assert s3d.cmd_write(A) == 0
    allowed = {"labels", "_comment", "name", "mcmc_dir", "init_from_dir"}
    for combo in s3d.COMBOS:
        base = s3d.base_config(r, combo)
        for split in s3d.splits_of(combo):
            cfg = json.loads(s3d.cfg_path(r, s3d.run_name(combo, split, "data")).read_text())
            assert {k for k in set(base) | set(cfg) if base.get(k) != cfg.get(k)} <= allowed
            assert cfg["negative_keys"] == base["negative_keys"]
            i = base["labels"].index(HALO)
            assert cfg["labels"] == base["labels"][:i] + s3d.piece_labels(split) + base["labels"][i + 1:]
            assert HALO not in cfg["labels"]
            assert cfg["init_from_dir"].endswith(f"{s3d.run_name(combo, split, 'data')}_seed")


def test_manifests_one_row_per_bin_and_160_tasks(tmp_path):
    r = fake(tmp_path)
    class A: root, combos = r, None
    s3d.cmd_write(A)
    s3d.cmd_gates(A)
    total = 0
    for combo in s3d.COMBOS:
        rows = [l.split("\t") for l in (r / s3d.manifest_rel(combo)).read_text().splitlines() if not l.startswith("#")]
        for split in s3d.splits_of(combo):
            run = s3d.run_name(combo, split, "data")
            assert sorted(int(x[1]) for x in rows if x[2] == run) == list(range(13))
        assert len(rows) == 13 * len(s3d.splits_of(combo))
        g = [l.split("\t") for l in (r / s3d.manifest_rel(combo, True)).read_text().splitlines() if not l.startswith("#")]
        for split in s3d.splits_of(combo):
            assert sorted(int(x[1]) for x in g if x[2] == s3d.run_name(combo, split, "asimov")) == [4, 5, 6]
        total += len(rows) + len(g)
        assert len(rows) + len(g) == (48 if combo in ("s1", "s3") else 32)
    assert total == 160


def test_seed_pieces_take_the_base_halo(tmp_path):
    r = fake(tmp_path)
    class A: root, combos = r, ["s1"]
    s3d.cmd_write(A)
    z = np.load(r / co.GSYS_REL / "r2_s3d_s1_psi_data_seed/mcmc_results_k05.npz", allow_pickle=True)
    f = dict(zip([str(x) for x in z["labels"]], z["f_ml"]))
    base = dict(zip(BASE_LABELS, fml(5)))
    for lab in s3d.piece_labels("psi"):
        assert f[lab] == base[HALO]
    for lab in BASE_LABELS:
        if lab != HALO:
            assert f[lab] == base[lab]


def test_write_does_not_overwrite_a_config_with_other_labels(tmp_path):
    r = fake(tmp_path)
    p = s3d.cfg_path(r, "r2_s3d_s1_absb_data")
    p.write_text(json.dumps({"labels": ["x"]}))
    class A: root, combos = r, ["s1"]
    with pytest.raises(SystemExit):
        s3d.cmd_write(A)


def test_write_reports_missing_piece_template(tmp_path):
    r = fake(tmp_path)
    (r / co.TPL_REL / f"mu_{s3d.piece_labels('psi')[0]}_counts.fits").unlink()
    class A: root, combos = r, ["s1"]
    assert s3d.cmd_write(A) == 1
    assert not s3d.cfg_path(r, "r2_s3d_s1_psi_data").exists() and s3d.cfg_path(r, "r2_s3d_s1_absb_data").exists()


def test_gate_mock_halo_at_truth_everything_else_at_base_fml(tmp_path):
    r = fake(tmp_path)
    class A: root, combos = r, ["s2"]
    s3d.cmd_write(A)
    s3d.cmd_gates(A)
    cube = fits.getdata(r / co.MOCK_REL / "asimov_s3d_s2_counts.fits")
    tpl = {l: 1.0 + i for i, l in enumerate(sorted(set(BASE_LABELS) | {x for sp in s3d.PIECES for x in s3d.piece_labels(sp)}))}
    for k in (3, 4, 5, 6, 9):
        f = dict(zip(BASE_LABELS, fml(k)))
        if k in s3d.TRUTH:
            f[HALO] = s3d.TRUTH[k]
        want = sum(f[l] * tpl[l] for l in BASE_LABELS)
        assert np.allclose(cube[k], want, rtol=1e-5)
    acfg = json.loads(s3d.cfg_path(r, "r2_s3d_s2_absb_asimov").read_text())
    dcfg = json.loads(s3d.cfg_path(r, "r2_s3d_s2_absb_data").read_text())
    assert acfg["labels"] == dcfg["labels"] and acfg["counts"].endswith("asimov_s3d_s2_counts.fits")
    assert {k for k in set(acfg) | set(dcfg) if acfg.get(k) != dcfg.get(k)} == {"_comment", "name", "mcmc_dir", "counts"}


def test_gates_refuse_without_k04_k06(tmp_path):
    r = fake(tmp_path, bins_done=[0, 1, 2, 3, 7])
    class A: root, combos = r, ["s1"]
    with pytest.raises(SystemExit, match="k04-k06"):
        s3d.cmd_gates(A)


def test_report_refuses_without_gates(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    rc = s3d.main(["report", "--combo", "s1", "--runs", str(tmp_path), "--logs", str(tmp_path / "_logs"),
                   "--out-dir", str(out)])
    assert rc == 2 and not list(out.iterdir())
    assert "NOT passed" in capsys.readouterr().out


def _asimov_run(runs: Path, run: str, labels, value, sigma, bins=s3d.GATE_BINS):
    d = runs / run
    d.mkdir(parents=True)
    for k in bins:
        v = value if np.isscalar(value) else value[k]
        np.savez(d / f"mcmc_results_k{k:02d}.npz", labels=np.array(labels, dtype=object),
                 f_p16=np.full(len(labels), v - sigma), f_p50=np.full(len(labels), v), f_p84=np.full(len(labels), v + sigma))


def test_unknown_n_tau_is_not_a_pass(tmp_path):
    runs = tmp_path / "runs"
    _asimov_run(runs, "g", [HALO], s3d.TRUTH, 0.02)
    ok = s3d.asimov_gate(runs, "g", [HALO], s3d.GATE_BINS, {("g", k): 80.0 for k in s3d.GATE_BINS})
    assert ok["pass"]
    unknown = s3d.asimov_gate(runs, "g", [HALO], s3d.GATE_BINS, {})
    assert not unknown["pass"] and "unknown" in unknown["problems"][0]
    low = s3d.asimov_gate(runs, "g", [HALO], s3d.GATE_BINS, {("g", 4): 49.0, ("g", 5): 80.0, ("g", 6): 80.0})
    assert not low["pass"]


def test_asimov_gate_pull_over_one_sigma_fails(tmp_path):
    runs = tmp_path / "runs"
    _asimov_run(runs, "g", [HALO], {k: s3d.TRUTH[k] + 0.05 for k in s3d.TRUTH}, 0.02)
    g = s3d.asimov_gate(runs, "g", [HALO], s3d.GATE_BINS, {("g", k): 80.0 for k in s3d.GATE_BINS})
    assert not g["pass"] and "pull" in g["problems"][0]


def test_confirmed_F(tmp_path):
    assert s3d.confirmed_F(s3d.SCOPE) is None            # the scope note carries no confirmation yet
    p = tmp_path / "the scope note"
    p.write_text("text\n\nconfirmed:\n  F: 0.4\n  by: someone\n")
    assert s3d.confirmed_F(p) == 0.4
    p.write_text("text mentioning confirmed: F is open\nF: 0.5\n")
    assert s3d.confirmed_F(p) is None


# ------------------------------------------------------------------ R1, R2 on synthetic chains

def _chain_run(d: Path, ks, labels, means, sig, seed=0, nstep=60, nw=16):
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for k in ks:
        ch = rng.normal(means, sig, (nstep, nw, len(labels)))
        np.savez(d / f"mcmc_results_k{k:02d}.npz", labels=np.array(labels, dtype=object), chain=ch,
                 logprob=np.full((nstep, nw), -100.0), f_p16=np.percentile(ch.reshape(-1, len(labels)), 16, axis=0),
                 f_p50=np.median(ch.reshape(-1, len(labels)), axis=0),
                 f_p84=np.percentile(ch.reshape(-1, len(labels)), 84, axis=0), loglike_ml=-100.0, Ectr_mev=20000.0)


def test_r1_recovers_known_ratios(tmp_path):
    run = tmp_path / "absb"
    labs = s3d.piece_labels("absb") + ["gas_psf"]
    _chain_run(run, s3d.BAND, labs, [0.30, 0.45, 0.60, 5.0], 0.004)
    r = s3d.reading_r1(run)
    j = r["joint"]
    assert abs(j["20_40_over_10_20"][1] - 1.5) < 0.02 and abs(j["40_60_over_10_20"][1] - 2.0) < 0.03
    assert j["20_40_over_10_20"][0] < 1.5 < j["20_40_over_10_20"][2]
    assert not r["consistent_with_one_rho2_normalisation"]
    run2 = tmp_path / "flat"
    _chain_run(run2, s3d.BAND, labs, [0.30, 0.30, 0.30, 5.0], 0.02)
    assert s3d.reading_r1(run2)["consistent_with_one_rho2_normalisation"]


def _weights(n_psi=len(__import__("a5b_shape").PSI_BINS) - 1):
    w = np.zeros(n_psi)
    w[10:60] = 1.0
    return w


def test_r2_spherical_inputs_and_a_shifted_row(tmp_path):
    """With identical psi weights every piece has the same prediction (the A4 mean). Shift the |b| 20-60 row by
    many sigma: that row (3 dof) is rejected, the |b| 10-20 row is not, and the total equals a5b_shape's."""
    import a5b_shape as a5b
    t4 = [t for t in s3d.PIECES["psi"]]
    t5 = list(s3d.PIECES["lonlat"])
    w4 = {t: _weights() for t in t4}
    w5 = {t: _weights() for t in t5}
    a4, a5 = tmp_path / "psi", tmp_path / "lonlat"
    _chain_run(a4, s3d.BAND, [f"{s3d.PIECE_PREFIX}{t}_psf" for t in t4], 1.0, 0.02, seed=1)
    means = [1.0, 1.0, 1.0, 1.0 + 0.5, 1.0 + 0.5, 1.0 + 0.5]
    _chain_run(a5, s3d.BAND, [f"{s3d.PIECE_PREFIX}{t}_psf" for t in t5], means, 0.05, seed=2)
    r = s3d.reading_r2(a4, a5, w4, w5)
    assert r["total"]["dof"] == 6 and all(v["dof"] == 3 for v in r["rows"].values())
    assert r["rows"]["b20_90"]["p"] < 1e-6 and not r["rows"]["b20_90"]["spherical"]
    assert r["rows"]["b00_20"]["p"] > 0.01 and r["rows"]["b00_20"]["spherical"]
    assert not r["total"]["spherical"]
    ref = a5b.sphericity_band(a4, a5, s3d.BAND, w4, w5)
    assert abs(r["total"]["chi2"] - ref["chi2_total_cov"]) < 1e-6 * max(1.0, ref["chi2_total_cov"])
    assert abs(r["a5_cov"]["chi2"] - ref["chi2_a5_cov"]) < 1e-6 * max(1.0, ref["chi2_a5_cov"])
    flat = tmp_path / "lonlat_flat"
    _chain_run(flat, s3d.BAND, [f"{s3d.PIECE_PREFIX}{t}_psf" for t in t5], 1.0, 0.05, seed=3)
    rf = s3d.reading_r2(a4, flat, w4, w5)
    assert rf["total"]["spherical"] and all(v["spherical"] for v in rf["rows"].values())


def test_r4_and_survival_rule(tmp_path):
    absb, ref = tmp_path / "absb", tmp_path / "ref"
    labs = s3d.piece_labels("absb")
    # spectrum peaking at k05 for the first band, at k03 for the second, consistent with zero for the third
    amp = {3: [0.2, 0.30, 0.0], 4: [0.3, 0.2, 0.0], 5: [0.4, 0.2, 0.0], 6: [0.3, 0.1, 0.0], 7: [0.1, 0.05, 0.0]}
    for k in s3d.PEAK_BINS:
        _chain_run(absb, [k], labs, amp[k], 0.02, seed=k)
    for k in s3d.BAND:
        _chain_run(ref, [k], labs, [0.4, 0.5, 0.6], 0.02, seed=10 + k)
    r4 = s3d.reading_r4(absb, ref)
    assert r4["b00_20"]["peak_bin"] == "k05" and r4["b20_40"]["peak_bin"] == "k03"
    assert abs(r4["b00_20"]["ratio_to_fig6_ours"]["median"] - 1.0 / 1.2) < 0.03          # 10-40 sums 1.0 and 3 x 0.4
    assert r4["b40_90"]["p_sum_le_0"] > 0.3 and r4["b00_20"]["p_sum_le_0"] == 0.0
    r2 = {"rows": {"b00_20": {"name": "|b| 10-20", "p": 0.5}, "b20_90": {"name": "|b| 20-60", "p": 0.01}}}
    assert s3d.survival(r4, r2, None)["status"] == "not applied"   # decided 29 Oct: no F
    sv = s3d.survival(r4, r2, 0.5)
    assert sv["bands"]["b00_20"]["survives"]                                  # above zero, keeps >= half, spherical row
    assert not sv["bands"]["b20_40"]["survives"] and not sv["bands"]["b20_40"]["spherical_at_row"]
    assert not sv["bands"]["b40_90"]["above_zero_3sigma"]
    assert not s3d.survival(r4, r2, 0.95)["bands"]["b00_20"]["survives"]      # ratio 0.83 < 0.95


def test_plan_runs_with_missing_inputs(tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    class A: root, combos = tmp_path / "empty", None
    assert s3d.cmd_plan(A) == 0
    out = capsys.readouterr().out
    assert "base config MISSING" in out and "envelope item 2" in out


# ------------------------------------------------------------------ report and summary end to end (synthetic cache)

def _result_run(runs: Path, run: str, ks, labels, means, sig, seed=0):
    _chain_run(runs / run, ks, labels, means, sig, seed=seed, nstep=40, nw=8)


def _logs(logs: Path, run: str, ks, n_tau=80.0):
    logs.mkdir(parents=True, exist_ok=True)
    for k in ks:
        (logs / f"r2_latband.o{abs(hash(run)) % 10**6}.{k + 1}").write_text(
            f"task {k + 1}: {run}  bin k={k}  (cfg)  host x\nautocorr status: converged (min N/tau={n_tau})\n"
            f"Results saved to: x/mcmc_results_k{k:02d}.npz\n")


@pytest.fixture
def cache(tmp_path, monkeypatch):
    import a5b_shape as a5b
    runs, logs = tmp_path / "cache", tmp_path / "cache" / "_logs"
    combo = "s1"
    c = s3d.COMBOS[combo]
    for k in s3d.GATE_BINS:                               # G0: base Asimov, halo at truth
        _chain_run(runs / c["base_gate"], [k], [HALO], s3d.TRUTH[k], 0.01, seed=k)
    _logs(logs, c["base_gate"], s3d.GATE_BINS)
    amp = {"absb": [0.30, 0.45, 0.60], "psi": [1.0] * 4, "lonlat": [1.0] * 6}
    for split in s3d.all_splits_of(combo):
        labs = s3d.piece_labels(split)
        g = s3d.run_name(combo, split, "asimov")
        for k in s3d.GATE_BINS:
            _chain_run(runs / g, [k], labs, s3d.TRUTH[k], 0.01, seed=k)
        _logs(logs, g, s3d.GATE_BINS)
        d = s3d.run_name(combo, split, "data")
        _result_run(runs, d, range(13), labs + ["gas_psf"], amp[split] + [5.0], 0.02, seed=3)
        _logs(logs, d, range(13))
    _result_run(runs, s3d.FIG6_A1_RUN, s3d.BAND, s3d.piece_labels("absb"), [0.2, 0.3, 0.4], 0.02, seed=4)
    w = np.zeros(len(a5b.PSI_BINS) - 1)
    w[10:60] = 1.0
    monkeypatch.setattr(a5b, "psi_weights", lambda split: {t: w for t in s3d.PIECES["psi" if split == "A4" else "lonlat"]})
    monkeypatch.setattr(s3d, "reading_r3", lambda fits_by_name, draws=0: {"status": "not computed", "reason": "test"})
    return tmp_path, runs, logs


def test_report_end_to_end_and_summary(cache):
    tmp, runs, logs = cache
    out = tmp / "out"
    out.mkdir()
    scope = tmp / "the scope note"
    scope.write_text("no confirmation here\n")
    args = ["report", "--combo", "s1", "--runs", str(runs), "--logs", str(logs), "--out-dir", str(out), "--scope", str(scope)]
    assert s3d.main(args) == 0
    res = json.loads((out / "S3D_s1.json").read_text())
    assert res["gates"]["G0"]["pass"] and all(v["pass"] for v in res["gates"]["G1"].values())
    assert abs(res["R1"]["joint"]["20_40_over_10_20"][1] - 1.5) < 0.1
    assert res["R2"]["total"]["dof"] == 6 and res["R3"]["status"] == "not computed"
    assert res["survival"]["status"] == "not applied"   # decided 29 Oct: no survival threshold
    assert res["R4"]["b00_20"]["ratio_to_fig6_ours"]["median"] == pytest.approx(0.9 / 0.6, abs=0.1)     # 3 x 0.3 over 3 x 0.2
    assert any("D2" in c for c in res["caveats"])
    scope.write_text("confirmed:\n  F: 0.5\n")
    assert s3d.main(args) == 0
    assert json.loads((out / "S3D_s1.json").read_text())["survival"]["status"] == "evaluated"
    assert s3d.main(["summary", "--out-dir", str(out)]) == 0
    md = (out / "S3D_summary.md").read_text()
    assert md.index("fig6-ours") < md.index("| S1 |") and "| S1 | |b| 10-20 |" in md


def test_report_refuses_when_one_gate_fails(cache):
    tmp, runs, logs = cache
    d = s3d.run_name("s1", "psi", "asimov")
    _chain_run(runs / d, [5], s3d.piece_labels("psi"), 0.9, 0.01)       # far from the truth: pull >> 1
    out = tmp / "out"
    out.mkdir()
    rc = s3d.main(["report", "--combo", "s1", "--runs", str(runs), "--logs", str(logs), "--out-dir", str(out)])
    assert rc == 2 and not list(out.iterdir())


def test_report_refuses_with_a_low_n_tau_data_task(cache):
    tmp, runs, logs = cache
    _logs(logs, s3d.run_name("s1", "absb", "data"), [7], n_tau=30.0)
    out = tmp / "out"
    out.mkdir()
    rc = s3d.main(["report", "--combo", "s1", "--runs", str(runs), "--logs", str(logs), "--out-dir", str(out)])
    assert rc == 2 and not list(out.iterdir())
