"""Tests for collect_results.py and results_registry.yaml (RUNBOOK_results.md).

Synthetic local-data trees in tmp_path: a staging mirror with a manifest, a chain cache, a fake
mount, and fake mcmc_results_kNN.npz files. Nothing here reads or writes the real cache.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import collect_results as cr  # noqa: E402

HALO = "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf"
TRUTH = {4: 0.35339, 5: 0.39684, 6: 0.30031}
PIECES = ["nfw_rho2split_b00_20_psf", "nfw_rho2split_b20_90_psf"]


def write_npz(path: Path, labels, centre, sigma=0.02, steps=60, walkers=8, junk_steps=0, seed=0, f_ml=None):
    """Fake run_mcmc output: chain (steps, walkers, n), logprob, stored percentiles."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    centre = np.broadcast_to(np.asarray(centre, float), (n,))
    ch = centre + sigma * rng.standard_normal((steps, walkers, n))
    lp = -0.5 * ((ch - centre) / sigma).sum(axis=2) ** 2
    if junk_steps:
        ch[:junk_steps, 0, :] = 50.0          # a stranded walker far from the posterior
        lp[:junk_steps, 0] = -1e13
    flat = ch.reshape(-1, n)
    p16, p50, p84 = np.percentile(flat, [16, 50, 84], axis=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, labels=np.array(labels), chain=ch, logprob=lp, f_p16=p16, f_p50=p50, f_p84=p84,
             f_ml=np.asarray(centre if f_ml is None else f_ml, float), loglike_ml=0.0, Ectr_mev=2e4)


def log_text(task, run, k, n_tau=None, saved=True, extra=""):
    s = f"task {task}: {run}  bin k={k}  (cfg.json)  host node-1\n"
    if n_tau is not None:
        s += f"autocorr status: {'achieved' if n_tau >= 50 else 'NOT achieved'} (min N/tau={n_tau:.3f})\n"
    s += extra
    if saved:
        s += f"Results saved to: Totani_reanalysis/mcmc/pixelwise_r2/{run}/mcmc_results_k{k:02d}.npz\n"
    return s


@pytest.fixture
def tree(tmp_path):
    """A local-data tree with one staged test 'T' (Asimov k04-k06 + data k04-k06) and a registry."""
    y2 = tmp_path
    man = y2 / "stage" / "jobs" / "r2_manifest_T.tsv"
    man.parent.mkdir(parents=True)
    rows = ["# config\tk\trun"]
    rows += [f"cfg_a.json\t{k}\tr2_t_asimov" for k in (4, 5, 6)]
    rows += [f"cfg_d.json\t{k}\tr2_t_data" for k in (4, 5, 6)]
    man.write_text("\n".join(rows) + "\n")
    (y2 / "cache" / "_logs").mkdir(parents=True)
    reg = {
        "paths": {"cache": "cache", "cache_logs": "cache/_logs", "mount": "mount",
                  "mount_runs": "mount/Totani_reanalysis/mcmc/pixelwise_r2", "staging": "stage",
                  "incoming": "inc", "paper_figures": "paper_figures", "fig6": "fig6"},
        "remote": {"host": "cluster", "root": "Scratch/x", "runs": "Scratch/x/runs", "logs": "Scratch/x/logs",
                   "galprop_logs": "Scratch/galprop/logs", "mac_year2": "$HOME/Y2"},
        "fit_job_name": "r2_latband", "run_script": "jobs/run_r2.qsub", "halo_label": HALO,
        "truth_fig6_halo": dict(TRUTH),
        "tests": {"T": {
            "title": "toy", "state": "staged", "manifest": "jobs/r2_manifest_T.tsv",
            "submit": "bash jobs/submit_T.sh", "build": {"job_name": "r2_T_tpl"},
            "runs": {"r2_t_asimov": "4-6", "r2_t_data": "4-6"},
            "gate": {"type": "asimov_pulls", "criterion": "toy", "bins": "4-6", "percentiles": "stored",
                     "max_abs_pull": 1.0, "min_n_tau": 50,
                     "checks": [{"run": "r2_t_asimov", "labels": "split_pieces"}]},
            "report": [{"argv": ["{py}", "-c", "print('report ran')"], "outputs": []}],
            "headlines": [{"name": "toy |b| ratio", "json": "T.json", "key": ["bands", "10-40", "r"]}],
        }},
    }
    return SimpleNamespace(y2=y2, reg=reg, cache=y2 / "cache", logs=y2 / "cache" / "_logs")


def fill_asimov(tree, centre=None, n_tau=80.0, junk_steps=0):
    for i, k in enumerate((4, 5, 6)):
        c = TRUTH[k] if centre is None else centre
        write_npz(tree.cache / "r2_t_asimov" / f"mcmc_results_k{k:02d}.npz", PIECES + ["ics_psf"],
                  [c, c, 0.5], junk_steps=junk_steps, seed=k)
        (tree.logs / f"r2_latband.o100.{i + 1}").write_text(log_text(i + 1, "r2_t_asimov", k, n_tau))


def status(tree):
    logs = cr.scan_logs(tree.logs, "r2_latband")
    return cr.test_status(tree.reg, "T", tree.y2, logs=logs)


# ----------------------------------------------------------------------------- parsing

def test_parse_bins():
    assert cr.parse_bins("4-6") == [4, 5, 6]
    assert cr.parse_bins("0-2, 7") == [0, 1, 2, 7]
    assert cr.parse_bins([3, "5-6"]) == [3, 5, 6]
    assert cr.parse_bins(7) == [7]
    assert cr.parse_bins(None) == []


def test_manifest_numbering_skips_comments(tree):
    rows = cr.read_manifest(tree.y2 / "stage" / "jobs" / "r2_manifest_T.tsv")
    assert [r["task"] for r in rows] == [1, 2, 3, 4, 5, 6]
    assert rows[3] == {"task": 4, "config": "cfg_d.json", "k": 4, "run": "r2_t_data"}


def test_parse_log_success_failure_and_unavailable():
    ok = cr.parse_log_text(log_text(7, "r2_x", 5, 63.2))
    assert (ok["task"], ok["run"], ok["k"], ok["n_tau"], ok["saved"], ok["failure"]) == (7, "r2_x", 5, 63.2, True, None)
    tb = cr.parse_log_text(log_text(2, "r2_x", 4, None, saved=False,
                                    extra="Traceback (most recent call last):\n  File \"a.py\"\nKeyError: 'ics'\n"))
    assert tb["failure"] == "traceback" and tb["error"] == "KeyError: 'ics'"
    late = cr.parse_log_text(log_text(2, "r2_x", 4, 60, extra="rm: No such file or directory\n"))
    assert late["failure"] is None and late["failure_after_save"] == "missing file"
    un = cr.parse_log_text(log_text(1, "r2_x", 4, None) + "autocorr status: unavailable\n")
    assert un["autocorr"] == "unavailable" and un["n_tau"] is None
    assert cr.parse_logname("r2_latband.o9998386.32") == {"name": "r2_latband", "job": 9998386, "task": 32}
    assert cr.parse_logname("r2_A5c_tpl.o123") == {"name": "r2_A5c_tpl", "job": 123, "task": None}


def test_newest_log_wins(tree):
    a = tree.logs / "r2_latband.o100.1"
    b = tree.logs / "r2_latband.o200.1"
    a.write_text(log_text(1, "r2_t_asimov", 4, None, saved=False, extra="Killed\n"))
    b.write_text(log_text(1, "r2_t_asimov", 4, 70.0))
    os.utime(a, (time.time() - 100, time.time() - 100))
    fits = cr.scan_logs(tree.logs, "r2_latband")["fits"]
    assert fits[("r2_t_asimov", 4)]["job"] == 200 and fits[("r2_t_asimov", 4)]["n_tau"] == 70.0


# ----------------------------------------------------------------------------- status

def test_qsub_ranges():
    cmds = cr.qsub_commands("jobs/m.tsv", [1, 2, 3, 7, 9, 10])
    assert cmds == ["qsub -v MANIFEST=jobs/m.tsv -t 1-3 jobs/run_r2.qsub",
                    "qsub -v MANIFEST=jobs/m.tsv -t 7 jobs/run_r2.qsub",
                    "qsub -v MANIFEST=jobs/m.tsv -t 9-10 jobs/run_r2.qsub"]


def test_nothing_run_gives_the_submit_script(tree):
    s = status(tree)
    assert s["counts"] == {"missing": 6} and s["nothing_started"]
    assert not s["warnings"]


def test_resubmit_only_missing_and_failed(tree):
    fill_asimov(tree)
    write_npz(tree.cache / "r2_t_data" / "mcmc_results_k04.npz", PIECES, 0.4)
    (tree.logs / "r2_latband.o100.4").write_text(log_text(4, "r2_t_data", 4, 55.0))
    (tree.logs / "r2_latband.o100.5").write_text(
        log_text(5, "r2_t_data", 5, None, saved=False, extra="Traceback (most recent call last):\nMemoryError\n"))
    s = status(tree)
    by = {(r["run"], r["k"]): r["state"] for r in s["tasks"]}
    assert by[("r2_t_data", 5)] == "failed" and by[("r2_t_data", 6)] == "missing"
    assert s["resubmit"] == ["qsub -v MANIFEST=jobs/r2_manifest_T.tsv -t 5-6 jobs/run_r2.qsub"]


def test_unconverged_task_is_moved_aside_then_resubmitted(tree):
    fill_asimov(tree)
    (tree.logs / "r2_latband.o100.2").write_text(log_text(2, "r2_t_asimov", 5, 31.0))
    s = status(tree)
    assert [r["state"] for r in s["tasks"] if r["k"] == 5 and r["run"] == "r2_t_asimov"] == ["unconverged"]
    assert s["resubmit_unconverged"][0].startswith("mv ") and s["resubmit_unconverged"][0].endswith(".unconverged")
    assert s["resubmit_unconverged"][-1] == "qsub -v MANIFEST=jobs/r2_manifest_T.tsv -t 2 jobs/run_r2.qsub"


def test_registry_bins_not_in_manifest_warn(tree):
    tree.reg["tests"]["T"]["runs"]["r2_t_data"] = "4-7"
    s = status(tree)
    assert any("r2_t_data k07" in w for w in s["warnings"])


def test_run_prefix_adds_manifest_runs(tree):
    t = tree.reg["tests"]["T"]
    t["runs"] = {}
    t["run_prefix"] = "r2_t_"
    tasks, warn = cr.test_tasks(tree.reg, "T", tree.y2)
    assert len(tasks) == 6 and not warn


# ----------------------------------------------------------------------------- gates

def test_asimov_gate_pass(tree):
    fill_asimov(tree)
    g = cr.evaluate_gate(tree.reg, "T", status(tree), tree.y2, out_dir=tree.y2)
    assert g["verdict"] == "PASS" and len(g["rows"]) == 6


def test_asimov_gate_fails_on_pull(tree):
    fill_asimov(tree, centre=0.6)
    g = cr.evaluate_gate(tree.reg, "T", status(tree), tree.y2, out_dir=tree.y2)
    assert g["verdict"] == "FAIL" and not g["proceed"]


def test_asimov_gate_not_ready_without_n_tau(tree):
    fill_asimov(tree)
    for p in tree.logs.iterdir():
        p.unlink()
    g = cr.evaluate_gate(tree.reg, "T", status(tree), tree.y2, out_dir=tree.y2)
    assert g["verdict"] == "NOT READY"
    assert any("N/tau unknown" in p for p in g["problems"])


def test_asimov_gate_fails_on_convergence(tree):
    fill_asimov(tree, n_tau=40.0)
    g = cr.evaluate_gate(tree.reg, "T", status(tree), tree.y2, out_dir=tree.y2)
    assert g["verdict"] == "FAIL"


def test_clean_percentiles_drop_stranded_walkers(tree):
    """Stored percentiles include the junk steps, clean ones do not (NOTES sec. 15)."""
    fill_asimov(tree, junk_steps=20)
    run = tree.cache / "r2_t_asimov"
    st = cr.bin_percentiles(run, 5, "stored")
    cl = cr.bin_percentiles(run, 5, "clean")
    assert cl[4] == 20 and st[4] == 0
    import a5b_shape
    assert a5b_shape.load_clean(run, 5)["chain"].max() < 1.0      # no stranded-walker sample survives
    assert abs(cl[2][0] - TRUTH[5]) < 0.01 and cl[3][0] < 0.5
    assert cr.bin_percentiles(run, 5, "clean", min_drop=30)[4] == 30


def test_requirements_block_gate_and_report(tree):
    fill_asimov(tree)
    (tree.y2 / "B.json").write_text(json.dumps({"check1": {"pass": {"zechlin": False}}, "check3": {"pass": True}}))
    tree.reg["tests"]["T"]["requires"] = [
        {"json": "B.json", "key": ["check1", "pass", "zechlin"], "equals": True, "why": "check 1"},
        {"json": "B.json", "key": ["check3", "pass"], "equals": True},
        {"json": "B.json", "key": ["check2", "pass"], "equals": True, "why": "check 2"}]
    g = cr.evaluate_gate(tree.reg, "T", status(tree), tree.y2, out_dir=tree.y2)
    assert g["verdict"].startswith("BLOCKED") and not g["proceed"]
    assert len(g["problems"]) == 2
    assert g["problems"][1] == "B.json : check2.pass absent (check 2)"
    args = SimpleNamespace(rerun_final=False, sandbox=None)
    assert "BLOCKED" in cr.run_report(tree.reg, "T", status(tree), g, args, tree.y2)["refused"]


def test_default_rerun_recorded_exception(tree):
    """k02 misses fig6 by 5%: FAIL, unless a recorded exception lists exactly that bin."""
    fig6, rerun = tree.y2 / "fig6", tree.cache / "r2_t_data"
    rerun.mkdir()
    for k in range(3):
        write_npz(fig6 / f"mcmc_results_k{k:02d}.npz", [HALO], 0.3, seed=k)
        d = dict(np.load(fig6 / f"mcmc_results_k{k:02d}.npz"))
        d["f_p50"] = d["f_p50"] * (1.05 if k == 2 else 1.0)
        np.savez(rerun / f"mcmc_results_k{k:02d}.npz", **d)
        (tree.logs / f"r2_latband.o5.{k + 1}").write_text(log_text(k + 1, "r2_t_data", k, 60.0))
    t = tree.reg["tests"]["T"]
    t["runs"] = {"r2_t_data": "0-2"}
    t["manifest"] = None
    t["gate"] = {"type": "default_rerun", "run": "r2_t_data", "bins": "0-2", "max_rel": 0.01, "min_n_tau": 50}
    st = cr.test_status(tree.reg, "T", tree.y2, logs=cr.scan_logs(tree.logs, "r2_latband"))
    g = cr.evaluate_gate(tree.reg, "T", st, tree.y2, out_dir=tree.y2)
    assert g["verdict"] == "FAIL" and g["failed_bins"] == [2]
    t["gate"]["recorded_exception"] = {"bins": [2], "decided": "2026-10-21", "where": "NOTES", "text": "noise"}
    g = cr.evaluate_gate(tree.reg, "T", st, tree.y2, out_dir=tree.y2)
    assert g["verdict"] == "FAIL, RECORDED EXCEPTION" and g["proceed"]
    t["gate"]["recorded_exception"]["bins"] = [1]         # never widens to a bin it does not list
    assert not cr.evaluate_gate(tree.reg, "T", st, tree.y2, out_dir=tree.y2)["proceed"]


# ----------------------------------------------------------------------------- report

def test_report_refused_until_gate_passes(tree, monkeypatch):
    called = []
    monkeypatch.setattr(cr.subprocess, "run", lambda *a, **k: called.append(a))
    fill_asimov(tree, centre=0.6)
    st = status(tree)
    g = cr.evaluate_gate(tree.reg, "T", st, tree.y2, out_dir=tree.y2)
    r = cr.run_report(tree.reg, "T", st, g, SimpleNamespace(rerun_final=False, sandbox=None), tree.y2)
    assert r["refused"] == "gate FAIL" and not called


def test_report_runs_after_pass_and_validate_stops(tree, tmp_path):
    fill_asimov(tree)
    for k in (4, 5, 6):
        write_npz(tree.cache / "r2_t_data" / f"mcmc_results_k{k:02d}.npz", PIECES, 0.4)
    sb = tmp_path / "sb"
    sb.mkdir()
    st = status(tree)
    g = cr.evaluate_gate(tree.reg, "T", st, tree.y2, out_dir=tree.y2)
    args = SimpleNamespace(rerun_final=False, sandbox=str(sb))
    r = cr.run_report(tree.reg, "T", st, g, args, tree.y2)
    assert r["refused"] is None and r["failed"] is None and r["ran"] == ["-c"]
    step = tree.reg["tests"]["T"]["report"][0]
    step["argv"] = ["{py}", "-c", f"import json; open({str(sb / 'T.json')!r}, 'w').write(json.dumps({{'asimov': {{'pass': False}}}}))"]
    step["validate"] = [{"json": "T.json", "key": ["asimov", "pass"], "equals": True}]
    r = cr.run_report(tree.reg, "T", st, g, args, tree.y2)
    assert r["failed"].startswith("the report's own validation failed")


def test_final_test_needs_rerun_flag(tree):
    tree.reg["tests"]["T"]["state"] = "final"
    g = {"proceed": True, "verdict": "PASS"}
    r = cr.run_report(tree.reg, "T", status(tree), g, SimpleNamespace(rerun_final=False, sandbox=None), tree.y2)
    assert "final" in r["refused"]


def test_sandbox_guard_restores_fixed_outputs(tmp_path):
    real = tmp_path / "real.json"
    real.write_text("old")
    sb = tmp_path / "sb"
    sb.mkdir()
    with cr.OutputGuard(sb, [real]):
        real.write_text("new")
    assert real.read_text() == "old" and (sb / "fixed__real.json").read_text() == "new"


def test_paper_figures_copied_only_if_folder_exists(tree, tmp_path, monkeypatch):
    monkeypatch.setattr(cr, "REAN", tmp_path / "rean")
    fig = tmp_path / "rean" / "figures" / "some_analysis" / "f.pdf"
    fig.parent.mkdir(parents=True)
    fig.write_bytes(b"%PDF")
    t = {"figures": [{"path": "figures/some_analysis/f.pdf", "paper": True},
                     {"path": "figures/some_analysis/f.pdf", "paper": False, "paper_name": "no.pdf"}]}
    assert cr.copy_paper_figures(tree.reg, t, tree.y2) == []
    (tree.y2 / "paper_figures").mkdir()
    assert cr.copy_paper_figures(tree.reg, t, tree.y2) == [str(tree.y2 / "paper_figures" / "f.pdf")]
    assert cr.copy_paper_figures(tree.reg, t, tree.y2) == []        # unchanged: not copied again


def test_b_pixelwise_delta(tree):
    fig6 = tree.y2 / "fig6"
    for k in range(3, 8):
        write_npz(fig6 / f"mcmc_results_k{k:02d}.npz", [HALO, "iso"], [0.40, 1.0], seed=k, f_ml=[0.40, 1.0])
        write_npz(tree.cache / "r2_faint_msp_r000_data" / f"mcmc_results_k{k:02d}.npz", [HALO, "iso"],
                  [0.42, 1.0], seed=10 + k, junk_steps=5)
    for k in (4, 5, 6):
        write_npz(tree.cache / "r2_faint_asimov_ref" / f"mcmc_results_k{k:02d}.npz", [HALO], 0.40, seed=k)
        write_npz(tree.cache / "r2_faint_zechlin_r000" / f"mcmc_results_k{k:02d}.npz", [HALO], 0.38, seed=20 + k)
    out = tree.y2 / "B_pixelwise.json"
    assert cr.b_pixelwise(tree.cache, out, reg=tree.reg, year2=tree.y2) == 0
    d = json.loads(out.read_text())
    z = d["mode_a"]["zechlin_r000"]["k05"]
    assert z["delta"] == pytest.approx(-0.02, abs=0.005) and z["dropped_steps"] == [20, 20]
    assert d["mode_a"]["msp_r000"] is None
    b = d["mode_b"]["msp_r000"]["k05"]
    assert b["delta_over_fig6_f_ml"] == pytest.approx(0.05, abs=0.0125)


# ----------------------------------------------------------------------------- fetch

def test_fetch_skips_unchanged_and_fresh(tree):
    src_root = tree.y2 / "mount"
    src = src_root / "Totani_reanalysis" / "mcmc" / "pixelwise_r2" / "r2_t_data" / "mcmc_results_k04.npz"
    write_npz(src, PIECES, 0.4)
    old = time.time() - 600
    os.utime(src, (old, old))
    (src_root / "logs").mkdir()
    lg = src_root / "logs" / "r2_latband.o9.4"
    lg.write_text(log_text(4, "r2_t_data", 4, 60.0))
    os.utime(lg, (old, old))
    (src_root / "logs" / "other_job.o1").write_text("not ours")
    s1 = cr.fetch(tree.reg, src_root, tree.cache, tree.logs, tests=None, runs={"r2_t_data": [4, 5]})
    assert s1["copied"] == 1 and s1["logs"] == 1
    assert (tree.cache / "r2_t_data" / "mcmc_results_k04.npz").read_bytes() == src.read_bytes()
    assert not (tree.logs / "other_job.o1").exists()
    s2 = cr.fetch(tree.reg, src_root, tree.cache, tree.logs, runs={"r2_t_data": [4]})
    assert s2["copied"] == 0 and s2["skipped"] == 1 and s2["logs"] == 0
    os.utime(src, (old + 300, old + 300))                        # same size, newer on the source
    assert cr.fetch(tree.reg, src_root, tree.cache, tree.logs, runs={"r2_t_data": [4]})["copied"] == 1
    os.utime(src, None)                                          # being written right now
    assert cr.fetch(tree.reg, src_root, tree.cache, tree.logs, runs={"r2_t_data": [4]})["fresh"] == 1


def test_fetch_dry_run_copies_nothing(tree):
    src = tree.y2 / "m" / "Totani_reanalysis" / "mcmc" / "pixelwise_r2" / "r2_t_data" / "mcmc_results_k04.npz"
    write_npz(src, PIECES, 0.4)
    os.utime(src, (time.time() - 600,) * 2)
    st = cr.fetch(tree.reg, tree.y2 / "m", tree.cache, tree.logs, dry=True, runs={"r2_t_data": [4]})
    assert st["copied"] == 1 and not (tree.cache / "r2_t_data").exists()


def test_rsync_commands(tree):
    cmds = cr.rsync_commands(tree.reg)
    assert "cluster:Scratch/x/runs/" in cmds[1] and "--include='/r2_t_data/mcmc_results_k??.npz'" in cmds[1]
    assert "--include='r2_T_tpl.o*'" in cmds[2] and "Scratch/galprop/logs" in cmds[3]
    assert cmds[-1].startswith("python3 robustness/common/collect_results.py fetch --source")


# ----------------------------------------------------------------------------- summary

def test_summary_reads_only_json(tree, tmp_path):
    st = {"T": status(tree)}
    gt = {"T": cr.evaluate_gate(tree.reg, "T", st["T"], tree.y2, out_dir=tree.y2)}
    md = tmp_path / "S.md"
    txt = cr.write_summary(tree.reg, st, gt, md, out_dir=tree.y2)
    assert "not yet (file absent)" in txt and "toy \\|b\\| ratio" in txt
    (tree.y2 / "T.json").write_text(json.dumps({"bands": {"10-40": {"r": [1.26, 1.35, 1.43]}}}))
    txt = cr.write_summary(tree.reg, st, gt, md, out_dir=tree.y2)
    assert "1.35 [1.26, 1.43]" in txt and "`robustness/T.json : bands.10-40.r`" in txt
    assert "bash jobs/submit_T.sh" in txt


def test_get_key_and_fmt():
    assert cr.get_key([{"a": 1}, {"a": 2}], [1, "a"]) == 2
    assert cr.get_key({"4": 1}, [4]) == 1
    with pytest.raises(KeyError):
        cr.get_key({"a": 1}, ["b"])
    assert cr.fmt_value({"zechlin": False, "manconi": True}) == "zechlin no, manconi yes"
    assert cr.fmt_value(0.0141, "+.3f") == "+0.014"


# ----------------------------------------------------------------------------- the real registry

REAL = cr.load_registry()
STAGING = cr.YEAR2 / REAL["paths"]["staging"]


def test_real_registry_entries_complete():
    for tid, t in REAL["tests"].items():
        assert t.get("state") in ("final", "partial", "staged", "planned"), tid
        assert t.get("gate", {}).get("type") in ("asimov_pulls", "default_rerun", "convergence", "script",
                                                  "manual", "pending"), tid
        assert t.get("gate", {}).get("criterion"), tid
        assert "paper_items" in t and "notes" in t, tid
        for step in t.get("report") or []:
            if "builtin" in step:
                assert step["builtin"] in cr.BUILTINS, tid
            else:
                assert (cr.REAN / step["argv"][1]).exists(), (tid, step["argv"][1])
        if t["gate"]["type"] == "asimov_pulls":
            assert {c["run"] for c in t["gate"]["checks"]} <= set(t["runs"]), tid


@pytest.mark.skipif(not STAGING.is_dir(), reason="staging mirror not present")
@pytest.mark.parametrize("tid", [t for t, v in REAL["tests"].items() if v.get("manifest")])
def test_real_registry_matches_staged_manifests(tid):
    """Every registered (run, k) is a manifest task and every manifest task of those runs is registered."""
    if not (STAGING / REAL["tests"][tid]["manifest"]).exists():
        pytest.skip(f"{tid} manifest not staged")
    tasks, warn = cr.test_tasks(REAL, tid)
    assert not warn, warn
    assert all(x["task"] for x in tasks)


@pytest.mark.skipif(not STAGING.is_dir(), reason="staging mirror not present")
def test_real_registry_build_job_names_match_qsub_scripts():
    names = set()
    for p in (STAGING / "jobs").glob("*.qsub"):
        for line in p.read_text().splitlines():
            if line.startswith("#$ -N"):
                names.add(line.split()[-1])
    assert REAL["fit_job_name"] in names
    for tid, t in REAL["tests"].items():
        b = t.get("build")
        if b and b.get("log_dir") != "galprop":
            assert b["job_name"] in names, tid
