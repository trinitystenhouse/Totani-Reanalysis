"""collect_results.py: name probing for a mount with a stale listing, and the second cached-log folder."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import collect_results as cr  # noqa: E402

HALO = "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf"


def log_text(task, run, k, n_tau=80.0):
    return (f"task {task}: {run}  bin k={k}  (cfg.json)  host n1\nautocorr status: achieved (min N/tau={n_tau:.3f})\n"
            f"Results saved to: Totani_reanalysis/mcmc/pixelwise_r2/{run}/mcmc_results_k{k:02d}.npz\n")


def reg_for(tmp: Path, extra=None):
    paths = {"cache": "cache", "cache_logs": "cache/_logs", "mount": "mount", "staging": "stage", "incoming": "inc",
             "mount_runs": "mount/Totani_reanalysis/mcmc/pixelwise_r2"}
    if extra:
        paths["cache_logs_extra"] = extra
    return {"paths": paths, "fit_job_name": "r2_latband", "fit_job_patterns": ["d3_own_*"], "run_script": "jobs/run_r2.qsub",
            "remote": {"host": "m", "root": "x", "runs": "x/r", "logs": "x/l", "galprop_logs": "x/g", "mac_year2": "y"},
            "tests": {"T": {"state": "staged", "runs": {"r2_t": "4-5"}, "job_ids": [100, None]},
                      "U": {"state": "staged", "runs": {"r2_u": "4"}, "job_ids": [200]}}}


def old_age(p: Path):
    t = time.time() - 3600
    os.utime(p, (t, t))


def test_scan_cache_logs_default_is_unchanged_and_extra_merges(tmp_path):
    a, b = tmp_path / "cache" / "_logs", tmp_path / "cache" / "logs"
    a.mkdir(parents=True)
    b.mkdir(parents=True)
    (a / "r2_latband.o100.1").write_text(log_text(1, "r2_t", 4))
    (b / "r2_latband.o100.1").write_text(log_text(1, "r2_t", 4))
    (b / "r2_latband.o101.2").write_text(log_text(2, "r2_t", 5))
    plain = cr.scan_cache_logs(reg_for(tmp_path), tmp_path)
    assert set(plain["fits"]) == {("r2_t", 4)}                      # key absent: only cache_logs, as before
    both = cr.scan_cache_logs(reg_for(tmp_path, ["cache/logs"]), tmp_path)
    assert set(both["fits"]) == {("r2_t", 4), ("r2_t", 5)}
    assert cr.all_logs(reg_for(tmp_path, ["cache/logs"]), tmp_path)["fits"][("r2_t", 5)]["job"] == 101


def test_probe_job_specs():
    reg = reg_for(Path("."))
    assert cr.probe_job_specs(reg) == [("r2_latband", 100), ("r2_latband", 200)]
    assert cr.probe_job_specs(reg, tests=["U"], extra=["d3_own_sa50_r12:15079"]) == [("r2_latband", 200), ("d3_own_sa50_r12", 15079)]


def test_probe_logs_by_name_never_lists(tmp_path, monkeypatch):
    root, cache = tmp_path / "mount", tmp_path / "cache" / "_logs"
    (root / "logs").mkdir(parents=True)
    for t in (1, 3):
        f = root / "logs" / f"r2_latband.o100.{t}"
        f.write_text(log_text(t, "r2_t", 3 + t))
        old_age(f)
    g = root / "logs" / "d3_own_sa50_r12.o15079.2"
    g.write_text(log_text(2, "r2_g", 5))
    old_age(g)

    def no_listing(self):
        raise AssertionError("directory listing used")
    monkeypatch.setattr(Path, "iterdir", no_listing)
    st = cr.probe_logs(root, cache, [("r2_latband", 100), ("d3_own_sa50_r12", 15079)], max_task=5)
    assert st == {"logs": 3, "found": 3, "budget_hit": False}
    assert sorted(p.name for p in cache.glob("*")) == ["d3_own_sa50_r12.o15079.2", "r2_latband.o100.1", "r2_latband.o100.3"]
    again = cr.probe_logs(root, cache, [("r2_latband", 100)], max_task=5)
    assert again["found"] == 2 and again["logs"] == 0               # unchanged: not copied again


def test_probe_logs_dry_run_and_budget(tmp_path):
    root, cache = tmp_path / "m", tmp_path / "c"
    (root / "logs").mkdir(parents=True)
    f = root / "logs" / "r2_latband.o100.1"
    f.write_text("x")
    old_age(f)
    assert cr.probe_logs(root, cache, [("r2_latband", 100)], dry=True)["logs"] == 1 and not cache.exists()
    assert cr.probe_logs(root, cache, [("r2_latband", 100)], budget=-1.0)["budget_hit"]


def test_fetch_with_probe_uses_names_for_logs_and_still_copies_chains(tmp_path, monkeypatch):
    reg = reg_for(tmp_path)
    root = tmp_path / "mount"
    (root / "logs").mkdir(parents=True)
    run = root / "Totani_reanalysis" / "mcmc" / "pixelwise_r2" / "r2_t"
    run.mkdir(parents=True)
    npz = run / "mcmc_results_k04.npz"
    npz.write_bytes(b"x" * 10)
    old_age(npz)
    lg = root / "logs" / "r2_latband.o100.1"
    lg.write_text(log_text(1, "r2_t", 4))
    old_age(lg)
    seen = []
    real = Path.iterdir
    monkeypatch.setattr(Path, "iterdir", lambda self: seen.append(self) or real(self))
    st = cr.fetch(reg, root, tmp_path / "cache", tmp_path / "cache" / "_logs", tests=["T"],
                  probe={"jobs": [], "max_task": 3, "budget": 30})
    assert st["copied"] == 1 and (tmp_path / "cache" / "r2_t" / "mcmc_results_k04.npz").exists()
    assert (tmp_path / "cache" / "_logs" / "r2_latband.o100.1").exists()
    assert not [p for p in seen if p.name == "logs"]               # the log folder was not listed


def test_mount_probe_answers_by_name_when_listing_is_empty(tmp_path):
    m = tmp_path / "mount"
    (m / "Totani_reanalysis" / "mcmc" / "pixelwise_r2").mkdir(parents=True)
    assert not cr.mount_up(m / "Totani_reanalysis" / "mcmc" / "pixelwise_r2")      # empty listing: the old check says down
    assert cr.mount_probe(m)
    assert not cr.mount_probe(tmp_path / "nowhere")


# ----------------------------------------------------------------------------- extra_manifests

def two_manifest_reg(tmp: Path):
    jobs = tmp / "stage" / "jobs"
    jobs.mkdir(parents=True)
    (jobs / "r2_manifest_A.tsv").write_text("# c\tk\trun\n" + "".join(f"a.json\t{k}\tr2_a\n" for k in (4, 5, 6)))
    (jobs / "r2_manifest_Agate.tsv").write_text("# c\tk\trun\n" + "".join(f"g.json\t{k}\tr2_a_asimov\n" for k in (4, 5, 6)))
    (tmp / "cache" / "_logs").mkdir(parents=True)
    reg = reg_for(tmp)
    reg["tests"] = {"A": {"state": "staged", "manifest": "jobs/r2_manifest_A.tsv", "extra_manifests": ["jobs/r2_manifest_Agate.tsv"],
                          "runs": {"r2_a": "4-6", "r2_a_asimov": "4-6"}, "gate": {"min_n_tau": 50}}}
    return reg


def test_extra_manifest_numbers_each_task_within_its_own_manifest(tmp_path):
    reg = two_manifest_reg(tmp_path)
    tasks, warn = cr.test_tasks(reg, "A", tmp_path)
    assert not warn
    got = {(x["run"], x["k"]): (x["task"], x["manifest"]) for x in tasks}
    assert got[("r2_a", 5)] == (2, "jobs/r2_manifest_A.tsv")
    assert got[("r2_a_asimov", 5)] == (2, "jobs/r2_manifest_Agate.tsv")      # numbering restarts in each manifest


def test_extra_manifest_resubmit_lines_use_the_right_manifest(tmp_path):
    reg = two_manifest_reg(tmp_path)
    (tmp_path / "cache" / "r2_a").mkdir()
    for k in (4, 5):
        (tmp_path / "cache" / "r2_a" / f"mcmc_results_k{k:02d}.npz").write_bytes(b"x")
    st = cr.test_status(reg, "A", tmp_path, logs={"fits": {}, "builds": {}})
    lines = st["resubmit"]
    assert "qsub -v MANIFEST=jobs/r2_manifest_A.tsv -t 3 jobs/run_r2.qsub" in lines
    assert "qsub -v MANIFEST=jobs/r2_manifest_Agate.tsv -t 1-3 jobs/run_r2.qsub" in lines


def test_unlisted_manifest_row_and_unregistered_bin_are_flagged(tmp_path):
    reg = two_manifest_reg(tmp_path)
    reg["tests"]["A"]["runs"]["r2_a_asimov"] = "4-5"
    tasks, warn = cr.test_tasks(reg, "A", tmp_path)
    assert any("r2_a_asimov k06 is in jobs/r2_manifest_Agate.tsv but not in the registry bins" in w for w in warn)


def test_partly_staged_manifests_do_not_produce_false_not_in_manifest_warnings(tmp_path):
    reg = two_manifest_reg(tmp_path)
    (tmp_path / "stage" / "jobs" / "r2_manifest_Agate.tsv").unlink()
    tasks, warn = cr.test_tasks(reg, "A", tmp_path)
    assert warn == ["manifest jobs/r2_manifest_Agate.tsv not found in the staging mirror (not staged yet)"]
    assert {x["task"] for x in tasks if x["run"] == "r2_a_asimov"} == {None}


# ----------------------------------------------------------------------------- rerun

def _log(job, task, run, k, n_tau=None, saved=False, failure=None):
    return {"task": task, "run": run, "k": k, "n_tau": n_tau, "saved": saved, "already_done": False, "failure": failure,
            "error": None, "autocorr": None, "file": f"x.o{job}.{task}", "job": job, "mtime": 1.0, "log_task": task}


def rerun_reg(tmp: Path):
    (tmp / "stage" / "jobs").mkdir(parents=True)
    (tmp / "cache" / "_logs").mkdir(parents=True)
    reg = reg_for(tmp)
    reg["tests"] = {"R": {"state": "partial", "manifest": "jobs/r2_manifest_R.tsv",
                          "job_manifests": {7: "jobs/r2_manifest_R.tsv", 9: "jobs/r2_manifest_Rside.tsv"},
                          "runs": {"r2_r": "3-7"}, "gate": {"min_n_tau": 50}}}
    return reg


def test_rerun_plan_numbers_tasks_from_logs_and_flags_the_unnumbered(tmp_path):
    reg = rerun_reg(tmp_path)
    cache = tmp_path / "cache" / "r2_r"
    cache.mkdir()
    (cache / "mcmc_results_k03.npz").write_bytes(b"x")                    # cached, N/tau 30 in its log
    logs = {"fits": {("r2_r", 3): _log(7, 1, "r2_r", 3, n_tau=30.0, saved=True),
                     ("r2_r", 4): _log(9, 5, "r2_r", 4),                  # log ends without a result, job 9
                     ("r2_r", 5): _log(7, 3, "r2_r", 5, failure="traceback")},
            "builds": {}}
    plan = cr.rerun_plan(reg, cr.test_status(reg, "R", tmp_path, logs=logs))
    assert [r["k"] for r in plan["unconverged"]] == [3]
    assert plan["unconverged"][0]["lines"][0].startswith("mv Totani_reanalysis/mcmc/pixelwise_r2/r2_r/mcmc_results_k03.npz")
    assert plan["unconverged"][0]["lines"][1] == "qsub -l h_rt=36:0:0 -l mem=8G -v MANIFEST=jobs/r2_manifest_R.tsv -t 1 jobs/run_r2.qsub"
    assert plan["stopped"][0]["lines"] == ["qsub -l h_rt=36:0:0 -l mem=8G -v MANIFEST=jobs/r2_manifest_Rside.tsv -t 5 jobs/run_r2.qsub"]
    assert plan["failed"][0]["lines"][0].endswith("-t 3 jobs/run_r2.qsub") and "r2_manifest_R.tsv" in plan["failed"][0]["lines"][0]
    assert sorted(r["k"] for r in plan["unnumbered"]) == [6, 7] and all(r["lines"] == [] for r in plan["unnumbered"])


def test_rerun_plan_skips_final_tests_and_converged_tasks(tmp_path):
    reg = rerun_reg(tmp_path)
    cache = tmp_path / "cache" / "r2_r"
    cache.mkdir()
    for k in range(3, 8):
        (cache / f"mcmc_results_k{k:02d}.npz").write_bytes(b"x")
    logs = {"fits": {("r2_r", k): _log(7, k - 2, "r2_r", k, n_tau=80.0, saved=True) for k in range(3, 8)}, "builds": {}}
    assert not any(cr.rerun_plan(reg, cr.test_status(reg, "R", tmp_path, logs=logs)).values())
    reg["tests"]["R"]["state"] = "final"
    assert not any(cr.rerun_plan(reg, cr.test_status(reg, "R", tmp_path, logs={"fits": {}, "builds": {}})).values())


def test_probe_specs_use_the_job_log_prefix():
    reg = reg_for(Path("."))
    reg["tests"]["T"]["job_log_prefix"] = {100: "d3_own_x"}
    assert cr.probe_job_specs(reg, tests=["T"]) == [("d3_own_x", 100)]
