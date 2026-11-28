#!/usr/bin/env python3
r"""
Collect, check and report the cluster results of the robustness tests ("when the jobs come back").

Reads results_registry.yaml (one entry per test) and does, per test:

  fetch    copy finished mcmc_results_kNN.npz files and the job logs into r2cache/ (chains
           to r2cache/<run>/, logs to r2cache/_logs/), from the sshfs mount or from a local
           rsync target (--source). A file already in the cache with the same size is skipped,
           a source file modified in the last 2 min is skipped (it may still be written).
           When the mount is down it prints the rsync-over-ssh command to run on the Mac.
  status   tasks done, missing and failed (logs parsed for tracebacks, "autocorr status" and
           N/tau), with the qsub commands that resubmit exactly the tasks that have no result.
  gates    each test's Asimov (or equivalent) gate, criterion as fixed in its scope.
  report   runs each report whose gate passes, writes the JSONs and figures to the test's analysis
           folder, and copies figures marked paper: true to Totani_reanalysis/figures/paper_plots/
           (and to the manuscript folder in the registry, if it exists).
           A data report is never run before its gate passes. --sandbox DIR writes every output
           to DIR and leaves the real outputs untouched (files a script writes to fixed paths are
           restored afterwards).
  summary  robustness/RESULTS_STATUS.md, one table with every headline number and the file
           and key it was read from. Numbers come only from the report JSONs.
  all      fetch, status, gates, report, summary.

Burn-in: the first ~20 saved steps of every chain hold walkers at logprob ~ -1e13 (NOTES sec.
15). Every chain-based statistic computed here (the "clean" gate percentiles and the A5b
north-south and loop-free numbers) uses a5b_shape.load_clean, which drops every step up to the
last junk step. Stored f_p16/f_p50/f_p84 are used only where the scope defines the gate that way.

All numbers are statistical only, template-level, within the stated foreground model. 2 Delta lnL
is a diagnostic, never a significance.

Usage (from Totani_reanalysis/)
  python3 robustness/common/collect_results.py fetch [--source "<local data>/r2_incoming"] [--dry-run]
  python3 robustness/common/collect_results.py fetch --probe-names [--jobs d3_own_sa50_r12:15079,...]   (stale mount listing)
  python3 robustness/common/collect_results.py status [--tests A5b A8]
  python3 robustness/common/collect_results.py gates
  python3 robustness/common/collect_results.py rerun [--tests ...]   (tasks to rerun, exact qsub lines, 36 h and 8 GB)
  python3 robustness/common/collect_results.py report [--tests A5b] [--sandbox DIR] [--rerun-final]
  python3 robustness/common/collect_results.py summary
  python3 robustness/common/collect_results.py rsync-command
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent            # robustness/common/
ROB = HERE.parent                                  # robustness/
REAN = HERE.parents[1]                                 # Totani_reanalysis/
YEAR2 = Path(os.environ.get("HALO_LOCAL_DATA") or HERE.parents[2].parent / "local_data")  # local data folder (as rpaths.YEAR2)
REGISTRY = HERE / "results_registry.yaml"
STATUS_MD = ROB / "RESULTS_STATUS.md"
FIGDIR = ROB                                       # step "figures" are <analysis>/figures/<name>
sys.path.insert(0, str(HERE))


def tdir(t: dict) -> Path:
    """The analysis folder of a registry test (its `dir:` field): report JSONs, SCOPE files and
    `figures/` live there. Tests without `dir` use robustness/ itself."""
    return ROB / t.get("dir", ".")

FRESH_S = 120                                      # skip source files younger than this
TASK_RE = re.compile(r"task (\d+): (\S+)\s+bin k=(\d+)")
AUTOCORR_RE = re.compile(r"autocorr status: ([^\n(]*?)\s*\(min N/tau=([-+0-9.eE]+|nan|inf)\)")
SAVED_RE = re.compile(r"Results saved to: \S*mcmc_results_k(\d+)\.npz")
ALREADY_RE = re.compile(r"already done: \S*mcmc_results_k(\d+)\.npz")
LOGNAME_RE = re.compile(r"^(?P<name>.+)\.o(?P<job>\d+)(?:\.(?P<task>\d+))?$")
FAIL_PATTERNS = [
    (re.compile(r"Traceback \(most recent call last\)"), "traceback"),
    (re.compile(r"\bMemoryError\b"), "MemoryError"),
    (re.compile(r"\bKilled\b"), "killed"),
    (re.compile(r"Segmentation fault|core dumped"), "segfault"),
    (re.compile(r"exceeded (?:limit|h_rt|memory)|job killed", re.I), "scheduler limit"),
    (re.compile(r"^missing manifest|^no line \d+ in", re.M), "job script error"),
    (re.compile(r"No such file or directory"), "missing file"),
    (re.compile(r"mismatch", re.I), "checksum mismatch"),
]
NOTE = ("statistical errors only, template-level, within the fig6 foreground model; "
        "2 Delta lnL is a diagnostic, not a significance")


# ----------------------------------------------------------------------------- registry

def load_registry(path: Path = REGISTRY) -> dict:
    reg = yaml.safe_load(path.read_text())
    reg["_path"] = str(path)
    return reg


def parse_bins(spec) -> list[int]:
    """'4-6' -> [4, 5, 6], [3, 5] -> [3, 5], 7 -> [7]."""
    if spec is None:
        return []
    if isinstance(spec, int):
        return [spec]
    if isinstance(spec, (list, tuple)):
        out = []
        for s in spec:
            out += parse_bins(s)
        return sorted(set(out))
    s = str(spec).strip()
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def ypath(reg: dict, key: str, year2: Path = YEAR2) -> Path:
    return year2 / reg["paths"][key]


def read_manifest(path: Path) -> list[dict]:
    """Non-comment lines of a run_r2 manifest, numbered as SGE task ids (1-based)."""
    rows = []
    if not path.exists():
        return rows
    n = 0
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        n += 1
        f = line.split("\t")
        if len(f) < 3:
            f = line.split()
        rows.append({"task": n, "config": f[0], "k": int(f[1]), "run": f[2].strip()})
    return rows


def test_tasks(reg: dict, tid: str, year2: Path = YEAR2) -> tuple[list[dict], list[str]]:
    """Every expected (run, k) of a test, with its manifest task number when known.
    A test has one `manifest` and optionally `extra_manifests` (more manifests whose tasks belong to the same test,
    for example gate arrays submitted separately). Each task row carries the manifest it was found in.
    Returns (tasks, warnings)."""
    t = reg["tests"][tid]
    warn = []
    runs = {r: parse_bins(b) for r, b in (t.get("runs") or {}).items()}
    mans = ([t["manifest"]] if t.get("manifest") else []) + list(t.get("extra_manifests") or [])
    man, found, absent = [], [], []
    for m in mans:
        rows = read_manifest(year2 / reg["paths"]["staging"] / m)
        for row in rows:
            row["manifest"] = m
        man += rows
        (found if rows else absent).append(m)
    prefix = t.get("run_prefix")
    if prefix:
        for row in man:
            if row["run"].startswith(prefix) and row["run"] not in runs:
                runs.setdefault(row["run"], [])
        for row in man:
            if row["run"].startswith(prefix) and row["k"] not in runs[row["run"]]:
                runs[row["run"]] = sorted(runs[row["run"]] + [row["k"]])
    index = {}
    for row in man:
        index.setdefault((row["run"], row["k"]), row)
    tasks = []
    where = ", ".join(found)
    for run, ks in runs.items():
        for k in ks:
            row = index.get((run, k))
            if man and row is None and not absent:        # with a manifest missing, "not in the manifest" would be a guess
                warn.append(f"{run} k{k:02d} is in the registry but not in {where}")
            tasks.append({"run": run, "k": k, "task": row["task"] if row else None,
                          "manifest": row["manifest"] if row else t.get("manifest")})
    if man:
        mine = {(row["run"], row["k"]) for row in man if row["run"] in runs}
        extra = mine - {(x["run"], x["k"]) for x in tasks}
        for run, k in sorted(extra):
            warn.append(f"{run} k{k:02d} is in {index[(run, k)]['manifest']} but not in the registry bins")
    if absent and (man or t.get("manifest")):
        for m in absent:
            warn.append(f"manifest {m} not found in the staging mirror (not staged yet)")
    return tasks, warn


# ----------------------------------------------------------------------------- logs

def parse_log_text(txt: str) -> dict:
    """What a run_r2.qsub (or build) log says about its task."""
    out = {"task": None, "run": None, "k": None, "autocorr": None, "n_tau": None,
           "saved": False, "already_done": False, "failure": None, "error": None}
    m = TASK_RE.search(txt)
    if m:
        out["task"], out["run"], out["k"] = int(m.group(1)), m.group(2), int(m.group(3))
    tau = AUTOCORR_RE.findall(txt)
    if tau:
        out["autocorr"] = tau[-1][0].strip()
        try:
            out["n_tau"] = float(tau[-1][1])
        except ValueError:
            out["n_tau"] = None
    elif "autocorr status: unavailable" in txt:
        out["autocorr"] = "unavailable"            # no N/tau: unknown, so never a gate pass
    out["saved"] = bool(SAVED_RE.search(txt))
    out["already_done"] = bool(ALREADY_RE.search(txt))
    for pat, name in FAIL_PATTERNS:
        if pat.search(txt):
            out["failure"] = name
            break
    if out["failure"]:
        lines = [l for l in txt.splitlines() if l.strip()]
        if out["failure"] == "traceback":
            i = max(i for i, l in enumerate(lines) if l.startswith("Traceback"))
            tail = [l for l in lines[i + 1:] if not l.startswith(" ")]
            out["error"] = (tail[0] if tail else lines[-1]).strip()[:200]
        else:
            hit = [l for l in lines if any(p.search(l) for p, _ in FAIL_PATTERNS)]
            out["error"] = (hit[-1] if hit else lines[-1]).strip()[:200]
        if out["saved"] or out["already_done"]:
            # a result was written: a warning text later in the log is not a failed task
            out["failure_after_save"], out["failure"] = out["failure"], None
    return out


def parse_logname(name: str):
    m = LOGNAME_RE.match(name)
    if not m:
        return None
    return {"name": m.group("name"), "job": int(m.group("job")),
            "task": int(m.group("task")) if m.group("task") else None}


def fit_job_patterns(reg) -> list[str]:
    """Job names (fnmatch patterns) whose logs are run_r2.qsub fit logs: fit_job_name, plus
    fit_job_patterns for fits submitted with -N (the D3 chains, R1/R2)."""
    return [reg["fit_job_name"]] + list(reg.get("fit_job_patterns") or [])


LOCAL_LOG_RE = re.compile(r"^(?P<run>.+)_k(?P<k>\d{2})\.log$")


def scan_local_logs(log_dir: Path, out: dict) -> dict:
    """Add laptop fit logs (jobs/run_local.sh writes logs_local/<run>_kNN.log, same text as
    run_r2.qsub) to scan_logs output. Newest per (run, k) wins across the cluster and laptop; job id 0."""
    if not log_dir.is_dir():
        return out
    for p in log_dir.iterdir():
        if not p.is_file() or not LOCAL_LOG_RE.match(p.name):
            continue
        try:
            txt = p.read_text(errors="replace")
        except OSError:
            continue
        info = {**parse_log_text(txt), "file": str(p), "job": 0, "mtime": p.stat().st_mtime,
                "log_task": None, "local": True}
        if info["run"] is None:
            continue
        key = (info["run"], info["k"])
        old = out["fits"].get(key)
        if old is None or info["mtime"] > old["mtime"]:
            out["fits"][key] = info
    return out


def scan_cache_logs(reg, year2: Path = YEAR2) -> dict:
    """scan_logs over paths.cache_logs and, when the registry lists them, paths.cache_logs_extra (other folders
    holding job logs, e.g. the one pull_from_mount.py fills). The newest log per (run, k) wins across folders."""
    pats = fit_job_patterns(reg)
    out = scan_logs(ypath(reg, "cache_logs", year2), pats)
    for key in reg["paths"].get("cache_logs_extra") or []:
        extra = scan_logs(year2 / key, pats)
        for kind in ("fits", "builds"):
            for k, v in extra[kind].items():
                old = out[kind].get(k)
                if old is None or (v["mtime"], v["job"]) > (old["mtime"], old["job"]):
                    out[kind][k] = v
    return out


def all_logs(reg, year2: Path = YEAR2) -> dict:
    """the cluster logs from the cache plus laptop logs from the staging mirror's logs_local/."""
    logs = scan_cache_logs(reg, year2)
    return scan_local_logs(ypath(reg, "staging", year2) / "logs_local", logs)


def replacement(reg, run: str, k: int) -> str:
    """Run that stands in for (run, k). Registry `replacements` maps "run:kNN" to {run: <rerun>,
    why: ...}, a rerun of the same config under another name (e.g. a longer chain). The original
    result stays on disk untouched; status, gates and money plots read the rerun."""
    v = (reg.get("replacements") or {}).get(f"{run}:k{k:02d}")
    if v is None:
        return run
    return v["run"] if isinstance(v, dict) else str(v)


def scan_logs(log_dir: Path, fit_job_name) -> dict:
    """Newest fit log per (run, k), and build logs by job name.
    Newest = latest modification time, ties broken by job id. fit_job_name: one name or a list of
    fnmatch patterns (fit_job_patterns)."""
    import fnmatch
    pats = [fit_job_name] if isinstance(fit_job_name, str) else list(fit_job_name)
    fits, builds = {}, {}
    if not log_dir.exists():
        return {"fits": fits, "builds": builds}
    files = [p for p in log_dir.rglob("*") if p.is_file()]
    for p in files:
        nm = parse_logname(p.name)
        if nm is None:
            continue
        try:
            txt = p.read_text(errors="replace")
        except OSError:
            continue
        info = {**parse_log_text(txt), "file": str(p), "job": nm["job"], "mtime": p.stat().st_mtime,
                "log_task": nm["task"]}
        if any(fnmatch.fnmatchcase(nm["name"], q) for q in pats) and info["run"] is not None:
            key = (info["run"], info["k"])
            old = fits.get(key)
            if old is None or (info["mtime"], info["job"]) > (old["mtime"], old["job"]):
                fits[key] = info
        else:
            old = builds.get(nm["name"])
            if old is None or (info["mtime"], info["job"]) > (old["mtime"], old["job"]):
                builds[nm["name"]] = info
    return {"fits": fits, "builds": builds}


def convergence_from_json(path: Path) -> dict:
    """N/tau per 'run:kNN' as recorded by an earlier report (split_halo_report or C)."""
    if not path.exists():
        return {}
    d = json.loads(path.read_text()).get("convergence") or {}
    out = {}
    if "min_N_over_tau" in d:
        out.update({k: v for k, v in d["min_N_over_tau"].items() if v is not None})
    for k, v in d.items():
        if isinstance(v, dict) and "min_N_tau" in v and v["min_N_tau"] is not None:
            out[k] = float(v["min_N_tau"])
    return out


# ----------------------------------------------------------------------------- status

def task_state(cached: bool, log: dict | None, min_n_tau: float, n_tau_fallback=None) -> dict:
    """Classify one task. States: done, unconverged, done_remote, failed, stopped, missing."""
    n_tau = log["n_tau"] if log and log.get("n_tau") is not None else n_tau_fallback
    src = "log" if log and log.get("n_tau") is not None else ("json" if n_tau_fallback is not None else None)
    if cached:
        st = "done"
        if n_tau is not None and n_tau < min_n_tau:
            st = "unconverged"
    elif log is None:
        st = "missing"
    elif log.get("failure"):
        st = "failed"
    elif log.get("saved") or log.get("already_done"):
        st = "done_remote"
    else:
        st = "stopped"
    return {"state": st, "n_tau": n_tau, "n_tau_source": src,
            "error": log.get("error") if log else None, "log": log.get("file") if log else None,
            "job": log.get("job") if log else None, "log_task": log.get("task") if log else None}


def ranges(nums) -> list[tuple[int, int]]:
    nums = sorted(set(nums))
    out = []
    for n in nums:
        if out and n == out[-1][1] + 1:
            out[-1] = (out[-1][0], n)
        else:
            out.append((n, n))
    return out


def qsub_commands(manifest: str, tasks, run_script: str = "jobs/run_r2.qsub") -> list[str]:
    """One qsub per contiguous range (SGE -t takes a single n-m range)."""
    cmds = []
    for a, b in ranges(tasks):
        r = f"{a}" if a == b else f"{a}-{b}"
        cmds.append(f"qsub -v MANIFEST={manifest} -t {r} {run_script}")
    return cmds


def test_status(reg: dict, tid: str, year2: Path = YEAR2, logs=None) -> dict:
    t = reg["tests"][tid]
    cache = ypath(reg, "cache", year2)
    if logs is None:
        logs = all_logs(reg, year2)
    tasks, warn = test_tasks(reg, tid, year2)
    gate = t.get("gate") or {}
    min_n_tau = float(gate.get("min_n_tau", 50))
    conv_json = convergence_from_json(tdir(t) / gate["convergence_json"]) if gate.get("convergence_json") else {}
    rows = []
    for x in tasks:
        src = replacement(reg, x["run"], x["k"])
        cached = (cache / src / f"mcmc_results_k{x['k']:02d}.npz").exists()
        log = logs["fits"].get((src, x["k"]))
        st = task_state(cached, log, min_n_tau, conv_json.get(f"{x['run']}:k{x['k']:02d}"))
        rows.append({**x, **st, **({"replaced_by": src} if src != x["run"] else {})})
    counts = {}
    for r in rows:
        counts[r["state"]] = counts.get(r["state"], 0) + 1
    jobs = sorted({r["job"] for r in rows if r["job"]})
    build = None
    if t.get("build"):
        build = logs["builds"].get(t["build"]["job_name"])
    out = {"test": tid, "state": t.get("state"), "tasks": rows, "counts": counts, "n": len(rows),
           "warnings": warn, "jobs_in_logs": jobs, "build_log": build}
    man = t.get("manifest")
    final = t.get("state") == "final"
    script = reg.get("run_script", "jobs/run_r2.qsub")
    todo_rows = [] if final else [r for r in rows if r["state"] in ("missing", "failed", "stopped") and r["task"]]
    out["not_cached_final"] = [r for r in rows if final and r["state"] == "missing"]
    unconv = [r for r in rows if r["state"] == "unconverged" and r["task"]]

    def per_manifest(rs):
        cmds = []
        for m in dict.fromkeys(r.get("manifest") or man for r in rs):
            if m:
                cmds += qsub_commands(m, [r["task"] for r in rs if (r.get("manifest") or man) == m], script)
        return cmds
    out["resubmit"] = per_manifest(todo_rows) if man else []
    out["resubmit_unconverged"] = []
    if man and unconv:
        mv = [f"mv Totani_reanalysis/mcmc/pixelwise_r2/{r['run']}/mcmc_results_k{r['k']:02d}.npz "
              f"Totani_reanalysis/mcmc/pixelwise_r2/{r['run']}/mcmc_results_k{r['k']:02d}.npz.unconverged"
              for r in unconv]
        out["resubmit_unconverged"] = mv + per_manifest(unconv)
    out["nothing_started"] = bool(rows) and all(r["state"] == "missing" for r in rows) and build is None
    out["unmet"] = check_requirements(t.get("requires"), tdir(t))
    return out


RERUN_FLAGS = "-l h_rt=36:0:0 -l mem=8G"


def rerun_plan(reg: dict, s: dict, flags: str = RERUN_FLAGS) -> dict:
    """Tasks of one test that need a rerun, with exact qsub lines.
    unconverged  a cached result whose log shows N/tau < 50 (the result is moved aside first: run_r2.qsub skips a
                 task whose output exists)
    failed       the log shows a traceback, kill or scheduler limit
    stopped      the log ends without a result: running, or killed without a message. Check qstat first
    unnumbered   no result and no log, so no task number unless the manifest is staged
    A task is numbered from its manifest row, else from the task id in its log and the manifest the registry's
    `job_manifests` (job id -> manifest) assigns to that job. States are as of the cached logs, so refetch first."""
    t = reg["tests"][s["test"]]
    jm = {int(k): v for k, v in (t.get("job_manifests") or {}).items()}
    script = reg.get("run_script", "jobs/run_r2.qsub")
    out = {"unconverged": [], "failed": [], "stopped": [], "unnumbered": []}
    if t.get("state") == "final":
        return out
    for r in s["tasks"]:
        st = r["state"]
        cat = {"unconverged": "unconverged", "failed": "failed", "stopped": "stopped", "missing": "unnumbered"}.get(st)
        if cat is None:
            continue
        man, task = r.get("manifest") if r.get("task") else None, r.get("task")
        if task is None and r.get("job") in jm and r.get("log_task"):
            man, task = jm[r["job"]], r["log_task"]
        if task is None or not man:
            cat = "unnumbered"
        out[cat].append({**r, "manifest_used": man, "task_used": task})
    for cat, rows in out.items():
        for r in rows:
            if r["task_used"] is None:
                r["lines"] = []
                continue
            q = f"qsub {flags} -v MANIFEST={r['manifest_used']} -t {r['task_used']} {script}"
            res = f"Totani_reanalysis/mcmc/pixelwise_r2/{r['run']}/mcmc_results_k{r['k']:02d}.npz"
            r["lines"] = ([f"mv {res} {res}.unconverged"] if cat == "unconverged" else []) + [q]
    return out


def print_status(s: dict, reg: dict) -> None:
    t = reg["tests"][s["test"]]
    c = s["counts"]
    done = c.get("done", 0) + c.get("unconverged", 0)
    print(f"\n== {s['test']}: {t.get('title')}  [{s['state']}]")
    if not s["n"]:
        print("   no the cluster tasks registered" + (f" (submit: {t['submit']})" if t.get("submit") else ""))
    else:
        print(f"   {done}/{s['n']} in cache, " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    for w in s["warnings"]:
        print(f"   note: {w}")
    if s["build_log"]:
        b = s["build_log"]
        print(f"   build log {Path(b['file']).name}: " + (f"FAILED ({b['error']})" if b["failure"] else "no error found"))
    if s["jobs_in_logs"]:
        rec = [j for j in (t.get("job_ids") or []) if j]
        new = [j for j in s["jobs_in_logs"] if j not in rec]
        print(f"   job ids in logs: {s['jobs_in_logs']}" + (f"  (not yet in the registry: {new})" if new else ""))
    for r in s["tasks"]:
        if r["state"] in ("failed", "stopped", "unconverged", "done_remote"):
            extra = {"failed": r["error"], "stopped": "log ends without a result (running, killed or timed out)",
                     "unconverged": f"N/tau {r['n_tau']:.1f}" if r["n_tau"] is not None else "",
                     "done_remote": "saved on the cluster, not in the cache yet: run fetch"}[r["state"]]
            print(f"   task {r['task']}: {r['run']} k{r['k']:02d} {r['state']}  {extra}")
    taus = [r["n_tau"] for r in s["tasks"] if r["n_tau"] is not None and r["state"] in ("done", "unconverged")]
    unknown = [r for r in s["tasks"] if r["state"] == "done" and r["n_tau"] is None]
    if taus:
        print(f"   N/tau of cached tasks {min(taus):.0f}-{max(taus):.0f}" + (f", unknown for {len(unknown)} (no log cached)" if unknown else ""))
    elif unknown:
        print(f"   N/tau unknown for all {len(unknown)} cached tasks (no log cached)")
    if s["not_cached_final"]:
        runs = sorted({r["run"] for r in s["not_cached_final"]})
        print(f"   {len(s['not_cached_final'])} tasks of this finished test are not in the local cache "
              f"({', '.join(runs)}). They ran (see {t.get('notes')}): fetch them, do not resubmit")
    if s.get("unmet"):
        print("   prerequisite NOT met, do not submit and no report will run:")
        for u in s["unmet"]:
            print(f"     - {u}")
    elif s["nothing_started"] and t.get("submit") and not s["not_cached_final"]:
        print(f"   nothing has run yet. Submit the whole test, from ~/{reg['remote']['root']}: {t['submit']}")
    elif s["resubmit"]:
        print(f"   resubmit the tasks with no result (check qstat -u $USER first: queued or running tasks also show here), from ~/{reg['remote']['root']}:")
        for cmd in s["resubmit"]:
            print(f"     {cmd}")
    if s["resubmit_unconverged"]:
        print("   unconverged tasks (run_r2.qsub skips a task whose output exists, so move it aside first):")
        for cmd in s["resubmit_unconverged"]:
            print(f"     {cmd}")


# ----------------------------------------------------------------------------- gates

def _labels(labels: list[str], spec: str, halo: str) -> list[str]:
    if spec == "split_pieces":
        return [l for l in labels if l.startswith("nfw_rho2split_")]
    if spec == "halo":
        return [halo] if halo in labels else []
    if spec.startswith("prefix:"):
        p = spec[len("prefix:"):]
        return [l for l in labels if l.startswith(p)]
    return [spec] if spec in labels else []


def bin_percentiles(run: Path, k: int, mode: str, min_drop: int = 0):
    """(labels, p16, p50, p84, dropped_steps) from the stored percentiles or clean chains.
    clean: drop every saved step up to the last junk step (a5b_shape.load_clean), and at least
    min_drop steps where a scope fixes a number (B: 20)."""
    f = run / f"mcmc_results_k{k:02d}.npz"
    if not f.exists():
        return None
    if mode == "clean":
        import a5b_shape
        b = a5b_shape.load_clean(run, k)
        chain, dropped = b["chain"], b["dropped_steps"]
        if min_drop > dropped:
            ch = np.asarray(np.load(f, allow_pickle=True)["chain"], float)
            chain, dropped = ch[min_drop:].reshape(-1, ch.shape[-1]), min_drop
        p16, p50, p84 = np.percentile(chain, [16, 50, 84], axis=0)
        return b["labels"], p16, p50, p84, dropped
    d = np.load(f, allow_pickle=True)
    return ([str(x) for x in d["labels"]], np.asarray(d["f_p16"], float), np.asarray(d["f_p50"], float),
            np.asarray(d["f_p84"], float), 0)


def gate_asimov(reg, t, status, cache: Path) -> dict:
    g = t["gate"]
    bins = parse_bins(g["bins"])
    maxp = float(g.get("max_abs_pull", 1.0))
    mode = g.get("percentiles", "stored")
    rows, problems, ok, ready = [], [], True, True
    for chk in g["checks"]:
        truth = {int(k): float(v) for k, v in (chk.get("truth") or reg["truth_fig6_halo"]).items()}
        for k in bins:
            r = bin_percentiles(cache / chk["run"], k, mode, int(g.get("min_drop", 0)))
            if r is None:
                ready = False
                problems.append(f"{chk['run']} k{k:02d} not in the cache")
                continue
            labels, p16, p50, p84, dropped = r
            labs = _labels(labels, chk["labels"], reg["halo_label"])
            if not labs:
                ok = False
                problems.append(f"{chk['run']} k{k:02d}: no label matches {chk['labels']}")
            for lab in labs:
                i = labels.index(lab)
                sig = 0.5 * (p84[i] - p16[i])
                pull = (p50[i] - truth[k]) / sig if sig > 0 else float("inf")
                rows.append({"run": chk["run"], "k": k, "label": lab, "p50": float(p50[i]), "sigma": float(sig),
                             "truth": truth[k], "pull": float(pull), "dropped_steps": dropped})
                ok &= abs(pull) <= maxp
    conv = gate_convergence_rows(status, {c["run"] for c in g["checks"]}, bins, float(g.get("min_n_tau", 50)))
    return finish_gate(ok, ready, rows, problems, conv)


def gate_convergence_rows(status, runs, bins, min_n_tau):
    out = {"ok": True, "ready": True, "problems": []}
    for r in status["tasks"]:
        if r["run"] not in runs or r["k"] not in bins:
            continue
        if r["n_tau"] is None and r["state"] not in ("done", "unconverged"):
            out["ready"] = False
            out["problems"].append(f"{r['run']} k{r['k']:02d} {r['state']}")
        elif r["n_tau"] is None:
            out["ready"] = False
            out["problems"].append(f"{r['run']} k{r['k']:02d}: N/tau unknown (fetch its log)")
        elif r["n_tau"] < min_n_tau:
            out["ok"] = False
            out["problems"].append(f"{r['run']} k{r['k']:02d}: N/tau {r['n_tau']:.1f} < {min_n_tau:g}")
    return out


def finish_gate(ok, ready, rows, problems, conv) -> dict:
    ready = ready and conv["ready"]
    ok = ok and conv["ok"]
    seen, merged = set(), []
    for p in problems + conv["problems"]:
        key = " ".join(p.split()[:2])          # "<run> kNN": report each task once
        if key in seen and ("missing" in p or "not in the cache" in p):
            continue
        seen.add(key)
        merged.append(p)
    verdict = "PASS" if (ok and ready) else ("NOT READY" if (ok and not ready) else "FAIL")
    return {"verdict": verdict, "pass": verdict == "PASS", "rows": rows, "problems": merged}


def gate_default_rerun(reg, t, status, cache: Path, year2: Path) -> dict:
    g = t["gate"]
    fig6 = ypath(reg, "fig6", year2)
    halo = reg["halo_label"]
    rows, problems, ok, ready, failed_bins = [], [], True, True, []
    for k in parse_bins(g["bins"]):
        a, b = bin_percentiles(cache / g["run"], k, "stored"), bin_percentiles(fig6, k, "stored")
        if a is None or b is None:
            ready = False
            problems.append(f"k{k:02d}: " + ("default rerun" if a is None else "fig6") + " missing")
            continue
        c, c6 = a[2][a[0].index(halo)], b[2][b[0].index(halo)]
        rel = float(c / c6 - 1)
        rows.append({"k": k, "rerun": float(c), "fig6": float(c6), "rel": rel})
        if abs(rel) > float(g["max_rel"]):
            failed_bins.append(k)
    conv = gate_convergence_rows(status, set((t.get("runs") or {}).keys()), list(range(13)), float(g.get("min_n_tau", 50)))
    exc = g.get("recorded_exception")
    if failed_bins:
        ok = False
        problems.append("outside the criterion at " + ", ".join(f"k{k:02d}" for k in failed_bins))
    res = finish_gate(ok, ready, rows, problems, conv)
    res["failed_bins"] = failed_bins
    if failed_bins and exc and set(failed_bins) <= set(exc["bins"]) and conv["ok"] and ready and conv["ready"]:
        res["verdict"] = "FAIL, RECORDED EXCEPTION"
        res["proceed"] = True
        res["exception"] = exc
    return res


def gate_convergence(reg, t, status) -> dict:
    g = t["gate"]
    runs = set(g.get("runs") or (t.get("runs") or {}).keys())
    present = [r for r in status["tasks"] if r["run"] in runs and r["state"] in ("done", "unconverged")]
    conv = gate_convergence_rows(status, runs, parse_bins(g["bins"]), float(g.get("min_n_tau", 50)))
    res = finish_gate(True, True, [], [], conv)
    if not present and g.get("provisional_report_if_no_runs"):
        res["verdict"] = "NO RUNS YET (provisional report allowed)"
        res["proceed"] = True
        res["provisional"] = g["provisional_report_if_no_runs"]
    return res


def check_requirements(reqs, out_dir: Path = HERE) -> list[str]:
    """Each requirement {json, key, equals, why}: the value at key in robustness/<json> must
    equal `equals`. Returns the unmet ones (an absent file or key is unmet)."""
    unmet = []
    for q in reqs or []:
        p = out_dir / q["json"]
        where = f"{q['json']} : {'.'.join(str(k) for k in q['key'])}"
        try:
            v = get_key(json.loads(p.read_text()), q["key"])
        except (OSError, ValueError, KeyError):
            unmet.append(f"{where} absent" + (f" ({q['why']})" if q.get("why") else ""))
            continue
        if v != q.get("equals", True):
            unmet.append(f"{where} = {v!r}, needs {q.get('equals', True)!r}" + (f" ({q['why']})" if q.get("why") else ""))
    return unmet


def evaluate_gate(reg, tid, status, year2: Path = YEAR2, out_dir: Path | None = None) -> dict:
    t = reg["tests"][tid]
    out_dir = out_dir or tdir(t)
    g = t.get("gate") or {"type": "pending"}
    cache = ypath(reg, "cache", year2)
    typ = g["type"]
    unmet = check_requirements(t.get("requires"), out_dir)
    if unmet:
        return {"verdict": "BLOCKED (prerequisite not met)", "pass": False, "proceed": False, "rows": [],
                "problems": unmet, "type": typ, "criterion": g.get("criterion", ""),
                "convergence_record": g.get("convergence_record")}
    if typ == "asimov_pulls":
        res = gate_asimov(reg, t, status, cache)
    elif typ == "default_rerun":
        res = gate_default_rerun(reg, t, status, cache, year2)
    elif typ == "convergence":
        res = gate_convergence(reg, t, status)
    elif typ == "script":
        res = {"verdict": "CHECKED BY THE REPORT SCRIPT", "pass": True, "rows": [], "problems": []}
    elif typ == "manual":
        res = {"verdict": "MANUAL", "pass": False, "rows": [], "problems": []}
    else:
        res = {"verdict": "PENDING (criterion not in the pipeline yet)", "pass": False, "rows": [], "problems": []}
    res["type"] = typ
    res["criterion"] = g.get("criterion", "")
    res["convergence_record"] = g.get("convergence_record")
    res.setdefault("proceed", res["pass"])
    return res


def print_gate(tid, res) -> None:
    print(f"\n== gate {tid} ({res['type']}): {res['verdict']}")
    if res["criterion"]:
        print(f"   criterion: {res['criterion']}")
    rows = res["rows"]
    if rows and "pull" in rows[0]:
        worst = max(rows, key=lambda r: abs(r["pull"]))
        by_run = {}
        for r in rows:
            by_run.setdefault((r["run"], r["k"]), []).append(r)
        for (run, k), rr in sorted(by_run.items()):
            dropped = rr[0]["dropped_steps"]
            print(f"   {run} k{k:02d} (truth {rr[0]['truth']:.5f}" + (f", {dropped} leading steps dropped" if dropped else "") + "): "
                  + "  ".join(f"{r['label'].replace('nfw_rho2split_', '').replace('_psf', '')[:18]} {r['pull']:+.2f}" for r in rr))
        print(f"   max |pull| {abs(worst['pull']):.2f} ({worst['run']} k{worst['k']:02d} {worst['label']})")
    elif rows and "rel" in rows[0]:
        print("   " + "  ".join(f"k{r['k']:02d} {100 * r['rel']:+.2f}%" for r in rows))
    for p in res["problems"]:
        print(f"   - {p}")
    if res.get("convergence_record") and res["verdict"] != "PASS":
        print(f"   recorded by hand, not used by the gate: {res['convergence_record']}")
    if res.get("exception"):
        e = res["exception"]
        print(f"   recorded exception ({e['where']}, decided {e['decided']}): bins {e['bins']}: {e['text']}")
    if res.get("provisional"):
        print(f"   provisional: {res['provisional']}")


# ----------------------------------------------------------------------------- report

def expand_argv(argv: list[str], subs: dict, have_logs: bool) -> list[str]:
    out = []
    skip_next = False
    for i, a in enumerate(argv):
        if skip_next:
            skip_next = False
            continue
        nxt = argv[i + 1] if i + 1 < len(argv) else ""
        if a.startswith("--") and "{logs}" in str(nxt) and not have_logs:
            skip_next = True
            continue
        if "{logs}" in str(a) and not have_logs:
            continue
        s = str(a)
        for k, v in subs.items():
            s = s.replace("{" + k + "}", str(v))
        out.append(s)
    return out


def logs_for_test(status: dict, dest: Path) -> int:
    n = 0
    for r in status["tasks"]:
        if r["log"]:
            shutil.copy2(r["log"], dest / Path(r["log"]).name)
            n += 1
    return n


def guarded_paths(t: dict, step: dict) -> list[Path]:
    """Real output paths a report step may write: its declared outputs at their default place,
    fixed outputs, figures (and their .png siblings). Only these are guarded in sandbox mode, so
    files written by other work in the same folders are never touched."""
    ps = [tdir(t) / o for o in step.get("outputs", [])]
    ps += [REAN / o for o in step.get("fixed_outputs", []) + step.get("guard", [])]
    ps += [tdir(t) / "figures" / f for f in step.get("figures", [])]
    ps += [REAN / f["path"] for f in t.get("figures") or []]
    ps += [p.with_suffix(".png") for p in ps if p.suffix == ".pdf"]
    return sorted(set(ps))


class OutputGuard:
    """In sandbox mode: snapshot the declared real outputs of a step, and after it has run, copy
    anything it changed into the sandbox and put the original back."""

    def __init__(self, sandbox: Path | None, paths: list[Path]):
        self.sandbox = sandbox
        self.paths = paths
        self.snap = {}

    def __enter__(self):
        if self.sandbox:
            for p in self.paths:
                self.snap[p] = p.read_bytes() if p.exists() else None
        return self

    def __exit__(self, *exc):
        if not self.sandbox:
            return False
        for p in self.paths:
            old = self.snap.get(p)
            new = p.read_bytes() if p.exists() else None
            if old == new:
                continue
            dst = self.sandbox / ("fixed__" + p.name)
            dst.write_bytes(new)
            if old is None:
                try:
                    p.unlink()
                    print(f"   sandbox: moved new file {p.name} to {dst.name}")
                except OSError:
                    print(f"   sandbox: {p} was created by the script and could not be removed (delete it by hand)")
            else:
                p.write_bytes(old)
                print(f"   sandbox: {p.name} was written by the script, copied to {dst.name}, original restored")
        return False


def run_report(reg, tid, status, gate, args, year2: Path = YEAR2) -> dict:
    t = reg["tests"][tid]
    res = {"test": tid, "ran": [], "refused": None, "failed": None}
    steps = t.get("report") or []
    if not steps:
        res["refused"] = "no report command registered yet"
        return res
    if t.get("state") == "final" and not args.rerun_final:
        res["refused"] = "state final (use --rerun-final to regenerate)"
        return res
    if not gate.get("proceed"):
        res["refused"] = f"gate {gate['verdict']}"
        return res
    cache = ypath(reg, "cache", year2)
    if not gate.get("provisional"):
        empty = [r for r in (t.get("runs") or {}) if not any(
            x["run"] == r and x["state"] in ("done", "unconverged") for x in status["tasks"])]
        if empty:
            res["refused"] = "no cached result at all for " + ", ".join(empty)
            return res
        part = [f"{x['run']} k{x['k']:02d}" for x in status["tasks"] if x["state"] not in ("done", "unconverged")]
        if part:
            print(f"   PARTIAL: {len(part)} tasks not in the cache ({', '.join(part[:6])}{' ...' if len(part) > 6 else ''})")
            res["partial"] = part
        unconv = [f"{x['run']} k{x['k']:02d}" for x in status["tasks"] if x["state"] == "unconverged"]
        if unconv:
            print(f"   UNCONVERGED tasks (report them, do not quote them): {', '.join(unconv)}")
    sandbox = Path(args.sandbox).resolve() if args.sandbox else None
    out_dir = sandbox or tdir(t)
    fig_dir = sandbox or (tdir(t) / "figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f"r2logs_{tid}_"))
    have_logs = logs_for_test(status, tmp) > 0
    subs = {"py": sys.executable, "cache": cache, "logs": tmp, "out": out_dir, "figout": fig_dir}
    for step in steps:
        if step.get("merge") and sandbox:
            for o in step.get("outputs", []):
                if (tdir(t) / o).exists() and not (sandbox / o).exists():
                    shutil.copy2(tdir(t) / o, sandbox / o)
        with OutputGuard(sandbox, guarded_paths(t, step)):
            if step.get("builtin"):
                fn = BUILTINS[step["builtin"]]
                print(f"   builtin {step['builtin']}")
                code = fn(cache, out_dir / step["outputs"][0], reg=reg, year2=year2)
            else:
                cmd = expand_argv(step["argv"], subs, have_logs)
                print("   $ " + " ".join(shlex.quote(c) for c in cmd))
                p = subprocess.run(cmd, cwd=REAN, capture_output=True, text=True)
                tail = (p.stdout + p.stderr).strip().splitlines()
                for line in tail[-25:]:
                    print(f"     | {line}")
                code = p.returncode
        if code != 0:
            res["failed"] = f"exit code {code}"
            print(f"   STOPPED: exit code {code}")
            break
        bad = check_requirements(step.get("validate"), out_dir)
        if bad:
            res["failed"] = "the report's own validation failed: " + "; ".join(bad)
            print("   STOPPED, do not quote these outputs. The report's own validation failed:")
            for b in bad:
                print(f"     - {b}")
            break
        res["ran"].append(step.get("builtin") or step["argv"][1])
    shutil.rmtree(tmp, ignore_errors=True)
    if res["failed"] is None and not sandbox:
        copy_paper_figures(reg, t, year2)
    elif sandbox:
        for f in t.get("figures") or []:
            if f.get("paper"):
                print(f"   sandbox: would copy {f['path']} to {reg['paths']['paper_figures']}/")
    return res


def copy_paper_figures(reg, t, year2: Path = YEAR2) -> list[str]:
    """Every figure a test marks `paper: true` goes to Totani_reanalysis/figures/paper_plots/
    (rpaths.PAPER_PLOTS_DIR, the single place paper figures live), with its .png sibling if any.
    A second copy goes to the manuscript folder (registry path `paper_figures`) when it exists."""
    import rpaths
    dests = [rpaths.PAPER_PLOTS_DIR]
    extra = ypath(reg, "paper_figures", year2) if reg.get("paths", {}).get("paper_figures") else None
    if extra is not None and extra.is_dir():
        dests.append(extra)
    rpaths.PAPER_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    done = []
    for f in t.get("figures") or []:
        if not f.get("paper"):
            continue
        src = REAN / f["path"]
        if not src.exists():
            print(f"   figure {f['path']} not found, not copied")
            continue
        for s_ in [src] + ([src.with_suffix(".png")] if src.suffix == ".pdf" and src.with_suffix(".png").exists() else []):
            for dest in dests:
                name = f.get("paper_name", src.name)
                dst = dest / (Path(name).with_suffix(s_.suffix).name)
                if dst.exists() and dst.read_bytes() == s_.read_bytes():
                    continue
                shutil.copy2(s_, dst)
                done.append(str(dst))
                print(f"   copied {s_.name} -> {dst}")
    return done


# ----------------------------------------------------------------------------- builtins

def _pct(x):
    return [float(v) for v in np.percentile(x, [16, 50, 84])]


def a5b_derived(cache: Path, out: Path, **_) -> int:
    """A5b north-south and loop-free numbers from clean chains (joint band sums).
    ns:     N / S of the |l| < 20 and |l| > 20 pieces, and every piece over the inner |b| < 20 piece
    noloop: shift of each A5 piece (band sum) from the A5 fit, in units of the A5 sigma, and the
            loopA / loopB coefficients per bin"""
    import a5b_shape as a5b
    res = {"statistics": NOTE, "chains": "a5b_shape.load_clean (stranded leading steps dropped, NOTES sec. 15)",
           "ratios": "joint: pieces from the same posterior sample, bins paired by index", "ns": {}, "noloop": {}}
    bands = {"10-40": (4, 5, 6), "2-10": (1, 2, 3)}
    for band, ks in bands.items():
        tags, S = a5b.band_samples(cache / "r2_ns_data", ks)
        if S is None:
            res["ns"][band] = None
            continue
        ix = {t: j for j, t in enumerate(tags)}
        r = {"pieces": {t: _pct(S[:, j]) for t, j in ix.items()}, "to_inner": {}}
        for col in ("l00_20", "l20_180"):
            n, s = ix.get(f"bN_{col}"), ix.get(f"bS_{col}")
            if n is not None and s is not None:
                r[col] = _pct(S[:, n] / S[:, s])
        for t, j in ix.items():
            if j:
                r["to_inner"][t] = _pct(S[:, j] / S[:, 0])
        res["ns"][band] = r
    for band, ks in bands.items():
        tags, A = a5b.band_samples(cache / "r2_lonlat_data", ks)
        if A is None:
            res["noloop"][band] = None
            continue
        _, L = a5b.band_samples(cache / "r2_noloop_data", ks, tags)
        if L is None:
            res["noloop"][band] = None
            continue
        r = {"pieces": {}}
        for j, t in enumerate(tags):
            pa, pl = _pct(A[:, j]), _pct(L[:, j])
            sig = 0.5 * (pa[2] - pa[0])
            r["pieces"][t] = {"a5": pa, "noloop": pl, "shift": pl[1] - pa[1], "shift_over_sigma_a5": (pl[1] - pa[1]) / sig}
        r["max_abs_shift_over_sigma"] = max(abs(v["shift_over_sigma_a5"]) for v in r["pieces"].values())
        r["ratio_to_inner_joint"] = {t: _pct(L[:, j] / L[:, 0]) for j, t in enumerate(tags[1:], 1)}
        res["noloop"][band] = r
    loops = {}
    for k in range(13):
        b = a5b.load_clean(cache / "r2_noloop_data", k)
        if b is None:
            continue
        loops[f"k{k:02d}"] = {lab: _pct(b["chain"][:, b["labels"].index(lab)]) for lab in b["labels"] if lab.startswith("loop")}
        loops[f"k{k:02d}"]["dropped_steps"] = b["dropped_steps"]
    res["noloop"]["loop_coefficients"] = loops
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(f"   wrote {out}")
    return 0


B_MIN_DROP = 20                     # scope_B Sec. 10: "chains with the first 20 steps dropped"
B_MODE_A = {"zechlin": "r2_faint_zechlin", "msp": "r2_faint_msp", "zechlin_x10": "r2_faint_zechlin_x10"}


def clean_halo_samples(run: Path, k: int, label: str):
    """Flattened samples of one label, dropping max(20, every step up to the last junk step)
    (scope_B Sec. 10 and a5b_shape.LP_JUNK). None if the file is absent."""
    from a5b_shape import LP_JUNK
    f = run / f"mcmc_results_k{k:02d}.npz"
    if not f.exists():
        return None, 0
    d = np.load(f, allow_pickle=True)
    labels = [str(x) for x in d["labels"]]
    ch, lp = np.asarray(d["chain"], float), np.asarray(d["logprob"], float)
    bad = np.where((lp < lp.max() - LP_JUNK).any(axis=1))[0]
    first = max(B_MIN_DROP, int(bad[-1]) + 1 if len(bad) else 0)
    return ch[first:, :, labels.index(label)].ravel(), first


def b_pixelwise(cache: Path, out: Path, reg: dict | None = None, year2: Path = YEAR2, **_) -> int:
    """Test B pixelwise statistic (scope_B Sec. 10): Delta = median(injected) - median(reference),
    reference r2_faint_asimov_ref for mode (a) and the published fig6 posterior for mode (b).
    Reported per bin as Delta, Delta / fig6 f_ml, and Delta / (reference posterior sigma)."""
    reg = reg or load_registry()
    halo, fig6 = reg["halo_label"], ypath(reg, "fig6", year2)
    truth = {int(k): float(v) for k, v in reg["truth_fig6_halo"].items()}
    res = {"statistics": NOTE, "definition": "the scope note Sec. 10",
           "chains": f"first max({B_MIN_DROP}, last junk step + 1) saved steps dropped",
           "mode_a": {}, "mode_b": {}}

    def one(inj_run: Path, ref_run: Path, k: int):
        s, n_i = clean_halo_samples(inj_run, k, halo)
        r, n_r = clean_halo_samples(ref_run, k, halo)
        if s is None or r is None:
            return None
        sig = 0.5 * float(np.percentile(r, 84) - np.percentile(r, 16))
        d6 = np.load(fig6 / f"mcmc_results_k{k:02d}.npz", allow_pickle=True)
        f6 = float(d6["f_ml"][[str(x) for x in d6["labels"]].index(halo)])
        dl = float(np.median(s) - np.median(r))
        return {"median_injected": float(np.median(s)), "median_reference": float(np.median(r)),
                "delta": dl, "delta_over_fig6_f_ml": dl / f6, "delta_over_ref_sigma": dl / sig if sig > 0 else None,
                "dropped_steps": [n_i, n_r]}

    ref_a = cache / "r2_faint_asimov_ref"
    for model, stem in B_MODE_A.items():
        for r in (0, 1):
            tag = f"{model}_r{r:03d}"
            rows = {f"k{k:02d}": one(cache / f"{stem}_r{r:03d}", ref_a, k) for k in (4, 5, 6)}
            res["mode_a"][tag] = {k: v for k, v in rows.items() if v is not None} or None
    rows = {f"k{k:02d}": one(cache / "r2_faint_msp_r000_data", fig6, k) for k in range(3, 8)}
    res["mode_b"]["msp_r000"] = {k: v for k, v in rows.items() if v is not None} or None
    res["truth_fig6_halo"] = truth
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(f"   wrote {out}")
    return 0


BUILTINS = {"a5b_derived": a5b_derived, "b_pixelwise": b_pixelwise}


# ----------------------------------------------------------------------------- fetch

def mount_up(mount_runs: Path, timeout: float = 15.0) -> bool:
    """True if the sshfs mount answers a listing within the timeout (a stale mount hangs)."""
    try:
        p = subprocess.run(["ls", str(mount_runs)], capture_output=True, timeout=timeout)
        return p.returncode == 0 and bool(p.stdout.strip())
    except (subprocess.TimeoutExpired, OSError):
        return False


def should_copy(src: Path, dst: Path, now: float | None = None) -> tuple[bool, str]:
    """Unchanged = same size and a source no newer than the cached copy (copy2 keeps mtimes)."""
    now = time.time() if now is None else now
    st = src.stat()
    if now - st.st_mtime < FRESH_S:
        return False, "modified in the last 2 min (may still be written)"
    if not dst.exists():
        return True, "new"
    ds = dst.stat()
    if ds.st_size != st.st_size:
        return True, "size differs"
    if st.st_mtime > ds.st_mtime + 1:
        return True, "newer on the source"
    return False, "unchanged in cache"


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.copyfile(src, dst)          # overwrite in place (no delete needed)
        shutil.copystat(src, dst)
        return
    tmp = dst.with_name(dst.name + ".part")
    shutil.copy2(src, tmp)
    os.rename(tmp, dst)


def mount_probe(mount: Path, timeout: float = 15.0) -> bool:
    """True if named paths on the mount answer even though its directory listing is empty or stale.
    Probes by name (stat), as pull_from_mount.py does."""
    try:
        p = subprocess.run(["stat", str(mount / "Totani_reanalysis" / "mcmc" / "pixelwise_r2")],
                           capture_output=True, timeout=timeout)
        return p.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


def probe_job_specs(reg, tests=None, extra=None) -> list[tuple[str, int]]:
    """(log prefix, job id) pairs whose logs are probed by name: every job id in the selected registry tests
    (logged under fit_job_name, or under the test's `job_log_prefix` for that id) plus `extra` given as
    'prefix:jobid' (for jobs submitted with -N)."""
    specs = []
    for tid in (tests or reg["tests"]):
        t = reg["tests"][tid]
        names = {int(k): v for k, v in (t.get("job_log_prefix") or {}).items()}      # job id -> log name, for jobs run with -N
        for j in t.get("job_ids") or []:
            if j:
                specs.append((names.get(int(j), reg["fit_job_name"]), int(j)))
    for e in extra or []:
        prefix, jid = e.split(":")
        specs.append((prefix, int(jid)))
    return sorted(set(specs), key=lambda x: (x[1], x[0]))


def probe_logs(root: Path, cache_logs: Path, specs, max_task: int = 120, budget: float = 300.0, dry: bool = False) -> dict:
    """Copy <prefix>.o<job>.<task> logs from root/logs by trying each name (no directory listing).
    Stops cleanly after `budget` seconds and says so."""
    stats = {"logs": 0, "found": 0, "budget_hit": False}
    t0 = time.time()
    ldir = root / "logs"
    for prefix, jid in specs:
        for t in range(1, max_task + 1):
            if time.time() - t0 > budget:
                stats["budget_hit"] = True
                return stats
            src = ldir / f"{prefix}.o{jid}.{t}"
            try:
                src.stat()
            except (FileNotFoundError, OSError):
                continue
            stats["found"] += 1
            if should_copy(src, cache_logs / src.name)[0]:
                if not dry:
                    copy_file(src, cache_logs / src.name)
                stats["logs"] += 1
    return stats


def all_runs(reg, tests=None) -> dict[str, list[int]]:
    runs = {}
    for tid in (tests or reg["tests"]):
        tasks, _ = test_tasks(reg, tid)
        for x in tasks:
            runs.setdefault(x["run"], set()).add(x["k"])
        for r, b in (reg["tests"][tid].get("extra_runs") or {}).items():
            runs.setdefault(r, set()).update(parse_bins(b))
    return {r: sorted(v) for r, v in runs.items()}


def build_job_names(reg) -> list[str]:
    return sorted({t["build"]["job_name"] for t in reg["tests"].values() if t.get("build")})


def fetch(reg, root: Path, cache: Path, cache_logs: Path, dry: bool = False, runs=None, tests=None,
          probe=None) -> dict:
    """Copy chains and logs from `root` (mount or local rsync target, mini-repo layout).
    probe: None (default) lists root/logs to find logs. A dict {"jobs": ["prefix:jobid", ...], "max_task": n,
    "budget": seconds} probes log names instead (a stale sshfs listing hides files that exist by name):
    the job ids of the selected tests plus the extra ones."""
    runs = runs or all_runs(reg, tests)
    stats = {"copied": 0, "skipped": 0, "fresh": 0, "logs": 0}
    rdir = root / "Totani_reanalysis" / "mcmc" / "pixelwise_r2"
    for run, ks in runs.items():
        for k in ks:
            src = rdir / run / f"mcmc_results_k{k:02d}.npz"
            if not src.exists():
                continue
            dst = cache / run / src.name
            ok, why = should_copy(src, dst)
            if not ok:
                stats["fresh" if "modified" in why else "skipped"] += 1
                if "modified" in why:
                    print(f"   skip {run}/{src.name}: {why}")
                continue
            print(f"   {'would copy' if dry else 'copy'} {run}/{src.name} ({why})")
            if not dry:
                copy_file(src, dst)
            stats["copied"] += 1
    names = fit_job_patterns(reg) + build_job_names(reg)
    import fnmatch
    if probe is not None:
        ps = probe_logs(root, cache_logs, probe_job_specs(reg, tests, probe.get("jobs")), int(probe.get("max_task", 120)),
                        float(probe.get("budget", 300.0)), dry)
        stats["logs"] += ps["logs"]
        print(f"   logs probed by name: {ps['found']} found, {ps['logs']} copied or updated"
              + ("  BUDGET HIT, run again" if ps["budget_hit"] else ""))
    for sub, pats in (("logs", names), ("galprop_logs", ["galprop_build"])):
        if probe is not None and sub == "logs":
            continue
        ldir = root / sub
        if not ldir.is_dir():
            continue
        for p in sorted(ldir.iterdir()):
            nm = parse_logname(p.name)
            keep = (nm and any(fnmatch.fnmatchcase(nm["name"], q) for q in pats)) or (sub == "galprop_logs" and p.suffix == ".txt")
            if not keep or not p.is_file():
                continue
            dst = cache_logs / ("galprop" if sub == "galprop_logs" else "") / p.name
            if not should_copy(p, dst)[0]:
                continue
            if not dry:
                copy_file(p, dst)
            stats["logs"] += 1
    print(f"   chains copied {stats['copied']}, already cached {stats['skipped']}, "
          f"too fresh {stats['fresh']}, logs copied or updated {stats['logs']}")
    return stats


def rsync_commands(reg, tests=None) -> list[str]:
    """Commands to run in a terminal on the Mac when the sshfs mount is down."""
    r = reg["remote"]
    tgt = f"{r['mac_year2']}/{reg['paths']['incoming']}"
    inc = []
    for run in sorted(all_runs(reg, tests)):
        inc += [f"--include='/{run}/'", f"--include='/{run}/mcmc_results_k??.npz'"]
    names = fit_job_patterns(reg) + build_job_names(reg)
    linc = " ".join(f"--include='{n}.o*'" for n in names)
    return [
        f'mkdir -p "{tgt}/Totani_reanalysis/mcmc/pixelwise_r2" "{tgt}/logs" "{tgt}/galprop_logs"',
        f"rsync -avm {' '.join(inc)} --exclude='*' {r['host']}:{r['runs']}/ \"{tgt}/Totani_reanalysis/mcmc/pixelwise_r2/\"",
        f"rsync -av {linc} --exclude='*' {r['host']}:{r['logs']}/ \"{tgt}/logs/\"",
        f"rsync -av --include='galprop_build.o*' --include='*.txt' --exclude='*' {r['host']}:{r['galprop_logs']}/ \"{tgt}/galprop_logs/\"",
        f'python3 robustness/common/collect_results.py fetch --source "{tgt}"',
    ]


# ----------------------------------------------------------------------------- summary

def get_key(d, key):
    for k in key:
        if isinstance(d, list) and isinstance(k, int) and -len(d) <= k < len(d):
            d = d[k]
        elif isinstance(d, dict) and k in d:
            d = d[k]
        elif isinstance(d, dict) and str(k) in d:
            d = d[str(k)]
        else:
            raise KeyError(k)
    return d


def fmt_value(v, fmt: str | None = None) -> str:
    f = fmt or ".2f"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if v is None:
        return "null"
    if isinstance(v, (int, float)):
        return format(v, f) if isinstance(v, float) else str(v)
    if isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) for x in v):
        return f"{format(v[1], f)} [{format(v[0], f)}, {format(v[2], f)}]"
    if isinstance(v, list):
        return "none" if not v else ", ".join(str(x) for x in v)
    if isinstance(v, dict) and v and all(isinstance(x, (bool, int, float, str)) or x is None for x in v.values()):
        return ", ".join(f"{k} {fmt_value(x, fmt)}" for k, x in v.items())
    return "(structured, see file)"


def headline_rows(reg, tid, out_dir: Path | None = None) -> list[dict]:
    rows = []
    t = reg["tests"][tid]
    base = out_dir or tdir(t)
    for h in t.get("headlines") or []:
        p = base / h["json"]
        rel = (f"robustness/{t['dir']}/" if t.get("dir") else "robustness/") + h["json"]
        src = f"{rel} : {'.'.join(str(k) for k in h['key'])}"
        if not p.exists():
            rows.append({"name": h["name"], "value": "not yet (file absent)", "source": src})
            continue
        try:
            v = fmt_value(get_key(json.loads(p.read_text()), h["key"]), h.get("fmt"))
        except KeyError as e:
            v = f"not yet (key {e} absent)"
        mtime = _dt.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        rows.append({"name": h["name"], "value": v, "source": src, "written": mtime})
    return rows


def _md(x) -> str:
    return str(x).replace("|", "\\|")


def write_summary(reg, statuses: dict, gates: dict, path: Path = STATUS_MD, out_dir: Path | None = None) -> str:
    now = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    L = ["# Robustness tests: results status", "",
         f"Generated {now} by `robustness/common/collect_results.py summary` from `results_registry.yaml`,",
         "the chain cache `$R2_CACHE` and the report JSONs. Every number below is read from the",
         "file and key in its row, nothing is typed by hand. Statistical errors only, template-level,",
         "within the stated foreground model. 2 Delta lnL is a diagnostic, never a significance.",
         "Values with three numbers are p50 [p16, p84]. Regenerate after every fetch and report.", "",
         "## Tests", "",
         "| test | state | tasks in cache | failed / stopped / unconverged | gate | NOTES | paper items |",
         "|---|---|---|---|---|---|---|"]
    for tid, t in reg["tests"].items():
        s, g = statuses[tid], gates[tid]
        c = s["counts"]
        cached = c.get("done", 0) + c.get("unconverged", 0)
        bad = f"{c.get('failed', 0)} / {c.get('stopped', 0)} / {c.get('unconverged', 0)}" if s["n"] else ""
        ntask = f"{cached}/{s['n']}" if s["n"] else "no the cluster tasks"
        L.append(f"| {tid} | {t.get('state')} | {ntask} | {bad} | "
                 f"{g['verdict']} | {t.get('notes', '')} | {'; '.join(t.get('paper_items') or [])} |")
    L += ["", "## Headline numbers", "", "| test | quantity | value | source (file : key) | file written |", "|---|---|---|---|---|"]
    for tid in reg["tests"]:
        for r in headline_rows(reg, tid, out_dir):
            L.append(f"| {tid} | {_md(r['name'])} | {_md(r['value'])} | `{_md(r['source'])}` | {r.get('written', '')} |")
    L += ["", "## Waiting for the cluster", ""]
    for tid, t in reg["tests"].items():
        s = statuses[tid]
        if t.get("state") == "final":
            continue
        if not s["n"] and t.get("submit") and t.get("state") == "staged":
            L.append(f"- {tid}: not run (outside the cluster fit arrays, {t.get('notes', '')}). Next: `{t['submit']}`")
            continue
        if s["n"] and (s["counts"].get("done", 0) + s["counts"].get("unconverged", 0)) < s["n"]:
            todo = s["n"] - s["counts"].get("done", 0) - s["counts"].get("unconverged", 0)
            how = t.get("submit") if s["nothing_started"] and t.get("submit") else "; ".join(s["resubmit"]) or "fetch"
            if s.get("unmet"):
                L.append(f"- {tid}: {todo} of {s['n']} tasks not run. BLOCKED, do not submit: " + "; ".join(s["unmet"]))
            else:
                L.append(f"- {tid}: {todo} of {s['n']} tasks not in the cache. Next: `{how}`")
    txt = "\n".join(L) + "\n"
    path.write_text(txt)
    return txt


# ----------------------------------------------------------------------------- main

def selected(reg, names):
    if not names:
        return list(reg["tests"])
    bad = [n for n in names if n not in reg["tests"]]
    if bad:
        raise SystemExit(f"unknown test(s) {bad}, registry has {list(reg['tests'])}")
    return names


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["fetch", "status", "gates", "report", "summary", "all", "rsync-command", "rerun"])
    ap.add_argument("--tests", nargs="*", default=None, help="restrict to these test ids")
    ap.add_argument("--registry", type=Path, default=REGISTRY)
    ap.add_argument("--source", type=Path, default=None, help="local rsync target (mini-repo layout) instead of the mount")
    ap.add_argument("--dry-run", action="store_true", help="fetch: list what would be copied")
    ap.add_argument("--sandbox", default=None, help="report: write every output here, leave the real outputs untouched")
    ap.add_argument("--rerun-final", action="store_true", help="report: also rerun tests in state final")
    ap.add_argument("--probe-names", action="store_true",
                    help="fetch: use the mount even if its directory listing is empty or stale, finding logs by name "
                         "(job ids of the selected tests, plus --jobs)")
    ap.add_argument("--jobs", default="", help="fetch --probe-names: extra logs to probe, 'prefix:jobid,prefix:jobid' "
                                               "(jobs submitted with -N, e.g. d3_own_sa50_r12:15079)")
    ap.add_argument("--max-task", type=int, default=120, help="fetch --probe-names: highest task number probed per job")
    ap.add_argument("--budget", type=float, default=300.0, help="fetch --probe-names: stop log probing after this many seconds")
    a = ap.parse_args(argv)
    reg = load_registry(a.registry)
    tests = selected(reg, a.tests)
    cache, cache_logs = ypath(reg, "cache"), ypath(reg, "cache_logs")

    if a.command == "rsync-command":
        print("\n".join(rsync_commands(reg, a.tests)))
        return 0
    if a.command in ("fetch", "all"):
        print("== fetch")
        probe = ({"jobs": [x for x in a.jobs.split(",") if x], "max_task": a.max_task, "budget": a.budget}
                 if a.probe_names else None)
        if a.source:
            fetch(reg, a.source, cache, cache_logs, a.dry_run, tests=a.tests, probe=probe)
        elif mount_up(ypath(reg, "mount_runs")):
            print(f"   from the mount {ypath(reg, 'mount')}")
            fetch(reg, ypath(reg, "mount"), cache, cache_logs, a.dry_run, tests=a.tests, probe=probe)
        elif a.probe_names and mount_probe(ypath(reg, "mount")):
            print(f"   the mount {ypath(reg, 'mount')} lists nothing but answers by name: probing names")
            fetch(reg, ypath(reg, "mount"), cache, cache_logs, a.dry_run, tests=a.tests, probe=probe)
        else:
            print(f"   the sshfs mount {ypath(reg, 'mount')} is down or stale. In a terminal on the Mac, from Totani_reanalysis/:")
            for c in rsync_commands(reg, a.tests):
                print(f"     {c}")
            print("   (GALPROP logs are outside the mount and only come in by rsync.)")
            if a.command == "fetch":
                return 0
        if a.command == "fetch":
            return 0
    logs = scan_local_logs(ypath(reg, "staging") / "logs_local", scan_cache_logs(reg))
    statuses = {tid: test_status(reg, tid, logs=logs) for tid in reg["tests"]}
    if a.command in ("status", "all"):
        for tid in tests:
            print_status(statuses[tid], reg)
        gb = logs["builds"].get("galprop_build")
        if gb and "D" in tests:
            print(f"\n   GALPROP build log {Path(gb['file']).name}: " + (f"FAILED ({gb['error']})" if gb["failure"] else "no error found. Check the D1 criterion by hand"))
    if a.command == "rerun":
        for tid in tests:
            plan = rerun_plan(reg, statuses[tid])
            n = sum(len(v) for v in plan.values())
            print(f"\n== {tid}: {n} task(s) to look at (cache and logs as last fetched)")
            heads = {"unconverged": "N/tau < 50 (move the result aside, rerun)", "failed": "failed (log shows an error)",
                     "stopped": "log ends without a result (qstat first: may still be running)",
                     "unnumbered": "no result, no usable task number (stage the manifests, then status prints the line)"}
            for cat in ("unconverged", "failed", "stopped", "unnumbered"):
                if not plan[cat]:
                    continue
                print(f"   {heads[cat]}:")
                for r in plan[cat]:
                    why = f"N/tau {r['n_tau']:.1f}" if cat == "unconverged" and r["n_tau"] is not None else ""
                    print(f"     {r['run']} k{r['k']:02d} {why}")
                    for line in r["lines"]:
                        print(f"       {line}")
        return 0
    gates = {}
    if a.command in ("gates", "report", "summary", "all"):
        gates = {tid: evaluate_gate(reg, tid, statuses[tid]) for tid in reg["tests"]}
    if a.command in ("gates", "all"):
        for tid in tests:
            print_gate(tid, gates[tid])
    rc = 0
    if a.command in ("report", "all"):
        if a.sandbox:
            Path(a.sandbox).mkdir(parents=True, exist_ok=True)
        for tid in tests:
            print(f"\n== report {tid}")
            if a.command == "report":
                print(f"   gate: {gates[tid]['verdict']}")
            r = run_report(reg, tid, statuses[tid], gates[tid], a)
            if r["refused"]:
                print(f"   not run: {r['refused']}")
            if r["failed"]:
                rc = 1
    if a.command in ("summary", "all"):
        if a.sandbox and a.command == "all":
            print("\n== summary not written in sandbox mode")
        else:
            write_summary(reg, statuses, gates)
            print(f"\n== wrote {STATUS_MD}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
