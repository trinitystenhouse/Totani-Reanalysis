"""Tests for the our-bubble single-normalisation run (24 Nov 2026): ie_chz_constnorm.py --set ours, the gate check, the job scripts and
the reader's new members. Synthetic data, plus the CHZ reference copies in fixtures/ (byte equality of every CHZ config and manifest).
Nothing real is fitted or read."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
IE = HERE.parent
sys.path.insert(0, str(IE))
sys.path.insert(0, str(HERE))
import ie_chz_constnorm as cc  # noqa: E402
import ie_chz_constnorm_read as rd  # noqa: E402
import ie_two_setups as t2  # noqa: E402
from test_ie_chz_constnorm_read import _write_chain  # noqa: E402

HALO = cc.HALO
FIX = HERE / "fixtures" / "chz_ref_2026-11-24"
OURS = ("fig6_ours", "sa50r12_ours")
LAB = {"fig6_ours": ["gas_psf", "iso", HALO, "fb_pos", "fb_neg"],
       "sa50r12_ours": ["gas_v57_sa50_r12_psf", "iso", HALO, "fb_pos_v57_sa50_r12", "fb_neg_v57_sa50_r12"]}
SHAPE = (13, 4, 5)


# ----------------------------------------------------------------------------- CHZ unchanged

def test_chz_configs_and_manifests_byte_identical_to_the_run_on_cluster(tmp_path):
    """Regenerate every CHZ config and manifest from the CHZ base configs with the current builder: byte for byte as written on the cluster."""
    cfg = tmp_path / t2.CFG_REL
    cfg.mkdir(parents=True)
    (tmp_path / "jobs").mkdir()
    for p in FIX.glob("configs/r2_chzb_44c35636_ii_*.json"):
        shutil.copy(p, cfg / p.name)
    r = str(tmp_path)
    assert cc.main(["--root", r, "configs"]) == 0
    assert cc.main(["--root", r, "power-configs", "--members", "sa50r12_chz"]) == 0
    (tmp_path / "jobs" / "r2_manifest_IECHZ_power.tsv").rename(tmp_path / "jobs" / "r2_manifest_IECHZ_power_sa50.tsv")
    assert cc.main(["--root", r, "--set", "chz", "power-configs"]) == 0          # explicit --set chz is the default
    ref = sorted(FIX.glob("configs/r2_iec*.json"))
    assert len(ref) == 18
    for p in ref:
        assert (cfg / p.name).read_bytes() == p.read_bytes(), p.name
    for p in sorted(FIX.glob("jobs/*.tsv")):
        assert (tmp_path / "jobs" / p.name).read_bytes() == p.read_bytes(), p.name
    assert not list((tmp_path / "jobs").glob("*IEOURS*")) and not list(cfg.glob("*_ours_*"))


def test_chz_constants_and_names_unchanged():
    assert cc.MEMBERS == ("fig6_chz", "sa50r12_chz") and cc.POWER_DEFAULT_MEMBERS == ("fig6_chz",)
    assert cc.mock_rel("fig6_chz").name == "asimov_ie_chz_fig6_chz_counts.fits"
    assert cc.MD5_FILE == Path("jobs/ie_chz_mocks.md5") and cc.POWER_MANIFEST == Path("jobs/r2_manifest_IECHZ_power.tsv")
    assert cc.parse_members(None) == ("fig6_chz",) and cc.parse_members(None, "ours") == OURS
    with pytest.raises(SystemExit):
        cc.parse_members("fig6_chz", "ours")
    with pytest.raises(SystemExit):
        cc.parse_members("fig6_ours", "chz")
    assert cc.parse_members("fig6_ours+sa50r12_ours") == OURS                     # the reader accepts either set


# ----------------------------------------------------------------------------- our-bubble configs and checks

def _ours_root(tmp_path, data_bins=range(13), seed_bins=range(13), templates=True):
    cfg = tmp_path / t2.CFG_REL
    cfg.mkdir(parents=True)
    (tmp_path / "jobs").mkdir()
    for m in OURS:
        halo, nohalo, _a, _m = t2.MEMBERS[m]
        seed = f"seed_{m}"
        (cfg / f"{halo}.json").write_text(json.dumps({"labels": LAB[m], "negative_keys": ["nfw", "fb_neg"], "mcmc_dir": f"../pixelwise_r2/{halo}",
                                                      "init_from_dir": f"../global_systematics/{seed}", "base_config": "base_pixelwise.json"}))
        (cfg / f"{nohalo}.json").write_text(json.dumps({"labels": [x for x in LAB[m] if x != HALO], "negative_keys": ["fb_neg"]}))
        sd = tmp_path / cc.GSYS_REL / seed
        sd.mkdir(parents=True)
        for k in seed_bins:
            np.savez(sd / f"global_fit_k{k:02d}.npz", labels=np.array(LAB[m], dtype=object), f_ml=np.full(len(LAB[m]), 0.2))
        dd = tmp_path / cc.RUNS_REL / halo
        dd.mkdir(parents=True)
        for k in data_bins:
            np.savez(dd / f"mcmc_results_k{k:02d}.npz", labels=np.array(LAB[m], dtype=object),
                     f_ml=np.arange(1, len(LAB[m]) + 1, dtype=float) * (1 + 0.1 * k))
    if templates:
        from astropy.io import fits
        (tmp_path / cc.TPL_REL).mkdir(parents=True)
        labs = {l for m in OURS for l in LAB[m]} | set(t2.TEMPLATES.values())
        for i, lab in enumerate(sorted(labs)):
            plane = np.ones(SHAPE) * (i + 1) * (1 + np.arange(13))[:, None, None]
            fits.PrimaryHDU(plane).writeto(tmp_path / cc.TPL_REL / f"mu_{lab}_counts.fits")
        (tmp_path / cc.COUNTS_REL).parent.mkdir(parents=True, exist_ok=True)
        fits.HDUList([fits.PrimaryHDU(np.zeros(SHAPE, np.float32)), fits.BinTableHDU.from_columns(
            [fits.Column(name="E_MIN", format="D", array=np.arange(13.0))], name="EBOUNDS")]).writeto(tmp_path / cc.COUNTS_REL)
    return tmp_path


def _rows(r, tag):
    return [l for l in (r / "jobs" / f"r2_manifest_IEOURS_{tag}.tsv").read_text().splitlines() if not l.startswith("#")]


def test_ours_configs_manifests_and_sign_freedom(tmp_path):
    r = _ours_root(tmp_path, templates=False)
    assert cc.main(["--root", str(r), "--set", "ours", "configs"]) == 0
    assert cc.main(["--root", str(r), "--set", "ours", "power-configs"]) == 0
    gate, data, power = _rows(r, "gate"), _rows(r, "data"), _rows(r, "power")
    assert (len(gate), len(data), len(power)) == (12, 52, 52)
    assert not (r / "jobs" / "r2_manifest_IEOURS_val.tsv").exists() and not list((r / "jobs").glob("*IECHZ*"))
    assert {l.split("\t")[2] for l in data} == {f"r2_iec_{m}_H_{t}_hs" for m in OURS for t in ("L6", "M3")}
    assert {l.split("\t")[2] for l in power} == {f"r2_iec_{m}_H_{t}_pw" for m in OURS for t in ("L6", "M3")}
    assert {int(l.split("\t")[1]) for l in gate} == {4, 5, 6} and {int(l.split("\t")[1]) for l in data} == set(range(13))
    for m in OURS:
        base = json.loads((r / t2.CFG_REL / f"{t2.MEMBERS[m][0]}.json").read_text())
        for t, tpl in t2.TEMPLATES.items():
            for kind, mock in (("asimov", f"asimov_ie_ours_{m}_counts.fits"), ("hs", None), ("pw", f"asimov_iepw_{m}_{t}_counts.fits")):
                c = json.loads((r / t2.CFG_REL / f"r2_iec_{m}_H_{t}_{kind}.json").read_text())
                assert c["labels"] == LAB[m] + [tpl]                          # the member's own labels plus the injected template
                assert c["negative_keys"] == ["nfw", "fb_neg", tpl]           # halo, fb_neg and the injected label of either sign
                assert c["init_from_dir"] == base["init_from_dir"]             # the member's own seed, as the CHZ run
                assert "component_bounds" not in c and c["base_config"] == "base_pixelwise.json"
                assert ("counts" in c) == (mock is not None) and (mock is None or c["counts"].endswith(mock))
                assert "OURS_CONSTNORM_README.md" in c["_comment"] and "CHZ" not in c["_comment"]
    assert t2.MEMBERS["sa50r12_ours"][2] == "r2_g3d_asimov_sa50_r12"           # the shared member table is restored


def test_ours_check_before_mocks_extras_and_power_count(tmp_path, capsys):
    r = _ours_root(tmp_path)
    s = ["--root", str(r), "--set", "ours"]
    cc.main(s + ["configs"]), cc.main(s + ["power-configs"])
    capsys.readouterr()
    assert cc.main(s + ["check", "--before-mocks"]) == 0
    assert cc.main(s + ["check", "--power", "--before-mocks"]) == 0
    assert cc.main(s + ["check"]) == 1
    out = capsys.readouterr().out
    assert all("mock " in l for l in out.splitlines() if l.startswith("  "))
    # a missing gate bin of the data fit, a missing label template and a manifest for one member only are caught
    (r / cc.RUNS_REL / "r2_mask_default" / "mcmc_results_k05.npz").unlink()
    (r / cc.TPL_REL / "mu_fb_neg_v57_sa50_r12_counts.fits").unlink()
    capsys.readouterr()
    assert cc.main(s + ["check", "--before-mocks"]) == 1
    out = capsys.readouterr().out
    assert "data fit r2_mask_default: gate bins missing [5]" in out and "template fb_neg_v57_sa50_r12" in out
    cc.main(s + ["power-configs", "--members", "fig6_ours"])
    assert cc.main(s + ["check", "--power", "--before-mocks"]) == 1
    assert "rerun power-configs" in capsys.readouterr().out


def test_ours_mocks_end_to_end_on_synthetic_fits(tmp_path):
    from astropy.io import fits
    r = _ours_root(tmp_path, data_bins=(3, 4, 5, 6), seed_bins=range(13))
    s = ["--root", str(r), "--set", "ours"]
    assert cc.main(s + ["mock"]) == 0 and cc.main(s + ["power-mock"]) == 0
    md5 = (r / "jobs" / "ie_ours_mocks.md5").read_text().split("\n")
    assert len([x for x in md5 if x]) == 2 and not (r / cc.MD5_FILE).exists()
    assert len([x for x in (r / "jobs" / "ie_ours_power_mocks.md5").read_text().split("\n") if x]) == 4
    tpl = lambda lab: fits.getdata(r / cc.TPL_REL / f"mu_{lab}_counts.fits").astype(float)
    for m in OURS:
        with fits.open(r / cc.mock_rel(m)) as h:
            cube, hdr, n = h[0].data.astype(float), h[0].header, len(h)
        assert hdr["MOCKTYPE"] == "asimov_ie_ours" and n == 2                   # the EBOUNDS extension is carried over
        for k in (0, 4, 9):
            data_fit = k in (3, 4, 5, 6)
            want = np.zeros(SHAPE[1:])
            for i, lab in enumerate(LAB[m]):
                coef = cc.TRUTH[k] if (lab == HALO and k in cc.TRUTH) else ((i + 1) * (1 + 0.1 * k) if data_fit else 0.2)
                want += coef * tpl(lab)[k]
            assert np.allclose(cube[k], want, rtol=1e-6), (m, k)
        truth = (r / cc.mock_rel(m)).with_suffix(".truth.txt").read_text().splitlines()
        assert float(truth[2 + 5].split()[1]) == pytest.approx(cc.TRUTH[5])
        for t, lab in t2.TEMPLATES.items():
            pw = fits.getdata(r / cc.power_mock_rel(m, t)).astype(float)
            assert np.allclose(pw - cube, 0.3 * tpl(lab), rtol=1e-5, atol=1e-4), (m, t)


def test_ours_mock_refuses_without_data_fit_at_gate_bins(tmp_path):
    r = _ours_root(tmp_path, data_bins=(4, 6))
    with pytest.raises(SystemExit):
        cc.main(["--root", str(r), "--set", "ours", "mock"])


# ----------------------------------------------------------------------------- gate check (exit 100) against the reader's gate

def _gate_fixture(root, cache, halo_off=0.0, ntau=80.0, jid="777", drop=None):
    task = 0
    for m in OURS:
        for t in ("L6", "M3"):
            run = cc.run_gate(m, t)
            for k in cc.GATE_BINS:
                task += 1
                if drop == (m, t, k):
                    continue
                for base in (root / cc.RUNS_REL, cache):
                    _write_chain(base, run, k, t2.TEMPLATES[t], cc.TRUTH[k] + halo_off, 0.0, 0.2, seed=k)
                txt = f"task {task}: {run}  bin k={k}  (cfg)\nautocorr status: achieved (min N/tau={ntau})\nMCMC wall time: 1 s\n"
                for d in (root / "logs", cache / "logs"):
                    d.mkdir(parents=True, exist_ok=True)
                    (d / f"ie_ours_gate.o{jid}.{task}").write_text(txt)


@pytest.mark.parametrize("case,want", [("pass", 0), ("halo", 100), ("ntau", 100), ("missing", 100)])
def test_gate_check_exit_100_and_agrees_with_reader(tmp_path, case, want):
    root, cache = tmp_path / "root", tmp_path / "cache"
    kw = {"halo": dict(halo_off=0.5), "ntau": dict(ntau=10.0), "missing": dict(drop=("sa50r12_ours", "M3", 5))}.get(case, {})
    _gate_fixture(root, cache, **kw)
    assert cc.main(["--root", str(root), "--set", "ours", "gate-check", "--jid", "777"]) == want
    out = tmp_path / "g.json"
    assert rd.main(["gate", "--members", "fig6_ours+sa50r12_ours", "--cache", str(cache), "--out", str(out)]) == (0 if want == 0 else 2)
    g = json.loads(out.read_text())
    assert set(g["cells"]) == {f"{m}_{t}" for m in OURS for t in ("L6", "M3")}
    if case == "pass":
        assert cc.main(["--root", str(root), "--set", "ours", "gate-check", "--jid", "778"]) == 100   # another job's logs do not count


# ----------------------------------------------------------------------------- reader: our-bubble members, CHZ defaults unchanged

def test_reader_defaults_and_ours_stage2_with_the_chz_flags(tmp_path):
    assert rd.default_file("GATE", rd.MEMBERS).name == "CHZ_CONSTNORM_GATE.json"
    assert rd.default_file("STAGE2", ("fig6_chz",)).name == "CHZ_CONSTNORM_STAGE2.json"
    assert rd.default_file("POWER", OURS).name == "OURS_CONSTNORM_POWER.json"
    with pytest.raises(SystemExit):
        rd.default_file("STAGE2", ("fig6_chz", "fig6_ours"))
    cache = tmp_path / "c"
    for m in OURS:
        for t in ("L6", "M3"):
            run = rd.run_data(m, t)
            for k in rd.ALL_BINS:
                _write_chain(cache, run, k, t2.TEMPLATES[t], 0.4, 0.0, 0.3, seed=1000 + k)
                d = cache / "logs"
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{run}.o1.{k}").write_text(f"task {k + 1}: {run}  bin k={k}\nautocorr status: achieved (min N/tau=80)\n")
    gate = tmp_path / "g.json"
    gate.write_text(json.dumps({"cells": {f"{m}_{t}": {"pass": True} for m in OURS for t in ("L6", "M3")}}))
    out = tmp_path / "s.json"
    assert rd.main(["stage2", "--members", "fig6_ours+sa50r12_ours", "--units-confirmed", "--skip-bins", "12", "--cache", str(cache),
                    "--gate-json", str(gate), "--out", str(out)]) == 0
    s = json.loads(out.read_text())
    assert set(s["cells"]) == {f"{m}_{t}" for m in OURS for t in ("L6", "M3")} and s["skip_bins"] == [12] and s["units_confirmed"]
    assert all(c["theta_best"] <= 0.01 and "k12" not in c["n_tau"] for c in s["cells"].values())
    # without --members the reader still reads only the CHZ cells (a gate file of our cells does not let them through)
    assert rd.main(["stage2", "--cache", str(cache), "--gate-json", str(gate), "--out", str(out)]) == 2
    assert json.loads(out.read_text())["cells"] == {}


def test_reader_gate_default_reads_only_chz(tmp_path):
    root, cache = tmp_path / "root", tmp_path / "cache"
    _gate_fixture(root, cache)
    out = tmp_path / "g.json"
    assert rd.main(["gate", "--cache", str(cache), "--out", str(out)]) == 2          # CHZ chains absent here
    assert set(json.loads(out.read_text())["cells"]) == {f"{m}_{t}" for m in rd.MEMBERS for t in rd.TEMPLATES}


# ----------------------------------------------------------------------------- job scripts

JOBS = IE / "jobs"


def _code_lines(p):
    return [l.split("#")[0] for l in p.read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")]


def test_job_scripts_parse_and_submit_runs_nothing_heavy_on_the_login_node():
    for f in ("submit_ie_ours.sh", "ie_ours_mock.qsub", "ie_ours_gatecheck.qsub", "stage_ie_ours_to_cluster.sh"):
        assert subprocess.run(["bash", "-n", str(JOBS / f)]).returncode == 0, f
    code = " ".join(_code_lines(JOBS / "submit_ie_ours.sh"))
    for word in ("python", "grep", "md5sum", "tee ", "find ", "tar ", "du "):
        assert word not in code, word
    for f in ("ie_ours_mock.qsub", "ie_ours_gatecheck.qsub"):
        txt = (JOBS / f).read_text()
        assert "exit 100' ERR" in txt and "--set ours" in txt
    assert "md5sum -c --quiet jobs/ie_ours_staged.md5" in (JOBS / "ie_ours_mock.qsub").read_text()


def _sandbox(tmp_path, marker=True, power_mocks=False):
    root = tmp_path / "mini"
    (root / "jobs").mkdir(parents=True)
    for f in ("submit_ie_ours.sh", "ie_ours_mock.qsub", "ie_ours_gatecheck.qsub", "r2_manifest_IEOURS_gate.tsv",
              "r2_manifest_IEOURS_data.tsv", "r2_manifest_IEOURS_power.tsv", "ie_ours_staged.md5"):
        shutil.copy(JOBS / f, root / "jobs" / f)
    for f in ("ie_chz_constnorm.py", "ie_two_setups.py"):
        shutil.copy(IE / f, root / "jobs" / f)
    (root / "jobs" / "run_r2.qsub").write_text("#!/bin/bash\n")
    if marker:
        (root / "jobs" / "APPROVED_BY_TRINITY_IEOURS").touch()
    (root / "jobs" / "APPROVED_BY_TRINITY").touch()              # the CHZ marker alone must not approve this run
    if power_mocks:
        d = root / cc.MOCK_REL
        d.mkdir(parents=True)
        for m in OURS:
            for t in ("L6", "M3"):
                (d / f"asimov_iepw_{m}_{t}_counts.fits").write_bytes(b"x")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "qsub").write_text('#!/bin/bash\nn=$(( $(cat "$QLOG" 2>/dev/null | wc -l) + 101 ))\necho "$n $*" >> "$QLOG"\n'
                               'case "$*" in *" -t "*) echo "$n.1-9:1";; *) echo "$n";; esac\n')
    (bin_ / "qsub").chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", QLOG=str(tmp_path / "qsub.log"))
    return root, env


def _submit(root, env, mode, yes="y\n", **extra):
    e = dict(env, **extra)
    return subprocess.run(["bash", "jobs/submit_ie_ours.sh", mode], cwd=root, env=e, input=yes, capture_output=True, text=True)


def _qlog(tmp_path):
    p = tmp_path / "qsub.log"
    return [l.split(" ", 1) for l in p.read_text().splitlines()] if p.exists() else []


def test_submit_refuses_without_the_run_marker(tmp_path):
    root, env = _sandbox(tmp_path, marker=False)
    r = _submit(root, env, "all")
    assert r.returncode == 1 and "REFUSED" in r.stderr and _qlog(tmp_path) == []


def test_submit_all_hold_chain(tmp_path):
    root, env = _sandbox(tmp_path)
    r = _submit(root, env, "all")
    assert r.returncode == 0, r.stderr
    q = _qlog(tmp_path)
    assert [x[0] for x in q] == ["101", "102", "103", "104", "105"]
    assert q[0][1].endswith("jobs/ie_ours_mock.qsub") and "-hold_jid" not in q[0][1]
    assert "-hold_jid 101 -N ie_ours_gate" in q[1][1] and "-t 1-12" in q[1][1] and "MANIFEST=jobs/r2_manifest_IEOURS_gate.tsv" in q[1][1]
    assert "-hold_jid 102 -v GATE_JID=102 jobs/ie_ours_gatecheck.qsub" in q[2][1]
    assert "-hold_jid 103 -N ie_ours_data" in q[3][1] and "-t 1-52" in q[3][1] and "IEOURS_data" in q[3][1]
    assert "-hold_jid 103 -N ie_ours_power" in q[4][1] and "-t 1-52" in q[4][1] and "IEOURS_power" in q[4][1]
    assert all("h_rt=36:0:0" in x[1] and "mem=8G" in x[1] for x in q[1:2] + q[3:])
    assert "power array 105" in (root / "jobs" / "ie_ours_submitted.log").read_text()


def test_submit_modes_gate_data_power(tmp_path):
    root, env = _sandbox(tmp_path)
    assert _submit(root, env, "gate").returncode == 0
    assert len(_qlog(tmp_path)) == 3
    assert _submit(root, env, "data", GATECHECK_JID="103").returncode == 0
    assert "-hold_jid 103 -N ie_ours_data" in _qlog(tmp_path)[-1][1]
    r = _submit(root, env, "power")                                # no hold and no power mocks: refused
    assert r.returncode == 1 and "asimov_iepw_fig6_ours_L6" in r.stderr
    assert _submit(root, env, "power", GATECHECK_JID="103").returncode == 0
    assert "-hold_jid 103 -N ie_ours_power" in _qlog(tmp_path)[-1][1]
    assert _submit(root, env, "data", yes="n\n").returncode == 0 and len(_qlog(tmp_path)) == 5     # aborted at the prompt


def test_staged_md5_list_matches_the_files():
    """jobs/ie_ours_staged.md5 lists what the stage script copies. The job-side files are checked here, the configs only where the
    local staging mirror exists."""
    import hashlib
    lst = (JOBS / "ie_ours_staged.md5").read_text().split("\n")
    entries = dict(reversed(l.split("  ", 1)) for l in lst if l)
    assert len(entries) == 8 + 12
    src = {"jobs/ie_chz_constnorm.py": IE / "ie_chz_constnorm.py", "jobs/ie_two_setups.py": IE / "ie_two_setups.py"}
    stage = Path(os.environ.get("STAGE", Path(os.environ.get("HALO_LOCAL_DATA", "local_data")) / "cluster_run_tree"))
    for dst, md5 in entries.items():
        p = src.get(dst) or (JOBS / Path(dst).name if dst.startswith("jobs/") else stage / dst)
        if not p.exists():
            assert not dst.startswith("jobs/"), dst
            continue
        assert hashlib.md5(p.read_bytes()).hexdigest() == md5, dst
