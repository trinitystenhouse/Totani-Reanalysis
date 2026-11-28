"""Tests for the D-A8 job scripts in the staging mirror (jobs/submit_r2_DA8.sh, stage_DA8_to_cluster.sh,
jobs/build_mock_DA8.qsub): syntax, and every pre-check of the submit script on a fake mini repo with
qsub, md5sum, hostname and python3 replaced by shims. Nothing is submitted."""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import da8_configs as dc  # noqa: E402
import da8_fake as fk  # noqa: E402

SCRIPTS = {"jobs/submit_r2_DA8.sh": dc.MIRROR / "jobs/submit_r2_DA8.sh",
           "jobs/build_mock_DA8.qsub": dc.MIRROR / "jobs/build_mock_DA8.qsub",
           "stage_DA8_to_cluster.sh": dc.MIRROR / "stage_DA8_to_cluster.sh"}
HAVE = all(p.exists() for p in SCRIPTS.values())
pytestmark = pytest.mark.skipif(not HAVE, reason="D-A8 scripts not in the staging mirror")

FIXED = ["iso", "ps", "loopA_psf", "loopB_psf", dc.HALO] + dc.A5_LABELS + dc.CHOLIS

MD5SUM = r'''#!/usr/bin/env python3
import hashlib, sys
a = sys.argv[1:]
h = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
if "-c" in a:
    bad = 0
    for line in open([x for x in a if not x.startswith("-")][0]):
        d, p = line.rstrip("\n").split("  ", 1)
        try:
            ok = h(p) == d
        except OSError:
            ok = False
        bad += not ok
    sys.exit(1 if bad else 0)
for p in a:
    print(f"{h(p)}  {p}")
'''


def _exe(p: Path, text: str) -> None:
    p.write_text(text)
    p.chmod(p.stat().st_mode | stat.S_IEXEC)


@pytest.fixture
def mini(tmp_path):
    root, a8runs, shims = tmp_path / "mini", tmp_path / "r2cache", tmp_path / "bin"
    fk.fake_seeds(root)
    m = fk.filled_models({n: f"own/{n}" for n in dc.MODELS_3D})
    tdir = root / dc.TPL_REL
    tdir.mkdir(parents=True)
    for name in dc.MODELS_3D:
        row = m[name]
        for k in range(13):
            fk.write_fml(root / row["own_fit_seed"], k, [row["gas"], "iso", "ps", "loopA_psf", "loopB_psf", row["ics"], dc.HALO,
                                                         row["fb_pos"], row["fb_neg"]], [1.4, 0.9, 0.6, 1e-13, 1e-14, 0.5, 0.3, 1, 1])
        row["templates"] = {}
        for r in dc.ROLES:
            f = tdir / f"mu_{row[r]}_counts.fits"
            f.write_bytes(os.urandom(64))
            row["templates"][row[r]] = dc.md5(f)
    for lab in FIXED:
        (tdir / f"mu_{lab}_counts.fits").write_bytes(b"x")
    for rel, src in SCRIPTS.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, root / rel)
    for rel in dc.STAGED_CODE:
        if not (root / rel).exists():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text("# stub\n")
    (root / "jobs/run_r2.qsub").write_text("# stub\n")
    specs, rows = dc.config_specs(), dc.plan()
    dc.write_configs(root, specs, m)
    dc.write_manifest(root, rows)
    for name in dc.MODELS_3D:
        dc.write_seeds(root, name, ["ii"] + (["i", "iii"] if name == dc.SPLIT_MODEL else []), a8runs, m)
    dc.write_template_md5(root, sorted({s[1] for s in specs}), m)
    dc.write_staged_md5(root, specs, rows, m)
    mock = root / dc.mock_rel(dc.GATE_MODEL)
    mock.parent.mkdir(parents=True)
    mock.write_bytes(b"mock")
    (root / dc.MOCK_MD5_REL).write_text(f"{dc.md5(mock)}  {dc.mock_rel(dc.GATE_MODEL).as_posix()}\n")
    for k in (4, 5, 6):
        fk.write_fml(root / "Totani_reanalysis/mcmc/pixelwise_r2/r2_cholis_ii_data", k, dc.CHOLIS, [1, 1, 1])
    shims.mkdir()
    _exe(shims / "qsub", f'#!/bin/bash\necho "$@" >> "{tmp_path}/qsub.log"\necho 123\n')
    _exe(shims / "md5sum", MD5SUM.replace("/usr/bin/env python3", sys.executable))
    _exe(shims / "hostname", '#!/bin/bash\necho "${FAKE_HOST:-login12.cluster.ucl.ac.uk}"\n')
    _exe(shims / "python3", f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')
    return root, tmp_path


def run(mini, mode, answer="y\n", host=None):
    root, tmp = mini
    env = {**os.environ, "PATH": f"{tmp / 'bin'}:/usr/bin:/bin"}
    if host:
        env["FAKE_HOST"] = host
    p = subprocess.run(["bash", "jobs/submit_r2_DA8.sh", mode], cwd=root, env=env, input=answer,
                       capture_output=True, text=True)
    log = tmp / "qsub.log"
    return p, (log.read_text() if log.exists() else "")


def test_syntax():
    for p in SCRIPTS.values():
        assert subprocess.run(["bash", "-n", str(p)]).returncode == 0


def test_check_passes_and_submits_nothing(mini):
    p, q = run(mini, "check")
    assert p.returncode == 0, p.stderr
    assert f"all pre-checks pass ({len(dc.plan())} tasks" in p.stdout and q == ""


@pytest.mark.parametrize("mode,want", [("all", f"-t 1-{len(dc.plan())}"), ("smoke", "-t 1 ")])
def test_submits_the_manifest(mini, mode, want):
    p, q = run(mini, mode)
    assert p.returncode == 0, p.stderr
    assert "MANIFEST=jobs/r2_manifest_DA8.tsv" in q and want in q + " "


def test_mock_mode_submits_the_mock_job(mini):
    p, q = run(mini, "mock")
    assert p.returncode == 0, p.stderr
    assert q.strip() == "jobs/build_mock_DA8.qsub"


def _break(root: Path, what: str):
    if what == "template":
        f = next((root / dc.TPL_REL).glob(f"mu_gas_v57_{dc.GATE_MODEL}_psf_counts.fits"))
        f.write_bytes(b"changed")
    elif what == "fixed":
        (root / dc.TPL_REL / "mu_cholis_inner_psf_counts.fits").unlink()
    elif what == "mock":
        (root / dc.MOCK_MD5_REL).unlink()
    elif what == "manifest":
        (root / dc.MANIFEST_REL).unlink()
    elif what == "seed":
        (root / dc.GSYS_REL / f"r2_cholis3d_seed_iii_{dc.SPLIT_MODEL}/mcmc_results_k12.npz").unlink()
    elif what == "staged":
        (root / dc.CFG_REL / "r2_cholis3d_ii_sa0.json").write_text("{}")
    elif what == "a8fit":
        (root / "Totani_reanalysis/mcmc/pixelwise_r2/r2_cholis_ii_data/mcmc_results_k05.npz").unlink()


@pytest.mark.parametrize("what,mode,msg", [
    ("template", "check", "3D templates"), ("fixed", "check", "cholis_inner"), ("mock", "all", "build the mock"),
    ("manifest", "check", "Stage 2 not done"), ("seed", "check", "staged files"), ("staged", "check", "staged files"),
    ("a8fit", "mock", "A8 (ii) data fit k05"),
])
def test_each_precheck_blocks(mini, what, mode, msg):
    _break(mini[0], what)
    p, q = run(mini, mode)
    assert p.returncode != 0 and msg in p.stderr and q == ""


def test_refuses_cluster_ng(mini):
    p, q = run(mini, "all", host="login01.cluster-ng.rc.ucl.ac.uk")
    assert p.returncode != 0 and "Slurm" in p.stderr and q == ""


def test_stage_mount_mode_does_not_depend_on_cp(mini):
    """On the sshfs mount cp exits 1 when it cannot copy macOS extended attributes (seen staging C,
    2026-10-20). With a cp that always fails, mount mode must still copy every staged file and
    verify it."""
    root, tmp = mini
    dest = tmp / "home/local_data/cluster_mirror"
    dest.mkdir(parents=True)
    (dest / "README.md").write_text("mount\n")
    _exe(tmp / "bin/cp", "#!/bin/bash\necho 'cp: could not copy extended attributes' >&2\nexit 1\n")
    env = {**os.environ, "PATH": f"{tmp / 'bin'}:/usr/bin:/bin", "HOME": str(tmp / "home")}
    p = subprocess.run(["bash", "stage_DA8_to_cluster.sh", "mount"], cwd=root, env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert "files on the mount match" in p.stdout
    lines = (root / dc.STAGED_MD5_REL).read_text().splitlines()
    assert lines
    for line in lines:
        h, rel = line.split("  ", 1)
        assert dc.md5(dest / rel) == h, rel
