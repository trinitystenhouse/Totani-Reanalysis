"""The download, filter, bin and submit scripts treat a week HEASARC does not have (week 512 and others) as expected-absent.
Real bash, a fake curl and a fake wget on PATH, no network."""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

JOBS = Path(__file__).resolve().parents[1] / "jobs"
DOWNLOAD = JOBS / "chz2d_01_download.sh"
WEEKS_SH = JOBS / "chz2d_weeks.sh"


def make_fakes(tmp: Path, weeks=(9, 10, 11, 13, 14)):
    bindir = tmp / "bin"
    bindir.mkdir()
    listing = "\n".join(f'<a href="lat_photon_weekly_w{w:03d}_p305_v001.fits">x</a>' for w in weeks)
    (bindir / "curl").write_text(f"""#!/bin/bash
out=""; url=""
while [ $# -gt 0 ]; do case "$1" in -o) out="$2"; shift 2;; -*) shift;; *) url="$1"; shift;; esac; done
case "$url" in
  *spacecraft*) body='<a href="lat_spacecraft_merged.fits">x</a>';;
  *) body='{listing}';;
esac
if [ -n "$out" ]; then printf '%s\\n' "$body" > "$out"; else printf '%s\\n' "$body"; fi
""")
    (bindir / "wget").write_text("""#!/bin/bash
out=""
while [ $# -gt 0 ]; do case "$1" in -O) out="$2"; shift 2;; *) shift;; esac; done
echo data > "$out"
""")
    for f in bindir.iterdir():
        f.chmod(0o755)
    return bindir


def run_download(tmp: Path, w0, w1, bindir, extra_env=None):
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "CHZ2D_RAW": str(tmp / "raw"), "CHZ2D_ROOT": str(tmp / "root"),
           "CHZ2D_MIN_FREE_GB": "0", **(extra_env or {})}
    return subprocess.run(["bash", str(DOWNLOAD), str(w0), str(w1)], capture_output=True, text=True, env=env, cwd=tmp)


def test_a_week_missing_from_the_listing_is_logged_and_the_download_continues(tmp_path):
    bindir = make_fakes(tmp_path)                                         # listing lacks week 12
    r = run_download(tmp_path, 9, 14, bindir)
    assert r.returncode == 0, r.stderr
    log = (tmp_path / "raw" / "missing_weeks.txt").read_text().splitlines()
    assert len(log) == 1 and log[0].split()[0] == "012" and "HEASARC listing" in log[0]
    done = sorted(p.name for p in (tmp_path / "raw" / "photon").glob("*.done"))
    assert [re.search(r"_w(\d{3})_", d).group(1) for d in done] == ["009", "010", "011", "013", "014"]          # 13 and 14 were still fetched
    assert "week 012: not in the HEASARC listing" in r.stderr and "1 absent at HEASARC" in r.stdout


def test_rerun_is_idempotent_and_does_not_log_twice(tmp_path):
    bindir = make_fakes(tmp_path)
    run_download(tmp_path, 9, 14, bindir)
    r = run_download(tmp_path, 9, 14, bindir)
    assert r.returncode == 0 and (tmp_path / "raw" / "missing_weeks.txt").read_text().count("012") == 1
    assert "0 new" in r.stdout


def test_two_missing_weeks_including_the_first_and_last_of_a_range(tmp_path):
    bindir = make_fakes(tmp_path, weeks=(10, 11, 12, 13))                 # 9 and 14 missing
    r = run_download(tmp_path, 9, 14, bindir)
    assert r.returncode == 0
    assert [l.split()[0] for l in (tmp_path / "raw" / "missing_weeks.txt").read_text().splitlines()] == ["009", "014"]


def test_a_logged_week_is_skipped_without_looking_at_the_listing(tmp_path):
    bindir = make_fakes(tmp_path, weeks=(9, 10, 11, 12, 13, 14))          # the listing HAS week 12 ...
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "missing_weeks.txt").write_text("012 absent (logged earlier)\n")
    r = run_download(tmp_path, 9, 14, bindir)
    assert r.returncode == 0
    assert not list((tmp_path / "raw" / "photon").glob("*w012*"))         # ... but it was logged, so it is not fetched


def test_the_range_check_and_the_free_space_stop_are_unchanged(tmp_path):
    bindir = make_fakes(tmp_path)
    assert run_download(tmp_path, 5, 14, bindir).returncode == 1          # weeks must lie in 9..882
    r = run_download(tmp_path, 9, 14, bindir, {"CHZ2D_MIN_FREE_GB": "99999999"})
    assert r.returncode == 2 and "free" in r.stderr


def helper(code: str, raw: Path):
    return subprocess.run(["bash", "-c", f'. "{WEEKS_SH}"; {code}'], capture_output=True, text=True,
                          env=dict(os.environ, CHZ2D_RAW=str(raw)))


def test_helper_functions(tmp_path):
    raw = tmp_path / "raw"
    assert helper("chz2d_week_absent 512", raw).returncode == 1           # no log yet
    assert helper('chz2d_log_absent 512 "safe mode"; chz2d_log_absent 512 again; chz2d_week_absent 512', raw).returncode == 0
    assert (raw / "missing_weeks.txt").read_text() == "512 safe mode\n"
    assert helper("chz2d_week_absent 0512", raw).returncode == 0           # leading zeros are not octal
    assert helper("chz2d_week_absent 513", raw).returncode == 1
    assert helper("chz2d_week_absent 51", raw).returncode == 1             # 051 is not 512


def test_filter_bin_and_submit_scripts_use_the_helper_and_stay_valid_bash():
    for name in ("chz2d_02_filter.qsub", "chz2d_03_select_bin.qsub", "submit_chz2d.sh", "chz2d_01_download.sh", "chz2d_weeks.sh"):
        assert subprocess.run(["bash", "-n", str(JOBS / name)]).returncode == 0, name
    assert "chz2d_week_absent" in (JOBS / "chz2d_02_filter.qsub").read_text()
    sel = (JOBS / "chz2d_03_select_bin.qsub").read_text()
    assert "chz2d_week_absent" in sel and 'miss" -eq 0' in sel                       # still fails for a week that is neither there nor logged
    assert "chz2d_week_absent" in (JOBS / "submit_chz2d.sh").read_text()
    dl = DOWNLOAD.read_text()
    assert 'echo "week $ww: no file in the listing" >&2; exit 1' not in dl


def test_bin_job_week_accounting_in_bash(tmp_path):
    """The accounting loop of chz2d_03_select_bin.qsub, run as bash: a logged week is expected-absent, an unlogged one fails."""
    raw, weeks = tmp_path / "raw", tmp_path / "weeks"
    weeks.mkdir()
    for w in (9, 10, 12):
        (weeks / f"week_{w:03d}.fits").write_text("x")
    code = f'''
P="{tmp_path}"; : > "$P/weeks.lst"; miss=0; absent=0
for w in $(seq 9 12); do
    f={weeks}/week_$(printf '%03d' "$w").fits
    if [ -s "$f" ]; then echo "$f" >> "$P/weeks.lst"
    elif chz2d_week_absent "$w"; then absent=$((absent + 1))
    else miss=$((miss + 1)); fi
done
echo "$miss $absent $(wc -l < "$P/weeks.lst")"
'''
    assert helper(code, raw).stdout.split() == ["1", "0", "3"]             # week 11 neither there nor logged
    (raw).mkdir()
    (raw / "missing_weeks.txt").write_text("011 absent\n")
    assert helper(code, raw).stdout.split() == ["0", "1", "3"]
