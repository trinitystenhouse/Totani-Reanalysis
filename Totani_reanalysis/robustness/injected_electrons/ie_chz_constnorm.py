#!/usr/bin/env python3
"""Pixelwise single-normalisation (constant-theta) test of the injected-electron alternative, CHZ-set members only.

Written 17 Nov 2026 for the run the authors approved that day. NOTHING IS RUN OR SUBMITTED by this file. It builds the Asimov mocks
(on the cluster, first job) and writes configs and manifests, on the pattern of ie_two_setups.py (which it reuses) and chz_ours.py gate.
Design and reading rule: injected_electrons/CHZ_CONSTNORM_README.md.

Members: fig6_chz (r2_chzb_44c35636_ii_fig6) and sa50r12_chz (r2_chzb_44c35636_ii_sa50_r12), setup H only (their template set
already holds a free flat bubble). Templates: L6 (lambda 6 kpc) and M3 (3 kpc), semi-analytic. One state: hs (halo kept, injected free
per bin and of either sign), 13 bins, so that stage 2 can sum ln L_k(c_k = theta) over the bins.

    # on the cluster, from the mini repo root
    python3 jobs/ie_chz_constnorm.py --root . mock        # the two Asimov mocks (injected truth 0), truth files and md5 list
    python3 jobs/ie_chz_constnorm.py --root . configs     # configs and the three manifests
    python3 jobs/ie_chz_constnorm.py --root . check       # everything the submit script needs is present

Run ids: gate r2_iec_<M>_H_<T>_asimov, data r2_iec_<M>_H_<T>_hs, validation r2_iecv_<M>_H_L6_th<theta>.
Manifests (jobs/): r2_manifest_IECHZ_gate.tsv (12), r2_manifest_IECHZ_data.tsv (52), r2_manifest_IECHZ_val.tsv (18).

Our bubbles. The same test on the two members with
our fb_pos / fb_neg: fig6_ours (r2_mask_default) and sa50r12_ours (r2_g3d_own_sa50_r12). Chosen with --set ours (default --set chz,
whose outputs are byte-for-byte those of 17 and 21 Nov, tests/test_ie_ours_constnorm.py). Gate, data and power only (no validation set:
the unit was settled for both sets in CHZ_UNIT_CHECK_2026-11-22.md, same templates). Design: injected_electrons/OURS_CONSTNORM_README.md.
No python runs on a the cluster login node for this set: configs and manifests are written on the Mac into the staging mirror, and the
pre-flight check, the mocks and the gate check run inside scheduler jobs (jobs/ie_ours_mock.qsub, jobs/ie_ours_gatecheck.qsub).

    # on the Mac, into the local staging mirror
    python ie_chz_constnorm.py --root <staging mirror> --set ours configs          # 12 gate + 52 data tasks
    python ie_chz_constnorm.py --root <staging mirror> --set ours power-configs    # 52 power tasks (both members)
    # on the cluster, inside jobs only
    python3 jobs/ie_chz_constnorm.py --root . --set ours check --before-mocks
    python3 jobs/ie_chz_constnorm.py --root . --set ours mock
    python3 jobs/ie_chz_constnorm.py --root . --set ours power-mock
    python3 jobs/ie_chz_constnorm.py --root . --set ours gate-check --jid <gate array job id>   # exit 100 unless the gate passes
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ie_two_setups as t2  # noqa: E402

CFG_REL = t2.CFG_REL
TPL_REL = t2.TPL_REL
RUNS_REL = Path("Totani_reanalysis/mcmc/pixelwise_r2")
GSYS_REL = Path("Totani_reanalysis/mcmc/global_systematics")
MOCK_REL = Path("fermi_data/totani/processed/mock_r2")
COUNTS_REL = Path("fermi_data/totani/processed/counts_ccube_1000to1000000.fits")

MEMBERS = ("fig6_chz", "sa50r12_chz")
TEMPLATES = ("L6", "M3")
HALO = "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf"
# the fig6 halo truth at the gate bins, as a8_cholis_templates.TRUTH (the mock is built as chz_ours.py gate builds its mock)
TRUTH = {4: 0.35339, 5: 0.39684, 6: 0.30031}
GATE_BINS = t2.GATE_BINS
VALID_TEMPLATE = "L6"
MIN_N_TAU = 50.0                          # the N/tau target of every task (as ie_chz_constnorm_read.MIN_N_TAU)
MD5_FILE = Path("jobs/ie_chz_mocks.md5")


def mock_rel(member: str) -> Path:
    return MOCK_REL / f"{SETS[MEMBER_SET[member]]['mock_prefix']}{member}_counts.fits"


def run_gate(m: str, t: str) -> str:
    return f"r2_iec_{m}_H_{t}_asimov"


def run_data(m: str, t: str) -> str:
    return f"r2_iec_{m}_H_{t}_hs"


def run_val(m: str, theta: float) -> str:
    return f"r2_iecv_{m}_H_{VALID_TEMPLATE}_th{theta:g}".replace(".", "p")


# power test (gate G2, added 21 Nov 2026): Asimov mocks WITH the injected template at theta_inj, fitted as the data tasks
POWER_THETA = 0.3
POWER_DEFAULT_MEMBERS = ("fig6_chz",)
POWER_MANIFEST = Path("jobs/r2_manifest_IECHZ_power.tsv")
POWER_MD5_FILE = Path("jobs/ie_chz_power_mocks.md5")


def run_power(m: str, t: str) -> str:
    return f"r2_iec_{m}_H_{t}_pw"


def power_mock_rel(member: str, tpl: str) -> Path:
    return MOCK_REL / f"asimov_iepw_{member}_{tpl}_counts.fits"


# member sets (24 Nov 2026). "chz" is the run of 17 and 21 Nov and its values are exactly the constants above, so every CHZ path,
# config and manifest is unchanged. "ours" is its mirror with our bubbles: new mock, md5 and manifest names, never a live one.
SETS = {
    "chz": dict(members=MEMBERS, mock_prefix="asimov_ie_chz_", mocktype="asimov_ie_chz", md5=MD5_FILE, tag="IECHZ",
                power_manifest=POWER_MANIFEST, power_md5=POWER_MD5_FILE, power_default=POWER_DEFAULT_MEMBERS,
                readme="injected_electrons/CHZ_CONSTNORM_README.md (single-normalisation test, CHZ-set members)",
                kinds=("gate", "data", "val"), who="the two CHZ-set members"),
    "ours": dict(members=("fig6_ours", "sa50r12_ours"), mock_prefix="asimov_ie_ours_", mocktype="asimov_ie_ours",
                 md5=Path("jobs/ie_ours_mocks.md5"), tag="IEOURS", power_manifest=Path("jobs/r2_manifest_IEOURS_power.tsv"),
                 power_md5=Path("jobs/ie_ours_power_mocks.md5"), power_default=("fig6_ours", "sa50r12_ours"),
                 readme="injected_electrons/OURS_CONSTNORM_README.md (single-normalisation test, our-bubble members)",
                 kinds=("gate", "data"), who="the two our-bubble members"),
}
MEMBER_SET = {m: s for s, d in SETS.items() for m in d["members"]}
OURS_MEMBERS = SETS["ours"]["members"]
ALL_MEMBERS = MEMBERS + OURS_MEMBERS
GATE_JOB_NAME = {"chz": "ie_chz_gate", "ours": "ie_ours_gate"}     # qsub -N of the gate array (its logs are logs/<name>.o<jid>.<task>)
GATE_CHECK_FAIL = 100                                              # SGE puts a job that exits 100 in error state, and jobs held on it never start


def parse_members(s, set_: str | None = None) -> tuple[str, ...]:
    """'fig6_chz', 'fig6_chz,sa50r12_chz' or 'fig6_chz+sa50r12_chz' (the plus form survives SGE's -v, which splits on commas).
    set_ None (the reader): any member of either set, default the CHZ power default. set_ 'chz' or 'ours': that set's members only."""
    if s is None:
        return SETS[set_ or "chz"]["power_default"]
    allowed = ALL_MEMBERS if set_ is None else SETS[set_]["members"]
    out = tuple(x for x in str(s).replace("+", ",").split(",") if x)
    bad = [x for x in out if x not in allowed]
    if not out or bad:
        raise SystemExit(f"unknown members {bad or s!r}, choose from {allowed}")
    return out


# ----------------------------------------------------------------------------- mock (injected truth 0)

def mock_rows(labels: list[str], fml_by_bin: list[dict]) -> list[list[tuple]]:
    """Per bin, (label, coefficient) for every label of the member's own halo config. The halo is held at the fig6 truth at
    k04-k06 and every other label at its data-fit f_ml. No injected label is present, so the injected truth is 0 (scope G1)."""
    rows = []
    for k, fml in enumerate(fml_by_bin):
        terms = []
        for lab in labels:
            if lab not in fml:
                raise SystemExit(f"k{k:02d}: no f_ml for {lab}")
            terms.append((lab, TRUTH[k] if (lab == HALO and k in TRUTH) else float(fml[lab])))
        rows.append(terms)
    return rows


def build_cube(rows, shape, plane):
    """Sum of coefficient x template plane per bin. plane(label, k) -> 2D array."""
    cube = np.zeros(shape, dtype=np.float64)
    for k, terms in enumerate(rows):
        for lab, v in terms:
            cube[k] += v * np.asarray(plane(lab, k), dtype=np.float64)
    return cube


def load_fml(root: Path, member: str, cfg: dict) -> list[dict]:
    """f_ml per bin: the member's data fit where it exists, else the member's seed directory (as chz_ours.py gate)."""
    run = t2.MEMBERS[member][0]
    seed = Path(cfg["init_from_dir"]).name if "init_from_dir" in cfg else ""
    out = []
    for k in range(13):
        src = None
        for d, names in ((root / RUNS_REL / run, (f"mcmc_results_k{k:02d}.npz",)),
                         (root / GSYS_REL / seed, (f"mcmc_results_k{k:02d}.npz", f"global_fit_k{k:02d}.npz"))):
            for n in names:
                if (d / n).exists():
                    src = d / n
                    break
            if src:
                break
        if src is None:
            raise SystemExit(f"{member} k{k:02d}: no f_ml in {run} or its seed {seed}")
        if k in GATE_BINS and src.parent.name != run:
            raise SystemExit(f"{member} k{k:02d}: the data fit {run} must hold the gate bins (found only {src})")
        z = np.load(src, allow_pickle=True)
        out.append(dict(zip([str(x) for x in z["labels"]], np.asarray(z["f_ml"], float))))
    return out


def cmd_mock(a) -> int:
    from astropy.io import fits
    root = Path(a.root)
    S = SETS[a.set]
    lines = []
    with fits.open(root / COUNTS_REL) as h:
        shape, hdr0, extra = h[0].data.shape, h[0].header.copy(), [x.copy() for x in h[1:]]
    for m in S["members"]:
        cfg = json.loads((root / CFG_REL / f"{t2.MEMBERS[m][0]}.json").read_text())
        labels = cfg["labels"]
        if any(l in labels for l in t2.TEMPLATES.values()):
            raise SystemExit(f"{m}: the base config already carries an injected template")
        rows = mock_rows(labels, load_fml(root, m, cfg))
        cache = {}

        def plane(lab, k, cache=cache):
            if lab not in cache:
                cache[lab] = fits.getdata(root / TPL_REL / f"mu_{lab}_counts.fits")
            return cache[lab][k]
        cube = build_cube(rows, shape, plane)
        nneg = int((cube < 0).sum())
        cube = np.clip(cube, 0, None)
        out = root / mock_rel(m)
        out.parent.mkdir(parents=True, exist_ok=True)
        hdr = hdr0.copy()
        hdr["MOCKTYPE"] = S["mocktype"]
        hdr["NNEGCLIP"] = nneg
        fits.HDUList([fits.PrimaryHDU(cube.astype(np.float32), header=hdr), *[x.copy() for x in extra]]).writeto(out, overwrite=True)
        tp = out.with_suffix(".truth.txt")
        with open(tp, "w") as fh:
            fh.write(f"# k E_index halo_truth  (member {m}; injected truth 0; halo at the fig6 truth at k04-k06, else the data-fit f_ml)\n")
            fh.write("# labels: " + " ".join(labels) + "\n")
            for k, terms in enumerate(rows):
                fh.write(f"{k} {dict(terms)[HALO]:.8e}\n")
        md5 = hashlib.md5(out.read_bytes()).hexdigest()
        lines.append(f"{md5}  {out.relative_to(root).as_posix()}")
        print(f"{m}: wrote {out}  negative pixels clipped {nneg}  md5 {md5}")
    (root / S["md5"]).write_text("\n".join(lines) + "\n")
    print("md5 list", root / S["md5"])
    return 0


def power_mock_cube(rows, shape, plane, inj_plane, theta: float):
    """The zero-truth Asimov cube plus theta x the injected template plane in EVERY bin (the pipeline unit: coefficient = theta,
    the template carries its own spectrum). Returns the unclipped cube."""
    cube = build_cube(rows, shape, plane)
    for k in range(shape[0]):
        cube[k] += theta * np.asarray(inj_plane(k), dtype=np.float64)
    return cube


def cmd_power_mock(a) -> int:
    """Asimov mocks with the injected template present at theta (default 0.3), one per member and template. The halo and every other
    label are exactly as the zero-truth gate mocks (halo at the fig6 truth at k04-k06, else the data-fit f_ml)."""
    from astropy.io import fits
    root = Path(a.root)
    members, theta = parse_members(a.members, a.set), a.theta
    lines = []
    with fits.open(root / COUNTS_REL) as h:
        shape, hdr0, extra = h[0].data.shape, h[0].header.copy(), [x.copy() for x in h[1:]]
    for m in members:
        cfg = json.loads((root / CFG_REL / f"{t2.MEMBERS[m][0]}.json").read_text())
        labels = cfg["labels"]
        if any(l in labels for l in t2.TEMPLATES.values()):
            raise SystemExit(f"{m}: the base config already carries an injected template")
        rows = mock_rows(labels, load_fml(root, m, cfg))
        cache = {}

        def plane(lab, k, cache=cache):
            if lab not in cache:
                cache[lab] = fits.getdata(root / TPL_REL / f"mu_{lab}_counts.fits")
            return cache[lab][k]
        for t in TEMPLATES:
            ilab = t2.TEMPLATES[t]
            cube = power_mock_cube(rows, shape, plane, lambda k, ilab=ilab: plane(ilab, k), theta)
            nneg = int((cube < 0).sum())
            cube = np.clip(cube, 0, None)
            out = root / power_mock_rel(m, t)
            out.parent.mkdir(parents=True, exist_ok=True)
            hdr = hdr0.copy()
            hdr["MOCKTYPE"] = "asimov_iepw"
            hdr["INJTHETA"] = theta
            hdr["NNEGCLIP"] = nneg
            fits.HDUList([fits.PrimaryHDU(cube.astype(np.float32), header=hdr), *[x.copy() for x in extra]]).writeto(out, overwrite=True)
            with open(out.with_suffix(".truth.txt"), "w") as fh:
                fh.write(f"# k halo_truth injected_truth  (member {m}, template {ilab}; POWER mock, injected coefficient {theta:g} in every bin, "
                         "PROVISIONAL unit: coefficient = theta; halo at the fig6 truth at k04-k06, else the data-fit f_ml)\n")
                for k, terms in enumerate(rows):
                    fh.write(f"{k} {dict(terms)[HALO]:.8e} {theta:.8e}\n")
            md5 = hashlib.md5(out.read_bytes()).hexdigest()
            lines.append(f"{md5}  {out.relative_to(root).as_posix()}")
            print(f"{m} {t}: wrote {out}  injected {theta:g}  negative pixels clipped {nneg}  md5 {md5}")
    (root / SETS[a.set]["power_md5"]).write_text("\n".join(lines) + "\n")
    print("md5 list", root / SETS[a.set]["power_md5"])
    return 0


# ----------------------------------------------------------------------------- configs and manifests

def _with_mock(member: str, mock: Path | None = None):
    """Temporarily give ie_two_setups the mock path of this member (its own MEMBERS entry has none for the CHZ set)."""
    class _Ctx:
        def __enter__(self_):
            self_.old = t2.MEMBERS[member]
            h, n, _asim, _mock = self_.old
            t2.MEMBERS[member] = (h, n, None, (mock or mock_rel(member)).as_posix())

        def __exit__(self_, *exc):
            t2.MEMBERS[member] = self_.old
    return _Ctx()


def make(root: Path, member: str, tpl: str, kind: str, theta: float | None = None) -> tuple[str, dict]:
    """(run id, config). kind: gate | data | val. The seed is the member's own seed directory (all 13 bins), as its base config."""
    base = json.loads((root / CFG_REL / f"{t2.MEMBERS[member][0]}.json").read_text())
    run = {"gate": run_gate(member, tpl), "data": run_data(member, tpl), "power": run_power(member, tpl)}.get(kind) or run_val(member, theta)
    state = "asimov" if kind in ("gate", "power") else "hs"
    with _with_mock(member, power_mock_rel(member, tpl) if kind == "power" else None):
        cfg = t2.make_config(root, member, "H", tpl, state, run=run, theta=theta if kind == "val" else None)
    if cfg is None:
        raise SystemExit(f"no config for {run}")
    if "init_from_dir" in base:
        cfg["init_from_dir"] = base["init_from_dir"]
    if kind == "power":
        cfg["_comment"] = cfg["_comment"].replace("Asimov gate: sign-free injected on the mock, injected truth 0",
                                                  f"POWER test: sign-free injected on the Asimov mock with the injected template at {POWER_THETA:g} "
                                                  "(PROVISIONAL unit: coefficient = theta), all 13 bins")
    cfg["_comment"] = cfg["_comment"].replace("injected_electrons/the scope note", SETS[MEMBER_SET[member]]["readme"])
    return run, cfg


def cmd_configs(a) -> int:
    root = Path(a.root)
    cfgdir = root / CFG_REL
    S = SETS[a.set]
    rows = {"gate": [], "data": [], "val": []}
    for m in S["members"]:
        for t in TEMPLATES:
            for kind, bins in (("gate", GATE_BINS), ("data", t2.ALL_BINS)):
                run, cfg = make(root, m, t, kind)
                (cfgdir / f"{run}.json").write_text(json.dumps(cfg, indent=2) + "\n")
                rows[kind] += [f"{(CFG_REL / (run + '.json')).as_posix()}\t{k}\t{run}" for k in bins]
        if "val" not in S["kinds"]:
            continue
        for th in t2.VALID_THETAS:
            run, cfg = make(root, m, VALID_TEMPLATE, "val", theta=th)
            (cfgdir / f"{run}.json").write_text(json.dumps(cfg, indent=2) + "\n")
            rows["val"] += [f"{(CFG_REL / (run + '.json')).as_posix()}\t{k}\t{run}" for k in t2.VALID_BINS]
    heads = {"gate": "Asimov gate, k04-k06, sign-free injected, injected truth 0: read BEFORE any data task",
             "data": f"state hs, 13 bins, {S['who']} x L6 and M3 (stage 1 of the single-normalisation test)",
             "val": "direct fixed-theta validation of stage 2, L6, k01 k03 k05, theta 0 0.3 1. PROVISIONAL units: dry-run first"}
    for kind in S["kinds"]:
        tag = f"{S['tag']}_{kind}"
        man = root / "jobs" / f"r2_manifest_{tag}.tsv"
        man.write_text(f"# config\tbin\trun   ({heads[kind]}; written by ie_chz_constnorm.py, NOT submitted)\n" + "\n".join(rows[kind]) + "\n")
        print(f"wrote {len(rows[kind])} tasks -> {man}")
    return 0


def cmd_power_configs(a) -> int:
    """Configs and the manifest of the power test: members x templates x 13 bins, the sign-free co-fit on the injected-at-theta mocks."""
    root = Path(a.root)
    cfgdir = root / CFG_REL
    members = parse_members(a.members, a.set)
    rows = []
    for m in members:
        for t in TEMPLATES:
            run, cfg = make(root, m, t, "power")
            (cfgdir / f"{run}.json").write_text(json.dumps(cfg, indent=2) + "\n")
            rows += [f"{(CFG_REL / (run + '.json')).as_posix()}\t{k}\t{run}" for k in t2.ALL_BINS]
    man = root / SETS[a.set]["power_manifest"]
    man.write_text(f"# config\tbin\trun   (POWER test, Asimov mocks with the injected template at {POWER_THETA:g}, members {'+'.join(members)}, "
                   "13 bins, sign-free co-fit as the data tasks; written by ie_chz_constnorm.py, NOT submitted)\n" + "\n".join(rows) + "\n")
    print(f"wrote {len(rows)} tasks -> {man}")
    return 0


def _ours_extra(root: Path, m: str, runs: list[str]) -> list[str]:
    """Checks added for the ours set (24 Nov 2026), where nothing is checked on a login node: the data fit holds the gate bins (the mock
    builder needs them), every label of the member has its template (the mock builder sums them), and the configs written on the Mac
    were staged. Not applied to the CHZ set, so its check output is as on 17 and 21 Nov."""
    bad = []
    run = t2.MEMBERS[m][0]
    miss = [k for k in GATE_BINS if not (root / RUNS_REL / run / f"mcmc_results_k{k:02d}.npz").exists()]
    if miss:
        bad.append(f"data fit {run}: gate bins missing {miss}")
    try:
        labels = json.loads((root / CFG_REL / f"{run}.json").read_text())["labels"]
    except (OSError, KeyError, ValueError):
        labels = []
    for lab in labels:
        if not (root / TPL_REL / f"mu_{lab}_counts.fits").exists():
            bad.append(f"template {lab} (label of {m})")
    for r in runs:
        if not (root / CFG_REL / f"{r}.json").exists():
            bad.append(f"config {r}")
    return bad


def cmd_check(a) -> int:
    """Everything the submit script needs. Exit 1 listing what is missing. With --power: the power test's needs instead.
    --before-mocks: the mocks are not required (the first job runs this, then builds them)."""
    root = Path(a.root)
    S = SETS[a.set]
    extra = a.set != "chz"
    need_mocks = not getattr(a, "before_mocks", False)
    bad = []
    if getattr(a, "power", False):
        members = parse_members(a.members, a.set)
        pman = S["power_manifest"]
        for m in members:
            n = t2.MEMBERS[m][0]
            if not (root / CFG_REL / f"{n}.json").exists():
                bad.append(f"base config {n}")
            try:
                cfg = json.loads((root / CFG_REL / f"{n}.json").read_text())
                seed = root / GSYS_REL / Path(cfg["init_from_dir"]).name
                have = [k for k in range(13) if any((seed / f).exists() for f in (f"mcmc_results_k{k:02d}.npz", f"global_fit_k{k:02d}.npz"))]
                if len(have) != 13:
                    bad.append(f"seed {seed.name}: bins present {have}")
            except (OSError, KeyError, ValueError):
                bad.append(f"seed of {m}")
            for t in TEMPLATES:
                if need_mocks and not (root / power_mock_rel(m, t)).exists():
                    bad.append(f"mock {power_mock_rel(m, t)} (built by the first job)")
                if not (root / CFG_REL / f"{run_power(m, t)}.json").exists():
                    bad.append(f"config {run_power(m, t)}")
            if extra:
                bad += _ours_extra(root, m, [])
        for tpl in t2.TEMPLATES.values():
            if not (root / TPL_REL / f"mu_{tpl}_counts.fits").exists():
                bad.append(f"template {tpl}")
        if not (root / pman).exists():
            bad.append(f"manifest {pman.name}")
        else:
            want = 13 * len(TEMPLATES) * len(members)
            got = len([l for l in (root / pman).read_text().splitlines() if l and not l.startswith("#")])
            if got != want:
                bad.append(f"manifest {pman.name} holds {got} tasks, the members {'+'.join(members)} need {want}: rerun power-configs")
        print("MISSING:\n  " + "\n  ".join(bad) if bad else "all present")
        return 1 if bad else 0
    for m in S["members"]:
        for n in t2.MEMBERS[m][:2]:
            if not (root / CFG_REL / f"{n}.json").exists():
                bad.append(f"base config {n}")
        try:
            cfg = json.loads((root / CFG_REL / f"{t2.MEMBERS[m][0]}.json").read_text())
            seed = root / GSYS_REL / Path(cfg["init_from_dir"]).name
            have = [k for k in range(13) if any((seed / f).exists() for f in (f"mcmc_results_k{k:02d}.npz", f"global_fit_k{k:02d}.npz"))]
            if len(have) != 13:
                bad.append(f"seed {seed.name}: bins present {have}")
        except (OSError, KeyError, ValueError):
            bad.append(f"seed of {m}")
        if need_mocks and not (root / mock_rel(m)).exists():
            bad.append(f"mock {mock_rel(m)} (built by the first job)")
        if extra:
            bad += _ours_extra(root, m, [f(m, t) for t in TEMPLATES for f in (run_gate, run_data)])
    for tpl in t2.TEMPLATES.values():
        if not (root / TPL_REL / f"mu_{tpl}_counts.fits").exists():
            bad.append(f"template {tpl}")
    for tag in S["kinds"]:
        if not (root / "jobs" / f"r2_manifest_{S['tag']}_{tag}.tsv").exists():
            bad.append(f"manifest {tag}")
    print("MISSING:\n  " + "\n  ".join(bad) if bad else "all present")
    return 1 if bad else 0


# ----------------------------------------------------------------------------- gate check inside a scheduler job (exit 100 gating)

_TASK_RE = re.compile(r"task \d+: (\S+)\s+bin k=(\d+)")                 # the same patterns as ie_chz_constnorm_read.py (halo_spectrum.log_n_tau)
_TAU_RE = re.compile(r"autocorr status: ([^\n(]*?)\s*\(min N/tau=([-+0-9.eE]+|nan|inf)\)")


def n_tau_from_job_logs(log_dir: Path, prefix: str) -> dict[tuple[str, int], float]:
    """(run, bin) -> the sampler's last reported min N/tau, from the task logs whose name starts with prefix (logs/<name>.o<jid>.)."""
    out: dict[tuple[str, int], float] = {}
    if not Path(log_dir).is_dir():
        return out
    for p in sorted(Path(log_dir).iterdir()):
        if not (p.is_file() and p.name.startswith(prefix)):
            continue
        text = p.read_text(errors="ignore")
        m = _TASK_RE.search(text[:4000])
        taus = _TAU_RE.findall(text)
        if not m or not taus:
            continue
        try:
            out[(m.group(1), int(m.group(2)))] = float(taus[-1][1])
        except ValueError:
            continue
    return out


def gate_check_rows(root: Path, set_: str, ntau: dict) -> list[dict]:
    """The gate rule of ie_chz_constnorm_read.py gate (README): per member, template and bin k04-k06, the halo p16..p84 band holds the
    fig6 truth, the injected p16..p84 band holds 0, and N/tau >= 50. A missing chain, label or log is a FAIL, never a skip."""
    rows = []
    for m in SETS[set_]["members"]:
        for t in TEMPLATES:
            run, inj = run_gate(m, t), t2.TEMPLATES[t]
            for k in GATE_BINS:
                why = []
                p = root / RUNS_REL / run / f"mcmc_results_k{k:02d}.npz"
                if not p.exists():
                    why.append("chain missing")
                else:
                    z = np.load(p, allow_pickle=True)
                    labels = [str(x) for x in np.atleast_1d(z["labels"]).tolist()]
                    for name, lab, truth in (("halo", HALO, TRUTH[k]), ("injected", inj, 0.0)):
                        if lab not in labels:
                            why.append(f"label {lab} not in the chain")
                            continue
                        i = labels.index(lab)
                        lo, hi = float(np.atleast_1d(z["f_p16"])[i]), float(np.atleast_1d(z["f_p84"])[i])
                        if not (lo <= truth <= hi):
                            why.append(f"{name} truth {truth:g} outside p16..p84 [{lo:.4g}, {hi:.4g}]")
                nt = ntau.get((run, k))
                if nt is None:
                    why.append("N/tau not found in the logs")
                elif not (nt >= MIN_N_TAU):
                    why.append(f"N/tau {nt} < {MIN_N_TAU:g}")
                rows.append(dict(run=run, k=k, n_tau=nt, ok=not why, why=why))
    return rows


def cmd_gate_check(a) -> int:
    """Run inside a scheduler job held on the gate array. Exit 0 on PASS, GATE_CHECK_FAIL (100) on FAIL, so that SGE puts this job in
    error state and the data and power arrays held on it never start. A person still reads the gate with the reader before any result."""
    root = Path(a.root)
    prefix = f"{a.job_name or GATE_JOB_NAME[a.set]}.o{a.jid}." if a.jid else f"{a.job_name or GATE_JOB_NAME[a.set]}.o"
    rows = gate_check_rows(root, a.set, n_tau_from_job_logs(root / a.logs, prefix))
    for r in rows:
        print(f"{r['run']:32s} k{r['k']:02d} N/tau {r['n_tau']} | " + ("PASS" if r["ok"] else "FAIL: " + "; ".join(r["why"])))
    ok = bool(rows) and all(r["ok"] for r in rows)
    print(f"GATE CHECK {'PASS' if ok else 'FAIL'} ({len(rows)} tasks, logs {root / a.logs}/{prefix}*)")
    return 0 if ok else GATE_CHECK_FAIL


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="mini repo root")
    ap.add_argument("--set", default="chz", choices=tuple(SETS), help="member set: chz (default, the 17 Nov run) or ours (24 Nov, our bubbles)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("mock", "configs"):
        sub.add_parser(c)
    ck = sub.add_parser("check")
    ck.add_argument("--power", action="store_true", help="check the power test instead of the gate, data and validation runs")
    ck.add_argument("--before-mocks", action="store_true", help="do not require the mocks (the first job checks, then builds them)")
    for c in ("power-mock", "power-configs", "check"):
        p = sub.choices[c] if c == "check" else sub.add_parser(c)
        p.add_argument("--members", default=None, help="fig6_chz (default), or fig6_chz+sa50r12_chz (comma or plus separated); "
                                                       "with --set ours: fig6_ours+sa50r12_ours (default, both)")
        if c == "power-mock":
            p.add_argument("--theta", type=float, default=POWER_THETA, help="injected coefficient in every bin (default 0.3)")
    gc = sub.add_parser("gate-check", help="inside a job held on the gate array: exit 0 on PASS, 100 on FAIL")
    gc.add_argument("--jid", default=None, help="job id of the gate array (its task logs are logs/<name>.o<jid>.<task>)")
    gc.add_argument("--job-name", default=None, help="qsub -N of the gate array (default ie_chz_gate or ie_ours_gate)")
    gc.add_argument("--logs", default="logs", help="log folder, relative to --root")
    a = ap.parse_args(argv)
    return {"mock": cmd_mock, "configs": cmd_configs, "check": cmd_check, "power-mock": cmd_power_mock,
            "power-configs": cmd_power_configs, "gate-check": cmd_gate_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
