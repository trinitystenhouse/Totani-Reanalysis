#!/usr/bin/env python3
"""Readers for the CHZ single-normalisation run: the Asimov gate and the stage-2 constant-theta test.

Written 17 Nov 2026. Design, reading rule and run book: injected_electrons/CHZ_CONSTNORM_README.md.
Written and tested on synthetic chains only. NO real result had been read when this was written. Statistical only, template-level,
semi-analytic templates, parametric radiation field, D0 raised for the 6 kpc case. 2 Delta lnL is a diagnostic, never a
significance, and the wording is consistency, not detection.

    gate      12 gate chains (r2_iec_<M>_H_<T>_asimov, k04-k06): halo and injected coefficient against the Asimov truth, N/tau.
              Exit 0 on PASS, 2 on FAIL (any missing chain or log counts as FAIL).
    stage2    52 data chains (r2_iec_<M>_H_<T>_hs, k00-k12): per-bin surfaces in (injected, halo), one theta across the 13 bins,
              theta_best on [0, 8], 2 Delta lnL(theta) at 0, 0.1, 0.3, 1 and on a fine grid, and the README reading rule.
    pull-list the chain files a manifest names (for rsync --files-from), nothing else is pulled.
    md5log    md5 and source path of every pulled file (appended to a log).

Our bubbles (added 24 Nov 2026, OURS_CONSTNORM_README.md): the same reader reads the mirror run on fig6_ours and sa50r12_ours with
--members fig6_ours+sa50r12_ours (gate and stage2) and the same flags (--units-confirmed --skip-bins 12). With only our-bubble members
the default files are OURS_CONSTNORM_GATE.json, OURS_CONSTNORM_STAGE2.json and OURS_CONSTNORM_POWER.json. Without --members everything is
as before: the CHZ members and the CHZ_CONSTNORM_* files.

The per-bin surfaces, the Gaussian or KDE rule and the Gaussian continuation of NOTES 37 are the ones of
robustness/spectral_joint/spectral_joint.py (Surface, decide_methods), imported, not re-implemented.

Unit conversion (PROVISIONAL). theta (1e52 erg) = injected fit coefficient / COEF_PER_THETA, with COEF_PER_THETA = 1.0 because the
template carries its own emitted spectrum (SCOPE_two_setups Sec. 1). Not confirmed: the README's dry-run unit check (the
component_bounds of the validation configs, then one task's lnL against the deterministic hardic_coherent fit) has to be done.
Until then every stage-2 output is stamped PROVISIONAL. Pass --units-confirmed and --coef-per-theta only after that check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROB = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROB / "spectral_joint"))
import ie_chz_constnorm as cc  # noqa: E402
import ie_two_setups as t2  # noqa: E402
import spectral_joint as SJ  # noqa: E402   (its import adds robustness/common and systematics to sys.path)
import posterior_covariance as PC  # noqa: E402
import rpaths as RP  # noqa: E402

HALO = cc.HALO
MEMBERS = cc.MEMBERS
TEMPLATES = cc.TEMPLATES
TRUTH = cc.TRUTH
GATE_BINS = cc.GATE_BINS
ALL_BINS = t2.ALL_BINS
MIN_N_TAU = 50.0
COEF_PER_THETA = 1.0                      # PROVISIONAL, see the module docstring
THETA_MAX = 8.0                           # theta_best is searched on [0, 8] (1e52 erg)
GRID = np.round(np.arange(0.0, THETA_MAX + 1e-9, 0.005), 6)
FINE_REPORT = np.round(np.arange(0.0, THETA_MAX + 1e-9, 0.05), 6)
NAMED = (0.0, 0.1, 0.3, 1.0)              # the first-version grid (1e52 erg)
THETA_BEST_MAX = 0.05                     # reading rule 1
NOISE_FLOOR = 2.0                         # reading rule 2 floor
INTERVAL_DROP = 1.0                       # interval: 2 Delta lnL within 1 of its maximum (the 68 per cent profile-likelihood interval)
POWER_THETA = cc.POWER_THETA              # injected truth of the power test (0.3)
POWER_RULE = ("PROPOSED 21 Nov 2026, for the authors to confirm before any power result is read. A cell passes (the pipeline would have seen a "
              "population injected at theta = 0.3) only if both hold: (1) the interval of theta with 2 lnL within 1 of its maximum (0.005 grid) "
              "contains 0.3, and (2) 2 [lnL(theta_best) - lnL(theta = 0)] exceeds max(2, validation noise), the reading floor of the data rule. "
              "The power test passes only if every cell passes.")
CAVEAT = ("statistical only, template-level, semi-analytic templates, parametric radiation field, D0 raised for the 6 kpc case. "
          "2 Delta lnL is a diagnostic, never a significance. Consistency, not detection.")
PROVISIONAL = ("PROVISIONAL: the unit of the pixelwise coefficient against theta is not confirmed (README, dry-run unit check). "
               "theta = coefficient / COEF_PER_THETA with COEF_PER_THETA = 1 is an assumption.")

_TASK_RE = re.compile(r"task \d+: (\S+)\s+bin k=(\d+)")                 # as robustness/common/halo_spectrum.py log_n_tau
_TAU_RE = re.compile(r"autocorr status: ([^\n(]*?)\s*\(min N/tau=([-+0-9.eE]+|nan|inf)\)")


def file_prefix(members) -> str | None:
    """'CHZ' when every member read is a CHZ-set member (the default files of the 17 Nov run), 'OURS' when every one is an
    our-bubble member, None for a mixture."""
    if members and all(m in cc.MEMBERS for m in members):
        return "CHZ"
    if members and all(m in cc.OURS_MEMBERS for m in members):
        return "OURS"
    return None


def default_file(kind: str, members) -> Path:
    """kind GATE, STAGE2 or POWER: <prefix>_CONSTNORM_<kind>.json beside this script. A mixture of the two sets has no default file,
    so that it can never overwrite the file of one set."""
    pre = file_prefix(members)
    if pre is None:
        raise SystemExit(f"members {'+'.join(members)} mix the CHZ and our-bubble sets: give --out (and --gate-json) explicitly")
    return HERE / f"{pre}_CONSTNORM_{kind}.json"


def run_gate(m: str, t: str) -> str:
    return cc.run_gate(m, t)


def run_data(m: str, t: str) -> str:
    return cc.run_data(m, t)


def inj_label(t: str) -> str:
    return t2.TEMPLATES[t]


def chain_path(cache: Path, run: str, k: int) -> Path:
    return cache / run / f"mcmc_results_k{k:02d}.npz"


def log_dirs(cache: Path) -> list[Path]:
    return [cache / "_logs", cache / "logs"]


def n_tau_from_logs(dirs, run: str) -> dict[int, float]:
    """N/tau per bin from the cluster logs (newest first), the sampler's own number, as halo_spectrum.log_n_tau."""
    logs = []
    for d in dirs:
        if Path(d).is_dir():
            logs.extend(p for p in Path(d).iterdir() if p.is_file())
    out: dict[int, float] = {}
    for p in sorted(logs, key=lambda q: q.stat().st_mtime, reverse=True):
        try:
            head = p.read_text(errors="ignore")
        except OSError:
            continue
        m = _TASK_RE.search(head[:4000])
        if not m or m.group(1) != run:
            continue
        k = int(m.group(2))
        taus = _TAU_RE.findall(head)
        if k in out or not taus:
            continue
        try:
            out[k] = float(taus[-1][1])
        except ValueError:
            continue
    return out


def _md5(p: Path) -> str:
    return SJ._md5(p)


# ============================================================================== gate

def gate_row(cache: Path, run: str, k: int, inj: str, ntau: dict) -> dict:
    """One gate task. Pass rule (README, scope G1, precedent bubble_interior.cmd_gate): the halo p16..p84 band holds its Asimov truth,
    the injected p16..p84 band holds 0, N/tau >= 50. A missing chain or log is a FAIL, never a skip."""
    row = dict(run=run, k=k, truth_halo=TRUTH[k], truth_injected=0.0, halo=None, injected=None, n_tau=ntau.get(k), pass_=False, why=[])
    p = chain_path(cache, run, k)
    if not p.exists():
        row["why"].append(f"chain missing: {p}")
        return row
    z = np.load(p, allow_pickle=True)
    labels = [str(x) for x in np.atleast_1d(z["labels"]).tolist()]
    for name, lab in (("halo", HALO), ("injected", inj)):
        if lab not in labels:
            row["why"].append(f"label {lab} not in the chain")
            continue
        i = labels.index(lab)
        row[name] = [float(np.atleast_1d(z[f"f_p{q}"])[i]) for q in ("16", "50", "84")]
    row["md5"], row["source"] = _md5(p), str(p)
    h, x = row["halo"], row["injected"]
    if h is not None and not (h[0] <= TRUTH[k] <= h[2]):
        row["why"].append("halo truth outside p16..p84")
    if x is not None and not (x[0] <= 0.0 <= x[2]):
        row["why"].append("injected 0 outside p16..p84")
    if row["n_tau"] is None:
        row["why"].append("N/tau not found in the logs")
    elif not (row["n_tau"] >= MIN_N_TAU):
        row["why"].append(f"N/tau {row['n_tau']} < {MIN_N_TAU:g}")
    row["pass_"] = not row["why"]
    return row


def cmd_gate(a) -> int:
    cache = Path(a.cache)
    cells, ok = {}, True
    members = cc.parse_members(a.members) if a.members else MEMBERS
    if a.out is None:
        a.out = str(default_file("GATE", members))
    for m in members:
        for t in TEMPLATES:
            run = run_gate(m, t)
            nt = n_tau_from_logs(log_dirs(cache), run)
            rows = [gate_row(cache, run, k, inj_label(t), nt) for k in GATE_BINS]
            cells[f"{m}_{t}"] = dict(run=run, bins=rows, **{"pass": all(r["pass_"] for r in rows)})
            ok &= cells[f"{m}_{t}"]["pass"]
    res = dict(schema="ie_chz_gate/1", caveat=CAVEAT, rule="halo and injected p16..p84 bands hold the Asimov truth (halo fig6 truth, injected 0), "
               "N/tau >= 50, k04-k06", cells=cells, **{"pass": bool(ok)})
    Path(a.out).write_text(json.dumps(SJ._clean(res), indent=1) + "\n")
    for key, c in cells.items():
        for r in c["bins"]:
            h = "-" if r["halo"] is None else f"{r['halo'][1]:.4g} [{r['halo'][0]:.4g}, {r['halo'][2]:.4g}]"
            x = "-" if r["injected"] is None else f"{r['injected'][1]:.4g} [{r['injected'][0]:.4g}, {r['injected'][2]:.4g}]"
            print(f"{key:14s} k{r['k']:02d} halo {h} truth {r['truth_halo']:.5g} | injected {x} truth 0 | N/tau {r['n_tau']} | "
                  f"{'PASS' if r['pass_'] else 'FAIL: ' + '; '.join(r['why'])}")
    print("GATE " + ("PASS" if ok else "FAIL") + f"  ({a.out})")
    return 0 if ok else 2


# ============================================================================== stage 2

def load_cell_surfaces(cache: Path, run: str, inj: str, coef_per_theta: float, bins=ALL_BINS):
    """Per-bin surfaces in (theta, halo coefficient), the chains of one run. Burn-in and flattening as spectral_joint.load_surfaces
    (PC.detect_burnin on the logprob trace). The injected column is divided by coef_per_theta, the halo stays in fit-coefficient units
    (profiled out, so its unit is irrelevant)."""
    ntau = n_tau_from_logs(log_dirs(cache), run)
    out = [None] * SJ.N_BINS
    for k in bins:
        p = chain_path(cache, run, k)
        if not p.exists():
            raise FileNotFoundError(f"{p} missing")
        z = np.load(p, allow_pickle=True)
        labels = [str(x) for x in np.atleast_1d(z["labels"]).tolist()]
        cols = [labels.index(inj), labels.index(HALO)]
        chain = np.asarray(z["chain"], float)[:, :, cols]
        lp = np.asarray(z["logprob"], float)
        n_discard, bdiag = PC.detect_burnin(lp)
        flat = chain[n_discard:].reshape(-1, 2).copy()
        flat[:, 0] /= coef_per_theta
        meta = dict(n_discard=int(n_discard), n_steps=int(chain.shape[0]), source=str(p), md5=_md5(p), n_tau=ntau.get(k), burnin=bdiag)
        out[k] = SJ.Surface(flat, k, float(z["Ectr_mev"]) / 1e3, ("theta", "h"), meta)
    return out


def lnl_matrix(surfs, methods: dict, theta) -> tuple[np.ndarray, np.ndarray]:
    """(per-bin lnL relative to each bin's own peak with the halo profiled, the maximising halo), shape (bins, len(theta))."""
    th = np.atleast_1d(np.asarray(theta, float))
    idx = [k for k, s in enumerate(surfs) if s is not None]
    L, H = np.empty((len(idx), th.size)), np.empty((len(idx), th.size))
    for j, k in enumerate(idx):
        L[j], H[j] = surfs[k].prof(methods[k], th)
    return L, H


def theta_best_of(surfs, methods: dict) -> float:
    """theta_best on [0, THETA_MAX]: the grid maximum of the summed profile, refined inside its neighbouring grid points."""
    from scipy.optimize import minimize_scalar
    L, _ = lnl_matrix(surfs, methods, GRID)
    tot = L.sum(axis=0)
    i = int(np.argmax(tot))
    lo, hi = GRID[max(i - 1, 0)], GRID[min(i + 1, len(GRID) - 1)]
    if hi <= lo:
        return float(GRID[i])
    r = minimize_scalar(lambda x: -float(lnl_matrix(surfs, methods, [x])[0].sum()), bounds=(lo, hi), method="bounded",
                        options=dict(xatol=1e-7))
    return float(r.x) if -r.fun >= tot[i] - 1e-12 else float(GRID[i])


def stage2_cell(surfs, noise: float | None = None) -> dict:
    """One (member, template): Gaussian or KDE per bin by the SCOPE rule (spectral_joint.decide_methods), theta_best, 2 Delta lnL(theta)
    relative to theta = 0, and the reading rule. noise: the validation noise, None = not yet measured (the floor alone, flagged)."""
    idx = [k for k, s in enumerate(surfs) if s is not None]

    def fitter(methods):
        tb = theta_best_of(surfs, methods)
        _, H = lnl_matrix(surfs, methods, [tb])
        return {k: np.array([tb, float(H[j, 0])]) for j, k in enumerate(idx)}

    methods, acc = SJ.decide_methods(surfs, fitter)
    tb = theta_best_of(surfs, methods)
    L0 = lnl_matrix(surfs, methods, [0.0])[0].sum()

    def two_d(th):
        return 2.0 * (lnl_matrix(surfs, methods, np.atleast_1d(th))[0].sum(axis=0) - L0)

    named = {f"{t:g}": float(two_d([t])[0]) for t in NAMED}
    fine = two_d(FINE_REPORT)
    d_best = float(two_d([tb])[0])
    floor_used = noise is None
    thr = max(NOISE_FLOOR, noise if noise is not None else 0.0)
    c1 = tb <= THETA_BEST_MAX
    c2 = named["1"] < -thr
    tot = two_d(GRID)                                   # 2 Delta lnL against theta = 0 on the 0.005 grid
    inside = GRID[tot >= tot.max() - INTERVAL_DROP]     # theta whose 2 lnL is within 1 of the maximum (a diagnostic interval, not a significance)
    return dict(theta_best=tb, theta_best_e52_erg=tb, two_dlnl_at_theta_best=d_best, two_dlnl=named,
                interval68=[float(inside.min()), float(inside.max())],
                fine_grid=dict(theta=FINE_REPORT.tolist(), two_dlnl=fine.tolist()),
                methods={f"k{k:02d}": methods[k] for k in idx},
                acceptance=dict(converged=acc["converged"], iterations=acc["iterations"], tolerance=acc["tolerance"],
                                diff_gauss_minus_kde={f"k{k:02d}": acc["per_bin"][k]["diff"] for k in idx},
                                kde_branch={f"k{k:02d}": acc["per_bin"][k]["kde_branch"] for k in idx}),
                n_tau={f"k{k:02d}": surfs[k].meta.get("n_tau") for k in idx},
                n_tau_ok=bool(all((surfs[k].meta.get("n_tau") or 0) >= MIN_N_TAU for k in idx)),
                reading=dict(rule1_theta_best_le_0p05=bool(c1), rule2_threshold=-thr, rule2_noise_floor_only=bool(floor_used),
                             rule2_two_dlnl_theta1_below_threshold=bool(c2), disfavoured=bool(c1 and c2),
                             wording="disfavoured only if both hold, consistency not detection"))


def power_reading(cell: dict, theta_inj: float = POWER_THETA, noise: float | None = None) -> dict:
    """The PROPOSED power pass rule on one stage-2 cell (POWER_RULE). Wording: the pipeline recovers, or does not recover, the injected
    population. Never a significance."""
    lo, hi = cell["interval68"]
    thr = max(NOISE_FLOOR, noise if noise is not None else 0.0)
    contains = bool(lo <= theta_inj <= hi)
    seen = bool(cell["two_dlnl_at_theta_best"] > thr)
    return dict(theta_inj=theta_inj, theta_best=cell["theta_best"], interval68=[lo, hi], interval_contains_injected=contains,
                two_dlnl_best_vs_0=cell["two_dlnl_at_theta_best"], seen_threshold=thr, seen_floor_only=noise is None,
                population_would_have_been_seen=seen, **{"pass": bool(contains and seen)})


def gate_cell_ok(gate_json: Path, key: str) -> tuple[bool, str]:
    if not gate_json.exists():
        return False, f"gate file {gate_json} missing"
    g = json.loads(gate_json.read_text())
    c = g.get("cells", {}).get(key)
    if c is None:
        return False, f"cell {key} not in the gate file"
    return bool(c.get("pass")), ("gate passed" if c.get("pass") else "gate FAILED")


def cmd_stage2(a) -> int:
    cache = Path(a.cache)
    cells, refused = {}, []
    power = bool(a.power)
    members = cc.parse_members(a.members) if (power or a.members) else MEMBERS
    runner = cc.run_power if power else run_data
    if a.out is None:
        a.out = str(default_file("POWER" if power else "STAGE2", members))
    if a.gate_json is None:
        a.gate_json = str(default_file("GATE", members))
    for m in members:
        for t in TEMPLATES:
            key = f"{m}_{t}"
            if a.no_gate_check:
                gnote = "UNGATED (--no-gate-check)"
            else:
                ok, gnote = gate_cell_ok(Path(a.gate_json), key)
                if not ok:
                    refused.append(f"{key}: {gnote}, cell not read (README: a cell whose gate fails is not read)")
                    continue
            surfs = load_cell_surfaces(cache, runner(m, t), inj_label(t), a.coef_per_theta,
                                       bins=[k for k in ALL_BINS if k not in set(a.skip_bins)])
            r = stage2_cell(surfs, a.noise)
            r.update(run=runner(m, t), gate=gnote, md5={f"k{k:02d}": s.meta["md5"] for k, s in enumerate(surfs) if s is not None})
            if power:
                r["power"] = power_reading(r, POWER_THETA, a.noise)
                r["power"]["n_tau_ok"] = r["n_tau_ok"]
                r["power"]["pass"] = bool(r["power"]["pass"] and r["n_tau_ok"])
            cells[key] = r
    res = dict(schema="ie_chz_power/1" if power else "ie_chz_stage2/1", caveat=CAVEAT, coef_per_theta=a.coef_per_theta,
               units_confirmed=bool(a.units_confirmed), status=("units confirmed" if a.units_confirmed else PROVISIONAL),
               validation_noise=a.noise, refused=refused, cells=cells,
               skip_bins=list(a.skip_bins), skip_bins_reason=("bins whose injected template has zero expected counts carry no information on theta; leaving them out equals including a flat likelihood" if a.skip_bins else None))
    if power:
        res.update(power_rule=POWER_RULE, injected_theta=POWER_THETA, power_pass=bool(cells) and not refused and all(c["power"]["pass"] for c in cells.values()),
                   power_note="Asimov mocks are noiseless, so this tests the pipeline (template, per-bin co-fit, stage 2, halo degeneracy) at its best case. "
                              "It cannot test the physical unit of theta, which stays PROVISIONAL until the dry-run unit check.")
    Path(a.out).write_text(json.dumps(SJ._clean(res), indent=1) + "\n")
    print(res["status"])
    print(CAVEAT)
    if power:
        print(POWER_RULE)
    for key, r in cells.items():
        d = r["two_dlnl"]
        print(f"{key:14s} theta_best {r['theta_best']:.4f} (x1e52 erg) | 2dlnL(0.1) {d['0.1']:.2f} (0.3) {d['0.3']:.2f} (1) {d['1']:.2f} | "
              f"rule1 {r['reading']['rule1_theta_best_le_0p05']} rule2 {r['reading']['rule2_two_dlnl_theta1_below_threshold']} | "
              f"N/tau ok {r['n_tau_ok']} | {r['gate']}")
        if power:
            p = r["power"]
            print(f"{'':14s} POWER theta_inj {p['theta_inj']:g} interval68 [{p['interval68'][0]:.3f}, {p['interval68'][1]:.3f}] "
                  f"contains {p['interval_contains_injected']} | 2dlnL(best vs 0) {p['two_dlnl_best_vs_0']:.2f} > {p['seen_threshold']:g}: "
                  f"{p['population_would_have_been_seen']} | {'PASS' if p['pass'] else 'FAIL'}")
    for s in refused:
        print("REFUSED " + s)
    if power:
        print("POWER " + ("PASS" if res["power_pass"] else "FAIL") + " (PROPOSED rule)")
    print(f"-> {a.out}")
    if refused:
        return 2
    return 3 if power and not res["power_pass"] else 0


# ============================================================================== pull helpers

def manifest_files(manifest: Path) -> list[str]:
    out = []
    for line in manifest.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        _cfg, k, run = line.split("\t")[:3]
        out.append(f"{run}/mcmc_results_k{int(k):02d}.npz")
    return out


def cmd_pull_list(a) -> int:
    files = []
    for mf in a.manifest:
        files += manifest_files(Path(mf))
    Path(a.out).write_text("\n".join(files) + "\n")
    print(f"{len(files)} files named in {len(a.manifest)} manifest(s) -> {a.out}")
    return 0


def cmd_md5log(a) -> int:
    cache = Path(a.cache)
    lines, miss = [], []
    for rel in Path(a.files_from).read_text().split():
        p = cache / rel
        if p.exists():
            lines.append(f"{_md5(p)}  {rel}  <- {a.source}/{rel}")
        else:
            miss.append(rel)
    with open(a.log, "a") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"{len(lines)} logged to {a.log}, {len(miss)} missing" + ("" if not miss else ": " + ", ".join(miss[:5])))
    return 1 if miss else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate")
    s = sub.add_parser("stage2")
    for p in (g, s):
        p.add_argument("--cache", default=str(RP.CACHE), help="local chain cache (default R2_CACHE or halo-excess/r2/r2cache)")
    g.add_argument("--out", default=None, help="default CHZ_CONSTNORM_GATE.json, or OURS_CONSTNORM_GATE.json for our-bubble members")
    g.add_argument("--members", default=None, help="members to read, fig6_ours+sa50r12_ours style (default: the two CHZ members)")
    s.add_argument("--out", default=None, help="default CHZ_CONSTNORM_STAGE2.json, or CHZ_CONSTNORM_POWER.json with --power")
    s.add_argument("--power", action="store_true", help="read the power-test runs (r2_iec_<M>_H_<T>_pw, injected truth 0.3) and apply the PROPOSED power rule")
    s.add_argument("--members", default=None, help="members to read, fig6_chz+sa50r12_chz or fig6_ours+sa50r12_ours style "
                                                   "(default: both CHZ members for the data, fig6_chz for --power)")
    s.add_argument("--gate-json", default=None, help="default CHZ_CONSTNORM_GATE.json, or OURS_CONSTNORM_GATE.json for our-bubble members")
    s.add_argument("--no-gate-check", action="store_true", help="read cells without a passed gate (stamped UNGATED)")
    s.add_argument("--noise", type=float, default=None, help="validation noise (largest |stage 2 minus direct| in V), floor 2 applies")
    s.add_argument("--coef-per-theta", type=float, default=COEF_PER_THETA)
    s.add_argument("--units-confirmed", action="store_true", help="only after the README dry-run unit check")
    s.add_argument("--skip-bins", type=int, nargs="*", default=[], help="energy bins left out of the theta sum (22 Nov 2026: k12, where both injected templates have zero expected counts, so the likelihood does not depend on theta and the chain is unconstrained). Recorded in the output.")
    pl = sub.add_parser("pull-list")
    pl.add_argument("--manifest", nargs="+", required=True)
    pl.add_argument("--out", required=True)
    m5 = sub.add_parser("md5log")
    m5.add_argument("--cache", default=str(RP.CACHE))
    m5.add_argument("--files-from", required=True)
    m5.add_argument("--log", required=True)
    m5.add_argument("--source", default="cluster:Scratch/cluster_run_tree/Totani_reanalysis/mcmc/pixelwise_r2")
    a = ap.parse_args(argv)
    return {"gate": cmd_gate, "stage2": cmd_stage2, "pull-list": cmd_pull_list, "md5log": cmd_md5log}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
