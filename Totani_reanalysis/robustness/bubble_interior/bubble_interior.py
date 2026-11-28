#!/usr/bin/env python3
"""Bubble-interior component on top of the spherical halo (the scope note, 5 Nov 2026).
  configs   (mini repo root on the cluster, or --root) -> Totani_reanalysis/mcmc/configs/r2_bint_*.json and jobs/r2_manifest_BINT.tsv
  gate      Asimov gate per variant -> bubble_interior/gate.json
  report    after the gate -> bubble_interior/BINT_report.json
Statistical only, template-level."""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
CFG_REL = Path("Totani_reanalysis/mcmc/configs")
RUNS_REL = Path("Totani_reanalysis/mcmc/pixelwise_r2")
MOCK_REL = Path("fermi_data/totani/processed/mock_r2/asimov_fig6_counts.fits")
HALO = "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf"
VARIANTS = {"fbflat": "fb_flat", "chzflatE": "chz_flat_44c35636_psf"}
BASE = {"halo": "r2_mask_default", "nohalo": "r2_fig4_edep", "asimov": "r2_mask_default",
        # 5 Nov 2026 extension: the spherical halo with a FREE radial profile (A4 psi shells, published mask as in A4)
        "psi_halo": "r2_psi_data", "psi_asimov": "r2_psi_asimov"}
PSI_PIECES = ["nfw_rho2split_psi00_20_psf", "nfw_rho2split_psi20_30_psf", "nfw_rho2split_psi30_45_psf",
              "nfw_rho2split_psi45_180_psf"]
ALL = tuple(range(13))
GATE_BINS = (4, 5, 6)
TRUTH = {4: 0.35339, 5: 0.39684, 6: 0.30031}
MIN_N_TAU = 50.0


def run_name(v, state):
    return f"r2_bint_{v}_{state}"


def make_config(root: Path, v: str, state: str) -> dict:
    cfg = copy.deepcopy(json.loads((root / CFG_REL / f"{BASE[state]}.json").read_text()))
    lab = VARIANTS[v]
    cfg["labels"] = list(cfg["labels"]) + [lab]
    cfg["negative_keys"] = list(cfg.get("negative_keys", [])) + [lab]
    run = run_name(v, state)
    cfg.update({"_comment": (f"Bubble-interior test (robustness/bubble_interior/the scope note, 5 Nov 2026): {BASE[state]} plus "
                             f"{lab} (free, either sign). {'Asimov gate on the published fig6 mock.' if state == 'asimov' else ''}"),
                "name": f"pixelwise_{run}", "mcmc_dir": f"../pixelwise_r2/{run}", "init_from_dir": f"../pixelwise_r2/{BASE[state]}"})
    if state == "asimov":
        cfg["counts"] = f"../../../{MOCK_REL.as_posix()}"
    # psi_asimov keeps its base config's counts (the same published fig6 Asimov mock)
    return cfg


def cmd_configs(a):
    lines = []
    for v in VARIANTS:
        for state in ("asimov", "halo", "nohalo"):
            cfg = make_config(a.root, v, state)
            run = run_name(v, state)
            (a.root / CFG_REL / f"{run}.json").write_text(json.dumps(cfg, indent=2) + "\n")
            for k in (GATE_BINS if state == "asimov" else ALL):
                lines.append(f"{(CFG_REL / (run + '.json')).as_posix()}\t{k}\t{run}")
    man = a.root / "jobs" / "r2_manifest_BINT.tsv"
    man.write_text("# config\tbin\trun   (bubble-interior test, robustness/bubble_interior/the scope note; Asimov gate tasks first)\n"
                   + "\n".join(lines) + "\n")
    print(f"{len(lines)} tasks -> {man}")
    return 0


def cmd_configs_psi(a):
    """The free-radial-profile extension: its own configs and manifest (the BINT manifest is never rewritten)."""
    lines = []
    for v in VARIANTS:
        for state in ("psi_asimov", "psi_halo"):
            cfg = make_config(a.root, v, state)
            run = run_name(v, state)
            (a.root / CFG_REL / f"{run}.json").write_text(json.dumps(cfg, indent=2) + "\n")
            for k in (GATE_BINS if state == "psi_asimov" else ALL):
                lines.append(f"{(CFG_REL / (run + '.json')).as_posix()}\t{k}\t{run}")
    man = a.root / "jobs" / "r2_manifest_BINTPSI.tsv"
    man.write_text("# config\tbin\trun   (bubble interior on the free-radial-profile halo, the scope note addition; gate tasks first)\n"
                   + "\n".join(lines) + "\n")
    print(f"{len(lines)} tasks -> {man}")
    return 0


def coef(cache: Path, run: str, k: int, label: str):
    import money_plot as M
    r = M.load(run, k) if cache is None else None
    if r is None:
        p = (cache or Path()) / run / f"mcmc_results_k{k:02d}.npz"
        if not p.exists():
            return None
        z = np.load(p, allow_pickle=True)
        labs = [str(x) for x in z["labels"]]
        if label not in labs:
            return None
        i = labs.index(label)
        return [float(z["f_p16"][i]), float(z["f_p50"][i]), float(z["f_p84"][i])]
    if label not in r["labels"]:
        return None
    return [float(x) for x in M.coef(run, k, label)]


def loglike(run, k):
    import money_plot as M
    r = M.load(run, k)
    return None if r is None else r["loglike_ml"]


def cmd_gate(a):
    import collect_results as cr
    logs = cr.all_logs(cr.load_registry())
    ntau = {key: v["n_tau"] for key, v in logs["fits"].items()}
    res, ok = {}, True
    for v, lab in VARIANTS.items():
        run = run_name(v, "asimov")
        rows = {}
        for k in GATE_BINS:
            h, x = coef(None, run, k, HALO), coef(None, run, k, lab)
            nt = ntau.get((run, k))
            good = (h is not None and x is not None and nt is not None and nt >= MIN_N_TAU
                    and h[0] <= TRUTH[k] <= h[2] and x[0] <= 0.0 <= x[2])
            ok &= bool(good)
            rows[f"k{k:02d}"] = {"halo": h, "truth": TRUTH[k], "interior": x, "n_tau": nt, "pass": bool(good)}
        res[v] = rows
    res["pass"] = bool(ok)
    (HERE / "gate.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0 if ok else 2


def cmd_gate_psi(a):
    import collect_results as cr
    logs = cr.all_logs(cr.load_registry())
    ntau = {key: v["n_tau"] for key, v in logs["fits"].items()}
    res, ok = {}, True
    for v, lab in VARIANTS.items():
        run = run_name(v, "psi_asimov")
        rows = {}
        for k in GATE_BINS:
            pcs = {p: coef(None, run, k, p) for p in PSI_PIECES}
            x = coef(None, run, k, lab)
            nt = ntau.get((run, k))
            good = (x is not None and nt is not None and nt >= MIN_N_TAU and x[0] <= 0.0 <= x[2]
                    and all(c is not None and c[0] <= TRUTH[k] <= c[2] for c in pcs.values()))
            ok &= bool(good)
            rows[f"k{k:02d}"] = {"pieces": pcs, "truth": TRUTH[k], "interior": x, "n_tau": nt, "pass": bool(good)}
        res[v] = rows
    res["pass"] = bool(ok)
    (HERE / "gate_psi.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0 if ok else 2


def cmd_report_psi(a):
    g = HERE / "gate_psi.json"
    if not g.exists() or not json.loads(g.read_text()).get("pass"):
        raise SystemExit("psi gate not passed: no data result is read")
    out = {}
    for v, lab in VARIANTS.items():
        rows = {}
        for k in ALL:
            rows[f"k{k:02d}"] = {"pieces": {p: coef(None, run_name(v, "psi_halo"), k, p) for p in PSI_PIECES},
                                 "pieces_baseline": {p: coef(None, BASE["psi_halo"], k, p) for p in PSI_PIECES},
                                 "interior": coef(None, run_name(v, "psi_halo"), k, lab)}
            l1, lb = loglike(run_name(v, "psi_halo"), k), loglike(BASE["psi_halo"], k)
            rows[f"k{k:02d}"]["two_dlnl_adding_interior"] = None if l1 is None or lb is None else 2 * (l1 - lb)
        out[v] = rows
    (HERE / "BINT_psi_report.json").write_text(json.dumps(out, indent=1) + "\n")
    print("->", HERE / "BINT_psi_report.json")
    return 0


def cmd_report(a):
    g = HERE / "gate.json"
    if not g.exists() or not json.loads(g.read_text()).get("pass"):
        raise SystemExit("gate not passed (run `gate` after the Asimov fits): no data result is read")
    out = {}
    for v, lab in VARIANTS.items():
        rows, band = {}, {"halo_ratio": None}
        hs, h0s = [], []
        for k in ALL:
            h = coef(None, run_name(v, "halo"), k, HALO)
            h0 = coef(None, BASE["halo"], k, HALO)
            x = coef(None, run_name(v, "halo"), k, lab)
            l1, l0, lb = loglike(run_name(v, "halo"), k), loglike(run_name(v, "nohalo"), k), loglike(BASE["halo"], k)
            rows[f"k{k:02d}"] = {"halo": h, "halo_baseline": h0, "interior": x,
                                 "two_dlnl_halo_given_interior": None if l1 is None or l0 is None else 2 * (l1 - l0),
                                 "two_dlnl_adding_interior": None if l1 is None or lb is None else 2 * (l1 - lb)}
            if k in GATE_BINS and h and h0:
                hs.append(h[1]); h0s.append(h0[1])
        if len(hs) == 3:
            band["halo_ratio"] = sum(hs) / sum(h0s)
        out[v] = {"per_bin": rows, "band_10_40": band}
    (HERE / "BINT_report.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({v: out[v]["band_10_40"] for v in out}, indent=1))
    return 0


# ----------------------------------------------------------------------------- 8 Nov 2026: the split on other members
ENV_MEMBERS = {"so_z6": ("r2_env_so_z6_ours_halo", "r2_env_so_z6_ours_nohalo", None)}
for _m in ("sa0", "sa0_f98", "sa0_r12", "sa100", "sa100_f98", "sa100_r12", "sa50", "sa50_f98", "sa50_r12", "sa50std"):
    ENV_MEMBERS[_m] = (f"r2_g3d_own_{_m}", f"r2_g3d_nohalo_{_m}", f"r2_g3d_asimov_{_m}")
ENV_LAB = "fb_flat"
NULL_SO_Z6 = "fermi_data/totani/processed/mock_r2/null_so_z6_asimov_counts.fits"


def env_run(m, state):
    return f"r2_bintenv_{m}_{state}"


def make_env_config(root: Path, m: str, state: str) -> dict:
    halo, nohalo, asim = ENV_MEMBERS[m]
    base = {"halo": halo, "nohalo": nohalo, "asimov": asim or halo}[state]
    cfg = copy.deepcopy(json.loads((root / CFG_REL / f"{base}.json").read_text()))
    cfg["labels"] = list(cfg["labels"]) + [ENV_LAB]
    cfg["negative_keys"] = list(cfg.get("negative_keys", [])) + [ENV_LAB]
    run = env_run(m, state)
    init = halo if state != "nohalo" else nohalo
    cfg.update({"_comment": (f"Bubble-interior split on envelope member {m} (bubble_interior/the scope note, addition 8 Nov 2026): "
                             f"{base} plus {ENV_LAB} (free, either sign)."),
                "name": f"pixelwise_{run}", "mcmc_dir": f"../pixelwise_r2/{run}", "init_from_dir": f"../pixelwise_r2/{init}"})
    if state == "asimov" and asim is None:
        cfg["counts"] = f"../../../{NULL_SO_Z6}"
    return cfg


def cmd_configs_env(a):
    lines = []
    for m in ENV_MEMBERS:
        for state in ("asimov", "halo", "nohalo"):
            cfg = make_env_config(a.root, m, state)
            run = env_run(m, state)
            (a.root / CFG_REL / f"{run}.json").write_text(json.dumps(cfg, indent=2) + "\n")
            for k in (GATE_BINS if state == "asimov" else ALL):
                lines.append(f"{(CFG_REL / (run + '.json')).as_posix()}\t{k}\t{run}")
    lines.sort(key=lambda l: 0 if l.split("\t")[2].endswith("_asimov") else 1)   # gate tasks first
    man = a.root / "jobs" / "r2_manifest_BINTENV.tsv"
    man.write_text("# config\tbin\trun   (bubble-interior split on the other envelope members, the scope note addition 8 Nov 2026; gate tasks first)\n"
                   + "\n".join(lines) + "\n")
    print(f"{len(lines)} tasks -> {man}")
    return 0


def cmd_gate_env(a):
    import collect_results as cr
    logs = cr.all_logs(cr.load_registry())
    ntau = {key: v["n_tau"] for key, v in logs["fits"].items()}
    res = {}
    for m, (_h, _n, asim) in ENV_MEMBERS.items():
        run = env_run(m, "asimov")
        rows, ok = {}, True
        for k in GATE_BINS:
            h, x = coef(a.cache, run, k, HALO), coef(a.cache, run, k, ENV_LAB)
            t = TRUTH[k] if asim else 0.0
            nt = ntau.get((run, k))
            good = (h is not None and x is not None and nt is not None and nt >= MIN_N_TAU
                    and h[0] <= t <= h[2] and x[0] <= 0.0 <= x[2])
            ok &= bool(good)
            rows[f"k{k:02d}"] = {"halo": h, "truth": t, "interior": x, "n_tau": nt, "pass": bool(good)}
        res[m] = {"pass": bool(ok), "mock": "own Asimov, halo at fig6 truth" if asim else "null_so_z6_asimov (halo truth 0)",
                  "bins": rows}
    (HERE / "gate_env.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({m: r["pass"] for m, r in res.items()}, indent=1))
    return 0


def cmd_report_env(a):
    g = HERE / "gate_env.json"
    if not g.exists():
        raise SystemExit("run gate-env first")
    gates = json.loads(g.read_text())
    out = {}
    for m, (halo, nohalo, _a) in ENV_MEMBERS.items():
        if not gates.get(m, {}).get("pass"):
            out[m] = {"status": "gate not passed: not read"}
            continue
        rows, hs, h0s = {}, [], []
        for k in ALL:
            h, h0 = coef(a.cache, env_run(m, "halo"), k, HALO), coef(a.cache, halo, k, HALO)
            x = coef(a.cache, env_run(m, "halo"), k, ENV_LAB)
            l1, l0, lb = (loglike_p(a.cache, env_run(m, "halo"), k), loglike_p(a.cache, env_run(m, "nohalo"), k),
                          loglike_p(a.cache, halo, k))
            rows[f"k{k:02d}"] = {"halo": h, "halo_baseline": h0, "interior": x,
                                 "two_dlnl_halo_given_interior": None if l1 is None or l0 is None else 2 * (l1 - l0),
                                 "two_dlnl_adding_interior": None if l1 is None or lb is None else 2 * (l1 - lb)}
            if k in GATE_BINS and h and h0:
                hs.append(h[1]); h0s.append(h0[1])
        out[m] = {"status": "read", "halo_ratio_10_40": sum(hs) / sum(h0s) if len(hs) == 3 else None, "per_bin": rows}
    (HERE / "BINTENV_report.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({m: (r.get("halo_ratio_10_40"), r["status"]) for m, r in out.items()}, indent=1))
    return 0


def loglike_p(cache, run, k):
    p = cache / run / f"mcmc_results_k{k:02d}.npz"
    return float(np.load(p, allow_pickle=True)["loglike_ml"]) if p.exists() else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--cache", type=Path, default=None, help="run dirs for the *-env commands (default: rpaths.CACHE)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("configs", "gate", "report", "configs-psi", "gate-psi", "report-psi", "configs-env", "gate-env", "report-env"):
        sub.add_parser(n)
    a = ap.parse_args(argv)
    if a.cache is None and not a.cmd.startswith("configs"):
        import rpaths
        a.cache = rpaths.CACHE
    return {"configs-env": cmd_configs_env, "gate-env": cmd_gate_env, "report-env": cmd_report_env,
            "configs": cmd_configs, "gate": cmd_gate, "report": cmd_report, "configs-psi": cmd_configs_psi,
            "gate-psi": cmd_gate_psi, "report-psi": cmd_report_psi}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
