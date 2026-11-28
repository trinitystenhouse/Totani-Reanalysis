#!/usr/bin/env python3
r"""
Injected-electron test IE: gate V and the per-member report (the scope note of this folder, 28 Oct 2026).

  gate-v   V1-V5 on member M0 (fig6, our bubbles): reference numbers, not member results. Writes GATE_V.json.
  member   IE_<member>.json: the coherent table (2 dlnL vs the member's own theta = 0 run), halo ratios, best
           theta, and the IE1 / IE2 readings. REFUSES to run unless --criteria-confirmed is given: the
           criteria (the scope note Sec. 5, PROPOSED) are the authors' to confirm before any member result is read.
  md       IE_report.md from GATE_V.json and the IE_*.json present.

Statistical only. Deterministic pipeline (mcmc/run_global_from_config.py), 13 bins, |b| >= 10 deg, template
2 dlnL is a diagnostic, never a significance. M1 and M3 carry "GALPROP v57 validation (D2) not passed"; M2 and M3
carry "Cholis set at their published geometry, production grade; Stage C1 failed on our setup (+292 vs their -572)".
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SYS = HERE.parents[1] / "systematics"
sys.path.insert(0, str(SYS))
import hardic_coherent_fit as hc  # noqa: E402

BAND = hc.BAND
THETAS = hc.THETAS_DEFAULT
STARTS = (0.8, 1.2)
CAVEATS = {"fig6": [], "sa50_r12_ours": ["GALPROP v57 validation (D2) not passed"],
           "fig6_chz": ["Cholis set at their published geometry, production grade; Stage C1 failed on our setup (+292 vs their -572)"],
           "sa50_r12_chz": ["GALPROP v57 validation (D2) not passed",
                            "Cholis set at their published geometry, production grade; Stage C1 failed on our setup (+292 vs their -572)"]}
PUBLISHED_2DLNL = {0.1: -10.6, 0.3: -13.1, 1.0: -33.5}     # hardic_coherent_report.md, bulge_burst_l (6 kpc)


def load_run(d: Path):
    """k -> (loglike_ml, halo theta, halo std, labels, theta_ml) for a global-fit directory, {} if absent."""
    out = {}
    for k in range(13):
        f = d / f"global_fit_k{k:02d}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True)
            labs = [str(x) for x in z["labels"]]
            ih = next(i for i, l in enumerate(labs) if l.startswith("nfw"))
            out[k] = {"lnl": float(z["loglike_ml"]), "halo": float(z["theta_ml"][ih]), "halo_std": float(z["theta_std"][ih]),
                      "labels": labs, "theta": np.asarray(z["theta_ml"], float)}
    return out


def total(r: dict) -> float | None:
    return sum(v["lnl"] for v in r.values()) if len(r) == 13 else None


def coherent_table(runs: dict, ref: dict, ref_halo: dict | None = None) -> list[dict]:
    """runs: theta -> run (13 bins); ref: the theta = 0 run. 2 dlnL (13-bin sum) vs ref and halo ratios to ref."""
    ref_halo = ref_halo or ref
    l0 = total(ref)
    rows = []
    for th in sorted(runs):
        r = runs[th]
        if total(r) is None:
            continue
        rows.append({"theta": th, "two_dlnL": 2 * (total(r) - l0),
                     "halo_ratio_band": float(np.mean([r[k]["halo"] / ref_halo[k]["halo"] for k in BAND])),
                     "halo_ratio_20_8": r[5]["halo"] / ref_halo[5]["halo"]})
    return rows


def noise_from_starts(starts: dict) -> dict:
    """starts: start key -> run. Max spread of the 13-bin sum, and of each bin, across starts."""
    tot = [total(r) for r in starts.values() if total(r) is not None]
    per_bin = {}
    for k in range(13):
        v = [r[k]["lnl"] for r in starts.values() if k in r]
        per_bin[k] = float(max(v) - min(v)) if len(v) > 1 else None
    return {"n_starts": len(tot), "sum_spread": float(max(tot) - min(tot)) if len(tot) > 1 else None,
            "per_bin_spread": per_bin}


def ie_readings(table: list[dict], noise: float, ref_ie2: dict | None = None) -> dict:
    """IE1 (decides): the best theta on the grid is 0 and 2 dlnL at theta = 1 is negative by more than the V2 noise.
    IE2 (reported): 10-40 GeV halo ratio to the member's theta = 0 halo, with a 0.9 reading rule."""
    by = {r["theta"]: r for r in table}
    best = max(table, key=lambda r: r["two_dlnL"])
    t1 = by.get(1.0)
    ie1 = bool(best["theta"] == 0.0 and t1 is not None and t1["two_dlnL"] < -noise)
    return {"best_theta": best["theta"], "two_dlnL_at_best": best["two_dlnL"], "IE1_pass": ie1,
            "noise_used": noise, "IE2_halo_ratio_band_at_best": best["halo_ratio_band"],
            "IE2_reading": ("halo survives alongside the template" if best["halo_ratio_band"] >= 0.9
                            else f"template absorbs {100 * (1 - best['halo_ratio_band']):.0f}% of the halo")}


# ----------------------------------------------------------------------------- gate V

def v5_psf(tag_pairs) -> list[dict]:
    """Runtime PSF folding vs the pre-folded template, k05 ROI total (|b| >= 10, |l|,|b| <= 60). Within 0.5%."""
    from astropy.io import fits
    sys.path.insert(0, str(hc.MCMC))
    import psf_utils
    sys.path.insert(0, str(hc.REPO / "shared"))
    from totani_helpers.totani_io import lonlat_grids
    from astropy.wcs import WCS
    counts = hc.REPO / "fermi_data/totani/processed/counts_ccube_1000to1000000.fits"
    with fits.open(counts) as h:
        hdr = h[0].header.copy()
    lon, lat = lonlat_grids(WCS(hdr).celestial, hdr["NAXIS2"], hdr["NAXIS1"])
    roi = (np.abs(lon) <= 60) & (np.abs(lat) <= 60) & (np.abs(lat) >= 10)
    out = []
    for raw, folded in tag_pairs:
        fr = hc.TDIR / f"mu_{raw}_counts.fits"
        ff = hc.TDIR / f"mu_{folded}_counts.fits"
        if not (fr.exists() and ff.exists()):
            out.append({"raw": raw, "folded": folded, "status": "template missing here"})
            continue
        tmp = HERE / "_v5_tmp.fits"
        psf_utils.convolve_template_file(str(fr), str(counts), str(tmp), kind="king", gamma=2.5, rmax_factor=6.0, verbose=False)
        a = np.asarray(fits.getdata(tmp)[5], float)[roi].sum()
        b = np.asarray(fits.getdata(ff)[5], float)[roi].sum()
        tmp.unlink()
        out.append({"raw": raw, "folded": folded, "runtime_sum": float(a), "prefolded_sum": float(b),
                    "rel_diff": float(abs(a - b) / b), "pass": bool(abs(a - b) / b <= 0.005)})
    return out


def run_quick_start(tag: str) -> Path:
    """theta = 0 restarted from the quick-global fig6 solution (a start independent of the run's own converged
    point; the 0.8 / 1.2 restarts return to the same optimum and understate the noise). Dir th0_sq."""
    import os
    import subprocess
    out = hc.run_dir(tag, 0.0, "fig6").parent / "th0_sq"
    if all((out / f"global_fit_k{k:02d}.npz").exists() for k in range(13)):
        return out
    p = hc.write_config(tag, 0.0, "fig6")
    c = json.load(open(p))
    c["global_dir"] = c["mcmc_dir"] = f"../../hardic_coherent/fig6/{tag}/th0_sq"
    c["init_scale_from_dir"] = ["../../fit_results/quick_global/global_fit_results_fig6", 1.0]
    c["name"] += "_sq"
    p2 = p.with_name(p.stem + "_sq.json")
    json.dump(c, open(p2, "w"), indent=2)
    env = dict(os.environ, PYTHONPATH=f"{hc.REPO}/shared:{hc.REPO}:" + os.environ.get("PYTHONPATH", ""))
    subprocess.run([sys.executable, str(hc.RUN), "--config", str(p2.relative_to(hc.MCMC))], check=True, cwd=hc.MCMC, env=env)
    return out


def run_plain(tag: str) -> Path:
    """The same fit without the electron label at all (the plain fig6 halo fit with today's code and templates).
    Separates 'a template fixed at zero is inert' from 'the stored quick-global reference is stale'. Dir plain."""
    import os
    import subprocess
    out = hc.run_dir(tag, 0.0, "fig6").parent / "plain"
    if all((out / f"global_fit_k{k:02d}.npz").exists() for k in range(13)):
        return out
    p = hc.write_config(tag, 0.0, "fig6")
    c = json.load(open(p))
    c["labels"] = [l for l in c["labels"] if not l.startswith("hardic_")]
    c.pop("init_values", None)
    c.pop("fix_labels", None)
    c["global_dir"] = c["mcmc_dir"] = f"../../hardic_coherent/fig6/{tag}/plain"
    c["name"] += "_plain"
    p2 = p.with_name(p.stem + "_plain.json")
    json.dump(c, open(p2, "w"), indent=2)
    env = dict(os.environ, PYTHONPATH=f"{hc.REPO}/shared:{hc.REPO}:" + os.environ.get("PYTHONPATH", ""))
    subprocess.run([sys.executable, str(hc.RUN), "--config", str(p2.relative_to(hc.MCMC))], check=True, cwd=hc.MCMC, env=env)
    return out


def cmd_gate_v(a) -> int:
    tag = a.tag
    if a.run_plain:
        run_plain(tag)
    if a.run_quick_start:
        run_quick_start(tag)
    legacy = {th: load_run(hc.run_dir(tag, th)) for th in (0.1, 0.3, 1.0)}
    quick = load_run(hc.MCMC / "fit_results/quick_global/global_fit_results_fig6")
    new = {th: load_run(hc.run_dir(tag, th, "fig6")) for th in THETAS}
    th0 = new[0.0]
    res = {"tag": tag, "member": "fig6", "note": "reference numbers for the validation, not member results"}
    # V1
    v1 = None if total(th0) is None else total(th0) - total(quick)
    plain = load_run(hc.run_dir(tag, 0.0, "fig6").parent / "plain")
    res["V1_diagnosis"] = None if total(plain) is None else {
        "plain_fit_without_label_sum_lnL": total(plain), "theta0_minus_plain": total(th0) - total(plain),
        "plain_minus_quick_global": total(plain) - total(quick),
        "reading": "theta0_minus_plain ~ 0 means a template fixed at zero is inert and the V1 gap is the stored reference"}
    res["V1"] = {"sum_lnL_theta0_run": total(th0), "sum_lnL_quick_global_fig6": total(quick), "diff": v1,
                 "per_bin_diff": {k: th0[k]["lnl"] - quick[k]["lnl"] for k in th0 if k in quick},
                 "pass": None if v1 is None else bool(abs(v1) <= 2.0)}
    # V2
    v2 = {}
    for th in (0.0, 1.0):
        st = {"default": new[th]}
        for s in STARTS:
            st[f"x{s:g}"] = load_run(hc.run_dir(tag, th, "fig6", s))
        v2[f"theta{th:g}"] = noise_from_starts(st)
    sp = [v["sum_spread"] for v in v2.values() if v["sum_spread"] is not None]
    sq = load_run(hc.run_dir(tag, 0.0, "fig6").parent / "th0_sq")
    quick_start = None
    if total(sq) is not None and total(th0) is not None:
        quick_start = {"sum_lnL": total(sq), "minus_default": total(sq) - total(th0), "minus_quick_global": total(sq) - total(quick)}
        sp.append(abs(total(sq) - total(th0)))
    res["V2"] = {"by_theta": v2, "quick_global_start_theta0": quick_start, "noise": max(sp) if sp else None,
                 "definition": "max spread of the 13-bin summed lnL over the default and two restarts at 0.8 and 1.2 x the converged "
                               "coefficients (theta = 0 and 1), and the theta = 0 restart from the quick-global fig6 solution"}
    noise = res["V2"]["noise"]
    # V3
    v3 = {}
    for th in (0.1, 0.3, 1.0):
        if total(new[th]) is None or total(legacy[th]) is None:
            v3[f"theta{th:g}"] = None
            continue
        pb = {k: new[th][k]["lnl"] - legacy[th][k]["lnl"] for k in range(13)}
        v3[f"theta{th:g}"] = {"sum_diff": total(new[th]) - total(legacy[th]), "max_abs_bin_diff": max(abs(x) for x in pb.values()),
                              "per_bin_diff": pb}
    res["V3"] = {"by_theta": v3, "pass": None if (noise is None or any(v is None for v in v3.values())) else bool(
        all(abs(v["sum_diff"]) <= noise for v in v3.values()))}
    # V4
    # new runs where made, else the stored published-layout runs (V3: they reproduce the new ones to 0.00)
    legacy_all = {th: load_run(hc.run_dir(tag, th)) for th in THETAS if th > 0}
    pick = {th: (new[th] if total(new[th]) is not None else legacy_all.get(th, {})) for th in THETAS}
    tab_run = coherent_table({th: r for th, r in pick.items() if total(r) is not None}, th0) if total(th0) else []
    stand = coherent_table({th: legacy[th] for th in (0.1, 0.3, 1.0) if total(legacy[th]) is not None}, quick)
    res["V4"] = {"published_table_standin_theta0": {r["theta"]: r["two_dlnL"] for r in stand},
                 "published_report_values": PUBLISHED_2DLNL,
                 "recomputed_vs_run_theta0": {r["theta"]: r["two_dlnL"] for r in tab_run},
                 "recomputed_halo_ratio_band": {r["theta"]: r["halo_ratio_band"] for r in tab_run},
                 "change_at_0.1": None, "triggered": None}
    by = {r["theta"]: r["two_dlnL"] for r in tab_run}
    if 0.1 in by and 0.1 in PUBLISHED_2DLNL:
        ch = by[0.1] - PUBLISHED_2DLNL[0.1]
        res["V4"]["change_at_0.1"] = ch
        res["V4"]["triggered"] = bool(abs(ch) > 2.0)
    # V5
    res["V5"] = v5_psf([("gas", "gas_psf"), ("chz_flat_44c35636", "chz_flat_44c35636_psf"),
                        ("chz_inner_44c35636", "chz_inner_44c35636_psf"), ("chz_cocoons_44c35636", "chz_cocoons_44c35636_psf"),
                        ("gas_v57_sa50_r12", "gas_v57_sa50_r12_psf")])
    (HERE / "GATE_V.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    for k in ("V1", "V2", "V3", "V4"):
        v = res[k]
        print(k, {x: v[x] for x in v if x in ("pass", "diff", "noise", "triggered", "change_at_0.1")})
    for r in res["V5"]:
        print("V5", r)
    return 0


# ----------------------------------------------------------------------------- member report

def cmd_member(a) -> int:
    if not a.criteria_confirmed:
        raise SystemExit("refused: the IE criteria (the scope note Sec. 5, the decision log) are not confirmed, "
                         "so no member result is read. Pass --criteria-confirmed once the authors have recorded them.")
    gv = json.loads((HERE / "GATE_V.json").read_text())
    if not all(gv.get(k, {}).get("pass") for k in ("V1", "V3")):
        raise SystemExit("refused: gate V has not passed (GATE_V.json); disclose, fix and rerun M0 first")
    noise = gv["V2"]["noise"]
    rec = {"member": a.member, "caveats": CAVEATS[a.member], "V2_noise": noise, "tags": {}}
    for tag in a.tags:
        runs = {th: load_run(hc.run_dir(tag, th, a.member)) for th in THETAS}
        ref = runs[0.0]
        if total(ref) is None:
            rec["tags"][tag] = {"status": "theta = 0 run incomplete"}
            continue
        tab = coherent_table({t: r for t, r in runs.items() if total(r) is not None}, ref)
        rec["tags"][tag] = {"table": tab, "readings": ie_readings(tab, noise),
                            "halo_theta0_band": [ref[k]["halo"] for k in BAND]}
    (HERE / f"IE_{a.member}.json").write_text(json.dumps(rec, indent=1, default=float) + "\n")
    print("wrote", HERE / f"IE_{a.member}.json")
    return 0


def cmd_md(a) -> int:
    L = ["# Injected-electron test IE: report", "",
         "Written by `ie_report.py md`. Statistical only; 2 dlnL is a template-level diagnostic, never a significance.",
         "Deterministic pipeline, 13 bins, template `bulge_burst_l` (6 kpc) unless stated.", ""]
    g = HERE / "GATE_V.json"
    if g.exists():
        gv = json.loads(g.read_text())
        L += ["## Gate V (member M0, fig6 with our bubbles; reference numbers, not member results)", ""]
        v1, v2, v3, v4 = gv["V1"], gv["V2"], gv["V3"], gv["V4"]
        L += [f"- V1, theta = 0 run (template present, fixed at 0) vs quick-global fig6: summed lnL difference {v1['diff']:+.2f} "
              f"(criterion |diff| <= 2): **{'pass' if v1['pass'] else 'FAIL'}**.",
              f"- V2, optimiser noise (13-bin summed lnL, max spread over 3 starts at theta = 0 and 1): {v2['noise']:.2f}.",
              "- V3, theta = 0.1, 0.3, 1 reproduce the stored runs: "
              + ", ".join(f"{k} {('%+.2f' % x['sum_diff']) if x else 'n/a'}" for k, x in v3["by_theta"].items())
              + f" (summed lnL; criterion within V2 noise): **{v3['pass']}**.",
              f"- V4, published table vs the run theta = 0: 2 dlnL at 0.1 {v4['recomputed_vs_run_theta0']['0.1']:+.2f} "
              f"against published {PUBLISHED_2DLNL[0.1]:+.1f}, change {v4['change_at_0.1']:+.2f}; triggered (> 2): **{v4['triggered']}**."]
        for r in gv["V5"]:
            L.append(f"- V5, {r['raw']}: " + (r["status"] if "status" in r else f"runtime fold vs pre-folded k05 ROI total {100 * r['rel_diff']:.2f}% ({'pass' if r['pass'] else 'FAIL'})"))
        L.append("")
    for m in hc.MEMBERS:
        p = HERE / f"IE_{m}.json"
        if p.exists():
            L += [f"## Member {m}", "", "```", json.dumps(json.loads(p.read_text()), indent=1)[:4000], "```", ""]
        else:
            L += [f"## Member {m}", "", "Not read: criteria not confirmed (the decision log).", ""]
    (HERE / "IE_report.md").write_text("\n".join(L) + "\n")
    print("wrote", HERE / "IE_report.md")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate-v")
    g.add_argument("--tag", default="bulge_burst_l")
    g.add_argument("--run-plain", action="store_true", help="run the same fit without the electron label (diagnoses V1)")
    g.add_argument("--run-quick-start", action="store_true", help="run theta = 0 restarted from the quick-global fig6 fit")
    m = sub.add_parser("member")
    m.add_argument("member", choices=hc.MEMBERS)
    m.add_argument("--tags", nargs="+", default=["bulge_burst_l"])
    m.add_argument("--criteria-confirmed", action="store_true")
    sub.add_parser("md")
    a = ap.parse_args(argv)
    return {"gate-v": cmd_gate_v, "member": cmd_member, "md": cmd_md}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
