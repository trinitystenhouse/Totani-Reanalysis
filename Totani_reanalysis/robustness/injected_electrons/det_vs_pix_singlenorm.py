#!/usr/bin/env python3
"""Deterministic single-normalisation scan against the stored pixelwise CHZ results (24 Nov 2026).

Reads the deterministic coherent runs under mcmc/hardic_coherent/<member>/<tag>/th*/ (hardic_coherent_fit.py --member
--run-theta0) and, for the CHZ members, the stored pixelwise values in CHZ_CONSTNORM_STAGE2.json, CHZ_HALO_AT_THETA.json
and CHZ_PERBIN_DLNL.json. Writes DET_VS_PIX_SINGLENORM_2026-11-24.json and .md. Quantities only, no pass or fail.

Two theta = 0 references are given for every deterministic cell: "fixed0" (template present, fixed at zero, th0) and
"plain" (no template, folder plain). The fixed0 reference is the like-for-like one for the pixelwise results, because
pixelwise has theta = 0 as an interior point of the same model. Bin 12 (814 GeV) is in the deterministic scan but was
skipped pixelwise, so deterministic totals are given over 13 bins and over bins 0-11.
Usage: det_vs_pix_singlenorm.py     (run with the fermi python)
"""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RE = HERE.parents[1]
HC = RE / "mcmc" / "hardic_coherent"
THETAS = [0.0, 0.1, 0.3, 0.6, 1.0, 2.0, 4.0, 8.0]
TAGS = {"L6": "bulge_burst_l", "M3": "bulge_burst_m"}
MEMBERS = ["fig6", "sa50_r12_ours", "fig6_chz", "sa50_r12_chz"]
PIXKEY = {"fig6_chz": "fig6_chz", "sa50_r12_chz": "sa50r12_chz"}
BAND = (4, 5, 6)
ENERGY = [1.51, 2.55, 4.31, 7.28, 12.29, 20.76, 35.06, 59.22, 100.02, 168.93, 285.33, 481.93, 814.00]


def thtag(th):
    return "th" + f"{th:g}".replace(".", "p")


def load_run(d):
    out = {}
    for k in range(13):
        f = d / f"global_fit_k{k:02d}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True)
            labs = [str(x) for x in z["labels"]]
            ih = next(i for i, l in enumerate(labs) if l.startswith("nfw"))
            out[k] = (float(z["loglike_ml"]), float(z["theta_ml"][ih]))
    return out if len(out) == 13 else None


def two_dlnl(r, ref, bins=range(13)):
    return 2.0 * sum(r[k][0] - ref[k][0] for k in bins)


def group_sums(per_bin):
    return {"k00_k03": sum(per_bin[k] for k in range(0, 4)), "k04_k06_10_40GeV": sum(per_bin[k] for k in BAND),
            "k07_up": sum(per_bin[k] for k in range(7, len(per_bin))), "total": sum(per_bin)}


def det_cell(member, tag, plain_dir=None):
    """plain_dir: the no-template fit to use as the plain reference when the tag has no plain/ of its own (the age and index
    scans share the member's plain fit, which does not depend on the template; added 24 Nov 2026 after the checker)."""
    base = HC / member / tag
    runs = {th: load_run(base / thtag(th)) for th in THETAS}
    plain = load_run(base / "plain")
    if plain is None and plain_dir is not None:
        plain = load_run(plain_dir)
    missing = [thtag(th) for th, r in runs.items() if r is None]
    if runs[0.0] is None or missing:
        return {"status": "incomplete", "missing_theta_dirs": missing, "plain_present": plain is not None}
    have = {th: r for th, r in runs.items() if r is not None}
    ref0 = have[0.0]
    cell = {"status": "complete", "plain_present": plain is not None, "n_bins": 13,
            "run_dir": str(base.relative_to(RE)), "thetas": THETAS}

    def table(ref, label, bins):
        rows = {}
        for th, r in have.items():
            rows[f"{th:g}"] = two_dlnl(r, ref, bins)
        return rows

    for name, ref in (("fixed0", ref0), ("plain", plain)):
        if ref is None:
            cell[f"vs_{name}"] = None
            continue
        t13 = table(ref, name, range(13))
        t12 = table(ref, name, range(12))
        # for the plain reference the theta = 0 grid entry is the plain fit itself
        cand13 = dict(t13)
        cand13["0"] = 0.0 if name == "plain" else t13["0"]
        if name == "plain":
            cand13 = {f"{th:g}": (0.0 if th == 0.0 else two_dlnl(have[th], ref)) for th in have}
        best_th = max(have, key=lambda th: cand13[f"{th:g}"])
        cell[f"vs_{name}"] = {"two_dlnl_13bins": t13, "two_dlnl_bins0_11": t12,
                              "theta0_entry_is_plain_fit": name == "plain",
                              "best_theta_on_grid": best_th,
                              "two_dlnl_at_best_13bins": cand13[f"{best_th:g}"]}
    # reported statistics use the fixed0 reference
    t13 = cell["vs_fixed0"]["two_dlnl_13bins"]
    best = cell["vs_fixed0"]["best_theta_on_grid"]
    rb = have[best]
    cell["best_theta_fixed0"] = best
    cell["two_dlnl_0p1_0p3_1"] = {k: t13[k] for k in ("0.1", "0.3", "1")}
    cell["halo_ratio_best_over_0_per_bin"] = {f"k{k:02d}": (rb[k][1] / ref0[k][1] if ref0[k][1] != 0 else None) for k in range(13)}
    cell["halo_ratio_best_over_0_band_k04_k06"] = [rb[k][1] / ref0[k][1] for k in BAND]
    cell["halo_ratio_1_over_0_band_k04_k06"] = [have[1.0][k][1] / ref0[k][1] for k in BAND]
    for lab, th in (("best", best), ("0.3", 0.3), ("1", 1.0)):
        pb = [2.0 * (have[th][k][0] - ref0[k][0]) for k in range(13)]
        cell[f"per_bin_two_dlnl_at_{lab}"] = {f"k{k:02d}": v for k, v in enumerate(pb)}
        g = group_sums(pb)
        cell[f"groups_13bins_at_{lab}"] = g
        g12 = group_sums(pb[:12])
        cell[f"groups_bins0_11_at_{lab}"] = g12
    return cell


def pix_cell(member, cl, stage2, halo, perbin):
    key = f"{PIXKEY[member]}_{cl}"
    c = stage2["cells"].get(key)
    if c is None:
        return {"status": "missing", "key": key}
    out = {"status": "ok", "key": key, "theta_best": c["theta_best"], "two_dlnl_at_theta_best": c["two_dlnl_at_theta_best"],
           "two_dlnl": {k: c["two_dlnl"][k] for k in ("0.1", "0.3", "1")},
           "interval68": c.get("interval68")}
    h = halo.get(key)
    if h:
        out["signal_band_ratio_best_over_0_k04_k06"] = h["signal_band_ratio_best_over_0"]
        out["signal_band_ratio_1_over_0_k04_k06"] = h["signal_band_ratio_1_over_0"]
    p = perbin["cells"].get(key)
    if p:
        out["perbin_at_theta_best"] = p["at_theta_best"]
        out["perbin_at_1"] = p.get("at_1")
        out["perbin_at_0.3"] = p.get("at_0.3")
        out["perbin_bins"] = p["bins"]
    return out


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def main():
    f_s2, f_h, f_p = (HERE / n for n in ("CHZ_CONSTNORM_STAGE2.json", "CHZ_HALO_AT_THETA.json", "CHZ_PERBIN_DLNL.json"))
    stage2, halo, perbin = (json.loads(f.read_text()) for f in (f_s2, f_h, f_p))
    out = {"what": "Deterministic single-normalisation scan against stored pixelwise CHZ results, quantities only (24 Nov 2026)",
           "caveat": "statistical only, template level. 2 dlnL is a diagnostic, never a significance. Consistency, not detection. "
                     "Deterministic fits are 13 bins, pixelwise skipped bin 12.",
           "inputs_md5": {f.name: md5(f) for f in (f_s2, f_h, f_p)},
           "producer": "robustness/injected_electrons/det_vs_pix_singlenorm.py", "cells": {}}
    for member in MEMBERS:
        for cl, tag in TAGS.items():
            key = f"{member}_{cl}"
            c = {"member": member, "template": cl, "tag": tag, "deterministic": det_cell(member, tag)}
            if member in PIXKEY:
                c["pixelwise"] = pix_cell(member, cl, stage2, halo, perbin)
                d, p = c["deterministic"], c["pixelwise"]
                if d["status"] == "complete" and p["status"] == "ok":
                    diff = {"theta_best_det_minus_pix": d["best_theta_fixed0"] - p["theta_best"],
                            "two_dlnl_det_minus_pix": {k: d["two_dlnl_0p1_0p3_1"][k] - p["two_dlnl"][k] for k in ("0.1", "0.3", "1")},
                            "two_dlnl_det_bins0_11_minus_pix": {k: d["vs_fixed0"]["two_dlnl_bins0_11"][k] - p["two_dlnl"][k] for k in ("0.1", "0.3", "1")}}
                    if "signal_band_ratio_best_over_0_k04_k06" in p:
                        diff["halo_ratio_band_det_minus_pix"] = [a - b for a, b in zip(d["halo_ratio_best_over_0_band_k04_k06"], p["signal_band_ratio_best_over_0_k04_k06"])]
                    c["difference_det_minus_pix"] = diff
            out["cells"][key] = c
    out["age_index_scan_fig6_chz"] = {}
    for t in ("0p3", "1", "3", "10"):
        for g in ("18", "22", "26"):
            tag = f"scan_t{t}_g{g}"
            d = det_cell("fig6_chz", tag, plain_dir=HC / "fig6_chz" / "bulge_burst_l" / "plain")
            if d["status"] == "complete":
                d = {k: d[k] for k in ("status", "run_dir", "best_theta_fixed0", "two_dlnl_0p1_0p3_1", "vs_fixed0", "vs_plain",
                                       "halo_ratio_best_over_0_band_k04_k06", "groups_13bins_at_best")}
                d["halo_ratio_best_over_0_band_mean_k04_k06"] = float(np.mean(d["halo_ratio_best_over_0_band_k04_k06"]))
                d["plain_reference_dir"] = "mcmc/hardic_coherent/fig6_chz/bulge_burst_l/plain"
            out["age_index_scan_fig6_chz"][tag] = d
    jp = HERE / "DET_VS_PIX_SINGLENORM_2026-11-24.json"
    jp.write_text(json.dumps(out, indent=1) + "\n")
    # markdown
    L = ["# Deterministic against pixelwise single normalisation (24 Nov 2026)", "",
         "Quantities only. Source: `DET_VS_PIX_SINGLENORM_2026-11-24.json`, producer `det_vs_pix_singlenorm.py`. "
         "2 dlnL is against the same-build theta = 0 (template fixed at zero, `fixed0`). Deterministic fits cover 13 bins, "
         "pixelwise skipped bin 12, so the deterministic values are also given over bins 0-11 in the JSON. Statistical only, "
         "template level, consistency not detection.", "",
         "## Headline quantities per cell", "",
         "| cell | det best theta | pix best theta | det 2dlnL 0.1 / 0.3 / 1 (13 bins) | pix 2dlnL 0.1 / 0.3 / 1 | det halo ratio k04-k06 at best | pix halo ratio k04-k06 at best |",
         "|---|---|---|---|---|---|---|"]
    for key, c in out["cells"].items():
        d = c["deterministic"]
        if d["status"] != "complete":
            L.append(f"| {key} | not run: {d['status']} ({', '.join(d.get('missing_theta_dirs', []))}) | | | | | |")
            continue
        p = c.get("pixelwise")
        fmt = lambda v: " / ".join(f"{x:+.2f}" for x in v)
        dd = fmt([d["two_dlnl_0p1_0p3_1"][k] for k in ("0.1", "0.3", "1")])
        dr = ", ".join(f"{x:.3f}" for x in d["halo_ratio_best_over_0_band_k04_k06"])
        if p and p["status"] == "ok":
            pp = fmt([p["two_dlnl"][k] for k in ("0.1", "0.3", "1")])
            pr = ", ".join(f"{x:.3f}" for x in p.get("signal_band_ratio_best_over_0_k04_k06", []))
            L.append(f"| {key} | {d['best_theta_fixed0']:g} | {p['theta_best']:.3f} | {dd} | {pp} | {dr} | {pr} |")
        else:
            L.append(f"| {key} | {d['best_theta_fixed0']:g} | (no pixelwise) | {dd} | | {dr} | |")
    L += ["", "## Reference choice, deterministic best theta and 2 dlnL at best (13 bins)", "",
          "| cell | best theta vs fixed0 | 2dlnL at best vs fixed0 | best theta vs plain | 2dlnL at best vs plain |", "|---|---|---|---|---|"]
    for key, c in out["cells"].items():
        d = c["deterministic"]
        if d["status"] != "complete":
            continue
        a, b = d["vs_fixed0"], d["vs_plain"]
        L.append(f"| {key} | {a['best_theta_on_grid']:g} | {a['two_dlnl_at_best_13bins']:+.2f} | "
                 + (f"{b['best_theta_on_grid']:g} | {b['two_dlnl_at_best_13bins']:+.2f} |" if b else "no plain run | |"))
    L += ["", "## Per-bin 2 dlnL at best theta (deterministic, 13 bins, against fixed0)", "",
          "| cell | " + " | ".join(f"k{k:02d} {ENERGY[k]:g}" for k in range(13)) + " |", "|---|" + "---|" * 13]
    for key, c in out["cells"].items():
        d = c["deterministic"]
        if d["status"] == "complete":
            L.append(f"| {key} | " + " | ".join(f"{v:+.2f}" for v in d["per_bin_two_dlnl_at_best"].values()) + " |")
    L += ["", "## Per-bin 2 dlnL at the pixelwise best theta (CHZ pixelwise, 12 bins)", "",
          "| cell | " + " | ".join(f"k{k:02d}" for k in range(12)) + " |", "|---|" + "---|" * 12]
    for key, c in out["cells"].items():
        p = c.get("pixelwise")
        if p and p["status"] == "ok" and "perbin_at_theta_best" in p:
            L.append(f"| {key} | " + " | ".join(f"{v:+.2f}" for v in p["perbin_at_theta_best"]["per_bin"].values()) + " |")
    L += ["", "## Group sums at best theta (low bins k00-k03 against 10-40 GeV k04-k06 against k07 up)", "",
          "| cell | source | k00_k03 | k04_k06 | k07_up | total |", "|---|---|---|---|---|---|"]
    for key, c in out["cells"].items():
        d = c["deterministic"]
        if d["status"] == "complete":
            g = d["groups_bins0_11_at_best"]
            L.append(f"| {key} | det (bins 0-11) | {g['k00_k03']:+.2f} | {g['k04_k06_10_40GeV']:+.2f} | {g['k07_up']:+.2f} | {g['total']:+.2f} |")
        p = c.get("pixelwise")
        if p and p["status"] == "ok" and "perbin_at_theta_best" in p:
            a = p["perbin_at_theta_best"]
            L.append(f"| {key} | pix at its best theta | {a['k00_k03']:+.2f} | {a['k04_k06_10_40GeV']:+.2f} | {a['k07_up']:+.2f} | {a['total']:+.2f} |")
    L += ["", "## Age and index templates on the CHZ baseline (deterministic, fig6_chz, 13 bins, against fixed0)", "",
          "| tag | best theta | 2dlnL at 0.1 / 0.3 / 1 | halo ratio k04-k06 at best |", "|---|---|---|---|"]
    for tag, d in out["age_index_scan_fig6_chz"].items():
        if d["status"] != "complete":
            L.append(f"| {tag} | not complete | | |")
            continue
        L.append(f"| {tag} | {d['best_theta_fixed0']:g} | " + " / ".join(f"{d['two_dlnl_0p1_0p3_1'][k]:+.2f}" for k in ("0.1", "0.3", "1"))
                 + " | " + ", ".join(f"{x:.3f}" for x in d["halo_ratio_best_over_0_band_k04_k06"]) + " |")
    L += ["", "The pixelwise rows are at the pixelwise best theta and the deterministic rows at the deterministic best theta, so they are "
          "not at the same theta when the best thetas differ. The JSON also holds both at 0.3 and 1."]
    (HERE / "DET_VS_PIX_SINGLENORM_2026-11-24.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
