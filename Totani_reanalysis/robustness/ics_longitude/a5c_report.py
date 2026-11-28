#!/usr/bin/env python3
r"""
Report for test A5c, the A5 six-piece halo split with the ICS template also split by |l|
(the scope note). A wrapper around split_halo_report.py (halo pieces, A5 definitions)
and a5b_shape.py (stranded-walker cleaning, sphericity test), plus the ICS columns.

Written to A5c_ics_split.json:
  halo          split_halo_report.report() on the A5c run, exactly as for A5 (raw chains)
  asimov        halo pieces and ICS columns against truth at k04-k06 (sigma = half the stored
                16-84 width, as A5), convergence, and the sphericity validation
  ics           per bin and per band: ICS column coefficients, joint ratios to the |l| 0-20
                column, fig6 and A5 ICS for reference (clean chains)
  halo_clean    joint band ratios of the halo pieces from clean chains, and the shift of each
                piece from A5 in units of the A5c sigma
  sphericity    a5b_shape.sphericity_band with the A4 shells, A5c pieces (clean chains)
  correlations  posterior correlation of each halo piece with each ICS column and fb_pos
  two_dlnL      A5c minus A5 and A5c minus fig6, per bin and over 10-40 GeV (a diagnostic)
  reading       the Sec. 5 rule applied to the 10-40 GeV band, total covariance

A run with a single ics_psf template (A5 itself) is reported with one ICS column, tag "all".
That is how --check-a5 tests this code on the A5 chains: it must reproduce the working notes (not distributed) sec. 13
(joint 10-40 GeV ratios) and sec. 15 (chi^2 86.2 / 6 with the A5 covariance).

All numbers are statistical only, template-level, within the fig6 foreground model with ICS
free per |l| column. 2 Delta lnL is a diagnostic, never a significance.

Usage (from Totani_reanalysis/)
  python3 robustness/ics_longitude/a5c_report.py --runs <local copy of mcmc/pixelwise_r2> \
      --logs '<copy>/logs/r2_latband.o<jobid>.*' --out robustness/ics_longitude/A5c_ics_split.json
  python3 robustness/ics_longitude/a5c_report.py --check-a5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "common"))  # shared code
import a5b_shape as a5b  # noqa: E402
import split_halo_report as shr  # noqa: E402

_fit_power_law_full = a5b.fit_power_law


def fit_power_law_chunked(C, G, cov, chunk: int = 2000):
    """a5b_shape.fit_power_law evaluated in blocks of samples. Every sample is fitted on its
    own, so the result is identical to the one-shot version, but the (n, len(S_GRID)) arrays
    (about 1.5 GB each for 48000 samples) never exist at once. a5b_shape.py is not changed."""
    C = np.asarray(C, float)
    parts = [_fit_power_law_full(C[i:i + chunk], G, cov) for i in range(0, len(C), chunk)]
    return tuple(np.concatenate([p[j] for p in parts]) for j in range(3))


a5b.fit_power_law = fit_power_law_chunked  # sphericity_band looks the name up at call time

ICS_PREFIX = "ics_lsplit_"
ICS_SINGLE = "ics_psf"
HALO_TRUTH = dict(shr.TRUTH)                    # fig6 halo f_ml, k04-k06
ICS_TRUTH = {4: 0.69148, 5: 0.45269, 6: 0.59107}  # fig6 ics_psf f_ml, k04-k06
SIGNAL = (4, 5, 6)
BANDS = a5b.BANDS
MIN_N_TAU = 50.0
P_SURVIVE = 2.7e-3
P_ARTEFACT = 0.05
NOTE = ("statistical errors only, template-level, within the fig6 foreground model with ICS free "
        "per |l| column; 2 Delta lnL is a diagnostic, not a significance")
# A5 numbers this code must reproduce from the A5 chains (the working notes (not distributed) secs. 13 and 15)
A5_EXPECT_JOINT_10_40 = {"b00_20_l20_40": (0.50, 0.63, 0.76), "b00_20_l40_180": (0.24, 0.51, 0.77),
                         "b20_90_l00_20": (1.45, 1.52, 1.60), "b20_90_l20_40": (0.57, 0.67, 0.76),
                         "b20_90_l40_180": (0.19, 0.37, 0.56)}
A5_EXPECT_CHI2 = {"chi2_a5_cov": 86.2, "chi2_total_cov": 85.1}


# ---------------------------------------------------------------- labels

def ics_tags(labels) -> list[str]:
    tags = [l[len(ICS_PREFIX):-len("_psf")] for l in labels if l.startswith(ICS_PREFIX)]
    if tags:
        return tags
    return ["all"] if ICS_SINGLE in labels else []


def ics_label(tag: str) -> str:
    return ICS_SINGLE if tag == "all" else f"{ICS_PREFIX}{tag}_psf"


def cols(b, labels_wanted):
    idx = [b["labels"].index(l) for l in labels_wanted]
    return b["chain"][:, idx]


# ---------------------------------------------------------------- pieces

def stored_check(b, label, truth):
    i = b["labels"].index(label)
    sig = 0.5 * (b["p84"][i] - b["p16"][i])
    z = (b["p50"][i] - truth) / sig
    return {"p50": float(b["p50"][i]), "sigma": float(sig), "pull": float(z), "within_1sigma": bool(abs(z) <= 1)}


def ics_asimov(run: Path) -> dict:
    rows, ok = [], True
    for k, truth in ICS_TRUTH.items():
        b = shr.load_bin(run, k)
        if b is None:
            rows.append({"k": k, "missing": True})
            ok = False
            continue
        row = {"k": k, "truth": truth, "columns": {}}
        for t in ics_tags(b["labels"]):
            row["columns"][t] = stored_check(b, ics_label(t), truth)
            ok &= row["columns"][t]["within_1sigma"]
        rows.append(row)
    return {"pass_recovery": bool(ok), "bins": rows}


def ics_bin(b, fig6_bin=None, a5_bin=None) -> dict:
    tags = ics_tags(b["labels"])
    S = cols(b, [ics_label(t) for t in tags])
    out = {"columns": {t: shr.pct(S[:, j]) for j, t in enumerate(tags)},
           "ratio_joint": {t: shr.pct(S[:, j] / S[:, 0]) for j, t in enumerate(tags[1:], 1)},
           "on_bound": [t for t in tags if ics_label(t) in shr.on_bounds(b)]}
    if fig6_bin is not None and ICS_SINGLE in fig6_bin["labels"]:
        i = fig6_bin["labels"].index(ICS_SINGLE)
        out["fig6_ics"] = {"f_ml": None if "f_ml" not in fig6_bin else float(fig6_bin["f_ml"][i]),
                           "p16_p50_p84": [float(fig6_bin[q][i]) for q in ("p16", "p50", "p84")]}
    if a5_bin is not None and ICS_SINGLE in a5_bin["labels"]:
        i = a5_bin["labels"].index(ICS_SINGLE)
        out["a5_ics"] = [float(a5_bin[q][i]) for q in ("p16", "p50", "p84")]
    return out


def ics_band(bins, ks) -> dict | None:
    if any(bins.get(k) is None for k in ks):
        return None
    tags = ics_tags(bins[ks[0]]["labels"])
    S = [cols(bins[k], [ics_label(t) for t in tags]) for k in ks]
    m = min(len(s) for s in S)
    J = sum(s[:m] for s in S)
    return {"bins": list(ks), "columns": {t: shr.pct(J[:, j]) for j, t in enumerate(tags)},
            "ratio_joint": {t: shr.pct(J[:, j] / J[:, 0]) for j, t in enumerate(tags[1:], 1)}}


def halo_band(bins, ks):
    if any(bins.get(k) is None for k in ks):
        return None, None
    tags = shr.piece_tags(bins[ks[0]]["labels"])
    S = [shr.piece_samples(bins[k], tags) for k in ks]
    m = min(len(s) for s in S)
    return tags, sum(s[:m] for s in S)


def correlations(b) -> dict:
    htags = shr.piece_tags(b["labels"])
    others = [(t, ics_label(t)) for t in ics_tags(b["labels"])] + [("fb_pos", "fb_pos")]
    others = [(n, l) for n, l in others if l in b["labels"]]
    H = shr.piece_samples(b, htags)
    O = cols(b, [l for _, l in others])
    C = np.corrcoef(np.hstack([H, O]), rowvar=False)
    nh = len(htags)
    return {t: {n: float(C[i, nh + j]) for j, (n, _) in enumerate(others)} for i, t in enumerate(htags)}


def loglike(run: Path, k: int):
    f = run / f"mcmc_results_k{k:02d}.npz"
    return float(np.load(f, allow_pickle=True)["loglike_ml"]) if f.exists() else None


def two_dlnl(run: Path, ref: Path) -> dict:
    per = {}
    for k in range(13):
        a, r = loglike(run, k), loglike(ref, k)
        if a is not None and r is not None:
            per[k] = 2.0 * (a - r)
    sig = sum(per[k] for k in SIGNAL) if all(k in per for k in SIGNAL) else None
    return {"per_bin": per, "10-40": sig}


def converged(conv: dict) -> dict:
    bad = sorted(k for k, v in conv.items() if v["status"] != "achieved" or (v["min_N_tau"] or 0) < MIN_N_TAU)
    return {"n_logs": len(conv), "not_converged": bad}


def reading(sph_band: dict | None) -> dict:
    """Scope Sec. 5 rule, 10-40 GeV band, total covariance."""
    if sph_band is None:
        return {"outcome": "not available"}
    p = sph_band["p_total_cov"]
    outer = {t: v for t, v in sph_band["pieces"].items() if not t.endswith("_l00_20")}
    below = all(v["obs_over_pred"][1] < 1 for v in outer.values())
    n_pull = sum(v["pull_total"] < -2 for v in outer.values())
    all_small = all(abs(v["pull_total"]) < 2 for v in sph_band["pieces"].values())
    if p < P_SURVIVE and below and n_pull >= 3:
        outcome = "|l| structure survives, not an ICS longitude artefact"
    elif p > P_ARTEFACT and all_small:
        outcome = "consistent with an ICS longitude artefact"
    else:
        outcome = "inconclusive"
    return {"outcome": outcome, "p_total_cov": p, "outer_obs_over_pred_all_below_1": bool(below),
            "outer_pulls_below_minus2": int(n_pull), "every_abs_pull_below_2": bool(all_small),
            "rule": f"survives: p_total < {P_SURVIVE} and all four |l|>20 pieces obs/pred < 1 with >= 3 "
                    f"pull_total < -2; artefact: p_total > {P_ARTEFACT} and every |pull_total| < 2"}


# ---------------------------------------------------------------- driver

def report(runs: Path, data_run: str, asimov_run: str | None, a4_prefix: str, a5_prefix: str,
           log_glob: str | None, seed: int = 0, bands=("10-40", "k04", "k05", "k06", "2-10")) -> dict:
    data, a5 = runs / data_run, runs / f"{a5_prefix}_data"
    asim = runs / asimov_run if asimov_run else None
    out = {"run": str(data), "note": NOTE,
           "halo": shr.report(data, asim if asim and asim.exists() else None, shr.FIG6, log_glob, seed)}
    clean = {k: a5b.load_clean(data, k) for k in range(13)}
    clean_a5 = {k: a5b.load_clean(a5, k) for k in range(13)} if a5.exists() else {}
    fig6 = {}
    for k in range(13):
        f = shr.FIG6 / f"mcmc_results_k{k:02d}.npz"
        if f.exists():
            b = shr.load_bin(shr.FIG6, k)
            b["f_ml"] = np.asarray(np.load(f, allow_pickle=True)["f_ml"], float)
            fig6[k] = b
    present = [k for k, b in clean.items() if b is not None]
    out["ics_columns"] = ics_tags(clean[present[0]]["labels"]) if present else []
    out["ics"] = {"bins": {k: ics_bin(clean[k], fig6.get(k), clean_a5.get(k)) for k in present},
                  "bands": {n: ics_band(clean, BANDS[n]) for n in bands}}
    hc = {}
    for n in bands:
        tags, J = halo_band(clean, BANDS[n])
        if J is None:
            continue
        entry = {"ratio_joint": {t: shr.pct(J[:, j] / J[:, 0]) for j, t in enumerate(tags[1:], 1)},
                 "pieces": {t: shr.pct(J[:, j]) for j, t in enumerate(tags)}}
        t5, J5 = halo_band(clean_a5, BANDS[n]) if clean_a5 else (None, None)
        if J5 is not None and t5 == tags:
            entry["shift_from_a5_in_a5c_sigma"] = {
                t: float((np.median(J[:, j]) - np.median(J5[:, j])) / np.std(J[:, j])) for j, t in enumerate(tags)}
        hc[n] = entry
    out["halo_clean"] = hc
    out["correlations"] = {k: correlations(clean[k]) for k in SIGNAL if clean.get(k) is not None}
    out["two_dlnL"] = {"vs_a5": two_dlnl(data, a5), "vs_fig6": two_dlnl(data, shr.FIG6)}

    parent, coords, roi = a5b.roi_and_coords()
    w4 = a5b.psi_weights("A4", parent, coords, roi)
    w5 = a5b.psi_weights("A5", parent, coords, roi)
    sph = {}
    for n in bands:
        r = a5b.sphericity_band(runs / f"{a4_prefix}_data", data, BANDS[n], w4, w5)
        if r is not None:
            sph[n] = r
    out["sphericity"] = {"a4_run": str(runs / f"{a4_prefix}_data"), "bands": sph}
    out["reading"] = reading(sph.get("10-40"))

    if asim is not None and asim.exists():
        halo_ok = out["halo"]["asimov"]["pass_recovery"]
        ics_a = ics_asimov(asim)
        sv = {}
        for n in ("10-40", "k04", "k05", "k06"):
            r = a5b.sphericity_band(runs / f"{a4_prefix}_asimov", asim, BANDS[n], w4, w5)
            if r is not None:
                sv[n] = r
        sph_ok = a5b.asimov_pass({"bands": sv})
        conv = out["halo"].get("convergence")
        conv_a = None
        if conv is not None:
            asim_conv = {k: v for k, v in conv.items() if k.startswith(asimov_run + ":")}
            conv_a = converged(asim_conv)
            conv_a["pass"] = bool(len(asim_conv) == 3 and not conv_a["not_converged"])
        out["asimov"] = {"halo_pass": bool(halo_ok), "ics": ics_a, "ics_pass": ics_a["pass_recovery"],
                         "sphericity_validation": {"pass": bool(sph_ok), "bands": sv},
                         "convergence": conv_a,
                         "pass": bool(halo_ok and ics_a["pass_recovery"] and sph_ok
                                      and (conv_a is None or conv_a["pass"]))}
        if conv_a is None:
            out["asimov"]["note"] = "no logs given: convergence (N/tau >= 50) not checked, pass is provisional"
    if out["halo"].get("convergence") is not None:
        out["convergence_all"] = converged(out["halo"]["convergence"])
    out["fallback"] = fallback(out)
    return out


def fallback(r: dict) -> dict:
    """Scope Sec. 4 fallback (two ICS columns, |l| 0-20 and 20-180): triggered by a failed
    Asimov or by a data ICS column on its zero bound in k04-k06."""
    bound = {k: r["ics"]["bins"][k]["on_bound"] for k in SIGNAL
             if k in r["ics"]["bins"] and r["ics"]["bins"][k]["on_bound"]}
    asim = r.get("asimov")
    failed = asim is not None and not asim["pass"]
    return {"triggered": bool(failed or bound), "asimov_failed": bool(failed),
            "ics_columns_on_bound_k04_k06": {int(k): v for k, v in bound.items()},
            "asimov_available": asim is not None}


def print_summary(r: dict) -> None:
    shr.print_summary(r["halo"])
    if "asimov" in r:
        a = r["asimov"]
        print(f"A5c Asimov: halo {a['halo_pass']}, ICS columns {a['ics_pass']}, sphericity validation "
              f"{a['sphericity_validation']['pass']}, convergence "
              f"{'not checked' if a['convergence'] is None else a['convergence']['pass']}  => PASS {a['pass']}")
        for row in a["ics"]["bins"]:
            if row.get("missing"):
                print(f"  ICS k{row['k']:02d} missing")
                continue
            print(f"  ICS k{row['k']:02d} truth {row['truth']:.3f}: " + "  ".join(
                f"{t} {v['p50']:.3f}+-{v['sigma']:.3f} ({v['pull']:+.2f}s)" for t, v in row["columns"].items()))
    print("ICS columns per bin (clean chains): " + ", ".join(r["ics_columns"]))
    for k, row in r["ics"]["bins"].items():
        ref = row.get("fig6_ics", {}).get("p16_p50_p84")
        print(f"  k{k:02d} " + "  ".join(f"{t} {v[1]:.3f} [{v[0]:.3f}, {v[2]:.3f}]" for t, v in row["columns"].items())
              + (f"   fig6 {ref[1]:.3f}" if ref else "") + (f"   on bound: {row['on_bound']}" if row["on_bound"] else ""))
    for n, band in r["ics"]["bands"].items():
        if band and band["ratio_joint"]:
            print(f"  ICS {n} GeV ratios to {r['ics_columns'][0]}: " + "  ".join(
                f"{t} {v[1]:.2f} [{v[0]:.2f}, {v[2]:.2f}]" for t, v in band["ratio_joint"].items()))
    for n, b in r["sphericity"]["bands"].items():
        print(f"sphericity {n}: chi2 {b['chi2_a5_cov']:.1f}/{b['dof']} (A5c cov), {b['chi2_total_cov']:.1f}/{b['dof']} "
              f"(total, p {b['p_total_cov']:.2g})  obs/pred: " + "  ".join(
                  f"{t} {v['obs_over_pred'][1]:.2f} ({v['pull_total']:+.1f})" for t, v in b["pieces"].items()))
    d = r["two_dlnL"]
    print(f"2dlnL 10-40 GeV: vs A5 {d['vs_a5']['10-40']}, vs fig6 {d['vs_fig6']['10-40']}  (diagnostic)")
    print(f"reading (10-40 GeV, total cov): {r['reading']['outcome']}")
    fb = r["fallback"]
    print(f"fallback (two ICS columns) triggered: {fb['triggered']}  (Asimov failed {fb['asimov_failed']}, "
          f"ICS columns on bound k04-k06 {fb['ics_columns_on_bound_k04_k06'] or 'none'})")


def check_a5(r: dict) -> bool:
    ok = True
    got = r["halo"]["bands"]["10-40"]["ratios"]["joint"]
    for t, (lo, med, hi) in A5_EXPECT_JOINT_10_40.items():
        g = got[t]
        match = all(abs(round(x, 2) - e) <= 0.01 for x, e in zip(g, (lo, med, hi)))
        print(f"A5 regression {t}: {g[1]:.2f} [{g[0]:.2f}, {g[2]:.2f}], NOTES {med} [{lo}, {hi}]  {'OK' if match else 'MISMATCH'}")
        ok &= match
    b = r["sphericity"]["bands"]["10-40"]
    for key, e in A5_EXPECT_CHI2.items():
        match = abs(round(b[key], 1) - e) <= 0.1
        print(f"A5 regression {key}: {b[key]:.1f}, NOTES {e}  {'OK' if match else 'MISMATCH'}")
        ok &= match
    return bool(ok)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=a5b.RUNS, help="local copy of mcmc/pixelwise_r2")
    ap.add_argument("--data-run", default="r2_icssplit_data")
    ap.add_argument("--asimov-run", default="r2_icssplit_asimov")
    ap.add_argument("--a4", default="r2_psi", help="A4 run prefix (shells for the sphericity prediction)")
    ap.add_argument("--a5", default="r2_lonlat", help="A5 run prefix (reference)")
    ap.add_argument("--logs", default=None, help="glob of the array's job logs, for convergence")
    ap.add_argument("--out", type=Path, default=None, help="write the report JSON here")
    ap.add_argument("--check-a5", action="store_true",
                    help="run on the A5 chains and assert NOTES secs. 13 and 15 (writes nothing unless --out)")
    a = ap.parse_args(argv)
    if a.check_a5:
        a.data_run, a.asimov_run = f"{a.a5}_data", f"{a.a5}_asimov"
    r = report(a.runs, a.data_run, a.asimov_run, a.a4, a.a5, a.logs)
    print_summary(r)
    if a.out:
        a.out.write_text(json.dumps(r, indent=1, default=float))
        print("wrote", a.out)
    if a.check_a5 and not check_a5(r):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
