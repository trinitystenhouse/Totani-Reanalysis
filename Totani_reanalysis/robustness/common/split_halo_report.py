#!/usr/bin/env python3
r"""
Report for any split-halo fit (A1, A4, A5): per-piece coefficients, ratios to the inner
piece, 2 Delta lnL against the published single halo, Asimov recovery and convergence.
See the scope note Sec. 5.

Band ratios ("summed over 10-40 GeV" = k04-k06, "2-10 GeV" = k01-k03) are
  sum_k c_piece(k) / sum_k c_inner(k)
formed from posterior samples. Two versions are written:
  indep  each piece's samples are drawn independently (shuffled) within each bin. This is
         the definition used for A1 in the working notes (not distributed) sec. 10 and reproduces 1.35 [1.26, 1.43]
         and 1.72 [1.57, 1.86] from the A1 chains (--check-a1). It ignores the
         within-bin covariance between pieces.
  joint  pieces taken from the same posterior sample, so the within-bin covariance is
         kept. Bins are separate runs, so samples are paired across bins by index.
Per-bin ratios (same two versions) are also given.

2 Delta lnL = 2 (lnL_ML split - lnL_ML fig6) on identical pixels. A template-level
diagnostic, not a significance. MCMC ML values carry noise at the few-unit level.

Usage
  python split_halo_report.py --data <run dir> --asimov <run dir> --tag A4 \
      --logs '<mount>/logs/r2_latband.o<jobid>.*' --out A4_psi_split.json
  python split_halo_report.py --data <A1 data dir> --check-a1
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FIG6 = REPO / "pixelwise_mcmc/pixelwise_mcmc_results_fig6"
PREFIX = "nfw_rho2split_"
TRUTH = {4: 0.35339, 5: 0.39684, 6: 0.30031}  # fig6 halo f_ml, the Asimov truth
BANDS = {"10-40": (4, 5, 6), "2-10": (1, 2, 3)}
NEG_KEYS = ("nfw", "fb_neg")
# Halo-weighted mean psi of each piece in the ROI (fig6 halo model, k05, edep mask),
# from make_split_halo_templates.py --shares 5
MEAN_PSI = {
    "b00_20": 24.5, "b20_40": 37.7, "b40_90": 55.1,
    "psi00_20": 15.5, "psi20_30": 24.9, "psi30_45": 37.2, "psi45_180": 54.9,
    "b00_20_l00_20": 17.3, "b00_20_l20_40": 32.0, "b00_20_l40_180": 50.5,
    "b20_90_l00_20": 34.3, "b20_90_l20_40": 44.5, "b20_90_l40_180": 58.7,
}
A1_EXPECT = {"10-40": [(1.26, 1.35, 1.43), (1.57, 1.72, 1.86)]}


def load_bin(run: Path, k: int):
    f = run / f"mcmc_results_k{k:02d}.npz"
    if not f.exists():
        return None
    d = np.load(f, allow_pickle=True)
    labels = [str(x) for x in d["labels"]]
    return {"labels": labels, "chain": np.asarray(d["chain"], float).reshape(-1, len(labels)),
            "p16": np.asarray(d["f_p16"], float), "p50": np.asarray(d["f_p50"], float),
            "p84": np.asarray(d["f_p84"], float), "lnL": float(d["loglike_ml"]),
            "E": float(d["Ectr_mev"]) / 1e3}


def piece_tags(labels):
    return [l[len(PREFIX):-len("_psf")] for l in labels if l.startswith(PREFIX)]


def piece_samples(b, tags):
    idx = [b["labels"].index(PREFIX + t + "_psf") for t in tags]
    return b["chain"][:, idx]


def pct(x):
    return [float(v) for v in np.percentile(x, [16, 50, 84])]


def band_ratios(bins, ks, tags, rng):
    """Ratios of band-summed coefficients to the inner piece, indep and joint."""
    S = [piece_samples(bins[k], tags) for k in ks if bins.get(k) is not None]
    if len(S) != len(ks):
        return None
    m = min(len(s) for s in S)
    joint = sum(s[:m] for s in S)
    indep = np.zeros((m, len(tags)))
    for s in S:
        for j in range(len(tags)):
            indep[:, j] += rng.permutation(s[:m, j])
    return {mode: {t: pct(arr[:, j] / arr[:, 0]) for j, t in enumerate(tags[1:], 1)}
            for mode, arr in (("indep", indep), ("joint", joint))}


def per_bin(b, tags, rng):
    s = piece_samples(b, tags)
    out = {"pieces": {}, "ratio_indep": {}, "ratio_joint": {}}
    for j, t in enumerate(tags):
        i = b["labels"].index(PREFIX + t + "_psf")
        out["pieces"][t] = {"p16": b["p16"][i], "p50": b["p50"][i], "p84": b["p84"][i]}
    for j, t in enumerate(tags[1:], 1):
        if np.median(s[:, 0]) <= 0:
            continue
        out["ratio_joint"][t] = pct(s[:, j] / s[:, 0])
        out["ratio_indep"][t] = pct(rng.permutation(s[:, j]) / s[:, 0])
    return out


def on_bounds(b):
    """Non-negative templates consistent with their zero bound: median within half the
    16-84 width of zero. (An absolute threshold misflags templates with large counts
    normalisations, such as Loop I at ~2e16 counts.)"""
    return [l for l, v, lo, hi in zip(b["labels"], b["p50"], b["p16"], b["p84"])
            if not l.startswith(NEG_KEYS) and v < 0.5 * (hi - lo)]


def convergence(log_glob):
    out = {}
    for f in sorted(glob.glob(log_glob)):
        txt = Path(f).read_text(errors="replace")
        task = re.search(r"task (\d+): (\S+)\s+bin k=(\d+)", txt)
        tau = re.findall(r"autocorr status: (\w+) \(min N/tau=([\d.]+)\)", txt)
        if task:
            key = f"{task.group(2)}:k{int(task.group(3)):02d}"
            out[key] = {"task": int(task.group(1)),
                        "status": tau[-1][0] if tau else "missing",
                        "min_N_tau": float(tau[-1][1]) if tau else None}
    return out


def asimov_check(run: Path, rng):
    rows, ok = [], True
    for k, truth in TRUTH.items():
        b = load_bin(run, k)
        if b is None:
            rows.append({"k": k, "missing": True})
            ok = False
            continue
        tags = piece_tags(b["labels"])
        row = {"k": k, "truth": truth, "pieces": {}}
        for t in tags:
            i = b["labels"].index(PREFIX + t + "_psf")
            sig = 0.5 * (b["p84"][i] - b["p16"][i])
            z = (b["p50"][i] - truth) / sig
            row["pieces"][t] = {"p50": b["p50"][i], "sigma": sig, "pull": z, "within_1sigma": bool(abs(z) <= 1)}
            ok &= abs(z) <= 1
        rows.append(row)
    return {"pass_recovery": bool(ok), "bins": rows}


def report(data: Path, asimov: Path | None, fig6: Path, log_glob: str | None, seed: int):
    rng = np.random.default_rng(seed)
    bins = {k: load_bin(data, k) for k in range(13)}
    present = [k for k, b in bins.items() if b is not None]
    if not present:
        raise SystemExit(f"no results in {data}")
    tags = piece_tags(bins[present[0]]["labels"])
    out = {"run": str(data), "pieces": tags, "inner_piece": tags[0],
           "mean_psi_deg": {t: MEAN_PSI.get(t) for t in tags}, "bins": [], "bands": {},
           "note": "statistical errors only, template-level, within the fig6 foreground model; "
                   "2 Delta lnL is a diagnostic, not a significance"}
    two_dlnl = {}
    for k in present:
        b = bins[k]
        row = {"k": k, "E_GeV": b["E"], **per_bin(b, tags, rng), "on_bound": on_bounds(b)}
        f6 = fig6 / f"mcmc_results_k{k:02d}.npz"
        if f6.exists():
            lnl6 = float(np.load(f6, allow_pickle=True)["loglike_ml"])
            row["two_dlnL"] = 2.0 * (b["lnL"] - lnl6)
            two_dlnl[k] = row["two_dlnL"]
        out["bins"].append(row)
    for name, ks in BANDS.items():
        out["bands"][name] = {"bins": list(ks), "ratios": band_ratios(bins, ks, tags, rng),
                              "two_dlnL": sum(two_dlnl[k] for k in ks) if all(k in two_dlnl for k in ks) else None}
    out["two_dlnL_all_bins"] = sum(two_dlnl.values()) if len(two_dlnl) == 13 else None
    out["missing_bins"] = [k for k in range(13) if bins[k] is None]
    if asimov is not None:
        out["asimov"] = asimov_check(asimov, rng)
    if log_glob:
        out["convergence"] = convergence(log_glob)
    return out


def print_summary(r):
    tags = r["pieces"]
    print(f"run {r['run']}  pieces {', '.join(tags)}  (ratios to {tags[0]})")
    if "asimov" in r:
        print(f"Asimov recovery pass: {r['asimov']['pass_recovery']}")
        for row in r["asimov"]["bins"]:
            if row.get("missing"):
                print(f"  k{row['k']:02d} missing")
                continue
            print(f"  k{row['k']:02d} truth {row['truth']:.3f}: " + "  ".join(
                f"{t} {v['p50']:.3f}+-{v['sigma']:.3f} ({v['pull']:+.2f}s)" for t, v in row["pieces"].items()))
    print("E GeV  " + "  ".join(f"{t:>16s}" for t in tags) + "   2dlnL")
    for row in r["bins"]:
        cells = "  ".join(f"{row['pieces'][t]['p50']:7.3f}+-{0.5 * (row['pieces'][t]['p84'] - row['pieces'][t]['p16']):.3f}"
                          for t in tags)
        print(f"{row['E_GeV']:6.1f} {cells}   {row.get('two_dlnL', float('nan')):7.1f}"
              + (f"   on bound: {','.join(row['on_bound'])}" if row["on_bound"] else ""))
    for name, band in r["bands"].items():
        if band["ratios"] is None:
            print(f"{name} GeV: bins missing")
            continue
        for mode in ("indep", "joint"):
            print(f"{name} GeV {mode}: " + "  ".join(
                f"{t} {v[1]:.2f} [{v[0]:.2f}, {v[2]:.2f}]" for t, v in band["ratios"][mode].items()))
        if band["two_dlnL"] is not None:
            print(f"{name} GeV 2dlnL {band['two_dlnL']:.1f}")
    if r.get("two_dlnL_all_bins") is not None:
        print(f"all bins 2dlnL {r['two_dlnL_all_bins']:.1f}")
    if "convergence" in r:
        bad = {k: v for k, v in r["convergence"].items() if v["status"] != "achieved" or (v["min_N_tau"] or 0) < 50}
        taus = [v["min_N_tau"] for v in r["convergence"].values() if v["min_N_tau"]]
        print(f"convergence: {len(r['convergence'])} logs, N/tau {min(taus, default=0):.0f}-{max(taus, default=0):.0f}, "
              f"not converged: {sorted(bad) or 'none'}")


def check_a1(r) -> bool:
    ok = True
    for j, (lo, med, hi) in enumerate(A1_EXPECT["10-40"]):
        t = r["pieces"][j + 1]
        got = r["bands"]["10-40"]["ratios"]["indep"][t]
        match = all(abs(round(g, 2) - e) <= 0.01 for g, e in zip(got, (lo, med, hi)))
        print(f"A1 regression {t}: got {got[1]:.2f} [{got[0]:.2f}, {got[2]:.2f}], "
              f"NOTES {med} [{lo}, {hi}]  {'OK' if match else 'MISMATCH'}")
        ok &= match
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="data run directory (mcmc_results_kNN.npz)")
    ap.add_argument("--asimov", type=Path, default=None, help="Asimov run directory (k04-k06)")
    ap.add_argument("--fig6", type=Path, default=FIG6, help="published single-halo results, for 2 Delta lnL")
    ap.add_argument("--logs", default=None, help="glob of the array's job logs, for convergence")
    ap.add_argument("--out", type=Path, default=None, help="write the report JSON here")
    ap.add_argument("--seed", type=int, default=0, help="rng seed for the indep shuffles")
    ap.add_argument("--check-a1", action="store_true", help="assert the A1 numbers in the working notes (not distributed) sec. 10")
    a = ap.parse_args(argv)
    r = report(a.data, a.asimov, a.fig6, a.logs, a.seed)
    print_summary(r)
    if a.out:
        a.out.write_text(json.dumps(r, indent=1))
        print("wrote", a.out)
    if a.check_a1 and not check_a1(r):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
