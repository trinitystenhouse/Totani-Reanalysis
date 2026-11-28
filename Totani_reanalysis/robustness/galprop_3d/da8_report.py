#!/usr/bin/env python3
r"""
D-A8 report (the scope note Sec. 5): the Cholis et al. components on each GALPROP v57 3D
foreground. Reuses the A8 report code (a8_cholis_templates.pulls, _clean, merge_json) unchanged.

Gate first (scope Sec. 4, fixed 2026-10-22): on the SA50 (ii-3D) Asimov mock, fits (ii-3D) and
(iii-3D) at k04-k06 must return the halo, and every A5 piece in (iii-3D), within 1 sigma of the fig6
truth (sigma = half the 16-84 width of the load_clean chains), and every gate task must show
N/tau >= 50 in its job log (--logs). Without the logs the gate is not passed. If the gate is not
passed nothing else is read and the exit code is 2.

Then, per 3D model (named on every number):
  - halo coefficient at k03-k07 in (ii-3D), its ratio to A8 (ii) on the 2012 baseline and to the
    model's own fit without their components (separate fits, so independent draws)
  - 2 Delta lnL of (ii-3D) against the model's own fit, same pixels (a diagnostic, never a
    significance): do their components still improve the fit?
  - their three coefficients against A8 (ii)
  - for SA50: the six (iii-3D) pieces, their 10-40 GeV ratios to the |b| 10-20, |l| < 20 piece
    (joint), whether that piece keeps a 20.8 GeV peak, and the A5b sphericity test when a psi-shell
    (A4-type) fit on the same foreground is given with --a4-run (none is in the D-A8 run list)
Output DA8_cholis_3d.json (key "fits"), figure robustness/galprop_3d/figures/da8_cholis_3d.pdf.
Statistical only, template-level, within each 3D foreground model.

Usage (from Totani_reanalysis/, chains copied to r2cache/):
    python3 robustness/galprop_3d/da8_report.py --logs '<r2cache>/logs/r2_latband.o<jobid>.*'
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "common"))  # shared code
import a8_cholis_templates as a8  # noqa: E402
import da8_configs as dc  # noqa: E402
import split_halo_report as shr  # noqa: E402

OUT = HERE / "DA8_cholis_3d.json"
FIG = HERE / "figures" / "da8_cholis_3d.pdf"
NTAU_MIN = 50.0
STATS = "statistical only, template-level, within each 3D foreground model (named on every entry)"
PEAK_PIECE = "nfw_rho2split_b00_20_l00_20_psf"
READING = ("the scope note D3 (D-A8): does a 20.8 GeV peak at |b| 10-20, |l| < 20 survive, and do "
           "their components still improve the fit once the foreground is 3D (2 Delta lnL of (ii-3D) "
           "against the model's own fit, a diagnostic)? Each number against A8 on the 2012 baseline.")


# ----------------------------------------------------------------------------- gate

def convergence_rows(log_glob: str | None, runs_bins) -> dict:
    """N/tau of each (run, k) from the job logs. Missing logs or tasks fail."""
    conv = shr.convergence(log_glob) if log_glob else {}
    out, ok = {}, bool(log_glob)
    for run, k in runs_bins:
        c = conv.get(f"{run}:k{k:02d}")
        good = bool(c and c["min_N_tau"] is not None and c["min_N_tau"] >= NTAU_MIN)
        out[f"{run}:k{k:02d}"] = c or {"status": "no log"}
        ok &= good
    return {"pass": bool(ok), "checked": bool(log_glob), "tasks": out}


def gate(runs: Path, log_glob: str | None, gate_model: str = dc.GATE_MODEL) -> dict:
    r_ii = dc.run_name("ii", gate_model, "asimov")
    r_iii = dc.run_name("iii", gate_model, "asimov")
    g_ii = a8.pulls(runs / r_ii, [dc.HALO])
    g_iii = a8.pulls(runs / r_iii, dc.A5_LABELS)
    conv = convergence_rows(log_glob, [(r, k) for r in (r_ii, r_iii) for k in dc.GATE_BINS])
    return {"criterion": "the scope note Sec. 4 (fixed 2026-10-22)", "model": gate_model,
            "runs": [r_ii, r_iii], "pulls_ii": g_ii, "pulls_iii": g_iii, "convergence": conv,
            "pass": bool(g_ii["pass"] and g_iii["pass"] and conv["pass"])}


# ----------------------------------------------------------------------------- data

def _samples(run: Path, k: int, label: str):
    b = a8._clean(run, k)
    if b is None or label not in b["labels"]:
        return None, None
    return b["chain"][:, b["labels"].index(label)], b


def indep_ratio(x, y, rng):
    """Ratio of two separate fits' posteriors: independent draws, common length."""
    n = min(len(x), len(y))
    return shr.pct(rng.choice(x, n, replace=False) / rng.choice(y, n, replace=False))


def model_ii(model: str, runs: Path, a8_runs: Path, root: Path, rng) -> dict:
    row = dc.MODELS[model]
    run3d = runs / dc.run_name("ii", model, "data")
    own = root / row["own_fit_run"]
    out = {"model": model, "galdef": row["galdef"], "run": run3d.name, "own_fit": row["own_fit_run"], "bins": {}}
    for k in dc.II_BINS:
        x, b = _samples(run3d, k, dc.HALO)
        if x is None:
            out["bins"][f"k{k:02d}"] = {"missing": True}
            continue
        r = {"E_GeV": b["E"], "halo": shr.pct(x), "lnL": b["lnL"]}
        xa8, ba8 = _samples(a8_runs / "r2_cholis_ii_data", k, dc.HALO)
        if xa8 is not None:
            r["halo_over_A8_ii"] = indep_ratio(x, xa8, rng)
        xo, bo = _samples(own, k, dc.HALO)
        if xo is not None:
            r["halo_over_own_fit"] = indep_ratio(x, xo, rng)
            r["two_dlnL_vs_own_fit"] = 2.0 * (b["lnL"] - bo["lnL"])
        r["cholis"] = {}
        for lab in dc.CHOLIS:
            c, _ = _samples(run3d, k, lab)
            ca8, _ = _samples(a8_runs / "r2_cholis_ii_data", k, lab)
            r["cholis"][lab] = {"3d": shr.pct(c) if c is not None else None,
                                "A8": shr.pct(ca8) if ca8 is not None else None}
        out["bins"][f"k{k:02d}"] = r
    dl = [v["two_dlnL_vs_own_fit"] for v in out["bins"].values() if "two_dlnL_vs_own_fit" in v]
    out["two_dlnL_vs_own_fit_sum_k03_k07"] = float(sum(dl)) if len(dl) == len(dc.II_BINS) else None
    return out


def peak_check(run: Path, rng, ks=dc.II_BINS, k_peak=5) -> dict:
    """Is the |b| 10-20, |l| < 20 piece's coefficient largest at 20.8 GeV (k05)? Bins are separate
    runs, so P(local maximum) uses independent draws."""
    S = {k: _samples(run, k, PEAK_PIECE)[0] for k in ks}
    S = {k: v for k, v in S.items() if v is not None}
    if not {k_peak - 1, k_peak, k_peak + 1} <= set(S):
        return {"available": False}
    p50 = {f"k{k:02d}": float(np.median(v)) for k, v in S.items()}
    n = min(len(S[k]) for k in (k_peak - 1, k_peak, k_peak + 1))
    lo, mid, hi = (rng.choice(S[k], n, replace=False) for k in (k_peak - 1, k_peak, k_peak + 1))
    return {"available": True, "piece": PEAK_PIECE, "p50": p50,
            "argmax_k": max(p50, key=p50.get), "P_local_max_at_k05": float(np.mean((mid > lo) & (mid > hi)))}


def model_iii(model: str, runs: Path, a8_runs: Path, a4_run: Path | None, rng) -> dict:
    import a5b_shape
    run3d = runs / dc.run_name("iii", model, "data")
    out = {"model": model, "galdef": dc.MODELS[model]["galdef"], "run": run3d.name, "bins": {}}
    for k in dc.III_BINS:
        b = a8._clean(run3d, k)
        if b is None:
            continue
        out["bins"][f"k{k:02d}"] = {"E_GeV": b["E"], **{
            lab: shr.pct(b["chain"][:, b["labels"].index(lab)]) for lab in dc.A5_LABELS + dc.CHOLIS}}
    tags, S = a5b_shape.band_samples(run3d, (4, 5, 6))
    if S is not None:
        out["band_10_40"] = {t: shr.pct(S[:, j]) for j, t in enumerate(tags)}
        out["ratio_10_40_joint"] = {t: shr.pct(S[:, j] / S[:, 0]) for j, t in enumerate(tags[1:], 1)}
    out["peak_20p8"] = peak_check(run3d, rng)
    out["peak_20p8_A8"] = peak_check(a8_runs / "r2_cholis_iii_data", rng)
    if a4_run is None:
        out["sphericity"] = {"available": False,
                             "why": "needs a psi-shell (A4-type) fit on the same 3D foreground, not in the D-A8 run list"}
    else:
        parent, coords, roi = a5b_shape.roi_and_coords()
        w4 = a5b_shape.psi_weights("A4", parent, coords, roi)
        w5 = a5b_shape.psi_weights("A5", parent, coords, roi)
        out["sphericity"] = a5b_shape.sphericity_band(a4_run, run3d, (4, 5, 6), w4, w5)
    return out


def figure(res: dict, path: Path = FIG) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for m, r in res["ii"].items():
        pts = [(v["E_GeV"], *v["halo"]) for v in r["bins"].values() if not v.get("missing")]
        if pts:
            E, lo, mid, hi = np.array(pts).T
            ax.errorbar(E, mid, yerr=[mid - lo, hi - mid], marker="o", ms=3, capsize=2, label=f"(ii-3D) {m}")
    ax.set_xscale("log")
    ax.set_xlabel("E [GeV]")
    ax.set_ylabel("halo coefficient (pole-normalised rho^2)")
    ax.legend(fontsize=7)
    ax.set_title("D-A8, statistical only, within each 3D foreground", fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def data_summary(runs: Path, a8_runs: Path, root: Path, models, a4_run, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    res = {"reading": READING, "statistics": STATS, "ii": {}, "iii": {}}
    for m in models:
        res["ii"][m] = model_ii(m, runs, a8_runs, root, rng)
    if dc.SPLIT_MODEL in models:
        res["iii"][dc.SPLIT_MODEL] = model_iii(dc.SPLIT_MODEL, runs, a8_runs, a4_run, rng)
    return res


# ----------------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=a8.RUNS, help="dir holding the r2_cholis3d_* runs")
    ap.add_argument("--a8-runs", type=Path, default=None, help="dir holding r2_cholis_*_data (default --runs)")
    ap.add_argument("--root", type=Path, default=dc.REPO, help="where each model's own_fit_run is")
    ap.add_argument("--logs", default=None, help="glob of the array's job logs (N/tau, required for the gate)")
    ap.add_argument("--models", default=",".join(dc.MODELS_3D))
    ap.add_argument("--a4-run", type=Path, default=None, help="psi-shell fit on the SA50 foreground, for sphericity")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--fig", type=Path, default=FIG)
    a = ap.parse_args(argv)

    g = gate(a.runs, a.logs)
    print(f"gate ({g['model']}): pulls (ii-3D) {'PASS' if g['pulls_ii']['pass'] else 'FAIL'}, "
          f"(iii-3D) {'PASS' if g['pulls_iii']['pass'] else 'FAIL'}, N/tau >= {NTAU_MIN:.0f} "
          f"{'PASS' if g['convergence']['pass'] else ('FAIL' if g['convergence']['checked'] else 'NOT CHECKED (no --logs)')}")
    for name in ("pulls_ii", "pulls_iii"):
        for row in g[name]["bins"]:
            if row.get("missing"):
                print(f"  {name} k{row['k']:02d} missing")
                continue
            print(f"  {name} k{row['k']:02d} " + "  ".join(
                f"{lab.replace('nfw_rho2split_', '')[:16]} {v['p50']:.3f} ({v['pull']:+.2f})" for lab, v in row["pieces"].items()))
    out = {"gate": g, "statistics": STATS}
    if not g["pass"]:
        print("D-A8 gate not passed: data results are not read (scope Sec. 4).")
        a8.merge_json(a.out, {"fits": out})
        return 2
    models = [m for m in a.models.split(",") if m]
    for m in models:
        dc.validate_model(m)
    out["data"] = data_summary(a.runs, a.a8_runs or a.runs, a.root, models, a.a4_run, a.seed)
    a8.merge_json(a.out, {"fits": out})
    figure(out["data"], a.fig)
    print("wrote", a.out, "and", a.fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
