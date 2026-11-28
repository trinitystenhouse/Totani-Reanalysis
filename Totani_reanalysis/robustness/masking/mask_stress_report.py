#!/usr/bin/env python3
r"""
Report for the mask stress test (the scope note, test C).

Reads the pixelwise runs r2_mask_<name>/mcmc_results_kNN.npz and, per mask and energy bin,
compares the halo coefficient with the `default` rerun (published mask, same code and templates):

    Delta     = c_mask - c_default                       (posterior medians)
    sigma_exp = sqrt(sigma_mask^2 - sigma_default^2)     (scatter expected from removing pixels)

sigma = half the 16-84 width. The masked data are a subset of the default data, so sigma_exp is
the spread of Delta expected from the removed pixels alone. If sigma_mask <= sigma_default the
ratio is undefined and is reported as null. The same is done for the 10-40 GeV sum (k04-k06),
from independent draws of each bin's chain (each bin is an independent fit). ICS and point-source
shifts are reported alongside.

Pass checks (scope Sec. 4): the default rerun's halo median within 1% of the published fig6
median in every bin, and every task N/tau >= 50 (parsed from the job logs if --job-id is given).

Usage (from Totani_reanalysis/):
    python3 robustness/masking/mask_stress_report.py --job-id <the cluster job id>
Writes robustness/masking/C_mask_stress.json and robustness/masking/figures/mask_stress.pdf.
"""
from __future__ import annotations

import argparse
import json
import re
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MOUNT = Path(os.environ.get("HALO_LOCAL_DATA") or REPO.parent / "local_data") / "cluster_mirror"
RUNS = MOUNT / "Totani_reanalysis" / "mcmc" / "pixelwise_r2"
LOGS = MOUNT / "logs"
FIG6 = REPO / "pixelwise_mcmc" / "pixelwise_mcmc_results_fig6"
OUT_JSON = HERE / "C_mask_stress.json"
OUT_FIG = HERE / "figures" / "mask_stress.pdf"

HALO = "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf"
TRACK = {"halo": HALO, "ics": "ics_psf", "ps": "ps"}
MASKS = ["t3e9_r1", "t1e9_r1", "t3e10_r1", "t3e10_rflux", "all_r1", "all_edep3"]
BAND = (4, 5, 6)  # 12.3, 20.8, 35.1 GeV
# categorical slots 1-6 in fixed order, with marker shape as secondary encoding
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
MARKERS = ["o", "s", "^", "v", "D", "P"]


def load(d: Path, k: int):
    p = d / f"mcmc_results_k{k:02d}.npz"
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=True)
    labels = [str(x) for x in z["labels"]]
    return {"labels": labels, "p16": z["f_p16"], "p50": z["f_p50"], "p84": z["f_p84"],
            "chain": z["chain"] if "chain" in z.files else None, "E_gev": float(z["Ectr_mev"]) / 1e3}


def summary(r, lab):
    j = r["labels"].index(lab)
    return float(r["p50"][j]), 0.5 * float(r["p84"][j] - r["p16"][j])


def shift(rm, rd, lab):
    cm, sm = summary(rm, lab)
    cd, sd = summary(rd, lab)
    var = sm ** 2 - sd ** 2
    se = float(np.sqrt(var)) if var > 0 else None
    return {"c_mask": cm, "sigma_mask": sm, "c_default": cd, "sigma_default": sd,
            "delta": cm - cd, "rel_delta": (cm - cd) / cd if cd else None,
            "sigma_exp": se, "delta_over_sigma_exp": (cm - cd) / se if se else None}


def band_samples(runs, lab, rng, n=40000):
    tot = np.zeros(n)
    for r in runs:
        j = r["labels"].index(lab)
        flat = r["chain"][..., j].ravel()
        tot += rng.choice(flat, n)
    return tot


def parse_logs(job_id: str):
    out = {}
    for f in sorted(LOGS.glob(f"r2_latband.o{job_id}.*")):
        txt = f.read_text(errors="ignore")
        m = re.search(r"task \d+: (\S+)\s+bin k=(\d+)", txt)
        t = re.findall(r"min N/tau=([0-9.]+)", txt)
        if m:
            out[f"{m.group(1)}:k{int(m.group(2)):02d}"] = float(t[-1]) if t else None
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", type=Path, default=RUNS)
    ap.add_argument("--job-id", default=None, help="the cluster array job id, for N/tau from the logs")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(20261020)

    default = {k: load(a.runs_dir / "r2_mask_default", k) for k in range(13)}
    fig6 = {k: load(FIG6, k) for k in range(13)}
    out = {"runs_dir": "cluster_mirror/Totani_reanalysis/mcmc/pixelwise_r2", "masks": {}}

    # default rerun against the published fig6 run
    chk = {}
    for k, r in default.items():
        if r is None:
            continue
        c, _ = summary(r, HALO)
        c6, _ = summary(fig6[k], HALO)
        chk[f"k{k:02d}"] = {"rerun": c, "fig6": c6, "rel": c / c6 - 1}
    out["check_default_vs_fig6"] = {
        "bins": chk,
        "within_1pct_every_bin": bool(chk) and all(abs(v["rel"]) <= 0.01 for v in chk.values()),
        "n_bins": len(chk),
    }

    for name in MASKS:
        per = {}
        for k in range(13):
            rm, rd = load(a.runs_dir / f"r2_mask_{name}", k), default[k]
            if rm is None or rd is None:
                continue
            per[f"k{k:02d}"] = {"E_gev": rm["E_gev"], **{t: shift(rm, rd, lab) for t, lab in TRACK.items()}}
        entry = {"bins": per}
        rms = [load(a.runs_dir / f"r2_mask_{name}", k) for k in BAND]
        rds = [default[k] for k in BAND]
        if all(r is not None and r["chain"] is not None for r in rms + rds):
            sm, sd = band_samples(rms, HALO, rng), band_samples(rds, HALO, rng)
            wm = 0.5 * float(np.subtract(*np.percentile(sm, [84, 16])))
            wd = 0.5 * float(np.subtract(*np.percentile(sd, [84, 16])))
            d = float(np.median(sm) - np.median(sd))
            se = float(np.sqrt(wm ** 2 - wd ** 2)) if wm > wd else None
            entry["halo_10_40GeV_sum"] = {"c_mask": float(np.median(sm)), "sigma_mask": wm,
                                          "c_default": float(np.median(sd)), "sigma_default": wd,
                                          "delta": d, "rel_delta": d / float(np.median(sd)),
                                          "sigma_exp": se, "delta_over_sigma_exp": d / se if se else None}
        out["masks"][name] = entry

    if a.job_id:
        tau = parse_logs(a.job_id)
        out["convergence"] = {"job_id": a.job_id, "min_N_over_tau": tau,
                              "all_ge_50": bool(tau) and all(v is not None and v >= 50 for v in tau.values())}

    OUT_JSON.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {OUT_JSON.relative_to(REPO)}")
    print("default vs fig6 within 1% every bin:", out["check_default_vs_fig6"]["within_1pct_every_bin"],
          f"({out['check_default_vs_fig6']['n_bins']} bins)")
    for name, e in out["masks"].items():
        s = e.get("halo_10_40GeV_sum")
        row = " ".join(f"{k}:{v['halo']['rel_delta']:+.3f}/{v['halo']['delta_over_sigma_exp'] or float('nan'):+.2f}"
                       for k, v in e["bins"].items())
        print(f"{name:12s} {row}")
        if s:
            print(f"{'':12s} 10-40 GeV sum: rel {s['rel_delta']:+.3f}, Delta/sigma_exp "
                  f"{s['delta_over_sigma_exp'] if s['delta_over_sigma_exp'] is not None else float('nan'):+.2f}")
    if "convergence" in out:
        print("all N/tau >= 50:", out["convergence"]["all_ge_50"])

    if not a.no_plot:
        plot(out, default)
    return 0


def plot(out, default):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 6.4), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1], "hspace": 0.06})
    ks = [k for k in range(13) if default[k] is not None]
    E = np.array([default[k]["E_gev"] for k in ks])
    cd = np.array([summary(default[k], HALO) for k in ks])
    ax1.fill_between(E, cd[:, 0] - cd[:, 1], cd[:, 0] + cd[:, 1], color="0.85", lw=0, label="default (published mask)")
    ax1.plot(E, cd[:, 0], color="0.35", lw=2)
    for i, name in enumerate(MASKS):
        b = out["masks"][name]["bins"]
        if not b:
            continue
        e = np.array([v["E_gev"] for v in b.values()]) * 10 ** (0.012 * (i - 2.5))
        c = np.array([v["halo"]["c_mask"] for v in b.values()])
        s = np.array([v["halo"]["sigma_mask"] for v in b.values()])
        r = np.array([v["halo"]["delta_over_sigma_exp"] if v["halo"]["delta_over_sigma_exp"] is not None else np.nan
                      for v in b.values()])
        kw = dict(color=COLORS[i], marker=MARKERS[i], ms=8, mec="white", mew=1.0, ls="none")
        ax1.errorbar(e, c, s, elinewidth=2, capsize=0, label=name, **kw)
        ax2.plot(e, r, **kw)
    ax2.axhspan(-1, 1, color="0.92", lw=0)
    ax2.axhline(0, color="0.6", lw=1)
    ax1.set_xscale("log")
    ax1.set_ylabel("halo coefficient (pole-normalised $\\rho^2$)")
    ax2.set_ylabel("$\\Delta / \\sigma_{\\rm exp}$")
    ax2.set_xlabel("$E$ [GeV]")
    ax1.legend(frameon=False, fontsize=8, ncol=2)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25, lw=0.6)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    print(f"wrote {OUT_FIG.relative_to(REPO)}")


if __name__ == "__main__":
    raise SystemExit(main())
