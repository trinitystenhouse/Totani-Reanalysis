#!/usr/bin/env python3
"""rho^2.5 against rho^2 in the disk-cut scan (13 Nov 2026).

2[lnL(rho^2.5) - lnL(rho^2)] per bin (the no-halo reference cancels), pixelwise MCMC maxima from mcmc/pixelwise_diskcut.
(a) baseline, one line per inner latitude cut. (b) summed over the GCE band (1.2-4.4 GeV, k00-k02) and the halo band
(10-40 GeV, k04-k06) against the cut: baseline line, band = range over the 15 foreground models.
Positive = the steeper rho^2.5 template is preferred. Statistical only, template-level.
Numbers: figures/diskcut/report/rho2p5_vs_rho2_perbin.json.
    python3 figures/diskcut/make_rho2p5_vs_rho2.py [--style paper|dark_transparent]
"""
import argparse, json, os, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; TR = HERE.parents[1]
sys.path.insert(0, str(TR / "robustness" / "common"))
import money_plot as M  # noqa: E402,F401
from helpers import plot_style as TP  # noqa: E402
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

E = [1.52, 2.57, 4.33, 7.31, 12.3, 20.8, 35.1, 59.2, 100.0, 168.9]
GCE, HALO = (0, 1, 2), (4, 5, 6)
RUNS = TR / "mcmc" / "pixelwise_diskcut"
OUT_JSON = HERE / "report" / "rho2p5_vs_rho2_perbin.json"


def ll(run, k):
    f = RUNS / run / f"mcmc_results_k{k:02d}.npz"
    return float(np.load(f, allow_pickle=True)["loglike_ml"]) if f.exists() else None


def build():
    pars = sorted({re.match(r"(.+)_bcut\d+_", r).group(1) for r in os.listdir(RUNS) if "_bcut" in r})
    d = {}
    for p in pars:
        for c in range(1, 10):
            for k in range(10):
                a, b = ll(f"{p}_bcut{c}_rho2", k), ll(f"{p}_bcut{c}_rho2p5", k)
                d[f"{p}|{c}|{k}"] = None if a is None or b is None else 2 * (b - a)
    OUT_JSON.write_text(json.dumps({"pars": pars, "diff_2lnL_rho2p5_minus_rho2": d,
                                    "note": "2[lnL(rho2p5) - lnL(rho2)], pixelwise loglike_ml, positive favours rho^2.5"}, indent=0) + "\n")
    return pars, d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--style", default="paper"); ap.add_argument("--reuse", action="store_true")
    a = ap.parse_args()
    if a.reuse and OUT_JSON.exists():
        j = json.loads(OUT_JSON.read_text()); pars, d = j["pars"], j["diff_2lnL_rho2p5_minus_rho2"]
    else:
        pars, d = build()
    TP.apply_plot_style(a.style)
    cuts = list(range(9, 0, -1)); col = TP.get_cmap_colors(cmap_name="plasma", n=9, start=0.05, end=0.88)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=TP.scaled_figsize(7.0, 2.8))
    for i, c in enumerate(cuts):
        y = [d[f"baseline_rho2|{c}|{k}"] for k in range(10)]
        ax1.plot(E, y, "-o", ms=2.5, lw=1.1, color=col[i], label=rf"$|b|\geq{c}^\circ$")
    ax1.axhline(0, color="0.5", lw=0.6, ls=":"); ax1.set_xscale("log")
    ax1.axvspan(1.16, 4.4, color="0.85", alpha=0.35, lw=0); ax1.axvspan(10, 40, color="0.75", alpha=0.25, lw=0)
    ax1.text(2.2, 0.04, "GCE", transform=ax1.get_xaxis_transform(), ha="center", fontsize="small")
    ax1.text(20, 0.04, "halo", transform=ax1.get_xaxis_transform(), ha="center", fontsize="small")
    ax1.set_xlabel(r"$E$ [GeV]"); ax1.set_ylabel(r"$2\,[\ln\mathcal{L}(\rho^{2.5}) - \ln\mathcal{L}(\rho^{2})]$")
    ax1.set_title(r"(a) Baseline, per bin"); ax1.legend(ncol=2, fontsize="x-small", loc="upper right", frameon=False, title="cut", title_fontsize="x-small")
    ax1.set_ylim(-200, 470)
    for band, lab, cc in ((GCE, "GCE band, 1.2–4.4 GeV", col[1]), (HALO, "halo band, 10–40 GeV", col[6])):
        base = [sum(d[f"baseline_rho2|{c}|{k}"] for k in band) for c in cuts]
        rng = []
        for c in cuts:
            v = [sum(d[f"{p}|{c}|{k}"] for k in band) for p in pars if all(d[f"{p}|{c}|{k}"] is not None for k in band)]
            rng.append((min(v), max(v)))
        ax2.fill_between(cuts, [r[0] for r in rng], [r[1] for r in rng], color=cc, alpha=0.2, lw=0)
        ax2.plot(cuts, base, "-o", ms=3, color=cc, label=lab + " (baseline)")
    ax2.axhline(0, color="0.5", lw=0.6, ls=":"); ax2.invert_xaxis()
    ax2.set_xlabel(r"inner latitude cut $|b|_{\rm min}$ [deg]"); ax2.set_ylabel(r"$2\,[\ln\mathcal{L}(\rho^{2.5}) - \ln\mathcal{L}(\rho^{2})]$, band sum")
    ax2.set_title("(b) Summed over each band"); ax2.plot([], [], color="0.6", lw=6, alpha=0.3, label="range, 15 foreground models"); ax2.legend(fontsize="x-small", loc="upper left", frameon=False)
    fig.tight_layout()
    out = HERE / ("paper" if a.style == "paper" else "conference")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"f_diskcut_rho2p5_vs_rho2.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", out / "f_diskcut_rho2p5_vs_rho2.pdf")


if __name__ == "__main__":
    main()
