#!/usr/bin/env python3
r"""
hardic_coherent_fit.py
=======================
"Maybe we just have a smaller DM component": the joint spatial-spectral test
(2026-09-06). The per-bin co-fits let the injected-electron template take a
different normalisation in every energy bin, which is unphysical. Here ONE
normalisation theta (one injection energy, theta x 1e52 erg) is shared across
all 13 bins, the template keeps its own intrinsic spectrum, and the halo and
every other component stay free per bin. Scanning theta and summing lnL over
bins gives the physically coherent answer: how much of a single electron
population do the data admit, and how much halo is left once it is in.

Mechanics: the pipeline fits bins independently, so for each theta on the grid
a config is written with init_values = {label: theta} and fix_labels = [label]
(both added to run_global_fit.py / run_global_from_config.py on 2026-09-06),
13 deterministic fits run (~13 s each), and sum_k lnL_k is recorded together
with the fitted halo spectrum. theta = 0 is the plain halo fit (A). The report
gives the best theta, 2 dlnL relative to theta = 0, the halo ratio to baseline
per bin at the best theta, and a figure of the halo spectrum with and without
the coherent electron component.

Usage (repo root, fermi env; ~3 min per theta per template):
    python3 Totani_reanalysis/systematics/hardic_coherent_fit.py --tags bulge_burst_l
    python3 Totani_reanalysis/systematics/hardic_coherent_fit.py --tags bulge_burst_l scan_t3_g22 scan_t10_g22
    python3 Totani_reanalysis/systematics/hardic_coherent_fit.py --tags bulge_burst_l --thetas 0 0.3 1 3
    python3 Totani_reanalysis/systematics/hardic_coherent_fit.py --report-only
Envelope-member options (2026-10-29, robustness/injected_electrons/the scope note; defaults unchanged, so the
published run above is reproduced exactly):
    --member {fig6,sa50_r12_ours,fig6_chz,sa50_r12_chz}   member's labels; outputs under hardic_coherent/<member>/<tag>/
    --run-theta0     run theta = 0 (template present, fixed at 0) instead of the plain-fit stand-in
    --start-scale S  start the free components at S x the converged run of the same theta (gate V2, optimiser noise)
Outputs:
    Totani_reanalysis/mcmc/hardic_coherent/<tag>/th<theta>/global_fit_k*.npz
    Totani_reanalysis/systematics/hardic_coherent_report.md
    Totani_reanalysis/figures/plots_hardic_only/hardic_coherent_<tag>.png
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REANALYSIS = HERE.parent
REPO = REANALYSIS.parent
MCMC = REANALYSIS / "mcmc"
TDIR = REPO / "fermi_data" / "totani" / "processed" / "templates"
RUN = MCMC / "run_global_from_config.py"
ECTR_GEV = [1.51, 2.55, 4.31, 7.28, 12.29, 20.76, 35.06, 59.22, 100.02, 168.93, 285.33, 481.93, 814.00]
BAND = (4, 5, 6)
THETAS_DEFAULT = [0.0, 0.1, 0.3, 0.6, 1.0, 2.0, 4.0, 8.0]


def thtag(th: float, start_scale: float | None = None) -> str:
    t = "th" + (f"{th:g}".replace(".", "p"))
    return t if start_scale is None else f"{t}_s{start_scale:g}".replace(".", "p")


def run_dir(tag: str, th: float, member: str | None = None, start_scale: float | None = None) -> Path:
    """Where a run lives. member None is the published layout (hardic_coherent/<tag>/th*)."""
    base = MCMC / "hardic_coherent" / (tag if member is None else f"{member}/{tag}")
    return base / thtag(th, start_scale)


MEMBERS = ("fig6", "sa50_r12_ours", "fig6_chz", "sa50_r12_chz")
CHZ_TAG = "44c35636"
D3_MODELS = REPO / "Totani_reanalysis" / "robustness" / "galprop_3d" / "d3_models.json"
MEMBER_REPORT_DIR = HERE.parent / "robustness" / "injected_electrons"


def member_labels(member: str, base_labels: list[str], model: str = "sa50_r12") -> tuple[list[str], list[str]]:
    """(labels, negative_keys) of a member. The base (fig6) labels are the published test's: plain gas, ics,
    fb_pos, fb_neg (PSF-folded at run time), the rho^2 halo and the electron template. 3D members swap in the
    model's pre-folded gas and ICS and its re-extracted bubbles (galprop_3d/d3_models.json). Cholis members swap
    fb_pos, fb_neg for the three production-grade components at the published geometry (non-negative, as
    theirs), so fb_neg leaves the negative keys."""
    if member not in MEMBERS:
        raise SystemExit(f"unknown member {member}; choose from {MEMBERS}")
    labels = list(base_labels)
    neg = ["nfw", "fb_neg"]
    if member.startswith("sa50_r12"):
        row = json.load(open(D3_MODELS))[model]
        ren = {"gas": row["gas"], "ics": row["ics"], "fb_pos": row["fb_pos"], "fb_neg": row["fb_neg"]}
        labels = [ren.get(l, l) for l in labels]
    if member.endswith("_chz"):
        sys.path.insert(0, str(HERE.parent / "robustness" / "cholis_bubbles"))
        sys.path.insert(0, str(HERE.parent / "robustness" / "common"))
        import chz_ours
        bl = chz_ours.builder_labels(CHZ_TAG)
        new = [bl["flat"], bl["inner"], bl["cocoons"]]
        out = []
        for l in labels:
            if l in ("fb_pos", "fb_neg") or l.startswith(("fb_pos_", "fb_neg_")):
                if new:
                    out.extend(new)
                    new = []
                continue
            out.append(l)
        labels, neg = out, ["nfw"]
    return labels, neg


def cofit_config(tag: str) -> Path:
    p = MCMC / "configs/systematics" / f"hardic_{tag}.json"
    if not p.exists():
        raise SystemExit(f"no co-fit config for {tag}: {p}")
    return p


def write_config(tag: str, th: float, member: str | None = None, start_scale: float | None = None) -> Path:
    base = json.load(open(cofit_config(tag)))
    label = f"hardic_{tag}"
    sub = tag if member is None else f"{member}/{tag}"
    outdir = f"../../hardic_coherent/{sub}/{thtag(th, start_scale)}"
    c = dict(base)
    if member is not None:
        c["labels"], c["negative_keys"] = member_labels(member, base["labels"])
        c["_member"] = member
    if start_scale is not None:
        c["init_scale_from_dir"] = [f"../../hardic_coherent/{sub}/{thtag(th)}", start_scale]
    c["_comment"] = (f"Coherent single-normalisation fit (hardic_coherent_fit.py): {label} held at "
                     f"theta = {th:g} (x1e52 erg) in every bin, halo and all else free.")
    mtag = "" if member is None else f"{member}_"
    c["name"] = f"hardic_coherent_{mtag}{tag}_{thtag(th, start_scale)}"
    c["global_dir"] = outdir; c["mcmc_dir"] = outdir; c["plot_configs"] = []
    c["init_values"] = {label: float(th)}
    c["fix_labels"] = [label]
    d = MCMC / "configs" / "hardic_coherent"; d.mkdir(exist_ok=True)
    p = d / f"{mtag}{tag}_{thtag(th, start_scale)}.json"
    json.dump(c, open(p, "w"), indent=2)
    return p


def load(d: Path):
    out = {}
    for k in range(13):
        f = d / f"global_fit_k{k:02d}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True)
            labs = [str(l) for l in z["labels"]]
            ih = next(i for i, l in enumerate(labs) if l.startswith("nfw"))
            out[k] = (float(z["loglike_ml"]), float(z["theta_ml"][ih]), float(z["theta_std"][ih]))
    return out


def report(tags, thetas):
    from astropy.io import fits
    A = load(MCMC / "fit_results/quick_global/global_fit_results_fig6")
    L = ["# Coherent single-normalisation electron fits", "",
         "theta (x1e52 erg) shared across all 13 bins, template intrinsic spectrum kept, halo free per bin. "
         "2 dlnL is relative to theta = 0 (the plain halo fit), summed over 13 bins; positive means the data prefer the electrons present.", ""]
    for tag in tags:
        rows = []
        for th in thetas:
            r = load(MCMC / "hardic_coherent" / tag / thtag(th))
            if th == 0.0 and len(r) < 13:
                r = A  # theta = 0 with the template fixed at zero IS the plain halo fit
            if len(r) < 13:
                continue
            ll = sum(r[k][0] for k in range(13))
            ratio_band = np.mean([r[k][1] / A[k][1] for k in BAND])
            ratio_peak = r[k][1] / A[5][1] if False else r[5][1] / A[5][1]
            rows.append((th, ll, ratio_band, ratio_peak, r))
        if not rows:
            L.append(f"## {tag}: no complete runs"); continue
        ll0 = next((x[1] for x in rows if x[0] == 0.0), rows[0][1])
        best = max(rows, key=lambda x: x[1])
        L += [f"## {tag}", "", "| theta (x1e52 erg) | 2 dlnL vs theta=0 (13 bins) | halo ratio band | halo ratio 20.8 |", "|---|---|---|---|"]
        for th, ll, rb, rp, _ in rows:
            L.append(f"| {th:g} | {2*(ll-ll0):+.1f} | {rb:.3f} | {rp:.3f} |")
        L += ["", f"**Best theta = {best[0]:g}** (2 dlnL = {2*(best[1]-ll0):+.1f}); halo at best theta: band {best[2]:.3f}, peak {best[3]:.3f} of baseline.", ""]
        # figure: halo spectrum at theta=0 and best theta, plus the fixed electron component
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            try: plt.style.use("plasma-phd.mplstyle")
            except Exception: pass
            sys.path.insert(0, str(REPO / "Totani_paper_check"))
            from totani_helpers.totani_io import read_counts_and_ebounds, read_exposure, resample_exposure_logE, pixel_solid_angle_map
            from astropy.wcs import WCS
            counts, hdr, Emin, Emax, Ectr, dE = read_counts_and_ebounds(str(REPO / "fermi_data/totani/processed/counts_ccube_1000to1000000.fits"))
            expo, E_exp = read_exposure(str(REPO / "fermi_data/totani/processed/expcube_1000to1000000.fits"))
            if expo.shape[0] != len(Ectr): expo = resample_exposure_logE(expo, E_exp, Ectr)
            w = WCS(hdr).celestial; omega = pixel_solid_angle_map(w, hdr["NAXIS2"], hdr["NAXIS1"], 0.125)
            nfw = fits.getdata(str(TDIR / "mu_nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf_counts.fits"))
            hc = fits.getdata(str(TDIR / f"mu_hardic_{tag}_psf_counts.fits"))
            z0 = np.load(MCMC / "fit_results/quick_global/global_fit_results_fig6/global_fit_k05.npz", allow_pickle=True)
            m = z0["mask_2d"].astype(bool)
            denom = np.array([np.sum(expo[k][m] * omega[m] * dE[k]) for k in range(13)])
            conv_h = np.array([np.sum(nfw[k][m]) for k in range(13)]) / denom * Ectr**2 * 1e5
            conv_c = np.array([np.sum(hc[k][m]) for k in range(13)]) / denom * Ectr**2 * 1e5
            E = Ectr / 1e3
            fig, ax = plt.subplots(figsize=(6.2, 4.2))
            h0 = np.array([A[k][1] for k in range(13)]); e0 = np.array([A[k][2] for k in range(13)])
            ax.errorbar(E, h0 * conv_h, e0 * conv_h, fmt="o-", color="#FCCE25", ms=3.5, capsize=2, label="halo, no electrons (theta = 0)")
            hb = np.array([best[4][k][1] for k in range(13)]); eb = np.array([best[4][k][2] for k in range(13)])
            ax.errorbar(E, hb * conv_h, eb * conv_h, fmt="s-", color="#F2844B", ms=3.5, capsize=2, label=f"halo with coherent electrons, theta = {best[0]:g}")
            ax.plot(E, best[0] * conv_c, "^-", color="#CB4777", ms=3.5, label=f"electron component, theta = {best[0]:g} ({best[0]:g}e52 erg)")
            ax.axvspan(10, 40, color="#CB4777", alpha=0.12, lw=0); ax.axhline(0, color="#888", lw=0.7)
            ax.set_xscale("log"); ax.set_xlim(1.2, 1000); ax.set_xlabel("E [GeV]")
            ax.set_ylabel(r"ROI-mean $E^2 dN/dE$ [$10^{-5}$ MeV cm$^{-2}$ s$^{-1}$ sr$^{-1}$]", fontsize=8.5)
            ax.set_title(f"{tag}: single-energy electron population co-fitted with the halo", fontsize=9.5)
            ax.legend(fontsize=7.5, frameon=False); fig.tight_layout()
            outp = REANALYSIS / "figures/plots_hardic_only" / f"hardic_coherent_{tag}.png"; outp.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(outp, dpi=200); fig.savefig(outp.with_suffix(".pdf")); L.append(f"figure: `{outp.relative_to(REANALYSIS)}`"); L.append("")
        except Exception as e:
            L.append(f"(figure skipped: {e})"); L.append("")
    out = REANALYSIS / "systematics" / "hardic_coherent_report.md"
    out.write_text("\n".join(L) + "\n"); print("\n".join(L)); print("wrote", out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", nargs="+", default=["bulge_burst_l"])
    ap.add_argument("--thetas", nargs="+", type=float, default=THETAS_DEFAULT)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--member", choices=MEMBERS, default=None, help="envelope member (default: the published fig6 layout)")
    ap.add_argument("--run-theta0", action="store_true", help="run theta = 0 with the template fixed at zero")
    ap.add_argument("--start-scale", type=float, default=None,
                    help="restart each theta from this multiple of its converged run (gate V2 optimiser noise)")
    a = ap.parse_args(argv)
    if not a.report_only:
        env = dict(os.environ, PYTHONPATH=f"{REPO}/shared:{REPO}:" + os.environ.get("PYTHONPATH", ""))
        for tag in a.tags:
            for th in a.thetas:
                outdir = run_dir(tag, th, a.member, a.start_scale)
                if th == 0.0 and not (a.run_theta0 or a.member):
                    continue  # the plain fig6 fit stands in for theta = 0 (published run)
                if all((outdir / f"global_fit_k{k:02d}.npz").exists() for k in range(13)):
                    print(f"  {tag} {thtag(th)}: exists, skipping"); continue
                if a.start_scale is not None and not all(
                        (run_dir(tag, th, a.member) / f"global_fit_k{k:02d}.npz").exists() for k in range(13)):
                    raise SystemExit(f"--start-scale needs the converged run {run_dir(tag, th, a.member)} first")
                cfg = write_config(tag, th, a.member, a.start_scale)
                print(f"\n===== {tag}  theta = {th:g} =====")
                subprocess.run([sys.executable, str(RUN), "--config", str(cfg.relative_to(MCMC))], check=True, cwd=MCMC, env=env)
    if a.member is None and not a.run_theta0:
        report(a.tags, a.thetas)      # the published report, unchanged
    else:
        print("member runs: reports are written by injected_electrons/ie_report.py (gate tables first; "
              "no member verdict before the criteria are confirmed)")


if __name__ == "__main__":
    main()
