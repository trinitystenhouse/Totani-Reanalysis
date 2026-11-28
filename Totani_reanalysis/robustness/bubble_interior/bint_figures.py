#!/usr/bin/env python3
# 9 Nov 2026: the PAPER versions of these figures are made by robustness/make_paper_r2_figures.py (house style).
"""Bubble-interior test: component spectra, residual maps and regional residuals (8 Nov 2026).
Reads only runs whose gate passed (bubble_interior gate.json / gate_psi.json, residuals gates_bint.json).
  spectra  -> BINT_components.json (E^2 dN/dE of the halo and the interior, mean over the fit pixels of a region)
  figures  -> figures/bint_{spectra,maps,regions}.{pdf,png}
Statistical only, template-level. 2 Delta lnL is a diagnostic, never a significance."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "residuals"))
import residuals as rs  # noqa: E402
import rpaths  # noqa: E402

HALO = "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf"
INTERIOR = {"fbflat": "fb_flat", "chzflatE": "chz_flat_44c35636_psf"}
RUNS = {"nohalo": "r2_fig4_edep", "rho2": "r2_mask_default",
        "rho2+int(ours)": "r2_bint_fbflat_halo", "rho2+int(E)": "r2_bint_chzflatE_halo",
        "int(ours), no halo": "r2_bint_fbflat_nohalo", "psi+int(ours)": "r2_bint_fbflat_psi_halo"}
REGIONS = ("inside_E", "outside_E", "b20-60_l0-20", "b20-60_l20-40", "b10-20_l0-20")


def _models(root, cache, run, keep=True, which="median"):
    cfg = rs.load_config(root, run)
    sky = rs.Sky(cfg)
    out = {}
    for k in rs.ALL_BINS:
        bm = rs.bin_model(sky, cfg, cache / run, k, which, keep_components=keep)
        if bm is not None:
            out[k] = bm
    return sky, cfg, out


def _quant(cache, run, k, labels, lab):
    z = np.load(cache / run / f"mcmc_results_k{k:02d}.npz", allow_pickle=True)
    i = [str(x) for x in z["labels"]].index(lab)
    return float(z["f_p16"][i]), float(z["f_p50"][i]), float(z["f_p84"][i])


def cmd_spectra(a):
    out = {"quantity": "E^2 dN/dE (GeV cm-2 s-1 sr-1), mean over the fit pixels of the region; 16/50/84 from the "
                       "coefficient posterior; statistical only", "runs": {}}
    for name, run in RUNS.items():
        sky, cfg, models = _models(a.root, a.cache, run)
        regs = rs.region_masks(sky, rs.outline_masks(sky))
        labels = [str(x) for x in cfg["labels"]]
        comps = [l for l in labels if l == HALO or l in INTERIOR.values() or l.startswith("nfw_rho2split_psi")]
        R = {}
        for reg in ("inside_E", "ROI"):
            rows = {}
            for k, b in sorted(models.items()):
                sel = b.mask & (regs[reg] if reg != "ROI" else np.ones_like(b.mask))
                e2 = b.ectr_gev ** 2 * 1e3 / b.denom[sel].sum()
                row = {"E_GeV": b.ectr_gev}
                psi_tot = np.zeros(3)
                for lab in comps:
                    q = _quant(a.cache, run, k, labels, lab)
                    c50 = b.components[lab][sel].sum()
                    unit = 0.0 if q[1] == 0 else c50 / q[1]
                    v = [e2 * unit * x for x in q]
                    if lab.startswith("nfw_rho2split_psi"):
                        psi_tot += np.array(v)
                    else:
                        row["halo" if lab == HALO else "interior"] = v
                if psi_tot.any():
                    row["halo"] = list(psi_tot)       # sum of shells (bounds summed: an upper envelope)
                rows[f"k{k:02d}"] = row
            R[reg] = rows
        out["runs"][name] = {"run": run, "regions": R}
    (HERE / "BINT_components.json").write_text(json.dumps(out, indent=1) + "\n")
    print("->", HERE / "BINT_components.json")
    return 0


def cmd_figures(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(rs.REPO))
    from helpers import plot_style as tp
    tp.set_paper_style()
    fdir = HERE / "figures"; fdir.mkdir(exist_ok=True)
    C = json.loads((HERE / "BINT_components.json").read_text())["runs"]

    # 1. spectra inside outline E
    fig, ax = plt.subplots(figsize=(5.2, 3.9))
    def series(name, key, reg="inside_E"):
        rows = C[name]["regions"][reg]
        E, lo, md, hi = [], [], [], []
        for r in rows.values():
            if key in r:
                E.append(r["E_GeV"]); lo.append(r[key][0]); md.append(r[key][1]); hi.append(r[key][2])
        return map(np.array, (E, lo, md, hi))
    sty = [("rho2", "halo", r"spherical $\rho^2$ halo alone", "k", "o", "-"),
           ("rho2+int(ours)", "halo", r"$\rho^2$ halo, with interior", "C0", "s", "-"),
           ("rho2+int(ours)", "interior", "flat bubble interior (our outline)", "C3", "D", "-"),
           ("rho2+int(E)", "halo", r"$\rho^2$ halo, with interior (outline E)", "C0", "s", "--"),
           ("rho2+int(E)", "interior", "flat bubble interior (outline E)", "C3", "D", "--")]
    for name, key, lab, c, mk, ls in sty:
        E, lo, md, hi = series(name, key)
        ok = md > 0
        ax.errorbar(E[ok] * (1.04 if ls == "--" else 1.0), md[ok], yerr=[md[ok] - lo[ok], hi[ok] - md[ok]], color=c,
                    marker=mk, ms=3.5, ls=ls, lw=1, capsize=1.5, mfc="white" if ls == "--" else c, label=lab)
    ax.axvspan(10, 40, color="0.92", zorder=0)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(3, 400); ax.set_ylim(4e-8, 6e-7)
    ax.set_xlabel("E (GeV)"); ax.set_ylabel(r"$E^2\,dN/dE$ inside outline E (GeV cm$^{-2}$ s$^{-1}$ sr$^{-1}$)")
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(fdir / "bint_spectra.pdf"); fig.savefig(fdir / "bint_spectra.png", dpi=200)
    plt.close(fig)

    # 2. residual maps, 10-40 GeV, 2 deg
    panels = [("nohalo", "no halo"), ("rho2", r"spherical $\rho^2$ halo"),
              ("int(ours), no halo", "flat bubble interior, no halo"), ("rho2+int(ours)", r"$\rho^2$ halo + flat interior")]
    plt.rcParams["figure.autolayout"] = False
    plt.rcParams["figure.constrained_layout.use"] = False
    fig, axs = plt.subplots(1, 4, figsize=(11.5, 3.4), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.9, wspace=0.08)
    v = 0.06
    for ax, (name, title) in zip(axs, panels):
        sky, cfg, models = _models(a.root, a.cache, RUNS[name], keep=False)
        ba = rs.band_arrays(models, rs.BANDS["10-40 GeV"])
        m = rs.residual_maps(ba, 3.0)["fractional"]
        roi = (np.abs(sky.lon) <= 60) & (np.abs(sky.lat) <= 60)
        m = np.where(roi, m, np.nan)
        im = ax.pcolormesh(sky.lon, sky.lat, m, cmap="RdBu_r", vmin=-v, vmax=v, shading="auto", rasterized=True)
        om = rs.outline_masks(sky)
        ax.contour(sky.lon, sky.lat, om["E"].astype(float), [0.5], colors="k", linewidths=0.8)
        ax.set_xlim(60, -60); ax.set_ylim(-60, 60); ax.set_aspect("equal")
        ax.set_title(title, fontsize=8.5); ax.set_xlabel(r"$\ell$ (deg)")
    axs[0].set_ylabel(r"$b$ (deg)")
    cax = fig.add_axes([0.91, 0.2, 0.01, 0.6])
    cb = fig.colorbar(im, cax=cax); cb.set_label("(data - model) / model, 10-40 GeV, 3 deg", fontsize=8)
    fig.savefig(fdir / "bint_maps.pdf", bbox_inches="tight"); fig.savefig(fdir / "bint_maps.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 3. regional residuals at 20.8 GeV
    res = {}
    for name in ("nohalo", "rho2", "int(ours), no halo", "rho2+int(ours)"):
        sky, cfg, models = _models(a.root, a.cache, RUNS[name], keep=False)
        regs = rs.region_masks(sky, rs.outline_masks(sky))
        res[name] = {r: rs.region_spectrum(models, regs[r])["k05"] for r in REGIONS}
    lab = {"inside_E": "inside\noutline E", "outside_E": "outside\noutline E", "b20-60_l0-20": "|b| 20-60\n|l| < 20",
           "b20-60_l20-40": "|b| 20-60\n|l| 20-40", "b10-20_l0-20": "|b| 10-20\n|l| < 20"}
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    x = np.arange(len(REGIONS)); w = 0.2
    names = [("nohalo", "no halo", "0.6"), ("rho2", r"$\rho^2$ halo", "k"),
             ("int(ours), no halo", "interior, no halo", "C3"), ("rho2+int(ours)", r"$\rho^2$ halo + interior", "C0")]
    for i, (n, l, c) in enumerate(names):
        y = [100 * res[n][r]["frac_residual"] for r in REGIONS]
        e = [100 * res[n][r]["stat_err"] / res[n][r]["model"] for r in REGIONS]
        ax.bar(x + (i - 1.5) * w, y, w, yerr=e, color=c, label=l, capsize=1.5, error_kw={"lw": 0.7})
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels([lab[r] for r in REGIONS], fontsize=7)
    ax.set_ylabel("residual at 20.8 GeV (% of model)")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(fdir / "bint_regions.pdf"); fig.savefig(fdir / "bint_regions.png", dpi=200)
    plt.close(fig)
    (HERE / "BINT_regions_k05.json").write_text(json.dumps(res, indent=1) + "\n")
    print("figures ->", fdir)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=rpaths.YEAR2 / "cluster_run_tree")
    ap.add_argument("--cache", type=Path, default=rpaths.CACHE)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("spectra"); sub.add_parser("figures")
    a = ap.parse_args(argv)
    return {"spectra": cmd_spectra, "figures": cmd_figures}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
