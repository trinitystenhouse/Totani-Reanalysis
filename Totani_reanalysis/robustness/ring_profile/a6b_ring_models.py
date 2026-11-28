#!/usr/bin/env python3
r"""
A6b: the ring-profile model comparison redone on excesses that the broad templates have not
absorbed (the scope note).

Candidates: isotropic (flat), NFW rho^1, rho^2, rho^2.5 (l.o.s. integrals of
plot_angular_profile_vs_models.py), and the injected-electron templates of the paper's Sec. III F,
PSF-folded and band-summed exactly as morphology/angular_profile_hardic.py does:
    inj6   hardic_bulge_burst_l     lambda = 6 kpc   (published ring chi2/nu 3.42)
    inj3   hardic_bulge_burst_m     lambda = 3 kpc   (8.41)
    cmb    hardic_cmbonly_burst_m   CMB-only control (4.88)
The lambda mapping is fixed by the validation: only this assignment reproduces 3.42 and 8.41.

Versions of the excess (10-40 GeV band = k04-k06, and each bin):
  a      published: fig4 (no-halo) pixelwise residual                           (validation)
  e      PRIMARY: ring profile of the A4 psi-shell posterior, sum_i c_i piece_i, fitted with
         the ring errors of c (as in A6). Built from rho^2-shaped pieces, so within each shell
         it carries the rho^2 shape. Coefficient-median profile, plus chi2/nu percentiles and
         the fraction of 300 posterior draws in which each candidate ranks first
  c      fig6 excess, data - fig6 non-halo components (posterior medians). Contains the fitted
         rho^2 template, so it leans to rho^2 by construction
  f_px   own-fit excess, PIXELWISE: for each candidate with a pixelwise fit in which it replaces
         the halo, data - that fit's other components, compared with that candidate.
         iso: fig4, rho^1: fig7, rho^2: fig6 (= c), rho^2.5: fig5. Injected: r2_ringfit_<tag>
         runs if present (staged for the cluster by A6b), otherwise missing
  f_det  own-fit excess from the DETERMINISTIC fits (quick_global fig4/5/6/7, mcmc/hardic_only),
         for every candidate including the injected ones. Provisional for the injected
         templates until the pixelwise runs exist. The NFW rows show how far deterministic and
         pixelwise agree. These fits use the non-edep mask_sources_combined.fits. The rings use
         the same mask as the deterministic fig4 residual (its mask_2d)

Each fit is A x model (+ C), with the ring weights, edges and errors of the published method.
The NFW family also gets the best emissivity power p (scan as in A6).

Also tabulated: the full-likelihood comparison, 2 Delta lnL (deterministic, 10-40 GeV) of each
replacement fit against the no-halo fit, recomputed from the fit files.

Pass criterion (scope Sec. 4, fixed 2026-10-21): a reproduces chi2/nu rho^2 7.0, rho^2.5 4.9,
rho^1 15.2, isotropic 29.1, inj6 3.42, inj3 8.41, cmb 4.88, each within 0.1. Else stop.

Statistical errors only, template-level, within the stated foreground model. chi2/nu is a
diagnostic, and the ring errors ignore PSF-correlated pixels.

Usage (from Totani_reanalysis/):
    python3 robustness/ring_profile/a6b_ring_models.py
Writes robustness/ring_profile/A6b_ring_models.json and robustness/ring_profile/figures/ring_models_reconciled.pdf.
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
import a6_ring_profile as a6  # noqa: E402
from angular_profile_hardic import hardic_band_map  # noqa: E402  (morphology/ is on the path via a6)

REAN, REPO = a6.REAN, a6.REPO
YEAR2 = a6.R2CACHE.parent  # local data folder
PXDIR = REPO / "pixelwise_mcmc"
QUICK = REAN / "mcmc/fit_results/quick_global"
HARDIC_ONLY = REAN / "mcmc/hardic_only"
OUT_JSON = HERE / "A6b_ring_models.json"
OUT_FIG = HERE / "figures" / "ring_models_reconciled.pdf"
BAND = a6.BAND

NFW = {"rho1": 1.0, "rho2": 2.0, "rho25": 2.5}
INJ = {"inj6": "bulge_burst_l", "inj3": "bulge_burst_m", "cmb": "cmbonly_burst_m"}
CANDS = ["iso", "rho1", "rho2", "rho25", "inj6", "inj3", "cmb"]
NAMES = {"iso": "isotropic", "rho1": r"NFW $\rho^1$", "rho2": r"NFW $\rho^2$",
         "rho25": r"NFW $\rho^{2.5}$", "inj6": r"injected $\lambda$=6 kpc",
         "inj3": r"injected $\lambda$=3 kpc", "cmb": "injected, CMB only"}
PUBLISHED = {"rho2": 7.0, "rho25": 4.9, "rho1": 15.2, "iso": 29.1, "inj6": 3.42, "inj3": 8.41,
             "cmb": 4.88}
TOL = 0.1
NFW_LABEL = {p: f"nfw_NFW_g1_rho{p}_rs21_R08_rvir402_ns2048_normpole_pheno_psf"
             for p in ("1", "2", "2.5")}
# own-fit sources: (pixelwise dir or None, deterministic dir, label of the candidate's template)
OWN = {"iso": (PXDIR / "pixelwise_mcmc_results_fig4", QUICK / "global_fit_results_fig4", "iso"),
       "rho1": (PXDIR / "pixelwise_mcmc_results_fig7", QUICK / "global_fit_results_fig7", NFW_LABEL["1"]),
       "rho2": (PXDIR / "pixelwise_mcmc_results_fig6", QUICK / "global_fit_results_fig6", NFW_LABEL["2"]),
       "rho25": (PXDIR / "pixelwise_mcmc_results_fig5", QUICK / "global_fit_results_fig5", NFW_LABEL["2.5"])}
for _c, _t in INJ.items():
    OWN[_c] = (None, HARDIC_ONLY / _t, f"hardic_{_t}_psf")


# ---------------------------------------------------------------- candidate models
def model_rings(cand, ctr, mask, sky, ks):
    if cand == "iso":
        return np.ones_like(ctr)
    if cand in NFW:
        return a6.los(ctr, NFW[cand])
    band = hardic_band_map(INJ[cand], list(ks), psf=True)
    return a6.ring_profile(band, mask, sky.L, sky.B, a6.EDGES)[1]


def contest(val, err, ctr, mask, sky, ks, cands=CANDS):
    """chi2/nu with and without offset for each candidate, plus the NFW p scan."""
    out = {}
    for c in cands:
        m = model_rings(c, ctr, mask, sky, ks)
        r = {}
        for off, key in ((True, "off"), (False, "nooff")):
            A, C, chi = a6.fit(m, val, err, off)
            r[f"chi2nu_{key}"], r[f"A_{key}"], r[f"C_{key}"] = float(chi), float(A), float(C)
        out[c] = r
    for off, key in ((True, "off"), (False, "nooff")):
        s = a6.scan_p(ctr, val, err, off)
        out[f"p_best_{key}"] = {k: s[k] for k in ("p", "p_lo", "p_hi", "chi2nu_best", "rail")}
    for key in ("off", "nooff"):
        out[f"rank_{key}"] = sorted(cands, key=lambda c: out[c][f"chi2nu_{key}"])
    return out


# ---------------------------------------------------------------- own-fit excesses
def load_det(d: Path, k: int):
    z = np.load(d / f"global_fit_k{k:02d}.npz", allow_pickle=True)
    return {"labels": [str(x) for x in z["template_labels"]], "coef": np.asarray(z["theta_ml"], float),
            "lnL": float(z["loglike_ml"]),
            "mask": np.asarray(z["mask_2d"], bool) if "mask_2d" in z.files else None}


def load_px(d: Path, k: int):
    f = a6.load_fit(d, k)
    return {"labels": f["labels"], "coef": f["p50"]}


def own_excess(sky, fitdir, loader, cand_label, ks, masks):
    """counts - sum of the fit's components other than the candidate, band-summed."""
    parts = []
    for k in ks:
        f = loader(fitdir, k)
        if cand_label not in f["labels"]:
            raise SystemExit(f"{fitdir.name} k{k:02d}: {cand_label} not among {f['labels']}")
        model = np.zeros_like(sky.counts[k])
        for lab, c in zip(f["labels"], f["coef"]):
            if lab != cand_label:
                model += c * sky.cube(lab)[k]
        parts.append((sky.counts[k] - model, masks[k]))
    return a6.band_sum(parts)


# ---------------------------------------------------------------- one bin set
def run_set(sky, ks, draws, rng, ringfit_root):
    L, B = sky.L, sky.B
    res = {}
    det_masks = {k: load_det(QUICK / "global_fit_results_fig4", k)["mask"] & np.isfinite(sky.counts[k])
                 for k in ks}
    px_masks = {k: sky.mask(k) for k in ks}

    exc, m = a6.excess_fig4(sky, ks)
    ctr, va, ea = a6.rings(exc, m, L, B)
    res["a"] = contest(va, ea, ctr, m, sky, ks)

    exc6, m6, _, _ = a6.excess_fig6(sky, ks)
    _, vc, ec = a6.rings(exc6, m6, L, B)
    res["c"] = contest(vc, ec, ctr, m6, sky, ks)

    _, med, samp, _ = a6.split_model(sky, R2 / "r2_psi_data", ks, draws, rng)
    e = contest(med, ec, ctr, m6, sky, ks)
    chis = {c: [] for c in CANDS}
    wins = {c: 0 for c in CANDS}
    for s in samp:
        cs = {c: a6.fit(model_rings(c, ctr, m6, sky, ks), s, ec, True)[2] for c in CANDS}
        for c in CANDS:
            chis[c].append(cs[c])
        wins[min(cs, key=cs.get)] += 1
    for c in CANDS:
        e[c]["chi2nu_off_draws"] = [float(x) for x in np.percentile(chis[c], [16, 50, 84])]
        e[c]["win_fraction_off"] = wins[c] / len(samp)
    res["e"] = e

    # own-fit excesses: each candidate against its own replacement fit (full cross matrix kept)
    res["f_px"], res["f_det"] = {}, {}
    for cand, (pxdir, detdir, lab) in OWN.items():
        if pxdir is None:
            rf = ringfit_root / f"r2_ringfit_{INJ[cand]}"
            pxdir = rf if all((rf / f"mcmc_results_k{k:02d}.npz").exists() for k in ks) else None
        for key, d, loader, masks in (("f_px", pxdir, load_px, px_masks),
                                      ("f_det", detdir, load_det, det_masks)):
            if d is None:
                res[key][cand] = {"missing": True}
                continue
            ex, mm = own_excess(sky, d, loader, lab, ks, masks)
            _, v, er = a6.rings(ex, mm, L, B)
            r = contest(v, er, ctr, mm, sky, ks)
            r["own"] = r[cand]
            r["source"] = str(d.relative_to(YEAR2))
            res[key][cand] = r

    res["ring_centres_deg"] = [float(x) for x in ctr]
    res["profiles"] = {"a": [list(map(float, va)), list(map(float, ea))],
                       "c": [list(map(float, vc)), list(map(float, ec))],
                       "e": [list(map(float, med)), list(map(float, ec))]}
    return res


def likelihood_table(ks):
    """2 Delta lnL (deterministic) of each replacement fit against the no-halo fig4 fit."""
    def lnl(d):
        return sum(load_det(d, k)["lnL"] for k in ks)
    l4 = lnl(QUICK / "global_fit_results_fig4")
    out = {}
    for cand, (_, detdir, _) in OWN.items():
        if cand == "iso":
            continue
        out[cand] = 2.0 * (lnl(detdir) - l4)
    out["deficit_vs_rho2"] = {c: out["rho2"] - v for c, v in out.items() if c != "rho2"}
    return out


# ---------------------------------------------------------------- validation
def validate(a):
    det = {c: {"got": a[c]["chi2nu_off"], "published": PUBLISHED[c],
               "ok": abs(a[c]["chi2nu_off"] - PUBLISHED[c]) <= TOL + 1e-9} for c in CANDS}
    return all(v["ok"] for v in det.values()), det


# ---------------------------------------------------------------- figure
def figure(band, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from helpers.plot_style import apply_plot_style
    apply_plot_style("paper", base_fontsize=9, linewidth=1.2)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.1), gridspec_kw={"width_ratios": [1, 1.1]})

    vers = [("a", "a: no-halo residual (published)", a6.COLORS[0], "o"),
            ("e", "e: A4 psi shells (primary)", a6.COLORS[4], "D"),
            ("c", r"c: halo-fit excess (leans to $\rho^2$)", a6.COLORS[1], "s"),
            ("f_px", "f: own-fit excess, pixelwise", a6.COLORS[2], "^"),
            ("f_det", "f: own-fit excess, deterministic", a6.COLORS[3], "v")]
    y0 = np.arange(len(CANDS))[::-1]
    for j, (key, lab, col, mk) in enumerate(vers):
        xs, ys = [], []
        for yi, c in zip(y0, CANDS):
            r = band[key] if key in ("a", "c", "e") else band[key].get(c, {})
            if key.startswith("f"):
                if r.get("missing"):
                    continue
                v = r["own"]["chi2nu_off"]
            else:
                v = r[c]["chi2nu_off"]
            xs.append(v); ys.append(yi + 0.13 * (2 - j))
        ax1.plot(xs, ys, mk, color=col, ms=4, label=lab, ls="none")
    ax1.axvline(1.0, color="0.6", lw=0.8, ls=":")
    ax1.set_xscale("log")
    ax1.set_yticks(y0)
    ax1.set_yticklabels([NAMES[c] for c in CANDS], fontsize=7.5)
    ax1.set_xlabel(r"ring-profile $\chi^2/\nu$ (amplitude + offset), 10-40 GeV")
    ax1.legend(frameon=False, fontsize=5.8, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2)
    ax1.grid(alpha=0.13, axis="x")

    ctr = np.array(band["ring_centres_deg"])
    v, e = (np.array(x) for x in band["profiles"]["e"])
    ax2.errorbar(ctr, 1e3 * v, yerr=1e3 * e, fmt="D", color=a6.COLORS[4], ms=3.5, capsize=1.5,
                 lw=1, label="e: A4 psi shells (model, c errors)", zorder=5)
    vc, _ = (np.array(x) for x in band["profiles"]["c"])
    ax2.plot(ctr, 1e3 * vc, "s", color=a6.COLORS[1], ms=3, mfc="none", label="c: halo-fit excess")
    for c, col, ls in (("rho2", "0.2", "--"), ("rho25", "0.45", ":"), ("inj6", a6.COLORS[0], "-"),
                       ("iso", "0.65", "-.")):
        r = band["e"][c]
        m = band["e_models"][c]
        ax2.plot(ctr, 1e3 * (r["A_off"] * np.array(m) + r["C_off"]), ls, color=col, lw=1.3,
                 label=fr"{NAMES[c]} ($\chi^2/\nu$={r['chi2nu_off']:.1f})")
    ax2.axhline(0, color="0.7", lw=0.6, ls=":")
    ax2.set_xlabel(r"$\psi$ [deg]")
    ax2.set_ylabel(r"ring excess [$10^{-3}$ counts/pix]")
    ax2.legend(frameon=False, fontsize=6.0)
    ax2.grid(alpha=0.13)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


R2 = a6.R2CACHE


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draws", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261021)
    ap.add_argument("--ringfit-root", type=Path, default=a6.R2CACHE,
                    help="where r2_ringfit_<tag>/ pixelwise runs are looked for")
    ap.add_argument("--out", type=Path, default=OUT_JSON)
    ap.add_argument("--fig", type=Path, default=OUT_FIG)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    sky = a6.Sky("p50")

    # validation on version a, band only, before anything else
    exc, m = a6.excess_fig4(sky, BAND)
    ctr, v, e = a6.rings(exc, m, sky.L, sky.B)
    ok, det = validate(contest(v, e, ctr, m, sky, BAND))
    print("validation (a):", "PASS" if ok else "FAIL")
    for c, d in det.items():
        print(f"  {c:6s} got {d['got']:.2f}  published {d['published']:.2f}  {'ok' if d['ok'] else 'MISS'}")
    if not ok:
        a.out.write_text(json.dumps({"validation": {"pass": False, "details": det}}, indent=1))
        raise SystemExit("validation failed: stopping (scope Sec. 4)")

    res = {"band": run_set(sky, BAND, a.draws, rng, a.ringfit_root)}
    for k in BAND:
        res[f"k{k:02d}"] = run_set(sky, (k,), a.draws, rng, a.ringfit_root)
    # model ring vectors for the figure (band, fig6 mask)
    _, m6, _, _ = a6.excess_fig6(sky, BAND)
    res["band"]["e_models"] = {c: [float(x) for x in model_rings(c, ctr, m6, sky, BAND)] for c in CANDS}

    out = {
        "scope": "the scope note",
        "validation": {"pass": ok, "details": det, "tolerance": TOL},
        "template_map": {c: f"mu_hardic_{t}_psf_counts.fits" for c, t in INJ.items()},
        "template_map_note": "inj6 = lambda 6 kpc, inj3 = lambda 3 kpc (paper Sec. III F), fixed by the validation",
        "likelihood_10_40": likelihood_table(BAND),
        "likelihood_all_bins": likelihood_table(tuple(range(13))),
        "likelihood_note": "deterministic fits, 2 Delta lnL of each replacement fit against the no-halo fig4 fit",
        "inputs": {"draws": a.draws, "seed": a.seed, "A4_chains": "r2cache/r2_psi_data",
                   "ringfit_root": str(a.ringfit_root.relative_to(YEAR2))},
        "note": ("statistical errors only, template-level, within the fig6 foreground model (f: each "
                 "candidate's own fit). chi2/nu is a diagnostic. Ring errors ignore PSF-correlated "
                 "pixels. e is a noiseless model profile fitted with the ring errors of c. f_det uses "
                 "deterministic fits with the non-edep mask, provisional for the injected templates."),
        "results": res,
    }
    a.out.write_text(json.dumps(out, indent=1))
    print("written", a.out)

    for key in ["band"] + [f"k{k:02d}" for k in BAND]:
        r = res[key]
        print(f"\n[{key}]  chi2/nu with offset (no offset)")
        print("  " + " ".join(f"{c:>13s}" for c in ["version"] + CANDS) + "   p_best(off/nooff)")
        for ver in ("a", "e", "c"):
            row = " ".join(f"{r[ver][c]['chi2nu_off']:6.2f}({r[ver][c]['chi2nu_nooff']:5.1f})" for c in CANDS)
            print(f"  {ver:>13s} {row}   {r[ver]['p_best_off']['p']:.2f}/{r[ver]['p_best_nooff']['p']:.2f}")
        for ver in ("f_px", "f_det"):
            cells = []
            for c in CANDS:
                x = r[ver][c]
                cells.append("      missing" if x.get("missing") else
                             f"{x['own']['chi2nu_off']:6.2f}({x['own']['chi2nu_nooff']:5.1f})")
            print(f"  {ver + ' (own)':>13s} " + " ".join(cells))
        print("  e: chi2/nu over draws (16/50/84), win fraction:")
        for c in CANDS:
            d = r["e"][c]
            print(f"     {c:6s} {d['chi2nu_off_draws'][0]:6.2f} {d['chi2nu_off_draws'][1]:6.2f} "
                  f"{d['chi2nu_off_draws'][2]:6.2f}   {d['win_fraction_off']:.2f}")
        for ver in ("a", "e", "c"):
            print(f"  rank {ver}: " + " < ".join(r[ver]["rank_off"]))
    print("\nlikelihood 10-40 GeV (det):", {k: (round(v) if not isinstance(v, dict) else
                                              {kk: round(vv) for kk, vv in v.items()})
                                         for k, v in out["likelihood_10_40"].items()})
    figure(res["band"], a.fig)
    print("written", a.fig)


if __name__ == "__main__":
    main()
