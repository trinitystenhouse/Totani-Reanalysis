#!/usr/bin/env python3
r"""
Validation checks and ensemble report for test B (faint-source injection),
robustness/point_sources/the scope note Secs. 6, 7 and 9. Output: robustness/point_sources/B_faint_sources.json
(one key per subcommand, merged on each run).

Subcommands (from Totani_reanalysis/):
    python3 robustness/point_sources/faintsrc_report.py check1     # N(>S_det) at |b| >= 10 against 4FGL-DR4
    python3 robustness/point_sources/faintsrc_report.py check2     # sub-threshold intensities (diagnostics only)
    python3 robustness/point_sources/faintsrc_report.py check3     # zero injection through the ICS null mock
    python3 robustness/point_sources/faintsrc_report.py gate       # deterministic Asimov fit against fig6 f_ml
    python3 robustness/point_sources/faintsrc_report.py ensemble   # Delta halo distributions and figure

All fits are deterministic (L-BFGS-B, Fisher errors). Statistical errors only, template-level,
within the published foreground model. The injected sources share the fit's own PSF kernel, so
PSF mismatch is left out and the test is optimistic in that respect.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TOP = REPO.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "common"))  # shared code
import ps_population as pp  # noqa: E402
from ps_population import central  # noqa: E402

OUT_JSON = HERE / "B_faint_sources.json"
PSC = TOP / "fermi_data" / "totani" / "templates" / "gll_psc_v35.fit"
FIG6 = TOP / "pixelwise_mcmc" / "pixelwise_mcmc_results_fig6"
NULL_MOCK = REPO / "mcmc" / "mock_counts" / "global_mock_diffuse_ics_null_counts.fits"
NULL_STORED = REPO / "figures" / "systematics" / "plots_global_systematics" / "mock_diffuse_ics_null" / "mcmc_global_f_ml.txt"
NULL_PLOT_CFG = REPO / "figures" / "configs" / "systematics" / "mock_diffuse_ics_null.json"
RUNS = HERE / "faint_runs"
HALO = "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf"
CHECK1_SEED_OFFSET = 1000          # scope_B Sec. 9: SeedSequence([BASE_SEED, MODEL_ID, 1000 + r])
CHECK1_NREAL = 20


def merge_json(key: str, value) -> None:
    d = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    d[key] = value
    OUT_JSON.write_text(json.dumps(d, indent=1, default=float) + "\n")


def fig6_halo_fml() -> dict:
    """{k: f_ml} of the published pixelwise fig6 halo, from mcmc_results_kNN.txt."""
    out = {}
    for f in sorted(FIG6.glob("mcmc_results_k*.txt")):
        k = int(f.stem[-2:])
        for line in f.read_text().splitlines():
            if line.startswith("nfw_NFW_g1_rho2_rs21"):
                out[k] = float(line.split()[1])
    return out


# ---------------------------------------------------------------------------
# Check 1
# ---------------------------------------------------------------------------

def fgl_counts(S_det: float, bmin: float) -> dict:
    from astropy.io import fits
    d = fits.getdata(PSC, 1)
    ext = np.array([str(x).strip() != "" for x in d["Extended_Source_Name"]])
    S110 = np.nansum(np.asarray(d["Flux_Band"], float)[:, 3:5], axis=1)
    sel = (~ext) & (np.abs(d["GLAT"]) >= bmin)
    return {"N_obs": int(np.sum(sel & (S110 >= S_det))), "N_point_sources_lat": int(sel.sum()),
            "N_extended_excluded": int(np.sum(ext & (np.abs(d["GLAT"]) >= bmin)))}


def model_counts(model: str, S_det: float, bmin: float, par: dict, nreal: int = CHECK1_NREAL) -> dict:
    """Mean number of generated sources with S_1-10 >= S_det at |b| >= bmin, full sky."""
    dn = pp.zechlin_band(par, "z4") if model == "zechlin" else pp.manconi_mbpl(par)
    sp = par["spectra"]
    # Only sources with S_ref above S_floor can reach S_det. For zechlin (S_ref in 10.4-50 GeV) the
    # smallest band ratio I(ref)/I(1-10) over the clipped Gamma range sets the floor (x0.5 margin).
    ratio = [pp.pl_band_integral(np.array([g]), *dn.band)[0] / pp.pl_band_integral(np.array([g]), 1.0, 10.0)[0]
             for g in sp["Gamma_clip"]]
    S_floor = 0.5 * S_det * min(ratio)
    omega = 4.0 * np.pi * (1.0 - np.sin(np.deg2rad(bmin)))
    counts = []
    for r in range(nreal):
        rng = np.random.default_rng(np.random.SeedSequence([pp.BASE_SEED, pp.MODEL_ID[model], CHECK1_SEED_OFFSET + r]))
        n = int(rng.poisson(dn.N_above(S_floor) * omega))
        S = _sample_above(dn, S_floor, n, rng)
        G = pp.draw_gamma(n, rng, sp["Gamma_mean"], sp["Gamma_sigma"], sp["Gamma_clip"])
        S110 = pp.pl_flux_in_band(S, G, dn.band, (1.0, 10.0))
        counts.append(int(np.sum(S110 >= S_det)))
    c = np.array(counts)
    return {"mean": float(c.mean()), "std": float(c.std(ddof=1)), "counts": counts, "S_floor": float(S_floor),
            "n_drawn_per_realisation": float(dn.N_above(S_floor) * omega)}


def _sample_above(dn: "pp.BrokenPowerLaw", S_floor: float, n: int, rng) -> np.ndarray:
    trunc = pp.BrokenPowerLaw(dn.A, dn.S0, [b for b in _breaks(dn) if b > S_floor],
                              _indices_above(dn, S_floor), S_floor, dn.Smax, dn.band, dn.label)
    return trunc.sample(n, rng)


def _breaks(dn):
    return [seg[0] for seg in dn._seg[:-1]]


def _indices_above(dn, S_floor):
    return [seg[2] for seg in dn._seg if seg[1] > S_floor]


def check1(args) -> dict:
    par = pp.load_params()
    S0 = par["detection_threshold"]["S_det_baseline"]
    res = {"definition": "scope_B Sec. 9 check 1, criterion row revised in Sec. 11 (|b| >= 30)", "catalogue": PSC.name, "flux": "Flux_Band[3]+Flux_Band[4] (1-10 GeV)",
           "n_realisations": CHECK1_NREAL, "seeds": f"SeedSequence([{pp.BASE_SEED}, MODEL_ID, {CHECK1_SEED_OFFSET}+r])",
           "rows": []}
    # scope_B Sec. 11 (21 Oct): criterion row at |b| >= 30, where the dN/dS were fitted. The
    # Sec. 9 criterion row |b| >= 10 (failed for both) is kept as a diagnostic.
    plan = [(30.0, 1.0, "criterion"), (10.0, 1.0, "diagnostic (Sec. 9 criterion, failed)"),
            (10.0, 0.5, "diagnostic"), (10.0, 2.0, "diagnostic"), (30.0, 0.5, "diagnostic"),
            (30.0, 2.0, "diagnostic")]
    for bmin, f, role in plan:
        obs = fgl_counts(S0 * f, bmin)
        for model in ("zechlin", "manconi"):
            m = model_counts(model, S0 * f, bmin, par)
            sig = np.sqrt(obs["N_obs"])
            pull = (m["mean"] - obs["N_obs"]) / sig
            res["rows"].append({"bmin": bmin, "S_det": S0 * f, "role": role, "model": model, **obs,
                                "N_model_mean": m["mean"], "N_model_std": m["std"], "pull_sigma": pull,
                                "pass_2sigma": bool(abs(pull) <= 2.0) if role == "criterion" else None,
                                "within_1sigma": bool(abs(pull) <= 1.0)})
            print(f"|b|>={bmin:4.0f} S>={S0*f:.1e} {model:8s} N_obs={obs['N_obs']:5d} "
                  f"N_model={m['mean']:8.1f} +- {m['std']:.1f}  pull={pull:+.2f} [{role}]")
    crit = [r for r in res["rows"] if r["role"] == "criterion"]
    res["pass"] = {r["model"]: r["pass_2sigma"] for r in crit}
    return res


# ---------------------------------------------------------------------------
# Check 2 (diagnostics, the papers print no sub-threshold intensity)
# ---------------------------------------------------------------------------

def check2(args) -> dict:
    par = pp.load_params()
    S0 = par["detection_threshold"]["S_det_baseline"]
    out = {"status_sec9": "NOT EVALUABLE as written in Sec. 9: neither Zechlin 2016b nor Manconi 2020 "
                          "prints an intensity of sources below a flux threshold (dnds_params.yaml "
                          "unresolved_intensity_printed).",
           "definition": "scope_B Sec. 11 check 2: expected generator intensity, 1-10 GeV, |b| >= 30, "
                         "minus F_cat^3FGL, against Zechlin 2016a Sec. 5.4",
           "zechlin_bands": {}, "manconi": {}}
    for b in par["zechlin2016b"]["bands"]:
        dn = pp.zechlin_band(par, b["name"])
        Sth = b["S_th_fix"]
        cp = dn.moment(2, 0.0, Sth)
        cpp = b["CP_Sth_fix"]
        out["zechlin_bands"][b["name"]] = {
            "band_GeV": [b["Emin_GeV"], b["Emax_GeV"]],
            "Fps_model_eq_printed_by_construction": dn.intensity(),
            "I_below_S_th_fix": dn.intensity(0.0, Sth), "S_th_fix": Sth,
            "fraction_of_Fps_below_S_th_fix": dn.intensity(0.0, Sth) / dn.intensity(),
            "CP_Sth_fix_model": cp, "CP_Sth_fix_printed": cpp,
            "CP_pull_vs_printed_errors": (cp - cpp[0]) / (cpp[1] if cp > cpp[0] else cpp[2])}
    mc = pp.manconi_mbpl(par)
    out["manconi"] = {"S0_inferred_not_printed": mc.S0, "Fps_model_1_10": mc.intensity(),
                      "I_below_Sdet_1_10": mc.intensity(0.0, S0),
                      "fraction_below_Sdet": mc.intensity(0.0, S0) / mc.intensity()}
    # cross-paper: Zechlin z1-z3 (1.04-10.4 GeV) against Manconi (1-10 GeV) below S_det, both
    # with their own band conventions. Zechlin bands are per band, so S_det is converted per band
    # at Gamma = 2.4 (their Table 1 assumption)
    z = 0.0
    for name in ("z1", "z2", "z3"):
        b = next(x for x in par["zechlin2016b"]["bands"] if x["name"] == name)
        dn = pp.zechlin_band(par, name)
        Sb = pp.pl_flux_in_band(S0, np.array([2.4]), (1.0, 10.0), (b["Emin_GeV"], b["Emax_GeV"]))[0]
        z += dn.intensity(0.0, Sb)
    out["cross_paper_below_Sdet"] = {"zechlin_z1_z3_sum": z, "manconi": mc.intensity(0.0, S0),
                                     "ratio_zechlin_over_manconi": z / mc.intensity(0.0, S0),
                                     "note": "Manconi S0 is inferred, not printed. Diagnostic only."}
    z16a = par["zechlin2016a"]
    ref, up, dn_ = z16a["I_unres_below_3FGL"]
    lo_ok, hi_ok = ref - dn_, ref + up
    Fcat = central(z16a["F_cat_3FGL"])
    z4 = pp.zechlin_band(par, "z4")
    gen = {"zechlin": z4.intensity() * mean_band_ratio(par, z4.band, (1.0, 10.0)),
           "manconi": mc.intensity()}
    out["check2_sec11"] = {"reference_printed": z16a["I_unres_below_3FGL"], "F_cat_3FGL": Fcat,
                           "pass_range": [lo_ok, hi_ok], "rows": {}}
    for name, I in gen.items():
        val = I - Fcat
        out["check2_sec11"]["rows"][name] = {"I_total_1_10_expected": I, "I_minus_F_cat_3FGL": val,
                                             "pass": bool(lo_ok <= val <= hi_ok)}
    out["pass"] = {k: v["pass"] for k, v in out["check2_sec11"]["rows"].items()}
    print(json.dumps(out, indent=1, default=float))
    return out


def mean_band_ratio(par: dict, ref_band, band, n: int = 20001) -> float:
    """E[I_band / I_ref_band] for a power law over the clipped N(mean, sigma) index, by quadrature."""
    sp = par["spectra"]
    G = np.linspace(sp["Gamma_clip"][0], sp["Gamma_clip"][1], n)
    w = np.exp(-0.5 * ((G - sp["Gamma_mean"]) / sp["Gamma_sigma"]) ** 2)
    r = pp.pl_band_integral(G, *band) / pp.pl_band_integral(G, *ref_band)
    return float(np.sum(w * r) / np.sum(w))


# ---------------------------------------------------------------------------
# Check 3 and the gate
# ---------------------------------------------------------------------------

NULL_LABELS = ["gas_psf", "iso", "ps", "loopA_psf", "loopB_psf", "ics_psf", HALO, "fb_pos", "fb_neg"]


def _null_cfg(counts: Path, outdir: Path) -> dict:
    import inject_population as ip
    tdir = TOP / "fermi_data" / "totani" / "processed" / "templates"
    return ip.fit_config(counts, outdir, bins="all", overrides={
        "ext_mask": str(tdir / "mask_sources_combined.fits"),
        "labels": NULL_LABELS, "include_disk": False, "iso_target_e2": None})


def _plot_table(fit_dir: Path, out_dir: Path) -> Path:
    """E^2 dN/dE table of a fit via the published plotting path, written to out_dir only."""
    sys.path.insert(0, str(REPO))
    from figures.make_figures_from_config import main as plot_main
    tdir = TOP / "fermi_data" / "totani" / "processed" / "templates"
    argv = ["--config", str(NULL_PLOT_CFG), "--mcmc-dir", str(fit_dir), "--outdir", str(out_dir),
            "--template-labels", *NULL_LABELS, "--counts", str(NULL_MOCK),
            "--expo", str(TOP / "fermi_data/totani/processed/expcube_1000to1000000.fits"),
            "--templates-dir", str(tdir), "--ext-mask", str(tdir / "mask_sources_combined.fits")]
    plot_main(argv)
    return out_dir / "mcmc_global_f_ml.txt"


def check3(args) -> dict:
    import inject_population as ip
    from astropy.io import fits
    base = RUNS / "null_check"
    base.mkdir(parents=True, exist_ok=True)
    zero = base / "null_zero_injected.fits"
    meta = ip.build("none", 0, "a", zero, donor=NULL_MOCK)
    with fits.open(zero) as h, fits.open(NULL_MOCK) as h0:
        cube_identical = h[0].data.tobytes() == h0[0].data.tobytes()
    fits_out = {}
    for tag, counts in (("ref", NULL_MOCK), ("zero", zero)):
        od = base / f"fit_{tag}"
        if not (od / "global_fit_k12.npz").exists():
            ip.run_fit(_null_cfg(counts, od), base / f"config_{tag}.json", base / f"fit_{tag}.log")
        fits_out[tag] = ip.read_fit(od)
    maxrel = 0.0
    for k in fits_out["ref"]:
        for lab, v in fits_out["ref"][k]["theta_all"].items():
            w = fits_out["zero"][k]["theta_all"][lab]
            maxrel = max(maxrel, abs(w - v) / max(abs(v), 1e-300))
    table = _plot_table(base / "fit_zero", base / "plot_zero")
    new = np.genfromtxt(table, names=True, comments="#")
    old = np.genfromtxt(NULL_STORED, names=True, comments="#")
    rows = []
    for k in (4, 5, 6):
        v, e = float(new["nfw"][k]), float(new["nfw_err_hi"][k])
        s, se = float(old["nfw"][k]), float(old["nfw_err_hi"][k])
        tol = max(0.05 * abs(s), se)
        rows.append({"k": k, "E_GeV": float(old["E_GeV"][k]), "nfw_E2_now": v, "nfw_err_now": e,
                     "nfw_E2_stored": s, "nfw_err_stored": se, "rel_diff": (v - s) / s, "tolerance": tol,
                     "pass": bool(abs(v - s) <= tol)})
    res = {"definition": "scope_B Sec. 9 check 3", "null_mock": str(NULL_MOCK.relative_to(REPO)),
           "stored_table": str(NULL_STORED.relative_to(REPO)), "meta": meta,
           "3a_cube_bit_identical": bool(cube_identical),
           "3b_max_rel_coeff_diff_zero_vs_ref": maxrel, "3b_pass": bool(maxrel <= 1e-6),
           "3c_rows": rows, "3c_pass": all(r["pass"] for r in rows),
           "all_bins_nfw_E2_now": [float(x) for x in new["nfw"]],
           "all_bins_nfw_E2_stored": [float(x) for x in old["nfw"]]}
    res["pass"] = res["3a_cube_bit_identical"] and res["3b_pass"] and res["3c_pass"]
    zero.unlink()
    print(json.dumps({k: v for k, v in res.items() if k != "meta"}, indent=1, default=float))
    return res


def gate(args) -> dict:
    import inject_population as ip
    out = RUNS / "det_asimov_check"
    fit = ip.read_fit(out)
    truth = fig6_halo_fml()
    rows = [{"k": k, "theta_det": fit[k]["theta_ml"], "fig6_f_ml": truth[k],
             "rel": fit[k]["theta_ml"] / truth[k] - 1.0, "success": fit[k]["success"]} for k in sorted(fit)]
    res = {"config": "mcmc/configs/r2_faint_det_asimov.json", "rows": rows,
           "pass": all(abs(r["rel"]) <= 0.05 and r["success"] for r in rows if r["k"] in (4, 5, 6))}
    print(json.dumps(res, indent=1))
    return res


# ---------------------------------------------------------------------------
# Ensemble
# ---------------------------------------------------------------------------

# scope_B Secs. 10-12: the deterministic optimiser does not converge on the reference at these bins
NOT_QUOTABLE = [8, 9, 11]
VALIDATION_NOTE = ("scope_B Sec. 12: zechlin passes check 1 (|b| >= 30) and FAILS check 2 (1-10 GeV "
                   "sub-3FGL intensity 0.96e-7 against Zechlin 2016a 1.2-1.7e-7). Run by author decision. "
                   "Check 3 and the deterministic gate pass. msp is normalised to Calore et al. 2014.")


def load_tag(tag: str, ens_dir: Path) -> list:
    return [json.loads(f.read_text()) for f in sorted((ens_dir / tag).glob("r*/summary.json"))]


def ensemble_report(args) -> dict:
    ens = Path(args.ens_dir)
    ref = load_tag("ref_asimov", ens)
    if not ref:
        raise SystemExit("reference fit faint_runs/ens/ref_asimov/r000 missing (inject_population.py ensemble --model none --n 1)")
    ref = ref[0]["fit"]
    truth = fig6_halo_fml()
    res = {"reference": {k: v["theta_ml"] for k, v in ref.items()}, "fig6_f_ml": truth, "tags": {},
           "validation": VALIDATION_NOTE, "not_quotable_bins": NOT_QUOTABLE,
           "caveats": "Deterministic fits. Statistical errors only, template-level, within the published "
                      "foreground model. Injected sources share the fit's PSF kernel (optimistic). The "
                      "isotropic populations at 10-30 deg are an untested assumption (scope_B Sec. 11)."}
    tags = sorted(p.name for p in ens.iterdir() if p.is_dir() and not p.name.startswith(("_", "ref_")))
    for tag in tags:
        runs = load_tag(tag, ens)
        if not runs:
            continue
        ks = sorted(int(k) for k in runs[0]["fit"])
        per_bin = {}
        for k in ks:
            d = np.array([r["fit"][str(k)]["theta_ml"] - ref[str(k)]["theta_ml"] for r in runs])
            ok = np.array([r["fit"][str(k)]["success"] for r in runs])
            inj = np.array([r["meta"]["injected_counts_fitted_pixels"][str(k)] for r in runs])
            don = runs[0]["meta"]["donor_counts_fitted_pixels"][str(k)]
            per_bin[k] = {"n": len(d), "n_success": int(ok.sum()), "quotable": k not in NOT_QUOTABLE,
                          "delta_p05": float(np.percentile(d, 5)), "delta_p50": float(np.median(d)),
                          "delta_p95": float(np.percentile(d, 95)),
                          "delta_mean": float(d.mean()), "delta_std": float(d.std(ddof=1)) if len(d) > 1 else None,
                          "p95_over_fig6": float(np.percentile(d, 95) / truth[k]),
                          "ref_halo_err": ref[str(k)]["theta_std"],
                          "injected_counts_fitted_median": float(np.median(inj)),
                          "injected_fraction_of_counts_median": float(np.median(inj) / don)}
        res["tags"][tag] = {"n_realisations": len(runs), "per_bin": per_bin,
                            "headline_k05_p95_over_fig6": per_bin.get(5, {}).get("p95_over_fig6"),
                            "n_unresolved_median": float(np.median([r["meta"]["n_unresolved"] for r in runs]))}
        h = res["tags"][tag]["headline_k05_p95_over_fig6"]
        print(f"{tag:24s} N={len(runs):3d}  k05 p95(Delta)/fig6 = {h:+.4f}")
    if not args.no_plot:
        _plot(res, HERE / "figures" / "faint_sources.pdf")
    return res


def _plot(res: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for i, (tag, t) in enumerate(res["tags"].items()):
        ks = [k for k in sorted(t["per_bin"]) if k <= 7]   # k >= 8: small halo or no convergence, JSON only
        x = np.array(ks) + 0.08 * (i - len(res["tags"]) / 2)
        f6 = np.array([res["fig6_f_ml"][k] for k in ks])
        lo = np.array([t["per_bin"][k]["delta_p05"] for k in ks]) / f6
        md = np.array([t["per_bin"][k]["delta_p50"] for k in ks]) / f6
        hi = np.array([t["per_bin"][k]["delta_p95"] for k in ks]) / f6
        yerr = np.clip([md - lo, hi - md], 0.0, None)   # equal percentiles can differ at rounding
        ax.errorbar(x, md, yerr=yerr, fmt="o", ms=3, capsize=2, label=tag)
    ax.axhline(0.0, color="0.5", lw=0.8)
    ax.set_xlabel("energy bin k (k04, k05, k06 = 12.3, 20.8, 35.1 GeV)")
    ax.set_ylabel(r"$\Delta\theta_{\rm halo}$ / fig6 $f_{\rm ml}$ (median, 5-95%)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out)
    print(f"wrote {out}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check1", "check2", "check3", "gate", "ensemble"])
    ap.add_argument("--ens-dir", default=str(RUNS / "ens"))
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)
    fn = {"check1": check1, "check2": check2, "check3": check3, "gate": gate, "ensemble": ensemble_report}[a.cmd]
    res = fn(a)
    merge_json(a.cmd, res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
