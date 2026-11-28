#!/usr/bin/env python3
"""B8b: the injected-electron (IE) envelope, pixelwise. Configs, manifests and template conversion.

Written 1 Nov 2026 (design fixed in injected_electrons/the scope note, "Redesign 29 Oct", "Decision 29 Oct", "Addition 29 Oct",
"Decision 1 Nov"). Runs on the cluster from the mini repo root (`convert` needs numpy, astropy and healpy, as d3_build).

    python3 Totani_reanalysis/robustness/injected_electrons/ie_envelope.py configs --variant own
    python3 Totani_reanalysis/robustness/injected_electrons/ie_envelope.py configs --variant large
    python3 Totani_reanalysis/robustness/injected_electrons/ie_envelope.py configs --pipetest
    python3 Totani_reanalysis/robustness/injected_electrons/ie_envelope.py convert --model baseline2012 --variant own \
        --gp-out galprop/runs/out/ie_fig6_own --galdef galprop/runs/galdef/galdef_57_ie_fig6_own

Members (member config -> electron template model):
    fig6_ours      r2_mask_default                 baseline2012
    fig6_chzb      r2_chzb_44c35636_ii_fig6        baseline2012
    sa50r12_ours   r2_g3d_own_sa50_r12             sa50_r12
    sa50r12_chzb   r2_chzb_44c35636_ii_sa50_r12    sa50_r12
States: `noh` (halo removed) and `h` (halo kept), both with the electron template free per bin (>= 0, as the published
co-fit). Everything else is the member's config unchanged. Seeds: the member's own pixelwise results (its mcmc_dir);
the electron coefficient, absent there, takes the default initialisation.
Electron template label: ie57_<model>_<variant>_psf (B13). `--pipetest` uses the semi-analytic hardic_bulge_burst_l_psf,
k05 only, run names r2_iet_*: a pipeline test, never a result (B8b brief).

`convert`: B13's GALPROP bremss + IC maps -> mu_ie57_<model>_<variant>_counts.fits on our grid (see its docstring),
then PSF-folded by psf_utils.py. jobs/ie_convert.qsub does both.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CFG_REL = Path("Totani_reanalysis/mcmc/configs")
TPL_REL = Path("fermi_data/totani/processed/templates")
MEMBERS = {
    "fig6_ours": ("r2_mask_default", "baseline2012"),
    "fig6_chzb": ("r2_chzb_44c35636_ii_fig6", "baseline2012"),
    "sa50r12_ours": ("r2_g3d_own_sa50_r12", "sa50_r12"),
    "sa50r12_chzb": ("r2_chzb_44c35636_ii_sa50_r12", "sa50_r12"),
}
STATES = ("noh", "h")
VARIANTS = ("own", "large")
BINS = tuple(range(13))
PIPETEST_LABEL = "hardic_bulge_burst_l_psf"
PIPETEST_BINS = (5,)


def ie_label(model: str, variant: str) -> str:
    return f"ie57_{model}_{variant}_psf"


def is_halo(label: str) -> bool:
    return str(label).lower().startswith("nfw")


def run_id(member: str, state: str, variant: str | None) -> str:
    return f"r2_iet_{member}_{state}" if variant is None else f"r2_ie_{member}_{state}_{variant}"


def make_config(member_cfg: dict, member_run: str, member: str, state: str, label: str, run: str) -> dict:
    """Member config with the electron template added (free, >= 0) and, for `noh`, the halo removed."""
    c = {k: v for k, v in member_cfg.items() if not k.startswith("_")}
    labels = [lab for lab in member_cfg["labels"] if not (state == "noh" and is_halo(lab))]
    if state == "h" and not any(is_halo(lab) for lab in labels):
        raise SystemExit(f"{member_run}: no halo label (nfw*) in {member_cfg['labels']}")
    if label in labels:
        raise SystemExit(f"{member_run}: already carries {label}")
    labels.append(label)
    neg = [k for k in member_cfg.get("negative_keys", []) if not (state == "noh" and k.lower().startswith("nfw"))]
    if any(k and k.lower() in label.lower() for k in neg):
        raise SystemExit(f"negative_keys {neg} would match the electron label {label}: it must stay >= 0")
    c.update(labels=labels, negative_keys=neg or ["fb_neg"], name=f"pixelwise_{run}", mcmc_dir=f"../pixelwise_r2/{run}")
    # seed: the member's own pixelwise results (f_ml per bin); unmatched labels take the default init
    c["init_from_dir"] = member_cfg["mcmc_dir"]
    c["_comment"] = (f"B8b injected-electron envelope ({'PIPELINE TEST, not a result' if run.startswith('r2_iet_') else 'IE'}): "
                     f"member {member} = {member_run}, state {state} ({'halo removed' if state == 'noh' else 'halo kept'}), "
                     f"electron template {label} free per bin (>= 0). Seed: the member's own results. "
                     f"Written by injected_electrons/ie_envelope.py on the cluster. See injected_electrons/the scope note.")
    return dict(sorted(c.items(), key=lambda kv: (not kv[0].startswith("_"), kv[0])))


def cmd_configs(a) -> int:
    root = Path(a.root)
    cfgdir = root / CFG_REL
    rows = []
    for member, (mrun, model) in MEMBERS.items():
        src = cfgdir / f"{mrun}.json"
        if not src.exists():
            raise SystemExit(f"missing member config {src}")
        mc = json.loads(src.read_text())
        label = PIPETEST_LABEL if a.pipetest else ie_label(model, a.variant)
        tpl = root / TPL_REL / f"mu_{label}_counts.fits"
        if a.pipetest and not tpl.exists():
            raise SystemExit(f"missing {tpl}")
        for state in STATES:
            run = run_id(member, state, None if a.pipetest else a.variant)
            cfg = make_config(mc, mrun, member, state, label, run)
            out = cfgdir / f"{run}.json"
            out.write_text(json.dumps(cfg, indent=2) + "\n")
            for k in (PIPETEST_BINS if a.pipetest else BINS):
                rows.append((str(CFG_REL / f"{run}.json"), k, run))
    tag = "IET" if a.pipetest else f"IE_{a.variant}"
    man = root / "jobs" / f"r2_manifest_{tag}.tsv"
    head = ("# config\tbin\trun   (B8b IE envelope, " + ("PIPELINE TEST with the semi-analytic template, k05" if a.pipetest
            else f"variant {a.variant}, 4 members x 2 states x 13 bins") + "; written by ie_envelope.py)\n")
    man.write_text(head + "".join(f"{c}\t{k}\t{r}\n" for c, k, r in rows))
    print(f"wrote {len(rows)} tasks -> {man}")
    return 0


def _find_one(folder: Path, prefix: str) -> Path:
    c = sorted(p for p in folder.iterdir() if p.name.startswith(prefix) and p.name.endswith(".gz"))
    if len(c) != 1:
        raise SystemExit(f"expected one {prefix}*.gz in {folder}, found {[p.name for p in c]}")
    return c[0]


def cmd_convert(a) -> int:
    """GALPROP v57 bremss + IC maps of the injected population -> mu_ie57_<model>_<variant>_counts.fits on our grid.

    Same reader, checks, energy interpolation, reprojection and exposure as build_iem_grid_template.py
    --galprop-version 57 (imported, not copied), with two differences, both because this is not a diffuse
    foreground: no pi0 map (no nuclei are injected), and the 1-100 GeV slope window is reported, not enforced
    (the window was set for diffuse emission; a hard injected population can sit outside it). The TUNIT check stays.
    """
    import numpy as np
    root = Path(a.root).resolve()
    mt = root / "Totani_paper_check" / "make_templates"
    sys.path.insert(0, str(mt))
    import build_iem_grid_template as bic  # noqa: E402
    import galprop_v57_io as g57  # noqa: E402

    gp = Path(a.gp_out)
    if not (gp / "DONE").exists():
        raise SystemExit(f"{gp} has no DONE marker: the GALPROP run has not finished")
    galdef = g57.parse_galdef_values(str(a.galdef)) if a.galdef else None
    files = {c: _find_one(gp, p) for c, p in (("bremss", "bremss_healpix_57_"), ("ics", "ics_isotropic_healpix_57_"))}
    maps = {}
    for c, f in files.items():
        sm = g57.read_skymap(str(f))
        g57.check_expectations(sm, a.nside, a.ordering, galdef)
        tu = sm["tunit"].lower().replace(" ", "")
        if a.units == "dnde" and any(s in tu for s in ("mev2", "mev^2", "mev**2", "e^2", "e2dn")):
            raise SystemExit(f"{f.name}: TUNIT '{sm['tunit']}' says E^2 dN/dE but dnde was declared")
        maps[c] = sm
    g57.check_same_grid(list(maps.values()))

    _, hdr, _, _, Ectr, dE = bic.read_counts_and_ebounds(bic.os.path.join(bic.DATA_DIR, "processed", "counts_ccube_1000to1000000.fits"))
    w = bic.WCS(hdr).celestial
    ny, nx = hdr["NAXIS2"], hdr["NAXIS1"]
    lon, lat = bic.lonlat_grids(w, ny, nx)
    omega = bic.pixel_solid_angle_map(w, ny, nx, 0.125)
    expo, E_exp = bic.read_exposure(bic.os.path.join(bic.DATA_DIR, "processed", "expcube_1000to1000000.fits"))
    if expo.shape[0] != Ectr.size and E_exp is not None:
        expo = bic.resample_exposure_logE(expo, E_exp, Ectr)
    mu, slopes = {}, {}
    for c, sm in maps.items():
        dnde = sm["spectra"] if a.units == "dnde" else sm["spectra"] / (sm["E_mev"][None, :] ** 2)
        slopes[c] = float(g57.spectral_slope(dnde if a.units == "dnde" else sm["spectra"], sm["E_mev"]))
        cube = bic.reproject_healpix_to_car(bic.interp_energy_planes_healpix(dnde, sm["E_mev"], Ectr, label=files[c].name),
                                            sm["nside"], sm["ordering"], lon, lat)
        mu[c] = cube * expo * omega[None, :, :] * dE[:, None, None]
    tot = mu["bremss"] + mu["ics"]
    if not np.all(np.isfinite(tot)) or tot.sum() <= 0:
        raise SystemExit("electron template is empty or not finite")
    out = root / TPL_REL / (f"mu_{a.label}_counts.fits" if a.label else f"mu_ie57_{a.model}_{a.variant}_counts.fits")
    bic.write_cube(str(out), tot, hdr, bunit="counts")
    rep = dict(out=str(out), gp_out=str(gp), files={c: f.name for c, f in files.items()}, units=a.units,
               slope_1_100GeV=slopes, counts_total=float(tot.sum()),
               counts_per_bin={"bremss": [float(x) for x in mu["bremss"].sum(axis=(1, 2))],
                               "ics": [float(x) for x in mu["ics"].sum(axis=(1, 2))]})
    out.with_suffix(".json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "counts_per_bin"}, indent=2))
    return 0


def cmd_steptest(a) -> int:
    """1 Nov 2026 step test: PSF-folded ROI totals of the dt 200 yr and dt 1000 yr runs per member, every bin within 1%."""
    import numpy as np
    from astropy.io import fits
    root = Path(a.root).resolve()
    sys.path.insert(0, str(root / "Totani_paper_check" / "make_templates"))
    import build_iem_grid_template as bic  # noqa: E402
    _, hdr, _, _, Ectr, _ = bic.read_counts_and_ebounds(bic.os.path.join(bic.DATA_DIR, "processed", "counts_ccube_1000to1000000.fits"))
    w = bic.WCS(hdr).celestial
    lon, lat = bic.lonlat_grids(w, hdr["NAXIS2"], hdr["NAXIS1"])
    roi = bic.roi_mask(lon, lat)
    res, ok = {"criterion": "|ROI total (dt 1000 yr) / ROI total (dt 200 yr) - 1| <= 0.01 in every bin k00-k12, "
                            "PSF-folded, per member (injected_electrons/the scope note, 1 Nov 2026)", "members": {}}, True
    for member in ("fig6", "sa50r12"):
        tot = {}
        for dt in ("200", "1000"):
            f = root / TPL_REL / f"mu_iestep_{member}_dt{dt}_psf_counts.fits"
            with fits.open(f) as h:
                tot[dt] = np.array([float(np.nansum(np.asarray(h[0].data[k], dtype=float)[roi])) for k in range(Ectr.size)])
        r = tot["1000"] / tot["200"]
        p = bool(np.all(np.abs(r - 1.0) <= 0.01))
        ok &= p
        res["members"][member] = {"ratio_per_bin": [float(x) for x in r], "max_abs_dev": float(np.max(np.abs(r - 1.0))),
                                  "pass": p}
        print(f"{member}: ratio per bin {np.round(r, 4).tolist()} -> {'PASS' if p else 'FAIL'}")
    res["pass"] = ok
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print("->", a.out, "PASS" if ok else "FAIL")
    return 0 if ok else 1


NOHALO_REF = {"fig6_ours": "r2_fig4_edep", "fig6_chzb": "r2_chzb_44c35636_ii_nohalo_fig6",
              "sa50r12_ours": "r2_g3d_nohalo_sa50_r12", "sa50r12_chzb": "r2_chzb_44c35636_ii_nohalo_sa50_r12"}
BAND = (4, 5, 6)
BURN = 20          # stranded leading steps dropped from every chain statistic (RUNBOOK sec. 0)


def _npz(cache: Path, run: str, k: int):
    import numpy as np
    f = cache / run / f"mcmc_results_k{k:02d}.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=True)
    return [str(x) for x in z["labels"]], z


def _coef(cache, run, k, pick):
    r = _npz(cache, run, k)
    if r is None:
        return None
    labs, z = r
    idx = [i for i, l in enumerate(labs) if pick(l)]
    if not idx:
        return None
    i = idx[0]
    return {"p50": float(z["f_p50"][i]), "p16": float(z["f_p16"][i]), "p84": float(z["f_p84"][i]),
            "lnl": float(z["loglike_ml"])}


def _corr(cache, run, k):
    """Posterior correlation of the halo with every other template (chain, first BURN steps dropped)."""
    import numpy as np
    r = _npz(cache, run, k)
    if r is None or "chain" not in r[1].files:
        return None
    labs, z = r
    ch = np.asarray(z["chain"], dtype=float)[BURN:].reshape(-1, len(labs))
    ih = [i for i, l in enumerate(labs) if is_halo(l)]
    if not ih:
        return None
    c = np.corrcoef(ch, rowvar=False)
    return {labs[j]: round(float(c[ih[0], j]), 3) for j in range(len(labs)) if j != ih[0]}


def cmd_report(a) -> int:
    """Halo survival with the injected electrons present, per member and variant (fixed rule: every member >= 0.9 over
    10-40 GeV). Pending rows are marked. Statistical only, template-level; 2 Delta lnL a diagnostic, never a significance."""
    import numpy as np
    cache = Path(a.cache)
    ntau = {}
    if a.logs:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sphericity_3d"))
        sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "common"))
        try:
            import s3d
            ntau = s3d.n_tau_table(Path(a.logs))
        except Exception as e:  # convergence then shows as unknown, never as a pass
            print("N/tau table not read:", e)
    is_e = lambda l: l.startswith("ie57_") or l.startswith("hardic_")
    out = {"rule": "halo decisively preferred over the injected electrons if every member keeps >= 0.9 of its halo "
                   "over 10-40 GeV (sum k04-k06 of posterior medians), per variant; injected_electrons/the scope note 29 Oct",
           "statistical_only": True, "variants": {}}
    for var, tag in (("semi_analytic", None), ("own", "own"), ("large", "large")):
        rows, survs = {}, []
        for member, (mrun, _model) in MEMBERS.items():
            h, n = run_id(member, "h", tag), run_id(member, "noh", tag)
            per, miss = {}, []
            for k in BINS:
                ref = _coef(cache, mrun, k, is_halo)
                hb = _coef(cache, h, k, is_halo)
                eh = _coef(cache, h, k, is_e)
                en = _coef(cache, n, k, is_e)
                nb = _coef(cache, n, k, lambda l: True)
                n0 = _coef(cache, NOHALO_REF[member], k, lambda l: True)
                if hb is None or nb is None:
                    miss.append(k)
                    continue
                d = {"halo_with_e": hb["p50"], "halo_ref": ref["p50"] if ref else None,
                     "survival": hb["p50"] / ref["p50"] if ref and ref["p50"] else None,
                     "e_coef_h": eh["p50"] if eh else None, "e_coef_noh": en["p50"] if en else None,
                     "2dlnl_b_vs_a": 2 * (hb["lnl"] - nb["lnl"]),
                     "2dlnl_a_vs_none": 2 * (nb["lnl"] - n0["lnl"]) if n0 else None,
                     "2dlnl_haloonly_vs_a": 2 * (ref["lnl"] - nb["lnl"]) if ref else None,
                     "ntau_h": ntau.get((h, k)), "ntau_noh": ntau.get((n, k))}
                per[f"k{k:02d}"] = d
            band = [per.get(f"k{k:02d}") for k in BAND]
            done = all(b is not None and b["halo_ref"] is not None for b in band)
            row = {"halo_run": h, "noh_run": n, "member_run": mrun, "missing_bins": miss, "per_bin": per,
                   "pending": bool(miss)}
            if done:
                s = sum(b["halo_with_e"] for b in band) / sum(b["halo_ref"] for b in band)
                row["survival_10_40"] = s
                row["sum_2dlnl_b_vs_a_10_40"] = sum(b["2dlnl_b_vs_a"] for b in band)
                if all(b["2dlnl_a_vs_none"] is not None for b in band):
                    row["sum_2dlnl_a_vs_none_10_40"] = sum(b["2dlnl_a_vs_none"] for b in band)
                row["sum_2dlnl_haloonly_vs_a_10_40"] = sum(b["2dlnl_haloonly_vs_a"] for b in band)
                unk = [k for k in BAND if per[f"k{k:02d}"]["ntau_h"] is None or per[f"k{k:02d}"]["ntau_noh"] is None]
                low = [k for k in BAND if any((per[f"k{k:02d}"][x] or 1e9) < 50 for x in ("ntau_h", "ntau_noh"))]
                row["ntau_unknown_bins"], row["ntau_below_50_bins"] = unk, low
                row["corr_k05"] = _corr(cache, h, 5)
                survs.append(s)
            rows[member] = row
        complete = len(survs) == len(MEMBERS)
        out["variants"][var] = {"members": rows, "survival_envelope_10_40": [min(survs), max(survs)] if survs else None,
                                "complete": complete,
                                "rule_met": (min(survs) >= 0.9) if complete else None}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    # markdown
    L = ["# Injected-electron envelope (B8b)", "", "Halo survival = halo coefficient with the electron template free / the member's "
         "halo fit without it. Rule fixed 29 Oct: decisive if every member keeps >= 0.9 over 10-40 GeV. Statistical only, "
         "template-level. 2 Delta lnL is a diagnostic, never a significance. Pending rows have no number.", ""]
    for var, v in out["variants"].items():
        L += [f"## {var}", "", "| member | survival 10-40 GeV | survival k04 / k05 / k06 | electron coef. (h) k05 | 2dlnL (b) vs (a) | "
              "2dlnL (a) vs none | 2dlnL halo-only vs (a) | r(halo, e) k05 | N/tau |", "|---|---|---|---|---|---|---|---|---|"]
        for m, r in v["members"].items():
            if "survival_10_40" not in r:
                L.append(f"| {m} | pending ({len(r['missing_bins'])} bins missing) | | | | | | | |")
                continue
            sv = " / ".join(f"{r['per_bin'][f'k{k:02d}']['survival']:.3f}" for k in BAND)
            ek = r["per_bin"]["k05"]["e_coef_h"]
            cr = r.get("corr_k05") or {}
            re_ = next((c for l, c in cr.items() if is_e(l)), None)
            nt = "unknown in " + ",".join(f"k{k:02d}" for k in r["ntau_unknown_bins"]) if r["ntau_unknown_bins"] else (
                 "below 50 in " + ",".join(f"k{k:02d}" for k in r["ntau_below_50_bins"]) if r["ntau_below_50_bins"] else ">= 50")
            a0 = r.get("sum_2dlnl_a_vs_none_10_40")
            L.append(f"| {m} | {r['survival_10_40']:.3f} | {sv} | {ek:.3g} | {r['sum_2dlnl_b_vs_a_10_40']:.1f} | "
                     f"{'-' if a0 is None else f'{a0:.1f}'} | {r['sum_2dlnl_haloonly_vs_a_10_40']:.1f} | "
                     f"{'-' if re_ is None else re_} | {nt} |")
        env = v["survival_envelope_10_40"]
        L += ["", f"Envelope {env[0]:.3f}-{env[1]:.3f}; rule met: {v['rule_met']}" if env else "No member complete.", ""]
    Path(a.out).with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="mini repo root")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("configs")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--variant", choices=VARIANTS)
    g.add_argument("--pipetest", action="store_true")
    p = sub.add_parser("convert")
    p.add_argument("--model", required=True, choices=("baseline2012", "sa50_r12"))
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--gp-out", required=True, help="GALPROP output folder of the run")
    p.add_argument("--galdef", default=None)
    p.add_argument("--units", choices=("dnde", "e2dnde"), default="dnde")
    p.add_argument("--nside", type=int, default=128)
    p.add_argument("--ordering", choices=("RING", "NESTED"), default="RING")
    p.add_argument("--label", default=None, help="output label (mu_<label>_counts.fits) instead of ie57_<model>_<variant>")
    p = sub.add_parser("report")
    p.add_argument("--cache", required=True)
    p.add_argument("--logs", default=None)
    p.add_argument("--out", required=True, help="JSON path; the .md goes beside it")
    p = sub.add_parser("steptest")
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"configs": cmd_configs, "convert": cmd_convert, "steptest": cmd_steptest, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
