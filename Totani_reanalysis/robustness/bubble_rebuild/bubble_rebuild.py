#!/usr/bin/env python3
r"""
Bias from rebuilding the residual-derived Fermi-bubble templates (fb_pos / fb_neg) inside mocks (5 Nov 2026).

Why: Abazajian, Li & Macias (arXiv:2610.23713, Sec. V D) rebuilt Totani's residual-derived bubbles templates inside
simulated skies and found (i) large spurious NFW emission on skies without a halo and (ii) signal absorbed at the
4.3 GeV construction energy (42% recovered there, 93% at 20.8 GeV). Our headline bubbles are residual-derived and our
null mocks (null_mocks/) held them FIXED, so this question is open for us. Scope and criteria: the scope note (this folder,
written before any mock was built).

Experiments (all on fig6, our fitter, edep mask, rho^2 halo; mock = a no-halo best fit's f_ml x its templates):
  null_chz   truth = fig6 with the Cholis set (r2_chzb_44c35636_ii_nohalo_fig6), no halo  [our worst null pair]
  null_ours  truth = fig6 with our bubbles (r2_fig4_edep), no halo                         [self-consistent null]
  inj_ours   truth = null_ours + the measured halo (r2_mask_default median coefficient per bin)  [recovery]
Each: one Asimov sky and N_POISSON = 5 Poisson skies (seeds [20261105, experiment index, r]). Every pixel with
|b| >= 10 deg in every bin is replaced by the truth (or its Poisson draw); |b| < 10 keeps the data, so the rebuild is
conditional on the disk data, as in Abazajian et al.
For each sky: (a) REBUILT: fb_pos/fb_neg re-derived from the sky with Totani's Stage-2 procedure, exactly as for the
data (systematics/rebuild_bubbles_per_variant.py build_cmd, canonical MCMC settings, fig6 components), then the fit;
(b) FIXED: the same sky fitted with the data-derived fb_pos/fb_neg (the control). Fits with and without the halo,
bins k02 (4.3 GeV, the construction energy) and k04-k06 (10-40 GeV).
Validation (V0, before any mock result is read): the same rebuild on the real data must reproduce the committed
fb_pos/fb_neg (the scope note).

Subcommands (mini repo root on the cluster):
  mocks                      all-bin mock cubes -> fermi_data/totani/processed/mock_r2/brb_<exp>_<r|asimov>.fits
  rebuild --task N           rebuild task N of rebuild_tasks() (0 = the real data, V0) -> mu_fb_{pos,neg}_brb_<tag>_counts.fits
  configs                    fit configs and jobs/r2_manifest_BRB.tsv (rebuilt + fixed, halo + nohalo, 4 bins)
  validate                   V0 -> bubble_rebuild/V0.json
  report                     after V0 passes -> bubble_rebuild/BRB_report.json
Statistical only, template-level. 2 Delta lnL is a diagnostic, never a significance.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
ROB = HERE.parent
REAN = ROB.parent
for p in (ROB / "null_mocks", ROB / "residuals", ROB / "common", REAN / "systematics"):
    sys.path.insert(0, str(p))
import null_mocks as nm  # noqa: E402
import residuals as rs  # noqa: E402

CFG_REL, RUNS_REL = nm.CFG_REL, nm.RUNS_REL
COUNTS_REL = nm.COUNTS_REL
TEMPLATES_REL = Path("fermi_data/totani/processed/templates")
MOCK_DIR_REL = Path("fermi_data/totani/processed/mock_r2")
HALO = "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf"
FIT_BINS = (2, 4, 5, 6)
N_POISSON = 5
SEED_BASE = 20261105
B_MIN = 10.0
EXPERIMENTS = {"null_chz": {"gen": "fig6_chz", "inject": False},
               "null_ours": {"gen": "fig6_ours", "inject": False},
               "inj_ours": {"gen": "fig6_ours", "inject": True}}
EXP_INDEX = {e: i for i, e in enumerate(EXPERIMENTS)}
FITTER = {"halo": "r2_mask_default", "nohalo": "r2_fig4_edep"}
INJECT_FROM = "r2_mask_default"
# V0 thresholds (the scope note, fixed 5 Nov 2026 before any rebuild ran)
V0_SUM_TOL = 0.05        # per-bin total counts of fb_pos and of fb_neg within 5% of the committed template
V0_CORR_MIN = 0.95       # pixel correlation of the rebuilt with the committed template in the 10-40 GeV bins


def reals():
    return [None] + list(range(N_POISSON))


def sky_tag(exp: str, r) -> str:
    return f"{exp}_{'asimov' if r is None else 'p%02d' % r}"


def mock_rel(exp: str, r) -> Path:
    return MOCK_DIR_REL / f"brb_{sky_tag(exp, r)}_counts.fits"


def rebuild_tasks() -> list[tuple[str | None, object]]:
    """Task 0 = the real data (V0), then every (experiment, realisation)."""
    return [(None, None)] + [(e, r) for e in EXPERIMENTS for r in reals()]


def bubble_tag(exp, r) -> str:
    return "brb_data" if exp is None else f"brb_{sky_tag(exp, r)}"


# ----------------------------------------------------------------------------- mocks

def fill_region(lat: np.ndarray, nE: int) -> np.ndarray:
    return np.broadcast_to(np.abs(lat) >= B_MIN, (nE,) + lat.shape)


def truth_cube(root: Path, cache: Path, exp: str) -> tuple[np.ndarray, np.ndarray]:
    """(truth cube, data cube): the generator's no-halo f_ml model in every bin, plus the measured halo if injected."""
    gen = EXPERIMENTS[exp]["gen"]
    run = nm.GEN_RUN[gen]
    cfg = rs.load_config(root, run)
    sky = rs.Sky(cfg)
    truth = np.zeros_like(sky.counts)
    for k in range(sky.nE):
        bm = rs.bin_model(sky, cfg, cache / run, k, which="ml")
        if bm is None:
            raise SystemExit(f"generator {run}: no result for k{k:02d}")
        truth[k] = np.clip(bm.model, 0, None)
    if EXPERIMENTS[exp]["inject"]:
        hcfg = rs.load_config(root, INJECT_FROM)
        labs = [str(x) for x in hcfg["labels"]]
        T = fits.getdata(root / TEMPLATES_REL / f"mu_{HALO}_counts.fits").astype(float)
        for k in range(sky.nE):
            f = rs.fit_coefficients(cache / INJECT_FROM, k, labs, "median")
            if f is None:
                raise SystemExit(f"{INJECT_FROM}: no result for k{k:02d}")
            truth[k] += max(float(f[labs.index(HALO)]), 0.0) * T[k]
    return truth, sky.counts, sky.lat


def build_sky(data: np.ndarray, truth: np.ndarray, lat: np.ndarray, seed=None) -> np.ndarray:
    out = np.array(data, float)
    reg = fill_region(lat, data.shape[0])
    vals = truth if seed is None else np.random.default_rng(seed).poisson(truth).astype(float)
    out[reg] = vals[reg]
    return out


def cmd_mocks(a) -> int:
    for exp in EXPERIMENTS:
        truth, data, lat = truth_cube(a.root, a.cache, exp)
        for r in reals():
            seed = None if r is None else [SEED_BASE, EXP_INDEX[exp], r]
            cube = build_sky(data, truth, lat, seed)
            p = nm.write_cube(a.root, mock_rel(exp, r), cube,
                              {"MOCKTYPE": "brb_" + ("asimov" if r is None else "poisson"), "BRBEXP": exp,
                               "BRBREAL": -1 if r is None else r, "BRBSEED": json.dumps(seed)})
            print(f"{sky_tag(exp, r)} -> {p}")
    return 0


# ----------------------------------------------------------------------------- rebuild

def rebuild_components() -> list[str]:
    import rebuild_bubbles_per_variant as rb
    return list(rb.VARIANT_COMPONENTS["baseline_rho2"])


def cmd_rebuild(a) -> int:
    import rebuild_bubbles_per_variant as rb
    exp, r = rebuild_tasks()[a.task]
    tag = bubble_tag(exp, r)
    tdir = a.root / TEMPLATES_REL
    out = a.root / "Totani_reanalysis" / "systematics" / "bubble_reextraction" / tag
    if all((tdir / f"mu_fb_{s}_{tag}_counts.fits").exists() for s in ("pos", "neg")):
        print(f"{tag}: already rebuilt")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    cmd = rb.build_cmd(tag, rebuild_components(), tdir, out, a.nsteps, a.nwalkers, a.burn, a.thin)
    counts = a.root / (COUNTS_REL if exp is None else mock_rel(exp, r))
    if not counts.exists():
        raise SystemExit(f"{counts} missing (run `mocks` first)")
    cmd += ["--counts", str(counts)]
    print("$ " + " ".join(cmd))
    subprocess.run(cmd, check=True, env=rb._subprocess_env())
    rep = {"tag": tag, "counts": str(counts), "components": rebuild_components(),
           "mcmc": {"nsteps": a.nsteps, "nwalkers": a.nwalkers, "burn": a.burn, "thin": a.thin}, "sums": {}}
    for s in ("pos", "neg"):
        src = out / f"mu_fb_{s}_counts.fits"
        cube = np.asarray(fits.getdata(src), float)
        if not np.isfinite(cube).all() or float(np.abs(cube).sum()) == 0.0:
            raise SystemExit(f"{src}: empty or non-finite, not copied")
        shutil.copy2(src, tdir / f"mu_fb_{s}_{tag}_counts.fits")
        rep["sums"][s] = [float(x) for x in np.nansum(cube, axis=(1, 2))]
    (out / "rebuild.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(f"{tag}: rebuilt -> mu_fb_{{pos,neg}}_{tag}_counts.fits")
    return 0


# ----------------------------------------------------------------------------- fits

def run_name(exp, r, variant: str, state: str) -> str:
    return f"r2_brb_{sky_tag(exp, r)}_{variant}_{state}"


def fit_config(root: Path, exp, r, variant: str, state: str) -> tuple[str, dict]:
    base = FITTER[state]
    cfg = copy.deepcopy(json.loads((root / CFG_REL / f"{base}.json").read_text()))
    run = run_name(exp, r, variant, state)
    labels = list(cfg["labels"])
    if variant == "rebuilt":
        tag = bubble_tag(exp, r)
        labels = [f"{l}_{tag}" if l in ("fb_pos", "fb_neg") else l for l in labels]
        cfg["negative_keys"] = [k if k != "fb_neg" else f"fb_neg_{tag}" for k in cfg.get("negative_keys", [])]
    cfg.update({"_comment": (f"Bubble-rebuild bias test (robustness/bubble_rebuild/the scope note, 5 Nov 2026): {base} on the "
                             f"{sky_tag(exp, r)} sky with {'bubbles rebuilt from that sky' if variant == 'rebuilt' else 'the data-derived bubbles (control)'}."),
                "name": f"pixelwise_{run}", "mcmc_dir": f"../pixelwise_r2/{run}", "init_from_dir": f"../pixelwise_r2/{base}",
                "counts": f"../../../{mock_rel(exp, r).as_posix()}", "labels": labels})
    return run, cfg


def fit_rows():
    rows = []
    for exp in EXPERIMENTS:
        for r in reals():
            for variant in ("rebuilt", "fixed"):
                for state in ("halo", "nohalo"):
                    rows.append((exp, r, variant, state))
    return rows


def data_rows():
    """V0 data refit with the data-rebuilt bubbles (halo only, the 10-40 GeV bins)."""
    return [("halo", k) for k in (4, 5, 6)]


def cmd_configs(a) -> int:
    lines = []
    for exp, r, variant, state in fit_rows():
        run, cfg = fit_config(a.root, exp, r, variant, state)
        (a.root / CFG_REL / f"{run}.json").write_text(json.dumps(cfg, indent=2) + "\n")
        lines += [f"{(CFG_REL / (run + '.json')).as_posix()}\t{k}\t{run}" for k in FIT_BINS]
    # V0 data refit
    cfg = copy.deepcopy(json.loads((a.root / CFG_REL / f"{FITTER['halo']}.json").read_text()))
    cfg["labels"] = [f"{l}_brb_data" if l in ("fb_pos", "fb_neg") else l for l in cfg["labels"]]
    cfg["negative_keys"] = [k if k != "fb_neg" else "fb_neg_brb_data" for k in cfg.get("negative_keys", [])]
    run = "r2_brb_data_rebuilt_halo"
    cfg.update({"_comment": "Bubble-rebuild V0: the real data with bubbles rebuilt by this pipeline (the scope note).",
                "name": f"pixelwise_{run}", "mcmc_dir": f"../pixelwise_r2/{run}", "init_from_dir": f"../pixelwise_r2/{FITTER['halo']}"})
    (a.root / CFG_REL / f"{run}.json").write_text(json.dumps(cfg, indent=2) + "\n")
    v0 = [f"{(CFG_REL / (run + '.json')).as_posix()}\t{k}\t{run}" for _, k in data_rows()]
    man = a.root / "jobs" / "r2_manifest_BRB.tsv"
    man.write_text("# config\tbin\trun   (bubble-rebuild bias test, robustness/bubble_rebuild/the scope note; V0 data refit first)\n"
                   + "\n".join(v0 + lines) + "\n")
    print(f"{len(v0) + len(lines)} tasks -> {man} (first {len(v0)} = V0 data refit)")
    return 0


# ----------------------------------------------------------------------------- V0 and report

def cmd_validate(a) -> int:
    tdir = a.root / TEMPLATES_REL
    res = {"criteria": {"sum_tol": V0_SUM_TOL, "corr_min": V0_CORR_MIN, "bins": [4, 5, 6]}, "templates": {}}
    ok = True
    for s in ("pos", "neg"):
        ref = np.asarray(fits.getdata(tdir / f"mu_fb_{s}_counts.fits"), float)
        new = np.asarray(fits.getdata(tdir / f"mu_fb_{s}_brb_data_counts.fits"), float)
        rows = {}
        for k in (4, 5, 6):
            rsum = float(ref[k].sum()); nsum = float(new[k].sum())
            corr = float(np.corrcoef(ref[k].ravel(), new[k].ravel())[0, 1])
            good = abs(nsum / rsum - 1) <= V0_SUM_TOL and corr >= V0_CORR_MIN
            ok &= good
            rows[f"k{k:02d}"] = {"sum_ratio": nsum / rsum, "corr": corr, "pass": bool(good)}
        res["templates"][s] = rows
    hcfg_labs = [str(x) for x in rs.load_config(a.root, "r2_brb_data_rebuilt_halo")["labels"]]
    ref_labs = [str(x) for x in rs.load_config(a.root, FITTER["halo"])["labels"]]
    res["halo_refit"] = {}
    for k in (4, 5, 6):
        q = rs.fit_coefficients(a.cache / "r2_brb_data_rebuilt_halo", k, hcfg_labs, "median")
        q0 = rs.fit_coefficients(a.cache / FITTER["halo"], k, ref_labs, "median")
        res["halo_refit"][f"k{k:02d}"] = None if q is None else {"rebuilt": float(q[hcfg_labs.index(HALO)]),
                                                                 "committed": float(q0[ref_labs.index(HALO)])}
    res["pass"] = bool(ok)
    (HERE / "V0.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0 if ok else 1


def halo_of(cache: Path, root: Path, run: str, k: int):
    cfg = rs.load_config(root, run)
    labs = [str(x) for x in cfg["labels"]]
    f = rs.fit_coefficients(cache / run, k, labs, "median")
    return None if f is None or HALO not in labs else float(f[labs.index(HALO)])


def loglike(cache: Path, run: str, k: int):
    p = cache / run / f"mcmc_results_k{k:02d}.npz"
    return float(np.load(p, allow_pickle=True)["loglike_ml"]) if p.exists() else None


def cmd_report(a) -> int:
    v0 = HERE / "V0.json"
    if not v0.exists() or not json.loads(v0.read_text()).get("pass"):
        raise SystemExit("V0 has not passed: the rebuild pipeline does not reproduce the data templates; nothing is read")
    truth = {}
    hcfg = rs.load_config(a.root, INJECT_FROM)
    labs = [str(x) for x in hcfg["labels"]]
    for k in FIT_BINS:
        f = rs.fit_coefficients(a.cache / INJECT_FROM, k, labs, "median")
        truth[k] = max(float(f[labs.index(HALO)]), 0.0)
    out = {"injected_truth": {f"k{k:02d}": v for k, v in truth.items()}, "experiments": {}}
    for exp in EXPERIMENTS:
        E = {}
        for variant in ("rebuilt", "fixed"):
            per = {}
            for k in FIT_BINS:
                vals, d2 = [], []
                for r in reals():
                    h = halo_of(a.cache, a.root, run_name(exp, r, variant, "halo"), k)
                    l1 = loglike(a.cache, run_name(exp, r, variant, "halo"), k)
                    l0 = loglike(a.cache, run_name(exp, r, variant, "nohalo"), k)
                    vals.append(h)
                    d2.append(None if l1 is None or l0 is None else 2 * (l1 - l0))
                pois = [v for v, r in zip(vals, reals()) if r is not None and v is not None]
                row = {"asimov": vals[0], "poisson": vals[1:], "poisson_mean": float(np.mean(pois)) if pois else None,
                       "poisson_sd": float(np.std(pois, ddof=1)) if len(pois) > 1 else None, "two_dlnl": d2}
                if EXPERIMENTS[exp]["inject"] and truth[k] > 0:
                    row["recovery_asimov"] = None if vals[0] is None else vals[0] / truth[k]
                    row["recovery_poisson_mean"] = None if not pois else float(np.mean(pois)) / truth[k]
                per[f"k{k:02d}"] = row
            E[variant] = per
        out["experiments"][exp] = E
    out["reading"] = ("null_*: induced halo (truth 0) with rebuilt vs fixed bubbles; inj_ours: recovery = fitted / injected. "
                      "Material (the scope note): |rebuilt - fixed| > 0.05 in the 20.8 GeV coefficient, or recovery outside "
                      "[0.9, 1.1] at 10-40 GeV. Statistical only, template-level.")
    (HERE / "BRB_report.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1)[:4000])
    return 0


def main(argv=None) -> int:
    import rpaths
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--cache", type=Path, default=None, help="run dirs (default <root>/Totani_reanalysis/mcmc/pixelwise_r2)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("mocks")
    rb = sub.add_parser("rebuild")
    rb.add_argument("--task", type=int, required=True)
    rb.add_argument("--nsteps", type=int, default=300000)
    rb.add_argument("--nwalkers", type=int, default=64)
    rb.add_argument("--burn", type=int, default=50000)
    rb.add_argument("--thin", type=int, default=10)
    sub.add_parser("configs")
    sub.add_parser("validate")
    sub.add_parser("report")
    a = ap.parse_args(argv)
    a.cache = a.cache or a.root / RUNS_REL
    return {"mocks": cmd_mocks, "rebuild": cmd_rebuild, "configs": cmd_configs, "validate": cmd_validate,
            "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
