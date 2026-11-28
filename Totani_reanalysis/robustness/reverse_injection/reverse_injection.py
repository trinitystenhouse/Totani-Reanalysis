#!/usr/bin/env python3
r"""
Reverse injection test (pre-registered 26 Nov 2026: halo-excess/the pre-registration note).

Question. Does a sky made of our baseline foregrounds, our bubble templates and a flat-spectrum uniform bubble-interior
component, with NO halo, make the rho^2 halo template (fitted the way the data are fitted, with no interior template)
return a spectrum that peaks in the 20.8 GeV bin (k05), as the data's halo coefficient does?

Everything below follows the pre-registration to the letter. No criterion is set or changed here.

Generators (truth, halo = 0, noiseless Asimov, all 13 bins k00-k12). A generator's no-halo best fit at f_ml times its
templates, in the fit pixels, pixels outside the fit mask keeping the data (the null_mocks.build_mock rule):
  G1  r2_bint_fbflat_nohalo           our bubbles + uniform interior (fb_flat)
  G2  r2_bint_chzflatE_nohalo         outline E interior (chz_flat_44c35636_psf)
  G3  r2_chzb_44c35636_ii_nohalo_fig6 the null-mock fig6_chz generator, extended from k03-k07 to all 13 bins
Fitter `ours`: the deterministic global fit of Sec. II C (run_global_fit.py, fit_global_one_bin, as the quick_global
runs), on the r2_mask_default templates (fig6 foregrounds, our bubbles, rho^2 halo free in sign, NO interior template),
plus its no-halo twin (r2_fig4_edep templates) for 2 Delta lnL.
Gates (must pass before G1-G3 are read), both on k04-k06:
  V0  fitter null: r2_fig4_edep's own no-halo f_ml as truth, fitted with the halo free: |halo coefficient| <= 0.01.
  V1  recovery: G1 plus the data's own deterministic halo coefficient (quick_global fig6) injected: the fit recovers the
      injected coefficient within 10 % in each bin.
Reading (descriptive, quantities only): per generator the induced halo coefficient and Fisher sigma per bin beside the
data's deterministic coefficient, the induced 10-40 GeV sum as a fraction of the data's, the bin where the induced
spectrum peaks (argmax over k00-k12 of the coefficient) and 2 Delta lnL over 10-40 GeV. Statistical only, template
level, noiseless mocks, consistency not detection. 2 Delta lnL is a diagnostic, never a significance.

Subcommands
  build    Asimov mocks for G1-G3 (all 13 bins) and the V0, V1 mocks (k04-k06) -> <work>/mocks/*.npz, plus the data's
           deterministic coefficients -> <work>/data_deterministic.json and the input md5s -> <work>/input_md5.json
  fit      deterministic fits (halo and no-halo twin) per generator and bin, parallel over tasks with --workers
  gate     V0 and V1 as written -> <work>/gate.json (exit 2 if not passed)
  report   REVERSE_INJECTION.json, refusing unless gate.json says pass
  inputs   writes INPUTS.md (every input file with size and md5)
  mcmc-stage  the cluster inputs for the pre-registered G1 pixelwise MCMC at k03-k07 (jobs_ng/stage/, see jobs_ng/README.md)

Run from anywhere:  python reverse_injection.py <subcommand> [--work DIR] [--workers N]
Default paths are the Mac layout. On another machine give --data-root, --cfg-dir, --cache, --qg-dir, --code-dir
(see README.md and INPUTS.md).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]                      # .../halo-excess
PHD = HERE.parents[3]
ALL_BINS = tuple(range(13))
BAND = (4, 5, 6)                               # 10-40 GeV
PEAK_BIN = 5                                   # 20.8 GeV
HALF = 0.5
V0_TOL = 0.01                                  # pole units, about 2.5 % of the data's 0.397
V1_TOL = 0.10
DATE = "2026-11-26"

HALO_T = "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf"
FIT_TEMPLATES = ["gas_psf", "iso", "ps", "loopA_psf", "loopB_psf", "ics_psf", HALO_T, "fb_pos", "fb_neg"]
TWIN_TEMPLATES = [t for t in FIT_TEMPLATES if t != HALO_T]
NEG_KEYS = {"halo": ["nfw", "fb_neg"], "nohalo": ["fb_neg"]}       # r2_mask_default and r2_fig4_edep
FITTER_CFG = "r2_mask_default"
GENERATORS = {"G1": "r2_bint_fbflat_nohalo", "G2": "r2_bint_chzflatE_nohalo", "G3": "r2_chzb_44c35636_ii_nohalo_fig6"}
V0_RUN = "r2_fig4_edep"                        # the fitter's own no-halo fit (null_mocks GATE_ONLY fig6_ours)
GATE_RUNS = {"V0": V0_RUN, "V1": V0_RUN}  # V1 corrected 26 Nov 2026
MOCKS = ("G1", "G2", "G3", "V0", "V1")
MOCK_BINS = {"G1": ALL_BINS, "G2": ALL_BINS, "G3": ALL_BINS, "V0": BAND, "V1": BAND}
MASK_KEYS = ("roi_lon", "roi_lat", "include_disk", "disk_cut", "ext_mask", "binsz")
CFG_KEYS = ("counts", "expo", "templates_dir", "ext_mask")
COUNTS_NAME = "counts_ccube_1000to1000000.fits"
EXPO_NAME = "expcube_1000to1000000.fits"
# G3's config is not in the mini repo (it was built on the cluster); this is the stored config of the same run
# (injected_electrons/tests/fixtures/chz_ref_2026-11-24/configs/r2_chzb_44c35636_ii_nohalo_fig6.json), used only when
# <cfg-dir>/<run>.json is absent. Labels are checked against the stored result's labels at build.
FALLBACK_CFG = {
    "r2_chzb_44c35636_ii_nohalo_fig6": {
        "base_config": "base_pixelwise.json",
        "ext_mask": "../../../fermi_data/totani/processed/templates/mask_sources_combined_edep.fits",
        "include_disk": False, "disk_cut": 10.0, "roi_lat": 60.0,
        "labels": ["gas_psf", "iso", "ps", "loopA_psf", "loopB_psf", "ics_psf", "chz_flat_44c35636_psf",
                   "chz_inner_44c35636_psf", "chz_cocoons_44c35636_psf"]}}

STATEMENTS = {
    "peak_k05_ge_half": ("a flat-spectrum bubble interior with no halo can make the rho^2 template return a spectrum "
                         "peaking at 20.8 GeV, with {pct:.0f}% of the data's amplitude. The 20 GeV peak is then not, on "
                         "its own, evidence for a halo component"),
    "peak_k05_lt_half": ("the induced spectrum peaks in the 20.8 GeV bin with {pct:.0f}% of the data's amplitude "
                         "(less than half), stated as found"),
    "no_k05_peak": ("a flat-spectrum interior with no halo does not reproduce the 20.8 GeV peak of the halo spectrum "
                    "(induced peak in k{peak:02d}, {pct:.0f}% of the data's 10-40 GeV amplitude)"),
}
ALWAYS = "statistical only, template-level, noiseless mocks, consistency not detection. 2 Delta lnL is a diagnostic, never a significance"


# ----------------------------------------------------------------------------- pure arithmetic (unit tested)

def clip_truth(model: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(model, float), 0.0, None)


def injected_truth(model_gen: np.ndarray, halo_tpl: np.ndarray, inj: float) -> np.ndarray:
    """Generator model plus inj times the halo template, clipped at 0. inj = 0 is the generator's own model."""
    return clip_truth(np.asarray(model_gen, float) + float(inj) * np.asarray(halo_tpl, float))


def overlay(data_plane: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The mock plane: the truth in the fit pixels, the data elsewhere (null_mocks.build_mock rule, Asimov)."""
    out = np.array(data_plane, float)
    out[mask] = np.asarray(truth, float)[mask]
    return out


def outcome_class(peak: int, fraction: float) -> str:
    if peak == PEAK_BIN and np.isfinite(fraction) and fraction >= HALF:
        return "peak_k05_ge_half"
    if peak == PEAK_BIN:
        return "peak_k05_lt_half"
    return "no_k05_peak"


def summarise(induced: dict, data: dict) -> dict:
    """induced, data: {k: halo coefficient} over k00-k12. Peak = argmax of the coefficient over all 13 bins."""
    ind = np.array([induced[k] for k in ALL_BINS], float)
    peak = int(np.argmax(ind))
    s_ind = float(sum(induced[k] for k in BAND))
    s_dat = float(sum(data[k] for k in BAND))
    frac = s_ind / s_dat if s_dat != 0 else float("nan")
    cls = outcome_class(peak, frac)
    pct = 100.0 * frac if np.isfinite(frac) else float("nan")
    return {"induced_sum_10_40": s_ind, "data_sum_10_40": s_dat, "fraction_of_data_10_40": frac,
            "peak_bin": peak, "data_peak_bin": int(np.argmax([data[k] for k in ALL_BINS])),
            "outcome_class": cls, "statement": STATEMENTS[cls].format(pct=pct, peak=peak) + "; " + ALWAYS}


def gate_v0(halo_by_bin: dict) -> dict:
    rows = [{"k": k, "halo": float(halo_by_bin[k]), "pass": bool(abs(halo_by_bin[k]) <= V0_TOL)} for k in BAND]
    return {"rule": f"|halo coefficient| <= {V0_TOL} in each of k04-k06", "rows": rows, "pass": all(r["pass"] for r in rows)}


def gate_v1(rec_by_bin: dict, inj_by_bin: dict) -> dict:
    rows = []
    for k in BAND:
        rel = abs(rec_by_bin[k] - inj_by_bin[k]) / abs(inj_by_bin[k]) if inj_by_bin[k] != 0 else float("inf")
        rows.append({"k": k, "injected": float(inj_by_bin[k]), "recovered": float(rec_by_bin[k]),
                     "rel_diff": float(rel), "pass": bool(rel <= V1_TOL)})
    return {"rule": f"recovered within {V1_TOL:.0%} of the injected coefficient in each of k04-k06", "rows": rows,
            "pass": all(r["pass"] for r in rows)}


def require_gate(work: Path) -> dict:
    p = Path(work) / "gate.json"
    if not p.exists():
        raise SystemExit(f"{p} missing: the gates V0 and V1 must pass before G1-G3 are read")
    g = json.loads(p.read_text())
    if not g.get("pass"):
        raise SystemExit("the gates V0 and V1 have not passed (gate.json pass is false): G1-G3 are not read")
    return g


def md5(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


# ----------------------------------------------------------------------------- paths and imports

def default_paths() -> dict:
    return {"data_root": str(PROJECT),
            "cfg_dir": str(PROJECT / "cluster/cluster_run_tree/Totani_reanalysis/mcmc/configs"),
            "cache": str(PROJECT / "r2/r2cache"),
            "qg_dir": str(PROJECT / "Totani_reanalysis/mcmc/fit_results/quick_global/global_fit_results_fig6"),
            "code_dir": str(PROJECT / "Totani_reanalysis/mcmc"),
            "shared": str(PHD / "common/shared")}


def add_path_args(ap) -> None:
    d = default_paths()
    ap.add_argument("--work", type=Path, default=HERE / "work", help="output folder for mocks, fits and gate.json")
    ap.add_argument("--data-root", default=d["data_root"], help="folder holding fermi_data/totani/processed (uncompressed)")
    ap.add_argument("--cfg-dir", default=d["cfg_dir"], help="folder of the run configs and base_pixelwise.json")
    ap.add_argument("--cache", default=d["cache"], help="folder of run dirs with mcmc_results_kNN.npz (stored fits)")
    ap.add_argument("--qg-dir", default=d["qg_dir"], help="quick_global fig6 global_fit_kNN.npz (the data's deterministic fit)")
    ap.add_argument("--code-dir", default=d["code_dir"], help="folder holding run_global_fit.py and mcmc_helper.py")
    ap.add_argument("--shared", default=d["shared"], help="folder holding the totani_helpers package")


def paths_of(a) -> dict:
    return {k: str(getattr(a, k)) for k in ("data_root", "cfg_dir", "cache", "qg_dir", "code_dir", "shared")} | {"work": str(a.work)}


def setup_imports(paths: dict):
    for p in (paths["shared"], paths["code_dir"]):
        if p not in sys.path:
            sys.path.insert(0, p)
    import run_global_fit as rg
    from totani_helpers import totani_io as tio
    from totani_helpers.fit_utils import build_fit_mask3d
    return rg, tio, build_fit_mask3d


def _remap(p, data_root: str, cfg_dir: str) -> str:
    s = str(p)
    i = s.find("fermi_data/")
    if i >= 0:
        return str(Path(data_root) / s[i:])
    return str((Path(cfg_dir) / s).resolve())


def load_cfg(paths: dict, run: str) -> dict:
    """The run config merged over its base_config, with data paths re-rooted to --data-root."""
    cdir = Path(paths["cfg_dir"])
    p = cdir / f"{run}.json"
    if p.exists():
        cfg = json.loads(p.read_text())
    elif run in FALLBACK_CFG:
        cfg = dict(FALLBACK_CFG[run])
    else:
        raise SystemExit(f"config {p} missing")
    if cfg.get("base_config"):
        cfg = {**json.loads((cdir / cfg["base_config"]).read_text()), **cfg}
    for key in CFG_KEYS:
        if cfg.get(key):
            cfg[key] = _remap(cfg[key], paths["data_root"], paths["cfg_dir"])
    return cfg


def check_same_mask(gen_cfg: dict, fit_cfg: dict, what: str) -> None:
    bad = [k for k in MASK_KEYS if gen_cfg.get(k) != fit_cfg.get(k)]
    if bad:
        raise SystemExit(f"{what}: generator and fitter configs differ in {bad}; the mock's masked pixels must be the fitter's")


class Env:
    """Grid, exposure, solid angle, 3D fit mask of the fitter config. One per process."""

    def __init__(self, paths: dict):
        from astropy.wcs import WCS
        self.paths = paths
        self.rg, self.tio, build_fit_mask3d = setup_imports(paths)
        self.cfg = load_cfg(paths, FITTER_CFG)
        tio = self.tio
        counts, hdr, _emin, _emax, ectr, de = tio.read_counts_and_ebounds(self.cfg["counts"])
        self.counts = np.asarray(counts, float)
        self.nE, self.ny, self.nx = self.counts.shape
        self.ectr_mev = np.asarray(ectr, float).ravel()
        self.de_mev = np.asarray(de, float).ravel()
        w = WCS(hdr).celestial
        omega = tio.pixel_solid_angle_map(w, self.ny, self.nx, float(self.cfg.get("binsz", 0.125)))
        lon, lat = tio.lonlat_grids(w, self.ny, self.nx)
        raw, e_raw = tio.read_exposure(self.cfg["expo"])
        self.expo = tio.resample_exposure_logE(raw, e_raw, self.ectr_mev)
        self.omega = omega
        roi = (np.abs(lon) <= float(self.cfg.get("roi_lon", 60.0))) & (np.abs(lat) <= float(self.cfg.get("roi_lat", 60.0)))
        if not self.cfg.get("include_disk", True):
            roi &= np.abs(lat) >= float(self.cfg.get("disk_cut", 10.0))
        src = np.ones(self.counts.shape, bool)
        em = self.cfg.get("ext_mask")
        if em and Path(em).exists():
            src &= tio.load_mask_any_shape(em, self.counts.shape)
        self.mask3d = build_fit_mask3d(roi2d=roi, srcmask3d=src, counts=self.counts, expo=self.expo)
        self.tdir = self.cfg["templates_dir"]

    def denom(self, k: int) -> np.ndarray:
        return self.expo[k] * self.omega * self.de_mev[k]

    def template(self, label: str, k: int) -> np.ndarray:
        from astropy.io import fits
        return np.asarray(fits.getdata(Path(self.tdir) / f"mu_{label}_counts.fits", memmap=True)[k], float)


_ENV: dict = {}


def get_env(paths: dict) -> Env:
    key = json.dumps(paths, sort_keys=True)
    if key not in _ENV:
        _ENV[key] = Env(paths)
    return _ENV[key]


# ----------------------------------------------------------------------------- stored generator runs

def stored_fml(paths: dict, run: str, k: int, labels: list[str]) -> np.ndarray:
    f = Path(paths["cache"]) / run / f"mcmc_results_k{k:02d}.npz"
    if not f.exists():
        raise SystemExit(f"{f} missing: generator {run} has no result for k{k:02d}")
    z = np.load(f, allow_pickle=True)
    got = [str(x) for x in z["labels"]]
    if got != list(labels):
        raise SystemExit(f"{f}: labels {got} differ from the config's {list(labels)}")
    return np.asarray(z["f_ml"], float)


def gen_model(env: Env, run: str, cfg: dict, k: int):
    """(model counts, ok mask) of a no-halo generator at f_ml, bin k. Refuses a generator with a halo label."""
    labels = [str(x) for x in cfg["labels"]]
    if any("nfw" in l.lower() for l in labels):
        raise SystemExit(f"{run}: generator must be a no-halo fit, labels {labels}")
    f = stored_fml(env.paths, run, k, labels)
    model = np.zeros((env.ny, env.nx))
    ok = np.ones((env.ny, env.nx), bool)
    for lab, fj in zip(labels, f):
        mu = env.template(lab, k)
        ok &= np.isfinite(mu)
        model += np.where(np.isfinite(mu), fj * mu, 0.0)
    return model, ok


def data_deterministic(paths: dict) -> dict:
    """The data's deterministic fig6 fit (quick_global): halo coefficient and Fisher sigma per bin."""
    out = {"source_dir": paths["qg_dir"], "bins": {}}
    for k in ALL_BINS:
        f = Path(paths["qg_dir"]) / f"global_fit_k{k:02d}.npz"
        d = np.load(f, allow_pickle=True)
        labs = [str(x) for x in d["labels"]]
        i = [j for j, l in enumerate(labs) if "nfw" in l.lower()]
        assert len(i) == 1, labs
        out["bins"][f"k{k:02d}"] = {"E_GeV": float(d["Ectr_mev"]) / 1e3, "theta_halo": float(d["theta_ml"][i[0]]),
                                    "sigma_halo": float(d["theta_std"][i[0]]), "loglike_ml": float(d["loglike_ml"]),
                                    "npix": int(d["npix"]), "md5": md5(f)}
    return out


# ----------------------------------------------------------------------------- input files

def input_files(paths: dict) -> list[tuple[str, Path]]:
    """Every file the four subcommands read, as (role, path)."""
    root = Path(paths["data_root"]) / "fermi_data/totani/processed"
    cdir, cache, qg = Path(paths["cfg_dir"]), Path(paths["cache"]), Path(paths["qg_dir"])
    files = [("counts", root / COUNTS_NAME), ("exposure", root / EXPO_NAME),
             ("source mask", root / "templates/mask_sources_combined_edep.fits")]
    labs = list(FIT_TEMPLATES)
    for run in (*GENERATORS.values(), V0_RUN):
        cfg = load_cfg(paths, run)
        for l in cfg["labels"]:
            if l not in labs:
                labs.append(l)
    files += [("template", root / f"templates/mu_{l}_counts.fits") for l in labs]
    files += [("config", cdir / f"{n}.json") for n in ("base_pixelwise", FITTER_CFG, *GENERATORS.values(), V0_RUN)
              if (cdir / f"{n}.json").exists()]
    for run in GENERATORS.values():
        files += [("stored fit", cache / run / f"mcmc_results_k{k:02d}.npz") for k in ALL_BINS]
    files += [("stored fit", cache / V0_RUN / f"mcmc_results_k{k:02d}.npz") for k in BAND]
    files += [("data deterministic fit", qg / f"global_fit_k{k:02d}.npz") for k in ALL_BINS]
    code = Path(paths["code_dir"])
    files += [("code", code / "run_global_fit.py"), ("code", code / "mcmc_helper.py")]
    sh = Path(paths["shared"]) / "totani_helpers"
    files += [("code", sh / n) for n in ("__init__.py", "totani_io.py", "fit_utils.py")]
    seen, out = set(), []
    for role, p in files:
        if p not in seen:
            seen.add(p)
            out.append((role, p))
    return out


def cmd_inputs(a) -> int:
    paths = paths_of(a)
    rows, total = [], 0
    for role, p in input_files(paths):
        if not p.exists():
            raise SystemExit(f"missing input {p}")
        sz = p.stat().st_size
        total += sz
        rows.append((role, p, sz, md5(p)))
    lines = ["# INPUTS: every file reverse_injection.py reads", "",
             f"Written by `reverse_injection.py inputs` on {DATE}. Paths are as on the Mac. Total {total / 1e6:.1f} MB "
             f"({total / 1e9:.3f} GB), {len(rows)} files. Never copy the whole fermi_data, only these.", "",
             "| role | path | size (bytes) | md5 |", "|---|---|---|---|"]
    lines += [f"| {r} | {p} | {s} | {m} |" for r, p, s, m in rows]
    (HERE / "INPUTS.md").write_text("\n".join(lines) + "\n")
    print(f"INPUTS.md: {len(rows)} files, {total / 1e6:.1f} MB")
    return 0


# ----------------------------------------------------------------------------- build

def mock_path(work: Path, name: str) -> Path:
    return Path(work) / "mocks" / f"{name}.npz"


def cmd_build(a) -> int:
    t0 = time.time()
    paths = paths_of(a)
    work = Path(a.work)
    (work / "mocks").mkdir(parents=True, exist_ok=True)
    env = get_env(paths)
    names = [n for n in MOCKS if not a.only or n in a.only]
    for n in names:
        _build_one(env, paths, work, n)
    dd = data_deterministic(paths)
    (work / "data_deterministic.json").write_text(json.dumps(dd, indent=1) + "\n")
    md = {str(p): md5(p) for _r, p in input_files(paths)}
    (work / "input_md5.json").write_text(json.dumps({"date": DATE, "script_md5": md5(Path(__file__)), "files": md}, indent=1) + "\n")
    print(f"build done for {names}: wall {time.time() - t0:.1f} s")
    return 0


def _build_one(env: Env, paths: dict, work: Path, name: str) -> None:
    t0 = time.time()
    bins = MOCK_BINS[name]
    fit_cfg = env.cfg
    if name in ("V0",):
        run = V0_RUN
    elif name == "V1":
        # 26 Nov 2026, declared deviation: V1 injects into the fitter's own no-halo sky
        # (the V0 sky). The original V1 injected into G1, so its recovery carried G1's own induced halo (see the prereg Log).
        run = V0_RUN
    else:
        run = GENERATORS[name]
    cfg = load_cfg(paths, run)
    check_same_mask(cfg, fit_cfg, f"{name} ({run}) -> {FITTER_CFG}")
    inj = None
    if name == "V1":
        dd = json.loads((Path(work) / "data_deterministic.json").read_text()) if (Path(work) / "data_deterministic.json").exists() \
            else data_deterministic(paths)
        inj = {k: dd["bins"][f"k{k:02d}"]["theta_halo"] for k in bins}
    arrays, meta = {}, {"mock": name, "generator_run": run, "labels": cfg["labels"], "bins": list(bins),
                        "date": DATE, "script_md5": md5(Path(__file__)), "halo_injected": inj}
    for k in bins:
        model, ok = gen_model(env, run, cfg, k)
        if inj is not None:
            model = injected_truth(model, env.template(HALO_T, k), inj[k])
        mask = env.mask3d[k] & ok
        arrays[f"truth_k{k:02d}"] = np.where(mask, clip_truth(model), 0.0)
        arrays[f"mask_k{k:02d}"] = mask
    arrays["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(mock_path(work, name), **arrays)
    print(f"  mock {name} ({run}, bins {bins[0]}-{bins[-1]}): {time.time() - t0:.1f} s")


# ----------------------------------------------------------------------------- fit

def fit_arrays(rg, d_pix, mu_pix, denom_pix, ectr_mev, labels, neg_keys, max_iter=5000) -> dict:
    """One bin's deterministic global fit, as run_global_fit.main does it (phi-space L-BFGS-B, Fisher errors)."""
    bnds = rg._to_scipy_bounds(rg.totani_bounds(labels, negative_keys=neg_keys, neg_lo=-np.inf))
    theta_init = rg._build_global_init(labels=labels, mu_pix=mu_pix, denom_pix=denom_pix, Ectr_mev=ectr_mev,
                                       iso_target_E2=1e-4, verbosity=0)
    data_sum = float(d_pix.sum())
    tmpl_sums = mu_pix.sum(axis=1)
    S = np.where(tmpl_sums > 0, tmpl_sums / max(data_sum, 1.0), 1.0)
    bnds_phi = [(None if lo is None else lo * s, None if hi is None else hi * s) for (lo, hi), s in zip(bnds, S)]
    fr = rg.fit_global_one_bin(d_pix=d_pix, mu_pix=mu_pix / S[:, None], theta_init=theta_init * S, scipy_bounds=bnds_phi,
                               cexp_floor=1e-30, max_iter=max_iter, error_method="fisher", verbosity=0)
    theta = fr["theta_ml"] / S
    std = np.where(S > 0, fr["std_phi"] / S, 0.0)
    model = theta @ mu_pix
    return {"labels": list(labels), "theta": theta.tolist(), "sigma": std.tolist(), "loglike_ml": float(fr["loglike_ml"]),
            "success": bool(fr["success"]), "nfev": int(fr["nfev"]), "npix": int(d_pix.size),
            "n_model_le0": int(np.sum(model <= 0.0)), "n_model_floor": int(np.sum(model <= 1e-29))}


def unsuffixed(templates: list[str]) -> list[str]:
    """Coefficient labels as the quick_global runs carry them (template files keep the _psf suffix)."""
    return [t[:-4] if t.endswith("_psf") else t for t in templates]


def fit_bin(env: Env, plane: np.ndarray, k: int, with_twin: bool) -> dict:
    out = {}
    for state, templates in (("halo", FIT_TEMPLATES), ("nohalo", TWIN_TEMPLATES)):
        if state == "nohalo" and not with_twin:
            continue
        mus = [env.template(t, k) for t in templates]
        mask = env.mask3d[k].copy()
        for mu in mus:
            mask &= np.isfinite(mu)
        d_pix = plane[mask].astype(float)
        mu_pix = np.stack([m[mask] for m in mus], axis=0)
        out[state] = fit_arrays(env.rg, d_pix, mu_pix, env.denom(k)[mask], float(env.ectr_mev[k]),
                                unsuffixed(templates), NEG_KEYS[state])
    return out


def fit_task(args) -> tuple:
    paths, name, k, with_twin, force = args
    work = Path(paths["work"])
    dest = work / "fits" / name / f"k{k:02d}.json"
    if dest.exists() and not force:
        return name, k, "exists", 0.0
    t0 = time.time()
    env = get_env(paths)
    if name == "data":
        plane = env.counts[k]
    else:
        z = np.load(mock_path(work, name), allow_pickle=True)
        plane = overlay(env.counts[k], z[f"truth_k{k:02d}"], z[f"mask_k{k:02d}"])
    res = fit_bin(env, plane, k, with_twin)
    res.update({"name": name, "k": k, "E_GeV": float(env.ectr_mev[k]) / 1e3, "date": DATE, "script_md5": md5(Path(__file__))})
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(res, indent=1) + "\n")
    return name, k, ("ok" if all(r["success"] for r in (res.get("halo"), res.get("nohalo")) if r) else "NOT CONVERGED"), time.time() - t0


def cmd_fit(a) -> int:
    paths = paths_of(a)
    names = [n for n in ("V0", "V1", "G1", "G2", "G3") if not a.only or n in a.only]
    if a.include_data_refit and (not a.only or "data" in a.only):
        names.append("data")
    tasks = []
    for n in names:
        bins = ALL_BINS if n in ("G1", "G2", "G3", "data") else BAND
        if a.bins:
            bins = tuple(k for k in bins if k in a.bins)
        for k in bins:
            tasks.append((paths, n, k, n not in ("V0", "V1"), a.force))
    t0 = time.time()
    if a.workers <= 1:
        results = [fit_task(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            results = list(ex.map(fit_task, tasks))
    for n, k, status, dt in results:
        print(f"  {n} k{k:02d}: {status} ({dt:.1f} s)")
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mb = peak / 1e6 if sys.platform == "darwin" else peak / 1e3
        print(f"fit done, {len(tasks)} task(s): wall {time.time() - t0:.1f} s, peak RSS of this process {peak_mb:.0f} MB "
              f"(with --workers > 1 each worker has its own peak)")
    except Exception:
        print(f"fit done, {len(tasks)} task(s): wall {time.time() - t0:.1f} s")
    return 0


# ----------------------------------------------------------------------------- gate and report

def _load_fit(work: Path, name: str, k: int) -> dict:
    p = Path(work) / "fits" / name / f"k{k:02d}.json"
    if not p.exists():
        raise SystemExit(f"{p} missing: run `fit` first")
    return json.loads(p.read_text())


def halo_of(res: dict, state: str = "halo") -> tuple[float, float]:
    r = res[state]
    i = [j for j, l in enumerate(r["labels"]) if "nfw" in l.lower()][0]
    return float(r["theta"][i]), float(r["sigma"][i])


def cmd_gate(a) -> int:
    work = Path(a.work)
    v0 = gate_v0({k: halo_of(_load_fit(work, "V0", k))[0] for k in BAND})
    z = np.load(mock_path(work, "V1"), allow_pickle=True)
    inj = {int(k): float(v) for k, v in json.loads(str(z["meta"]))["halo_injected"].items()}
    v1 = gate_v1({k: halo_of(_load_fit(work, "V1", k))[0] for k in BAND}, inj)
    conv = {n: all(_load_fit(work, n, k)["halo"]["success"] for k in BAND) for n in ("V0", "V1")}
    g = {"date": DATE, "script_md5": md5(Path(__file__)), "V0": v0, "V1": v1, "converged": conv, "pass": bool(v0["pass"] and v1["pass"])}
    (work / "gate.json").write_text(json.dumps(g, indent=1) + "\n")
    print("V0:", "PASS" if v0["pass"] else "NOT PASSED", "| V1:", "PASS" if v1["pass"] else "NOT PASSED",
          "| converged:", conv)
    print("gate:", "PASS" if g["pass"] else "NOT PASSED", "->", work / "gate.json")
    return 0 if g["pass"] else 2


def cmd_report(a) -> int:
    work = Path(a.work)
    gate = require_gate(work)
    dd = json.loads((work / "data_deterministic.json").read_text())
    data = {k: dd["bins"][f"k{k:02d}"]["theta_halo"] for k in ALL_BINS}
    out = {"statistic": ("induced halo coefficient (truth 0) from the deterministic fit `ours`, no interior template, and "
                         "2 Delta lnL = 2 (lnL halo fit - lnL no-halo twin) on the Asimov mock; " + ALWAYS),
           "prereg": "the pre-registration note", "date": DATE,
           "script_md5": md5(Path(__file__)),
           "input_md5": json.loads((work / "input_md5.json").read_text()),
           "data_deterministic": dd, "gate": gate, "generators": {}}
    for g, run in GENERATORS.items():
        per, induced = {}, {}
        for k in ALL_BINS:
            r = _load_fit(work, g, k)
            th, sg = halo_of(r)
            induced[k] = th
            per[f"k{k:02d}"] = {"E_GeV": r["E_GeV"], "induced_halo": th, "induced_sigma": sg,
                                "data_halo": data[k], "data_sigma": dd["bins"][f"k{k:02d}"]["sigma_halo"],
                                "two_dlnl": 2.0 * (r["halo"]["loglike_ml"] - r["nohalo"]["loglike_ml"]),
                                "converged": bool(r["halo"]["success"] and r["nohalo"]["success"])}
        s = summarise(induced, data)
        s["two_dlnl_10_40"] = float(sum(per[f"k{k:02d}"]["two_dlnl"] for k in BAND))
        s["peak_E_GeV"] = per[f"k{s['peak_bin']:02d}"]["E_GeV"]
        out["generators"][g] = {"run": run, "per_bin": per, "summary": s}
    out["mcmc_followup_G1_k03_k07"] = bool(out["generators"]["G1"]["summary"]["peak_bin"] == PEAK_BIN)
    p = HERE / "REVERSE_INJECTION.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    print("->", p)
    return 0


# ----------------------------------------------------------------------------- mcmc-stage (built 26 Nov 2026)
# The pre-registration requires the production pixelwise MCMC for G1 at k03-k07 (the deterministic argmax is k05). This
# writes everything the cluster needs, in the layout of the null mocks (null_mocks.py write_cube / mock_config), and
# nothing else: the G1 Asimov counts cube, the fitter config r2_ri_G1_ours (r2_mask_default with counts, name, mcmc_dir and
# init_from_dir changed, as mock_config does), a 5-line manifest, a short-chain smoke config, the md5 list the jobs check,
# and the STAGE list of what is new on the cluster. It never changes the fitter, the foregrounds or the mock.
RI_RUN = "r2_ri_G1_ours"
RI_SMOKE = "r2_ri_smoke"
RI_BINS = (3, 4, 5, 6, 7)
RI_SMOKE_BIN = 5
RI_SMOKE_STEPS = {"nsteps": 300, "burn": 100}           # production: nsteps 60000, burn 10000 (base_pixelwise.json)
RI_MOCK_NAME = "ri_G1_asimov_counts.fits"
RI_MOCK_REL = Path("fermi_data/totani/processed/mock_r2") / RI_MOCK_NAME
RI_CFG_REL = Path("Totani_reanalysis/mcmc/configs")
RI_RUNS_REL = Path("Totani_reanalysis/mcmc/pixelwise_r2")
RI_MANIFEST_REL = Path("jobs/r2_manifest_RI_G1.tsv")
RI_EXPECTED_REL = Path("jobs_ng/ri_expected_md5.txt")
RI_JOB_FILES = ("jobs_ng/ri_check.sbatch", "jobs_ng/ri_mcmc.sbatch", "jobs_ng/submit_ri.sh")
RI_INIT_DIR = "../pixelwise_r2/r2_mask_default"         # as null_mocks.mock_config: init from the base run's own MCMC
RI_CODE = ("Totani_paper_check/mcmc/run_mcmc_from_config.py", "Totani_paper_check/mcmc/run_mcmc.py",
           "Totani_reanalysis/mcmc/mcmc_helper.py", "Totani_reanalysis/mcmc/get_norms.py",
           "shared/totani_helpers/__init__.py", "shared/totani_helpers/totani_io.py", "shared/totani_helpers/fit_utils.py")


def ri_mock_cube(env: Env, work: Path) -> tuple[np.ndarray, dict]:
    """The G1 Asimov counts cube, all 13 bins: truth in the fit pixels, the data elsewhere (build_mock rule)."""
    z = np.load(mock_path(work, "G1"), allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    if meta.get("mock") != "G1" or meta.get("generator_run") != GENERATORS["G1"] or list(meta.get("bins", [])) != list(ALL_BINS):
        raise SystemExit(f"{mock_path(work, 'G1')} is not the G1 mock for all 13 bins: {meta.get('mock')} {meta.get('bins')}")
    if meta.get("halo_injected") is not None:
        raise SystemExit("G1 mock carries an injected halo: the generator must have halo = 0")
    cube = np.array(env.counts, float)
    for k in ALL_BINS:
        cube[k] = overlay(env.counts[k], z[f"truth_k{k:02d}"], z[f"mask_k{k:02d}"])
    return cube, meta


def ri_write_cube(paths: dict, out_root: Path, cube: np.ndarray, meta: dict) -> Path:
    from astropy.io import fits
    src = Path(paths["data_root"]) / "fermi_data/totani/processed" / COUNTS_NAME
    with fits.open(src) as h:
        hdr, extra = h[0].header.copy(), [x.copy() for x in h[1:]]
    for key, v in {"MOCKTYPE": "reverse_injection_asimov", "RIGEN": "G1", "RIRUN": meta["generator_run"],
                   "RIBINS": "0-12"}.items():
        hdr[key] = v
    out = out_root / RI_MOCK_REL
    out.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(cube.astype(np.float32), header=hdr), *extra]).writeto(out, overwrite=True)
    return out


def ri_configs(cfg_dir: Path) -> dict:
    """{run name: config dict}: r2_mask_default with only counts, name, mcmc_dir, init_from_dir changed (plus the smoke
    chain length for the smoke config). Written like null_mocks.mock_config."""
    import copy
    base = json.loads((cfg_dir / f"{FITTER_CFG}.json").read_text())
    out = {}
    for run, extra in ((RI_RUN, {}), (RI_SMOKE, RI_SMOKE_STEPS)):
        cfg = copy.deepcopy(base)
        cfg.update({
            "_comment": ("Reverse injection test (the pre-registration note): the production "
                         f"pixelwise fitter `ours` ({FITTER_CFG}) on the noiseless G1 Asimov mock of {GENERATORS['G1']} "
                         "(halo = 0, all 13 bins, pixels outside the fit mask keep the data)."
                         + (f" SMOKE: short chain ({extra['nsteps']} steps, burn {extra['burn']}), k05 only, a "
                            "functionality check, never read for physics." if extra else "")
                         + " Written by robustness/reverse_injection/reverse_injection.py mcmc-stage."),
            "name": f"pixelwise_{run}",
            "mcmc_dir": f"../pixelwise_r2/{run}",
            "init_from_dir": RI_INIT_DIR,
            "counts": f"../../../{RI_MOCK_REL.as_posix()}"})
        cfg.update(extra)
        out[run] = cfg
    return out


def ri_manifest() -> str:
    lines = [f"{(RI_CFG_REL / (RI_RUN + '.json')).as_posix()}\t{k}\t{RI_RUN}" for k in RI_BINS]
    return ("# config\tbin\trun   (reverse injection, G1 Asimov mock, production pixelwise fitter `ours`, k03-k07)\n"
            + "\n".join(lines) + "\n")


def cmd_mcmc_stage(a) -> int:
    t0 = time.time()
    paths = paths_of(a)
    out_root = Path(a.out)
    env = get_env(paths)
    cube, meta = ri_mock_cube(env, Path(a.work))
    mock = ri_write_cube(paths, out_root, cube, meta)
    cfg_dir = Path(paths["cfg_dir"])
    cfgs = ri_configs(cfg_dir)
    for run, cfg in cfgs.items():
        p = out_root / RI_CFG_REL / f"{run}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(cfg, indent=2) + "\n")
    man = out_root / RI_MANIFEST_REL
    man.parent.mkdir(parents=True, exist_ok=True)
    man.write_text(ri_manifest())
    # the md5 list the jobs check (md5sum -c format, paths relative to the cluster root): every input the G1 and smoke
    # configs read, the code, and the files written here. Code and init fits are the cluster mirror's copies.
    mirror = Path(a.mirror)
    root = Path(paths["data_root"]) / "fermi_data/totani/processed"
    rows = [(f"fermi_data/totani/processed/{EXPO_NAME}", root / EXPO_NAME),
            ("fermi_data/totani/processed/templates/mask_sources_combined_edep.fits", root / "templates/mask_sources_combined_edep.fits")]
    rows += [(f"fermi_data/totani/processed/templates/mu_{t}_counts.fits", root / f"templates/mu_{t}_counts.fits")
             for t in FIT_TEMPLATES]
    rows += [(f"{RI_CFG_REL.as_posix()}/{n}.json", cfg_dir / f"{n}.json") for n in ("base_pixelwise", FITTER_CFG)]
    rows += [(f"{RI_RUNS_REL.as_posix()}/r2_mask_default/mcmc_results_k{k:02d}.npz",
              mirror / RI_RUNS_REL / "r2_mask_default" / f"mcmc_results_k{k:02d}.npz") for k in RI_BINS]
    rows += [(c, mirror / c) for c in RI_CODE]
    rows += [("jobs_ng/_env_ng.sh", HERE.parent / "galprop_3d/jobs_ng/_env_ng.sh")]
    gen = [(RI_MOCK_REL.as_posix(), mock), (RI_MANIFEST_REL.as_posix(), man)]
    gen += [((RI_CFG_REL / f"{run}.json").as_posix(), out_root / RI_CFG_REL / f"{run}.json") for run in cfgs]
    lines = []
    for rel, p in (*rows, *gen):
        if not Path(p).exists():
            raise SystemExit(f"missing file for the md5 list: {p}")
        lines.append(f"{md5(Path(p))}  {rel}")
    exp = out_root / RI_EXPECTED_REL
    exp.parent.mkdir(parents=True, exist_ok=True)
    exp.write_text("\n".join(lines) + "\n")
    # the STAGE list: only what is new on the cluster
    stage = [(rel, Path(p)) for rel, p in gen] + [(RI_EXPECTED_REL.as_posix(), exp)]
    for rel in RI_JOB_FILES:
        sp = HERE / rel
        if sp.exists():
            stage.append((rel, sp))
    tsv = ["# relpath (from the cluster root cluster_run_tree)\tsize_bytes\tmd5\tsource on the Mac"]
    tot = 0
    for rel, p in stage:
        sz = p.stat().st_size
        tot += sz
        tsv.append(f"{rel}\t{sz}\t{md5(p)}\t{p}")
    tsv.append(f"# total\t{tot}\t{len(stage)} files")
    (out_root / "STAGE_RI.tsv").write_text("\n".join(tsv) + "\n")
    (out_root / "STAGE_RI_MD5.txt").write_text("".join(f"{md5(p)}  {rel}\n" for rel, p in stage))
    print(f"mcmc-stage -> {out_root}: {len(stage)} files to stage, {tot / 1e6:.2f} MB; md5 list {len(lines)} entries; "
          f"wall {time.time() - t0:.1f} s")
    if a.local_smoke:
        _write_local_smoke(a, paths, out_root, cfgs)
    return 0


def _write_local_smoke(a, paths: dict, out_root: Path, cfgs: dict) -> None:
    """Mac-only copy of the smoke config with absolute paths (the Mac has no cluster root), output in --local-smoke."""
    d = Path(a.local_smoke)
    d.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(json.dumps(cfgs[RI_SMOKE]))
    pr = Path(paths["data_root"]) / "fermi_data/totani/processed"
    cfg.update({"base_config": str(Path(paths["cfg_dir"]) / "base_pixelwise.json"),
                "counts": str(out_root / RI_MOCK_REL), "expo": str(pr / EXPO_NAME), "templates_dir": str(pr / "templates"),
                "ext_mask": str(pr / "templates/mask_sources_combined_edep.fits"),
                "init_from_dir": str(Path(a.mirror) / RI_RUNS_REL / "r2_mask_default"),
                "mcmc_dir": str(d / "out" / RI_SMOKE)})
    p = d / f"{RI_SMOKE}_local.json"
    p.write_text(json.dumps(cfg, indent=2) + "\n")
    print("local smoke config ->", p)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ms = sub.add_parser("mcmc-stage", help="write the G1 MCMC cluster inputs (mock cube, configs, manifest, md5 list, STAGE list)")
    add_path_args(ms)
    ms.add_argument("--out", type=Path, default=HERE / "jobs_ng/stage", help="output root, laid out as the cluster root")
    ms.add_argument("--mirror", default=str(PROJECT / "cluster/cluster_run_tree"),
                    help="the cluster mirror (code and the r2_mask_default init fits, md5 only)")
    ms.add_argument("--local-smoke", type=Path, default=None,
                    help="also write a Mac-only absolute-path copy of the smoke config into this folder")
    b = sub.add_parser("build")
    add_path_args(b)
    b.add_argument("--only", nargs="+", choices=MOCKS, default=None, help="build only these mocks")
    f = sub.add_parser("fit")
    add_path_args(f)
    f.add_argument("--workers", type=int, default=1)
    f.add_argument("--only", nargs="+", choices=(*MOCKS, "data"), default=None)
    f.add_argument("--bins", nargs="+", type=int, default=None, help="restrict to these bins (timing, debugging)")
    f.add_argument("--force", action="store_true", help="refit even if the task's json exists")
    f.add_argument("--include-data-refit", action="store_true",
                   help="also fit the real data with the same templates (diagnostic of template vintage, no criterion uses it)")
    for n in ("gate", "report", "inputs"):
        add_path_args(sub.add_parser(n))
    a = ap.parse_args(argv)
    return {"build": cmd_build, "fit": cmd_fit, "gate": cmd_gate, "report": cmd_report, "inputs": cmd_inputs,
            "mcmc-stage": cmd_mcmc_stage}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
