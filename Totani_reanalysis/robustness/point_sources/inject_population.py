#!/usr/bin/env python3
r"""
Forward model for test B (faint-source injection), robustness/point_sources/the scope note
Sec. 4. Turns a synthetic population (ps_population.py) into counts and adds them to a cube.

    counts_k(pixel) = PSF_k * [ sum_i F_i,k expo_k(pixel_i) delta(pixel - pixel_i) ]

F_i,k is the photon flux of source i in the bin [E_min,k, E_max,k] from its drawn spectrum,
expo_k the exposure cube (cm^2 s) resampled to the bin centre exactly as run_global_fit.py does
(totani_io.resample_exposure_logE), pixel_i the nearest pixel of the counts-cube WCS, and PSF_k
the kernel the fit itself assumes (mcmc/psf_utils.py: King, gamma 2.5, rmax 6 R68, conserve=True).
The injected sources therefore have no PSF mismatch with the templates, so the test is
optimistic in that respect.

Modes: (a) Asimov mock + Poisson(source counts), (b) data + Poisson(source counts). The Poisson
stream is seeded with SeedSequence([BASE_SEED, MODEL_ID, realisation, 1]), the population with
[BASE_SEED, MODEL_ID, realisation] (ps_population.rng_for). An empty population returns the
input cube unchanged (bit-identical, same dtype).

CLI (from Totani_reanalysis/):
    python3 robustness/point_sources/inject_population.py build --model zechlin --realisation 0 \
        --mode a --out <cube.fits>
    python3 robustness/point_sources/inject_population.py ensemble --model zechlin --n 100 --workers 3
    python3 robustness/point_sources/inject_population.py ensemble --model none --n 1      # reference fit

The ensemble writes one directory per realisation under faint_runs/ens/<tag>/rNNN with the
deterministic fit (global_fit_kNN.npz), the population (pop.npz) and summary.json, and deletes
the injected cube. A realisation with summary.json is skipped, so a killed run resumes.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TOP = REPO.parent
for p in (HERE, REPO / "mcmc", TOP / "shared"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import ps_population as pp  # noqa: E402
import psf_utils  # noqa: E402
from totani_helpers.totani_io import read_exposure, resample_exposure_logE  # noqa: E402

PROC = TOP / "fermi_data" / "totani" / "processed"
COUNTS = PROC / "counts_ccube_1000to1000000.fits"
ASIMOV = PROC / "mock_r2" / "asimov_fig6_counts.fits"
EXPO = PROC / "expcube_1000to1000000.fits"
PSF_KW = dict(kind="king", gamma=2.5, rmax_factor=6.0)   # = gce_global_base.json psf_* keys
MASK_EDEP = PROC / "templates" / "mask_sources_combined_edep.fits"
FIT_TEMPLATE = REPO / "mcmc" / "configs" / "r2_faint_det_asimov.json"
ENS_DIR = HERE / "faint_runs" / "ens"
HALO = "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf"


class Geometry:
    """Counts-cube grid, energy bins and exposure, read once."""

    def __init__(self, counts_path: Path = COUNTS, expo_path: Path = EXPO):
        with fits.open(counts_path) as h:
            self.header = h[0].header.copy()
            self.shape = h[0].data.shape
            eb = h["EBOUNDS"].data
        # EBOUNDS in keV (totani_io convention), -> GeV here
        self.Emin_GeV = np.asarray(eb["E_MIN"], float) / 1e6
        self.Emax_GeV = np.asarray(eb["E_MAX"], float) / 1e6
        self.Ectr_mev = np.sqrt(self.Emin_GeV * self.Emax_GeV) * 1e3
        self.wcs = WCS(self.header).celestial
        self.binsz = abs(float(self.header.get("CDELT2", 0.125)))
        expo_raw, E_expo = read_exposure(str(expo_path))
        self.expo = np.asarray(resample_exposure_logE(expo_raw, E_expo, self.Ectr_mev), float)
        self._kern = {}

    def kernel(self, k: int) -> np.ndarray:
        if k not in self._kern:
            r68 = float(psf_utils.lat_r68_deg(np.array([self.Ectr_mev[k]]))[0])
            self._kern[k] = psf_utils.king_kernel_2d(r68, self.binsz, gamma=PSF_KW["gamma"],
                                                     rmax_factor=PSF_KW["rmax_factor"])
        return self._kern[k]

    def pixels(self, glon, glat):
        """Nearest pixel (iy, ix) and an in-grid flag."""
        x, y = self.wcs.world_to_pixel_values(np.asarray(glon, float), np.asarray(glat, float))
        ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
        ny, nx = self.shape[1:]
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        return iy, ix, ok


def source_counts_cube(pop: "pp.Population", geom: Geometry, bins: Optional[Iterable[int]] = None,
                       sel: Optional[np.ndarray] = None, fold: bool = True) -> Dict[int, np.ndarray]:
    """Expected (noise-free) source counts per bin, {k: (ny, nx) float64}. ``sel`` defaults to the
    unresolved sources (S_1-10 < S_det)."""
    bins = range(geom.shape[0]) if bins is None else list(bins)
    sel = pop.unresolved if sel is None else sel
    iy, ix, ok = geom.pixels(pop.glon, pop.glat)
    use = sel & ok
    out = {}
    for k in bins:
        img = np.zeros(geom.shape[1:], float)
        if np.any(use):
            F = pop.flux_in_band(geom.Emin_GeV[k], geom.Emax_GeV[k], sel=use)
            np.add.at(img, (iy[use], ix[use]), F * geom.expo[k][iy[use], ix[use]])
            if fold:
                img = np.asarray(psf_utils._convolve_plane(img, geom.kernel(k), conserve=True), float)
        out[k] = img
    return out


def poisson_rng(model: str, realisation: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([pp.BASE_SEED, pp.MODEL_ID[model], int(realisation), 1]))


def inject(base: np.ndarray, src: Dict[int, np.ndarray], rng: np.random.Generator,
           poisson: bool = True) -> np.ndarray:
    """base (nE, ny, nx) plus Poisson(src[k]) in each bin of src. Returns a new array of base's
    dtype. If every src plane is zero the result equals base bit for bit."""
    out = np.array(base, copy=True)
    for k in sorted(src):
        lam = src[k]
        if not np.any(lam > 0):
            continue
        add = rng.poisson(np.clip(lam, 0.0, None)) if poisson else lam
        out[k] = (out[k].astype(np.float64) + add).astype(base.dtype)
    return out


def write_cube(cube: np.ndarray, donor: Path, out: Path, meta: dict) -> None:
    with fits.open(donor) as h:
        hdr = h[0].header.copy()
        extra = [x.copy() for x in h[1:]]
    for key, val in (("MOCKTYPE", meta.get("mocktype", "r2_faint")), ("FSMODEL", meta.get("model", "")),
                     ("FSREAL", int(meta.get("realisation", -1))), ("FSSEED", str(meta.get("seed", ""))),
                     ("FSSDET", float(meta.get("S_det", 0.0))), ("FSNSRC", int(meta.get("n_unresolved", 0)))):
        hdr[key] = val
    out.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(cube, header=hdr), *extra]).writeto(out, overwrite=True)


def build(model: str, realisation: int, mode: str, out: Path, *, S_det=None, bins=None,
          donor: Optional[Path] = None, geom: Optional[Geometry] = None, par: Optional[dict] = None,
          msp_norm: Optional[dict] = None, save_pop: bool = True) -> dict:
    """Write one injected cube. model 'none' gives an empty population (Sec. 9 check 3)."""
    par = par or pp.load_params()
    geom = geom or Geometry()
    pop = pp.empty_population(par, S_det=S_det) if model == "none" else \
        pp.draw_model(model, realisation, par, S_det=S_det, msp_norm=msp_norm)
    donor = Path(donor) if donor is not None else (ASIMOV if mode == "a" else COUNTS)
    base = fits.getdata(donor)
    src = source_counts_cube(pop, geom, bins=bins)
    cube = inject(base, src, poisson_rng(model, realisation))
    roi = roi_mask(geom)
    meta = {"model": model, "realisation": realisation, "mode": mode, "seed": list(pop.seed),
            "poisson_seed": [pp.BASE_SEED, pp.MODEL_ID[model], int(realisation), 1],
            "S_det": pop.S_det, "n_total": pop.n, "n_unresolved": int(pop.unresolved.sum()),
            "donor": str(donor.name),
            "injected_counts_per_bin": {int(k): float(v.sum()) for k, v in src.items()},
            "injected_counts_fitted_pixels": {int(k): float(v[roi[k]].sum()) for k, v in src.items()},
            "donor_counts_fitted_pixels": {int(k): float(np.asarray(base[k], float)[roi[k]].sum()) for k in src}}
    write_cube(cube, donor, out, meta)
    if save_pop:
        pop.save(out.with_suffix(".pop.npz"))
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    return meta


_ROI_CACHE: Dict[str, np.ndarray] = {}


def roi_mask(geom: Geometry, mask_path: Path = MASK_EDEP, lon=60.0, lat=60.0, disk=10.0) -> np.ndarray:
    """(nE, ny, nx) bool, the pixels the published pixelwise fit uses: |l| <= 60, 10 <= |b| <= 60
    and the energy-dependent source mask (True = kept, as in the mask file)."""
    key = str(mask_path)
    if key not in _ROI_CACHE:
        ny, nx = geom.shape[1:]
        yy, xx = np.mgrid[0:ny, 0:nx]
        l, b = geom.wcs.pixel_to_world_values(xx, yy)
        l = ((np.asarray(l) + 180.0) % 360.0) - 180.0
        b = np.asarray(b)
        box = (np.abs(l) <= lon) & (np.abs(b) <= lat) & (np.abs(b) >= disk)
        m = np.asarray(fits.getdata(mask_path)) > 0
        if m.ndim == 2:
            m = np.broadcast_to(m, geom.shape)
        _ROI_CACHE[key] = m & box[None]
    return _ROI_CACHE[key]


# ---------------------------------------------------------------------------
# Deterministic ensemble (scope_B Sec. 7, Sec. 9)
# ---------------------------------------------------------------------------

def fit_config(counts: Path, outdir: Path, *, bins="all", template: Path = FIT_TEMPLATE,
               overrides: Optional[dict] = None) -> dict:
    """Deterministic config with the published pixelwise setup (edep mask, _psf labels, no
    rebuild of shared masks or templates), absolute paths, writing to ``outdir``."""
    cfg = json.loads(Path(template).read_text())
    tdir = Path(template).parent
    for key in ("expo", "templates_dir", "ext_mask"):
        cfg[key] = str((tdir / cfg[key]).resolve())
    cfg.update({"name": f"r2_faint_{outdir.name}", "counts": str(Path(counts).resolve()),
                "global_dir": str(Path(outdir).resolve()), "energy_bins": bins,
                "mask_bright_ps": False, "psf_labels": [], "no_save_maps": True})
    cfg.pop("base_config", None)
    cfg.pop("plot_configs", None)
    cfg.update(overrides or {})
    return cfg


def run_fit(cfg: dict, cfg_path: Path, log_path: Path) -> None:
    """Run run_global_from_config.py in-process, output to log_path."""
    sys.path.insert(0, str(REPO / "mcmc"))
    import run_global_from_config as rgc  # noqa: E402
    cfg_path.write_text(json.dumps(cfg, indent=1))
    with open(log_path, "w") as fh, contextlib.redirect_stdout(fh), contextlib.redirect_stderr(fh):
        rc = rgc.main(["--config", str(cfg_path)])
    if rc not in (0, None):
        raise RuntimeError(f"fit failed ({rc}), see {log_path}")


def read_fit(outdir: Path, label: str = HALO) -> dict:
    res = {}
    for f in sorted(Path(outdir).glob("global_fit_k*.npz")):
        z = np.load(f, allow_pickle=True)
        labs = [str(x) for x in z["labels"]]
        i = labs.index(label)
        res[int(z["k"])] = {"theta_ml": float(z["theta_ml"][i]), "theta_std": float(z["theta_std"][i]),
                            "success": bool(z["success"]), "loglike_ml": float(z["loglike_ml"]),
                            "theta_all": {l: float(v) for l, v in zip(labs, z["theta_ml"])}}
    return res


def tag_for(model: str, S_det: Optional[float], mode: str = "a") -> str:
    t = model if model != "none" else "ref_asimov"
    if S_det is not None:
        t += f"_sdet{S_det:.0e}".replace("-", "m").replace("+", "")
    return t if mode == "a" else t + "_data"


def run_realisation(model: str, r: int, *, S_det=None, mode="a", bins="all", ens_dir: Path = ENS_DIR,
                    tmp_dir: Optional[Path] = None, keep_cube=False, geom=None, par=None, msp_norm=None) -> dict:
    tag = tag_for(model, S_det, mode)
    out = ens_dir / tag / f"r{r:03d}"
    done = out / "summary.json"
    if done.exists():
        return json.loads(done.read_text())
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tmp_dir or (ens_dir / "_tmp"))
    tmp.mkdir(parents=True, exist_ok=True)
    cube = tmp / f"{tag}_r{r:03d}.fits"
    t0 = time.time()
    meta = build(model, r, mode, cube, S_det=S_det, geom=geom, par=par, msp_norm=msp_norm)
    for suf in (".pop.npz", ".meta.json"):
        src = cube.with_suffix(suf)
        if src.exists():
            shutil.move(str(src), str(out / ("pop.npz" if suf == ".pop.npz" else "meta.json")))
    t1 = time.time()
    run_fit(fit_config(cube, out, bins=bins), out / "config.json", out / "fit.log")
    t2 = time.time()
    if not keep_cube:
        cube.unlink()
    summ = {"tag": tag, "realisation": r, "meta": meta, "fit": read_fit(out),
            "seconds_build": t1 - t0, "seconds_fit": t2 - t1}
    done.write_text(json.dumps(summ, indent=1))
    return summ


def _worker(args):
    model, rs, S_det, mode, bins, ens_dir = args
    par, geom = pp.load_params(), Geometry()
    norm = pp.msp_normalisation(par, S_det=S_det) if model == "msp" else None
    out = []
    for r in rs:
        try:
            s = run_realisation(model, r, S_det=S_det, mode=mode, bins=bins, ens_dir=ens_dir,
                                geom=geom, par=par, msp_norm=norm)
            out.append((r, "ok", s.get("seconds_fit")))
        except Exception as exc:  # recorded, the rest of the ensemble continues
            out.append((r, f"error: {exc!r}", None))
        print(f"[{model} r{r:03d}] {out[-1][1]}", flush=True)
    return out


def ensemble(model: str, n: int, *, start=0, S_det=None, mode="a", bins="all", workers=1,
             ens_dir: Path = ENS_DIR) -> list:
    rs = list(range(start, start + n))
    chunks = [rs[i::workers] for i in range(workers)]
    jobs = [(model, c, S_det, mode, bins, ens_dir) for c in chunks if c]
    if workers == 1:
        return _worker(jobs[0])
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        return [x for part in pool.map(_worker, jobs) for x in part]


# scope_B Sec. 10: the pixelwise mocks, fixed in advance (model, realisation, mode)
PIXELWISE_MOCKS = [("zechlin", 0, "a"), ("zechlin", 1, "a"), ("msp", 0, "a"), ("msp", 1, "a"),
                   ("zechlin_x10", 0, "a"), ("zechlin_x10", 1, "a"), ("msp", 0, "b")]


def mock_name(model: str, r: int, mode: str) -> str:
    return f"faint_{model}_r{r:03d}{'_data' if mode == 'b' else ''}.fits"


def build_pixelwise_mocks(outdir: Path) -> list:
    """Build the Sec. 10 cubes into outdir. Prints one line per cube: name, md5, sources, counts."""
    import hashlib
    par, geom = pp.load_params(), Geometry()
    norm = pp.msp_normalisation(par)
    rows = []
    for model, r, mode in PIXELWISE_MOCKS:
        out = Path(outdir) / mock_name(model, r, mode)
        meta = build(model, r, mode, out, geom=geom, par=par, msp_norm=norm if model == "msp" else None)
        md5 = hashlib.md5(out.read_bytes()).hexdigest()
        inj = meta["injected_counts_fitted_pixels"]
        rows.append({"cube": out.name, "md5": md5, "n_total": meta["n_total"], "n_unresolved": meta["n_unresolved"],
                     "injected_fitted_k04_k06": [round(inj[k], 3) for k in (4, 5, 6)]})
        print(f"{out.name:32s} {md5}  n_unres={meta['n_unresolved']:7d}  injected k04-k06 "
              f"{inj[4]:.3f} {inj[5]:.3f} {inj[6]:.3f}", flush=True)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write one injected counts cube")
    b.add_argument("--model", required=True, choices=sorted(pp.MODEL_ID))
    b.add_argument("--realisation", type=int, required=True)
    b.add_argument("--mode", choices=["a", "b"], required=True, help="a: Asimov mock, b: data")
    b.add_argument("--sdet", type=float, default=None)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--donor", type=Path, default=None, help="cube to inject into (default by --mode)")
    e = sub.add_parser("ensemble", help="resumable deterministic ensemble")
    e.add_argument("--model", required=True, choices=sorted(pp.MODEL_ID))
    e.add_argument("--n", type=int, default=100)
    e.add_argument("--start", type=int, default=0)
    e.add_argument("--sdet", type=float, default=None)
    e.add_argument("--mode", choices=["a", "b"], default="a")
    e.add_argument("--workers", type=int, default=1)
    e.add_argument("--ens-dir", type=Path, default=ENS_DIR)
    mk = sub.add_parser("mocks", help="build the scope_B Sec. 10 pixelwise cubes")
    mk.add_argument("--outdir", type=Path, default=PROC / "mock_r2")
    a = ap.parse_args(argv)
    if a.cmd == "mocks":
        build_pixelwise_mocks(a.outdir)
    elif a.cmd == "build":
        print(json.dumps(build(a.model, a.realisation, a.mode, a.out, S_det=a.sdet, donor=a.donor), indent=1))
    elif a.cmd == "ensemble":
        res = ensemble(a.model, a.n, start=a.start, S_det=a.sdet, mode=a.mode, workers=a.workers,
                       ens_dir=a.ens_dir)
        bad = [r for r in res if r[1] != "ok"]
        print(f"done {len(res) - len(bad)}/{len(res)}, errors: {bad}")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
