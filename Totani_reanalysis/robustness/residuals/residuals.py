#!/usr/bin/env python3
r"""
Residual maps and per-region spectra (new paper Sec. III H; the internal brief,
the scope note Sec. 4). With the foreground modelled as well as we can, what does the residual
look like before and after a spherical halo is added, under each template set, and where does the
post-halo residual sit (Bubble outline, latitude)? Statistical only. Template-level diagnostics, not
significances. Every 3D number carries "GALPROP v57 validation (D2) not passed" until D2 passes; every
Cholis-set number carries "Stage C1 failed on our setup (+292 vs their -572); C2D pending".

Model of a fit at one energy bin: sum_j f_j mu_j over the pixels the fit used (ROI box, disk cut, extended-
source mask, data coverage, finite templates), mu_j the counts template of the config's label, exactly as
run_mcmc.py builds it. f is the posterior median (default) or f_ml. Data are the config's counts.

Gates. A panel is drawn only from fits whose gate has passed (never a data result read before its gate):
the entry's Asimov gate (halo within 1 sigma of the fig6 truth at k04-k06, N/tau >= 50 and known), and N/tau
>= 50 on each data task used. The baseline entry (fig6, our bubbles) rests on the first-version recovery of the
published fit and has no new Asimov. `gates` writes residuals/gates.json; `validate`, `maps` and `spectra`
refuse an entry whose verdict is not "pass" (validate takes --baseline-only for the gate-free baseline).

Subcommands (from Totani_reanalysis/robustness/residuals or with the path):
  gates      verdicts for every entry (reads Asimov chains and logs only) -> gates.json
  validate   model Poisson lnL at f_ml against the run's loglike_ml, three runs, rel tol 1e-6
  spectra    residual spectra in the six A5 regions and inside/outside the outlines -> RESIDUALS.json
  maps       residual maps (data - model)/model and (data - model) in E^2 dN/dE, 1 and 2 deg smoothing,
             Su et al. 2010 and edges-E outlines, per band, figures/*.pdf|png
Panels whose fits or gates are missing are listed in the output, never silently dropped.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

HERE = Path(__file__).resolve().parent
ROB = HERE.parent
REPO = ROB.parents[1]
for i, p in enumerate((ROB / "common", ROB / "cholis_bubbles", ROB / "galprop_3d", ROB / "sphericity_3d",
                       REPO / "shared", REPO)):
    sys.path.insert(i, str(p))
import rpaths  # noqa: E402
import a8_cholis_templates as a8  # noqa: E402
import cholis_geometry as cg  # noqa: E402
import chz_ours as co  # noqa: E402
from totani_helpers.totani_io import (  # noqa: E402
    lonlat_grids, pixel_solid_angle_map, read_counts_and_ebounds, read_exposure, resample_exposure_logE,
    load_mask_any_shape)
from totani_helpers.fit_utils import build_fit_mask3d  # noqa: E402

CFG_REL = Path("Totani_reanalysis/mcmc/configs")
TPL_REL = co.TPL_REL
ALL_BINS = tuple(range(13))
BANDS = {"1.2-5.6 GeV": (0, 1, 2), "10-40 GeV": (4, 5, 6), "40-200 GeV": (7, 8, 9)}
MIN_N_TAU = 50.0
VAL_TOL = 1e-6
SMOOTH_DEG = (1.0, 2.0)
BINSZ = 0.125
ROI = 60.0
CAVEATS = {"3d": "GALPROP v57 validation (D2) not passed",
           "cholis": "Stage C1 failed on our setup (+292 vs their -572); C2D pending"}

# the six A5 regions: |b| 10-20 or 20-60, |l| 0-20, 20-40, 40-60 (the ROI edge), as nfw_rho2split_b*_l*
A5_REGIONS = {
    "b10-20_l0-20": ((10, 20), (0, 20)), "b10-20_l20-40": ((10, 20), (20, 40)), "b10-20_l40-60": ((10, 20), (40, 60.01)),
    "b20-60_l0-20": ((20, 60.01), (0, 20)), "b20-60_l20-40": ((20, 60.01), (20, 40)), "b20-60_l40-60": ((20, 60.01), (40, 60.01)),
}


# ----------------------------------------------------------------------------- the entries

@dataclass(frozen=True)
class Entry:
    key: str
    fg: str                       # fig6 (2D) or a 3D model
    tset: str                     # ours | cholis
    halo: str                     # run with the spherical halo
    nohalo: str
    gate: str | None              # Asimov run of the set on that foreground (None: baseline)
    note: str = ""

    @property
    def caveats(self) -> list[str]:
        c = []
        if self.fg != "fig6":
            c.append(CAVEATS["3d"])
        if self.tset == "cholis":
            c.append(CAVEATS["cholis"])
        return c


def _chz(tag: str, fg: str, key: str) -> Entry:
    rn = co.run_names(tag, fg)
    return Entry(key, fg, "cholis", rn["data"], rn["nohalo"], rn["asimov"],
                 f"Cholis production-grade set, geometry tag {tag}")


ENTRIES = {e.key: e for e in (
    Entry("fig6_ours", "fig6", "ours", "r2_mask_default", "r2_fig4_edep", None,
          "baseline: published fig6 setup with the edep mask; no new Asimov (first-version recovery)"),
    Entry("sa50_r12_ours", "sa50_r12", "ours", "r2_g3d_own_sa50_r12", "r2_g3d_nohalo_sa50_r12", "r2_g3d_asimov_sa50_r12",
          "our bubbles re-extracted on GALPROP v57 SA50 R12 (D3 own fit)"),
    _chz("44c35636", "fig6", "fig6_chz44c35636"),
    _chz("44c35636", "sa50_r12", "sa50_r12_chz44c35636"),
    _chz("a179500e", "sa50_r12", "sa50_r12_chza179500e"),     # optional: the re-fitted geometry (B6)
    # 5 Nov 2026: the spherical halo with a FREE radial profile (A4 psi shells: one coefficient per shell of angle from
    # the GC, the same in every direction). Gate: the A4 Asimov gate passed in round 2 (NOTES sec. 13), recorded here
    # as the basis because asimov_gate reads the single rho^2 label only.
    Entry("fig6_psi", "fig6", "ours", "r2_psi_data", "r2_fig4_edep", None,
          "spherical halo, free radial profile (A4 psi shells); A4 Asimov gate passed in round 2 (NOTES sec. 13)"),
    # 8 Nov 2026: the bubble-interior test (bubble_interior/the scope note). "halo" = spherical halo plus a free flat
    # bubble-interior component, "nohalo" = the interior without the halo. Gate: bubble_interior/gate.json and
    # gate_psi.json (Asimov of the published fig6 fit, passed 8 Nov) recorded as the basis.
    Entry("fig6_bint_fbflat", "fig6", "ours", "r2_bint_fbflat_halo", "r2_bint_fbflat_nohalo", None,
          "rho^2 halo plus a free flat interior (our outline); bubble_interior gate.json passed 8 Nov 2026"),
    Entry("fig6_bint_chzflatE", "fig6", "ours", "r2_bint_chzflatE_halo", "r2_bint_chzflatE_nohalo", None,
          "rho^2 halo plus a free flat interior (Cholis outline E); bubble_interior gate.json passed 8 Nov 2026"),
    Entry("fig6_bint_fbflat_psi", "fig6", "ours", "r2_bint_fbflat_psi_halo", "r2_bint_fbflat_nohalo", None,
          "psi-shell halo plus a free flat interior (our outline); bubble_interior gate_psi.json passed 8 Nov 2026"),
    Entry("fig6_bint_chzflatE_psi", "fig6", "ours", "r2_bint_chzflatE_psi_halo", "r2_bint_chzflatE_nohalo", None,
          "psi-shell halo plus a free flat interior (Cholis outline E); bubble_interior gate_psi.json passed 8 Nov 2026"),
)}
DEFAULT_ENTRIES = ("fig6_ours", "sa50_r12_ours", "fig6_chz44c35636", "sa50_r12_chz44c35636")


# ----------------------------------------------------------------------------- loading a fit

def load_config(root: Path, run: str) -> dict:
    """The run config merged over its base_config (run_mcmc_from_config.py), paths made absolute."""
    p = root / CFG_REL / f"{run}.json"
    if not p.exists():
        raise FileNotFoundError(f"config {p} missing")
    cfg = json.loads(p.read_text())
    if cfg.get("base_config"):
        base = json.loads((p.parent / cfg["base_config"]).read_text())
        cfg = {**base, **cfg}
    for key in ("counts", "expo", "templates_dir", "ext_mask"):
        if cfg.get(key):
            cfg[key] = str((p.parent / cfg[key]).resolve())
    return cfg


class Sky:
    """Grid, exposure, solid angle and ROI shared by every run of one counts file."""

    def __init__(self, cfg: dict):
        counts, hdr, _emin, _emax, ectr, de = read_counts_and_ebounds(cfg["counts"])
        self.counts = np.asarray(counts, float)
        self.nE, self.ny, self.nx = self.counts.shape
        self.ectr_mev = np.asarray(ectr, float).ravel()
        self.de_mev = np.asarray(de, float).ravel()
        w = WCS(hdr).celestial
        self.omega = pixel_solid_angle_map(w, self.ny, self.nx, float(cfg.get("binsz", BINSZ)))
        self.lon, self.lat = lonlat_grids(w, self.ny, self.nx)
        raw, e_raw = read_exposure(cfg["expo"])
        self.expo = resample_exposure_logE(raw, e_raw, self.ectr_mev)
        self.cfg_counts = cfg["counts"]

    def roi(self, cfg: dict) -> np.ndarray:
        roi = (np.abs(self.lon) <= float(cfg.get("roi_lon", ROI))) & (np.abs(self.lat) <= float(cfg.get("roi_lat", ROI)))
        if not cfg.get("include_disk", True):
            roi &= np.abs(self.lat) >= float(cfg.get("disk_cut", 10.0))
        return roi

    def denom(self, k: int) -> np.ndarray:
        """expo * Omega * dE (cm^2 s sr MeV) of bin k."""
        return self.expo[k] * self.omega * self.de_mev[k]


def _template(tdir: str, label: str, k: int) -> np.ndarray:
    return np.asarray(fits.getdata(Path(tdir) / f"mu_{label}_counts.fits", memmap=True)[k], float)


def fit_coefficients(run_dir: Path, k: int, labels: list[str], which: str = "median") -> np.ndarray | None:
    f = run_dir / f"mcmc_results_k{k:02d}.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=True)
    got = [str(x) for x in z["labels"]]
    if got != list(labels):
        raise ValueError(f"{f}: labels {got} differ from the config's {list(labels)}")
    return np.asarray(z["f_p50" if which == "median" else "f_ml"], float)


@dataclass
class BinModel:
    k: int
    data: np.ndarray             # counts (ny, nx)
    model: np.ndarray            # predicted counts
    mask: np.ndarray             # pixels the fit used
    denom: np.ndarray            # expo * omega * dE
    ectr_gev: float
    components: dict | None = None

    def lnl(self) -> float:
        """Poisson lnL up to a constant, as mcmc_helper.loglike_poisson_counts (strict)."""
        d, m = self.data[self.mask], self.model[self.mask]
        if np.any((m < 0) & (d > 0)) or np.any((m <= 0) & (d > 0)):
            return -np.inf
        pos = m > 0
        return float(np.sum(d[pos] * np.log(m[pos]) - m[pos]))


def bin_model(sky: Sky, cfg: dict, run_dir: Path, k: int, which: str = "median", keep_components: bool = False,
              coeff: np.ndarray | None = None) -> BinModel | None:
    labels = [str(x) for x in cfg["labels"]]
    f = coeff if coeff is not None else fit_coefficients(run_dir, k, labels, which)
    if f is None:
        return None
    roi = sky.roi(cfg)
    src = np.ones((sky.nE, sky.ny, sky.nx), bool)
    em = cfg.get("ext_mask")
    if em and Path(em).exists():
        src &= load_mask_any_shape(em, sky.counts.shape)
    mask = build_fit_mask3d(roi2d=roi, srcmask3d=src, counts=sky.counts, expo=sky.expo)[k]
    model = np.zeros((sky.ny, sky.nx))
    comps = {}
    ok = np.ones((sky.ny, sky.nx), bool)
    for lab, fj in zip(labels, f):
        mu = _template(cfg["templates_dir"], lab, k)
        ok &= np.isfinite(mu)
        comps[lab] = fj * mu
        model += np.where(np.isfinite(mu), fj * mu, 0.0)
    return BinModel(k, sky.counts[k], model, mask & ok, sky.denom(k), float(sky.ectr_mev[k]) / 1e3,
                    comps if keep_components else None)


# ----------------------------------------------------------------------------- gates

def gate_verdicts(runs: Path, logs: Path, keys=None, bins=ALL_BINS) -> dict:
    """pass / not ready per entry from the Asimov chain (halo within 1 sigma of the fig6 truth at k04-k06,
    N/tau >= 50 and known) and the data tasks' N/tau (>= 50 and known, bins present only). Reads no data
    parameter, only the Asimov chain and the logs."""
    import s3d
    ntau = s3d.n_tau_table(logs)
    out = {}
    for key in (keys or ENTRIES):
        e = ENTRIES[key]
        problems, g = [], None
        if e.gate is None:
            gate = {"run": None, "pass": True, "problems": [], "basis": e.note}
        else:
            gate = s3d.asimov_gate(runs, e.gate, [a8.HALO], (4, 5, 6), ntau)
            g = gate["pass"]
        conv = {}
        for state, run in (("halo", e.halo), ("nohalo", e.nohalo)):
            for k in bins:
                if not (runs / run / f"mcmc_results_k{k:02d}.npz").exists():
                    continue
                nt = ntau.get((run, k))
                conv[f"{state}_k{k:02d}"] = nt
                if nt is None or nt < MIN_N_TAU:
                    problems.append(f"{run} k{k:02d}: N/tau {'unknown' if nt is None else f'{nt:.1f}'} (not a pass)")
        out[key] = {"verdict": "pass" if (gate["pass"] and not problems) else "not ready",
                    "asimov_gate": gate, "data_task_problems": problems, "N_tau_data": conv,
                    "runs": {"halo": e.halo, "nohalo": e.nohalo}, "caveats": e.caveats}
    return out


def read_gates(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def require_pass(key: str, gates: dict) -> None:
    v = gates.get(key, {}).get("verdict")
    if v != "pass":
        raise SystemExit(f"{key}: gate verdict {v!r}, not 'pass' (run `residuals.py gates`): no result is read before its gate passes")


# ----------------------------------------------------------------------------- validation

def validate_run(sky: Sky, cfg: dict, run_dir: Path, k: int) -> dict:
    """Model Poisson lnL at f_ml against the run's loglike_ml. loglike_ml is the maximum log posterior of the
    chain: lnL plus the log priors (bounds, Gaussian priors). A difference is reported, not hidden; the
    criterion is relative 1e-6 of |loglike_ml|."""
    f = run_dir / f"mcmc_results_k{k:02d}.npz"
    z = np.load(f, allow_pickle=True)
    bm = bin_model(sky, cfg, run_dir, k, which="ml")
    ll, ref = bm.lnl(), float(z["loglike_ml"])
    rel = abs(ll - ref) / abs(ref)
    return {"run": run_dir.name, "k": k, "lnL_model": ll, "loglike_ml": ref, "abs_diff": ll - ref, "rel_diff": rel,
            "npix": int(bm.mask.sum()), "pass": bool(rel <= VAL_TOL)}


# ----------------------------------------------------------------------------- smoothing and bands

def smooth_normalised(x: np.ndarray, w: np.ndarray, sigma_deg: float, binsz: float = BINSZ) -> np.ndarray:
    """Normalised convolution: gaussian(x w) / gaussian(w), w the (0/1 or area) weight of the unmasked pixels.
    NaN where the kernel sees no unmasked pixel. Flat-sky Gaussian in pixels (the grid is CAR, |b| <= 60)."""
    from scipy.ndimage import gaussian_filter
    s = sigma_deg / binsz
    num = gaussian_filter(np.where(w > 0, x, 0.0) * w, s, mode="constant")
    den = gaussian_filter(w.astype(float), s, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 1e-6, num / den, np.nan)


def band_arrays(models: dict, bins) -> dict | None:
    """Band sums over the bins (all must be present): data and model counts, E^2-weighted intensity residual
    (mean over the bins of E_k^2 (d - m)_k / (expo omega dE)_k), mask = every bin's mask."""
    if any(k not in models for k in bins):
        return None
    mask = np.logical_and.reduce([models[k].mask for k in bins])
    d = sum(models[k].data for k in bins)
    m = sum(models[k].model for k in bins)
    inten = np.zeros_like(d)
    for k in bins:
        b = models[k]
        with np.errstate(invalid="ignore", divide="ignore"):
            inten += np.where(mask, b.ectr_gev ** 2 * 1e3 * (b.data - b.model) / b.denom, 0.0)   # GeV^2 / MeV -> GeV cm-2 s-1 sr-1
    return {"data": d, "model": m, "mask": mask, "e2_residual": inten / len(bins)}


def residual_maps(ba: dict, sigma_deg: float) -> dict:
    """Smoothed (data - model)/model and smoothed E^2 dN/dE residual, NaN outside the mask."""
    w = ba["mask"].astype(float)
    sd, sm = smooth_normalised(ba["data"], w, sigma_deg), smooth_normalised(ba["model"], w, sigma_deg)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(sm > 0, (sd - sm) / sm, np.nan)
    return {"fractional": frac, "e2_residual": smooth_normalised(ba["e2_residual"], w, sigma_deg)}


# ----------------------------------------------------------------------------- regions and spectra

def region_masks(sky: Sky, outline_masks: dict | None = None) -> dict:
    ab, al = np.abs(sky.lat), np.abs(sky.lon)
    out = {name: (ab >= b0) & (ab < b1) & (al >= l0) & (al < l1) for name, ((b0, b1), (l0, l1)) in A5_REGIONS.items()}
    for oname, om in (outline_masks or {}).items():
        out[f"inside_{oname}"] = om
        out[f"outside_{oname}"] = ~om
    return out


def outline_masks(sky: Sky) -> dict:
    return {"E": cg.outline_mask(sky.lon, sky.lat, cg.Outline()),
            "Su2010": cg.outline_mask(sky.lon, sky.lat, cg.su2010_outline())}


def region_spectrum(models: dict, region: np.ndarray) -> dict:
    """Per bin: E^2 dN/dE (GeV cm-2 s-1 sr-1) of data, model and residual in the region (flux-weighted mean
    over the fit pixels), with the Poisson statistical error of the data."""
    rows = {}
    for k, b in sorted(models.items()):
        sel = b.mask & region
        if not sel.any():
            continue
        den = b.denom[sel].sum()
        e2 = b.ectr_gev ** 2 * 1e3 / den
        d, m = b.data[sel].sum(), b.model[sel].sum()
        rows[f"k{k:02d}"] = {"E_GeV": b.ectr_gev, "npix": int(sel.sum()), "data": e2 * d, "model": e2 * m,
                              "residual": e2 * (d - m), "stat_err": e2 * float(np.sqrt(max(d, 0.0))),
                              "frac_residual": float((d - m) / m) if m > 0 else None}
    return rows


# ----------------------------------------------------------------------------- driver

def entry_models(root: Path, cache: Path, key: str, state: str, which: str, bins=ALL_BINS):
    e = ENTRIES[key]
    run = e.halo if state == "halo" else e.nohalo
    cfg = load_config(root, run)
    sky = Sky(cfg)
    models = {}
    for k in bins:
        bm = bin_model(sky, cfg, cache / run, k, which)
        if bm is not None:
            models[k] = bm
    return sky, models


def cmd_gates(a) -> int:
    g = gate_verdicts(a.cache, a.cache / "logs", a.entries or list(ENTRIES))
    a.gates.write_text(json.dumps(g, indent=1) + "\n")
    for k, v in g.items():
        print(f"{k:24s} {v['verdict']:10s} asimov {'pass' if v['asimov_gate']['pass'] else 'NOT'}"
              f"  ({len(v['asimov_gate']['problems'])} gate problems, {len(v['data_task_problems'])} data-task problems)")
    print("->", a.gates)
    return 0


def cmd_validate(a) -> int:
    gates = read_gates(a.gates)
    res = []
    for spec in a.runs:                     # entry:state:k, for example fig6_ours:halo:5
        key, state, k = spec.split(":")
        require_pass(key, gates)
        sky, _ = None, None
        e = ENTRIES[key]
        run = e.halo if state == "halo" else e.nohalo
        cfg = load_config(a.root, run)
        sky = Sky(cfg)
        r = validate_run(sky, cfg, a.cache / run, int(k))
        res.append(r)
        print(f"{run} k{int(k):02d}: lnL {r['lnL_model']:.4f}  loglike_ml {r['loglike_ml']:.4f}  rel {r['rel_diff']:.2e}  "
              f"{'PASS' if r['pass'] else 'FAIL'}")
    (HERE / "validation.json").write_text(json.dumps(res, indent=1) + "\n")
    if not all(r["pass"] for r in res):
        print("VALIDATION FAILED: stop and report (do not build maps)")
        return 2
    return 0


def cmd_spectra(a) -> int:
    gates = read_gates(a.gates)
    out, waiting = {}, {}
    for key in a.entries:
        try:
            require_pass(key, gates)
        except SystemExit as err:
            waiting[key] = str(err)
            continue
        out[key] = {"caveats": ENTRIES[key].caveats, "note": ENTRIES[key].note, "states": {}}
        for state in ("nohalo", "halo"):
            try:
                sky, models = entry_models(a.root, a.cache, key, state, a.coeff)
            except FileNotFoundError as err:
                waiting[key] = f"inputs missing here: {err}"
                out.pop(key)
                break
            regs = region_masks(sky, outline_masks(sky))
            out[key]["states"][state] = {"run": ENTRIES[key].halo if state == "halo" else ENTRIES[key].nohalo,
                                         "bins": sorted(models), "regions": {n: region_spectrum(models, m) for n, m in regs.items()}}
    res = {"quantity": "E^2 dN/dE in GeV cm-2 s-1 sr-1, flux-weighted over the fit pixels of the region; statistical only",
           "coefficients": a.coeff, "outlines": "inside/outside edges E (their App. B) and Su et al. 2010 Table 1",
           "regions": list(A5_REGIONS), "entries": out, "waiting_on_gate": waiting}
    a.json.write_text(json.dumps(res, indent=1) + "\n")
    print("->", a.json, "| waiting:", list(waiting))
    return 0


def cmd_maps(a) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(REPO))
    from helpers import plot_style as tp
    gates = read_gates(a.gates)
    fdir = HERE / "figures"
    fdir.mkdir(exist_ok=True)
    waiting = {}
    for key in a.entries:
        try:
            require_pass(key, gates)
        except SystemExit as err:
            waiting[key] = str(err)
            continue
        try:
            per_state = {s: entry_models(a.root, a.cache, key, s, a.coeff) for s in ("nohalo", "halo")}
        except FileNotFoundError as err:
            waiting[key] = f"inputs missing here (templates are on the cluster): {err}"
            continue
        sky = per_state["nohalo"][0]
        oms = outline_masks(sky)
        roi = (np.abs(sky.lon) <= ROI) & (np.abs(sky.lat) <= ROI)
        for style in a.styles:
            tp.set_paper_style() if style == "paper" else tp.apply_plot_style(style)
            for sig in SMOOTH_DEG:
                for quantity, label in (("fractional", "(data - model) / model"),
                                        ("e2_residual", r"$E^2\,dN/dE$ residual (GeV cm$^{-2}$ s$^{-1}$ sr$^{-1}$)")):
                    fig, axs = plt.subplots(2, len(BANDS), figsize=(11, 6.2), sharex=True, sharey=True, squeeze=False)
                    for i, state in enumerate(("nohalo", "halo")):
                        for j, (bname, bins) in enumerate(BANDS.items()):
                            ax = axs[i, j]
                            ba = band_arrays(per_state[state][1], bins)
                            ax.set_title(f"{bname}, {'no halo' if state == 'nohalo' else 'spherical halo'}", fontsize=9)
                            if ba is None:
                                ax.text(0.5, 0.5, "fits not available\n(" + ", ".join(
                                    f"k{k:02d}" for k in bins if k not in per_state[state][1]) + ")", ha="center",
                                    va="center", transform=ax.transAxes)
                                continue
                            m = residual_maps(ba, sig)[quantity]
                            m = np.where(roi, m, np.nan)
                            v = np.nanpercentile(np.abs(m), 98) if np.isfinite(m).any() else 1.0
                            im = ax.pcolormesh(sky.lon, sky.lat, m, cmap="RdBu_r", vmin=-v, vmax=v, shading="auto", rasterized=True)
                            for oname, ls in (("E", "-"), ("Su2010", "--")):
                                ax.contour(sky.lon, sky.lat, oms[oname].astype(float), [0.5], colors="k", linestyles=ls, linewidths=0.8)
                            ax.set_xlim(ROI, -ROI)
                            ax.set_ylim(-ROI, ROI)
                            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
                    for ax in axs[-1]:
                        ax.set_xlabel("l (deg)")
                    for ax in axs[:, 0]:
                        ax.set_ylabel("b (deg)")
                    fig.suptitle(f"{key}: {label}, {sig:g} deg smoothing. Solid: edges E, dashed: Su et al. 2010. Statistical only."
                                 + (" " + "; ".join(ENTRIES[key].caveats) if ENTRIES[key].caveats else ""), fontsize=7)
                    base = fdir / f"resid_{key}_{quantity}_{sig:g}deg_{style}"
                    fig.savefig(f"{base}.pdf")
                    tp.save_figure(fig, str(base), dpi=150)
                    plt.close(fig)
    print("waiting on gate:", waiting or "none")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=rpaths.YEAR2 / "cluster_run_tree", help="mini repo with configs and fermi_data")
    ap.add_argument("--cache", type=Path, default=rpaths.CACHE, help="chain cache (<run>/mcmc_results_kNN.npz)")
    ap.add_argument("--gates", type=Path, default=HERE / "gates.json")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gates")
    g.add_argument("--entries", nargs="*", choices=list(ENTRIES))
    v = sub.add_parser("validate")
    v.add_argument("runs", nargs="+", help="entry:halo|nohalo:k, for example fig6_ours:halo:5")
    for name in ("spectra", "maps"):
        p = sub.add_parser(name)
        p.add_argument("--entries", nargs="*", choices=list(ENTRIES), default=list(DEFAULT_ENTRIES))
        p.add_argument("--coeff", choices=("median", "ml"), default="median")
        if name == "spectra":
            p.add_argument("--json", type=Path, default=HERE / "RESIDUALS.json")
        else:
            p.add_argument("--styles", nargs="*", default=["paper", "conference"])
    a = ap.parse_args(argv)
    return {"gates": cmd_gates, "validate": cmd_validate, "spectra": cmd_spectra, "maps": cmd_maps}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
