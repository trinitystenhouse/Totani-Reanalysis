#!/usr/bin/env python3
r"""
Stage C of the Cholis et al. re-derivation (cholis_bubbles/the scope note Sec. 5, option 2 of
27 Oct): the 2D control on SL_Z6_R20_T100000_C5, which must reproduce their published behaviour
before any 3D result is read. Criteria are those fixed in the scope on 27 Oct, unchanged here.

Setup, their convention (a), matched as far as our data allow (scope Sec. 3):
  ROI c (|l| <= 60, 10 <= |b| <= 60), their 4FGL-DR4 Table I mask (mask_cholis4fgl_edep.fits),
  templates Pi0+Bremss (our gas, one normalisation), ICS, isotropic, Loop I dim and bright (loopA,
  loopB), their three Bubble components, no halo and no point-source template (all 4FGL sources are
  masked), every coefficient >= 0, one free normalisation per bin, deterministic Poisson maximum
  likelihood (L-BFGS-B) with their Eq. 5 penalties on the isotropic and Flat Bubbles coefficients
  (cholis_penalties.py; no Loop I penalty, its width is not published).
  Data: ours (ULTRACLEANVETO, 13 bins 1.16 GeV-1.06 TeV, 0.125 deg), not their CLEAN FRONT 16 bins.

  C1 edges: -2 ln L, summed over our 13 bins, of Flat(outline) + Inner + Cocoons for three Flat
     outlines, edges E, Su et al. 2010 (their Ref. [19]) and our hand outline, all from
     cholis_geometry.py at their published Cocoon and Inner parameters, the Inner Bubbles clipped to
     edges E in every case (their Sec. V: zero outside the optimal edges found in the first test).
     Pass: -2 Delta ln L(E - Su) < 0 and at least half of their -572 in size (<= -286).
  C2 scans: one parameter at a time, the others at their values, 7-point grid spanning their value
     +-50% (angles +-30 deg), -2 ln L summed over k03-k07 (scope Sec. 6 grid). Pass: every best
     grid point within one step of their value, and eps_S/eps_N > 1. Because the +-50% grid of
     eps_S/eps_N (5-15) cannot contain values <= 1, eps_S/eps_N = 1 is evaluated as an extra point,
     so the second condition is a real test (it adds a point; it does not change the criterion).
  C3 spectra: with their public maps (converted by a8_cholis_templates.py build) at their geometry,
     E^2 dPhi/dE of each component averaged over ROI c (all ROI c pixels, solid-angle weighted, the
     flux of coefficient x template, E^2 dN/dE flat across each bin) at k04-k06, against their Table
     IX row containing our bin centre. Pass: |ours - theirs| <= 2 sigma combined, their 2 sigma band
     edge on that side and our 2 sigma (Fisher) in quadrature, for every component and bin.

Usage (from Totani_reanalysis/):
  python3 robustness/cholis_bubbles/cholis_stagec.py c1 --outline E|Su2010|hand   then  c1-collect
  python3 robustness/cholis_bubbles/cholis_stagec.py c2 --param cocoon.a [--n-sub 3]   (one array task per param)
  python3 robustness/cholis_bubbles/cholis_stagec.py c2-collect
  python3 robustness/cholis_bubbles/cholis_stagec.py c3
  python3 robustness/cholis_bubbles/cholis_stagec.py --iem sa50_r12 g    (Stage G, Sec. 6, on a 3D model;
      checkpointed, resubmit to resume; result in cholis_bubbles/stage_g/stage_g_<iem>.json)
Results go to cholis_bubbles/C3D_stagec.json (one key per part, merged). Every stage takes --iem (default
the 2D SL_Z6_R20_T100000_C5; 3D: sa50_r12, sa50_f98, sa0_r12, the D3 v57 templates).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "common"))
import a8_cholis_templates as a8  # noqa: E402
import cholis_geometry as cg  # noqa: E402
import cholis_mask as cm  # noqa: E402
import cholis_penalties as cp  # noqa: E402

OUT_JSON = HERE / "C3D_stagec.json"
IEM = "iem_sl_z6_r20_tinf_c5"            # SL_Z6_R20_T100000_C5, their best 2D model
BASE = [f"gas_{IEM}_psf", f"ics_{IEM}_psf", "iso", "loopA_psf", "loopB_psf"]
# 3D foregrounds for Stage G (GALPROP v57 D3 templates, d3_pipeline.py labels gas_v57_<m>, ics_v57_<m>)
IEM_3D = {"sa50_r12": "v57_sa50_r12", "sa50_f98": "v57_sa50_f98", "sa0_r12": "v57_sa0_r12"}


def set_iem(iem: str) -> None:
    """Switch the foreground (gas and ICS) templates used by every stage: an IEM tag as in IEM, or a
    3D model key of IEM_3D. The isotropic and Loop I templates are unchanged."""
    global IEM, BASE
    IEM = IEM_3D.get(iem, iem)
    BASE = [f"gas_{IEM}_psf", f"ics_{IEM}_psf", "iso", "loopA_psf", "loopB_psf"]
ISO = "iso"
PUBLIC = {"flat": "cholis_flatE_psf", "inner": "cholis_inner_psf", "cocoons": "cholis_cocoons_psf"}
SCAN_BINS = (3, 4, 5, 6, 7)
C3_BINS = (4, 5, 6)
THEIR_C1 = -572.0                        # their Table V, Flat + Inner + Cocoons, E relative to Ref. [19]

# Their Table IX, E^2 dPhi/dE averaged over ROI c, 1e-8 GeV cm^-2 s^-1 sr^-1: (E_lo, E_hi, E_ctr) and
# per component (value, +2 sigma, -2 sigma). Rows 10.8-23.7 and 23.7-51.9 GeV (the ones holding our
# k04-k06 centres), transcribed 27 Oct 2026 from arXiv:2610.10695v1.
TABLE_IX = [
    {"E": (10.8, 23.7, 16.0), "flat": (11.92, 1.85, 1.65), "inner": (1.23, 0.94, 1.23), "cocoons": (1.73, 0.34, 0.23)},
    {"E": (23.7, 51.9, 35.1), "flat": (10.20, 1.35, 1.69), "inner": (0.59, 1.07, 0.59), "cocoons": (1.63, 0.37, 0.35)},
]

# Stage C2 parameters: (component, field, their value, kind)
PARAMS = {
    "cocoon.a": ("cocoons", "a", 2.0, "rel"), "cocoon.b": ("cocoons", "b", 1.0, "rel"),
    "cocoon.z0": ("cocoons", "z0", 3.5, "rel"), "cocoon.pitch": ("cocoons", "pitch", 35.0, "ang"),
    "cocoon.yaw": ("cocoons", "yaw", -29.0, "ang"), "cocoon.ratio": ("cocoons", "south_over_north", 10.0, "rel"),
    "inner.a": ("inner", "a", 2.5, "rel"), "inner.b": ("inner", "b", 4.3, "rel"), "inner.z0": ("inner", "z0", 6.2, "rel"),
}


def grid(value: float, kind: str) -> np.ndarray:
    """7 points spanning value +-50% (rel) or +-30 deg (ang); the centre (index 3) is their value."""
    return value * np.linspace(0.5, 1.5, 7) if kind == "rel" else value + np.linspace(-30.0, 30.0, 7)


# ----------------------------------------------------------------------------- data

class Data:
    """Counts, their mask and ROI c on our grid; per bin the fitted pixel index."""

    def __init__(self, mask_path: Path = cm.OUT["literal"]):
        from astropy.io import fits
        self.w, self.ny, self.nx, self.emin, self.emax, self.hdr = a8.our_grid()
        self.counts = np.asarray(fits.getdata(a8.COUNTS), float)
        self.mask = fits.getdata(mask_path).astype(bool)
        self.roi = cm.roi_c(self.w, self.ny, self.nx)
        self.fac = a8.counts_factor(self.w, self.ny, self.nx, self.hdr, self.emin, self.emax)
        self.mask_md5 = a8.md5(mask_path)

    def sel(self, k: int) -> np.ndarray:
        return self.roi & self.mask[k]


def load_planes(label: str, bins) -> np.ndarray:
    from astropy.io import fits
    return np.asarray(fits.getdata(a8.TDIR / f"mu_{label}_counts.fits"), float)[list(bins)]


# ----------------------------------------------------------------------------- fit

def nll_grad(x, P, d, pen):
    """-ln L (Poisson, no factorial) + 1/2 sum penalties, and its gradient, in scaled coefficients x.
    P (ncomp, npix) scaled templates. pen: list of (j, c0, s_lo, s_hi) in scaled units."""
    C = np.maximum(x @ P, 1e-30)
    f = float(np.sum(C - d * np.log(C)))
    g = P @ (1.0 - d / C)
    for j, c0, slo, shi in pen:
        s = shi if x[j] > c0 else slo
        f += 0.5 * ((x[j] - c0) / s) ** 2
        g[j] += (x[j] - c0) / s ** 2
    return f, g


def fit_bin(d: np.ndarray, P: np.ndarray, labels: list[str], penalties: dict | None = None, inits=None) -> dict:
    """Deterministic Poisson ML, every coefficient >= 0. Templates are rescaled internally so the
    coefficients are O(1) (x_j = theta_j S_j, S_j = sum P_j / sum d). penalties: {label: (c0, s_lo, s_hi)}
    in coefficient units. Several starts; the best is kept and the spread of -2 ln L is recorded."""
    from scipy.optimize import minimize
    S = P.sum(axis=1) / max(d.sum(), 1.0)
    if np.any(S <= 0):
        raise ValueError(f"template with no counts in the fitted pixels: {[l for l, s in zip(labels, S) if s <= 0]}")
    Ps = P / S[:, None]
    pen = [(labels.index(l), c0 * S[labels.index(l)], slo * S[labels.index(l)], shi * S[labels.index(l)])
           for l, (c0, slo, shi) in (penalties or {}).items()]
    n = len(labels)
    if inits is None:
        base = np.full(n, 0.1)
        for j, l in enumerate(labels):
            if l.startswith(("gas_", "ics_")):
                base[j] = 1.0 * S[j]          # theta = 1 (the GALPROP prediction)
        for j, c0, _, _ in pen:
            base[j] = c0
        inits = [base, np.full(n, 0.3), np.where(base > 0, base, 0.1) * 0.5]
    best, fs = None, []
    for x0 in inits:
        r = minimize(nll_grad, np.asarray(x0, float), args=(Ps, d, pen), jac=True, method="L-BFGS-B",
                     bounds=[(0.0, None)] * n, options={"maxiter": 20000, "ftol": 1e-15, "gtol": 1e-10})
        fs.append(float(r.fun))
        if best is None or r.fun < best.fun:
            best = r
    x = best.x
    # L-BFGS-B often stops with ABNORMAL_TERMINATION_IN_LNSRCH at the precision limit, so convergence
    # is judged by the projected gradient instead (scaled coefficients are O(1); tolerance relative to
    # the Poisson scale sqrt(N) of the gradient)
    _, gx = nll_grad(x, Ps, d, pen)
    pg = np.where(x > 0, np.abs(gx), np.maximum(-gx, 0.0))
    pg_tol = 1e-4 * np.sqrt(max(d.sum(), 1.0))
    C = np.maximum(x @ Ps, 1e-30)
    H = (Ps * (d / C ** 2)[None]) @ Ps.T
    for j, c0, slo, shi in pen:
        H[j, j] += 1.0 / (shi if x[j] > c0 else slo) ** 2
    free = x > 1e-10 * (1 + np.abs(x))
    cov = np.zeros((n, n))
    if free.any():
        cov[np.ix_(free, free)] = np.linalg.pinv(H[np.ix_(free, free)])
    theta = x / S
    err = np.sqrt(np.maximum(np.diag(cov), 0.0)) / S
    chi2 = sum(((x[j] - c0) / (shi if x[j] > c0 else slo)) ** 2 for j, c0, slo, shi in pen)
    return {"labels": labels, "theta": theta.tolist(), "err": err.tolist(), "at_bound": (~free).tolist(),
            "m2lnL": 2.0 * float(best.fun), "penalty_chi2": float(chi2),
            "success": bool(best.success or pg.max() < pg_tol), "scipy_message": str(best.message),
            "max_projected_gradient": float(pg.max()), "projected_gradient_tol": float(pg_tol),
            "start_spread_m2lnL": 2.0 * (max(fs) - min(fs))}


def penalties_for(k: int, flat_label: str | None, data: Data, flat_plateau: float | None = None) -> dict:
    """{label: (c0, s_lo, s_hi)} for bin k: isotropic always, Flat Bubbles if given. flat_plateau:
    photon flux per sr of the flat template at coefficient 1 in bin k (known exactly for builder maps)."""
    tabs = cp.load_tables()
    out = {}
    lo, hi = float(data.emin[k]), float(data.emax[k])
    m = cp.to_bin(tabs["isotropic"], lo, hi)
    if m is not None:
        Iref = _plateau_iso(k)
        out[ISO] = tuple(v / Iref for v in m)
    if flat_label is not None:
        m = cp.to_bin(tabs["bubbles"], lo, hi)
        if m is not None:
            Iref = flat_plateau if flat_plateau is not None else cp.plateau(flat_label, a8.TDIR)[k]
            out[flat_label] = tuple(v / Iref for v in m)
    return out


_ISO_CACHE: dict = {}


def _plateau_iso(k: int) -> float:
    if "v" not in _ISO_CACHE:
        _ISO_CACHE["v"] = cp.plateau(ISO, a8.TDIR)
    return float(_ISO_CACHE["v"][k])


def fit_model(data: Data, bins, base_planes: dict, bubble_planes: dict, flat_label: str,
              flat_plateau=None) -> dict:
    """Fit every bin; base_planes / bubble_planes: {label: (len(bins), ny, nx)} aligned with bins."""
    labels = list(base_planes) + list(bubble_planes)
    planes = {**base_planes, **bubble_planes}
    rows, tot = [], 0.0
    for i, k in enumerate(bins):
        s = data.sel(k)
        P = np.stack([planes[l][i][s] for l in labels])
        pen = penalties_for(k, flat_label, data, None if flat_plateau is None else flat_plateau[i])
        r = fit_bin(data.counts[k][s], P, labels, pen)
        r["k"] = int(k)
        rows.append(r)
        tot += r["m2lnL"]
    return {"m2lnL_total": tot, "bins": rows}


def builder_flat_plateau(data: Data, bins) -> np.ndarray:
    return cg.ref_photon_flux(data.emin[list(bins)], data.emax[list(bins)])


# ----------------------------------------------------------------------------- C1, C2, C3

OUTLINES = {"E": cg.Outline, "Su2010": cg.su2010_outline, "hand": cg.hand_outline}


def c1_outline(name: str, n_sub: int = 3) -> dict:
    """One Flat outline of C1 (Inner and Cocoons at their published geometry, Inner clipped to E)."""
    data = Data()
    bins = list(range(len(data.emin)))
    base = {l: load_planes(l, bins) for l in BASE}
    t0 = time.time()
    ib_coc = cg.template_cubes(cg.COCOONS_PUBLISHED, cg.INNER_PUBLISHED, cg.Outline(), inner_outline=cg.Outline(),
                               components=("cocoons", "inner"), n_sub=n_sub)
    o = OUTLINES[name]()
    flat = cg.template_cubes(cg.COCOONS_PUBLISHED, cg.INNER_PUBLISHED, o, components=("flat",), n_sub=n_sub)["flat"]
    bub = {"chz_flat": flat, "chz_inner": ib_coc["inner"], "chz_cocoons": ib_coc["cocoons"]}
    r = fit_model(data, bins, base, bub, "chz_flat", builder_flat_plateau(data, bins))
    r.update({"outline": name, "n_sub": n_sub, "mask_md5": data.mask_md5, "iem": IEM, "seconds": time.time() - t0})
    print(f"C1 {name}: -2lnL {r['m2lnL_total']:.2f}  ({r['seconds']:.0f} s)")
    return r


def c1_verdict(per_outline: dict) -> dict:
    res = {"criterion": "-2 Delta lnL(E - Su2010) <= -286 (same sign as their -572, at least half its size); "
                        "the scope note Sec. 5, fixed 27 Oct", "outlines": per_outline}
    ref = res["outlines"]["Su2010"]["m2lnL_total"]
    res["delta_vs_Su2010"] = {k: v["m2lnL_total"] - ref for k, v in res["outlines"].items()}
    d = res["delta_vs_Su2010"]["E"]
    res["theirs_E_vs_Su2010"] = THEIR_C1
    res["pass"] = bool(d <= 0.5 * THEIR_C1)
    print("C1 -2 Delta lnL vs Su2010:", {k: round(v, 1) for k, v in res["delta_vs_Su2010"].items()},
          "PASS" if res["pass"] else "FAIL")
    return res


def c2_param(name: str, n_sub: int = 3) -> dict:
    comp, field, value, kind = PARAMS[name]
    data = Data()
    bins = list(SCAN_BINS)
    base = {l: load_planes(l, bins) for l in BASE}
    fixed = cg.template_cubes(cg.COCOONS_PUBLISHED, cg.INNER_PUBLISHED, cg.Outline(),
                              components=("flat", "cocoons", "inner"), bins=bins, n_sub=n_sub)
    vals = list(grid(value, kind))
    if name == "cocoon.ratio":
        vals = [1.0] + vals          # the extra point that makes eps_S/eps_N > 1 testable
    rows = []
    for v in vals:
        coc, inn = cg.COCOONS_PUBLISHED, cg.INNER_PUBLISHED
        if comp == "cocoons":
            coc = replace(coc, **{field: float(v)})
        else:
            inn = replace(inn, **{field: float(v)})
        var = cg.template_cubes(coc, inn, cg.Outline(), components=(comp,), bins=bins, n_sub=n_sub)[comp]
        bub = {"chz_flat": fixed["flat"],
               "chz_inner": var if comp == "inner" else fixed["inner"],
               "chz_cocoons": var if comp == "cocoons" else fixed["cocoons"]}
        r = fit_model(data, bins, base, bub, "chz_flat", builder_flat_plateau(data, bins))
        rows.append({"value": float(v), "m2lnL": r["m2lnL_total"],
                     "theta_bubbles_k05": r["bins"][2]["theta"][-3:]})
        print(f"C2 {name} = {v:.4g}: -2lnL {r['m2lnL_total']:.2f}")
    return {"param": name, "their_value": value, "grid": [float(x) for x in grid(value, kind)],
            "points": rows, "n_sub": n_sub, "bins": bins}


def c2_verdict(profiles: list[dict]) -> dict:
    out, ok = {}, True
    for p in profiles:
        g = p["grid"]
        pts = {round(r["value"], 9): r["m2lnL"] for r in p["points"]}
        on_grid = [pts[round(v, 9)] for v in g]
        j = int(np.argmin(on_grid))
        within = abs(j - 3) <= 1
        r = {"best_value": g[j], "best_index": j, "their_index": 3, "within_one_step": bool(within),
             "m2lnL_profile": [x - min(on_grid) for x in on_grid]}
        if p["param"] == "cocoon.ratio":
            r["m2lnL_at_ratio_1_minus_best"] = pts[1.0] - min(on_grid)
            r["ratio_gt_1"] = bool(g[j] > 1 and pts[1.0] > min(on_grid))
            within = within and r["ratio_gt_1"]
        r["pass"] = bool(within)
        ok &= r["pass"]
        out[p["param"]] = r
    return {"criterion": "best grid point within one step of their value for every parameter, and "
                         "eps_S/eps_N > 1 (the scope note Sec. 5, fixed 27 Oct)",
            "params": out, "pass": bool(ok), "complete": len(out) == len(PARAMS)}


def roi_average_e2f(data: Data, label: str, theta: float, err: float, k: int) -> tuple[float, float]:
    """E^2 dPhi/dE (GeV cm^-2 s^-1 sr^-1) of coefficient x template averaged over ROI c, solid-angle
    weighted, E^2 dN/dE taken flat across the bin; the template's non-PSF file gives the flux."""
    from astropy.io import fits
    base = label[:-4] if label.endswith("_psf") else label
    mu = np.asarray(fits.getdata(a8.TDIR / f"mu_{base}_counts.fits")[k], float)
    phi = mu / data.fac[k]                                           # photon flux per sr per pixel
    om = a8.pixel_solid_angle_map(data.w, data.ny, data.nx, abs(float(data.hdr["CDELT2"])))
    avg = float((phi[data.roi] * om[data.roi]).sum() / om[data.roi].sum())
    conv = 1.0 / (1.0 / data.emin[k] - 1.0 / data.emax[k])
    return theta * avg * conv, err * avg * conv


def c3() -> dict:
    data = Data()
    bins = list(range(len(data.emin)))
    base = {l: load_planes(l, bins) for l in BASE}
    bub = {PUBLIC[c]: load_planes(PUBLIC[c], bins) for c in ("flat", "inner", "cocoons")}
    r = fit_model(data, bins, base, bub, PUBLIC["flat"])
    ectr = np.sqrt(data.emin * data.emax)
    rows, ok = [], True
    for k in C3_BINS:
        b = r["bins"][k]
        row9 = next(t for t in TABLE_IX if t["E"][0] <= ectr[k] < t["E"][1])
        comp = {}
        for c in ("flat", "inner", "cocoons"):
            j = b["labels"].index(PUBLIC[c])
            v, e = roi_average_e2f(data, PUBLIC[c], b["theta"][j], b["err"][j], k)
            v8, e8 = v / 1e-8, e / 1e-8
            t, tp, tm = row9[c]
            their2 = tp if v8 > t else tm
            sig = float(np.hypot(their2, 2.0 * e8))
            ok_c = bool(abs(v8 - t) <= sig)
            ok &= ok_c
            comp[c] = {"ours_1e-8": v8, "ours_2sigma_1e-8": 2 * e8, "theirs_1e-8": t, "theirs_2sigma_side": their2,
                       "combined_2sigma": sig, "pass": ok_c, "at_bound": bool(b["at_bound"][j])}
        rows.append({"k": k, "E_GeV": [float(data.emin[k]), float(data.emax[k])], "their_row": row9["E"], **comp})
        print(f"C3 k{k:02d}: " + "  ".join(f"{c} {comp[c]['ours_1e-8']:.2f}+-{comp[c]['ours_2sigma_1e-8']:.2f} vs "
                                          f"{comp[c]['theirs_1e-8']:.2f} {'ok' if comp[c]['pass'] else 'FAIL'}"
                                          for c in comp))
    return {"criterion": "E^2 dPhi/dE averaged over ROI c at k04-k06 within 2 sigma of their Table IX (their "
                         "2 sigma band edge and ours in quadrature), every component (SCOPE Sec. 5, fixed 27 Oct)",
            "templates": "their public maps converted by a8_cholis_templates.py build (option 2)",
            "fit": r, "bins": rows, "pass": bool(ok), "mask_md5": data.mask_md5}


# ----------------------------------------------------------------------------- Stage G (3D geometry)

G_DIR = HERE / "stage_g"


def _g_state_path(iem: str) -> Path:
    return G_DIR / f"stage_g_{iem}.json"


# Edge-extension limits (rule of 28 Oct 2026): lengths >= 0.1 kpc, the emissivity ratio >= 1, pitch in [0, 90].
# 5 Nov 2026: south_over_north capped at 100 (north Cocoon at 1% of the south). C2D scan 68012
# extended it from 15 to 575 with -2lnL still falling by < 0.1 per step (about 4 in total beyond 70): no interior optimum.
# A best value at 100 is reported "at its limit" and read as a one-sided (southern-only) Cocoon. Their published value: 10.
G_LIMITS = {"a": (0.1, None), "b": (0.1, None), "z0": (0.1, None), "south_over_north": (1.0, 100.0),
            "pitch": (0.0, 90.0), "yaw": (None, None)}


def _next_edge_value(g, j, n, step, lo, hi):
    """Edge extension (28 Oct rule, limit fix of 28 Oct, evening): the next value past the edge where the best grid
    point sits. When a full step would cross a limit, the limit itself is the next value (once), so a
    parameter is only ever reported at its limit if the limit was evaluated on the grid and was best.
    None when the best point is interior or the limit is already on the grid."""
    if j == 0:
        nv = g[0] - step
        if lo is not None and nv < lo - 1e-9:
            nv = lo if g[0] > lo + 1e-9 else None
    elif j == n - 1:
        nv = g[-1] + step
        if hi is not None and nv > hi + 1e-9:
            nv = hi if g[-1] < hi - 1e-9 else None
    else:
        return None
    return None if nv is None else round(float(nv), 9)


def _is_at_limit(best, lo, hi):
    return bool((lo is not None and np.isclose(best, lo)) or (hi is not None and np.isclose(best, hi)))


def stage_g(n_sub: int = 3, passes: int = 2, out: Path | None = None, max_passes: int | None = None,
            extend_edges: bool = False, resume: bool = False) -> dict:
    """the scope note Sec. 6 on the current foreground (set_iem), our data at 0.125 deg, their
    mask and penalties, k03-k07 summed, convention (a). Coordinate-wise: each parameter in turn on its
    7-point grid (their value +-50%, angles +-30 deg; cocoon.ratio also at 1), set to the best grid point,
    the others held at their current values. Flat Bubbles at edges E during the scan, Inner clipped to E.
    Then the edges family (E, Su2010, hand) at the final geometry. Checkpointed after every parameter.

    Original rule (27 Oct): two passes, converged when the second moves no parameter by more than one step.
    Rule of 28 Oct (extend_edges=True, max_passes): if a parameter's best value is at an edge of its grid,
    the grid is extended past that edge in the same step until the best value is interior or a limit
    (G_LIMITS) is reached; passes continue until one moves no parameter by more than one step (at least
    two passes), at most max_passes. resume=True continues a finished file from its geometry and history."""
    out = out or _g_state_path(IEM)
    out.parent.mkdir(parents=True, exist_ok=True)
    max_passes = max_passes or passes
    st = json.loads(out.read_text()) if out.exists() else None
    if st and st.get("finished"):
        if not resume:
            print(f"{out} finished already (use --resume to continue under the 28 Oct rule)")
            return st
        st["finished"] = False
        st["resumed_from"] = {k: st.pop(k) for k in ("converged", "m2lnL_final", "final_converged",
                                                      "delta_final_minus_published", "edges_m2lnL",
                                                      "edges_delta_vs_Su2010") if k in st}
        st["position"] = [max(h["pass"] for h in st["history"]), 0]
    data = Data()
    bins = list(SCAN_BINS)
    base = {l: load_planes(l, bins) for l in BASE}
    plateau = builder_flat_plateau(data, bins)
    if st is None:
        st = {"iem": IEM, "bins": bins, "n_sub": n_sub, "data": "ours, 0.125 deg, ULTRACLEANVETO",
              "mask_md5": data.mask_md5, "geometry": {"cocoons": cg.asdict(cg.COCOONS_PUBLISHED),
                                                      "inner": cg.asdict(cg.INNER_PUBLISHED)},
              "history": [], "position": [0, 0], "finished": False}
    st["rule"] = ("28 Oct 2026: edge extension, passes until no parameter moves > 1 step (max %d)" % max_passes
                  if extend_edges else "27 Oct 2026: fixed grids, %d passes" % passes)
    st["max_passes"] = max_passes
    st.setdefault("grids", {})
    geom = {"cocoons": cg.Spheroids(**st["geometry"]["cocoons"]), "inner": cg.Spheroids(**st["geometry"]["inner"])}
    flat_E = cg.template_cubes(geom["cocoons"], geom["inner"], cg.Outline(), components=("flat",), bins=bins,
                               n_sub=n_sub)["flat"]

    def comps(g):
        return cg.template_cubes(g["cocoons"], g["inner"], cg.Outline(), inner_outline=cg.Outline(),
                                 components=("cocoons", "inner"), bins=bins, n_sub=n_sub)

    def m2(cubes, flat=flat_E):
        r = fit_model(data, bins, base, {"chz_flat": flat, "chz_inner": cubes["inner"], "chz_cocoons": cubes["cocoons"]},
                      "chz_flat", plateau)
        return r["m2lnL_total"], all(b["success"] for b in r["bins"])

    def save():
        out.write_text(json.dumps(st, indent=1, default=float) + "\n")

    if "m2lnL_published" not in st:
        pub = comps({"cocoons": cg.COCOONS_PUBLISHED, "inner": cg.INNER_PUBLISHED})
        st["m2lnL_published"], ok = m2(pub)
        st["published_converged"] = ok
        save()
        print(f"G {IEM}: published geometry -2lnL {st['m2lnL_published']:.2f}")
    cur = comps(geom)
    names = list(PARAMS)
    p0, i0 = st["position"]
    ps = p0
    while ps < max_passes:
        for i in range(i0 if ps == p0 else 0, len(names)):
            name = names[i]
            comp, field, value, kind = PARAMS[name]
            g0 = list(grid(value, kind))
            step = g0[1] - g0[0]
            g = sorted(set(round(x, 9) for x in g0 + st["grids"].get(name, [])))
            extra = [1.0] if name == "cocoon.ratio" else []
            now = getattr(geom[comp], field)
            prof = []

            def evaluate(v):
                t0 = time.time()
                gg = dict(geom)
                gg[comp] = replace(geom[comp], **{field: float(v)})
                var = cg.template_cubes(gg["cocoons"], gg["inner"], cg.Outline(), inner_outline=cg.Outline(),
                                        components=(comp,), bins=bins, n_sub=n_sub)[comp]
                cubes = dict(cur)
                cubes[comp] = var
                f, ok = m2(cubes)
                prof.append({"value": float(v), "m2lnL": f, "converged": ok, "seconds": time.time() - t0})
                print(f"G {IEM} pass {ps + 1} {name} = {v:.4g}: -2lnL {f:.2f}{'' if ok else ' (not converged)'} "
                      f"({time.time() - t0:.0f} s)", flush=True)

            for v in [x for x in extra if x not in g] + g:
                evaluate(v)
            lo, hi = G_LIMITS[field]
            while extend_edges:
                on = sorted((x for x in prof if any(np.isclose(x["value"], gv) for gv in g)), key=lambda x: x["value"])
                j = int(np.argmin([x["m2lnL"] for x in on]))
                nv = _next_edge_value(g, j, len(on), step, lo, hi)
                if nv is None:
                    break
                g = sorted(g + [nv])
                st["grids"][name] = sorted(set(st["grids"].get(name, []) + [nv]))
                print(f"G {IEM} pass {ps + 1} {name}: best on the grid edge, extending to {nv:.4g}", flush=True)
                if not any(np.isclose(x["value"], nv) for x in prof):
                    evaluate(nv)
            on = sorted((x for x in prof if any(np.isclose(x["value"], gv) for gv in g)), key=lambda x: x["value"])
            j = int(np.argmin([x["m2lnL"] for x in on]))
            best = on[j]["value"]
            cur_idx = int(np.argmin(np.abs(np.array([x["value"] for x in on]) - now)))
            edge = j in (0, len(on) - 1)
            at_limit = edge and extend_edges and _is_at_limit(best, lo, hi)
            st["history"].append({"pass": ps + 1, "param": name, "from": float(now), "to": float(best),
                                  "steps_moved": abs(j - cur_idx), "at_edge": edge and not at_limit,
                                  "at_limit": at_limit,
                                  "grid": [x["value"] for x in on], "profile": prof})
            geom[comp] = replace(geom[comp], **{field: float(best)})
            cur = comps(geom)
            st["geometry"] = {"cocoons": cg.asdict(geom["cocoons"]), "inner": cg.asdict(geom["inner"])}
            st["position"] = [ps, i + 1] if i + 1 < len(names) else [ps + 1, 0]
            save()
        this = [h for h in st["history"] if h["pass"] == ps + 1]
        ps += 1
        if extend_edges and ps >= 2 and all(h["steps_moved"] <= 1 for h in this):
            break
    last = [h for h in st["history"] if h["pass"] == max(h["pass"] for h in st["history"])]
    st["passes_run"] = max(h["pass"] for h in st["history"])
    st["converged"] = bool(last) and all(h["steps_moved"] <= 1 for h in last)
    st["params_at_edge"] = [h["param"] for h in last if h.get("at_edge")]
    st["params_at_limit"] = [h["param"] for h in last if h.get("at_limit")]
    st["m2lnL_final"], st["final_converged"] = m2(cur)
    st["delta_final_minus_published"] = st["m2lnL_final"] - st["m2lnL_published"]
    edges = {}
    for oname, ofn in OUTLINES.items():
        fl = cg.template_cubes(geom["cocoons"], geom["inner"], ofn(), components=("flat",), bins=bins, n_sub=n_sub)["flat"]
        edges[oname], _ = m2(cur, fl)
    st["edges_m2lnL"] = edges
    st["edges_delta_vs_Su2010"] = {k: v - edges["Su2010"] for k, v in edges.items()}
    st["finished"] = True
    save()
    print(f"G {IEM} done: {st['passes_run']} passes, converged {st['converged']}, at edge {st['params_at_edge']}, at limit {st.get('params_at_limit')}, "
          f"-2lnL final - published {st['delta_final_minus_published']:.1f}, edges vs Su2010 {st['edges_delta_vs_Su2010']}")
    return st


def refine_g(n_sub: int = 3, scale: float = 1.0 / 3.0, max_passes: int = 4, out: Path | None = None,
             outline: str = "E") -> dict:
    """Stage G refinement (dated addition of 28 Oct 2026, evening, the scope note): the coarse scan converges to
    within one coarse step (their value / 6 for lengths and the ratio, 10 deg for angles). Starting from a
    finished coarse result, every parameter is rescanned on a 7-point grid centred on its current value with
    step = coarse step x scale, extended at edges with the limit rule (_next_edge_value); passes until one
    moves no parameter by more than one fine step (at least two), at most max_passes. The coarse result is
    kept under "coarse"; the refined geometry replaces "geometry" and the final -2lnL and the edges family are
    recomputed. Checkpointed after every parameter (state under "refine").

    outline (decision of 29 Oct 2026, option 2, the scope note): the Flat Bubbles outline used during the
    refinement, and the outline the Inner Bubbles are clipped to. "E" refines the main file in place. "Su2010"
    or "hand" writes stage_g_<iem>_<outline>.json, started from the SAME coarse geometry as E (the main file's
    "coarse" entry, else its geometry), so every outline gets the same refinement from the same start and the
    outlines are compared best against best (m2lnL_final of each file)."""
    main_out = out or _g_state_path(IEM)
    if outline != "E":
        out = main_out.with_name(main_out.stem + f"_{outline}.json")
        if not out.exists():
            # read the untouched copy the submit script makes, so a concurrent E refinement cannot interfere
            bak = main_out.with_name(main_out.stem + "_coarse_backup.json")
            src = bak if bak.exists() else main_out
            ms = json.loads(src.read_text())
            if not ms.get("finished") and "coarse" not in ms:
                raise SystemExit(f"{main_out}: the coarse scan has not finished")
            g0 = (ms.get("coarse") or ms)["geometry"]
            st0 = {k: ms[k] for k in ("iem", "bins", "n_sub", "data", "mask_md5", "m2lnL_published",
                                      "published_converged") if k in ms}
            st0.update({"geometry": g0, "finished": True, "outline": outline,
                        "started_from": f"{src.name} coarse geometry (E-optimised coarse scan)",
                        "m2lnL_final": float("nan")})
            out.write_text(json.dumps(st0, indent=1, default=float) + "\n")
    else:
        out = main_out
    st = json.loads(out.read_text())
    st.setdefault("outline", outline)
    if not st.get("finished") and "refine" not in st:
        raise SystemExit(f"{out}: the coarse scan has not finished")
    rf = st.get("refine")
    if rf and rf.get("finished"):
        print(f"{out}: refinement finished already")
        return st
    if rf is None:
        st["coarse"] = {k: st[k] for k in ("geometry", "m2lnL_final", "delta_final_minus_published", "converged",
                                           "passes_run", "params_at_edge", "params_at_limit", "edges_m2lnL",
                                           "edges_delta_vs_Su2010") if k in st}
        rf = st["refine"] = {"rule": f"28 Oct 2026 (evening): fine grids (coarse step x {scale:.4g}) centred on the coarse "
                                     f"result, limit rule, passes until no move > 1 fine step (max {max_passes})",
                             "scale": scale, "max_passes": max_passes, "history": [], "position": [0, 0],
                             "finished": False}
        st["finished"] = False
    data = Data()
    bins = list(SCAN_BINS)
    base = {l: load_planes(l, bins) for l in BASE}
    plateau = builder_flat_plateau(data, bins)
    geom = {"cocoons": cg.Spheroids(**st["geometry"]["cocoons"]), "inner": cg.Spheroids(**st["geometry"]["inner"])}
    O = OUTLINES[outline]()
    flat_E = cg.template_cubes(geom["cocoons"], geom["inner"], O, components=("flat",), bins=bins,
                               n_sub=n_sub)["flat"]

    def comps(g):
        return cg.template_cubes(g["cocoons"], g["inner"], O, inner_outline=O,
                                 components=("cocoons", "inner"), bins=bins, n_sub=n_sub)

    def m2(cubes, flat=flat_E):
        r = fit_model(data, bins, base, {"chz_flat": flat, "chz_inner": cubes["inner"], "chz_cocoons": cubes["cocoons"]},
                      "chz_flat", plateau)
        return r["m2lnL_total"], all(b["success"] for b in r["bins"])

    def save():
        out.write_text(json.dumps(st, indent=1, default=float) + "\n")

    cur = comps(geom)
    names = list(PARAMS)
    p0, i0 = rf["position"]
    ps = p0
    while ps < max_passes:
        for i in range(i0 if ps == p0 else 0, len(names)):
            name = names[i]
            comp, field, value, kind = PARAMS[name]
            coarse = grid(value, kind)
            step = round(float(coarse[1] - coarse[0]) * scale, 9)
            now = float(getattr(geom[comp], field))
            lo, hi = G_LIMITS[field]
            g = [round(now + k * step, 9) for k in range(-3, 4)]
            g = [v for v in g if (lo is None or v >= lo - 1e-9) and (hi is None or v <= hi + 1e-9)]
            if lo is not None and g[0] - step < lo - 1e-9 and g[0] > lo + 1e-9:
                g = [round(float(lo), 9)] + g
            if hi is not None and g[-1] + step > hi + 1e-9 and g[-1] < hi - 1e-9:
                g = g + [round(float(hi), 9)]
            prof = []

            def evaluate(v):
                t0 = time.time()
                gg = dict(geom)
                gg[comp] = replace(geom[comp], **{field: float(v)})
                var = cg.template_cubes(gg["cocoons"], gg["inner"], O, inner_outline=O,
                                        components=(comp,), bins=bins, n_sub=n_sub)[comp]
                cubes = dict(cur)
                cubes[comp] = var
                f, ok = m2(cubes)
                prof.append({"value": float(v), "m2lnL": f, "converged": ok, "seconds": time.time() - t0})
                print(f"G-refine {IEM} pass {ps + 1} {name} = {v:.4g}: -2lnL {f:.2f}{'' if ok else ' (not converged)'} "
                      f"({time.time() - t0:.0f} s)", flush=True)

            for v in g:
                evaluate(v)
            while True:
                on = sorted(prof, key=lambda x: x["value"])
                g = [x["value"] for x in on]
                j = int(np.argmin([x["m2lnL"] for x in on]))
                nv = _next_edge_value(g, j, len(on), step, lo, hi)
                if nv is None:
                    break
                print(f"G-refine {IEM} pass {ps + 1} {name}: best on the grid edge, extending to {nv:.4g}", flush=True)
                evaluate(nv)
            on = sorted(prof, key=lambda x: x["value"])
            vals = np.array([x["value"] for x in on])
            j = int(np.argmin([x["m2lnL"] for x in on]))
            best = float(vals[j])
            moved = int(round(abs(best - now) / step))
            rf["history"].append({"pass": ps + 1, "param": name, "from": now, "to": best, "step": step,
                                  "steps_moved": moved, "at_limit": _is_at_limit(best, lo, hi),
                                  "grid": vals.tolist(), "profile": prof})
            geom[comp] = replace(geom[comp], **{field: best})
            cur = comps(geom)
            st["geometry"] = {"cocoons": cg.asdict(geom["cocoons"]), "inner": cg.asdict(geom["inner"])}
            rf["position"] = [ps, i + 1] if i + 1 < len(names) else [ps + 1, 0]
            save()
        this = [h for h in rf["history"] if h["pass"] == ps + 1]
        ps += 1
        if ps >= 2 and all(h["steps_moved"] <= 1 for h in this):
            break
    last_pass = max(h["pass"] for h in rf["history"])
    last = [h for h in rf["history"] if h["pass"] == last_pass]
    rf["passes_run"] = last_pass
    rf["converged"] = all(h["steps_moved"] <= 1 for h in last)
    rf["params_at_limit"] = [h["param"] for h in last if h["at_limit"]]
    st["m2lnL_final"], st["final_converged"] = m2(cur)
    st["delta_final_minus_published"] = st["m2lnL_final"] - st["m2lnL_published"]
    cm2 = st["coarse"].get("m2lnL_final")
    rf["delta_refined_minus_coarse"] = (st["m2lnL_final"] - cm2) if cm2 is not None and np.isfinite(cm2) else None
    edges = {}
    for oname, ofn in OUTLINES.items():
        fl = cg.template_cubes(geom["cocoons"], geom["inner"], ofn(), components=("flat",), bins=bins, n_sub=n_sub)["flat"]
        edges[oname], _ = m2(cur, fl)
    st["edges_m2lnL"] = edges
    st["edges_delta_vs_Su2010"] = {k: v - edges["Su2010"] for k, v in edges.items()}
    rf["finished"] = True
    st["finished"] = True
    save()
    print(f"G-refine {IEM} done: {rf['passes_run']} passes, converged {rf['converged']}, at limit {rf['params_at_limit']}, "
          f"outline {outline}, -2lnL refined - coarse {rf['delta_refined_minus_coarse']}, final - published "
          f"{st['delta_final_minus_published']:.1f}, edges vs Su2010 {st['edges_delta_vs_Su2010']}")
    return st


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iem", default=IEM, help=f"foreground: an IEM tag or a 3D model key {sorted(IEM_3D)}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("g")
    p.add_argument("--n-sub", type=int, default=3)
    p.add_argument("--passes", type=int, default=2, help="passes under the 27 Oct rule (fixed grids)")
    p.add_argument("--extend-edges", action="store_true", help="the 28 Oct rule: extend grids at an edge, "
                   "passes until no parameter moves > 1 step")
    p.add_argument("--max-passes", type=int, default=6, help="with --extend-edges")
    p.add_argument("--resume", action="store_true", help="continue a finished file under the 28 Oct rule")
    p = sub.add_parser("g-refine", help="refine a finished Stage G result on fine grids (28 Oct evening addition)")
    p.add_argument("--n-sub", type=int, default=3)
    p.add_argument("--scale", type=float, default=1.0 / 3.0, help="fine step as a fraction of the coarse step")
    p.add_argument("--max-passes", type=int, default=4)
    p.add_argument("--outline", default="E", choices=list(OUTLINES),
                   help="Flat outline (and Inner clip) during the refinement; non-E writes stage_g_<iem>_<outline>.json")
    p = sub.add_parser("c1")
    p.add_argument("--outline", choices=list(OUTLINES), required=True)
    p.add_argument("--n-sub", type=int, default=3)
    p.add_argument("--out-dir", type=Path, default=HERE / "stagec_c1")
    p = sub.add_parser("c1-collect")
    p.add_argument("--in-dir", type=Path, default=HERE / "stagec_c1")
    p = sub.add_parser("c2")
    p.add_argument("--param", choices=list(PARAMS), required=True)
    p.add_argument("--n-sub", type=int, default=3)
    p.add_argument("--out-dir", type=Path, default=HERE / "stagec_c2")
    p = sub.add_parser("c2-collect")
    p.add_argument("--in-dir", type=Path, default=HERE / "stagec_c2")
    sub.add_parser("c3")
    p = sub.add_parser("params")
    a = ap.parse_args(argv)
    set_iem(a.iem)
    if a.cmd == "g":
        stage_g(a.n_sub, a.passes, max_passes=a.max_passes if a.extend_edges else a.passes,
                extend_edges=a.extend_edges, resume=a.resume)
        return 0
    if a.cmd == "g-refine":
        refine_g(a.n_sub, a.scale, a.max_passes, outline=a.outline)
        return 0
    if a.cmd == "params":
        print("\n".join(PARAMS))
        return 0
    if a.cmd == "c1":
        a.out_dir.mkdir(parents=True, exist_ok=True)
        (a.out_dir / f"{a.outline}.json").write_text(json.dumps(c1_outline(a.outline, a.n_sub), indent=1) + "\n")
    elif a.cmd == "c1-collect":
        per = {p.stem: json.loads(p.read_text()) for p in sorted(a.in_dir.glob("*.json"))}
        missing = set(OUTLINES) - set(per)
        if missing:
            raise SystemExit(f"C1 incomplete, missing outlines {sorted(missing)}")
        a8.merge_json(OUT_JSON, {"c1": c1_verdict(per)})
    elif a.cmd == "c2":
        a.out_dir.mkdir(parents=True, exist_ok=True)
        r = c2_param(a.param, a.n_sub)
        (a.out_dir / f"{a.param}.json").write_text(json.dumps(r, indent=1) + "\n")
    elif a.cmd == "c2-collect":
        profs = [json.loads(p.read_text()) for p in sorted(a.in_dir.glob("*.json"))]
        v = c2_verdict(profs)
        print(json.dumps({k: (x["best_value"], x["pass"]) for k, x in v["params"].items()}, indent=1),
              "PASS" if v["pass"] and v["complete"] else "FAIL or incomplete")
        a8.merge_json(OUT_JSON, {"c2": {**v, "profiles": profs}})
    elif a.cmd == "c3":
        a8.merge_json(OUT_JSON, {"c3": c3()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
