#!/usr/bin/env python3
r"""
A6: reconcile the split-halo fits with the published ring profile (the scope note).

The published ring profile (paper Sec. III B) prefers emission steeper than rho^2 in psi
(p = 2.8, 2.7, 3.4 at 12.3, 20.8, 35.1 GeV), while the A4 psi shells are nearly flat in the
pole-normalised coefficient (close to rho^2). This script rebuilds the ring profile under each
difference between the two methods and fits the emissivity power p in rho^p each time.

Configurations (10-40 GeV band = k04-k06, and each bin separately):
  a    published: fig4 (no-halo) pixelwise residual, f_ml, A x model + C      (validation)
  b    a without the offset C
  c    fig6 excess = counts - fig6 NON-halo components (posterior medians), with and without C
  d    c restricted to |l| < 20 and to 20 <= |l| <= 60, with and without C
  e    model-implied profiles: the ring profile of sum_i c_i x piece_i for the A4 psi shells and
       the A5 |b| x |l| pieces (posterior draws), so the same quantity as the data rings
  t    closure: the ring profile of the fig6 rho^2 counts template itself (exposure, mask and PSF
       included). The ring method must return p = 2 here, otherwise the l.o.s. model is biased
  g    c with Poisson ring errors from the fig6 total model, sqrt(sum w^2 mu) / sum w, instead of
       pixel scatter / sqrt(N)
  h    attribution of a - c: starting from c, the fig6 coefficients of the non-halo components
       are replaced cumulatively by the fig4 f_ml values (ICS, then gas, then fb_pos, then the
       rest). The last stage is counts - fig4 model with exact-name templates, i.e. a up to the
       bubble-template file and f_ml-versus-median differences

The ring geometry, weighting, l.o.s. model and fit are imported unchanged from
morphology/plot_angular_profile_vs_models.py. Ring errors in a-d are those of the published
method. For e and t, which are noiseless model maps, p is fitted with the ring errors of c so
that the answer is "what the ring method would report if the excess were exactly this model".

Pass criterion (scope Sec. 4, fixed 2026-10-21): a reproduces p = 2.8, 2.7, 3.4 (k04-k06) within
0.1 and the band chi2/nu (rho^2 7.0, rho^2.5 4.9) within 0.1. Otherwise the script stops.

Statistical errors only, template-level, within the fig6 foreground model. chi2/nu and the
delta-chi2 = 1 interval on p are diagnostics. The ring errors ignore PSF-correlated pixels.

Usage (from Totani_reanalysis/):
    python3 robustness/ring_profile/a6_ring_profile.py
Writes robustness/ring_profile/A6_ring_profile.json and robustness/ring_profile/figures/ring_profile_reconciliation.pdf.
"""
from __future__ import annotations

import argparse
import json
import sys
import os
from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
REAN = HERE.parents[1]
REPO = REAN.parent
sys.path.insert(0, str(REAN / "morphology"))
sys.path.insert(0, str(REPO))

from plot_angular_profile_vs_models import (  # noqa: E402
    COUNTS, FITDIR, _lonlat, excess_map, ring_profile, fit_amp_offset, nfw_los,
)

TDIR = REPO / "fermi_data/totani/processed/templates"
EDEP = TDIR / "mask_sources_combined_edep.fits"
FIG6 = REPO / "pixelwise_mcmc/pixelwise_mcmc_results_fig6"
FIG4 = REAN / "mcmc/fit_results/pixelwise_mcmc/pixelwise_mcmc_results_fig4"
ATTRIB = [("ics", ["ics_psf"]), ("gas", ["gas_psf"]), ("fb_pos", ["fb_pos"]),
          ("rest", ["iso", "ps", "loopA_psf", "loopB_psf", "fb_neg"])]
R2CACHE = Path(os.environ.get("HALO_LOCAL_DATA") or REPO.parent / "local_data") / "r2cache"
HALO = "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf"
SPLIT_PREFIX = "nfw_rho2split_"
BAND = (4, 5, 6)
EDGES = np.linspace(10.0, 70.0, 13)
POWERS = np.linspace(0.4, 5.0, 231)          # published scan grid
PUBLISHED = {"p": {4: 2.8, 5: 2.7, 6: 3.4}, "chi2nu_rho2": 7.0, "chi2nu_rho25": 4.9}
TOL = 0.1
OUT_JSON = HERE / "A6_ring_profile.json"
OUT_FIG = HERE / "figures" / "ring_profile_reconciliation.pdf"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]


# ---------------------------------------------------------------- maps
def tmpl(label: str) -> np.ndarray:
    """Counts template cube for a fit label, exact file name (no glob)."""
    return np.asarray(fits.getdata(TDIR / f"mu_{label}_counts.fits"), float)


def load_fit(d: Path, k: int):
    z = np.load(d / f"mcmc_results_k{k:02d}.npz", allow_pickle=True)
    return {"labels": [str(x) for x in z["labels"]], "p50": np.asarray(z["f_p50"], float),
            "f_ml": np.asarray(z["f_ml"], float), "E": float(z["Ectr_mev"]) / 1e3,
            "chain": np.asarray(z["chain"], float).reshape(-1, len(z["labels"]))}


class Sky:
    """Counts, masks and fig6 component maps, loaded once."""

    def __init__(self, stat="p50"):
        self.counts = np.asarray(fits.getdata(COUNTS), float)
        edep = fits.getdata(EDEP)
        self.edep = np.asarray(edep, bool) if np.ndim(edep) == 3 else None
        self.L, self.B = _lonlat(fits.getheader(COUNTS))
        self.fig6 = {k: load_fit(FIG6, k) for k in BAND}
        self.stat = stat
        self._cache = {}

    def cube(self, label):
        if label not in self._cache:
            self._cache[label] = tmpl(label)
        return self._cache[label]

    def mask(self, k):
        return self.edep[k] & np.isfinite(self.counts[k])

    def fig6_parts(self, k):
        """(non-halo model, halo model, total model) in counts for bin k."""
        f = self.fig6[k]
        nonhalo = np.zeros_like(self.counts[k]); halo = None
        for lab, c in zip(f["labels"], f[self.stat]):
            m = c * self.cube(lab)[k]
            if lab == HALO:
                halo = m
            else:
                nonhalo += m
        return nonhalo, halo, nonhalo + halo


def band_sum(maps_and_masks):
    """Sum per-bin maps the way excess_map does: AND of masks, NaN-safe sum."""
    tot, mask = None, None
    for r, m in maps_and_masks:
        r = np.where(m, r, np.nan)
        tot = r.copy() if tot is None else tot + np.where(np.isfinite(r), r, 0.0)
        mask = m if mask is None else (mask & m)
    return tot, mask


# ---------------------------------------------------------------- rings
def rings(exc, mask, L, B, lsel=None, mu=None):
    """ring_profile with an optional extra pixel selection and optional Poisson errors.

    With lsel=None and mu=None this calls ring_profile itself (published method). Poisson
    error of the cos(b)-weighted mean: sqrt(sum w^2 mu) / sum w, mu the expected counts."""
    m = mask if lsel is None else (mask & lsel)
    ctr, val, err = ring_profile(exc, m, L, B, EDGES)
    if mu is not None:
        roi = m & (np.abs(L) <= 60) & (np.abs(B) >= 10) & (np.abs(B) <= 60)
        psi = np.rad2deg(np.arccos(np.clip(np.cos(np.deg2rad(B)) * np.cos(np.deg2rad(L)), -1, 1)))
        w = np.cos(np.deg2rad(B))
        for i in range(ctr.size):
            sel = roi & (psi >= EDGES[i]) & (psi < EDGES[i + 1])
            if sel.sum() >= 5:
                err[i] = np.sqrt(np.sum(w[sel] ** 2 * mu[sel])) / np.sum(w[sel])
    return ctr, val, err


_LOS = {}


def los(ctr, p):
    key = (tuple(np.round(ctr, 6)), None if p is None else round(float(p), 6))
    if key not in _LOS:
        _LOS[key] = np.ones_like(ctr) if p is None else np.array([nfw_los(x, p) for x in ctr])
    return _LOS[key]


def fit_amp(model, data, err):
    """data ~ A * model, no offset. Returns A, chi2/nu (nu = n - 1)."""
    ok = np.isfinite(data) & np.isfinite(err) & (err > 0) & np.isfinite(model)
    if ok.sum() < 2:
        return np.nan, np.nan
    w = 1.0 / err[ok] ** 2
    A = np.sum(w * model[ok] * data[ok]) / np.sum(w * model[ok] ** 2)
    chi2 = float(np.sum(w * (data[ok] - A * model[ok]) ** 2))
    return A, chi2 / (ok.sum() - 1)


def fit(model, val, err, offset):
    if offset:
        A, C, c = fit_amp_offset(model, val, err)
        return A, C, c
    A, c = fit_amp(model, val, err)
    return A, 0.0, c


def scan_p(ctr, val, err, offset=True):
    """Published p scan: chi2/nu over POWERS, delta-chi2 = 1 interval, references."""
    nring = int((np.isfinite(val) & np.isfinite(err)).sum())
    nu = max(nring - (2 if offset else 1), 1)
    sc = np.array([fit(los(ctr, p), val, err, offset)[2] for p in POWERS])
    j = int(np.nanargmin(sc))
    ok = np.isfinite(sc) & ((sc - sc[j]) * nu <= 1.0)
    out = {"p": float(POWERS[j]), "p_lo": float(POWERS[ok].min()), "p_hi": float(POWERS[ok].max()),
           "chi2nu_best": float(sc[j]), "n_rings": nring,
           "rail": bool(j in (0, len(POWERS) - 1) or ok[0] or ok[-1])}
    for nm, p in (("rho2", 2.0), ("rho25", 2.5), ("iso", None)):
        A, C, c = fit(los(ctr, p), val, err, offset)
        out[f"chi2nu_{nm}"] = float(c)
        if nm == "rho2":
            out["A_rho2"], out["C_rho2"] = float(A), float(C)
    A, C, _ = fit(los(ctr, POWERS[j]), val, err, offset)
    out["A_best"], out["C_best"] = float(A), float(C)
    return out


def p_only(ctr, val, err, offset):
    sc = np.array([fit(los(ctr, p), val, err, offset)[2] for p in POWERS])
    return float(POWERS[int(np.nanargmin(sc))])


# ---------------------------------------------------------------- configurations
def excess_fig4(sky, ks):
    if len(ks) == 1:
        E = sky.fig6[ks[0]]["E"]
        return excess_map(FITDIR, E / 1.30, E * 1.30)
    return excess_map(FITDIR, 10.0, 40.0)


def excess_fig6(sky, ks):
    nh = {k: sky.fig6_parts(k) for k in ks}
    exc, mask = band_sum([(sky.counts[k] - nh[k][0], sky.mask(k)) for k in ks])
    halo, _ = band_sum([(nh[k][1], sky.mask(k)) for k in ks])
    mu, _ = band_sum([(nh[k][2], sky.mask(k)) for k in ks])
    return exc, mask, halo, mu


def split_model(sky, run: Path, ks, draws, rng):
    """Ring profiles of sum_i c_i piece_i from posterior draws of a split fit.

    Returns ctr, the median-coefficient profile, and an array (draws, rings)."""
    fits_ = {k: load_fit(run, k) for k in ks}
    tags = [l for l in fits_[ks[0]]["labels"] if l.startswith(SPLIT_PREFIX)]
    mask = None
    for k in ks:
        mask = sky.mask(k) if mask is None else (mask & sky.mask(k))
    # ring average of each piece template per bin, linear in the coefficients
    R = {}
    for k in ks:
        for t in tags:
            ctr, v, _ = ring_profile(sky.cube(t)[k], mask, sky.L, sky.B, EDGES)
            R[(k, t)] = v
    def prof(coef):  # coef[k] = vector over tags
        return sum(coef[k][i] * R[(k, t)] for k in ks for i, t in enumerate(tags))
    med = prof({k: np.array([fits_[k]["p50"][fits_[k]["labels"].index(t)] for t in tags]) for k in ks})
    samp = []
    for _ in range(draws):
        coef = {}
        for k in ks:
            row = fits_[k]["chain"][rng.integers(len(fits_[k]["chain"]))]
            coef[k] = np.array([row[fits_[k]["labels"].index(t)] for t in tags])
        samp.append(prof(coef))
    return ctr, med, np.array(samp), tags


def run_set(sky, ks, draws, rng):
    """All configurations for one set of bins (band or a single bin)."""
    L, B = sky.L, sky.B
    out = {}
    exc4, m4 = excess_fig4(sky, ks)
    ctr, va, ea = rings(exc4, m4, L, B)
    prof = {"a": (va, ea)}
    out["a"] = scan_p(ctr, va, ea, True)
    out["b"] = scan_p(ctr, va, ea, False)

    exc6, m6, halo6, mu6 = excess_fig6(sky, ks)
    _, vc, ec = rings(exc6, m6, L, B)
    prof["c"] = (vc, ec)
    out["c"] = scan_p(ctr, vc, ec, True)
    out["c_nooff"] = scan_p(ctr, vc, ec, False)
    absl = np.abs(L)
    for tag, sel in (("d_l00_20", absl < 20), ("d_l20_60", absl >= 20)):
        _, v, e = rings(exc6, m6, L, B, lsel=sel)
        prof[tag] = (v, e)
        out[tag] = scan_p(ctr, v, e, True)
        out[tag + "_nooff"] = scan_p(ctr, v, e, False)
    _, vg, eg = rings(exc6, m6, L, B, mu=mu6)
    out["g"] = scan_p(ctr, vg, eg, True)
    out["g_nooff"] = scan_p(ctr, vg, eg, False)

    # fig6 residual relative to the fig6 halo ring by ring: zero for an exact rho^2 excess
    _, vt0, _ = rings(halo6, m6, L, B)
    out["c_resid_over_halo"] = {"val": [float(x) for x in (vc - vt0) / vt0],
                                "err": [float(x) for x in ec / vt0]}
    out["err_poisson_over_scatter"] = [float(x) for x in eg / ec]

    # h: cumulative attribution of a - c to the fig4 non-halo coefficients
    f4 = {k: load_fit(FIG4, k) for k in ks}
    exc_h = exc6.copy(); out["h"] = []
    for name, labs in ATTRIB:
        parts = []
        for k in ks:
            d = np.zeros_like(sky.counts[k])
            for lab in labs:
                c4 = f4[k]["f_ml"][f4[k]["labels"].index(lab)]
                c6 = sky.fig6[k][sky.stat][sky.fig6[k]["labels"].index(lab)]
                d += (c4 - c6) * sky.cube(lab)[k]
            parts.append((d, sky.mask(k)))
        dsum, _ = band_sum(parts)
        exc_h = exc_h - np.where(np.isfinite(dsum), dsum, 0.0)
        _, v, e = rings(exc_h, m6, L, B)
        r_off, r_no = scan_p(ctr, v, e, True), scan_p(ctr, v, e, False)
        out["h"].append({"swapped_to_fig4": name, "labels": labs,
                         "p_off": r_off["p"], "p_nooff": r_no["p"],
                         "chi2nu_rho2_off": r_off["chi2nu_rho2"],
                         "inner_ring": float(v[0]), "outer_ring": float(v[-1])})
        prof["h_" + name] = (v, e)

    # closure: the rho^2 counts template itself, fitted with the ring errors of c
    _, vt, _ = rings(halo6, m6, L, B)
    prof["t"] = (vt, ec)
    out["t"] = {"p_off": p_only(ctr, vt, ec, True), "p_nooff": p_only(ctr, vt, ec, False)}
    # the fig6 halo component's share of the c ring profile
    out["halo_share_of_c"] = [float(x) for x in vt / vc]

    for tag, run in (("e_A4", R2CACHE / "r2_psi_data"), ("e_A5", R2CACHE / "r2_lonlat_data")):
        ctr_e, med, samp, tags = split_model(sky, run, ks, draws, rng)
        prof[tag] = (med, ec)
        res = {"pieces": [t[len(SPLIT_PREFIX):-len("_psf")] for t in tags]}
        for off, key in ((True, "off"), (False, "nooff")):
            ps = np.array([p_only(ctr, s, ec, off) for s in samp])
            res[f"p_{key}_median_coef"] = p_only(ctr, med, ec, off)
            res[f"p_{key}"] = [float(x) for x in np.percentile(ps, [16, 50, 84])]
        out[tag] = res
    out["profiles"] = {k: {"val": [float(x) for x in v], "err": [float(x) for x in e]}
                       for k, (v, e) in prof.items()}
    out["ring_centres_deg"] = [float(x) for x in ctr]
    return out


# ---------------------------------------------------------------- validation
def validate(res):
    """Scope Sec. 4. Returns (pass, details)."""
    det = {}
    for k in BAND:
        p = res[f"k{k:02d}"]["a"]["p"]
        det[f"p_k{k:02d}"] = {"got": p, "published": PUBLISHED["p"][k],
                              "ok": abs(p - PUBLISHED["p"][k]) <= TOL + 1e-9}
    band = res["band"]["a"]
    for key, pub in (("chi2nu_rho2", PUBLISHED["chi2nu_rho2"]), ("chi2nu_rho25", PUBLISHED["chi2nu_rho25"])):
        det[key] = {"got": band[key], "published": pub, "ok": abs(band[key] - pub) <= TOL + 1e-9}
    return all(v["ok"] for v in det.values()), det


# ---------------------------------------------------------------- figure
def figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from helpers.plot_style import apply_plot_style
    apply_plot_style("paper", base_fontsize=9, linewidth=1.2)

    band = res["band"]
    ctr = np.array(band["ring_centres_deg"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw={"width_ratios": [1.15, 1]})

    rows = [("a", "a: fig4 (no-halo) residual, published", COLORS[0], "o", True),
            ("c", "c: fig6 excess (data $-$ non-halo)", COLORS[1], "s", True),
            ("h_ics", "h: c with the fig4 ICS coefficient", "0.45", "D", True),
            ("d_l00_20", r"d: c, $|l|<20$", COLORS[2], "^", True),
            ("d_l20_60", r"d: c, $|l|\geq 20$", COLORS[3], "v", True),
            ("e_A4", "e: A4 shells (model)", COLORS[4], None, False),
            ("e_A5", r"e: A5 $|b|\times|l|$ (model)", COLORS[5], None, False)]
    for j, (key, lab, col, mk, pts) in enumerate(rows):
        v = 1e3 * np.array(band["profiles"][key]["val"]); e = 1e3 * np.array(band["profiles"][key]["err"])
        if pts:
            dx = 0.35 * (j - 2)
            ax1.errorbar(ctr + dx, v, yerr=e, fmt=mk, color=col, ms=3.2, capsize=1.5, lw=1, label=lab)
        else:
            ax1.plot(ctr, v, "-", color=col, lw=1.5, label=lab)
    m2 = los(ctr, 2.0)
    ax1.plot(ctr, 1e3 * band["c_nooff"]["A_rho2"] * m2, "--", color="0.2", lw=1.0,
             label=r"$\rho^2$ l.o.s., fitted to c")
    ax1.axhline(0.0, color="0.6", lw=0.7, ls=":")
    ax1.set_xlabel(r"$\psi$ [deg]")
    ax1.set_ylabel(r"ring excess, 10-40 GeV [$10^{-3}$ counts/pixel]")
    ax1.legend(frameon=False, fontsize=6.0, loc="upper right")
    ax1.grid(alpha=0.13)

    items = [("a", "a  published"), ("b", "b  a, no offset"), ("c", "c  fig6"),
             ("c_nooff", "c  fig6, no offset"), ("d_l00_20", r"d  $|l|<20$"),
             ("d_l00_20_nooff", r"d  $|l|<20$, no offset"), ("d_l20_60", r"d  $|l|\geq20$"),
             ("d_l20_60_nooff", r"d  $|l|\geq20$, no offset"), ("g", "g  c, Poisson errors"),
             ("e_A4", "e  A4 model"), ("e_A4n", "e  A4 model, no offset"),
             ("e_A5", "e  A5 model"), ("e_A5n", "e  A5 model, no offset"),
             ("h_ics", "h  c + fig4 ICS"), ("h_icsn", "h  c + fig4 ICS, no offset"),
             ("h_all", "h  c + all fig4"), ("h_alln", "h  c + all fig4, no offset")]
    y = np.arange(len(items))[::-1]
    for yi, (key, lab) in zip(y, items):
        if key.startswith("h_"):
            st = band["h"][0] if "ics" in key else band["h"][-1]
            md = lo = hi = st["p_nooff" if key.endswith("n") else "p_off"]
            col = "0.4"
        elif key.startswith("e_"):
            r = band[key[:4]]
            lo, md, hi = r["p_nooff" if key.endswith("n") else "p_off"]
            col = COLORS[4] if "A4" in key else COLORS[5]
        else:
            r = band[key]; md, lo, hi = r["p"], r["p_lo"], r["p_hi"]
            col = COLORS[0] if key in ("a", "b") else COLORS[1]
        ax2.errorbar(md, yi, xerr=[[md - lo], [hi - md]], fmt="o", color=col, ms=3.5,
                     capsize=1.5, lw=1)
    ax2.axvline(2.0, ls="--", color="0.35", lw=1.0)
    ax2.set_yticks(y)
    ax2.set_yticklabels([lab for _, lab in items], fontsize=6.8)
    ax2.set_xlabel(r"preferred power $p$ in $\rho^{\,p}$, 10-40 GeV")
    ax2.set_xlim(0.3, 5.1)
    ax2.grid(alpha=0.13, axis="x")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draws", type=int, default=300, help="posterior draws for e")
    ap.add_argument("--seed", type=int, default=20261021)
    ap.add_argument("--stat", default="p50", choices=["p50", "f_ml"],
                    help="fig6 coefficients for c (scope: posterior medians)")
    ap.add_argument("--out", type=Path, default=OUT_JSON)
    ap.add_argument("--fig", type=Path, default=OUT_FIG)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    sky = Sky(a.stat)

    res = {}
    # validation first, on configuration a only
    for k in BAND:
        exc, m = excess_fig4(sky, (k,))
        ctr, v, e = rings(exc, m, sky.L, sky.B)
        res[f"k{k:02d}"] = {"a": scan_p(ctr, v, e, True)}
    exc, m = excess_fig4(sky, BAND)
    ctr, v, e = rings(exc, m, sky.L, sky.B)
    res["band"] = {"a": scan_p(ctr, v, e, True)}
    ok, det = validate(res)
    print("validation (a):", "PASS" if ok else "FAIL")
    for key, d in det.items():
        print(f"  {key:14s} got {d['got']:.2f}  published {d['published']:.2f}  {'ok' if d['ok'] else 'MISS'}")
    if not ok:
        OUT_JSON.write_text(json.dumps({"validation": {"pass": False, "details": det}}, indent=1))
        raise SystemExit("validation failed: stopping (scope Sec. 4)")

    res = {"band": run_set(sky, BAND, a.draws, rng)}
    for k in BAND:
        res[f"k{k:02d}"] = run_set(sky, (k,), a.draws, rng)
    out = {
        "scope": "the scope note",
        "validation": {"pass": ok, "details": det, "tolerance": TOL},
        "inputs": {"fig4_residual": str(FITDIR.relative_to(REPO)), "fig6": str(FIG6.relative_to(REPO)),
                   "fig6_stat": a.stat, "A4_chains": "r2cache/r2_psi_data",
                   "A5_chains": "r2cache/r2_lonlat_data", "templates": str(TDIR.relative_to(REPO)),
                   "mask": EDEP.name, "ring_edges_deg": [float(x) for x in EDGES],
                   "p_grid": [float(POWERS[0]), float(POWERS[-1]), len(POWERS)],
                   "draws": a.draws, "seed": a.seed},
        "E_GeV": {f"k{k:02d}": sky.fig6[k]["E"] for k in BAND},
        "note": ("statistical errors only, template-level, within the fig6 foreground model. "
                 "chi2/nu and the delta-chi2 = 1 interval on p are diagnostics. Ring errors "
                 "(pixel scatter / sqrt(N)) ignore PSF-correlated pixels. e and t are noiseless "
                 "model maps fitted with the ring errors of c."),
        "results": res,
    }
    a.out.write_text(json.dumps(out, indent=1))
    print("written", a.out)

    def row(name, r):
        if "p" in r:
            return (f"  {name:16s} p {r['p']:.2f} [{r['p_lo']:.2f}, {r['p_hi']:.2f}]"
                    f"  chi2/nu rho2 {r['chi2nu_rho2']:.2f} rho2.5 {r['chi2nu_rho25']:.2f}"
                    f" iso {r['chi2nu_iso']:.2f}  C/A {r['C_rho2']:.3g}/{r['A_rho2']:.3g}"
                    + ("  RAIL" if r["rail"] else ""))
        if "p_off" in r and isinstance(r["p_off"], list):
            return (f"  {name:16s} p(off) {r['p_off'][1]:.2f} [{r['p_off'][0]:.2f}, {r['p_off'][2]:.2f}]"
                    f"  p(no off) {r['p_nooff'][1]:.2f} [{r['p_nooff'][0]:.2f}, {r['p_nooff'][2]:.2f}]")
        return f"  {name:16s} p(off) {r['p_off']:.2f}  p(no off) {r['p_nooff']:.2f}"
    for key in ["band"] + [f"k{k:02d}" for k in BAND]:
        print(f"\n[{key}]")
        for name in ("a", "b", "c", "c_nooff", "d_l00_20", "d_l00_20_nooff", "d_l20_60",
                     "d_l20_60_nooff", "g", "g_nooff", "t", "e_A4", "e_A5"):
            print(row(name, res[key][name]))
        for st in res[key]["h"]:
            print(f"  h +{st['swapped_to_fig4']:7s}      p(off) {st['p_off']:.2f}  p(no off) {st['p_nooff']:.2f}"
                  f"  rings inner/outer {st['inner_ring']:.4g} / {st['outer_ring']:.4g}")
        r = res[key]["c_resid_over_halo"]
        print("  (c - halo)/halo:", " ".join(f"{v:+.2f}({e:.2f})" for v, e in zip(r["val"], r["err"])))
        print("  Poisson/scatter err:", " ".join(f"{x:.2f}" for x in res[key]["err_poisson_over_scatter"]))
        print("  halo share of c rings:", " ".join(f"{x:.2f}" for x in res[key]["halo_share_of_c"]))
    figure(out["results"], a.fig)
    print("written", a.fig)


if __name__ == "__main__":
    main()
