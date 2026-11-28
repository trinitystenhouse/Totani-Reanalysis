#!/usr/bin/env python3
r"""
Test A5b, follow-up on the shape of the halo excess (the scope note).

Subcommands, each writing its own key of A5b_shape.json (read, update, write back):

  sphericity  Task 1. The formal sphericity test of the scope note Sec. 5.
  loop        Task 3a. Loop I posterior limits in counts, and the published no-Loop-I variant.
  bubbles     Task 3b. Overlap of each A5 / N-S piece with the bubble masks, posterior correlations.
  map         robustness/longitude_split/figures/split_halo_map.pdf, every piece coloured by its 10-40 GeV coefficient.
  weights     Prints the halo-weighted psi distribution summary of every A4 / A5 / N-S piece.

Sphericity test
  For every A4 shell and A5 piece, w_j(psi) is the halo-weighted psi histogram (1 deg bins)
  of the UN-folded parent rho^2 template at k05, inside the ROI (10 <= |b| <= 60, |l| <= 60)
  and the edep mask. A spherical emissivity relative to rho^2, c(psi) = c0 (psi / 30 deg)^s,
  predicts for piece j
      P_j = c0 * sum_psi w_j(psi) (psi / 30)^s / sum_psi w_j(psi).
  (c0, s) is fitted to the four A4 shells, sample by sample: for each posterior sample of the
  A4 band-summed coefficients (joint definition, samples paired across bins by index) the
  chi^2 against the A4 posterior covariance is minimised (s on a 0.002 grid, c0 analytic).
  The spread of the fitted (c0, s) over samples is the propagated error.
  Then D_j = O_j - P_j for the six A5 pieces, O from the A5 chains (joint), and
      chi^2_A5   = D^T C_A5^-1 D            (the scope definition, A5 posterior covariance)
      chi^2_tot  = D^T (C_A5 + C_P)^-1 D    (adds the prediction covariance from A4)
  with D the median difference. A4 and A5 are fits to the same photons, so their errors are
  positively correlated and adding C_P in quadrature overstates the error: chi^2_tot is the
  conservative number, chi^2_A5 the optimistic one. dof = 6 (nothing is fitted to A5).
  p-values are statistical only, template-level, within the fig6 foreground model.

Usage (from Totani_reanalysis/)
  python3 robustness/common/a5b_shape.py sphericity --runs <dir holding r2_psi_* and r2_lonlat_*>
"""
from __future__ import annotations

import argparse
import json
import sys
import os
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_split_halo_templates as msh  # noqa: E402
import split_halo_report as shr  # noqa: E402

OUT_JSON = HERE.parent / "longitude_split" / "A5b_shape.json"
RUNS = Path(os.environ.get("HALO_LOCAL_DATA") or HERE.parents[2].parent / "local_data") / "r2cache"  # local copy of Totani_reanalysis/mcmc/pixelwise_r2 on the cluster
K_WEIGHT = 5
TRUTH_10_40 = (0.35339, 0.39684, 0.30031)  # fig6 halo f_ml k04-k06
PSI_BINS = np.arange(0.0, 181.0, 1.0)
PSI_REF = 30.0
S_GRID = np.arange(-4.0, 4.0 + 1e-9, 0.002)
SPLITS = {
    "A4": ("psi", [0, 20, 30, 45, 180.1], None),
    "A5": ("absb_absl", [0, 20, 90.1], [0, 20, 40, 180.1]),
    "NS": ("b_absl_ns", [0, 20, 90.1], [0, 20, 180.1]),
}
BANDS = {"10-40": (4, 5, 6), "2-10": (1, 2, 3), "k04": (4,), "k05": (5,), "k06": (6,)}
NOTE = ("statistical errors only, template-level, within the fig6 foreground model; "
        "p-values are not significances of a physical effect")


# ---------------------------------------------------------------- weights

def roi_and_coords(k: int = K_WEIGHT):
    w = WCS(fits.getheader(msh.COUNTS)).celestial
    parent = np.asarray(fits.getdata(msh.TDIR / f"mu_{msh.RHO2}_counts.fits")[k], float)
    coords = msh.sky_coords(w, *parent.shape)
    keep = fits.getdata(msh.MASK)[k].astype(bool)
    roi = keep & (coords["absb"] >= 10.0) & (coords["absb"] <= 60.0) & (coords["absl"] <= 60.0)
    return parent, coords, roi


def psi_weights(split: str, parent=None, coords=None, roi=None) -> dict[str, np.ndarray]:
    """Halo-weighted psi histogram (1 deg bins) of each piece, un-folded parent, in ROI."""
    if parent is None:
        parent, coords, roi = roi_and_coords()
    out = {}
    for spec in msh.piece_specs(*SPLITS[split]):
        m = roi & msh.piece_mask(spec, coords)
        out[spec["tag"]] = np.histogram(coords["psi"][m], bins=PSI_BINS, weights=parent[m])[0]
    return out


def shape_factor(w: np.ndarray, s) -> np.ndarray:
    """sum w (psi/30)^s / sum w, for scalar or array s (returns shape of s)."""
    psi = 0.5 * (PSI_BINS[:-1] + PSI_BINS[1:])
    nz = w > 0
    x = np.log(psi[nz] / PSI_REF)
    s = np.atleast_1d(np.asarray(s, float))
    return (np.exp(np.outer(s, x)) @ w[nz]) / w[nz].sum()


# ---------------------------------------------------------------- chains

LP_JUNK = 1e4  # a saved step is junk if any walker sits this far below the best logprob


def load_clean(run: Path, k: int):
    """shr.load_bin, with the leading saved steps that hold stranded walkers removed.
    The saved chains start with ~20 steps (about 2.5% of the samples) in which some walkers
    still sit near loop coefficients of 1e-3 (the init jitter), where the loop templates
    predict ~1e13 counts and logprob is ~-1e13. Medians barely move (< 0.03 sigma) but sample
    standard deviations are inflated by up to 2.3x, so every covariance here is taken after
    dropping all steps up to the last junk step."""
    b = shr.load_bin(run, k)
    if b is None:
        return None
    d = np.load(run / f"mcmc_results_k{k:02d}.npz", allow_pickle=True)
    ch, lp = np.asarray(d["chain"], float), np.asarray(d["logprob"], float)
    bad = np.where((lp < lp.max() - LP_JUNK).any(axis=1))[0]
    first = int(bad[-1]) + 1 if len(bad) else 0
    b["chain"] = ch[first:].reshape(-1, ch.shape[-1])
    b["dropped_steps"] = first
    return b


def band_samples(run: Path, ks, tags=None):
    """Joint band-summed piece samples (pieces from the same sample, bins paired by index)."""
    bins = [load_clean(run, k) for k in ks]
    if any(b is None for b in bins):
        return None, None
    tags = tags or shr.piece_tags(bins[0]["labels"])
    S = [shr.piece_samples(b, tags) for b in bins]
    m = min(len(s) for s in S)
    return tags, sum(s[:m] for s in S)


def fit_power_law(C: np.ndarray, G: np.ndarray, cov: np.ndarray):
    """Per sample, minimise (C - c0 g(s))^T cov^-1 (C - c0 g(s)) over (c0, s).
    C (n, 4) samples, G (len(S_GRID), 4) shape factors. Returns c0, s, chi2_min arrays."""
    W = np.linalg.inv(cov)
    gWg = np.einsum("si,ij,sj->s", G, W, G)          # (ns,)
    CWg = C @ W @ G.T                                 # (n, ns)
    CWC = np.einsum("ni,ij,nj->n", C, W, C)           # (n,)
    chi2 = CWC[:, None] - CWg ** 2 / gWg[None, :]
    j = np.argmin(chi2, axis=1)
    idx = np.arange(len(C))
    return CWg[idx, j] / gWg[j], S_GRID[j], chi2[idx, j]


def sphericity_band(a4: Path, a5: Path, ks, w4, w5):
    t4, C4 = band_samples(a4, ks, list(w4))
    t5, C5 = band_samples(a5, ks, list(w5))
    if C4 is None or C5 is None:
        return None
    G4 = np.stack([shape_factor(w4[t], S_GRID) for t in t4], axis=1)
    cov4 = np.cov(C4, rowvar=False)
    c0, s, chi2_4 = fit_power_law(C4, G4, cov4)
    # the fit to the A4 posterior medians, for the A4 goodness of fit
    c0m, sm, chi2m = fit_power_law(np.median(C4, axis=0)[None], G4, cov4)
    m = min(len(C4), len(C5))
    H5 = np.stack([shape_factor(w5[t], s[:m]) for t in t5], axis=1)   # (m, 6)
    P = c0[:m, None] * H5
    O = C5[:m]
    D = np.median(O, axis=0) - np.median(P, axis=0)
    covO, covP = np.cov(O, rowvar=False), np.cov(P, rowvar=False)
    sigO, sigP = np.sqrt(np.diag(covO)), np.sqrt(np.diag(covP))
    chi2_a5 = float(D @ np.linalg.solve(covO, D))
    chi2_tot = float(D @ np.linalg.solve(covO + covP, D))
    dof = len(t5)
    # shape only: a free common scale a on the prediction, fitted to A5 (dof - 1)
    shape = {}
    Om, Pm = np.median(O, axis=0), np.median(P, axis=0)
    for name, cov in (("a5_cov", covO), ("total_cov", covO + covP)):
        Wi = np.linalg.inv(cov)
        a_hat = float(Pm @ Wi @ Om / (Pm @ Wi @ Pm))
        r = Om - a_hat * Pm
        c2 = float(r @ Wi @ r)
        shape[name] = {"scale": a_hat, "chi2": c2, "dof": dof - 1, "p": float(stats.chi2.sf(c2, dof - 1)),
                       "pulls": {t: float(r[j] / np.sqrt(cov[j, j])) for j, t in enumerate(t5)}}
    pieces = {}
    for j, t in enumerate(t5):
        pieces[t] = {"observed": shr.pct(O[:, j]), "predicted": shr.pct(P[:, j]),
                     "diff": float(D[j]), "sigma_obs": float(sigO[j]), "sigma_pred": float(sigP[j]),
                     "pull_obs_only": float(D[j] / sigO[j]),
                     "pull_total": float(D[j] / np.hypot(sigO[j], sigP[j])),
                     "obs_over_pred": shr.pct(O[:, j] / P[:, j])}
    return {
        "bins": list(ks), "n_samples": int(m),
        "power_law": {"c0": shr.pct(c0), "s": shr.pct(s), "rho_c0_s": float(np.corrcoef(c0, s)[0, 1]),
                      "fit_to_medians": {"c0": float(c0m[0]), "s": float(sm[0]),
                                         "chi2": float(chi2m[0]), "dof": len(t4) - 2,
                                         "p": float(stats.chi2.sf(chi2m[0], len(t4) - 2))},
                      "s_on_grid_edge": float(np.mean((s <= S_GRID[0]) | (s >= S_GRID[-1])))},
        "a4_shells": {t: {"observed": shr.pct(C4[:, i]),
                          "fit_at_median": float(c0m[0] * shape_factor(w4[t], sm[0])[0])}
                      for i, t in enumerate(t4)},
        "pieces": pieces,
        "shape_only": shape,
        "chi2_a5_cov": chi2_a5, "chi2_total_cov": chi2_tot, "dof": dof,
        "p_a5_cov": float(stats.chi2.sf(chi2_a5, dof)), "p_total_cov": float(stats.chi2.sf(chi2_tot, dof)),
        "sigma_equiv_a5_cov": float(stats.norm.isf(0.5 * stats.chi2.sf(chi2_a5, dof))),
        "sigma_equiv_total_cov": float(stats.norm.isf(0.5 * stats.chi2.sf(chi2_tot, dof))),
    }


def sphericity(runs: Path, which: str, bands) -> dict:
    parent, coords, roi = roi_and_coords()
    w4 = psi_weights("A4", parent, coords, roi)
    w5 = psi_weights("A5", parent, coords, roi)
    a4, a5 = runs / f"r2_psi_{which}", runs / f"r2_lonlat_{which}"
    out = {"a4_run": str(a4), "a5_run": str(a5), "bands": {}}
    for name in bands:
        r = sphericity_band(a4, a5, BANDS[name], w4, w5)
        if r is not None:
            out["bands"][name] = r
    return out


def asimov_pass(res: dict) -> bool:
    """Scope Sec. 5: every pull within 1 sigma (both pull definitions), in every band run."""
    ok = bool(res["bands"])
    for band in res["bands"].values():
        for p in band["pieces"].values():
            ok &= abs(p["pull_obs_only"]) <= 1.0 and abs(p["pull_total"]) <= 1.0
    return bool(ok)


def print_sphericity(name, res):
    print(f"== {name}")
    for bname, b in res["bands"].items():
        pl = b["power_law"]
        print(f" {bname} GeV (bins {b['bins']}, {b['n_samples']} samples): c0 {pl['c0'][1]:.3f} "
              f"[{pl['c0'][0]:.3f}, {pl['c0'][2]:.3f}]  s {pl['s'][1]:+.2f} [{pl['s'][0]:+.2f}, {pl['s'][2]:+.2f}]  "
              f"A4 fit chi2 {pl['fit_to_medians']['chi2']:.1f}/{pl['fit_to_medians']['dof']}")
        for t, p in b["pieces"].items():
            print(f"   {t:<16s} obs {p['observed'][1]:.3f}+-{p['sigma_obs']:.3f}  pred {p['predicted'][1]:.3f}"
                  f"+-{p['sigma_pred']:.3f}  pull {p['pull_obs_only']:+.2f} (A5 cov) {p['pull_total']:+.2f} (total)")
        print(f"   chi2 {b['chi2_a5_cov']:.1f}/{b['dof']} (A5 cov, p {b['p_a5_cov']:.2g}), "
              f"{b['chi2_total_cov']:.1f}/{b['dof']} (total, p {b['p_total_cov']:.2g})")
        so = b["shape_only"]
        print("   shape only (free scale): " + ", ".join(
            f"{n} a={v['scale']:.2f} chi2 {v['chi2']:.1f}/{v['dof']} p {v['p']:.2g}" for n, v in so.items()))


# ---------------------------------------------------------------- Loop I

FIG6 = shr.FIG6
SYST = HERE.parents[1] / "figures/systematics/plots_global_systematics"  # the root the paper reads
LOOP_RUNS = {"fig6": None, "A1": "r2_split_data", "A4": "r2_psi_data", "A5": "r2_lonlat_data",
             "C_default": "r2_mask_default"}
LOOP_BINS = (3, 4, 5, 6, 7)


def roi_sum(name: str, k: int, roi) -> float:
    return float(np.asarray(fits.getdata(msh.TDIR / f"{name}.fits")[k], float)[roi].sum())


def loop_limits(runs: Path) -> dict:
    """Loop I posteriors in counts: coefficient x template summed over the ROI (edep mask),
    and as a fraction of the ROI data counts. The loop templates carry an arbitrary scale
    (~1e16 counts), so their coefficients are ~1e-13 and print as 0.000 although they are not."""
    out = {"definition": "percentiles of coefficient x sum over ROI (10<=|b|<=60, |l|<=60, edep mask) of "
                         "mu_loop{A,B}_psf_counts, junk leading steps dropped; frac = / ROI data counts",
           "runs": {}}
    counts = fits.getdata(msh.COUNTS)
    for name, sub in LOOP_RUNS.items():
        run = FIG6 if sub is None else runs / sub
        rows = {}
        for k in LOOP_BINS:
            b = load_clean(run, k)
            if b is None:
                continue
            _, coords, roi = roi_and_coords(k)
            ndata = float(np.asarray(counts[k], float)[roi].sum())
            row = {"E_GeV": b["E"], "roi_data_counts": ndata, "dropped_steps": b["dropped_steps"]}
            for lab in ("loopA_psf", "loopB_psf"):
                j = b["labels"].index(lab)
                x = b["chain"][:, j] * roi_sum(f"mu_{lab}_counts", k, roi)
                q = np.percentile(x, [2.5, 16, 50, 84, 97.5])
                row[lab[:5]] = {"counts_p2.5_16_50_84_97.5": [float(v) for v in q],
                                "frac_p50": float(q[2] / ndata), "frac_p84": float(q[3] / ndata),
                                "frac_p97.5": float(q[4] / ndata),
                                "coef_p50": float(np.median(b["chain"][:, j])),
                                "p2.5_over_p50": float(q[0] / q[2]) if q[2] > 0 else None}
            rows[f"k{k:02d}"] = row
        out["runs"][name] = rows
    return out


def no_loop_variant() -> dict:
    """Halo coefficient in the published 'no Loop I' systematic against its baseline (SYST root)."""
    def read(variant):
        f = SYST / variant / "fit_coefficients_mcmc_global_f_ml.txt"
        cols = f.read_text().splitlines()[0].lstrip("# ").split()
        a = np.loadtxt(f)
        return {int(r[0]): dict(zip(cols[1:], r[1:])) for r in a}
    base, nol = read("baseline_rho2"), read("diffuse_no_loopI")
    rows = {f"k{k:02d}": {"nfw_baseline": base[k]["nfw"], "nfw_no_loopI": nol[k]["nfw"],
                          "ratio": nol[k]["nfw"] / base[k]["nfw"],
                          "ics_baseline": base[k]["ics"], "ics_no_loopI": nol[k]["ics"],
                          "iso_baseline": base[k]["iso"], "iso_no_loopI": nol[k]["iso"]}
            for k in range(13) if k in base and k in nol}
    s4 = sum(nol[k]["nfw"] for k in (4, 5, 6)) / sum(base[k]["nfw"] for k in (4, 5, 6))
    return {"root": str(SYST.relative_to(HERE.parents[2])),
            "files": "baseline_rho2/ and diffuse_no_loopI/ fit_coefficients_mcmc_global_f_ml.txt (global fits, "
                     "f_ml, shared baseline bubbles in the no-Loop-I run)",
            "bins": rows, "ratio_10_40_sum": float(s4)}


# ---------------------------------------------------------------- bubbles

BUBBLE_MASKS = ("fb_pos_mask", "fb_neg_mask", "fb_flat_mask")
CORR_LABELS = ("fb_pos", "fb_neg", "ics_psf", "iso", "gas_psf", "loopA_psf", "loopB_psf")


def bubble_overlaps(runs: Path) -> dict:
    """Per piece: fraction of its in-ROI pixels and of its predicted halo counts (folded piece
    template at k05) inside each bubble mask, and posterior correlations with the foregrounds."""
    _, coords, roi = roi_and_coords(K_WEIGHT)
    masks = {m: fits.getdata(msh.TDIR / f"{m}.fits").astype(bool) for m in BUBBLE_MASKS}
    out = {"note": "fb_pos_mask and fb_neg_mask are the positive and negative parts of the smoothed 4.3 GeV "
                   "residual and together cover almost the whole |b|>=10 ROI. fb_flat_mask is the geometric "
                   "bubble outline (vertex polygons)", "pieces": {}, "correlations": {}}
    for split in ("A5", "NS"):
        specs = msh.piece_specs(*SPLITS[split])
        for spec in specs:
            f = msh.TDIR / f"mu_{msh.piece_label(spec['tag'])}_psf_counts.fits"
            if not f.exists():
                continue
            pix = roi & msh.piece_mask(spec, coords)
            halo = np.asarray(fits.getdata(f)[K_WEIGHT], float)
            hr = halo[roi]
            row = {"n_pix_roi": int(pix.sum())}
            for m, mk in masks.items():
                row[m] = {"pix_frac": float((pix & mk).sum() / pix.sum()),
                          "halo_frac": float(hr[mk[roi]].sum() / hr.sum())}
            out["pieces"][f"{split}:{spec['tag']}"] = row
    for name, sub in (("A5", "r2_lonlat_data"), ("A5_asimov", "r2_lonlat_asimov")):
        for k in (4, 5, 6):
            b = load_clean(runs / sub, k)
            if b is None:
                continue
            tags = shr.piece_tags(b["labels"])
            c = np.corrcoef(b["chain"], rowvar=False)
            out["correlations"][f"{name}:k{k:02d}"] = {
                t: {lab: float(c[b["labels"].index(shr.PREFIX + t + "_psf"), b["labels"].index(lab)])
                    for lab in CORR_LABELS if lab in b["labels"]} for t in tags}
    return out


# ---------------------------------------------------------------- sky map

OUT_FIG = HERE.parent / "longitude_split" / "figures" / "split_halo_map.pdf"
MAP_SPLITS = (("A1", ("absb", [0, 20, 40, 90.1], None), "r2_split_data", "A1: $|b|$ split"),
              ("A4", SPLITS["A4"], "r2_psi_data", r"A4: $\psi$ shells"),
              ("A5", SPLITS["A5"], "r2_lonlat_data", r"A5: $|b| \times |l|$"),
              ("NS", SPLITS["NS"], "r2_ns_data", "A5b: north-south"))


def piece_values(run: Path, ks=(4, 5, 6)):
    """Median of the band-summed coefficient per piece (joint, junk steps dropped)."""
    tags, C = band_samples(run, ks)
    return None if C is None else {t: float(np.median(C[:, j])) for j, t in enumerate(tags)}


def cmd_map(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    _, coords, _ = roi_and_coords(K_WEIGHT)
    ny, nx = coords["b"].shape
    w = WCS(fits.getheader(msh.COUNTS)).celestial
    l0, b0 = w.pixel_to_world_values(0, 0)
    l1, b1 = w.pixel_to_world_values(nx - 1, ny - 1)
    wrap = lambda x: (float(x) + 180.0) % 360.0 - 180.0
    extent = [wrap(l0), wrap(l1), float(b0), float(b1)]
    roi = (coords["absb"] >= 10.0) & (coords["absb"] <= 60.0) & (coords["absl"] <= 60.0)
    yy, xx = np.mgrid[:ny, :nx]
    lx_map = (np.asarray(w.pixel_to_world_values(xx, yy)[0]) + 180.0) % 360.0 - 180.0
    single = sum(TRUTH_10_40)
    vals = {name: piece_values(a.runs / run) for name, _, run, _ in MAP_SPLITS}
    allv = [v for d in vals.values() if d for v in d.values()]
    norm = Normalize(vmin=0.0, vmax=max(allv + [single]) * 1.05)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("0.93")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.4), sharex=True, sharey=True,
                             gridspec_kw={"hspace": 0.16, "wspace": 0.06})
    for ax, (name, split, run, title) in zip(axes.flat, MAP_SPLITS):
        specs = msh.piece_specs(*split)
        idx = np.full((ny, nx), -1)
        for i, spec in enumerate(specs):
            idx[msh.piece_mask(spec, coords)] = i
        img = np.full((ny, nx), np.nan)
        d = vals[name]
        if d:
            for i, spec in enumerate(specs):
                img[(idx == i) & roi] = d[spec["tag"]]
        ax.imshow(np.where(roi, img, np.nan), origin="lower", extent=extent, cmap=cmap, norm=norm,
                  interpolation="nearest", aspect="equal")
        edge = np.where(roi, idx, -1).astype(float)
        ax.contour(np.linspace(extent[0], extent[1], nx), np.linspace(extent[2], extent[3], ny), edge,
                   levels=np.arange(-0.5, len(specs)), colors="0.25", linewidths=0.6)
        for i, spec in enumerate(specs):
            m = (idx == i) & roi
            if not m.any():
                continue
            # one label per piece per hemisphere: on the l = 0 column if the piece crosses it,
            # otherwise in its l > 0 part
            if not d:
                continue
            v = d[spec["tag"]]
            for hemi in (coords["b"] > 0, coords["b"] < 0):
                mm = m & hemi
                if not mm.any():
                    continue
                col = mm & (coords["absl"] < 0.5)
                if col.any():
                    lab_l, lab_b = 0.0, float(np.median(coords["b"][col]))
                else:
                    pos = mm & (lx_map > 0)
                    lab_l, lab_b = float(np.median(lx_map[pos])), float(np.median(coords["b"][pos]))
                ax.text(lab_l, lab_b, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if norm(v) > 0.6 else "0.1")
        if not d:
            ax.text(0, 0, "fits pending", ha="center", va="center", fontsize=9, color="0.3")
        ax.set_title(title, fontsize=10)
        ax.set_xlim(60, -60)
        ax.set_ylim(-60, 60)
        ax.set_xticks([40, 20, 0, -20, -40])
        ax.set_yticks([-40, -20, 0, 20, 40])
        ax.tick_params(labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("0.6")
    for ax in axes[1]:
        ax.set_xlabel("$l$ [deg]")
    for ax in axes[:, 0]:
        ax.set_ylabel("$b$ [deg]")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axes, shrink=0.75, pad=0.03)
    cb.set_label("halo coefficient, 10-40 GeV sum (pole-normalised $\\rho^2$)", fontsize=8)
    cb.ax.axhline(single, color="0.1", lw=1.2)
    cb.ax.text(-0.15, single, "single\nhalo", transform=cb.ax.get_yaxis_transform(), va="center",
               ha="right", fontsize=7)
    cb.ax.tick_params(labelsize=8)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    if a.png:
        fig.savefig(a.png, dpi=130, bbox_inches="tight")
    print("wrote", OUT_FIG)


# ---------------------------------------------------------------- output

def update_json(key: str, value, path: Path = OUT_JSON):
    d = json.loads(path.read_text()) if path.exists() else {}
    d[key] = value
    d["note"] = NOTE
    path.write_text(json.dumps(d, indent=1))
    print("updated", path.name, "key", key)


def cmd_sphericity(a):
    res = {"definition": "the scope note Sec. 5, see a5b_shape.py docstring",
           "weights": f"un-folded rho^2 parent at k{K_WEIGHT:02d}, ROI 10<=|b|<=60 |l|<=60, edep mask, 1 deg psi bins",
           "psi_ref_deg": PSI_REF}
    asim = sphericity(a.runs, "asimov", ("10-40", "k04", "k05", "k06"))
    asim["pass"] = asimov_pass(asim)
    res["asimov_validation"] = asim
    print_sphericity("Asimov validation", asim)
    print("VALIDATION", "PASS" if asim["pass"] else "FAIL")
    if not asim["pass"] and not a.force:
        print("validation failed: data not read (scope rule)")
        res["data"] = None
    else:
        res["data"] = sphericity(a.runs, "data", ("10-40", "k04", "k05", "k06", "2-10"))
        print_sphericity("data", res["data"])
    if a.write:
        update_json("sphericity", res)


def cmd_weights(a):
    parent, coords, roi = roi_and_coords()
    tot = parent[roi].sum()
    for split in SPLITS:
        for t, w in psi_weights(split, parent, coords, roi).items():
            psi = 0.5 * (PSI_BINS[:-1] + PSI_BINS[1:])
            print(f"{split} {t:<16s} raw share {w.sum() / tot:.3f}  mean psi {np.sum(w * psi) / w.sum():.1f}")


def cmd_loop(a):
    res = {"limits": loop_limits(a.runs), "published_no_loopI": no_loop_variant()}
    for name, rows in res["limits"]["runs"].items():
        print(name, "  ".join(f"{k} A {r['loopA']['frac_p50']:.3f}/{r['loopA']['frac_p97.5']:.3f} "
                              f"B {r['loopB']['frac_p50']:.3f}/{r['loopB']['frac_p97.5']:.3f}" for k, r in rows.items()))
    nl = res["published_no_loopI"]
    print("no Loop I / baseline halo:", "  ".join(f"{k} {v['ratio']:.3f}" for k, v in nl["bins"].items()),
          f" 10-40 sum {nl['ratio_10_40_sum']:.3f}")
    if a.write:
        update_json("loop_I", res)


def cmd_bubbles(a):
    res = bubble_overlaps(a.runs)
    for t, r in res["pieces"].items():
        print(f"{t:<20s} " + "  ".join(f"{m[:-5]} pix {v['pix_frac']:.2f} halo {v['halo_frac']:.2f}"
                                      for m, v in r.items() if m != "n_pix_roi"))
    for key, rows in res["correlations"].items():
        print(key, "  ".join(f"{t}: fb_pos {v['fb_pos']:+.2f} ics {v['ics_psf']:+.2f} iso {v['iso']:+.2f}"
                            for t, v in rows.items()))
    if a.write:
        update_json("bubbles", res)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sphericity")
    p.add_argument("--runs", type=Path, default=RUNS, help="directory holding r2_psi_* and r2_lonlat_* runs")
    p.add_argument("--force", action="store_true", help="read data even if the Asimov validation fails")
    p.add_argument("--no-write", dest="write", action="store_false")
    p.set_defaults(func=cmd_sphericity)
    for name, func in (("loop", cmd_loop), ("bubbles", cmd_bubbles)):
        p = sub.add_parser(name)
        p.add_argument("--runs", type=Path, default=RUNS)
        p.add_argument("--no-write", dest="write", action="store_false")
        p.set_defaults(func=func)
    p = sub.add_parser("map")
    p.add_argument("--runs", type=Path, default=RUNS)
    p.add_argument("--png", type=Path, default=None, help="also write a PNG preview here")
    p.set_defaults(func=cmd_map)
    p = sub.add_parser("weights")
    p.set_defaults(func=cmd_weights)
    a = ap.parse_args(argv)
    a.func(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
