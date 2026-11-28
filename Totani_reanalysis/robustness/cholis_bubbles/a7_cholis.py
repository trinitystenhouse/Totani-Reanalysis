#!/usr/bin/env python3
r"""
A7: compare our fits with Cholis, Hu & Zhong (2026), arXiv:2610.10695 (the scope note).

Their observable: the halo-like template (gNFW rho^2, r_s = 20 kpc, R_0 = 8.5 kpc) is fitted
separately in each ROI of their Table II, and the fitted normalisation in a high-latitude ROI
is compared with the one from the ROIs that include lower latitudes. A single rho^2 halo gives
the same normalisation everywhere, so "brighter than a dark matter signal by F" is the ratio
of fitted template coefficients. Our pole-normalised coefficients are the same quantity.

ROIs (theirs, |l| <= 60 unless stated): a 2-60, b 10-30, c 10-60, d 20-60, e 30-60 in |b|;
f 2-10, g 10-20, h 20-30 in |b| with |l| <= 30. We have fits for c (fig6), d and e (A2 band
fits) and the |b| 10-20, |l| <= 60 band (ours, not their g). Ratios are to c, and to 10-20.

Sources of our coefficients
  A2  independent band fits (every foreground refitted per band), the closest analogue of
      their method. Chains are on the cluster only, so samples are drawn from split-normal
      approximations to the stored 16/50/84 percentiles (A2_band_spectra.json), independently
      per band. The bands are separate fits, so independent sampling is the right definition.
  A1  split halo at |b| = 20, 40 with shared foregrounds. ROI X is summarised by the
  A5  intensity-weighted mean piece coefficient, c_X = sum_p c_p W_p(X) / sum_p W_p(X), with
      W_p(X) the fig6 rho^2 intensity summed over the pixels of piece p inside X (solid-angle
      weighted, no mask). Pieces from the same posterior sample (joint), bins paired by index.
      A1 and A5 edges give ROI d but not e.

Validation (scope Sec. 2, fixed 2026-10-21):
  v1  our l.o.s. integral with their halo parameters reproduces their expected per-sr ratios
      (a/b 1.0, a/c 1.5, a/d 2.0, a/e 2.6, f/g 1.6, f/h 2.3 for gamma = 1, f/g 2.0, f/h 3.2 for
      gamma = 1.25) within 0.1
  v2  on the A1 and A5 Asimov chains (k04-k06) c_d / c_c is within 1 sigma of 1
v1 fails on f/g and f/h (no geometry reproduces them). By the scope deviation of 2026-10-21 the
data ratios are gated on the a-e subset of v1 and on v2. The script stops if either fails.

Statistical errors only, template-level, within the fig6 foreground model.

Usage (from Totani_reanalysis/):
    python3 robustness/cholis_bubbles/a7_cholis.py
Writes robustness/cholis_bubbles/A7_cholis.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import integrate, stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "common"))  # shared code
import a5b_shape  # noqa: E402
import make_split_halo_templates as msh  # noqa: E402
import split_halo_report as shr  # noqa: E402

RUNS = a5b_shape.RUNS
DNDE = msh.TDIR / f"{msh.RHO2}_dnde.fits"
A2_JSON = HERE.parent / "latitude_bands" / "A2_band_spectra.json"
OUT = HERE / "A7_cholis.json"

# Their Table II: (|b| lo, |b| hi, |l| max)
ROIS = {"a": (2, 60, 60), "b": (10, 30, 60), "c": (10, 60, 60), "d": (20, 60, 60),
        "e": (30, 60, 60), "f": (2, 10, 30), "g": (10, 20, 30), "h": (20, 30, 30),
        "ours10_20": (10, 20, 60)}
# Their expected per-sr ratios for a rho^2 template (Sec. IV A text and footnote, Sec. IV B)
EXPECTED = {1.0: {("a", "b"): 1.0, ("a", "c"): 1.5, ("a", "d"): 2.0, ("a", "e"): 2.6,
                  ("f", "g"): 1.6, ("f", "h"): 2.3},
            1.25: {("f", "g"): 2.0, ("f", "h"): 3.2}}
THEIR_HALO = {"rs": 20.0, "R0": 8.5}
OUR_HALO = {"rs": 21.0, "R0": 8.0}  # fig6 template rs21_R08 (plot_angular_profile_vs_models.RS, R0)
TOL_GEOM = 0.1
BANDS = {"2-10": (1, 2, 3), "10-40": (4, 5, 6)}
A2_ROI = {"c": "full", "d": "lat20_60", "e": "lat30_60", "ours10_20": "lat10_20"}
SPLITS = {"A1": ("r2_split", "absb", [0, 20, 40, 90.1], None),
          "A5": ("r2_lonlat", "absb_absl", [0, 20, 90.1], [0, 20, 40, 180.1])}

# Their numbers, as read from the arXiv v1 TeX source (main_v2.tex, 7 Oct 2026)
THEIR_CLAIMS = {
    "d_over_ref_7param": {"value": 2, "where": "Sec. IV B, Fig. 6 (fig:HLE_120x120_WO_ResMaps)",
                          "scheme": "7-param: gas, ICS, iso, Su et al. flat bubbles, Loop I bright + dim, HLE; "
                                    "SL Z6 R30 T150 C2; 4FGL-DR4 mask",
                          "reference": "ROIs a-c, 'roughly compatible' with a rho^2 signal", "energy": "not stated"},
    "e_over_ref_7param": {"value": 5, "where": "same", "scheme": "same", "reference": "same", "energy": "not stated"},
    "e_over_ref_6param": {"value": "up to 5", "where": "Sec. IV B, Fig. 7", "scheme": "6-param, single Loop I template"},
    "e_over_ab_8param_2_10GeV": {"value": 7, "where": "Sec. IV A, Fig. 5 (fig:HLE_120x120_WITH_ResMaps)",
                                 "scheme": "8-param: Totani Pos/Neg Res instead of bubbles; SL Z6 R30 T150 C2",
                                 "reference": "ROIs a or b", "energy": "2-10 GeV, 'even greater at lower energies'"},
    "h_over_fg_7param": {"value": 3, "where": "Sec. IV B, Fig. 9", "scheme": "7-param, 100 diffuse models, |l| <= 30",
                         "reference": "ROIs f and g"},
    "halo_after_new_bubbles": {"value": "suppressed by >= 2 at 20 GeV, ~0 below 2 GeV and above 100 GeV; "
                                        "2 Delta lnL ~ 120 for adding it back",
                               "where": "Sec. V B, Fig. 15", "scheme": "edges E + Cocoons, SL Z6 R20 T100000 C5"},
}


def los(psi_deg, gamma=1.0, rs=20.0, R0=8.5, smax=400.0):
    """Line-of-sight integral of rho^2 for a gNFW profile, arbitrary units."""
    def rho2(s, cpsi):
        r = np.sqrt(R0 ** 2 + s ** 2 - 2.0 * R0 * s * cpsi)
        x = r / rs
        return (x ** -gamma * (1.0 + x) ** (gamma - 3.0)) ** 2
    out = []
    for p in np.atleast_1d(psi_deg):
        c = np.cos(np.radians(p))
        out.append(integrate.quad(rho2, 0.0, smax, args=(c,), points=[R0 * c], limit=400)[0])
    return np.array(out)


def roi_mask(roi, absb, absl):
    blo, bhi, lmax = ROIS[roi]
    return (absb >= blo) & (absb <= bhi) & (absl <= lmax)


def analytic_means(gamma, rs, R0, step=0.05):
    """Solid-angle mean of the l.o.s. integral over each ROI (no mask)."""
    psi_grid = np.concatenate([np.linspace(1.5, 10, 60), np.linspace(10.2, 90, 160)])
    lj = np.log(los(psi_grid, gamma, rs, R0))
    c = np.arange(-60 + step / 2, 60, step)
    l, b = np.meshgrid(c, c)
    psi = np.degrees(np.arccos(np.cos(np.radians(l)) * np.cos(np.radians(b))))
    J = np.exp(np.interp(psi, psi_grid, lj))
    w = np.cos(np.radians(b))
    absb, absl = np.abs(b), np.abs(l)
    return {r: float((J * w)[roi_mask(r, absb, absl)].sum() / w[roi_mask(r, absb, absl)].sum()) for r in ROIS}


def geometry_check():
    """v1. "pass" is the criterion as fixed. "pass_a_e" gates the data ratios (scope deviation of
    2026-10-21: their f-h expectations are not reproduced by any geometry, and only a-e is used)."""
    res = {"tolerance": TOL_GEOM, "their_halo": THEIR_HALO, "ratios": {}}
    ok, ok_ae = True, True
    for gamma, exp in EXPECTED.items():
        m = analytic_means(gamma, **THEIR_HALO)
        for (num, den), want in exp.items():
            got = m[num] / m[den]
            good = abs(got - want) <= TOL_GEOM
            ok &= good
            if num in "abcde":
                ok_ae &= good
            res["ratios"][f"g{gamma}_{num}/{den}"] = {"got": round(got, 3), "published": want, "ok": bool(good)}
    res["pass"] = bool(ok)
    res["pass_a_e"] = bool(ok_ae)
    res["deviation"] = ("v1 fails on f/g and f/h. Data ratios gated on the a-e subset only, decided by "
                        "the authors 2026-10-21 (the scope note, Deviation)")
    return res


def template_sky():
    """fig6 rho^2 intensity (one plane, the map is separable in energy), |b|, |l|, solid-angle weight."""
    I = np.asarray(fits.getdata(DNDE)[0], float)
    w = WCS(fits.getheader(msh.COUNTS)).celestial
    co = msh.sky_coords(w, *I.shape)
    return I, co, np.cos(np.radians(co["b"]))


def template_ratios(I, co, wsa):
    m = {r: float((I * wsa)[roi_mask(r, co["absb"], co["absl"])].sum() / wsa[roi_mask(r, co["absb"], co["absl"])].sum())
         for r in ROIS}
    return {f"{n}/{d}": round(m[n] / m[d], 3) for exp in EXPECTED.values() for (n, d) in exp} | \
           {"c/d": round(m["c"] / m["d"], 3), "c/e": round(m["c"] / m["e"], 3)}


def piece_weights(split, I, co, wsa):
    """W[p, X]: rho^2 intensity of piece p summed over ROI X (solid-angle weighted)."""
    _, var, edges, edges_l = SPLITS[split]
    specs = msh.piece_specs(var, edges, edges_l)
    rois = ["c", "d", "ours10_20"]
    W = np.array([[float((I * wsa)[msh.piece_mask(s, co) & roi_mask(r, co["absb"], co["absl"])].sum())
                   for r in rois] for s in specs])
    return [s["tag"] for s in specs], rois, W


def effective(run: Path, ks, tags, W, rois):
    """Joint samples of c_X for each ROI, summed over ks (bins paired by index)."""
    bins = [a5b_shape.load_clean(run, k) for k in ks]
    if any(b is None for b in bins):
        return None
    S = [shr.piece_samples(b, tags) for b in bins]
    m = min(len(s) for s in S)
    tot = sum(s[:m] for s in S)
    return {r: tot @ W[:, j] / W[:, j].sum() for j, r in enumerate(rois)}


def closure_check(I, co, wsa):
    res, ok = {}, True
    for split, (prefix, *_ ) in SPLITS.items():
        tags, rois, W = piece_weights(split, I, co, wsa)
        for k in (4, 5, 6):
            c = effective(RUNS / f"{prefix}_asimov", (k,), tags, W, rois)
            r = shr.pct(c["d"] / c["c"])
            good = r[0] <= 1.0 <= r[2]
            ok &= good
            res[f"{split}_k{k:02d}"] = {"d/c": [round(v, 4) for v in r], "ok": bool(good)}
    res["pass"] = bool(ok)
    return res


def split_normal(p16, p50, p84, n, rng):
    """Draws whose 16/50/84 percentiles are the given ones (16/84 sit at z = -+0.9945)."""
    z = rng.standard_normal(n) / stats.norm.ppf(0.84)
    return p50 + np.where(z > 0, z * (p84 - p50), z * (p50 - p16))


def a2_ratios(n, seed):
    d = json.loads(A2_JSON.read_text())
    rng = np.random.default_rng(seed)
    nb = len(d["full"])
    samp = {roi: [split_normal(e["p16"], e["p50"], e["p84"], n, rng) for e in d[key]]
            for roi, key in A2_ROI.items()}
    out = {"per_bin": {}, "band": {}}
    for k in range(nb):
        out["per_bin"][f"k{k:02d}"] = {"E_GeV": round(d["full"][k]["E"], 2)} | {
            f"{x}/{ref}": shr.pct(samp[x][k] / samp[ref][k])
            for ref in ("c", "ours10_20") for x in ("d", "e", "c") if x != ref}
    for band, ks in BANDS.items():
        tot = {roi: sum(samp[roi][k] for k in ks) for roi in samp}
        out["band"][band] = {f"{x}/{ref}": shr.pct(tot[x] / tot[ref])
                             for ref in ("c", "ours10_20") for x in ("d", "e", "c") if x != ref}
    return out


def split_ratios(I, co, wsa):
    out = {}
    for split, (prefix, *_ ) in SPLITS.items():
        tags, rois, W = piece_weights(split, I, co, wsa)
        run = RUNS / f"{prefix}_data"
        r = {"weights": {t: dict(zip(rois, map(float, W[i]))) for i, t in enumerate(tags)},
             "per_bin": {}, "band": {}}
        for k in range(13):
            c = effective(run, (k,), tags, W, rois)
            if c is not None:
                r["per_bin"][f"k{k:02d}"] = {"d/c": shr.pct(c["d"] / c["c"]),
                                             "d/ours10_20": shr.pct(c["d"] / c["ours10_20"])}
        for band, ks in BANDS.items():
            c = effective(run, ks, tags, W, rois)
            r["band"][band] = {"d/c": shr.pct(c["d"] / c["c"]),
                               "d/ours10_20": shr.pct(c["d"] / c["ours10_20"])}
        out[split] = r
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20000, help="split-normal draws per A2 band and bin")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    geom = geometry_check()
    print("v1 geometry:", "PASS" if geom["pass"] else "FAIL", "| a-e subset:", "PASS" if geom["pass_a_e"] else "FAIL")
    for key, v in geom["ratios"].items():
        print(f"   {key:12s} got {v['got']:.3f}  published {v['published']}")
    I, co, wsa = template_sky()
    clos = closure_check(I, co, wsa)
    print("v2 closure:", "PASS" if clos["pass"] else "FAIL")
    for key, v in clos.items():
        if key != "pass":
            print(f"   {key}  d/c {v['d/c']}")
    if not (geom["pass_a_e"] and clos["pass"]):
        print("validation failed, data ratios not computed")
        return 1

    res = {"scope": "the scope note", "paper": "arXiv:2610.10695v1",
           "validation": {"v1_geometry": geom, "v2_closure": clos},
           "our_template_ratios": {"halo": OUR_HALO, "ratios": template_ratios(I, co, wsa)},
           "their_claims": THEIR_CLAIMS,
           "A2": a2_ratios(a.n, a.seed), **split_ratios(I, co, wsa),
           "notes": "Ratios of fitted rho^2 coefficients (16/50/84). A2 from split-normal draws on the "
                    "stored percentiles, independent per band. A1/A5 joint, intensity-weighted mean piece "
                    "coefficient in each ROI. Statistical only, template-level, fig6 foreground model."}
    a.out.write_text(json.dumps(res, indent=1))
    for band in BANDS:
        print(f"{band} GeV  A2 d/c {res['A2']['band'][band]['d/c']}  e/c {res['A2']['band'][band]['e/c']}"
              f"  A1 d/c {res['A1']['band'][band]['d/c']}  A5 d/c {res['A5']['band'][band]['d/c']}")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
