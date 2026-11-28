#!/usr/bin/env python3
"""Consistency check: semi-analytic injected-electron template against the GALPROP-propagated one.

Written 17 Nov 2026 (design: injected_electrons/the scope note). NOT RUN on real inputs.
Every default criterion below is PROPOSED for the authors and is not final until the authors confirm it. Confirm
before any real comparison is read, and do not change afterwards.

Inputs are two PSF-folded counts cubes on our grid, shape (n_bins, ny, nx), the form of
fermi_data/totani/processed/templates/mu_<label>_psf_counts.fits (exposure and PSF already applied):
  --a  the semi-analytic template, e.g. mu_hardic_bulge_burst_l_psf_counts.fits
  --b  the GALPROP template, e.g. mu_ie57_sa50_r12_large_psf_counts.fits
Both must be per 1e52 erg (the semi-analytic ones are, the scope note Sec. 3), so absolute ratios are meaningful.

Bins compared: only those where the GALPROP time-step test passed. Either give them (--bins 0-8), or give the
step-test json (--steptest, key members.<member>.ratio_per_bin, as ie_envelope.py steptest writes) and --member
fig6 or sa50r12, and the bins are those within the 1% step-test tolerance, counted from k00 upward without a gap.

Quantities per compared bin k (ROI pixels only):
  ratio_k   = total_b / total_a                         (absolute, reported, not a criterion)
  tv_k      = 0.5 * sum |pa - pb|, pa = a / sum(a)       (shape: fraction of counts in a different place, 0 to 1)
  r_k       = Pearson correlation of a and b over ROI pixels
Band maps (the sum of the band bins, default k04-k06 = 10-40 GeV): r_band and tv_band, the spectrum-weighted shape.
Spectrum: s_k = (total_b,k / total_b,ref) / (total_a,k / total_a,ref), ref = the band total. 1 means the same shape.

PROPOSED criteria (CRITERIA below): r_band >= 0.95, tv_band <= 0.15, |s_k - 1| <= 0.20 in every compared bin.
The 0.20 is the version-test tolerance already used for the 2D validation (paper Sec. III, 20%). The 0.95 and 0.15 have no
precedent in this project and are the authors' to set.

Usage:
  python3 compare_ie_consistency.py --a A.fits --b B.fits --steptest steptest.json --member sa50r12 \
      --counts fermi_data/totani/processed/counts_ccube_1000to1000000.fits --root <mini repo root> --out out.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# PROPOSED, not final. Confirm with the authors before any real comparison is read.
CRITERIA = {"r_band_min": 0.95, "tv_band_max": 0.15, "spec_tol": 0.20, "status": "PROPOSED"}
BAND = (4, 5, 6)           # 12.3, 20.8, 35.1 GeV centres, the paper's 10-40 GeV band (SCOPE_two_setups)
STEP_TOL = 0.01            # the fixed step-test criterion (NOTES 32f)


def passed_bins(ratio_per_bin, tol: float = STEP_TOL) -> list[int]:
    """Bins k00.. up to the first one outside tol (counted from the bottom without a gap)."""
    out = []
    for k, r in enumerate(ratio_per_bin):
        if abs(float(r) - 1.0) <= tol:
            out.append(k)
        else:
            break
    return out


def parse_bins(s: str) -> list[int]:
    out: list[int] = []
    for part in s.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out += list(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def _roi_vals(cube: np.ndarray, roi: np.ndarray, k: int) -> np.ndarray:
    v = np.asarray(cube[k], dtype=float)[roi]
    return np.where(np.isfinite(v), v, 0.0)


def _shape_metrics(x: np.ndarray, y: np.ndarray) -> dict:
    sx, sy = float(x.sum()), float(y.sum())
    if sx <= 0 or sy <= 0:
        return {"r": None, "tv": None}
    tv = 0.5 * float(np.abs(x / sx - y / sy).sum())
    if np.std(x) == 0 or np.std(y) == 0:
        return {"r": None, "tv": tv}
    return {"r": float(np.corrcoef(x, y)[0, 1]), "tv": tv}


def compare(a: np.ndarray, b: np.ndarray, roi: np.ndarray, bins: list[int], band=BAND, criteria: dict = CRITERIA) -> dict:
    """Compare cubes a (semi-analytic) and b (GALPROP) over ROI in the given bins. Returns a plain dict."""
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    if roi.shape != a.shape[1:]:
        raise ValueError(f"ROI shape {roi.shape} does not match the maps {a.shape[1:]}")
    if not bins:
        raise ValueError("no bins to compare")
    band_used = [k for k in band if k in bins]
    if len(band_used) != len(band):
        raise ValueError(f"band bins {band} are not all in the compared bins {bins}: the 10-40 GeV criterion cannot be judged")
    per = {}
    for k in bins:
        x, y = _roi_vals(a, roi, k), _roi_vals(b, roi, k)
        m = _shape_metrics(x, y)
        per[k] = {"total_a": float(x.sum()), "total_b": float(y.sum()),
                  "ratio_abs": float(y.sum() / x.sum()) if x.sum() > 0 else None, **m}
    xb = sum(_roi_vals(a, roi, k) for k in band)
    yb = sum(_roi_vals(b, roi, k) for k in band)
    band_m = _shape_metrics(xb, yb)
    ref_a = float(xb.sum())
    ref_b = float(yb.sum())
    spec = {}
    for k in bins:
        ta, tb = per[k]["total_a"], per[k]["total_b"]
        spec[k] = (tb / ref_b) / (ta / ref_a) if ta > 0 and ref_a > 0 and ref_b > 0 else None
    for k in bins:
        per[k]["spec_ratio"] = spec[k]
    bad_spec = [k for k in bins if spec[k] is None or abs(spec[k] - 1.0) > criteria["spec_tol"]]
    ok_r = band_m["r"] is not None and band_m["r"] >= criteria["r_band_min"]
    ok_tv = band_m["tv"] is not None and band_m["tv"] <= criteria["tv_band_max"]
    ok_spec = not bad_spec
    return {"criteria": dict(criteria), "bins": list(bins), "band": list(band),
            "band_shape": band_m, "per_bin": {str(k): v for k, v in per.items()},
            "band_total_ratio_abs": ref_b / ref_a if ref_a > 0 else None,
            "pass_shape_r": bool(ok_r), "pass_shape_tv": bool(ok_tv), "pass_spectrum": bool(ok_spec),
            "spectrum_failing_bins": bad_spec, "pass": bool(ok_r and ok_tv and ok_spec)}


def load_cube(path: str) -> np.ndarray:
    from astropy.io import fits
    with fits.open(path) as h:
        return np.asarray(h[0].data, dtype=float)


def load_roi(root: Path, counts: str) -> np.ndarray:
    """The pipeline's ROI (build_iem_grid_template.roi_mask on the counts cube grid), as ie_envelope.py steptest uses."""
    sys.path.insert(0, str(root / "Totani_paper_check" / "make_templates"))
    import build_iem_grid_template as bic  # noqa: E402
    _, hdr, _, _, _, _ = bic.read_counts_and_ebounds(counts)
    w = bic.WCS(hdr).celestial
    lon, lat = bic.lonlat_grids(w, hdr["NAXIS2"], hdr["NAXIS1"])
    return bic.roi_mask(lon, lat)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", required=True, help="semi-analytic PSF-folded counts cube")
    p.add_argument("--b", required=True, help="GALPROP PSF-folded counts cube")
    p.add_argument("--root", default=".", help="mini repo root (for the ROI)")
    p.add_argument("--counts", default="fermi_data/totani/processed/counts_ccube_1000to1000000.fits")
    p.add_argument("--bins", default=None, help="e.g. 0-8 (overrides --steptest)")
    p.add_argument("--steptest", default=None, help="steptest.json from ie_envelope.py steptest")
    p.add_argument("--member", choices=("fig6", "sa50r12"), default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.bins:
        bins = parse_bins(a.bins)
    elif a.steptest and a.member:
        d = json.loads(Path(a.steptest).read_text())
        bins = passed_bins(d["members"][a.member]["ratio_per_bin"])
    else:
        p.error("give --bins, or --steptest with --member")
    root = Path(a.root).resolve()
    roi = load_roi(root, str(root / a.counts) if not Path(a.counts).is_absolute() else a.counts)
    res = compare(load_cube(a.a), load_cube(a.b), roi, bins)
    res["inputs"] = {"a": a.a, "b": a.b, "member": a.member, "bins_source": "--bins" if a.bins else a.steptest}
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: res[k] for k in ("bins", "band_shape", "pass_shape_r", "pass_shape_tv", "pass_spectrum", "pass")}, indent=2))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
