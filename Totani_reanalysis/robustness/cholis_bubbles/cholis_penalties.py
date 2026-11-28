#!/usr/bin/env python3
r"""
Penalty terms of Cholis, Hu & Zhong (2026), Eq. 5, turned into per-bin linear Gaussian priors on
our fit coefficients (cholis_bubbles/the scope note, Sec. 3).

A penalised component with template mu (counts per pixel per bin, coefficient 1) has, in bin k,
a reference intensity I_ref,k (photon flux per sr) = plateau of mu / (exposure x pixel solid angle).
For flat-intensity templates (isotropic, Flat Bubbles) the plateau is the median over the pixels of
ROI c where the template exceeds half its ROI maximum, and it is the same value everywhere inside
the outline. A measured band intensity I_k +- (s_lo, s_hi) then becomes a penalty on the coefficient
centred on I_k / I_ref,k with widths s_lo / I_ref,k and s_hi / I_ref,k:
    ln L += -1/2 ((f - c0) / s)^2,  s = s_hi above c0, s_lo below
which is their chi^2 term (-2 ln L = ... + chi^2).

Measured bands -> our bins: within each measured band dN/dE is taken as E^-2 (flat E^2 dN/dE), so
the part of band i inside our bin [a, b] is w_i = (1/a' - 1/b') / (1/Emin_i - 1/Emax_i) over the
overlap [a', b']. A bin gets a penalty only if the measured bands cover it completely. Systematic
band edges (Bubbles) are summed linearly over bands (correlated), statistical errors in quadrature.

Inputs: data/cholis_penalties.yaml (transcribed tables with provenance).
Output: a component_priors JSON for run_mcmc.py, {label: {"linear_by_bin": {"k": [c0, s_lo, s_hi]}}},
plus a report of I_ref and the measured values per bin.

Usage:
  python3 cholis_penalties.py --iso iso --bubbles cholis_flatE_psf --out C3D_penalties_public.json
  (labels are template labels: mu_<label>_counts.fits in --templates-dir; for a _psf label the
   plateau is read from the non-PSF file, the coefficient multiplies either)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from astropy.io import fits

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "common"))
import a8_cholis_templates as a8  # noqa: E402

YAML = HERE.parents[1] / "data" / "cholis_penalties.yaml"


def load_tables(path: Path = YAML) -> dict:
    d = yaml.safe_load(path.read_text())
    out = {}
    rows = np.array(d["bubbles"]["rows"], float)
    E, lo, hi, F, Fmin, Fmax, dstat = rows.T
    k = 1e-7 * (1.0 / lo - 1.0 / hi)  # E^2 dN/dE flat in band -> band photon flux, per unit E2F
    out["bubbles"] = {"emin": lo, "emax": hi, "I": F * k, "sys_lo": (F - Fmin) * k, "sys_hi": (Fmax - F) * k,
                      "stat_lo": dstat * k, "stat_hi": dstat * k}
    rows = np.array(d["isotropic"]["rows"], float)
    lo, hi, I, elo, ehi = rows.T
    z = np.zeros_like(I)
    out["isotropic"] = {"emin": lo, "emax": hi, "I": I, "sys_lo": z, "sys_hi": z, "stat_lo": elo, "stat_hi": ehi}
    return out


def to_bin(t: dict, a: float, b: float):
    """(I, s_lo, s_hi) in our bin [a, b] GeV, or None if the bands do not cover it."""
    lo, hi = t["emin"], t["emax"]
    if a < lo.min() * (1 - 1e-9) or b > hi.max() * (1 + 1e-9):
        return None
    # bands must be contiguous over [a, b]
    inside = (hi > a) & (lo < b)
    idx = np.flatnonzero(inside)
    if not np.allclose(hi[idx][:-1], lo[idx][1:], rtol=1e-6):
        return None
    oa, ob = np.maximum(lo[idx], a), np.minimum(hi[idx], b)
    w = (1.0 / oa - 1.0 / ob) / (1.0 / lo[idx] - 1.0 / hi[idx])
    I = float((w * t["I"][idx]).sum())
    sys_lo, sys_hi = float((w * t["sys_lo"][idx]).sum()), float((w * t["sys_hi"][idx]).sum())
    st_lo = float(np.sqrt(((w * t["stat_lo"][idx]) ** 2).sum()))
    st_hi = float(np.sqrt(((w * t["stat_hi"][idx]) ** 2).sum()))
    return I, float(np.hypot(sys_lo, st_lo)), float(np.hypot(sys_hi, st_hi))


def plateau(label: str, tdir: Path) -> np.ndarray:
    """Per-bin plateau intensity (photon flux per sr) of mu_<label>_counts.fits at coefficient 1."""
    base = label[:-4] if label.endswith("_psf") else label
    mu = fits.getdata(tdir / f"mu_{base}_counts.fits").astype(float)
    w, ny, nx, emin, emax, hdr = a8.our_grid()
    fac = a8.counts_factor(w, ny, nx, hdr, emin, emax)
    l, b = a8.lonlat(w, ny, nx)
    roi = (np.abs(l) <= 60) & (np.abs(b) <= 60) & (np.abs(b) >= 10)
    out = np.zeros(len(emin))
    for k in range(len(emin)):
        I = mu[k] / fac[k]
        sel = roi & (I > 0.5 * I[roi].max())
        out[k] = float(np.median(I[sel]))
        spread = float(np.percentile(I[sel], 90) / np.percentile(I[sel], 10) - 1)
        if spread > 0.02:
            raise ValueError(f"{base} bin {k}: not flat inside its support (90/10 ratio - 1 = {spread:.3f})")
    return out


def build(labels: dict, tdir: Path) -> dict:
    """labels: {'isotropic': label or None, 'bubbles': label or None}."""
    tabs = load_tables()
    w, ny, nx, emin, emax, hdr = a8.our_grid()
    priors, report = {}, {}
    for comp, lab in labels.items():
        if not lab:
            continue
        Iref = plateau(lab, tdir)
        rows, rep = {}, []
        for k in range(len(emin)):
            m = to_bin(tabs[comp], float(emin[k]), float(emax[k]))
            rep.append({"k": k, "E_GeV": [float(emin[k]), float(emax[k])], "I_ref": float(Iref[k]),
                        "measured": None if m is None else list(m)})
            if m is None:
                continue
            I, slo, shi = m
            rows[str(k)] = [I / Iref[k], slo / Iref[k], shi / Iref[k]]
            rep[-1]["prior_f"] = rows[str(k)]
        priors[lab] = {"linear_by_bin": rows}
        report[comp] = {"label": lab, "bins": rep}
    report["loop_i"] = "no penalty: width not given in their paper (see data/cholis_penalties.yaml)"
    return {"component_priors": priors, "report": report, "yaml": str(YAML.name)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iso", default="iso")
    ap.add_argument("--bubbles", default=None, help="label of the Flat Bubbles template")
    ap.add_argument("--templates-dir", type=Path, default=a8.TDIR)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    res = build({"isotropic": a.iso, "bubbles": a.bubbles}, a.templates_dir)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    for comp in ("isotropic", "bubbles"):
        if comp in res["report"]:
            for r in res["report"][comp]["bins"]:
                print(comp, r["k"], [round(x, 2) for x in r["E_GeV"]], f"{r['I_ref']:.3e}",
                      r.get("prior_f") and [f"{x:.3g}" for x in r["prior_f"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
