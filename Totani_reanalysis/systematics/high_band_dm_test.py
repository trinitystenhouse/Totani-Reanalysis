#!/usr/bin/env python3
r"""Is the 40-200 GeV halo flux consistent with the annihilation fit?

THE QUESTION
------------
The disk-cut scan shows the 40-200 GeV band carries d lnL ~ 86 (rho^2, cut 10)
with a spread of only 1.14x across the 15 GALPROP variants, tighter than the
signal band (1.41x) and far tighter than the GCE band (7.7x). Per ROI photon it
is the most informative range in the fit. So the halo template is preferred
above the signal band, robustly.

That is a statement about the TEMPLATE. It says nothing about whether the flux
up there matches an annihilation spectrum, which is the claim §IV A actually
makes. A WIMP spectrum falls steeply above the peak, so the high band is where
the dark matter interpretation is most exposed.

WHAT THIS DOES
--------------
Three fits of one PPPC normalisation to the pixelwise halo spectrum, using the
repo's own fitter so the numbers are comparable to §IV A:

  full     all 13 bins            reproduces the published mass
  band     10-40 GeV only         the peak alone, then EXTRAPOLATED upward
  low      below 40 GeV           everything the peak fit can see

and then reports, for each, the observed-minus-model pull in every 40-200 GeV
bin. If the band-only fit under-predicts the high band, the spectrum is harder
than a WIMP of that mass and the excess is not fully described by the fit.

WHAT IT CANNOT SETTLE
---------------------
The halo spectrum's error bars are statistical only. The paper's own chi2/nu is
7.5, driven by spatially coherent diffuse residuals, so a pull of a few sigma in
any single bin is not by itself evidence of anything. Read the SIGN and the
CONSISTENCY ACROSS CHANNELS, not the absolute chi2.

Usage
-----
    python3 systematics/high_band_dm_test.py
    python3 systematics/high_band_dm_test.py --channels bb WW tautau
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
# plot_pppc_mass_scan imports `shared.paths`, which lives one level above the
# analysis repo, so the parent has to be on the path too.
sys.path.insert(0, str(REPO.parent))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "figures"))

from plot_pppc_mass_scan import (  # noqa: E402
    SIGMA_V_REF,
    _best_fit_normalization,
    _load_reference_halo_spectrum,
    _pppc_reference_pole_flux,
)

HALO_BAND = (10.0, 40.0)
HIGH_BAND = (40.0, 200.0)
MASSES = np.geomspace(20.0, 2000.0, 200)   # the paper's re-anchored grid


def fit_masked(halo, mass, channel, keep):
    """One normalisation fitted over `keep` only. Returns model on ALL bins."""
    E, phi, sig = halo.to_fit_arrays(positive_only=True, err_mode="sym")
    m = keep(E) & np.isfinite(phi) & np.isfinite(sig) & (sig > 0.0)
    if m.sum() < 2:
        return None
    src = _pppc_reference_pole_flux(E[m], mass, channel)
    norm = _best_fit_normalization(src, phi[m], sig[m])
    if not np.isfinite(norm) or norm < 0.0:
        return None
    chi2 = float(np.sum(((norm * src - phi[m]) / sig[m]) ** 2))
    return dict(norm=norm, sigmav=norm * SIGMA_V_REF, chi2=chi2,
                ndof=max(int(m.sum()) - 1, 0), E=E, phi=phi, sig=sig,
                model=norm * _pppc_reference_pole_flux(E, mass, channel))


def scan(halo, channel, keep):
    best = None
    for mass in MASSES:
        r = fit_masked(halo, mass, channel, keep)
        if r is None:
            continue
        red = r["chi2"] / max(r["ndof"], 1)
        if best is None or r["chi2"] < best["chi2"]:
            best = dict(r, mass=float(mass), chi2_red=red)
    return best


def report(halo, channel):
    # Ordered so the mass column reads as a story: the peak alone, the peak
    # plus the high band, then what happens when the low-energy bins (where
    # the paper's own chi2 is driven by diffuse residuals) are let back in.
    ranges = {
        "band   (10-40)":      lambda E: (E >= HALO_BAND[0]) & (E <= HALO_BAND[1]),
        "high   (40-200)":     lambda E: (E >= HIGH_BAND[0]) & (E <= HIGH_BAND[1]),
        "band+high (10-200)":  lambda E: (E >= HALO_BAND[0]) & (E <= HIGH_BAND[1]),
        "above 10 GeV":        lambda E: E >= HALO_BAND[0],
        "low    (< 40)":       lambda E: E <= HALO_BAND[1],
        "full   (all bins)":   lambda E: np.ones_like(E, bool),
    }
    print(f"\n{'='*72}\nchannel {channel}\n{'='*72}")
    fits = {}
    for name, keep in ranges.items():
        b = scan(halo, channel, keep)
        fits[name] = b
        if b is None:
            print(f"  {name:20s}  no fit")
            continue
        print(f"  {name:20s}  m = {b['mass']:7.1f} GeV   "
              f"sigma_v = {b['sigmav']:.3e}   chi2/nu = {b['chi2_red']:.2f}"
              f"  ({b['chi2']:.1f}/{b['ndof']})")

    for name, b in fits.items():
        if b is None or name.startswith("high"):
            continue   # the high-only fit has nothing to extrapolate into
        E, phi, sig, mod = b["E"], b["phi"], b["sig"], b["model"]
        hi = (E >= HIGH_BAND[0]) & (E <= HIGH_BAND[1]) & np.isfinite(sig) & (sig > 0)
        if hi.sum() == 0:
            continue
        pull = (phi[hi] - mod[hi]) / sig[hi]
        obs, pred = float(phi[hi].sum()), float(mod[hi].sum())
        print(f"\n  --- {name}: 40-200 GeV residual ---")
        print(f"  {'E [GeV]':>9} {'observed':>11} {'model':>11} {'pull':>7}")
        for e, p, m_, s in zip(E[hi], phi[hi], mod[hi], sig[hi]):
            print(f"  {e:9.2f} {p:11.3e} {m_:11.3e} {(p-m_)/s:+7.2f}")
        print(f"  summed flux  observed {obs:.3e}  model {pred:.3e}  "
              f"ratio {obs/pred:5.2f}   chi2(3 bins) = {float((pull**2).sum()):.1f}")
    return fits


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--channels", nargs="+", default=["bb", "WW"])
    p.add_argument("--fit", default="pixelwise_global_fig6")
    p.add_argument("--halo-reference", default="auto")
    a = p.parse_args(argv)

    halo, _, resolved = _load_reference_halo_spectrum(a.halo_reference, fit=a.fit)
    print(f"halo reference: {resolved}\n  dir {halo.mcmc_dir}")
    E, phi, sig = halo.to_fit_arrays(positive_only=True, err_mode="sym")
    print(f"  {E.size} usable bins, {E.min():.2f}-{E.max():.1f} GeV")
    for ch in a.channels:
        report(halo, ch)


if __name__ == "__main__":
    main()
