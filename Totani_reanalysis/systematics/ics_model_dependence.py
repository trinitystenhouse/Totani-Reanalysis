#!/usr/bin/env python3
r"""How fast does the halo's dependence on the IC template grow as the cut drops?

THE ARGUMENT THIS CLOSES
------------------------
The pixelwise disk-cut posteriors show the halo coefficient falling to ~0.44 of
its |b|>=9 value by |b|>=1, while the IC coefficient rises by up to ~60% and
r(halo, ICS) stays flat at about -0.46. So the fit is confidently reassigning
flux from the halo to the IC component rather than losing the ability to tell
them apart (systematics/diskcut_degeneracy.py).

A confident reassignment is only as good as the IC template it is made into.
If that template is what is wrong at low latitude, then perturbing its
MORPHOLOGY should move the halo far more at low cut than at high cut. At the
published cut the paper already reports that IC and ISRF variants move the
tension by only ~10% (R_bb x0.97-1.09), so the null hypothesis here is "the
spread stays that small all the way down".

WHAT IT MEASURES
----------------
For each cut, the halo coefficient under the steep-latitude and flat-latitude
IC templates, as a ratio to the same cut's baseline IC fit. The quantity of
interest is the SPREAD between steep and flat, and specifically how that spread
grows as the cut falls. A spread of 1.1 at cut 10 growing to 2 at cut 1 would
say the inner-latitude result is dominated by IC modelling. A spread that stays
near 1.1 would say the reassignment is robust and the halo really is smaller
there.

Read the growth, not the absolute level. The steep and flat templates are a
deliberate bracket rather than a measured uncertainty, so the ratio at any one
cut is a stress test, not an error bar.

Usage
-----
    python3 systematics/ics_model_dependence.py
    python3 systematics/ics_model_dependence.py --bin 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REAN = HERE.parent
sys.path.insert(0, str(HERE))
from diskcut_scan_report import halo_flux  # noqa: E402

GLOBAL = REAN / "mcmc" / "global_systematics"
# Healthy coefficients in this fit are of order unity. Anything far above that
# is a runaway direction, not a measurement. See the note in coeff().
THETA_SANITY = 1.0e3

ECTR = [1.51, 2.55, 4.31, 7.28, 12.29, 20.76, 35.06, 59.22,
        100.02, 168.93, 285.33, 481.93, 814.00]
VARIANTS = {"steep": "ics_morphology_steep", "flat": "ics_morphology_flat"}
BASE = "baseline_rho2"


def coeff(run, k):
    """Halo coefficient in bin k.

    Reads the per-bin fit output first. halo_flux() reads the coefficient
    table that the PLOTTING step writes into figures/plots_global_systematics,
    which does not exist for a run launched with --energy-bin, so a single-bin
    fit would silently report "not run" if that were the only source.
    """
    f = GLOBAL / run / f"global_fit_k{k:02d}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        labs = [str(x) for x in z["labels"]]
        t = np.asarray(z["theta_ml"], float)
        # SANITY GATE. The negative bubble lobe is deliberately unbounded
        # (totani_bounds gives any label containing "fb_neg" (-inf, inf)), so a
        # fit that starts in a bad basin can drive Loop I to its zero bound and
        # let fb_neg run away to 1e14 or worse while still reporting success.
        # A healthy fit here has every coefficient of order unity. Quoting a
        # halo value out of a runaway fit is how a broken optimisation gets
        # mistaken for a physical result, which happened on 14 Sep 2026.
        # Single-bin runs (--energy-bin) are the usual trigger: the published
        # fits use energy_bins "all" and do not show this.
        if not bool(z.get("success", True)):
            print(f"  [skip] {run} k{k:02d}: fit did not converge")
            return np.nan
        if np.max(np.abs(t)) > THETA_SANITY:
            print(f"  [skip] {run} k{k:02d}: max|theta| = {np.max(np.abs(t)):.2e}, "
                  f"runaway component, refit with all energy bins")
            return np.nan
        idx = next((i for i, l in enumerate(labs) if l.startswith("nfw_")), None)
        if idx is not None and np.isfinite(t[idx]):
            return float(t[idx])
    E, y = halo_flux(run)          # fall back to the plot-root table
    if E.size == 0:
        return np.nan
    i = int(np.argmin(np.abs(E - ECTR[k])))
    return float(y[i])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cuts", nargs="+", type=int, default=[10, 9, 5, 1])
    p.add_argument("--bin", type=int, default=5, help="default 5 (20.8 GeV)")
    p.add_argument("--profile", default="rho2")
    p.add_argument("--out", type=Path,
                   default=REAN / "results" / "global-systematics" / "ics_model_dependence.txt")
    a = p.parse_args(argv)

    L = ["# Halo dependence on the IC template, against the inner latitude cut",
         f"# bin k{a.bin:02d} ({ECTR[a.bin]:.1f} GeV), profile {a.profile}",
         "#",
         "# steep/flat are the halo coefficient under the steep- and flat-latitude IC",
         "# templates, each as a ratio to the SAME cut's baseline IC fit. 'spread' is",
         "# max/min of the two. The question is whether spread grows as the cut falls.",
         "#",
         f"{'cut':>5} {'baseline':>11} {'steep/base':>11} {'flat/base':>11} {'spread':>8}",
         ]
    rows = []
    for cut in a.cuts:
        b = coeff(f"{BASE}_bcut{cut}_{a.profile}", a.bin)
        vals = {}
        for tag, parent in VARIANTS.items():
            vals[tag] = coeff(f"{parent}_bcut{cut}_{a.profile}", a.bin)
        if not np.isfinite(b) or b == 0:
            L.append(f"{cut:5d} {'[baseline missing]':>11}")
            continue
        r = {t: (v / b if np.isfinite(v) else np.nan) for t, v in vals.items()}
        good = [x for x in r.values() if np.isfinite(x) and x > 0]
        spread = (max(good) / min(good)) if len(good) == 2 else np.nan
        L.append(f"{cut:5d} {b:11.4e} "
                 f"{r['steep']:11.3f} {r['flat']:11.3f} {spread:8.2f}"
                 if np.isfinite(r["steep"]) and np.isfinite(r["flat"])
                 else f"{cut:5d} {b:11.4e} {'not run':>11} {'not run':>11} {'':>8}")
        rows.append((cut, spread))

    done = [x for x in rows if np.isfinite(x[1])]
    if len(done) >= 2:
        hi = max(done, key=lambda x: x[0])
        lo = min(done, key=lambda x: x[0])
        L += ["",
              f"# spread at cut {hi[0]}: {hi[1]:.2f}",
              f"# spread at cut {lo[0]}: {lo[1]:.2f}",
              f"# growth factor: {lo[1]/hi[1]:.2f}x",
              "#",
              "# Reading: a growth factor near 1 means the IC template choice matters no",
              "# more at low latitude than at high, and the halo reduction is robust to it.",
              "# A growth factor well above 1 means the low-cut result is IC-model driven,",
              "# which is the case for keeping the published |b| >= 10 selection."]

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
