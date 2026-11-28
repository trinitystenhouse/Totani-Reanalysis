#!/usr/bin/env python3
r"""Drop the 960x960 diagnostic maps from deterministic global_fit npz files.

WHY
---
Every global_fit_k*.npz is ~12.0 MB, of which ~11.99 MB is four full-sky-grid
arrays written by run_global_fit.py for diagnostics:

    resid_map   (960,960) float32   counts - model, NaN outside the mask
    model_map   (960,960) float32   the fitted model
    frac_resid  (960,960) float32   resid/model, i.e. derivable from the two above
    mask_2d     (960,960) bool      the fit mask, identical for every run at a cut

The actual fit result, theta_ml / theta_cov / loglike_ml / labels and the rest,
is under 2 kB. Across mcmc/global_systematics, mcmc/hardic_coherent and
mcmc/hardic_only that is ~103 GB of maps against ~150 MB of results.

SAFE TO DROP FROM THESE TREES
-----------------------------
Four scripts read the map arrays, and none of them reads these trees:

  figures/make_residual_map_signal_band.py  -> fit_results/pixelwise_mcmc
  figures/make_paper_figures.py             -> fit_results/quick_global (mask_2d only)
  mcmc/build_global_mock_counts.py          -> mcmc/global_fit_results_fig{4,6}
  mcmc/diagnose_binding_bins.py             -> --results-dir, a diagnostic

Everything that DOES read global_systematics wants labels, loglike_ml,
Ectr_mev, theta_ml, theta_cov, template_labels, k, success, nfev, theta_std,
free_for_error or error_method, all of which are retained.

The maps are also recomputable: run_global_fit.make_residual_map() builds all
three from theta_ml, the templates and the counts, none of which this touches.

DEFAULT TREES DELIBERATELY EXCLUDE fit_results/ and pixelwise_diskcut/.
fit_results holds the one file whose mask_2d is read; pixelwise_diskcut holds
MCMC chains, not maps, and has nothing to strip.

USAGE
-----
    python3 strip_fit_maps.py                 # dry run, prints what it would save
    python3 strip_fit_maps.py --apply
    python3 strip_fit_maps.py --apply --trees mcmc/hardic_only

Each file is rewritten to a temporary name, reloaded, checked key by key
against the original, and only then moved into place. A file that fails
verification is left untouched and reported.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

MAP_KEYS = ("resid_map", "model_map", "frac_resid", "mask_2d")

DEFAULT_TREES = (
    "mcmc/global_systematics",
    "mcmc/hardic_coherent",
    "mcmc/hardic_only",
)


def strip_one(path: Path, apply: bool) -> tuple[int, int, str]:
    """Return (bytes_before, bytes_after, status)."""
    before = path.stat().st_size
    try:
        with np.load(path, allow_pickle=True) as z:
            present = [k for k in MAP_KEYS if k in z.files]
            if not present:
                return before, before, "skip-nomaps"
            keep = {k: z[k] for k in z.files if k not in MAP_KEYS}
    except Exception as e:                                  # noqa: BLE001
        return before, before, f"read-error {e!r}"

    if not apply:
        # estimate: everything but the maps, plus zip overhead
        est = sum(getattr(v, "nbytes", 64) for v in keep.values()) + 2048
        return before, est, "would-strip"

    # The suffix MUST end in .npz. np.savez silently appends ".npz" to any
    # filename that does not already end with it, so a ".npz.tmp" temp file
    # gets written as ".npz.tmp.npz" and the verification read then fails.
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".striptmp-", suffix=".npz")
    os.close(fd)
    tmp = Path(tmp)
    try:
        np.savez(tmp, **keep)
        with np.load(tmp, allow_pickle=True) as chk:
            missing = [k for k in keep if k not in chk.files]
            if missing:
                raise ValueError(f"missing after write: {missing}")
            for k, v in keep.items():
                a, b = np.asarray(v), np.asarray(chk[k])
                if a.shape != b.shape:
                    raise ValueError(f"{k}: shape {a.shape} -> {b.shape}")
                if a.dtype.kind in "fc":
                    if not np.allclose(a, b, rtol=0, atol=0, equal_nan=True):
                        raise ValueError(f"{k}: values changed")
                elif not np.array_equal(a, b):
                    raise ValueError(f"{k}: values changed")
        after = tmp.stat().st_size
        os.replace(tmp, path)
        return before, after, "stripped"
    except Exception as e:                                  # noqa: BLE001
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            # cannot remove the temp file (read-only mount, sandbox, locked
            # volume). The original is untouched either way, so report rather
            # than mask the real error. Strays match .striptmp-*.npz.
            pass
        return before, before, f"FAILED {e!r}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trees", nargs="+", default=list(DEFAULT_TREES))
    ap.add_argument("--root", type=Path, default=HERE)
    ap.add_argument("--apply", action="store_true",
                    help="actually rewrite. Without it, nothing is modified.")
    a = ap.parse_args(argv)

    grand_before = grand_after = 0
    n_done = n_skip = 0
    failures: list[str] = []

    for tree in a.trees:
        root = (a.root / tree).resolve()
        if not root.is_dir():
            print(f"[skip] {tree}: not a directory")
            continue
        files = sorted(root.rglob("*.npz"))
        tb = ta = 0
        for i, f in enumerate(files, 1):
            b, aft, st = strip_one(f, a.apply)
            tb += b
            ta += aft
            if st.startswith(("FAILED", "read-error")):
                failures.append(f"{f}: {st}")
            elif st == "skip-nomaps":
                n_skip += 1
            else:
                n_done += 1
            if a.apply and i % 500 == 0:
                print(f"  {tree}: {i}/{len(files)}", flush=True)
        grand_before += tb
        grand_after += ta
        print(f"{tree:28s} {len(files):6d} npz  {tb/1e9:7.2f} -> {ta/1e9:6.3f} GB")

    verb = "freed" if a.apply else "would free"
    print(f"\n{len(failures)} failure(s); {n_done} with maps, {n_skip} without")
    print(f"{verb}: {(grand_before - grand_after)/1e9:.2f} GB "
          f"({grand_before/1e9:.2f} -> {grand_after/1e9:.3f} GB)")
    for msg in failures[:20]:
        print("  ", msg)
    if not a.apply:
        print("\ndry run. re-run with --apply to rewrite.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
