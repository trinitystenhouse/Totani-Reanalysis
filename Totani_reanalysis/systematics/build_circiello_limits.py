#!/usr/bin/env python3
r"""
Build stacked dSph 95% CL upper limits from the Circiello et al. (2026) release.

Reference: Astrophys. J. Lett. 1004, L33 (2026), arXiv:2605.25586.
Data:      figshare 10.6084/m9.figshare.32304966 (see fetch_circiello2026.py).

WHY THIS SCRIPT EXISTS
----------------------
The release publishes per-dSph TS profiles, not a limit curve.  Their Fig. 2
limits are the *stack* of those profiles.  This script reproduces that stack
using the prescription published with the McDaniel 2024 release notebook
(``dSphs/basic_data_usage.ipynb``, cells 16 and 18), which the Circiello
products follow byte-for-byte:

    mass_vec   = np.logspace(0, 4, 40)      # 1 GeV to 10 TeV
    sigmav_vec = np.logspace(-28, -22, 60)  # cm^3 s^-1
    profile shape = (40, 60) = (mass, sigmav), float64  -> 19328 B per file

    stacked TS = sum over dSphs of the per-dSph TS array
    upper limit at each mass = the sigma_v where the stacked TS has fallen
                               2.71 below its maximum, on the high-sigma_v side
                               (one-sided 95% CL, their get_UL(coeff=2.71))

THE GRID IS AN ASSUMPTION UNTIL VALIDATED.  It is taken from the McDaniel
notebook, and the Circiello file sizes match it exactly (40*60*8 + 128 bytes),
but the Circiello release ships no notebook of its own.  Run with --validate to
print the stacked bb limit at the masses where their Fig. 2 can be read off, and
CHECK THOSE BY EYE AGAINST THE PUBLISHED FIGURE BEFORE USING ANY NUMBER.  If the
curve is offset by a constant factor the grid or the prior convention is wrong.

J-PRIOR CONVENTION
------------------
McDaniel ships ``<Dwarf>_Jprior_<chan>.npy`` and ``<Dwarf>_noprior_<chan>.npy``.
Circiello ships only ``<Dwarf>_<chan>.npy`` with no tag.  Which convention that
single set follows is NOT stated in the file names.  The paper marginalises over
the J-factor uncertainty, so the J-prior version is the expected one, and that is
what --validate is for.  Treat this as the second thing to check.

A WARNING ABOUT WHAT THIS PAPER IS
----------------------------------
Circiello et al. report an *increase* in the local and global significance of a
dSph excess, not a cleaner null.  A stacked profile with a genuine positive TS
gives a WEAKER upper limit than a null result would, so adopting these limits is
expected to move R DOWN, not up.  That is a real result and should be reported
as such, but it also means "we adopt the newer limits" is not a neutral
tightening, and the manuscript should say which way it moves and why.

Usage
-----
    python3 systematics/build_circiello_limits.py --release ../dSphs_circiello2026
    python3 systematics/build_circiello_limits.py --release ... --validate
    python3 systematics/build_circiello_limits.py --release ... --sample measured

Writes ``data/circiello2026_bb.txt`` and ``data/circiello2026_tautau.txt`` in the
two-column ``mass [GeV] | <sigma v>_UL [cm^3/s]`` format that
``core.dsph_limits_multi`` already reads.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
_DATA_DIR = _REPO / "data"

# Grid from the McDaniel 2024 release notebook, cell 16.
MASS_VEC = np.logspace(0, 4, 40)
SIGMAV_VEC = np.logspace(-28, -22, 60)
EXPECTED_SHAPE = (MASS_VEC.size, SIGMAV_VEC.size)

# One-sided 95% CL delta-TS, their get_UL default.
UL_COEFF = 2.71

CHANNEL_SUFFIX = {"bb": "bb", "tautau": "tau"}
OUT_NAME = {"bb": "circiello2026_bb.txt", "tautau": "circiello2026_tautau.txt"}


def load_profiles(release: Path, channel: str, sample: set[str] | None):
    """Return {dwarf: (40, 60) TS array} for one channel."""
    suffix = CHANNEL_SUFFIX[channel]
    out: dict[str, np.ndarray] = {}
    for path in sorted(release.glob(f"*_{suffix}.npy")):
        name = path.name[: -len(f"_{suffix}.npy")]
        if sample is not None and name not in sample:
            continue
        arr = np.load(path)
        if arr.shape != EXPECTED_SHAPE:
            raise SystemExit(
                f"{path.name}: shape {arr.shape}, expected {EXPECTED_SHAPE}. "
                "The published grid differs from the McDaniel convention this "
                "script assumes. Stop and re-derive the grid before going on."
            )
        out[name] = arr
    if not out:
        raise SystemExit(f"No *_{suffix}.npy found under {release}")
    return out


# The catalogue's ``subsample`` column labels the sample a dSph FIRST enters, and
# the samples are cumulative, following the McDaniel 2024 naming that this release
# inherits:
#
#   measured  = 'Measured'                                    30 dwarfs
#               spectroscopically measured J-factors, the classical systems
#   benchmark = measured + 'Benchmark'                         42 dwarfs
#               adds candidates whose J comes from the Pace & Strigari scaling
#               relation; this is the fiducial sample, and the one the release
#               notebook stacks
#   inclusive = benchmark + 'Inclusive'                        50 dwarfs
#               adds the kinematically problematic systems (Sagittarius,
#               Bootes III, Crater II, Willman 1, ...)
_SAMPLE_LABELS = {
    "measured": ("Measured",),
    "benchmark": ("Measured", "Benchmark"),
    "inclusive": ("Measured", "Benchmark", "Inclusive"),
}


def read_sample(release: Path, sample: str) -> set[str] | None:
    """Dwarf names for the requested sample, or None for every profile present."""
    if sample == "all":
        return None
    csv = release / "dSphs.csv"
    if not csv.exists():
        raise SystemExit(f"{csv} not found; --sample needs the catalogue.")
    import csv as _csv

    wanted = _SAMPLE_LABELS[sample]
    names: set[str] = set()
    with csv.open() as fh:
        reader = _csv.DictReader(fh)
        if "Name" not in (reader.fieldnames or []) or "subsample" not in (reader.fieldnames or []):
            raise SystemExit(
                f"{csv} has columns {reader.fieldnames}; expected 'Name' and "
                "'subsample'. The catalogue schema has changed, stop and check."
            )
        for row in reader:
            if (row.get("subsample") or "").strip() in wanted:
                name = (row.get("Name") or "").strip()
                if name:
                    names.add(name)
    if not names:
        raise SystemExit(f"--sample {sample} selected no dwarfs; check dSphs.csv.")
    return names


def upper_limit_curve(stacked: np.ndarray) -> np.ndarray:
    """Per-mass one-sided 95% CL upper limit on <sigma v>.

    Mirrors get_UL() from the release notebook: at each mass take the
    sigma_v-profile, find its maximum, then interpolate on the high-sigma_v
    branch to where the TS has dropped by UL_COEFF.
    """
    uls = np.empty(stacked.shape[0], dtype=float)
    log_sv = np.log(SIGMAV_VEC)
    for i in range(stacked.shape[0]):
        ts = stacked[i, :]
        imax = int(np.argmax(ts))
        target = ts[imax] - UL_COEFF
        branch = ts[imax:]
        if branch.min() > target:
            # Never falls far enough inside the grid: the limit is off the top.
            uls[i] = np.nan
            continue
        # branch is monotonically decreasing in the well-behaved case; interpolate
        # TS -> log sigma_v on the reversed (increasing TS) view.
        uls[i] = float(np.exp(np.interp(target, branch[::-1], log_sv[imax:][::-1])))
    return uls


def write_table(path: Path, mass: np.ndarray, sigmav: np.ndarray,
                *, channel: str, n_dwarfs: int, sample: str) -> None:
    good = np.isfinite(sigmav) & (sigmav > 0)
    header = (
        "# Stacked dSph 95% CL upper limits on <sigma v>, rebuilt from the\n"
        "# Circiello et al. (2026) per-dSph TS profiles.\n"
        "#   Astrophys. J. Lett. 1004, L33 (2026), arXiv:2605.25586\n"
        "#   data: figshare 10.6084/m9.figshare.32304966 (CC BY 4.0)\n"
        f"# channel: {channel}   sample: {sample}   dwarfs stacked: {n_dwarfs}\n"
        f"# stack: sum of per-dSph TS; UL at delta-TS = {UL_COEFF} (one-sided 95%)\n"
        f"# grid: mass logspace(0,4,40) GeV, sigmav logspace(-28,-22,60) cm^3/s\n"
        "# NOT a published curve: derived here. Validate against their Fig. 2.\n"
        "# Columns: WIMP mass m_chi (GeV) | <sigma v> upper limit (cm^3/s)\n"
    )
    with path.open("w") as fh:
        fh.write(header)
        for m, s in zip(mass[good], sigmav[good]):
            fh.write(f"{m:.6e} {s:.6e}\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--release", type=Path, default=_REPO / "dSphs_circiello2026",
                   help="directory holding the downloaded *_bb.npy / *_tau.npy")
    p.add_argument("--sample", default="benchmark",
                   choices=("benchmark", "measured", "inclusive", "all"),
                   help="cumulative dSph sample; 'benchmark' (42) is the fiducial.")
    p.add_argument("--channels", nargs="+", default=["bb", "tautau"],
                   choices=list(CHANNEL_SUFFIX))
    p.add_argument("--out-dir", type=Path, default=_DATA_DIR)
    p.add_argument("--validate", action="store_true",
                   help="print the limit at readable masses and the stack TS, "
                        "for comparison against their published Fig. 2.")
    a = p.parse_args(argv)

    if not a.release.exists():
        raise SystemExit(
            f"{a.release} not found. Run:\n"
            "  python3 systematics/fetch_circiello2026.py"
        )

    sample = read_sample(a.release, a.sample)
    a.out_dir.mkdir(parents=True, exist_ok=True)

    for channel in a.channels:
        profs = load_profiles(a.release, channel, sample)
        stacked = np.sum(np.stack(list(profs.values())), axis=0)
        uls = upper_limit_curve(stacked)
        out = a.out_dir / OUT_NAME[channel]
        write_table(out, MASS_VEC, uls, channel=channel,
                    n_dwarfs=len(profs), sample=a.sample)
        print(f"{channel}: stacked {len(profs)} dwarfs -> {out}")

        if a.validate:
            ts_max = float(np.nanmax(stacked))
            i_best = np.unravel_index(np.nanargmax(stacked), stacked.shape)
            print(f"  stacked TS_max = {ts_max:.2f} at "
                  f"m = {MASS_VEC[i_best[0]]:.1f} GeV, "
                  f"<sv> = {SIGMAV_VEC[i_best[1]]:.2e} cm^3/s")
            print("  limit at readable masses (check against their Fig. 2):")
            for m_target in (10.0, 25.0, 100.0, 300.0, 557.0, 716.0, 1000.0):
                if m_target < MASS_VEC[0] or m_target > MASS_VEC[-1]:
                    continue
                good = np.isfinite(uls)
                val = float(np.exp(np.interp(np.log(m_target),
                                             np.log(MASS_VEC[good]),
                                             np.log(uls[good]))))
                print(f"    m = {m_target:7.1f} GeV   <sv>_UL = {val:.3e} cm^3/s")
            print("  NOTE: a positive stacked TS weakens the limit. If TS_max is "
                  "well above zero this is an excess, not a clean null.")

    if "bb" in a.channels:
        print("\nNext, once validated:")
        print("  1. add 'circiello' to core/dsph_limits_multi.py (see the patch note there)")
        print("  2. python3 run_pppc_mass_scan.py --channel bb --fit global_fig6 \\")
        print("       --mass-min 20 --mass-max 2000 --n-masses 200 "
              "--dsph-source circiello --skip-build")
        print("  3. python3 systematics/propagate_systematics.py --dsph-source circiello \\")
        print("       --out results/global-systematics/systematics_science_band_circiello.txt")
        print("  4. python3 systematics/total_systematic_band.py --R0 <new R> "
              "--fg-lo <lo> --fg-hi <hi>")
        print("  W+W- is NOT in this release; that leg stays on Hoof and must be "
              "labelled as such.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
