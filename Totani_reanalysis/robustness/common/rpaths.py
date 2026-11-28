"""Where things live in Totani_reanalysis/robustness/ (one place, imported by every analysis).

    robustness/<analysis>/            scripts, report JSONs, SCOPE*.md, README.md
    robustness/<analysis>/figures/    that analysis's figures, including its money plot
    robustness/common/                shared code, the results registry and the collector
    Totani_reanalysis/figures/paper_plots/   every figure meant for the paper (PAPER_PLOTS_DIR)

Run identifiers (r2_*) and the chain cache folder `$R2_CACHE` keep their historical names:
they are data identifiers shared with the cluster.

Local data (the chain cache, the staging
mirror and the cluster mount. Set HALO_LOCAL_DATA to use a different folder.
"""
import os
from pathlib import Path

COMMON = Path(__file__).resolve().parent
ROB = COMMON.parent                  # Totani_reanalysis/robustness/
REAN = ROB.parent                    # Totani_reanalysis/
REPO = REAN.parent                   # the repository/
YEAR2 = Path(os.environ.get("HALO_LOCAL_DATA") or REPO.parent / "local_data")  # local data folder
CACHE = Path(os.environ.get("R2_CACHE") or REPO / "r2" / "r2cache")  # local chain cache (halo-excess/r2/r2cache since the Nov 2026 move, R2_CACHE overrides)
LAPTOP_RUNS = YEAR2 / "cluster_run_tree" / "Totani_reanalysis" / "mcmc" / "pixelwise_r2"
PAPER_PLOTS_DIR = REAN / "figures" / "paper_plots"

ANALYSES = ("latitude_bands", "psi_shells", "longitude_split", "ics_longitude", "ring_profile",
            "cholis_bubbles", "point_sources", "masking", "galprop_3d", "cascade_spectra", "sphericity_3d", "envelope", "null_mocks", "bubble_rebuild")


def analysis_dir(name: str) -> Path:
    if name not in ANALYSES:
        raise KeyError(f"unknown analysis {name!r}, expected one of {ANALYSES}")
    return ROB / name


def fig_dir(name: str) -> Path:
    d = analysis_dir(name) / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def paper_plot(filename: str) -> Path:
    """Path for a paper figure. Every new paper figure is written here."""
    PAPER_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    return PAPER_PLOTS_DIR / filename
