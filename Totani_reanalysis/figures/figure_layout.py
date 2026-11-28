"""Where each figure lives: figures/<analysis>/<paper|conference>/.

The figure scripts used to write everything flat into figures/paper_figures/
and figures/conference_figs/, which mixed six analyses in one folder. They now
pass their output directory through route(): if it is one of those two legacy
roots, the figure goes to its analysis folder instead; any other --out-dir is
respected unchanged.

    main_results   the Totani reanalysis paper figures (f8, f9, spectra, maps)
    diskcut        the inner-latitude cut scan, incl. the
                   published disk in/out comparison and the pixelwise report
    hardic         hard inverse-Compton / injected electron population
    morphology     angular profiles, hemisphere split, injection nulls
    systematics    IEM grid, halo variants, posterior covariance
    dsph           dwarf-spheroidal tension
"""
from __future__ import annotations

from pathlib import Path

FIGURES = Path(__file__).resolve().parent
LEGACY = {"paper_figures": "paper", "conference_figs": "conference"}

# First match wins, so the specific prefixes sit above the general ones.
_RULES = (
    ("f_angular_profile_morphology_hardic", "hardic"),
    ("f_diskcut_", "diskcut"),
    ("f_disk_spectrum", "diskcut"),
    ("f_pole_flux_rho2_disk_comparison", "diskcut"),
    ("f_halo_vs_gce", "diskcut"),
    ("f_hardic_", "hardic"),
    ("f_dsph_", "dsph"),
    ("f_systematics_", "systematics"),
    ("f_iem_grid_envelope", "systematics"),
    ("f_posterior_template_covariance", "systematics"),
    ("f_angular_profile_", "morphology"),
    ("f_hemisphere_split", "morphology"),
    ("f_morphology_and_likelihood", "morphology"),
    ("f_injection_nulls", "morphology"),
)


def analysis_for(stem: str) -> str:
    for prefix, name in _RULES:
        if stem.startswith(prefix):
            return name
    return "main_results"


def analysis_dir(analysis: str, style: str = "paper") -> Path:
    """figures/<analysis>/paper or .../conference (any non-paper style)."""
    return FIGURES / analysis / ("paper" if style == "paper" else "conference")


def route(outdir, stem: str) -> Path:
    """Map a legacy flat output root to the figure's analysis folder."""
    outdir = Path(outdir)
    kind = LEGACY.get(outdir.name)
    if kind is None or outdir.resolve().parent != FIGURES:
        return outdir
    return FIGURES / analysis_for(stem) / kind
