# Changelog

## Round 2: second version of the paper

The second version of "The 20 GeV Galactic Halo Excess" (arXiv:2607.08552) adds a
foreground envelope, tests of the interpretation and a rebuilt dark matter
section. This release carries the code, run configurations and small stored
outputs behind all of it. Where numbers appear in the paper, the file that
produces each one is named in `REPRODUCE.md`.

### Added

- `Totani_reanalysis/robustness/`: one folder per round-2 analysis, each with
  scripts, stored report JSON and a `README.md`. The analyses are the foreground
  envelope and its dark matter fits (`envelope/`), the foreground-mismatch null
  mocks (`null_mocks/`), the bubble-interior and rebuilt-bubble tests
  (`bubble_interior/`, `bubble_rebuild/`), the reproduction of the Cholis, Hu and
  Zhong bubble components (`cholis_bubbles/`), the injected electron population
  and its reverse-injection check (`injected_electrons/`, `reverse_injection/`),
  the morphology tests (`ring_profile/`, `longitude_split/`, `ics_longitude/`,
  `latitude_bands/`, `psi_shells/`, `residuals/`, `sphericity_3d/`), the analysis
  of three-dimensional GALPROP runs (`galprop_3d/`, `r085_3d/`, without GALPROP
  itself), point sources and masking (`point_sources/`, `masking/`), the
  posterior correlations across the envelope (`posterior_corr/`), the W+W- to
  ZZ ratio (`ww_zz_ratio/`), the cascade spectra (`cascade_spectra/`) and the
  joint spectral fit (`spectral_joint/`).
- `robustness/make_paper_r2_figures.py`: the round-2 figures, and
  `envelope/make_envelope_tex.py`, `envelope/make_dm_table_tex.py` for the two
  LaTeX tables.
- `Totani_reanalysis/results/`: the stored mass-scan tables, the posterior
  covariance tables and the systematics tables the figures and tables read.
- `Totani_reanalysis/mcmc/configs/`: the run configurations for the diffuse-model
  grid, the baseline, inverse-Compton and hard-IC variants and the joint spectral
  fit, with `write_diskcut_scan_configs.py` and `run_hardic_bulge.sh`.
- `Totani_reanalysis/core/astro_units.py`: one source for the unit conversions
  between the J-factor, D-factor and flux conventions, with its tests.
- Disk-cut scripts (`systematics/diskcut_*.py`, `figures/diskcut/`), the Circiello
  limit builder, the high-band dark matter test, the pixel-occupancy script and
  the point-source and Cholis penalty parameter tables under `data/`.
- `Totani_paper_check/make_templates/galprop_v57_io.py`: reader for the
  three-dimensional GALPROP output used by the round-2 analyses.

### Changed

- `helpers/plot_style.py` gains the paper figure type-size roles and legend
  keywords used by the round-2 figures. The earlier style entry points are
  unchanged.
- `run_pppc_mass_scan.py` accepts the W+W-/ZZ channel and takes its unit
  conversion from `core/astro_units.py`.
- `mcmc/mcmc_helper.py` gains an optional linear
  Gaussian coefficient penalty and a floor on components that may go negative.
  Both default to the earlier behaviour.
- The cellwise template builders, the core library and the figure scripts are
  refreshed to the versions the second version of the paper was built from.
- Personal paths and references to working notes are removed from comments and
  defaults. Locations are now set by `R2_CACHE`, `HALO_LOCAL_DATA`,
  `HALO_FIGURES_DIR`, `HALO_FIG_INPUTS_DIR` and `HALO_POSTERIOR_ROOT`, each
  documented in `REPRODUCE.md`.
- `README.md` and `REPRODUCE.md` describe the round-2 additions. The headline
  numbers of the first release are marked as first-version values.

### Not included

Fit chains and per-pixel maps, the Fermi-LAT data and derived cubes, GALPROP
code and output, cluster job scripts and the rendered figures. Three of the
round-2 figures (pole flux profiles, annihilation fit and dwarf tension) need the
posterior summaries of Stage 2 and are not rebuilt from this repository alone.
`REPRODUCE.md` lists which figures are.

### Known limitations

On a fresh clone without fit output, `python -m pytest tests Totani_reanalysis/robustness Totani_reanalysis/core`
gives 405 passed, 105 skipped, 33 failed and 10 errors. Every failure is a test of
something this repository does not ship:

- 19 tests of cluster staging and job scripts (`chz2d`, `injected_electrons`,
  `spectral_joint`, `ics_longitude`, `collect_results`) that read the job scripts
  and the cluster mirror, which are not distributed.
- 4 tests (`chz2d`, `sphericity_3d`) that need `fermi_data/` or a scope note
  (`sphericity_3d/SCOPE.md`).
- 14 tests that need finished fit directories in `R2_CACHE`, the digitised limit
  table of a separate project (`common/tests/test_dm_limits.py`, 12) or the
  registry of a GALPROP tier (`galprop_3d`, 2).
- 5 tests that need the `hazma` package.
- `tests/test_smoke.py::test_core_modules_import` needs the cellwise posterior
  summary produced in Stage 2, as in the first release.

The same subset run on the full working copy, where the inputs exist, fails 8
tests and errors on 10: the `hazma` tests, the missing limit table and the two
`galprop_3d` tests.

## First release

Public mirror of the pixel-level reanalysis code: the cellwise replication
(`Totani_paper_check/`), the pixel-level fit and its systematics, the dark matter
mass scan and dwarf comparison, the velocity-dependent and decaying dark matter
studies, the morphology diagnostics, the figure scripts, the McDaniel et al.
per-dwarf likelihoods, the shared path and style helpers, and
`docs/DATA_FETCH.md`. Raw Fermi-LAT data, template cubes, chains and per-pixel
maps were excluded.
