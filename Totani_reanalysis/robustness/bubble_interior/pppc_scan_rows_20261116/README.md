# Registry B: halo-alone bubble-interior rows through the PPPC mass-scan code (16 Nov 2026)

Command (fermi env, writes only `pppc_scan_rows.json` in this folder, runs in seconds):

    python Totani_reanalysis/robustness/bubble_interior/pppc_scan_rows_20261116/run_rows.py

What it does. `run_pppc_mass_scan._reference_spectral_profile` calls `figures/plot_pppc_mass_scan._fit_pppc_reference_spectrum(halo, mass, channel)`
for each mass, with `halo` a `core.totani_data_loader.HaloSpectrum`. `run_rows.py` builds that object from the same halo coefficients
`BINT_dm_fits.json` used (`robustness/common/halo_spectrum.load_run`, runs `r2_mask_default`, `r2_bint_fbflat_halo`,
`r2_bint_chzflatE_halo`, all 13 bins, chains in `halo-excess/r2/r2cache`), with phi = f_p50 x iso_target_e2 and sigma = 0.5 (max(phi - p16, 0) + max(p84 - phi, 0)),
the same convention as the loader. Mass grid: linear 200 points, 20 to 2000 GeV, grid minimum. dSph limit: `dsph_limits.dsph_upper_limit`, source hoof.
R = sigma v / limit. The unit constant is `core/astro_units.py`, used as is (through `_pppc_reference_pole_flux`).
`HALO_LOCAL_DATA` is set inside the script to `halo-excess/r2` so that `rpaths.CACHE` points at `r2/r2cache` (the `R2_CACHE` of env.sh).

Control. Two controls are in the json. (1) `control_published_pixelwise`: the published pixelwise halo spectrum, loaded as
`run_pppc_mass_scan --fit pixelwise_global_fig6` loads it, compared with `results/pppc_mass_scan/pixelwise_global_fig6/<ch>/mass_scan_results.npz`.
bb: 716.48 GeV, 9.8678e-25, R 5.1726, chi2 82.6275 (stored 716.48, 9.8678e-25, 5.1726, 82.6275). WW: 557.29 GeV, 1.03985e-24, R 4.2314, chi2 81.8503 (stored identical).
Reproduced to float32 precision. (2) `r2_mask_default` is the round-2 re-fit with the energy-dependent mask, a different halo spectrum from the published one,
so it does not reproduce 716 GeV / 9.87e-25 / 5.17 (it gives 716.48 GeV, 9.802e-25, R 5.138). It is the like-for-like partner of the bubble-interior rows, not the pppc baseline.

Result: the scan code gives the same numbers as `BINT_dm_fits.json` at the 4 to 5 significant figures printed by the run (not compared at full precision) for all three runs and both channels
(the two codes share the PPPC interpolation, the weighted least-squares normalisation, the grid, the J and the dSph limit).
