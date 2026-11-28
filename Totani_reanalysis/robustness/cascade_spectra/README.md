# Light-mediator cascade spectra

**Question.** Can dark matter annihilating through a light mediator (one-step cascade) explain the halo spectrum better than prompt annihilation?

## Method

One-step cascade spectra (chi chi -> phi phi, phi -> SM, m_phi 0.6-2 GeV, several final states) and prompt b bbar and W+W- are fitted to the 13-bin halo spectrum of the published fit. For each: mass, cross section, dwarf-galaxy limits (McDaniel et al. 2024 SEDs), the boost required, and the CMB energy-injection bound. `wp4_cascade.py`.

## Template set

**Foregrounds: 2D GALPROP.** The gas (pi0 decay plus bremsstrahlung, one template with the model's ratio fixed) and inverse-Compton templates are the GALPROP v54 sky maps of the Ackermann et al. (2012) interstellar-emission model in the baseline configuration of Totani (2025) (files `*_54_0e7e0006`, `Totani_paper_check/make_templates/build_gas_template.py`, `build_ics_template.py`). This is a 2D (R, z) azimuthally symmetric propagation model. The published fit (fig6) uses: `gas_psf`, `ics_psf`, `iso` (isotropic, free per bin), `ps` (4FGL point sources), `loopA_psf`, `loopB_psf` (Loop I shells), `fb_pos`, `fb_neg` (data-driven flat Fermi Bubbles, positive and negative parts, `build_bubbles_templates.py`) and the halo `nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf` (NFW rho^2, r_s = 21 kpc).

No template fit. The input is the published fig6 halo spectrum (2D GALPROP foregrounds).

## Limitations

- Statistical errors only, template-level, within the stated foreground model. 2 Delta lnL is a diagnostic, not a significance.
- Inverse-Compton emission from the cascade electrons and a full Sommerfeld calculation are not included. The resonant case is not excluded.
- The CMB bound uses a critical f_eff, still to be checked against Slatyer (2016) tables (NOTES sec. 22).

## Status and headline numbers

Values below are read from the report JSONs by `common/collect_results.py` (p50 [p16, p84] where three numbers). Regenerate with `python3 robustness/common/collect_results.py summary`.

This analysis is not in the results registry: see `WP4_cascade.json` and NOTES sec. 22.

## Reproduce

```bash
cd Totani_reanalysis
python3 robustness/common/collect_results.py fetch   # cached chains from the cluster
python3 robustness/common/collect_results.py status
python3 robustness/common/collect_results.py gates
python3 robustness/common/collect_results.py report
python3 robustness/make_money_plots.py --analysis cascade_spectra
```

`python3 robustness/cascade_spectra/wp4_cascade.py report` writes `WP4_cascade.json` (needs `hazma`).

## Money plot

`figures/cascade_spectra_money.pdf` (and `.png`). (a) the halo spectrum the models are fitted to. (b) Delta chi^2 of each spectrum against prompt b bbar.

## Files

- Scope (criteria fixed before running): `the scope note`
- Lab notebook: `../the working notes (not distributed)`
- Run identifiers carry a historical `r2_` prefix. They name result folders on the cluster and in `$R2_CACHE`.
