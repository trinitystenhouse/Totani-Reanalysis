# Shells in angle from the Galactic Centre

**Question.** Is the excess spherically symmetric about the Galactic Centre? The halo is split into shells of angle psi.

## Method

One fit with the rho^2 halo split into psi 10-20 (the |b| >= 10 part), 20-30, 30-45 and > 45 deg (`nfw_rho2split_psi00_20_psf`, `_psi20_30_psf`, `_psi30_45_psf`, `_psi45_180_psf`). Gate: Asimov pulls of every shell.

Pixelwise Poisson likelihood sampled with emcee (64 walkers, up to 60,000 steps, early stop at N/tau >= 50), one fit per energy bin, 13 log bins from 1.16 GeV to 1.06 TeV (k04-k06 = 10-40 GeV). ROI |l| <= 60, 10 <= |b| <= 60, mask `mask_sources_combined_edep.fits` (the mask of the published pixelwise fits) unless stated. The halo coefficient may go negative.

## Template set

**Foregrounds: 2D GALPROP.** The gas (pi0 decay plus bremsstrahlung, one template with the model's ratio fixed) and inverse-Compton templates are the GALPROP v54 sky maps of the Ackermann et al. (2012) interstellar-emission model in the baseline configuration of Totani (2025) (files `*_54_0e7e0006`, `Totani_paper_check/make_templates/build_gas_template.py`, `build_ics_template.py`). This is a 2D (R, z) azimuthally symmetric propagation model. The published fit (fig6) uses: `gas_psf`, `ics_psf`, `iso` (isotropic, free per bin), `ps` (4FGL point sources), `loopA_psf`, `loopB_psf` (Loop I shells), `fb_pos`, `fb_neg` (data-driven flat Fermi Bubbles, positive and negative parts, `build_bubbles_templates.py`) and the halo `nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf` (NFW rho^2, r_s = 21 kpc).

The published fig6 set with the halo replaced by the four shell pieces.

## Limitations

- Statistical errors only, template-level, within the stated foreground model. 2 Delta lnL is a diagnostic, not a significance.
- The shells average over longitude. The longitude structure is tested in `longitude_split` and `ics_longitude`.

## Status and headline numbers

Registry state: A4: final. Values below are read from the report JSONs by `common/collect_results.py` (p50 [p16, p84] where three numbers). Regenerate with `python3 robustness/common/collect_results.py summary`.

| test (state) | quantity | value | read from |
|---|---|---|---|
| A4 (final) | A4 psi 20-30 / 10-20, 10-40 GeV (joint) | 1.22 [1.17, 1.27] | `robustness/psi_shells/A4_psi_split.json : bands.10-40.ratios.joint.psi20_30` |
| A4 (final) | A4 psi 30-45 / 10-20, 10-40 GeV (joint) | 1.22 [1.15, 1.29] | `robustness/psi_shells/A4_psi_split.json : bands.10-40.ratios.joint.psi30_45` |
| A4 (final) | A4 psi >= 45 / 10-20, 10-40 GeV (joint) | 1.12 [0.99, 1.25] | `robustness/psi_shells/A4_psi_split.json : bands.10-40.ratios.joint.psi45_180` |
| A4 (final) | A4 2 Delta lnL, 10-40 GeV (diagnostic) | 47.7 | `robustness/psi_shells/A4_psi_split.json : bands.10-40.two_dlnL` |
| A4 (final) | A4 2 Delta lnL, all bins (diagnostic) | 213 | `robustness/psi_shells/A4_psi_split.json : two_dlnL_all_bins` |

## Reproduce

```bash
cd Totani_reanalysis
python3 robustness/common/collect_results.py fetch   # cached chains from the cluster
python3 robustness/common/collect_results.py status --tests A4
python3 robustness/common/collect_results.py gates --tests A4
python3 robustness/common/collect_results.py report --tests A4
python3 robustness/make_money_plots.py --analysis psi_shells
```

## Money plot

`figures/psi_shells_money.pdf` (and `.png`). (a) the halo spectrum averaged over each shell. Absolute intensity falls with angle in every comparison, consistent with emission centred on the Galactic Centre. (b) 2 Delta lnL of the shell fit against the single halo.

## Files

- Scope (criteria fixed before running): `the scope note`
- Lab notebook: `../the working notes (not distributed)`
- Run identifiers carry a historical `r2_` prefix. They name result folders on the cluster and in `$R2_CACHE`.
