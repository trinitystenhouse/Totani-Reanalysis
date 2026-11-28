# ICS template split in longitude

**Question.** Is the longitude structure of the excess an artefact of the inverse-Compton template's longitude profile?

## Method

The A5 six-piece halo fit with the ICS template also split into three free |l| columns (0-20, 20-40, 40-180). Reading rule fixed before any fit (the scope note Sec. 5).

Pixelwise Poisson likelihood sampled with emcee (64 walkers, up to 60,000 steps, early stop at N/tau >= 50), one fit per energy bin, 13 log bins from 1.16 GeV to 1.06 TeV (k04-k06 = 10-40 GeV). ROI |l| <= 60, 10 <= |b| <= 60, mask `mask_sources_combined_edep.fits` (the mask of the published pixelwise fits) unless stated. The halo coefficient may go negative.

## Template set

**Foregrounds: 2D GALPROP.** The gas (pi0 decay plus bremsstrahlung, one template with the model's ratio fixed) and inverse-Compton templates are the GALPROP v54 sky maps of the Ackermann et al. (2012) interstellar-emission model in the baseline configuration of Totani (2025) (files `*_54_0e7e0006`, `Totani_paper_check/make_templates/build_gas_template.py`, `build_ics_template.py`). This is a 2D (R, z) azimuthally symmetric propagation model. The published fit (fig6) uses: `gas_psf`, `ics_psf`, `iso` (isotropic, free per bin), `ps` (4FGL point sources), `loopA_psf`, `loopB_psf` (Loop I shells), `fb_pos`, `fb_neg` (data-driven flat Fermi Bubbles, positive and negative parts, `build_bubbles_templates.py`) and the halo `nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf` (NFW rho^2, r_s = 21 kpc).

The published fig6 set, the six A5 halo pieces, and the ICS template split into `ics_lsplit_l00_20`, `_l20_40`, `_l40_180`.

## Limitations

- Statistical errors only, template-level, within the stated foreground model. 2 Delta lnL is a diagnostic, not a significance.
- Within each |l| column the halo piece and the ICS column are anti-correlated at -0.8 to -0.93 (|b| < 20) and -0.6 to -0.8 (|b| > 20), so the split between them within a column is poorly determined. What survives is the pattern across columns.

## Status and headline numbers

Registry state: A5c: final. Values below are read from the report JSONs by `common/collect_results.py` (p50 [p16, p84] where three numbers). Regenerate with `python3 robustness/common/collect_results.py summary`.

| test (state) | quantity | value | read from |
|---|---|---|---|
| A5c (final) | A5c Asimov (halo, ICS columns, sphericity validation, convergence) | yes | `robustness/ics_longitude/A5c_ics_split.json : asimov.pass` |
| A5c (final) | A5c reading, 10-40 GeV (scope Sec. 5 rule) | (structured, see file) | `robustness/ics_longitude/A5c_ics_split.json : reading.outcome` |
| A5c (final) | A5c sphericity chi^2 / 6, 10-40 GeV (total cov) | 99.9 | `robustness/ics_longitude/A5c_ics_split.json : sphericity.bands.10-40.chi2_total_cov` |
| A5c (final) | A5c fallback (two ICS columns) triggered | no | `robustness/ics_longitude/A5c_ics_split.json : fallback.triggered` |

## Reproduce

```bash
cd Totani_reanalysis
python3 robustness/common/collect_results.py fetch   # cached chains from the cluster
python3 robustness/common/collect_results.py status --tests A5c
python3 robustness/common/collect_results.py gates --tests A5c
python3 robustness/common/collect_results.py report --tests A5c
python3 robustness/make_money_plots.py --analysis ics_longitude
```

## Money plot

`figures/ics_longitude_money.pdf` (and `.png`). (a) the halo spectrum in each piece with ICS free per column. (b) 2 Delta lnL against A5 (two extra ICS columns per bin) and against the single halo.

## Files

- Scope (criteria fixed before running): `the scope note`
- Lab notebook: `../the working notes (not distributed)`
- Run identifiers carry a historical `r2_` prefix. They name result folders on the cluster and in `$R2_CACHE`.
