# |b| x |l| split, north-south and loop-free

**Question.** Where in latitude and longitude does the excess sit, and is it spherical? Is it north-south symmetric, and does it depend on the Loop I templates?

## Method

A5: the halo split into six pieces, |b| 10-20 and 20-60 times |l| 0-20, 20-40 and 40-60. A5b: (1) a sphericity test, in which a power law in psi fitted to the A4 shells predicts each A5 piece, (2) a north-south split (`bN`/`bS` x |l| 0-20 and 20-60), (3) the A5 fit without the Loop I templates.

Pixelwise Poisson likelihood sampled with emcee (64 walkers, up to 60,000 steps, early stop at N/tau >= 50), one fit per energy bin, 13 log bins from 1.16 GeV to 1.06 TeV (k04-k06 = 10-40 GeV). ROI |l| <= 60, 10 <= |b| <= 60, mask `mask_sources_combined_edep.fits` (the mask of the published pixelwise fits) unless stated. The halo coefficient may go negative.

## Template set

**Foregrounds: 2D GALPROP.** The gas (pi0 decay plus bremsstrahlung, one template with the model's ratio fixed) and inverse-Compton templates are the GALPROP v54 sky maps of the Ackermann et al. (2012) interstellar-emission model in the baseline configuration of Totani (2025) (files `*_54_0e7e0006`, `Totani_paper_check/make_templates/build_gas_template.py`, `build_ics_template.py`). This is a 2D (R, z) azimuthally symmetric propagation model. The published fit (fig6) uses: `gas_psf`, `ics_psf`, `iso` (isotropic, free per bin), `ps` (4FGL point sources), `loopA_psf`, `loopB_psf` (Loop I shells), `fb_pos`, `fb_neg` (data-driven flat Fermi Bubbles, positive and negative parts, `build_bubbles_templates.py`) and the halo `nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf` (NFW rho^2, r_s = 21 kpc).

The published fig6 set with the halo replaced by the pieces. The loop-free fit drops `loopA_psf` and `loopB_psf`.

## Limitations

- Statistical errors only, template-level, within the stated foreground model. 2 Delta lnL is a diagnostic, not a significance.
- Each piece is anti-correlated with the ICS template, so the longitude structure could reflect the ICS template's shape. `ics_longitude` (A5c) tests this.
- Spiral arms in 3D foregrounds produce longitude structure that a 2D model cannot. `galprop_3d` tests this.
- A5 bin k12 and some A5b tasks are still to run (see the plot footer and the registry).

## Status and headline numbers

Registry state: A5: partial, A5b: partial. Values below are read from the report JSONs by `common/collect_results.py` (p50 [p16, p84] where three numbers). Regenerate with `python3 robustness/common/collect_results.py summary`.

| test (state) | quantity | value | read from |
|---|---|---|---|
| A5 (partial) | A5 b20-60 l0-20 / b10-20 l0-20, 10-40 GeV (joint) | 1.52 [1.45, 1.60] | `robustness/longitude_split/A5_lonlat_split.json : bands.10-40.ratios.joint.b20_90_l00_20` |
| A5 (partial) | A5 b10-20 l20-40 / b10-20 l0-20, 10-40 GeV (joint) | 0.63 [0.50, 0.76] | `robustness/longitude_split/A5_lonlat_split.json : bands.10-40.ratios.joint.b00_20_l20_40` |
| A5 (partial) | A5 b20-60 l20-40 / b10-20 l0-20, 10-40 GeV (joint) | 0.67 [0.57, 0.76] | `robustness/longitude_split/A5_lonlat_split.json : bands.10-40.ratios.joint.b20_90_l20_40` |
| A5 (partial) | A5 2 Delta lnL, 10-40 GeV (diagnostic) | 206.4 | `robustness/longitude_split/A5_lonlat_split.json : bands.10-40.two_dlnL` |
| A5 (partial) | A5 2 Delta lnL, all bins (needs k12) | null | `robustness/longitude_split/A5_lonlat_split.json : two_dlnL_all_bins` |
| A5 (partial) | A5 missing data bins | 12 | `robustness/longitude_split/A5_lonlat_split.json : missing_bins` |
| A5b (partial) | A5b sphericity chi^2 / 6, 10-40 GeV (A5 cov) | 86.2 | `robustness/longitude_split/A5b_shape.json : sphericity.data.bands.10-40.chi2_a5_cov` |
| A5b (partial) | A5b sphericity chi^2 / 6, 10-40 GeV (total cov) | 85.1 | `robustness/longitude_split/A5b_shape.json : sphericity.data.bands.10-40.chi2_total_cov` |
| A5b (partial) | A5b N / S, |l| < 20, 10-40 GeV (joint, clean) | not yet (file absent) | `robustness/longitude_split/A5b_ns_noloop.json : ns.10-40.l00_20` |
| A5b (partial) | A5b N / S, |l| > 20, 10-40 GeV (joint, clean) | not yet (file absent) | `robustness/longitude_split/A5b_ns_noloop.json : ns.10-40.l20_180` |
| A5b (partial) | A5b loop-free, largest |shift| / sigma_A5 of an A5 piece, 10-40 GeV | not yet (file absent) | `robustness/longitude_split/A5b_ns_noloop.json : noloop.10-40.max_abs_shift_over_sigma` |

## Reproduce

```bash
cd Totani_reanalysis
python3 robustness/common/collect_results.py fetch   # cached chains from the cluster
python3 robustness/common/collect_results.py status --tests A5 A5b
python3 robustness/common/collect_results.py gates --tests A5 A5b
python3 robustness/common/collect_results.py report --tests A5 A5b
python3 robustness/make_money_plots.py --analysis longitude_split
```

## Money plot

`figures/longitude_split_money.pdf` (and `.png`). (a) the halo spectrum in each A5 piece. (b) 2 Delta lnL of the A5 and A5b north-south splits against the single halo. (c) north against south.

## Files

- Scope (criteria fixed before running): `the scope note`, `the scope note`
- Lab notebook: `../the working notes (not distributed)`
- Run identifiers carry a historical `r2_` prefix. They name result folders on the cluster and in `$R2_CACHE`.
