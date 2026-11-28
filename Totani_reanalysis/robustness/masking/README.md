# Mask stress and Bubble footprint masked

**Question.** Does the halo depend on how point sources are masked (C), or on the Bubble region at all (BM)?

## Method

C refits the published model with six stricter source masks (flux and TS thresholds, radii up to 1 deg, all 4FGL sources). BM removes the Bubble footprint entirely, either ours (the flat Bubbles, dilated by 0.5 deg) or the Cholis et al. edges E plus Cocoons, drops `fb_pos`/`fb_neg`, and fits with and without the halo (the scope note, written before any fit).

Pixelwise Poisson likelihood sampled with emcee (64 walkers, up to 60,000 steps, early stop at N/tau >= 50), one fit per energy bin, 13 log bins from 1.16 GeV to 1.06 TeV (k04-k06 = 10-40 GeV). ROI |l| <= 60, 10 <= |b| <= 60, mask `mask_sources_combined_edep.fits` (the mask of the published pixelwise fits) unless stated. The halo coefficient may go negative.

## Template set

**Foregrounds: 2D GALPROP.** The gas (pi0 decay plus bremsstrahlung, one template with the model's ratio fixed) and inverse-Compton templates are the GALPROP v54 sky maps of the Ackermann et al. (2012) interstellar-emission model in the baseline configuration of Totani (2025) (files `*_54_0e7e0006`, `Totani_paper_check/make_templates/build_gas_template.py`, `build_ics_template.py`). This is a 2D (R, z) azimuthally symmetric propagation model. The published fit (fig6) uses: `gas_psf`, `ics_psf`, `iso` (isotropic, free per bin), `ps` (4FGL point sources), `loopA_psf`, `loopB_psf` (Loop I shells), `fb_pos`, `fb_neg` (data-driven flat Fermi Bubbles, positive and negative parts, `build_bubbles_templates.py`) and the halo `nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf` (NFW rho^2, r_s = 21 kpc).

The published fig6 set (without the bubble templates in BM).

## Limitations

- Statistical errors only, template-level, within the stated foreground model. 2 Delta lnL is a diagnostic, not a significance.
- Different masks use different pixels, so likelihoods are not compared across masks, only halo shifts.
- C has a recorded exception: the default-mask rerun is not within 1% of the published fit in every bin (`C_mask_stress.json : check_default_vs_fig6`, NOTES sec. 14).
- BM: in the Cholis-footprint variant the Asimov mock contains our bubble flux where it leaks outside their footprint, which the fit cannot model.

## Status and headline numbers

Registry state: C: final, BM: staged. Values below are read from the report JSONs by `common/collect_results.py` (p50 [p16, p84] where three numbers). Regenerate with `python3 robustness/common/collect_results.py summary`.

| test (state) | quantity | value | read from |
|---|---|---|---|
| C (final) | C default rerun within 1% of fig6 in every bin | no | `robustness/masking/C_mask_stress.json : check_default_vs_fig6.within_1pct_every_bin` |
| C (final) | C all_r1 halo shift, 10-40 GeV sum | +0.014 | `robustness/masking/C_mask_stress.json : masks.all_r1.halo_10_40GeV_sum.rel_delta` |
| C (final) | C t3e10_rflux halo shift, 10-40 GeV sum | -0.044 | `robustness/masking/C_mask_stress.json : masks.t3e10_rflux.halo_10_40GeV_sum.rel_delta` |
| C (final) | C t1e9_r1 halo shift, 10-40 GeV sum | -0.033 | `robustness/masking/C_mask_stress.json : masks.t1e9_r1.halo_10_40GeV_sum.rel_delta` |
| C (final) | C every task N/tau >= 50 | yes | `robustness/masking/C_mask_stress.json : convergence.all_ge_50` |
| BM (staged) | halo preference, our Bubble footprint masked, 10-40 GeV | not yet (file absent) | `robustness/masking/BM_significance.json : pairs.fbflat.band_10_40` |
| BM (staged) | halo preference, Cholis E + Cocoons footprint masked, 10-40 GeV | not yet (file absent) | `robustness/masking/BM_significance.json : pairs.cholisE.band_10_40` |

## Reproduce

```bash
cd Totani_reanalysis
python3 robustness/common/collect_results.py fetch   # cached chains from the cluster
python3 robustness/common/collect_results.py status --tests C BM
python3 robustness/common/collect_results.py gates --tests C BM
python3 robustness/common/collect_results.py report --tests C BM
python3 robustness/make_money_plots.py --analysis masking
```

## Money plot

`figures/masking_money.pdf` (and `.png`). (a) the halo spectrum under each mask (C, solid) and with the Bubbles masked (BM, dashed, once run). (b) the halo shift against the default mask, per bin, in percent.

## Files

- Scope (criteria fixed before running): `the scope note`, `the scope note`
- Lab notebook: `../the working notes (not distributed)`
- Run identifiers carry a historical `r2_` prefix. They name result folders on the cluster and in `$R2_CACHE`.
