# Cholis, Hu & Zhong (2026) bubble components

**Question.** Do the Flat Bubbles, Inner Bubbles and Cocoons of Cholis, Hu & Zhong (2026, arXiv:2610.10695) remove the halo when used in our fit?

## Method

A7 compares their region-by-region results with ours. A8 puts their three components into our pixelwise fit three ways: (i) added to our bubble templates, (ii) replacing our `fb_pos`/`fb_neg`, (iii) replacing them with the six-piece A5 halo. Each component has a free non-negative coefficient per bin. A8N is variant (ii) without the halo, for 2 Delta lnL. A8F is the published no-halo fit rerun on these pixels: it reproduced the published value at k04, which confirmed the published fig6 and fig4 fits already use these pixels, so it is not needed beyond that check.

Pixelwise Poisson likelihood sampled with emcee (64 walkers, up to 60,000 steps, early stop at N/tau >= 50), one fit per energy bin, 13 log bins from 1.16 GeV to 1.06 TeV (k04-k06 = 10-40 GeV). ROI |l| <= 60, 10 <= |b| <= 60, mask `mask_sources_combined_edep.fits` (the mask of the published pixelwise fits) unless stated. The halo coefficient may go negative.

## Template set

**Foregrounds: 2D GALPROP.** The gas (pi0 decay plus bremsstrahlung, one template with the model's ratio fixed) and inverse-Compton templates are the GALPROP v54 sky maps of the Ackermann et al. (2012) interstellar-emission model in the baseline configuration of Totani (2025) (files `*_54_0e7e0006`, `Totani_paper_check/make_templates/build_gas_template.py`, `build_ics_template.py`). This is a 2D (R, z) azimuthally symmetric propagation model. The published fit (fig6) uses: `gas_psf`, `ics_psf`, `iso` (isotropic, free per bin), `ps` (4FGL point sources), `loopA_psf`, `loopB_psf` (Loop I shells), `fb_pos`, `fb_neg` (data-driven flat Fermi Bubbles, positive and negative parts, `build_bubbles_templates.py`) and the halo `nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf` (NFW rho^2, r_s = 21 kpc).

The published fig6 set, with their components `cholis_flatE_psf`, `cholis_inner_psf`, `cholis_cocoons_psf` converted from their Zenodo record 23199004 (CC BY 4.0) by `common/a8_cholis_templates.py`.

## Limitations

- Statistical errors only, template-level, within the stated foreground model. 2 Delta lnL is a diagnostic, not a significance.
- **Not their template set.** Their analysis used their own 2D GALPROP foreground models, which we do not reproduce. We use their bubble components inside our foreground model. In (ii) their components REPLACE our bubble templates, in (i) they are ADDED to ours.
- Their components were derived as residuals against their own foregrounds, so part of what they describe may be specific to that foreground model.
- The public maps are 0.25 deg Cartesian pixels without PSF smoothing, and all three share one spectral shape. Their fits used 0.1 deg pixels. The geometry matches their best-fit tables (Cocoons and Inner Bubbles parameters, edges E). Edges are therefore placed to about 0.125 deg here. Comparisons of fit quality between their bubbles and ours should say 'with the public templates'.
- Their maps carry almost no flux above about 370 GeV, so the top two bins do not test them.

## Status and headline numbers

Registry state: A7: final, A8: partial, A8N: partial, A8F: final. Values below are read from the report JSONs by `common/collect_results.py` (p50 [p16, p84] where three numbers). Regenerate with `python3 robustness/common/collect_results.py summary`.

| test (state) | quantity | value | read from |
|---|---|---|---|
| A7 (final) | A7 A2 d/c, 10-40 GeV | 1.54 [1.45, 1.64] | `robustness/cholis_bubbles/A7_cholis.json : A2.band.10-40.d/c` |
| A7 (final) | A7 A2 e/c, 2-10 GeV | 3.76 [3.46, 4.08] | `robustness/cholis_bubbles/A7_cholis.json : A2.band.2-10.e/c` |
| A7 (final) | A7 A1 d/c, 10-40 GeV (shared foregrounds) | 1.16 [1.14, 1.18] | `robustness/cholis_bubbles/A7_cholis.json : A1.band.10-40.d/c` |
| A7 (final) | A7 A5 d/c, 10-40 GeV (shared foregrounds) | 1.08 [1.05, 1.11] | `robustness/cholis_bubbles/A7_cholis.json : A5.band.10-40.d/c` |
| A8 (partial) | A8 Asimov gates (ii) and (iii) | not yet (key 'fits' absent) | `robustness/cholis_bubbles/A8_cholis_templates.json : fits.asimov_pass` |
| A8 (partial) | A8 (ii) halo / fig6 at 20.8 GeV | not yet (key 'fits' absent) | `robustness/cholis_bubbles/A8_cholis_templates.json : fits.data.ii.k05.halo_over_fig6` |
| A8 (partial) | A8 (iii) b20-60 l0-20 / b10-20 l0-20, 10-40 GeV (joint) | not yet (key 'fits' absent) | `robustness/cholis_bubbles/A8_cholis_templates.json : fits.data.iii_ratio_10_40_joint.b20_90_l00_20` |
| A8 (partial) | A8 (ii) 2 Delta lnL vs fig6 at 20.8 GeV (diagnostic) | not yet (key 'fits' absent) | `robustness/cholis_bubbles/A8_cholis_templates.json : fits.data.ii.k05.two_dlnL_vs_fig6` |
| A8N (partial) | halo preference with their bubbles, (ii) vs (ii) no halo, 10-40 GeV | 127.6 | `robustness/cholis_bubbles/A8N_significance.json : pairs.ii_cholis.band_10_40` |
| A8N (partial) | same, Wilks equivalent for 3 dof (diagnostic) | 10.90 | `robustness/cholis_bubbles/A8N_significance.json : pairs.ii_cholis.band_10_40_wilks_sigma` |
| A8N (partial) | halo preference with our bubbles, published fig6 vs fig4, 10-40 GeV | 926.7 | `robustness/cholis_bubbles/A8N_significance.json : pairs.published_ours.band_10_40` |
| A8N (partial) | (ii) vs no halo per bin k03-k07 | k03 43.25, k04 41.94, k05 66.56, k06 19.08, k07 23.66 | `robustness/cholis_bubbles/A8N_significance.json : pairs.ii_cholis.per_bin` |

## Reproduce

```bash
cd Totani_reanalysis
python3 robustness/common/collect_results.py fetch   # cached chains from the cluster
python3 robustness/common/collect_results.py status --tests A7 A8 A8N A8F
python3 robustness/common/collect_results.py gates --tests A7 A8 A8N A8F
python3 robustness/common/collect_results.py report --tests A7 A8 A8N A8F
python3 robustness/make_money_plots.py --analysis cholis_bubbles
```

## Money plot

`figures/cholis_bubbles_money.pdf` (and `.png`). (a) the halo spectrum with their components added (i) and replacing ours (ii), against the published halo. (iii) appears once its 10-40 GeV bins exist. (b) 2 Delta lnL of the halo against no halo on the same pixels: with our bubbles (published fig6 against fig4) and with theirs ((ii) against (ii) without the halo).

## Files

- Scope (criteria fixed before running): `the scope note`
- Lab notebook: `../the working notes (not distributed)`
- Run identifiers carry a historical `r2_` prefix. They name result folders on the cluster and in `$R2_CACHE`.
