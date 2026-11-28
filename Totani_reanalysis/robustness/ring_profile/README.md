# Ring profile and injected-electron replacements

**Question.** Which emissivity profile describes the radial (ring) profile of the excess, and does an injected cosmic-ray electron population do better than a rho^2 halo?

## Method

Ring profiles in 5 deg rings of angle from the Galactic Centre for several versions of the excess: (a) the published no-halo residual, (c) the excess in the halo fit, (e) the A4 shells (primary). Candidate profiles: isotropic, NFW rho^1, rho^2, rho^2.5, injected electrons with diffusion-loss length 6 kpc and 3 kpc (bulge ISRF), and a CMB-only control. A6b adds pixelwise fits in which each injected template replaces the halo (`r2_ringfit_*`, 10-40 GeV).

Pixelwise Poisson likelihood sampled with emcee (64 walkers, up to 60,000 steps, early stop at N/tau >= 50), one fit per energy bin, 13 log bins from 1.16 GeV to 1.06 TeV (k04-k06 = 10-40 GeV). ROI |l| <= 60, 10 <= |b| <= 60, mask `mask_sources_combined_edep.fits` (the mask of the published pixelwise fits) unless stated. The halo coefficient may go negative.

## Template set

**Foregrounds: 2D GALPROP.** The gas (pi0 decay plus bremsstrahlung, one template with the model's ratio fixed) and inverse-Compton templates are the GALPROP v54 sky maps of the Ackermann et al. (2012) interstellar-emission model in the baseline configuration of Totani (2025) (files `*_54_0e7e0006`, `Totani_paper_check/make_templates/build_gas_template.py`, `build_ics_template.py`). This is a 2D (R, z) azimuthally symmetric propagation model. The published fit (fig6) uses: `gas_psf`, `ics_psf`, `iso` (isotropic, free per bin), `ps` (4FGL point sources), `loopA_psf`, `loopB_psf` (Loop I shells), `fb_pos`, `fb_neg` (data-driven flat Fermi Bubbles, positive and negative parts, `build_bubbles_templates.py`) and the halo `nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf` (NFW rho^2, r_s = 21 kpc).

The published fig6 set. Injected-electron templates `hardic_bulge_burst_l_psf` (6 kpc), `hardic_bulge_burst_m_psf` (3 kpc) and `hardic_cmbonly_burst_m_psf` (CMB-only), built by `Totani_paper_check/make_templates/build_hardic_template.py`.

## Limitations

- Statistical errors only, template-level, within the stated foreground model. 2 Delta lnL is a diagnostic, not a significance.
- No candidate is a formally acceptable fit to the band ring profile. The excess is not spherical (`longitude_split`).
- Ring errors ignore PSF-correlated pixels. The deterministic own fits use `mask_sources_combined`, not the edep mask.
- Do not quote an all-bin rho^1 likelihood: `likelihood_all_bins` holds a broken bin (NOTES sec. 20).
- The CMB-only control is ruled out by its energy budget, not by the ring profile.

## Status and headline numbers

Registry state: A6: final, A6b: final. Values below are read from the report JSONs by `common/collect_results.py` (p50 [p16, p84] where three numbers). Regenerate with `python3 robustness/common/collect_results.py summary`.

| test (state) | quantity | value | read from |
|---|---|---|---|
| A6 (final) | A6 validation (a) reproduces the published ring profile | yes | `robustness/ring_profile/A6_ring_profile.json : validation.pass` |
| A6 (final) | A6 p (with offset), fig6 excess, 10-40 GeV | 1.64 | `robustness/ring_profile/A6_ring_profile.json : results.band.c.p` |
| A6 (final) | A6 p (no offset), fig6 excess, 10-40 GeV | 1.98 | `robustness/ring_profile/A6_ring_profile.json : results.band.c_nooff.p` |
| A6 (final) | A6 p (with offset), published no-halo residual, 10-40 GeV | 2.84 | `robustness/ring_profile/A6_ring_profile.json : results.band.a.p` |
| A6b (final) | A6b validation (a) reproduces published chi^2/nu | yes | `robustness/ring_profile/A6b_ring_models.json : validation.pass` |
| A6b (final) | A6b e (A4 shells): rho^2 chi^2/nu | 5.0 | `robustness/ring_profile/A6b_ring_models.json : results.band.e.rho2.chi2nu_off` |
| A6b (final) | A6b e (A4 shells): 6 kpc chi^2/nu | 32.1 | `robustness/ring_profile/A6b_ring_models.json : results.band.e.inj6.chi2nu_off` |
| A6b (final) | A6b f_det own fit: 6 kpc chi^2/nu | 7.8 | `robustness/ring_profile/A6b_ring_models.json : results.band.f_det.inj6.own.chi2nu_off` |
| A6b (final) | A6b f_px own fit: 6 kpc chi^2/nu (needs the replacement fits) | 8.7 | `robustness/ring_profile/A6b_ring_models.json : results.band.f_px.inj6.own.chi2nu_off` |
| A6b (final) | A6b f_px own fit: 3 kpc chi^2/nu (needs the replacement fits) | 16.4 | `robustness/ring_profile/A6b_ring_models.json : results.band.f_px.inj3.own.chi2nu_off` |
| A6b (final) | A6b f_px own fit: CMB-only chi^2/nu (needs the replacement fits) | 3.4 | `robustness/ring_profile/A6b_ring_models.json : results.band.f_px.cmb.own.chi2nu_off` |

## Reproduce

```bash
cd Totani_reanalysis
python3 robustness/common/collect_results.py fetch   # cached chains from the cluster
python3 robustness/common/collect_results.py status --tests A6 A6b
python3 robustness/common/collect_results.py gates --tests A6 A6b
python3 robustness/common/collect_results.py report --tests A6 A6b
python3 robustness/make_money_plots.py --analysis ring_profile
```

## Money plot

`figures/ring_profile_money.pdf` (and `.png`). (a) the halo spectrum under test. (b) 2 Delta lnL against the no-halo fit for the rho^2 halo and for each injected template replacing it, pixelwise, 10-40 GeV. (c) the ring profile of the excess with the rho^2, 6 kpc and CMB-only models (amplitude and offset fitted to the primary version e).

## Files

- Scope (criteria fixed before running): `the scope note`, `the scope note`
- Lab notebook: `../the working notes (not distributed)`
- Run identifiers carry a historical `r2_` prefix. They name result folders on the cluster and in `$R2_CACHE`.
