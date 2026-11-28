# Faint point-source injection

**Question.** Could unresolved point sources below the catalogue threshold produce a halo-like signal?

## Method

Synthetic populations of faint sources are drawn from measured source-count distributions (Zechlin et al. 2016b, Manconi et al. 2020, a millisecond-pulsar model after Calore et al. 2014, and Zechlin scaled by 10) and injected into noise-free mocks of the published model and into the data. The induced halo is measured with the published fit. A deterministic ensemble (`faint_runs/`) plus pixelwise checks on the cluster.

Pixelwise Poisson likelihood sampled with emcee (64 walkers, up to 60,000 steps, early stop at N/tau >= 50), one fit per energy bin, 13 log bins from 1.16 GeV to 1.06 TeV (k04-k06 = 10-40 GeV). ROI |l| <= 60, 10 <= |b| <= 60, mask `mask_sources_combined_edep.fits` (the mask of the published pixelwise fits) unless stated. The halo coefficient may go negative.

## Template set

**Foregrounds: 2D GALPROP.** The gas (pi0 decay plus bremsstrahlung, one template with the model's ratio fixed) and inverse-Compton templates are the GALPROP v54 sky maps of the Ackermann et al. (2012) interstellar-emission model in the baseline configuration of Totani (2025) (files `*_54_0e7e0006`, `Totani_paper_check/make_templates/build_gas_template.py`, `build_ics_template.py`). This is a 2D (R, z) azimuthally symmetric propagation model. The published fit (fig6) uses: `gas_psf`, `ics_psf`, `iso` (isotropic, free per bin), `ps` (4FGL point sources), `loopA_psf`, `loopB_psf` (Loop I shells), `fb_pos`, `fb_neg` (data-driven flat Fermi Bubbles, positive and negative parts, `build_bubbles_templates.py`) and the halo `nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf` (NFW rho^2, r_s = 21 kpc).

The published fig6 set. The injected sources are added to the counts, not fitted as templates.

## Limitations

- Statistical errors only, template-level, within the stated foreground model. 2 Delta lnL is a diagnostic, not a significance.
- The report is blocked by its own validation checks (registry `requires`): the generator checks against the published source counts do not all pass. A recorded decision is needed before the report runs.
- Pixelwise checks cover k04-k06 only, by design.

## Status and headline numbers

Registry state: B: staged. Values below are read from the report JSONs by `common/collect_results.py` (p50 [p16, p84] where three numbers). Regenerate with `python3 robustness/common/collect_results.py summary`.

| test (state) | quantity | value | read from |
|---|---|---|---|
| B (staged) | B check 1 (N(>S_det), Zechlin / Manconi) | zechlin yes, manconi no | `robustness/point_sources/B_faint_sources.json : check1.pass` |
| B (staged) | B check 2 (sub-threshold intensity, Zechlin / Manconi) | zechlin no, manconi yes | `robustness/point_sources/B_faint_sources.json : check2.pass` |
| B (staged) | B check 3 (zero injection) | yes | `robustness/point_sources/B_faint_sources.json : check3.pass` |
| B (staged) | B deterministic Asimov gate | yes | `robustness/point_sources/B_faint_sources.json : gate.pass` |
| B (staged) | B Zechlin p95(Delta) / fig6 at 20.8 GeV, deterministic ensemble | +0.0204 | `robustness/point_sources/B_faint_sources.json : ensemble.tags.zechlin.headline_k05_p95_over_fig6` |
| B (staged) | B pixelwise Zechlin r000 Delta / fig6 at 20.8 GeV | -0.0015 | `robustness/point_sources/B_pixelwise.json : mode_a.zechlin_r000.k05.delta_over_fig6_f_ml` |
| B (staged) | B pixelwise MSP r000 on data, Delta / fig6 at 20.8 GeV | +0.0009 | `robustness/point_sources/B_pixelwise.json : mode_b.msp_r000.k05.delta_over_fig6_f_ml` |

## Reproduce

```bash
cd Totani_reanalysis
python3 robustness/common/collect_results.py fetch   # cached chains from the cluster
python3 robustness/common/collect_results.py status --tests B
python3 robustness/common/collect_results.py gates --tests B
python3 robustness/common/collect_results.py report --tests B
python3 robustness/make_money_plots.py --analysis point_sources
```

## Money plot

`figures/point_sources_money.pdf` (and `.png`). (a) the halo on the data with and without an injected MSP population. (b) the halo induced on the mocks, as a percentage of the reference mock's halo, per bin and population.

## Files

- Scope (criteria fixed before running): `the scope note`
- Lab notebook: `../the working notes (not distributed)`
- Run identifiers carry a historical `r2_` prefix. They name result folders on the cluster and in `$R2_CACHE`.
