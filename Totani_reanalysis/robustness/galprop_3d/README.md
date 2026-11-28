# 3D GALPROP foregrounds

**Question.** Does the halo survive when the 2D foregrounds are replaced by 3D GALPROP v57 models (3D gas, spiral-arm cosmic-ray sources, and a 3D radiation field), with our own bubbles re-extracted against each model, and with the Cholis et al. bubble components in their place?

## Method

GALPROP v57 is run on the cluster for the models of Porter, Johannesson & Moskalenko (2017) and Johannesson, Porter & Moskalenko (2018): SA0, SA50 and SA100 (3D gas, `3Dgas_*_arms_final_nf`), each with the R12 and the F98 3D radiation field, plus the same models with the standard 2D radiation field as a control. Priority order: SA50 R12 (headline), SA50 F98, SA0 R12, then the rest (`da8_configs.TIERS`). Per model, `d3_pipeline.py` converts the sky maps to templates, re-extracts our Fermi-bubble templates with Totani's Stage-2 procedure, and compares them with his (Totani 2025 Sec. 3.1) as a ladder: our reproduction of his templates, the same 2D model through the grid converter, the same model rerun in v57, then each 3D model. Then two fits per model: our own (the fig6 setup with the model's gas, ICS and bubbles, with and without the halo, after an Asimov gate) and the Cholis et al. version (DA8: their three components in place of our bubbles, `da8_configs.py`, headline result, gate on SA50 R12).

Pixelwise Poisson likelihood sampled with emcee (64 walkers, up to 60,000 steps, early stop at N/tau >= 50), one fit per energy bin, 13 log bins from 1.16 GeV to 1.06 TeV (k04-k06 = 10-40 GeV). ROI |l| <= 60, 10 <= |b| <= 60, mask `mask_sources_combined_edep.fits` (the mask of the published pixelwise fits) unless stated. The halo coefficient may go negative.

## Template set

**Foregrounds: 3D GALPROP v57** for gas and ICS, one set per model (labels `gas_v57_<model>_psf`, `ics_v57_<model>_psf`). **Radiation field: 3D** (R12 or F98, Porter et al. 2017) for the six headline-grid models, the 2D standard ISRF for the four control models. **Bubbles:** our `fb_pos`/`fb_neg` re-extracted against each model (`fb_pos_v57_<model>`) for our own fit, the Cholis et al. Flat Bubbles (edges E), Inner Bubbles and Cocoons (their published templates, fixed) for DA8. Halo, isotropic, point sources and Loop I as fig6.

## Limitations

- Statistical errors only, template-level, within the stated foreground model. 2 Delta lnL is a diagnostic, not a significance.
- No 3D results exist yet (26 Oct 2026). The 3D-ISRF GALPROP runs start after the cluster storage upgrade.
- The 3D models differ from Totani's SL_Z6_R30_T150_C2 in cosmic-ray sources and propagation as well as in gas and radiation field, so the bubble ladder separates converter, code version and model, not 2D from 3D alone.
- DA8 keeps the Cholis et al. geometry fixed (derived on a 2D foreground). Re-deriving it on 3D foregrounds is out of scope.
- GALPROP code and data are not kept in this repo (licence). The run scripts are not distributed.

## Status and headline numbers

Registry state: D: staged, DA8: planned. Values below are read from the report JSONs by `common/collect_results.py` (p50 [p16, p84] where three numbers). Regenerate with `python3 robustness/common/collect_results.py summary`.

No headline numbers are registered for this analysis yet.

## Reproduce

```bash
cd Totani_reanalysis
python3 robustness/common/collect_results.py fetch   # cached chains from the cluster
python3 robustness/common/collect_results.py status --tests D DA8
python3 robustness/common/collect_results.py gates --tests D DA8
python3 robustness/common/collect_results.py report --tests D DA8
# per model, in priority order (see d3_pipeline.py --help): templates, bubbles, register, configs, manifest
python3 robustness/galprop_3d/d3_pipeline.py compare-bubbles   # bubbles against Totani (2025)
python3 robustness/galprop_3d/da8_configs.py manifest --tier 1  # Cholis et al. version, headline tier
```

## D2 validation of GALPROP v57 (`d2_validate.py`, brief B1, 29 Oct 2026)

Runs on the cluster, where the GALPROP outputs are (`galprop/runs/out/<run>`). Stage it with `stage_D2_to_cluster.sh` (in the
`cluster_run_tree` mirror), find the units, NSIDE and ORDERING of the first real v57 output with `gp_check_outputs.py`, then
`jobs/d2_validate.qsub` with `STEP=v57`, `STEP=fig8` (`PAIR_A`, `PAIR_B`) and `STEP=report`. Nothing about the v57 file layout is assumed:
`galprop_v57_io.read_skymap` checks NSIDE, ORDERING, the energy grid and the layout, and the declared units must agree with the spectral slope.

| Leg | What | Verdict |
|---|---|---|
| v54 | WebRun run of `SL_Z6_R30_T150_C2` against the downloaded 2012 maps | SKIPPED: no WebRun id is on record anywhere in the repo. Pass `--webrun-dir` and `--webrun-id` once a run exists |
| v57 | `baseline2012` against the 2012 maps, |b| >= 10, 10-40 GeV: pi0+bremss and IC each within 20% for the ROI-integrated flux AND the median pixel ratio | computed (PASS or FAIL, both numbers written, offsets by latitude band and plane) |
| Fig. 8 | (SAb - SAa)/SAa of the total intensity at 1.18 and 78.5 GeV against the digitised Porter et al. 2017 Fig. 8 (sign agreement, (ours - theirs) in digitisation levels, saturated pixels censored) | NOT decided here: every pair's verdict is null until the authors chooses (the decision log) |

Fig. 8 is GALPROP v56 with the standard 2D ISRF and the standard 2D ring gas, so no pair of ours is exactly it. `sa0,sa50` (standard ISRF, 3D gas)
is the closest and `sa0_r12,sa50_r12` is reported beside it for reference. The exact pair needs SA0 with 2D ring gas and the standard ISRF
(one GALPROP run, about 3.5 h and 151 GB on the cluster). Our v57 energy grid starts at 50 MeV, so the 10.6 MeV plane of Fig. 8 cannot be
computed and is reported as not available (nothing is extrapolated). Outputs: `D2_v57_leg.json`, `D2_fig8_<a>_<b>.json`, `D2_validation.json`,
`D2_report.md`, figures in `figures/`. Tests: `tests/test_d2_validate.py` (synthetic GALPROP-style HEALPix files).

## Money plot

No money plot yet: no 3D-foreground fit has run. The bubble ladder figure is `figures/D3_bubbles_ladder.pdf` once the first model's bubbles exist.

## Files

- Scope (criteria fixed before running): `the scope note`, `the scope note`
- Lab notebook: `../the working notes (not distributed)`
- Run identifiers carry a historical `r2_` prefix. They name result folders on the cluster and in `$R2_CACHE`.
