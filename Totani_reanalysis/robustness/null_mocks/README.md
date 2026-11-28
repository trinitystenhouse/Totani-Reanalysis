# Cross-foreground null calibration (envelope item 6)

Question: how large a halo and how large a 2 Delta lnL does foreground mismatch alone produce in our fit? The answer
is the null scale quoted beside every data 2 Delta lnL and halo amplitude. Scope `../the scope note`
Sec. 3 (confirmed 29 Oct 2026), brief `../the internal brief`. Statistical only, template level.
3D generators carry "GALPROP v57 validation (D2) not passed". Cholis numbers carry "Stage C1 failed on our setup
(+292 vs their -572); C2D pending".

## Design

- Truth (halo = 0): the no-halo best fit of each generator at f_ml times its templates, in the fit pixels. Pixels
  outside the fit mask keep the data. Generators: SA50 R12 and SA0 R12 (3D, our bubbles), OB-star z6 (our bubbles),
  GIEM-only (one diffuse component, not split), fig6 with the Cholis production set (tag 44c35636).
- Fitters (fig6, rho^2 halo free): `ours` (r2_mask_default, twin r2_fig4_edep) and `chz` (r2_chzb_44c35636_ii_fig6,
  twin ..._nohalo_fig6). Every mock fit has a no-halo twin for the 2 Delta lnL.
- Gate (fixed): the fitter's own no-halo fit as truth, refitted with the halo, returns a halo within 1 sigma of 0
  at k04-k06, N/tau >= 50 and known. `report` and `select-pairs` refuse until `gate.json` says pass.
- Stage 1, Asimov, k03-k07, 10 pairs. Stage 2, 50 Poisson realisations of the two pairs with the largest induced
  halo (dated addition, written before any mock: the mean k04-k06 induced halo coefficient), k04-k06.
- Poisson seeds: `default_rng([20261029, generator index, realisation])`, also stored in each cube header.
- Criterion (`exceeds_null`): data halo amplitude exceeds the largest Asimov-induced amplitude by more than 2 sigma
  (posterior) and the data 2 Delta lnL exceeds the 95th percentile of the Poisson null. The 95th percentile is
  reported only with at least 20 complete realisations.

## Cost (fits, one per task)

| stage | tasks | note |
|---|---|---|
| gate | 6 | 2 fitters x k04-k06, halo fit only |
| 1 | 100 | 10 pairs x k03-k07 x (halo, no halo) |
| 2 | 600 | 2 pairs x 50 x k04-k06 x 2 |

Each task is a 60000-step pixelwise MCMC at `-l h_rt=36:0:0 -l mem=8G` (the 12 h default has killed fits). The wall
time per task is not known here (it ran to 12 h or more for some bins), so the core-hour total is bounded by
706 x 36 h and is more likely a fraction of it. Stage 2 cubes: 50 MB each, 50 per generator.

## Commands (mini repo root on the cluster; staged files: `null_mocks/`, `residuals/residuals.py` and its imports)

1. Gate chain, held:  `bash Totani_reanalysis/robustness/null_mocks/jobs/submit_null_gate.sh`
2. After the gate fits:  `python3 Totani_reanalysis/robustness/null_mocks/null_mocks.py gate --check`
   (needs the pass before anything below).
3. Stage 1 (only after the gate passes):
   `qsub -l h_rt=36:0:0 -l mem=8G -v MANIFEST=jobs/r2_manifest_NULL1.tsv -t 1-100 jobs/run_r2.qsub`
4. `python3 .../null_mocks.py report --stage 1`, then `select-pairs`, then
   `qsub -v NULL_STAGES=2 .../jobs/null_prep.qsub` and
   `qsub -l h_rt=36:0:0 -l mem=8G -v MANIFEST=jobs/r2_manifest_NULL2.tsv -t 1-600 jobs/run_r2.qsub`
   (split `-t 1-300` and `301-600` if the array limit bites), then `report --stage 2`.

Tests: `pytest robustness/null_mocks/tests`.
