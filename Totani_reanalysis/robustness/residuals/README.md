# Residual maps and per-region spectra (paper Sec. III H)

Question: with the foreground modelled as well as we can, what does the residual look like before and after a
spherical halo is added, under each template set, and where does the post-halo residual sit (Bubble outline,
latitude)? Brief `the internal brief`, scope `../the scope note` Sec. 4.

Statistical only. 2 Delta lnL and residual amplitudes are template-level diagnostics, never a significance.
Every 3D number carries "GALPROP v57 validation (D2) not passed" until D2 passes. Every Cholis-set number carries
"Stage C1 failed on our setup (+292 vs their -572); C2D pending".

## What it does (`residuals.py`)

- Model of a fit at one bin: sum of f_j mu_j over the pixels the fit used (ROI box, disk cut, extended-source
  mask, data coverage, finite templates), built from the run's config exactly as `run_mcmc.py` builds it. f is the
  posterior median (default) or f_ml (`--coeff ml`). Data are the config's counts.
- `validate`: the model's Poisson lnL at f_ml against the run's stored `loglike_ml`, relative 1e-6. Fails with
  exit code 2 and builds nothing else if it does not hold.
- `maps`: (data - model)/model and (data - model) in E^2 dN/dE (GeV cm-2 s-1 sr-1), per band (1.2-5.6 GeV = k00-k02,
  10-40 GeV = k04-k06, 40-200 GeV = k07-k09), smoothed 1 and 2 deg by normalised convolution over the fit pixels
  (smooth data and model counts separately, then divide, so masked pixels carry no weight). Edges-E (solid) and
  Su et al. 2010 (dashed) outlines overlaid. Rows: no halo, spherical halo. Columns: bands. Paper and conference
  styles through `helpers/plot_style.py`. A band needs every one of its bins fitted, else the panel says
  which are missing.
- `spectra`: E^2 dN/dE of data, model and residual per bin in the six A5 regions (|b| 10-20 or 20-60, |l| 0-20,
  20-40, 40-60) and inside and outside each outline, flux-weighted over the fit pixels, with the Poisson error of
  the data. Written to `RESIDUALS.json`.
- Smoothing is a flat-sky Gaussian in pixels on the CAR grid (|b| <= 60 deg, so the kernel is slightly narrower
  in longitude at high latitude).

## Gates

Nothing is read before its gate passes. `residuals.py gates` writes `gates.json` from the Asimov chain and the logs
only (halo within 1 sigma of the fig6 truth at k04-k06, N/tau >= 50 and known, and N/tau >= 50 on every data task
used). `validate`, `maps` and `spectra` refuse an entry whose verdict is not `pass`.

| entry | halo run | no-halo run | gate |
|---|---|---|---|
| fig6_ours | r2_mask_default | r2_fig4_edep | baseline, first-version recovery of the published fit (no new Asimov) |
| sa50_r12_ours | r2_g3d_own_sa50_r12 | r2_g3d_nohalo_sa50_r12 | r2_g3d_asimov_sa50_r12 |
| fig6_chz44c35636 | r2_chzb_44c35636_ii_fig6 | r2_chzb_44c35636_ii_nohalo_fig6 | r2_chzb_44c35636_ii_asimov_fig6 |
| sa50_r12_chz44c35636 | r2_chzb_44c35636_ii_sa50_r12 | r2_chzb_44c35636_ii_nohalo_sa50_r12 | r2_chzb_44c35636_ii_asimov_sa50_r12 |
| sa50_r12_chza179500e | optional, the re-fitted geometry (B6) | | r2_chzb_a179500e_ii_asimov_sa50_r12 |

## Run

From the repo, conda env `fermi`. The mirror holds counts, exposure, configs and the 2D templates. The v57
(3D) templates are on the cluster only, so the 3D entries need `--root` pointing at a tree that has them.

    python residuals.py gates
    python residuals.py validate fig6_ours:halo:5 fig6_ours:nohalo:5 sa50_r12_ours:halo:5
    python residuals.py spectra
    python residuals.py maps
    pytest tests

Outputs: `figures/resid_<entry>_<fractional|e2_residual>_<1|2>deg_<paper|conference>.pdf|png`, `RESIDUALS.json`,
`gates.json`, `validation.json`.
