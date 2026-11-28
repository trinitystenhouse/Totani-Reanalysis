# envelope/

Scripts, from `Totani_reanalysis/`:

- `envelope.py table` writes ENVELOPE.json and .md (members, gates, N/tau, sidebands).
- `dm_fits.py` writes DM_FITS.json and .md. Its fig6 validation gate runs first.
- `split_ranges.py` writes RANGES_2D_3D.json and .md (the headline 2D and the 3D ranges, kept apart).
- `dm_bin_signs.py` writes DM_BIN_SIGNS.json.
- `dm_common_bins.py` writes DM_COMMON_BINS.json and .md.
- `make_envelope_tex.py --out <file>` writes Table I. Candidates go under `figures/paper_candidates_<date>/`, never into the paper folder.
- `grid_widening_summary.py` writes GRID_WIDENING_2026-11-24.json (provenance, N/tau gate, old against new).

## 2D IEM grid members (added 24 Nov 2026)

it was decided on 24 Nov 2026 to add the 13 other two-dimensional interstellar-emission models to the headline range, with our bubbles re-extracted for each model. The CHZ set is not fitted on them.

- **Fits.** These are the Fig. 7 disk-cut scan fits at |b| >= 10 from the cluster job 23981, with bins k00-k09 only. They stay where they were pulled: `halo-excess/cluster/cluster_run_tree/Totani_reanalysis/mcmc/pixelwise_diskcut/iem_<model>_bubbles_reextracted_bcut10_{rho2,nohalo}/`. Their md5 manifest is `PULL_23981_MD5_2026-11-21.txt` beside `Totani_reanalysis/` in that mirror.
- **Names.** The chain cache (`$R2_CACHE`) holds the symlinks `r2_scan10_<model>_{rho2,nohalo}`, which point at those folders. No data was copied or renamed. The registry test `SCAN10` lists these names, and envelope.py turns each pair into the member `<model>/ours`, in the family "2D IEM grid (Fig. 7 scan, k00-k09)".
- **N/tau.** It comes from the job 23981 logs, which were pulled on 24 Nov into `$R2_CACHE/logs/_pull_23981_2026-11-24/` (md5s in `$R2_CACHE/logs/PULL_23981_LOGS_MD5_2026-11-24.txt`). A log names the scan run, not the symlink, so `envelope.scan_aliases` and `alias_n_tau` map one onto the other. The registry's `fit_job_patterns` include `diskcut_scan` so that these logs are read.
- **Gate.** The rule is the same as for the other 2D envelope runs without an Asimov of their own (`("env",)`).
- **DM fits.** Under the 24 Nov rule in dm_fits.py, a grid member with every bin k00-k09 present and converged enters the mass, sigma v and R ranges (`in_ranges`). Its chi^2/nu is not comparable with the 13-bin members (`chi2_nu_comparable` false), so it enters no chi^2/nu range. Every 13-bin member is treated exactly as before.
- **Not in the grid.** iem_so_z6 is the band-edge member so_z6 and keeps its own runs (`r2_env_so_z6_*`). baseline_rho2 is fig6.

Running these scripts after the November 2026 folder move needs `HALO_LOCAL_DATA` set to a folder in which `r2cache` resolves to `halo-excess/r2/r2cache`, `cluster_run_tree` to `halo-excess/cluster/cluster_run_tree`, and `../pixelwise_mcmc` to `halo-excess/pixelwise_mcmc` (NOTES sec. 38, "Environment fixes needed to rerun"). Without it, the C and A8F gates read NOT READY and fig6/ours drops to pending. The registry paths still need a proper fix by their owner.

Copies of the outputs from before 24 Nov are in `_superseded_20261124_grid/`, with their md5s.
