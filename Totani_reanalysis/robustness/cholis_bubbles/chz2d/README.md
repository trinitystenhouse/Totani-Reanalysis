# Stage C2D: Cholis, Hu & Zhong (2026) in their own setup

Re-derives, in 2D and at their resolution, the templates their published numbers are quoted against
(0.1 deg, CLEAN FRONT, weeks 9-882, 16 bins from 0.275 GeV), and checks their Tables V, VII, VIII and IX.
Scope and gates: `../the scope note`, section "Stage C2D" (28 Oct 2026).

All commands from the cluster mini repo root (`cluster_run_tree`), after staging with
`stage_chz2d_to_cluster.sh` from the Mac. `J=Totani_reanalysis/robustness/cholis_bubbles/chz2d/jobs`.

| Step | Where | Command | Time |
|---|---|---|---|
| 0 | login node, once | `bash $J/chz2d_00_setup.sh` (Miniforge + conda env `chz2d` with Fermitools) | 10-30 min |
| 0b | compute | `qsub $J/chz2d_tests.qsub` (14 unit tests, synthetic data) | ~10 min |
| 1 | login node, tmux | `bash $J/chz2d_01_download.sh 9 120` (weekly photon files + spacecraft) | hours |
| 2 | compute | `qsub -t 9-120:8 $J/chz2d_02_filter.qsub` (gtselect, deletes raw after checks) | ~1 h |
| | | repeat 1-2 in batches up to week 882 (raw files are a few hundred MB each) | |
| 3-8 | compute | `bash $J/submit_chz2d.sh` (mktime + counts cube, ltcube x24, exposure + PSF; 2D: 10 templates, fits + validation, geometry scan; each 3D model in `CHZ2D_3D` (default sa50_r12): its gas/ICS, fits, geometry scan) | ~2-3 days |
| 9 | compute | after a scan: `qsub -v CHZ2D_NAMES="chz_cocoons_scan_<fg> chz_inner_scan_<fg>" -t 1-2 $J/chz2d_06_templates.qsub` (production templates of the re-derived set, their setup) | ~1 h |
| 10 | compute | the re-derived geometry in OUR setup with the halo: `qsub -v CHZ_SCAN=fermi_data/chz2d/results/chz2d_scan_<fg>.json,CHZ_MODELS=sa50_r12 Totani_reanalysis/robustness/cholis_bubbles/jobs/chz_ours_prep.qsub`, then the manifest it prints | |

Outputs in `fermi_data/chz2d/`: `products/` (events, ccube, ltcube, all-sky exposure, PSF tables,
`products.md5`), `templates/` (`mu_<name>_counts.fits`, `_psf_counts.fits`, `mu_<name>.json`),
`results/` (`chz2d_products.json`, `chz2d_mask.json`, `chz2d_fits.json`, `chz2d_validation.json`).

Disk: the raw weekly files are all-sky and every class, so download in batches and let the filter job
delete each raw file after its checked gtselect (`CHZ2D_MIN_FREE_GB`, default 100, stops the download
early). Filtered weeks, the merged event file and the cubes need a few tens of GB.

Templates (`chz2d.py templates --name list`): `chz_cocoons_pub`, `chz_flat_E`, `chz_flat_Su2010`,
`chz_inner_pub`, `gas_slz6r20`, `hle_g1`, `ics_slz6r20`, `iso_modelA`, `loopI_bright`, `loopI_dim`.
Fit models (`chz2d.py fit`): `m7_su_hle`, `m7_E_hle`, `m8_E_hle_coc`, `m8_E_final`, `m8_su_final`,
`m9_E_final_hle`; `report` compares their differences with -444, -572, -3998, -5018, -120 and the
final model's spectra with Table IX.

Their template set ("Cholis set") = Flat Bubbles (edges E), Inner Bubbles, Cocoons. In our setup,
`../chz_ours.py` builds it at production grade (cholis_geometry.py on our grid) and runs the 2 x 2:
{no halo, halo} x {Cholis set, our bubbles}; `chz_ours.py matrix` gives the halo preference with each and
the bubbles comparison with and without the halo. The A8/DA8 fits with their public maps are the
PRELIMINARY Cholis set.

the cluster moves to Slurm in the week of 16 or 23 Nov; these are SGE scripts.

## Weeks HEASARC does not have (29 Oct 2026)

Week 512 (the March 2018 Fermi safe mode) is not in the HEASARC weekly archive, and neighbouring weeks may be missing too. Their weeks
9-882 contain the same gap, so both analyses lack it. `chz2d_01_download.sh` no longer stops on such a week: it logs it to
`$CHZ2D_RAW/missing_weeks.txt` (one line per week, the 3-digit week then the reason) and carries on. A logged week is expected-absent
for `chz2d_02_filter.qsub`, `chz2d_03_select_bin.qsub` (which still fails for a week that is neither filtered nor logged) and
`submit_chz2d.sh` (which checks every week 9-882 is filtered or logged before it submits). The shared helper is `jobs/chz2d_weeks.sh`.
To check on the cubes: the live time of the gap must not enter the exposure (gtmktime builds the GTI from the spacecraft file, which
should hold no good time in safe mode).

Staging: the download script is read by bash while it runs, so it must not be overwritten on the cluster while downloads run. Stage it
only after `ps -u $USER | grep chz2d_01_download` shows nothing. `stage_chz2d_to_cluster.sh` leaves it out unless
`CHZ2D_STAGE_DOWNLOAD=1`.

## The geometry scan rule (29 Oct 2026)

`chz2d.py scan` follows the Stage G rule now in force (the scope note, "Stage G rule change" and "Stage G coarse results and
refinement", 28 Oct, and the per-outline decision of 29 Oct), with `cholis_stagec`'s own helpers (`PARAMS`, `grid`, `G_LIMITS`,
`_next_edge_value`, `_is_at_limit`, `OUTLINES`) imported:
- coarse scan: a grid is extended past an edge where the best value sits until it is interior or a limit is reached (lengths >= 0.1 kpc,
  emissivity ratio >= 1, pitch in [0, 90]); when a full step would cross a limit the limit itself joins the grid once, so a parameter is
  "at its limit" only if the limit was evaluated and was best. Passes until one moves no parameter by more than one step (at least two,
  at most `--max-passes`, default 6);
- refinement: grids of the coarse step / 3 centred on the result, same rules, at most four passes. The coarse result stays under
  `coarse` in the state file;
- `--outline E|Su2010|hand`: the Flat outline during the refinement, with the Inner Bubbles clipped to it. `Su2010` and `hand` write
  `chz2d_scan_<fg>_<outline>.json` from the SAME coarse geometry as E and are compared best against best (each file's `m2lnL_final`);
- `--rule 27oct --passes N` is the old rule (fixed grids, N passes) and `--no-refine` stops after the coarse scan. A finished 27 Oct
  file is left alone unless `--resume`, which continues it under the 28 Oct rule.
State file layout and checkpointing (after every parameter, resumable) are Stage G's.
