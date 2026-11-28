# Robustness tests of the 20 GeV halo excess

Each analysis has its own folder: scripts, report JSONs, scope (pass criteria fixed before
running), a README stating its template set and limitations, and `figures/` with a money plot.

| analysis | question | tests | foregrounds | money plot |
|---|---|---|---|---|
| [`latitude_bands`](latitude_bands/README.md) | does the halo normalisation change with latitude? | A1, A2, A3 | 2D GALPROP | yes |
| [`psi_shells`](psi_shells/README.md) | is it spherically symmetric about the Galactic Centre? | A4 | 2D GALPROP | yes |
| [`longitude_split`](longitude_split/README.md) | where in \|b\| x \|l\| is it, north against south, without Loop I? | A5, A5b | 2D GALPROP | yes |
| [`ics_longitude`](ics_longitude/README.md) | is the longitude structure an ICS-template artefact? | A5c | 2D GALPROP | yes |
| [`ring_profile`](ring_profile/README.md) | which profile fits the rings? injected electrons instead of a halo? | A6, A6b | 2D GALPROP | yes |
| [`cholis_bubbles`](cholis_bubbles/README.md) | do the Cholis et al. (2026) bubble components remove the halo? | A7, A8, A8N, A8F | 2D GALPROP (ours) | yes |
| [`point_sources`](point_sources/README.md) | can unresolved faint sources make a halo? | B | 2D GALPROP | yes |
| [`masking`](masking/README.md) | does the halo depend on source masking, or on the Bubble region? | C, BM | 2D GALPROP | yes |
| [`galprop_3d`](galprop_3d/README.md) | does it survive 3D GALPROP foregrounds (and a 3D radiation field)? | D, DA8 | 3D GALPROP v57 | not yet |
| [`cascade_spectra`](cascade_spectra/README.md) | can a light-mediator cascade spectrum explain it? | WP4 | (halo spectrum only) | yes |

Every number is statistical only, template-level, within the stated foreground model.
2 Delta lnL is a diagnostic, not a significance.

## Getting the results

```bash
cd Totani_reanalysis
python3 robustness/common/collect_results.py fetch      # copy finished chains and logs from the cluster mount
python3 robustness/common/collect_results.py status     # what is done, missing, failed, with resubmit commands
python3 robustness/common/collect_results.py gates      # each test's gate (Asimov or convergence)
python3 robustness/common/collect_results.py report     # run every report whose gate passes
python3 robustness/common/collect_results.py summary    # RESULTS_STATUS.md: every headline number with its file and key
python3 robustness/make_money_plots.py --all            # one money plot per analysis
```

Run `fetch` before `status`: `status` reads the cached logs only.

## Layout

- `<analysis>/`: the analysis's scripts, report JSONs, `README.md`, `figures/`.
- `common/`: shared code, `results_registry.yaml` (one entry per test: runs, gate, report steps,
  headline numbers, `dir:` = its analysis folder), `collect_results.py`, `money_plot.py`,
  `pair_dlnl_report.py`, and `rpaths.py`, which defines the layout once.
- New paper figures go to `Totani_reanalysis/figures/paper_plots/` (`rpaths.PAPER_PLOTS_DIR`).
- Generated figures are not committed (unpublished results, public repo).
- Run identifiers carry a historical `r2_` prefix. They name result folders on the cluster and in
  `$R2_CACHE`, and are kept unchanged.
