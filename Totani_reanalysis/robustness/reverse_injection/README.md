# Reverse injection test (pre-registered 26 Nov 2026)

Pre-registration: `halo-excess/the pre-registration note`. Nothing here sets or changes a criterion. Statistical only, template level, noiseless mocks, consistency not detection.

Question: does a sky of our baseline foregrounds, our bubbles and a flat-spectrum bubble interior, with NO halo, make the rho^2 halo template (fitted as the data are, with no interior template) return a spectrum peaking in the 20.8 GeV bin?

## Files

- `reverse_injection.py`, subcommands `build`, `fit`, `gate`, `report` (and `inputs`, which writes `INPUTS.md`).
- `tests/test_reverse_injection.py`, run with `python -m pytest tests -q -p no:cacheprovider` (9 tests).
- `INPUTS.md`, every input file with size and md5 (81 files, about 1.0 GB, of which about 0.62 GB are the 13 templates). Copy only these.
- Outputs, under `--work` (default `work/` beside the script): `mocks/{G1,G2,G3,V0,V1}.npz`, `data_deterministic.json`, `input_md5.json`, `fits/<mock>/kNN.json`, `gate.json`. `report` writes `REVERSE_INJECTION.json` beside the script, with the script md5, every input md5 and the date.

## What each step does

1. `build`: Asimov mocks. G1 `r2_bint_fbflat_nohalo`, G2 `r2_bint_chzflatE_nohalo`, G3 `r2_chzb_44c35636_ii_nohalo_fig6` (all 13 bins), V0 (the fitter's own no-halo fit `r2_fig4_edep`, k04-k06) and V1 (G1 plus the data's deterministic halo coefficient from quick_global fig6, k04-k06). Truth is the stored f_ml times the templates inside the fit pixels, the data outside them (the `null_mocks.build_mock` rule). It also extracts the data's deterministic halo coefficients from the quick_global files.
2. `fit`: the deterministic global fit of Sec. II C (`run_global_fit.fit_global_one_bin`, phi-space scaling, Fisher errors, labels as the quick_global runs carry them), on the `r2_mask_default` templates (rho^2 halo free in sign, no interior template), plus the no-halo twin (the `r2_fig4_edep` templates) for 2 Delta lnL. One task per mock and bin, so `--workers N` parallelises over tasks. Tasks whose json exists are skipped unless `--force`.
3. `gate`: V0 (|halo| <= 0.01 in each of k04-k06) and V1 (recovered within 10% of injected in each of k04-k06). Exit code 2 if either fails.
4. `report`: refuses unless `gate.json` exists and says pass. Per generator: induced halo coefficient and Fisher sigma per bin beside the data's, the 10-40 GeV sum as a fraction of the data's, the peak bin (argmax over k00-k12 of the coefficient), 2 Delta lnL over 10-40 GeV, and the pre-registered statement chosen by the outcome. It sets `mcmc_followup_G1_k03_k07` true when G1 peaks in k05.

## Run on the workstation

Layout (any folder `R`, no whole `fermi_data`): `R/fermi_data/totani/processed/{counts_ccube_1000to1000000.fits, expcube_1000to1000000.fits}` and `.../templates/` with only the templates and the mask listed in `INPUTS.md`, `R/configs/*.json` (the five configs, `base_pixelwise.json`), `R/r2cache/<run>/mcmc_results_kNN.npz`, `R/quick_global/global_fit_kNN.npz`, `R/code/` (`run_global_fit.py`, `mcmc_helper.py`) and `R/shared/totani_helpers/` (`__init__.py`, `totani_io.py`, `fit_utils.py`). Config paths such as `../../../fermi_data/...` are re-rooted to `--data-root`. There is no rsync on the workstation, so copy with tar over ssh.

```
PY=python
A="--work R/work --data-root R --cfg-dir R/configs --cache R/r2cache --qg-dir R/quick_global --code-dir R/code --shared R/shared"
$PY reverse_injection.py build $A
$PY reverse_injection.py fit --only V0 V1 --workers 4 $A
$PY reverse_injection.py gate $A          # stop here if it does not print PASS
$PY reverse_injection.py fit --only G1 G2 G3 --workers 6 $A
$PY reverse_injection.py report $A
```

Running the gate fits before the generator fits keeps G1-G3 unread until the gates pass (`report` is the only step that reads them, and it refuses on a failed gate). Alternatively build on the Mac and copy `work/mocks` and `work/data_deterministic.json`, in which case the stored fits and quick_global files are not needed on the workstation (the report's input md5 then comes from the Mac build).

Memory: one process peaks near 1.2 GB (Mac, measured), so `--workers 6` is about 7 GB, well inside the workstation's 16 GB limit. Timing on the Mac: G1 build 4 s, one G1 k05 fit (halo and twin) 1.9 s. `--include-data-refit` adds a same-template-build deterministic fit of the real data (a diagnostic, see the caveat below, no criterion uses it).

## Caveat the pre-registration does not mention

The stored quick_global fig6 files, from which V1 takes its injected coefficient and which the Reading compares against, were written on 5 Aug (see `the internal brief`), before the 12 Aug template rebuild. The mock fits use today's templates. The comparison is therefore not strictly like with like. As pre-registered, the code uses quick_global. `fit --include-data-refit` and `fits/data/` give the same-build data fit if the master wants to see the size of the difference.
