# sphericity_3d: does a spherical halo survive with their bubbles, on 3D foregrounds? (test S3D)

The scope is `the scope note` (fixed on 29 Oct 2026, before any run). This folder holds the code that implements it
and changes none of its criteria.

## What it does

Four complete models, each a foreground and a bubble template set, on the same pixels (edep mask, |b| >= 10).
The rho^2 halo of each model's single-halo fit is split three ways with every other component shared:

| ID | Foreground | Bubble set | 2D or 3D | Base config |
|---|---|---|---|---|
| S1 | GALPROP v57 SA50 R12 | ours, re-extracted for this model | 3D | `r2_g3d_own_sa50_r12` |
| S2 | GALPROP v57 SA50 R12 | Cholis set, production grade, published geometry (44c35636) | 3D | `r2_chzb_44c35636_ii_sa50_r12` |
| S3 | GALPROP v57 SA50 R12 | Cholis set, production grade, Stage G re-fitted geometry (a179500e) | 3D | `r2_chzb_a179500e_ii_sa50_r12` |
| S4 | published fig6 | Cholis set, production grade, published geometry (44c35636) | 2D | `r2_chzb_44c35636_ii_fig6` |

Splits: A1 by |b| (`absb`, three pieces), A4 by psi (`psi`, four shells), A5 by |b| x |l| (`lonlat`, six pieces).
A5 is run here for S1 and S3 only. For S2 and S4 the A5 fit is envelope item 2 (`r2_env_*_chzb44c35636_split`,
`cholis_bubbles/chz_envelope.py`) and the report reads those runs. 160 tasks in all (S1 and S3: 39 data and 9
gate tasks each, S2 and S4: 26 and 6).

Each data config is the base config with the halo label replaced by the split's pieces, nothing else changed
(`negative_keys` still matches the pieces because they start with `nfw`). Run names are
`r2_s3d_<combo>_<split>_data` and `_asimov`, with combo `s1`..`s4` and split `absb`, `psi` or `lonlat`.

## Commands

`s3d.py` (run from the mini repo root on the cluster for `plan`, `write`, `gates`, from `Totani_reanalysis/` on the Mac
for `report` and `summary`):

- `plan` lists every run with its bins and which inputs exist. Writes nothing.
- `write` writes the configs, the seed directories (pieces from the base fit's halo f_ml, everything else from the
  base f_ml, falling back to the base config's own seed for bins not yet fitted) and
  `jobs/r2_manifest_S3D_<combo>.tsv`. It refuses to overwrite a config that has different labels.
- `gates` builds the Asimov mock of each combination (its own single-halo f_ml, halo at the fig6 truth
  0.35339 / 0.39684 / 0.30031 at k04-k06, `da8_mock.build_cube`), the Asimov configs and
  `jobs/r2_manifest_S3D_<combo>_gates.tsv`. It refuses if the base fit lacks k04-k06.
- `report --combo sN` checks G0, G1 and G2 first and exits 2 without reading any result unless all pass. Unknown
  N/tau is not a pass. It then writes `S3D_sN.json` (R1 to R4, gates, caveats).
- `summary` writes `S3D_summary.md`, one table, combination by band, fig6-ours first.

Jobs: `jobs/s3d_prep.qsub` runs `write` and `gates` for the combinations in `COMBOS` (comma separated). Staging is
`stage_s3d_to_cluster.sh` in `cluster_run_tree/`.

### Order of submission (Mac, then the cluster)

```
bash "$HALO_LOCAL_DATA/cluster_run_tree/stage_s3d_to_cluster.sh"

cd cluster_run_tree
PREP=Totani_reanalysis/robustness/sphericity_3d/jobs/s3d_prep.qsub
P12=$(qsub -terse -v COMBOS=s1,s2 $PREP | cut -d. -f1)
P3=$(qsub -terse -hold_jid 16611 -v COMBOS=s3 $PREP | cut -d. -f1)
P4=$(qsub -terse -hold_jid 18987 -v COMBOS=s4 $PREP | cut -d. -f1)
# gate arrays, held on the prep job
qsub -hold_jid $P12 -l h_rt=36:0:0 -l mem=8G -v MANIFEST=jobs/r2_manifest_S3D_s1_gates.tsv -t 1-9 jobs/run_r2.qsub
qsub -hold_jid $P12 -l h_rt=36:0:0 -l mem=8G -v MANIFEST=jobs/r2_manifest_S3D_s2_gates.tsv -t 1-6 jobs/run_r2.qsub
qsub -hold_jid $P3  -l h_rt=36:0:0 -l mem=8G -v MANIFEST=jobs/r2_manifest_S3D_s3_gates.tsv -t 1-9 jobs/run_r2.qsub
qsub -hold_jid $P4  -l h_rt=36:0:0 -l mem=8G -v MANIFEST=jobs/r2_manifest_S3D_s4_gates.tsv -t 1-6 jobs/run_r2.qsub
# data arrays, held on the prep job and on the combination's base gate (S1 has none)
qsub -hold_jid $P12            -l h_rt=36:0:0 -l mem=8G -v MANIFEST=jobs/r2_manifest_S3D_s1.tsv -t 1-39 jobs/run_r2.qsub
qsub -hold_jid 8269,8270,$P12  -l h_rt=36:0:0 -l mem=8G -v MANIFEST=jobs/r2_manifest_S3D_s2.tsv -t 1-26 jobs/run_r2.qsub
qsub -hold_jid 16613,$P3       -l h_rt=36:0:0 -l mem=8G -v MANIFEST=jobs/r2_manifest_S3D_s3.tsv -t 1-39 jobs/run_r2.qsub
qsub -hold_jid 8269,8270,$P4   -l h_rt=36:0:0 -l mem=8G -v MANIFEST=jobs/r2_manifest_S3D_s4.tsv -t 1-26 jobs/run_r2.qsub
```

A hold orders the queue and does not test the gate. SGE releases a dependent whatever the held job's exit
status, so the gates are enforced only by `report`. Check the prep job's log first: `write` or `gates` exits
non-zero if a base config, a piece template or a base k04-k06 result is missing, and then the manifests for that
combination are absent.

Reading a result: fetch with `collect_results.py` (registry entries `S3D_S1` to `S3D_S4`, state `planned`), then
`python3 robustness/sphericity_3d/s3d.py report --combo s1` from `Totani_reanalysis/`, then
`make_money_plots.py --analysis sphericity_3d`.

## Reading rules (SCOPE Sec. 5)

R1 latitude ratios, R2 sphericity chi^2 (A5 pieces against the A4 prediction, total covariance, overall with 6 dof
and per latitude row with 3), R3 ring profile p with the halo in the fit (`a6_ring_profile.py` functions on a
`Sky` built from each fit, no change to that script), R4 per band amplitude, P(piece <= 0), ratio to fig6-ours and
peak bin. The survival verdict of the PROPOSED rule is written only when the scope note has a block

```
confirmed:
  F: <number>
```

Without it `survival.status` is `withheld`. This script never edits the scope note.

## Caveats carried with every number

3D: the v57 validation (D2) has not passed (S1 to S3). S2 to S4: the Cholis set carries "Stage C1 failed on our setup
(+292 vs their -572), C2D pending". S3 adds that the geometry was re-fitted on our data at 0.125 deg, not their
setup. Statistical only and template-level. The halo template split is rho^2 throughout, so a non-rho^2 radial
profile shows up as unequal pieces, not as a different template.

## Points to know

- The fig6-ours R1 reference (1.35 [1.26, 1.43] and 1.72 [1.57, 1.86]) is quoted as in the scope note and is the
  independent-percentile convention of the original A1 report. R1 here is computed joint (the same posterior
  sample, as SCOPE Sec. 5 says), and `report` also stores the independent intervals. Name the convention beside
  every quoted interval.
- R3 needs the 3D templates in `fermi_data/totani/processed/templates`. Where they are absent on the Mac the report
  records `R3.status = "not computed"` with the reason, rather than failing, so run `report` on the cluster or after
  fetching the templates for the numbers.
- A data task below N/tau 50 is rerun at 120000 steps. `s3d.py report` does not apply the registry's `replacements`, so rerun in place (move the old result aside first, because `run_r2.qsub` skips a bin that already has one) so that G2 reads the new log.
