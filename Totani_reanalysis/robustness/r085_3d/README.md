# r085_3d: the 3D members with the Sun at R0 = 8.5 kpc in every template (B12)

Scope, criteria and expectations (fixed before any result): `the scope note`. Code: `r085_3d.py`. Held chains: `jobs/`.
Registry entries `R085_3D_OURS` and `R085_3D_CHZ`, category `r085_3d`: always compared with the same member at 8.0, never mixed into
the 8.0 envelope. Statistical only. GALPROP v57 validation (D2) not passed. Stage C1 failed on our setup (+292 vs their -572); C2D pending.

## Staging (laptop to the cluster, from `Totani_reanalysis/`'s parent, the repo root)

```
scp fermi_data/totani/processed/templates/mu_nfw_NFW_g1_rho2.5_rs21_R08.5_rvir402_ns2048_normpole_pheno_counts.fits \
    cluster:Scratch/cluster_run_tree/fermi_data/totani/processed/templates/
scp -r Totani_reanalysis/robustness/r085_3d cluster:Scratch/cluster_run_tree/Totani_reanalysis/robustness/
```

The rho^2 template at 8.5 (md5 57a12822...) was staged on 29 Oct for the Sun-position check. `r085_3d.py templates` checks both md5s.

## Submit, from the mini repo root on the cluster

```
bash Totani_reanalysis/robustness/r085_3d/jobs/submit_r085_chain.sh sa50_r12          # prints the validation job id V
R085_VALID_JID=<V> bash .../submit_r085_chain.sh sa50_f98
R085_VALID_JID=<V> bash .../submit_r085_chain.sh sa0_r12
R085_VALID_JID=<V> bash .../submit_r085_chain.sh sa100_r12      # then sa0_f98, sa100_f98, sa50, sa0, sa100, sa50std
```

`R085_DRY=1` prints the commands without submitting. Per model: Cholis configs, Cholis fits (18 tasks, the three models that have
them), bubbles at 8.5, our configs, own fit and no-halo twin (18 tasks), gate prep, gate fits (3 tasks). Fits are `-l h_rt=36:0:0 -l mem=8G`.
SA50 R12 also runs the 8.0 validation of the extraction first and every model's configs wait for it and refuse if it failed.

## After the runs

```
python3 Totani_reanalysis/robustness/r085_3d/r085_3d.py compare-bubbles        # ROI sums and pixel ratios, and the validation
python3 Totani_reanalysis/robustness/common/collect_results.py ...             # R085_3D_OURS, R085_3D_CHZ (gate first)
```

## Tests

`pytest Totani_reanalysis/robustness/r085_3d/tests` (13) and `Totani_reanalysis/robustness/common/tests` (registry).
