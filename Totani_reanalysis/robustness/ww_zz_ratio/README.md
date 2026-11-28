# WW:ZZ channel mix of the electroweak-doublet annihilation fit

Reported check, 5 Nov 2026. the working notes (not distributed) sec. 31 holds the numbers.

**What it tests.** The published WW:ZZ = 2:1 point (587 GeV, sigma v = 1.057e-24 cm^3/s,
R = 4.19) uses the mix of Nomura & Totani (arXiv:2604.05016, Eq. 10), which gives no
derivation. At tree level, for a pure-gauge scalar doublet in the heavy-mass limit,
WW/ZZ = 2 c_W^4: 1.18 (MS-bar, s_W^2 = 0.2312) to 1.21 (on-shell, s_W^2 = 1 - m_W^2/m_Z^2
= 0.223 for m_W = 80.37 GeV), i.e. about 54% WW and 46% ZZ. This agrees with Garcia-Cely, Gustafsson & Ibarra (arXiv:1512.02801).
The derivation is in `Direct_Indirect_Combined/WP3_DECISION_MEMO.md`, sec. 0 item 4.

**How.** `run_wwzz_ratio.py` reruns the published spectral-only scan
(`run_pppc_mass_scan.py --fit global_fig6 --channels WWZZ --halo-reference global_rho2`,
200-point linear grid 20-2000 GeV, Hoof et al. 2020 WW dSph limit) with only the WW fraction
changed. It swaps `_pppc_dnde_from_table` in `figures/plot_pppc_mass_scan.py` for a wrapper at
run time. No shared file is edited.

**Validation.** Ratio 2 reproduces the published `results/pppc_mass_scan/global_fig6/WWZZ/`
summary table row for row (all 200 masses). A pure-WW run through the wrapper reproduces the
published `global_fig6/WW/` table row for row. Both checked 5 Nov 2026.

**Template set and foregrounds.** The published fig6 fit (2D GALPROP 2012 baseline, our
bubbles). Statistical only. The dSph limit is the WW table for every mix, as in the published
run.

**Run.**

```
python robustness/ww_zz_ratio/run_wwzz_ratio.py all
python robustness/ww_zz_ratio/run_wwzz_ratio.py compare
```

Use the `fermi` conda env (numpy 1.26.4, astropy 7.2.0). Outputs in `scans/published_grid/`
(the published grid) and `scans/fine_grid/` (supplementary, 1 GeV steps, 450-750 GeV).
`*.npz` and `*.pdf` are gitignored: their md5s are in `WWZZ_ratio.json`, and the full tables
are in the committed `mass_scan_summary.txt` files.

**Envelope rows (NOTES sec. 31b).** `envelope_wwzz_ratio.py` refits the WWZZ channel of every
member of the committed `envelope/DM_FITS.json` through `envelope/dm_fits.py`, again swapping only
the WWZZ spectrum at run time, and writes `ENVELOPE_WWZZ_ratio.json`. Validation: at 2:1 it
reproduces every stored member row and the 2D and 3D ranges of `RANGES_2D_3D.json` to 1e-6.

```
python robustness/ww_zz_ratio/envelope_wwzz_ratio.py
```

**Envelope tables moved to 1.21 (NOTES sec. 31c).** From 5 Nov `envelope/dm_fits.py` uses WW/ZZ = 1.21 by
default (`--wwzz-ratio 2` gives the old 2:1). `DM_FITS.*`, `RANGES_2D_3D.*` and the round-2 table
`env_tab_dm_fits` were regenerated at 1.21. `envelope_wwzz_ratio.py` reads its 2:1 baseline from commit
d2293dd.

**Cholis-set DM limits moved to 1.21 (NOTES sec. 31d).** `common/dm_limits.py` has the same
`--wwzz-ratio` option (default 1.21). At 1.21 its G2 gate anchors WWZZ on
`scans/published_grid/ratio_1p21/WWZZ/mass_scan_results.npz` from this folder, so that file must stay
in place (md5 in `WWZZ_ratio.json`).

**Limitations.** The published scans in `results/pppc_mass_scan/` still use 2:1. The 6 Sep WWZZ code in `run_pppc_mass_scan.py`,
`figures/plot_pppc_mass_scan.py`, `core/spectral_reshaping.py` and `core/dsph_limits_multi.py` is not
committed, so `WWZZ_ratio.json` records their md5s.
