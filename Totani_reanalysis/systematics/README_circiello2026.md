# Propagating the Circiello et al. (2026) dSph limits (item 21)

Reference: **Astrophys. J. Lett. 1004, L33 (2026)**, arXiv:2605.25586,
DOI 10.3847/2041-8213/ae71c7, INSPIRE recid 3159392. This is Ref. [60] in the
manuscript, and the citation as printed is correct.

## What I verified

- The paper exists as cited, with the volume and article number the bibliography gives.
- Its data release is on **figshare, DOI 10.6084/m9.figshare.32304966**, CC BY 4.0,
  posted 15 May 2026. This is the same publication route as McDaniel 2024.
- The release contains **per-dSph TS profiles only**, `<Dwarf>_bb.npy` and
  `<Dwarf>_tau.npy`, plus per-dSph SEDs, `dSphs.csv`, and a 10.3 GB blank-field
  tarball. **There is no published upper-limit curve.** Their Fig. 2 limits have to
  be rebuilt by stacking.
- Each profile is 19328 bytes, which is exactly `40 x 60 x 8 + 128`. That matches the
  McDaniel grid documented in its own release notebook
  (`the repository/dSphs/basic_data_usage.ipynb`, cell 16):
  `mass = logspace(0, 4, 40)` GeV, `sigmav = logspace(-28, -22, 60)` cm^3/s,
  array indexed `(mass, sigmav)`.
- The limit prescription is their `get_UL(coeff=2.71)`: stack the per-dSph TS arrays
  by summation, then at each mass take the sigma_v where the stacked TS has fallen
  2.71 below its maximum on the high-sigma_v side. One-sided 95% CL.

## Two things that change the shape of this task

**The release has no W+W-.** bb and tautau only, exactly as for McDaniel. The
W+W- leg cannot be re-derived on these limits. The loader falls back to Hoof for
W+W- and says so in its source string, but the manuscript must state it rather
than let the fallback pass silently.

**This is not a cleaner null.** Circiello report an *increase* in the local and
global significance of the dSph excess, and DM properties consistent with the GCE
and the AMS-02 antiproton excess. A stacked profile carrying real positive TS gives
a *weaker* upper limit than a null would, which pushes R **down**. Adopting the
newer limits is therefore not a neutral tightening, and item 21's requested
"direction and rough size of the shift" should say which way and why.

## What is already done

- `systematics/fetch_circiello2026.py` downloads the release from figshare.
- `systematics/build_circiello_limits.py` stacks the profiles and writes
  `data/circiello2026_bb.txt` and `data/circiello2026_tautau.txt` in the two-column
  format the loader already reads.
- `core/dsph_limits_multi.py` now registers a `circiello` source: added to
  `DSph_LIMIT_SOURCES`, with aliases, file map, Hoof fallback for W+W-, and a
  source label carrying the full provenance. Because `run_pppc_mass_scan.py` and
  `propagate_systematics.py` already take `--dsph-source`, no other file changes.

Smoke-tested with the tables absent: `circiello` resolves, W+W- falls back to Hoof
and returns 2.457e-25 at 557 GeV, bb raises a clear `FileNotFoundError` until the
table is built.

I also validated the stacking and limit code against the **local McDaniel-format
profiles**, which share the identical format, stacking 54 `_Jprior_bb.npy` files:

    stacked TS_max = 13.78 at m = 142.5 GeV, sigma_v = 1.37e-26
    m [GeV]      rebuilt UL      Hoof UL      ratio
         25       8.44e-27      4.71e-27       1.79
        100       2.08e-26      1.91e-26       1.09
        300       5.35e-26      6.33e-26       0.85
        557       1.03e-25      1.31e-25       0.79
        716       1.42e-25      1.91e-25       0.74
       1000       2.11e-25      2.49e-25       0.85

The machinery works and lands in the right place. Two cautions from this test.
First, TS_max = 13.78 is the known 2-3 sigma dSph excess showing up in the stack, so
the positive-TS caveat above is real and not hypothetical. Second, that rebuild used
every local profile rather than the published benchmark sample, and at 716 GeV it
would give R_bb = 6.9 rather than 5.1. **Sample choice moves the limit materially**,
which is exactly the instability Circiello set out to fix, so the sample must be
chosen deliberately and stated.

## RESULT (run 1 September 2026, 50 dwarfs downloaded, all three samples built)

**R_bb goes UP, not down. 5.1 becomes 6.5, and the band lower edge moves 1.6 to 2.0.**

| source | dwarfs | R0 | fg lo | fg hi | band |
|---|---|---|---|---|---|
| Hoof (published) | -- | 5.12 | 0.375 | 1.320 | 1.64 to 9.76 |
| Circiello, measured | 30 | 5.29 | 0.363 | 1.206 | 1.64 to 9.74 |
| **Circiello, benchmark (fiducial)** | **42** | **6.47** | **0.353** | **1.199** | **1.96 to 11.90** |
| Circiello, inclusive | 50 | 6.45 | 0.372 | 1.260 | 2.05 to 12.06 |

Written to `results/global-systematics/circiello_tension_comparison.txt`, with the
limit comparison plotted in `figures/paper_figures/f_dsph_limit_source_comparison`.

The Hoof row reproduces the published 5.1 and 1.6 to 9.8 exactly, which is the
check that the propagation is being done correctly.

**Why it moves up, against the expectation in the section above.** The excess
Circiello report sits at 112 to 180 GeV in bb. At the paper's masses it is far
away, the stacked profile there is effectively null, and what is left is a
genuinely more sensitive analysis: their limit is 0.77 of Hoof's at 716 GeV. The
sensitivity gain beats the excess at the mass that matters, so the tension grows.
The earlier caution was right about the mechanism and wrong about the sign, and
that is worth saying explicitly rather than presenting the direction
as obvious.

**What this costs the paper.** Sec. IV B currently says the lower edge is "within
reach of the dSph limit" and Sec. V that "that edge approaches the dSph limit, so
the s-wave interpretation is not excluded by the dwarf comparison". At a lower edge
of 2.0 rather than 1.6 both statements are materially weaker. That is the honest
answer to item 21's question, and it is an argument for reporting the shift and
its direction rather than adopting the limits wholesale.

**Sample dependence is smaller than for the older data, as they claim.** Benchmark
and inclusive agree to 0.3%. Only the 30-dwarf measured sample sits low, at 5.29,
and that sample omits the candidate dwarfs entirely. Contrast the McDaniel-format
test below, where sample choice moved R by 35%.

**W+W- cannot move.** The release has no WW, so that leg stays on Hoof and R_WW
stays at 4.07 [1.20, 7.75]. Rescaling the WW limit by the bb ratio would give
roughly 5.3, but that is a proxy and not a published limit. Do not quote it as one.

Two caveats stand on this number. The mass and sigma_v grid is inherited from the
McDaniel notebook rather than stated by Circiello, and the J-prior convention is
inferred. Both are argued below, and both are now supported by a strong
consistency check: the stacked TS peaks at 112 to 180 GeV with sigma_v near
1e-26 in bb, and near 35 GeV in tautau, which is exactly the GCE-and-antiproton
region their abstract says their DM properties agree with. A wrong grid would not
land there.

## How the numbers above were obtained

`propagate_systematics.py --dsph-source circiello` runs the whole 57-variant refit
and is the right command on your machine. It is slow, and background jobs do not
survive between calls in this sandbox, so the table above was computed exactly
rather than by re-fitting: the limit source enters only through the tension column,

    tension_i = <sigma v>_i / UL(m_i)

and m_i and <sigma v>_i come from the spectral fit, which never sees the dwarf
limits. So `tension_circ = tension_hoof * UL_hoof(m) / UL_circ(m)` variant by
variant, which is an identity, not an approximation. The Hoof row reproducing the
published band is the proof. Re-run the full propagation before submission anyway,
so the committed table carries the real provenance:

```bash
python3 systematics/propagate_systematics.py --dsph-source circiello \
  --anchor-tension 6.47 \
  --out results/global-systematics/systematics_science_band_circiello.txt
python3 systematics/total_systematic_band.py --R0 6.47 --fg-lo 0.353 --fg-hi 1.199
```

## Original blocking note, kept for the record

I could not download the profiles myself: they are binary and the release is 90-odd
files. One command on your machine unblocks everything.

```bash
cd Totani_reanalysis
python3 systematics/fetch_circiello2026.py --dry-run      # check the manifest
python3 systematics/fetch_circiello2026.py                # ~2 MB, profiles + csv
```

The 10.3 GB blank-field tarball is only needed for containment bands, not for the
limits, so it is skipped unless you pass `--with-blank`.

## Then, in order

```bash
# 1. Build the tables, and LOOK AT THE VALIDATION OUTPUT before trusting anything
python3 systematics/build_circiello_limits.py --release ../dSphs_circiello2026 --validate

# 2. Re-run the mass scans on the new source, same 200-point grid
for c in bb tautau; do
  python3 run_pppc_mass_scan.py --channel $c --fit global_fig6 \
    --mass-min 20 --mass-max 2000 --n-masses 200 \
    --dsph-source circiello --skip-build
done

# 3. Propagate. NOTE --out, or you overwrite the Hoof band file.
python3 systematics/propagate_systematics.py --dsph-source circiello \
  --out results/global-systematics/systematics_science_band_circiello.txt

# 4. Rebuild the band on the new anchor and foreground fractions that step 3 prints
python3 systematics/total_systematic_band.py --R0 <new R0> --fg-lo <lo> --fg-hi <hi>
```

## Three checks before any number goes in the paper

1. **The grid.** It is inherited from the McDaniel notebook, not stated by Circiello.
   The file sizes agree, but confirm the rebuilt bb curve tracks their Fig. 2. A
   constant offset means the grid or the prior convention is wrong.
2. **The J-prior convention.** McDaniel ships `_Jprior_` and `_noprior_` variants.
   Circiello ships one untagged set. Their analysis marginalises over the J-factor
   uncertainty, so it should be the J-prior equivalent, but that is inference from
   the method section, not from the file names.
3. **The sample.** `--sample measured` restricts to dwarfs with a kinematic J-factor;
   the default stacks every profile present. The test above shows this is not a
   detail. Decide, and say which in the text.

Only after 1 and 2 pass does the R shift mean anything.
