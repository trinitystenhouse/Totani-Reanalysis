# Provenance of the Hoof et al. (2020) dSph limit files

Verified 2 September 2026.

## Source

S. Hoof, A. Geringer-Sameth and R. Trotta, "A Global Analysis of Dark Matter Signals
from 27 Dwarf Spheroidal Galaxies using 11 Years of Fermi-LAT Observations",
JCAP 02 (2020) 012, arXiv:1812.06986.

Supplementary data: Zenodo record 2612268, DOI 10.5281/zenodo.2612268, CC BY 4.0,
published 12 February 2020.
https://zenodo.org/records/2612268

## Verification: the local files are the published files, unmodified

MD5 checksums of the files in this directory, checked against the checksums Zenodo
publishes on the record page:

| file | MD5 (local == Zenodo) |
|---|---|
| `oneD_frequentist_limits_bb_channel.txt`     | `07f604ea6f7390a241c810661965f1f2` |
| `oneD_frequentist_limits_ww_channel.txt`     | `a74cc8e348a341e42b40666b733f3ac1` |
| `oneD_frequentist_limits_tautau_channel.txt` | `7bf749809d5e6f5c991bf0e3d1872629` |
| `oneD_frequentist_limits_tt_channel.txt`     | `50911316d37582619cfb84a3214e270e` |

All four match exactly. These are the authors' own tabulated limits as released, not a
re-typing, not a digitisation, and not locally edited.

**Do not modify these files.** The MD5 match is the provenance. Any edit, including
tidying the header comment, destroys it. If you need to annotate them, do it here.

## The header comment does not mean what it looks like

Each file opens with:

> `# Limits from Fig. 10 in the appendix of Hoof et al. (arXiv:1812.06986).`

That is the authors' own header, and it identifies *which figure of the paper the
tabulated data corresponds to*. It is not a statement that the numbers were read off a
plot. Zenodo's own record description says the same thing in the same words: the files
"correspond to the limits presented Figures 9 and 10 of the paper". This was briefly
misread here as evidence of digitisation; it is not.

## What the files contain, and what we do to them

`oneD_frequentist_limits_[CHANNEL]_channel.txt`: frequentist upper limits at 95%
confidence level, 1 degree of freedom, conditioned on the WIMP mass tabulated in the
first column. 51 rows each. Columns: m_chi [GeV] | <sigma v> [cm^3/s].

The only processing applied downstream is log-log interpolation onto our mass grid, in
`core/dsph_limits_multi.py::dsph_upper_limit`. Out-of-range masses return NaN rather
than infinity, deliberately, so a mass outside the table cannot silently produce zero
tension.

## The number that matters

    <sigma v>_UL (bb, 716 GeV) = 1.9075e-25 cm^3/s
    R_bb = 9.8e-25 / 1.9075e-25 = 5.14

which is the published R_bb ~ 5.1. Interpolated between the tabulated rows either side
of 716 GeV; the table itself does not carry a row at that mass.

Safe to state in a talk: the dwarf limits come from the authors' own Zenodo release,
checksum-verified against the published record.
