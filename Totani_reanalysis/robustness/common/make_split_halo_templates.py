#!/usr/bin/env python3
r"""
Split the rho^2 halo counts template into pieces for the split-halo fits
(the scope note test A1, the scope note, the scope note).

The un-convolved template mu_<RHO2>_counts.fits is cut by a sky coordinate into pieces
that tile the whole sky, and each piece is PSF-folded with the same kernel the published
_psf template uses (psf_utils.convolve_cube_with_psf, King, gamma 2.5, rmax_factor 6,
conserve=True). The pieces keep the parent pole normalisation, so a single rho^2 halo
predicts equal coefficients for all of them.

Split variables (--split-var, edges in deg, upper edge exclusive):
  absb       |b|                          A1: --edges 0,20,40,90.1 (the default)
  psi        angle from the GC,           A4: --edges 0,20,30,45,180.1
             cos(psi) = cos(l) cos(b)
  absl       |l|
  absb_absl  2D, |b| edges x |l| edges    A5: --edges 0,20,90.1 --edges-l 0,20,40,180.1
  b_absl_ns  signed b: the band below the  A5b: --edges 0,20,90.1 --edges-l 0,20,180.1
             middle |b| edge is kept whole (tag bin), the band above is split into north
             (b >= edge) and south (b < -edge), each by |l| edges (tags bN_l00_20, bS_l20_180)
The innermost and outermost pieces extend beyond the ROI (for example |b|<10 stays in
the inner piece) so that PSF spill from the masked disc enters the model and the raw
pieces sum to the parent exactly.

Labels are nfw_rho2split_<tag>, for example b00_20, psi45_180, b20_90_l00_20. They start
with "nfw" so that negative_keys and the seed writer treat them as halo pieces. With the
default arguments the output is identical to the A1 build.

Checks printed (and asserted):
  1. re-folding the full parent reproduces the existing _psf template
  2. the un-folded pieces sum to the parent exactly
  3. the folded pieces sum to the folded parent (conserve=True rescales each plane,
     so agreement is to the rescaling level, reported, asserted below 1e-2)
--shares prints each piece's in-ROI share of the predicted halo counts and its
halo-weighted mean psi at one energy bin (the tables in the A4 and A5 scopes).
--seed-out writes a seed directory for run_mcmc init: published fig6 f_ml with the nfw
coefficient copied to each piece.

--parent splits another halo template instead of rho^2 (bh_portal M2 uses the rho^1
label, with --seed-fit-dir pointing at the fig7 results). Piece labels become
nfw_<tag>split_<piece>, tag from the parent label (rho1, rho2, rho1trunc20b6); with the
default parent every label, header and file is unchanged.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "Totani_reanalysis" / "mcmc"))
import psf_utils  # noqa: E402

RHO2 = "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno"
TDIR = REPO / "fermi_data/totani/processed/templates"
COUNTS = REPO / "fermi_data/totani/processed/counts_ccube_1000to1000000.fits"
MASK = TDIR / "mask_sources_combined_edep.fits"
FIG6 = REPO / "pixelwise_mcmc/pixelwise_mcmc_results_fig6"
SPLIT_VARS = ("absb", "psi", "absl", "absb_absl", "b_absl_ns")
PREFIX = {"absb": "b", "psi": "psi", "absl": "l"}


def parent_tag(parent: str) -> str:
    """rho1 / rho2 / rho1trunc20b6 from a template label."""
    m = re.search(r"_rho([0-9.]+)_", parent)
    if not m:
        raise ValueError(f"no rho power in parent label {parent}")
    t = re.search(r"_trunc([^_]+)_", parent)
    return f"rho{m.group(1)}" + (f"trunc{t.group(1)}" if t else "")


def piece_label(tag: str, parent: str = RHO2) -> str:
    return f"nfw_{parent_tag(parent)}split_{tag}"


def range_tag(prefix: str, lo: float, hi: float) -> str:
    return f"{prefix}{int(lo):02d}_{int(hi)}"


def sky_coords(w: WCS, ny: int, nx: int) -> dict[str, np.ndarray]:
    """|b|, |l| and psi in deg at every pixel centre (l wrapped to [-180, 180))."""
    yy, xx = np.mgrid[:ny, :nx]
    l, b = w.pixel_to_world_values(xx, yy)
    l = (np.asarray(l) + 180.0) % 360.0 - 180.0
    b = np.asarray(b)
    cpsi = np.cos(np.radians(l)) * np.cos(np.radians(b))
    psi = np.degrees(np.arccos(np.clip(cpsi, -1.0, 1.0)))
    return {"absb": np.abs(b), "absl": np.abs(l), "psi": psi, "b": b}


def piece_specs(split_var: str, edges, edges_l=None) -> list[dict]:
    """One dict per piece: tag, and (variable, lo, hi) cuts that define it."""
    if split_var not in SPLIT_VARS:
        raise ValueError(f"unknown split variable {split_var}")
    if split_var == "b_absl_ns":
        if not edges_l or len(edges) != 3:
            raise ValueError("b_absl_ns needs --edges lo,mid,hi and --edges-l")
        lo, mid, hi = edges
        lpieces = list(zip(edges_l[:-1], edges_l[1:]))
        return ([{"tag": "bin", "cuts": [("b", -mid, mid)]}]
                + [{"tag": f"b{h}_" + range_tag("l", llo, lhi), "cuts": [("b", blo, bhi), ("absl", llo, lhi)]}
                   for h, (blo, bhi) in (("N", (mid, hi)), ("S", (-hi, -mid)))
                   for llo, lhi in lpieces])
    if split_var == "absb_absl":
        if not edges_l:
            raise ValueError("absb_absl needs --edges-l")
        return [{"tag": range_tag("b", blo, bhi) + "_" + range_tag("l", llo, lhi),
                 "cuts": [("absb", blo, bhi), ("absl", llo, lhi)]}
                for blo, bhi in zip(edges[:-1], edges[1:])
                for llo, lhi in zip(edges_l[:-1], edges_l[1:])]
    return [{"tag": range_tag(PREFIX[split_var], lo, hi), "cuts": [(split_var, lo, hi)]}
            for lo, hi in zip(edges[:-1], edges[1:])]


def piece_mask(spec: dict, coords: dict[str, np.ndarray]) -> np.ndarray:
    m = np.ones_like(coords["absb"], dtype=bool)
    for var, lo, hi in spec["cuts"]:
        m &= (coords[var] >= lo) & (coords[var] < hi)
    return m


def piece_header(hdr, spec: dict, folded: bool, parent: str = RHO2):
    h2 = hdr.copy()
    ptag = parent_tag(parent)
    cuts = spec["cuts"]
    if len(cuts) == 1 and cuts[0][0] == "absb":
        # A1 keywords, kept exactly so that the default build reproduces the A1 files
        _, lo, hi = cuts[0]
        h2["SPLITTAG"] = (spec["tag"], f"latitude piece of the {ptag} halo template")
        h2["SPLITBLO"] = (lo, "|b| lower edge, deg")
        h2["SPLITBHI"] = (hi, "|b| upper edge, deg")
    else:
        h2["SPLITTAG"] = (spec["tag"], f"sky piece of the {ptag} halo template")
        for i, (var, lo, hi) in enumerate(cuts, 1):
            h2[f"SPLITV{i}"] = (var, "split variable")
            h2[f"SPLITLO{i}"] = (lo, f"{var} lower edge, deg")
            h2[f"SPLITHI{i}"] = (hi, f"{var} upper edge, deg")
    if folded:
        h2["PSFCONV"] = (True, "folded with psf_utils king g=2.5 rmax=6 conserve")
    return h2


def parse_edges(s: str | None):
    return None if s is None else [float(x) for x in s.split(",")]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-var", choices=SPLIT_VARS, default="absb")
    ap.add_argument("--edges", default="0,20,40,90.1", help="comma-separated, deg")
    ap.add_argument("--edges-l", default=None, help="|l| edges for absb_absl, deg")
    ap.add_argument("--templates-dir", type=Path, default=TDIR, help="where the parent templates are read")
    ap.add_argument("--out-dir", type=Path, default=None, help="where pieces are written (default: --templates-dir)")
    ap.add_argument("--shares", type=int, default=None, metavar="K",
                    help="print in-ROI halo share and halo-weighted mean psi per piece at bin K")
    ap.add_argument("--seed-out", type=Path, default=None, help="write the init seed directory (needs the fit results)")
    ap.add_argument("--parent", default=RHO2, help="label of the halo template to split")
    ap.add_argument("--seed-fit-dir", type=Path, default=FIG6, help="published fit that seeds --seed-out")
    a = ap.parse_args(argv)
    out_dir = a.out_dir or a.templates_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = piece_specs(a.split_var, parse_edges(a.edges), parse_edges(a.edges_l))
    print(f"split {a.split_var}: {len(specs)} pieces:", ", ".join(s["tag"] for s in specs))

    Ectr, binsz = psf_utils._read_ectr_mev_and_binsz(str(COUNTS))
    with fits.open(a.templates_dir / f"mu_{a.parent}_counts.fits") as h:
        parent = np.asarray(h[0].data, float)
        hdr = h[0].header.copy()
    pub_psf = np.asarray(fits.getdata(a.templates_dir / f"mu_{a.parent}_psf_counts.fits"), float)
    w = WCS(fits.getheader(COUNTS)).celestial
    ny, nx = parent.shape[1:]
    coords = sky_coords(w, ny, nx)

    kw = dict(kind="king", gamma=2.5, rmax_factor=6.0, conserve=True, verbose=False)
    refold = psf_utils.convolve_cube_with_psf(parent, Ectr, binsz, **kw).astype(float)
    sig = pub_psf > 1e-6 * pub_psf.max()
    d1 = np.max(np.abs(refold[sig] - pub_psf[sig]) / pub_psf[sig])
    print(f"check 1: refolded parent vs published _psf, max rel diff = {d1:.2e}")
    assert d1 < 1e-4, "PSF settings do not reproduce the published template"

    pieces_raw, pieces_psf = [], []
    for spec in specs:
        raw = parent * piece_mask(spec, coords)[None, :, :]
        psf = psf_utils.convolve_cube_with_psf(raw, Ectr, binsz, **kw).astype(float)
        pieces_raw.append(raw)
        pieces_psf.append(psf)
        for suffix, cube in (("", raw), ("_psf", psf)):
            out = out_dir / f"mu_{piece_label(spec['tag'], a.parent)}{suffix}_counts.fits"
            fits.PrimaryHDU(cube.astype("f4"), header=piece_header(hdr, spec, bool(suffix), a.parent)).writeto(out, overwrite=True)
            print("wrote", out.name)

    d2 = np.max(np.abs(sum(pieces_raw) - parent))
    print(f"check 2: sum of raw pieces - parent, max abs = {d2:.2e}")
    assert d2 == 0.0
    s = sum(pieces_psf)
    d3 = np.max(np.abs(s[sig] - refold[sig]) / refold[sig])
    print(f"check 3: sum of folded pieces vs folded parent, max rel diff = {d3:.2e}")
    assert d3 < 1e-2, "folded pieces do not sum to the folded parent"

    if a.shares is not None:
        k = a.shares
        keep = fits.getdata(MASK)[k].astype(bool)
        roi = keep & (coords["absb"] >= 10.0) & (coords["absb"] <= 60.0) & (coords["absl"] <= 60.0)
        tot = refold[k][roi].sum()
        print(f"in-ROI shares at k{k:02d} (edep mask, 10<=|b|<=60, |l|<=60):")
        for spec, p in zip(specs, pieces_psf):
            pk = p[k][roi]
            print(f"  {spec['tag']:<16s} share {pk.sum() / tot:.3f}  "
                  f"mean psi {np.sum(pk * coords['psi'][roi]) / pk.sum():.1f}")

    if a.seed_out is None:
        return 0
    a.seed_out.mkdir(parents=True, exist_ok=True)
    for k in range(13):
        d = np.load(a.seed_fit_dir / f"mcmc_results_k{k:02d}.npz", allow_pickle=True)
        labs = [str(x) for x in d["labels"]]
        f = np.asarray(d["f_ml"], float)
        new_l, new_f = [], []
        for l, v in zip(labs, f):
            if l.startswith("nfw"):
                for spec in specs:
                    new_l.append(piece_label(spec["tag"], a.parent) + "_psf")
                    new_f.append(v)
            else:
                new_l.append(l)
                new_f.append(v)
        np.savez(a.seed_out / f"mcmc_results_k{k:02d}.npz", labels=np.array(new_l, dtype=object),
                 f_ml=np.array(new_f))
    print("seed labels:", new_l)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
