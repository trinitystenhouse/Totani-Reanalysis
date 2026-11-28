#!/usr/bin/env python3
r"""
Split the ICS counts template into |l| columns for test A5c (the scope note).

The un-folded ICS template mu_ics_counts.fits (the PSFSRC of the published
mu_ics_psf_counts.fits) is cut by |l| into columns that tile the whole sky, each spanning all
latitudes, and every column is PSF-folded with the kernel of the published _psf templates
(psf_utils.convolve_cube_with_psf, King, gamma 2.5, rmax_factor 6, conserve=True, the call
psf_utils.convolve_template_file made for mu_ics_psf_counts.fits). The columns keep the parent
normalisation, so the published ICS model predicts equal column coefficients.

The geometry (sky_coords, piece_specs, piece_mask) is imported from make_split_halo_templates.py
so the ICS columns use exactly the |l| cuts of the A5 halo pieces. That script is not changed.

Labels are <parent>_lsplit_<tag>, for example ics_lsplit_l00_20 (files
mu_ics_lsplit_l00_20_counts.fits and mu_ics_lsplit_l00_20_psf_counts.fits, config label
ics_lsplit_l00_20_psf). They do not start with "nfw", so the columns stay bounded at zero like
ics_psf, and they match no rescale_templates_to_data_sum target.

Checks printed (and asserted):
  0. every pixel is in exactly one column
  1. re-folding the full parent reproduces the published _psf template (max rel diff < 1e-4)
  2. the un-folded columns sum to the parent exactly
  3. the folded columns sum to the folded parent (conserve=True rescales each plane, so this is
     to the rescaling level, asserted below 1e-2)
--shares K prints each column's in-ROI share of the predicted ICS counts and its ICS-weighted
mean psi at bin K (10 <= |b| <= 60, |l| <= 60, edep mask).
--seed-out writes the A5c init seed: published fig6 f_ml with the halo value copied to the six
A5 halo pieces and the ICS value copied to every ICS column. f_ml only, never chain means.

Usage (A5c, from the repo or mini-repo root)
  python3 Totani_reanalysis/robustness_r2/make_split_ics_templates.py --shares 5
  python3 Totani_reanalysis/robustness_r2/make_split_ics_templates.py --no-build \
      --seed-out Totani_reanalysis/mcmc/global_systematics/r2_icssplit_seed_fig6
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_split_halo_templates as msh  # noqa: E402

psf_utils = msh.psf_utils
PARENT = "ics"
EDGES_L = "0,20,40,180.1"
HALO_SPLIT = ("absb_absl", [0, 20, 90.1], [0, 20, 40, 180.1])  # the A5 halo pieces
KW = dict(kind="king", gamma=2.5, rmax_factor=6.0, conserve=True, verbose=False)


def column_specs(edges_l):
    return msh.piece_specs("absl", edges_l)


def column_label(tag: str, parent: str = PARENT) -> str:
    return f"{parent}_lsplit_{tag}"


def column_header(hdr, spec: dict, folded: bool, parent: str = PARENT, src: str | None = None):
    h2 = hdr.copy()
    for key in ("PSFCONV", "PSFKIND", "PSFGAMMA", "PSFSRC"):
        h2.remove(key, ignore_missing=True)
    (var, lo, hi), = spec["cuts"]
    h2["SPLITTAG"] = (spec["tag"], f"|l| column of the {parent} template")
    h2["SPLITV1"] = (var, "split variable")
    h2["SPLITLO1"] = (lo, f"{var} lower edge, deg")
    h2["SPLITHI1"] = (hi, f"{var} upper edge, deg")
    if folded:
        h2["PSFCONV"] = (True, "folded with psf_utils king g=2.5 rmax=6 conserve")
        h2["PSFKIND"] = ("king", "PSF kernel type")
        h2["PSFGAMMA"] = (2.5, "King index")
        if src:
            h2["PSFSRC"] = (src, "Un-convolved source template")
    return h2


def build(parent_cube, pub_psf, Ectr, binsz, coords, specs):
    """Returns raw columns, folded columns, refolded parent and the four check values."""
    masks = np.stack([msh.piece_mask(s, coords) for s in specs])
    d0 = int(np.sum(masks.sum(axis=0) != 1))
    refold = psf_utils.convolve_cube_with_psf(parent_cube, Ectr, binsz, **KW).astype(float)
    sig = pub_psf > 1e-6 * pub_psf.max()
    d1 = float(np.max(np.abs(refold[sig] - pub_psf[sig]) / pub_psf[sig]))
    raw = [parent_cube * m[None, :, :] for m in masks]
    psf = [psf_utils.convolve_cube_with_psf(r, Ectr, binsz, **KW).astype(float) for r in raw]
    d2 = float(np.max(np.abs(sum(raw) - parent_cube)))
    s = sum(psf)
    d3 = float(np.max(np.abs(s[sig] - refold[sig]) / refold[sig]))
    return raw, psf, refold, {"tiling_bad_pixels": d0, "check1": d1, "check2": d2, "check3": d3}


def assert_checks(c: dict) -> None:
    assert c["tiling_bad_pixels"] == 0, "columns do not tile the sky"
    assert c["check1"] < 1e-4, "PSF settings do not reproduce the published template"
    assert c["check2"] == 0.0, "raw columns do not sum to the parent"
    assert c["check3"] < 1e-2, "folded columns do not sum to the folded parent"


def shares(cubes, specs, coords, k: int, mask_file=msh.MASK):
    keep = fits.getdata(mask_file)[k].astype(bool)
    roi = keep & (coords["absb"] >= 10.0) & (coords["absb"] <= 60.0) & (coords["absl"] <= 60.0)
    tot = sum(c[k][roi].sum() for c in cubes)
    out = {}
    for spec, c in zip(specs, cubes):
        ck = c[k][roi]
        out[spec["tag"]] = (float(ck.sum() / tot), float(np.sum(ck * coords["psi"][roi]) / ck.sum()))
    return out


def seed_vectors(labels, f, ics_specs, parent: str = PARENT, halo_split=HALO_SPLIT):
    """fig6 labels and f_ml -> A5c labels and seed values (halo to the six A5 pieces, ICS to
    every column, everything else unchanged)."""
    halo_specs = msh.piece_specs(*halo_split)
    new_l, new_f = [], []
    for lab, v in zip(labels, f):
        if lab.startswith("nfw"):
            reps = [msh.piece_label(s["tag"]) + "_psf" for s in halo_specs]
        elif lab in (parent, parent + "_psf"):
            reps = [column_label(s["tag"], parent) + "_psf" for s in ics_specs]
        else:
            reps = [lab]
        new_l.extend(reps)
        new_f.extend([float(v)] * len(reps))
    return new_l, np.array(new_f)


def write_seed(seed_out: Path, fit_dir: Path, ics_specs, parent: str = PARENT):
    seed_out.mkdir(parents=True, exist_ok=True)
    new_l = []
    for k in range(13):
        d = np.load(fit_dir / f"mcmc_results_k{k:02d}.npz", allow_pickle=True)
        labs = [str(x) for x in d["labels"]]
        new_l, new_f = seed_vectors(labs, np.asarray(d["f_ml"], float), ics_specs, parent)
        if not np.all(np.isfinite(new_f)):
            raise ValueError(f"non-finite f_ml at k{k:02d}")
        np.savez(seed_out / f"mcmc_results_k{k:02d}.npz", labels=np.array(new_l, dtype=object), f_ml=new_f)
    return new_l


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parent", default=PARENT, help="label of the template to split (default ics)")
    ap.add_argument("--edges-l", default=EDGES_L, help="|l| edges, deg (default 0,20,40,180.1)")
    ap.add_argument("--templates-dir", type=Path, default=msh.TDIR, help="where the parent templates are read")
    ap.add_argument("--out-dir", type=Path, default=None, help="where columns are written (default: --templates-dir)")
    ap.add_argument("--shares", type=int, default=None, metavar="K", help="print in-ROI share and mean psi at bin K")
    ap.add_argument("--seed-out", type=Path, default=None, help="write the A5c init seed directory")
    ap.add_argument("--seed-fit-dir", type=Path, default=msh.FIG6, help="published fit that seeds --seed-out")
    ap.add_argument("--no-build", action="store_true", help="skip the template build (seed only)")
    a = ap.parse_args(argv)
    specs = column_specs(msh.parse_edges(a.edges_l))
    print(f"split {a.parent} by |l|: {len(specs)} columns:", ", ".join(column_label(s["tag"], a.parent) for s in specs))

    if not a.no_build:
        out_dir = a.out_dir or a.templates_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        Ectr, binsz = psf_utils._read_ectr_mev_and_binsz(str(msh.COUNTS))
        with fits.open(a.templates_dir / f"mu_{a.parent}_counts.fits") as h:
            parent = np.asarray(h[0].data, float)
            hdr = h[0].header.copy()
        pub_psf = np.asarray(fits.getdata(a.templates_dir / f"mu_{a.parent}_psf_counts.fits"), float)
        if not np.all(np.isfinite(parent)):
            raise ValueError("parent template has non-finite pixels")
        w = WCS(fits.getheader(msh.COUNTS)).celestial
        coords = msh.sky_coords(w, *parent.shape[1:])
        raw, psf, refold, c = build(parent, pub_psf, Ectr, binsz, coords, specs)
        print(f"check 0: pixels not in exactly one column = {c['tiling_bad_pixels']}")
        print(f"check 1: refolded parent vs published _psf, max rel diff = {c['check1']:.2e}")
        print(f"check 2: sum of raw columns - parent, max abs = {c['check2']:.2e}")
        print(f"check 3: sum of folded columns vs folded parent, max rel diff = {c['check3']:.2e}")
        assert_checks(c)
        for spec, r, p in zip(specs, raw, psf):
            lab = column_label(spec["tag"], a.parent)
            raw_name = f"mu_{lab}_counts.fits"
            for name, cube, folded in ((raw_name, r, False), (f"mu_{lab}_psf_counts.fits", p, True)):
                fits.PrimaryHDU(cube.astype("f4"), header=column_header(hdr, spec, folded, a.parent, raw_name)
                                ).writeto(out_dir / name, overwrite=True)
                print("wrote", name)
        if a.shares is not None:
            k = a.shares
            print(f"in-ROI {a.parent} shares at k{k:02d} (edep mask, 10<=|b|<=60, |l|<=60), folded columns:")
            for tag, (sh, mpsi) in shares(psf, specs, coords, k).items():
                print(f"  {tag:<10s} share {sh:.3f}  mean psi {mpsi:.1f}")

    if a.seed_out is not None:
        labs = write_seed(a.seed_out, a.seed_fit_dir, specs, a.parent)
        print("seed labels:", labs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
