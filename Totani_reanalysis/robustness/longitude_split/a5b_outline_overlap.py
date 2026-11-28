"""Fraction of each A5/NS piece's predicted halo counts (folded piece template at k05, in the ROI) inside a
bubble outline, for the outline of Su et al. (2010), outline E (CHZ Flat Bubbles) and our hand outline, beside
the stored fb_flat_mask value (A5b_shape.json bubbles.pieces.*.fb_flat_mask.halo_frac). Same quantity and
pixels as common/a5b_shape.bubble_overlaps; only the mask changes. Deterministic (no sampling). 23 Nov 2026.

Run from Totani_reanalysis/robustness:  python3 longitude_split/a5b_outline_overlap.py
Writes longitude_split/A5b_outline_overlap.json.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
ROB = HERE.parent
sys.path.insert(0, str(ROB / "common"))
sys.path.insert(0, str(ROB / "cholis_bubbles"))
import a5b_shape as a5b  # noqa: E402
import cholis_geometry as cg  # noqa: E402

msh = a5b.msh


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def main() -> int:
    parent, coords, roi = a5b.roi_and_coords(a5b.K_WEIGHT)
    # signed l and b at every pixel centre, exactly as msh.sky_coords computes them
    w = a5b.WCS(fits.getheader(msh.COUNTS)).celestial
    yy, xx = np.mgrid[:parent.shape[0], :parent.shape[1]]
    l, b = w.pixel_to_world_values(xx, yy)
    l = (np.asarray(l) + 180.0) % 360.0 - 180.0
    b = np.asarray(b)
    assert np.allclose(np.abs(b), coords["absb"]) and np.allclose(np.abs(l), coords["absl"])
    flat_path = msh.TDIR / "fb_flat_mask.fits"
    masks = {
        "fb_flat_mask (stored file)": fits.getdata(flat_path).astype(bool),
        "Su et al. 2010": cg.outline_mask(l, b, cg.su2010_outline()),
        "outline E (CHZ Flat Bubbles)": cg.outline_mask(l, b, cg.Outline()),
        "hand outline (our vertices)": cg.outline_mask(l, b, cg.hand_outline()),
    }
    stored = json.loads((HERE / "A5b_shape.json").read_text())["bubbles"]["pieces"]
    out = {"what": "fraction of the folded piece template's predicted counts at k05 inside the ROI that lies inside each "
                   "outline; same pixels and quantity as a5b_shape.bubble_overlaps",
           "k": a5b.K_WEIGHT, "inputs": {"fb_flat_mask.fits": md5(flat_path)}, "pieces": {}}
    for split in ("A5", "NS"):
        for spec in msh.piece_specs(*a5b.SPLITS[split]):
            f = msh.TDIR / f"mu_{msh.piece_label(spec['tag'])}_psf_counts.fits"
            if not f.exists():
                continue
            out["inputs"][f.name] = md5(f)
            pix = roi & msh.piece_mask(spec, coords)
            halo = np.asarray(fits.getdata(f)[a5b.K_WEIGHT], float)
            hr = halo[roi]
            key = f"{split}:{spec['tag']}"
            row = {"stored_fb_flat_mask_halo_frac": stored.get(key, {}).get("fb_flat_mask", {}).get("halo_frac")}
            for name, mk in masks.items():
                row[name] = {"pix_frac": float((pix & mk).sum() / pix.sum()), "halo_frac": float(hr[mk[roi]].sum() / hr.sum())}
            out["pieces"][key] = row
    out["script"] = Path(__file__).name
    out["script_md5"] = md5(Path(__file__))
    (HERE / "A5b_outline_overlap.json").write_text(json.dumps(out, indent=1))
    for key, row in out["pieces"].items():
        print(f"{key:22s} stored {row['stored_fb_flat_mask_halo_frac']}  " +
              "  ".join(f"{n.split(' (')[0]} {v['halo_frac']:.3f}" for n, v in row.items() if isinstance(v, dict)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
