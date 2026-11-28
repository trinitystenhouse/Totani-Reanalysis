#!/usr/bin/env python3
r"""
D-A8 Asimov gate mock (the scope note Sec. 4, fixed 2026-10-22): the (ii-3D) model of one
foreground model (SA50 final_nf for the gate) with
  - the model's own-fit f_ml for gas, iso, ps, loopA, loopB, ics (its own labels, da8_configs.MODELS)
  - the rho^2 halo at the published fig6 f_ml (r2_fig6_seed), so the truth is 0.35339 / 0.39684 /
    0.30031 at k04-k06 (asserted)
  - their three components at their A8 data best fit: f_ml of r2_cholis_ii_data per bin
    (--cholis a8data). A8's (ii) data fit covers k03-k07 only, so their components are 0 in the
    other planes (recorded in the header and the truth file). Those planes are never fitted.
    --cholis one puts them at 1.0 in every plane, as A8's own gate mock did (Stage 1 regression only)
Summed in the order of the (ii-3D) config labels, as a8_cholis_templates.py `mock` sums, so with the
2012 stand-in (base2012) and --cholis one the cube equals A8's gate mock exactly (tests).
Writes the cube (float32, the counts header), <out>.truth.txt and, with --md5-file, its md5.

Usage (from the mini repo root, on the cluster once the 3D templates exist):
    python3 Totani_reanalysis/robustness/galprop_3d/da8_mock.py --model sa50_r12 --a8-runs Totani_reanalysis/mcmc/pixelwise_r2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "common"))  # shared code
import a8_cholis_templates as a8  # noqa: E402
import da8_configs as dc  # noqa: E402

COUNTS_REL = Path("fermi_data/totani/processed/counts_ccube_1000to1000000.fits")


def mock_terms(model: str, root: Path, a8_runs: Path | None, cholis: str, nbins: int,
               models: dict | None = None):
    """Per bin, [(label, coefficient, source)] in config-label order."""
    models = dc.MODELS if models is None else models
    labels = dc.labels_for("ii", model, models)
    rows = []
    for k in range(nbins):
        own = dc._fml(root / models[model]["own_fit_seed"], k)
        fig6 = dc._fml(root / dc.GSYS_REL / "r2_fig6_seed", k)
        a8fit = dc._fml(a8_runs / "r2_cholis_ii_data", k) if (cholis == "a8data" and a8_runs) else None
        terms = []
        for lab in labels:
            if lab == dc.HALO:
                terms.append((lab, fig6[lab], "fig6 f_ml (r2_fig6_seed)"))
            elif lab in dc.CHOLIS:
                if cholis == "one":
                    terms.append((lab, 1.0, "1.0"))
                elif a8fit is not None:
                    terms.append((lab, a8fit[lab], "A8 r2_cholis_ii_data f_ml"))
                else:
                    terms.append((lab, 0.0, "0 (no A8 (ii) data fit in this bin)"))
            else:
                if own is None or lab not in own:
                    raise ValueError(f"model {model}: no own-fit f_ml for {lab} at k{k:02d}")
                terms.append((lab, own[lab], "own fit f_ml"))
        rows.append(terms)
    for k, t in a8.TRUTH.items():
        h = dict((l, v) for l, v, _ in rows[k])[dc.HALO]
        assert abs(h - t) < 5e-6, (k, h)
        if cholis == "a8data":
            src = [s for l, _, s in rows[k] if l in dc.CHOLIS]
            if any(s.startswith("0 ") for s in src):
                raise ValueError(f"A8 (ii) data fit missing at gate bin k{k:02d} under {a8_runs}")
    return rows


def build_cube(rows, shape, template_path):
    """Sum coefficient x template plane, bin by bin, in the given order. template_path(label) -> Path."""
    cube = np.zeros(shape)
    for k, terms in enumerate(rows):
        for lab, v, _ in terms:
            cube[k] += v * np.asarray(fits.getdata(template_path(lab))[k], float)
    return cube


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=None, help="mini repo root (default as da8_configs)")
    ap.add_argument("--model", default=dc.GATE_MODEL)
    ap.add_argument("--cholis", choices=["a8data", "one"], default="a8data")
    ap.add_argument("--a8-runs", type=Path, default=None, help="dir holding r2_cholis_ii_data (default r2cache)")
    ap.add_argument("--templates-dir", type=Path, default=None)
    ap.add_argument("--cholis-dir", type=Path, default=None, help="where mu_cholis_* are (default --templates-dir)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--md5-file", type=Path, default=None, help="write '<md5>  <out rel. to root>' here")
    a = ap.parse_args(argv)
    root = a.root or dc.default_root()
    tdir = a.templates_dir or root / dc.TPL_REL
    cdir = a.cholis_dir or tdir
    out = a.out or root / dc.mock_rel(a.model)
    with fits.open(root / COUNTS_REL) as h:
        shape = h[0].data.shape
        hdr = h[0].header.copy()
        extra = [x.copy() for x in h[1:]]
    rows = mock_terms(a.model, root, a.a8_runs or a8.RUNS, a.cholis, shape[0])
    cube = build_cube(rows, shape, lambda lab: (cdir if lab in dc.CHOLIS else tdir) / f"mu_{lab}_counts.fits")
    nneg = int((cube < 0).sum())
    if nneg:
        print(f"negative pixels in mock: {nneg}, clipped")
        cube = np.clip(cube, 0, None)
    hdr["MOCKTYPE"] = f"asimov_cholis3d_ii_{a.model}_{a.cholis}"
    hdr["MOCKSRC"] = f"{a.model} own-fit f_ml, fig6 halo, cholis {a.cholis}"
    hdr["NNEGCLIP"] = nneg
    out.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(cube.astype(np.float32), header=hdr), *extra]).writeto(out, overwrite=True)
    with open(out.with_suffix(".truth.txt"), "w") as fh:
        fh.write(f"# D-A8 Asimov truth, model {a.model} (ii-3D), cholis {a.cholis}\n# k label value source\n")
        for k, terms in enumerate(rows):
            for lab, v, src in terms:
                fh.write(f"{k} {lab} {v:.8e} {src}\n")
    h = dc.md5(out)
    print(f"wrote {out}  md5 {h}")
    if a.md5_file:
        rel = out.resolve().relative_to(root.resolve()).as_posix()
        a.md5_file.write_text(f"{h}  {rel}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
