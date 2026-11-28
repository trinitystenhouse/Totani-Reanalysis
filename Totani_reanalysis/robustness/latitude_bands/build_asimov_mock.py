#!/usr/bin/env python3
r"""
Build an Asimov (noise-free) mock counts cube from the published pixelwise
baseline fit, for the latitude-band injection-recovery check (the scope note test A3).

Truth: counts_k = sum_j f_ml[j, k] * mu_j[k] in every pixel, with f_ml the
maximum-likelihood coefficients of the published pixelwise MCMC
(pixelwise_mcmc/pixelwise_mcmc_results_fig6/mcmc_results_kNN.npz) and mu_j the
same PSF-folded counts templates that fit uses. The likelihood in
run_mcmc.py builds its model as the same linear sum, with no template rescaling,
so a band fit that is unbiased must return f_ml[nfw, k] for the halo.

Asimov rather than Poisson realisations: the check is for bias from
degeneracies and coefficient bounds in a restricted ROI. The statistical scatter
is already in each band posterior's width, which sets the 1 sigma criterion.

Usage (from Totani_reanalysis/):
    python3 robustness/latitude_bands/build_asimov_mock.py --out <path.fits>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FIT_DIR = REPO / "pixelwise_mcmc" / "pixelwise_mcmc_results_fig6"
TDIR = REPO / "fermi_data" / "totani" / "processed" / "templates"
COUNTS = REPO / "fermi_data" / "totani" / "processed" / "counts_ccube_1000to1000000.fits"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit-dir", type=Path, default=FIT_DIR)
    ap.add_argument("--templates-dir", type=Path, default=TDIR)
    ap.add_argument("--counts", type=Path, default=COUNTS, help="header/extension donor only")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mock-type", default="asimov_fig6", help="MOCKTYPE header value")
    a = ap.parse_args(argv)

    with fits.open(a.counts) as h:
        shape = h[0].data.shape
        hdr = h[0].header.copy()
        extra = [x.copy() for x in h[1:]]
    nE = shape[0]
    cube = np.zeros(shape, dtype=np.float64)
    truth = []
    labels0 = None
    for k in range(nE):
        d = np.load(a.fit_dir / f"mcmc_results_k{k:02d}.npz", allow_pickle=True)
        labels = [str(x) for x in d["labels"]]
        if labels0 is None:
            labels0 = labels
        if labels != labels0:
            raise ValueError(f"label set changes at k={k}: {labels}")
        f = np.asarray(d["f_ml"], float)
        for lab, fj in zip(labels, f):
            mu = fits.getdata(a.templates_dir / f"mu_{lab}_counts.fits")
            cube[k] += fj * np.asarray(mu[k], np.float64)
        ih = next(i for i, l in enumerate(labels) if l.startswith("nfw"))
        truth.append((k, float(d["Ectr_mev"]) / 1e3, f[ih], float(d["f_p16"][ih]), float(d["f_p84"][ih])))
        print(f"k={k:02d}  E={truth[-1][1]:8.2f} GeV  halo f_ml={f[ih]:+.5f}")

    # A negative total would be unphysical counts. Report rather than clip silently.
    nneg = int(np.sum(cube < 0))
    print(f"negative pixels in mock: {nneg}")
    if nneg:
        cube = np.clip(cube, 0.0, None)

    hdr["MOCKTYPE"] = a.mock_type
    hdr["MOCKSRC"] = str(a.fit_dir.name)
    hdr["NNEGCLIP"] = nneg
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(cube.astype(np.float32), header=hdr), *extra]).writeto(a.out, overwrite=True)
    tpath = a.out.with_suffix(".truth.txt")
    with open(tpath, "w") as fh:
        fh.write("# k E_GeV halo_f_ml halo_p16 halo_p84   (truth for the A3 band recovery, from " + a.fit_dir.name + ")\n")
        fh.write("# labels: " + " ".join(labels0) + "\n")
        for row in truth:
            fh.write("%d %.6g %.8e %.8e %.8e\n" % row)
    print("wrote", a.out, "and", tpath)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
