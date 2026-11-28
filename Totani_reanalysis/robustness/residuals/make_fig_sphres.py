#!/usr/bin/env python3
# 9 Nov 2026: superseded for the paper by robustness/make_paper_r2_figures.py --only residual_spherical_paper.
"""Paper-style Fig. (fig:sphres), 9 Nov 2026: fractional residual without a halo and with the spherical halo of free
radial profile (entry fig6_psi), three bands, 2 deg smoothing, one colour scale per band, no title line.
Reads the same fits as `residuals.py maps --entries fig6_psi` (gate recorded in gates.json)."""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import residuals as rs  # noqa: E402


def main(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(rs.REPO))
    from helpers import plot_style as tp
    tp.set_paper_style()
    plt.rcParams["figure.autolayout"] = False
    rs.require_pass("fig6_psi", rs.read_gates(HERE / "gates.json"))
    root, cache = rs.rpaths.YEAR2 / "cluster_run_tree", rs.rpaths.CACHE
    per = {s: rs.entry_models(root, cache, "fig6_psi", s, "median") for s in ("nohalo", "halo")}
    sky = per["nohalo"][0]
    om = rs.outline_masks(sky)
    roi = (np.abs(sky.lon) <= 60) & (np.abs(sky.lat) <= 60)
    maps = {}
    for s in ("nohalo", "halo"):
        for b, bins in rs.BANDS.items():
            maps[s, b] = np.where(roi, rs.residual_maps(rs.band_arrays(per[s][1], bins), 2.0)["fractional"], np.nan)
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 6.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.08, top=0.93, wspace=0.08, hspace=0.32)
    for j, b in enumerate(rs.BANDS):
        v = np.nanpercentile(np.abs(maps["nohalo", b]), 98)
        for i, (s, lab) in enumerate((("nohalo", "no halo"), ("halo", "spherical halo, free radial profile"))):
            ax = axs[i, j]
            im = ax.pcolormesh(sky.lon, sky.lat, maps[s, b], cmap="RdBu_r", vmin=-v, vmax=v, shading="auto", rasterized=True)
            ax.contour(sky.lon, sky.lat, om["E"].astype(float), [0.5], colors="k", linewidths=0.8)
            ax.contour(sky.lon, sky.lat, om["Su2010"].astype(float), [0.5], colors="k", linestyles="--", linewidths=0.7)
            ax.set_xlim(60, -60); ax.set_ylim(-60, 60); ax.set_aspect("equal")
            ax.set_title(f"{b}, {lab}", fontsize=8.5)
        cb = fig.colorbar(im, ax=axs[:, j], orientation="horizontal", fraction=0.04, pad=0.09)
        cb.set_label("(data - model) / model", fontsize=8)
    for ax in axs[-1]:
        ax.set_xlabel(r"$\ell$ (deg)")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$b$ (deg)")
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(str(out).replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    print("->", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
