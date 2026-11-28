#!/usr/bin/env python3
r"""
D2: validate GALPROP v57 before any 3D number is quoted (brief B1; criteria fixed 17 Oct in galprop_3d/the scope note "D2, validation"
and latitude_bands/the scope note Sec. 1 row D). Runs where the GALPROP outputs live (the cluster, galprop/runs/out/<run>).

Legs (as fixed):
  v54-leg   the v54 run of SL_Z6_R30_T150_C2 on WebRun reproduces the downloaded 2012 maps. Optional: it needs the WebRun maps and
            their id (`--webrun-dir`, `--webrun-id`). No WebRun id is on record anywhere in the repo, so without them this leg
            is reported as SKIPPED. It is never invented.
  v57-leg   the same galdef in v57 (`baseline2012`, model key base2012v57): pi0 + bremsstrahlung and IC EACH within 20% of the 2012
            maps at |b| >= 10 in 10-40 GeV. The pass test is fixed: "within 20%" applied to the ROI-integrated flux AND to the median
            pixel ratio, both written. Systematic offsets are documented (by latitude band, by energy plane, per component).
  fig8-leg  (SAb - SAa) / SAa ratio maps of the TOTAL intensity (pi0 + bremss + IC) at the Fig. 8 planes (10.579315 MeV, 1184.057105
            MeV, 78456.78606 MeV) against Porter, Johannesson & Moskalenko 2017 Fig. 8, digitised by d_fig8_digitise.py (NSIDE 64,
            error one colour level = 0.0024). Sign-agreement fraction and the distribution of (ours - theirs) in digitisation
            errors, censoring saturated pixels as the digitiser does. Fig. 8 is GALPROP v56 with the standard 2D ISRF and the standard
            2D ring gas, so NO pair of ours is exactly it: sa0 / sa50 (standard ISRF, 3D gas) is the closest and sa0_r12 / sa50_r12 is
            reported beside it for reference. THIS SCRIPT DOES NOT DECIDE WHICH PAIR PASSES: every pair's verdict field is null until
            the authors chooses (the decision log). The exact pair would need SA0 with 2D ring gas and the standard ISRF (one GALPROP
            run, about 3.5 h and 151 GB on the cluster).
  report    D2_validation.json and D2_report.md from the legs' JSONs.

Our v57 energy grid starts at 50 MeV (galdef E_gamma_min), so the 10.6 MeV Fig. 8 plane cannot be computed and is reported as not
available. Nothing is extrapolated. The other two planes are interpolated log-log in energy between the neighbouring planes.

Reading the maps goes through Totani_paper_check/make_templates/galprop_v57_io.read_skymap, so NSIDE, ORDERING, units (declared on the
command line and checked against the spectral slope), the energy grid and the layout are validated at run time, never assumed. Take
the units, NSIDE and ORDERING for the first real v57 output from `gp_check_outputs.py` and pass them explicitly.

    python3 d2_validate.py v57-leg  --run-dir <runs/out/baseline2012> --ref-dir <2012 OUTPUT dir of SL_Z6_R30_T150_C2> \
        --v57-units dnde --nside 128 --ordering RING [--galdef <galdef_57_baseline2012>]
    python3 d2_validate.py fig8-leg --pair sa0,sa50 --runs-dir <runs/out> --v57-units dnde --digitised-dir <fig8_digitised>
    python3 d2_validate.py fig8-leg --pair sa0_r12,sa50_r12 ...
    python3 d2_validate.py report

Statistical, template-level validation of maps, not of a fit. GALPROP code and data are never committed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "Totani_paper_check" / "make_templates"))
import galprop_v57_io as gio  # noqa: E402

OUT_DIR = HERE
BAND_GEV = (10.0, 40.0)                          # the fixed band
TOLERANCE = 0.20                                 # "within 20%"
FIG8_MEV = (10.579315, 1184.057105, 78456.78606)
FIG8_LABELS = ("10.6MeV", "1.2GeV", "79GeV")
SLOPE_GEV = (1.0, 100.0)                         # energy range of the per-plane offset table

# GALPROP run (output folder) per model, as d3_pipeline.GP_RUN (a test keeps the two equal).
GP_RUN = {
    "sa0": "3Dgas_0_arms_final_nf", "sa50": "3Dgas_50_arms_final_nf", "sa100": "3Dgas_100_arms_final_nf",
    "sa50std": "3Dgas_50_arms_std_final_nf", "sa0std": "3Dgas_0_arms_std_final_nf",  # exact Fig. 8 pair (29 Oct)
    "sa50_r12": "3Dgas_50_arms_final_nf_R12", "sa50_f98": "3Dgas_50_arms_final_nf_F98",
    "sa0_r12": "3Dgas_0_arms_final_nf_R12", "sa100_r12": "3Dgas_100_arms_final_nf_R12",
    "sa0_f98": "3Dgas_0_arms_final_nf_F98", "sa100_f98": "3Dgas_100_arms_final_nf_F98",
    "base2012v57": "baseline2012",
}
PREFIX = {57: {"pi0": "pi0_decay_healpix_57_", "bremss": "bremss_healpix_57_", "ics": "ics_isotropic_healpix_57_"},
          54: {"pi0": "pi0_decay_healpix_54_", "bremss": "bremss_healpix_54_", "ics": "ics_isotropic_healpix_54_"}}
COMPONENTS = ("pi0", "bremss", "ics")
# the two quantities the fixed criterion applies to
CRITERION_QUANTITIES = ("pi0+bremss", "ics")
# Fig. 8 panels: the SA panel each model's number selects (SAx - SA0)/SA0
FIG8_PANEL = {"sa50": "SA50", "sa100": "SA100", "sa50_r12": "SA50", "sa100_r12": "SA100", "sa50std": "SA50"}
DECISION_NOTE = "left for the authors (the decision log): which pair counts for D2"


# ----------------------------------------------------------------------------- reading maps

def find_one(folder: Path, prefix: str) -> Path:
    c = sorted(p for p in Path(folder).iterdir() if p.name.startswith(prefix) and p.name.endswith(".gz"))
    if len(c) != 1:
        raise SystemExit(f"expected exactly one {prefix}*.gz in {folder}, found {[p.name for p in c]}")
    return c[0]


def load_dnde(path: Path, units: str, expect_nside=None, expect_ordering=None, galdef=None) -> dict:
    """One GALPROP HEALPix map as dN/dE [ph cm^-2 s^-1 sr^-1 MeV^-1], RING ordering, validated by galprop_v57_io."""
    sm = gio.read_skymap(str(path))
    if expect_nside is not None:
        gio.check_expectations(sm, expect_nside, expect_ordering or sm["ordering"], galdef)
    dnde = gio.to_dnde(sm, units)
    if sm["ordering"] == "NESTED":
        import healpy as hp
        dnde = np.stack([hp.reorder(dnde[:, k], n2r=True) for k in range(dnde.shape[1])], axis=1)
    return {"dnde": dnde, "E_mev": np.asarray(sm["E_mev"], float), "nside": sm["nside"], "path": str(path), "layout": sm["layout"],
            "tunit": sm["tunit"]}


def load_components(folder: Path, version: int, units: str, expect_nside=None, expect_ordering=None, galdef=None) -> dict:
    maps = {c: load_dnde(find_one(folder, PREFIX[version][c]), units, expect_nside, expect_ordering, galdef) for c in COMPONENTS}
    gio.check_same_grid([{"nside": m["nside"], "ordering": "RING", "E_mev": m["E_mev"], "label": c} for c, m in maps.items()])
    return maps


def lonlat(nside: int):
    import healpy as hp
    lon, lat = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)), lonlat=True)
    return ((lon + 180.0) % 360.0) - 180.0, lat


# ----------------------------------------------------------------------------- map comparison

def regions(lon, lat) -> dict:
    return {"all_b10": np.abs(lat) >= 10.0,
            "roi_l60_b10_60": (np.abs(lon) <= 60) & (np.abs(lat) >= 10) & (np.abs(lat) <= 60)}


LAT_BANDS = {"b10_20": (10, 20), "b20_40": (20, 40), "b40_60": (40, 60), "b60_90": (60, 90.1)}


def on_grid(new: dict, E_ref: np.ndarray) -> tuple[np.ndarray, bool]:
    """new dN/dE on the reference energy planes. Identical grids are used as they are. Otherwise log-log interpolation inside the
    overlap (flagged), and planes outside it are NaN, never extrapolated."""
    if new["E_mev"].shape == E_ref.shape and np.allclose(new["E_mev"], E_ref, rtol=1e-6):
        return new["dnde"], False
    out = np.full((new["dnde"].shape[0], E_ref.size), np.nan)
    ok = (E_ref >= new["E_mev"][0] * (1 - 1e-9)) & (E_ref <= new["E_mev"][-1] * (1 + 1e-9))
    lx, ly = np.log(new["E_mev"]), np.log(np.clip(new["dnde"], 1e-300, None))
    for k in np.where(ok)[0]:
        j = int(np.clip(np.searchsorted(lx, np.log(E_ref[k])) - 1, 0, lx.size - 2))
        w = (np.log(E_ref[k]) - lx[j]) / (lx[j + 1] - lx[j])
        out[:, k] = np.exp((1 - w) * ly[:, j] + w * ly[:, j + 1])
    return out, True


def band_planes(E_mev: np.ndarray, band_gev=BAND_GEV) -> np.ndarray:
    return (E_mev >= band_gev[0] * 1e3 * (1 - 1e-9)) & (E_mev <= band_gev[1] * 1e3 * (1 + 1e-9))


def band_flux(dnde: np.ndarray, E_mev: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """Band flux per pixel up to a constant: sum over the band's planes of dN/dE x E (a uniform step in ln E)."""
    return np.sum(dnde[:, sel] * E_mev[sel][None, :], axis=1)


def ratio_stats(f_new: np.ndarray, f_ref: np.ndarray, pix: np.ndarray, tol: float = TOLERANCE) -> dict:
    """The fixed criterion's two numbers, and the context. All pixels have the same solid angle, so the ROI-integrated flux ratio is
    the ratio of the sums."""
    a, b = f_new[pix], f_ref[pix]
    ok = np.isfinite(a) & np.isfinite(b) & (b > 0)
    a, b = a[ok], b[ok]
    r = a / b
    integ = float(a.sum() / b.sum())
    med = float(np.median(r))
    return {"n_pixels": int(ok.sum()), "integrated_ratio": integ, "median_pixel_ratio": med,
            "p16_p84_pixel_ratio": [float(np.percentile(r, 16)), float(np.percentile(r, 84))],
            "frac_pixels_within_20pct": float(np.mean(np.abs(r - 1.0) <= tol)),
            "mean_ln_ratio": float(np.mean(np.log(r))), "rms_ln_ratio": float(np.std(np.log(r))),
            "integrated_within_20pct": bool(abs(integ - 1.0) <= tol), "median_within_20pct": bool(abs(med - 1.0) <= tol),
            "pass": bool(abs(integ - 1.0) <= tol and abs(med - 1.0) <= tol)}


def compare_maps(ref: dict, new: dict, lon, lat, label: str) -> tuple[dict, dict]:
    """Ratio statistics of new / ref, per quantity (pi0, bremss, ics, pi0+bremss) in 10-40 GeV, with offsets by latitude band and
    by energy plane. ref and new are dicts component -> load_dnde record."""
    E = ref["pi0"]["E_mev"]
    sel = band_planes(E)
    if not sel.any():
        raise SystemExit("no energy plane between 10 and 40 GeV in the reference grid")
    grid_flag = False
    newd = {}
    for c in COMPONENTS:
        newd[c], f = on_grid(new[c], E)
        grid_flag |= f
    refd = {c: ref[c]["dnde"] for c in COMPONENTS}
    refd["pi0+bremss"], newd["pi0+bremss"] = refd["pi0"] + refd["bremss"], newd["pi0"] + newd["bremss"]
    reg = regions(lon, lat)
    out = {"label": label, "band_GeV": list(BAND_GEV), "planes_in_band_MeV": [float(x) for x in E[sel]],
           "energy_grid_interpolated": bool(grid_flag), "tolerance": TOLERANCE, "quantities": {}}
    ratio_maps = {}
    for q in COMPONENTS + ("pi0+bremss",):
        fn, fr = band_flux(newd[q], E, sel), band_flux(refd[q], E, sel)
        blk = {name: ratio_stats(fn, fr, pix) for name, pix in reg.items()}
        blk["by_latitude_band"] = {k: ratio_stats(fn, fr, (np.abs(lat) >= lo) & (np.abs(lat) < hi)) for k, (lo, hi) in LAT_BANDS.items()}
        per = {}
        for k in np.where((E >= SLOPE_GEV[0] * 1e3) & (E <= SLOPE_GEV[1] * 1e3))[0]:
            a, b = newd[q][reg["all_b10"], k], refd[q][reg["all_b10"], k]
            per[f"{E[k] / 1e3:.3g}GeV"] = float(np.nansum(a) / np.nansum(b))
        blk["integrated_ratio_by_plane_b10"] = per
        out["quantities"][q] = blk
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio_maps[q] = np.where(fr > 0, fn / fr, np.nan)
    crit = {q: out["quantities"][q]["all_b10"] for q in CRITERION_QUANTITIES}
    out["criterion"] = {"definition": "within 20% at |b| >= 10, 10-40 GeV, for BOTH the ROI-integrated flux ratio and the median pixel ratio, "
                                      "for pi0+bremss and for IC each",
                        "per_quantity": {q: {"integrated_ratio": v["integrated_ratio"], "median_pixel_ratio": v["median_pixel_ratio"],
                                             "pass": v["pass"]} for q, v in crit.items()},
                        "pass": bool(all(v["pass"] for v in crit.values()))}
    return out, ratio_maps


# ----------------------------------------------------------------------------- Fig. 8 leg

def interp_to_energy(dnde: np.ndarray, E_mev: np.ndarray, E_target: float):
    """dN/dE at E_target, log-log between the neighbouring planes. None if E_target is outside the grid (never extrapolated)."""
    if E_target < E_mev[0] * (1 - 1e-9) or E_target > E_mev[-1] * (1 + 1e-9):
        return None
    lx = np.log(E_mev)
    j = int(np.clip(np.searchsorted(lx, np.log(E_target)) - 1, 0, lx.size - 2))
    w = (np.log(E_target) - lx[j]) / (lx[j + 1] - lx[j])
    return np.exp((1 - w) * np.log(np.clip(dnde[:, j], 1e-300, None)) + w * np.log(np.clip(dnde[:, j + 1], 1e-300, None)))


def total_dnde(maps: dict) -> dict:
    gio.check_same_grid([{"nside": maps[c]["nside"], "ordering": "RING", "E_mev": maps[c]["E_mev"], "label": c} for c in COMPONENTS])
    return {"dnde": sum(maps[c]["dnde"] for c in COMPONENTS), "E_mev": maps["pi0"]["E_mev"], "nside": maps["pi0"]["nside"]}


def degrade(m: np.ndarray, nside_out: int) -> np.ndarray:
    import healpy as hp
    return hp.ud_grade(m, nside_out, order_in="RING", order_out="RING")


def censor_saturated(theirs: np.ndarray, step: float) -> np.ndarray:
    """True where the digitised value is usable: finite and not at either end of the colour bar (|v| >= 0.3 - 1.5 step), as
    d_fig8_digitise.py censors."""
    return np.isfinite(theirs) & (np.abs(theirs) < 0.3 - 1.5 * step)


def compare_to_digitised(ours: np.ndarray, theirs: np.ndarray, lat: np.ndarray, step: float) -> dict:
    """Sign and size agreement of our (SAb - SAa)/SAa map with the digitised panel, |b| >= 10, saturated pixels censored.
    Sign: over pixels where both |ours| and |theirs| exceed one colour level (below that the sign is within the digitisation error).
    z = (ours - theirs) / (one colour level). Size: rms ratio and the through-origin slope of ours on theirs."""
    use = (np.abs(lat) >= 10.0) & np.isfinite(ours) & censor_saturated(theirs, step)
    o, t = ours[use], theirs[use]
    big = (np.abs(o) > step) & (np.abs(t) > step)
    z = (o - t) / step
    out = {"n_pixels_compared": int(use.sum()), "n_censored_or_missing_in_b10": int(((np.abs(lat) >= 10) & ~use).sum()),
           "digitisation_level_step": step, "digitisation_halfwidth": 0.5 * step,
           "sign_agreement_fraction": float(np.mean(np.sign(o[big]) == np.sign(t[big]))) if big.any() else None,
           "n_pixels_for_sign": int(big.sum()),
           "ours_minus_theirs_in_levels": {"p16": float(np.percentile(z, 16)), "median": float(np.median(z)), "p84": float(np.percentile(z, 84))},
           "frac_within_1_level": float(np.mean(np.abs(z) <= 1.0)), "frac_within_3_levels": float(np.mean(np.abs(z) <= 3.0)),
           "rms_ours": float(np.sqrt(np.mean(o ** 2))), "rms_theirs": float(np.sqrt(np.mean(t ** 2))),
           "rms_ratio_ours_over_theirs": float(np.sqrt(np.mean(o ** 2)) / np.sqrt(np.mean(t ** 2))) if np.mean(t ** 2) > 0 else None,
           "slope_ours_on_theirs": float(np.sum(o * t) / np.sum(t * t)) if np.sum(t * t) > 0 else None,
           "pearson_r": float(np.corrcoef(o, t)[0, 1]) if o.size > 2 and np.std(o) > 0 and np.std(t) > 0 else None}
    return out


def fig8_leg(pair: str, runs_dir: Path, units: str, digitised_dir: Path, nside_in=None, ordering=None, galdef=None, keep: dict | None = None) -> dict:
    a, b = pair.split(",")
    for m in (a, b):
        if m not in GP_RUN:
            raise SystemExit(f"unknown model {m!r}, choose from {sorted(GP_RUN)}")
    if b not in FIG8_PANEL:
        raise SystemExit(f"{b} has no Fig. 8 panel (SA50 or SA100 against SA0)")
    summ = json.loads((digitised_dir / "fig8_digitised_summary.json").read_text())
    maps = {m: total_dnde(load_components(runs_dir / GP_RUN[m], 57, units, nside_in, ordering, galdef)) for m in (a, b)}
    gio.check_same_grid([{"nside": maps[m]["nside"], "ordering": "RING", "E_mev": maps[m]["E_mev"], "label": m} for m in (a, b)])
    import healpy as hp
    nside_d = 64
    lon_d, lat_d = lonlat(nside_d)
    res = {"pair": pair, "digitised_panel": FIG8_PANEL[b],
           "gas_and_isrf_note": ("our pair: " + ("3D gas, standard 2D ISRF" if "r12" not in pair else "3D gas, 3D ISRF R12") +
                                 "; Fig. 8: standard 2D ring gas and standard 2D ISRF, GALPROP v56. "
                                 "The gas differs, and for an R12 pair so does the radiation field."),
           "quantity": "(SAb - SAa)/SAa of the total intensity (pi0 + bremss + IC)", "verdict": None, "verdict_note": DECISION_NOTE,
           "planes": {}}
    for E_t, lab in zip(FIG8_MEV, FIG8_LABELS):
        fa, fb = (interp_to_energy(maps[m]["dnde"], maps[m]["E_mev"], E_t) for m in (a, b))
        if fa is None or fb is None:
            res["planes"][lab] = {"energy_MeV": E_t, "status": "not available",
                                  "reason": f"our v57 energy grid starts at {maps[a]['E_mev'][0]:.0f} MeV (galdef E_gamma_min), above {E_t} MeV; not extrapolated"}
            continue
        ratio = (fb - fa) / fa
        ours = degrade(ratio, nside_d)
        key = f"{FIG8_PANEL[b]}_{lab}"
        theirs = hp.read_map(str(digitised_dir / f"fig8_{key}_nside{nside_d}.fits"))
        step = float(summ["panels"][key]["level_step"])
        if keep is not None:
            keep[lab] = (ours, np.asarray(theirs, float), step)
        res["planes"][lab] = {"energy_MeV": E_t, "status": "compared", "panel": key,
                              "ours_roi_b10": {"mean": float(np.mean(ours[np.abs(lat_d) >= 10])), "median": float(np.median(ours[np.abs(lat_d) >= 10]))},
                              **compare_to_digitised(ours, np.asarray(theirs, float), lat_d, step)}
    return res


# ----------------------------------------------------------------------------- figures

def figure_v57(res: dict, rmaps: dict, path: Path) -> None:
    """Ratio maps (v57 / 2012) of pi0+bremss and IC in 10-40 GeV at |b| >= 10, and the pixel-ratio histograms with the 20% band."""
    import matplotlib
    matplotlib.use("Agg")
    import healpy as hp
    import matplotlib.pyplot as plt
    nside = hp.npix2nside(len(next(iter(rmaps.values()))))
    lon, lat = lonlat(nside)
    fig = plt.figure(figsize=(11, 7))
    for i, q in enumerate(CRITERION_QUANTITIES):
        m = np.where(np.abs(lat) >= 10, rmaps[q], np.nan)
        hp.mollview(m, fig=fig.number, sub=(2, 2, 1 + i), title=f"{q}: v57 / 2012, 10-40 GeV, |b| >= 10", min=0.6, max=1.4, cmap="RdBu_r", unit="ratio")
        ax = fig.add_subplot(2, 2, 3 + i)
        r = rmaps[q][np.abs(lat) >= 10]
        r = r[np.isfinite(r)]
        ax.hist(r, bins=np.linspace(0.4, 1.8, 80), color="0.4")
        for x in (0.8, 1.2):
            ax.axvline(x, color="k", ls=":")
        s = res["quantities"][q]["all_b10"]
        ax.axvline(s["integrated_ratio"], color="C1", label=f"integrated {s['integrated_ratio']:.3f}")
        ax.axvline(s["median_pixel_ratio"], color="C2", label=f"median {s['median_pixel_ratio']:.3f}")
        ax.set_xlabel("pixel ratio v57 / 2012")
        ax.legend(fontsize="small")
    fig.suptitle("D2 v57 leg: " + ("PASS" if res["criterion"]["pass"] else "FAIL") + " (within 20% for the integrated flux and the median pixel)", y=1.04)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def figure_fig8(res: dict, keep: dict, path: Path) -> None:
    """Our (SAb - SAa)/SAa against the digitised panel, per plane that was compared: our map, theirs, and the scatter."""
    import matplotlib
    matplotlib.use("Agg")
    import healpy as hp
    import matplotlib.pyplot as plt
    labs = [k for k in keep]
    fig = plt.figure(figsize=(12, 3.6 * max(len(labs), 1)))
    for i, lab in enumerate(labs):
        ours, theirs, step = keep[lab]
        lat = lonlat(hp.npix2nside(len(ours)))[1]
        hp.mollview(ours, fig=fig.number, sub=(len(labs), 3, 3 * i + 1), title=f"ours {res['pair']} {lab}", min=-0.3, max=0.3, cmap="jet")
        hp.mollview(np.where(censor_saturated(theirs, step), theirs, np.nan), fig=fig.number, sub=(len(labs), 3, 3 * i + 2),
                    title=f"Fig. 8 {res['digitised_panel']} {lab} (saturated censored)", min=-0.3, max=0.3, cmap="jet")
        ax = fig.add_subplot(len(labs), 3, 3 * i + 3)
        use = (np.abs(lat) >= 10) & np.isfinite(ours) & censor_saturated(theirs, step)
        ax.plot(theirs[use], ours[use], ".", ms=2, color="0.3")
        ax.plot([-0.3, 0.3], [-0.3, 0.3], "k:")
        ax.set_xlabel("Fig. 8 (digitised)")
        ax.set_ylabel("ours")
    fig.suptitle("D2 Fig. 8 leg, " + res["pair"] + ": no verdict", y=1.02)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- legs

def v57_leg(run_dir: Path, ref_dir: Path, units: str, nside=None, ordering=None, galdef=None, ref_units: str = "dnde", map_dir: Path | None = None,
            figure: Path | None = None) -> dict:
    new = load_components(run_dir, 57, units, nside, ordering, galdef)
    ref = load_components(ref_dir, 54, ref_units)
    if new["pi0"]["nside"] != ref["pi0"]["nside"]:
        raise SystemExit(f"NSIDE differs: v57 {new['pi0']['nside']}, 2012 {ref['pi0']['nside']} (rerun with healpix_order 7, as the 2012 maps)")
    lon, lat = lonlat(ref["pi0"]["nside"])
    res, rmaps = compare_maps(ref, new, lon, lat, "v57 baseline2012 / 2012 maps (SL_Z6_R30_T150_C2)")
    res.update({"leg": "v57", "run_dir": str(run_dir), "reference_dir": str(ref_dir), "v57_units_declared": units,
                "files_v57": {c: Path(new[c]["path"]).name for c in COMPONENTS}, "files_2012": {c: Path(ref[c]["path"]).name for c in COMPONENTS}})
    if figure is not None:
        figure_v57(res, rmaps, figure)
    if map_dir is not None:
        import healpy as hp
        map_dir.mkdir(parents=True, exist_ok=True)
        for q, m in rmaps.items():
            hp.write_map(str(map_dir / f"d2_ratio_{q.replace('+', '_')}.fits"), m, overwrite=True, dtype=np.float64)
    return res


def v54_leg(webrun_dir, webrun_id, ref_dir: Path, units: str = "dnde") -> dict:
    if not webrun_dir or not webrun_id:
        return {"leg": "v54", "status": "SKIPPED",
                "reason": "no WebRun run id is on record anywhere in the repo, so the WebRun maps cannot be named. Not invented. "
                          "Pass --webrun-dir and --webrun-id once a WebRun run of SL_Z6_R30_T150_C2 exists."}
    new = load_components(Path(webrun_dir), 54, units)
    ref = load_components(ref_dir, 54, units)
    lon, lat = lonlat(ref["pi0"]["nside"])
    res, _ = compare_maps(ref, new, lon, lat, f"WebRun {webrun_id} / downloaded 2012 maps")
    res.update({"leg": "v54", "status": "run", "webrun_id": webrun_id, "note": "no numeric criterion is fixed for this leg (reproduce closely): statistics only"})
    return res


# ----------------------------------------------------------------------------- report

def build_report(v57: dict | None, v54: dict | None, fig8s: list[dict]) -> dict:
    return {"title": "D2: GALPROP v57 validation", "criteria_source": "galprop_3d/the scope note, D2 validation (fixed 17 Oct 2026)",
            "v54_leg": v54 or {"status": "not run"},
            "v57_leg": v57 or {"status": "not run"},
            "fig8_leg": {"pairs": {f["pair"]: f for f in fig8s},
                         "note": "No pair of ours is exactly Fig. 8's (SA0 and SA50 both with 2D ring gas and the standard ISRF). Every verdict is null: "
                                 + DECISION_NOTE + ". The missing run is SA0 with 2D ring gas and the standard ISRF (one GALPROP run, about 3.5 h and 151 GB).",
                         "verdict": None},
            "d2_verdict": None,
            "d2_verdict_note": "D2 passes only when the v57 leg passes AND the authors records the Fig. 8 pair that counts and its verdict. Until then every 3D number "
                               "carries 'GALPROP v57 validation (D2) not passed'.",
            "v57_leg_pass": None if not v57 or "criterion" not in v57 else v57["criterion"]["pass"]}


def to_markdown(rep: dict) -> str:
    L = ["# D2: GALPROP v57 validation", "", "Statistical validation of maps. Criteria fixed 17 Oct (galprop_3d/the scope note).", ""]
    v54 = rep["v54_leg"]
    L += ["## v54 leg (WebRun)", "", f"{v54.get('status')}: {v54.get('reason', v54.get('note', ''))}", ""]
    v = rep["v57_leg"]
    L += ["## v57 leg (baseline2012 against the 2012 maps, |b| >= 10, 10-40 GeV)", ""]
    if "criterion" not in v:
        L += ["Not run.", ""]
    else:
        L += [v["criterion"]["definition"] + ".", "",
              "| quantity | integrated ratio | median pixel ratio | 16-84 pixel ratio | within 20% (integrated, median) | pixels within 20% |", "|---|---|---|---|---|---|"]
        for q, blk in v["quantities"].items():
            s = blk["all_b10"]
            L.append(f"| {q}{' (criterion)' if q in CRITERION_QUANTITIES else ''} | {s['integrated_ratio']:.3f} | {s['median_pixel_ratio']:.3f} | "
                     f"[{s['p16_p84_pixel_ratio'][0]:.2f}, {s['p16_p84_pixel_ratio'][1]:.2f}] | "
                     f"{'yes' if s['integrated_within_20pct'] else 'NO'}, {'yes' if s['median_within_20pct'] else 'NO'} | {s['frac_pixels_within_20pct']:.2f} |")
        L += ["", f"**Verdict of the leg: {'PASS' if v['criterion']['pass'] else 'FAIL'}** (both numbers, pi0+bremss and IC each).", "",
              "Offsets by latitude band (integrated ratio):", "", "| quantity | " + " | ".join(LAT_BANDS) + " |", "|---|" + "---|" * len(LAT_BANDS)]
        for q, blk in v["quantities"].items():
            L.append(f"| {q} | " + " | ".join(f"{blk['by_latitude_band'][k]['integrated_ratio']:.3f}" for k in LAT_BANDS) + " |")
        if v.get("energy_grid_interpolated"):
            L += ["", "The v57 energy grid differs from the 2012 grid: v57 was interpolated log-log onto the 2012 planes."]
        L.append("")
    L += ["## Fig. 8 leg (Porter et al. 2017)", "", rep["fig8_leg"]["note"], ""]
    for pair, f in rep["fig8_leg"]["pairs"].items():
        L += [f"### pair {pair} against the {f['digitised_panel']} panels", "", f["gas_and_isrf_note"], "",
              "| plane | status | sign agreement | (ours - theirs) in levels, 16 / 50 / 84 | within 1 / 3 levels | rms ratio | slope | r |", "|---|---|---|---|---|---|---|---|"]
        for lab, p in f["planes"].items():
            if p["status"] != "compared":
                L.append(f"| {lab} | {p['status']}: {p['reason']} | | | | | | |")
                continue
            z = p["ours_minus_theirs_in_levels"]
            g = lambda x: "-" if x is None else f"{x:.3f}"        # noqa: E731
            L.append(f"| {lab} | compared ({p['n_pixels_compared']} pixels, one level = {p['digitisation_level_step']:.4f}) | {g(p['sign_agreement_fraction'])} | "
                     f"{z['p16']:.1f} / {z['median']:.1f} / {z['p84']:.1f} | {p['frac_within_1_level']:.2f} / {p['frac_within_3_levels']:.2f} | "
                     f"{g(p['rms_ratio_ours_over_theirs'])} | {g(p['slope_ours_on_theirs'])} | {g(p['pearson_r'])} |")
        L += ["", f"Verdict: {f['verdict']} ({f['verdict_note']}).", ""]
    L += ["## D2", "", rep["d2_verdict_note"], ""]
    return "\n".join(L)


# ----------------------------------------------------------------------------- CLI

def _write(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, default=float) + "\n")
    print("wrote", path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("v57-leg", "fig8-leg", "v54-leg"):
        p = sub.add_parser(name)
        p.add_argument("--out-dir", type=Path, default=OUT_DIR)
        if name != "fig8-leg":
            p.add_argument("--ref-dir", type=Path, required=True, help="folder with the 2012 pi0, bremss and IC .gz maps of SL_Z6_R30_T150_C2")
    v = sub.choices["v57-leg"]
    v.add_argument("--run-dir", type=Path, required=True, help="GALPROP v57 output folder of baseline2012")
    for p in (v, sub.choices["fig8-leg"]):
        p.add_argument("--v57-units", required=True, choices=["dnde", "e2dnde"], help="from gp_check_outputs.py, never assumed")
        p.add_argument("--nside", type=int, default=None)
        p.add_argument("--ordering", default=None)
        p.add_argument("--galdef", type=Path, default=None)
    v.add_argument("--ref-units", default="dnde", choices=["dnde", "e2dnde"])
    v.add_argument("--map-dir", type=Path, default=None, help="write the ratio maps here (outside git)")
    v.add_argument("--figure", type=Path, default=None, help="write the ratio-map and histogram figure here")
    f = sub.choices["fig8-leg"]
    f.add_argument("--pair", required=True, help="a,b: models whose (b - a)/a is compared with Fig. 8, e.g. sa0,sa50 or sa0_r12,sa50_r12")
    f.add_argument("--runs-dir", type=Path, required=True, help="galprop/runs/out")
    f.add_argument("--figure", type=Path, default=None, help="write the maps and scatter figure here")
    f.add_argument("--digitised-dir", type=Path, required=True, help="folder with fig8_*_nside64.fits and fig8_digitised_summary.json")
    w = sub.choices["v54-leg"]
    w.add_argument("--webrun-dir", type=Path, default=None)
    w.add_argument("--webrun-id", default=None)
    r = sub.add_parser("report")
    r.add_argument("--out-dir", type=Path, default=OUT_DIR)
    a = ap.parse_args(argv)
    if a.cmd == "v57-leg":
        res = v57_leg(a.run_dir, a.ref_dir, a.v57_units, a.nside, a.ordering, a.galdef, a.ref_units, a.map_dir, a.figure)
        _write(a.out_dir / "D2_v57_leg.json", res)
        print("v57 leg:", "PASS" if res["criterion"]["pass"] else "FAIL", json.dumps(res["criterion"]["per_quantity"]))
    elif a.cmd == "v54-leg":
        res = v54_leg(a.webrun_dir, a.webrun_id, a.ref_dir)
        _write(a.out_dir / "D2_v54_leg.json", res)
    elif a.cmd == "fig8-leg":
        keep = {} if a.figure else None
        res = fig8_leg(a.pair, a.runs_dir, a.v57_units, a.digitised_dir, a.nside, a.ordering, a.galdef, keep)
        if a.figure and keep:
            figure_fig8(res, keep, a.figure)
        _write(a.out_dir / f"D2_fig8_{a.pair.replace(',', '_')}.json", res)
    else:
        load = lambda n: json.loads((a.out_dir / n).read_text()) if (a.out_dir / n).exists() else None      # noqa: E731
        fig8 = [json.loads(p.read_text()) for p in sorted(a.out_dir.glob("D2_fig8_*.json"))]
        rep = build_report(load("D2_v57_leg.json"), load("D2_v54_leg.json") or v54_leg(None, None, Path(".")), fig8)
        _write(a.out_dir / "D2_validation.json", rep)
        (a.out_dir / "D2_report.md").write_text(to_markdown(rep))
        print("wrote", a.out_dir / "D2_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
