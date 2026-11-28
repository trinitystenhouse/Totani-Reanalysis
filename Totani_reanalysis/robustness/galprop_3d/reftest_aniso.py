#!/usr/bin/env python3
"""3D promotion rule B: the checks on the anisotropic-IC runs, written 23 Nov 2026 before any anisotropic result was read.

Prereg: the pre-registration note (rule B).
Deterministic: no sampling, no random draws. Runs on the Mac on maps pulled from the cluster.

  determinism  a new run's pi0, bremss and ISOTROPIC IC maps against the stored run's, pixel by pixel and plane by plane.
               Pass: max relative difference <= 1e-6 in every component. If any fails, stop: do not read the comparison.
  reftest      (SA50 - SA0)/SA0 of the total pi0 + bremss + IC against the digitised Fig. 8 of Porter et al. 2017, with the
               IC taken from --ic (anisotropic for the corrected test, isotropic to reproduce job 62624). Same energy
               interpolation, NSIDE-64 degrade and comparison as d2_validate.fig8_leg. Criteria unchanged (the scope note D2 Fig. 8 leg,
               1 Nov 2026), in every testable panel: sign agreement >= 0.85, |median (ours - theirs)| <= 1 contour level,
               Pearson r >= 0.9.
  refit        the 20.8 GeV (k05) halo posterior median of the anisotropic refit against the isotropic fit's own posterior.
               "Within 1 sigma" is read as: inside the isotropic fit's 16-84% interval (f_p16, f_p84). Implementation detail fixed
               before any anisotropic result. |delta| in units of the isotropic half-width is reported beside it.

Usage (from Totani_reanalysis/robustness/galprop_3d, fermi env):
  python3 reftest_aniso.py determinism --new-dir <pull>/3Dgas_50_arms_std_final_nf_aniso --ref-dir <pull>/3Dgas_50_arms_std_final_nf \
      --units dnde --out <json>
  python3 reftest_aniso.py reftest --a-dir <pull>/3Dgas_0_arms_std_final_nf_aniso --b-dir <pull>/3Dgas_50_arms_std_final_nf_aniso \
      --ic anisotropic --units dnde --digitised-dir <pull>/fig8_digitised --out <json>
  python3 reftest_aniso.py refit --iso-dir $R2_CACHE/r2_g3d_own_sa50std --aniso-dir $R2_CACHE/r2_g3d_own_sa50std_aniso2 --out <json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import d2_validate as d2  # noqa: E402

PREFIX = {"pi0": "pi0_decay_healpix_57_", "bremss": "bremss_healpix_57_",
          "ics_isotropic": "ics_isotropic_healpix_57_", "ics_anisotropic": "ics_anisotropic_healpix_57_"}
DET_COMPONENTS = ("pi0", "bremss", "ics_isotropic")
DET_TOL = 1e-6
CRIT = {"sign_min": 0.85, "median_levels_max": 1.0, "r_min": 0.9}
TESTABLE = ("1.2GeV", "79GeV")
HALO = "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf"
RULE_BIN = 5   # 20.8 GeV


def md5(p: Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def load(folder: Path, comp: str, units: str) -> dict:
    p = d2.find_one(folder, PREFIX[comp])
    m = d2.load_dnde(p, units)
    m["md5"] = md5(p)
    return m


def determinism(new_dir: Path, ref_dir: Path, units: str) -> dict:
    out = {"new_dir": str(new_dir), "ref_dir": str(ref_dir), "tolerance_relative": DET_TOL, "components": {}}
    ok = True
    for c in DET_COMPONENTS:
        a, b = load(new_dir, c, units), load(ref_dir, c, units)
        same_grid = a["nside"] == b["nside"] and a["E_mev"].shape == b["E_mev"].shape and np.allclose(a["E_mev"], b["E_mev"], rtol=0, atol=0)
        if not same_grid or a["dnde"].shape != b["dnde"].shape:
            out["components"][c] = {"pass": False, "reason": "grids differ", "new_md5": a["md5"], "ref_md5": b["md5"]}
            ok = False
            continue
        den = np.maximum(np.abs(b["dnde"]), np.finfo(float).tiny)
        rel = np.abs(a["dnde"] - b["dnde"]) / den
        worst = np.unravel_index(int(np.argmax(rel)), rel.shape)
        passed = bool(rel.max() <= DET_TOL)
        ok &= passed
        out["components"][c] = {"pass": passed, "max_relative_difference": float(rel.max()),
                                "worst_pixel_plane": [int(worst[0]), int(worst[1])], "identical_bytes": a["md5"] == b["md5"],
                                "new_md5": a["md5"], "ref_md5": b["md5"]}
    out["pass"] = ok
    return out


def total(folder: Path, ic: str, units: str) -> tuple[dict, dict]:
    maps = {c: load(folder, c, units) for c in ("pi0", "bremss", f"ics_{ic}")}
    d2.gio.check_same_grid([{"nside": m["nside"], "ordering": "RING", "E_mev": m["E_mev"], "label": c} for c, m in maps.items()])
    t = {"dnde": sum(m["dnde"] for m in maps.values()), "E_mev": maps["pi0"]["E_mev"], "nside": maps["pi0"]["nside"]}
    return t, {c: m["md5"] for c, m in maps.items()}


def plane_verdict(p: dict) -> dict:
    s, med, r = p["sign_agreement_fraction"], p["ours_minus_theirs_in_levels"]["median"], p["pearson_r"]
    v = {"sign": s is not None and s >= CRIT["sign_min"], "median_offset": abs(med) <= CRIT["median_levels_max"],
         "pearson_r": r is not None and r >= CRIT["r_min"]}
    v["pass"] = all(v.values())
    return v


def reftest(a_dir: Path, b_dir: Path, ic: str, units: str, dig: Path) -> dict:
    import healpy as hp
    summ = json.loads((dig / "fig8_digitised_summary.json").read_text())
    (ta, ma), (tb, mb) = total(a_dir, ic, units), total(b_dir, ic, units)
    d2.gio.check_same_grid([{"nside": t["nside"], "ordering": "RING", "E_mev": t["E_mev"], "label": l} for l, t in (("a", ta), ("b", tb))])
    lon_d, lat_d = d2.lonlat(64)
    res = {"a_dir": str(a_dir), "b_dir": str(b_dir), "ic": ic, "units": units, "input_md5": {"a": ma, "b": mb},
           "quantity": "(SA50 - SA0)/SA0 of the total intensity (pi0 + bremss + IC)", "panel": "SA50",
           "criteria": CRIT, "planes": {}}
    verdicts = []
    for E_t, lab in zip(d2.FIG8_MEV, d2.FIG8_LABELS):
        fa, fb = d2.interp_to_energy(ta["dnde"], ta["E_mev"], E_t), d2.interp_to_energy(tb["dnde"], tb["E_mev"], E_t)
        if fa is None or fb is None:
            res["planes"][lab] = {"energy_MeV": E_t, "status": "not available (below our energy grid, not extrapolated)"}
            continue
        ours = d2.degrade((fb - fa) / fa, 64)
        key = f"SA50_{lab}"
        theirs = np.asarray(hp.read_map(str(dig / f"fig8_{key}_nside64.fits")), float)
        step = float(summ["panels"][key]["level_step"])
        p = {"energy_MeV": E_t, "status": "compared",
             "ours_roi_b10": {"mean": float(np.mean(ours[np.abs(lat_d) >= 10])), "median": float(np.median(ours[np.abs(lat_d) >= 10]))},
             **d2.compare_to_digitised(ours, theirs, lat_d, step)}
        p["verdict"] = plane_verdict(p)
        res["planes"][lab] = p
        if lab in TESTABLE:
            verdicts.append(p["verdict"]["pass"])
    res["pass"] = bool(len(verdicts) == len(TESTABLE) and all(verdicts))
    return res


def refit(iso_dir: Path, aniso_dir: Path, k: int = RULE_BIN) -> dict:
    def get(d: Path):
        f = d / f"mcmc_results_k{k:02d}.npz"
        z = np.load(f, allow_pickle=True)
        labs = [str(x) for x in z["labels"]]
        i = labs.index(HALO)
        return {"file": str(f), "md5": md5(f), "Ectr_GeV": float(z["Ectr_mev"]) / 1e3,
                "p16": float(z["f_p16"][i]), "p50": float(z["f_p50"][i]), "p84": float(z["f_p84"][i]), "labels": labs}
    iso, an = get(iso_dir), get(aniso_dir)
    swapped = [(a, b) for a, b in zip(iso["labels"], an["labels"]) if a != b]
    half = 0.5 * (iso["p84"] - iso["p16"])
    inside = iso["p16"] <= an["p50"] <= iso["p84"]
    return {"bin": k, "isotropic": {k2: v for k2, v in iso.items() if k2 != "labels"},
            "anisotropic": {k2: v for k2, v in an.items() if k2 != "labels"}, "labels_that_differ": swapped,
            "rule": "anisotropic halo f_p50 inside the isotropic fit's [f_p16, f_p84]",
            "delta_over_isotropic_halfwidth": (an["p50"] - iso["p50"]) / half if half > 0 else None, "pass": bool(inside)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("determinism")
    p.add_argument("--new-dir", type=Path, required=True)
    p.add_argument("--ref-dir", type=Path, required=True)
    p.add_argument("--units", required=True, choices=("dnde", "e2dnde"))
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("reftest")
    p.add_argument("--a-dir", type=Path, required=True, help="SA0 run (pulled maps)")
    p.add_argument("--b-dir", type=Path, required=True, help="SA50 run (pulled maps)")
    p.add_argument("--ic", required=True, choices=("anisotropic", "isotropic"))
    p.add_argument("--units", required=True, choices=("dnde", "e2dnde"))
    p.add_argument("--digitised-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("refit")
    p.add_argument("--iso-dir", type=Path, required=True)
    p.add_argument("--aniso-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "determinism":
        res = determinism(a.new_dir, a.ref_dir, a.units)
    elif a.cmd == "reftest":
        res = reftest(a.a_dir, a.b_dir, a.ic, a.units, a.digitised_dir)
    else:
        res = refit(a.iso_dir, a.aniso_dir)
    res["script_md5"] = md5(Path(__file__))
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k in ("pass", "components", "rule", "delta_over_isotropic_halfwidth")}, indent=1)[:3000])
    print("wrote", a.out)
    return 0 if res.get("pass") else 3


if __name__ == "__main__":
    sys.exit(main())
