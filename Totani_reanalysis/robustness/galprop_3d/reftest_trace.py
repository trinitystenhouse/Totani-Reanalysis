"""Reference-test (Porter et al. 2017 Fig. 8) trace, 23 Nov 2026. Deterministic: no sampling, no random draws.

  galdef  key-by-key diff of our v57 galdefs (sa0std, sa50std) against the published v56 galdefs of Porter et al. 2017,
          and of our pjm_fixed source-class files against the published ones.
  split   (SA50 - SA0)/SA0 per component (pi0, bremss, IC) and total at the Fig. 8 planes 1.2 GeV and 79 GeV, |b| >= 10,
          with the same energy interpolation (d2_validate.interp_to_energy) and the same NSIDE-64 degrade as the Fig. 8 leg,
          and each component's share of the total contrast.

Usage:
  python3 reftest_trace.py galdef --pull-dir <cluster_pull_2026-11-23_reftest> --out <json>
  python3 reftest_trace.py split  --pull-dir <cluster_pull_2026-11-23_reftest> --out <json> [--units dnde]
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Keys that bear on electrons, energy losses, the B field, the ISRF, the solver or time steps.
FLAG_PATTERNS = [r"electron", r"^B_field", r"ISRF", r"loss", r"^start_timestep", r"^end_timestep", r"timestep", r"^solution",
                 r"^solver", r"^network", r"^n_spatial", r"^Ekin", r"^p_", r"^E_gamma", r"^IC_", r"^bremss", r"^synchrotron",
                 r"^secondary_", r"^knock_on", r"^nHI_model", r"^nH2_model", r"^HII", r"^n_X_CO", r"X_CO", r"^D0_xx",
                 r"^D_g", r"^D_rigid", r"^v_Alfven", r"^diff_reacc", r"^convection", r"^z_max", r"^r_max", r"^dr", r"^dz",
                 r"^dx", r"^dy", r"^x_", r"^y_", r"^z_", r"^r_", r"^max_Z", r"^use_"]


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def parse_galdef(p: Path) -> dict:
    d = {}
    for line in p.read_text(errors="replace").splitlines():
        s = line.split("#", 1)[0].rstrip()
        if "=" not in s or s.lstrip().startswith("#"):
            continue
        k, v = s.split("=", 1)
        k, v = k.strip(), " ".join(v.split())
        if k:
            d[k] = v
    return d


def flagged(k: str) -> bool:
    return any(re.search(pat, k, re.I) for pat in FLAG_PATTERNS)


def diff_dicts(ours: dict, theirs: dict) -> list:
    rows = []
    for k in sorted(set(ours) | set(theirs)):
        a, b = ours.get(k), theirs.get(k)
        if a != b:
            rows.append({"key": k, "ours_v57": a, "published_v56": b, "flag": flagged(k)})
    return rows


def cmd_galdef(a) -> dict:
    pd = a.pull_dir
    out = {"what": "key-by-key diff, ours (v57 galdef as run) vs Porter et al. 2017 published v56 galdef", "pairs": {}}
    for m, fn in (("sa0std", "3Dgas_0_arms_std_final_nf"), ("sa50std", "3Dgas_50_arms_std_final_nf")):
        ours, theirs = pd / "galdef" / f"galdef_57_{fn}", pd / "published" / f"galdef_56_{fn}"
        rows = diff_dicts(parse_galdef(ours), parse_galdef(theirs))
        out["pairs"][m] = {"ours": str(ours.relative_to(pd)), "ours_md5": md5(ours), "published": str(theirs.relative_to(pd)),
                           "published_md5": md5(theirs), "n_differing_keys": len(rows), "differences": rows}
    sc = {}
    for fn in ("sourceClass_3Disrf_std.pars", "sourceClass_3Disrf_std_50_arms.pars"):
        o, t = pd / "galdef" / f"pjm_fixed_{fn}", pd / "published" / fn
        if o.exists() and t.exists():
            rows = diff_dicts(parse_galdef(o), parse_galdef(t))
            sc[fn] = {"ours_md5": md5(o), "published_md5": md5(t), "n_differing_keys": len(rows), "differences": rows}
        else:
            sc[fn] = {"status": "missing", "ours_exists": o.exists(), "published_exists": t.exists()}
    out["source_class_files"] = sc
    return out


def cmd_split(a) -> dict:
    import healpy as hp
    import d2_validate as dv
    pd = a.pull_dir / "maps"
    runs = {"sa0std": "3Dgas_0_arms_std_final_nf", "sa50std": "3Dgas_50_arms_std_final_nf"}
    comp = {}
    inputs = {}
    for m, run in runs.items():
        comps = dv.load_components(pd / run, 57, a.units, None, None, None)
        for f in sorted((pd / run).glob("*.gz")):
            inputs[str(f.relative_to(a.pull_dir))] = md5(f)
        comp[m] = comps
    nside_d = 64
    lon_d, lat_d = dv.lonlat(nside_d)
    roi = np.abs(lat_d) >= 10
    res = {"what": "(SA50-SA0)/SA0 per component and total, |b|>=10, NSIDE 64, Fig. 8 planes",
           "inputs_md5": inputs, "units": a.units, "planes": {}}
    for E_t, lab in zip(dv.FIG8_MEV, dv.FIG8_LABELS):
        fl = {}
        ok = True
        for m in runs:
            fl[m] = {}
            for c in dv.COMPONENTS:
                v = dv.interp_to_energy(comp[m][c]["dnde"], comp[m][c]["E_mev"], E_t)
                if v is None:
                    ok = False
                    break
                fl[m][c] = v
            if not ok:
                break
        if not ok:
            res["planes"][lab] = {"status": "not available (below the v57 energy grid)"}
            continue
        tot = {m: sum(fl[m][c] for c in dv.COMPONENTS) for m in runs}
        P = {"energy_MeV": E_t}
        # total contrast, as in the Fig. 8 leg
        rt = dv.degrade((tot["sa50std"] - tot["sa0std"]) / tot["sa0std"], nside_d)
        P["total"] = {"median": float(np.median(rt[roi])), "mean": float(np.mean(rt[roi])), "rms": float(np.sqrt(np.mean(rt[roi] ** 2)))}
        dtot = dv.degrade(tot["sa50std"] - tot["sa0std"], nside_d)
        for c in dv.COMPONENTS:
            r = dv.degrade((fl["sa50std"][c] - fl["sa0std"][c]) / fl["sa0std"][c], nside_d)
            dc = dv.degrade(fl["sa50std"][c] - fl["sa0std"][c], nside_d)
            frac_sa0 = dv.degrade(fl["sa0std"][c] / tot["sa0std"], nside_d)
            share = dc[roi].sum() / dtot[roi].sum()
            # contribution to the total contrast: (dc / tot_sa0) summed over pixels, as a share of the summed total contrast
            contrib = dv.degrade(( fl["sa50std"][c] - fl["sa0std"][c]) / tot["sa0std"], nside_d)
            P[c] = {"own_contrast_median": float(np.median(r[roi])), "own_contrast_rms": float(np.sqrt(np.mean(r[roi] ** 2))),
                    "fraction_of_SA0_total_median": float(np.median(frac_sa0[roi])),
                    "share_of_summed_intensity_difference": float(share),
                    "contribution_to_total_contrast_median": float(np.median(contrib[roi])),
                    "contribution_to_total_contrast_rms": float(np.sqrt(np.mean(contrib[roi] ** 2)))}
        res["planes"][lab] = P
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["galdef", "split"])
    ap.add_argument("--pull-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--units", default="dnde", choices=["dnde", "e2dnde"])
    a = ap.parse_args()
    res = cmd_galdef(a) if a.cmd == "galdef" else cmd_split(a)
    res["script"] = str(Path(__file__).name)
    res["script_md5"] = md5(Path(__file__))
    res["command"] = " ".join(sys.argv)
    a.out.write_text(json.dumps(res, indent=1))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
