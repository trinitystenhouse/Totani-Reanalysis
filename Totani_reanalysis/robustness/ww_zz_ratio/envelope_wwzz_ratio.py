#!/usr/bin/env python3
"""
Envelope WW:ZZ rows at WW/ZZ = 2 c_W^4 (1.18, 1.21), against the committed 2:1 rows.

Same members, same spectra, same fit as envelope/dm_fits.py (B5): the member list, each member's halo run and the
unconverged bins it dropped are read from the committed envelope/DM_FITS.json, each spectrum is reloaded with
dm_fits.default_loader(), and dm_fits.fit_all is called with only `dm_fits.dnde_for` replaced for the WWZZ channel by
f_WW * WW + (1 - f_WW) * ZZ, f_WW = r / (1 + r). The Hoof WW dSph limit is used for every mix, as in dm_fits. Ranges and
the paper-style R band use dm_fits.ranges, split 2D / 3D as envelope/split_ranges.py does, with R0 the published fig6
spectrum through the same code at the same mix.

The 2:1 baseline is DM_FITS.json and RANGES_2D_3D.json as committed in d2293dd (5 Nov 2026), read with `git show`, because
dm_fits.py moved to 2 c_W^4 = 1.21 the same day and the working-tree files now carry that mix.

Validation, fixed before the new mixes are read: at r = 2 every stored WWZZ row in DM_FITS.json (m, sigma v, chi^2, R),
the stored published-fig6 WWZZ row and the WWZZ ranges in RANGES_2D_3D.json must be reproduced to 1e-6 relative.
Fail and the new mixes are not written.

No shared file is edited and DM_FITS.json / RANGES_2D_3D.json are not rewritten. Output: ww_zz_ratio/ENVELOPE_WWZZ_ratio.json.

    python3 robustness/ww_zz_ratio/envelope_wwzz_ratio.py      (fermi conda env)
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROB = HERE.parent
REPO = ROB.parents[1]
sys.path.insert(0, str(ROB / "envelope"))
sys.path.insert(0, str(ROB.parent))           # Totani_reanalysis, for core.dsph_limits_multi
import dm_fits as dm  # noqa: E402
import split_ranges as sr  # noqa: E402

RATIOS = {"2p00": 2.0, "1p21": 1.21, "1p18": 1.18}
DM_FITS = ROB / "envelope" / "DM_FITS.json"
RANGES = ROB / "envelope" / "RANGES_2D_3D.json"
OUT = HERE / "ENVELOPE_WWZZ_ratio.json"
BASELINE_COMMIT = "d2293dd"                    # last commit with the 2:1 DM_FITS.json and RANGES_2D_3D.json
KEYS = ("m_GeV", "sigmav_cm3s", "chi2", "R")
_ORIG_DNDE_FOR = dm.dnde_for


def committed(path: Path) -> str:
    rel_path = path.relative_to(REPO).as_posix()
    return subprocess.run(["git", "-C", str(REPO), "show", f"{BASELINE_COMMIT}:{rel_path}"],
                          check=True, capture_output=True, text=True).stdout


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def set_mix(ratio: float) -> float:
    f_ww = ratio / (1.0 + ratio)

    def dnde_for(channel: str):
        if channel == "WWZZ":
            W = dm._wp4()
            return lambda E, m: f_ww * W.pppc_dnde(E, m, "WW") + (1.0 - f_ww) * W.pppc_dnde(E, m, "ZZ")
        return _ORIG_DNDE_FOR(channel)

    dm.dnde_for = dnde_for
    return f_ww


def refit(stored: dict, loader, ratio: float) -> dict:
    f_ww = set_mix(ratio)
    members = []
    for r in stored["members"]:
        rec = loader(r["halo_run"], list(range(13)), strict=False)
        halo = dm.fit_arrays_from_rec(rec, drop=tuple(r["bins_dropped_unconverged"]))
        if [int(k) for k in halo["k"]] != list(r["bins_in_fit"]):
            raise RuntimeError(f"{r['id']}: bins {list(halo['k'])} differ from stored {r['bins_in_fit']}")
        fits = dm.fit_all(halo, channels=("WWZZ",)) if halo["E"].size >= 3 else {}
        members.append({**{k: r[k] for k in ("id", "foreground", "family", "set", "halo_run", "complete", "inadmissible",
                                               "bins_in_fit", "admissibility")}, "fits": fits})
    pub = dm.fit_all(dm.fit_arrays_from_rec(loader("fig6", list(range(13)))), channels=("WWZZ",))["WWZZ"]
    R0 = {"WWZZ": pub["R"]}
    split = {}
    for lab, want in (("headline_2d", False), ("additional_check_3d", True)):
        rows = [m for m in members if sr.is_3d(m["family"]) == want]
        split[lab] = dm.ranges(rows, R0).get("WWZZ")
    return {"WW_over_ZZ": ratio, "f_WW": f_ww, "published_fig6_through_this_code": pub,
            "ranges_all_members": dm.ranges(members, R0).get("WWZZ"), "ranges_split": split, "members": members}


def _close(a, b, tol=1e-6) -> bool:
    return bool(np.isfinite(a) and np.isfinite(b) and abs(a - b) <= tol * max(abs(b), 1e-300))


def validate(stored: dict, stored_ranges: dict, res2: dict) -> dict:
    bad = []
    for old, new in zip(stored["members"], res2["members"]):
        o, n = old["fits"].get("WWZZ", {}), new["fits"].get("WWZZ", {})
        if ("m_GeV" in o) != ("m_GeV" in n):
            bad.append(f"{old['id']}: fit present in one only")
            continue
        if "m_GeV" in o:
            bad += [f"{old['id']}: {k} {n[k]} vs {o[k]}" for k in KEYS if not _close(n[k], o[k])]
    po, pn = stored["published_fig6_through_this_code"]["WWZZ"], res2["published_fig6_through_this_code"]
    bad += [f"published fig6: {k}" for k in ("m_GeV", "sigmav_cm3s", "R") if not _close(pn[k], po[k])]
    for lab in ("headline_2d", "additional_check_3d"):
        o, n = stored_ranges[lab]["dm"]["WWZZ"], res2["ranges_split"][lab]
        for q in ("m", "sigmav", "R"):
            for e in ("min", "max"):
                if not _close(n[q][e], o[q][e]) or n[q][e + "_member"] != o[q][e + "_member"]:
                    bad.append(f"{lab} {q} {e}")
        if [round(x, 9) for x in n["R_total_band_paper_style"]["total_quadrature"]] != \
           [round(x, 9) for x in o["R_total_band_paper_style"]["total_quadrature"]]:
            bad.append(f"{lab} R band")
    return {"pass": not bad, "n_members": len(stored["members"]), "mismatches": bad}


def main() -> int:
    stored_txt, ranges_txt = committed(DM_FITS), committed(RANGES)
    stored, stored_ranges = json.loads(stored_txt), json.loads(ranges_txt)
    loader = dm.default_loader()
    res = {tag: refit(stored, loader, r) for tag, r in RATIOS.items()}
    val = validate(stored, stored_ranges, res["2p00"])
    out = {
        "description": __doc__.split("\n\n")[1].replace("\n", " ").strip(),
        "caveat": dm.CAVEAT,
        "baseline": {f"{BASELINE_COMMIT}:{p.relative_to(REPO)}": hashlib.md5(t.encode()).hexdigest()
                     for p, t in ((DM_FITS, stored_txt), (RANGES, ranges_txt))},
        "inputs_md5": {str(p.relative_to(REPO)): md5(p) for p in
                       (ROB / "envelope" / "dm_fits.py", ROB / "envelope" / "split_ranges.py",
                        ROB / "common" / "halo_spectrum.py", ROB / "cascade_spectra" / "wp4_cascade.py", Path(__file__))},
        "validation_2to1": val,
    }
    if val["pass"]:
        out["ratios"] = res
    OUT.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"validation {'PASS' if val['pass'] else 'FAIL'} ({val['n_members']} members); mismatches: {val['mismatches'][:10]}")
    if not val["pass"]:
        return 2
    for tag, r in res.items():
        p = r["published_fig6_through_this_code"]
        print(f"\n== WW/ZZ {r['WW_over_ZZ']} (f_WW {r['f_WW']:.4f}): published fig6 m {p['m_GeV']:.1f} sv {p['sigmav_cm3s']:.4e} "
              f"chi2 {p['chi2']:.3f} R {p['R']:.4f}")
        for lab, b in r["ranges_split"].items():
            t = b["R_total_band_paper_style"]["total_quadrature"]
            print(f"  {lab} ({b['n_members']}): m {b['m']['min']:.0f}-{b['m']['max']:.0f}, sv {b['sigmav']['min']:.3e}-{b['sigmav']['max']:.3e}, "
                  f"R {b['R']['min']:.2f} ({b['R']['min_member']})-{b['R']['max']:.2f} ({b['R']['max_member']}), band [{t[0]:.2f}, {t[1]:.2f}]")
        for m in r["members"]:
            f = m["fits"].get("WWZZ", {})
            if "m_GeV" in f:
                print(f"    {m['id']:<42} m {f['m_GeV']:7.1f} sv {f['sigmav_cm3s']:.3e} chi2 {f['chi2']:7.2f}/{f['ndof']} R {f['R']:.3f}"
                      f"{' edge' if f['at_grid_edge'] else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
