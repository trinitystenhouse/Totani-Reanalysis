#!/usr/bin/env python3
"""Headline (2D) and 3D ranges, kept apart (written 3 Nov 2026).

Decision 29 Oct 2026 (the scope note): the 3D GALPROP v57 members enter the headline only if D2 passes. D2 failed
on 1 Nov (galprop_3d/the scope note), so they are an additional check. envelope.py and dm_fits.py quote one range over every
gated admissible member, 2D and 3D together. This script splits those ranges by family, from ENVELOPE.json and
DM_FITS.json (no refit), and labels which members carry a re-derived Cholis geometry (Stage G re-fit on our data): their
best-fit edges were not reproduced in 2D with their method (C2D V1, V2 opposite sign, 3 Nov), so every such number carries
that caveat. From 24 Nov 2026 the headline also holds the 2D IEM grid members (Fig. 7 disk-cut scan fits, bins k00-k09,
envelope.py family GRID_FAMILY): in the halo range, and in the DM mass, sigma v and R ranges but in no chi^2/nu range
(dm_fits.py). Output RANGES_2D_3D.json and .md.
    python3 robustness/envelope/split_ranges.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dm_fits as dm  # noqa: E402

REDERIVED = ("a179500e", "33177cef", "fb69381f")
CAVEAT_REDERIVED = ("geometry re-derived by us; their best-fit edges were not reproduced in 2D with their method "
                    "(C2D: outline E vs Su2010 of opposite sign to theirs)")


def is_3d(fam: str) -> bool:
    return str(fam).startswith("v57")


def env_range(rows, want3d):
    v = [(r["halo_coefficient"]["k05"][1], r["id"]) for r in rows
         if r["gate"]["status"] == "pass" and "k05" in r.get("halo_coefficient", {})
         and not str(r["admissibility"]).startswith("not admissible") and is_3d(r["family"]) == want3d]
    if not v:
        return None
    lo, hi = min(v), max(v)
    grid = {r["id"] for r in rows if r.get("grid")}
    return {"min": lo[0], "min_member": lo[1], "max": hi[0], "max_member": hi[1], "n_members": len(v),
            "members": sorted(i for _, i in v), "rederived_members": sorted(i for _, i in v if any(t in i for t in REDERIVED)),
            "grid_members_k00_k09": sorted(i for _, i in v if i in grid)}


def main() -> int:
    env = json.loads((HERE / "ENVELOPE.json").read_text())
    dmj = json.loads((HERE / "DM_FITS.json").read_text())
    R0 = {ch: dmj["published_fig6_through_this_code"][ch]["R"] for ch in dmj["published_fig6_through_this_code"]
          if isinstance(dmj["published_fig6_through_this_code"][ch], dict) and "R" in dmj["published_fig6_through_this_code"][ch]}
    out = {"note": __doc__.split("\n\n")[1].split("    python3")[0].replace("\n", " ").strip(), "caveat_rederived": CAVEAT_REDERIVED}
    for lab, want in (("headline_2d", False), ("additional_check_3d", True)):
        rows = [r for r in dmj["members"] if is_3d(r["family"]) == want]
        out[lab] = {"halo_k05": env_range(env["members"], want), "dm": dm.ranges(rows, R0),
                    "dm_members": sorted(r["id"] for r in rows if r.get("in_ranges", r["complete"]) and not r["inadmissible"]),
                    "dm_members_chi2_nu_not_comparable": sorted(r["id"] for r in rows if r.get("in_ranges") and not r["complete"]
                                                                and not r["inadmissible"])}
    (HERE / "RANGES_2D_3D.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    L = ["# Ranges: headline (2D) and additional check (3D), kept apart", "", out["note"], "",
         f"Re-derived Cholis geometries ({', '.join(REDERIVED)}): {CAVEAT_REDERIVED}.", ""]
    for lab in ("headline_2d", "additional_check_3d"):
        b = out[lab]; h = b["halo_k05"]
        L += [f"## {lab}", ""]
        if h:
            L.append(f"Halo coefficient at 20.8 GeV over {h['n_members']} members: {h['min']:.3f} ({h['min_member']}) to "
                     f"{h['max']:.3f} ({h['max_member']}). Members: {', '.join(h['members'])}."
                     + (f" Re-derived geometry (caveat): {', '.join(h['rederived_members'])}." if h['rederived_members'] else "")
                     + (f" 2D IEM grid, bins k00-k09: {', '.join(h['grid_members_k00_k09'])}." if h.get('grid_members_k00_k09') else ""))
        for ch, x in b["dm"].items():
            s = f"- **{ch}** ({x['n_members']} members): m {x['m']['min']:.0f} to {x['m']['max']:.0f} GeV; R {x['R']['min']:.2f} ({x['R']['min_member']}) to {x['R']['max']:.2f} ({x['R']['max_member']})"
            if "R_total_band_paper_style" in x:
                t = x["R_total_band_paper_style"]; s += f"; with the J legs around R0 = {t['R0']:.2f}: [{t['total_quadrature'][0]:.1f}, {t['total_quadrature'][1]:.1f}]"
            if "chi2_nu" in x:
                c = x["chi2_nu"]
                s += f"; chi^2/nu {c['min']:.2f} to {c['max']:.2f}" + (f" over {c['n_members']} 13-bin members (grid members excluded, not comparable)" if "excluded_not_comparable" in c else "")
            L.append(s)
        L += [f"DM members: {', '.join(b['dm_members'])}"]
        if b["dm_members_chi2_nu_not_comparable"]:
            L.append(f"Of which k00-k09 only (chi^2/nu not comparable, in no chi^2/nu range): {', '.join(b['dm_members_chi2_nu_not_comparable'])}")
        L.append("")
    (HERE / "RANGES_2D_3D.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
