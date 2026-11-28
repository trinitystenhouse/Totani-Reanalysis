#!/usr/bin/env python3
"""Provenance and old-against-new record of the 24 Nov 2026 widening of the 2D quoted range to the interstellar-emission
grid. Reads only stored files, fits nothing.

Inputs: the regenerated ENVELOPE.json, RANGES_2D_3D.json, DM_FITS.json, DM_COMMON_BINS.json, the copies taken before the
change in _superseded_20261124_grid/, the job 23981 logs (through collect_results.all_logs and envelope.alias_n_tau, the
lookup envelope.py uses) and the pulled scan folders behind the r2_scan10_* symlinks.
Output: GRID_WIDENING_2026-11-24.json (provenance block, the per-bin N/tau gate of the 26 runs, every range quantity old
and new with its JSON key).
    python3 robustness/envelope/grid_widening_summary.py       (from Totani_reanalysis/, HALO_LOCAL_DATA as for envelope.py)
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE))
import envelope as ev  # noqa: E402

OLD = HERE / "_superseded_20261124_grid"
OUT = HERE / "GRID_WIDENING_2026-11-24.json"
FILES = ("ENVELOPE.json", "RANGES_2D_3D.json", "DM_FITS.json", "DM_COMMON_BINS.json", "DM_BIN_SIGNS.json")


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get(d, path):
    for k in path:
        d = d[k]
    return d


def ntau_gate(reg) -> dict:
    import collect_results as cr
    logs = cr.all_logs(reg)
    al = ev.scan_aliases()
    nt = ev.alias_n_tau({k: v["n_tau"] for k, v in logs["fits"].items()}, al)
    rows, bad, unk = {}, [], []
    for run in sorted(reg["tests"]["SCAN10"]["runs"]):
        for k in ev.GRID_BINS:
            v = nt.get((run, k))
            src = logs["fits"].get((al.get(run, ""), k), {})
            rows[f"{run}:k{k:02d}"] = {"n_tau": v, "log": Path(src["file"]).name if src.get("file") else None,
                                       "result_saved": src.get("saved"), "failure": src.get("failure")}
            if v is None:
                unk.append(f"{run}:k{k:02d}")
            elif v < ev.MIN_N_TAU:
                bad.append(f"{run}:k{k:02d}")
    vals = [r["n_tau"] for r in rows.values() if r["n_tau"] is not None]
    return {"rule": "a bin with N/tau < 50 is not quoted, an unknown N/tau is flagged (envelope.py)", "n_bins": len(rows),
            "min": min(vals) if vals else None, "max": max(vals) if vals else None, "unconverged": bad, "unknown": unk,
            "pass": not bad and not unk, "per_bin": rows}


def compare() -> dict:
    new = {f: json.loads((HERE / f).read_text()) for f in FILES[:4]}
    old = {f: json.loads((OLD / f).read_text()) for f in FILES[:4]}
    keys = [("RANGES_2D_3D.json", ["headline_2d", "halo_k05", x]) for x in ("min", "min_member", "max", "max_member", "n_members")]
    for ch in ("bb", "WW", "WWZZ", "tautau"):
        for q in ("m", "sigmav", "R", "chi2_nu"):
            for x in ("min", "min_member", "max", "max_member"):
                keys.append(("RANGES_2D_3D.json", ["headline_2d", "dm", ch, q, x]))
        keys.append(("RANGES_2D_3D.json", ["headline_2d", "dm", ch, "n_members"]))
        keys.append(("RANGES_2D_3D.json", ["headline_2d", "dm", ch, "R_total_band_paper_style", "total_quadrature"]))
    for grp in ("2D headline bb", "2D headline WW"):
        for q in ("m", "R", "n"):
            keys.append(("DM_COMMON_BINS.json", ["ranges", grp, q]))
    out = []
    for f, path in keys:
        a = get(old[f], path)
        b = get(new[f], path)
        out.append({"file": f, "key": ".".join(path), "old": a, "new": b, "changed": a != b})

    def band(env):
        rows = [m for m in env["members"] if m["gate"]["status"] == "pass" and not str(m["admissibility"]).startswith("not admissible")
                and not ev.is_3d(m["foreground"]) and m["two_dlnl"]["band_10_40"] is not None]
        lo, hi = min(rows, key=lambda m: m["two_dlnl"]["band_10_40"]), max(rows, key=lambda m: m["two_dlnl"]["band_10_40"])
        return {"min": lo["two_dlnl"]["band_10_40"], "min_member": lo["id"], "max": hi["two_dlnl"]["band_10_40"], "max_member": hi["id"],
                "n_members": len(rows)}
    out.append({"file": "ENVELOPE.json", "key": "members[admissible 2D].two_dlnl.band_10_40 (min, max; derived here)",
                "old": band(old["ENVELOPE.json"]), "new": band(new["ENVELOPE.json"]),
                "changed": band(old["ENVELOPE.json"]) != band(new["ENVELOPE.json"])})
    eo, en = ({m["id"]: m for m in d["members"]} for d in (old["ENVELOPE.json"], new["ENVELOPE.json"]))
    do, dn = ({m["id"]: m for m in d["members"]} for d in (old["DM_FITS.json"], new["DM_FITS.json"]))
    unchanged = {
        "ENVELOPE.json members present before, every field identical except spectrum_e2dnde (float noise, see note) and the new key grid":
            all({k: v for k, v in eo[i].items() if k != "spectrum_e2dnde"} ==
                {k: v for k, v in en[i].items() if k not in ("spectrum_e2dnde", "grid")} and en[i]["grid"] is False for i in eo),
        "note": "spectrum_e2dnde of the old members differs from the 3 Nov file by at most 5.2e-8 relative (checked when the old "
                "ENVELOPE.json was reproduced before any change, 24 Nov)",
        "DM_FITS.json members present before, every field identical apart from the new keys grid, in_ranges, chi2_nu_comparable":
            all({k: v for k, v in dn[i].items() if k not in ("grid", "in_ranges", "chi2_nu_comparable")} == do[i] for i in do),
        "DM_FITS.json validation identical": old["DM_FITS.json"]["validation"] == new["DM_FITS.json"]["validation"],
        "RANGES_2D_3D.json additional_check_3d halo_k05 and dm identical":
            old["RANGES_2D_3D.json"]["additional_check_3d"]["dm"] == new["RANGES_2D_3D.json"]["additional_check_3d"]["dm"]
            and all(old["RANGES_2D_3D.json"]["additional_check_3d"]["halo_k05"][k] == new["RANGES_2D_3D.json"]["additional_check_3d"]["halo_k05"][k]
                    for k in old["RANGES_2D_3D.json"]["additional_check_3d"]["halo_k05"]),
    }
    return {"quantities": out, "unchanged_checks": unchanged}


def layout() -> dict:
    """Where the HALO_LOCAL_DATA entries the registry uses resolve to (a session folder of symlinks, NOTES sec. 38)."""
    y = Path(os.environ.get("HALO_LOCAL_DATA") or ".")
    return {k: str((y / k).resolve()) for k in ("r2cache", "r2_incoming", "cluster_run_tree", "../pixelwise_mcmc")}


def main() -> int:
    import collect_results as cr
    reg = cr.load_registry()
    al = ev.scan_aliases()
    import rpaths as RP
    inputs = {}
    for alias in sorted(al):
        d = (RP.CACHE / alias).resolve()
        inputs[alias] = {"target": str(d), "bins": {p.name: md5(p) for p in sorted(d.glob("mcmc_results_k*.npz"))}}
    out = {
        "provenance": {"script": "robustness/envelope/grid_widening_summary.py", "date": dt.date.today().isoformat(),
                       "decision": "decision of 24 Nov 2026 (the 13 other IEM grid models with our bubbles, Fig. 7 scan fits at |b| >= 10)",
                       "scripts_run": ["robustness/envelope/envelope.py table", "robustness/envelope/dm_fits.py",
                                       "robustness/envelope/split_ranges.py", "robustness/envelope/dm_bin_signs.py",
                                       "robustness/envelope/dm_common_bins.py"],
                       "registry": "robustness/common/results_registry.yaml (test SCAN10, fit_job_patterns diskcut_scan)",
                       "environment": f"HALO_LOCAL_DATA={os.environ.get('HALO_LOCAL_DATA')}, R2_CACHE={os.environ.get('R2_CACHE')}",
                       "PHD_YEAR2_layout": layout(),
                       "pull_manifests": ["cluster/cluster_run_tree/PULL_23981_MD5_2026-11-21.txt (fits)",
                                          "r2/r2cache/logs/PULL_23981_LOGS_MD5_2026-11-24.txt (logs)"],
                       "outputs_md5": {f: md5(HERE / f) for f in FILES},
                       "superseded_copies": str(OLD.relative_to(HERE.parents[1]))},
        "inputs_scan_runs": inputs,
        "n_tau_gate": ntau_gate(reg),
        "comparison": compare(),
    }
    OUT.write_text(json.dumps(out, indent=1, default=float) + "\n")
    g = out["n_tau_gate"]
    print(f"N/tau gate: {g['n_bins']} bins, min {g['min']:.1f}, unconverged {len(g['unconverged'])}, unknown {len(g['unknown'])}")
    for q in out["comparison"]["quantities"]:
        if q["changed"]:
            print(f"  changed {q['file']} {q['key']}: {q['old']} -> {q['new']}")
    print("unchanged checks:", out["comparison"]["unchanged_checks"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
