"""Per member and bin, the halo coefficient (E^2 dN/dE units used by dm_fits) with its 16-84% width and its significance
relative to zero, and whether dm_fits.fit_arrays_from_rec keeps the bin (positive median only). Deterministic: it reads
the stored halo spectra through dm_fits' own loader and applies dm_fits' own sigma definition. 23 Nov 2026.

Run from Totani_reanalysis/robustness/envelope:  python3 dm_bin_signs.py   ->  DM_BIN_SIGNS.json
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dm_fits as dm  # noqa: E402


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def main() -> int:
    load = dm.default_loader()
    fits_json = HERE / "DM_FITS.json"
    D = json.loads(fits_json.read_text())
    out = {"what": "halo coefficient phi = f_p50 * iso_target_e2 per bin, sigma = half the 16-84% width (dm_fits definition), "
                   "z = phi / sigma; kept = bin used by dm_fits (finite, phi > 0)",
           "DM_FITS.json_md5": md5(fits_json), "members": {}}
    for m in D["members"]:
        rec = load(m["halo_run"], list(range(13)), strict=False)
        iso = np.asarray(rec["iso_target_e2"], float)
        phi, p16, p84 = (np.asarray(rec[k], float) * iso for k in ("f_p50", "f_p16", "f_p84"))
        sig = 0.5 * (np.maximum(phi - p16, 0.0) + np.maximum(p84 - phi, 0.0))
        kept = set(int(k) for k in dm.fit_arrays_from_rec(rec)["k"])
        rows = {}
        for k in range(13):
            if not np.isfinite(phi[k]):
                continue
            rows[f"k{k:02d}"] = {"E_GeV": float(rec["E_GeV"][k]), "phi": float(phi[k]), "sigma": float(sig[k]),
                                 "z": float(phi[k] / sig[k]) if sig[k] > 0 else None, "kept": k in kept}
        out["members"][m["id"]] = {"halo_run": m["halo_run"], "n_kept": len(kept), "bins": rows}
    out["script"] = Path(__file__).name
    out["script_md5"] = md5(Path(__file__))
    (HERE / "DM_BIN_SIGNS.json").write_text(json.dumps(out, indent=1))
    for mid, v in out["members"].items():
        dropped = {k: round(r["z"], 1) if r["z"] is not None else None for k, r in v["bins"].items() if not r["kept"]}
        print(f"{mid:30s} kept {v['n_kept']:2d}  dropped (z): {dropped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
