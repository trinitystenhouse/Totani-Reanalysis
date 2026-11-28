#!/usr/bin/env python3
"""Deterministic global fit against the production pixelwise MCMC on the baseline (fig6), per energy bin.

26 Nov 2026, to trace the Sec. II C sentences: the deterministic halo
coefficient over the MCMC median, and the Fisher 1-sigma over the half-width of the MCMC 16-84% interval.
No fitting: reads stored npz files only.
    python robustness/common/det_vs_mcmc_fig6.py      -> robustness/common/DET_VS_MCMC_fig6.json
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DET = ROOT / "mcmc" / "fit_results" / "quick_global" / "global_fit_results_fig6"
MC = ROOT / "mcmc" / "fit_results" / "pixelwise_mcmc" / "pixelwise_mcmc_results_fig6"


def halo_index(labels):
    idx = [j for j, lab in enumerate(labels) if "nfw" in str(lab)]
    assert len(idx) == 1, labels
    return idx[0]


def main():
    rows = []
    for k in range(13):
        d = np.load(DET / f"global_fit_k{k:02d}.npz", allow_pickle=True)
        m = np.load(MC / f"mcmc_results_k{k:02d}.npz", allow_pickle=True)
        i, j = halo_index(list(d["labels"])), halo_index(list(m["labels"]))
        p16, p50, p84 = (float(m[f"f_p{q}"][j]) for q in (16, 50, 84))
        rows.append({"k": k, "E_GeV": round(float(d["Ectr_mev"]) / 1e3, 3),
                     "det_theta_ml": float(d["theta_ml"][i]), "det_theta_std": float(d["theta_std"][i]),
                     "mcmc_p16": p16, "mcmc_p50": p50, "mcmc_p84": p84,
                     "coef_ratio_det_over_mcmc": float(d["theta_ml"][i]) / p50,
                     "err_ratio_fisher_over_halfwidth": float(d["theta_std"][i]) / ((p84 - p16) / 2)})
    band = [r for r in rows if r["k"] in (4, 5, 6)]
    out = {"det_dir": str(DET.relative_to(ROOT)), "mcmc_dir": str(MC.relative_to(ROOT)), "bins": rows,
           "band_10_40": {"coef_ratio_range": [min(r["coef_ratio_det_over_mcmc"] for r in band),
                                               max(r["coef_ratio_det_over_mcmc"] for r in band)],
                          "err_ratio_range": [min(r["err_ratio_fisher_over_halfwidth"] for r in band),
                                              max(r["err_ratio_fisher_over_halfwidth"] for r in band)]}}
    p = Path(__file__).resolve().parent / "DET_VS_MCMC_fig6.json"
    p.write_text(json.dumps(out, indent=1))
    for r in rows:
        print(f"k{r['k']:02d} {r['E_GeV']:8.1f} GeV  coef {r['coef_ratio_det_over_mcmc']:.3f}  "
              f"err {r['err_ratio_fisher_over_halfwidth']:.3f}")
    print("band 10-40:", out["band_10_40"])


if __name__ == "__main__":
    main()
