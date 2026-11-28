"""Shared fakes for the D-A8 tests: a filled-in model table and small result directories."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

import a8_cholis_templates as a8
import da8_configs as dc

FIG6_LABELS = ["gas_psf", "iso", "ps", "loopA_psf", "loopB_psf", "ics_psf", dc.HALO, "fb_pos", "fb_neg"]


def filled_models(own_dirs: dict | None = None) -> dict:
    """MODELS with every STAGE 2 row filled with made-up labels that follow the label rules."""
    m = copy.deepcopy(dc.MODELS)
    for name in dc.MODELS_3D:
        row = m[name]
        row.update({"gas": f"gas_v57_{name}_psf", "ics": f"ics_v57_{name}_psf",
                    "fb_pos": f"fb_pos_v57_{name}", "fb_neg": f"fb_neg_v57_{name}",
                    "own_fit_seed": (own_dirs or {}).get(name, f"own/{name}"),
                    "own_fit_run": (own_dirs or {}).get(name, f"own/{name}")})
        row["templates"] = {row[r]: "0" * 32 for r in dc.ROLES}
    return m


def write_fml(d: Path, k: int, labels, values) -> None:
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / f"mcmc_results_k{k:02d}.npz", labels=np.array(labels, dtype=object), f_ml=np.asarray(values, float))


def fake_seeds(root: Path) -> None:
    """r2_fig6_seed (fig6 labels, halo at the truth in k04-k06) and the A5 seed, all 13 bins."""
    a5_labels = FIG6_LABELS[:6] + a8.A5_LABELS + ["fb_pos", "fb_neg"]
    for k in range(13):
        h = a8.TRUTH.get(k, 0.3)
        write_fml(root / dc.GSYS_REL / "r2_fig6_seed", k, FIG6_LABELS, [1.4, 0.9, 0.6, 1e-13, 1e-14, 0.5, h, 1.0, 1.0])
        write_fml(root / dc.GSYS_REL / "r2_lonlat_seed_fig6", k, a5_labels, [1.4, 0.9, 0.6, 1e-13, 1e-14, 0.5] + [h] * 6 + [1.0, 1.0])


def fake_run(d: Path, labels, centre, k, rng, lnL=-5.0, sd=0.02, nstep=40, nw=8) -> None:
    """A chain file in the run_mcmc format (as tests/test_a8_conversion.py)."""
    d.mkdir(parents=True, exist_ok=True)
    centre = np.asarray(centre, float)
    chain = centre[None, None, :] + sd * rng.standard_normal((nstep, nw, len(labels)))
    flat = chain.reshape(-1, len(labels))
    p16, p50, p84 = np.percentile(flat, [16, 50, 84], axis=0)
    np.savez(d / f"mcmc_results_k{k:02d}.npz", labels=np.array(labels, dtype=object), chain=chain,
             logprob=np.full((nstep, nw), -10.0), f_p16=p16, f_p50=p50, f_p84=p84, f_ml=p50,
             loglike_ml=lnL, Ectr_mev=1.2e3 * 1.689 ** (k + 0.5))


def fake_log(d: Path, task: int, run: str, k: int, ntau: float) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / f"r2_latband.o1.{task}").write_text(
        f"task {task}: {run}  bin k={k}  (cfg)  host node\nautocorr status: achieved (min N/tau={ntau:.1f})\n")
