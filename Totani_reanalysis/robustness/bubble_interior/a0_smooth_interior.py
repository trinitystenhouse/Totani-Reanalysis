"""A0: the bubble interior tied to a smooth spectrum across energy bins (pre-registration:
halo-excess/the pre-registration note). Deterministic (fixed seed). No new fits: it reuses
the per-bin chains of the bubble-interior runs, which are independent across bins with flat priors.

    validate                 V1 (synthetic, known truth) and V2 (existing Asimov chains, k04-k06) -> A0_validation.json
    data --go                the data result -> A0_smooth_interior.json (refuses unless A0_validation.json passed)

Run from Totani_reanalysis/robustness/bubble_interior in conda env fermi.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import gaussian_kde

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("R2_CACHE", HERE.parents[3] / "r2" / "r2cache"))
HALO = "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf"
VARIANTS = {"fbflat": ("r2_bint_fbflat_halo", "r2_bint_fbflat_asimov", "fb_flat", "rho2+int(ours)"),
            "chzflatE": ("r2_bint_chzflatE_halo", "r2_bint_chzflatE_asimov", "chz_flat_44c35636_psf", "rho2+int(E)")}
SEED = 20261123
NWALK, NSTEP, NBURN = 32, 4000, 1000
E0 = 10.0
PRIORS = {"log10N": (-10.0, -5.0), "alpha": (-1.0, 2.0), "log10Ec": (0.7, 3.3)}


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def spectrum(E, theta, family):
    N = 10.0 ** theta[0]
    s = N * (E / E0) ** (-theta[1])
    if family == "F2":
        s = s * np.exp(-E / 10.0 ** theta[2])
    return s


def in_prior(theta, family):
    keys = ["log10N", "alpha"] + (["log10Ec"] if family == "F2" else [])
    return all(PRIORS[k][0] <= t <= PRIORS[k][1] for k, t in zip(keys, theta))


class Bin:
    """Per-bin posterior of (halo h, interior a) from samples. The chain is thinned deterministically to at most
    NTHIN samples, and a 2D Gaussian KDE (Scott's rule) is evaluated once on an NGRID x NGRID grid. The interior marginal
    is the grid summed over h, and the halo is drawn from the grid column at the tied interior value (linear interpolation)."""

    NTHIN, NGRID = 8000, 160

    def __init__(self, h: np.ndarray, a: np.ndarray, E: float, u: float):
        step = max(1, len(h) // self.NTHIN)
        h, a = np.asarray(h, float)[::step], np.asarray(a, float)[::step]
        self.h, self.a, self.E, self.u = h, a, E, u
        kde = gaussian_kde(np.vstack([h, a]))
        pad_h, pad_a = 1.0 * h.std(), 1.0 * a.std()
        self.hg = np.linspace(h.min() - pad_h, h.max() + pad_h, self.NGRID)
        self.ag = np.linspace(a.min() - pad_a, a.max() + pad_a, self.NGRID)
        H, A = np.meshgrid(self.hg, self.ag, indexing="ij")
        self.dens = kde(np.vstack([H.ravel(), A.ravel()])).reshape(self.NGRID, self.NGRID)
        self.marg_a = self.dens.sum(axis=0) * (self.hg[1] - self.hg[0])
        self.log_max_a = float(np.log(self.marg_a.max()))

    def logm(self, a_val: float) -> float:
        if a_val < self.ag[0] or a_val > self.ag[-1]:
            return -np.inf
        v = float(np.interp(a_val, self.ag, self.marg_a))
        return np.log(v) if v > 0 else -np.inf

    def draw_h(self, a_val: float, rng) -> float:
        if a_val < self.ag[0] or a_val > self.ag[-1]:
            return np.nan
        j = np.interp(a_val, self.ag, np.arange(self.NGRID))
        j0 = int(np.floor(j)); j1 = min(j0 + 1, self.NGRID - 1); w = j - j0
        col = (1 - w) * self.dens[:, j0] + w * self.dens[:, j1]
        if col.sum() <= 0:
            return np.nan
        c = np.cumsum(col) / col.sum()
        return float(np.interp(rng.random(), c, self.hg))


def fit(bins: dict, family: str, seed: int = SEED, nstep: int = NSTEP) -> dict:
    import emcee
    ks = sorted(bins)
    ndim = 3 if family == "F2" else 2

    def logp(theta):
        if not in_prior(theta, family):
            return -np.inf
        tot = 0.0
        for k in ks:
            b = bins[k]
            tot += b.logm(spectrum(b.E, theta, family) / b.u)
            if not np.isfinite(tot):
                return -np.inf
        return tot

    rng = np.random.default_rng(seed)
    # deterministic start: the best point of a coarse grid over the prior box
    gN = np.linspace(*PRIORS["log10N"], 101)
    gA = np.linspace(*PRIORS["alpha"], 61)
    gE = np.linspace(*PRIORS["log10Ec"], 14) if family == "F2" else [None]
    best0, lbest = None, -np.inf
    for n_ in gN:
        for al in gA:
            for ec in gE:
                th = [n_, al] + ([ec] if ec is not None else [])
                v = logp(th)
                if v > lbest:
                    best0, lbest = th, v
    if best0 is None:
        raise RuntimeError("no point of the prior grid has finite likelihood")
    step_sz = np.array([0.02, 0.02, 0.02][:ndim])
    p0 = np.array(best0) + step_sz * rng.standard_normal((NWALK, ndim))
    for i in range(NWALK):
        for j, key in enumerate(["log10N", "alpha", "log10Ec"][:ndim]):
            p0[i, j] = np.clip(p0[i, j], PRIORS[key][0] + 1e-6, PRIORS[key][1] - 1e-6)
        tries = 0
        while not np.isfinite(logp(p0[i])) and tries < 50:
            p0[i] = np.array(best0) + 0.2 * step_sz * rng.standard_normal(ndim); tries += 1
    np.random.seed(seed)
    sampler = emcee.EnsembleSampler(NWALK, ndim, logp)
    sampler.run_mcmc(p0, nstep, progress=False)
    burn = min(NBURN, nstep // 4)
    chain = sampler.get_chain(discard=burn, flat=True)
    lp = sampler.get_log_prob(discard=burn, flat=True)
    best = chain[int(np.argmax(lp))]
    D = float(-2.0 * (lp.max() - sum(bins[k].log_max_a for k in ks)))
    rng2 = np.random.default_rng(seed + 1)
    take = chain[rng2.choice(len(chain), size=min(2000, len(chain)), replace=False)]
    halo = {}
    for k in ks:
        b = bins[k]
        hs = np.array([b.draw_h(spectrum(b.E, t, family) / b.u, rng2) for t in take])
        hs = hs[np.isfinite(hs)]
        halo[f"k{k:02d}"] = {"E_GeV": b.E, "p16": float(np.percentile(hs, 16)), "p50": float(np.percentile(hs, 50)),
                             "p84": float(np.percentile(hs, 84)),
                             "free_interior": [float(np.percentile(b.h, q)) for q in (16, 50, 84)],
                             "interior_tied_p50": float(np.median([spectrum(b.E, t, family) / b.u for t in take]))}
    return {"family": family, "theta_best": [float(x) for x in best],
            "theta_p16_p50_p84": [[float(np.percentile(chain[:, j], q)) for q in (16, 50, 84)] for j in range(ndim)],
            "D": D, "dof": len(ks) - ndim, "acceptance": float(np.mean(sampler.acceptance_fraction)), "halo": halo}


def load_bins(run: str, label: str, u: dict, ks) -> dict:
    out = {}
    for k in ks:
        f = CACHE / run / f"mcmc_results_k{k:02d}.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        labs = [str(x) for x in z["labels"]]
        ch = np.asarray(z["chain"], float)
        ch = ch.reshape(-1, ch.shape[-1]) if ch.ndim == 3 else ch
        h, a = ch[:, labs.index(HALO)], ch[:, labs.index(label)]
        out[k] = Bin(h, a, float(z["Ectr_mev"]) / 1e3 if np.ndim(z["Ectr_mev"]) == 0 else float(np.asarray(z["Ectr_mev"]).ravel()[0]) / 1e3, u[k])
    return out


def conversions(variant: str) -> dict:
    run, _, label, key = VARIANTS[variant]
    comp = json.loads((HERE / "BINT_components.json").read_text())["runs"][key]["regions"]["ROI"]
    u = {}
    for k in range(13):
        z = np.load(CACHE / run / f"mcmc_results_k{k:02d}.npz", allow_pickle=True)
        labs = [str(x) for x in z["labels"]]
        c50 = float(z["f_p50"][labs.index(label)])
        u[k] = comp[f"k{k:02d}"]["interior"][1] / c50
    return u


def synthetic_bins(ref: dict, seed: int) -> tuple[dict, dict]:
    """V1: per-bin 2D Gaussians with the data chains' covariance, centred on a known truth."""
    rng = np.random.default_rng(seed)
    truth = {}
    out = {}
    halo_shape = {k: 0.4 * np.exp(-0.5 * (np.log(b.E / 20.8) / 0.6) ** 2) for k, b in ref.items()}
    for k, b in ref.items():
        cov = np.cov(np.vstack([b.h, b.a]))
        a_true = spectrum(b.E, [-7.0, 0.3], "F1") / b.u
        h_true = halo_shape[k]
        s = rng.multivariate_normal([h_true, a_true], cov, size=8000)
        out[k] = Bin(s[:, 0], s[:, 1], b.E, b.u)
        truth[k] = h_true
    return out, truth


def covered(res: dict, truth: dict) -> dict:
    return {f"k{k:02d}": bool(res["halo"][f"k{k:02d}"]["p16"] <= truth[k] <= res["halo"][f"k{k:02d}"]["p84"]) for k in truth}


def cmd_validate(a) -> int:
    out = {"prereg": "the pre-registration note", "seed": SEED, "script_md5": md5(Path(__file__)),
           "V1": {}, "V2": {}}
    ok = True
    for v, (run, asim, label, _) in VARIANTS.items():
        u = conversions(v)
        ref = load_bins(run, label, u, range(13))
        syn, truth = synthetic_bins(ref, SEED)
        r1 = fit(syn, "F1", nstep=a.nstep)
        c1 = covered(r1, truth)
        p1 = sum(c1.values()) >= 11 and all(c1[f"k{k:02d}"] for k in (4, 5, 6))
        out["V1"][v] = {"covered": c1, "n_covered": int(sum(c1.values())), "pass": bool(p1), "D": r1["D"], "dof": r1["dof"]}
        gate = json.loads((HERE / "gate.json").read_text())[v]
        gb = load_bins(asim, label, u, (4, 5, 6))
        r2 = fit(gb, "F1", nstep=a.nstep)
        c2 = {f"k{k:02d}": bool(r2["halo"][f"k{k:02d}"]["p16"] <= gate[f"k{k:02d}"]["truth"] <= r2["halo"][f"k{k:02d}"]["p84"])
              for k in (4, 5, 6)}
        p2 = all(c2.values())
        out["V2"][v] = {"covered": c2, "pass": bool(p2), "input_md5": {f"k{k:02d}": md5(CACHE / asim / f"mcmc_results_k{k:02d}.npz") for k in (4, 5, 6)},
                        "halo": {kk: r2["halo"][kk] for kk in r2["halo"]}, "truth": {f"k{k:02d}": gate[f"k{k:02d}"]["truth"] for k in (4, 5, 6)}}
        ok = ok and p1 and p2
        print(f"{v}: V1 {sum(c1.values())}/13 covered, k04-k06 {[c1[f'k{k:02d}'] for k in (4, 5, 6)]} -> {'PASS' if p1 else 'FAIL'}; "
              f"V2 {c2} -> {'PASS' if p2 else 'FAIL'}")
    out["pass"] = bool(ok)
    (HERE / "A0_validation.json").write_text(json.dumps(out, indent=1))
    print("overall", "PASS" if ok else "FAIL", "->", HERE / "A0_validation.json")
    return 0 if ok else 1


def cmd_data(a) -> int:
    val = HERE / "A0_validation.json"
    if not a.go:
        raise SystemExit("refusing: the data result is read only after confirmation (pass --go)")
    if not val.exists() or not json.loads(val.read_text()).get("pass"):
        raise SystemExit("refusing: A0_validation.json missing or not passed")
    out = {"prereg": "the pre-registration note", "seed": SEED, "script_md5": md5(Path(__file__)),
           "validation_md5": md5(val), "results": {}}
    for v, (run, _, label, _) in VARIANTS.items():
        u = conversions(v)
        for bset, ks in (("k00-k12", range(13)), ("k01-k12", range(1, 13))):
            bins = load_bins(run, label, u, ks)
            for fam in ("F1", "F2"):
                out["results"][f"{v}/{bset}/{fam}"] = fit(bins, fam, nstep=a.nstep)
        out.setdefault("inputs_md5", {})[run] = {f"k{k:02d}": md5(CACHE / run / f"mcmc_results_k{k:02d}.npz") for k in range(13)}
    (HERE / "A0_smooth_interior.json").write_text(json.dumps(out, indent=1))
    print("->", HERE / "A0_smooth_interior.json")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--nstep", type=int, default=NSTEP)
    d = sub.add_parser("data")
    d.add_argument("--go", action="store_true")
    d.add_argument("--nstep", type=int, default=NSTEP)
    a = ap.parse_args(argv)
    return cmd_validate(a) if a.cmd == "validate" else cmd_data(a)


if __name__ == "__main__":
    raise SystemExit(main())
