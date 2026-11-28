#!/usr/bin/env python3
"""Versioned halo-spectrum files for the dark-matter limit recomputation (schema halo_spectrum/1).

One file per spectrum, `<spectrum_id>.halo.npz` plus a `<spectrum_id>.halo.json` provenance sidecar.
Every array has length 13 (k00-k12) and holds NaN where a bin is absent, so a bin is always addressed
by its index. This replaces core.totani_data_loader.load_halo_spectrum for runs that hold only some
bins: that loader sets the number of bins to the number of files and silently drops every k >= that
number (on r2_cholis_ii_data, k03-k07, it returns k03 and k04 only). Existing callers are unchanged.

Convention: pole E^2 dN/dE [MeV cm^-2 s^-1 sr^-1] = f x iso_target_e2, J_pole = 8.93e14 Msun^2 kpc^-5.
The point fit uses the stored sampler percentiles (the published convention), the draws come from
the chains after dropping the stranded leading steps (as robustness/common/money_plot.load).

Run lookup: the chain cache ($R2_CACHE/<run>), then the published pixelwise fits
(Totani_reanalysis/mcmc/fit_results/pixelwise_mcmc/pixelwise_mcmc_results_<run>), the published
deterministic global fits for `global_fig6`, or an explicit folder. The staging mirror and the
cluster mount are never read.

    python3 robustness/common/halo_spectrum.py export --run fig6 --bins 0-12 --id fig6_published --out-dir DIR
    python3 robustness/common/halo_spectrum.py export --run r2_cholis_ii_data --bins 3-7 --id cholis_ii_k03_07 --out-dir DIR
    python3 robustness/common/halo_spectrum.py splice --base fig6 --insert r2_cholis_ii_data:3-7 --id cholis_ii_splice_fig6 --out-dir DIR
    python3 robustness/common/halo_spectrum.py show FILE.halo.npz

All outputs: statistical only, template-level, within the stated foreground model.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

COMMON = Path(__file__).resolve().parent
sys.path.insert(0, str(COMMON))
import rpaths as RP  # noqa: E402

SCHEMA = "halo_spectrum/1"
N_BINS = 13
HALO_LABEL = "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf"
PUB_PIXEL = RP.REAN / "mcmc" / "fit_results" / "pixelwise_mcmc"
PUB_GLOBAL = RP.REAN / "mcmc" / "fit_results" / "quick_global" / "global_fit_results_fig6"
LP_JUNK = 1e4                      # as money_plot.load: steps with a walker this far below the max are stranded
MIN_N_TAU = 50.0
CONVENTION = ("pole E2dN/dE = f * iso_target_e2 [MeV cm-2 s-1 sr-1], J_pole = 8.93e14 Msun2 kpc-5, "
              "point fit from stored f_p16/f_p50/f_p84, draws from cleaned chains")
FG_2D = "2D GALPROP v54 foregrounds (Ackermann et al. 2012 baseline, published fig6 model)"
MASK = "mask_sources_combined_edep.fits"

# What each known run is. Template set and foreground family go into the provenance sidecar.
RUN_INFO = {
    "fig6": dict(template_set="fig6 (published, our fb_pos / fb_neg)", foreground=FG_2D, kind="pixelwise MCMC"),
    "global_fig6": dict(template_set="fig6 (published, our fb_pos / fb_neg)", foreground=FG_2D,
                        kind="deterministic global fit (band anchor)"),
    "r2_cholis_ii_data": dict(template_set="fig6 with fb_pos / fb_neg replaced by the Cholis, Hu & Zhong (2026) "
                                           "Flat Bubbles (edges E), Inner Bubbles and Cocoons (public 0.25 deg maps)",
                              foreground=FG_2D, kind="pixelwise MCMC"),
    "r2_cholis_i_data": dict(template_set="fig6 plus the Cholis, Hu & Zhong (2026) components", foreground=FG_2D,
                             kind="pixelwise MCMC"),
    "r2_fbnegsub_data": dict(template_set="fig6 with fb_neg allowed only to subtract", foreground=FG_2D,
                             kind="pixelwise MCMC"),
}
NO_HALO_RUNS = ("r2_cholis_ii_nohalo_data", "r2_fig4_edep", "fig4")


def parse_bins(spec) -> list[int]:
    if isinstance(spec, (list, tuple)):
        return [int(k) for k in spec]
    out = []
    for part in str(spec).split(","):
        if "-" in part:
            lo, hi = map(int, part.split("-"))
            out.extend(range(lo, hi + 1))
        elif part.strip():
            out.append(int(part))
    return sorted(set(out))


def run_dir(run: str) -> Path:
    """Folder holding mcmc_results_kNN.npz for a run (never the staging mirror or the mount)."""
    p = Path(run)
    if p.is_dir():
        return p
    if run == "global_fig6":
        return PUB_GLOBAL
    for d in (RP.CACHE / run, PUB_PIXEL / f"pixelwise_mcmc_results_{run}"):
        if d.is_dir():
            return d
    raise FileNotFoundError(f"run {run!r} not found in {RP.CACHE} or {PUB_PIXEL}")


def _md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean_chain(z):
    if "chain" not in z.files or "logprob" not in z.files:
        return None
    ch, lp = np.asarray(z["chain"], float), np.asarray(z["logprob"], float)
    bad = np.where((lp < lp.max() - LP_JUNK).any(axis=1))[0]
    first = int(bad[-1]) + 1 if len(bad) else 0
    return ch[first:]                       # (steps, walkers, params)


def integrated_tau(x: np.ndarray, c: float = 5.0) -> float:
    """Integrated autocorrelation time of a (steps, walkers) chain, the emcee 3 estimator
    (walker-averaged FFT autocorrelation, automatic window with c = 5). In saved-step units."""
    x = np.asarray(x, float)
    n = x.shape[0]
    if n < 10:
        return np.nan
    f = np.zeros(n)
    m = 1 << (2 * n - 1).bit_length()
    for w in range(x.shape[1]):
        y = x[:, w] - x[:, w].mean()
        if not np.any(y):
            continue
        ft = np.fft.fft(y, n=m)
        acf = np.fft.ifft(ft * np.conjugate(ft))[:n].real
        f += acf / acf[0]
    f /= x.shape[1]
    taus = 2.0 * np.cumsum(f) - 1.0
    ms = np.arange(len(taus)) < c * taus
    win = int(np.argmin(ms)) if np.any(~ms) else len(taus) - 1
    return float(taus[win])


_TASK_RE = re.compile(r"task \d+: (\S+)\s+bin k=(\d+)")
_TAU_RE = re.compile(r"autocorr status: ([^\n(]*?)\s*\(min N/tau=([-+0-9.eE]+|nan|inf)\)")


def log_n_tau(run: str) -> dict[int, tuple[float, str]]:
    """N/tau per bin from the cached cluster logs (r2cache/_logs, r2cache/logs), newest log first."""
    out: dict[int, tuple[float, str]] = {}
    logs = []
    for d in (RP.CACHE / "_logs", RP.CACHE / "logs"):
        if d.is_dir():
            logs.extend(p for p in d.iterdir() if p.is_file())
    for p in sorted(logs, key=lambda q: q.stat().st_mtime, reverse=True):
        try:
            head = p.read_text(errors="ignore")
        except OSError:
            continue
        m = _TASK_RE.search(head[:4000])
        if not m or m.group(1) != run:
            continue
        k = int(m.group(2))
        taus = _TAU_RE.findall(head)
        if k in out or not taus:
            continue
        try:
            out[k] = (float(taus[-1][1]), f"log {p.name}")
        except ValueError:
            continue
    # laptop runs (jobs/run_local.sh): logs_local/<run>_kNN.log in the staging mirror, read only
    local = RP.YEAR2 / "cluster_run_tree" / "logs_local"
    for k in range(N_BINS):
        p = local / f"{run}_k{k:02d}.log"
        if k in out or not p.is_file():
            continue
        taus = _TAU_RE.findall(p.read_text(errors="ignore"))
        if taus:
            try:
                out[k] = (float(taus[-1][1]), f"laptop log {p.name}")
            except ValueError:
                pass
    return out


PUBLISHED_RUNS = ("fig6", "global_fig6")   # the published fits, converged by construction of the paper


def _halo_index(labels, label):
    if label in labels:
        return labels.index(label)
    cand = [i for i, s in enumerate(labels) if "nfw" in s.lower()]
    return cand[0] if len(cand) == 1 else None


def load_run(run: str, bins, *, label: str = HALO_LABEL, strict: bool = True) -> dict:
    """Bin-indexed halo coefficients of one run. strict: every requested bin must exist and hold
    exactly one halo label, else raise (no silent drops)."""
    if run in NO_HALO_RUNS:
        raise ValueError(f"{run} is a no-halo fit, it has no halo spectrum")
    d = run_dir(run)
    bins = parse_bins(bins)
    nan = np.full(N_BINS, np.nan)
    rec = dict(E_GeV=nan.copy(), iso_target_e2=nan.copy(), f_p16=nan.copy(), f_p50=nan.copy(),
               f_p84=nan.copy(), f_p16_clean=nan.copy(), f_p50_clean=nan.copy(), f_p84_clean=nan.copy(),
               loglike_ml=nan.copy(), n_tau=nan.copy(), n_tau_chain_estimate=nan.copy(), source_run=[""] * N_BINS, source_dir=[""] * N_BINS,
               source_md5=[""] * N_BINS, n_tau_source=[""] * N_BINS, chains={})
    logs = log_n_tau(run) if d.parent == RP.CACHE else {}
    for k in bins:
        p = d / f"mcmc_results_k{k:02d}.npz"
        if not p.exists():
            if strict:
                raise FileNotFoundError(f"{run}: bin k{k:02d} missing ({p})")
            continue
        z = np.load(p, allow_pickle=True)
        labels = [str(x) for x in np.atleast_1d(z["labels"]).tolist()]
        i = _halo_index(labels, label)
        if i is None:
            raise KeyError(f"{run} k{k:02d}: no unique halo label (labels {labels})")
        rec["E_GeV"][k] = float(z["Ectr_mev"]) / 1e3
        iso = np.atleast_1d(z["iso_target_e2"]).astype(float) if "iso_target_e2" in z.files else np.array([1e-4])
        rec["iso_target_e2"][k] = float(iso.flat[0]) if np.isfinite(iso.flat[0]) and iso.flat[0] > 0 else 1e-4
        for q in ("16", "50", "84"):
            rec[f"f_p{q}"][k] = float(np.atleast_1d(z[f"f_p{q}"])[i])
        rec["loglike_ml"][k] = float(z["loglike_ml"]) if "loglike_ml" in z.files else np.nan
        ch = _clean_chain(z)
        if ch is not None:
            x = ch[:, :, i]
            rec["chains"][k] = x.reshape(-1)
            rec["f_p16_clean"][k], rec["f_p50_clean"][k], rec["f_p84_clean"][k] = np.percentile(x, [16, 50, 84])
            # Chain estimate, recorded for information only: on the saved (thinned) chains it runs about
            # 1.8x above the sampler's own N/tau (checked on r2_cholis_ii_data k04, k05), so it never
            # counts as a convergence pass. Only the sampler log does.
            taus = [integrated_tau(ch[:, :, j]) for j in range(ch.shape[2])]
            taus = [t for t in taus if np.isfinite(t) and t > 0]
            if taus:
                rec["n_tau_chain_estimate"][k] = ch.shape[0] / max(taus)
        if k in logs:
            rec["n_tau"][k], rec["n_tau_source"][k] = logs[k]
        elif run in PUBLISHED_RUNS:
            rec["n_tau_source"][k] = "published fit"
        rec["source_run"][k] = run
        rec["source_dir"][k] = str(d)
        rec["source_md5"][k] = _md5(p)
    rec["run"] = run
    rec["bins"] = bins
    return rec


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(RP.REAN), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return "unknown"


def make_spectrum(spectrum_id: str, parts: list[tuple[str, list[int]]], *, n_draws: int = 5000, seed: int = 12345,
                  min_n_tau: float = MIN_N_TAU, allow_unconverged: bool = False, label: str = HALO_LABEL,
                  notes: str = "") -> dict:
    """Build one spectrum from (run, bins) parts, later parts overriding earlier ones bin by bin."""
    spec = None
    prov_parts = []
    for run, bins in parts:
        r = load_run(run, bins, label=label)
        if spec is None:
            spec = {k: (v.copy() if isinstance(v, np.ndarray) else (list(v) if isinstance(v, list) else v))
                    for k, v in r.items() if k not in ("chains", "run", "bins")}
            spec["chains"] = {}
        for k in r["bins"]:
            for key in ("E_GeV", "iso_target_e2", "f_p16", "f_p50", "f_p84", "f_p16_clean", "f_p50_clean",
                        "f_p84_clean", "loglike_ml", "n_tau", "n_tau_chain_estimate"):
                spec[key][k] = r[key][k]
            for key in ("source_run", "source_dir", "source_md5", "n_tau_source"):
                spec[key][k] = r[key][k]
            if k in r["chains"]:
                spec["chains"][k] = r["chains"][k]
            else:
                spec["chains"].pop(k, None)
        prov_parts.append(dict(run=run, bins=r["bins"], **RUN_INFO.get(run, dict(template_set="unknown", foreground="unknown", kind="unknown"))))
    present = [k for k in range(N_BINS) if np.isfinite(spec["f_p50"][k])]
    # Convergence: MCMC bins must reach N/tau >= min_n_tau (deterministic global fits have no chain)
    unconverged = [k for k in present if spec["source_run"][k] not in PUBLISHED_RUNS
                   and not (np.isfinite(spec["n_tau"][k]) and spec["n_tau"][k] >= min_n_tau)]
    provisional = bool(unconverged)
    if unconverged and not allow_unconverged:
        raise RuntimeError(f"{spectrum_id}: bins {unconverged} have N/tau < {min_n_tau} or unknown "
                           f"({[spec['n_tau'][k] for k in unconverged]}). --allow-unconverged stamps PROVISIONAL")
    rng = np.random.default_rng(int(seed))
    draws = np.full((int(n_draws), N_BINS), np.nan)
    for k in present:
        c = spec["chains"].get(k)
        if c is not None and c.size:
            draws[:, k] = rng.choice(c, size=int(n_draws), replace=True)
    runs_used = sorted({spec["source_run"][k] for k in present})
    spliced = len(runs_used) > 1
    spec.update(schema=SCHEMA, spectrum_id=spectrum_id, halo_label=label, convention=CONVENTION,
                draws=draws, draw_seed=int(seed), present_bins=present)
    fgs = sorted({RUN_INFO.get(r, {}).get("foreground", "unknown") for r in runs_used})
    spec["provenance"] = dict(
        schema=SCHEMA, spectrum_id=spectrum_id, created=_dt.datetime.now().isoformat(timespec="seconds"),
        git_commit=_git_commit(), exporter=str(Path(__file__).name), parts=prov_parts,
        bins_present=present, bins_absent=[k for k in range(N_BINS) if k not in present],
        splice=spliced, splice_note=("SPLICE: bins come from different template sets, labelled as a sensitivity row "
                                     "only, never a result" if spliced else ""),
        mask=MASK, foreground=fgs[0] if len(fgs) == 1 else fgs,
        galprop="2D" if all("2D" in f for f in fgs) else "see foreground",
        n_tau={f"k{k:02d}": (None if not np.isfinite(spec["n_tau"][k]) else round(float(spec["n_tau"][k]), 1)) for k in present},
        n_tau_source={f"k{k:02d}": spec["n_tau_source"][k] for k in present},
        n_tau_chain_estimate_info_only={f"k{k:02d}": (None if not np.isfinite(spec["n_tau_chain_estimate"][k])
                                                     else round(float(spec["n_tau_chain_estimate"][k]), 1)) for k in present},
        provisional=provisional, unconverged_bins=unconverged, convention=CONVENTION,
        labels="statistical only, template-level, " + (fgs[0] if len(fgs) == 1 else ". ".join(fgs)),
        notes=notes)
    return spec


def save(spec: dict, out_dir: Path, overwrite: bool = False) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz = out_dir / f"{spec['spectrum_id']}.halo.npz"
    js = out_dir / f"{spec['spectrum_id']}.halo.json"
    if not overwrite and (npz.exists() or js.exists()):
        raise SystemExit(f"{npz} exists, refusing to overwrite (pass --overwrite)")
    arrays = {k: np.asarray(spec[k]) for k in ("E_GeV", "iso_target_e2", "f_p16", "f_p50", "f_p84", "f_p16_clean",
                                                 "f_p50_clean", "f_p84_clean", "loglike_ml", "n_tau", "draws")}
    np.savez_compressed(npz, schema=SCHEMA, spectrum_id=spec["spectrum_id"], halo_label=spec["halo_label"],
                        convention=spec["convention"], source_run=np.array(spec["source_run"]),
                        source_dir=np.array(spec["source_dir"]), source_md5=np.array(spec["source_md5"]),
                        draw_seed=spec["draw_seed"], provenance_json=json.dumps(spec["provenance"]), **arrays)
    js.write_text(json.dumps(spec["provenance"], indent=1) + "\n")
    return npz, js


def load(path) -> dict:
    z = np.load(path, allow_pickle=False)
    if str(z["schema"]) != SCHEMA:
        raise ValueError(f"{path}: schema {z['schema']} is not {SCHEMA}")
    spec = {k: np.asarray(z[k], float) for k in ("E_GeV", "iso_target_e2", "f_p16", "f_p50", "f_p84",
                                                 "f_p16_clean", "f_p50_clean", "f_p84_clean", "loglike_ml",
                                                 "n_tau", "draws")}
    spec.update(spectrum_id=str(z["spectrum_id"]), halo_label=str(z["halo_label"]), convention=str(z["convention"]),
                source_run=[str(x) for x in z["source_run"]], provenance=json.loads(str(z["provenance_json"])),
                draw_seed=int(z["draw_seed"]))
    spec["present_bins"] = [k for k in range(N_BINS) if np.isfinite(spec["f_p50"][k])]
    return spec


def fit_arrays(spec: dict, bins=None) -> dict:
    """The published fit arrays: phi = f_p50 iso, sigma = 0.5 (max(phi - p16, 0) + max(p84 - phi, 0)),
    positive finite bins only (as HaloSpectrum.to_fit_arrays(positive_only=True, err_mode='sym'))."""
    iso = spec["iso_target_e2"]
    phi, p16, p84 = spec["f_p50"] * iso, spec["f_p16"] * iso, spec["f_p84"] * iso
    lo, hi = np.maximum(phi - p16, 0.0), np.maximum(p84 - phi, 0.0)
    sig = 0.5 * (lo + hi)
    sig = np.where((sig > 0) & np.isfinite(sig), sig, np.nan)
    use = np.isfinite(phi) & np.isfinite(p16) & np.isfinite(p84) & (phi > 0) & np.isfinite(sig)
    if bins is not None:
        sel = np.zeros(N_BINS, bool)
        sel[parse_bins(bins)] = True
        use &= sel
    idx = np.where(use)[0]
    return dict(E=spec["E_GeV"][idx], phi=phi[idx], sig=sig[idx], k=idx,
                draws=spec["draws"][:, idx] * iso[idx][None, :])


def scaled(spec: dict, factor: float, *, scale_errors: bool = True, bins=None, new_id: str | None = None) -> dict:
    """Synthetic copy for the validation tests: multiply the halo (and optionally its errors) in some bins.
    With scale_errors False the p16 / p84 distances to p50 are kept, so the error bars stay fixed."""
    s = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in spec.items()}
    sel = np.zeros(N_BINS, bool)
    sel[parse_bins(bins) if bins is not None else list(range(N_BINS))] = True
    for key in ("f_p16", "f_p50", "f_p84", "f_p16_clean", "f_p50_clean", "f_p84_clean"):
        s[key] = spec[key].copy()
    if scale_errors:
        for key in ("f_p16", "f_p50", "f_p84", "f_p16_clean", "f_p50_clean", "f_p84_clean"):
            s[key][sel] = spec[key][sel] * factor
        s["draws"] = spec["draws"].copy()
        s["draws"][:, sel] = spec["draws"][:, sel] * factor
    else:
        for c in ("", "_clean"):
            mid = spec[f"f_p50{c}"]
            s[f"f_p50{c}"][sel] = mid[sel] * factor
            s[f"f_p16{c}"][sel] = mid[sel] * factor - (mid[sel] - spec[f"f_p16{c}"][sel])
            s[f"f_p84{c}"][sel] = mid[sel] * factor + (spec[f"f_p84{c}"][sel] - mid[sel])
        s["draws"] = spec["draws"].copy()
        s["draws"][:, sel] = spec["draws"][:, sel] - spec["f_p50"][sel] * (1 - factor)
    s["spectrum_id"] = new_id or f"{spec['spectrum_id']}_x{factor:g}"
    return s


def _parse_part(text: str) -> tuple[str, list[int]]:
    run, _, bins = text.partition(":")
    return run, parse_bins(bins or "0-12")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="one run, chosen bins")
    e.add_argument("--run", required=True)
    e.add_argument("--bins", default="0-12")
    s = sub.add_parser("splice", help="a base run with some bins replaced (sensitivity row only)")
    s.add_argument("--base", required=True, help="run[:bins], default bins 0-12")
    s.add_argument("--insert", required=True, action="append", help="run:bins, applied in order")
    for p in (e, s):
        p.add_argument("--id", required=True)
        p.add_argument("--out-dir", type=Path, required=True)
        p.add_argument("--n-draws", type=int, default=5000)
        p.add_argument("--seed", type=int, default=12345)
        p.add_argument("--allow-unconverged", action="store_true")
        p.add_argument("--notes", default="")
        p.add_argument("--overwrite", action="store_true")
    sh = sub.add_parser("show")
    sh.add_argument("file", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "show":
        sp = load(a.file)
        print(json.dumps(sp["provenance"], indent=1))
        return 0
    parts = [(a.run, parse_bins(a.bins))] if a.cmd == "export" else [_parse_part(a.base)] + [_parse_part(x) for x in a.insert]
    spec = make_spectrum(a.id, parts, n_draws=a.n_draws, seed=a.seed, allow_unconverged=a.allow_unconverged,
                         notes=a.notes)
    npz, js = save(spec, a.out_dir, overwrite=a.overwrite)
    print(f"wrote {npz}\n      {js}\nbins {spec['present_bins']}, splice {spec['provenance']['splice']}, "
          f"provisional {spec['provenance']['provisional']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
