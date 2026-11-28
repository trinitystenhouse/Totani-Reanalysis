#!/usr/bin/env python3
r"""
Cross-foreground null calibration (envelope item 6; the scope note Sec. 3, confirmed 29 Oct 2026;
the internal brief). How large a halo and how large a 2 Delta lnL does foreground mismatch alone
produce in our fit? Statistical only. 2 Delta lnL is a template-level diagnostic, never a significance.
3D generators carry "GALPROP v57 validation (D2) not passed"; the Cholis fitter and generator carry "Stage C1
failed on our setup (+292 vs their -572); C2D pending".

Mock = a no-halo best fit's f_ml x its templates (halo = 0), in the fit pixels; pixels outside the fit mask keep the
data (the first-version rule of build_diffuse_mismodel_mock.py). Asimov (Stage 1) or one Poisson draw (Stage 2).

Generators (truth, no halo): sa50_r12, sa0_r12 (3D, our bubbles), so_z6 (2D, our bubbles), giem (Fermi model as one
diffuse component, no gas/ICS/bubble split), fig6_chz (fig6 with the Cholis production set, tag 44c35636).
Gate-only generator: fig6_ours (the fitter's own no-halo fit).
Fitters (both on fig6, rho^2 halo free): ours (r2_mask_default) and chz (r2_chzb_44c35636_ii_fig6).

Subcommands (mini repo root on the cluster, or --root):
  mocks    --stage gate|1|2    truth/Poisson cubes into fermi_data/totani/processed/mock_r2/null_*.fits
  configs  --stage gate|1|2    fitter configs with counts = mock, seeds, manifests jobs/r2_manifest_NULL{G,1,2}.tsv
  gate     --check             after the gate fits: halo consistent with 0 (1 sigma) at k04-k06, N/tau >= 50 and known
                               -> null_mocks/gate.json
  select-pairs                 Stage 2 pairs from Stage 1 (needs the gate): per fitter, the one with the largest induced halo
  report   --stage 1|2         refuses unless gate.json passes
Run names: r2_nullg_<fitter>_halo, r2_null1_<gen>_<fitter>_{halo,nohalo}, r2_null2_<gen>_p<NN>_<fitter>_{halo,nohalo}.

Dated additions (29 Oct 2026, written before any mock was built): the "largest induced halo" of a pair is the mean
over k04-k06 of the Stage 1 posterior median halo coefficient (halo truth is 0, so the induced amplitude is the
coefficient). Poisson seeds are numpy default_rng([20261029, generator index, realisation]).
Confirmed by the authors 29 Oct 2026, before Stage 1: both rules, with Stage 2 taking the largest pair for EACH fitter
(signed mean), not the two largest overall.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
ROB = HERE.parent
for i, p in enumerate((ROB / "residuals", ROB / "common", ROB / "cholis_bubbles", ROB / "sphericity_3d")):
    sys.path.insert(i, str(p))
import residuals as rs  # noqa: E402
import chz_ours as co  # noqa: E402

CFG_REL, RUNS_REL, MOCK_REL = co.CFG_REL, co.RUNS_REL, co.MOCK_REL
COUNTS_REL = Path("fermi_data/totani/processed/counts_ccube_1000to1000000.fits")
TAG = co.PUBLISHED_TAG
STAGE1_BINS = (3, 4, 5, 6, 7)
BAND = (4, 5, 6)
N_POISSON = 50
SEED_BASE = 20261029
MIN_N_TAU = 50.0
_chz = co.run_names(TAG, "fig6")
GENERATORS = {"sa50_r12": "r2_g3d_nohalo_sa50_r12", "sa0_r12": "r2_g3d_nohalo_sa0_r12",
              "so_z6": "r2_env_so_z6_ours_nohalo", "giem": "r2_env_giem_ours_nohalo", "fig6_chz": _chz["nohalo"]}
GATE_ONLY = {"fig6_ours": "r2_fig4_edep"}
FITTERS = {"ours": {"halo": "r2_mask_default", "nohalo": "r2_fig4_edep", "own_gen": "fig6_ours"},
           "chz": {"halo": _chz["data"], "nohalo": _chz["nohalo"], "own_gen": "fig6_chz"}}
GEN_RUN = {**GENERATORS, **GATE_ONLY}
GEN_INDEX = {g: i for i, g in enumerate(GEN_RUN)}
MASK_KEYS = ("roi_lon", "roi_lat", "include_disk", "disk_cut", "ext_mask", "binsz")


def pairs() -> list[tuple[str, str]]:
    return [(g, f) for g in GENERATORS for f in FITTERS]


def run_name(stage: str, gen: str | None, fitter: str, state: str, real: int | None = None) -> str:
    if stage == "gate":
        return f"r2_nullg_{fitter}_{state}"
    if stage == "1":
        return f"r2_null1_{gen}_{fitter}_{state}"
    return f"r2_null2_{gen}_p{real:02d}_{fitter}_{state}"


def mock_rel(stage: str, gen: str, real: int | None = None) -> Path:
    tail = "asimov" if stage in ("gate", "1") else f"p{real:02d}"
    return MOCK_REL / f"null_{gen}_{tail}_counts.fits"


def stage_bins(stage: str) -> tuple[int, ...]:
    return {"gate": BAND, "1": STAGE1_BINS, "2": BAND}[stage]


# ----------------------------------------------------------------------------- mocks

def truth_planes(root: Path, cache: Path, gen: str, bins) -> tuple[dict, dict, rs.Sky]:
    """{k: (truth counts, fit mask, data counts)} from the generator's no-halo fit at f_ml."""
    run = GEN_RUN[gen]
    cfg = rs.load_config(root, run)
    if any("nfw" in str(l).lower() for l in cfg["labels"]):
        raise SystemExit(f"{run}: generator must be a no-halo fit, labels {cfg['labels']}")
    sky = rs.Sky(cfg)
    out = {}
    for k in bins:
        bm = rs.bin_model(sky, cfg, cache / run, k, which="ml")
        if bm is None:
            raise SystemExit(f"generator {run}: no result for k{k:02d} in {cache / run}")
        out[k] = (np.clip(bm.model, 0, None), bm.mask, bm.data)
    return out, cfg, sky


def check_same_mask(gen_cfg: dict, fit_cfg: dict, what: str) -> None:
    bad = [k for k in MASK_KEYS if gen_cfg.get(k) != fit_cfg.get(k)]
    if bad:
        raise SystemExit(f"{what}: generator and fitter configs differ in {bad}; the mock's masked pixels must be the fitter's")


def build_mock(cube_data: np.ndarray, planes: dict, poisson_seed=None) -> tuple[np.ndarray, int]:
    """Data cube with every planned bin's fit pixels replaced by the truth (Asimov) or a Poisson draw of it."""
    out = np.array(cube_data, float)
    rng = np.random.default_rng(poisson_seed) if poisson_seed is not None else None
    nneg = 0
    for k, (truth, mask, _d) in planes.items():
        plane = out[k]
        vals = truth if rng is None else rng.poisson(truth).astype(float)
        plane[mask] = vals[mask]
    return out, nneg


def write_cube(root: Path, rel: Path, cube: np.ndarray, hdr_extra: dict) -> Path:
    with fits.open(root / COUNTS_REL) as h:
        hdr, extra = h[0].header.copy(), [x.copy() for x in h[1:]]
    for key, v in hdr_extra.items():
        hdr[key] = v
    out = root / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(cube.astype(np.float32), header=hdr), *extra]).writeto(out, overwrite=True)
    return out


def load_pairs(path: Path) -> list[tuple[str, str]]:
    if not path.exists():
        raise SystemExit(f"{path} missing: run select-pairs after Stage 1")
    return [tuple(x) for x in json.loads(path.read_text())["pairs"]]


def cmd_mocks(a) -> int:
    stage = a.stage
    if stage == "gate":
        gens = sorted({FITTERS[f]["own_gen"] for f in FITTERS})
    elif stage == "1":
        gens = list(GENERATORS)
    else:
        gens = sorted({g for g, _ in load_pairs(a.pairs)})
    for gen in gens:
        if stage == "2":
            asimov = a.root / mock_rel("1", gen)
            if not asimov.exists():
                raise SystemExit(f"{asimov} missing: build the Stage 1 mocks first")
            data_cube = fits.getdata(a.root / COUNTS_REL).astype(float)
            planes, _cfg, _sky = truth_planes(a.root, a.cache, gen, BAND)
            for r in range(N_POISSON):
                seed = [SEED_BASE, GEN_INDEX[gen], r]
                cube, _ = build_mock(data_cube, planes, poisson_seed=seed)
                p = write_cube(a.root, mock_rel("2", gen, r), cube,
                               {"MOCKTYPE": "null_poisson", "NULLGEN": gen, "NULLREAL": r, "NULLSEED": json.dumps(seed)})
            print(f"{gen}: {N_POISSON} Poisson mocks (k04-k06), seeds {SEED_BASE}, {GEN_INDEX[gen]}, r")
            continue
        planes, _cfg, _sky = truth_planes(a.root, a.cache, gen, stage_bins(stage))
        data_cube = fits.getdata(a.root / COUNTS_REL).astype(float)
        cube, _ = build_mock(data_cube, planes)
        p = write_cube(a.root, mock_rel(stage, gen), cube,
                       {"MOCKTYPE": "null_asimov", "NULLGEN": gen, "NULLRUN": GEN_RUN[gen],
                        "NULLBINS": ",".join(map(str, stage_bins(stage)))})
        print(f"{gen}: Asimov mock of {GEN_RUN[gen]} f_ml, halo 0, bins {stage_bins(stage)} -> {p}")
    return 0


# ----------------------------------------------------------------------------- configs

def mock_config(root: Path, fitter: str, state: str, stage: str, gen: str, real: int | None) -> tuple[str, dict]:
    run = run_name(stage, gen, fitter, state, real)
    base_run = FITTERS[fitter][state]
    cfg = copy.deepcopy(json.loads((root / CFG_REL / f"{base_run}.json").read_text()))
    cfg.update({
        "_comment": (f"Null calibration (the scope note Sec. 3, 29 Oct 2026): fitter {fitter} "
                     f"({'with' if state == 'halo' else 'without'} the halo) on the {'Asimov' if real is None else 'Poisson'} "
                     f"mock of the no-halo fit {GEN_RUN[gen]} (halo = 0). Written by robustness/null_mocks/null_mocks.py."),
        "name": f"pixelwise_{run}", "mcmc_dir": f"../pixelwise_r2/{run}",
        "init_from_dir": f"../pixelwise_r2/{base_run}",
        "counts": f"../../../{mock_rel(stage if stage != 'gate' else 'gate', gen, real).as_posix()}"})
    return run, cfg


def tasks(stage: str, sel: list[tuple[str, str]] | None = None):
    """(gen, fitter, state, real, bins) rows of a stage."""
    rows = []
    if stage == "gate":
        for f, v in FITTERS.items():
            rows.append((v["own_gen"], f, "halo", None, BAND))
    elif stage == "1":
        for g, f in pairs():
            for s in ("halo", "nohalo"):
                rows.append((g, f, s, None, STAGE1_BINS))
    else:
        for g, f in sel or []:
            for r in range(N_POISSON):
                for s in ("halo", "nohalo"):
                    rows.append((g, f, s, r, BAND))
    return rows


def cmd_configs(a) -> int:
    sel = load_pairs(a.pairs) if a.stage == "2" else None
    lines = []
    for gen, fitter, state, real, bins in tasks(a.stage, sel):
        run, cfg = mock_config(a.root, fitter, state, a.stage, gen, real)
        src_cfg = rs.load_config(a.root, GEN_RUN[gen])
        check_same_mask(src_cfg, rs.load_config(a.root, FITTERS[fitter][state]), f"{gen} -> {fitter}")
        p = a.root / CFG_REL / f"{run}.json"
        p.write_text(json.dumps(cfg, indent=2) + "\n")
        lines += [f"{(CFG_REL / (run + '.json')).as_posix()}\t{k}\t{run}" for k in bins]
    tag = {"gate": "G", "1": "1", "2": "2"}[a.stage]
    man = a.root / "jobs" / f"r2_manifest_NULL{tag}.tsv"
    man.write_text("# config\tbin\trun   (null calibration, stage " + a.stage + "; Asimov/Poisson mocks of no-halo fits, halo = 0)\n"
                   + "\n".join(lines) + "\n")
    print(f"{len(lines)} tasks -> {man}")
    return 0


# ----------------------------------------------------------------------------- gate and reports

def _res(cache: Path, run: str, k: int):
    f = cache / run / f"mcmc_results_k{k:02d}.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=True)
    labs = [str(x) for x in z["labels"]]
    return labs, z


def halo_index(labs) -> int | None:
    h = [i for i, l in enumerate(labs) if "nfw" in l.lower()]
    return h[0] if h else None


def halo_value(cache: Path, run: str, k: int):
    r = _res(cache, run, k)
    if r is None:
        return None
    labs, z = r
    i = halo_index(labs)
    if i is None:
        return None
    p16, p50, p84 = float(z["f_p16"][i]), float(z["f_p50"][i]), float(z["f_p84"][i])
    return {"p50": p50, "sigma": 0.5 * (p84 - p16), "loglike_ml": float(z["loglike_ml"])}


def gate_logic(cache: Path, ntau: dict) -> dict:
    out = {}
    for f, v in FITTERS.items():
        run = run_name("gate", None, f, "halo")
        problems, rows = [], []
        for k in BAND:
            h = halo_value(cache, run, k)
            if h is None:
                problems.append(f"{run} k{k:02d} not in the cache")
                continue
            pull = h["p50"] / h["sigma"] if h["sigma"] > 0 else float("inf")
            rows.append({"k": k, **h, "pull": pull})
            if abs(pull) > 1.0:
                problems.append(f"{run} k{k:02d}: halo {h['p50']:+.4f} is {pull:+.2f} sigma from 0")
            nt = ntau.get((run, k))
            if nt is None:
                problems.append(f"{run} k{k:02d}: N/tau unknown (not a pass)")
            elif nt < MIN_N_TAU:
                problems.append(f"{run} k{k:02d}: N/tau {nt:.1f} < {MIN_N_TAU:g}")
        out[f] = {"run": run, "pass": not problems and len(rows) == len(BAND), "problems": problems, "rows": rows}
    out["pass"] = all(out[f]["pass"] for f in FITTERS)
    return out


def cmd_gate(a) -> int:
    import s3d
    g = gate_logic(a.cache, s3d.n_tau_table(a.logs or a.root / "logs"))
    (HERE / "gate.json").write_text(json.dumps(g, indent=1) + "\n")
    for f in FITTERS:
        print(f"{f}: {'PASS' if g[f]['pass'] else 'NOT PASSED'}", *g[f]["problems"], sep="\n  ")
    print("gate:", "PASS" if g["pass"] else "NOT PASSED", "->", HERE / "gate.json")
    return 0 if g["pass"] else 2


def require_gate() -> None:
    p = HERE / "gate.json"
    if not p.exists() or not json.loads(p.read_text()).get("pass"):
        raise SystemExit("null gate has not passed (gate.json missing or not pass): no null result is read before its gate passes")


def pair_table(cache: Path, stage: str, gen: str, fitter: str, real: int | None = None) -> dict:
    bins = stage_bins(stage)
    hr, nr = run_name(stage, gen, fitter, "halo", real), run_name(stage, gen, fitter, "nohalo", real)
    per = {}
    for k in bins:
        h, n = halo_value(cache, hr, k), _res(cache, nr, k)
        if h is None or n is None:
            per[f"k{k:02d}"] = None
            continue
        per[f"k{k:02d}"] = {"halo": h["p50"], "sigma": h["sigma"],
                            "two_dlnl": 2.0 * (h["loglike_ml"] - float(n[1]["loglike_ml"]))}
    band = [per.get(f"k{k:02d}") for k in BAND]
    complete = all(b is not None for b in band)
    return {"generator": gen, "fitter": fitter, "per_bin": per, "complete_10_40": complete,
            "mean_halo_10_40": float(np.mean([b["halo"] for b in band])) if complete else None,
            "sum_two_dlnl_10_40": float(sum(b["two_dlnl"] for b in band)) if complete else None}


def cmd_select(a) -> int:
    require_gate()
    tabs = [pair_table(a.cache, "1", g, f) for g, f in pairs()]
    ok = [t for t in tabs if t["complete_10_40"]]
    if len(ok) < len(tabs):
        raise SystemExit(f"Stage 1 incomplete: {len(tabs) - len(ok)} pairs lack k04-k06; choose pairs on the full set only")
    # the authors, 29 Oct 2026 (before Stage 1): one pair per fitter, so each fitter has its own Poisson null for the
    # per-fitter criterion. "Largest" = the signed mean k04-k06 induced halo (a negative one cannot fake an excess).
    top = [max((t for t in ok if t["fitter"] == f), key=lambda t: t["mean_halo_10_40"]) for f in FITTERS]
    sel = {"rule": "for each fitter, the pair with the largest signed mean k04-k06 induced halo coefficient (Stage 1)",
           "pairs": [[t["generator"], t["fitter"]] for t in top], "mean_halo": [t["mean_halo_10_40"] for t in top]}
    a.pairs.write_text(json.dumps(sel, indent=1) + "\n")
    print(sel)
    return 0


def cmd_report(a) -> int:
    require_gate()
    res = {"statistic": "induced halo coefficient (truth 0) and 2 Delta lnL = 2 (lnL halo fit - lnL no-halo twin); "
                        "statistical only, template-level", "stage": a.stage}
    if a.stage == "1":
        res["pairs"] = [pair_table(a.cache, "1", g, f) for g, f in pairs()]
        amps = [t["mean_halo_10_40"] for t in res["pairs"] if t["complete_10_40"]]
        res["max_induced_halo_10_40"] = max(amps) if amps else None
        # the criterion is applied per fitter (29 Oct): the largest induced halo among that fitter's pairs
        res["max_induced_halo_10_40_by_fitter"] = {
            f: max((t["mean_halo_10_40"] for t in res["pairs"] if t["fitter"] == f and t["complete_10_40"]), default=None)
            for f in FITTERS}
    else:
        res["null"] = {}
        for g, f in load_pairs(a.pairs):
            ts = [pair_table(a.cache, "2", g, f, r) for r in range(N_POISSON)]
            vals = [t["sum_two_dlnl_10_40"] for t in ts if t["complete_10_40"]]
            res["null"][f"{g}|{f}"] = {"n_complete": len(vals), "of": N_POISSON, "two_dlnl_10_40": vals,
                                      "p95": float(np.percentile(vals, 95)) if len(vals) >= 20 else None,
                                      "mean": float(np.mean(vals)) if vals else None}
    out = HERE / f"null_stage{a.stage}_report.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    print("->", out)
    return 0


def exceeds_null(amp: float, sigma: float, max_induced: float, two_dlnl: float, p95: float) -> bool:
    """Confirmed criterion: the data residual is not produced by foreground mismatch in a fitter if its 10-40 GeV
    halo amplitude exceeds the largest Asimov-induced amplitude by more than 2 sigma (posterior) and its
    2 Delta lnL exceeds the 95th percentile of the Poisson null."""
    return bool(amp - max_induced > 2.0 * sigma and two_dlnl > p95)


def main(argv=None) -> int:
    import rpaths
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=rpaths.YEAR2 / "cluster_run_tree")
    ap.add_argument("--cache", type=Path, default=None, help="folder of run dirs (default: <root>/Totani_reanalysis/mcmc/pixelwise_r2)")
    ap.add_argument("--pairs", type=Path, default=HERE / "stage2_pairs.json")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("mocks", "configs"):
        p = sub.add_parser(name)
        p.add_argument("--stage", choices=("gate", "1", "2"), required=True)
    g = sub.add_parser("gate")
    g.add_argument("--check", action="store_true", required=True)
    g.add_argument("--logs", type=Path, default=None, help="job log folder (default <root>/logs)")
    sub.add_parser("select-pairs")
    r = sub.add_parser("report")
    r.add_argument("--stage", choices=("1", "2"), required=True)
    a = ap.parse_args(argv)
    a.cache = a.cache or a.root / RUNS_REL
    return {"mocks": cmd_mocks, "configs": cmd_configs, "gate": cmd_gate, "select-pairs": cmd_select, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
