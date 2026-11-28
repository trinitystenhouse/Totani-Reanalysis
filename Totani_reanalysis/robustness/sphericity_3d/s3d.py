#!/usr/bin/env python3
r"""
Test S3D: does a spherical halo survive at some latitude with the Cholis et al. bubble set, on 3D
foregrounds? (the scope note in this folder, written 29 Oct 2026, criteria fixed; this script implements them
and changes none.)

Four combinations (foreground x bubble set), each fitted with the rho^2 halo split three ways, every
foreground shared: A1 by |b| (split "absb"), A4 by psi ("psi"), A5 by |b| x |l| ("lonlat", S1 and S3 only:
for S2 and S4 the A5 fit is envelope item 2, chz_envelope.py). Each data config is the combination's
single-halo base config with the halo label replaced by that split's pieces, nothing else changed.

Subcommands
  plan     every run (combination x split x data / Asimov) with its bins, base config and which inputs exist
           (nothing is written)
  write    data configs, seed directories and jobs/r2_manifest_S3D_<combo>.tsv      (run on the cluster, mini repo root)
  gates    after each base fit has k04-k06: the Asimov mock (SCOPE G1), the Asimov configs and
           jobs/r2_manifest_S3D_<combo>_gates.tsv                                  (run on the cluster, mini repo root)
  report   --combo sN: G0, G1, G2 first (refuses unless all pass), then R1-R4 -> S3D_sN.json  (on the Mac)
  summary  S3D_summary.md, one table, combination x band, fig6-ours first

Run names: r2_s3d_<combo>_<split>_data and _asimov, combo s1..s4, split absb | psi | lonlat.
Statistical only, template-level; the halo template split is rho^2 throughout.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROB = HERE.parent
for sub in ("cholis_bubbles", "common", "galprop_3d", "ring_profile"):
    sys.path.insert(0, str(ROB / sub))
import chz_ours as co  # noqa: E402

HALO = co.a8.HALO
TRUTH = dict(co.TRUTH)                       # fig6 halo f_ml at k04 / k05 / k06 (SCOPE G1)
GATE_BINS = tuple(co.GATE_BINS)
BAND = (4, 5, 6)                             # 10-40 GeV
PEAK_BINS = (3, 4, 5, 6, 7)                  # spectrum peak range (SCOPE R4)
ALL_BINS = tuple(range(13))
MIN_N_TAU = 50.0
PIECE_PREFIX = "nfw_rho2split_"
SCOPE = HERE / "the scope note"
OUT_PREFIX = "S3D_"

PIECES = {
    "absb": ["b00_20", "b20_40", "b40_90"],
    "psi": ["psi00_20", "psi20_30", "psi30_45", "psi45_180"],
    "lonlat": ["b00_20_l00_20", "b00_20_l20_40", "b00_20_l40_180",
               "b20_90_l00_20", "b20_90_l20_40", "b20_90_l40_180"],
}
A1_TAGS = PIECES["absb"]
BAND_NAME = {"b00_20": "|b| 10-20", "b20_40": "|b| 20-40", "b40_90": "|b| 40-60"}
BAND_ROW = {"b00_20": "b00_20", "b20_40": "b20_90", "b40_90": "b20_90"}   # A5 latitude row of each A1 band
ROW_NAME = {"b00_20": "|b| 10-20", "b20_90": "|b| 20-60"}

# SCOPE Sec. 5, "fig6-ours" reference values, as quoted there (the original A1 / A5b / A6 reports)
FIG6_REF = {
    "source": "the scope note Sec. 5 (R1-R3), the published fig6 fits with our bubbles",
    "R1_20_40_over_10_20": [1.26, 1.35, 1.43],
    "R1_40_60_over_10_20": [1.57, 1.72, 1.86],
    "R2_chi2": 85.1, "R2_dof": 6,
    "R3_p_offset": 1.64, "R3_p_no_offset": 1.98,
}
FIG6_A1_RUN = "r2_split_data"                  # fig6-ours A1 fit, the denominator of R4's ratio

COMBOS = {
    "s1": {"fg": "GALPROP v57 SA50 R12", "bubbles": "ours, re-extracted for this model",
           "base": "r2_g3d_own_sa50_r12", "base_gate": "r2_g3d_asimov_sa50_r12", "a5": "new", "base_gate_jobs": None},
    "s2": {"fg": "GALPROP v57 SA50 R12", "bubbles": "Cholis set, production grade, published geometry (44c35636)",
           "base": co.run_names("44c35636", "sa50_r12")["data"], "base_gate": co.run_names("44c35636", "sa50_r12")["asimov"],
           "a5": "envelope", "a5_run": "r2_env_sa50_r12_chzb44c35636_split", "base_gate_jobs": "8269,8270"},
    "s3": {"fg": "GALPROP v57 SA50 R12", "bubbles": "Cholis set, production grade, Stage G re-fitted geometry (a179500e)",
           "base": co.run_names("a179500e", "sa50_r12")["data"], "base_gate": co.run_names("a179500e", "sa50_r12")["asimov"],
           "a5": "new", "base_gate_jobs": "16613"},
    "s4": {"fg": "published fig6 (2D)", "bubbles": "Cholis set, production grade, published geometry (44c35636)",
           "base": co.run_names("44c35636", "fig6")["data"], "base_gate": co.run_names("44c35636", "fig6")["asimov"],
           "a5": "envelope", "a5_run": "r2_env_fig6_chzb44c35636_split", "base_gate_jobs": "8269,8270"},
}
CAVEATS = {
    "all": ["statistical only, template-level; the halo template split is rho^2 throughout, a non-rho^2 radial "
            "profile shows up as unequal pieces"],
    "s1": ["3D: the GALPROP v57 validation (D2) has not passed"],
    "s2": ["3D: the GALPROP v57 validation (D2) has not passed",
           "the Cholis set carries 'their best-fit edges not reproduced with their method: C1 on our setup +292 vs their -572; C2D in their setup (3 Nov 2026) outline E vs Su2010 +156/+212 vs their -444/-572, V3-V5 at 38-49% of theirs'"],
    "s3": ["3D: the GALPROP v57 validation (D2) has not passed",
           "the Cholis set carries 'their best-fit edges not reproduced with their method: C1 on our setup +292 vs their -572; C2D in their setup (3 Nov 2026) outline E vs Su2010 +156/+212 vs their -444/-572, V3-V5 at 38-49% of theirs'",
           "geometry re-fitted on our data at 0.125 deg, not their setup"],
    "s4": ["foreground is the published 2D fig6 model",
           "the Cholis set carries 'their best-fit edges not reproduced with their method: C1 on our setup +292 vs their -572; C2D in their setup (3 Nov 2026) outline E vs Su2010 +156/+212 vs their -444/-572, V3-V5 at 38-49% of theirs'"],
}


# ----------------------------------------------------------------------------- names and plans

def splits_of(combo: str) -> list[str]:
    """Splits fitted by this test for a combination (A5 is envelope item 2 for S2 and S4)."""
    return ["absb", "psi", "lonlat"] if COMBOS[combo]["a5"] == "new" else ["absb", "psi"]


def all_splits_of(combo: str) -> list[str]:
    """Every split the report reads, including the envelope A5 run."""
    return ["absb", "psi", "lonlat"]


def piece_labels(split: str) -> list[str]:
    return [f"{PIECE_PREFIX}{t}_psf" for t in PIECES[split]]


def run_name(combo: str, split: str, kind: str) -> str:
    """kind: data | asimov. The A5 run of S2 and S4 is the envelope item 2 run (and its gate)."""
    c = COMBOS[combo]
    if split == "lonlat" and c["a5"] == "envelope":
        return c["a5_run"] + ("_asimov" if kind == "asimov" else "")
    return f"r2_s3d_{combo}_{split}_{kind}"


def mock_name(combo: str) -> str:
    return f"asimov_s3d_{combo}"


def manifest_rel(combo: str, gates: bool = False) -> Path:
    return Path("jobs") / f"r2_manifest_S3D_{combo}{'_gates' if gates else ''}.tsv"


def cfg_path(root: Path, run: str) -> Path:
    return root / co.CFG_REL / f"{run}.json"


def combos_arg(a) -> list[str]:
    return list(a.combos) if getattr(a, "combos", None) else list(COMBOS)


# ----------------------------------------------------------------------------- configs

def base_config(root: Path, combo: str) -> dict:
    p = cfg_path(root, COMBOS[combo]["base"])
    if not p.exists():
        raise FileNotFoundError(p)
    return json.loads(p.read_text())


def make_config(base: dict, combo: str, split: str) -> dict:
    """The base single-halo config with the halo label replaced by the split's pieces, in the same
    position. Name, output and seed directories, and the comment change; nothing else."""
    labs = list(base["labels"])
    if labs.count(HALO) != 1:
        raise ValueError(f"{COMBOS[combo]['base']}: expected exactly one halo label, found {labs.count(HALO)}")
    pieces = piece_labels(split)
    clash = [l for l in pieces if l in labs]
    if clash:
        raise ValueError(f"{COMBOS[combo]['base']}: already has {clash}")
    i = labs.index(HALO)
    run = run_name(combo, split, "data")
    cfg = copy.deepcopy(base)
    cfg["labels"] = labs[:i] + pieces + labs[i + 1:]
    cfg.update({
        "_comment": (f"Test S3D ({HERE.name}/the scope note, 29 Oct 2026), combination {combo}: {COMBOS[combo]['fg']}, "
                     f"{COMBOS[combo]['bubbles']}. The single-halo config {COMBOS[combo]['base']} with the rho^2 halo "
                     f"split into the {split} pieces and every other label, mask, ROI, PSF and sampler setting unchanged. "
                     "Written by robustness/sphericity_3d/s3d.py."),
        "name": f"pixelwise_{run}", "mcmc_dir": f"../pixelwise_r2/{run}",
        "init_from_dir": f"../global_systematics/{run}_seed"})
    return cfg


def asimov_config(data_cfg: dict, combo: str, split: str, counts_rel: str) -> dict:
    run = run_name(combo, split, "asimov")
    cfg = copy.deepcopy(data_cfg)
    cfg.update({"_comment": data_cfg["_comment"] + f" ASIMOV GATE (SCOPE G1): fitted on the {combo} mock, the combination's "
                                                   "own single-halo f_ml with the halo at the fig6 truth; every piece "
                                                   "should return the truth.",
                "name": f"pixelwise_{run}", "mcmc_dir": f"../pixelwise_r2/{run}", "counts": counts_rel})
    return cfg


# ----------------------------------------------------------------------------- seeds and f_ml

def _fml(d: Path, k: int):
    for f in (d / f"mcmc_results_k{k:02d}.npz", d / f"global_fit_k{k:02d}.npz"):
        if f.exists():
            z = np.load(f, allow_pickle=True)
            return dict(zip([str(x) for x in z["labels"]], np.asarray(z["f_ml"], float))), f
    return None, None


def base_fml(root: Path, combo: str, base: dict, k: int):
    """f_ml of the base single-halo fit at bin k, else of that fit's own seed (a seed only sets a start)."""
    run = root / co.RUNS_REL / COMBOS[combo]["base"]
    f, src = _fml(run, k)
    if f is not None:
        return f, src, "fit"
    seed = (root / co.CFG_REL / base["init_from_dir"]).resolve() if base.get("init_from_dir") else None
    if seed is not None:
        f, src = _fml(seed, k)
        if f is not None:
            return f, src, "seed"
    return None, None, None


def write_seed(root: Path, combo: str, split: str, base: dict, cfg: dict) -> Path:
    """Pieces seeded from the base fit's halo f_ml, every other label from the base fit's f_ml. A bin that
    already has a result in the split run's directory is not rewritten."""
    run = run_name(combo, split, "data")
    out = root / co.GSYS_REL / f"{run}_seed"
    out.mkdir(parents=True, exist_ok=True)
    pieces = set(piece_labels(split))
    prov = {}
    for k in ALL_BINS:
        if (root / co.RUNS_REL / run / f"mcmc_results_k{k:02d}.npz").exists():
            prov[f"k{k:02d}"] = "kept: the split fit already has a result in this bin"
            continue
        fml, src, how = base_fml(root, combo, base, k)
        if fml is None:
            prov[f"k{k:02d}"] = "no base f_ml or seed: default start for every label"
            continue
        vals = {}
        for lab in cfg["labels"]:
            if lab in pieces and HALO in fml:
                vals[lab] = fml[HALO]
            elif lab in fml and np.isfinite(fml[lab]):
                vals[lab] = fml[lab]
        labs = [l for l in cfg["labels"] if l in vals]
        np.savez(out / f"mcmc_results_k{k:02d}.npz", labels=np.array(labs, dtype=object),
                 f_ml=np.array([vals[l] for l in labs]))
        prov[f"k{k:02d}"] = {"from": f"{how}: {src.relative_to(root) if src.is_relative_to(root) else src}",
                             "default_start": [l for l in cfg["labels"] if l not in vals]}
    (out / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    return out


# ----------------------------------------------------------------------------- plan / write

def input_status(root: Path, combo: str, split: str) -> dict:
    c = COMBOS[combo]
    st = {"base_config": cfg_path(root, c["base"]).exists(), "pieces": {}, "base_bins": [], "base_seed": False}
    for lab in piece_labels(split):
        st["pieces"][lab] = (root / co.TPL_REL / f"mu_{lab}_counts.fits").exists()
    st["base_bins"] = [k for k in ALL_BINS if (root / co.RUNS_REL / c["base"] / f"mcmc_results_k{k:02d}.npz").exists()]
    if st["base_config"]:
        b = base_config(root, combo)
        st["base_seed"] = bool(b.get("init_from_dir")) and (root / co.CFG_REL / b["init_from_dir"]).resolve().is_dir()
        st["labels_missing"] = [l for l in b["labels"]
                                if not (root / co.TPL_REL / f"mu_{l}_counts.fits").exists()]
    return st


def cmd_plan(a) -> int:
    for combo in combos_arg(a):
        c = COMBOS[combo]
        print(f"{combo}: {c['fg']} | {c['bubbles']} | base {c['base']} (gate {c['base_gate']}"
              f"{', jobs ' + c['base_gate_jobs'] if c['base_gate_jobs'] else ', passed'})")
        for split in all_splits_of(combo):
            env = split == "lonlat" and c["a5"] == "envelope"
            if env:
                print(f"   {split:7s} reference: envelope item 2, {run_name(combo, split, 'data')} "
                      f"(gate {run_name(combo, split, 'asimov')}), not written here")
                continue
            st = input_status(a.root, combo, split)
            miss = [l for l, ok in st["pieces"].items() if not ok]
            print(f"   {split:7s} {run_name(combo, split, 'data')}: bins k00-k12 (13) | "
                  f"{run_name(combo, split, 'asimov')}: k04-k06 (3)")
            print(f"           base config {'ok' if st['base_config'] else 'MISSING'} | "
                  f"piece templates {'ok' if not miss else 'MISSING ' + str(miss)} | "
                  f"base fit bins {len(st['base_bins'])}/13 | base seed dir {'ok' if st['base_seed'] else 'missing'}"
                  + (f" | base-label templates missing: {st['labels_missing']}" if st.get("labels_missing") else ""))
    return 0


def cmd_write(a) -> int:
    root = a.root
    status = 0
    for combo in combos_arg(a):
        rows = []
        try:
            base = base_config(root, combo)
        except FileNotFoundError as e:
            print(f"{combo}: SKIPPED, base config missing: {e}")
            status = 1
            continue
        for split in splits_of(combo):
            miss = [l for l in piece_labels(split) if not (root / co.TPL_REL / f"mu_{l}_counts.fits").exists()]
            if miss:
                print(f"{combo}/{split}: SKIPPED, piece templates missing: {miss} "
                      "(build with common/make_split_halo_templates.py, do not invent labels)")
                status = 1
                continue
            cfg = make_config(base, combo, split)
            absent = [l for l in cfg["labels"] if not (root / co.TPL_REL / f"mu_{l}_counts.fits").exists()]
            if absent:
                print(f"{combo}/{split}: SKIPPED, templates missing: {absent}")
                status = 1
                continue
            p = cfg_path(root, run_name(combo, split, "data"))
            if p.exists() and json.loads(p.read_text())["labels"] != cfg["labels"]:
                raise SystemExit(f"{p} exists with different labels; not overwritten")
            if not p.exists():
                p.write_text(json.dumps(cfg, indent=2) + "\n")
            seed = write_seed(root, combo, split, base, cfg)
            run = run_name(combo, split, "data")
            rows += [(co.CFG_REL / f"{run}.json", k, run) for k in ALL_BINS]
            print(f"{combo}/{split}: {p.relative_to(root)}, seed {seed.relative_to(root)}")
        if rows:
            man = root / manifest_rel(combo)
            man.parent.mkdir(parents=True, exist_ok=True)
            man.write_text(f"# config\tbin\trun   (test S3D combination {combo}, {HERE.name}/the scope note; held on the base gate "
                           f"{COMBOS[combo]['base_gate']})\n"
                           + "".join(f"{c.as_posix()}\t{k}\t{r}\n" for c, k, r in rows))
            print(f"  -> {manifest_rel(combo)}: {len(rows)} tasks")
    return status


# ----------------------------------------------------------------------------- gates (G1 mock)

def mock_rows(root: Path, combo: str, base: dict):
    """Per bin [(label, value, source)] in the base config's label order: every label at the base fit's
    f_ml, the halo at the fig6 truth in k04-k06. A bin with no base f_ml or seed gets an empty plane
    (never fitted by the gate)."""
    rows, empty = [], []
    for k in ALL_BINS:
        fml, src, how = base_fml(root, combo, base, k)
        if k in GATE_BINS:
            f = root / co.RUNS_REL / COMBOS[combo]["base"] / f"mcmc_results_k{k:02d}.npz"
            if not f.exists():
                raise SystemExit(f"{f} missing: the {combo} base fit must finish k04-k06 first")
        if fml is None:
            rows.append([])
            empty.append(k)
            continue
        terms = []
        for lab in base["labels"]:
            if lab == HALO and k in TRUTH:
                terms.append((lab, TRUTH[k], "fig6 truth"))
            elif lab in fml:
                terms.append((lab, fml[lab], f"{how} {src.name}"))
            else:
                raise SystemExit(f"{combo} k{k:02d}: no f_ml for {lab} in {src}")
        rows.append(terms)
    return rows, empty


def cmd_gates(a) -> int:
    from astropy.io import fits
    import da8_mock
    root = a.root
    for combo in combos_arg(a):
        base = base_config(root, combo)
        rows, empty = mock_rows(root, combo, base)
        counts = root / "fermi_data/totani/processed/counts_ccube_1000to1000000.fits"
        with fits.open(counts) as h:
            shape, hdr, extra = h[0].data.shape, h[0].header.copy(), [x.copy() for x in h[1:]]
        cube = da8_mock.build_cube(rows, shape, lambda lab: root / co.TPL_REL / f"mu_{lab}_counts.fits")
        nneg = int((cube < 0).sum())
        cube = np.clip(cube, 0, None)
        out = root / co.MOCK_REL / f"{mock_name(combo)}_counts.fits"
        out.parent.mkdir(parents=True, exist_ok=True)
        hdr["MOCKTYPE"] = f"asimov_s3d_{combo}"
        hdr["NNEGCLIP"] = nneg
        fits.HDUList([fits.PrimaryHDU(cube.astype(np.float32), header=hdr), *extra]).writeto(out, overwrite=True)
        out.with_suffix(".truth.txt").write_text(
            f"# S3D Asimov truth, {combo}: base fit {COMBOS[combo]['base']} f_ml, halo at the fig6 truth in k04-k06\n"
            "# k label value source\n"
            + "".join(f"{k} {l} {v:.8e} {s}\n" for k, terms in enumerate(rows) for l, v, s in terms))
        counts_rel = f"../../../{out.relative_to(root).as_posix()}"
        lines = []
        for split in splits_of(combo):
            dp = cfg_path(root, run_name(combo, split, "data"))
            if not dp.exists():
                print(f"{combo}/{split}: no data config (run `write` first); gate skipped")
                continue
            acfg = asimov_config(json.loads(dp.read_text()), combo, split, counts_rel)
            gname = run_name(combo, split, "asimov")
            cfg_path(root, gname).write_text(json.dumps(acfg, indent=2) + "\n")
            lines += [(co.CFG_REL / f"{gname}.json", k, gname) for k in GATE_BINS]
        man = root / manifest_rel(combo, gates=True)
        man.parent.mkdir(parents=True, exist_ok=True)
        man.write_text(f"# config\tbin\trun   (S3D gates, {combo}: every piece within 1 sigma of the truth at k04-k06, N/tau >= 50)\n"
                       + "".join(f"{c.as_posix()}\t{k}\t{r}\n" for c, k, r in lines))
        print(f"{combo}: mock {out.relative_to(root)} (negative pixels clipped {nneg}, empty planes {empty}), "
              f"{manifest_rel(combo, True)}: {len(lines)} tasks")
    return 0


# ----------------------------------------------------------------------------- gates (report side)

def n_tau_table(logs: Path | None):
    import collect_results as cr
    reg = cr.load_registry()
    if logs is None or not Path(logs).exists():
        return {}
    fits_ = cr.scan_logs(Path(logs), cr.fit_job_patterns(reg))["fits"]
    cr.scan_local_logs(cr.ypath(reg, "staging") / "logs_local", {"fits": fits_})
    return {key: v["n_tau"] for key, v in fits_.items()}


def asimov_gate(runs: Path, run: str, labels, bins, ntau: dict, truth=TRUTH) -> dict:
    """Every label within 1 sigma (stored 16-84 half width) of truth, every task N/tau >= 50 and known."""
    import collect_results as cr
    rows, problems = [], []
    for k in bins:
        r = cr.bin_percentiles(runs / run, k, "stored")
        if r is None:
            problems.append(f"{run} k{k:02d} not in the cache")
            continue
        labs, p16, p50, p84, _ = r
        use = [l for l in labs if l in labels] if not callable(labels) else [l for l in labs if labels(l)]
        if not use:
            problems.append(f"{run} k{k:02d}: no matching label")
        for lab in use:
            i = labs.index(lab)
            sig = 0.5 * (p84[i] - p16[i])
            pull = (p50[i] - truth[k]) / sig if sig > 0 else float("inf")
            rows.append({"run": run, "k": k, "label": lab, "p50": float(p50[i]), "sigma": float(sig), "pull": float(pull)})
            if abs(pull) > 1.0:
                problems.append(f"{run} k{k:02d} {lab}: pull {pull:+.2f}")
        nt = ntau.get((run, k))
        if nt is None:
            problems.append(f"{run} k{k:02d}: N/tau unknown (not a pass)")
        elif nt < MIN_N_TAU:
            problems.append(f"{run} k{k:02d}: N/tau {nt:.1f} < {MIN_N_TAU:g}")
    return {"run": run, "pass": not problems and bool(rows), "problems": problems, "rows": rows,
            "min_N_tau": min([ntau[(run, k)] for k in bins if ntau.get((run, k)) is not None], default=None)}


def convergence_gate(runs: Path, run: str, ntau: dict) -> dict:
    problems = []
    for k in ALL_BINS:
        if not (runs / run / f"mcmc_results_k{k:02d}.npz").exists():
            problems.append(f"{run} k{k:02d} not in the cache")
            continue
        nt = ntau.get((run, k))
        if nt is None:
            problems.append(f"{run} k{k:02d}: N/tau unknown (not a pass)")
        elif nt < MIN_N_TAU:
            problems.append(f"{run} k{k:02d}: N/tau {nt:.1f} < {MIN_N_TAU:g}; rerun at 120000 steps")
    vals = [ntau[(run, k)] for k in ALL_BINS if ntau.get((run, k)) is not None]
    return {"run": run, "pass": not problems, "problems": problems, "min_N_tau": min(vals) if vals else None}


def check_gates(combo: str, runs: Path, ntau: dict) -> dict:
    c = COMBOS[combo]
    g = {"G0": asimov_gate(runs, c["base_gate"], [HALO], GATE_BINS, ntau), "G1": {}, "G2": {}}
    for split in all_splits_of(combo):
        g["G1"][split] = asimov_gate(runs, run_name(combo, split, "asimov"),
                                     lambda l: l.startswith(PIECE_PREFIX), GATE_BINS, ntau)
        g["G2"][split] = convergence_gate(runs, run_name(combo, split, "data"), ntau)
    g["pass"] = bool(g["G0"]["pass"] and all(x["pass"] for x in g["G1"].values())
                     and all(x["pass"] for x in g["G2"].values()))
    return g


def gate_problems(g: dict) -> list[str]:
    out = [f"G0 {p}" for p in g["G0"]["problems"]]
    for name in ("G1", "G2"):
        for split, x in g[name].items():
            out += [f"{name} {split}: {p}" for p in x["problems"]]
    return out


# ----------------------------------------------------------------------------- scope: confirmed threshold

def confirmed_F(scope: Path = SCOPE):
    """F from a `confirmed:` block in the scope note (a line 'confirmed:' followed by indented 'F: <number>'), else None."""
    m = re.search(r"^confirmed:[ \t]*\n((?:[ \t]+\S.*\n?)+)", scope.read_text(), re.M)
    if not m:
        return None
    f = re.search(r"^\s*F:\s*([0-9]*\.?[0-9]+)", m.group(1), re.M)
    return float(f.group(1)) if f else None


# ----------------------------------------------------------------------------- readings R1-R4

def pct(x):
    return [float(v) for v in np.percentile(x, [16, 50, 84])]


def load_bins(run: Path, ks):
    import a5b_shape
    out = {k: a5b_shape.load_clean(run, k) for k in ks}
    if any(v is None for v in out.values()):
        raise SystemExit(f"{run}: missing bins {[k for k, v in out.items() if v is None]}")
    return out


def reading_r1(run: Path) -> dict:
    """Band-summed ratios 20-40 / 10-20 and 40-60 / 10-20 over 10-40 GeV, from the cleaned chains,
    joint (the same posterior sample) and independent."""
    import split_halo_report as shr
    bins = load_bins(run, BAND)
    rat = shr.band_ratios(bins, BAND, A1_TAGS, np.random.default_rng(0))
    out = {"bins": list(BAND), "definition": "pieces from the same posterior sample (joint); indep = independent percentiles"}
    for mode in ("joint", "indep"):
        out[mode] = {"20_40_over_10_20": rat[mode]["b20_40"], "40_60_over_10_20": rat[mode]["b40_90"]}
    out["consistent_with_one_rho2_normalisation"] = bool(all(
        v[0] <= 1.0 <= v[2] for v in out["joint"].values()))
    return out


def _sph_samples(a4: Path, a5: Path, ks, w4, w5):
    import a5b_shape as a5b
    t4, C4 = a5b.band_samples(a4, ks, list(w4))
    t5, C5 = a5b.band_samples(a5, ks, list(w5))
    if C4 is None or C5 is None:
        raise SystemExit(f"missing bins in {a4} or {a5}")
    G4 = np.stack([a5b.shape_factor(w4[t], a5b.S_GRID) for t in t4], axis=1)
    c0, s, _ = a5b.fit_power_law(C4, G4, np.cov(C4, rowvar=False))
    m = min(len(C4), len(C5))
    P = c0[:m, None] * np.stack([a5b.shape_factor(w5[t], s[:m]) for t in t5], axis=1)
    O = C5[:m]
    return t5, O, P


def reading_r2(a4: Path, a5: Path, w4, w5, ks=BAND) -> dict:
    """chi^2 of the six A5 pieces against the spherical prediction from the A4 shells (total covariance,
    as a5b_shape.sphericity_band), and per latitude row (3 dof each). 'Spherical' if p >= 0.05."""
    from scipy import stats
    t5, O, P = _sph_samples(a4, a5, ks, w4, w5)
    D = np.median(O, axis=0) - np.median(P, axis=0)
    covO, covP = np.cov(O, rowvar=False), np.cov(P, rowvar=False)

    def chi(idx, cov):
        idx = list(idx)
        sub = cov[np.ix_(idx, idx)]
        c = float(D[idx] @ np.linalg.solve(sub, D[idx]))
        return c, len(idx), float(stats.chi2.sf(c, len(idx)))

    allidx = range(len(t5))
    tot = chi(allidx, covO + covP)
    a5c = chi(allidx, covO)
    out = {"bins": list(ks), "pieces": list(t5),
           "total": {"chi2": tot[0], "dof": tot[1], "p": tot[2], "spherical": bool(tot[2] >= 0.05)},
           "a5_cov": {"chi2": a5c[0], "dof": a5c[1], "p": a5c[2]}, "rows": {}}
    for row in ("b00_20", "b20_90"):
        idx = [j for j, t in enumerate(t5) if t.startswith(row + "_")]
        c = chi(idx, covO + covP)
        out["rows"][row] = {"name": ROW_NAME[row], "pieces": [t5[j] for j in idx], "chi2": c[0], "dof": c[1],
                            "p": c[2], "spherical": bool(c[2] >= 0.05)}
    return out


class _Missing(Exception):
    pass


def _combo_sky_class():
    import a6_ring_profile as a6
    from astropy.io import fits

    class ComboSky(a6.Sky):
        """a6.Sky for a fit other than fig6: the non-halo components are that fit's posterior medians, the
        'halo' is the single halo or the sum of the split pieces."""

        def __init__(self, run: Path, stat="p50"):
            self.counts = np.asarray(fits.getdata(a6.COUNTS), float)
            edep = fits.getdata(a6.EDEP)
            self.edep = np.asarray(edep, bool) if np.ndim(edep) == 3 else None
            self.L, self.B = a6._lonlat(fits.getheader(a6.COUNTS))
            self.fig6 = {k: a6.load_fit(run, k) for k in a6.BAND}
            self.stat = stat
            self._cache = {}

        def fig6_parts(self, k):
            f = self.fig6[k]
            nonhalo = np.zeros_like(self.counts[k])
            halo = np.zeros_like(self.counts[k])
            for lab, c in zip(f["labels"], f[self.stat]):
                m = c * self.cube(lab)[k]
                if lab == a6.HALO or lab.startswith(a6.SPLIT_PREFIX):
                    halo = halo + m
                else:
                    nonhalo = nonhalo + m
            return nonhalo, halo, nonhalo + halo

    return a6, ComboSky


def reading_r3(fits_by_name: dict, draws: int = 200, seed: int = 20261029) -> dict:
    """Emissivity power p of the ring profile with the halo in the fit (a6_ring_profile configuration c: counts
    minus the fit's non-halo components, with and without the offset), for the single-halo fit and each split fit,
    plus the p the fitted split pieces imply (configuration e). fits_by_name: name -> run directory."""
    try:
        a6, ComboSky = _combo_sky_class()
        out = {}
        rng = np.random.default_rng(seed)
        for name, run in fits_by_name.items():
            sky = ComboSky(run)
            exc, mask, halo, mu = a6.excess_fig6(sky, a6.BAND)
            ctr, v, e = a6.rings(exc, mask, sky.L, sky.B)
            r = {"p_offset": a6.scan_p(ctr, v, e, True), "p_no_offset": a6.scan_p(ctr, v, e, False)}
            if name != "single":
                ctr_e, med, samp, tags = a6.split_model(sky, run, a6.BAND, draws, rng)
                for off, key in ((True, "offset"), (False, "no_offset")):
                    ps = np.array([a6.p_only(ctr, s, e, off) for s in samp])
                    r[f"model_implied_p_{key}"] = [float(x) for x in np.percentile(ps, [16, 50, 84])]
            out[name] = r
        return {"status": "computed", "fits": out}
    except FileNotFoundError as err:
        return {"status": "not computed", "reason": f"template or fit file missing: {err}"}


def reading_r4(run_absb: Path, fig6_run: Path) -> dict:
    """Per A1 band: 10-40 GeV halo piece (joint sum over k04-k06), P(piece <= 0) per bin k03-k07 and for the sum,
    its ratio to the same band in fig6-ours, the peak bin of the band's spectrum over k03-k07."""
    bins = load_bins(run_absb, PEAK_BINS)
    ref = load_bins(fig6_run, BAND)
    import split_halo_report as shr
    out = {}
    for t in A1_TAGS:
        lab = f"{PIECE_PREFIX}{t}_psf"
        per, spec = {}, {}
        for k in PEAK_BINS:
            x = bins[k]["chain"][:, bins[k]["labels"].index(lab)]
            per[f"k{k:02d}"] = {"p_le_0": float(np.mean(x <= 0)), "p16_p50_p84": pct(x), "E_GeV": bins[k]["E"]}
            spec[k] = float(np.median(x))
        S = [bins[k]["chain"][:, bins[k]["labels"].index(lab)] for k in BAND]
        m = min(len(s) for s in S)
        tot = sum(s[:m] for s in S)
        rs = [ref[k]["chain"][:, ref[k]["labels"].index(lab)] for k in BAND]
        mr = min(len(s) for s in rs)
        rtot = sum(s[:mr] for s in rs)
        rmed = float(np.median(rtot))
        npos = int(np.sum(tot <= 0))
        peak = max(spec, key=spec.get)
        out[t] = {"band": BAND_NAME[t], "sum_10_40": pct(tot), "n_samples": int(m),
                  "p_sum_le_0": float(npos / m), "p_sum_le_0_resolution": float(1.0 / m),
                  "fig6_ours_sum_10_40": pct(rtot),
                  "ratio_to_fig6_ours": {"median": float(np.median(tot) / rmed),
                                         "p16_p84_given_fig6_median": [float(np.percentile(tot, 16) / rmed),
                                                                       float(np.percentile(tot, 84) / rmed)]},
                  "per_bin": per, "peak_bin": f"k{peak:02d}", "peak_E_GeV": bins[peak]["E"]}
    return out


def survival(r4: dict, r2: dict, F: float | None) -> dict:
    """SCOPE Sec. 5 PROPOSED rule: above zero at 3 sigma one-sided in the 10-40 GeV sum, keeps at least a
    fraction F of fig6-ours' amplitude in that band, and the A5 pieces at the band's latitude are spherical (p >= 0.05)."""
    if F is None:
        return {"status": "not applied", "reason": "decided 29 Oct 2026 (the scope note): no survival threshold F; the "
                                                   "readings R1-R4 are reported as they are, with no survives / does not verdict"}
    p3 = 0.00135
    out = {"status": "evaluated", "F": F, "bands": {}}
    for t, b in r4.items():
        res = b["p_sum_le_0"]
        resolved = res > 0 or b["p_sum_le_0_resolution"] <= p3
        c1 = bool(res <= p3 and resolved)
        c2 = bool(b["ratio_to_fig6_ours"]["median"] >= F)
        row = r2["rows"][BAND_ROW[t]]
        c3 = bool(row["p"] >= 0.05)
        out["bands"][t] = {"band": b["band"], "above_zero_3sigma": c1, "keeps_fraction_F": c2,
                           "spherical_at_row": c3, "row": row["name"],
                           "survives": bool(c1 and c2 and c3),
                           "note": None if resolved else "P(sum<=0) = 0 but the sample count cannot resolve 3 sigma"}
    return out


# ----------------------------------------------------------------------------- report / summary

def cmd_report(a) -> int:
    import a5b_shape as a5b
    combo = a.combo
    if a.runs is None:
        import rpaths
        a.runs = rpaths.CACHE
    runs, ntau = a.runs, n_tau_table(a.logs or a.runs / "_logs")
    g = check_gates(combo, runs, ntau)
    if not g["pass"]:
        print(f"S3D {combo}: gates NOT passed, no result is read. G0, G1 and G2 must all pass (SCOPE Sec. 4).")
        for p in gate_problems(g):
            print("  " + p)
        return 2
    F = confirmed_F(a.scope)
    w4, w5 = a5b.psi_weights("A4"), a5b.psi_weights("A5")
    a4, a5 = runs / run_name(combo, "psi", "data"), runs / run_name(combo, "lonlat", "data")
    absb = runs / run_name(combo, "absb", "data")
    r1, r2 = reading_r1(absb), reading_r2(a4, a5, w4, w5)
    r4 = reading_r4(absb, runs / FIG6_A1_RUN)
    r3 = reading_r3({"single": runs / COMBOS[combo]["base"], "absb": absb, "psi": a4, "lonlat": a5}, draws=a.draws)
    res = {"combination": combo, "foreground": COMBOS[combo]["fg"], "bubble_set": COMBOS[combo]["bubbles"],
           "base_run": COMBOS[combo]["base"],
           "runs": {s: run_name(combo, s, "data") for s in all_splits_of(combo)},
           "gates": {"G0": {"pass": g["G0"]["pass"], "run": g["G0"]["run"], "min_N_tau": g["G0"]["min_N_tau"]},
                     "G1": {s: {"pass": x["pass"], "run": x["run"], "min_N_tau": x["min_N_tau"]} for s, x in g["G1"].items()},
                     "G2": {s: {"pass": x["pass"], "run": x["run"], "min_N_tau": x["min_N_tau"]} for s, x in g["G2"].items()}},
           "R1": {**r1, "fig6_ours_reference": {k: FIG6_REF[k] for k in ("R1_20_40_over_10_20", "R1_40_60_over_10_20", "source")}},
           "R2": {**r2, "fig6_ours_reference": {"chi2": FIG6_REF["R2_chi2"], "dof": FIG6_REF["R2_dof"], "source": FIG6_REF["source"]}},
           "R3": {**r3, "fig6_ours_reference": {"p_offset": FIG6_REF["R3_p_offset"], "p_no_offset": FIG6_REF["R3_p_no_offset"],
                                                "source": FIG6_REF["source"]}},
           "R4": r4, "survival": survival(r4, r2, F),
           "caveats": CAVEATS["all"] + CAVEATS[combo],
           "statistic_note": ("chains cleaned with a5b_shape.load_clean, 10-40 GeV = k04-k06, ratios from the same posterior "
                              "sample (joint) unless marked indep; 2 Delta lnL is a diagnostic only; the fig6-ours R1 reference "
                              "is quoted as in the scope note and is the independent-percentile convention of the original A1 report")}
    out = a.out_dir / f"{OUT_PREFIX}{combo}.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"S3D {combo}: gates passed, wrote {out}")
    print(f"  R1 joint {r1['joint']}  consistent with one rho^2: {r1['consistent_with_one_rho2_normalisation']}")
    print(f"  R2 chi2 {r2['total']['chi2']:.1f}/{r2['total']['dof']} p {r2['total']['p']:.2g}")
    print(f"  survival: {res['survival']['status']}" + ("" if F is not None else f" ({res['survival']['reason']})"))
    return 0


def fmt3(v, nd=3):
    return f"{v[1]:.{nd}f} [{v[0]:.{nd}f}, {v[2]:.{nd}f}]"


def cmd_summary(a) -> int:
    reps = {}
    for c in COMBOS:
        p = a.out_dir / f"{OUT_PREFIX}{c}.json"
        if p.exists():
            reps[c] = json.loads(p.read_text())
    lines = ["# S3D summary: does a spherical halo survive at some latitude with their bubbles, on 3D foregrounds?", "",
             "Statistical only, template-level, rho^2 halo split. 10-40 GeV = k04-k06. Ratios joint unless marked. "
             "fig6-ours first (the scope note Sec. 5). Combinations without a report (gates not passed or not run): "
             + (", ".join(c for c in COMBOS if c not in reps) or "none") + ".", "",
             "| combination | band | 10-40 GeV sum | P(sum <= 0) | ratio to fig6-ours | peak bin (GeV) | "
             "R1 ratio to 10-20 | A5 row p | survives |", "|---|---|---|---|---|---|---|---|---|"]
    first = next(iter(reps.values()), None)
    if first:
        ref = first["R4"]
        for t in A1_TAGS:
            r = "" if t == "b00_20" else FIG6_REF["R1_20_40_over_10_20" if t == "b20_40" else "R1_40_60_over_10_20"]
            lines.append(f"| fig6-ours | {BAND_NAME[t]} | {fmt3(ref[t]['fig6_ours_sum_10_40'])} | | 1 | | "
                         + (fmt3(r, 2) + " (SCOPE)" if r else "1") + " | | |")
    for c, r in reps.items():
        sv = r["survival"]
        for t in A1_TAGS:
            b = r["R4"][t]
            rr = "1" if t == "b00_20" else fmt3(r["R1"]["joint"]["20_40_over_10_20" if t == "b20_40" else "40_60_over_10_20"], 2)
            row = r["R2"]["rows"][BAND_ROW[t]]
            if sv["status"] == "evaluated":
                v = "yes" if sv["bands"][t]["survives"] else "no"
            else:
                v = "not applied"
            pz = b["p_sum_le_0"]
            lines.append(f"| {c.upper()} | {b['band']} | {fmt3(b['sum_10_40'])} | "
                         f"{'< ' + format(b['p_sum_le_0_resolution'], '.1g') if pz == 0 else format(pz, '.2g')} | "
                         f"{b['ratio_to_fig6_ours']['median']:.2f} | {b['peak_bin']} ({b['peak_E_GeV']:.1f}) | {rr} | "
                         f"{row['p']:.2g} | {v} |")
    lines += ["", "| combination | foreground | bubble set | R2 chi2/dof (total cov), spherical if p >= 0.05 | "
              "R3 p (offset / no offset), single-halo fit |", "|---|---|---|---|---|",
              f"| fig6-ours | fig6 (2D) | ours | {FIG6_REF['R2_chi2']}/{FIG6_REF['R2_dof']} (SCOPE) | "
              f"{FIG6_REF['R3_p_offset']} / {FIG6_REF['R3_p_no_offset']} (SCOPE) |"]
    for c, r in reps.items():
        s = r["R3"]["fits"]["single"] if r["R3"]["status"] == "computed" else None
        r3 = f"{s['p_offset']['p']:.2f} / {s['p_no_offset']['p']:.2f}" if s else r["R3"]["reason"]
        lines.append(f"| {c.upper()} | {r['foreground']} | {r['bubble_set']} | {r['R2']['total']['chi2']:.1f}/{r['R2']['total']['dof']} "
                     f"(p {r['R2']['total']['p']:.2g}) | {r3} |")
    lines += ["", "Caveats carried with every number: " + "; ".join(CAVEATS["all"]) + ". "
              "3D: the v57 validation (D2) has not passed. Cholis set: their best-fit edges not reproduced with their method (C1 on our setup +292 vs their -572; C2D in their setup, 3 Nov 2026, outline E vs Su2010 +156/+212 vs their -444/-572). "
              "S3: geometry re-fitted on our data at 0.125 deg, not their setup.", ""]
    out = a.out_dir / "S3D_summary.md"
    out.write_text("\n".join(lines))
    print("wrote", out)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path.cwd(), help="mini repo root for plan, write, gates (default cwd)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("plan", "write", "gates"):
        p = sub.add_parser(n)
        p.add_argument("--combos", nargs="*", choices=list(COMBOS))
    r = sub.add_parser("report")
    r.add_argument("--combo", required=True, choices=list(COMBOS))
    r.add_argument("--runs", type=Path, default=None, help="chain cache (default r2cache, as rpaths.CACHE)")
    r.add_argument("--logs", type=Path, default=None, help="cached job logs, for N/tau (default <runs>/_logs)")
    r.add_argument("--scope", type=Path, default=SCOPE)
    r.add_argument("--out-dir", type=Path, default=HERE)
    r.add_argument("--draws", type=int, default=200, help="posterior draws for the ring-profile model-implied p")
    s = sub.add_parser("summary")
    s.add_argument("--out-dir", type=Path, default=HERE)
    a = ap.parse_args(argv)
    return {"plan": cmd_plan, "write": cmd_write, "gates": cmd_gates, "report": cmd_report, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
