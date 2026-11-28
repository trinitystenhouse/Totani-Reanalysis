#!/usr/bin/env python3
r"""
D-A8: configs, manifest, seeds and staging lists for the Cholis, Hu & Zhong (2026) components on
each GALPROP v57 3D foreground (the scope note, the scope note D3).

Every config is written from MODELS below, so Stage 2 is one edit: fill in the STAGE 2 rows once D3
has produced the 3D templates. Fits are the A8 fits with the 2012 foreground templates swapped for a
model's (roles gas, ics, and for fit (i) the bubble templates fb_pos and fb_neg re-extracted against
that model). iso, ps, loopA, loopB, the halo and their three components are unchanged.

  variant i    a model's foregrounds + their components, our (re-extracted) fb templates kept
  variant ii   a model's foregrounds, fb templates replaced by their components
  variant iii  (ii) with the A5 six-piece split halo

Runs (scope Sec. 3, models and order as amended 26 Oct 2026), gate first:
r2_cholis3d_asimov_{ii,iii} (SA50 with the R12 3D ISRF, k04-k06), then r2_cholis3d_ii_<model>
(k03-k07) for each model in priority order (TIERS), r2_cholis3d_i_sa50_r12 (k03-k07),
r2_cholis3d_iii_sa50_r12 (k00-k12). All ten models: 74 tasks. `--tier 1` stages the headline
tier with the gate, (i) and (iii) (6 + 15 + 5 + 13 = 39 tasks), `--tier 2` or `--tier 3` only that
tier's (ii) runs (15 or 20 tasks).

Stage 1 regression (scope Sec. 4, fixed 2026-10-22): with the 2012 baseline as the model
(row base2012) the generated (i), (ii), (iii) data configs equal the A8 configs
r2_cholis_{i,ii,iii}_data.json except name and output directory. `_comment` is documentation, never
read by run_mcmc_from_config.py, so it is reported but not compared.

Subcommands
  configs   write the configs for --models (refuses a model whose STAGE 2 row is not filled in)
  manifest  write jobs/r2_manifest_DA8.tsv (gate tasks first)
  seeds     write the init seed directories for the 3D models
  md5lists  write jobs/r2_DA8_templates.md5 (3D templates, from the table) and jobs/r2_DA8_staged.md5
  regress   the Stage 1 regression: base2012 configs against the A8 configs

Paths: --root is the mini repo (cluster_run_tree layout). It defaults to the repo holding
this file when that has the A8 seeds (on the cluster), otherwise to the local staging mirror.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "common"))  # shared code
import a8_cholis_templates as a8  # noqa: E402

MIRROR = Path(os.environ.get("HALO_LOCAL_DATA") or REPO.parent / "local_data") / "cluster_run_tree"
CFG_REL = Path("Totani_reanalysis/mcmc/configs")
GSYS_REL = Path("Totani_reanalysis/mcmc/global_systematics")
TPL_REL = Path("fermi_data/totani/processed/templates")
MOCK_REL = Path("fermi_data/totani/processed/mock_r2")
MANIFEST_REL = Path("jobs/r2_manifest_DA8.tsv")
TPL_MD5_REL = Path("jobs/r2_DA8_templates.md5")
MOCK_MD5_REL = Path("jobs/r2_DA8_mock.md5")
STAGED_MD5_REL = Path("jobs/r2_DA8_staged.md5")

HALO = a8.HALO
A5_LABELS = a8.A5_LABELS
CHOLIS = a8.PSF_LABELS
ROLES = ("gas", "ics", "fb_pos", "fb_neg")
A8_ROLE_LABELS = {"gas": "gas_psf", "ics": "ics_psf", "fb_pos": "fb_pos", "fb_neg": "fb_neg"}

# =================================================================================== MODEL TABLE
# One row per foreground model. Roles: the template label (mu_<label>_counts.fits in
# fermi_data/totani/processed/templates) that replaces gas_psf, ics_psf, fb_pos, fb_neg.
#   own_fit_seed  per-bin f_ml of the model's own fit (no Cholis components), for seeds and the mock
#   own_fit_run   the model's own pixelwise fit (chains, loglike_ml), for the report
#   seed_dirs     None: written by `seeds` as r2_cholis3d_seed_<variant>_<model>
#   templates     {label: md5} of every model-specific template, checked before submission
# Paths are relative to --root.
def _stage2(galdef: str) -> dict:
    """A STAGE 2 row: filled in once D3 has built and checked this model's templates."""
    return {"stage": 2, "galdef": galdef, "gas": None, "ics": None, "fb_pos": None, "fb_neg": None,
            "own_fit_seed": None, "own_fit_run": None, "seed_dirs": None, "templates": {}}


MODELS = {
    # Stage 1 stand-in: the 2012 baseline (SL_Z6_R30_T150_C2, the fig6 templates). With it every
    # config must equal A8's (scope Sec. 4). Not run on the cluster.
    "base2012": {
        "stage": 1,
        "galdef": "2012 baseline SL_Z6_R30_T150_C2 (fig6 templates)",
        "gas": "gas_psf", "ics": "ics_psf", "fb_pos": "fb_pos", "fb_neg": "fb_neg",
        "own_fit_seed": "Totani_reanalysis/mcmc/global_systematics/r2_fig6_seed",
        "own_fit_run": "pixelwise_mcmc/pixelwise_mcmc_results_fig6",
        "seed_dirs": {"i": "r2_cholis_seed_i", "ii": "r2_cholis_seed_ii", "iii": "r2_cholis_seed_iii"},
        "templates": {},
    },
    # ============================== STAGE 2: fill in once D3 has built the templates ==============
    # Label rules (checked by validate_model): gas and ics labels end in _psf and contain none of
    # nfw, fb, loop, cholis. fb_pos contains "fb_pos", fb_neg contains "fb_neg" (negative_keys
    # matches the substring "fb_neg", and the fitter rescales any label containing "fb", as for the
    # 2012 fb templates). Record the md5 of every mu_<label>_counts.fits as built on the cluster.
    # 2D standard ISRF (ISRF/Standard/Standard.dat), as the published galdefs: the ISRF control.
    "sa0": _stage2("galdef_56_3Dgas_0_arms_final_nf (standard 2D ISRF)"),
    "sa50": _stage2("galdef_56_3Dgas_50_arms_final_nf (standard 2D ISRF)"),
    "sa100": _stage2("galdef_56_3Dgas_100_arms_final_nf (standard 2D ISRF)"),
    "sa50std": _stage2("galdef_56_3Dgas_50_arms_std_final_nf (2D ring gas, same propagation, standard 2D ISRF)"),
    # 3D ISRF of Porter et al. 2017: R12 (Robitaille et al. 2012 stellar model) and F98
    # (Freudenreich 1998), each with the DL07 PAHISMMix dust (archive galprop_3d_isrf_2017.tar.gz).
    "sa50_r12": _stage2("galdef_56_3Dgas_50_arms_final_nf with the R12 3D ISRF (Porter et al. 2017)"),
    "sa50_f98": _stage2("galdef_56_3Dgas_50_arms_final_nf with the F98 3D ISRF (Porter et al. 2017)"),
    "sa0_r12": _stage2("galdef_56_3Dgas_0_arms_final_nf with the R12 3D ISRF (Porter et al. 2017)"),
    "sa100_r12": _stage2("galdef_56_3Dgas_100_arms_final_nf with the R12 3D ISRF (Porter et al. 2017)"),
    "sa0_f98": _stage2("galdef_56_3Dgas_0_arms_final_nf with the F98 3D ISRF (Porter et al. 2017)"),
    "sa100_f98": _stage2("galdef_56_3Dgas_100_arms_final_nf with the F98 3D ISRF (Porter et al. 2017)"),
    # ============================== end of STAGE 2 ===============================================
}
# Priority order: the headline SA50 with the R12 3D ISRF, then SA50 with F98
# (how much the choice of radiation field matters), then SA0 with R12 (also the Porter et al. 2017
# Fig. 8 check). Then the rest of the grid, then the standard-ISRF runs as the ISRF control.
# Manifests list tasks in this order, and --models picks a tier.
TIERS = {
    1: ("sa50_r12", "sa50_f98", "sa0_r12"),
    2: ("sa100_r12", "sa0_f98", "sa100_f98"),
    3: ("sa50", "sa0", "sa100", "sa50std"),
}
MODELS_3D = tuple(m for t in sorted(TIERS) for m in TIERS[t])

# STAGE 2 rows are filled from d3_models.json, which d3_pipeline.py `register` writes once a model's
# templates are built (labels, md5s, own-fit paths). Nothing is filled by hand.
REGISTRY_JSON = HERE / "d3_models.json"


def load_registered(models: dict, path: Path = REGISTRY_JSON) -> dict:
    if not path.exists():
        return models
    for name, row in json.loads(path.read_text()).items():
        if name not in models or models[name]["stage"] != 2:
            raise ValueError(f"{path.name}: {name} is not a STAGE 2 model of da8_configs.MODELS")
        models[name].update({k: row[k] for k in (*ROLES, "templates", "own_fit_seed", "own_fit_run")})
    return models


load_registered(MODELS)
GATE_MODEL = "sa50_r12"
SPLIT_MODEL = "sa50_r12"
GATE_BINS = (4, 5, 6)
II_BINS = tuple(range(3, 8))
III_BINS = tuple(range(13))

VARIANT_TEXT = {
    "i": "their three components (Flat Bubbles edges E, Inner Bubbles, Cocoons) added, the bubble "
         "templates fb_pos/fb_neg re-extracted against this model kept",
    "ii": "fb_pos/fb_neg replaced by their three components (Flat Bubbles edges E, Inner Bubbles, Cocoons)",
    "iii": "A5 six-piece |b| x |l| split of the rho2 halo, fb_pos/fb_neg replaced by their three components",
}


# ----------------------------------------------------------------------------- model table

class Stage2Missing(ValueError):
    """A model row still has STAGE 2 placeholders."""


def validate_model(name: str, models: dict | None = None) -> dict:
    models = MODELS if models is None else models
    if name not in models:
        raise KeyError(f"unknown model {name}, known: {', '.join(models)}")
    row = models[name]
    missing = [k for k in (*ROLES, "own_fit_seed", "own_fit_run") if row.get(k) is None]
    if missing:
        raise Stage2Missing(f"model {name}: STAGE 2 fields not filled in: {', '.join(missing)} "
                            "(da8_configs.py MODELS)")
    for role in ("gas", "ics"):
        lab = row[role].lower()
        bad = [s for s in ("nfw", "fb", "loop", "cholis") if s in lab]
        if bad or not lab.endswith("_psf") or lab in ("iso", "isotropic", "ps"):
            raise ValueError(f"model {name}: {role} label {row[role]!r} breaks the label rules ({bad or 'suffix'})")
    if "fb_pos" not in row["fb_pos"].lower() or "fb_neg" in row["fb_pos"].lower() or "nfw" in row["fb_pos"].lower():
        raise ValueError(f"model {name}: fb_pos label {row['fb_pos']!r} must contain fb_pos (and not fb_neg, nfw)")
    if "fb_neg" not in row["fb_neg"].lower() or "nfw" in row["fb_neg"].lower():
        raise ValueError(f"model {name}: fb_neg label {row['fb_neg']!r} must contain fb_neg (and not nfw)")
    labs = [row[r] for r in ROLES]
    if len(set(labs)) != len(labs):
        raise ValueError(f"model {name}: role labels must differ: {labs}")
    if row["stage"] == 2:
        for r in ROLES:
            if row[r] not in row["templates"]:
                raise ValueError(f"model {name}: no md5 recorded for template {row[r]}")
    return row


def role_map(name: str, models: dict | None = None) -> dict:
    """2012 label -> this model's label, for the four roles."""
    models = MODELS if models is None else models
    row = validate_model(name, models)
    return {A8_ROLE_LABELS[r]: row[r] for r in ROLES}


# ----------------------------------------------------------------------------- configs

def run_name(variant: str, model: str, kind: str) -> str:
    if kind == "asimov":
        return f"r2_cholis3d_asimov_{variant}" + ("" if model == GATE_MODEL else f"_{model}")
    return f"r2_cholis3d_{variant}_{model}"


def mock_rel(model: str) -> Path:
    return MOCK_REL / f"asimov_cholis3d_ii_{model}_counts.fits"


def seed_dir(variant: str, model: str, models: dict | None = None) -> str:
    models = MODELS if models is None else models
    sd = models[model].get("seed_dirs")
    return sd[variant] if sd else f"r2_cholis3d_seed_{variant}_{model}"


def labels_for(variant: str, model: str, models: dict | None = None) -> list[str]:
    models = MODELS if models is None else models
    row = validate_model(model, models)
    fg = [row["gas"], "iso", "ps", "loopA_psf", "loopB_psf", row["ics"]]
    if variant == "i":
        return fg + [HALO, row["fb_pos"], row["fb_neg"]] + CHOLIS
    if variant == "ii":
        return fg + [HALO] + CHOLIS
    if variant == "iii":
        return fg + A5_LABELS + CHOLIS
    raise ValueError(variant)


def make_config(variant: str, model: str, kind: str = "data", models: dict | None = None) -> dict:
    models = MODELS if models is None else models
    row = validate_model(model, models)
    run = run_name(variant, model, kind)
    what = "data" if kind == "data" else f"Asimov gate mock, model {model} (ii) at the fig6 halo truth"
    cfg = {
        "_comment": (f"test D-A8 ({what}): published pixelwise fig6 setup with the {model} foreground "
                     f"templates ({row['galdef']}), {VARIANT_TEXT[variant]}. Each of their components has a "
                     "free non-negative coefficient per bin. See robustness/galprop_3d/the scope note."),
        "base_config": "base_pixelwise.json",
        "name": f"pixelwise_{run}",
        "mcmc_dir": f"../pixelwise_r2/{run}",
        "init_from_dir": f"../global_systematics/{seed_dir(variant, model, models)}",
        "ext_mask": "../../../fermi_data/totani/processed/templates/mask_sources_combined_edep.fits",
        "include_disk": False,
        "disk_cut": 10.0,
        "roi_lat": 60.0,
        "negative_keys": ["nfw", "fb_neg"],
        "energy_bin_workers": 1,
        "mcmc_workers": 1,
        "progress": False,
        "labels": labels_for(variant, model, models),
    }
    if kind == "asimov":
        cfg["counts"] = f"../../../{mock_rel(model).as_posix()}"
    return cfg


def plan(models_ii=MODELS_3D, split_model=SPLIT_MODEL, gate_model=GATE_MODEL, headline=True):
    """(config stem, bin, run) rows, gate tasks first (scope Sec. 3). headline=False leaves out the
    gate, (i) and (iii), for staging a later tier of (ii) runs on its own."""
    rows = []
    if headline:
        for variant in ("ii", "iii"):
            run = run_name(variant, gate_model, "asimov")
            rows += [(run, k, run) for k in GATE_BINS]
    for m in models_ii:
        run = run_name("ii", m, "data")
        rows += [(run, k, run) for k in II_BINS]
    if headline:
        run = run_name("i", split_model, "data")
        rows += [(run, k, run) for k in II_BINS]
        run = run_name("iii", split_model, "data")
        rows += [(run, k, run) for k in III_BINS]
    return rows


def config_specs(models_ii=MODELS_3D, split_model=SPLIT_MODEL, gate_model=GATE_MODEL, headline=True):
    """(variant, model, kind) for every config the plan needs."""
    specs = [("ii", gate_model, "asimov"), ("iii", gate_model, "asimov")] if headline else []
    specs += [("ii", m, "data") for m in models_ii]
    if headline:
        specs += [("i", split_model, "data"), ("iii", split_model, "data")]
    return list(dict.fromkeys(specs))


def write_json(path: Path, cfg: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2) + "\n")


def write_configs(root: Path, specs, models: dict | None = None) -> list[Path]:
    models = MODELS if models is None else models
    out = []
    for variant, model, kind in specs:
        p = root / CFG_REL / f"{run_name(variant, model, kind)}.json"
        write_json(p, make_config(variant, model, kind, models))
        out.append(p)
    return out


def write_manifest(root: Path, rows, path: Path | None = None) -> Path:
    path = path or root / MANIFEST_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    n_gate = len(GATE_BINS) * 2
    if rows and "asimov" in rows[0][2]:
        gate_txt = (f"Tasks 1-{n_gate} are the Asimov GATE ((ii) then (iii), {GATE_MODEL}, k04-k06, scope Sec. 4): "
                    "no data result is read until they pass")
    else:
        gate_txt = f"no gate tasks here: read nothing until the {GATE_MODEL} gate has passed"
    lines = [f"# config\tbin\trun   (D-A8: Cholis, Hu & Zhong 2026 components on GALPROP v57 3D foregrounds, "
             f"robustness/galprop_3d/the scope note. {gate_txt})"]
    lines += [f"{(CFG_REL / (stem + '.json')).as_posix()}\t{k}\t{run}" for stem, k, run in rows]
    path.write_text("\n".join(lines) + "\n")
    return path


# ----------------------------------------------------------------------------- seeds

def _fml(dirpath: Path, k: int):
    """labels -> f_ml of a per-bin result or seed file (f_ml only, never chain means)."""
    for f in (dirpath / f"global_fit_k{k:02d}.npz", dirpath / f"mcmc_results_k{k:02d}.npz"):
        if f.exists():
            d = np.load(f, allow_pickle=True)
            return dict(zip([str(x) for x in d["labels"]], np.asarray(d["f_ml"], float)))
    return None


def seed_rows_3d(variant: str, model: str, k: int, root: Path, a8_runs: Path, models: dict | None = None):
    """Labels (exactly the config's) and init values for one bin, with the source of each value.
    Order of preference: their components and the split-halo pieces from the A8 data fit of the same
    variant, every other label from the model's own fit, otherwise A8's seed (fig6 f_ml, or the A5
    seed, with their components at 1.0) under the role-renamed label."""
    models = MODELS if models is None else models
    rmap = role_map(model, models)
    base_labels, base_f = a8.seed_rows(variant, k, root / GSYS_REL / "r2_fig6_seed",
                                       root / GSYS_REL / "r2_lonlat_seed_fig6")
    vals = {rmap.get(l, l): (float(v), "a8_seed") for l, v in zip(base_labels, base_f)}
    own = _fml(root / models[model]["own_fit_seed"], k)
    a8fit = _fml(a8_runs / f"r2_cholis_{variant}_data", k)
    labels = labels_for(variant, model, models)
    for lab in labels:
        from_a8 = lab in CHOLIS or lab.startswith("nfw_rho2split_")
        if from_a8 and a8fit and lab in a8fit:
            vals[lab] = (a8fit[lab], f"a8_data r2_cholis_{variant}_data")
        elif not from_a8 and own and lab in own:
            vals[lab] = (own[lab], "own_fit")
    missing = [l for l in labels if l not in vals]
    if missing:
        raise ValueError(f"no seed value for {missing} (model {model}, variant {variant}, k{k:02d})")
    return labels, np.array([vals[l][0] for l in labels]), {l: vals[l][1] for l in labels}


def write_seeds(root: Path, model: str, variants, a8_runs: Path, models: dict | None = None) -> list[Path]:
    models = MODELS if models is None else models
    out = []
    for variant in variants:
        d = root / GSYS_REL / seed_dir(variant, model, models)
        d.mkdir(parents=True, exist_ok=True)
        prov = {}
        for k in range(13):
            labels, f, src = seed_rows_3d(variant, model, k, root, a8_runs, models)
            np.savez(d / f"mcmc_results_k{k:02d}.npz", labels=np.array(labels, dtype=object), f_ml=f)
            prov[f"k{k:02d}"] = src
        (d / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
        out.append(d)
    return out


# ----------------------------------------------------------------------------- md5 lists

def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_template_md5(root: Path, models_used, models: dict | None = None) -> Path:
    models = MODELS if models is None else models
    lines = []
    for m in models_used:
        for lab, h in sorted(models[m]["templates"].items()):
            lines.append(f"{h}  {(TPL_REL / f'mu_{lab}_counts.fits').as_posix()}")
    p = root / TPL_MD5_REL
    p.write_text("\n".join(lines) + ("\n" if lines else ""))
    return p


# Paths in the cluster staging mirror, which keeps the old cluster layout (robustness_r2/).
STAGED_CODE = ("Totani_reanalysis/robustness_r2/da8_configs.py", "Totani_reanalysis/robustness_r2/da8_mock.py",
               "Totani_reanalysis/robustness_r2/da8_report.py", "Totani_reanalysis/robustness_r2/a8_cholis_templates.py",
               "jobs/submit_r2_DA8.sh", "jobs/build_mock_DA8.qsub", "stage_DA8_to_cluster.sh")


def write_staged_md5(root: Path, specs, rows, models: dict | None = None) -> Path:
    models = MODELS if models is None else models
    files = [Path(p) for p in STAGED_CODE]
    files += [CFG_REL / f"{run_name(v, m, kd)}.json" for v, m, kd in specs]
    files += [MANIFEST_REL, TPL_MD5_REL]
    for v, m, _ in specs:
        d = GSYS_REL / seed_dir(v, m, models)
        files += sorted(p.relative_to(root) for p in (root / d).glob("*") if p.is_file())
    files = list(dict.fromkeys(files))
    p = root / STAGED_MD5_REL
    p.write_text("".join(f"{md5(root / f)}  {f.as_posix()}\n" for f in files))
    return p


# ----------------------------------------------------------------------------- Stage 1 regression

def compare(cfg: dict, ref: dict, ignore=("name", "mcmc_dir")) -> dict:
    keys = sorted(set(cfg) | set(ref))
    diff = [k for k in keys if cfg.get(k, "<absent>") != ref.get(k, "<absent>")]
    return {"differ": diff, "unexpected": [k for k in diff if k not in (*ignore, "_comment")]}


def regress(a8_root: Path, models: dict | None = None) -> dict:
    """Scope Sec. 4: base2012 configs equal r2_cholis_{i,ii,iii}_data.json except name, mcmc_dir."""
    models = MODELS if models is None else models
    out, ok = {}, True
    with tempfile.TemporaryDirectory() as tmp:
        for variant in ("i", "ii", "iii"):
            p = write_configs(Path(tmp), [(variant, "base2012", "data")], models)[0]
            cfg = json.loads(p.read_text())
            ref = json.loads((a8_root / CFG_REL / f"r2_cholis_{variant}_data.json").read_text())
            c = compare(cfg, ref)
            out[variant] = c
            ok &= not c["unexpected"]
    out["pass"] = bool(ok)
    return out


# ----------------------------------------------------------------------------- main

def default_root() -> Path:
    return REPO if (REPO / GSYS_REL / "r2_fig6_seed").exists() else MIRROR


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=None, help="mini repo root (default: see docstring)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("configs")
    p.add_argument("--tier", type=int, choices=sorted(TIERS), default=None,
                   help="one priority tier (overrides --models); tier 1 includes the gate, (i) and (iii)")
    p.add_argument("--models", default=",".join(MODELS_3D), help="models for the (ii) runs")
    p = sub.add_parser("manifest")
    p.add_argument("--tier", type=int, choices=sorted(TIERS), default=None,
                   help="one priority tier (overrides --models); tier 1 includes the gate, (i) and (iii)")
    p.add_argument("--models", default=",".join(MODELS_3D))
    p = sub.add_parser("seeds")
    p.add_argument("--tier", type=int, choices=sorted(TIERS), default=None,
                   help="one priority tier (overrides --models); tier 1 includes the gate, (i) and (iii)")
    p.add_argument("--models", default=",".join(MODELS_3D))
    p.add_argument("--a8-runs", type=Path, default=a8.RUNS, help="A8 data fits (r2_cholis_*_data)")
    p = sub.add_parser("md5lists")
    p.add_argument("--tier", type=int, choices=sorted(TIERS), default=None,
                   help="one priority tier (overrides --models); tier 1 includes the gate, (i) and (iii)")
    p.add_argument("--models", default=",".join(MODELS_3D))
    p = sub.add_parser("regress")
    p.add_argument("--a8-root", type=Path, default=None, help="where the A8 configs are (default --root)")
    a = ap.parse_args(argv)
    root = a.root or default_root()

    if a.cmd == "regress":
        r = regress(a.a8_root or root)
        for v in ("i", "ii", "iii"):
            print(f"  ({v}) base2012 vs r2_cholis_{v}_data: differ in {r[v]['differ']}, unexpected {r[v]['unexpected']}")
        print("Stage 1 regression:", "PASS" if r["pass"] else "FAIL")
        return 0 if r["pass"] else 1

    if a.tier is not None:
        models_ii, headline = TIERS[a.tier], a.tier == 1
    else:
        models_ii, headline = tuple(a.models.split(",")), True
    specs = config_specs(models_ii, headline=headline)
    try:
        for m in {s[1] for s in specs}:
            validate_model(m)
    except Stage2Missing as e:
        print(f"refused: {e}")
        return 3
    if a.cmd == "configs":
        for p in write_configs(root, specs):
            print("wrote", p.relative_to(root))
    elif a.cmd == "manifest":
        rows = plan(models_ii, headline=headline)
        p = write_manifest(root, rows)
        print("wrote", p.relative_to(root), f"({len(rows)} tasks)")
    elif a.cmd == "seeds":
        for m in models_ii:
            variants = ["ii"] + (["i", "iii"] if m == SPLIT_MODEL else [])
            for d in write_seeds(root, m, variants, a.a8_runs):
                print("wrote", d.relative_to(root))
    elif a.cmd == "md5lists":
        print("wrote", write_template_md5(root, sorted({s[1] for s in specs})).relative_to(root))
        print("wrote", write_staged_md5(root, specs, plan(models_ii, headline=headline)).relative_to(root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
