#!/usr/bin/env python3
r"""
D3: from GALPROP v57 3D sky maps to the fits, one model at a time, in priority order.

For each foreground model (da8_configs.MODELS, order da8_configs.TIERS):

  templates  convert the model's GALPROP v57 HEALPix maps to counts templates on the analysis grid
             (Totani_paper_check/make_templates/build_iem_grid_template.py --galprop-version 57,
             header- and unit-checked) and PSF-fold them (Totani_reanalysis/mcmc/psf_utils.py):
             mu_gas_v57_<m>_counts.fits, mu_ics_v57_<m>_counts.fits and their _psf versions
  bubbles    re-extract our Fermi-bubble templates against that model, Totani's Stage-2 procedure
             unchanged (systematics/rebuild_bubbles_per_variant.py run_variant, rho^2.5 background,
             fb_flat reused): mu_fb_pos_v57_<m>_counts.fits, mu_fb_neg_v57_<m>_counts.fits
  register   record the four labels and their md5s in galprop_3d/d3_models.json, which
             da8_configs.py reads, so the D-A8 (Cholis et al.) configs need no hand edit
  configs    our own fit on the model ("your version"): the published pixelwise fig6 setup with the
             gas, ICS and bubble templates swapped, r2_g3d_own_<m> (k00-k12), and the same without the
             halo, r2_g3d_nohalo_<m> (k03-k07, for 2 Delta lnL), with seeds from the fig6 f_ml
  manifest   jobs/r2_manifest_D3_t<tier>.tsv, models in priority order
  gate-mock  Asimov mock for the own-fit gate (scope the scope note D3 validation): the model's own-fit
             f_ml for every component except the halo, which is at the fig6 truth (0.35339 /
             0.39684 / 0.30031 at k04-k06, as the A8 and D-A8 gates), and its r2_g3d_asimov_<m>
             config (k04-k06)
  gate       pulls of that Asimov fit: halo within 1 sigma at k04-k06 (a8_cholis_templates.pulls)
  compare-bubbles  the bubble ladder against Totani (2025): our reproduction of his templates
             (the committed fb_pos/fb_neg), the same model through the grid converter (iem_sl_z6),
             the same model rerun in GALPROP v57 (base2012v57), then each 3D model. Mask overlap
             (intersection over union), area, latitude extent, and a figure

Template labels follow one rule (TAG = v57_<model>): gas_v57_<m>_psf, ics_v57_<m>_psf, fb_pos_v57_<m>,
fb_neg_v57_<m>. The bubble templates are not PSF-folded (as for every other bubble variant).

GALPROP output folders: runs/out/<GP_RUN[model]> on the cluster (galprop), written by
gp_prod.qsub from runs/prod_manifest.tsv (standard ISRF) and runs/prod_manifest_isrf.tsv (3D ISRF,
gp_prepare_isrf_runs.sh). Units, NSIDE and ORDERING must be read off gp_check_outputs.py for the first
real output and passed explicitly: nothing is assumed.

Usage (from Totani_reanalysis/, analysis venv):
    python3 robustness/galprop_3d/d3_pipeline.py templates --model sa50_r12 --gp-out <runs/out/...> \
        --units dnde --nside 128 --ordering RING --galdef <runs/galdef/galdef_57_...>
    python3 robustness/galprop_3d/d3_pipeline.py bubbles --model sa50_r12
    python3 robustness/galprop_3d/d3_pipeline.py register --model sa50_r12
    python3 robustness/galprop_3d/d3_pipeline.py configs --tier 1 --root <mini repo>
    python3 robustness/galprop_3d/d3_pipeline.py manifest --tier 1 --root <mini repo>
    python3 robustness/galprop_3d/d3_pipeline.py compare-bubbles
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "common"))
import a8_cholis_templates as a8  # noqa: E402
import da8_configs as dc  # noqa: E402

REAN = HERE.parents[1]
REPO = REAN.parent
SYST = REAN / "systematics"
MCMC = REAN / "mcmc"
CONVERTER = REPO / "Totani_paper_check" / "make_templates" / "build_iem_grid_template.py"
PSF = MCMC / "psf_utils.py"
TEMPLATES = REPO / dc.TPL_REL
COUNTS = REPO / "fermi_data/totani/processed/counts_ccube_1000to1000000.fits"
REGISTRY = dc.REGISTRY_JSON
OUT_JSON = HERE / "D3_bubbles_3d.json"
FIGDIR = HERE / "figures"

# GALPROP run (output folder) for each model. 3D-ISRF names as gp_prepare_isrf_runs.sh writes them.
GP_RUN = {
    "sa0": "3Dgas_0_arms_final_nf", "sa50": "3Dgas_50_arms_final_nf", "sa100": "3Dgas_100_arms_final_nf",
    "sa50std": "3Dgas_50_arms_std_final_nf",
    "sa50_r12": "3Dgas_50_arms_final_nf_R12", "sa50_f98": "3Dgas_50_arms_final_nf_F98",
    "sa0_r12": "3Dgas_0_arms_final_nf_R12", "sa100_r12": "3Dgas_100_arms_final_nf_R12",
    "sa0_f98": "3Dgas_0_arms_final_nf_F98", "sa100_f98": "3Dgas_100_arms_final_nf_F98",
    # Totani's headline model SL_Z6_R30_T150_C2 rerun in v57 (D2 v57 leg): bridges code version
    "base2012v57": "baseline2012",
}
# v57 HEALPix file-name prefixes (checked on the baseline2012 output on the cluster, 27 Oct 2026). Exactly one
# file per prefix must exist in the output folder.
PREFIX = {"pi0": "pi0_decay_healpix_57_", "bremss": "bremss_healpix_57_", "ics": "ics_isotropic_healpix_57_"}

FIG6_LABELS = ["gas_psf", "iso", "ps", "loopA_psf", "loopB_psf", "ics_psf", dc.HALO, "fb_pos", "fb_neg"]
OWN_BINS = tuple(range(13))
NOHALO_BINS = tuple(range(3, 8))
GATE_BINS = tuple(a8.TRUTH)


def tag(model: str) -> str:
    # build_iem_grid_template.py --galprop-version 57 requires 'v57' in the tag, so the 2012 (v54)
    # templates can never be overwritten
    return f"v57_{model}"


def labels_of(model: str) -> dict:
    t = tag(model)
    return {"gas": f"gas_{t}_psf", "ics": f"ics_{t}_psf", "fb_pos": f"fb_pos_{t}", "fb_neg": f"fb_neg_{t}"}


# ----------------------------------------------------------------------------- templates

def find_one(folder: Path, prefix: str) -> Path:
    c = sorted(p for p in folder.iterdir() if p.name.startswith(prefix) and p.name.endswith(".gz"))
    if len(c) != 1:
        raise SystemExit(f"expected one {prefix}* in {folder}, found {[p.name for p in c]}")
    return c[0]


def templates_cmds(model: str, gp_out: Path, units: str, nside: int, ordering: str, galdef: Path | None,
                   outdir: Path = TEMPLATES) -> list[list[str]]:
    t = tag(model)
    conv = [sys.executable, str(CONVERTER), "--galprop-version", "57", "--tag", t, "--outdir", str(outdir),
            "--pi0-file", str(find_one(gp_out, PREFIX["pi0"])),
            "--bremss-file", str(find_one(gp_out, PREFIX["bremss"])),
            "--ics-file", str(find_one(gp_out, PREFIX["ics"])),
            "--v57-units", units, "--expect-nside", str(nside), "--expect-ordering", ordering]
    if galdef:
        conv += ["--galdef", str(galdef)]
    cmds = [conv]
    for comp in ("gas", "ics"):
        src = outdir / f"mu_{comp}_{t}_counts.fits"
        cmds.append([sys.executable, str(PSF), "--in", str(src), "--counts", str(COUNTS),
                     "--out", str(outdir / f"mu_{comp}_{t}_psf_counts.fits")])
    return cmds


# ----------------------------------------------------------------------------- bubbles

def bubble_components(model: str) -> list[str]:
    rb = _rb()
    t = tag(model)
    return [f"gas_{t}", f"ics_{t}", "iso", "ps", "loopA", "loopB", rb.RHO25, "fb_flat"]


def _rb():
    sys.path.insert(0, str(SYST))
    import rebuild_bubbles_per_variant as rb
    return rb


# ----------------------------------------------------------------------------- register

def register(model: str, templates_dir: Path = TEMPLATES, registry: Path = REGISTRY) -> dict:
    labs = labels_of(model)
    md5s = {}
    for role, lab in labs.items():
        f = templates_dir / f"mu_{lab}_counts.fits"
        if not f.exists():
            raise SystemExit(f"{f.name} missing: run templates and bubbles for {model} first")
        md5s[lab] = dc.md5(f)
    reg = json.loads(registry.read_text()) if registry.exists() else {}
    reg[model] = {**labs, "templates": md5s,
                  "own_fit_seed": f"Totani_reanalysis/mcmc/pixelwise_r2/{run_name('own', model)}",
                  "own_fit_run": f"Totani_reanalysis/mcmc/pixelwise_r2/{run_name('own', model)}"}
    registry.write_text(json.dumps(reg, indent=1, sort_keys=True) + "\n")
    return reg[model]


# ----------------------------------------------------------------------------- own-fit configs

def run_name(kind: str, model: str) -> str:
    return f"r2_g3d_{kind}_{model}"


def own_labels(model: str, kind: str, models: dict | None = None) -> list[str]:
    rmap = dc.role_map(model, models)
    labs = [rmap.get(l, l) for l in FIG6_LABELS]
    return [l for l in labs if l != dc.HALO] if kind == "nohalo" else labs


def mock_rel(model: str) -> Path:
    return dc.MOCK_REL / f"asimov_g3d_own_{model}_counts.fits"


def make_config(model: str, kind: str, models: dict | None = None) -> dict:
    """The D-A8 (ii) config of the same model (identical fit settings: base_pixelwise.json, edep mask,
    full ROI, negative halo allowed) with our own components and labels."""
    models = dc.MODELS if models is None else models
    cfg = dc.make_config("ii", model, "asimov" if kind == "asimov" else "data", models)
    run = run_name(kind, model)
    row = models[model]
    what = {"own": "data, with the halo", "nohalo": "data, no halo (for 2 Delta lnL)",
            "asimov": "Asimov gate mock: own-fit f_ml, halo at the fig6 truth"}[kind]
    cfg.update({
        "_comment": (f"test D3 ({what}): published pixelwise fig6 setup with the {model} foreground templates "
                     f"({row['galdef']}) and our Fermi-bubble templates re-extracted against it "
                     "(Totani's Stage-2 procedure). See robustness/galprop_3d/the scope note and d3_pipeline.py."),
        "name": f"pixelwise_{run}",
        "mcmc_dir": f"../pixelwise_r2/{run}",
        "init_from_dir": f"../global_systematics/r2_g3d_seed_{'nohalo' if kind == 'nohalo' else 'own'}_{model}",
        "labels": own_labels(model, kind, models),
    })
    if kind == "asimov":
        cfg["counts"] = f"../../../{mock_rel(model).as_posix()}"
    else:
        cfg.pop("counts", None)
    return cfg


def write_seeds(root: Path, model: str, models: dict | None = None) -> list[Path]:
    """Per bin, the fig6 f_ml under this model's labels (gas, ICS and bubble roles renamed)."""
    out = []
    for kind in ("own", "nohalo"):
        d = root / dc.GSYS_REL / f"r2_g3d_seed_{kind}_{model}"
        d.mkdir(parents=True, exist_ok=True)
        rmap = dc.role_map(model, models)
        for k in range(13):
            fig6 = dc._fml(root / dc.GSYS_REL / "r2_fig6_seed", k)
            if fig6 is None:
                raise SystemExit(f"no r2_fig6_seed k{k:02d} under {root}")
            labs = own_labels(model, kind, models)
            inv = {rmap.get(l, l): l for l in FIG6_LABELS}
            f = [fig6[inv[l]] for l in labs]
            np.savez(d / f"mcmc_results_k{k:02d}.npz", labels=np.array(labs, dtype=object), f_ml=np.array(f, float))
        out.append(d)
    return out


def plan(models) -> list[tuple[str, int, str]]:
    rows = []
    for m in models:
        rows += [(run_name("own", m), k, run_name("own", m)) for k in OWN_BINS]
        rows += [(run_name("nohalo", m), k, run_name("nohalo", m)) for k in NOHALO_BINS]
    return rows


def gate_plan(models) -> list[tuple[str, int, str]]:
    return [(run_name("asimov", m), k, run_name("asimov", m)) for m in models for k in GATE_BINS]


def write_manifest(root: Path, rows, name: str, header: str) -> Path:
    p = root / "jobs" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    body = [f"{(dc.CFG_REL / (stem + '.json')).as_posix()}\t{k}\t{run}" for stem, k, run in rows]
    p.write_text("\n".join([f"# config\tbin\trun   ({header})"] + body) + "\n")
    return p


def mock_terms(model: str, root: Path, models: dict | None = None):
    """Per bin [(label, coefficient, source)]: own-fit f_ml, the halo at the fig6 f_ml (= TRUTH at
    k04-k06, asserted)."""
    models = dc.MODELS if models is None else models
    labs = own_labels(model, "own", models)
    own_dir = root / models[model]["own_fit_seed"]
    rows = []
    for k in range(13):
        own = dc._fml(own_dir, k)
        fig6 = dc._fml(root / dc.GSYS_REL / "r2_fig6_seed", k)
        if own is None and k in GATE_BINS:
            raise SystemExit(f"no own-fit result k{k:02d} in {own_dir}: run r2_g3d_own_{model} first")
        inv = {v: r for r, v in dc.role_map(model, models).items()}   # model label -> fig6 label
        terms = []
        for lab in labs:
            if lab == dc.HALO:
                terms.append((lab, fig6[lab], "fig6 f_ml (r2_fig6_seed)"))
            elif own is not None:
                terms.append((lab, own[lab], "own fit f_ml"))
            else:   # a plane the gate never fits: fig6 value of the same role, so the cube is complete
                terms.append((lab, fig6[inv.get(lab, lab)], "fig6 f_ml (own fit missing, plane not fitted by the gate)"))
        rows.append(terms)
    for k, t in a8.TRUTH.items():
        h = dict((l, v) for l, v, _ in rows[k])[dc.HALO]
        assert abs(h - t) < 5e-6, (k, h)
    return rows


# ----------------------------------------------------------------------------- bubble comparison

LADDER = [
    ("totani_repro", "our reproduction of Totani (2025) Sec. 3.1 (committed fb_pos/fb_neg)", ""),
    ("iem_sl_z6", "SL_Z6_R30_T150_C2 through the 2012-grid converter (v54, 2D)", "iem_sl_z6"),
    ("base2012v57", "SL_Z6_R30_T150_C2 rerun in GALPROP v57 (2D)", "v57_base2012v57"),
]


def mask_path(variant_dir: str, sign: str, work: Path | None = None) -> Path:
    work = work or (SYST / "bubble_reextraction")
    if variant_dir == "":
        return TEMPLATES / f"fb_{sign}_mask.fits"
    return work / variant_dir / f"fb_{sign}_mask.fits"


def mask_stats(m: np.ndarray, ref: np.ndarray, lat: np.ndarray, omega: np.ndarray) -> dict:
    inter, union = (m & ref).sum(), (m | ref).sum()
    n, s = m & (lat > 0), m & (lat < 0)
    return {"iou_vs_totani_repro": float(inter / union) if union else None,
            "area_sr": float(omega[m].sum()),
            "area_ratio_vs_totani_repro": float(omega[m].sum() / omega[ref].sum()) if ref.any() else None,
            "b_max_north_deg": float(lat[n].max()) if n.any() else None,
            "b_min_south_deg": float(lat[s].min()) if s.any() else None}


def grid(ref_file: Path):
    from astropy.io import fits
    from astropy.wcs import WCS
    hdr = fits.getheader(ref_file)
    w = WCS(hdr).celestial
    ny, nx = hdr["NAXIS2"], hdr["NAXIS1"]
    yy, xx = np.mgrid[0:ny, 0:nx]
    lon, lat = w.pixel_to_world_values(xx, yy)
    d = np.deg2rad(abs(hdr["CDELT1"])) * np.deg2rad(abs(hdr["CDELT2"]))
    omega = d * np.cos(np.deg2rad(lat))
    return np.where(lon > 180, lon - 360, lon), lat, omega


def compare_bubbles(models, work: Path | None = None, out_json: Path = OUT_JSON, fig: Path | None = None) -> dict:
    from astropy.io import fits
    ladder = LADDER + [(m, dc.MODELS[m]["galdef"], tag(m)) for m in models]
    ref = {s: fits.getdata(mask_path("", s, work)) > 0 for s in ("pos", "neg")}
    lon, lat, omega = grid(mask_path("", "pos", work))
    res = {"what": ("Fermi-bubble masks re-extracted with Totani's Stage-2 procedure against each foreground "
                    "model, compared with our reproduction of his templates (which reproduces his Sec. 3.1). "
                    "The 3D models also change the cosmic-ray sources and propagation, not only the gas and "
                    "radiation field, so the ladder separates converter, code version and model."),
           "rows": {}}
    masks = {}
    for key, desc, vdir in ladder:
        row = {"description": desc}
        for s in ("pos", "neg"):
            p = mask_path(vdir, s, work)
            if not p.exists():
                row[s] = {"missing": str(p)}
                continue
            m = fits.getdata(p) > 0
            masks[(key, s)] = m
            row[s] = mask_stats(m, ref[s], lat, omega)
        res["rows"][key] = row
    out_json.write_text(json.dumps(res, indent=1) + "\n")
    if fig is not None:
        _figure(masks, ref, lon, lat, [k for k, _, _ in ladder], fig)
    return res


def _figure(masks, ref, lon, lat, keys, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    have = [k for k in keys if (k, "pos") in masks]
    n = max(1, len(have))
    ncol = min(4, n)
    nrow = int(np.ceil(n / ncol))
    f, axs = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.4 * nrow), squeeze=False)
    ext = [lon.max(), lon.min(), lat.min(), lat.max()]
    for ax in axs.flat:
        ax.set_visible(False)
    for ax, k in zip(axs.flat, have):
        ax.set_visible(True)
        for s, col in (("pos", "C3"), ("neg", "C0")):
            ax.contour(masks[(k, s)].astype(float), levels=[0.5], colors=col, extent=ext, origin="lower", linewidths=1.0)
            ax.contour(ref[s].astype(float), levels=[0.5], colors="k", extent=ext, origin="lower", linewidths=0.6,
                       linestyles="--")
        ax.set_title(k, fontsize=9)
        ax.set_xlim(60, -60)
        ax.set_ylim(-60, 60)
        ax.set_xlabel("l [deg]")
        ax.set_ylabel("b [deg]")
    f.suptitle("Bubble masks (red: positive, blue: negative), dashed: reproduction of Totani (2025)", fontsize=9)
    f.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    f.savefig(path)
    f.savefig(path.with_suffix(".png"), dpi=130)
    plt.close(f)


# ----------------------------------------------------------------------------- main

def _models(a) -> tuple:
    if getattr(a, "tier", None) is not None:
        return dc.TIERS[a.tier]
    return tuple(a.models.split(",")) if getattr(a, "models", None) else dc.MODELS_3D


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=None, help="mini repo root for configs, seeds, manifests")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("templates")
    p.add_argument("--model", required=True, choices=sorted(GP_RUN))
    p.add_argument("--gp-out", type=Path, required=True, help="GALPROP output folder of this model")
    p.add_argument("--units", choices=("dnde", "e2dnde"), required=True)
    p.add_argument("--nside", type=int, required=True)
    p.add_argument("--ordering", choices=("RING", "NESTED"), required=True)
    p.add_argument("--galdef", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("bubbles")
    p.add_argument("--model", required=True, choices=sorted(GP_RUN))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--quick", action="store_true", help="short MCMC, for a first look only")
    p = sub.add_parser("register")
    p.add_argument("--model", required=True, choices=sorted(dc.MODELS_3D))
    for name in ("configs", "manifest", "gate-mock", "gate"):
        p = sub.add_parser(name)
        p.add_argument("--tier", type=int, choices=sorted(dc.TIERS), default=None)
        p.add_argument("--models", default=None)
        if name == "gate":
            p.add_argument("--runs", type=Path, default=a8.RUNS)
    p = sub.add_parser("compare-bubbles")
    p.add_argument("--models", default=",".join(dc.MODELS_3D))
    a = ap.parse_args(argv)
    root = a.root or dc.default_root()

    if a.cmd == "templates":
        for c in templates_cmds(a.model, a.gp_out, a.units, a.nside, a.ordering, a.galdef):
            print("$ " + " ".join(c))
            if not a.dry_run:
                subprocess.run(c, check=True)
        return 0
    if a.cmd == "bubbles":
        rb = _rb()
        steps = dict(nsteps=300000, nwalkers=64, burn=50000, thin=10)
        if a.quick:
            steps.update(nsteps=20000, burn=5000)
        rb.run_variant(tag(a.model), bubble_components(a.model), TEMPLATES, a.dry_run, **steps)
        return 0
    if a.cmd == "register":
        print(json.dumps(register(a.model), indent=1))
        return 0
    if a.cmd == "compare-bubbles":
        r = compare_bubbles(a.models.split(","), fig=FIGDIR / "D3_bubbles_ladder.pdf")
        for k, row in r["rows"].items():
            iou = {s: (row[s].get("iou_vs_totani_repro") if isinstance(row.get(s), dict) else None) for s in ("pos", "neg")}
            print(f"  {k:14s} IoU pos {iou['pos']}  neg {iou['neg']}")
        print("wrote", OUT_JSON)
        return 0

    models = _models(a)
    try:
        for m in models:
            dc.validate_model(m)
    except dc.Stage2Missing as e:
        print(f"refused: {e}  (run templates, bubbles and register for it first)")
        return 3
    if a.cmd == "configs":
        for m in models:
            for kind in ("own", "nohalo"):
                p = root / dc.CFG_REL / f"{run_name(kind, m)}.json"
                dc.write_json(p, make_config(m, kind))
                print("wrote", p.relative_to(root))
            for d in write_seeds(root, m):
                print("wrote", d.relative_to(root))
    elif a.cmd == "manifest":
        t = f"t{a.tier}" if a.tier is not None else "_".join(models)
        p = write_manifest(root, plan(models), f"r2_manifest_D3_{t}.tsv",
                           f"D3 own fits on GALPROP v57 3D foregrounds, priority order: {', '.join(models)}")
        print("wrote", p.relative_to(root), f"({len(plan(models))} tasks)")
    elif a.cmd == "gate-mock":
        from astropy.io import fits
        import da8_mock
        with fits.open(root / da8_mock.COUNTS_REL) as h:
            shape, hdr, extra = h[0].data.shape, h[0].header.copy(), [x.copy() for x in h[1:]]
        for m in models:
            rows = mock_terms(m, root)
            cube = np.clip(da8_mock.build_cube(rows, shape, lambda lab: root / dc.TPL_REL / f"mu_{lab}_counts.fits"), 0, None)
            out = root / mock_rel(m)
            out.parent.mkdir(parents=True, exist_ok=True)
            hdr["MOCKTYPE"] = f"asimov_g3d_own_{m}"
            fits.HDUList([fits.PrimaryHDU(cube.astype(np.float32), header=hdr), *extra]).writeto(out, overwrite=True)
            with open(out.with_suffix(".truth.txt"), "w") as fh:
                for k, terms in enumerate(rows):
                    for lab, v, src in terms:
                        fh.write(f"{k} {lab} {v:.8e} {src}\n")
            dc.write_json(root / dc.CFG_REL / f"{run_name('asimov', m)}.json", make_config(m, "asimov"))
            print("wrote", out.relative_to(root), "md5", dc.md5(out))
        t = f"t{a.tier}" if a.tier is not None else "_".join(models)
        p = write_manifest(root, gate_plan(models), f"r2_manifest_D3gate_{t}.tsv",
                           "D3 own-fit Asimov gates: halo within 1 sigma of the fig6 truth at k04-k06")
        print("wrote", p.relative_to(root))
    elif a.cmd == "gate":
        ok = True
        for m in models:
            g = a8.pulls(a.runs / run_name("asimov", m), [dc.HALO])
            ok &= g["pass"]
            print(m, "PASS" if g["pass"] else "FAIL",
                  [(b["k"], round(b["pieces"][dc.HALO]["pull"], 2)) for b in g["bins"] if "pieces" in b])
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
