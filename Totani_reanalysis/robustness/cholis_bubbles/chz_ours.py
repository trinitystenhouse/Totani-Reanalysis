#!/usr/bin/env python3
r"""
Cholis, Hu & Zhong (2026) components at production grade, fitted in OUR setup with the halo
(the scope note, 28 Oct 2026 additions). Their components are geometry, so production-grade
templates on our grid come from cholis_geometry.py (exact line-of-sight chords, 3 x 3 sub-pixels, our
exposure and PSF), never from their 0.25 deg / 1 deg public maps. Two geometries:
  published   their Tables VII, VIII and edges E (geometry tag 44c35636): the bridge to A8/DA8, which
              used the public maps at the same geometry
  re-derived  the geometry from the scan in THEIR setup (chz2d/chz2d.py scan, results/
              chz2d_scan_<fg>.json), 2D (slz6r20) or 3D (sa50_r12, ...)
Fits are the A8/DA8 variant (ii) fits (our pixelwise MCMC, published fig6 setup, edep mask, our rho^2
halo free, their three components replacing our fb_pos/fb_neg, all non-negative) with the public-map
labels replaced by the builder labels, plus the no-halo reference. On the same pixels these compare
directly with our bubbles (fig6 on 2D, the D3 own fit on 3D), both with the halo.

Subcommands (from the mini repo root on the cluster, or the repo with --root):
  build    --published | --scan-json PATH      write mu_chz_{flat,inner,cocoons}_<tag>{,_psf}_counts.fits
  configs  --tag TAG --model fig6|sa50_r12|...  data (with halo) and no-halo configs, seed dir, manifest
                                                (reference fit: the public-map (ii) fit, else for a 3D model the
                                                envelope fit r2_env_<m>_chzb44c35636_halo; --reference to force)
  predict-tag --scan-json PATH                  the tag a build of that scan will print (for held submissions)
  matrix   --model M [--tag TAG] [--runs-dir D]  the 2 x 2: {no halo, halo} x {Cholis, our bubbles}, 2 Delta
                                                lnL for halo preference with each and bubbles with/without halo
  gate     --tag TAG --model M                  after the data fit: Asimov mock from its f_ml with the halo
                                                at the fig6 truth, asimov config and gate manifest (the A8
                                                gate: halo within 1 sigma at k04-k06, N/tau >= 50)
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "common"))
sys.path.insert(2, str(HERE.parent / "galprop_3d"))
import a8_cholis_templates as a8  # noqa: E402
import cholis_geometry as cg  # noqa: E402

CFG_REL = Path("Totani_reanalysis/mcmc/configs")
GSYS_REL = Path("Totani_reanalysis/mcmc/global_systematics")
RUNS_REL = Path("Totani_reanalysis/mcmc/pixelwise_r2")
TPL_REL = Path("fermi_data/totani/processed/templates")
MOCK_REL = Path("fermi_data/totani/processed/mock_r2")
FIT_BINS = tuple(range(3, 8))              # k03-k07, as A8 (ii) and DA8 (ii)
GATE_BINS = (4, 5, 6)
TRUTH = a8.TRUTH
PUBLIC = {"flat": "cholis_flatE_psf", "inner": "cholis_inner_psf", "cocoons": "cholis_cocoons_psf"}
PUBLISHED_TAG = cg.geom_tag(cg.COCOONS_PUBLISHED, cg.INNER_PUBLISHED, cg.Outline())


def builder_labels(tag: str) -> dict:
    return {k: f"{v}_psf" for k, v in cg.labels(tag).items()}


def reference_run(model: str) -> tuple[str, str]:
    """(public-map (ii) run giving the template configuration, its seed dir) for a model."""
    if model == "fig6":
        return "r2_cholis_ii_data", "r2_cholis_seed_ii"
    return f"r2_cholis3d_ii_{model}", f"r2_cholis3d_seed_ii_{model}"


def envelope_reference(model: str) -> tuple[str, str]:
    """(run, seed dir) of the envelope item 3 fit with the production-grade published geometry (chz_envelope.py
    run_name and write_seed), the fallback reference where there is no public-map fit."""
    run = f"r2_env_{model}_chzb{PUBLISHED_TAG}_halo"
    return run, f"{run}_seed"


def resolve_reference(root: Path, model: str, mode: str = "auto") -> dict:
    """The fit whose configuration and f_ml seed the new set, and the labels its three components carry.
    public:   r2_cholis3d_ii_<m> (r2_cholis_ii_data for fig6), components are the public maps.
    envelope: r2_env_<m>_chzb44c35636_halo, components are the builder labels of the published geometry.
    auto:     public where its config exists, else envelope (never for fig6)."""
    pub_run, pub_seed = reference_run(model)
    if mode not in ("auto", "public", "envelope"):
        raise SystemExit(f"unknown reference mode {mode}")
    if mode == "auto":
        mode = "public" if (model == "fig6" or (root / CFG_REL / f"{pub_run}.json").exists()) else "envelope"
    if mode == "public":
        return {"kind": "public", "run": pub_run, "seed": pub_seed, "labels": dict(PUBLIC)}
    if model == "fig6":
        raise SystemExit("no envelope reference for fig6 (its published-geometry fit is r2_chzb_44c35636_ii_fig6)")
    run, seed = envelope_reference(model)
    return {"kind": "envelope", "run": run, "seed": seed, "labels": builder_labels(PUBLISHED_TAG)}


def run_names(tag: str, model: str) -> dict:
    t = tag[:8]
    return {"data": f"r2_chzb_{t}_ii_{model}", "nohalo": f"r2_chzb_{t}_ii_nohalo_{model}",
            "asimov": f"r2_chzb_{t}_ii_asimov_{model}", "seed": f"r2_chzb_{t}_seed_ii_{model}"}


# ----------------------------------------------------------------------------- build

def geometry_from_scan(path: Path):
    st = json.loads(path.read_text())
    if not st.get("finished"):
        raise SystemExit(f"{path}: scan not finished")
    return cg.Spheroids(**st["geometry"]["cocoons"]), cg.Spheroids(**st["geometry"]["inner"]), st


def predict_tag(scan_json: Path) -> str:
    """The tag `build --scan-json` will print, from the geometry alone (edges E, no data read)."""
    coc, inn, st = geometry_from_scan(scan_json)
    if st.get("outline", "E") != "E":
        raise SystemExit(f"{scan_json}: outline {st.get('outline')}; the Cholis set is built at edges E")
    return cg.geom_tag(coc, inn, cg.Outline(), cg.Outline())


def cmd_predict_tag(a) -> int:
    print(predict_tag(a.scan_json))
    return 0


def cmd_build(a) -> int:
    if a.published:
        coc, inn, meta = cg.COCOONS_PUBLISHED, cg.INNER_PUBLISHED, {"geometry": "published (Tables VII, VIII)"}
    else:
        coc, inn, st = geometry_from_scan(a.scan_json)
        if "foreground" in st:          # chz2d scan (their setup, 0.1 deg)
            meta = {"geometry": "re-derived in their setup (C2D scan)", "scan": str(a.scan_json),
                    "foreground": st["foreground"]}
        else:                           # Stage G (our setup, 0.125 deg), refined if a refinement ran
            meta = {"geometry": "re-derived at 0.125 deg on our data (Stage G"
                                + (", refined" if st.get("refine", {}).get("finished") else "") + ")",
                    "scan": str(a.scan_json), "foreground": st.get("iem"), "outline": st.get("outline", "E"),
                    "caveat": "Stage C1 failed on our setup (+292 vs their -572); C2D pending; D2 pending"}
            if st.get("outline", "E") != "E":
                raise SystemExit(f"{a.scan_json}: outline {st.get('outline')}; the Cholis set is built at edges E")
    rec = cg.build(coc, inn, cg.Outline(), a.root / TPL_REL, a.n_sub, psf=True, inner_outline=cg.Outline())
    rec.update(meta)
    out = HERE / "chz_ours" / f"build_{rec['tag']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(f"tag {rec['tag']} -> {out}")
    return 0


# ----------------------------------------------------------------------------- configs

def make_configs(root: Path, tag: str, model: str, reference: str = "auto") -> dict:
    rf = resolve_reference(root, model, reference)
    ref_run, ref_seed = rf["run"], rf["seed"]
    ref_path = root / CFG_REL / f"{ref_run}.json"
    if not ref_path.exists():
        raise SystemExit(f"reference config {ref_path} missing (the {rf['kind']} reference fit of {model})")
    ref = json.loads(ref_path.read_text())
    swap = {rf["labels"][c]: builder_labels(tag)[c] for c in PUBLIC}
    missing = [l for l in rf["labels"].values() if l not in ref["labels"]]
    if missing:
        raise SystemExit(f"{ref_path}: no {missing} in labels {ref['labels']}")
    for lab in swap.values():
        base = lab[:-4]
        for suf in ("", "_psf"):
            p = root / TPL_REL / f"mu_{base}{suf}_counts.fits"
            if not p.exists():
                raise SystemExit(f"{p} missing: run `chz_ours.py build` first")
    rn = run_names(tag, model)
    data = copy.deepcopy(ref)
    data["labels"] = [swap.get(l, l) for l in ref["labels"]]
    data.update({
        "_comment": (f"Cholis et al. components at production grade (cholis_geometry.py, geometry tag {tag}), "
                     f"replacing the {'public maps' if rf['kind'] == 'public' else 'published-geometry builder components'} "
                     f"in {ref_run} and nothing else; our rho^2 halo free. "
                     "the scope note, 28 Oct 2026. Compare with our bubbles on the same pixels (fig6 / D3 own fit)."),
        "name": f"pixelwise_{rn['data']}", "mcmc_dir": f"../pixelwise_r2/{rn['data']}",
        "init_from_dir": f"../global_systematics/{rn['seed']}"})
    nohalo = copy.deepcopy(data)
    nohalo["labels"] = [l for l in data["labels"] if l != a8.HALO]
    nohalo["negative_keys"] = [k for k in data.get("negative_keys", []) if k != "nfw"] or ["fb_neg"]  # never empty (30 Oct)
    nohalo.update({"_comment": data["_comment"] + " NO-HALO reference: the halo removed, nothing else changed.",
                   "name": f"pixelwise_{rn['nohalo']}", "mcmc_dir": f"../pixelwise_r2/{rn['nohalo']}"})
    if a8.HALO in nohalo["labels"] or a8.HALO not in data["labels"]:
        raise SystemExit("halo label handling failed")
    for key, cfg in (("data", data), ("nohalo", nohalo)):
        p = root / CFG_REL / f"{rn[key]}.json"
        p.write_text(json.dumps(cfg, indent=2) + "\n")
        print("wrote", p)
    return {"data": data, "nohalo": nohalo, "ref_run": ref_run, "ref_seed": ref_seed, "ref_labels": rf["labels"],
            "ref_kind": rf["kind"], "runs": rn}


def write_seeds(root: Path, tag: str, model: str, labels: list[str], ref_seed: str, ref_run: str,
                ref_labels: dict | None = None) -> Path:
    """Seed f_ml per bin: every label shared with the reference fit from that fit's f_ml (else its seed),
    and each builder component at the reference coefficient (public map, or builder component of the
    published geometry) rescaled by the ratio of the two templates' counts in ROI c, so the seeded flux
    is the same. ref_labels: component -> reference label (default the public maps)."""
    from astropy.io import fits
    rn = run_names(tag, model)
    out = root / GSYS_REL / rn["seed"]
    out.mkdir(parents=True, exist_ok=True)
    prov = {}
    bl = builder_labels(tag)
    w, ny, nx = a8.our_grid(root / "fermi_data/totani/processed/counts_ccube_1000to1000000.fits")[:3]
    l, b = a8.lonlat(w, ny, nx)
    roi = (np.abs(l) <= 60) & (np.abs(b) >= 10) & (np.abs(b) <= 60)
    ref_labels = ref_labels or PUBLIC
    ratio = {}
    for c, pub in ref_labels.items():
        mp = np.asarray(fits.getdata(root / TPL_REL / f"mu_{pub}_counts.fits"), float)
        mb = np.asarray(fits.getdata(root / TPL_REL / f"mu_{bl[c]}_counts.fits"), float)
        sp, sb = mp[:, roi].sum(axis=1), mb[:, roi].sum(axis=1)
        ratio[c] = np.where(sb > 0, sp / np.where(sb > 0, sb, 1.0), 1.0)
    for k in range(13):
        src = None
        for d in (root / RUNS_REL / ref_run, root / GSYS_REL / ref_seed):
            for f in (d / f"mcmc_results_k{k:02d}.npz", d / f"global_fit_k{k:02d}.npz"):
                if f.exists():
                    src = f
                    break
            if src:
                break
        if src is None:
            raise SystemExit(f"no f_ml for k{k:02d} in {ref_run} or {ref_seed}")
        z = np.load(src, allow_pickle=True)
        fml = dict(zip([str(x) for x in z["labels"]], np.asarray(z["f_ml"], float)))
        vals = {}
        for lab in labels:
            if lab in fml:
                vals[lab] = fml[lab]
        for c, pub in ref_labels.items():
            vals[bl[c]] = float(fml.get(pub, 1.0) * ratio[c][k])
        missing = [l for l in labels if l not in vals]
        if missing:
            raise SystemExit(f"k{k:02d}: no seed for {missing}")
        np.savez(out / f"mcmc_results_k{k:02d}.npz", labels=np.array(labels, dtype=object),
                 f_ml=np.array([vals[l] for l in labels]))
        prov[f"k{k:02d}"] = str(src.relative_to(root))
    (out / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    return out


def cmd_configs(a) -> int:
    r = make_configs(a.root, a.tag, a.model, getattr(a, "reference", "auto"))
    print(f"reference ({r['ref_kind']}): {r['ref_run']}")
    seed = write_seeds(a.root, a.tag, a.model, r["data"]["labels"], r["ref_seed"], r["ref_run"], r["ref_labels"])
    rn = r["runs"]
    man = a.root / "jobs" / f"r2_manifest_CHZB_{a.tag[:8]}_{a.model}.tsv"
    rows = [f"{(CFG_REL / (rn[kind] + '.json')).as_posix()}\t{k}\t{rn[kind]}" for kind in ("data", "nohalo") for k in FIT_BINS]
    man.write_text(f"# config\tbin\trun   (Cholis et al. components at production grade, tag {a.tag}, on {a.model}, "
                   "with and without the halo, k03-k07. Data not read until the gate (chz_ours.py gate) passes)\n"
                   + "\n".join(rows) + "\n")
    print("seeds", seed, "\nmanifest", man, f"({len(rows)} tasks)")
    return 0


# ----------------------------------------------------------------------------- gate

def cmd_gate(a) -> int:
    """The A8 gate construction (as r2_fbnegsub.py): mock = data fit f_ml, halo at the fig6 truth."""
    from astropy.io import fits
    import da8_mock
    rn = run_names(a.tag, a.model)
    cfg = json.loads((a.root / CFG_REL / f"{rn['data']}.json").read_text())
    labels = cfg["labels"]
    rows = []
    for k in range(13):
        f = a.root / RUNS_REL / rn["data"] / f"mcmc_results_k{k:02d}.npz"
        src = f if f.exists() else a.root / GSYS_REL / rn["seed"] / f"mcmc_results_k{k:02d}.npz"
        if k in GATE_BINS and not f.exists():
            raise SystemExit(f"{f} missing: the data fit must finish k04-k06 first")
        z = np.load(src, allow_pickle=True)
        fml = dict(zip([str(x) for x in z["labels"]], np.asarray(z["f_ml"], float)))
        terms = []
        for lab in labels:
            v = TRUTH[k] if (lab == a8.HALO and k in TRUTH) else fml[lab]
            terms.append((lab, v, "truth" if (lab == a8.HALO and k in TRUTH) else src.name))
        rows.append(terms)
    counts = a.root / "fermi_data/totani/processed/counts_ccube_1000to1000000.fits"
    with fits.open(counts) as h:
        shape, hdr, extra = h[0].data.shape, h[0].header.copy(), [x.copy() for x in h[1:]]
    cube = da8_mock.build_cube(rows, shape, lambda lab: a.root / TPL_REL / f"mu_{lab}_counts.fits")
    nneg = int((cube < 0).sum())
    cube = np.clip(cube, 0, None)
    out = a.root / MOCK_REL / f"asimov_{rn['asimov']}_counts.fits"
    out.parent.mkdir(parents=True, exist_ok=True)
    hdr["MOCKTYPE"] = "asimov_chzb"
    hdr["NNEGCLIP"] = nneg
    fits.HDUList([fits.PrimaryHDU(cube.astype(np.float32), header=hdr), *extra]).writeto(out, overwrite=True)
    acfg = copy.deepcopy(cfg)
    acfg.update({"_comment": cfg["_comment"] + f" ASIMOV GATE: mock from {rn['data']} f_ml, halo at the fig6 truth at k04-k06.",
                 "name": f"pixelwise_{rn['asimov']}", "mcmc_dir": f"../pixelwise_r2/{rn['asimov']}",
                 "init_from_dir": f"../pixelwise_r2/{rn['data']}", "counts": f"../../../{out.relative_to(a.root).as_posix()}"})
    (a.root / CFG_REL / f"{rn['asimov']}.json").write_text(json.dumps(acfg, indent=2) + "\n")
    man = a.root / "jobs" / f"r2_manifest_CHZB_{a.tag[:8]}_{a.model}_gate.tsv"
    man.write_text("# config\tbin\trun   (gate: halo within 1 sigma of the fig6 truth at k04-k06, N/tau >= 50)\n"
                   + "\n".join(f"{(CFG_REL / (rn['asimov'] + '.json')).as_posix()}\t{k}\t{rn['asimov']}" for k in GATE_BINS) + "\n")
    print("mock", out, "negative pixels clipped", nneg, "\nmanifest", man)
    return 0


# ----------------------------------------------------------------------------- the 2 x 2 comparison

def matrix_runs(model: str, tag: str | None = None) -> dict:
    """The four fits of the comparison: {no halo, halo} x {Cholis components, our
    bubbles}, all on the same pixels (edep mask, k03-k07). tag None = their public maps (A8/DA8), else
    the production-grade components of that geometry tag."""
    if model == "fig6":
        ours = {"nohalo": "r2_fig4_edep", "halo": "r2_mask_default"}
        chz = {"nohalo": "r2_cholis_ii_nohalo_data", "halo": "r2_cholis_ii_data"}
    else:
        ours = {"nohalo": f"r2_g3d_nohalo_{model}", "halo": f"r2_g3d_own_{model}"}
        chz = {"nohalo": f"r2_cholis3d_ii_nohalo_{model}", "halo": f"r2_cholis3d_ii_{model}"}
    if tag is not None:
        rn = run_names(tag, model)
        chz = {"nohalo": rn["nohalo"], "halo": rn["data"]}
    return {"1_nohalo_cholis": chz["nohalo"], "2_nohalo_ours": ours["nohalo"],
            "3_halo_cholis": chz["halo"], "4_halo_ours": ours["halo"]}


def _loglike(run_dir: Path, k: int):
    f = run_dir / f"mcmc_results_k{k:02d}.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=True)
    return float(z["loglike_ml"]) if "loglike_ml" in z.files else None


def cmd_matrix(a) -> int:
    runs = matrix_runs(a.model, a.tag)
    rd = a.runs_dir or (a.root / RUNS_REL)
    ll = {key: {k: _loglike(rd / run, k) for k in FIT_BINS} for key, run in runs.items()}
    pre = "prelim_" if a.tag is None else "prod_"
    comps = {f"halo_pref_{pre}cholis_set (3 vs 1)": ("3_halo_cholis", "1_nohalo_cholis"),
             "halo_pref_our_bubbles (4 vs 2)": ("4_halo_ours", "2_nohalo_ours"),
             f"ours_minus_{pre}cholis_nohalo (2 vs 1)": ("2_nohalo_ours", "1_nohalo_cholis"),
             f"ours_minus_{pre}cholis_halo (4 vs 3)": ("4_halo_ours", "3_halo_cholis")}
    cholis_set = ("PRELIMINARY Cholis template set: their public Zenodo maps (0.25 deg, Cocoons and Inner made on "
                  "1 deg pixels, one spectral shape) of their full set, Flat Bubbles (edges E), Inner Bubbles, Cocoons"
                  if a.tag is None else
                  f"PRODUCTION-GRADE Cholis template set (geometry tag {a.tag}): Flat Bubbles, Inner Bubbles, Cocoons "
                  "rendered by cholis_geometry.py on our grid with our exposure and PSF")
    res = {"model": a.model, "cholis_template_set": cholis_set,
           "runs": runs, "statistic": "2 Delta lnL from loglike_ml (positive = the first fit is better); "
                                       "a diagnostic, never a significance. Our bubbles: 2 templates per bin, "
                                       "Cholis: 3 per bin; halo: 1 per bin",
           "comparisons": {}}
    for name, (x, y) in comps.items():
        per = {f"k{k:02d}": (2 * (ll[x][k] - ll[y][k]) if ll[x][k] is not None and ll[y][k] is not None else None)
               for k in FIT_BINS}
        band = [per[f"k{k:02d}"] for k in GATE_BINS]
        res["comparisons"][name] = {"per_bin": per, "sum_10_40_GeV": sum(band) if all(v is not None for v in band) else None,
                                    "missing": [k for k, v in per.items() if v is None]}
        s = res["comparisons"][name]["sum_10_40_GeV"]
        print(f"{name:40s} " + " ".join(f"{k}:{'   --  ' if v is None else f'{v:7.1f}'}" for k, v in per.items())
              + f"   10-40 GeV: {'incomplete' if s is None else f'{s:.1f}'}")
    for key, run in runs.items():
        miss = [k for k in FIT_BINS if ll[key][k] is None]
        if miss:
            print(f"  {key} ({run}): no result for k{miss}")
    print("Cholis template set:", cholis_set)
    out = HERE / "chz_ours" / f"matrix_{a.model}_{'preliminary' if a.tag is None else 'production_' + a.tag[:8]}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print("->", out)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=HERE.parents[2], help="mini repo root (default: the repo)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    g = b.add_mutually_exclusive_group(required=True)
    g.add_argument("--published", action="store_true")
    g.add_argument("--scan-json", type=Path)
    b.add_argument("--n-sub", type=int, default=3)
    for name in ("configs", "gate"):
        p = sub.add_parser(name)
        p.add_argument("--tag", required=True)
        p.add_argument("--model", required=True, help="fig6 (2D) or a D3 model, e.g. sa50_r12")
        if name == "configs":
            p.add_argument("--reference", choices=("auto", "public", "envelope"), default="auto",
                           help="fit giving the configuration and seeds: public-map (ii) fit, or the envelope item 3 "
                                "fit with the published production-grade set (auto: public if its config exists)")
    pt = sub.add_parser("predict-tag", help="print the tag a build of this scan JSON will have")
    pt.add_argument("--scan-json", type=Path, required=True)
    m = sub.add_parser("matrix")
    m.add_argument("--model", required=True)
    m.add_argument("--tag", default=None, help="production-grade tag (default: the public-map fits)")
    m.add_argument("--runs-dir", type=Path, default=None, help="folder of run directories (e.g. $R2_CACHE)")
    a = ap.parse_args(argv)
    return {"build": cmd_build, "configs": cmd_configs, "gate": cmd_gate, "matrix": cmd_matrix,
            "predict-tag": cmd_predict_tag}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
