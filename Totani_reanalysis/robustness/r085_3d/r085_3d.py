#!/usr/bin/env python3
r"""
B12: the 3D envelope members with one Sun position (R0 = 8.5 kpc, GALPROP's Rsun) in every template.

Our halo templates use R0 = 8.0 kpc, GALPROP v57 and the Cholis geometry builder use 8.5. Two things in a 3D member
depend on it: the rho^2 halo in every fit, and the rho^2.5 halo used as background when our bubbles (fb_pos, fb_neg)
are extracted per model (Totani Stage 2, systematics/rebuild_bubbles_per_variant.py). Loop I, fb_flat, the isotropic and
the point-source templates do not. Nothing here changes a default label, constant or existing file: every new run, seed
directory, mock and template carries the suffix R085 (or the R08.5 label), and every config is a transformed COPY of the
stored one (the halo label swapped, for ours also the two bubble labels).

    ours     per 3D model: the halo fit r2_g3d_own_<m>_R085 (k00-k12), its no-halo twin r2_g3d_nohalo_<m>_R085 (k03-k07)
             and the Asimov gate r2_g3d_asimov_<m>_R085 (k04-k06), all with our bubbles re-extracted at 8.5
    cholis   the production-grade Cholis sets on the 3D foregrounds, halo fit only (halo swapped, nothing else). Their
             no-halo twins have no halo and are reused unchanged

Subcommands (run from the mini repo root on the cluster, or anywhere with --root):
    templates       md5 check of the two 8.5 templates (rho^2 PSF, rho^2.5 unconvolved)
    bubbles         re-extract fb_pos/fb_neg for a model at 8.5 (or --validate: SA50 R12 at 8.0 through the same code)
    compare-bubbles ROI sums and pixel ratios of the 8.5 bubbles against the 8.0 ones, and the validation
    cholis          configs, seeds and manifest of the Cholis halo fits of a model
    ours            configs, seeds and manifest of our halo fit, no-halo twin of a model (needs the 8.5 bubbles)
    gate-mock       the Asimov mock of a model's 8.5 own fit and its gate config and manifest (needs k04-k06 of the fit)
    plan            the task counts per model
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REAN = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "galprop_3d"))
sys.path.insert(1, str(HERE.parent / "common"))
import a8_cholis_templates as a8  # noqa: E402
import da8_configs as dc  # noqa: E402

SUFFIX = "_R085"
HALO80 = a8.HALO
HALO85 = "nfw_NFW_g1_rho2_rs21_R08.5_rvir402_ns2048_normpole_pheno_psf"
RHO25_80 = "nfw_NFW_g1_rho2.5_rs21_R08_rvir402_ns2048_normpole_pheno"
RHO25_85 = "nfw_NFW_g1_rho2.5_rs21_R08.5_rvir402_ns2048_normpole_pheno"
MD5 = {f"mu_{HALO85}_counts.fits": "57a12822e2790596f6b838f255edf74c",              # rho^2, PSF-folded, built 29 Oct
       f"mu_{RHO25_85}_counts.fits": "55b83f72294d7d76624008c01af92be7"}             # rho^2.5, unconvolved, built 30 Oct
TPL = dc.TPL_REL
CFG = dc.CFG_REL
GSYS = dc.GSYS_REL

# 3D models in the order of the brief: SA50 R12 first, then SA50 F98 and SA0 R12, then the rest (da8_configs.TIERS)
OURS_MODELS = dc.MODELS_3D
# Cholis halo fits on 3D foregrounds: source run (halo fit, unchanged no-halo twin beside it) per model.
# 44c35636 is the published-geometry set (k00-k12), the other tags are the Stage G re-fits (k03-k07).
CHOLIS = {
    "sa50_r12": ["r2_chzb_44c35636_ii_sa50_r12", "r2_chzb_a179500e_ii_sa50_r12"],
    "sa50_f98": ["r2_env_sa50_f98_chzb44c35636_halo", "r2_chzb_fb69381f_ii_sa50_f98"],
    "sa0_r12": ["r2_env_sa0_r12_chzb44c35636_halo", "r2_chzb_33177cef_ii_sa0_r12"],
}
CHOLIS_NOHALO = {   # reused as they are, listed for the report
    "r2_chzb_44c35636_ii_sa50_r12": "r2_chzb_44c35636_ii_nohalo_sa50_r12",
    "r2_chzb_a179500e_ii_sa50_r12": "r2_chzb_a179500e_ii_nohalo_sa50_r12",
    "r2_env_sa50_f98_chzb44c35636_halo": "r2_env_sa50_f98_chzb44c35636_nohalo",
    "r2_chzb_fb69381f_ii_sa50_f98": "r2_chzb_fb69381f_ii_nohalo_sa50_f98",
    "r2_env_sa0_r12_chzb44c35636_halo": "r2_env_sa0_r12_chzb44c35636_nohalo",
    "r2_chzb_33177cef_ii_sa0_r12": "r2_chzb_33177cef_ii_nohalo_sa0_r12",
}
OWN_BINS = tuple(range(13))
NOHALO_BINS = tuple(range(3, 8))
GATE_BINS = (4, 5, 6)


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def new_run(run: str) -> str:
    """Run name at 8.5. Existing names are never reused."""
    if run.endswith(SUFFIX):
        raise ValueError(f"{run} is already an {SUFFIX} run")
    return run + SUFFIX


def bubble_labels(model: str) -> dict:
    t = f"v57_{model}"
    return {f"fb_pos_{t}": f"fb_pos_{t}{SUFFIX}", f"fb_neg_{t}": f"fb_neg_{t}{SUFFIX}"}


def label_map(model: str | None, bubbles: bool, halo: bool = True) -> dict:
    m = {HALO80: HALO85} if halo else {}
    if bubbles:
        m.update(bubble_labels(model))
    return m


def transform_config(cfg: dict, src: str, model: str | None, bubbles: bool, mock: str | None = None,
                     halo: bool = True) -> dict:
    """A copy of the stored config with the halo label swapped (and for ours the two bubble labels). The seed
    directory, run name and output directory get the suffix. Everything else is untouched."""
    lm = label_map(model, bubbles, halo)
    labs = list(cfg["labels"])
    for old in lm:
        if labs.count(old) != 1:
            raise ValueError(f"{src}: expected exactly one {old} in labels, found {labs}")
    out = json.loads(json.dumps(cfg))
    out["labels"] = [lm.get(l, l) for l in labs]
    run = new_run(src)
    out["name"] = f"pixelwise_{run}"
    out["mcmc_dir"] = f"../pixelwise_r2/{run}"
    seed = cfg["init_from_dir"]
    out["init_from_dir"] = seed + SUFFIX
    if mock is not None:
        out["counts"] = mock
    what = (["the rho^2 halo"] if halo else []) + (["our bubbles re-extracted against the 8.5 rho^2.5 background"] if bubbles else [])
    out["_comment"] = (f"B12: {src} with the Sun at R0 = 8.5 kpc in every template that depends on it ({' and '.join(what)}). "
                       "Nothing else differs. robustness/r085_3d/r085_3d.py.")
    return out


def relabel_seed(src_dir: Path, dst_dir: Path, lm: dict) -> int:
    """Copy a seed directory (mcmc_results_kNN.npz with `labels` and `f_ml`) with the labels renamed."""
    import numpy as np
    n = 0
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted(src_dir.glob("mcmc_results_k*.npz")):
        z = np.load(f, allow_pickle=True)
        d = {k: z[k] for k in z.files}
        labs = [str(x) for x in d["labels"]]
        d["labels"] = np.array([lm.get(l, l) for l in labs], dtype=object)
        np.savez(dst_dir / f.name, **d)
        n += 1
    if n == 0:
        raise FileNotFoundError(f"no seed files in {src_dir}")
    return n


def write_json(p: Path, cfg: dict) -> None:
    if p.exists() and json.loads(p.read_text()) != cfg:
        raise SystemExit(f"{p} exists and differs: not overwriting")
    p.write_text(json.dumps(cfg, indent=2) + "\n")


def manifest_rows(run: str, bins) -> list[str]:
    return [f"{(CFG / (run + '.json')).as_posix()}\t{k}\t{run}" for k in bins]


def write_manifest(root: Path, name: str, rows: list[str], header: str) -> Path:
    p = root / "jobs" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join([f"# config\tbin\trun   ({header})"] + rows) + "\n")
    return p


def check_templates(root: Path, need=tuple(MD5)) -> None:
    for name in need:
        f = root / TPL / name
        if not f.exists():
            raise SystemExit(f"missing {f}: stage it first (md5 {MD5[name]})")
        if md5(f) != MD5[name]:
            raise SystemExit(f"{f}: md5 {md5(f)} is not the one built ({MD5[name]})")


def source_bins(root: Path, run: str) -> tuple[int, ...]:
    ks = set()
    for t in sorted((root / "jobs").glob("*.tsv")):
        for line in t.read_text().splitlines():
            p = line.split("\t")
            if len(p) >= 3 and not line.startswith("#") and p[2] == run:
                ks.add(int(p[1]))
    if not ks:
        raise SystemExit(f"no manifest under {root / 'jobs'} lists {run}")
    return tuple(sorted(ks))


# ------------------------------------------------------------------------------ cholis

def cholis_member(root: Path, src: str) -> list[str]:
    cfg = json.loads((root / CFG / f"{src}.json").read_text())
    out = transform_config(cfg, src, None, False)
    write_json(root / CFG / f"{new_run(src)}.json", out)
    seed = cfg["init_from_dir"].split("/")[-1]
    n = relabel_seed(root / GSYS / seed, root / GSYS / (seed + SUFFIX), label_map(None, False))
    print(f"wrote {new_run(src)}.json, seed {seed + SUFFIX} ({n} bins)")
    return manifest_rows(new_run(src), source_bins(root, src))


# ------------------------------------------------------------------------------ ours

def ours_member(root: Path, model: str) -> list[str]:
    rows = []
    for kind, bins in (("own", OWN_BINS), ("nohalo", NOHALO_BINS)):
        src = f"r2_g3d_{kind}_{model}"
        cfg = json.loads((root / CFG / f"{src}.json").read_text())
        write_json(root / CFG / f"{new_run(src)}.json", transform_config(cfg, src, model, True, halo=kind != "nohalo"))
        seed = cfg["init_from_dir"].split("/")[-1]
        if not (root / GSYS / (seed + SUFFIX)).exists():
            relabel_seed(root / GSYS / seed, root / GSYS / (seed + SUFFIX), label_map(model, True))
        rows += manifest_rows(new_run(src), bins)
        print(f"wrote {new_run(src)}.json, seed {seed + SUFFIX}")
    return rows


def mock_name(model: str) -> str:
    return f"asimov_g3d_own_{model}{SUFFIX}_counts.fits"


def gate_member(root: Path, model: str) -> list[str]:
    """The Asimov mock of the 8.5 own fit: its f_ml for every component except the halo, which is at the fig6 truth
    (0.35339 / 0.39684 / 0.30031 at k04-k06) times the 8.5 template, as the 8.0 gate does."""
    import numpy as np
    from astropy.io import fits
    import da8_mock
    lm = label_map(model, True)
    own = f"r2_g3d_own_{model}{SUFFIX}"
    own_dir = root / "Totani_reanalysis/mcmc/pixelwise_r2" / own
    import d3_pipeline as d3
    labs = [lm.get(l, l) for l in d3.own_labels(model, "own")]
    back = {v: k for k, v in lm.items()}                                   # 8.5 label -> 8.0 model label
    to_fig6 = {v: r for r, v in dc.role_map(model).items()}                # model label -> fig6 label
    rows = []
    for k in range(13):
        f = dc._fml(own_dir, k)
        fig6 = dc._fml(root / GSYS / "r2_fig6_seed", k)
        if f is None and k in GATE_BINS:
            raise SystemExit(f"no {own} k{k:02d} under {own_dir}")
        terms = []
        for lab in labs:
            if lab == HALO85:
                terms.append((lab, fig6[HALO80], "fig6 f_ml (r2_fig6_seed), template at R0 = 8.5"))
            elif f is not None:
                terms.append((lab, f[lab], "own fit f_ml at 8.5"))
            else:
                ml = back.get(lab, lab)
                terms.append((lab, fig6[to_fig6.get(ml, ml)], "fig6 f_ml (own fit missing, plane not fitted by the gate)"))
        rows.append(terms)
    for k, t in a8.TRUTH.items():
        h = dict((l, v) for l, v, _ in rows[k])[HALO85]
        assert abs(h - t) < 5e-6, (k, h)
    with fits.open(root / da8_mock.COUNTS_REL) as h:
        shape, hdr, extra = h[0].data.shape, h[0].header.copy(), [x.copy() for x in h[1:]]
    cube = np.clip(da8_mock.build_cube(rows, shape, lambda lab: root / TPL / f"mu_{lab}_counts.fits"), 0, None)
    out = root / dc.MOCK_REL / mock_name(model)
    out.parent.mkdir(parents=True, exist_ok=True)
    hdr["MOCKTYPE"] = f"asimov_g3d_own_{model}{SUFFIX}"
    fits.HDUList([fits.PrimaryHDU(cube.astype(np.float32), header=hdr), *extra]).writeto(out, overwrite=True)
    with open(out.with_suffix(".truth.txt"), "w") as fh:
        for k, terms in enumerate(rows):
            for lab, v, src in terms:
                fh.write(f"{k} {lab} {v:.8e} {src}\n")
    src = f"r2_g3d_asimov_{model}"
    cfg = json.loads((root / CFG / f"{src}.json").read_text())
    write_json(root / CFG / f"{new_run(src)}.json",
               transform_config(cfg, src, model, True, mock=f"../../../{(dc.MOCK_REL / mock_name(model)).as_posix()}"))
    print("wrote", out.relative_to(root), "md5", md5(out))
    return manifest_rows(new_run(src), GATE_BINS)


# ------------------------------------------------------------------------------ bubbles

def bubble_components_85(model: str) -> list[str]:
    import d3_pipeline as d3
    return [RHO25_85 if c == d3._rb().RHO25 else c for c in d3.bubble_components(model)]


def run_bubbles(model: str, validate: bool, dry: bool, quick: bool) -> None:
    import d3_pipeline as d3
    rb = d3._rb()
    steps = dict(nsteps=300000, nwalkers=64, burn=50000, thin=10)
    if quick:
        steps.update(nsteps=20000, burn=5000)
    if validate:
        variant, comps = f"v57_{model}_R080chk", d3.bubble_components(model)
    else:
        variant, comps = f"v57_{model}{SUFFIX}", bubble_components_85(model)
        assert RHO25_85 in comps and rb.RHO25 not in comps
    rb.run_variant(variant, comps, d3.TEMPLATES, dry, **steps)


def roi_stats(root: Path, a_name: str, b_name: str) -> dict:
    """Per-bin ROI sum ratio b/a and pixel ratio percentiles over the fit ROI (|l|, |b| <= 60, |b| >= 10, edep mask)."""
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS
    T = root / TPL
    a = fits.getdata(T / a_name).astype(float)
    b = fits.getdata(T / b_name).astype(float)
    hdr = fits.getheader(T / a_name)
    w = WCS(hdr).celestial
    yy, xx = np.mgrid[0:hdr["NAXIS2"], 0:hdr["NAXIS1"]]
    lon, lat = w.pixel_to_world_values(xx, yy)
    lon = np.where(lon > 180, lon - 360, lon)
    m = (np.abs(lon) <= 60) & (np.abs(lat) <= 60) & (np.abs(lat) >= 10)
    em = fits.getdata(T / "mask_sources_combined_edep.fits") > 0
    if em.shape == m.shape:
        m &= em
    out = {"bins": []}
    for k in range(a.shape[0]):
        sa, sb = a[k][m].sum(), b[k][m].sum()
        sel = m & (np.abs(a[k]) > 0.05 * np.abs(a[k][m]).max())
        r = b[k][sel] / a[k][sel]
        # shape: pixel ratio after normalising each map to the same ROI sum (the fits free every bubble coefficient
        # in every bin, so only the shape enters them; added 30 Oct, see the scope note)
        rn = r * (sa / sb) if (sa and sb) else r
        out["bins"].append({"k": k, "roi_sum_a": float(sa), "roi_sum_b": float(sb),
                            "sum_ratio": float(sb / sa) if sa else None,
                            "pix_ratio_p5_p50_p95": [float(x) for x in np.percentile(r, [5, 50, 95])] if r.size else None,
                            "shape_ratio_p5_p50_p95": [float(x) for x in np.percentile(rn, [5, 50, 95])] if rn.size else None})
    return out


def compare_bubbles(root: Path, models, out_json: Path) -> dict:
    res = {"what": "ROI sums and pixel ratios of our bubbles re-extracted at R0 = 8.5 against the same model at 8.0, "
                   "and the validation: SA50 R12 at 8.0 through the same code against the existing templates",
           "validation_criterion": "revised 30 Oct 2026 before the validation run (the scope note): in every bin, the shape "
                                   "ratio (pixel ratio after normalising both maps to the same ROI sum) has median within 1% "
                                   "of 1 and 5th-95th percentiles within [0.97, 1.03], for fb_pos and fb_neg. ROI sums are "
                                   "reported, not tested (bubble coefficients are free per bin). Replaces the ROI-sum test "
                                   "fixed earlier the same day.",
           "models": {}}
    for m in models:
        t = f"v57_{m}"
        row = {}
        for s in ("pos", "neg"):
            row[s] = roi_stats(root, f"mu_fb_{s}_{t}_counts.fits", f"mu_fb_{s}_{t}{SUFFIX}_counts.fits")
        res["models"][m] = row
    v = {}
    for s in ("pos", "neg"):
        f = f"mu_fb_{s}_v57_sa50_r12_R080chk_counts.fits"
        if (root / TPL / f).exists():
            st = roi_stats(root, f"mu_fb_{s}_v57_sa50_r12_counts.fits", f)
            ok = all(abs(b["shape_ratio_p5_p50_p95"][1] - 1) < 0.01 and b["shape_ratio_p5_p50_p95"][0] >= 0.97
                     and b["shape_ratio_p5_p50_p95"][2] <= 1.03 for b in st["bins"] if b["shape_ratio_p5_p50_p95"])
            v[s] = {**st, "pass": bool(ok)}
    res["validation_sa50_r12"] = v
    out_json.write_text(json.dumps(res, indent=1) + "\n")
    return res


def validation_ok(root: Path) -> bool:
    """SA50 R12 at R0 = 8.0 through the same extraction code against the existing templates (criterion in
    compare_bubbles). False if the validation templates are missing, so nothing is read before it has been run."""
    (root / "jobs").mkdir(parents=True, exist_ok=True)
    res = compare_bubbles(root, [], root / "jobs" / "r085_validation.json")["validation_sa50_r12"]
    return set(res) == {"pos", "neg"} and all(v["pass"] for v in res.values())


# ------------------------------------------------------------------------------ plan / main

def plan() -> dict:
    out = {}
    for m in OURS_MODELS:
        out[m] = {"ours_fits": len(OWN_BINS) + len(NOHALO_BINS), "gate": len(GATE_BINS),
                  "cholis_fits": sum(13 if "44c35636" in r else 5 for r in CHOLIS.get(m, []))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("templates")
    sub.add_parser("plan")
    p = sub.add_parser("bubbles")
    p.add_argument("--model", required=True, choices=sorted(OURS_MODELS))
    p.add_argument("--validate", action="store_true", help="SA50 R12 at 8.0 through the same code (validation)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--quick", action="store_true")
    p = sub.add_parser("compare-bubbles")
    p.add_argument("--models", default=",".join(OURS_MODELS))
    p.add_argument("--out", type=Path, default=HERE / "BUBBLES_R085.json")
    for n in ("cholis", "ours", "gate-mock"):
        p = sub.add_parser(n)
        p.add_argument("--model", required=True, choices=sorted(OURS_MODELS))
        if n == "ours":
            p.add_argument("--require-validation", action="store_true",
                           help="refuse unless the SA50 R12 8.0 validation of the extraction passed")
    a = ap.parse_args(argv)
    root = a.root
    if a.cmd == "templates":
        check_templates(root)
        print("both 8.5 templates present with the recorded md5")
    elif a.cmd == "plan":
        print(json.dumps(plan(), indent=1))
    elif a.cmd == "bubbles":
        if not a.validate and not a.dry_run:
            check_templates(root, (f"mu_{RHO25_85}_counts.fits",))
        run_bubbles(a.model, a.validate, a.dry_run, a.quick)
    elif a.cmd == "compare-bubbles":
        r = compare_bubbles(root, [m for m in a.models.split(",") if m], a.out)
        for m, row in r["models"].items():
            print(m, {s: [round(b["sum_ratio"], 4) for b in row[s]["bins"][4:7]] for s in row})
        print("validation:", {s: v["pass"] for s, v in r["validation_sa50_r12"].items()} or "not run")
    elif a.cmd == "cholis":
        check_templates(root, (f"mu_{HALO85}_counts.fits",))
        rows = []
        for src in CHOLIS.get(a.model, []):
            rows += cholis_member(root, src)
        if not rows:
            print(f"no Cholis halo fits exist for {a.model}")
            return 0
        print("wrote", write_manifest(root, f"r2_manifest_R085_chz_{a.model}.tsv", rows,
                                      f"B12 Cholis sets on {a.model}, halo at R0 = 8.5").relative_to(root), f"({len(rows)} tasks)")
    elif a.cmd == "ours":
        check_templates(root, (f"mu_{HALO85}_counts.fits",))
        if a.require_validation and not validation_ok(root):
            raise SystemExit("the 8.0 validation of the bubble extraction has not passed (jobs/r085_validation.json): "
                             "no 8.5 fit is configured")
        for lab in bubble_labels(a.model).values():
            if not (root / TPL / f"mu_{lab}_counts.fits").exists():
                raise SystemExit(f"mu_{lab}_counts.fits missing: run the bubbles job for {a.model} first")
        rows = ours_member(root, a.model)
        print("wrote", write_manifest(root, f"r2_manifest_R085_ours_{a.model}.tsv", rows,
                                      f"B12 our fit on {a.model}, halo and bubbles at R0 = 8.5").relative_to(root), f"({len(rows)} tasks)")
    elif a.cmd == "gate-mock":
        rows = gate_member(root, a.model)
        print("wrote", write_manifest(root, f"r2_manifest_R085_gate_{a.model}.tsv", rows,
                                      "B12 own-fit Asimov gate at R0 = 8.5: halo within 1 sigma of the fig6 truth at k04-k06").relative_to(root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
