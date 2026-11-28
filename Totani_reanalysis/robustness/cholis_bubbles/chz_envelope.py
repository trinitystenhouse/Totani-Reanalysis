#!/usr/bin/env python3
r"""
The envelope fits (the scope note, "Template-set treatment", 28 Oct 2026): every admissible
template set on every admissible foreground, with and without the halo, in our setup (published fig6
pixelwise setup, edep mask, |b| >= 10). Run on the cluster from the mini repo root; it reads the configs and
fits already there.

Template sets: "ours" (our fb_pos / fb_neg for that foreground) and "chzb" (the production-grade Cholis
set: Flat Bubbles edges E, Inner Bubbles, Cocoons, cholis_geometry.py, geometry tag 44c35636 by default).
Halo states: halo (rho^2), nohalo, split (the A5 six-piece |b| x |l| split of the rho^2 halo).

Items (the plan agreed 28 Oct):
  2  split halo with the Cholis set on fig6 and SA50 R12 (sphericity under that set), k00-k12
  3  Cholis set with and without the halo on SA50 F98 and SA0 R12, k00-k12; plus our no-halo fits there at
     the sideband bins k00-k02, k08-k12 (k03-k07 exist)
  4  both sets with and without the halo on the 2D grid's band-edge models, OB-star z = 6 (so_z6) and
     GIEM-only (giem: Fermi's GIEM, isotropic, point sources, no separate bubbles; the Cholis set is ADDED,
     as GIEM has no bubble template to replace), k00-k12
Gates (items 1 and 2): `gates` builds, from the k04-k06 results of the Cholis-set (ii) data fits, the
Asimov mock (halo at the fig6 truth, chz_ours.py gate) and its configs: the (ii) gate and the split gate
(the split config fitted on the same mock: every piece of a spherical halo has the truth value). One
combined manifest. Only fig6 and SA50 R12 are gated (the headline foregrounds, as D3 / DA8).

Subcommands:
  plan     list what would be written (no files)
  write    configs, seed dirs and manifests jobs/r2_manifest_ENV_item{2,3,4}.tsv
  gates    after 7526 / 7527: mocks, asimov configs, jobs/r2_manifest_CHZB_<tag>_gates.tsv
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
import chz_ours as co  # noqa: E402

a8 = co.a8
HALO = a8.HALO
A5 = list(a8.A5_LABELS)
MCMC_REL = Path("Totani_reanalysis/mcmc")
ALL_BINS = tuple(range(13))
SIDE_BINS = (0, 1, 2, 8, 9, 10, 11, 12)
SKELETON = "r2_mask_default"

FG = {
    "fig6": {"source": SKELETON, "seed_runs": ["pixelwise_r2/r2_mask_default"], "cholis_seed": "fig6"},
    "so_z6": {"source": SKELETON,
              "rename": {"gas_psf": "gas_iem_so_z6_psf", "ics_psf": "ics_iem_so_z6_psf",
                         "fb_pos": "fb_pos_iem_so_z6", "fb_neg": "fb_neg_iem_so_z6"},
              "seed_runs": ["pixelwise_diskcut/iem_so_z6_bubbles_reextracted_bcut9_rho2",
                            "global_systematics/iem_so_z6_bubbles_reextracted_bcut9_rho2"], "cholis_seed": "fig6"},
    "giem": {"source": SKELETON, "foreground_labels": ["giem", "iso", "ps"],
             "seed_runs": ["global_systematics/bh_rho1_giem_only_seed"], "cholis_seed": "fig6"},
}
for _m in ("sa50_r12", "sa50_f98", "sa0_r12"):
    FG[_m] = {"source": f"r2_g3d_own_{_m}", "seed_runs": [f"pixelwise_r2/r2_g3d_own_{_m}"], "cholis_seed": "sa50_r12"}

PLAN = {
    2: [("fig6", "chzb", "split", ALL_BINS), ("sa50_r12", "chzb", "split", ALL_BINS)],
    3: [(m, "chzb", s, ALL_BINS) for m in ("sa50_f98", "sa0_r12") for s in ("halo", "nohalo")]
       + [(m, "ours_existing_nohalo", "nohalo", SIDE_BINS) for m in ("sa50_f98", "sa0_r12")],
    4: [(m, st, s, ALL_BINS) for m in ("so_z6", "giem") for st in ("ours", "chzb") for s in ("halo", "nohalo")],
}


def is_bubble(lab: str) -> bool:
    return "fb_pos" in lab or "fb_neg" in lab or lab.startswith(("cholis_", "chz_"))


def run_name(fg: str, tset: str, state: str, tag: str) -> str:
    if tset == "ours_existing_nohalo":
        return f"r2_g3d_nohalo_{fg}"
    if tset == "chzb" and state in ("halo", "nohalo") and fg in ("fig6", "sa50_r12"):
        rn = co.run_names(tag, fg)                      # the runs already queued (7526, 7527)
        return rn["data"] if state == "halo" else rn["nohalo"]
    s = "ours" if tset == "ours" else f"chzb{tag[:8]}"
    return f"r2_env_{fg}_{s}_{state}"


def source_config(root: Path, fg: str) -> dict:
    p = root / co.CFG_REL / f"{FG[fg]['source']}.json"
    if not p.exists():
        raise FileNotFoundError(p)
    return json.loads(p.read_text())


def labels_for(root: Path, fg: str, tset: str, state: str, tag: str) -> list[str]:
    src = source_config(root, fg)["labels"]
    spec = FG[fg]
    if "foreground_labels" in spec:
        fgl = list(spec["foreground_labels"])
        bub = []
    else:
        ren = spec.get("rename", {})
        labs = [ren.get(l, l) for l in src]
        fgl = [l for l in labs if l != HALO and not is_bubble(l) and l not in A5]
        bub = [l for l in labs if is_bubble(l)]
    if tset == "chzb":
        bub = list(co.builder_labels(tag)[c] for c in ("flat", "inner", "cocoons"))
    halo = {"halo": [HALO], "nohalo": [], "split": A5}[state]
    return fgl + halo + bub


def make_config(root: Path, fg: str, tset: str, state: str, tag: str) -> dict:
    run = run_name(fg, tset, state, tag)
    cfg = copy.deepcopy(json.loads((root / co.CFG_REL / f"{SKELETON}.json").read_text()))
    labels = labels_for(root, fg, tset, state, tag)
    for lab in labels:
        for suf in ("_counts.fits",):
            p = root / co.TPL_REL / f"mu_{lab}{suf}"
            if not p.exists():
                raise FileNotFoundError(f"template {p} missing")
    neg = (["nfw"] if state != "nohalo" else []) + (["fb_neg"] if any("fb_neg" in l for l in labels) else [])
    what = {"ours": "our bubbles for this foreground", "chzb": f"the production-grade Cholis set (tag {tag})"}[tset]
    cfg.update({
        "_comment": (f"Envelope fit (the scope note, template-set treatment, 28 Oct 2026): foreground {fg}, "
                     f"{what}, halo state {state}; published fig6 pixelwise setup (edep mask, |b| >= 10). "
                     "Written by robustness/cholis_bubbles/chz_envelope.py."),
        "name": f"pixelwise_{run}", "mcmc_dir": f"../pixelwise_r2/{run}",
        "init_from_dir": f"../global_systematics/{run}_seed", "negative_keys": neg or ["fb_neg"], "labels": labels})  # never empty (30 Oct)
    return cfg


def _fml_any(dirs, k):
    for d in dirs:
        for f in (d / f"mcmc_results_k{k:02d}.npz", d / f"global_fit_k{k:02d}.npz"):
            if f.exists():
                z = np.load(f, allow_pickle=True)
                return dict(zip([str(x) for x in z["labels"]], np.asarray(z["f_ml"], float))), f
    return {}, None


def write_seed(root: Path, fg: str, tset: str, state: str, tag: str, labels: list[str]) -> Path:
    """Seed f_ml per bin from, in order: the foreground's own fits (matching labels), the Cholis-set seed of
    the reference foreground (Cholis labels), the 2D split-halo Cholis fit (split pieces, else the halo value).
    Labels with no value are left out: run_mcmc then uses its default start for them (a seed only sets
    the starting point)."""
    run = run_name(fg, tset, state, tag)
    out = root / co.GSYS_REL / f"{run}_seed"
    out.mkdir(parents=True, exist_ok=True)
    own = [root / MCMC_REL / d for d in FG[fg]["seed_runs"]]
    ch = [root / co.GSYS_REL / co.run_names(tag, FG[fg]["cholis_seed"])["seed"]]
    split = [root / co.RUNS_REL / "r2_cholis_iii_data", root / co.GSYS_REL / "r2_cholis_seed_iii"]
    prov = {}
    for k in ALL_BINS:
        f_own, s_own = _fml_any(own, k)
        f_ch, s_ch = _fml_any(ch, k)
        f_sp, s_sp = _fml_any(split, k)
        vals, src = {}, {}
        for lab in labels:
            for f, s in ((f_own, s_own), (f_ch, s_ch), (f_sp, s_sp)):
                if lab in f and np.isfinite(f[lab]):
                    vals[lab], src[lab] = f[lab], str(s.relative_to(root))
                    break
            if lab in A5 and lab not in vals and HALO in f_own:
                vals[lab], src[lab] = f_own[HALO], f"{s_own.relative_to(root)} (halo value)"
        labs = [l for l in labels if l in vals]
        np.savez(out / f"mcmc_results_k{k:02d}.npz", labels=np.array(labs, dtype=object),
                 f_ml=np.array([vals[l] for l in labs]))
        prov[f"k{k:02d}"] = {"from": src, "default_start": [l for l in labels if l not in vals]}
    (out / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    return out


def cmd_plan_or_write(a, write: bool) -> int:
    root, tag = a.root, a.tag
    for item in a.items:
        rows, skipped = [], []
        for fg, tset, state, bins in PLAN[item]:
            run = run_name(fg, tset, state, tag)
            cfgp = root / co.CFG_REL / f"{run}.json"
            try:
                if tset == "ours_existing_nohalo":
                    if not cfgp.exists():
                        raise FileNotFoundError(cfgp)
                else:
                    cfg = make_config(root, fg, tset, state, tag)
                    if write:
                        if cfgp.exists() and json.loads(cfgp.read_text())["labels"] != cfg["labels"]:
                            raise SystemExit(f"{cfgp} exists with different labels; not overwritten")
                        if not cfgp.exists():
                            cfgp.write_text(json.dumps(cfg, indent=2) + "\n")
                        write_seed(root, fg, tset, state, tag, cfg["labels"])
            except FileNotFoundError as e:
                skipped.append(f"{fg}/{tset}/{state}: {e}")
                continue
            done = {k for k in bins if (root / co.RUNS_REL / run / f"mcmc_results_k{k:02d}.npz").exists()}
            rows += [(cfgp.relative_to(root).as_posix(), k, run) for k in bins if k not in done]
            print(f"item {item}: {run:48s} bins {[k for k in bins if k not in done]}")
        for s in skipped:
            print(f"item {item}: SKIPPED {s}")
        if write and rows:
            man = root / "jobs" / f"r2_manifest_ENV_item{item}.tsv"
            man.write_text(f"# config\tbin\trun   (envelope item {item}, the scope note 28 Oct 2026, chz_envelope.py)\n"
                           + "".join(f"{c}\t{k}\t{r}\n" for c, k, r in rows))
            print(f"  -> {man.relative_to(root)}: qsub -v MANIFEST={man.relative_to(root)} -t 1-{len(rows)} jobs/run_r2.qsub")
    return 0


def cmd_gates(a) -> int:
    """Items 1 and 2: the (ii) Asimov mock per headline foreground, its (ii) gate config, and the split gate
    config on the same mock; one manifest with all of them."""
    root, tag = a.root, a.tag
    lines = []
    for m in ("fig6", "sa50_r12"):
        class A: pass
        g = A(); g.root, g.tag, g.model = root, tag, m
        co.cmd_gate(g)
        rn = co.run_names(tag, m)
        acfg = json.loads((root / co.CFG_REL / f"{rn['asimov']}.json").read_text())
        lines += [(f"{(co.CFG_REL / (rn['asimov'] + '.json')).as_posix()}", k, rn["asimov"]) for k in co.GATE_BINS]
        split_run = run_name(m, "chzb", "split", tag)
        sp = root / co.CFG_REL / f"{split_run}.json"
        if not sp.exists():
            print(f"no split config {sp.name} (run `write --items 2` first); split gate for {m} skipped")
            continue
        scfg = json.loads(sp.read_text())
        gname = f"{split_run}_asimov"
        scfg.update({"_comment": scfg["_comment"] + f" ASIMOV GATE: fitted on the (ii) mock {acfg['counts']} "
                                                   "(halo at the fig6 truth): every split piece should return the truth.",
                     "name": f"pixelwise_{gname}", "mcmc_dir": f"../pixelwise_r2/{gname}", "counts": acfg["counts"]})
        (root / co.CFG_REL / f"{gname}.json").write_text(json.dumps(scfg, indent=2) + "\n")
        lines += [(f"{(co.CFG_REL / (gname + '.json')).as_posix()}", k, gname) for k in co.GATE_BINS]
    man = root / "jobs" / f"r2_manifest_CHZB_{tag[:8]}_gates.tsv"
    man.write_text("# config\tbin\trun   (gates for the production-grade Cholis set: (ii) halo within 1 sigma of the fig6 "
                   "truth at k04-k06; split: every piece within 1 sigma of the truth; N/tau >= 50)\n"
                   + "".join(f"{c}\t{k}\t{r}\n" for c, k, r in lines))
    print(f"{man.relative_to(root)}: {len(lines)} tasks")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--tag", default=co.PUBLISHED_TAG)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("plan", "write"):
        p = sub.add_parser(n)
        p.add_argument("--items", nargs="*", type=int, default=[2, 3, 4], choices=[2, 3, 4])
    sub.add_parser("gates")
    a = ap.parse_args(argv)
    if a.cmd == "gates":
        return cmd_gates(a)
    return cmd_plan_or_write(a, a.cmd == "write")


if __name__ == "__main__":
    raise SystemExit(main())
