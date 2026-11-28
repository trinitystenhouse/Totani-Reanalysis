#!/usr/bin/env python3
"""Injected electrons in both setups (halo alone, halo + bubble interior): configs and manifests only.

Written 17 Nov 2026.
NOTHING IS RUN OR SUBMITTED by this file. It writes pixelwise configs and manifests, as ie_envelope.py and
bubble_interior.py do, from the mini repo root (or --root).

    python3 Totani_reanalysis/robustness/injected_electrons/ie_two_setups.py --root <mini repo root> configs
    python3 Totani_reanalysis/robustness/injected_electrons/ie_two_setups.py --root <mini repo root> configs --validation

Setups (S): H = halo alone (the member's own config), IO = halo + free flat interior, our outline (fb_flat),
            IE = halo + free flat interior, outline E (chz_flat_44c35636_psf). The CHZ-set members have no IO / IE,
            because their template set already holds a free flat bubble (bubble_interior/the scope note, addition 8 Nov).
Members (M): fig6_ours, sa50r12_ours, fig6_chz, sa50r12_chz (the ie_envelope.py members).
Templates (T): L6 = hardic_bulge_burst_l_psf (lambda 6 kpc), M3 = hardic_bulge_burst_m_psf (3 kpc). Semi-analytic: the
            GALPROP templates failed their step test (NOTES 32f), so none exists.
States: h   halo kept, injected free per bin and >= 0 (the published co-fit, gives the halo survival)
        noh halo removed, injected free per bin and >= 0 (the replacement: injected in place of the halo)
        hs  halo kept, injected free per bin and of EITHER sign (feeds the single-normalisation test, stage 2, and the gate)
        asimov  = hs on the Asimov mock, k04-k06 only (the gate, read before any data fit)
Run id: r2_ie2_<M>_<S>_<T>_<state>.   Validation (fixed-theta, direct) run id: r2_ie2v_<M>_<S>_<T>_th<theta>.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

CFG_REL = Path("Totani_reanalysis/mcmc/configs")
TPL_REL = Path("fermi_data/totani/processed/templates")
MOCK_FIG6 = "fermi_data/totani/processed/mock_r2/asimov_fig6_counts.fits"

# member -> (halo config, no-halo config, Asimov config or None, mock path for an Asimov config built from the halo config)
MEMBERS = {
    "fig6_ours": ("r2_mask_default", "r2_fig4_edep", None, MOCK_FIG6),
    "sa50r12_ours": ("r2_g3d_own_sa50_r12", "r2_g3d_nohalo_sa50_r12", "r2_g3d_asimov_sa50_r12", None),
    "fig6_chz": ("r2_chzb_44c35636_ii_fig6", "r2_chzb_44c35636_ii_nohalo_fig6", None, None),
    "sa50r12_chz": ("r2_chzb_44c35636_ii_sa50_r12", "r2_chzb_44c35636_ii_nohalo_sa50_r12", None, None),
}
CHZ_MEMBERS = ("fig6_chz", "sa50r12_chz")
INTERIOR = {"IO": "fb_flat", "IE": "chz_flat_44c35636_psf"}
# interior runs that already exist (bubble_interior), used only as the seed directory
INTERIOR_SEED = {("fig6_ours", "IO"): "r2_bint_fbflat_{s}", ("fig6_ours", "IE"): "r2_bint_chzflatE_{s}",
                 ("sa50r12_ours", "IO"): "r2_bintenv_sa50_r12_{s}"}
TEMPLATES = {"L6": "hardic_bulge_burst_l_psf", "M3": "hardic_bulge_burst_m_psf"}
STATES = ("h", "noh", "hs")
GATE_BINS = (4, 5, 6)
ALL_BINS = tuple(range(13))
# direct fixed-theta validation of the stage-2 surface: fig6_ours, setup H, L6; bins where the penalty builds (k01 2.6, k03 7.3 GeV) and the peak
VALID_BINS = (1, 3, 5)
VALID_THETAS = (0.0, 0.3, 1.0)
THETA_WINDOW = 0.005       # fixed-theta runs hold the coefficient inside +-0.5% of theta (+-1e-6 at theta = 0)


def is_halo(label: str) -> bool:
    return str(label).lower().startswith("nfw")


def setups_for(member: str) -> tuple[str, ...]:
    return ("H",) if member in CHZ_MEMBERS else ("H", "IO", "IE")


def run_id(member: str, setup: str, tpl: str, state: str) -> str:
    return f"r2_ie2_{member}_{setup}_{tpl}_{state}"


def valid_run_id(member: str, setup: str, tpl: str, theta: float) -> str:
    return f"r2_ie2v_{member}_{setup}_{tpl}_th{theta:g}".replace(".", "p")


def _read(root: Path, name: str) -> dict:
    p = root / CFG_REL / f"{name}.json"
    if not p.exists():
        raise SystemExit(f"missing base config {p}")
    return json.loads(p.read_text())


def base_config(root: Path, member: str, setup: str, state: str) -> tuple[dict, str, str]:
    """The setup's config WITHOUT the injected template. Returns (config, base run name, seed run name).
    state 'noh' removes the halo; 'asimov' keeps it and points at the mock (None if no Asimov config exists)."""
    halo, nohalo, asim, mock = MEMBERS[member]
    if state == "noh":
        cfg, name = _read(root, nohalo), nohalo
    elif state == "asimov":
        if asim is not None:
            cfg, name = _read(root, asim), asim
        elif mock is not None:
            cfg, name = _read(root, halo), halo
            cfg["counts"] = f"../../../{mock}"
        else:
            return {}, "", ""
    else:
        cfg, name = _read(root, halo), halo
    cfg = copy.deepcopy(cfg)
    seed = name
    if setup in INTERIOR:
        lab = INTERIOR[setup]
        if lab in cfg["labels"]:
            raise SystemExit(f"{name} already carries {lab}")
        cfg["labels"] = list(cfg["labels"]) + [lab]
        cfg["negative_keys"] = list(cfg.get("negative_keys", [])) + [lab]
        s = {"noh": "nohalo", "asimov": "asimov"}.get(state, "halo")
        pat = INTERIOR_SEED.get((member, setup))
        if pat and state != "asimov":
            seed = pat.format(s=s)
    return cfg, name, seed


def make_config(root: Path, member: str, setup: str, tpl: str, state: str, run: str | None = None,
                theta: float | None = None) -> dict | None:
    """Setup config plus the injected template. None when the base (an Asimov config) does not exist."""
    label = TEMPLATES[tpl]
    cfg, base, seed = base_config(root, member, setup, "asimov" if state == "asimov" else ("noh" if state == "noh" else "h"))
    if not cfg:
        return None
    if label in cfg["labels"]:
        raise SystemExit(f"{base}: already carries {label}")
    cfg["labels"] = list(cfg["labels"]) + [label]
    neg = list(cfg.get("negative_keys", []))
    if state == "noh":
        neg = [k for k in neg if not k.lower().startswith("nfw")]
    clash = [k for k in neg if k and k.lower() in label.lower()]
    if clash:
        raise SystemExit(f"negative_keys {clash} would match {label}: its sign must be chosen on purpose")
    if state in ("hs", "asimov"):
        neg.append(label)          # injected may take either sign
    if not neg:
        neg = ["fb_neg"]           # an empty list hangs the runner (as ie_envelope.py)
    if state != "noh" and not any(is_halo(x) for x in cfg["labels"]):
        raise SystemExit(f"{base}: no halo label (nfw*) in {cfg['labels']}")
    run = run or run_id(member, setup, tpl, state)
    kind = {"h": "halo kept, injected free per bin and >= 0", "noh": "halo removed, injected free per bin and >= 0 (replacement)",
            "hs": "halo kept, injected free per bin, either sign (single-normalisation surface)",
            "asimov": "Asimov gate: sign-free injected on the mock, injected truth 0"}[state]
    cfg.update(negative_keys=neg, name=f"pixelwise_{run}", mcmc_dir=f"../pixelwise_r2/{run}",
               init_from_dir=f"../pixelwise_r2/{seed}")
    if theta is not None:
        w = THETA_WINDOW * theta if theta > 0 else 1e-6
        cfg["component_bounds"] = {label: [theta - w, theta + w]}
        kind = (f"VALIDATION, coefficient held at theta = {theta:g} (1e52 erg) by component_bounds. PROVISIONAL: the unit "
                f"of the pixelwise coefficient against theta must be confirmed with --dry-run before any run")
    cfg["_comment"] = (f"Injected electrons in both setups (injected_electrons/the scope note): member {member}, "
                       f"setup {setup}, template {label}, {kind}. Base {base}. Written by ie_two_setups.py, never run when written.")
    return dict(sorted(cfg.items(), key=lambda kv: (not kv[0].startswith("_"), kv[0])))


def plan(include_chz_gate: bool = True):
    """Yield (member, setup, tpl, state, bins) for the full design, gate tasks first."""
    rows = []
    for m in MEMBERS:
        for s in setups_for(m):
            for t in TEMPLATES:
                rows.append((m, s, t, "asimov", GATE_BINS))
                for st in STATES:
                    rows.append((m, s, t, st, ALL_BINS))
    rows.sort(key=lambda r: 0 if r[3] == "asimov" else 1)
    return rows


def cmd_configs(a) -> int:
    root = Path(a.root)
    cfgdir = root / CFG_REL
    lines, missing = [], []
    if a.validation:
        for th in VALID_THETAS:
            run = valid_run_id("fig6_ours", "H", "L6", th)
            cfg = make_config(root, "fig6_ours", "H", "L6", "hs", run=run, theta=th)
            (cfgdir / f"{run}.json").write_text(json.dumps(cfg, indent=2) + "\n")
            lines += [f"{(CFG_REL / (run + '.json')).as_posix()}\t{k}\t{run}" for k in VALID_BINS]
        tag, head = "IE2V", "direct fixed-theta validation of the stage-2 surface, fig6_ours H L6, k01 k03 k05; PROVISIONAL units"
    else:
        for m, s, t, st, bins in plan():
            run = run_id(m, s, t, st)
            cfg = make_config(root, m, s, t, st)
            if cfg is None:
                missing.append(run)
                continue
            (cfgdir / f"{run}.json").write_text(json.dumps(cfg, indent=2) + "\n")
            lines += [f"{(CFG_REL / (run + '.json')).as_posix()}\t{k}\t{run}" for k in bins]
        tag, head = "IE2", "injected electrons in both setups; gate tasks (Asimov, k04-k06) first"
    man = root / "jobs" / f"r2_manifest_{tag}.tsv"
    man.write_text(f"# config\tbin\trun   ({head}; written by ie_two_setups.py, NOT submitted)\n" + "\n".join(lines) + "\n")
    print(f"wrote {len(lines)} tasks -> {man}")
    if missing:
        (root / "jobs" / "r2_manifest_IE2_missing_gates.txt").write_text("\n".join(missing) + "\n")
        print(f"{len(missing)} Asimov gate configs NOT written (no mock for that member): see r2_manifest_IE2_missing_gates.txt")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="mini repo root")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("configs")
    p.add_argument("--validation", action="store_true", help="the 9-task fixed-theta validation instead of the main design")
    a = ap.parse_args(argv)
    return {"configs": cmd_configs}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
