#!/usr/bin/env python3
r"""
Disk-cut scan: per-bin likelihood improvement of the halo template vs ROI.

The question
------------
Fig. 2 panel (d) asks whether the halo template earns its likelihood in the
20 GeV halo band or in the GCE band. Disk-excluded, the answer is the halo band:
a broad bump peaking near 10-20 GeV. Disk-included, a huge spike appears at
~4 GeV instead, and both rho^2 and rho^2.5 chase the GCE.

This scan runs that same diagnostic at every inner latitude cut from 10 down to
1 degree, for each GALPROP variant, for both halo profiles. The output is
d lnL per energy bin, integrated separately over the GCE band and the halo band,
as a function of the cut. That separates three things a raw amplitude scan
cannot:

  1. the halo dying                -> halo-band d lnL collapses
  2. the template switching jobs   -> GCE-band d lnL grows while halo-band falls
  3. foreground mismodelling       -> happens at different cuts in different
                                      cosmic-ray source distributions

WHAT GETS RUN
-------------
Three fits per (parent, cut), because d lnL is only meaningful between two fits
over the SAME pixels:

  rho2      halo template, emissivity ~ rho^2
  rho2p5    halo template, emissivity ~ rho^2.5
  nohalo    identical label set with the halo template removed

The cut = 10 row is regenerated rather than taken from the published fits, so
every row of the curve is produced by the same code path.

NO-HALO CONVENTION, READ THIS
-----------------------------
The published no-halo fit (gce_global_fig4.json) sets negative_keys to null,
while the halo fits set ["nfw", "fb_neg"]. Differencing those two compares fits
that differ in more than the halo template: fb_neg is free to go negative in one
and not the other, which inflates d lnL. Here the no-halo counterpart keeps
negative_keys = ["fb_neg"], so it differs from its halo partner by the halo
template and nothing else. Pass --fig4-convention to reproduce the published
choice instead, and expect slightly larger d lnL if you do.

MODELLING GAP TO STATE WHEN REPORTING
-------------------------------------
There is no GCE template in any of these fits. Below about 10 degrees nothing
but the halo can absorb the inner-Galaxy excess, so a halo template that starts
earning its likelihood in the GCE band is the expected behaviour of an
under-specified model. That is the finding, not a refutation of the halo.
Re-running with a GCE template added is the natural follow-up and is NOT
config-only.

Group is diskcut_scan, which is not in FOREGROUND_GROUPS in
propagate_systematics.py, so none of this can leak into the published band.

Usage
-----
    python3 mcmc/write_diskcut_scan_configs.py --runner run_diskcut_scan.sh
    python3 mcmc/write_diskcut_scan_configs.py --parents all      # 15 parents
    python3 mcmc/write_diskcut_scan_configs.py --cuts 10 9 8 7    # subset
    python3 mcmc/write_diskcut_scan_configs.py --profiles rho2    # skip rho2.5
    python3 mcmc/write_diskcut_scan_configs.py --commands
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = HERE / "configs" / "systematics"
FIGCFG = HERE.parent / "figures" / "configs" / "systematics"

PARENTS_DEFAULT = ["baseline_rho2",
                   "iem_sl_z6_bubbles_reextracted",
                   "iem_so_z6_bubbles_reextracted"]

PARENTS_ALL = ["baseline_rho2"] + [
    f"iem_{t}_bubbles_reextracted" for t in
    ("sl_z4", "sl_z6", "sl_z8", "sl_z10", "sl_z6_c5", "sl_z6_r20", "sl_z6_tinf",
     "ss_z4", "ss_z6", "ss_z10", "sy_z4", "sy_z6", "sy_z10", "so_z6")]

RHO2 = "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno"
RHO25 = "nfw_NFW_g1_rho2.5_rs21_R08_rvir402_ns2048_normpole_pheno"

# suffix -> (halo template label or None for the no-halo baseline, description)
PROFILES = {
    "rho2":   (RHO2,  "NFW rho^2 halo template"),
    "rho2p5": (RHO25, "NFW rho^2.5 halo template"),
    "nohalo": (None,  "no halo template, the d lnL baseline"),
}

# cut 0 is NOT redundant: |lat| >= 0 is a no-op, so it is mathematically
# identical to include_disk=True and reproduces the published disk-INCLUDED
# configuration. Without it the scan stops one degree short of the endpoint
# and misses the innermost strip, where most of the GCE lives.
CUTS_DEFAULT = [10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
ROI_LAT = 60.0
GROUP = "diskcut_scan"


def retarget_labels(labels, new_halo):
    """Swap whichever nfw_* entry is present for new_halo, or drop it."""
    out = [l for l in labels if not str(l).startswith("nfw_")]
    if new_halo is None:
        return out
    # keep the halo in the same slot the parent used, for readability
    idx = next((i for i, l in enumerate(labels) if str(l).startswith("nfw_")), len(out))
    out.insert(min(idx, len(out)), new_halo)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--commands", action="store_true")
    p.add_argument("--out-manifest", type=Path,
                   default=CFG / "manifest_diskcut_scan.json")
    p.add_argument("--parents", nargs="+", default=None)
    p.add_argument("--cuts", nargs="+", type=float, default=None)
    p.add_argument("--profiles", nargs="+", default=None,
                   choices=sorted(PROFILES),
                   help="default is all three; nohalo is required for d lnL.")
    p.add_argument("--roi-lat", type=float, default=ROI_LAT)
    p.add_argument("--fig4-convention", action="store_true",
                   help="no-halo fit uses negative_keys=null, as the published "
                        "fig4 does. See the note in this file's docstring.")
    p.add_argument("--runner", type=Path, default=None)
    a = p.parse_args(argv)

    parents = PARENTS_DEFAULT
    if a.parents:
        parents = PARENTS_ALL if a.parents == ["all"] else a.parents
    cuts = a.cuts if a.cuts else CUTS_DEFAULT
    profiles = a.profiles if a.profiles else list(PROFILES)
    if "nohalo" not in profiles:
        print("[warn] 'nohalo' not requested: d lnL cannot be formed without it.")

    made = []
    for parent in parents:
        src = CFG / f"{parent}.json"
        psrc = FIGCFG / f"{parent}.json"
        if not src.exists():
            print(f"[skip] missing parent config: {src}")
            continue
        base = json.loads(src.read_text())
        pbase = json.loads(psrc.read_text()) if psrc.exists() else None

        for cut in cuts:
            ctag = f"{cut:g}".replace(".", "p")
            for prof in profiles:
                halo, why = PROFILES[prof]
                name = f"{parent}_bcut{ctag}_{prof}"
                c = copy.deepcopy(base)
                c["name"] = f"systematics_{name}"
                c["systematics_group"] = GROUP
                c["description"] = (
                    f"Disk-cut scan. Parent {parent}, |b| >= {cut:g} deg, outer "
                    f"ROI {a.roi_lat:g} deg, {why}. Diagnostic only, no GCE "
                    "template, not part of the foreground band.")
                c["global_dir"] = f"../../global_systematics/{name}"
                c["mcmc_dir"] = f"../../global_systematics/{name}"
                c["plot_configs"] = [f"../../../figures/configs/systematics/{name}.json"]
                c["disk_cut"] = float(cut)
                c["roi_lat"] = float(a.roi_lat)
                c["include_disk"] = False
                c["labels"] = retarget_labels(base.get("labels", []), halo)
                if halo is None:
                    if a.fig4_convention:
                        c["negative_keys"] = None
                    else:
                        c["negative_keys"] = [k for k in (base.get("negative_keys") or [])
                                              if k != "nfw"] or None

                if not a.commands:
                    (CFG / f"{name}.json").write_text(json.dumps(c, indent=2) + "\n")
                    if pbase is not None:
                        pc = copy.deepcopy(pbase)
                        pc["mcmc_dir"] = f"../../../mcmc/global_systematics/{name}"
                        pc["outdir"] = f"../../plots_global_systematics/{name}"
                        pc["disk_cut"] = float(cut)
                        pc["roi_lat"] = float(a.roi_lat)
                        # The plot config carries its own label list and the
                        # plotter asserts len(template_labels) == len(labels).
                        # Retarget it exactly as the fit config, or the no-halo
                        # runs die with "template_labels length 8 != labels 9".
                        if "labels" in pc:
                            pc["labels"] = retarget_labels(pc["labels"], halo)
                        if "template_labels" in pc:
                            pc["template_labels"] = retarget_labels(
                                pc["template_labels"], halo)
                        (FIGCFG / f"{name}.json").write_text(json.dumps(pc, indent=2) + "\n")
                made.append(dict(name=name, group=GROUP, parent=parent, profile=prof,
                                 halo_label=halo, disk_cut=float(cut),
                                 roi_lat=float(a.roi_lat),
                                 config=f"mcmc/configs/systematics/{name}.json"))

    if not a.commands:
        a.out_manifest.write_text(json.dumps({"variants": made}, indent=2) + "\n")
        print(f"wrote {len(made)} fit configs to {CFG}")
        print(f"wrote manifest {a.out_manifest}")

    cmds = [f"python3 mcmc/run_global_from_config.py --config {m['config']}" for m in made]

    if a.runner and not a.commands:
        lines = ["#!/usr/bin/env bash",
                 "# Disk-cut scan: d lnL of the halo template vs inner latitude cut.",
                 "# Three fits per (parent, cut): rho2, rho2.5, nohalo.",
                 "# run_global_from_config.py is the DETERMINISTIC path. It writes",
                 "# mcmc_results_k??.npz plus a full-precision mcmc_results_k??.txt",
                 "# carrying 'Log-likelihood (ML)', which is what the report reads.",
                 "# One failure must not cost the other 89 fits, so this does NOT",
                 "# set -e. Failures are counted and listed at the end.",
                 "set -uo pipefail",
                 'cd "$(dirname "$0")"',
                 'LOG=logs/diskcut_scan.log; mkdir -p logs; : > "$LOG"',
                 "FAILED=()",
                 f"echo 'running {len(cmds)} deterministic fits'", ""]
        for i, (cmd, m) in enumerate(zip(cmds, made), 1):
            lines.append(f"echo \"[{i}/{len(cmds)}] {m['name']}\" | tee -a \"$LOG\"")
            lines.append(f'if ! {cmd} >> "$LOG" 2>&1; then FAILED+=("{m["name"]}"); '
                         f'echo "  FAILED, continuing"; fi')
        lines += ["",
                  'if [ ${#FAILED[@]} -gt 0 ]; then',
                  '  echo "${#FAILED[@]} fit(s) failed:"',
                  '  printf "  %s\\n" "${FAILED[@]}"',
                  '  echo "see $LOG"',
                  "else", "  echo 'all fits completed'", "fi",
                  "echo 'now:'",
                  "echo '  python3 systematics/diskcut_scan_report.py --plot --panels'"]
        a.runner.write_text("\n".join(lines) + "\n")
        a.runner.chmod(0o755)
        print(f"wrote runner {a.runner}  ({len(cmds)} fits)")

    print(f"\n# ---- {len(cmds)} fits, from the repo root ----")
    for cmd in cmds[:6]:
        print(cmd)
    if len(cmds) > 6:
        print(f"# ... and {len(cmds)-6} more; use --runner to get them all in a script")
    print("\n# ---- then ----")
    print("python3 systematics/diskcut_scan_report.py --plot")


if __name__ == "__main__":
    main()
