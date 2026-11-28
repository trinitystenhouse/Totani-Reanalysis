#!/usr/bin/env python3
r"""
The envelope table and the sideband comparison (brief B4, the scope note, the scope note
"Template-set treatment").

HEADLINE (decided 28 Oct): the range across admissible foregrounds and bubble template sets, no set chosen.
The energy sidebands are supporting information only: which set they prefer, deciding nothing.

Members are foreground x template set, built from the run names in results_registry.yaml (never by hand):
  ours            our fb_pos / fb_neg (fig6: r2_mask_default / r2_fig4_edep, 2D envelope runs r2_env_<fg>_ours_*,
                  v57 own fits r2_g3d_own_<m> / r2_g3d_nohalo_<m>)
  cholis_public   the Cholis, Hu & Zhong public 0.25 deg maps (PRELIMINARY): r2_cholis_ii_*, r2_cholis3d_ii_*
  cholis_44c35636 production grade, published geometry: r2_chzb_44c35636_ii_*, r2_env_<fg>_chzb44c35636_*
  cholis_a179500e production grade, Stage G re-fitted geometry (SA50 R12): r2_chzb_a179500e_ii_*

2D IEM grid: the 13 other 2D GALPROP models of the Fig. 7 disk-cut scan
(the cluster job 23981, |b| >= 10, our bubbles re-extracted per model), as members "<model>/ours" (model without "iem_").
Their fits stay where they were pulled (halo-excess/cluster/.../pixelwise_diskcut/iem_<model>_bubbles_reextracted_bcut10_
{rho2,nohalo}). The chain cache holds symlinks r2_scan10_<model>_{rho2,nohalo} to them (no data copied or renamed), and
the registry test SCAN10 lists those names. They have bins k00-k09 only. The N/tau of a symlinked run is looked up under
the scan's own run name, the name its cluster log prints (scan_aliases, alias_n_tau).

A member is READ only if its gate passes: the registry's Asimov check for that run, or for the envelope runs
without an Asimov of their own, the CHZB44 (ii) gates (as the ENV entry says). An ungated member appears as
"pending" with what it waits on, and no number. Convergence: a bin with N/tau < 50 is reported and not quoted, a bin
with no cached log is flagged "N/tau unknown".

Subcommands (from Totani_reanalysis/):
  table       ENVELOPE.json and ENVELOPE.md (members grouped by foreground family, fig6-ours first)
  sidebands   the no-halo sideband comparison between sets (also part of `table`)
  plot        the money plot, through make_money_plots.py --analysis envelope

Admissibility labels come from envelope/admissibility.yaml.
Pole convention E^2 dN/dE [MeV cm^-2 s^-1 sr^-1], J_pole = 8.93e14 Msun^2 kpc^-5. 2 Delta lnL is a diagnostic,
never a significance. Statistical only, template-level.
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
sys.path.insert(0, str(ROB / "common"))

BAND = (4, 5, 6)                       # 10-40 GeV
SIDE_LOW, SIDE_HIGH = (0, 1, 2), (8, 9, 10, 11, 12)
ALL_BINS = tuple(range(13))
MIN_N_TAU = 50.0
DEFAULT_LABEL = "admissible, PROPOSED"
OUT_JSON, OUT_MD = HERE / "ENVELOPE.json", HERE / "ENVELOPE.md"
ADMISSIBILITY = HERE / "admissibility.yaml"

FIG6_OURS = ("r2_mask_default", "r2_fig4_edep")
SETS = {
    "ours": "our fb_pos / fb_neg",
    "cholis_public": "Cholis set, public maps (PRELIMINARY)",
    "cholis_44c35636": "Cholis set, production grade, published geometry (44c35636)",
    "cholis_a179500e": "Cholis set, production grade, re-fitted geometry (a179500e)",
}
SET_ORDER = list(SETS)
GRID_FAMILY = "2D IEM grid (Fig. 7 scan, k00-k09)"
FAMILY_ORDER = ["fig6", "2D band edge", GRID_FAMILY, "v57 SA50 R12", "v57 SA50 F98 and SA0 R12", "v57 other"]
GRID_RUN_RE = re.compile(r"r2_scan10_(.+)_(rho2|nohalo)")      # symlinks in the chain cache, registry test SCAN10
GRID_FG_RE = re.compile(r"s[lsy]_z\d+(?:_[a-z0-9]+)?")          # sl_*, ss_*, sy_* 2D models (so_z6 is the band edge)
GRID_BINS = tuple(range(10))
GRID_CAVEAT = ("bins k00-k09 only (Fig. 7 disk-cut scan fit, job 23981, |b| >= 10): k10-k12 were not fitted, so sums over "
               "all common bins and chi^2/nu are not comparable with the 13-bin members")
SIDEBAND_NOTE = ("The low-energy shoulder (0.05 of the 10-40 GeV band on the baseline, 0.57 on OB-star) means k00-k02 "
                 "are not strictly signal-free. Supporting information only, deciding nothing.")
C1 = ("their best-fit edges not reproduced with their method: C1 on our setup +292 vs their -572; C2D in their setup (3 Nov 2026) outline E vs Su2010 +156/+212 vs their -444/-572, V3-V5 at 38-49% of theirs")
D2 = "GALPROP v57 validation (D2) not passed"


# ----------------------------------------------------------------------------- members from the registry

def registry_runs(reg: dict) -> set[str]:
    runs = set()
    for t in reg["tests"].values():
        runs |= set(t.get("runs") or {}) | set(t.get("extra_runs") or {})
    return runs


def family_of(fg: str) -> str:
    if GRID_FG_RE.fullmatch(fg):
        return GRID_FAMILY
    if fg == "fig6":
        return "fig6"
    if fg in ("so_z6", "giem"):
        return "2D band edge"
    if fg == "sa50_r12":
        return "v57 SA50 R12"
    if fg in ("sa50_f98", "sa0_r12"):
        return "v57 SA50 F98 and SA0 R12"
    return "v57 other"


def is_3d(fg: str) -> bool:
    return family_of(fg).startswith("v57")


def members_from_registry(reg: dict) -> list[dict]:
    """Every (foreground, set) whose halo run and no-halo twin are both in the registry."""
    R = registry_runs(reg)
    found: dict[tuple[str, str], dict] = {}

    def add(fg, st, halo, nohalo, gate_rule, **extra):
        if halo in R and nohalo in R:
            found[(fg, st)] = {"foreground": fg, "set": st, "halo_run": halo, "nohalo_run": nohalo,
                               "gate_rule": gate_rule, **extra}

    add("fig6", "ours", *FIG6_OURS, ("tests", ["C", "A8F"]))
    add("fig6", "cholis_public", "r2_cholis_ii_data", "r2_cholis_ii_nohalo_data", ("tests", ["A8"]))
    for r in sorted(R):
        if r.endswith("_R085"):
            continue   # B12 runs (Sun at 8.5 kpc): compared with the same member at 8.0 in r085_3d, never mixed in (registry R085_3D_*)
        m = re.fullmatch(r"r2_g3d_own_(.+)", r)
        if m:
            fg = m.group(1)
            add(fg, "ours", r, f"r2_g3d_nohalo_{fg}", ("check", "D3", f"r2_g3d_asimov_{fg}"))
        m = GRID_RUN_RE.fullmatch(r)
        if m and m.group(2) == "rho2" and GRID_FG_RE.fullmatch(m.group(1)):
            fg = m.group(1)
            # no Asimov of their own: the same rule as the other 2D envelope runs (so_z6/ours), which use the same templates
            add(fg, "ours", r, f"r2_scan10_{fg}_nohalo", ("env",), grid=True)
        m = re.fullmatch(r"r2_env_(.+)_ours_halo", r)
        if m:
            fg = m.group(1)
            add(fg, "ours", r, f"r2_env_{fg}_ours_nohalo", ("env",))
        m = re.fullmatch(r"r2_env_(.+)_chzb([0-9a-f]{8})_halo", r)
        if m:
            fg, tag = m.groups()
            add(fg, f"cholis_{tag}", r, f"r2_env_{fg}_chzb{tag}_nohalo", ("env",))
        m = re.fullmatch(r"r2_chzb_([0-9a-f]{8})_ii_(?!nohalo_|asimov_)(.+)", r)
        if m:
            tag, fg = m.groups()
            gate = ("check", {"44c35636": "CHZB44", "a179500e": "CHZB_A179"}.get(tag, "CHZB_B6"), f"r2_chzb_{tag}_ii_asimov_{fg}")
            add(fg, f"cholis_{tag}", r, f"r2_chzb_{tag}_ii_nohalo_{fg}", gate)
        m = re.fullmatch(r"r2_cholis3d_ii_(?!nohalo_)(.+)", r)
        if m:
            fg = m.group(1)
            add(fg, "cholis_public", r, f"r2_cholis3d_ii_nohalo_{fg}", ("check", "DA8", "r2_cholis3d_asimov_ii"))
    out = []
    for (fg, st), m in found.items():
        m["id"] = f"{fg}/{st}"
        m["family"] = family_of(fg)
        m["grid"] = bool(m.get("grid"))
        m["set_name"] = SETS.get(st, st)
        m["preliminary"] = st == "cholis_public"
        cav = []
        if is_3d(fg):
            cav.append(D2)
        if st.startswith("cholis_"):
            cav.append(C1)
        if st in ("cholis_a179500e", "cholis_33177cef", "cholis_fb69381f"):
            cav.append("geometry re-derived by us (re-fitted on our data at 0.125 deg); their best-fit edges were not reproduced in 2D with their method")
        if st == "cholis_public":
            cav.append("PRELIMINARY: public maps, one spectral shape, 0.25 deg")
        if m["grid"]:
            cav.append(GRID_CAVEAT)
        m["caveats"] = cav
        out.append(m)
    out.sort(key=lambda m: (FAMILY_ORDER.index(m["family"]), m["foreground"],
                            SET_ORDER.index(m["set"]) if m["set"] in SET_ORDER else 99, m["set"]))
    return out


def scan_aliases(cache: Path | None = None) -> dict[str, str]:
    """r2_scan10_* symlink in the chain cache -> the scan run folder it points at (the run name its cluster log prints)."""
    import os
    if cache is None:
        import rpaths as RP
        cache = RP.CACHE
    out = {}
    if not Path(cache).is_dir():
        return out
    for p in Path(cache).iterdir():
        if GRID_RUN_RE.fullmatch(p.name) and p.is_symlink():
            out[p.name] = Path(os.readlink(p)).name
    return out


def alias_n_tau(n_tau: dict, aliases: dict[str, str]) -> dict:
    """Copy of the (run, k) -> N/tau table with each alias given its target's values (a value under the alias wins)."""
    out = dict(n_tau)
    for alias, target in aliases.items():
        for (run, k), v in n_tau.items():
            if run == target:
                out.setdefault((alias, k), v)
    return out


def admissibility(member: dict, table: dict | None) -> str:
    table = table or {}
    return (table.get("members") or {}).get(member["id"]) or (table.get("sets") or {}).get(member["set"]) \
        or (table.get("foregrounds") or {}).get(member["foreground"]) or table.get("default") or DEFAULT_LABEL


# ----------------------------------------------------------------------------- gates

class GateBook:
    """Which gates pass. keys: ("check", test, asimov_run) and ("test", test). Built from the registry and the
    cached results with collect_results (Asimov chains and logs only), or injected for tests."""

    def __init__(self, passes: dict | None = None, reg: dict | None = None, checks: dict | None = None):
        self.passes = passes or {}
        self.reg = reg
        self.checks = checks or {}          # test -> list of check runs that have labels == halo (for the ENV rule)

    @classmethod
    def from_registry(cls, reg: dict, year2=None):
        import collect_results as cr
        year2 = year2 or cr.YEAR2
        logs = cr.all_logs(reg, year2)
        cache = cr.ypath(reg, "cache", year2)
        passes, checks = {}, {}
        for tid, t in reg["tests"].items():
            g = t.get("gate") or {}
            if g.get("type") not in ("asimov_pulls", "convergence", "default_rerun"):
                continue
            st = cr.test_status(reg, tid, year2, logs=logs)
            if g["type"] == "asimov_pulls":
                passes[("test", tid)] = bool(cr.evaluate_gate(reg, tid, st, year2).get("proceed"))
                for chk in g["checks"]:
                    t2 = copy.deepcopy(t)
                    t2["gate"]["checks"] = [chk]
                    reg2 = copy.deepcopy(reg)
                    reg2["tests"][tid] = t2
                    passes[("check", tid, chk["run"])] = bool(cr.gate_asimov(reg2, t2, st, cache)["pass"])
                    if chk.get("labels") == "halo":
                        checks.setdefault(tid, []).append(chk["run"])
            else:
                res = cr.evaluate_gate(reg, tid, st, year2)
                passes[("test", tid)] = bool(res.get("proceed", res["pass"]))
        return cls(passes, reg, checks)

    def resolve(self, rule: tuple, reg_checks_known=True) -> tuple[bool, list[str]]:
        """(passes, what it waits on)."""
        kind = rule[0]
        if kind == "check":
            key = rule
            if key not in self.passes:
                return False, [f"no gate defined for {rule[2]} in {rule[1]}"]
            return self.passes[key], ([] if self.passes[key] else [f"{rule[1]} gate {rule[2]}"])
        if kind == "tests":
            waits = [f"{t} gate" for t in rule[1] if not self.passes.get(("test", t))]
            return not waits, waits
        if kind == "env":
            runs = self.checks.get("CHZB44", [])
            if not runs:
                return False, ["CHZB44 (ii) gates (not defined)"]
            waits = [f"CHZB44 gate {r}" for r in runs if not self.passes.get(("check", "CHZB44", r))]
            return not waits, waits
        return False, ["unknown gate rule"]


# ----------------------------------------------------------------------------- reading a gated member

class Reader:
    """What the table reads. Defaults to money_plot (cache, laptop runs, published); tests inject another."""

    def __init__(self, M=None, sky=None, n_tau: dict | None = None):
        if M is None:
            import money_plot as M  # noqa: N811
        self.M = M
        self._sky = sky
        self.n_tau = n_tau or {}

    @property
    def sky(self):
        if self._sky is None:
            self._sky = self.M.Sky()
        return self._sky

    def bins(self, run):
        return self.M.present_bins(run, ALL_BINS)

    def coef(self, run, k):
        return self.M.coef(run, k, self.M.HALO)

    def e2(self, run, bins):
        return self.M.spectrum(self.sky, run, self.M.HALO, "roi", bins=tuple(bins))

    def two_dlnl(self, a, b):
        return self.M.two_dlnl(a, b, ALL_BINS)

    def loglike(self, run, k):
        r = self.M.load(run, k)
        return None if r is None else r["loglike_ml"]


def n_tau_flags(reader: Reader, run: str, bins) -> dict:
    out = {"min": None, "unknown": [], "unconverged": [], "per_bin": {}}
    vals = []
    for k in bins:
        v = reader.n_tau.get((run, k))
        out["per_bin"][f"k{k:02d}"] = v
        if v is None:
            out["unknown"].append(k)
        else:
            vals.append(v)
            if v < MIN_N_TAU:
                out["unconverged"].append(k)
    out["min"] = min(vals) if vals else None
    return out


def read_member(m: dict, reader: Reader) -> dict:
    """Numbers of one gated member. Bins with N/tau < 50 are listed and left out of every quoted number."""
    halo, nohalo = m["halo_run"], m["nohalo_run"]
    hb, nb = reader.bins(halo), reader.bins(nohalo)
    nt_h, nt_n = n_tau_flags(reader, halo, hb), n_tau_flags(reader, nohalo, nb)
    bad_h, bad_n = set(nt_h["unconverged"]), set(nt_n["unconverged"])
    res = {"bins_halo": hb, "bins_nohalo": nb, "n_tau_halo": nt_h, "n_tau_nohalo": nt_n,
           "not_quoted_unconverged": {"halo": sorted(bad_h), "nohalo": sorted(bad_n)}}
    res["halo_coefficient"] = {}
    for k in BAND:
        if k in hb and k not in bad_h:
            c = reader.coef(halo, k)
            res["halo_coefficient"][f"k{k:02d}"] = [float(x) for x in c]
    spec = reader.e2(halo, [k for k in hb if k not in bad_h])
    if spec is not None:
        E, lo, mid, hi = spec
        res["spectrum_e2dnde"] = {"E_GeV": [float(x) for x in E], "p16": [float(x) for x in lo],
                                  "p50": [float(x) for x in mid], "p84": [float(x) for x in hi],
                                  "convention": "pole E^2 dN/dE [MeV cm^-2 s^-1 sr^-1], region average over the ROI"}
    d = {k: v for k, v in reader.two_dlnl(halo, nohalo).items() if k not in bad_h | bad_n}
    band = [d[k] for k in BAND if k in d]
    res["two_dlnl"] = {"per_bin": {f"k{k:02d}": round(v, 2) for k, v in sorted(d.items())},
                       "band_10_40": round(sum(band), 2) if len(band) == 3 else None,
                       "common_bins": sorted(d), "all_common_bins_sum": round(sum(d.values()), 2) if d else None,
                       "note": "2 Delta lnL = 2 (lnL_halo - lnL_nohalo) from loglike_ml, a diagnostic, never a significance"}
    return res


def sideband_sums(m: dict, reader: Reader) -> dict | None:
    """-2 ln L summed over the low and high sidebands of the member's no-halo fit (all bins must be present and
    converged, else that sum is None)."""
    run = m["nohalo_run"]
    nt = n_tau_flags(reader, run, reader.bins(run))
    out = {}
    for name, ks in (("k00_k02", SIDE_LOW), ("k08_k12", SIDE_HIGH)):
        ll = [reader.loglike(run, k) for k in ks]
        ok = all(v is not None for v in ll) and not any(k in nt["unconverged"] for k in ks)
        out[name] = round(-2.0 * sum(ll), 2) if ok else None
        out[name + "_missing"] = [k for k, v in zip(ks, ll) if v is None]
    out["n_tau_unknown_bins"] = [k for k in nt["unknown"] if k in SIDE_LOW + SIDE_HIGH]
    return out


def sideband_comparison(rows: list[dict]) -> dict:
    """Per foreground, the sets with a read no-halo fit: -2 ln L in each sideband, difference to ours (or to the
    first set), and which is lower (preferred). Nothing is decided on it."""
    by_fg: dict[str, list[dict]] = {}
    for r in rows:
        sb = r.get("sidebands")
        if sb and (sb["k00_k02"] is not None or sb["k08_k12"] is not None):       # a set with no usable sideband is left out
            by_fg.setdefault(r["foreground"], []).append(r)
    out = {}
    for fg, rs in by_fg.items():
        if len(rs) < 2:
            continue
        rs = sorted(rs, key=lambda r: SET_ORDER.index(r["set"]) if r["set"] in SET_ORDER else 99)
        ref = next((r for r in rs if r["set"] == "ours"), rs[0])
        block = {"reference_set": ref["set"], "sets": {}}
        for r in rs:
            e = {}
            for key in ("k00_k02", "k08_k12"):
                v, v0 = r["sidebands"][key], ref["sidebands"][key]
                e[key] = {"minus2lnL": v, "minus_reference": None if v is None or v0 is None else round(v - v0, 2)}
            block["sets"][r["set"]] = e
        for key in ("k00_k02", "k08_k12"):
            vals = {s: e[key]["minus2lnL"] for s, e in block["sets"].items() if e[key]["minus2lnL"] is not None}
            block[f"lowest_{key}"] = min(vals, key=vals.get) if len(vals) >= 2 else None
        out[fg] = block
    return out


# ----------------------------------------------------------------------------- the table

def build(reg: dict, gates: GateBook, reader: Reader, adm: dict | None = None) -> dict:
    members = members_from_registry(reg)
    rows, pending = [], []
    for m in members:
        ok, waits = gates.resolve(m["gate_rule"])
        row = {k: m[k] for k in ("id", "foreground", "family", "set", "set_name", "halo_run", "nohalo_run",
                                 "preliminary", "grid", "caveats")}
        row["admissibility"] = admissibility(m, adm)
        row["gate"] = {"status": "pass" if ok else "pending", "waits_on": waits, "rule": list(m["gate_rule"])}
        if ok:
            row.update(read_member(m, reader))
            row["sidebands"] = sideband_sums(m, reader)
        else:
            pending.append({"id": m["id"], "waits_on": waits})
        rows.append(row)
    return {"headline": "range across admissible foregrounds and template sets, no set chosen",
            "convention": "pole E^2 dN/dE, J_pole = 8.93e14 Msun^2 kpc^-5; 2 Delta lnL a diagnostic, never a significance; "
                          "statistical only, template-level",
            "gate_rule": "a member is read only if its gate passes; ungated members are pending with no numbers",
            "n_tau_rule": "bins with N/tau < 50 are not quoted; 'unknown' means no cached log",
            "members": rows, "pending": pending, "sidebands": sideband_comparison(rows),
            "sideband_note": SIDEBAND_NOTE,
            "range_10_40_halo_k05": _range(rows)}


def _range(rows: list[dict]) -> dict | None:
    """Min and max of the 20.8 GeV halo coefficient over gated, admissible members, and the member at each edge."""
    vals = [(r["halo_coefficient"]["k05"][1], r["id"]) for r in rows
            if r["gate"]["status"] == "pass" and "k05" in r.get("halo_coefficient", {})
            and not str(r["admissibility"]).startswith("not admissible")]
    if not vals:
        return None
    lo, hi = min(vals), max(vals)
    return {"min": lo[0], "min_member": lo[1], "max": hi[0], "max_member": hi[1], "n_members": len(vals),
            "note": "posterior medians of the pole-normalised rho^2 coefficient at 20.8 GeV (k05)"}


def _fmt(c, nd=3):
    return f"{c[1]:.{nd}f} [{c[0]:.{nd}f}, {c[2]:.{nd}f}]"


def to_markdown(env: dict) -> str:
    L = ["# Envelope table", "", f"Headline: {env['headline']}.", "", env["convention"] + ".", "Bins with N/tau < 50 are not quoted, and 'unknown' means no cached log.", ""]
    if any(r.get("grid") for r in env["members"]):
        L += [f"Family '{GRID_FAMILY}' (added 24 Nov 2026): the Fig. 7 disk-cut scan fits at |b| >= 10 (job 23981) of the 2D "
              "models other than the baseline and OB-star, with our bubbles re-extracted per model. They are read through "
              "symlinks r2_scan10_<model>_{rho2,nohalo} in the chain cache that point at the pulled folders "
              "cluster/cluster_run_tree/Totani_reanalysis/mcmc/pixelwise_diskcut/iem_<model>_bubbles_reextracted_bcut10_{rho2,nohalo} "
              "(md5 manifest PULL_23981_MD5_2026-11-21.txt), and their N/tau is looked up under the scan run name. "
              "Bins k00-k09 only, so the 'all common bins' sum is not comparable with the 13-bin members. See README.md.", ""]
    L += ["| member | admissibility | gate | halo coefficient k04 | k05 | k06 | 2 Delta lnL 10-40 GeV | 2 Delta lnL all common bins | N/tau min (halo) | flags |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    fam = None
    for r in env["members"]:
        if r["family"] != fam:
            fam = r["family"]
            L.append(f"| **{fam}** | | | | | | | | | |")
        if r["gate"]["status"] != "pass":
            L.append(f"| {r['id']} | {r['admissibility']} | pending: {', '.join(r['gate']['waits_on'])} | | | | | | | "
                     f"{'; '.join(r['caveats'])} |")
            continue
        hc = r["halo_coefficient"]
        cell = lambda k: _fmt(hc[k]) if k in hc else "-"           # noqa: E731
        d = r["two_dlnl"]
        flags = list(r["caveats"])
        for role in ("halo", "nohalo"):
            nt = r[f"n_tau_{role}"]
            if nt["unconverged"]:
                flags.append(f"{role} N/tau < 50 in k{','.join(f'{k:02d}' for k in nt['unconverged'])} (not quoted)")
            if nt["unknown"]:
                flags.append(f"{role} N/tau unknown in {len(nt['unknown'])} bins")
        miss = [k for k in BAND if f"k{k:02d}" not in hc]
        if miss:
            flags.append("missing k" + ",".join(f"{k:02d}" for k in miss))
        nmin = r["n_tau_halo"]["min"]
        L.append(f"| {r['id']} | {r['admissibility']} | pass | {cell('k04')} | {cell('k05')} | {cell('k06')} | "
                 f"{d['band_10_40'] if d['band_10_40'] is not None else '-'} | "
                 f"{d['all_common_bins_sum'] if d['all_common_bins_sum'] is not None else '-'} | "
                 f"{'-' if nmin is None else f'{nmin:.0f}'} | {'; '.join(flags)} |")
    rg = env.get("range_10_40_halo_k05")
    L += ["", "## Range", ""]
    L.append(f"Halo coefficient at 20.8 GeV over {rg['n_members']} gated, admissible members: {rg['min']:.3f} ({rg['min_member']}) "
             f"to {rg['max']:.3f} ({rg['max_member']}). {rg['note']}. Members carrying the D2 or C1 caveats are included and labelled." if rg else "No gated member yet.")
    L += ["", "## Pending members", ""]
    L += [f"- {p['id']}: waits on {', '.join(p['waits_on'])}" for p in env["pending"]] or ["None."]
    sb = env["sidebands"]
    L += ["", "## Sidebands (no-halo fits, -2 ln L, same pixels and foreground)", "", env["sideband_note"], ""]
    if sb:
        L += ["| foreground | set | -2 lnL k00-k02 | minus reference | -2 lnL k08-k12 | minus reference |", "|---|---|---|---|---|---|"]
        for fg, b in sb.items():
            for s, e in b["sets"].items():
                f = lambda x: "-" if x is None else f"{x:.1f}"      # noqa: E731
                L.append(f"| {fg} | {s} | {f(e['k00_k02']['minus2lnL'])} | {f(e['k00_k02']['minus_reference'])} | "
                         f"{f(e['k08_k12']['minus2lnL'])} | {f(e['k08_k12']['minus_reference'])} |")
            L.append(f"| {fg} | lower -2 lnL: {b['lowest_k00_k02']} (low), {b['lowest_k08_k12']} (high) | | | | |")
    else:
        L.append("No foreground has two gated sets with a complete no-halo sideband yet.")
    L.append("")
    return "\n".join(L)


# ----------------------------------------------------------------------------- CLI

def load_adm() -> dict | None:
    if not ADMISSIBILITY.exists():
        return None
    import yaml
    return yaml.safe_load(ADMISSIBILITY.read_text())


def cmd_table(a) -> int:
    import collect_results as cr
    reg = cr.load_registry()
    gates = GateBook.from_registry(reg)
    logs = cr.all_logs(reg)
    n_tau = alias_n_tau({key: v["n_tau"] for key, v in logs["fits"].items()}, scan_aliases())
    env = build(reg, gates, Reader(n_tau=n_tau), load_adm())
    a.out_json.write_text(json.dumps(env, indent=1) + "\n")
    a.out_md.write_text(to_markdown(env))
    npass = sum(r["gate"]["status"] == "pass" for r in env["members"])
    print(f"{len(env['members'])} members, {npass} gated and read, {len(env['pending'])} pending -> {a.out_json.name}, {a.out_md.name}")
    return 0


def cmd_sidebands(a) -> int:
    if not a.out_json.exists():
        print(f"{a.out_json} not found: run `envelope.py table` first (the sidebands are part of it)")
        return 1
    env = json.loads(a.out_json.read_text())
    print(json.dumps(env["sidebands"], indent=1))
    return 0


def cmd_plot(a) -> int:
    sys.path.insert(0, str(ROB))
    import make_money_plots
    return make_money_plots.main(["--analysis", "envelope"] + (["--style", a.style] if a.style else []))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("table", "sidebands"):
        p = sub.add_parser(name)
        p.add_argument("--out-json", type=Path, default=OUT_JSON)
        p.add_argument("--out-md", type=Path, default=OUT_MD)
    p = sub.add_parser("plot")
    p.add_argument("--style", default=None)
    a = ap.parse_args(argv)
    return {"table": cmd_table, "sidebands": cmd_sidebands, "plot": cmd_plot}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
