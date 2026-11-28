#!/usr/bin/env python3
r"""
Two questions about the bubble template sets, read from the envelope members:

  1. Without a halo, which bubble set fits better in the signal band?  For every foreground with more than one
     gated set, -2 ln L of the no-halo fit summed over k04-k06 (10-40 GeV), per bin and summed, with the difference
     to our set. The same for the with-halo fits. The sidebands are already in ENVELOPE.json.
  2. With a halo, is it a separate component?  From the cleaned chains (money_plot.load) in k04-k06: the posterior
     correlation of the halo with every other template, the sum of r^2, the halo's fractional width, and how much
     each bubble component's coefficient moves when the halo is added (with-halo p50 / no-halo p50).

Members, runs, gates and N/tau come from ENVELOPE.json (envelope.py table), never by hand: only gated members are
read, and a bin with N/tau < 50 in either fit is left out. Nothing here is a new fit.

Parameter counts differ (our set has two bubble templates, the Cholis set three), so a lower -2 ln L for the Cholis set
is partly one more free normalisation per bin. Reported, not corrected. 2 Delta lnL is a diagnostic, never a
significance. Statistical only, template-level. Results that use a Cholis geometry re-derived by us carry the caveat
that we did not reproduce their best-fit edges in 2D with their method (listed per member under "caveats").

    python robustness/envelope/halo_separation.py            # writes HALO_SEPARATION.json and .md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE))
import envelope as ev  # noqa: E402

BAND = ev.BAND
ENV_JSON = ev.OUT_JSON
OUT_JSON, OUT_MD = HERE / "HALO_SEPARATION.json", HERE / "HALO_SEPARATION.md"
BUBBLE_PREFIX = ("fb_", "chz_", "cholis_")


def short(label: str) -> str:
    if label.startswith("nfw_"):
        return "halo"
    for a, b in (("_psf", ""), ("_44c35636", ""), ("_a179500e", ""), ("_33177cef", ""), ("_fb69381f", "")):
        label = label.replace(a, b)
    return label


def is_bubble(label: str) -> bool:
    return label.startswith(BUBBLE_PREFIX)


def usable_bins(member: dict) -> list[int]:
    bad = set(member["not_quoted_unconverged"]["halo"]) | set(member["not_quoted_unconverged"]["nohalo"])
    return [k for k in BAND if k in member["bins_halo"] and k in member["bins_nohalo"] and k not in bad]


def fit_stats(M, run: str, bins) -> dict:
    per = {}
    npar = None
    for k in bins:
        r = M.load(run, k)
        if r is None:
            continue
        per[f"k{k:02d}"] = round(-2.0 * r["loglike_ml"], 2)
        npar = len(r["labels"])
    return {"minus2lnL_per_bin": per, "minus2lnL_band": round(sum(per.values()), 2) if len(per) == len(bins) else None,
            "n_templates": npar}


def correlations(M, run: str, k: int) -> dict | None:
    r = M.load(run, k)
    if r is None or r["chain"] is None:
        return None
    labels = r["labels"]
    ih = next((i for i, l in enumerate(labels) if l == M.HALO), None)
    if ih is None:
        return None
    C = np.corrcoef(r["chain"], rowvar=False)
    rh = {short(l): round(float(C[ih, j]), 3) for j, l in enumerate(labels) if j != ih}
    others = [j for j in range(len(labels)) if j != ih]
    bub = [j for j in others if is_bubble(labels[j])]
    h = r["chain"][:, ih]
    p16, p50, p84 = np.percentile(h, [16, 50, 84])
    return {"r_halo": rh,
            "sum_r2_all": round(float(sum(C[ih, j] ** 2 for j in others)), 3),
            "sum_r2_bubbles": round(float(sum(C[ih, j] ** 2 for j in bub)), 3),
            "most_negative": min(rh, key=rh.get),
            "halo_fractional_width": round(float((p84 - p16) / 2 / p50), 3) if p50 > 0 else None,
            "n_samples": int(h.size)}


def bubble_shift(M, halo_run: str, nohalo_run: str, k: int) -> dict:
    """p16, p50, p84 of each bubble and ICS coefficient without and with the halo (a ratio misleads when the
    no-halo coefficient sits near zero, as the Cholis Inner Bubbles do)."""
    a, b = M.load(halo_run, k), M.load(nohalo_run, k)
    out = {}
    if a is None or b is None:
        return out
    for l in a["labels"]:
        if (is_bubble(l) or l.startswith("ics")) and l in b["labels"]:
            out[short(l)] = {"nohalo": [round(float(x), 3) for x in M.coef(nohalo_run, k, l)],
                             "halo": [round(float(x), 3) for x in M.coef(halo_run, k, l)]}
    return out


def build(env: dict, M) -> dict:
    rows = []
    for m in env["members"]:
        if m["gate"]["status"] != "pass":
            continue
        bins = usable_bins(m)
        row = {k: m[k] for k in ("id", "foreground", "family", "set", "halo_run", "nohalo_run", "caveats")}
        row["bins"] = bins
        row["nohalo"] = fit_stats(M, m["nohalo_run"], bins)
        row["halo"] = fit_stats(M, m["halo_run"], bins)
        row["correlations"] = {f"k{k:02d}": correlations(M, m["halo_run"], k) for k in bins}
        row["coefficients_without_and_with_halo"] = {f"k{k:02d}": bubble_shift(M, m["halo_run"], m["nohalo_run"], k) for k in bins}
        rows.append(row)
    comp = {}
    by_fg: dict[str, list[dict]] = {}
    for r in rows:
        by_fg.setdefault(r["foreground"], []).append(r)
    for fg, rs in by_fg.items():
        ref = next((r for r in rs if r["set"] == "ours"), None)
        if ref is None or len(rs) < 2:
            continue
        blk = {"reference_set": "ours", "sets": {}}
        for r in rs:
            common = [k for k in r["bins"] if k in ref["bins"]]
            e = {"common_bins": common, "n_templates_nohalo": r["nohalo"]["n_templates"]}
            for fit in ("nohalo", "halo"):
                a = [r[fit]["minus2lnL_per_bin"].get(f"k{k:02d}") for k in common]
                b = [ref[fit]["minus2lnL_per_bin"].get(f"k{k:02d}") for k in common]
                e[f"{fit}_minus_ours"] = (round(sum(a) - sum(b), 2)
                                          if common and None not in a + b else None)
            blk["sets"][r["set"]] = e
        comp[fg] = blk
    return {"source": str(ENV_JSON.name), "band_bins": list(BAND),
            "convention": "-2 ln L from loglike_ml of each fit; difference = set minus ours on the same pixels, "
                          "foreground and bins (negative: the set fits better). Correlations from the cleaned chain.",
            "parameter_note": "our set has 2 bubble templates, the Cholis set 3: one more free normalisation per bin",
            "members": rows, "set_comparison_10_40": comp}


def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def to_markdown(out: dict) -> str:
    L = ["# Halo separation: bubble sets without a halo, and the halo as a component", "",
         out["convention"], "", out["parameter_note"] + ". 2 Delta lnL is a diagnostic, never a significance.", "",
         "## 1. 10-40 GeV fit, Cholis set minus ours (-2 ln L summed over the common bins)", "",
         "| foreground | set | bins | templates (no halo) | no halo | with halo |", "|---|---|---|---|---|---|"]
    for fg, b in out["set_comparison_10_40"].items():
        for s, e in b["sets"].items():
            if s == "ours":
                continue
            L.append(f"| {fg} | {s} | {','.join(f'k{k:02d}' for k in e['common_bins'])} | {e['n_templates_nohalo']} | "
                     f"{fmt(e['nohalo_minus_ours'])} | {fmt(e['halo_minus_ours'])} |")
    L += ["", "## 2. The halo as a component (k05, 20.8 GeV)", "",
          "| member | r(halo, bubble components) | r(halo, ICS) | sum r^2 bubbles | sum r^2 all | halo frac. width | coefficient p50 without -> with halo | caveats |",
          "|---|---|---|---|---|---|---|---|"]
    for r in out["members"]:
        c = r["correlations"].get("k05")
        if not c:
            L.append(f"| {r['id']} | k05 not usable | | | | | | |")
            continue
        bub = ", ".join(f"{k} {v:+.2f}" for k, v in c["r_halo"].items() if is_bubble(k))
        ics = next((v for k, v in c["r_halo"].items() if k.startswith("ics")), None)
        sh = ", ".join(f"{k} {v['nohalo'][1]:.2f} -> {v['halo'][1]:.2f}"
                       for k, v in r["coefficients_without_and_with_halo"].get("k05", {}).items())
        cav = "re-derived geometry (edges not reproduced)" if any("re-derived" in x for x in r["caveats"]) else \
              ("D2" if any("D2" in x for x in r["caveats"]) else "")
        if r["set"].startswith("cholis") and not cav.startswith("re-derived"):
            cav = (cav + "; " if cav else "") + "edges not reproduced"
        L.append(f"| {r['id']} | {bub} | {fmt(ics, 2)} | {c['sum_r2_bubbles']:.3f} | {c['sum_r2_all']:.3f} | "
                 f"{fmt(c['halo_fractional_width'], 3)} | {sh} | {cav} |")
    L.append("")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env-json", type=Path, default=ENV_JSON)
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=OUT_MD)
    a = ap.parse_args(argv)
    import money_plot as M
    out = build(json.loads(a.env_json.read_text()), M)
    a.out_json.write_text(json.dumps(out, indent=1) + "\n")
    a.out_md.write_text(to_markdown(out))
    print(f"{len(out['members'])} members -> {a.out_json.name}, {a.out_md.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
