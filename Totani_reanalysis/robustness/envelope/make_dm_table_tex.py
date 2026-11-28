#!/usr/bin/env python3
"""CANDIDATE LaTeX table of the dark matter fit per foreground and bubble set (tab:dmfits) from DM_FITS.json.
No number is typed by hand. Write candidates with --out, never into papers/.
    python robustness/envelope/make_dm_table_tex.py --out <dir>/dm_table.tex
Row labels, group ordering and foreground names are imported from make_envelope_tex.py.
Baseline convention (26 Nov 2026): the fig6/ours row takes the published pixelwise fit from the top-level
"published_fig6_through_this_code" entry. Every other row comes from members[].fits.
Excluded: set "cholis_public" and giem/cholis_44c35636 (double counting, dropped 23 Nov 2026). 26 Nov 2026."""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_envelope_tex import fg_name, set_name  # noqa: E402

DEFAULT_OUT = HERE.parent / "paper_figures_candidates" / "dm_table_2026-11-26" / "dm_table.tex"
HEADLINE_FG = ("fig6", "so_z6")
SETS_ORDER = ["ours", "cholis_44c35636"]
BASE = "fig6/ours"
DAG_BASE = r"$^\ddag$"


def num(x, nd):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def bubbles(m):
    return "none" if m["foreground"] == "giem" else set_name(m["set"])


def values(m, base):
    """{channel: (m, R, chi2_nu)} for bb, WW, tautau (R is None for tautau)."""
    src = base if m["id"] == BASE else {c: m["fits"].get(c) or {} for c in ("bb", "WW", "tautau")}
    return {c: (src[c].get("m_GeV"), src[c].get("R") if c != "tautau" else None, src[c].get("chi2_nu"))
            for c in ("bb", "WW", "tautau")}


def edge(m, base, c):
    """True where the best-fit mass of channel c sits at the lower edge of the scanned range (at_grid_edge in DM_FITS.json)."""
    src = base if m["id"] == BASE else (m["fits"].get(c) and m["fits"])
    return bool(src and (src.get(c) or {}).get("at_grid_edge"))


def mass(m, base, c, v):
    s = num(v[c][0], 0)
    return rf"$\leq {s}$" if s != "--" and edge(m, base, c) else s


OLD_GRID_LABEL = r" \rtwo{(baseline set-up, grid build)}"
NEW_GRID_LABEL = " (grid build)"  # shorter label for this table only, to fit the text width (26 Nov 2026)
EDGE_ROWS = []


def row(m, base):
    v = values(m, base)
    comp = m["chi2_nu_comparable"]
    fmt_chi = lambda x: num(x, 1) if comp or num(x, 1) == "--" else f"({num(x, 1)})"  # noqa: E731
    name = fg_name(m["foreground"], m.get("grid")).replace(OLD_GRID_LABEL, NEW_GRID_LABEL) + (DAG_BASE if m["id"] == BASE else "")
    for c in ("bb", "WW", "tautau"):
        if edge(m, base, c):
            EDGE_ROWS.append((m["id"], c, num(v[c][0], 0)))
    cells = [name, bubbles(m), str(len(m["bins_in_fit"])),
             mass(m, base, "bb", v), num(v["bb"][1], 2), fmt_chi(v["bb"][2]),
             mass(m, base, "WW", v), num(v["WW"][1], 2), fmt_chi(v["WW"][2]),
             mass(m, base, "tautau", v), fmt_chi(v["tautau"][2])]
    return " & ".join(cells) + r" \\"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()
    d = json.loads((HERE / "DM_FITS.json").read_text())
    base = d["published_fig6_through_this_code"]
    M = [m for m in d["members"] if m["set"] != "cholis_public" and not (m["foreground"] == "giem" and m["set"] != "ours")]
    sidx = lambda m: SETS_ORDER.index(m["set"]) if m["set"] in SETS_ORDER else 9  # noqa: E731
    g1 = sorted([m for m in M if m["foreground"] in HEADLINE_FG and not m.get("grid")],
                key=lambda m: (HEADLINE_FG.index(m["foreground"]), sidx(m)))
    grid = [m for m in M if m.get("grid")]
    gorder = lambda m: (["sl", "ss", "sy"].index(m["foreground"][:2]), int(m["foreground"].split("_")[1][1:]), m["foreground"])  # noqa: E731
    grid.sort(key=gorder)
    rest = [m for m in M if m not in g1 and m not in grid]
    three = sorted([m for m in rest if m["foreground"] != "giem" and m["set"] in SETS_ORDER], key=lambda m: (m["foreground"], sidx(m)))
    chz = sorted([m for m in rest if m["foreground"] != "giem" and m["set"] not in SETS_ORDER], key=lambda m: (m["foreground"], m["set"]))
    giem = [m for m in rest if m["foreground"] == "giem"]
    g3 = three + chz + giem
    assert len(g1) + len(grid) + len(g3) == len(M)

    cap = (r"\rtwo{Dark matter fit to the pixelwise $\rho^2$ halo spectrum of each member, for prompt $s$-wave annihilation "
           r"spectra (PPPC) to $b\bar b$, $W^+W^-$ and $\tau^+\tau^-$. The fits are statistical only and template-level. "
           # 26 Nov 2026, audit item A13: \mathcal{R}, as in the text, since rows also carry "R = 20 kpc"
           r"$\mathcal{R}$ is the best-fit cross section divided by the dwarf upper limit at the same mass (the convention of "
           r"Sec.~\ref{sec:tension}), as a point estimate, with the band from the $J$-factor uncertainties given in "
           r"Sec.~\ref{sec:tension}. " + DAG_BASE + r" The published baseline fit. "
           # 26 Nov 2026 (parentheses rule worded by bins, not "13-bin members")
           r"Values of $\chi^2/\nu$ are in parentheses for members fitted over ten or fewer bins, whose $\chi^2/\nu$ is not "
           r"comparable with the others. $^\dag$CHZ geometry re-fitted by us. "
           r"The GIEM row has no separate bubble template. "
           r"$\leq$ marks a best-fit mass at the lower edge of the scanned range.}")
    L = [r"% generated by robustness/envelope/make_dm_table_tex.py from DM_FITS.json; do not edit by hand",
         r"\begin{table*}",
         r"\caption{\label{tab:dmfits} " + cap + "}",
         r"\begin{ruledtabular}", r"\begin{tabular}{llccccccccc}",
         r"& & & \multicolumn{3}{c}{$b\bar b$} & \multicolumn{3}{c}{$W^+W^-$} & \multicolumn{2}{c}{$\tau^+\tau^-$} \\",
         r"\cline{4-6}\cline{7-9}\cline{10-11}",
         r"Foreground & Bubbles & Bins & $m$ (GeV) & $\mathcal{R}$ & $\chi^2/\nu$ & $m$ (GeV) & $\mathcal{R}$ & $\chi^2/\nu$ & $m$ (GeV) & $\chi^2/\nu$ \\",
         r"\hline"]
    for title, g in [("Two-dimensional (quoted range)", g1),
                     ("Two-dimensional interstellar-emission grid (quoted range)", grid),
                     ("Outside the quoted range", g3)]:
        L.append(rf"\multicolumn{{11}}{{l}}{{\textit{{{title}}}}} \\")
        L += [row(m, base) for m in g]
    L += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table*}", ""]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(L))

    # self-checks
    allm = g1 + grid
    vals = [values(m, base) for m in allm]
    rng = lambda xs: (min(xs), max(xs))  # noqa: E731
    got = {"bb m": rng([v["bb"][0] for v in vals]), "R_bb": rng([v["bb"][1] for v in vals]),
           "WW m": rng([v["WW"][0] for v in vals]), "R_WW": rng([v["WW"][1] for v in vals])}
    want = {"bb m": (149, 746), "R_bb": (2.77, 6.96), "WW m": (139, 577), "R_WW": (2.25, 5.57)}
    print(f"rows: {len(g1)} + {len(grid)} grid + {len(g3)} ({len(three)} 3D, {len(chz)} CHZ refit, {len(giem)} GIEM) = {len(M)}")
    ok = True
    for k, (lo, hi) in got.items():
        nd = 2 if k.startswith("R") else 0
        good = round(lo, nd) == want[k][0] and round(hi, nd) == want[k][1]
        ok &= good
        print(f"range {k}: {lo:.2f}-{hi:.2f}  expected {want[k][0]}-{want[k][1]}  {'OK' if good else 'MISMATCH'}")
    ids = [m["id"] for m in M]
    print("no cholis_public:", all(m["set"] != "cholis_public" for m in M), "| no giem/cholis:", not any(i.startswith("giem/cholis") for i in ids))
    b = values(next(m for m in M if m["id"] == BASE), base)
    print("fig6/ours:", f"{b['bb'][0]:.0f}, {b['bb'][1]:.2f}, {b['bb'][2]:.1f}, {b['WW'][0]:.0f}, {b['WW'][1]:.2f}, {b['WW'][2]:.1f}, "
          f"{b['tautau'][0]:.0f}, {b['tautau'][2]:.1f}")
    print("grid-edge masses marked with \\leq:", EDGE_ROWS)
    print("grid label shortened:", any(NEW_GRID_LABEL in ln for ln in L) and not any(OLD_GRID_LABEL in ln for ln in L))
    print("NaN/missing printed as '--':", sum(1 for ln in L if r" -- " in ln or " --" in ln and "&" in ln))
    print("all ranges OK" if ok else "RANGE MISMATCH", "->", a.out)


if __name__ == "__main__":
    main()
