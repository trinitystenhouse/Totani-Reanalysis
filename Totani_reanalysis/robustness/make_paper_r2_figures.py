#!/usr/bin/env python3
"""Every round-2 paper figure, in the house style of helpers/plot_style.py (paper style: Times, plasma ramp,
TP.current_savefig_kwargs). No titles, footers or status text on the figures: the captions carry them.
    python3 robustness/make_paper_r2_figures.py [--only NAME ...]   (writes into paper_figures/, or $HALO_FIGURES_DIR)
Every figure in the paper comes from this script, including the five carried over from the first version
(f8_pole_flux_profiles, f_annih_bb_WW, f_decay_rho1, f_posterior_template_covariance, f_dsph_tension_WW_bb, the last
with the envelope band) and envelope_dm_paper, which replaces f_systematics_impact.
Figures (pdf and png):
    envelope_paper            envelope/ENVELOPE.json, RANGES_2D_3D.json
    null_mocks_paper          null_mocks/null_stage{1,2}_report.json
    bint_maps, bint_spectra   bubble-interior test: fits in r2cache (gates in bubble_interior/gate.json)
    residual_spherical_paper  residual maps without a halo and with the psi-shell halo (residuals entry fig6_psi)
    diskcut_ratio             figures/diskcut/report/diskcut_pixelwise_report.md (pixelwise disk-cut scan)
Signed residual maps use a diverging map built from the plasma ramp (house_diverging), not a foreign palette.
5 Nov 2026 (first two), 9 Nov 2026 (the rest moved here from bubble_interior/bint_figures.py, residuals/
make_fig_sphres.py and systematics/diskcut_pixelwise_report.py, so one script makes every paper figure)."""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROB = Path(__file__).resolve().parent
sys.path.insert(0, str(ROB / "common"))
import money_plot as M  # noqa: E402,F401  (puts helpers on the path)
from helpers import plot_style as TP  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FG = {"fig6": "Baseline", "so_z6": "OB-star ($z_h = 6$ kpc)", "giem": "GIEM", "sa0": "SA0", "sa0_f98": "SA0 F98", "sa0_r12": "SA0 R12",
      "sa50": "SA50", "sa50_f98": "SA50 F98", "sa50_r12": "SA50 R12", "sa50std": "SA50 (2D gas)", "sa100": "SA100",
      "sa100_f98": "SA100 F98", "sa100_r12": "SA100 R12"}


def palette():
    """The reference palette of Fig. 10 (f_annih_bb_WW) and Fig. 12 (f_decay_rho1), 17 Nov 2026 (the authors: 'use the colours
    from annih or decay dm interp graph'): plasma ramp, n=5, 0.18-0.76. [0] purple (b bbar), [2] pink (W+W-), [4] orange
    (tau tau). [1] and [3] are the in-between steps, used only where a figure needs a fourth or fifth colour."""
    return TP.get_cmap_colors(cmap_name="plasma", n=5, start=0.18, end=0.76)


def colours():
    c = palette()
    # keys are data keys (ENVELOPE.json). "cholis_44c35636" is the CHZ published-geometry set, "rederived" the CHZ refit.
    return {"ours": c[0], "cholis_44c35636": c[2], "rederived": c[4], "cholis_public": "0.55"}


def set_key(s):
    return s if s in ("ours", "cholis_44c35636", "cholis_public") else "rederived"


def envelope(out: Path):
    env = json.loads((ROB / "envelope" / "ENVELOPE.json").read_text())
    rg = json.loads((ROB / "envelope" / "RANGES_2D_3D.json").read_text())
    head = set(rg["headline_2d"]["halo_k05"]["members"])
    three = set(rg["additional_check_3d"]["halo_k05"]["members"])
    M_ = [m for m in env["members"] if m["gate"]["status"] == "pass" and "k05" in m["halo_coefficient"]]
    order_set = {"ours": 0, "cholis_44c35636": 1, "cholis_public": 2}
    fg_order = ["fig6", "so_z6", "giem", "sa50_r12", "sa0_r12", "sa50_f98", "sa0", "sa0_f98", "sa50", "sa50std", "sa100",
                "sa100_f98", "sa100_r12"]
    M_.sort(key=lambda m: (fg_order.index(m["foreground"]), order_set.get(m["set"], 3)))
    col = colours()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=TP.scaled_figsize(3.5, 4.6), sharex=True,
                                 gridspec_kw={"height_ratios": [1.4, 1.0], "hspace": 0.06})
    x, xt, lab, prev = 0.0, [], [], None
    groups = {}
    first3d = None
    for m in M_:
        if prev is not None and m["foreground"] != prev:
            x += 0.6
        prev = m["foreground"]
        if m["id"] in three and first3d is None:
            first3d = x - 0.5
        k = set_key(m["set"])
        lo, mid, hi = m["halo_coefficient"]["k05"]
        inside = m["id"] in head or m["id"] in three
        a1.errorbar([x], [mid], yerr=[[mid - lo], [hi - mid]], fmt="o", ms=4.5, color=col[k],
                    mfc=col[k] if inside else "none", mew=1.2, elinewidth=1.2, capsize=0)
        d = m["two_dlnl"]["band_10_40"]
        a2.bar([x], [d], width=0.75, color=col[k] if inside else "none", edgecolor=col[k], lw=1.0)
        groups.setdefault(m["foreground"], []).append(x)
        x += 1.0
    for ax in (a1, a2):
        if first3d is not None:
            ax.axvspan(first3d, x - 0.5, color=TP.theme_ink("0.92"), zorder=0, lw=0)
        ax.grid(alpha=0.3, axis="y")
    a1.set_ylabel("Halo coeff. (20.8 GeV)")
    a2.set_ylabel("$2\\Delta\\ln\\mathcal{L}$ (10\u201340 GeV)")
    a2.set_xticks([float(np.mean(v)) for v in groups.values()])
    a2.set_xticklabels([FG[g] for g in groups], rotation=60, ha="right", rotation_mode="anchor")
    for ax in (a1, a2):
        ax.tick_params(axis="x", length=0)
        ax.grid(False, axis="x")
    a1.text(first3d + 0.3, a1.get_ylim()[1] * 0.985, "3D (cross-check)", va="top",
            color=TP.theme_ink("0.35"))
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=col["ours"], label="Bubbles: this work"),
         Line2D([], [], marker="o", ls="", color=col["cholis_44c35636"], label="Bubbles: CHZ set, published geometry"),
         Line2D([], [], marker="o", ls="", color=col["rederived"], label=r"Bubbles: CHZ set, refitted geometry$^\dagger$"),
         Line2D([], [], marker="o", ls="", color=col["cholis_public"], mfc="none", label="Excluded from quoted range")]
    a1.legend(handles=h, ncol=1, loc="lower center", bbox_to_anchor=(0.5, 1.01), **TP.paper_legend_kw())
    fig.align_ylabels()
    kw = TP.current_savefig_kwargs()
    fig.savefig(out / "envelope_paper.pdf", bbox_inches="tight", **kw)
    fig.savefig(out / "envelope_paper.png", dpi=200, bbox_inches="tight", **kw)
    plt.close(fig)


def null(out: Path):
    s1 = json.loads((ROB / "null_mocks" / "null_stage1_report.json").read_text())
    s2 = json.loads((ROB / "null_mocks" / "null_stage2_report.json").read_text())
    env = {m["id"]: m for m in json.loads((ROB / "envelope" / "ENVELOPE.json").read_text())["members"]}
    data_amp = {f: float(np.mean([env[i]["halo_coefficient"][k][1] for k in ("k04", "k05", "k06")]))
                for f, i in (("ours", "fig6/ours"), ("chz", "fig6/cholis_44c35636"))}
    data_d2 = {"ours": env["fig6/ours"]["two_dlnl"]["band_10_40"], "chz": env["fig6/cholis_44c35636"]["two_dlnl"]["band_10_40"]}
    col = colours()
    c = {"ours": col["ours"], "chz": col["cholis_44c35636"]}
    name = {"ours": "Fitted with bubbles of this work", "chz": "Fitted with the CHZ bubble set"}
    gname = {"sa50_r12": "SA50 R12", "sa0_r12": "SA0 R12", "so_z6": "OB-star", "giem": "GIEM", "fig6_chz": "Baseline + CHZ set"}
    gens = [g for g in gname if any(p["generator"] == g for p in s1["pairs"])]
    # 28 Nov 2026: shorter (was 2.9),
    # legends inside the axes as in the other figures (they sat above the panels)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=TP.scaled_figsize(7.0, 2.3), gridspec_kw={"wspace": 0.28})
    for j, f in enumerate(("ours", "chz")):
        xs, ys = [], []
        for i, g in enumerate(gens):
            p = next((p for p in s1["pairs"] if p["generator"] == g and p["fitter"] == f), None)
            if p and p.get("mean_halo_10_40") is not None:
                xs.append(i + (j - 0.5) * 0.22)
                ys.append(p["mean_halo_10_40"])
        a1.plot(xs, ys, "o", color=c[f], ms=5, label=name[f])
        a1.axhline(data_amp[f], color=c[f], ls="--", lw=1.1)
    a1.axhline(0, color=TP.theme_ink("0.5"), lw=0.7)
    a1.set_xticks(range(len(gens)))
    a1.set_xticklabels([gname[g] for g in gens], rotation=30, ha="right")
    a1.set_ylabel("Induced halo coefficient\n(12.3\u201335.1 GeV)")
    lo, hi = a1.get_ylim()
    a1.set_ylim(lo, hi + 0.45 * (hi - lo))   # headroom so the legend sits above the dashed data lines
    a1.legend(ncol=1, loc="upper left", **TP.paper_legend_kw())
    a1.grid(alpha=0.3, axis="y")
    vl, top = [], 0.0   # 28 Nov 2026: lines stop at the histogram top so the legend can sit above them
    for key, v in s2["null"].items():
        gen, f = key.split("|")
        vals = np.asarray(v["two_dlnl_10_40"], float)
        if vals.size == 0:
            continue
        cnt, _, _ = a2.hist(vals, bins=14, color=c[f], alpha=0.55, label=f"{name[f]} ({v['n_complete']}/{v['of']})")
        vl.append((v["p95"], c[f], ":", 1.2)); vl.append((data_d2[f], c[f], "--", 1.4)); top = max(top, float(np.max(cnt)))
    a2.set_xlabel("$2\\Delta\\ln\\mathcal{L}$ (10\u201340 GeV)")
    a2.set_ylabel("Poisson realisations")
    for x, col_, ls_, lw_ in vl:
        a2.vlines(x, 0, 1.08 * top, color=col_, ls=ls_, lw=lw_)
    a2.set_ylim(0, 1.55 * top)
    from matplotlib.ticker import MaxNLocator
    a2.yaxis.set_major_locator(MaxNLocator(integer=True))   # counts of realisations
    a2.legend(ncol=1, loc="upper center", **TP.paper_legend_kw())
    a2.grid(alpha=0.3, axis="y")
    # 27 Nov 2026: panel letters (a) and (b), as in the other two-panel figures. Plotted values untouched.
    a1.set_title("(a)", loc="left", pad=3)
    a2.set_title("(b)", loc="left", pad=3)
    kw = TP.current_savefig_kwargs()
    fig.savefig(out / "null_mocks_paper.pdf", bbox_inches="tight", **kw)
    fig.savefig(out / "null_mocks_paper.png", dpi=200, bbox_inches="tight", **kw)
    plt.close(fig)


# ----------------------------------------------------------------------------- 9 Nov 2026 additions

def house_diverging():
    """Diverging map from the two ends of the house plasma ramp through white (signed residuals)."""
    from matplotlib.colors import LinearSegmentedColormap
    lo, hi = TP.get_cmap_colors(cmap_name="plasma", n=2, start=0.50, end=0.94)   # pink -> white -> yellow
    return LinearSegmentedColormap.from_list("house_diverging", [lo, (1, 1, 1, 1), hi], N=256)


_UNIT_BRACKET = re.compile(r"\[([^\[\]]*(?:GeV|MeV|cm\$\^)[^\[\]]*)\]")


def _paren_units(fig):
    """26 Nov 2026 (axis E, item 6): units in round brackets in every figure, matching Figs. 3-7, so "[GeV]" becomes
    "(GeV)" (and the other unit brackets of the same labels likewise). Labels only, no data."""
    from matplotlib.text import Text
    for t in fig.findobj(Text):
        s = t.get_text()
        if "[" in s:
            n = _UNIT_BRACKET.sub(r"(\1)", s)
            if n != s:
                t.set_text(n)


def _postfix(fig, name: str):
    """Label-only fixes applied to every figure just before it is saved (axis E, 26 Nov 2026)."""
    _paren_units(fig)
    if name == "f_dsph_tension_WW_bb_twocomp":
        for ax_, lt in zip(fig.axes[:2], ("(a)", "(b)")):
            ax_.set_title(lt, loc="left", pad=3)
    if name == "f_annih_bb_WW":   # two stacked axes of one figure: spectrum (a) and residual (b)
        a, b = fig.axes[0], fig.axes[1]
        a.text(0.02, 0.985, "(a)", transform=a.transAxes, ha="left", va="top", fontsize=plt.rcParams["axes.titlesize"])   # inside: the offset text sits above
        b.text(0.02, 0.9, "(b)", transform=b.transAxes, ha="left", va="top", fontsize=plt.rcParams["axes.titlesize"])


def _dump_plotdata(fig, out: Path, name: str):
    """Candidate folder only: write every plotted array (Line2D xy, collection offsets and path vertices) with an md5 per
    artist, so a run of the committed script can be diffed against it (evidence that no plotted value changed). Artists added
    by the axis E fixes (markers with marker 'v' at the axis floor, arrows) are flagged by their label or marker."""
    import hashlib
    from matplotlib.collections import PathCollection, LineCollection, PolyCollection
    rows = []
    for ia, ax in enumerate(fig.axes):
        for ln in ax.lines:
            xy = np.asarray(ln.get_xydata(), float)
            if xy.size:
                rows.append({"ax": ia, "kind": "line", "marker": ln.get_marker(), "n": int(len(xy)),
                             "md5": hashlib.md5(np.round(xy, 12).tobytes()).hexdigest(), "xy": xy.tolist()})
        for c in ax.collections:
            if isinstance(c, PathCollection):
                a = np.asarray(c.get_offsets(), float)
            elif isinstance(c, (LineCollection, PolyCollection)):
                v = [p.vertices for p in c.get_paths()]
                a = np.concatenate(v) if v else np.zeros((0, 2))
            else:
                continue
            if a.size:
                rows.append({"ax": ia, "kind": type(c).__name__, "n": int(len(a)),
                             "md5": hashlib.md5(np.round(a, 12).tobytes()).hexdigest(), "xy": a.tolist()})
    (out / f"{name}.plotdata.json").write_text(json.dumps(rows))


def _savefig(fig, out: Path, name: str):
    _postfix(fig, name)
    if "paper_figures_candidates" in str(out):
        _dump_plotdata(fig, out, name)
    kw = TP.current_savefig_kwargs()
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", **kw)
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight", **kw)
    plt.close(fig)


def _sci(x: float) -> str:
    """1.2e-4 as LaTeX: 1.2\\times10^{-4} (two significant figures, as the helper's .2g)."""
    m, e = f"{x:.1e}".split("e")
    return rf"{m}\times10^{{{int(e)}}}"


def _rs():
    sys.path.insert(0, str(ROB / "residuals"))
    import residuals as rs
    # 27 Nov 2026: HALO_FIG_INPUTS_DIR (optional) points the counts, exposure, templates and mask of Figs. 4 and 5 at a
    # decompressed copy of fermi_data (same layout as cluster_run_tree/fermi_data), for a render without the original
    # files in place. Unset (the default) changes nothing.
    alt = os.environ.get("HALO_FIG_INPUTS_DIR")
    if alt and not getattr(rs, "_fig_inputs_patched", False):
        orig = rs.load_config
        src = str(rs.rpaths.YEAR2 / "cluster_run_tree" / "fermi_data")

        def load_config(root, run_):
            cfg = orig(root, run_)
            for key in ("counts", "expo", "templates_dir", "ext_mask"):
                if cfg.get(key):
                    assert cfg[key].startswith(src), cfg[key]
                    cfg[key] = alt + cfg[key][len(src):]
            return cfg
        rs.load_config = load_config
        rs._fig_inputs_patched = True
    return rs


def _models(rs, run):
    cfg = rs.load_config(rs.rpaths.YEAR2 / "cluster_run_tree", run)
    sky = rs.Sky(cfg)
    ms = {}
    for k in rs.ALL_BINS:
        bm = rs.bin_model(sky, cfg, rs.rpaths.CACHE / run, k, "median")
        if bm is not None:
            ms[k] = bm
    return sky, ms


def _map_panel(ax, rs, sky, m, v, cmap, oms, su=True):
    cmap = cmap.copy()
    cmap.set_bad("0.88")   # masked pixels (|b| < 10) in light grey, not the white of zero
    im = ax.pcolormesh(sky.lon, sky.lat, m, cmap=cmap, vmin=-v, vmax=v, shading="auto", rasterized=True)
    ax.contour(sky.lon, sky.lat, oms["E"].astype(float), [0.5], colors=[TP.theme_ink("k")], linewidths=0.7)
    if su:
        ax.contour(sky.lon, sky.lat, oms["Su2010"].astype(float), [0.5], colors=[TP.theme_ink("k")],
                   linestyles="--", linewidths=0.6)
    ax.set_xlim(60, -60); ax.set_ylim(-60, 60); ax.set_aspect("equal")
    ax.set_xticks([40, 0, -40]); ax.set_yticks([-40, 0, 40])
    return im


def _extend_for(values, v):
    """Colour-bar extend keyword: arrows only on the ends where the plotted values exceed the symmetric limits +-v."""
    lo, hi = min(values) < -v, max(values) > v
    return "both" if lo and hi else "min" if lo else "max" if hi else "neither"


def bint_maps(out: Path):
    """Fractional residual at 10-40 GeV (3 deg) for the bubble-interior test, column width, two panels: interior alone (no
    halo) and rho2 halo + interior. 27 Nov 2026: the first two panels of the four-panel version
    (without halo, spherical rho2 halo) repeat the Fig. 4 maps and are dropped. Same smoothing, limits, masks and outline."""
    g = json.loads((ROB / "bubble_interior" / "gate.json").read_text())
    if not g.get("pass"):
        raise SystemExit("bubble-interior gate not passed")
    rs = _rs()
    runs = [("r2_bint_fbflat_nohalo", "Interior, no halo"), ("r2_bint_fbflat_halo", r"$\rho^2$ halo and interior")]
    cmap, v = house_diverging(), 0.06
    fig, axs = plt.subplots(1, 2, figsize=TP.scaled_figsize(3.5, 2.45), sharey=True,
                            gridspec_kw={"wspace": 0.06})
    extremes = []
    for ax, (run, lab) in zip(axs, runs):
        sky, ms = _models(rs, run)
        m = rs.residual_maps(rs.band_arrays(ms, rs.BANDS["10-40 GeV"]), 3.0)["fractional"]
        # 16 Nov 2026 (HX-3): |b| < 10 deg is the masked disk, where the normalised smoothing only extrapolates: blank it
        m = np.where((np.abs(sky.lon) <= 60) & (np.abs(sky.lat) <= 60) & (np.abs(sky.lat) >= 10), m, np.nan)
        im = _map_panel(ax, rs, sky, m, v, cmap, rs.outline_masks(sky), su=False)
        extremes += [float(np.nanmin(m)), float(np.nanmax(m))]
        ax.set_title(lab)
        ax.set_xlabel(r"$\ell$ (deg)")
    axs[0].set_ylabel(r"$b$ (deg)")
    # 26 Nov 2026 (axis E, item 5): extend arrows where a panel exceeds the colour limits (limits unchanged)
    cb = fig.colorbar(im, ax=list(axs), fraction=0.045, pad=0.02, extend=_extend_for(extremes, v))
    cb.set_label("(data $-$ model) / model")
    _savefig(fig, out, "bint_maps")


def _fixed_order_formatter(order: int):
    """ScalarFormatter with mathtext whose offset text is always x10^order (the pole-spectra style of Fig. 1)."""
    import matplotlib.ticker as mticker

    class _Fixed(mticker.ScalarFormatter):
        def _set_order_of_magnitude(self):
            self.orderOfMagnitude = order

    f = _Fixed(useMathText=True)
    f.set_scientific(True)
    return f


def bint_spectra(out: Path):
    """Mean E^2 dN/dE inside outline E of the halo alone, and of halo and interior fitted together."""
    C = json.loads((ROB / "bubble_interior" / "BINT_components.json").read_text())["runs"]
    pal = palette()
    c = [pal[0], None, pal[2]]   # halo purple, interior pink: the Fig. 10 / Fig. 12 palette
    fig, ax = plt.subplots(figsize=TP.scaled_figsize(3.5, 2.8))
    sty = [("rho2", "halo", r"$\rho^2$ halo alone", TP.theme_ink("k"), "o", "-", True),
           ("rho2+int(ours)", "halo", r"$\rho^2$ halo, with interior", c[0], "s", "-", True),
           ("rho2+int(ours)", "interior", "Bubble interior (uniform)", c[2], "D", "-", True),
           ("rho2+int(E)", "halo", r"$\rho^2$ halo, with interior (outline E)", c[0], "s", "--", False),
           ("rho2+int(E)", "interior", "Bubble interior (uniform, outline E)", c[2], "D", "--", False)]
    # 27 Nov 2026: E^2 dN/dE is shown in MeV cm^-2 s^-1 sr^-1, the stored GeV values times exactly
    # 1000, and the floor and top limit are scaled alike (1.6e-8 -> 1.6e-5, 6e-7 -> 6e-4). Nothing else changes.
    SCALE = 1000.0
    for name, key, lab, col, mk, ls, filled in sty:
        rows = C[name]["regions"]["inside_E"]
        E = np.array([r["E_GeV"] for r in rows.values() if key in r])
        q = np.array([r[key] for r in rows.values() if key in r]) * SCALE
        ok = E > 3   # 27 Nov 2026: linear axis, so a non-positive median is drawn where it is (was (q > 0) & (E > 3) on the log axis)
        sh = 1.0 if filled else 1.05
        ax.errorbar(E[ok] * sh, q[ok, 1], yerr=[q[ok, 1] - q[ok, 0], q[ok, 2] - q[ok, 1]], color=col, marker=mk,
                    ms=3, ls=ls, lw=1.0, capsize=1.2, mfc=col if filled else "none", label=lab)
    ax.axvspan(10, 40, color=TP.theme_ink("0.92"), zorder=0, lw=0)
    # 27 Nov 2026: linear y axis with the
    # offset text x10^-5 (order of magnitude fixed at -5), as Fig. 1. Negative medians are drawn where they are, so the
    # floor and the downward floor triangles of 26 Nov are no longer needed. Values stay in MeV, only the axis changed.
    ax.set_xscale("log"); ax.set_xlim(3, 400); ax.set_ylim(-8e-5, 4.5e-4)
    ax.yaxis.set_major_formatter(_fixed_order_formatter(-5))
    ax.axhline(0.0, color=TP.theme_ink("0.5"), lw=0.7, ls=":", zorder=1)
    ax.set_xlabel(r"$E$ (GeV)")
    # 26 Nov 2026 (axis E): upright d, as in the other figures (the brief asked for "italic d as in the other figures", but
    # the other figures use \mathrm{d} and this one was italic, so it now matches them)
    ax.set_ylabel(r"$E^2\,\mathrm{d}N/\mathrm{d}E$ (MeV cm$^{-2}$ s$^{-1}$ sr$^{-1}$)")
    # 26 Nov 2026 (axis E follow-up): the legend moves below the axes. 27 Nov 2026: size and box come from the style.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, labelspacing=0.3,
              columnspacing=0.8, handlelength=1.8, **TP.paper_legend_kw())
    _savefig(fig, out, "bint_spectra")


def residual_spherical(out: Path):
    """Fractional residual without a halo and with the psi-shell halo, three bands, 2 deg."""
    rs = _rs()
    rs.require_pass("fig6_psi", rs.read_gates(ROB / "residuals" / "gates.json"))
    per = {s: _models(rs, run) for s, run in (("nohalo", "r2_fig4_edep"), ("halo", "r2_psi_data"))}
    sky = per["nohalo"][0]
    oms = rs.outline_masks(sky)
    # 16 Nov 2026 (HX-3): blank |b| < 10 deg (masked disk). The colour scale below is a percentile of the
    # no-halo map, which is NaN there, so it is now computed from |b| >= 10 pixels only.
    roi = (np.abs(sky.lon) <= 60) & (np.abs(sky.lat) <= 60) & (np.abs(sky.lat) >= 10)
    cmap = house_diverging()
    fig, axs = plt.subplots(2, 3, figsize=TP.scaled_figsize(7.0, 5.0), sharex=True, sharey=True,
                            gridspec_kw={"wspace": 0.08, "hspace": 0.18})
    for j, (b, bins) in enumerate(rs.BANDS.items()):
        maps = {s: np.where(roi, rs.residual_maps(rs.band_arrays(per[s][1], bins), 2.0)["fractional"], np.nan)
                for s in per}
        v = float(np.nanpercentile(np.abs(maps["nohalo"]), 98))
        for i, s in enumerate(("nohalo", "halo")):
            im = _map_panel(axs[i, j], rs, sky, maps[s], v, cmap, oms)
        axs[0, j].set_title(b.replace("-", chr(8211)))
        # 26 Nov 2026 (axis E, item 5): the limit is the 98th percentile of the no-halo map, so by construction that panel
        # exceeds it. Extend arrows mark it (limits unchanged).
        ext = _extend_for([float(np.nanmin(maps[s])) for s in maps] + [float(np.nanmax(maps[s])) for s in maps], v)
        cb = fig.colorbar(im, ax=list(axs[:, j]), orientation="horizontal", fraction=0.05, pad=0.14, extend=ext)
        cb.set_label("(data $-$ model) / model")
    for ax in axs[-1]:
        ax.set_xlabel(r"$\ell$ (deg)")
    for ax, lab in zip(axs[:, 0], ("Without halo", "Spherical halo,\nfree radial profile")):
        ax.set_ylabel(lab + "\n" + r"$b$ (deg)")
    _savefig(fig, out, "residual_spherical_paper")


FAMILY = {"sl": "Lorimer", "sy": "Yusifov", "ss": "SNR", "so": "OB-star"}
DISKCUT_REPORT = None   # Path to an alternative diskcut_pixelwise_report.md (None = the paper's)
DISKCUT_SUFFIX = ""     # appended to the output name, so a candidate never overwrites the paper's file
MISSING, PLOTTED = [], {}


def diskcut(out: Path, left_only: bool = False):
    """Halo at 20.8 GeV against the inner latitude cut, relative to |b|_min = 9 deg, coloured by CR source family.
    left_only: the rho^2 panel alone, one column wide, saved as diskcut_ratio_left."""
    import re
    # 21 Nov 2026: DISKCUT_REPORT (--diskcut-report) points at another report, for the candidate built from job 23981,
    # and DISKCUT_SUFFIX is appended to the output name. Defaults reproduce the paper's figure exactly.
    rep = DISKCUT_REPORT or ROB.parent / "figures" / "diskcut" / "report" / "diskcut_pixelwise_report.md"
    ref_cut = 10 if "reference cut 10 not run" not in rep.read_text() else 9
    rows, sec, n = {}, None, 0
    for line in rep.read_text().splitlines():
        if line.startswith("## "):
            sec, n = line[3:].split(" (")[0], 0
        if line.startswith("| cut |"):
            n += 1
            continue
        m = re.match(r"\|\s*(\d+)\s*\|", line)
        if m and sec and n == 1 and ", rho2" in sec:
            cells = [x.strip() for x in line.strip("|").split("|")]
            q = re.match(r"([\d.]+) \(([\d.]+)-([\d.]+)\)", cells[6])
            if q:
                rows.setdefault(sec, {})[int(cells[0])] = tuple(float(x) for x in q.groups())
    # 26 Nov 2026 (axis E, item 3): colour-blind-safe family colours (Okabe-Ito blue, reddish purple, bluish green, orange),
    # which differ in lightness as well as hue, plus a distinct line style and marker per family. This leaves the house
    # plasma ramp for this figure only.
    # 27 Nov 2026: back to the house plasma palette (line styles and markers kept)
    pal = palette()
    fam_c = dict(zip(("Lorimer", "Yusifov", "SNR", "OB-star"), (pal[0], pal[2], pal[3], pal[4])))
    fam_ls = {"Lorimer": "-", "Yusifov": "--", "SNR": "-.", "OB-star": ":"}
    fam_mk = {"Lorimer": "o", "Yusifov": "s", "SNR": "^", "OB-star": "D"}
    if left_only:
        fig, ax0 = plt.subplots(figsize=TP.scaled_figsize(3.5, 2.7))
        axs, panels = [ax0], ((ax0, "rho2", r"$\rho^2$"),)
    else:
        fig, axs = plt.subplots(1, 2, figsize=TP.scaled_figsize(7.0, 2.6), gridspec_kw={"wspace": 0.22})
        panels = ((axs[0], "rho2", r"$\rho^2$"), (axs[1], "rho2p5", r"$\rho^{2.5}$"))
    for ax, prof, lab in panels:
        seen = set()
        for sec, r in sorted(rows.items()):
            parent, p = sec.split(", ")
            if p != prof:
                continue
            fam = "baseline" if parent.startswith("baseline") else FAMILY[parent.split("_")[1]]
            col = TP.theme_ink("k") if fam == "baseline" else fam_c[fam]
            cuts = list(range(ref_cut, 0, -1))   # a cut with no output stays NaN (a gap), never interpolated
            y = np.array([r.get(c, (np.nan,) * 3) for c in cuts])
            for c in cuts:
                if c not in r:
                    MISSING.append((sec, c))
            PLOTTED[sec] = {str(c): r.get(c) for c in cuts}
            ax.fill_between(cuts, y[:, 1], y[:, 2], color=col, alpha=0.07, lw=0)
            ax.plot(cuts, y[:, 0], color=col, lw=1.6 if fam == "baseline" else 1.0,
                    ls="-" if fam == "baseline" else fam_ls[fam], marker=None if fam == "baseline" else fam_mk[fam],
                    ms=2.6, mew=0.0,
                    label=None if fam in seen else ("Baseline (Lorimer)" if fam == "baseline" else fam + (" (other models)" if fam == "Lorimer" else "")), zorder=3 if fam == "baseline" else 2)
            seen.add(fam)
        ax.set_xlim(ref_cut + 0.2, 0.8); ax.set_xticks(range(ref_cut, 0, -1))
        ax.set_xlabel(r"inner latitude cut $|b|_{\rm min}$ (deg)")
        ax.text(0.04, 0.06, lab, transform=ax.transAxes, fontsize=_inpanel())
        # 26 Nov 2026 (axis E, item 3): the axis runs from large to small |b|_min, so say so with an arrow
        ax.annotate("", xy=(0.58, 0.15), xytext=(0.14, 0.15), xycoords="axes fraction", textcoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", color=TP.theme_ink("0.25"), lw=0.9, shrinkA=0, shrinkB=0))
        ax.text(0.36, 0.175, r"$|b|_{\rm min}$ decreasing", transform=ax.transAxes, ha="center", va="bottom",
                fontsize=_dense(), color=TP.theme_ink("0.25"))
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("Halo at 20.8 GeV, relative\nto $|b|_{\\rm min} = %d^\\circ$" % ref_cut)
    axs[0].legend(loc="upper right", **TP.paper_legend_kw())
    name = ("diskcut_ratio_left" if left_only else "diskcut_ratio") + DISKCUT_SUFFIX
    _savefig(fig, out, name)
    if DISKCUT_SUFFIX:
        (out / f"{name}.json").write_text(json.dumps(
            {"source_report": str(rep), "reference_cut_deg": ref_cut, "bin": "k05 (20.8 GeV)",
             "format": "ratio to the reference cut: [median, p16, p84], null = no output (shown as a gap)",
             "missing": [{"run": s, "cut": c} for s, c in MISSING], "values": PLOTTED}, indent=1))


def diskcut_left(out: Path):
    diskcut(out, left_only=True)


def morphology(out: Path):
    """16 Nov 2026 (HX-2), replaces the null calibration as Fig. 3. Stored outputs only.
    17 Nov 2026: the left panel now has the two-component model. Top: ring excess of the 10-40 GeV band with the rho^2
    halo alone in the fit (black, reproduces A6 config c to under 1%) and with halo plus uniform bubble interior in the fit
    (grey open), against the fitted ring models (halo alone, halo plus interior, and the two components), all from
    bubble_interior/BINT_ring_profile.json (ring_two_component.py), plus the isotropic best constant of A6 config c.
    Bottom: data over model per ring. Right: observed over spherical-prediction ratio
    of the six |b| x |l| pieces, from the A5b sphericity test (ICS template free in the fit) and from A5c (ICS also
    split by |l|). Ratio convention: per posterior sample, observed and predicted from the same sample index (joint),
    16/50/84 percentiles, as stored in `obs_over_pred`. Statistical errors only."""
    a6 = json.loads((ROB / "ring_profile" / "A6_ring_profile.json").read_text())["results"]["band"]
    rp = json.loads((ROB / "bubble_interior" / "BINT_ring_profile.json").read_text())
    ha, hi = rp["halo_alone"], rp["halo_plus_interior"]
    ctr = np.array(ha["ring_centres_deg"], float)
    sc = 1e3
    w = 1.0 / np.array(a6["profiles"]["c"]["err"], float) ** 2
    iso = np.full_like(ctr, np.sum(w * np.array(a6["profiles"]["c"]["val"], float)) / np.sum(w))   # best constant, A6 config c
    a5b = json.loads((ROB / "longitude_split" / "A5b_shape.json").read_text())["sphericity"]["data"]["bands"]["10-40"]["pieces"]
    a5c = json.loads((ROB / "ics_longitude" / "A5c_ics_split.json").read_text())["sphericity"]["bands"]["10-40"]["pieces"]
    col = palette()
    c_halo, c_two, c_int = col[0], col[2], col[4]
    fig = plt.figure(figsize=TP.scaled_figsize(7.0, 2.8))   # 27 Nov 2026: was 3.6
    gs = fig.add_gridspec(1, 2, wspace=0.30, width_ratios=[1.25, 1.0])
    gl = gs[0].subgridspec(2, 1, height_ratios=[3.0, 1.2], hspace=0.06)
    a1, a3 = fig.add_subplot(gl[0]), None
    a3 = fig.add_subplot(gl[1], sharex=a1)
    a2 = fig.add_subplot(gs[1])
    arr = lambda d, k: np.array(d[k], float)
    dA, eA = arr(ha, "excess"), arr(ha, "excess_err")
    dB, eB = arr(hi, "excess"), arr(hi, "excess_err")
    a1.set_title("(a)", loc="left", pad=3)   # 26 Nov 2026 (axis E): panel letters in the Fig. 9 style
    a2.set_title("(b)", loc="left", pad=3)
    a1.errorbar(ctr - 0.35, sc * dA, yerr=sc * eA, fmt="o", ms=3.6, color=TP.theme_ink("k"), capsize=1.3, lw=1.0,
                label=r"Excess, $\rho^2$ halo alone in the fit")
    a1.errorbar(ctr + 0.35, sc * dB, yerr=sc * eB, fmt="o", ms=3.6, mfc="none", mew=1.0, color=TP.theme_ink("0.35"),
                capsize=1.3, lw=1.0, label="Excess, halo and interior in the fit")
    a1.plot(ctr, sc * arr(ha, "signal"), "-", color=c_halo, lw=1.5,
            label=rf"$\rho^2$ halo alone ($\chi^2/N = {ha['chi2_over_rings']:.1f}$)")
    a1.plot(ctr, sc * arr(hi, "signal"), "-", color=c_two, lw=1.5,
            label=rf"Halo and interior ($\chi^2/N = {hi['chi2_over_rings']:.1f}$)")
    a1.plot(ctr, sc * arr(hi, "halo"), ":", color=c_two, lw=1.2, label=r"$\rho^2$ halo component")
    ii = arr(hi, "interior") > 0
    a1.plot(ctr[ii], sc * arr(hi, "interior")[ii], "--", color=c_int, lw=1.3, label="Bubble interior component")
    a1.plot(ctr, sc * iso, "-.", color=TP.theme_ink("0.55"), lw=1.0, label="Isotropic (best constant)")
    a1.set_yscale("log")
    a1.set_ylabel("Ring excess\n" + r"($10^{-3}$ counts/pixel)")   # 27 Nov 2026: two lines, so it fits the shorter figure
    # 23 Nov 2026: legend inside the axes (headroom added above the data), not above the plot
    a1.legend(fontsize=_dense(), loc="upper right", ncol=2, columnspacing=0.5, handlelength=1.2, handletextpad=0.5,
              labelspacing=0.25, **TP.paper_legend_kw())   # dense legend: five long entries over the panel
    a1.set_ylim(3, 4000)   # 27 Nov 2026: more headroom so the legend clears the first rings in the shorter figure (was 1400)
    a1.grid(alpha=0.3)
    plt.setp(a1.get_xticklabels(), visible=False)
    for d, e, sig, c, dx in ((dA, eA, arr(ha, "signal"), c_halo, -0.35), (dB, eB, arr(hi, "signal"), c_two, 0.35)):
        a3.errorbar(ctr + dx, d / sig, yerr=e / sig, fmt="o", ms=3.2, color=c, capsize=1.2, lw=1.0)
    a3.axhline(1.0, color=TP.theme_ink("0.35"), ls="--", lw=0.9)
    a3.set_ylim(0.4, 1.4)   # 26 Nov 2026 (axis E): was 0.6, which clipped the last (psi 68) point's lower error bar
    a3.set_xlabel(r"Angle from the Galactic centre $\psi$ (deg)")
    a3.set_ylabel("Data/\nmodel")
    a3.grid(alpha=0.3)
    fig.align_ylabels([a1, a3])
    lbins = ["l00_20", "l20_40", "l40_180"]
    xl = ["0–20", "20–40", "40–60"]
    sets = [("b00_20", "$|b|$ 10–20°", col[0]), ("b20_90", "$|b|$ 20–60°", col[2])]   # reference palette
    for k, (bt, lab, c) in enumerate(sets):
        for src, dx, filled, nm in ((a5b, -0.14, True, "ICS free"), (a5c, 0.14, False, "ICS split by $|\\ell|$")):
            x = np.arange(3) + dx + (k - 0.5) * 0.14
            q = np.array([src[f"{bt}_{lb}"]["obs_over_pred"] for lb in lbins])
            a2.errorbar(x, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt="o" if k == 0 else "s", ms=4, color=c,
                        mfc=c if filled else "none", mew=1.1, capsize=1.5, lw=1.0,
                        label=f"{lab}, {nm}")
    a2.axhline(1.0, color=TP.theme_ink("0.35"), ls="--", lw=1.0)
    a2.axhline(0.0, color=TP.theme_ink("0.6"), ls=":", lw=0.7)
    a2.set_xticks(range(3)); a2.set_xticklabels(xl)
    a2.set_xlabel(r"$|\ell|$ (deg)")
    a2.set_ylabel("Observed / spherical prediction")
    a2.set_xlim(-0.55, 2.55)
    a2.legend(fontsize=_dense(), ncol=1, loc="upper right", **TP.paper_legend_kw())   # dense legend
    a2.grid(alpha=0.3, axis="y")
    _savefig(fig, out, "morphology_paper")


FIGS = {"envelope_paper": envelope, "null_mocks_paper": null, "morphology_paper": morphology, "bint_maps": bint_maps,
        "bint_spectra": bint_spectra, "residual_spherical_paper": residual_spherical, "diskcut_ratio": diskcut}


# ---------------------------------------------------------------------------------------------------------------
# 9 Nov 2026: the figures carried over from the first version, rebuilt here so one script makes every paper figure.
# The foreground-variant suite of the first version (GIEM-only, flat bubbles, no Loop I, the 14-model grid) is
# superseded by the envelope (2D GALPROP x two bubble sets, GIEM, 3D v57 as a check), so the two figures that drew
# that suite (f_systematics_impact, the band in f_dsph_tension_WW_bb) now read ENVELOPE.json / DM_FITS.json /
# RANGES_2D_3D.json. The baseline-only figures are unchanged in content and are made by the first-version code
# (make_paper_results_figures.py) under its own style set-up, called from here.

def _legacy():
    sys.path.insert(0, str(ROB.parent))
    import make_paper_results_figures as L
    return L


def _legacy_style(L):
    style = STYLE
    sizing = L.style_sizing(style, linewidth=1.4 if style == "paper" else None)
    L.apply_plot_style(style, base_fontsize=sizing["fontsize"], linewidth=sizing["linewidth"], n_colors=8,
                       cmap_name="plasma")
    L._set_theme(style)
    TP.apply_paper_figure_sizes()   # 27 Nov 2026: the shared paper type sizes also for the first-version figures
    plt.rcParams["axes.formatter.use_mathtext"] = True


def _paper_style():
    """One place that sets the figure style. 27 Nov 2026: the paper
    type sizes (label, title, tick, legend, and the one dense step) and the no-box legend rule come from the trinity plotting
    style (TP.apply_paper_figure_sizes), so no figure sets its own."""
    TP.apply_plot_style(STYLE)
    TP.apply_paper_figure_sizes()
    plt.rcParams["figure.autolayout"] = False


def _restore_style():
    _paper_style()


def _dense():
    """The one smaller step TP defines (TP.PAPER_FIGURE_SIZES["dense"]), for dense legends, categorical tick labels and
    in-panel annotations. Slide styles keep a relative size."""
    return TP.paper_size("dense", "x-small")


def _inpanel():
    """In-panel text labels: the legend size."""
    return TP.paper_size("legend", "small")


def _envelope_band():
    """Total s-wave tension band of the envelope: the 2D headline members' R range (foreground leg) combined in
    quadrature in ln R with the halo-J (0.48) and dwarf-J (0.537) legs, around the fig6 pixelwise anchor."""
    rg = json.loads((ROB / "envelope" / "RANGES_2D_3D.json").read_text())["headline_2d"]["dm"]
    out = {}
    for ch in ("bb", "WW"):
        b = rg[ch]["R_total_band_paper_style"]
        out[ch] = (float(b["total_quadrature"][0]), float(b["total_quadrature"][1]), float(b["R0"]))
    return out


def _legacy_fig(n, out: Path, band=False):
    L = _legacy()
    _legacy_style(L)
    if band:
        B = _envelope_band()
        L.R_BAND = dict(B)
        L.R_BAND_LO, L.R_BAND_HI, L.R_BAND_CENTRAL = B["bb"]
    orig_save = L._save

    def _save_with_fixes(fig, outdir, stem):
        _postfix(fig, stem)   # 26 Nov 2026 (axis E): unit brackets and panel letters, labels only
        return orig_save(fig, outdir, stem)

    L._save = _save_with_fixes
    try:
        L.FIGS[n](out)
    finally:
        L._save = orig_save
        _restore_style()


def pole_flux(out: Path):
    """26 Nov 2026 (axis E, item 1): LaTeX reported "Float too large for page by 11.73pt". The figure height is cut by
    0.25 in (18 pt) by shrinking the height asked of the legacy fig1 (7.1 in), nothing else changes."""
    L = _legacy()
    orig = L._figsize
    L._figsize = lambda w, h, *a, **k: orig(w, h - 0.5 if abs(h - 7.1) < 1e-9 else h, *a, **k)   # 0.25 left 14.9 pt over, so 0.5 in (36 pt)
    try:
        _legacy_fig(1, out)
    finally:
        L._figsize = orig


def annihilation(out: Path):
    _legacy_fig(3, out)


def decay(out: Path):
    _legacy_fig(6, out)


def covariance(out: Path):
    _legacy_fig(19, out)


def dsph_tension(out: Path):
    _legacy_fig(4, out, band=True)


def _dsph_find_line(ax, key):
    for ln in ax.lines:
        if key in (ln.get_label() or ""):
            return ln
    raise KeyError(key)


def _dsph_direct_labels(fig, axes):
    """Name the limit curves of Fig. 11 where they are drawn; keep a short legend (three entries per row) for the rest."""
    L = _legacy()
    from matplotlib.colors import to_rgb
    spec = [  # (label substring, text, x_GeV for the anchor, dy points, ha)
        ("$d$-wave", r"$d$-wave dSph", 900, 5, "center"),
        ("$p$-wave", r"$p$-wave dSph", 900, 5, "center"),
        ("dSph (operative)", r"$s$-wave dSph", 1900, -6, "right"),
        ("(unsaturated)", "Sommerfeld, unsaturated", 210, -11, "left"),
        ("relic (thermal)", r"$s$-wave relic", 1900, -3, "right"),
    ]
    for ax in axes:
        for key, text, x0, dy, ha in spec:
            ln = _dsph_find_line(ax, key)
            xy = np.asarray(ln.get_xydata(), float)
            if xy[:, 0].min() <= 0:        # a horizontal reference line stored in axes fraction: anchor at x0 on its level
                pt = (x0, xy[0, 1])
            else:
                i = int(np.argmin(np.abs(np.log(xy[:, 0]) - np.log(x0))))
                pt = (xy[i, 0], xy[i, 1])
            c = tuple(0.62 * np.array(to_rgb(ln.get_color())))          # the line colour, darkened so the text is legible
            ax.annotate(text, xy=pt, xytext=(0, dy), textcoords="offset points", ha=ha,
                        va="bottom" if dy > 0 else "top", fontsize=_dense(), color=c, zorder=12, annotation_clip=False)
    keep_labels = ("Halo best fit", "Halo (systematic", "Sommerfeld, saturated", "halo + interior")
    handles, labels = axes[1].get_legend_handles_labels()
    hl = [(h, l) for h, l in zip(handles, labels) if any(l.startswith(k) for k in keep_labels)]
    leg = fig.legend([h for h, _ in hl], [l for _, l in hl], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02),
                     columnspacing=1.2, handletextpad=0.4, **L.LEGEND_KW)
    L._style_legend(leg, zorder=20)
    fig.tight_layout(rect=(0, 0.11, 1, 1))


def dsph_tension_twocomp(out: Path):
    """Option (17 Nov 2026): the current dwarf-tension figure with the two-component (rho^2 halo plus uniform bubble interior)
    best-fit line and star added to each channel. Line: sigma v of the best-fit signal at each mass of the 200-point grid
    (bubble_interior/BINT_dm_curves.json, whose grid minimum equals BINT_dm_fits.json to machine precision); star and R_s:
    BINT_dm_fits.json, run r2_bint_fbflat_halo. The halo-alone curve, band and limits are those of the current figure.
    Saved as f_dsph_tension_WW_bb_twocomp."""
    L = _legacy()
    _legacy_style(L)
    B = _envelope_band()
    L.R_BAND = dict(B)
    L.R_BAND_LO, L.R_BAND_HI, L.R_BAND_CENTRAL = B["bb"]
    curs = json.loads((ROB / "bubble_interior" / "BINT_dm_curves.json").read_text())
    fits = json.loads((ROB / "bubble_interior" / "BINT_dm_fits.json").read_text())
    # Both two-component models: our outline and CHZ outline E (Flat Bubbles edges).
    pal = palette()
    models = [("r2_bint_fbflat_halo", "halo + interior, our outline", pal[0], "-", 6.0),
              ("r2_bint_chzflatE_halo", "halo + interior, outline E (CHZ)", pal[1], "--", 1 / 8.0)]
    try:
        halo_col = L._dsph_tension_halo_colour()
        lim = L._limit_styles()
        fig, axes = plt.subplots(1, 2, figsize=L._figsize(L.FULL_W, 4.0), sharey=True)
        for ax, ch in zip(axes, ["WW", "bb"]):
            L._dsph_tension_panel(ax, ch, fit="pixelwise_global_fig6", sig_col={"WW": halo_col, "bb": halo_col}, limit_styles=lim)
            # 26 Nov 2026 (axis E, item 2): the three best-fit markers sit within a few GeV of each other near 490-560 GeV.
            # Nest them: the helper's halo-alone star is enlarged and put at the back with a white edge, the outline-E diamond
            # is drawn small on top with a black edge, and our-outline star sits between. Sizes, edges and z-order only.
            for ln in ax.lines:
                if ln.get_marker() == "*" and ln.get_markersize() >= 13:
                    ln.set_markersize(18); ln.set_zorder(6.5); ln.set_markeredgecolor(TP.theme_ink("k")); ln.set_markeredgewidth(0.8)
            for key, lab, c2, ls, yoff in models:
                fit = fits[key]
                m = np.array(curs[key][ch]["m_GeV"], float)
                sv = np.array(curs[key][ch]["sigmav_cm3s"], float)
                ok = np.isfinite(sv) & (sv > 0)
                ax.plot(m[ok], sv[ok], ls, color=c2, lw=2.0, zorder=6, label=lab)
                ax.plot([fit[ch]["m_GeV"]], [fit[ch]["sigmav_cm3s"]], "*" if ls == "-" else "D", ms=13 if ls == "-" else 5.0, color=c2,
                        mec=TP.theme_ink("k"), mew=0.9, zorder=8 if ls == "-" else 9)
                # 26 Nov 2026 audit: plain R, not R_s, so it is not confused with the scale radius.
                ax.annotate(rf"$\mathcal{{R}}={fit[ch]['R']:.2f}$", xy=(fit[ch]["m_GeV"], fit[ch]["sigmav_cm3s"]),
                            xytext=(fit[ch]["m_GeV"] * (0.62 if yoff > 1 else 1.55), fit[ch]["sigmav_cm3s"] * (yoff if yoff > 1 else 0.09)),
                            fontsize=_dense(), color=c2, zorder=9,
                            arrowprops=dict(arrowstyle="-", color=c2, lw=0.7))
            # 26 Nov 2026 audit: the caption calls the s-wave tension R and the unsaturated
            # Coulomb-limit one R_Somm. The shared helper (Totani_reanalysis/make_paper_results_figures.py, not edited) writes
            # R_s and R_S into the panel text box, so rewrite those two labels here only.
            for t in ax.texts:
                s_ = t.get_text()
                if r"\mathcal{R}_{s}" in s_ or r"\mathcal{R}_{S}" in s_:
                    t.set_text(s_.replace(r"\mathcal{R}_{s}", r"\mathcal{R}").replace(r"\mathcal{R}_{S}", r"\mathcal{R}_{\rm Somm}"))
            # 26 Nov 2026 (axis E, item 2): small tensions printed as 0.00012 become 1.2\times10^{-4} (text only)
            for t in ax.texts:
                s_ = t.get_text()
                n_ = re.sub(r"=(0\.00\d*[1-9]\d*)\$", lambda m_: "=" + _sci(float(m_.group(1))) + "$", s_)
                if n_ != s_:
                    t.set_text(n_)
            # 26 Nov 2026 (axis E, item 2): move the two helper text boxes off the p-wave and Sommerfeld lines. Headroom of
            # one decade is added at the top (limit only) so the value box can sit above the d-wave line, and the thermal-relic
            # box goes below the Sommerfeld lines. Positions and limits only.
            ax.set_ylim(3.0e-28, 1.0e-17)
            for t in ax.texts:
                s_ = t.get_text()
                if "best" in s_ and "chi" in s_:
                    t.set_position((0.30, 0.985)); t.set_va("top")
                elif s_.startswith("thermal relic"):
                    x0_, _y0 = t.get_position()
                    t.set_position((x0_, 2.4e-27))
        axes[0].set_ylabel(r"$\langle\sigma v\rangle$ [cm$^3$ s$^{-1}$]")
        # 27 Nov 2026: the limit curves are named where they are drawn and the legend keeps
        # only the entries for the halo fits and the saturated Sommerfeld curve (was 12 entries). Text only, no artist changes.
        _dsph_direct_labels(fig, axes)
        _savefig(fig, out, "f_dsph_tension_WW_bb_twocomp")
    finally:
        _restore_style()


def envelope_dm(out: Path):
    """Replaces f_systematics_impact. Left: the halo spectrum of every gated member except the public-map rows, which the
    right panel also omits (23 Nov 2026 layout: wider left panel, every foreground and both bubble sets drawn, legend inside
    the axes). Colour is the bubble set (purple this work, pink CHZ published geometry, orange CHZ geometry refitted by us),
    line style the foreground (solid baseline, dashed OB-star), the thin lines are the 3D GALPROP v57 cross-checks and the
    dotted lines the GIEM alone (outside the range). Right: the prompt b-bbar dwarf tension R of each member against the
    envelope band. Stored values only.
    24 Nov 2026: the 2D IEM grid members (bins k00-k09, our bubbles) are thin dash-dot purple
    lines on the left and one "IEM grid" row with a marker per model on the right."""
    env = json.loads((ROB / "envelope" / "ENVELOPE.json").read_text())
    dm = {m["id"]: m for m in json.loads((ROB / "envelope" / "DM_FITS.json").read_text())["members"]}
    rg = json.loads((ROB / "envelope" / "RANGES_2D_3D.json").read_text())
    head = set(rg["headline_2d"]["halo_k05"]["members"])
    three = set(rg["additional_check_3d"]["halo_k05"]["members"])
    col = colours()
    # 26 Nov 2026 audit: giem/cholis_44c35636
    # (GIEM plus the CHZ set) was dropped from Table I on 23 Nov as double counting, so keep only giem/ours here. M_ feeds
    # both the left spectra and the right R markers.
    M_ = [m for m in env["members"] if m["gate"]["status"] == "pass" and m["id"] != "giem/cholis_44c35636"]
    # 25 Nov 2026. Height 3.5 -> 2.5 in, left y range -8..41 -> -8..24 (the plotted
    # spectra span -7.1 to 22.1 in these units, ENVELOPE.json gated members incl. the fig6/ours 16-84 band).
    fig, (aL, aR) = plt.subplots(1, 2, figsize=TP.scaled_figsize(7.0, 2.5),
                                 gridspec_kw={"width_ratios": [1.75, 1.0], "wspace": 0.30})   # 27 Nov 2026: left share 2.0 -> 1.75 ("slightly less")
    ls_fg = {"fig6": "-", "so_z6": "--"}
    # drawing order: thin 3D lines first, then the GIEM, then the thick 2D headline members on top
    for m in sorted(M_, key=lambda m: 0 if (m["id"] in three or m.get("grid")) else (1 if m["foreground"] == "giem" else 2)):
        if m["set"] == "cholis_public":
            continue
        s = m["spectrum_e2dnde"]
        E = np.array(s["E_GeV"], float)
        y = 1e5 * np.array(s["p50"], float)
        lo = 1e5 * np.array(s["p16"], float)
        hi = 1e5 * np.array(s["p84"], float)
        k = set_key(m["set"])
        if m.get("grid"):
            aL.plot(E, y, ls="-.", color=col[k], lw=0.7, alpha=0.6, zorder=2)
        elif m["id"] in head:
            aL.plot(E, y, ls=ls_fg.get(m["foreground"], "-"), color=col[k], lw=1.7, zorder=5)
            if m["id"] == "fig6/ours":
                aL.fill_between(E, lo, hi, color=col[k], alpha=0.18, lw=0, zorder=3)
        elif m["id"] in three:
            aL.plot(E, y, color=col[k], lw=0.7, alpha=0.5, zorder=2)
        elif m["foreground"] == "giem":
            aL.plot(E, y, ls=":", color=col[k], lw=1.3, alpha=0.9, zorder=3)
    aL.set_xscale("log")
    aL.axhline(0, color=TP.theme_ink("0.6"), lw=0.6, zorder=1)
    aL.axvspan(10, 40, color=TP.theme_ink("0.93"), lw=0, zorder=0)
    aL.set_xlim(1.2, 1100)
    aL.set_ylim(-8, 24)
    aL.grid(alpha=0.3)
    aL.set_xlabel("$E$ (GeV)")
    # 27 Nov 2026: the letters sit inside the axes, top left, as in
    # Fig. 10, on a white patch so the right panel's dashed R = 1 line does not run through its letter
    for ax_, lt_ in ((aL, "(a)"), (aR, "(b)")):
        ax_.text(0.02, 0.975, lt_, transform=ax_.transAxes, ha="left", va="top", fontsize=plt.rcParams["axes.titlesize"], zorder=20,
                 bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.85))
    # 25 Nov 2026 (compact Fig. 8, "make the plots take less vertical space"): same wording, wrapped onto two lines and
    # smaller so it fits the shorter axes without clipping.
    aL.set_ylabel("$E^2\\,\\mathrm{d}N/\\mathrm{d}E$\n[$10^{-5}$ MeV cm$^{-2}$ s$^{-1}$ sr$^{-1}$]")
    from matplotlib.lines import Line2D
    hL = [Line2D([], [], color=col["ours"], lw=1.7, label="Baseline, bubbles of this work"),
          Line2D([], [], color=col["cholis_44c35636"], lw=1.7, label="Baseline, CHZ set"),
          Line2D([], [], color=TP.theme_ink("0.25"), lw=1.7, ls="--", label="OB-star ($z_h = 6$ kpc)"),
          Line2D([], [], color=col["rederived"], lw=0.7, alpha=0.7, label=r"3D GALPROP v57, CHZ refitted$^\dagger$"),
          Line2D([], [], color=col["cholis_44c35636"], lw=0.7, alpha=0.7, label="3D GALPROP v57, CHZ set"),
          Line2D([], [], color=col["ours"], lw=0.7, alpha=0.7, label="3D GALPROP v57, this work"),
          *([Line2D([], [], color=col["ours"], lw=0.7, ls="-.", alpha=0.8,
                    label=f"2D IEM grid ({sum(1 for m in M_ if m.get('grid'))} models)")]
            if any(m.get("grid") for m in M_) else []),
          Line2D([], [], color=TP.theme_ink("0.35"), ls=":", lw=1.3, label="GIEM alone (outside range)")]
    # 24 Nov 2026
    # 25 Nov 2026: anchor -0.17 -> -0.27 (axes fraction) because the axes are now shorter
    # 25 Nov 2026. Provisional anchor only: both legends are repositioned after the right panel is drawn (see below).
    legL = aL.legend(handles=hL, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2,
                     handlelength=2.2, labelspacing=0.3, columnspacing=1.0, **TP.paper_legend_kw())   # dense legend: 8 + 5 entries
    # right panel: R_bb of every member, one row per foreground model with one marker per bubble set (23 Nov 2026: short
    # labels, so the left panel can be wider). Filled = 2D headline member, open = 3D cross-check, GIEM or refitted geometry.
    order = ["fig6", "so_z6", "iem_grid", "giem"]
    rows = {}
    for m in M_:
        f = dm.get(m["id"], {}).get("fits", {}).get("bb")
        if not f or m["set"] == "cholis_public":
            continue
        grp = 0 if m["id"] in head else (2 if m["foreground"] == "giem" else 1)
        fgr = "iem_grid" if m.get("grid") else m["foreground"]          # every grid model on one row
        rows.setdefault((grp, order.index(fgr) if fgr in order else 9, fgr), []).append(
            (f["R"], m, m["id"] in head))
    keys = sorted(rows, key=lambda k: (k[0], k[1], k[2]))
    B = _envelope_band()["bb"]
    aR.axvspan(B[0], B[1], color=col["ours"], alpha=0.10, lw=0, zorder=0)
    head_R = [R for k in keys if k[0] == 0 for R, _m, _h in rows[k]]
    aR.axvspan(min(head_R), max(head_R), color=col["ours"], alpha=0.22, lw=0, zorder=1)
    aR.axvline(B[2], color=col["ours"], lw=1.0, zorder=2)
    aR.axvline(1.0, color=TP.theme_ink("0.2"), lw=1.0, ls="--", zorder=2)
    yt, yl, yv, prev = [], [], 0.0, None
    for key in keys:
        if prev is not None and key[0] != prev:
            yv += 0.6
        prev = key[0]
        if key[2] == "iem_grid":
            Rs = [R for R, _m, _h in rows[key]]
            aR.plot([min(Rs), max(Rs)], [yv, yv], color=col["ours"], lw=0.8, alpha=0.6, zorder=4)
            aR.plot(Rs, [yv] * len(Rs), ls="", marker="|", ms=7, mew=1.1, color=col["ours"], zorder=5)
        else:
            for R, m, ish in rows[key]:
                k = set_key(m["set"])
                aR.plot([R], [yv], "o", ms=4.2, color=col[k], mfc=col[k] if ish else "none", mew=1.1, zorder=5)
        yt.append(yv)
        yl.append("IEM grid" if key[2] == "iem_grid" else FG.get(key[2], key[2]).replace(" ($z_h = 6$ kpc)", ""))
        yv += 1.0
    aR.set_yticks(yt)
    aR.set_yticklabels(yl, fontsize=_dense())
    aR.invert_yaxis()
    aR.set_xscale("log")
    aR.set_xlim(0.8, 14)
    aR.set_xlabel(r"Dwarf tension $\mathcal{R}_{b\bar b}$")
    aR.tick_params(axis="y", length=0)
    aR.grid(alpha=0.3, axis="x")
    from matplotlib.patches import Patch
    hR = [Patch(color=col["ours"], alpha=0.22, label="Range over 2D foregrounds"),
          Patch(color=col["ours"], alpha=0.10, label="Including the halo $J$-factor uncertainty"),
          Line2D([], [], marker="o", ls="", color=col["ours"], label="Bubbles: this work"),
          Line2D([], [], marker="o", ls="", color=col["cholis_44c35636"], label="Bubbles: CHZ set"),
          Line2D([], [], marker="o", ls="", color=col["rederived"], mfc="none", label=r"CHZ set, refitted$^\dagger$")]
    if any(k[2] == "iem_grid" for k in keys):
        hR.append(Line2D([], [], marker="|", ms=7, mew=1.1, ls="", color=col["ours"], label="IEM grid, one tick per model"))
    aR.set_ylim(yv + 0.7, -0.7)   # 24 Nov 2026: legend moved under the panel, so no room is reserved inside it
    # 25 Nov 2026: anchor -0.17 -> -0.27, as for the left legend
    legR = aR.legend(handles=hR, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=1,
                     labelspacing=0.3, borderpad=0.3, **TP.paper_legend_kw())
    # 25 Nov 2026. Layout is measured, not hand-tuned: (1) the top of the right (taller) legend goes a fixed small gap
    # below the lowest x-axis label of either panel, so it cannot overlap the labels and rises as far as is safe, (2) the left
    # legend is centred in figure coordinates on the right legend's vertical centre, and under the left axes horizontally.
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    gap = 3.0 / (fig.dpi / 72.0)                       # 3 pt in pixels
    ylab_bottom = min(ax.xaxis.label.get_window_extent().y0 for ax in (aL, aR))
    top_y = inv.transform((0.0, ylab_bottom - gap))[1]
    xR = inv.transform((0.5 * (aR.get_window_extent().x0 + aR.get_window_extent().x1), 0.0))[0]
    legR.set_bbox_to_anchor((xR, top_y), transform=fig.transFigure)
    legR._loc = 9                                      # "upper center" (anchor point is the top centre of the box)
    fig.canvas.draw()
    bR = legR.get_window_extent()
    cy_R = inv.transform((0.0, 0.5 * (bR.y0 + bR.y1)))[1]
    xL = inv.transform((0.5 * (aL.get_window_extent().x0 + aL.get_window_extent().x1), 0.0))[0]
    legL.set_bbox_to_anchor((xL, cy_R), transform=fig.transFigure)
    legL._loc = 10                                     # "center"
    fig.canvas.draw()
    bL = legL.get_window_extent()
    cy_L = inv.transform((0.0, 0.5 * (bL.y0 + bL.y1)))[1]
    print(f"envelope_dm legend centres (figure coords): left {cy_L:.5f}, right {cy_R:.5f}")
    _savefig(fig, out, "envelope_dm_paper")


_COV_COLS = [("ICS", "ICS"), ("gas", "Gas"), ("bubbles_pos", "Bubbles (+)"), ("bubbles_neg", r"Bubbles ($-$)"),
             ("interior_flat", "Flat interior"), ("cholis_flat", "Flat (CHZ)"), ("cholis_inner", "Inner (CHZ)"),
             ("cholis_cocoons", "Cocoons (CHZ)")]


def _cov_rowlab(r):
    fg, bs = r["member"].split("/")
    name = FG.get(fg, fg).replace(" ($z_h = 6$ kpc)", "")
    if r["fit"] == "with_interior":
        return f"{name}, + interior"
    if bs == "ours":
        return f"{name}, ours"
    if bs == "cholis_44c35636":
        return f"{name}, CHZ"
    return name + r", CHZ$^\dagger$"


def _cov_order(r):
    fg, bs = r["member"].split("/")
    fgs = list(FG)
    return (r["fit"] == "with_interior", r["is3d"], fgs.index(fg) if fg in fgs else 99,
            {"ours": 0, "cholis_44c35636": 1}.get(bs, 2))


def _cov_three_3d_ours(rows):
    """The three 3D 'ours' halo-alone rows of Fig. 9(a) (27 Nov 2026, "Fig. 9 reduced"): the three that differ most,
    by farthest-point sampling in the vector (r_ICS, r_gas, r_bubbles+, r_bubbles-) at 20.8 GeV, seeded with the most
    distant pair. Deterministic."""
    cand = [r for r in rows if r["fit"] == "halo_alone" and r["is3d"] and r["member"].endswith("/ours")]
    v = np.array([[r["bins"]["k05"]["r"][c] for c in ("ICS", "gas", "bubbles_pos", "bubbles_neg")] for r in cand])
    dist = np.linalg.norm(v[:, None, :] - v[None, :, :], axis=2)
    i, j = np.unravel_index(np.argmax(dist), dist.shape)
    chosen = [int(i), int(j)]
    while len(chosen) < 3:
        rest = [k for k in range(len(cand)) if k not in chosen]
        chosen.append(max(rest, key=lambda k: min(dist[k, c] for c in chosen)))
    return [cand[k]["member"] for k in sorted(chosen)]


def _cov_table_tex(removed):
    """Appendix table of the Fig. 9(a) rows that the reduced figure does not draw, from CORR_ENV.json only."""
    def f(v):
        if v is None:
            return "--"
        s = f"{v:+.2f}"
        return s.replace("+0.", "0.").replace("-0.", "$-$0.")
    cols = [c for c in _COV_COLS if c[0] != "interior_flat"]
    lines = ["% generated by robustness/make_paper_r2_figures.py (covariance_envelope) from",
             "% robustness/posterior_corr/CORR_ENV.json (bin k05, 20.8 GeV); do not edit by hand",
             r"\begin{table*}",
             r"\caption{\label{tab:covariance_rows} \rtwo{Posterior correlation $r$ between the halo normalisation and each template at "
             r"20.8~GeV for the halo fits that Fig.~\ref{fig:covariance}(a) does not show: the three-dimensional GALPROP foreground models "
             r"with our bubbles other than the three drawn there, and every three-dimensional fit with the CHZ structures (``CHZ'' at the "
             r"published geometry, $\dagger$ re-fitted by us, a check only, Sec.~\ref{sec:families}). A dash marks a template that is not in "
             r"that fit. Same convention and source as the figure.}}",
             r"\begin{ruledtabular}",
             r"\begin{tabular}{l" + "c" * len(cols) + "}",
             "Fit & " + " & ".join(l for _c, l in cols) + r" \\",
             r"\hline"]
    for r in removed:
        v = r["bins"]["k05"]["r"]
        lines.append(_cov_rowlab(r) + " & " + " & ".join(f(v.get(c)) for c, _l in cols) + r" \\")
    lines += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def covariance_envelope(out: Path):
    """Replaces the first-version f_posterior_template_covariance (baseline only). (a) r(halo, X) at 20.8 GeV for the admissible
    envelope members (halo-alone fits), and below them the interior fits (our outline); grey = not in that fit.
    (b) energy dependence for the fits with our bubbles, (c) with the CHZ bubble structures: line = median over
    members, band = full range. Numbers: posterior_corr/CORR_ENV.json (posterior_corr_envelope.py).
    27 Nov 2026: panel (a) keeps 19 of the 32 rows (every 2D row, every interior fit and the three
    3D 'ours' halo-alone rows that differ most, _cov_three_3d_ours) and the figure is shorter (5.6 in of the 6.9 in scaled
    height, block labels "2D" and "3D"). The 13 removed rows are written, by this function, to
    f_posterior_template_covariance_removed_rows.tex beside the figure. Panels (b) and (c) still use every row."""
    from matplotlib.colors import LinearSegmentedColormap
    d = json.loads((ROB / "posterior_corr" / "CORR_ENV.json").read_text())["rows"]
    COLS = _COV_COLS
    rowlab, order = _cov_rowlab, _cov_order
    ROWLAB_PT = 74   # distance of the "2D"/"3D" block labels from the heat map, past the longest row label at the dense size

    rows = sorted([r for r in d if r["bins"].get("k05")], key=order)
    three = _cov_three_3d_ours(rows)
    keep_ids = {(r["fit"], r["member"]) for r in rows
                if r["fit"] == "with_interior" or not r["is3d"] or (r["fit"] == "halo_alone" and r["member"] in three and r["is3d"])}
    removed = [r for r in rows if (r["fit"], r["member"]) not in keep_ids]
    rows = [r for r in rows if (r["fit"], r["member"]) in keep_ids]
    assert len(removed) + len(rows) == len([r for r in d if r["bins"].get("k05")])
    (out / "f_posterior_template_covariance_removed_rows.tex").write_text(_cov_table_tex(removed))
    M = np.full((len(rows), len(COLS)), np.nan)
    for i, r in enumerate(rows):
        for j, (c, _l) in enumerate(COLS):
            v = r["bins"]["k05"]["r"].get(c)
            M[i, j] = np.nan if v is None else v
    pal5 = palette()
    cm = LinearSegmentedColormap.from_list("rwb", [pal5[0], "#ffffff", pal5[2]])   # reference palette, purple - white - pink
    cm.set_bad("0.88")
    fig = plt.figure(figsize=TP.scaled_figsize(7.1, 5.6))   # 27 Nov 2026: was 6.9 with 32 rows in panel (a)
    # 27 Nov 2026: panel (a) takes the larger share of the width and the gaps between the
    # panels are cut (width_ratios 1.0:1.05 -> 1.3:1.0, wspace 0.42 -> 0.24)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1.0], hspace=0.40, wspace=0.24)
    axA = fig.add_subplot(gs[:, 0])
    im = axA.imshow(M, cmap=cm, vmin=-1, vmax=1, aspect="auto", interpolation="nearest")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                axA.text(j, i, f"{M[i, j]:+.2f}".replace("+0.", "0.").replace("-0.", r"$-$0."), ha="center", va="center",
                         fontsize=_dense(), color="white" if abs(M[i, j]) > 0.6 else "black")
    axA.set_xticks(range(len(COLS)))
    axA.set_xticklabels([l for _c, l in COLS], rotation=55, ha="right", fontsize=_dense())
    axA.set_yticks(range(len(rows)))
    axA.set_yticklabels([rowlab(r) for r in rows], fontsize=_dense())
    # separators between 2D / 3D halo-alone and the interior fits
    keys = [(r["fit"] == "with_interior", r["is3d"]) for r in rows]
    for i in range(1, len(rows)):
        if keys[i] != keys[i - 1]:
            axA.axhline(i - 0.5, color="k", lw=0.9 if keys[i][0] != keys[i - 1][0] else 0.5)
    axA.tick_params(length=0)
    axA.tick_params(axis="y", pad=2)
    # 17 Nov 2026: no orange/green category strips. The grouping is shown by neutral means only: the row labels
    # already name the bubble set, the separators above split 2D / 3D halo-alone and the interior fits, and a grey rotated
    # label to the left of each block names the foreground family. The matrix colours are the only colour.
    blocks, start = [], 0
    for i in range(1, len(rows) + 1):
        if i == len(rows) or keys[i] != keys[start]:
            blocks.append((start, i - 1))
            start = i
    for s0, s1 in blocks:
        wi, d3 = keys[s0]
        # 27 Nov 2026: short block labels, the row labels already say "+ interior" and a 2- or 3-row block is short
        name = "3D" if d3 else "2D"
        # 27 Nov 2026: placed by an offset in points from the left edge of the heat map (was -0.62 of the axes width), so the
        # gap to the row labels no longer depends on the panel width
        axA.annotate(name, xy=(0, (s0 + s1) / 2), xycoords=("axes fraction", "data"), xytext=(-ROWLAB_PT, 0),
                     textcoords="offset points", rotation=90, ha="center", va="center",
                     fontsize=_dense(), color=TP.theme_ink("0.15"))   # 26 Nov 2026 (axis E): was 6 pt in 0.35 grey
    axA.set_ylabel("")
    axA.set_xlabel("Template correlated with the fitted halo")
    axA.set_title(r"(a) $r$(halo, template) at 20.8 GeV", loc="left")
    # 23 Nov 2026: horizontal colour bar under panel (a), so its label no longer sits between (a) and the y axes of (b) and (c)
    cb = fig.colorbar(im, ax=axA, orientation="horizontal", fraction=0.025, pad=0.19, aspect=40)   # 27 Nov 2026: pad 0.17 -> 0.21, the absolute gap kept as the panel is shorter
    cb.set_label(r"$r$(halo, template)")

    pal = palette()

    def series(sel, comp):
        E, med, lo, hi = [], [], [], []
        for k in range(13):
            v = [r["bins"][f"k{k:02d}"]["r"].get(comp) for r in d if sel(r) and r["bins"].get(f"k{k:02d}")]
            v = [x for x in v if x is not None]
            if not v:
                continue
            e = next(r["bins"][f"k{k:02d}"]["E_GeV"] for r in d if r["bins"].get(f"k{k:02d}"))
            E.append(e); med.append(np.median(v)); lo.append(min(v)); hi.append(max(v))
        return np.array(E), np.array(med), np.array(lo), np.array(hi)

    ours = lambda r: r["fit"] == "halo_alone" and r["member"].endswith("/ours")
    chz = lambda r: r["fit"] == "halo_alone" and r["member"].endswith("/cholis_44c35636")
    chz_refit = lambda r: r["fit"] == "halo_alone" and not r["member"].endswith(("/ours", "/cholis_44c35636"))
    intf = lambda r: r["fit"] == "with_interior"
    panels = [("(b) Halo fitted with our bubble\ntemplates (2D and 3D)", [(ours, "ICS", "ICS", pal[0], "o", "-"), (ours, "gas", "Gas", pal[3], "^", "-"),
                                                   (ours, "bubbles_pos", "Bubbles (+)", pal[2], "s", "-"),
                                                   (ours, "bubbles_neg", r"Bubbles ($-$)", pal[4], "v", "-"),
                                                   (intf, "interior_flat", "Flat interior (interior fits)", "0.25", "D", "--")]),
              ("(c) Halo fitted with the CHZ structures,\npublished geometry", [(chz, "ICS", "ICS", pal[0], "o", "-"), (chz, "gas", "Gas", pal[3], "^", "-"),
                                                                (chz, "cholis_flat", "Flat", pal[2], "s", "-"),
                                                                (chz, "cholis_inner", "Inner", pal[1], "P", "-"),
                                                                (chz, "cholis_cocoons", "Cocoons", pal[4], "v", "-")])]
    for row, (title, ser) in enumerate(panels):
        ax = fig.add_subplot(gs[row, 1])
        for sel, comp, lab, c, mk, ls in ser:
            E, med, lo, hi = series(sel, comp)
            ax.fill_between(E, lo, hi, color=c, alpha=0.18, lw=0)
            ax.plot(E, med, ls=ls, marker=mk, ms=3, lw=1.1, color=c, label=lab)
            if row == 1 and comp.startswith("cholis_"):
                E2, med2, _l, _h = series(chz_refit, comp)
                ax.plot(E2, med2, ls="--", lw=0.9, color=c, alpha=0.9)
        if row == 1:
            ax.plot([], [], ls="--", color="0.3", lw=0.9, label=r"re-fitted geometry$^\dagger$ (check)")
        ax.axvspan(10, 40, color="0.85", alpha=0.5, lw=0, zorder=0)
        ax.axhline(0, color="0.4", lw=0.6, ls=":")
        ax.set_xscale("log"); ax.set_xlim(1, 1000); ax.set_ylim(-0.95, 1.05)
        ax.set_ylabel(r"$r$(halo, template)")
        ax.set_title(title, loc="left")
        # five or six entries over the top of the panel
        ax.legend(fontsize=_dense(), ncol=2, loc="upper center", handlelength=1.6, columnspacing=0.8,
                  **TP.paper_legend_kw())   # dense legend (TP's one smaller step): the fit-wide entries do not fit at 7.5
        if row == 1:
            ax.set_xlabel(r"$E$ (GeV)")
        else:
            ax.tick_params(labelbottom=False)
    _savefig(fig, out, "f_posterior_template_covariance")


def envelope_v2(out: Path):
    """Fig. 2 v2 (17 Nov 2026). Left: the 2D headline members (baseline, OB-star; ours and CHZ published geometry) plus
    'GIEM alone' (giem/ours, open, outside the quoted range), with the quoted range as a band. Right: 3D GALPROP
    cross-check as per-set ranges with members as ticks. CHZ appears only where its published geometry was fitted.
    Refitted-geometry (dagger) members, giem/cholis_44c35636 and the public-map rows are left out.
    24 Nov 2026 , "theres no reason the xaxis
    have tilted titles, just say OB-star and (z_h=6kpc) in smaller font beneath it"): column width (3.5 in), flat labels.
    24 Nov 2026: the 2D IEM grid members (envelope.py GRID_FAMILY, bins k00-k09, our bubbles)
    are one "IEM grid" column in each left panel, drawn as a min-max bar with one tick per model like the 3D panel. The
    grey band is the headline_2d span from RANGES_2D_3D.json, which now includes them."""
    env = {m["id"]: m for m in json.loads((ROB / "envelope" / "ENVELOPE.json").read_text())["members"]}
    rg = json.loads((ROB / "envelope" / "RANGES_2D_3D.json").read_text())
    head = rg["headline_2d"]["halo_k05"]
    three = [i for i in rg["additional_check_3d"]["halo_k05"]["members"] if env[i]["set"] in ("ours", "cholis_44c35636")]
    col = colours()
    has_grid = any(env[i].get("grid") for i in head["members"])
    fig, ax = plt.subplots(2, 2, figsize=TP.scaled_figsize(3.5, 3.4), sharey="row",
                           gridspec_kw={"width_ratios": [1.85 if has_grid else 1.55, 1.0], "height_ratios": [1.4, 1.0],
                                        "hspace": 0.06, "wspace": 0.06})
    (a1, b1), (a2, b2) = ax
    # ---- left: 2D headline
    grid = sorted(i for i in head["members"] if env[i].get("grid"))
    # x positions: without the grid as before (17-24 Nov), with it the pairs sit closer so four labels fit at column width
    xb, xo, dx = (0.0, 2.1, 0.9) if grid else (0.0, 2.4, 1.0)
    xg = 4.5 if grid else None                                  # the grid column sits between OB-star and GIEM
    xgiem = 6.1 if grid else 4.8
    cells = [("fig6", "ours", xb), ("fig6", "cholis_44c35636", xb + dx), ("so_z6", "ours", xo), ("so_z6", "cholis_44c35636", xo + dx),
             ("giem", "ours", xgiem)]
    for fgk, sk, x in cells:
        m = env[f"{fgk}/{sk}"]
        lo, mid, hi = m["halo_coefficient"]["k05"]
        d = m["two_dlnl"]["band_10_40"]
        alone = fgk == "giem"
        c = col[sk]
        a1.errorbar([x], [mid], yerr=[[mid - lo], [hi - mid]], fmt="o", ms=5, color=c, mfc="none" if alone else c, mew=1.2,
                    elinewidth=1.2, capsize=0)
        a2.bar([x], [d], width=0.8, color="none" if alone else c, edgecolor=c, lw=1.0)
    if grid:
        cg = col["ours"]
        for ax_, vals in ((a1, [env[i]["halo_coefficient"]["k05"][1] for i in grid]),
                          (a2, [env[i]["two_dlnl"]["band_10_40"] for i in grid])):
            ax_.plot([xg, xg], [min(vals), max(vals)], color=cg, lw=2.2, solid_capstyle="butt", zorder=2)
            ax_.plot([xg] * len(vals), vals, ls="", marker="_", ms=9, mew=1.2, color=cg, zorder=3)
    a1.axhspan(head["min"], head["max"], color=TP.theme_ink("0.88"), zorder=0, lw=0)
    ticks = [(xb + dx / 2, "Baseline", None), (xo + dx / 2, "OB-star", "($z_h = 6$ kpc)")]
    if grid:
        ticks.append((xg, "IEM grid", f"({len(grid)} models)"))
    ticks.append((xgiem, "GIEM", "(alone)"))
    a2.set_xticks([t[0] for t in ticks])
    a2.set_xticklabels([t[1] for t in ticks], rotation=0, fontsize=_dense())
    for xa, sub in ((t[0], t[2]) for t in ticks if t[2]):
        a2.annotate(sub, xy=(xa, 0.0), xycoords=("data", "axes fraction"), xytext=(0, -13), textcoords="offset points",
                    ha="center", va="top", fontsize=_dense())
    # 26 Nov 2026 (axis E): panel letters in the Fig. 9 style. The two columns are the two panels (a) and (b), each with its
    # halo-coefficient (top) and 2 Delta lnL (bottom) rows.
    a1.set_title("(a) 2D GALPROP\n(headline)", loc="left")
    # ---- right: 3D cross-check
    xs = {"ours": 0.0, "cholis_44c35636": 1.0}
    nmod = {}
    for sk, x in xs.items():
        ids = [i for i in three if env[i]["set"] == sk]
        c = col[sk]
        for row, ax_, vals in ((0, b1, [env[i]["halo_coefficient"]["k05"][1] for i in ids]),
                               (1, b2, [env[i]["two_dlnl"]["band_10_40"] for i in ids])):
            ax_.plot([x, x], [min(vals), max(vals)], color=c, lw=2.2, solid_capstyle="butt", zorder=2)
            ax_.plot([x] * len(vals), vals, ls="", marker="_", ms=9, mew=1.2, color=c, zorder=3)
        b1.text(x, max(env[i]["halo_coefficient"]["k05"][1] for i in ids) + 0.012, f"{len(ids)} models", ha="center", va="bottom",
                fontsize=_dense(), color=TP.theme_ink("0.35"))
        nmod[sk] = len(ids)
    b1.axhspan(head["min"], head["max"], color=TP.theme_ink("0.88"), zorder=0, lw=0)
    b2.set_xticks([0.0, 1.0])
    b2.set_xticklabels(["This work", "CHZ set"], rotation=0, fontsize=_dense())
    b1.set_xlim(-0.6, 1.6)
    b2.set_xlim(-0.6, 1.6)
    b1.set_title("(b) 3D GALPROP\n(check)", loc="left")
    for a in (a1, b1, a2, b2):
        a.grid(alpha=0.3, axis="y")
        a.grid(False, axis="x")
    a1.set_xlim(-0.6 if grid else -0.7, xgiem + (0.6 if grid else 0.7))
    a1.set_ylim(0.1, 0.46)
    for a in (a1, b1):
        a.tick_params(axis="x", length=0, labelbottom=False)
    for a in (a2, b2):
        a.tick_params(axis="x", length=0)
    b1.tick_params(axis="y", labelleft=False)
    b2.tick_params(axis="y", labelleft=False)
    a1.set_ylabel("Halo coeff. (20.8 GeV)")
    a2.set_ylabel("$2\\Delta\\ln\\mathcal{L}$ (10–40 GeV)")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    nq = head["n_members"]
    h = [Line2D([], [], marker="o", ls="", color=col["ours"], label="Bubbles: this work"),
         Line2D([], [], marker="o", ls="", color=col["cholis_44c35636"], label="Bubbles: CHZ set, published geometry"),
         Line2D([], [], marker="o", ls="", color="0.4", mfc="none", label="No bubble template, outside quoted range"),
         Patch(facecolor=TP.theme_ink("0.88"), edgecolor="none",
               label=f"Quoted range: span of the {'four' if nq == 4 else nq} 2D members")]
    # 24 Nov 2026
    fig.canvas.draw()
    ybot = a2.get_position().y0 - 0.10
    fig.legend(handles=h, ncol=1, loc="upper center", bbox_to_anchor=(0.5, ybot), **TP.paper_legend_kw())
    fig.align_ylabels()
    _savefig(fig, out, "envelope_paper_v2")


FIGS.update({"envelope_paper_v2": envelope_v2, "diskcut_ratio_left": diskcut_left, "f_dsph_tension_WW_bb_twocomp": dsph_tension_twocomp,
             "envelope_dm_paper": envelope_dm, "f_dsph_tension_WW_bb": dsph_tension,
             "f8_pole_flux_profiles": pole_flux, "f_annih_bb_WW": annihilation, "f_decay_rho1": decay,
             "f_posterior_template_covariance": covariance_envelope})


# The manuscript's figures/ folder is filled straight from this output folder; nothing is copied by hand.
# Figures are written to $HALO_FIGURES_DIR, by default paper_figures/ at the repository root (override with --out-dir).
PAPER_FIGS = Path(os.environ.get("HALO_FIGURES_DIR", ROB.parents[1] / "paper_figures"))
CONF_FIGS = PAPER_FIGS / "conference"

STYLE = "paper"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=PAPER_FIGS,
                    help="default: paper_figures/ at the repository root, or $HALO_FIGURES_DIR")
    ap.add_argument("--only", nargs="*", choices=list(FIGS), default=list(FIGS))
    ap.add_argument("--style", default="paper", help="paper (default) or a talk style such as dark_transparent; "
                    "non-paper styles default to the manuscript's figures_conference/ folder")
    ap.add_argument("--diskcut-report", type=Path, default=None,
                    help="diskcut_pixelwise_report.md for the disk-cut figure (default: the paper's report)")
    ap.add_argument("--diskcut-suffix", default="", help="suffix for the disk-cut output name, e.g. _23981")
    a = ap.parse_args()
    global STYLE, DISKCUT_REPORT, DISKCUT_SUFFIX
    STYLE = a.style
    DISKCUT_REPORT, DISKCUT_SUFFIX = a.diskcut_report, a.diskcut_suffix
    if STYLE != "paper" and a.out_dir == PAPER_FIGS:
        a.out_dir = CONF_FIGS
    _paper_style()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for name in a.only:
        FIGS[name](a.out_dir)
        print("->", a.out_dir / f"{name}.pdf")


if __name__ == "__main__":
    main()
