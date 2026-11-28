#!/usr/bin/env python3
"""Figures for the dark-matter limit recomputation: published fig6 against a new halo spectrum.

    python3 robustness/common/dm_limit_figures.py --analysis cholis_bubbles \
        --new cholis_ii_k03_07 --reference fig6_published --bins 3-7 --splice cholis_ii_splice_fig6 --style both

Reads only files written by dm_limits.py (DM_limits_<id>.json, scans/<id>/<ch>/mass_scan_results.npz) and
halo_spectrum.py (spectra/<id>.halo.npz) under robustness/<analysis>/dm_limits/. Writes to
robustness/<analysis>/figures/dm_limits/ (paper style) and .../conference/ (dark, transparent). Never to
figures/paper_plots/ or the published paper figure folders.

1  dm_spectrum_<new>          halo spectra (pole convention) with the bb and WW best fits, pulls below
2  dm_tension_overlay_<new>   sigma v(m) of both spectra, the s-wave dwarf limit, J-only bands, R values
3  dm_tension_panel_<new>     the paper's dwarf-tension panel drawn for the new spectrum alone, with the
                              forced published-R annotation switched off and the new J-only band
4  dm_chi2_split_<new>        chi^2 by energy range for each row (splice row labelled as sensitivity only)

Every figure carries the footer: statistical only, template-level, 2D GALPROP foregrounds, plus the bin
set and SPLICE / PROVISIONAL tags of the row.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COMMON = Path(__file__).resolve().parent
sys.path.insert(0, str(COMMON))
import rpaths as RP  # noqa: E402
import dm_limits as D  # noqa: E402
import halo_spectrum as HS  # noqa: E402

sys.path.insert(0, str(RP.REPO))
from helpers import plot_style as TP  # noqa: E402

CH_LABEL = {"bb": r"$b\bar b$", "WW": r"$W^+W^-$", "WWZZ": r"$W^+W^-$:$ZZ$ = 2:1", "tautau": r"$\tau^+\tau^-$"}
YLAB = r"$E^2\,\mathrm{d}N/\mathrm{d}E$ at the poles" + "\n" + r"[MeV cm$^{-2}$ s$^{-1}$ sr$^{-1}$]"


def colours():
    ramp = TP.get_cmap_colors(cmap_name="plasma", n=8, start=0.12, end=0.92)
    # The operative dwarf limit keeps the theme ink (as in the paper), so the two halo rows take far
    # ramp entries, never neighbours: published = ramp[1], new = ramp[5], splice = ramp[3] hatched.
    return dict(ref=ramp[1], new=ramp[5], splice=ramp[3])


def out_dir(analysis: str, style: str) -> Path:
    d = RP.fig_dir(analysis) / "dm_limits"
    if style != "paper":
        d = d / ("conference" if style == "conference_dark" else style)
    d.mkdir(parents=True, exist_ok=True)
    return d


def footer(fig, text, rect_bottom):
    fig.text(0.005, 0.005, text, fontsize="x-small", color=TP.theme_ink("0.3"), ha="left", va="bottom", wrap=True)


def save(fig, d: Path, stem: str):
    kw = TP.current_savefig_kwargs(bbox_inches="tight")
    for ext in ("pdf", "png"):
        fig.savefig(d / f"{stem}.{ext}", dpi=200, **kw)
    plt.close(fig)
    return d / f"{stem}.png"


def _spec_points(spec):
    iso = spec["iso_target_e2"]
    k = np.array(spec["present_bins"])
    y = spec["f_p50"][k] * iso[k]
    lo = np.maximum(y - spec["f_p16"][k] * iso[k], 0)
    hi = np.maximum(spec["f_p84"][k] * iso[k] - y, 0)
    return spec["E_GeV"][k], y, lo, hi, k


def fig_spectrum(res, spec_new, spec_ref, bins, tags, c, d, stem, foot):
    chans = ("bb", "WW")
    fig, axes = plt.subplots(2, 2, figsize=TP.scaled_figsize(7.05, 5.0), sharex=True,
                             gridspec_kw=dict(height_ratios=[3, 1.2], hspace=0.05))
    Eg = np.geomspace(1.0, 1100.0, 400)
    for j, ch in enumerate(chans):
        ax, axr = axes[0, j], axes[1, j]
        for name, spec, rr, col, mk, mfc in (("published fig6", spec_ref, res["reference"]["results"][ch], c["ref"], "o", "none"),
                                             (res["label_new"], spec_new, res["results"][ch], c["new"], "s", c["new"])):
            E, y, lo, hi, k = _spec_points(spec)
            ax.errorbar(E, y, yerr=[lo, hi], fmt=mk, ms=4, mfc=mfc, mec=col, color=col, capsize=1.5, lw=1.0, ls="none",
                        label=f"{name} (points)")
            f = D.dnde_func(ch)
            model = rr["sigmav"] / D.W.SIGMA_V_REF * D.W.pole_flux_ref(Eg, rr["m"], f)
            ax.plot(Eg, model, "-", color=col, lw=1.4,
                    label=rf"{name} fit: $m_\chi$ = {rr['m']:.0f} GeV, $\chi^2$/ndof = {rr['chi2']:.1f}/{rr['ndof']}")
            used = np.array(rr["bins_used"])
            axr.plot(spec["E_GeV"][used], rr["pulls"], mk, color=col, mfc=mfc, ms=4)
        if bins is not None:
            e = spec_ref["E_GeV"]
            for a_ in (ax, axr):
                a_.axvspan(np.sqrt(e[bins[0]] * e[bins[0] - 1]) if bins[0] > 0 else 1.0,
                           np.sqrt(e[bins[-1]] * e[bins[-1] + 1]) if bins[-1] < 12 else 1100,
                           color=TP.theme_ink("0.5"), alpha=0.10, lw=0, zorder=0)
        ax.set_xscale("log")
        ax.set_ylim(-0.1e-4, 0.6e-4)
        ax.axhline(0, color=TP.theme_ink("0.5"), lw=0.6)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        axr.axhline(0, color=TP.theme_ink("0.5"), lw=0.6)
        axr.set_xlabel(r"$E$ [GeV]")
        axr.set_ylabel("pull")
        if j == 0:
            ax.set_ylabel(YLAB)
        ax.set_title(CH_LABEL[ch] + " fits", fontsize="small")
        h, l = ax.get_legend_handles_labels()
        ax.legend(h[:2], [x.split(" fit: ")[1] for x in l[:2]], fontsize="xx-small", loc="upper right",
                  title="best fits", title_fontsize="xx-small", **TP.theme_legend_kw())
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h[2:], l[2:], loc="lower center", ncol=2, fontsize="x-small", bbox_to_anchor=(0.5, 0.06),
               **TP.theme_legend_kw())
    fig.suptitle("Halo spectrum and annihilation fits" + (f" ({', '.join(tags)})" if tags else ""), fontsize="medium")
    fig.subplots_adjust(left=0.11, right=0.98, top=0.90, bottom=0.25, wspace=0.22)
    footer(fig, foot, 0.06)
    return save(fig, d, stem)


def _scan(scan_dir, sid, ch):
    z = np.load(scan_dir / sid / ch / "mass_scan_results.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


def fig_tension_overlay(res, scan_dir, new_sid, ref_sid, c, d, stem, foot, bins_txt):
    chans = ("WW", "bb")
    fig, axes = plt.subplots(1, 2, figsize=TP.scaled_figsize(7.05, 4.0), sharey=True)
    for ax, ch in zip(axes, chans):
        mg = np.geomspace(150, 2000, 200)
        ul = np.array([D.dsph_ul(m, ch) for m in mg])
        ax.plot(mg, ul, "-", color=TP.theme_ink("0.15"), lw=1.9, label=r"$s$-wave dSph limit (Hoof et al. 2020)")
        ax.axhline(D.THERMAL_RELIC, color=TP.theme_ink("0.55"), lw=1.0, ls=(0, (1, 1)), label=r"$s$-wave thermal relic")
        txt = []
        for name, sid, rr, col, hatch in (("published fig6", ref_sid, res["reference"]["results"][ch], c["ref"], None),
                                          (res["label_new"], new_sid, res["results"][ch], c["new"], "////")):
            s = _scan(scan_dir, sid, ch)
            m, sv = np.asarray(s["masses_GeV"], float), np.asarray(s["sigmav_best"], float)
            ok = np.isfinite(sv) & (sv > 0)
            ax.plot(m[ok], sv[ok], "-", color=col, lw=2.0, label=f"{name}, halo best fit")
            lo, hi = rr["band_J_only"]
            f_lo, f_hi = lo / rr["R"], hi / rr["R"]
            if hatch:
                ax.fill_between(m[ok], sv[ok] * f_lo, sv[ok] * f_hi, facecolor="none", edgecolor=col, hatch=hatch, lw=0,
                                alpha=0.6, label=f"{name}, J-factor legs only")
            else:
                ax.fill_between(m[ok], sv[ok] * f_lo, sv[ok] * f_hi, color=col, alpha=0.12, lw=0,
                                label=f"{name}, J-factor legs only")
            ax.plot([rr["m"]], [rr["sigmav"]], "*", ms=12, color=col, mec=TP.theme_ink("k"), mew=0.5)
            short = "fig6" if name.startswith("published") else "A8 (ii)"
            txt.append(rf"{short}: $m_\chi$ = {rr['m']:.0f} GeV, $\mathcal{{R}}$ = {rr['R']:.2f} [{lo:.1f}, {hi:.1f}]")
        pub = D.PUBLISHED_TOTAL_BAND[ch]
        txt.append(f"published 13-bin band, incl. foreground leg:\n{pub[2]} [{pub[0]}, {pub[1]}] (quoted, not applied)")
        ax.text(0.03, 0.97, CH_LABEL[ch] + "\n" + "\n".join(txt), transform=ax.transAxes, va="top",
                fontsize="xx-small", bbox=dict(boxstyle="round", fc=TP.theme_ink("white"), ec=TP.theme_ink("0.7"), alpha=0.85))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(150, 2000)
        ax.set_ylim(1e-27, 1e-21)
        ax.set_xlabel(r"$m_\chi$ [GeV]")
        ax.grid(True, which="both", alpha=0.14)
    axes[0].set_ylabel(r"$\langle\sigma v\rangle$ [cm$^3$ s$^{-1}$]")
    fig.suptitle(f"Dwarf comparison, {bins_txt}", fontsize="medium")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize="x-small", bbox_to_anchor=(0.5, 0.07), **TP.theme_legend_kw())
    fig.tight_layout(rect=(0, 0.24, 1, 0.95))
    footer(fig, foot, 0.2)
    return save(fig, d, stem)


def fig_tension_panel(res, scan_dir, new_sid, d, stem, foot, style):
    """The paper's dwarf-tension panel for the new spectrum alone. The module's forced published-R
    annotation and published band are overridden here, for this figure only (module constants, no edit)."""
    sys.path.insert(0, str(RP.REAN))
    import make_paper_results_figures as MPF
    sizing = MPF.style_sizing(style, linewidth=1.4 if style == "paper" else None)
    MPF.apply_plot_style(style, base_fontsize=sizing["fontsize"], linewidth=sizing["linewidth"], n_colors=8,
                         cmap_name="plasma")
    MPF._set_theme(style)
    saved = (MPF.ANNOTATE_ON_BAND_ANCHOR, dict(MPF.R_BAND), MPF.PPPC)
    try:
        MPF.ANNOTATE_ON_BAND_ANCHOR = False
        MPF.R_BAND.clear()
        MPF.R_BAND.update({ch: (*res["results"][ch]["band_J_only"], res["results"][ch]["R"]) for ch in ("bb", "WW")})
        MPF.PPPC = scan_dir
        fig, axes = plt.subplots(1, 2, figsize=MPF._figsize(MPF.FULL_W, 4.0), sharey=True)
        col = MPF._dsph_tension_halo_colour()
        for ax, ch in zip(axes, ["WW", "bb"]):
            MPF._dsph_tension_panel(ax, ch, fit=new_sid, sig_col={ch: col}, limit_styles=MPF._limit_styles())
        axes[0].set_ylabel(r"$\langle\sigma v\rangle$ [cm$^3$ s$^{-1}$]")
        h, l = axes[1].get_legend_handles_labels()
        l = [x.replace("halo (syst. range)", "halo (J-factor legs only)") for x in l]
        fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.08), fontsize="x-small", **MPF.LEGEND_KW)
        fig.tight_layout(rect=(0, 0.26, 1, 1))
        footer(fig, foot, 0.2)
        return save(fig, d, stem)
    finally:
        MPF.ANNOTATE_ON_BAND_ANCHOR = saved[0]
        MPF.R_BAND.clear()
        MPF.R_BAND.update(saved[1])
        MPF.PPPC = saved[2]


def fig_chi2_split(rows, c, d, stem, foot):
    ranges = [("le7.3", r"$\leq$7.3 GeV"), ("10-40", "10-40 GeV"), ("40-200", "40-200 GeV"), ("gt200", ">200 GeV")]
    fig, axes = plt.subplots(1, 2, figsize=TP.scaled_figsize(7.05, 3.4), sharey=False)
    for ax, ch in zip(axes, ("bb", "WW")):
        w = 0.8 / len(rows)
        for j, (name, r, col, hatch) in enumerate(rows):
            v = [r[ch]["chi2_by_range"][k]["chi2"] for k, _ in ranges]
            ax.bar(np.arange(4) + (j - (len(rows) - 1) / 2) * w, v, width=w, color=col if not hatch else "none",
                   edgecolor=col, hatch=hatch, lw=0.8,
                   label=f"{name}: {r[ch]['chi2']:.1f}/{r[ch]['ndof']}, $m_\\chi$ {r[ch]['m']:.0f} GeV")
        ax.set_xticks(range(4), [t for _, t in ranges], fontsize="x-small")
        ax.set_ylabel(r"$\chi^2$ contribution")
        ax.set_title(CH_LABEL[ch], fontsize="medium")
    h, l = axes[0].get_legend_handles_labels()
    h2, l2 = axes[1].get_legend_handles_labels()
    fig.legend(h, [f"{x}  |  WW: {y.rsplit(': ', 1)[1]}" for x, y in zip(l, l2)], loc="lower center", ncol=1,
               fontsize="xx-small", bbox_to_anchor=(0.5, 0.07), title="row: bb chi2/ndof, mass  |  WW", title_fontsize="xx-small",
               **TP.theme_legend_kw())
    fig.tight_layout(rect=(0, 0.33, 1, 1))
    footer(fig, foot, 0.08)
    return save(fig, d, stem)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", default="cholis_bubbles", choices=RP.ANALYSES)
    ap.add_argument("--new", required=True, help="spectrum id of the new row (its DM_limits_<id>.json must exist)")
    ap.add_argument("--reference", default="fig6_published")
    ap.add_argument("--bins", default=None, help="bin set used in the fit of --new (for the scan folder and labels)")
    ap.add_argument("--splice", default=None, help="optional splice row id, shown in the chi^2 split only")
    ap.add_argument("--label-new", default="Cholis et al. components (A8 ii)")
    ap.add_argument("--style", choices=list(TP.STYLE_CHOICES) + ["both"], default="both")
    a = ap.parse_args(argv)
    base = RP.analysis_dir(a.analysis) / "dm_limits"
    res = json.loads((base / f"DM_limits_{a.new}.json").read_text())
    res["label_new"] = a.label_new
    bins = HS.parse_bins(a.bins) if a.bins else None
    suffix = f"_k{bins[0]:02d}_{bins[-1]:02d}" if bins else ""
    spec_new = HS.load(base / "spectra" / f"{a.new}.halo.npz")
    spec_ref = HS.load(base / "spectra" / f"{a.reference}.halo.npz")
    if bins:
        for sp in (spec_new, spec_ref):
            for key in ("f_p16", "f_p50", "f_p84"):
                keep = np.zeros(13, bool)
                keep[bins] = True
                sp[key] = np.where(keep, sp[key], np.nan)
            sp["present_bins"] = [k for k in sp["present_bins"] if k in bins]
    bins_txt = f"bins k{bins[0]:02d}-k{bins[-1]:02d} only (matched bins)" if bins else "all bins"
    tags = list(res.get("row_tags", []))
    foot = f"{res['labels']}. Band: J-factor legs only, the published 15-model foreground leg is quoted, not applied. " \
           f"Baseline: pixelwise fig6 on the same bins, no re-anchoring. 2 Delta lnL is never a significance."
    splice = None
    if a.splice:
        splice = json.loads((base / f"DM_limits_{a.splice}.json").read_text())
    styles = ["paper", "conference_dark"] if a.style == "both" else [TP.normalise_plot_style(a.style)]
    for st in styles:
        TP.apply_plot_style(st)
        c = colours()
        d = out_dir(a.analysis, st)
        made = [fig_spectrum(res, spec_new, spec_ref, bins, tags, c, d, f"dm_spectrum_{a.new}", foot),
                fig_tension_overlay(res, base / "scans", a.new + suffix, a.reference + suffix, c, d,
                                    f"dm_tension_overlay_{a.new}", foot, bins_txt)]
        made.append(fig_tension_panel(res, base / "scans", a.new + suffix, d, f"dm_tension_panel_{a.new}",
                                      foot + " Annotated R is this spectrum's own, not the published value.", st))
        TP.apply_plot_style(st)
        c = colours()
        rows = [(f"published fig6, {bins_txt}", res["reference"]["results"], c["ref"], None),
                (f"{a.label_new}, {bins_txt}", res["results"], c["new"], None)]
        if splice:
            rows += [("published fig6, all bins", splice["reference"]["results"], TP.theme_ink("0.55"), None),
                     ("SPLICE (sensitivity only): A8 ii at k03-k07 in fig6", splice["results"], c["splice"], "///")]
        made.append(fig_chi2_split(rows, c, d, f"dm_chi2_split_{a.new}", foot))
        for p in made:
            print(f"[{st}] {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
