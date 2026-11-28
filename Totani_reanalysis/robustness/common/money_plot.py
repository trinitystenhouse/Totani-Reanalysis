"""Shared pieces of the per-analysis money plots (robustness/make_money_plots.py).

Spectrum: a halo coefficient c multiplies the rho^2 template (or a piece of it restricted to a
region), so the halo intensity averaged over that region is c x <I_rho2>_region, with
<I>_region = sum(mu / exposure) / sum(Omega) / Delta E over the unmasked pixels of the region
(edep mask, |l| <= 60, 10 <= |b| <= 60). Plotted as E^2 dN/dE [MeV cm^-2 s^-1 sr^-1].
The same conversion reproduces the published A1, A4 and A5 coefficient ratios (26 Oct 2026).

Likelihood: 2 Delta lnL = 2 (loglike_ml(A) - loglike_ml(B)) per energy bin, the statistic that
reproduces the published fig6 against fig4 values (926.8 over 10-40 GeV). A diagnostic, not a
significance. Chains: the stranded leading steps are dropped as in a5b_shape.load_clean.

Run lookup order: the chain cache ($R2_CACHE), the laptop runs in the staging mirror, the
published pixelwise fits (pixelwise_mcmc_results_<name>). Nothing is interpolated or filled.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from astropy.io import fits  # noqa: E402

import sys  # noqa: E402

import rpaths as RP  # noqa: E402

sys.path.insert(0, str(RP.REPO))                      # the repository/helpers
from helpers import plot_style as TP  # noqa: E402

HALO = "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf"
PUB = RP.REAN / "mcmc" / "fit_results" / "pixelwise_mcmc"
PROC = RP.REPO / "fermi_data" / "totani" / "processed"
TDIR = PROC / "templates"
LP_JUNK = 1e4
BAND = (4, 5, 6)          # 10-40 GeV
ALL = tuple(range(13))
# Okabe-Ito, colour-blind safe; black is the baseline.
OI = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#999999"]


# ----------------------------------------------------------------------------- runs

def run_dirs(run: str) -> list[Path]:
    return [RP.CACHE / run, RP.LAPTOP_RUNS / run, PUB / f"pixelwise_mcmc_results_{run}"]


@lru_cache(maxsize=None)
def replacements() -> dict:
    """Registry `replacements`: "run:kNN" -> the rerun standing in for that bin."""
    import yaml
    reg = yaml.safe_load((Path(__file__).resolve().parent / "results_registry.yaml").read_text())
    return {k: (v["run"] if isinstance(v, dict) else str(v)) for k, v in (reg.get("replacements") or {}).items()}


def bin_file(run: str, k: int) -> Path | None:
    """First location holding this bin (cache, then laptop runs, then published). A bin listed in
    the registry's `replacements` is read from its rerun instead."""
    run = replacements().get(f"{run}:k{k:02d}", run)
    for d in run_dirs(run):
        p = d / f"mcmc_results_k{k:02d}.npz"
        if p.exists():
            return p
    return None


@lru_cache(maxsize=None)
def load(run: str, k: int):
    p = bin_file(run, k)
    if p is None:
        return None
    z = np.load(p, allow_pickle=True)
    out = {"labels": [str(x) for x in z["labels"]], "loglike_ml": float(z["loglike_ml"]),
           "E": float(z["Ectr_mev"]) if "Ectr_mev" in z.files else None}
    if "chain" in z.files:
        ch, lp = np.asarray(z["chain"], float), np.asarray(z["logprob"], float)
        bad = np.where((lp < lp.max() - LP_JUNK).any(axis=1))[0]
        first = int(bad[-1]) + 1 if len(bad) else 0
        out["chain"] = ch[first:].reshape(-1, ch.shape[-1])
    else:
        out["chain"] = None
    out["p16"], out["p50"], out["p84"] = (np.asarray(z[f"f_p{q}"], float) for q in (16, 50, 84))
    return out


def present_bins(run: str, bins=ALL) -> list[int]:
    return [k for k in bins if load(run, k) is not None]


def missing(run: str, bins) -> list[int]:
    return [k for k in bins if load(run, k) is None]


def coef(run: str, k: int, label: str):
    """(p16, p50, p84) of a coefficient, from the cleaned chain where present."""
    r = load(run, k)
    if r is None or label not in r["labels"]:
        return None
    i = r["labels"].index(label)
    if r["chain"] is not None:
        return np.percentile(r["chain"][:, i], [16, 50, 84])
    return np.array([r["p16"][i], r["p50"][i], r["p84"][i]])


def two_dlnl(run_a: str, run_b: str, bins=ALL) -> dict[int, float]:
    out = {}
    for k in bins:
        a, b = load(run_a, k), load(run_b, k)
        if a is not None and b is not None:
            out[k] = 2.0 * (a["loglike_ml"] - b["loglike_ml"])
    return out


# ----------------------------------------------------------------------------- sky

class Sky:
    """rho^2 template intensity averaged over regions, on the analysis grid."""

    def __init__(self, template: str = HALO):
        self.mu = fits.getdata(TDIR / f"mu_{template}_counts.fits").astype(float)
        self.expo = fits.getdata(PROC / "expcube_1000to1000000.fits").astype(float)
        self.mask = fits.getdata(TDIR / "mask_sources_combined_edep.fits").astype(bool)
        h = fits.getheader(PROC / "counts_ccube_1000to1000000.fits")
        eb = fits.getdata(PROC / "counts_ccube_1000to1000000.fits", "EBOUNDS")
        self.emin, self.emax = eb["E_MIN"] / 1e3, eb["E_MAX"] / 1e3          # keV -> MeV
        self.ectr = np.sqrt(self.emin * self.emax)
        n = self.mu.shape[-1]
        i = np.arange(n)
        l = (i + 1 - h["CRPIX1"]) * h["CDELT1"] + h["CRVAL1"]
        b = (i + 1 - h["CRPIX2"]) * h["CDELT2"] + h["CRVAL2"]
        L, B = np.meshgrid(((l + 180) % 360) - 180, b)
        self.L, self.B = L, B
        self.psi = np.degrees(np.arccos(np.cos(np.radians(L)) * np.cos(np.radians(B))))
        self.roi = (np.abs(L) <= 60) & (np.abs(B) <= 60) & (np.abs(B) >= 10)
        self.omega = np.radians(abs(h["CDELT1"])) * np.radians(abs(h["CDELT2"])) * np.cos(np.radians(B))

    def region(self, tag: str):
        al, ab, b = np.abs(self.L), np.abs(self.B), self.B
        if tag == "roi":
            return np.ones_like(self.roi)
        if tag.startswith("psi"):
            lo, hi = map(float, tag[3:].split("_"))
            return (self.psi >= lo) & (self.psi < hi)
        if tag.startswith("lat"):                       # independent band fits, lat10_20
            lo, hi = map(float, tag[3:].split("_"))
            return (ab >= lo) & (ab < hi)
        p = tag.split("_")
        if p[0] in ("bN", "bS"):
            hemi = b > 0 if p[0] == "bN" else b < 0
            llo, lhi = float(p[1][1:]), float(p[2])
            return hemi & (al >= llo) & (al < lhi)
        blo, bhi = float(p[0][1:]), float(p[1])
        if len(p) == 2:
            return (ab >= blo) & (ab < bhi)
        llo, lhi = float(p[2][1:]), float(p[3])
        return (ab >= blo) & (ab < bhi) & (al >= llo) & (al < lhi)

    @lru_cache(maxsize=None)
    def e2_unit(self, tag: str, k: int) -> float:
        """E^2 dN/dE [MeV cm^-2 s^-1 sr^-1] of the template with coefficient 1, region average."""
        keep = self.roi & self.region(tag) & self.mask[k]
        e = np.sqrt(self.expo[k] * self.expo[k + 1])
        i_per_mev = (self.mu[k][keep] / e[keep]).sum() / self.omega[keep].sum() / (self.emax[k] - self.emin[k])
        return float(self.ectr[k] ** 2 * i_per_mev)


def spectrum(sky: Sky, run: str, label: str, tag: str, bins=ALL):
    """Arrays E [GeV], p16, p50, p84 of E^2 dN/dE for one coefficient in one region."""
    E, q = [], []
    for k in bins:
        c = coef(run, k, label)
        if c is None:
            continue
        E.append(sky.ectr[k] / 1e3)
        q.append(c * sky.e2_unit(tag, k))
    if not E:
        return None
    q = np.array(q)
    return np.array(E), q[:, 0], q[:, 1], q[:, 2]


# ----------------------------------------------------------------------------- style

STYLE = {"name": "paper"}
YLAB_SPEC = "$E^2\\,dN/dE$\n[MeV cm$^{-2}$ s$^{-1}$ sr$^{-1}$], region average"


def set_style(style: str = "paper") -> str:
    """Install the authors house style and remember it. 'paper' is opaque and light,
    'conference_dark' (alias 'conference') is dark and transparent, 'conference_light' is light
    and transparent. Call before creating each figure."""
    name = TP.normalise_plot_style(style, default="paper")
    TP.apply_plot_style(name)
    STYLE["name"] = name
    return name


def col(c):
    """Series colour in the active style: black baseline -> theme ink; the Okabe-Ito entries
    -> the house plasma ramp (lifted on the dark styles); any other colour unchanged."""
    if c in ("#000000", "k", "black"):
        return TP.theme_ink("k")
    if c in OI[1:]:
        ramp = TP.get_cmap_colors(cmap_name="plasma", n=len(OI) - 1, start=0.12, end=0.92)
        return ramp[OI.index(c) - 1]
    return c


def ink():
    return TP.current_ink()


def wrap(text: str, width: int = 46) -> str:
    import textwrap
    return "\n".join(textwrap.wrap(text, width)) if len(text) > width else text


def out_dir(analysis: str) -> Path:
    """Paper figures stay where they were, other styles go in a sub-folder named for the style."""
    d = RP.fig_dir(analysis)
    if STYLE["name"] == "paper":
        return d
    sub = d / ("conference" if STYLE["name"] == "conference_dark" else STYLE["name"])
    sub.mkdir(parents=True, exist_ok=True)
    return sub


# ----------------------------------------------------------------------------- drawing

def new_figure(npanels: int):
    fig, axes = plt.subplots(1, npanels, figsize=TP.scaled_figsize(5.2 * npanels, 4.8))
    return fig, np.atleast_1d(axes)


def draw_spectrum(ax, sky, series, title="Halo spectrum"):
    """series: list of (name, run, label, tag, colour, style)."""
    drawn = 0
    for j, (name, run, label, tag, c, ls) in enumerate(series):
        s = spectrum(sky, run, label, tag)
        if s is None:
            continue
        E, lo, mid, hi = s
        x = E * (1 + 0.025 * (j - len(series) / 2))       # small offsets so error bars do not overlap
        ax.errorbar(x, mid, yerr=[mid - lo, hi - mid], fmt="o" if ls == "-" else "s", ms=3.5, lw=1.1,
                    color=col(c), ls=ls, label=name, capsize=0)
        drawn += 1
    ax.set_xscale("log")
    ax.axvspan(10, 40, color=ink(), alpha=0.10, zorder=0, lw=0)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.axhline(0, color=ink(), alpha=0.4, lw=0.6)
    ax.set_xlabel("E [GeV]")
    ax.set_ylabel(YLAB_SPEC)
    ax.set_title(wrap(title), fontsize="medium")
    if drawn:
        ax.legend(fontsize="x-small", loc="best", **TP.theme_legend_kw())
    return drawn


def draw_dlnl(ax, series, ylabel, title="Likelihood", band_stat="sum"):
    """series: list of (name, {k: value}, colour). Bars per bin, grouped. The legend quotes the
    10-40 GeV sum (likelihoods add) or mean (for per-bin percentages), when all three bins exist."""
    keys = sorted({k for _, d, _ in series for k in d})
    if not keys:
        ax.text(0.5, 0.5, "no pair of fits available yet", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return 0
    w = 0.8 / max(len(series), 1)
    for j, (name, d, c) in enumerate(series):
        xs = [keys.index(k) + (j - (len(series) - 1) / 2) * w for k in d]
        vb = [v for k, v in d.items() if k in BAND]
        if len(vb) == 3 and band_stat == "sum":
            tag = f" (10-40 GeV sum: {sum(vb):.0f})"
        elif len(vb) == 3 and band_stat == "mean":
            tag = f" (10-40 GeV mean: {sum(vb) / 3:+.1f})"
        else:
            tag = ""
        ax.bar(xs, list(d.values()), width=w, color=col(c), label=name + tag)
    sky_e = [f"{k}" for k in keys]
    ax.set_xticks(range(len(keys)), sky_e)
    ax.set_xlabel("energy bin k (k04-k06 = 10-40 GeV)")
    ax.set_ylabel(wrap(ylabel, 40))
    ax.axhline(0, color=ink(), alpha=0.5, lw=0.7)
    for i, k in enumerate(keys):
        if k in BAND:
            ax.axvspan(i - 0.5, i + 0.5, color=ink(), alpha=0.10, zorder=0, lw=0)
    ax.set_title(wrap(title), fontsize="medium")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.35 * (hi - lo))               # headroom for the legend
    ax.legend(fontsize="x-small", loc="upper right", **TP.theme_legend_kw())
    return len(series)


def finish(fig, analysis: str, title: str, foreground: str, provisional: list[str]):
    import textwrap
    from matplotlib.font_manager import FontProperties
    head = title + ("   [PROVISIONAL]" if provisional else "")
    fig.suptitle(head, fontsize="large", fontweight="bold",
                 color=TP.theme_accent("#D55E00") if provisional else ink())
    foot = f"statistical only, template-level, {foreground}"
    if provisional:
        foot += "\nprovisional, missing: " + "; ".join(provisional)
    fs = FontProperties(size="x-small").get_size_in_points()
    chars = max(40, int(fig.get_figwidth() * 72 / (0.5 * fs)))      # about half an em per character
    foot = "\n".join(textwrap.fill(x, chars) for x in foot.split("\n"))
    nlines = foot.count("\n") + 1
    fig.tight_layout(rect=(0, 0.04 * nlines + 0.01, 1, 0.93))
    fig.text(0.005, 0.005, foot, fontsize="x-small", color=TP.theme_ink("0.3"), ha="left", va="bottom")
    out = out_dir(analysis) / f"{analysis}_money"
    kw = TP.current_savefig_kwargs()
    fig.savefig(out.with_suffix(".pdf"), **kw)
    fig.savefig(out.with_suffix(".png"), dpi=130 if STYLE["name"] == "paper" else 200, **kw)
    plt.close(fig)
    return out.with_suffix(".png")
