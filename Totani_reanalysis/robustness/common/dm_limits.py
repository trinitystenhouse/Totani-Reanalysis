#!/usr/bin/env python3
"""Dark-matter limits from a halo spectrum file (halo_spectrum/1): mass, sigma v, dwarf ratio R, bands,
thermal-relic boost, CMB check and the chi^2 split by energy range, for bb, WW, WW:ZZ and tau tau.

WW:ZZ mix (changed 5 Nov 2026, robustness NOTES sec. 31d): WW/ZZ = 2 c_W^4 = 1.21 by default (on-shell s_W^2, the value
of Garcia-Cely, Gustafsson & Ibarra, arXiv:1512.02801), set with `--wwzz-ratio` on both `validate` and `fit`.
`--wwzz-ratio 2` is the 2:1 of Nomura & Totani used up to 5 Nov, through exactly the old code path. The spectrum, the
Slatyer f_eff weights and the G2 WWZZ anchor follow the ratio. G2 anchors WWZZ on the published global_fig6 2:1 scan at
ratio 2, and otherwise on robustness/ww_zz_ratio/scans/published_grid/ratio_<r>/WWZZ, the same scan rerun with only the
mix changed (its ratio-2 run reproduces the published scan row for row, NOTES sec. 31). `fit` refuses a validation
file written at another ratio.

    python3 robustness/common/dm_limits.py validate --out robustness/cholis_bubbles/dm_limits/DM_limits_validation.json
    python3 robustness/common/dm_limits.py fit --spectrum S.halo.npz --reference R.halo.npz --bins 3-7 \
        --out robustness/cholis_bubbles/dm_limits/DM_limits_<id>.json --scan-dir robustness/cholis_bubbles/dm_limits/scans

Method (approved 28 Oct 2026, robustness/cholis_bubbles/the scope note):
  * fit: robustness/cascade_spectra/wp4_cascade.fit_mass (one weighted least-squares normalisation per mass,
    pole J, sigma v = norm x 1e-25), on the published 200-point mass grid 20-2000 GeV. WW:ZZ uses the WW and ZZ
    spectra of figures/plot_pppc_mass_scan._pppc_dnde_from_table (its own 2:1 mixture at ratio 2). Positive bins only, symmetric errors from
    the stored percentiles (the published convention).
  * dwarf limit: core.dsph_limits_multi.dsph_upper_limit(m, channel, "hoof") (Hoof et al. 2020 s-wave, the
    WW table for WW:ZZ). R = sigma v / UL at the best mass.
  * band on a new spectrum: the two J-factor legs only (halo J 0.48, dwarf J 0.537, quadrature in ln). The
    published foreground envelope (15 models, our bubble templates) is quoted beside it, never multiplied in.
  * statistical interval: refit every draw of the spectrum file (chain samples, independent across bins).
  * comparison baseline: the pixelwise fig6 scan, R_bb 5.117, R_WW 4.186. No re-anchoring.
  * boost B = sigma v / 2.2e-26. CMB: p_ann = f_eff sigma v / m < 3.2e-28, f_eff from Slatyer (2016)
    (EFT_Operator_Scan/data/slatyer2016_feff_PPPC_3keV.dat) and with the fixed 0.21 (bb) / 0.18 (WW).

`fit` refuses to run unless the validation JSON exists, every gate passed, and it was written by this
exact file (md5). `--out` is required, existing files are never overwritten, and the published result
folders are refused as targets.

Every output: statistical only, template-level, within the foreground model of its spectrum (2D GALPROP for
every current input). 2 Delta lnL is a diagnostic, never a significance.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

COMMON = Path(__file__).resolve().parent
sys.path.insert(0, str(COMMON))
import rpaths as RP  # noqa: E402
import halo_spectrum as HS  # noqa: E402

sys.path.insert(0, str(RP.REPO))
sys.path.insert(0, str(RP.REAN))
sys.path.insert(0, str(RP.REAN / "figures"))
sys.path.insert(0, str(RP.ROB / "cascade_spectra"))
import wp4_cascade as W  # noqa: E402

THIS = Path(__file__).resolve()
CHANNELS = ("bb", "WW", "WWZZ", "tautau")
PUB_SCAN = RP.REAN / "results" / "pppc_mass_scan"
SYST_BAND = {"bb": RP.REAN / "results" / "global-systematics" / "systematics_science_band.txt",
             "WW": RP.REAN / "results" / "global-systematics" / "systematics_science_band_WW.txt"}
PUBLISHED_TOTAL_BAND = {"bb": (1.6, 9.8, 5.1), "WW": (1.2, 7.7, 4.1)}      # quadrature, Sec. IV B
HALO_J, DWARF_J = 0.48, 0.537               # DWARF_J is the retired leg: kept for the G4 gate (the first-version arithmetic)
# 26 Nov 2026, dwarf J leg retired from the bands. The Hoof 2020 limits already include the dwarf J uncertainty. Set DWARF_J_LEG_ACTIVE = True to restore the old band. `band_J_only_with_dwarf_leg_retired` is written beside it.
DWARF_J_LEG_ACTIVE = False
THERMAL_RELIC = 2.2e-26
P_ANN_MAX = 3.2e-28
FEFF_FIXED = {"bb": 0.21, "WW": 0.18}
# Path fix 16 Nov 2026 (NOTES sec. 38): after the project move the table is in eft-scan/_old_monorepo_copy/data/.
# The first existing candidate is used, the old location first. The file itself is unchanged.
FEFF_TABLE = next((p for p in (RP.REPO / "EFT_Operator_Scan" / "data" / "slatyer2016_feff_PPPC_3keV.dat",
                               RP.REPO.parent / "eft-scan" / "_old_monorepo_copy" / "data" / "slatyer2016_feff_PPPC_3keV.dat")
                   if p.exists()), RP.REPO / "EFT_Operator_Scan" / "data" / "slatyer2016_feff_PPPC_3keV.dat")
WWZZ_RATIO_DEFAULT = 1.21                 # WW/ZZ = 2 c_W^4, on-shell (5 Nov 2026); 2.0 = Nomura & Totani's 2:1
WWZZ_RATIO = WWZZ_RATIO_DEFAULT           # set by --wwzz-ratio
WWZZ_ANCHOR_DIR = RP.ROB / "ww_zz_ratio" / "scans" / "published_grid"
FEFF_COLS = {"bb": [("b \\bar{b}", 1.0)], "WW": [("W^+ W^-", 1.0)], "tautau": [("\\tau^+ \\tau^-", 1.0)]}


def wwzz_feff_cols():
    if WWZZ_RATIO == 2.0:
        return [("W^+ W^-", 2.0 / 3.0), ("Z^0 Z^0", 1.0 / 3.0)]
    f = WWZZ_RATIO / (1.0 + WWZZ_RATIO)
    return [("W^+ W^-", f), ("Z^0 Z^0", 1.0 - f)]


def wwzz_tag(r: float | None = None) -> str:
    return f"{(WWZZ_RATIO if r is None else r):.2f}".replace(".", "p")
FORBIDDEN_OUT = (RP.REAN / "results" / "global-systematics", PUB_SCAN, RP.REAN / "figures" / "paper_plots")
LABEL_2D = "statistical only, template-level, 2D GALPROP foregrounds (published fig6 model)"


# ------------------------------------------------------------------ physics pieces
def dnde_func(channel: str):
    if channel in ("bb", "WW", "tautau"):
        return lambda E, m: W.pppc_dnde(E, m, channel)
    if channel == "WWZZ":
        import plot_pppc_mass_scan as P
        if WWZZ_RATIO == 2.0:                 # the pre-5-Nov path, kept bit for bit
            return lambda E, m: np.asarray(P._pppc_dnde_from_table(np.asarray(E, float), float(m), "WWZZ"), float)
        f_ww = WWZZ_RATIO / (1.0 + WWZZ_RATIO)
        return lambda E, m: np.asarray(f_ww * P._pppc_dnde_from_table(np.asarray(E, float), float(m), "WW")
                                       + (1.0 - f_ww) * P._pppc_dnde_from_table(np.asarray(E, float), float(m), "ZZ"), float)
    raise ValueError(channel)


def dsph_ul(m: float, channel: str) -> float:
    from core.dsph_limits_multi import dsph_upper_limit
    return float(dsph_upper_limit(float(m), channel, "hoof"))


def mass_grid() -> np.ndarray:
    """The published 200-point grid (float32 in the scan files) so the reproduction is exact."""
    z = np.load(PUB_SCAN / "pixelwise_global_fig6" / "bb" / "mass_scan_results.npz", allow_pickle=True)
    return np.asarray(z["masses_GeV"], float)


_FEFF = {}


def feff(channel: str, m: float) -> float:
    """Slatyer (2016) f_eff (3 keV prescription, PPPC spectra), linear in log10 m. WW:ZZ weighted by the active mix."""
    if "t" not in _FEFF:
        head = FEFF_TABLE.open().readline()
        cols = re.split(r"\s{2,}", head.strip())
        _FEFF["t"] = (cols, np.loadtxt(FEFF_TABLE, skiprows=1))
    cols, v = _FEFF["t"]
    lm = np.log10(v[:, 0])
    pairs = wwzz_feff_cols() if channel == "WWZZ" else FEFF_COLS[channel]
    return float(sum(w * np.interp(np.log10(m), lm, v[:, cols.index(c)]) for c, w in pairs))


def j_only_band(R: float, dwarf_leg: bool | None = None) -> tuple[float, float]:
    """Halo J leg only since 26 Nov 2026. `dwarf_leg=True` gives the old two-leg band."""
    use = DWARF_J_LEG_ACTIVE if dwarf_leg is None else dwarf_leg
    s = np.hypot(np.log1p(HALO_J), np.log1p(DWARF_J)) if use else np.log1p(HALO_J)
    return R * np.exp(-s), R * np.exp(s)


def published_fg_leg(channel: str):
    """The published foreground leg (fractional envelope over the 15-model suite), quoted beside new bands."""
    p = SYST_BAND.get(channel)
    if p is None or not p.exists():
        return None
    m = re.search(r"# dSph tension: .*\[frac ([0-9.]+)-([0-9.]+); dominant variant: (\S+)\]", p.read_text())
    if not m:
        return None
    lo, hi, _ = PUBLISHED_TOTAL_BAND[channel]
    return dict(frac_lo=float(m.group(1)), frac_hi=float(m.group(2)), file=str(p.relative_to(RP.REPO)),
                published_total_band=[lo, hi], note="15-model envelope with our bubble templates, quoted beside, "
                                                     "not multiplied into the band of a new spectrum")


# ------------------------------------------------------------------ fitting
def scan_channel(arr: dict, channel: str, masses: np.ndarray | None = None, draws: bool = True) -> dict:
    masses = mass_grid() if masses is None else np.asarray(masses, float)
    halo = dict(E=arr["E"], phi=arr["phi"], sig=arr["sig"])
    f = dnde_func(channel)
    rows = [W.fit_mass(halo, float(m), f) for m in masses]
    chi2 = np.array([r["chi2"] for r in rows], float)
    sv = np.array([r["sigmav"] for r in rows], float)
    ul = np.array([dsph_ul(m, channel) for m in masses], float)
    R = np.divide(sv, ul, out=np.full_like(sv, np.nan), where=np.isfinite(ul) & (ul > 0) & np.isfinite(sv))
    i = int(np.nanargmin(chi2))
    best = rows[i]
    ok = np.isfinite(chi2) & (chi2 <= chi2[i] + 1.0)
    out = dict(channel=channel, m=float(masses[i]), sigmav=float(sv[i]), chi2=float(chi2[i]), ndof=int(best["ndof"]),
               chi2_nu=float(chi2[i] / best["ndof"]) if best["ndof"] > 0 else np.nan, ul_dsph=float(ul[i]),
               R=float(R[i]), chi2_by_range=best["chi2_by_range"], pulls=best["pulls"],
               bins_used=[int(k) for k in arr["k"]],
               m_interval_dchi2_1=[float(masses[ok].min()), float(masses[ok].max())] if ok.any() else None,
               boost=float(sv[i] / THERMAL_RELIC))
    fe = feff(channel, out["m"])
    out["cmb"] = dict(f_eff_table=fe, sigmav_bound_table=P_ANN_MAX * out["m"] / fe if fe > 0 else np.nan,
                      f_eff_critical=W.f_eff_critical(out["m"], out["sigmav"]))
    if channel in FEFF_FIXED:
        out["cmb"]["f_eff_fixed"] = FEFF_FIXED[channel]
        out["cmb"]["sigmav_bound_fixed"] = P_ANN_MAX * out["m"] / FEFF_FIXED[channel]
    out["cmb"]["ratio_to_bound_table"] = out["sigmav"] / out["cmb"]["sigmav_bound_table"]
    lo, hi = j_only_band(out["R"])
    out["band_J_only"] = [float(lo), float(hi)]
    olo, ohi = j_only_band(out["R"], dwarf_leg=True)
    out["band_J_only_with_dwarf_leg_retired"] = [float(olo), float(ohi)]
    fg = published_fg_leg(channel)
    if fg:
        out["published_foreground_leg"] = fg
    if draws and arr["draws"].size and np.all(np.isfinite(arr["draws"])):
        out["stat"] = draw_intervals(arr, f, masses, ul)
    elif draws:
        out["stat"] = "no draws (a bin lacks a chain)"
    out["_scan"] = dict(masses_GeV=masses, sigmav_best=sv, sigmav_dsph=ul, tensions=R, spectral_chi2=chi2,
                        total_lnL=-0.5 * chi2, spectral_ndof=np.full(masses.size, best["ndof"]))
    return out


def draw_intervals(arr: dict, f, masses: np.ndarray, ul: np.ndarray) -> dict:
    """Refit every draw (sigma fixed, as the published propagation), per-draw best mass, sigma v and R."""
    D, E, sig = arr["draws"], arr["E"], arr["sig"]
    nD = D.shape[0]
    chi2 = np.full((nD, masses.size), np.nan)
    svs = np.full((nD, masses.size), np.nan)
    for j, m in enumerate(masses):
        t = W.pole_flux_ref(E, float(m), f)
        den = np.sum((t / sig) ** 2)
        if not np.isfinite(den) or den <= 0:
            continue
        A = (D * (t / sig ** 2)[None, :]).sum(axis=1) / den
        A = np.where(A >= 0, A, np.nan)
        chi2[:, j] = (((A[:, None] * t[None, :] - D) / sig[None, :]) ** 2).sum(axis=1)
        svs[:, j] = A * W.SIGMA_V_REF
    good = np.isfinite(chi2).any(axis=1)
    bi = np.where(good, np.nanargmin(np.where(np.isfinite(chi2), chi2, np.inf), axis=1), -1)
    mb = np.where(bi >= 0, masses[bi.clip(0)], np.nan)
    sb = np.where(bi >= 0, svs[np.arange(nD), bi.clip(0)], np.nan)
    Rb = sb / np.where(bi >= 0, ul[bi.clip(0)], np.nan)
    q = lambda x: [float(v) for v in np.nanpercentile(x, [16, 50, 84])]
    return dict(n_draws=int(nD), m_p16_p50_p84=q(mb), sigmav_p16_p50_p84=q(sb), R_p16_p50_p84=q(Rb),
                note="statistical only, draws from the cleaned chains, independent across bins")


def fit_spectrum(spec: dict, channels=CHANNELS, bins=None, draws: bool = True) -> dict:
    arr = HS.fit_arrays(spec, bins)
    res = {ch: scan_channel(arr, ch, draws=draws) for ch in channels}
    return res


# ------------------------------------------------------------------ validation (scope Sec. 4, G1-G11)
def _rel(a, b):
    return abs(a / b - 1.0)


def _pub(fit, ch, path: Path | None = None):
    z = np.load(path if path is not None else PUB_SCAN / fit / ch / "mass_scan_results.npz", allow_pickle=True)
    i = int(np.nanargmax(np.asarray(z["total_lnL"], float)))
    return dict(m=float(z["masses_GeV"][i]), sigmav=float(z["sigmav_best"][i]), R=float(z["tensions"][i]),
                chi2=float(z["spectral_chi2"][i]))


def _md5(p: Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def _check(name, ok, **info):
    return dict(gate=name, passed=bool(ok), **info)


def validate(run_g5: bool = True) -> dict:
    checks = []
    grid = mass_grid()
    fig6 = HS.make_spectrum("fig6_published", [("fig6", list(range(13)))], allow_unconverged=True)
    glob = HS.make_spectrum("global_fig6", [("global_fig6", list(range(13)))], n_draws=10, allow_unconverged=True)
    r6 = fit_spectrum(fig6, draws=False)
    rg = fit_spectrum(glob, channels=("bb", "WW", "WWZZ"), draws=False)

    # G1 pixelwise route against the published pixelwise scan files
    for ch in ("bb", "WW", "tautau"):
        p = _pub("pixelwise_global_fig6", ch)
        r = r6[ch]
        ok = (r["m"] == p["m"]) and _rel(r["sigmav"], p["sigmav"]) < 1e-5 and _rel(r["chi2"], p["chi2"]) < 1e-5 \
            and (ch == "tautau" or _rel(r["R"], p["R"]) < 1e-5)
        checks.append(_check(f"G1 pixelwise {ch}", ok, got=dict(m=r["m"], sigmav=r["sigmav"], chi2=r["chi2"], R=r["R"]),
                             target=p, tol="same grid mass, 1e-5 relative"))
    # G2 band anchors (global_fig6 spectrum through the same code)
    for ch in ("bb", "WW", "WWZZ"):
        anchor = None
        if ch == "WWZZ" and WWZZ_RATIO != 2.0:
            anchor = WWZZ_ANCHOR_DIR / f"ratio_{wwzz_tag()}" / "WWZZ" / "mass_scan_results.npz"
            if not anchor.exists():
                checks.append(_check(f"G2 global anchor {ch}", False, reason=f"no anchor scan at {anchor}"))
                continue
        p = _pub("global_fig6", ch, anchor)
        r = rg[ch]
        ok = (r["m"] == p["m"]) and _rel(r["sigmav"], p["sigmav"]) < 1e-4 and _rel(r["R"], p["R"]) < 1e-4 \
            and _rel(r["chi2"], p["chi2"]) < 1e-4
        extra = {} if anchor is None else dict(anchor=str(anchor.relative_to(RP.REPO)), anchor_md5=_md5(anchor),
                                               wwzz_ratio=WWZZ_RATIO)
        checks.append(_check(f"G2 global anchor {ch}", ok, got=dict(m=r["m"], sigmav=r["sigmav"], chi2=r["chi2"], R=r["R"]),
                             target=p, tol="same grid mass, 1e-4 relative", **extra))
    # G3 chi^2 decomposition against WP4_cascade.json validation_fit
    wp4 = json.loads((RP.ROB / "cascade_spectra" / "WP4_cascade.json").read_text())["validation_fit"]
    for ch in ("bb", "WW"):
        tgt = {k: v["chi2"] for k, v in wp4[ch]["chi2_by_range"].items()}
        got = {k: v["chi2"] for k, v in r6[ch]["chi2_by_range"].items()}
        checks.append(_check(f"G3 chi2 split {ch}", all(_rel(got[k], tgt[k]) < 1e-4 for k in tgt), got=got, target=tgt))
    # G4 total band arithmetic (published quadrature combination)
    s = np.hypot(np.log1p(HALO_J), np.log1p(DWARF_J))
    for ch, R0, flo, fhi, tgt in (("bb", 5.121, 0.375, 1.320, (1.637, 9.757)), ("WW", 4.073, 0.341, 1.314, (1.199, 7.745))):
        lo = R0 * np.exp(-np.hypot(np.log(flo), s))
        hi = R0 * np.exp(np.hypot(np.log(fhi), s))
        checks.append(_check(f"G4 total band {ch}", abs(lo - tgt[0]) < 0.01 and abs(hi - tgt[1]) < 0.01,
                             got=[lo, hi], target=list(tgt), tol="0.01 absolute"))
    # G5 published envelope: rerun propagate_systematics.main in-process to a sandbox, byte-compare.
    # The only change is a memo on its PPPC template call keyed on the exact inputs (the original
    # re-reads the PPPC table on every call), which leaves every number identical.
    if run_g5:
        import importlib.util
        spec_ = importlib.util.spec_from_file_location("_ps_g5", RP.REAN / "systematics" / "propagate_systematics.py")
        ps = importlib.util.module_from_spec(spec_)
        spec_.loader.exec_module(ps)
        _orig, _memo = ps.pppc_energy_flux_template, {}

        def _memo_tpl(E, m, **kw):
            E = np.asarray(E, float)
            key = (E.tobytes(), float(m), tuple(sorted((k, str(v)) for k, v in kw.items())))
            if key not in _memo:
                _memo[key] = _orig(E, m, **kw)
            return np.array(_memo[key], copy=True)

        ps.pppc_energy_flux_template = _memo_tpl
        for ch, ref in SYST_BAND.items():
            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / f"band_{ch}.txt"
                argv = ["--channel", ch, "--out", str(out)]
                if ch == "WW":
                    # global_fig6 WW anchors, re-pinned 16 Nov 2026 (NOTES sec. 38): 1.001e-24 -> 1.012e-24 and
                    # 4.073 -> 4.118 (old x K, K = 1.010863), the values the regenerated band file was written with
                    argv += ["--anchor-mass", "557", "--anchor-sv", "1.012e-24", "--anchor-tension", "4.118"]
                import contextlib
                import io
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    ps.main(argv)
                same = out.exists() and out.read_bytes() == ref.read_bytes()
                diff = []
                if out.exists() and not same:
                    a_, b_ = out.read_text().splitlines(), ref.read_text().splitlines()
                    diff = [f"{x} | {y}" for x, y in zip(a_, b_) if x != y][:6]
                checks.append(_check(f"G5 published envelope {ch}", same, first_diffs=diff,
                                     reference=str(ref.relative_to(RP.REPO)), tol="byte-identical"))
    # G6 boost and CMB (dated clarification 28 Oct: bounds compared at the manuscript's precision,
    # one decimal in units of 1e-24)
    bb, ww = rg["bb"], rg["WW"]
    boost = bb["sigmav"] / THERMAL_RELIC
    bnd_bb = round(bb["cmb"]["sigmav_bound_fixed"] / 1e-24, 1)
    bnd_ww = round(ww["cmb"]["sigmav_bound_fixed"] / 1e-24, 1)
    fe_bb, fe_ww = feff("bb", r6["bb"]["m"]), feff("WW", r6["WW"]["m"])
    # re-pinned 16 Nov 2026 (NOTES sec. 38): the pre-fix boost 44.5575 (target 44.6) times K = 1.010863 is 45.0416
    checks.append(_check("G6 boost", round(boost, 1) == 45.0, got=boost, target=45.0))
    checks.append(_check("G6 CMB fixed f_eff bounds", bnd_bb == 1.1 and bnd_ww == 1.0,
                         got=[bb["cmb"]["sigmav_bound_fixed"], ww["cmb"]["sigmav_bound_fixed"]], target=[1.1e-24, 1.0e-24],
                         tol="one decimal in units of 1e-24"))
    checks.append(_check("G6 Slatyer table f_eff", abs(fe_bb - 0.21) <= 0.02 and abs(fe_ww - 0.18) <= 0.02,
                         got=[fe_bb, fe_ww], target=[0.21, 0.18], tol="0.02 absolute at the pixelwise masses"))
    # G7 null: export, re-import, x1.0
    with tempfile.TemporaryDirectory() as td:
        npz, _ = HS.save(fig6, Path(td))
        back = HS.scaled(HS.load(npz), 1.0)
        rn = fit_spectrum(back, channels=("bb", "WW", "tautau"), draws=False)
    same = all(rn[ch][k] == r6[ch][k] for ch in rn for k in ("m", "sigmav", "chi2", "R"))
    checks.append(_check("G7 null (x1.0 after export and re-import)", same, tol="bitwise"))
    # G8 global 0.5 scaling, errors scaled and errors fixed: mass fixed, sigma v and R exactly halved
    for scale_err in (True, False):
        r5 = fit_spectrum(HS.scaled(fig6, 0.5, scale_errors=scale_err), channels=("bb", "WW"), draws=False)
        ok = True
        got = {}
        for ch in ("bb", "WW"):
            g = r5[ch]
            exp_chi2 = r6[ch]["chi2"] * (1.0 if scale_err else 0.25)
            ok &= g["m"] == r6[ch]["m"] and _rel(g["sigmav"], 0.5 * r6[ch]["sigmav"]) < 1e-6 \
                and _rel(g["R"], 0.5 * r6[ch]["R"]) < 1e-6 and _rel(g["chi2"], exp_chi2) < 1e-6
            got[ch] = dict(m=g["m"], R=g["R"], chi2=g["chi2"], expected_R=0.5 * r6[ch]["R"], expected_chi2=exp_chi2)
        checks.append(_check(f"G8 0.5x scaling, errors {'scaled' if scale_err else 'fixed'}", ok, got=got,
                             tol="mass unchanged, 1e-6 relative on sigma v, R, chi2"))
    # G9 shape test (recorded, no pass value): only k03-k07 halved, errors scaled
    r9 = fit_spectrum(HS.scaled(fig6, 0.5, scale_errors=True, bins="3-7"), channels=("bb", "WW"), draws=False)
    checks.append(_check("G9 shape test k03-k07 x0.5 (record only)", True, record_only=True,
                         got={ch: dict(m=r9[ch]["m"], R=r9[ch]["R"], chi2=r9[ch]["chi2"],
                                       naive_rescale_R=0.5 * r6[ch]["R"],
                                       chi2_by_range={k: v["chi2"] for k, v in r9[ch]["chi2_by_range"].items()})
                              for ch in r9}))
    # G10 loader on a partial run: bin-indexed, equal to the npz f_p50
    rr = HS.load_run("r2_cholis_ii_data", "3-7")
    vals = {k: float(np.atleast_1d(np.load(RP.CACHE / "r2_cholis_ii_data" / f"mcmc_results_k{k:02d}.npz")["f_p50"])
                     [6]) for k in range(3, 8)}
    ok = [k for k in range(13) if np.isfinite(rr["f_p50"][k])] == [3, 4, 5, 6, 7] and \
        all(rr["f_p50"][k] == vals[k] for k in vals)
    checks.append(_check("G10 bin-indexed loader on r2_cholis_ii_data", ok,
                         note="checks the bin mapping only, coefficients not reported here"))
    # G11 chain draws on fig6
    rd = scan_channel(HS.fit_arrays(fig6), "bb", draws=True)
    p50m = rd["stat"]["m_p16_p50_p84"][1]
    i = int(np.argmin(abs(grid - r6["bb"]["m"])))
    step = max(grid[min(i + 1, grid.size - 1)] - grid[i], grid[i] - grid[max(i - 1, 0)])
    checks.append(_check("G11 chain draws bb", abs(p50m - r6["bb"]["m"]) <= step + 1e-9, got=rd["stat"],
                         target=r6["bb"]["m"], tol=f"one grid step ({step:.1f} GeV)"))

    gate_list = [c for c in checks if not c.get("record_only")]
    return dict(created=_dt.datetime.now().isoformat(timespec="seconds"), code=str(THIS.relative_to(RP.REPO)),
                code_md5=_md5(THIS), halo_spectrum_md5=_md5(COMMON / "halo_spectrum.py"),
                all_pass=all(c["passed"] for c in gate_list), n_gates=len(gate_list),
                n_passed=sum(c["passed"] for c in gate_list), g5_run=run_g5, wwzz_ratio=WWZZ_RATIO,
                fig6_n_tau=fig6["provenance"]["n_tau"], checks=checks, labels=LABEL_2D)


# ------------------------------------------------------------------ outputs
def _safe_out(p: Path, overwrite: bool = False) -> Path:
    p = Path(p).resolve()
    for f in FORBIDDEN_OUT:
        if f.resolve() in p.parents or p == f.resolve():
            raise SystemExit(f"refusing to write under {f} (published results)")
    if p.exists() and not overwrite:
        raise SystemExit(f"{p} exists, refusing to overwrite (pass --overwrite only for files this tool wrote)")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items() if not k.startswith("_")}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    return x


def require_validation(path: Path):
    if not path.exists():
        raise SystemExit(f"no validation file at {path}: run `dm_limits.py validate --out {path}` first")
    v = json.loads(path.read_text())
    if not v.get("all_pass") or not v.get("g5_run"):
        raise SystemExit(f"validation in {path} did not pass every gate (or skipped G5): no new spectrum is fitted")
    if v.get("code_md5") != _md5(THIS) or v.get("halo_spectrum_md5") != _md5(COMMON / "halo_spectrum.py"):
        raise SystemExit("the code changed since validation: rerun `dm_limits.py validate`")
    if float(v.get("wwzz_ratio", 2.0)) != WWZZ_RATIO:
        raise SystemExit(f"validation in {path} was written at WW/ZZ = {v.get('wwzz_ratio', 2.0)}, this fit uses "
                         f"{WWZZ_RATIO}: rerun `dm_limits.py validate --wwzz-ratio {WWZZ_RATIO:g}`")
    return v


def cmd_fit(a) -> int:
    require_validation(a.validation)
    out = _safe_out(a.out, a.overwrite)
    spec = HS.load(a.spectrum)
    ref = HS.load(a.reference) if a.reference else None
    bins = HS.parse_bins(a.bins) if a.bins else None
    prov = spec["provenance"]
    tag = []
    if bins is not None:
        tag.append(f"bins k{bins[0]:02d}-k{bins[-1]:02d} only" if bins == list(range(bins[0], bins[-1] + 1))
                   else f"bins {bins} only")
    if prov.get("splice"):
        tag.append("SPLICE, sensitivity row only")
    if prov.get("provisional"):
        tag.append("PROVISIONAL (unconverged bins)")
    res = dict(spectrum=spec["spectrum_id"], spectrum_file=str(Path(a.spectrum)), provenance=prov,
               bins_requested=bins, row_tags=tag, labels=prov.get("labels", LABEL_2D) + (". " + ". ".join(tag) if tag else ""),
               method="the scope note, approved 28 Oct 2026: J-only band, published foreground leg quoted "
                      "beside, pixelwise fig6 baseline, no re-anchoring",
               wwzz_ratio=WWZZ_RATIO, results=fit_spectrum(spec, a.channels, bins))
    if ref is not None:
        rr = fit_spectrum(ref, a.channels, bins)
        res["reference"] = dict(spectrum=ref["spectrum_id"], results=rr)
        res["ratio_to_reference"] = {ch: dict(R=res["results"][ch]["R"] / rr[ch]["R"],
                                              sigmav=res["results"][ch]["sigmav"] / rr[ch]["sigmav"],
                                              m=res["results"][ch]["m"] / rr[ch]["m"]) for ch in a.channels}
    if a.scan_dir:
        for sp_id, rset in [(spec["spectrum_id"] + (f"_k{bins[0]:02d}_{bins[-1]:02d}" if bins else ""), res["results"])] + \
                ([(ref["spectrum_id"] + (f"_k{bins[0]:02d}_{bins[-1]:02d}" if bins else ""), res["reference"]["results"])]
                 if ref is not None else []):
            for ch, r in rset.items():
                d = Path(a.scan_dir) / sp_id / ch
                d.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(d / "mass_scan_results.npz", channel=ch, fit=sp_id, **r["_scan"])
    out.write_text(json.dumps(_jsonable(res), indent=1) + "\n")
    print(f"wrote {out}  [{res['labels']}]")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--out", type=Path, required=True)
    v.add_argument("--skip-g5", action="store_true", help="skip the slow propagate_systematics rerun (fit then refuses)")
    v.add_argument("--overwrite", action="store_true")
    v.add_argument("--wwzz-ratio", type=float, default=WWZZ_RATIO_DEFAULT,
                   help="WW/ZZ of the WWZZ channel: 1.21 = 2 c_W^4 on-shell (default since 5 Nov 2026), 2 = the old 2:1")
    f = sub.add_parser("fit")
    f.add_argument("--spectrum", type=Path, required=True)
    f.add_argument("--reference", type=Path, default=None, help="usually fig6_published.halo.npz, fitted on the same bins")
    f.add_argument("--bins", default=None, help="restrict both spectra to these bins (e.g. 3-7)")
    f.add_argument("--channels", nargs="+", default=list(CHANNELS), choices=CHANNELS)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--scan-dir", type=Path, default=None, help="also write mass_scan_results.npz per channel (figures)")
    f.add_argument("--validation", type=Path,
                   default=RP.ROB / "cholis_bubbles" / "dm_limits" / "DM_limits_validation.json")
    f.add_argument("--overwrite", action="store_true")
    f.add_argument("--wwzz-ratio", type=float, default=WWZZ_RATIO_DEFAULT,
                   help="WW/ZZ of the WWZZ channel; must match the validation file")
    a = ap.parse_args(argv)
    global WWZZ_RATIO
    if not a.wwzz_ratio > 0:
        ap.error("--wwzz-ratio must be positive")
    WWZZ_RATIO = float(a.wwzz_ratio)
    if a.cmd == "validate":
        out = _safe_out(a.out, a.overwrite)
        res = validate(run_g5=not a.skip_g5)
        out.write_text(json.dumps(_jsonable(res), indent=1) + "\n")
        for c in res["checks"]:
            print(f"{'RECORD' if c.get('record_only') else ('PASS' if c['passed'] else 'FAIL'):6s} {c['gate']}")
        print(f"{res['n_passed']}/{res['n_gates']} gates passed, wrote {out}")
        return 0 if res["all_pass"] else 1
    return cmd_fit(a)


if __name__ == "__main__":
    sys.exit(main())
