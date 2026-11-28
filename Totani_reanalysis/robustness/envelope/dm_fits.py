#!/usr/bin/env python3
r"""
Dark-matter annihilation fits per envelope member (brief B5): best mass, sigma v, chi^2 / nu with its decomposition by
band, and the dSph tension R, in bb, WW, WW:ZZ and tau tau, as ranges across members. Recomputed for each
member, never rescaled: the mass moves with the spectrum.

WW:ZZ mix (changed 5 Nov 2026, NOTES sec. 31 and 31c): WW/ZZ = 2 c_W^4 = 1.21 (on-shell s_W^2, the value of
Garcia-Cely, Gustafsson & Ibarra, arXiv:1512.02801), the tree-level pure-gauge scalar-doublet ratio in the heavy-mass
limit. Up to 3 Nov the channel used Nomura & Totani's 2:1, which `--wwzz-ratio 2` reproduces exactly. The MS-bar value
1.18 agrees with 1.21 to better than 0.1% in sigma v and R (ww_zz_ratio/ENVELOPE_WWZZ_ratio.json).

Machinery reused, not rewritten:
  * the prompt PPPC fit (one weighted least-squares normalisation to the pole halo spectrum, scan over mass, bounded
    refinement) is robustness/cascade_spectra/wp4_cascade.py, which reproduces the published scan (bb 716.5 GeV,
    chi^2 82.63 / 11, R_bb 5.117). The local `scan` copies its logic only to take a J-scale argument.
  * the halo spectrum is the published fit convention of common/halo_spectrum.py: phi = f_p50 x iso_target_e2,
    sigma = 0.5 (max(phi - p16, 0) + max(p84 - phi, 0)), positive finite bins only.
  * dSph limits are core/dsph_limits_multi.dsph_upper_limit (Hoof et al. 2020, "hoof"; WW:ZZ uses the WW limit, as
    that module does). dm_limits/ and the scope note belong to another session: not read, not edited, so
    these are the PUBLISHED limits.

Validation gate, fixed before any member is read (brief B5): the published fig6 halo spectrum (the paper's fit) through this
code must give
  bb  : m within one scan step of 716 GeV, sigma v within the same relative step of 9.8e-25, R_bb = 5.12 to 2 decimals
  WW  : m within one scan step of 557 GeV, sigma v within the same relative step of 1.00e-24, R_WW = 4.07 to 2 decimals
The scan is the published one, a LINEAR grid of 200 masses from 20 to 2000 GeV (step 9.95 GeV, 1.4% at 716 GeV).
Fail and nothing else is read.
Disclosure (29 Oct 2026), two failed attempts before any member was read:
  1. the first version assumed a LOGARITHMIC 200-point grid (step 2.34%): gate failed. The grid is now the published one,
     checked against results/pppc_mass_scan/pixelwise_global_fig6/<ch>/mass_scan_results.npz, and the tolerance became
     STRICTER (one linear step, 1.4 to 1.8%, instead of 2.34%).
  2. with the right grid the gate still failed (bb 712.7 GeV, R_bb 5.09, WW R 4.17) because the bounded refinement
     copied from wp4_cascade.scan moves the minimum off the grid. The paper's fit is the GRID MINIMUM (716.5 GeV, R 5.117),
     so the fit here takes the grid minimum, for the validation and for every member alike (mass resolution 9.95 GeV).
No criterion was loosened by me. The two changes make the code do what the published scan does.
Finding (29 Oct 2026), after both fixes: bb passes (716.48 GeV, 9.76e-25, R 5.117). WW does NOT pass as written: m 557.3 matches
but sigma v is 1.029e-24 (brief 1.00e-24, 2.8% off) and R_WW is 4.186 (brief 4.07). This code reproduces the PUBLISHED
PIXELWISE scan (results/pppc_mass_scan/pixelwise_global_fig6) exactly: bb 716.48 / 9.7617e-25 / 5.1170, WW 557.29 /
1.0287e-24 / 4.1859, tau tau 69.75 / 1.2361e-25. The brief's WW numbers (557.29 / 1.0010e-24 / 4.0733) are the published
global_fig6 (deterministic) scan's, so the brief's criteria fail on WW and nothing was read. the authors then decided (29 Oct,
before any member was read, envelope/the scope note) that the reference is the published PIXELWISE numbers: the gate is now
`--validation-target published_scan` (default), bit-level against that scan. The brief's criteria stay selectable and are always reported.
Unit-factor fix (16 Nov 2026, NOTES sec. 38): the pole J now comes from core/astro_units.py, 3.796435e-8 GeV cm^-3 per
Msun kpc^-3 (was 3.817 x 10^-8 typed by hand), so every sigma v, R and boost is the pre-fix value times
K = 1.010863244 and masses and chi^2 are unchanged. The published_scan gate now also requires the pre-fix published
numbers (PUBLISHED_SCAN_PRE_UNITFIX) times K, at the unchanged tolerances, besides agreeing with the regenerated scan files.
  old references: bb 716.4824 GeV / 9.76175e-25 / R 5.11699 / chi^2 82.6275, WW 557.2864 / 1.02868e-24 / 4.18593 / 81.8503,
                  tau tau 69.7487 / 1.23612e-25 / 3.31380 / 160.1700
  new references: bb 716.4824 GeV / 9.86779e-25 / R 5.17258 / chi^2 82.6275, WW 557.2864 / 1.03985e-24 / 4.23141 / 81.8503,
                  tau tau 69.7487 / 1.24955e-25 / 3.34980 / 160.1700
The brief's criteria (PUBLISHED, the first-version printed numbers) are informational and were not re-pinned.
Interpretation: the fig6-ours MEMBER uses r2_mask_default (edep mask, tested in C to move the halo by < 5%), so it need
not reproduce the paper to the scan step. The published fig6 spectrum is what is validated, and the member is reported
beside it.

Members are those of envelope.py and are read only if their gate passes. A member with fewer than the 13 bins is fitted
on the bins it has and labelled partial: it is not in the ranges. A bin with N/tau < 50 is left out of the fit.
Exception, 2D IEM grid members only (24 Nov 2026, the authors approved on DM_10BIN_TEST_2026-11-24.json, commit cc91ced: for the
17 complete members a k00-k09 refit moves the best mass by <= 1 grid step and R by <= 1.7% in bb and WW, while chi^2/nu rises
11-34%): a grid member with every bin k00-k09 present and converged (N/tau not below 50) enters the mass, sigma v and R
ranges (`in_ranges`). Its chi^2/nu is not comparable (`chi2_nu_comparable` false) and enters no chi^2/nu range. Every
13-bin member is treated exactly as before.

R legs (the paper's way, systematics/total_systematic_band.py): the foreground envelope enters as the multiplicative
range of R across members, the halo J (0.48) and dwarf J (0.537) legs in ln-space quadrature with each other, then in
quadrature with the foreground edge: lo = R0 exp(-hypot(ln(R0 / R_min), s)), hi = R0 exp(hypot(ln(R_max / R0), s)),
s = hypot(ln 1.48, ln 1.537), R0 the published fig6 value. Quadrature only between the foreground envelope and the J legs.

Sun position (added 29 Oct, NOTES sec. 30d), fig6-ours member only: J_pole at R0 = 8.5 kpc is 7.755e14 against 8.93e14 Msun^2
kpc^-5 (Via Lactea II profile held fixed: re-normalising to a local density at 8.5 kpc would give a different number).
The halo spectrum is taken from r2_R085_fig6 at k04-k06 and the other bins are scaled by its k04-k06 mean ratio to the
R0 = 8.0 spectrum. Reported as a shift, only once that fit exists, has N/tau >= 50 and its gate passes.

Statistical only, template-level. Decay and antiprotons are not recomputed here (the decision log).

    python3 robustness/envelope/dm_fits.py            (from Totani_reanalysis/) -> DM_FITS.json, DM_FITS.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROB = HERE.parent
TR = ROB.parent
sys.path.insert(0, str(ROB / "common"))
sys.path.insert(0, str(ROB / "cascade_spectra"))
sys.path.insert(0, str(HERE))
import envelope as ev  # noqa: E402
sys.path.insert(0, str(TR))
from core.astro_units import K_UNIT_FIX_20261116  # noqa: E402

OUT_JSON, OUT_MD = HERE / "DM_FITS.json", HERE / "DM_FITS.md"
CHANNELS = ("bb", "WW", "WWZZ", "tautau")
WWZZ_RATIO_DEFAULT = 1.21                                  # WW/ZZ = 2 c_W^4, on-shell (5 Nov 2026); 2.0 = Nomura & Totani
WWZZ_RATIO = WWZZ_RATIO_DEFAULT                            # set by --wwzz-ratio


def wwzz_name(ratio: float | None = None) -> str:
    r = WWZZ_RATIO if ratio is None else ratio
    return "WW:ZZ = 2:1" if r == 2.0 else f"WW:ZZ = {r:g}:1 (2 c_W^4)"


CHANNEL_NAME = {"bb": "b bbar", "WW": "W+W-", "WWZZ": wwzz_name(), "tautau": "tau+tau-"}
GRID_STEP_GEV = 1980.0 / 199.0                              # 9.95 GeV, the published linear 200-point grid over 20-2000 GeV
MASSES = np.linspace(20.0, 2000.0, 200)
J_POLE_R0_8 = 8.93e14                                      # Msun^2 kpc^-5, R0 = 8.0 kpc, Via Lactea II profile
J_POLE_R0_85 = 7.755e14                                    # same profile at R0 = 8.5 kpc (build_nfw_template.py --R0-kpc 8.5)
HALO_J_FRAC = 0.48
# 26 Nov 2026, dwarf J leg retired. The Hoof et al. 2020 and McDaniel et al. 2024 dSph limits already include the dwarf
# J-factor uncertainty, so adding 0.537 in quadrature counts it twice. To restore the old band set
# DWARF_J_LEG_ACTIVE = True. The old band is written beside the new one in every band block either way.
DWARF_J_FRAC_RETIRED = 0.537
DWARF_J_LEG_ACTIVE = False
DWARF_J_FRAC = DWARF_J_FRAC_RETIRED if DWARF_J_LEG_ACTIVE else 0.0
PUBLISHED = {"bb": dict(m=716.0, sv=9.8e-25, R=5.12), "WW": dict(m=557.0, sv=1.00e-24, R=4.07)}
# The published pixelwise scan's best fits as written on 24 Aug 2026 with the hand-typed unit conversion (float32 values
# read from results/_superseded_20261116_unitfactor/pppc_mass_scan/pixelwise_global_fig6/<ch>/mass_scan_results.npz).
# The gate requires m and chi^2 unchanged and sigma v and R times K_UNIT_FIX_20261116 (NOTES sec. 38).
PUBLISHED_SCAN_PRE_UNITFIX = {
    "bb": dict(m=716.482421875, sv=9.761748424819964e-25, R=5.116992950439453, chi2=82.62749481201172),
    "WW": dict(m=557.2864379882812, sv=1.0286778744594334e-24, R=4.185933589935303, chi2=81.85033416748047),
    "tautau": dict(m=69.74874114990234, sv=1.2361240843635306e-25, R=3.3138017654418945, chi2=160.16998291015625),
}
PAPER_INFO = {"WWZZ": dict(m=587.0, sv=1.057e-24, R=4.19, mix="published point at WW:ZZ = 2:1 (global_fig6 scan)"),
              "tautau": dict(m=70.0, chi2_nu=14.6)}
R085_RUN = "r2_R085_fig6"
R085_BINS = (4, 5, 6)
CAVEAT = "statistical only, template-level; published dSph limits (dm_limits/ recomputation not used)"


def _wp4():
    import wp4_cascade as W
    W.PPPC_COL.setdefault("ZZ", "Z")
    return W


# ----------------------------------------------------------------------------- spectra and fits

def fit_arrays_from_rec(rec: dict, bins=None, drop=()) -> dict:
    """The published fit arrays from a halo_spectrum.load_run record (see halo_spectrum.fit_arrays)."""
    iso = np.asarray(rec["iso_target_e2"], float)
    phi, p16, p84 = (np.asarray(rec[k], float) * iso for k in ("f_p50", "f_p16", "f_p84"))
    sig = 0.5 * (np.maximum(phi - p16, 0.0) + np.maximum(p84 - phi, 0.0))
    sig = np.where((sig > 0) & np.isfinite(sig), sig, np.nan)
    use = np.isfinite(phi) & np.isfinite(p16) & np.isfinite(p84) & (phi > 0) & np.isfinite(sig)
    sel = np.ones(13, bool)
    if bins is not None:
        sel[:] = False
        sel[list(bins)] = True
    for k in drop:
        sel[k] = False
    idx = np.where(use & sel)[0]
    return {"E": np.asarray(rec["E_GeV"], float)[idx], "phi": phi[idx], "sig": sig[idx], "k": idx}


def dnde_for(channel: str):
    W = _wp4()
    if channel == "WWZZ":
        if WWZZ_RATIO == 2.0:                              # the pre-5-Nov expression, kept bit for bit
            return lambda E, m: (2.0 / 3.0) * W.pppc_dnde(E, m, "WW") + (1.0 / 3.0) * W.pppc_dnde(E, m, "ZZ")
        f_ww = WWZZ_RATIO / (1.0 + WWZZ_RATIO)
        return lambda E, m: f_ww * W.pppc_dnde(E, m, "WW") + (1.0 - f_ww) * W.pppc_dnde(E, m, "ZZ")
    return lambda E, m: W.pppc_dnde(E, m, channel)


def fit_mass(halo: dict, m: float, dnde, j_scale: float = 1.0) -> dict:
    """wp4_cascade.fit_mass with the pole J scaled by j_scale (1 = the paper's 8.93e14)."""
    W = _wp4()
    E, phi, sig = halo["E"], halo["phi"], halo["sig"]
    t = W.pole_flux_ref(E, m, dnde) * j_scale
    den = np.sum((t / sig) ** 2)
    if not np.isfinite(den) or den <= 0:
        return dict(m=m, chi2=np.nan, norm=np.nan, sigmav=np.nan)
    A = float(np.sum(phi * t / sig ** 2) / den)
    if A < 0:
        return dict(m=m, chi2=np.nan, norm=np.nan, sigmav=np.nan)
    res = (A * t - phi) / sig
    out = dict(m=float(m), chi2=float(np.sum(res ** 2)), norm=A, sigmav=A * W.SIGMA_V_REF, ndof=int(E.size) - 1)
    out["chi2_by_range"] = {k: dict(chi2=float(np.sum(res[(E >= a) & (E < b)] ** 2)),
                                    n=int(np.count_nonzero((E >= a) & (E < b)))) for k, (a, b) in W.RANGES.items()}
    return out


def scan(halo: dict, masses, dnde, j_scale: float = 1.0, refine: bool = False) -> dict:
    """The published scan: the grid minimum of chi^2 over the masses (wp4_cascade.scan with refine=False). refine=True
    adds wp4_cascade's bounded refinement, which moves the minimum off the grid and is NOT what the paper quotes."""
    rows = [fit_mass(halo, m, dnde, j_scale) for m in masses]
    chi2 = np.array([r["chi2"] for r in rows])
    if not np.isfinite(chi2).any():
        return dict(m=np.nan, chi2=np.nan, sigmav=np.nan)
    i = int(np.nanargmin(chi2))
    best = rows[i]
    if refine and 0 < i < len(masses) - 1:
        from scipy.optimize import minimize_scalar
        r = minimize_scalar(lambda lm: fit_mass(halo, float(np.exp(lm)), dnde, j_scale)["chi2"],
                            bounds=(np.log(masses[i - 1]), np.log(masses[i + 1])), method="bounded",
                            options=dict(xatol=1e-4))
        cand = fit_mass(halo, float(np.exp(r.x)), dnde, j_scale)
        if cand["chi2"] <= best["chi2"]:
            best = cand
    return best


def tension(m: float, sigmav: float, channel: str) -> float:
    from core.dsph_limits_multi import dsph_upper_limit
    lim = dsph_upper_limit(m, channel, "hoof")
    return float(sigmav / lim) if np.isfinite(lim) and lim > 0 else float("nan")


def fit_all(halo: dict, j_scale: float = 1.0, channels=CHANNELS) -> dict:
    out = {}
    for ch in channels:
        b = scan(halo, MASSES, dnde_for(ch), j_scale)
        if not np.isfinite(b.get("chi2", np.nan)):
            out[ch] = {"fit": "failed"}
            continue
        tot = b["chi2"]
        out[ch] = {"m_GeV": b["m"], "sigmav_cm3s": b["sigmav"], "chi2": tot, "ndof": b["ndof"], "chi2_nu": tot / b["ndof"],
                   "chi2_by_range": {k: {**v, "fraction": v["chi2"] / tot if tot > 0 else None}
                                     for k, v in b["chi2_by_range"].items()},
                   "R": tension(b["m"], b["sigmav"], ch),
                   "at_grid_edge": bool(b["m"] <= MASSES[0] + 1e-9 or b["m"] >= MASSES[-1] - 1e-9)}
    return out


# ----------------------------------------------------------------------------- validation gate

PUBLISHED_SCAN_DIR = TR / "results" / "pppc_mass_scan" / "pixelwise_global_fig6"


def published_scan_best(channel: str) -> dict | None:
    """The best fit stored in the published pixelwise scan (grid minimum of spectral chi^2)."""
    f = PUBLISHED_SCAN_DIR / channel / "mass_scan_results.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=True)
    chi = np.asarray(z["spectral_chi2"], float)
    i = int(np.nanargmin(chi))
    return {"m": float(z["masses_GeV"][i]), "sv": float(np.asarray(z["sigmav_best"], float)[i]),
            "R": float(np.asarray(z["tensions"], float)[i]), "chi2": float(chi[i])}


def validate(loader, target: str = "published_scan") -> dict:
    """The published fig6 spectrum through this code. target "brief" (default): the paper's numbers as the brief fixes them
    (criteria in the module docstring). target "published_scan" (the default since 29 Oct, the scope note): the published pixelwise
    scan's own best fits, bit-level. Both are always computed and reported, `pass` follows the chosen target."""
    rec = loader("fig6", list(range(13)))
    halo = fit_arrays_from_rec(rec)
    fits = fit_all(halo, channels=("bb", "WW", "WWZZ", "tautau"))
    scan_checks, scan_ok = {}, True
    for ch in ("bb", "WW", "tautau"):
        pub = published_scan_best(ch)
        f = fits[ch]
        if pub is None:
            scan_checks[ch] = {"pass": False, "reason": "published scan file not found"}
            scan_ok = False
            continue
        c = {"m": f["m_GeV"], "m_published": pub["m"], "sigmav": f["sigmav_cm3s"], "sigmav_published": pub["sv"],
             "R": f["R"], "R_published": pub["R"], "chi2": f["chi2"], "chi2_published": pub["chi2"]}
        c["pass_scan_file"] = bool(abs(c["m"] - pub["m"]) < 0.01 and abs(c["sigmav"] / pub["sv"] - 1) < 1e-4
                                   and abs(c["R"] - pub["R"]) < 5e-4 and abs(c["chi2"] - pub["chi2"]) < 0.01)
        # the pre-fix published numbers times K, same tolerances (16 Nov 2026, NOTES sec. 38)
        old, K = PUBLISHED_SCAN_PRE_UNITFIX[ch], K_UNIT_FIX_20261116
        c.update(m_pinned=old["m"], sigmav_pinned=old["sv"] * K, R_pinned=old["R"] * K, chi2_pinned=old["chi2"], K=K)
        c["pass_pinned"] = bool(abs(c["m"] - old["m"]) < 0.01 and abs(c["sigmav"] / (old["sv"] * K) - 1) < 1e-4
                                and abs(c["R"] - old["R"] * K) < 5e-4 and abs(c["chi2"] - old["chi2"]) < 0.01)
        c["pass"] = c["pass_scan_file"] and c["pass_pinned"]
        scan_ok &= c["pass"]
        scan_checks[ch] = c
    checks, ok = {}, True
    for ch, pub in PUBLISHED.items():
        f = fits[ch]
        rel = GRID_STEP_GEV / pub["m"]
        c = {"m": f["m_GeV"], "m_published": pub["m"], "m_ok": abs(f["m_GeV"] - pub["m"]) <= GRID_STEP_GEV,
             "sigmav": f["sigmav_cm3s"], "sigmav_published": pub["sv"], "sigmav_ok": abs(f["sigmav_cm3s"] / pub["sv"] - 1) <= rel,
             "R": f["R"], "R_published": pub["R"], "R_ok": round(f["R"], 2) == pub["R"]}
        c["pass"] = bool(c["m_ok"] and c["sigmav_ok"] and c["R_ok"])
        ok &= c["pass"]
        checks[ch] = c
    info = {ch: {"fit": {k: fits[ch].get(k) for k in ("m_GeV", "sigmav_cm3s", "chi2_nu", "R")}, "paper": v}
            for ch, v in PAPER_INFO.items() if ch in fits}
    chosen = bool(scan_ok) if target == "published_scan" else bool(ok)
    return {"target": target, "pass": chosen, "brief_criteria_pass": bool(ok), "published_scan_pass": bool(scan_ok),
            "published_scan_checks": scan_checks,
            "target_note": ("the published pixelwise scan's own numbers, the reference decided on 29 Oct (the scope note)" if target == "published_scan" else
                            "the brief's original criteria. Its WW numbers (557.29 / 1.0010e-24 / 4.0733) are the published global_fig6 scan's, not the pixelwise one's"),
            "tolerance": f"one published scan step ({GRID_STEP_GEV:.2f} GeV) on m, the same relative step on sigma v, R to 2 decimals",
            "run": "fig6 (published pixelwise fit)", "bins": [int(k) for k in halo["k"]], "checks": checks,
            "informational": info, "chi2_decomposition_bb": fits["bb"]["chi2_by_range"]}


# ----------------------------------------------------------------------------- bands

def _band(R0: float, rmin: float, rmax: float, dwarf: float) -> tuple[float, float, float]:
    s = float(np.hypot(np.log1p(HALO_J_FRAC), np.log1p(dwarf)))
    lo = R0 * np.exp(-np.hypot(np.log(R0 / rmin), s))
    hi = R0 * np.exp(np.hypot(np.log(rmax / R0), s))
    return float(lo), float(hi), s


def paper_style_band(R0: float, rmin: float, rmax: float) -> dict:
    """Foreground envelope (multiplicative range of R across members) in quadrature with the halo J leg only (the dwarf J leg
    is retired, 26 Nov 2026, see DWARF_J_FRAC above). The old band with the dwarf leg is written beside it."""
    lo, hi, s = _band(R0, rmin, rmax, DWARF_J_FRAC)
    olo, ohi, os_ = _band(R0, rmin, rmax, DWARF_J_FRAC_RETIRED)
    return {"R0": R0, "foreground_range": [float(rmin), float(rmax)], "J_legs_ln_sigma": s,
            "total_quadrature": [lo, hi],
            "total_quadrature_with_dwarf_leg_retired": [olo, ohi], "J_legs_ln_sigma_with_dwarf_leg_retired": os_,
            "note": (f"quadrature only between the foreground envelope and the halo J leg ({HALO_J_FRAC}); the dwarf J leg "
                     f"({DWARF_J_FRAC_RETIRED}) is retired because the dSph limits already include it"
                     if DWARF_J_FRAC == 0.0 else
                     f"quadrature only between the foreground envelope and the J legs (halo {HALO_J_FRAC}, dwarf {DWARF_J_FRAC})")}


def ranges(rows: list[dict], R0: dict) -> dict:
    """Min and max across admissible, gated members in the ranges, with the member at each edge. m, sigma v and R: every
    member with `in_ranges` (complete, or a 2D IEM grid member with all of k00-k09, the 24 Nov 2026 rule). chi^2/nu: only
    the members whose chi^2/nu is comparable (13 bins). Rows without these keys (older files) fall back to `complete`."""
    out = {}
    for ch in CHANNELS:
        vals = [(r["fits"][ch], r["id"], r.get("chi2_nu_comparable", r["complete"])) for r in rows
                if r.get("in_ranges", r["complete"]) and not r["inadmissible"] and r["fits"].get(ch, {}).get("m_GeV")]
        if not vals:
            continue
        blk = {"n_members": len(vals)}
        for key, lab in (("m_GeV", "m"), ("sigmav_cm3s", "sigmav"), ("R", "R"), ("chi2_nu", "chi2_nu")):
            v = [(f[key], i) for f, i, comp in vals if np.isfinite(f.get(key, np.nan)) and (comp or lab != "chi2_nu")]
            if v:
                lo, hi = min(v), max(v)
                blk[lab] = {"min": lo[0], "min_member": lo[1], "max": hi[0], "max_member": hi[1]}
        nc = [i for _f, i, comp in vals if not comp]
        if nc:
            blk["chi2_nu"] = {**blk.get("chi2_nu", {}), "n_members": len(vals) - len(nc), "excluded_not_comparable": nc,
                              "note": "k00-k09 grid members excluded: their chi^2/nu is not comparable with the 13-bin members"}
        if "R" in blk and ch in R0 and np.isfinite(R0[ch]):
            blk["R_total_band_paper_style"] = paper_style_band(R0[ch], blk["R"]["min"], blk["R"]["max"])
        out[ch] = blk
    return out


# ----------------------------------------------------------------------------- Sun position

def sun_position(base_rec: dict, r085_rec: dict | None, n_tau_r085: dict | None, base_fits: dict) -> dict:
    """The J_pole shift (R0 8.5 against 8.0 kpc, Via Lactea II profile held fixed) for the fig6-ours member."""
    j_ratio = J_POLE_R0_85 / J_POLE_R0_8
    head = {"J_pole_R0_8": J_POLE_R0_8, "J_pole_R0_85": J_POLE_R0_85, "J_ratio": j_ratio,
            "assumption": "Via Lactea II profile held fixed: re-normalising to a local density at 8.5 kpc would give a different number",
            "bins_taken_from_R085": list(R085_BINS)}
    if r085_rec is None:
        return {**head, "status": "pending", "waits_on": f"{R085_RUN} (k04-k06), job 19852"}
    bad = [k for k in R085_BINS if (n_tau_r085 or {}).get(k) is None or n_tau_r085[k] < ev.MIN_N_TAU]
    if bad:
        return {**head, "status": "pending", "waits_on": f"{R085_RUN} N/tau >= 50 at k{','.join(f'{k:02d}' for k in bad)} (unknown counts as not met)"}
    iso0, iso1 = np.asarray(base_rec["iso_target_e2"], float), np.asarray(r085_rec["iso_target_e2"], float)
    f0, f1 = np.asarray(base_rec["f_p50"], float) * iso0, np.asarray(r085_rec["f_p50"], float) * iso1
    ratio = float(np.mean([f1[k] / f0[k] for k in R085_BINS]))
    scaled = dict(base_rec)
    for key in ("f_p16", "f_p50", "f_p84"):
        scaled[key] = np.asarray(base_rec[key], float).copy()
    for k in range(13):
        if k in R085_BINS:
            for key in ("f_p16", "f_p50", "f_p84"):
                scaled[key][k] = np.asarray(r085_rec[key], float)[k] * iso1[k] / iso0[k]
        else:
            for key in ("f_p16", "f_p50", "f_p84"):
                scaled[key][k] = scaled[key][k] * ratio
    halo = fit_arrays_from_rec(scaled)
    new = fit_all(halo, j_scale=j_ratio)
    shift = {}
    for ch in CHANNELS:
        if "m_GeV" not in new.get(ch, {}) or "m_GeV" not in base_fits.get(ch, {}):
            continue
        b, n = base_fits[ch], new[ch]
        shift[ch] = {"m_GeV": [b["m_GeV"], n["m_GeV"]], "m_relative_shift": n["m_GeV"] / b["m_GeV"] - 1,
                     "sigmav": [b["sigmav_cm3s"], n["sigmav_cm3s"]], "sigmav_relative_shift": n["sigmav_cm3s"] / b["sigmav_cm3s"] - 1,
                     "R": [b["R"], n["R"]], "R_relative_shift": n["R"] / b["R"] - 1}
    return {**head, "status": "computed", "k04_k06_mean_ratio_R085_over_R08": ratio,
            "other_bins": "scaled by the k04-k06 mean ratio (stated as such)", "shift": shift}


# ----------------------------------------------------------------------------- build

def build(reg: dict, gates, n_tau: dict, loader, adm: dict | None = None, target: str = "published_scan") -> dict:
    val = validate(loader, target)
    out = {"caveat": CAVEAT, "validation": val, "channels": {c: (wwzz_name() if c == "WWZZ" else CHANNEL_NAME[c]) for c in CHANNELS},
           "wwzz_ww_over_zz": WWZZ_RATIO}
    if not val["pass"]:
        out.update({"status": f"REFUSED: the fig6 validation (target {target}) failed, no member was read", "members": [], "pending": []})
        return out
    rows, pending = [], []
    reader = SimpleNamespace(n_tau=n_tau)          # envelope.n_tau_flags only reads the N/tau table
    for m in ev.members_from_registry(reg):
        ok, waits = gates.resolve(m["gate_rule"])
        if not ok:
            pending.append({"id": m["id"], "waits_on": waits})
            continue
        rec = loader(m["halo_run"], list(range(13)), strict=False)
        have = [k for k in range(13) if np.isfinite(rec["f_p50"][k])]
        nt = ev.n_tau_flags(reader, m["halo_run"], have)
        drop = tuple(nt["unconverged"])
        halo = fit_arrays_from_rec(rec, drop=drop)
        complete = len(have) == 13 and not drop
        grid = bool(m.get("grid"))
        grid_in = grid and have == list(ev.GRID_BINS) and not drop          # the 24 Nov exception, grid members only
        row = {"id": m["id"], "foreground": m["foreground"], "family": m["family"], "set": m["set"], "halo_run": m["halo_run"],
               "admissibility": ev.admissibility(m, adm), "caveats": m["caveats"], "preliminary": m["preliminary"],
               "bins_in_fit": [int(k) for k in halo["k"]], "bins_present": have, "bins_dropped_unconverged": list(drop),
               "complete": complete, "grid": grid, "in_ranges": bool(complete or grid_in), "chi2_nu_comparable": complete,
               "inadmissible": str(ev.admissibility(m, adm)).startswith("not admissible"),
               "n_tau_unknown_bins": nt["unknown"], "fits": fit_all(halo) if halo["E"].size >= 3 else {}}
        if grid_in:
            row["note"] = ("2D IEM grid member, bins k00-k09 (24 Nov 2026 rule): in the mass, sigma v and R ranges; chi^2/nu "
                           "not comparable with the 13-bin members, in no chi^2/nu range")
        elif not complete:
            row["note"] = "partial spectrum: not in the ranges (the mass is set by the bins it has)"
        rows.append(row)
    # R0 of each channel: the published fig6 fit through this code
    pub = fit_all(fit_arrays_from_rec(loader("fig6", list(range(13)))))
    R0 = {ch: pub[ch]["R"] for ch in CHANNELS if "R" in pub.get(ch, {})}
    out.update({"status": "validated", "members": rows, "pending": pending, "ranges": ranges(rows, R0),
                "published_fig6_through_this_code": {ch: {k: pub[ch].get(k) for k in ("m_GeV", "sigmav_cm3s", "chi2_nu", "R")} for ch in pub}})
    base = next((r for r in rows if r["id"] == "fig6/ours"), None)
    if base is not None:
        base_rec = loader(base["halo_run"], list(range(13)), strict=False)
        try:
            r085 = loader(R085_RUN, list(R085_BINS), strict=False)
            if not all(np.isfinite(r085["f_p50"][k]) for k in R085_BINS):
                r085 = None
        except (FileNotFoundError, KeyError):
            r085 = None
        nt085 = {k: n_tau.get((R085_RUN, k)) for k in R085_BINS}
        out["sun_position"] = sun_position(base_rec, r085, nt085, base["fits"])
    else:
        out["sun_position"] = {"status": "pending", "waits_on": "the fig6/ours member is not gated"}
    return out


def to_markdown(env: dict) -> str:
    L = ["# DM fits per envelope member", "", env["caveat"] + ".", "",
         f"Channel WWZZ is {env['channels']['WWZZ']} (WW/ZZ = {env.get('wwzz_ww_over_zz', 2.0):g}). "
         "Before 5 Nov 2026 it was 2:1 (`--wwzz-ratio 2`).", ""]
    v = env["validation"]
    L += [f"Validation (published fig6 through this code), target `{v['target']}`: **{'PASS' if v['pass'] else 'FAIL'}**, {v['tolerance']}.",
          f"Brief criteria: {'pass' if v['brief_criteria_pass'] else 'FAIL'}. Against the published pixelwise scan's own numbers: "
          f"{'pass' if v['published_scan_pass'] else 'FAIL'}. {v['target_note']}.", ""]
    for ch, c in v["checks"].items():
        L.append(f"- {ch}: m {c['m']:.1f} (paper {c['m_published']}), sigma v {c['sigmav']:.3e} (paper {c['sigmav_published']:.2e}), "
                 f"R {c['R']:.3f} (paper {c['R_published']}), {'pass' if c['pass'] else 'FAIL'}")
    if not v["pass"]:
        return "\n".join(L + ["", env["status"], ""])
    L += ["", "| member | bins | channel | m [GeV] | sigma v [cm^3/s] | chi^2/nu | chi^2 share <=7.5 / 10-40 / 40-200 / >200 GeV | R |", "|---|---|---|---|---|---|---|---|"]
    for r in env["members"]:
        tag = r["id"] + ("" if r["complete"] else (" (k00-k09, in m / sigma v / R ranges, chi^2/nu not comparable)"
                                                   if r.get("in_ranges") else " (partial)")) + (" (not admissible)" if r["inadmissible"] else "")
        for ch in CHANNELS:
            f = r["fits"].get(ch)
            if not f or "m_GeV" not in f:
                continue
            sh = " / ".join(f"{f['chi2_by_range'][k]['fraction']:.2f}" if f['chi2_by_range'][k]['fraction'] is not None else "-"
                            for k in ("le7.3", "10-40", "40-200", "gt200"))
            L.append(f"| {tag} | {len(r['bins_in_fit'])} | {ch} | {f['m_GeV']:.0f}{' (grid edge)' if f.get('at_grid_edge') else ''} | {f['sigmav_cm3s']:.3e} | {f['chi2_nu']:.2f} | {sh} | {f['R']:.2f} |")
    L += ["", "## Ranges across admissible, gated members (complete, or 2D IEM grid with all of k00-k09; chi^2/nu over 13-bin members only)", ""]
    for ch, b in env["ranges"].items():
        s = [f"**{ch}** ({b['n_members']} members)"]
        for lab, unit in (("m", " GeV"), ("sigmav", ""), ("R", "")):
            if lab in b:
                x = b[lab]
                fm = (lambda u: f"{u:.3e}") if lab == "sigmav" else (lambda u: f"{u:.2f}" if lab == "R" else f"{u:.0f}")
                s.append(f"{lab}: {fm(x['min'])}{unit} ({x['min_member']}) to {fm(x['max'])}{unit} ({x['max_member']})")
        if "R_total_band_paper_style" in b:
            t = b["R_total_band_paper_style"]
            s.append(f"R with the J legs, paper style around R0 = {t['R0']:.2f}: [{t['total_quadrature'][0]:.1f}, {t['total_quadrature'][1]:.1f}]")
        L.append("- " + "; ".join(s))
    L += ["", "## Pending members", ""] + ([f"- {p['id']}: waits on {', '.join(p['waits_on'])}" for p in env["pending"]] or ["None."])
    sp = env["sun_position"]
    L += ["", "## Sun position (fig6-ours member only)", "", f"J_pole 8.93e14 to 7.755e14 Msun^2 kpc^-5 (ratio {sp['J_ratio']:.4f}), Via Lactea II profile held fixed. "
          "Re-normalising to a local density at 8.5 kpc would give a different number."]
    if sp["status"] == "computed":
        for ch, s in sp["shift"].items():
            L.append(f"- {ch}: m {s['m_relative_shift']:+.1%}, sigma v {s['sigmav_relative_shift']:+.1%}, R {s['R_relative_shift']:+.1%}")
    else:
        L.append(f"Pending: waits on {sp['waits_on']}.")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- CLI

def default_loader():
    import halo_spectrum as HS

    def load(run, bins, strict=True):
        return HS.load_run(run, bins, strict=strict)
    return load


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=OUT_MD)
    ap.add_argument("--validation-target", choices=["brief", "published_scan"], default="published_scan",
                    help="published_scan (default, the scope note, 29 Oct): the published pixelwise scan's numbers. brief: the brief's original criteria (WW not met)")
    ap.add_argument("--wwzz-ratio", type=float, default=WWZZ_RATIO_DEFAULT,
                    help="WW/ZZ branching ratio of the WWZZ channel: 1.21 = 2 c_W^4 on-shell (default since 5 Nov 2026), "
                         "1.18 = 2 c_W^4 MS-bar, 2 = Nomura & Totani's 2:1 (the default before 5 Nov)")
    a = ap.parse_args(argv)
    global WWZZ_RATIO
    if not a.wwzz_ratio > 0:
        ap.error("--wwzz-ratio must be positive")
    WWZZ_RATIO = float(a.wwzz_ratio)
    import collect_results as cr
    reg = cr.load_registry()
    gates = ev.GateBook.from_registry(reg)
    logs = cr.all_logs(reg)
    n_tau = ev.alias_n_tau({key: v["n_tau"] for key, v in logs["fits"].items()}, ev.scan_aliases())
    env = build(reg, gates, n_tau, default_loader(), ev.load_adm(), a.validation_target)
    a.out_json.write_text(json.dumps(env, indent=1, default=float) + "\n")
    a.out_md.write_text(to_markdown(env))
    print(f"validation {'PASS' if env['validation']['pass'] else 'FAIL'}; {len(env.get('members', []))} members fitted, "
          f"{len(env.get('pending', []))} pending -> {a.out_json.name}")
    return 0 if env["validation"]["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
