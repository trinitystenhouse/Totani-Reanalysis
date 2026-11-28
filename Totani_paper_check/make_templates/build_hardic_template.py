#!/usr/bin/env python3
r"""
build_hardic_template.py
=========================
CLI builder for the "hard inverse-Compton" (hardic) injected cosmic-ray
population templates -- the injected cosmic-ray population test of Stenhouse, Ghag & Deppisch
(arXiv:2607.08552).  See ``hardic_physics.py`` for the physics (Syrovatskii
burst/continuous/advected transport + full Klein-Nishina IC emission) and
the design note for the hard-IC templates (not distributed)
for the design rationale this mirrors.

Follows the same file-writing steps as the GIEM builder (this repo's
established pattern for a non-GALPROP template, `build_giem_template.py`):

    1. Read the counts-cube header + EBOUNDS for the target grid and the
       13 bin-centre energies (`read_counts_and_ebounds`).
    2. Read + resample the exposure onto those bin centres.
    3. Compute the injected-population IC intensity dN/dE on the counts
       WCS grid (this script's job -- there is no external source cube to
       reproject, unlike GIEM/GALPROP; the intensity is computed directly
       on the sky grid via `hardic_physics.project_los`).
    4. Convert to expected counts: mu = dnde * expo * omega * dE
       (identical to build_giem_template.py:106 / build_ics_template.py).
    5. Write ``hardic_<tag>_dnde.fits`` and ``mu_hardic_<tag>_counts.fits``.
    6. PSF-convolve directly via `psf_utils.convolve_template_file`
       (as build_giem_template.py's docstring instructs for GIEM), writing
       ``mu_hardic_<tag>_psf_counts.fits``.  This is a *convenience* pre-
       build; `run_global_from_config.py`'s `_build_psf_templates` will
       also auto-build/refresh it from the `psf_labels` selector in a
       variant config if it is missing or stale, so step 6 is not a hard
       requirement for the fit to run, only for quick inspection.

Morphology grid (scope doc sec 2.6; lambda quoted at the 0.7 TeV
reference, matching the paper's own convention)
--------------------------------------------------------------------------
    --variant burst_s   burst, lambda(0.7 TeV) ~= 1.5 kpc  (baseline transport)
    --variant burst_m   burst, lambda(0.7 TeV) ~= 3   kpc  (the critical case)
    --variant burst_l   burst, lambda(0.7 TeV) ~= 6   kpc  (tests the extreme)
    --variant cont       continuous injection, 50 Myr, same transport as burst_m
    --variant adv        burst_m + bipolar v_wind=300 km/s displacement (optional)
    --variant cmbonly_<tag>   any of the above, CMB-only ISRF bracket
                              (e.g. cmbonly_burst_m)
    --variant bulge_<tag>     any of the above with the inverse-square bulge
                              ISRF (hardic_physics.BULGE_FIELDS, added
                              2026-09-04); U_eff evaluated at (R,z)=(0,2) kpc
                              by default. Combine with --b-field-ug 3 for
                              synchrotron losses (e.g. bulge_burst_m).

burst_s reaches its target at the *baseline* D0 (galdef value); burst_m
and burst_l exceed the loss-limited asymptote at baseline D0/U_eff and so
require an automatic D0 boost -- `hardic_physics.calibrate_burst_age`
computes and reports the required factor (also written to the FITS header
as DBOOST).  This is the "requires enhanced D... quantifiable and
reportable" physicality axis from the design note (sec 5, point 3), not a
bug: it is expected, and it is exactly what the naive Thomson-scale sizes
quoted in the design note's sec 2.6 anticipate ("the injected-population scenario
already requires generous transport").

Usage
-----
    python build_hardic_template.py --variant burst_s
    python build_hardic_template.py --variant burst_m
    python build_hardic_template.py --variant burst_l
    python build_hardic_template.py --variant cont
    python build_hardic_template.py --variant adv
    python build_hardic_template.py --variant cmbonly_burst_m

    # fast/coarse grid for smoke-testing before a full-resolution build
    # (full resolution -- the default -- is the design note's ~200x200 (R,z)
    # grid and matches "minutes of compute per template"; --fast trades
    # accuracy for a <1 minute smoke test):
    python build_hardic_template.py --variant burst_s --fast

    # inspect the calibration (age, D0 boost, U_eff) without writing FITS:
    python build_hardic_template.py --variant burst_l --dry-run

Output (into ``fermi_data/totani/processed/templates/``):
    hardic_<tag>_dnde.fits         dN/dE  [ph cm^-2 s^-1 sr^-1 MeV^-1]
    mu_hardic_<tag>_counts.fits    expected counts [counts]
    mu_hardic_<tag>_psf_counts.fits   PSF-forward-folded expected counts

Registering a new template in the fit: add its label (``hardic_<tag>``,
never containing "nfw"/"fb_neg"/"gas"/"ics"/"loopA"/"loopB" as a
substring -- see the naming-rules test in the design note, sec 3.3, and ``verify_hardic_naming.py`` alongside this script) to a
variant config's ``labels`` list and add ``"hardic"`` to that config's
``psf_labels``.  See ``mcmc/write_global_systematics_configs.py``'s
``cr_injection`` variant group and ``mcmc/configs/hardic/*.json`` for the
configs this task added.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from totani_helpers.totani_io import (  # noqa: E402
    lonlat_grids,
    pixel_solid_angle_map,
    read_counts_and_ebounds,
    read_exposure,
    resample_exposure_logE,
    write_cube,
)

from shared.paths import REPO_ROOT as REPO_DIR  # path-fix 2026-06

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hardic_physics as hp  # noqa: E402

DATA_DIR = os.path.join(REPO_DIR, "fermi_data", "totani")

BASE_MORPHOLOGIES = {
    "burst_s": dict(kind="burst", lambda_target_kpc=1.5),
    "burst_m": dict(kind="burst", lambda_target_kpc=3.0),
    "burst_l": dict(kind="burst", lambda_target_kpc=6.0),
    "cont": dict(kind="cont", lambda_target_kpc=3.0),   # transport calibrated as burst_m
    "adv": dict(kind="adv", lambda_target_kpc=3.0),      # transport calibrated as burst_m
}


def _parse_variant(variant: str):
    """Returns (tag, base_key, isrf_kind). tag is what goes into the FITS
    label hardic_<tag>; base_key indexes BASE_MORPHOLOGIES; isrf_kind is
    'full', 'cmb_only' or 'bulge' (the 2026-09 inverse-square ISRF, see
    hardic_physics.BULGE_FIELDS)."""
    for prefix, kind in (("cmbonly_", "cmb_only"), ("bulge_", "bulge")):
        if variant.startswith(prefix):
            base_key = variant[len(prefix):]
            if base_key not in BASE_MORPHOLOGIES:
                raise SystemExit(f"Unknown base morphology '{base_key}' in --variant {variant!r}")
            return variant, base_key, kind
    if variant not in BASE_MORPHOLOGIES:
        raise SystemExit(
            f"Unknown --variant {variant!r}. Choose one of "
            f"{list(BASE_MORPHOLOGIES)}, 'cmbonly_<one of those>' or 'bulge_<one of those>'."
        )
    return variant, variant, "full"


def _make_ne_of_Ee(kind, Rg, Zg, *, Gamma_inj, Ec_gev, Q0_gev1, transport, b0_gev1_s1,
                    t_s=None, T_myr=None, n_age_nodes=40, v_wind_kpc_per_s=None):
    if kind == "burst":
        def ne_of_Ee(Ee_gev):
            return hp.burst_density(Ee_gev, Rg, Zg, t_s, Gamma_inj=Gamma_inj, Ec_gev=Ec_gev,
                                     Q0_gev1=Q0_gev1, transport=transport, b0_gev1_s1=b0_gev1_s1)
        return ne_of_Ee
    if kind == "cont":
        def ne_of_Ee(Ee_gev):
            return hp.continuous_injection_density(
                Ee_gev, Rg, Zg, T_myr, Gamma_inj=Gamma_inj, Ec_gev=Ec_gev, Q0_gev1=Q0_gev1,
                transport=transport, b0_gev1_s1=b0_gev1_s1, n_age_nodes=n_age_nodes,
            )
        return ne_of_Ee
    if kind == "adv":
        # Crude bipolar-outflow bracket (NOT a solved wind solution): the
        # burst Green's function is evaluated with z -> |z| - v_wind*t
        # (see hardic_physics module docstring / scope doc sec 2.2).
        Zeff = np.abs(Zg) - v_wind_kpc_per_s * t_s

        def ne_of_Ee(Ee_gev):
            return hp.burst_density(Ee_gev, Rg, Zeff, t_s, Gamma_inj=Gamma_inj, Ec_gev=Ec_gev,
                                     Q0_gev1=Q0_gev1, transport=transport, b0_gev1_s1=b0_gev1_s1)
        return ne_of_Ee
    raise ValueError(f"Unknown morphology kind {kind!r}")


def build(args) -> str:
    t_start = time.time()
    tag, base_key, isrf_kind = _parse_variant(args.variant)
    if args.tag:
        tag = args.tag  # label becomes hardic_<tag>; must obey the naming rules
    morph = BASE_MORPHOLOGIES[base_key]
    fields = hp.ISRF_MODELS[isrf_kind]
    if args.u_eff_r_kpc is None:
        args.u_eff_r_kpc = 0.0 if isrf_kind == "bulge" else hp.R_SUN_KPC
    if args.u_eff_z_kpc is None:
        args.u_eff_z_kpc = 2.0 if isrf_kind == "bulge" else 0.0

    print(f"=== hardic template: variant={args.variant!r}  (tag=hardic_{tag}, "
          f"kind={morph['kind']}, isrf={isrf_kind}, B={args.b_field_ug} uG, "
          f"U_eff@(R,z)=({args.u_eff_r_kpc},{args.u_eff_z_kpc}) kpc) ===")

    # ------------------------------------------------------------------
    # Grid + energies from the counts file (exact pipeline convention)
    # ------------------------------------------------------------------
    counts, hdr, Emin, Emax, Ectr_mev, dE_mev = read_counts_and_ebounds(args.counts)
    nE = int(Ectr_mev.size)
    from astropy.wcs import WCS
    w_tgt = WCS(hdr).celestial
    ny, nx = hdr["NAXIS2"], hdr["NAXIS1"]
    omega = pixel_solid_angle_map(w_tgt, ny, nx, args.binsz)
    lon_deg, lat_deg = lonlat_grids(w_tgt, ny, nx)

    expo, E_exp = read_exposure(args.expo)
    if expo.shape[0] != nE and E_exp is not None:
        expo = resample_exposure_logE(expo, E_exp, Ectr_mev)
    if expo.shape[1:] != (ny, nx):
        raise RuntimeError("Exposure spatial shape does not match counts grid.")

    print(f"  Sky grid: {nx}x{ny} @ {args.binsz} deg;  {nE} energy bins "
          f"({Ectr_mev[0]/1e3:.2f}-{Ectr_mev[-1]/1e3:.1f} GeV centres)")

    # ------------------------------------------------------------------
    # Physics calibration
    # ------------------------------------------------------------------
    Ec_gev = args.ec_tev * 1.0e3
    Gamma_inj = args.gamma_inj
    Q0_gev1 = hp.q0_from_einj(args.einj_erg, Gamma_inj, Ec_gev)

    transport0 = hp.TransportParams(n_images=args.n_images)
    U_B = hp.u_magnetic_ev_cm3(args.b_field_ug)
    if args.u_eff_ev is not None:
        U_eff = float(args.u_eff_ev)
    else:
        # Loss rate: legacy ('full', 'cmb_only') variants evaluate U_eff at
        # the solar neighbourhood (R_sun, 0) as in the paper's v2 templates;
        # 'bulge' variants use the bulge ISRF at (--u-eff-r-kpc,
        # --u-eff-z-kpc), default (0, 2) kpc, i.e. the region the ROI
        # electrons actually traverse.  Override either with the flags.
        loss_fields = hp.BULGE_FIELDS if isrf_kind == "bulge" else hp.DEFAULT_FIELDS
        if isrf_kind == "cmb_only" and args.cmb_only_transport:
            # see module docstring: the CMB-only bracket must be ISRF-
            # independent in both loss rate and emission kernel.
            loss_fields = hp.CMB_ONLY_FIELDS
        R_u, z_u = args.u_eff_r_kpc, args.u_eff_z_kpc
        U_eff = hp.effective_u_eff(E_ref_gev=700.0, R_kpc=R_u, z_kpc=z_u, fields=loss_fields)
        U_eff += U_B  # synchrotron: Thomson form, eta = 1
    b0 = hp.b0_from_ueff(U_eff)
    print(f"  U_eff = {U_eff:.4f} eV/cm^3 (incl. U_B = {U_B:.4f})  ->  b0 = {b0:.4e} GeV^-1 s^-1  "
          f"(t_cool(0.7 TeV) = {1.0/(b0*700.0)/hp.MYR_S:.4f} Myr)")

    lambda_target = morph["lambda_target_kpc"]
    if args.age_myr is not None:
        # Fixed-age mode (2026-09-05 age/index scan): the burst age is set
        # directly, D0 stays at the galdef value times --d0-scale (default 1,
        # no boost), and lambda(0.7 TeV) is whatever those imply. This frees
        # the cooling break, i.e. where the IC bump lands, which the
        # lambda-calibrated morphologies fix implicitly. Reported lambda uses
        # the same closed form as the calibration.
        t_fixed = float(args.age_myr) * hp.MYR_S
        tr_fixed = hp.TransportParams(D0_cm2_s=transport0.D0_cm2_s * args.d0_scale,
                                      R_br_gv=transport0.R_br_gv, delta=transport0.delta,
                                      z_h_kpc=transport0.z_h_kpc, n_images=transport0.n_images)
        lam_fixed = float(np.sqrt(hp.lambda_squared_cm2(700.0, t_fixed, tr_fixed, b0)) / hp.KPC_CM)
        t_cool_700 = 1.0 / (b0 * 700.0)
        lam_max = float(np.sqrt(hp.lambda_squared_cm2(700.0, t_cool_700 * (1 - 1e-9), tr_fixed, b0)) / hp.KPC_CM)
        calib = hp.MorphologyCalibration(t_s=t_fixed, d0_scale=float(args.d0_scale),
                                         lambda_target_kpc=float("nan"),
                                         lambda_achieved_kpc=lam_fixed, lambda_max_kpc=lam_max)
        E_break_gev = 1.0 / (b0 * t_fixed)
        print(f"  Fixed age t = {args.age_myr} Myr (D0_scale = {args.d0_scale}): "
              f"lambda(0.7 TeV) = {lam_fixed:.3f} kpc (loss-limited max {lam_max:.3f}); "
              f"cooling break E_e = 1/(b0 t) = {E_break_gev:.1f} GeV")
    else:
        calib = hp.calibrate_burst_age(lambda_target, transport=transport0, b0_gev1_s1=b0)
    print(f"  Calibration @ 0.7 TeV for lambda_target={lambda_target} kpc: "
          f"t = {calib.t_s/hp.MYR_S:.4f} Myr, D0_scale = {calib.d0_scale:.3f}, "
          f"lambda_achieved = {calib.lambda_achieved_kpc:.3f} kpc "
          f"(lambda_max@this D0 = {calib.lambda_max_kpc:.3f} kpc)")
    if calib.d0_scale > 1.01:
        print(f"  NOTE: target exceeds the baseline loss-limited asymptote "
              f"({calib.lambda_max_kpc/calib.d0_scale**0.5:.3f} kpc @ D0_scale=1); "
              f"D0 boosted by a factor {calib.d0_scale:.2f} to reach it "
              f"(physicality flag -- see scope doc sec 5).")

    transport = hp.TransportParams(
        D0_cm2_s=transport0.D0_cm2_s * calib.d0_scale,
        R_br_gv=transport0.R_br_gv, delta=transport0.delta,
        z_h_kpc=transport0.z_h_kpc, n_images=transport0.n_images,
    )

    # ------------------------------------------------------------------
    # (R, z) grid and electron-energy grid
    # ------------------------------------------------------------------
    R_grid = np.linspace(1.0e-3, args.r_max_kpc, args.nr)
    z_grid = np.linspace(-args.z_max_kpc, args.z_max_kpc, args.nz)
    Rg, Zg = np.meshgrid(R_grid, z_grid, indexing="ij")

    Ee_max_gev = max(args.ee_max_gev, 30.0 * Ec_gev)
    E_e_grid_gev = np.geomspace(args.ee_min_gev, Ee_max_gev, args.n_ee)

    v_wind_kpc_per_s = (args.v_wind_km_s * 1.0e5) / hp.KPC_CM  # km/s -> kpc/s

    ne_of_Ee = _make_ne_of_Ee(
        morph["kind"], Rg, Zg, Gamma_inj=Gamma_inj, Ec_gev=Ec_gev, Q0_gev1=Q0_gev1,
        transport=transport, b0_gev1_s1=b0, t_s=calib.t_s, T_myr=args.t_cont_myr,
        n_age_nodes=args.n_age_nodes, v_wind_kpc_per_s=v_wind_kpc_per_s,
    )

    print(f"  (R,z) grid: {args.nr}x{args.nz} out to ({args.r_max_kpc},"
          f"{args.z_max_kpc}) kpc;  {args.n_ee} electron-energy nodes "
          f"({args.ee_min_gev:.1f}-{Ee_max_gev:.3g} GeV)")

    q_grid = hp.emissivity_grid(
        Ectr_mev, ne_of_Ee, E_e_grid_gev, R_grid, z_grid, fields=fields, verbose=args.verbose,
    )
    print(f"  Emissivity grid computed: shape {q_grid.shape}, "
          f"finite={np.all(np.isfinite(q_grid))}, min={q_grid.min():.3e}, "
          f"max={q_grid.max():.3e}  ({time.time()-t_start:.1f} s elapsed)")

    if np.any(~np.isfinite(q_grid)) or np.any(q_grid < 0):
        raise RuntimeError("Non-finite or negative emissivity encountered; aborting.")

    if args.dry_run:
        print("  --dry-run: stopping before LOS projection / FITS write.")
        return ""

    # ------------------------------------------------------------------
    # Line-of-sight projection -> dN/dE(l, b) per energy bin
    # ------------------------------------------------------------------
    dnde = np.empty((nE, ny, nx), dtype=float)
    for k in range(nE):
        dnde[k] = hp.project_los(
            q_grid[k], R_grid, z_grid, lon_deg, lat_deg,
            s_max_kpc=args.s_max_kpc, n_steps=args.n_los_steps,
        )
        if args.verbose:
            print(f"    LOS projection bin {k:02d} (E={Ectr_mev[k]/1e3:.2f} GeV): "
                  f"max={dnde[k].max():.3e} ph/cm2/s/sr/MeV")

    if np.any(~np.isfinite(dnde)) or np.any(dnde < 0):
        raise RuntimeError("Non-finite or negative dN/dE after LOS projection; aborting.")

    print(f"  dN/dE cube: finite={np.all(np.isfinite(dnde))}, "
          f"min={dnde.min():.3e}, max={dnde.max():.3e} ph cm^-2 s^-1 sr^-1 MeV^-1")

    # ------------------------------------------------------------------
    # mu = dnde * expo * omega * dE  (build_giem_template.py:106)
    # ------------------------------------------------------------------
    mu = dnde * expo * omega[None, :, :] * dE_mev[:, None, None]

    os.makedirs(args.outdir, exist_ok=True)
    out_dnde = os.path.join(args.outdir, f"hardic_{tag}_dnde.fits")
    out_mu = os.path.join(args.outdir, f"mu_hardic_{tag}_counts.fits")

    hdr_out = hdr.copy()
    hdr_out["HCVARIAN"] = (str(args.variant), "hardic template variant")
    hdr_out["HCKIND"] = (str(morph["kind"]), "burst | cont | adv")
    hdr_out["HCISRF"] = (str(isrf_kind), "full | cmb_only | bulge")
    hdr_out["HCBFLD"] = (float(args.b_field_ug), "B field for synchrotron losses [uG]")
    hdr_out["HCUEFF"] = (float(U_eff), "U_eff used for b0 [eV cm^-3]")
    hdr_out["HCUEFFR"] = (float(args.u_eff_r_kpc), "R at which U_eff evaluated [kpc]")
    hdr_out["HCUEFFZ"] = (float(args.u_eff_z_kpc), "z at which U_eff evaluated [kpc]")
    hdr_out["HCLAMTGT"] = (float(lambda_target), "target lambda(0.7 TeV) [kpc]")
    hdr_out["HCLAMACH"] = (float(calib.lambda_achieved_kpc), "achieved lambda(0.7 TeV) [kpc]")
    hdr_out["HCTAGE"] = (float(calib.t_s / hp.MYR_S), "burst age [Myr]")
    hdr_out["HCGAMMA"] = (float(Gamma_inj), "injection spectral index")
    hdr_out["HCECTEV"] = (float(args.ec_tev), "injection cutoff [TeV]")
    hdr_out["HCFIXAGE"] = (bool(args.age_myr is not None), "age fixed (True) or lambda-calibrated")
    hdr_out["DBOOST"] = (float(calib.d0_scale), "D0 boost factor applied (1.0 = none)")
    hdr_out["HCUEFF"] = (float(U_eff), "effective ISRF energy density used for losses [eV/cm3]")
    hdr_out["HCGAMMA"] = (float(Gamma_inj), "injection spectral index")
    hdr_out["HCEC"] = (float(Ec_gev), "injection cutoff energy [GeV]")
    hdr_out["HCEINJ"] = (float(args.einj_erg), "total injected energy at theta=1 [erg]")

    write_cube(out_dnde, dnde, hdr_out, bunit="ph cm-2 s-1 sr-1 MeV-1")
    write_cube(out_mu, mu, hdr_out, bunit="counts")
    print(f"  Wrote {out_dnde}")
    print(f"  Wrote {out_mu}  total counts: {float(np.nansum(mu)):.3f}")

    if not args.skip_psf:
        mcmc_dir = os.path.join(REPO_DIR, "Totani_reanalysis", "mcmc")
        if mcmc_dir not in sys.path:
            sys.path.insert(0, mcmc_dir)
        import psf_utils as psf  # noqa: E402  (Totani_reanalysis/mcmc/psf_utils.py)

        out_psf = os.path.join(args.outdir, f"mu_hardic_{tag}_psf_counts.fits")
        psf.convolve_template_file(out_mu, args.counts, out_psf, verbose=args.verbose)
        print(f"  Wrote {out_psf}")

    print(f"Done in {time.time()-t_start:.1f} s.")
    return out_mu


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True,
                    help="burst_s | burst_m | burst_l | cont | adv | cmbonly_<one of those>")
    ap.add_argument("--counts", default=os.path.join(DATA_DIR, "processed",
                    "counts_ccube_1000to1000000.fits"))
    ap.add_argument("--expo", default=os.path.join(DATA_DIR, "processed",
                    "expcube_1000to1000000.fits"))
    ap.add_argument("--outdir", default=os.path.join(DATA_DIR, "processed", "templates"))
    ap.add_argument("--binsz", type=float, default=0.125)

    ap.add_argument("--gamma-inj", type=float, default=2.2, help="Injection spectral index.")
    ap.add_argument("--ec-tev", type=float, default=10.0, help="Injection cutoff energy [TeV].")
    ap.add_argument("--einj-erg", type=float, default=1.0e52,
                    help="Total injected e+/e- energy at theta=1 [erg].")
    ap.add_argument("--u-eff-ev", type=float, default=None,
                    help="Override the KN-weighted effective ISRF energy density [eV/cm^3] "
                         "used for the transport/loss rate (default: computed).")
    ap.add_argument("--age-myr", type=float, default=None,
                    help="Fixed burst age [Myr]; bypasses the lambda calibration and uses "
                         "baseline D0 x --d0-scale. Burst morphologies only. (age/index scan)")
    ap.add_argument("--d0-scale", type=float, default=1.0,
                    help="D0 multiplier used with --age-myr (default 1, no boost).")
    ap.add_argument("--tag", type=str, default=None,
                    help="Override the output tag (files hardic_<tag>_*.fits, label hardic_<tag>).")
    ap.add_argument("--b-field-ug", type=float, default=0.0,
                    help="Magnetic field [uG] for synchrotron losses, added to U_eff as "
                         "B^2/8pi (default 0 = legacy, no synchrotron; 3-5 is realistic).")
    ap.add_argument("--u-eff-r-kpc", type=float, default=None,
                    help="R [kpc] at which U_eff is evaluated (default: R_sun for legacy "
                         "variants, 0 for bulge_* variants).")
    ap.add_argument("--u-eff-z-kpc", type=float, default=None,
                    help="z [kpc] at which U_eff is evaluated (default: 0 for legacy "
                         "variants, 2 for bulge_* variants).")
    ap.add_argument("--cmb-only-transport", default=True, action=argparse.BooleanOptionalAction,
                    help="For --variant cmbonly_*, also use the CMB-only U_eff for the "
                         "loss rate (default: yes -- see module docstring on why this "
                         "matters for the bracket to be genuinely ISRF-independent).")
    ap.add_argument("--v-wind-km-s", type=float, default=300.0,
                    help="Bipolar wind speed for --variant adv [km/s].")
    ap.add_argument("--t-cont-myr", type=float, default=50.0,
                    help="Injection duration for --variant cont [Myr].")
    ap.add_argument("--n-age-nodes", type=int, default=40,
                    help="Age-integration nodes for --variant cont.")
    ap.add_argument("--n-images", type=int, default=12,
                    help="Method-of-images terms each side of the z_h boundary.")

    ap.add_argument("--nr", type=int, default=200, help="(R,z) grid points in R.")
    ap.add_argument("--nz", type=int, default=200, help="(R,z) grid points in z.")
    ap.add_argument("--r-max-kpc", type=float, default=40.0)
    ap.add_argument("--z-max-kpc", type=float, default=40.0)
    ap.add_argument("--n-ee", type=int, default=90, help="Electron-energy grid points.")
    ap.add_argument("--ee-min-gev", type=float, default=1.0)
    ap.add_argument("--ee-max-gev", type=float, default=0.0,
                    help="0 (default) -> 30x the cutoff energy.")
    ap.add_argument("--s-max-kpc", type=float, default=30.0, help="LOS integration length.")
    ap.add_argument("--n-los-steps", type=int, default=300)

    ap.add_argument("--fast", action="store_true",
                    help="Coarse grid for a <1 minute smoke test (overrides nr/nz/n-los-steps/n-ee).")
    ap.add_argument("--skip-psf", action="store_true", help="Do not pre-build the PSF-convolved template.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Compute the calibration + emissivity grid, print diagnostics, stop "
                         "before LOS projection / FITS write.")
    ap.add_argument("--verbose", action="store_true")

    args = ap.parse_args()
    if args.fast:
        args.nr, args.nz = 40, 40
        args.n_ee = 40
        args.n_los_steps = 60

    build(args)


if __name__ == "__main__":
    main()
