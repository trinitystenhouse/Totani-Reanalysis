#!/usr/bin/env python3
r"""
Joint spectral fit: an inner rho^2.5 component with a pulsar-like spectrum plus the rho^2 halo (the scope note, 13 Nov 2026).

The question, the model, the criteria (R1-R4) and the validation gates (V1, V2) are fixed in the scope note before any run.
Nothing here changes them. Statistical only, template-level, within the baseline 2D GALPROP foreground. A 2 Delta lnL
is a diagnostic, never a significance.

Stage 1 (the cluster, pixelwise emcee) fits every bin k00-k12 four ways in two ROIs: dual (rho^2.5 and rho^2 both free in
sign), rho^2 only, rho^2.5 only, no halo. Stage 2 (laptop, seconds) takes the per-bin likelihood surface in (a_k, h_k),
foregrounds marginalised, from the dual posterior chains and fits smooth spectra to it.

Subcommands (from Totani_reanalysis/, conda env fermi):
  configs       Stage-1 pixelwise configs, deterministic seed configs and the manifest (jobs/r2_manifest_SPJ.tsv)
  mock          the V1 Asimov sky at |b| >= 0 and its truth file
  surfaces      per-bin Gaussian and KDE surfaces from the dual chains, with the SCOPE Sec. 3 acceptance check
  fit           models M0, M1, M2 and the free-per-bin reference for one ROI (or the mock)
  validate-v2   V2 on the EXISTING published pixelwise rho^2 chains, inner component off -> V2.json
  report        V1.json (once mock chains exist) and SPECTRAL_JOINT.json with R1-R4 evaluated as written

Conventions (robustness/common/halo_spectrum.py): a coefficient f converts to the pole E^2 dN/dE [MeV cm^-2 s^-1 sr^-1]
as f x iso_target_e2, J_pole = 8.93e14 Msun^2 kpc^-5. Energies are bin centres in GeV. The b-bbar halo is
robustness/cascade_spectra/wp4_cascade.py (PPPC, pole_flux_ref for sigma v = 1e-25) on the published linear 200-point
mass grid of robustness/envelope/dm_fits.py (20-2000 GeV, step 9.95 GeV). Neither is reimplemented here.

Interpretations made where the scope note is silent (logged in the working notes (not distributed) sec. 35):
  * M0 is the dual surface with the inner coefficient set to zero and h_k free in every bin, so M0, M1, M2 and the
    reference share one likelihood and the same pixels. All log likelihoods are relative to each bin's own peak, so the
    free-per-bin reference is 0 by construction.
  * In M1 the halo is free in every bin (H1). Profiling h_k leaves the marginal of a_k, which is exact for the Gaussian.
  * The Gaussian-versus-KDE rule of Sec. 3 is applied per bin at the joint best fit of M1, iterated to a fixed point.
  * A profile error is the Delta chi^2 = 1 crossing with the other parameters re-minimised. M2 errors other than the
    mass are conditional on the best mass, the mass error is the grid profile.
  * R2 uses the error on the side facing the other ROI's value when the errors are asymmetric.
  * (16 Nov 2026, the working notes (not distributed) sec. 37) The 'kde' likelihood is the KDE where it is backed by samples and a Gaussian
    continuation anchored on the KDE at Mahalanobis radius 3 elsewhere (Surface docstring). It replaces a constant
    floor of -60 off the KDE grid. The Sec. 3 acceptance rule is unchanged.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROB = HERE.parent
REAN = ROB.parent
REPO = REAN.parent
for _p in (ROB / "common", ROB / "cascade_spectra", ROB / "envelope", ROB / "latitude_bands", REAN / "systematics"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import rpaths as RP  # noqa: E402

N_BINS = 13
HALO2 = "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno_psf"
HALO25 = "nfw_NFW_g1_rho2.5_rs21_R08_rvir402_ns2048_normpole_pheno_psf"
FG_PSF = ["gas_psf", "iso", "ps", "loopA_psf", "loopB_psf", "ics_psf"]
FG_RAW = ["gas", "iso", "ps", "loopA", "loopB", "ics"]
BUBBLES = ["fb_pos", "fb_neg"]
ROIS = {"b0": dict(include_disk=True, disk_cut=0.0, text="|b| >= 0"),
        "b5": dict(include_disk=False, disk_cut=5.0, text="|b| >= 5")}
FITS = ("dual", "rho2", "rho2p5", "nohalo")
ISO = 1e-4                               # iso_target_e2, MeV cm^-2 s^-1 sr^-1 per unit coefficient
U0 = 0.05                                # scale of the pulsar normalisation in units of ISO (optimiser conditioning)
BAND = (4, 5, 6)                         # 12.3, 20.8, 35.1 GeV: the 10-40 GeV signal band
MIN_N_TAU = 50.0
GRID_STEP = 1980.0 / 199.0
MOCK_ALPHA, MOCK_EC, MOCK_BIN = 1.0, 2.5, 1       # V1 injection: alpha 1.0, E_c 2.5 GeV, normalised at k01 (2.6 GeV)
MOCK_REL = Path("fermi_data/totani/processed/mock_r2/spj_asimov_b0_counts.fits")
STAGE = RP.YEAR2 / "cluster_run_tree"
# The published pixelwise bb best fit. sigma v re-pinned 16 Nov 2026 for the unit-factor fix (NOTES sec. 38): the
# pre-fix 9.7617e-25 times K = 1.010863 is 9.8678e-25 (core/astro_units.py). The mass and the 5% tolerance are unchanged.
V2_TARGET = dict(m_GeV=716.48, sigmav=9.8678e-25)
V2_TOL_M = GRID_STEP                     # within one 9.95 GeV grid step
V2_TOL_SV = 0.05                         # within 5 per cent
ACCEPT_TOL = 0.5                         # SCOPE Sec. 3: Gaussian and KDE log-likelihoods agree within 0.5 at the best fit
R1_THRESHOLD = 25.0
R3_TOLERANCE = 0.10
CAVEAT = ("statistical only, template-level, baseline 2D GALPROP foreground. 2 Delta lnL is a diagnostic, "
          "never a significance")


def _md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(REAN), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _clean(o):
    """JSON-safe copy of nested numpy objects (NaN and inf become None)."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


# =============================================================================== spectral models

def pulsar_e2dnde(E_GeV, N, alpha, Ec_GeV):
    """E^2 dN/dE = N (E / 1 GeV)^(2 - alpha) exp(-E / E_c). E in GeV, N in the units of the output (pole intensity)."""
    E = np.asarray(E_GeV, float)
    return N * E ** (2.0 - alpha) * np.exp(-E / Ec_GeV)


_W = {}


def _wp4():
    if "w" not in _W:
        import wp4_cascade as W
        _W["w"] = W
    return _W["w"]


def mass_grid() -> np.ndarray:
    """The published linear 200-point grid, 20-2000 GeV (robustness/envelope/dm_fits.py MASSES)."""
    return np.linspace(20.0, 2000.0, 200)


def bb_pole_e2dnde(E_GeV, m_GeV, sigmav=1e-25):
    """Pole E^2 dN/dE of prompt b-bbar annihilation [MeV cm^-2 s^-1 sr^-1], wp4_cascade.pole_flux_ref x sigma v / 1e-25."""
    W = _wp4()
    t = W.pole_flux_ref(np.asarray(E_GeV, float), float(m_GeV), lambda E, m: W.pppc_dnde(E, m, "bb"))
    return t * (sigmav / W.SIGMA_V_REF)


# =============================================================================== config generation

def run_name(roi: str, fit: str, mock: bool = False) -> str:
    return f"r2_spj_{'mock_' if mock else ''}{roi}_{fit}"


def fit_labels(fit: str, psf: bool = True) -> list[str]:
    fg = FG_PSF if psf else FG_RAW
    halos = {"dual": [HALO25, HALO2], "rho2": [HALO2], "rho2p5": [HALO25], "nohalo": []}[fit]
    if not psf:
        halos = [h[: -len("_psf")] for h in halos]
    return fg + halos + BUBBLES


def fit_negative_keys(fit: str) -> list[str]:
    """Both halo templates and fb_neg free in sign. The no-halo fit keeps fb_neg only, as the disk-cut scan does."""
    return ["fb_neg"] if fit == "nohalo" else ["nfw", "fb_neg"]


def mock_counts_rel() -> str:
    return f"../../../{MOCK_REL.as_posix()}"


def pixelwise_config(roi: str, fit: str, mock: bool = False) -> dict:
    """Stage-1 pixelwise config. Same keys and foreground labels as the baseline disk-cut configs
    (diskcut_baseline_rho2_bcut1_rho2.json), base_config base_pixelwise.json unchanged."""
    r, run = ROIS[roi], run_name(roi, fit, mock)
    c = {"_comment": (f"Joint spectral fit Stage 1 (robustness/spectral_joint/the scope note, 13 Nov 2026). {r['text']}, "
                      f"{fit} fit" + (" on the V1 Asimov mock (inner rho^2.5 plus published rho^2 halo)" if mock else "")
                      + ". Seeded from the deterministic fit of the same configuration. Built by spectral_joint.py configs."),
         "base_config": "base_pixelwise.json",
         "name": f"pixelwise_{run}",
         "mcmc_dir": f"../pixelwise_r2/{run}",
         "init_from_dir": f"../global_systematics/{run}",
         "include_disk": r["include_disk"],
         "disk_cut": r["disk_cut"],
         "roi_lat": 60.0,
         "negative_keys": fit_negative_keys(fit),
         "energy_bin_workers": 1,
         "mcmc_workers": 1,
         "progress": False,
         "labels": fit_labels(fit)}
    if mock:
        c["counts"] = mock_counts_rel()
    return c


def seed_config(roi: str, fit: str, mock: bool = False, template: dict | None = None) -> dict:
    """Deterministic (run_global_from_config.py) seed config. Built from gce_global_nfw25_nfw2_w_disk.json, so the dual
    |b| >= 0 seed is that file with a new name and output folder, and every other seed is its twin."""
    c = copy.deepcopy(template) if template is not None else {
        "base_config": "gce_global_base.json", "roi_lon": 60, "roi_lat": 60, "include_disk": True,
        "energy_bins": "all", "verbosity": 1}
    r, run = ROIS[roi], run_name(roi, fit, mock)
    c["name"] = f"gce_global_spj_{'mock_' if mock else ''}{roi}_{fit}"
    c["_comment"] = (f"Deterministic seed for the joint spectral fit (spectral_joint/the scope note). {r['text']}, {fit}"
                     + (", on the V1 Asimov mock" if mock else "") + ". The pixelwise run r2_spj_* starts from it.")
    c["global_dir"] = f"../global_systematics/{run}"
    c["include_disk"] = r["include_disk"]
    c["disk_cut"] = r["disk_cut"]
    c["labels"] = fit_labels(fit, psf=False)
    c["negative_keys"] = fit_negative_keys(fit)
    if mock:
        c["counts"] = mock_counts_rel()
    else:
        c.pop("counts", None)
    return c


def all_runs() -> list[tuple[str, str, bool]]:
    """Mock first (the V1 gate), then data. 13 + 104 = 117 tasks of 13 bins."""
    return [("b0", "dual", True)] + [(roi, fit, False) for roi in ROIS for fit in FITS]


def manifest_rows() -> list[tuple[str, int, str]]:
    rows = []
    for roi, fit, mock in all_runs():
        run = run_name(roi, fit, mock)
        rows += [(f"Totani_reanalysis/mcmc/configs/{run}.json", k, run) for k in range(N_BINS)]
    return rows


def manifest_text() -> str:
    return ("# config\tbin\trun   (joint spectral fit Stage 1, robustness/spectral_joint/the scope note: tasks 1-13 are the V1 "
            "mock, 14-117 the data)\n" + "\n".join(f"{c}\t{k}\t{r}" for c, k, r in manifest_rows()) + "\n")


def cmd_configs(a) -> int:
    tmpl_path = REAN / "mcmc" / "configs" / "gce_global_nfw25_nfw2_w_disk.json"
    tmpl = json.loads(tmpl_path.read_text())
    seed_dir = REAN / "mcmc" / "configs"
    pix_dir = a.root / "Totani_reanalysis" / "mcmc" / "configs"
    copy_dir = HERE / "configs_pixelwise"
    for d in (pix_dir, copy_dir, a.root / "jobs"):
        d.mkdir(parents=True, exist_ok=True)
    for roi, fit, mock in all_runs():
        run = run_name(roi, fit, mock)
        sp = seed_dir / f"gce_global_spj_{'mock_' if mock else ''}{roi}_{fit}.json"
        sp.write_text(json.dumps(seed_config(roi, fit, mock, tmpl), indent=2) + "\n")
        txt = json.dumps(pixelwise_config(roi, fit, mock), indent=2) + "\n"
        (pix_dir / f"{run}.json").write_text(txt)
        (copy_dir / f"{run}.json").write_text(txt)
    man = a.root / "jobs" / "r2_manifest_SPJ.tsv"
    man.write_text(manifest_text())
    (HERE / "r2_manifest_SPJ.tsv").write_text(manifest_text())
    print(f"{len(all_runs())} seed configs -> {seed_dir}, {len(all_runs())} pixelwise configs -> {pix_dir}")
    print(f"{len(manifest_rows())} tasks -> {man}")
    return 0


# =============================================================================== the mock (V1)

def inner_truth(E_ctr_GeV, f_ref: float, E_ref_GeV: float, alpha=MOCK_ALPHA, Ec=MOCK_EC):
    """Pulsar spectrum with N set so that the coefficient at E_ref equals f_ref (units of iso_target_e2).
    Returns (N [pole E^2 dN/dE at 1 GeV], per-bin coefficient array)."""
    N = f_ref * ISO / float(pulsar_e2dnde(E_ref_GeV, 1.0, alpha, Ec))
    return N, pulsar_e2dnde(E_ctr_GeV, N, alpha, Ec) / ISO


def cmd_mock(a) -> int:
    from astropy.io import fits
    import build_asimov_mock as BA
    out = REPO / MOCK_REL
    out.parent.mkdir(parents=True, exist_ok=True)
    base = out.with_name("spj_asimov_b0_baseline_counts.fits")
    # 1. the existing Asimov builder: baseline foreground f_ml plus the published rho^2 halo f_ml, in every pixel
    BA.main(["--fit-dir", str(a.fit_dir), "--out", str(base), "--mock-type", "spj_baseline_fig6"])
    cube = fits.getdata(base).astype(np.float64)
    # 2. the rho^2.5 coefficient fitted at 2.6 GeV in the |b| >= 1 disk-cut run (k01), the V1 normalisation
    z = np.load(a.norm_run / f"mcmc_results_k{MOCK_BIN:02d}.npz", allow_pickle=True)
    labels = [str(x) for x in z["labels"]]
    i25 = labels.index(HALO25)
    f_ml, f_p50 = float(z["f_ml"][i25]), float(z["f_p50"][i25])
    E_ref = float(z["Ectr_mev"]) / 1e3
    Ectr = np.array([float(np.load(a.fit_dir / f"mcmc_results_k{k:02d}.npz", allow_pickle=True)["Ectr_mev"]) / 1e3
                     for k in range(N_BINS)])
    N, a_coef = inner_truth(Ectr, f_ml, E_ref)
    T = fits.getdata(a.templates_dir / f"mu_{HALO25}_counts.fits").astype(np.float64)
    for k in range(N_BINS):
        cube[k] += a_coef[k] * T[k]
    with fits.open(base) as h:
        hdr = h[0].header.copy()
        extra = [x.copy() for x in h[1:]]
    nneg_base = int(hdr.get("NNEGCLIP", 0))          # pixels clipped to zero by build_asimov_mock.py before the injection
    nneg = int(np.sum(cube < 0))
    hdr["MOCKTYPE"] = "spj_asimov_b0"
    hdr["SPJALPHA"], hdr["SPJECGEV"] = MOCK_ALPHA, MOCK_EC
    hdr["NNEGCLIP"] = nneg_base + nneg
    cube = np.clip(cube, 0.0, None)
    fits.HDUList([fits.PrimaryHDU(cube.astype(np.float32), header=hdr), *extra]).writeto(out, overwrite=True)
    # 3. the truth the V1 gate compares with: injected inner spectrum and the published rho^2 halo f_ml per bin
    h_true = []
    for k in range(N_BINS):
        zk = np.load(a.fit_dir / f"mcmc_results_k{k:02d}.npz", allow_pickle=True)
        lk = [str(x) for x in zk["labels"]]
        h_true.append(float(zk["f_ml"][lk.index(HALO2)]))
    truth = dict(schema="spj_v1_truth/1", mock=str(MOCK_REL), mock_md5=_md5(out), commit=_commit(),
                 alpha=MOCK_ALPHA, Ec_GeV=MOCK_EC, N_pole_e2dnde=N, N_over_iso=N / ISO,
                 normalised_at=dict(bin=MOCK_BIN, E_GeV=E_ref, f_ml=f_ml, f_p50=f_p50, run=str(a.norm_run),
                                    note="f_ml used, the same convention as the halo (build_asimov_mock.py)"),
                 E_GeV=Ectr, a_true_coeff=a_coef, a_true_e2dnde=a_coef * ISO, h_true_coeff=h_true,
                 h_true_e2dnde=np.array(h_true) * ISO, halo_source=str(a.fit_dir), negative_pixels_clipped_by_baseline_builder=nneg_base, negative_pixels_clipped_after_injection=nneg,
                 iso_target_e2=ISO)
    (HERE / "V1_truth.json").write_text(json.dumps(_clean(truth), indent=1) + "\n")
    print(f"mock -> {out} (md5 {truth['mock_md5']}), negative pixel-bins clipped: {nneg_base} by the baseline builder, {nneg} after the injection")
    print(f"inner: N = {N:.4e} MeV cm-2 s-1 sr-1, a(2.6 GeV) = {f_ml:.5f} x iso, alpha {MOCK_ALPHA}, Ec {MOCK_EC} GeV")
    if a.copy_to_stage:
        dst = a.root / MOCK_REL
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(out.read_bytes())
        print(f"copied to the staging mirror: {dst} (md5 {_md5(dst)})")
    return 0


# =============================================================================== likelihood surfaces

class Surface:
    """Per-bin likelihood surface from posterior samples, physical units [MeV cm^-2 s^-1 sr^-1] (flat priors, so the
    posterior is the likelihood). d = 2 for (a, h) from the dual chains, d = 1 for h alone (the rho^2-only chains).
    Log likelihoods are relative to the surface's own maximum. Methods: 'gauss' (mean and covariance) and 'kde'.

    The 'kde' likelihood (fix of 16 Nov 2026, the working notes (not distributed) sec. 37). A KDE carries information only where there are
    samples. Beyond the sample cloud it falls as the tails of a few narrow kernels, and off its grid it used to return a
    constant floor of -60, so a point 10 sigma away scored the same as one 30 sigma away. In whitened coordinates
    w = L^-1 (x - mean) (L the Cholesky factor of the sample covariance, r = |w| the Mahalanobis radius), the 'kde'
    log likelihood is now
        r <= KDE_MATCH_R:  K(x), the KDE interpolated on its grid (unchanged)
        r >  KDE_MATCH_R:  max(K(x), C(x)),  C(x) = K(x_b) - (r^2 - KDE_MATCH_R^2) / 2,  x_b = mean + L w R / r
    where K = -inf off the grid. C is the Gaussian surface continued outwards from the KDE value on the anchor
    ellipse r = KDE_MATCH_R along the same ray, so the likelihood is continuous, finite everywhere and strictly
    decreasing along every ray once off the grid. The KDE is kept wherever it lies above the Gaussian continuation
    (real heavy tails survive) and is replaced where it falls below it (beyond the sample support, or across a prior
    edge). No floor remains. The profile over h at fixed a is the numerical maximum of this same function, so prof()
    and kde() agree."""

    KDE_MAX_SAMPLES = {1: 100000, 2: 30000}      # all samples in 1D, a 30000 subsample in 2D (cost)
    KDE_NGRID = 121
    KDE_SPAN = 6.0
    KDE_LOG_CLIP = 1e-300                        # density clip before the log (finite, about -690), not a floor in use
    # Anchor radius of the Gaussian continuation. Within r = 3 every b0 and b5 dual surface has its KDE within about
    # 0.5 of the Gaussian in every sampled direction (except at prior edges), and about 330 of the 30000 KDE samples
    # lie beyond it, so the KDE is well sampled on the anchor ellipse. Beyond r of about 4.3 to 5.9 there are no samples.
    KDE_MATCH_R = 3.0
    N_THETA = 2880                               # anchor values tabulated in angle (2D), linear periodic interpolation
    PROF_W1 = np.linspace(-8.0, 8.0, 1601)       # whitened h offsets (conditional sd units) searched by prof()
    PROF_TAB_W0 = np.linspace(-8.0, 8.0, 1601)   # whitened a at which the profile is tabulated, computed directly beyond

    def __init__(self, samples, k: int = -1, E_GeV: float = np.nan, names=("a", "h"), meta=None, seed: int = 20261113):
        s = np.atleast_2d(np.asarray(samples, float))
        if s.shape[0] < s.shape[1]:
            s = s.T
        self.samples, self.k, self.E, self.names, self.meta = s, int(k), float(E_GeV), tuple(names), dict(meta or {})
        self.d = s.shape[1]
        self.mean = s.mean(axis=0)
        self.cov = np.atleast_2d(np.cov(s, rowvar=False))
        self.std = np.sqrt(np.diag(self.cov))
        self.prec = np.linalg.inv(self.cov)
        self.chol = np.linalg.cholesky(self.cov)                       # x = mean + chol @ w, a first
        self.chol_inv = np.linalg.inv(self.chol)
        self.seed = seed
        self._grid = None
        self._prof_tab = None

    # --- Gaussian
    def gauss(self, x):
        x = np.asarray(x, float)
        dx = x - self.mean
        return -0.5 * np.einsum("...i,ij,...j->...", dx, self.prec, dx)

    # --- KDE on a grid, interpolated
    def _build_kde(self):
        from scipy.stats import gaussian_kde
        rng = np.random.default_rng(self.seed)
        s = self.samples
        cap = self.KDE_MAX_SAMPLES[self.d]
        if s.shape[0] > cap:
            s = s[rng.choice(s.shape[0], cap, replace=False)]
        kde = gaussian_kde(s.T)
        axes = [np.linspace(self.mean[i] - self.KDE_SPAN * self.std[i], self.mean[i] + self.KDE_SPAN * self.std[i],
                            self.KDE_NGRID) for i in range(self.d)]
        mesh = np.meshgrid(*axes, indexing="ij")
        pts = np.stack([m.ravel() for m in mesh])
        with np.errstate(divide="ignore"):
            lp = np.log(np.maximum(kde(pts), self.KDE_LOG_CLIP)).reshape(mesh[0].shape)
        lp = lp - lp.max()
        self._grid = (axes, lp)
        self._lo = np.array([ax[0] for ax in axes])
        self._hi = np.array([ax[-1] for ax in axes])
        if self.d == 2:
            from scipy.interpolate import RegularGridInterpolator
            self._rgi = RegularGridInterpolator(tuple(axes), lp, bounds_error=False, fill_value=-np.inf)
            th = np.linspace(-np.pi, np.pi, self.N_THETA + 1)              # closed: th[0] and th[-1] are the same ray
            u = np.stack([np.cos(th), np.sin(th)], axis=-1)
            self._theta = th
            self._anchor = self._kde_grid(self.mean + self.KDE_MATCH_R * u @ self.chol.T)
            self._anchor[-1] = self._anchor[0]
        else:
            R = self.KDE_MATCH_R * self.std[0]
            self._anchor = self._kde_grid(np.array([[self.mean[0] - R], [self.mean[0] + R]]))  # (minus side, plus side)
        if not np.all(np.isfinite(self._anchor)):
            raise RuntimeError(f"bin {self.k}: KDE anchor ellipse at r = {self.KDE_MATCH_R} is not finite")

    def _kde_grid(self, x):
        """The KDE on its grid, -inf off the grid (no floor). x has shape (..., d)."""
        axes, lp = self._grid
        x = np.asarray(x, float)
        if self.d == 1:
            return np.interp(x[..., 0], axes[0], lp, left=-np.inf, right=-np.inf)
        flat = x.reshape(-1, 2)
        out = np.full(flat.shape[0], -np.inf)
        on = np.all((flat >= self._lo) & (flat <= self._hi), axis=1)
        if np.any(on):
            out[on] = self._rgi(flat[on])
        return out.reshape(x.shape[:-1])

    def _continuation(self, x):
        """(Gaussian continuation C(x) anchored on r = KDE_MATCH_R, Mahalanobis radius r). x has shape (..., d)."""
        w = (np.asarray(x, float) - self.mean) @ self.chol_inv.T
        r2 = np.sum(w * w, axis=-1)
        R = self.KDE_MATCH_R
        if self.d == 1:
            c = np.where(w[..., 0] < 0, self._anchor[0], self._anchor[1])
        else:
            c = np.interp(np.arctan2(w[..., 1], w[..., 0]), self._theta, self._anchor)
        return c - 0.5 * (r2 - R * R), np.sqrt(r2)

    def kde(self, x):
        """KDE log likelihood with the Gaussian continuation beyond the anchor ellipse (class docstring)."""
        if self._grid is None:
            self._build_kde()
        x = np.asarray(x, float)
        k = self._kde_grid(x)
        c, r = self._continuation(x)
        return np.where(r <= self.KDE_MATCH_R, k, np.maximum(k, c))

    def kde_source(self, x) -> str:
        """Which branch kde() takes at the point x: 'kde' (the KDE itself) or 'continuation' (the Gaussian continuation).
        For the record only."""
        if self._grid is None:
            self._build_kde()
        x = np.asarray(x, float)
        k = float(np.squeeze(self._kde_grid(x)))
        c, r = self._continuation(x)
        return "kde" if (float(np.squeeze(r)) <= self.KDE_MATCH_R or k >= float(np.squeeze(c))) else "continuation"

    def lnl(self, method: str, x):
        return self.gauss(x) if method == "gauss" else self.kde(x)

    # --- profile over h at fixed a (d = 2)
    def _prof_direct(self, w0):
        """Max over the whitened h offset w1 (grid PROF_W1, step 0.01) of kde() at whitened a = w0. Returns (lnL, h*)."""
        w0 = np.atleast_1d(np.asarray(w0, float))
        W1 = self.PROF_W1
        L = self.chol
        x = np.empty((w0.size, W1.size, 2))
        x[..., 0] = self.mean[0] + L[0, 0] * w0[:, None]
        x[..., 1] = self.mean[1] + L[1, 0] * w0[:, None] + L[1, 1] * W1[None, :]
        f = self.kde(x)
        i = np.argmax(f, axis=1)
        rows = np.arange(w0.size)
        return f[rows, i], x[rows, i, 1]

    def prof(self, method: str, a):
        """(max over h of lnL(a, h), the maximising h) for scalar or array a."""
        a = np.asarray(a, float)
        if method == "gauss":
            s_aa, s_ah = self.cov[0, 0], self.cov[0, 1]
            return -0.5 * (a - self.mean[0]) ** 2 / s_aa, self.mean[1] + s_ah / s_aa * (a - self.mean[0])
        if self._grid is None:
            self._build_kde()
        if self._prof_tab is None:
            pt, ht = [], []
            for chunk in np.array_split(self.PROF_TAB_W0, 16):
                p_, h_ = self._prof_direct(chunk)
                pt.append(p_)
                ht.append(h_)
            self._prof_tab = (np.concatenate(pt), np.concatenate(ht))
        w0 = np.atleast_1d((a - self.mean[0]) / self.chol[0, 0])
        T = self.PROF_TAB_W0
        pa = np.interp(w0, T, self._prof_tab[0])
        hs = np.interp(w0, T, self._prof_tab[1])
        out = (w0 < T[0]) | (w0 > T[-1])
        if np.any(out):                                  # beyond the table (off the KDE grid): computed directly
            pa[out], hs[out] = self._prof_direct(w0[out])
        if a.ndim == 0:
            return pa[0], hs[0]
        return pa.reshape(a.shape), hs.reshape(a.shape)

    def describe(self) -> dict:
        d = dict(k=self.k, E_GeV=self.E, mean=self.mean, std=self.std, n_samples=int(self.samples.shape[0]),
                 mean_over_std=self.mean / self.std, kde_match_radius=self.KDE_MATCH_R)
        if self.d == 2:
            d["corr_ah"] = float(self.cov[0, 1] / (self.std[0] * self.std[1]))
        d.update(self.meta)
        return d


def _bin_arrays(z, labels_wanted, iso_override=None):
    """(chain[:, :, cols], logprob, iso, E_GeV) from one mcmc_results npz, columns in the order of labels_wanted."""
    labels = [str(x) for x in np.atleast_1d(z["labels"]).tolist()]
    cols = [labels.index(l) for l in labels_wanted]
    iso = float(np.atleast_1d(z["iso_target_e2"]).flat[0]) if "iso_target_e2" in z.files else ISO
    if not np.isfinite(iso) or iso <= 0:
        iso = ISO
    return np.asarray(z["chain"], float)[:, :, cols], np.asarray(z["logprob"], float), iso, float(z["Ectr_mev"]) / 1e3


def load_surfaces(run_dir: Path, labels_wanted, bins=range(N_BINS), strict=True, log_n_tau=None):
    """Surfaces from the chains of one run, with the burn-in and flattening of systematics/posterior_covariance.py
    (detect_burnin on the logprob trace, then corr_from_chain). Returns (surfaces, diagnostics)."""
    import posterior_covariance as PC
    out, diag = [None] * N_BINS, {}
    for k in bins:
        p = Path(run_dir) / f"mcmc_results_k{k:02d}.npz"
        if not p.exists():
            if strict:
                raise FileNotFoundError(f"{p} missing")
            continue
        z = np.load(p, allow_pickle=True)
        chain, lp, iso, E = _bin_arrays(z, labels_wanted)
        n_discard, bdiag = PC.detect_burnin(lp)
        # corr_from_chain needs at least two columns, so a single column is passed twice (the flattening is the same)
        _, cov, means, stds, n = PC.corr_from_chain(chain if chain.shape[-1] > 1 else np.repeat(chain, 2, axis=-1), n_discard)
        flat = chain[n_discard:].reshape(-1, chain.shape[-1]) * iso
        names = ("a", "h") if len(labels_wanted) == 2 else ("h",)
        meta = dict(n_discard=int(n_discard), n_steps=int(chain.shape[0]), iso_target_e2=iso, source=str(p),
                    md5=_md5(p), loglike_ml=float(z["loglike_ml"]) if "loglike_ml" in z.files else None,
                    f_p50=[float(np.atleast_1d(z["f_p50"])[list(map(str, np.atleast_1d(z["labels"]))).index(l)])
                           for l in labels_wanted],
                    n_tau=(log_n_tau or {}).get(k, (None, ""))[0], burnin=bdiag)
        out[k] = Surface(flat, k, E, names, meta)
        diag[k] = dict(n=int(n))
    return out, diag


# =============================================================================== Stage 2 fitting

def _lbfgs(fun, x0, bounds):
    from scipy.optimize import minimize
    r = minimize(fun, x0, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=400, ftol=1e-12, gtol=1e-9))
    return r.x, float(r.fun)


class Joint:
    """The joint likelihood over the bins of one ROI. surfs: Surface per bin (None = bin not used). methods: 'gauss'
    or 'kde' per bin. Parameters of the inner pulsar-like component theta = (u, alpha, ln E_c), N = u * U0 * ISO."""

    BOUNDS_M1 = [(0.0, 400.0), (-2.0, 4.0), (np.log(0.3), np.log(1.0e4))]

    def __init__(self, surfs, methods=None):
        self.surfs = list(surfs)
        self.idx = [k for k, s in enumerate(self.surfs) if s is not None]
        self.methods = {k: "gauss" for k in self.idx} if methods is None else dict(methods)
        self.E = np.array([self.surfs[k].E for k in self.idx])
        self.nb = len(self.idx)
        self.d = self.surfs[self.idx[0]].d
        self._prep()

    def _prep(self):
        """Vectorised Gaussian bins, KDE bins looped (speed: the M2 scan evaluates this about 1e5 times)."""
        self._g = [j for j, k in enumerate(self.idx) if self.methods[k] == "gauss"]
        self._kd = [j for j, k in enumerate(self.idx) if self.methods[k] == "kde"]
        sg = [self.surfs[self.idx[j]] for j in self._g]
        self._mu = np.array([s.mean for s in sg]).reshape(len(sg), self.d)
        self._prec = np.array([s.prec for s in sg]).reshape(len(sg), self.d, self.d)
        self._cov = np.array([s.cov for s in sg]).reshape(len(sg), self.d, self.d)

    def set_methods(self, m: dict):
        self.methods = dict(m)
        self._prep()

    def lnl_bins(self, a, h):
        """lnL per bin (relative to each bin's peak) at the pairs (a_j, h_j); h only for one-dimensional surfaces."""
        a, h = np.asarray(a, float), np.asarray(h, float)
        out = np.empty(self.nb)
        g = self._g
        if g:
            P, mu = self._prec, self._mu
            if self.d == 2:
                da, dh = a[g] - mu[:, 0], h[g] - mu[:, 1]
                out[g] = -0.5 * (P[:, 0, 0] * da * da + 2 * P[:, 0, 1] * da * dh + P[:, 1, 1] * dh * dh)
            else:
                out[g] = -0.5 * P[:, 0, 0] * (h[g] - mu[:, 0]) ** 2
        for j in self._kd:
            x = np.array([a[j], h[j]]) if self.d == 2 else np.array([h[j]])
            out[j] = float(self.surfs[self.idx[j]].kde(x))
        return out

    # --- pieces
    def a_of(self, theta):
        u, al, lnEc = theta
        return pulsar_e2dnde(self.E, u * U0 * ISO, al, np.exp(lnEc))

    def per_bin_m1(self, theta):
        a = self.a_of(theta)
        ll, hs = np.empty(self.nb), np.empty(self.nb)
        g = self._g
        if g:
            c, mu = self._cov, self._mu
            ll[g] = -0.5 * (a[g] - mu[:, 0]) ** 2 / c[:, 0, 0]
            hs[g] = mu[:, 1] + c[:, 0, 1] / c[:, 0, 0] * (a[g] - mu[:, 0])
        for j in self._kd:
            ll[j], hs[j] = self.surfs[self.idx[j]].prof("kde", a[j])
        return ll, hs, a

    def lnl_m1(self, theta) -> float:
        return float(self.per_bin_m1(theta)[0].sum())

    # --- M0 and the reference
    def fit_m0(self) -> dict:
        ll, hs = np.empty(self.nb), np.empty(self.nb)
        for j, k in enumerate(self.idx):
            ll[j], hs[j] = self.surfs[k].prof(self.methods[k], 0.0)
        return dict(lnl=float(ll.sum()), per_bin_lnl=ll, h_e2dnde=hs, n_params=self.nb)

    def reference(self) -> dict:
        return dict(lnl=0.0, per_bin_lnl=np.zeros(self.nb), n_params=2 * self.nb)

    # --- M1
    def starts(self):
        out = []
        for al in (-0.5, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            for Ec in (0.5, 1.0, 2.5, 6.0, 20.0, 100.0, 1000.0):
                shape = pulsar_e2dnde(self.E, 1.0, al, Ec)
                mu = np.array([self.surfs[k].mean[0] for k in self.idx])
                var = np.array([self.surfs[k].cov[0, 0] for k in self.idx])
                u = max(float(np.sum(mu * shape / var) / np.sum(shape ** 2 / var)) / (U0 * ISO), 1e-3)
                out.append((min(u, 300.0), al, np.log(Ec)))
        return out

    def fit_m1(self, multistart=True) -> dict:
        best = None
        for s in (self.starts() if multistart else [(1.0, 1.0, np.log(2.5))]):
            x, f = _lbfgs(lambda t: -self.lnl_m1(t), np.array(s), self.BOUNDS_M1)
            if best is None or f < best[1] - 1e-9:
                best = (x, f)
        theta, nll = best
        ll, hs, a = self.per_bin_m1(theta)
        return dict(theta=theta, lnl=-nll, per_bin_lnl=ll, h_e2dnde=hs, a_e2dnde=a, n_params=self.nb + 3,
                    N_e2dnde=float(theta[0] * U0 * ISO), alpha=float(theta[1]), Ec_GeV=float(np.exp(theta[2])))

    def x_star(self, a, h) -> dict:
        return {k: np.array([a[j], h[j]]) for j, k in enumerate(self.idx)}

    # --- profile errors (Delta chi^2 = 1, i.e. Delta lnL = 0.5)
    def _profile_param(self, ip: int, best: dict, scale_ln=False) -> dict:
        th = best["theta"]
        lo, hi = self.BOUNDS_M1[ip]
        others = [i for i in range(3) if i != ip]

        def nll_at(x):
            def f(t2):
                t = np.array(th, float)
                t[ip] = x
                t[others] = t2
                return -self.lnl_m1(t)
            xx, ff = _lbfgs(f, th[others], [self.BOUNDS_M1[i] for i in others])
            return ff

        return _crossing(nll_at, th[ip], -best["lnl"], lo, hi)

    def errors_m1(self, best: dict) -> dict:
        u = self._profile_param(0, best)
        al = self._profile_param(1, best)
        lnec = self._profile_param(2, best)
        Ec = np.exp(best["theta"][2])
        return dict(N=dict(lo=u["lo"] * U0 * ISO if u["lo"] is not None else None,
                           hi=u["hi"] * U0 * ISO if u["hi"] is not None else None,
                           at_lower_limit=u["at_lower"], at_upper_limit=u["at_upper"]),
                    alpha=dict(lo=al["lo"], hi=al["hi"], at_lower_limit=al["at_lower"], at_upper_limit=al["at_upper"]),
                    Ec_GeV=dict(lo=Ec * (1 - np.exp(-lnec["lo"])) if lnec["lo"] is not None else None,
                                hi=Ec * (np.exp(lnec["hi"]) - 1) if lnec["hi"] is not None else None,
                                at_lower_limit=lnec["at_lower"], at_upper_limit=lnec["at_upper"]))

    def halo_bin_error(self, best: dict, j: int) -> dict:
        """Profile error of h_k in M1: the other h_j are profiled analytically, the inner parameters re-minimised."""
        th, k = best["theta"], self.idx[j]
        s, m = self.surfs[k], self.methods[k]
        hk = best["h_e2dnde"][j]
        sd = float(s.std[1])

        def nll_at(h):
            def f(t):
                ll, _, a = self.per_bin_m1(t)
                return -(ll.sum() - ll[j] + float(s.lnl(m, np.array([a[j], h]))))
            return _lbfgs(f, th, self.BOUNDS_M1)[1]

        return _crossing(nll_at, hk, -best["lnl"], hk - 8 * sd, hk + 8 * sd, step0=sd)

    # --- M2: inner pulsar-like plus a b-bbar halo
    def lnl_m2(self, p, t_bb):
        """p = (u, alpha, ln E_c, n_h) with n_h = sigma v / 1e-25, t_bb the pole b-bbar E^2 dN/dE at sigma v = 1e-25."""
        return float(self.lnl_bins(self.a_of(p[:3]), p[3] * t_bb).sum())

    def lnl_halo_only(self, n_h, t_bb, inner=None):
        a = np.zeros(self.nb) if inner is None else self.a_of(inner)
        return float(self.lnl_bins(a, n_h * t_bb).sum())

    M2_MAX_SWEEPS = 6           # neighbour warm-start sweep pairs (up then down), stopped early once nothing improves
    M2_IMPROVE_TOL = 1e-7       # a warm start counts as an improvement only if it lowers -lnL by more than this

    def fit_m2(self, masses=None, m1=None, inner_off=False) -> dict:
        """Scan the published mass grid. inner_off=True is the halo-only b-bbar fit (n_h only).

        With the inner component on, each mass is fitted (fix of 16 Nov 2026, the working notes (not distributed) sec. 37b) from the 49 M1 grid
        starts (Joint.starts), the M1 best fit and two fixed starts, then re-fitted from the solutions of its two
        neighbouring masses in sweeps up and down the grid until no warm start improves any mass by more than
        M2_IMPROVE_TOL. The four-parameter fit is multimodal (inner and halo trade off), and three starts per mass
        left some masses in local minima, which made the mass profile jagged. The grid, model and bounds are unchanged.
        Returns in addition the per-mass solutions, the number of sweeps and whether the scan converged."""
        masses = mass_grid() if masses is None else np.asarray(masses, float)
        nm = masses.size
        nll = np.full(nm, np.inf)
        sol = [None] * nm
        th0 = None if m1 is None else np.array(m1["theta"], float)
        mu_h = np.array([self.surfs[k].mean[-1] for k in self.idx])
        var_h = np.array([self.surfs[k].cov[-1, -1] for k in self.idx])
        T, B = [], []
        for i, m in enumerate(masses):
            t = bb_pole_e2dnde(self.E, m)
            n0 = max(float(np.sum(mu_h * t / var_h) / np.sum(t ** 2 / var_h)), 1e-6)
            T.append(t)
            if inner_off:
                from scipy.optimize import minimize_scalar
                f = lambda n: -self.lnl_halo_only(n, t)
                r = minimize_scalar(f, bounds=(0.0, 50.0 * n0 + 1.0), method="bounded", options=dict(xatol=1e-10))
                nll[i], sol[i] = float(r.fun), dict(n_h=float(r.x))
                continue
            bounds = self.BOUNDS_M1 + [(0.0, 50.0 * n0 + 1.0)]
            B.append(bounds)
            starts = [np.r_[th0, n0]] if th0 is not None else []
            starts += [np.array([0.01, 1.0, np.log(2.5), n0]), np.array([1.0, 1.5, np.log(10.0), n0])]
            starts += [np.r_[s, n0] for s in self.starts()]
            for s0 in starts:
                x, f = self._fit_m2_at(t, bounds, s0)
                if f < nll[i]:
                    nll[i], sol[i] = f, x
        sweeps, converged = 0, True
        if not inner_off and nm > 1:
            converged = False
            for sweeps in range(1, self.M2_MAX_SWEEPS + 1):
                changed = False
                for order in (range(nm), range(nm - 1, -1, -1)):
                    for i in order:
                        for j in (i - 1, i + 1):
                            if 0 <= j < nm:
                                x, f = self._fit_m2_at(T[i], B[i], sol[j])
                                if f < nll[i] - self.M2_IMPROVE_TOL:
                                    nll[i], sol[i], changed = f, x, True
                if not changed:
                    converged = True
                    break
        if not inner_off:
            sol = [dict(theta=s[:3], n_h=float(s[3])) for s in sol]
        ib = int(np.argmin(nll))
        ok = nll <= nll[ib] + 0.5
        out = dict(masses=masses, nll=nll, i_best=ib, m_GeV=float(masses[ib]), lnl=-float(nll[ib]), sol=sol[ib],
                   sigmav=float(sol[ib]["n_h"] * 1e-25), m_1sigma_grid=[float(masses[ok].min()), float(masses[ok].max())],
                   at_grid_edge=bool(ib in (0, nm - 1)), n_ok=int(ok.sum()), sweeps=sweeps, converged=converged,
                   sols=sol)
        if not inner_off:
            th, nb = sol[ib]["theta"], B[ib]
            vals = list(th) + [sol[ib]["n_h"]]
            out["at_bound"] = {name: dict(value=float(v), lower=bool(abs(v - lo) <= 1e-6 * max(1.0, abs(lo))),
                                          upper=bool(abs(v - hi) <= 1e-6 * max(1.0, abs(hi))), bounds=[lo, hi])
                               for name, v, (lo, hi) in zip(("u", "alpha", "lnEc", "n_h"), vals, nb)}
        return out

    def _fit_m2_at(self, t_bb, bounds, s0):
        """One L-BFGS-B fit of M2 at a fixed mass from the start s0 (clipped into the bounds)."""
        lo = np.array([b[0] for b in bounds])
        hi = np.array([b[1] for b in bounds])
        x0 = np.clip(np.asarray(s0, float), lo, hi)
        return _lbfgs(lambda p: -self.lnl_m2(p, t_bb), x0, bounds)


def _crossing(nll_at, x_best, nll_best, lo, hi, step0=None, thresh=0.5) -> dict:
    """Both Delta(-lnL) = thresh crossings of a profile. Returns distances below and above the best value, None where
    the crossing is beyond the allowed range (at_lower / at_upper flag it)."""
    from scipy.optimize import brentq
    out = dict(lo=None, hi=None, at_lower=False, at_upper=False)
    step = step0 if step0 else max(abs(x_best) * 0.05, 0.05)

    def side(sign, bound):
        x, s = x_best, step
        for _ in range(24):
            xn = x_best + sign * s
            if (sign < 0 and xn <= bound) or (sign > 0 and xn >= bound):
                xn = bound
                if nll_at(xn) - nll_best < thresh:
                    return None, True
            if nll_at(xn) - nll_best >= thresh:
                a, b = (xn, x) if sign < 0 else (x, xn)
                r = brentq(lambda y: nll_at(y) - nll_best - thresh, a, b, xtol=1e-6 * (abs(x_best) + 1), maxiter=60)
                return abs(r - x_best), False
            x, s = xn, s * 1.8
            if xn == bound:
                return None, True
        return None, True

    if x_best <= lo + 1e-9:
        out["at_lower"] = True
    else:
        out["lo"], out["at_lower"] = side(-1, lo)
    if x_best >= hi - 1e-9:
        out["at_upper"] = True
    else:
        out["hi"], out["at_upper"] = side(+1, hi)
    return out


# =============================================================================== acceptance check (SCOPE Sec. 3)

def decide_methods(surfs, fitter, tol=ACCEPT_TOL, max_iter=6):
    """Per bin: the Gaussian is used if it and the KDE agree within tol (in lnL, each relative to its own maximum) at
    the current joint best fit, else the KDE. Iterated to a fixed point. fitter(methods) -> {k: x_star} (the joint
    best-fit point of each bin). Returns (methods, record)."""
    idx = [k for k, s in enumerate(surfs) if s is not None]
    methods = {k: "gauss" for k in idx}
    hist, converged = [], False
    for it in range(max_iter):
        xs = fitter(methods)
        rec = {}
        new = {}
        for k in idx:
            dG, dK = float(np.squeeze(surfs[k].lnl("gauss", xs[k]))), float(np.squeeze(surfs[k].lnl("kde", xs[k])))
            rec[k] = dict(x_star=xs[k], lnl_gauss=dG, lnl_kde=dK, diff=dG - dK, accepted_gauss=abs(dG - dK) <= tol,
                          kde_branch=surfs[k].kde_source(xs[k]))
            new[k] = "gauss" if rec[k]["accepted_gauss"] else "kde"
        hist.append(dict(methods=dict(methods)))
        if new == methods:
            converged = True
            break
        methods = new
    return methods, dict(per_bin=rec, iterations=len(hist), converged=converged, tolerance=tol)


def fit_roi(surfs, do_m2=True) -> dict:
    """M0, M1, M2 and the reference for one ROI, with the Gaussian/KDE decision and profile errors."""
    J = Joint(surfs)

    def fitter(methods):
        J.set_methods(methods)
        b = J.fit_m1()
        return J.x_star(b["a_e2dnde"], b["h_e2dnde"])

    methods, acc = decide_methods(surfs, fitter)
    J.set_methods(methods)
    m1 = J.fit_m1()
    m0 = J.fit_m0()
    ref = J.reference()
    err = J.errors_m1(m1)
    halo_err = []
    for j in range(J.nb):
        halo_err.append(J.halo_bin_error(m1, j))
    band = [j for j, k in enumerate(J.idx) if k in BAND]
    # which branch of the 'kde' likelihood each KDE bin sits on at the M0 and M1 best fits (record only)
    branch = {}
    for j, k in enumerate(J.idx):
        if methods[k] == "kde" and J.surfs[k].d == 2:
            branch[str(k)] = dict(M0=J.surfs[k].kde_source(np.array([0.0, m0["h_e2dnde"][j]])),
                                  M1=J.surfs[k].kde_source(np.array([m1["a_e2dnde"][j], m1["h_e2dnde"][j]])))
    res = dict(bins=J.idx, E_GeV=J.E, methods={str(k): v for k, v in methods.items()}, acceptance=acc,
               kde_branch_at_best_fit=branch,
               M0=dict(lnl=m0["lnl"], n_params=m0["n_params"], h_e2dnde=m0["h_e2dnde"], per_bin_lnl=m0["per_bin_lnl"]),
               M1=dict(lnl=m1["lnl"], n_params=m1["n_params"], N_e2dnde=m1["N_e2dnde"], alpha=m1["alpha"],
                       Ec_GeV=m1["Ec_GeV"], errors=err, h_e2dnde=m1["h_e2dnde"], a_e2dnde=m1["a_e2dnde"],
                       h_errors=halo_err, per_bin_lnl=m1["per_bin_lnl"]),
               reference=dict(lnl=ref["lnl"], n_params=ref["n_params"]),
               two_dlnl_M1_over_M0=2.0 * (m1["lnl"] - m0["lnl"]),
               two_dlnl_ref_minus_M1=2.0 * (ref["lnl"] - m1["lnl"]),
               halo_band_ratio_M1_over_M0=(float(np.sum(m1["h_e2dnde"][band]) / np.sum(m0["h_e2dnde"][band]))
                                           if band and np.sum(m0["h_e2dnde"][band]) != 0 else None),
               band_bins=[J.idx[j] for j in band], caveat=CAVEAT)
    if do_m2:
        m2 = J.fit_m2(m1=m1)
        m0bb = J.fit_m2(inner_off=True)
        res["M2"] = dict(m_GeV=m2["m_GeV"], m_1sigma_grid=m2["m_1sigma_grid"], sigmav=m2["sigmav"], lnl=m2["lnl"],
                         N_e2dnde=float(m2["sol"]["theta"][0] * U0 * ISO), alpha=float(m2["sol"]["theta"][1]),
                         Ec_GeV=float(np.exp(m2["sol"]["theta"][2])), n_params=5, at_grid_edge=m2["at_grid_edge"],
                         error_convention="mass: grid profile, Delta chi^2 = 1. Other errors conditional on m, not run",
                         two_dlnl_M2_over_halo_only_bb=2.0 * (m2["lnl"] - m0bb["lnl"]),
                         at_bound=m2["at_bound"], scan_sweeps=m2["sweeps"], scan_converged=m2["converged"],
                         profile=dict(m_GeV=m2["masses"], two_dlnl=2.0 * (m2["nll"] - m2["nll"].min()),
                                      alpha=[s["theta"][1] for s in m2["sols"]],
                                      max_neighbour_jump=float(np.max(np.abs(np.diff(2.0 * m2["nll"]))))))
        res["M0_bb"] = dict(m_GeV=m0bb["m_GeV"], sigmav=m0bb["sigmav"], lnl=m0bb["lnl"], n_params=2,
                            m_1sigma_grid=m0bb["m_1sigma_grid"],
                            profile=dict(m_GeV=m0bb["masses"], two_dlnl=2.0 * (m0bb["nll"] - m0bb["nll"].min())))
        res["two_dlnl_M2_vs_M1_info_only"] = 2.0 * (m2["lnl"] - m1["lnl"])
    return res


# =============================================================================== chain handling for the real subcommands

def runs_dir(run: str) -> Path:
    return RP.CACHE / run


def stage1_n_tau(run: str) -> dict:
    import halo_spectrum as HS
    try:
        return HS.log_n_tau(run)
    except Exception:
        return {}


def build_roi_surfaces(roi: str, mock: bool = False, strict=True):
    run = run_name(roi, "dual", mock)
    nt = stage1_n_tau(run)
    surfs, diag = load_surfaces(runs_dir(run), (HALO25, HALO2), strict=strict, log_n_tau=nt)
    return run, surfs, nt


def cmd_surfaces(a) -> int:
    for roi in a.rois:
        run, surfs, nt = build_roi_surfaces(roi, mock=a.mock)
        J = Joint(surfs)

        def fitter(methods, J=J):
            J.set_methods(methods)
            b = J.fit_m1()
            return J.x_star(b["a_e2dnde"], b["h_e2dnde"])
        methods, acc = decide_methods(surfs, fitter)
        rec = dict(run=run, roi=ROIS[roi]["text"], commit=_commit(), methods={str(k): v for k, v in methods.items()},
                   acceptance=acc, surfaces=[s.describe() for s in surfs if s is not None], caveat=CAVEAT,
                   n_tau_below_50=[k for k, v in nt.items() if v[0] is not None and v[0] < MIN_N_TAU])
        out = HERE / f"SURFACES_{'mock_' if a.mock else ''}{roi}.json"
        out.write_text(json.dumps(_clean(rec), indent=1) + "\n")
        print(f"{run}: methods {rec['methods']} -> {out}")
    return 0


def cmd_fit(a) -> int:
    for roi in a.rois:
        run, surfs, nt = build_roi_surfaces(roi, mock=a.mock)
        res = fit_roi(surfs, do_m2=not a.no_m2)
        res.update(run=run, roi=ROIS[roi]["text"], commit=_commit(), mock=a.mock,
                   n_tau={str(k): v[0] for k, v in nt.items()},
                   n_tau_below_50=[k for k, v in nt.items() if v[0] is not None and v[0] < MIN_N_TAU])
        out = HERE / f"FIT_{'mock_' if a.mock else ''}{roi}.json"
        out.write_text(json.dumps(_clean(res), indent=1) + "\n")
        print(f"{run} -> {out}")
    return 0


# =============================================================================== V2

def run_v2(run: str = "fig6", run_dir: Path | None = None, positive_only=True) -> dict:
    """V2: the b-bbar halo fit (H2) on the existing published pixelwise rho^2 chains, inner component off.
    The surfaces are 1D Gaussians of h_k from the chains (burn-in and flattening of posterior_covariance.py), with the
    Gaussian/KDE rule of Sec. 3. Bins with a non-positive posterior median are left out, as the published scan does."""
    import halo_spectrum as HS
    d = Path(run_dir) if run_dir else HS.run_dir(run)
    surfs, _ = load_surfaces(d, (HALO2,), strict=True)
    used = []
    for k, s in enumerate(surfs):
        if positive_only and not (s.meta["f_p50"][0] > 0):
            surfs[k] = None
        else:
            used.append(k)
    J = Joint(surfs)

    def fitter(methods):
        J.set_methods(methods)
        f = J.fit_m2(inner_off=True)
        t = bb_pole_e2dnde(J.E, f["m_GeV"])
        return {k: np.array([f["sol"]["n_h"] * t[j]]) for j, k in enumerate(J.idx)}

    methods, acc = decide_methods(surfs, fitter)
    J.set_methods(methods)
    f = J.fit_m2(inner_off=True)
    m, sv = f["m_GeV"], f["sigmav"]
    chi2 = -2.0 * f["lnl"]
    grid = mass_grid()
    i_t = int(np.argmin(np.abs(grid - V2_TARGET["m_GeV"])))           # the published best fit is a grid point (716.4824)
    dm_steps = abs(m - grid[i_t]) / GRID_STEP
    dm, dsv = abs(m - V2_TARGET["m_GeV"]), abs(sv / V2_TARGET["sigmav"] - 1.0)
    out = dict(schema="spj_v2/1", run=run, run_dir=str(d), commit=_commit(), bins_used=used,
               n_bins=len(used), ndof=len(used) - 1,
               methods={str(k): v for k, v in methods.items()}, acceptance=acc,
               result=dict(m_GeV=m, sigmav_cm3s=sv, chi2=chi2, chi2_nu=chi2 / max(len(used) - 1, 1),
                           m_1sigma_grid=f["m_1sigma_grid"], at_grid_edge=f["at_grid_edge"]),
               target=dict(**V2_TARGET, source="results/pppc_mass_scan/pixelwise_global_fig6/bb (published scan)"),
               criteria=dict(m_within_one_grid_step=dict(tol_GeV=V2_TOL_M, abs_diff_GeV=dm, diff_in_grid_steps=dm_steps,
                                                       published_grid_point_GeV=float(grid[i_t]),
                                                       ok=bool(dm_steps <= 1.0 + 1e-9),
                                                       note="the criterion is a distance in grid steps from the published "
                                                            "grid point 716.4824, so one step is allowed; the GeV difference "
                                                            "is against the rounded 716.48 and is not used"),
                             sigmav_within_5pc=dict(tol=V2_TOL_SV, rel_diff=dsv, ok=bool(dsv <= V2_TOL_SV))),
               convention=("1D Gaussian surface per bin from the chain mean and covariance after detect_burnin; "
                           "positive-median bins only (the published rule); halo = prompt b-bbar PPPC on the published "
                           "200-point linear mass grid, grid minimum"),
               caveat=CAVEAT)
    out["pass"] = bool(out["criteria"]["m_within_one_grid_step"]["ok"] and out["criteria"]["sigmav_within_5pc"]["ok"])
    out["marginal"] = bool(dm_steps > 1.0 - 1e-6)
    out["chain_md5"] = {str(k): surfs[k].meta["md5"] for k in used}
    # cross-check through the published-convention code of envelope/dm_fits.py (medians and percentile errors)
    try:
        import dm_fits as DF
        import halo_spectrum as HS2
        rec = HS2.load_run(run if run_dir is None else str(run_dir), "0-12")
        halo = DF.fit_arrays_from_rec(rec)
        b = DF.scan(halo, DF.MASSES, DF.dnde_for("bb"))
        out["cross_check_published_convention"] = dict(m_GeV=b["m"], sigmav_cm3s=b["sigmav"], chi2=b["chi2"],
                                                       note="dm_fits.scan on the stored percentiles, the published scan")
    except Exception as e:  # information only
        out["cross_check_published_convention"] = dict(error=repr(e))
    return out


def cmd_validate_v2(a) -> int:
    res = run_v2(a.run, a.run_dir)
    (HERE / "V2.json").write_text(json.dumps(_clean(res), indent=1) + "\n")
    r, c = res["result"], res["criteria"]
    print(f"V2 {'PASS' if res['pass'] else 'FAIL'}: m = {r['m_GeV']:.2f} GeV (target {V2_TARGET['m_GeV']}, diff "
          f"{c['m_within_one_grid_step']['abs_diff_GeV']:.2f}, tol {V2_TOL_M:.2f}), sigma v = {r['sigmav_cm3s']:.4e} "
          f"(target {V2_TARGET['sigmav']:.4e}, rel diff {c['sigmav_within_5pc']['rel_diff']:.4f}, tol {V2_TOL_SV})")
    print(f"chi2 = {r['chi2']:.2f} / {res['ndof']}, bins {res['bins_used']}, methods {res['methods']}")
    print("cross-check (published convention):", res["cross_check_published_convention"])
    return 0 if res["pass"] else 1


# =============================================================================== report: V1 and R1-R4

def pull(value, truth, err: dict):
    """(value - truth) / sigma, the error taken on the side of the truth. None if that error is undefined."""
    if err is None:
        return None
    s = err.get("lo") if truth < value else err.get("hi")
    return None if s in (None, 0) else float((value - truth) / s)


def evaluate_v1(fit: dict, truth: dict) -> dict:
    """V1: N_i, alpha, E_c and the halo coefficient in every bin recovered within 1 sigma (SCOPE Sec. 5)."""
    m1, err = fit["M1"], fit["M1"]["errors"]
    rows = {"N": (m1["N_e2dnde"], truth["N_pole_e2dnde"], err["N"]), "alpha": (m1["alpha"], truth["alpha"], err["alpha"]),
            "Ec_GeV": (m1["Ec_GeV"], truth["Ec_GeV"], err["Ec_GeV"])}
    params = {}
    for name, (v, t, e) in rows.items():
        p = pull(v, t, e)
        params[name] = dict(recovered=v, truth=t, err=e, pull=p, ok=bool(p is not None and abs(p) <= 1.0))
    halo = []
    for j, k in enumerate(fit["bins"]):
        v, t = m1["h_e2dnde"][j], truth["h_true_e2dnde"][k]
        p = pull(v, t, m1["h_errors"][j])
        halo.append(dict(k=k, E_GeV=fit["E_GeV"][j], recovered=v, truth=t, err=m1["h_errors"][j], pull=p,
                         ok=bool(p is not None and abs(p) <= 1.0)))
    ok = all(p["ok"] for p in params.values()) and all(h["ok"] for h in halo)
    return dict(schema="spj_v1/1", commit=_commit(), params=params, halo=halo, **{"pass": ok},
                n_bins=len(halo), caveat=CAVEAT)


def _combined_ok(v0, e0, v5, e5):
    """|v0 - v5| within the combined 1 sigma, each error taken on the side facing the other value."""
    if None in (v0, v5):
        return None
    s0 = (e0 or {}).get("hi" if v5 > v0 else "lo")
    s5 = (e5 or {}).get("hi" if v0 > v5 else "lo")
    if s0 is None or s5 is None:
        return None
    return bool(abs(v0 - v5) <= float(np.hypot(s0, s5)))


def evaluate_criteria(f0: dict, f5: dict) -> dict:
    """R1-R4 exactly as written in the scope note Sec. 4. f0, f5: fit_roi results at |b| >= 0 and |b| >= 5."""
    r1v = f0["two_dlnl_M1_over_M0"]
    R1 = dict(statistic="2 Delta lnL (M1 over M0), |b| >= 0, 3 extra parameters", value=r1v, threshold=R1_THRESHOLD,
              passed=bool(r1v >= R1_THRESHOLD),
              verdict="inner component wanted (diagnostic, not a significance)" if r1v >= R1_THRESHOLD else "not required")
    m0, m5 = f0["M1"], f5["M1"]
    a_ok = _combined_ok(m0["alpha"], m0["errors"]["alpha"], m5["alpha"], m5["errors"]["alpha"])
    e_ok = _combined_ok(m0["Ec_GeV"], m0["errors"]["Ec_GeV"], m5["Ec_GeV"], m5["errors"]["Ec_GeV"])
    R2 = dict(alpha=dict(b0=m0["alpha"], b5=m5["alpha"], ok=a_ok), Ec_GeV=dict(b0=m0["Ec_GeV"], b5=m5["Ec_GeV"], ok=e_ok),
              passed=(None if None in (a_ok, e_ok) else bool(a_ok and e_ok)),
              two_dlnl_M1_over_M0_b5=f5["two_dlnl_M1_over_M0"],
              note="errors on the side facing the other ROI's value, combined in quadrature")
    if R1["passed"] and R2["passed"] is False:
        R2["verdict"] = "R1 passes and R2 fails: the inner component is cut-dependent, not a stable second component"
    elif R1["passed"] and R2["passed"]:
        R2["verdict"] = "stable between |b| >= 0 and |b| >= 5"
    else:
        R2["verdict"] = "reported"
    R3 = {}
    for name, f in (("b0", f0), ("b5", f5)):
        rr = f["halo_band_ratio_M1_over_M0"]
        R3[name] = dict(ratio=rr, passed=(None if rr is None else bool(abs(rr - 1.0) <= R3_TOLERANCE + 1e-9)),
                        verdict=None if rr is None else ("halo unchanged within 10%" if abs(rr - 1) <= R3_TOLERANCE + 1e-9 else
                                                         "20 GeV halo amplitude reported as degenerate with the inner "
                                                         "component at this ROI"))
    R4 = {name: dict(two_dlnl_reference_minus_M1=f["two_dlnl_ref_minus_M1"], two_dlnl_reference_minus_M0=2 * (0 - f["M0"]["lnl"]),
                     n_extra_params_M1_vs_M0=3, note="the cost of the smooth spectrum, no threshold")
          for name, f in (("b0", f0), ("b5", f5))}
    return dict(R1=R1, R2=R2, R3=R3, R4=R4)


def cmd_report(a) -> int:
    v1_path, v2_path = HERE / "V1.json", HERE / "V2.json"
    status = dict(commit=_commit(), scope="the scope note (commit 6c7ff37)", caveat=CAVEAT)
    # V1 from the mock chains, once they exist
    fm, tr = HERE / "FIT_mock_b0.json", HERE / "V1_truth.json"
    if fm.exists() and tr.exists():
        v1 = evaluate_v1(json.loads(fm.read_text()), json.loads(tr.read_text()))
        v1_path.write_text(json.dumps(_clean(v1), indent=1) + "\n")
        print(f"V1 {'PASS' if v1['pass'] else 'FAIL'} -> {v1_path}")
    v1 = json.loads(v1_path.read_text()) if v1_path.exists() else None
    v2 = json.loads(v2_path.read_text()) if v2_path.exists() else None
    status["V1"] = None if v1 is None else dict(passed=v1["pass"])
    status["V2"] = None if v2 is None else dict(passed=v2["pass"])
    gates_ok = bool(v1 and v1["pass"] and v2 and v2["pass"])
    f0p, f5p = HERE / "FIT_b0.json", HERE / "FIT_b5.json"
    if not gates_ok:
        status["R1_R4"] = ("not evaluated: both validation gates must pass first (V1 "
                           f"{'missing' if v1 is None else v1['pass']}, V2 {'missing' if v2 is None else v2['pass']})")
    elif not (f0p.exists() and f5p.exists()):
        status["R1_R4"] = "not evaluated: FIT_b0.json and FIT_b5.json (python spectral_joint.py fit) are missing"
    else:
        f0, f5 = json.loads(f0p.read_text()), json.loads(f5p.read_text())
        status.update(evaluate_criteria(f0, f5))
        status["fits"] = dict(b0=dict(M1=f0["M1"], M2=f0.get("M2"), M0_bb=f0.get("M0_bb"), reference=f0["reference"],
                                      n_tau_below_50=f0.get("n_tau_below_50")),
                              b5=dict(M1=f5["M1"], M2=f5.get("M2"), M0_bb=f5.get("M0_bb"), reference=f5["reference"],
                                      n_tau_below_50=f5.get("n_tau_below_50")))
    (HERE / "SPECTRAL_JOINT.json").write_text(json.dumps(_clean(status), indent=1) + "\n")
    print(json.dumps({k: (v if not isinstance(v, dict) else "...") for k, v in status.items()}, indent=1, default=str))
    return 0


# =============================================================================== CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("configs")
    c.add_argument("--root", type=Path, default=STAGE, help="staging mirror (default $HALO_LOCAL_DATA/cluster_run_tree)")
    m = sub.add_parser("mock")
    m.add_argument("--root", type=Path, default=STAGE)
    m.add_argument("--fit-dir", type=Path, default=REAN / "mcmc" / "fit_results" / "pixelwise_mcmc" / "pixelwise_mcmc_results_fig6")
    m.add_argument("--norm-run", type=Path, default=REAN / "mcmc" / "pixelwise_diskcut" / "baseline_rho2_bcut1_rho2p5")
    m.add_argument("--templates-dir", type=Path, default=REPO / "fermi_data" / "totani" / "processed" / "templates")
    m.add_argument("--copy-to-stage", action="store_true")
    for name in ("surfaces", "fit"):
        s = sub.add_parser(name)
        s.add_argument("--rois", nargs="+", default=["b0", "b5"], choices=list(ROIS))
        s.add_argument("--mock", action="store_true", help="the V1 mock chains (b0 only)")
        if name == "fit":
            s.add_argument("--no-m2", action="store_true")
    v = sub.add_parser("validate-v2")
    v.add_argument("--run", default="fig6", help="run name (r2cache or the published pixelwise fits) or use --run-dir")
    v.add_argument("--run-dir", type=Path, default=None)
    sub.add_parser("report")
    a = ap.parse_args(argv)
    return {"configs": cmd_configs, "mock": cmd_mock, "surfaces": cmd_surfaces, "fit": cmd_fit,
            "validate-v2": cmd_validate_v2, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
