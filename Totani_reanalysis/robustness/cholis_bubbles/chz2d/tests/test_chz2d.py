"""Tests of the Stage C2D pipeline (chz2d.py) on synthetic products. No Fermi data needed.

Runs in a few minutes: the templates are built at nside 64 (production uses 1024/2048)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import chz2d as cz  # noqa: E402


# ----------------------------------------------------------------------------- pure functions

def test_edges_match_their_table_i_and_mask_table():
    import cholis_mask as cm
    assert cz.NBIN == 16
    assert np.allclose([r[0] for r in cm.TABLE_I] + [cm.TABLE_I[-1][1]], cz.EDGES_GEV)
    s = cz.sub_edges_gev()
    assert s.shape == (16, cz.N_SUB_E + 1)
    assert np.allclose(s[:, 0], cz.EDGES_GEV[:-1]) and np.allclose(s[:, -1], cz.EDGES_GEV[1:])
    assert np.allclose(np.diff(np.log(s), axis=1), np.log(s[:, -1:] / s[:, :1]) / cz.N_SUB_E)


def test_table_ix_shape():
    for c in ("flat", "inner", "cocoons"):
        assert len(cz.TABLE_IX[c]) == 16
    assert cz.TABLE_IX["flat"][12] == (11.92, 1.85, 1.65)          # the row Stage C3 used
    assert cz.TABLE_IX["cocoons"][13] == (1.63, 0.37, 0.35)


def test_beam_window_gaussian():
    sig = np.radians(0.5)
    th = np.linspace(0, 6.0, 6001)
    prof = np.exp(-0.5 * (np.radians(th) / sig) ** 2)
    bl = cz.beam_window(prof, th, 600)
    l = np.arange(601)
    assert np.allclose(bl, np.exp(-0.5 * l * (l + 1) * sig ** 2), atol=2e-4)


def test_choose_lmax_monotone_and_bounded():
    assert cz.choose_lmax(5.0, 1024) >= 64
    assert cz.choose_lmax(0.05, 1024) == 3 * 1024 - 1
    assert cz.choose_lmax(1.0, 2048) < cz.choose_lmax(0.2, 2048)


def test_shell_chord_against_ray_march():
    rng = np.random.default_rng(3)
    for name in ("loopI_dim", "loopI_bright"):
        p = cz.LOOP[name]
        l = rng.uniform(-180, 180, 40)
        b = np.degrees(np.arcsin(rng.uniform(-1, 1, 40)))
        got = cz.shell_chord(l, b, p["l"], p["b"], p["d"], p["rin"], p["rout"])
        c = cz.geometry_component  # noqa: F841
        lr, br, l0, b0 = map(np.radians, (l, b, p["l"], p["b"]))
        n = np.stack([np.cos(br) * np.cos(lr), np.cos(br) * np.sin(lr), np.sin(br)], -1)
        cen = p["d"] * np.array([np.cos(b0) * np.cos(l0), np.cos(b0) * np.sin(l0), np.sin(b0)])
        s = np.linspace(0, 400, 400001)[:, None, None]
        r = np.linalg.norm(s * n[None] - cen, axis=-1)
        want = ((r >= p["rin"]) & (r <= p["rout"])).sum(0) * (s[1, 0, 0] - s[0, 0, 0])
        assert np.allclose(got, want, atol=0.02), name
    # shell 1: the observer sits inside the outer sphere, so every direction has some path
    p = cz.LOOP["loopI_dim"]
    assert np.all(cz.shell_chord(l, b, p["l"], p["b"], p["d"], p["rin"], p["rout"]) > 0)


def test_hle_profile_symmetry_and_value():
    l = np.array([0.0, 30.0, -30.0, 0.0, 0.0])
    b = np.array([90.0, 0.0, 0.0, 30.0, -30.0])
    j = cz.hle_map(l, b)
    assert j[0] == pytest.approx(1.0, rel=1e-6)
    assert j[1] == pytest.approx(j[2]) and j[3] == pytest.approx(j[4]) and j[1] == pytest.approx(j[3], rel=1e-6)
    assert j[3] > 1.5      # brighter towards the centre
    # direct integral at psi = 30 deg
    s = np.linspace(0, 200, 400001)
    R = cz.HLE["r_sun"]
    r = np.sqrt(R ** 2 + s ** 2 - 2 * R * s * np.cos(np.radians(30)))
    r90 = np.sqrt(R ** 2 + s ** 2)
    from scipy.integrate import trapezoid  # np.trapezoid needs numpy >= 2; fermitools pins numpy < 2
    ratio = trapezoid(cz.gnfw_rho(r) ** 2, s) / trapezoid(cz.gnfw_rho(r90) ** 2, s)
    assert j[1] == pytest.approx(ratio, rel=2e-3)
    assert cz.gnfw_rho(cz.HLE["r_sun"]) == pytest.approx(0.4)


def test_iso_spectrum_reproduces_model_a_band_flux():
    import cholis_penalties as cp
    t = cp.load_tables()["isotropic"]
    f, _ = cz.spectrum_of("iso_modelA")
    for i in (0, 5, 12, len(t["I"]) - 1):
        lo, hi = t["emin"][i], t["emax"][i]
        assert cz.bin_photon_flux(f, lo, hi) == pytest.approx(t["I"][i], rel=1e-9)
    # in each of their bins the table covers, the penalty centre is exactly coefficient 1
    for k in range(cz.NBIN):
        m = cp.to_bin(t, cz.EDGES_GEV[k], cz.EDGES_GEV[k + 1])
        if m is not None:
            assert cz.bin_photon_flux(f, cz.EDGES_GEV[k], cz.EDGES_GEV[k + 1]) == pytest.approx(m[0], rel=1e-9)


def test_models_and_published_consistent():
    for key, p in cz.PUBLISHED.items():
        assert p["a"] in cz.MODELS and p["b"] in cz.MODELS, key
    assert set(cz.MODELS["m9_E_final_hle"]) - set(cz.MODELS["m8_E_final"]) == {"hle_g1"}
    assert set(cz.MODELS["m8_E_final"]) ^ set(cz.MODELS["m8_E_hle_coc"]) == {"hle_g1", "chz_inner_pub"}
    assert all(cz.FLAT_OF[m] in cz.MODELS[m] for m in cz.MODELS)


# ----------------------------------------------------------------------------- synthetic products

EXPO_E = np.geomspace(0.2, 1100.0, 12)          # GeV


def _ccube(path, counts=None):
    w_hdr = fits.Header()
    w_hdr["CTYPE1"], w_hdr["CTYPE2"] = "GLON-CAR", "GLAT-CAR"
    w_hdr["CRPIX1"] = w_hdr["CRPIX2"] = 600.5
    w_hdr["CRVAL1"] = w_hdr["CRVAL2"] = 0.0
    w_hdr["CDELT1"], w_hdr["CDELT2"] = -0.1, 0.1
    w_hdr["CUNIT1"] = w_hdr["CUNIT2"] = "deg"
    data = np.zeros((16, 1200, 1200), np.float32) if counts is None else counts.astype(np.float32)
    eb = fits.BinTableHDU.from_columns([
        fits.Column("CHANNEL", "J", array=np.arange(16)),
        fits.Column("E_MIN", "E", array=cz.EDGES_GEV[:-1] * 1e6),
        fits.Column("E_MAX", "E", array=cz.EDGES_GEV[1:] * 1e6)], name="EBOUNDS")
    fits.HDUList([fits.PrimaryHDU(data, header=w_hdr), eb]).writeto(path, overwrite=True)


def _expcube(path, value=1e11):
    h = fits.Header()
    h["CTYPE1"], h["CTYPE2"] = "GLON-CAR", "GLAT-CAR"
    h["CRPIX1"], h["CRPIX2"] = 720.5, 360.5
    h["CRVAL1"] = h["CRVAL2"] = 0.0
    h["CDELT1"], h["CDELT2"] = -0.25, 0.25
    cube = np.full((len(EXPO_E), 720, 1440), value, np.float32)
    en = fits.BinTableHDU.from_columns([fits.Column("Energy", "D", array=EXPO_E * 1e3)], name="ENERGIES")
    fits.HDUList([fits.PrimaryHDU(cube, header=h), en]).writeto(path, overwrite=True)


def _gtpsf(path, thetamax, ntheta):
    E = np.geomspace(0.2, 1100.0, 40)
    th = np.linspace(0, thetamax, ntheta)
    r68 = 0.8 * (E / 1.0) ** -0.8 + 0.08                 # deg, rough FRONT-like
    sig = np.radians(r68 / 1.51)
    psf = np.exp(-0.5 * (np.radians(th)[None] / sig[:, None]) ** 2) / (2 * np.pi * sig[:, None] ** 2)
    t1 = fits.BinTableHDU.from_columns([fits.Column("Energy", "D", array=E * 1e3),
                                        fits.Column("Exposure", "D", array=np.ones_like(E)),
                                        fits.Column("Psf", f"{ntheta}D", array=psf)], name="PSF")
    t2 = fits.BinTableHDU.from_columns([fits.Column("Theta", "D", array=th)], name="THETA")
    fits.HDUList([fits.PrimaryHDU(), t1, t2]).writeto(path, overwrite=True)


@pytest.fixture(scope="module")
def products(tmp_path_factory):
    r = tmp_path_factory.mktemp("chz2d")
    os.environ["CHZ2D_ROOT"] = str(r)
    P = cz.paths()
    P["products"].mkdir(parents=True)
    _ccube(P["ccube"])
    _expcube(P["expcube"])
    for p in P["psf"]:
        if "fine" in p.name:
            _gtpsf(p, 3.0, 601)
        else:
            _gtpsf(p, 30.0, 301)
    gdir = Path(os.environ.get("CHZ2D_TEST_GALPROP", "galprop_test"))
    P["galprop"] = gdir
    return P


def test_check_products(products):
    r = cz.check_products(products)
    assert r["problems"] == []
    assert 0.97 < r["psf_norm_range"][0] <= r["psf_norm_range"][1] < 1.03


def test_iso_template_counts_and_psf_conservation(products):
    side = cz.build_template("iso_modelA", products, nside=64, n_sub_pix=1, log=lambda *a: None)
    nopsf = fits.getdata(products["templates"] / "mu_iso_modelA_counts.fits")
    psf = fits.getdata(products["templates"] / "mu_iso_modelA_psf_counts.fits")
    g = cz.Grid(products["ccube"])
    om = g.omega()
    for k in (0, 7, 15):
        phi = side["bins"][k]["ref_photon_flux_per_unit"]
        want = phi * 1e11 * om                                  # uniform intensity x exposure x solid angle
        assert np.allclose(nopsf[k], want, rtol=2e-3), k
        assert np.allclose(psf[k], want, rtol=5e-3), k             # smoothing a constant changes nothing
        # sub-bin midpoint rule against the exact bin integral
        assert side["bins"][k]["counts_car_nopsf"] == pytest.approx(want.sum(), rel=2e-3)


def test_flat_template_edges_and_psf(products):
    side = cz.build_template("chz_flat_E", products, nside=256, n_sub_pix=3, log=lambda *a: None)
    nopsf = fits.getdata(products["templates"] / "mu_chz_flat_E_counts.fits")
    psf = fits.getdata(products["templates"] / "mu_chz_flat_E_psf_counts.fits")
    # PSF conserves the total (the support is far from the grid edge)
    for k in (0, 10, 15):
        assert psf[k].sum() == pytest.approx(nopsf[k].sum(), rel=2e-2)
    # low energy is smoother than high energy
    def edge_sharp(c):
        row = c[900]                                            # b = +30 deg
        return np.abs(np.diff(row)).max() / row.max()
    assert edge_sharp(psf[0]) < edge_sharp(psf[15])
    # ROI c mean of the spatial map is the fraction of ROI c inside the outline (0..1)
    assert 0.05 < side["bins"][0]["roi_c_mean_spatial"] < 0.5


def test_galprop_template_runs(products):
    if not (products["galprop"] / cz.GalpropComponent.FILES["ics_slz6r20"][0]).exists():
        pytest.skip("GALPROP ICS map not available")
    side = cz.build_template("ics_slz6r20", products, nside=64, n_sub_pix=1, log=lambda *a: None)
    c = [b["counts_car_nopsf"] for b in side["bins"]]
    assert all(x > 0 for x in c)
    assert c[0] > c[11] > c[15]
    assert side["galprop_extrapolated_GeV"]               # 928 GeV is above the 814 GeV grid


def test_mask(products):
    res = cz.build_mask(products)
    m = fits.getdata(products["mask"]).astype(bool)
    g = cz.Grid(products["ccube"])
    _, b = g.lonlat()
    assert not m[:, np.abs(b) < 10].any()
    f = res["masked_frac_roi_c"]
    assert f[0] > f[5] > f[12] > 0                              # radii shrink with energy
    assert res["check_discs"]["pass"]


def test_fit_recovers_injected_coefficients_and_validate(products):
    """Poisson data from known coefficients of three templates; the fit gets them back."""
    for n in ("loopI_dim", "loopI_bright", "hle_g1", "chz_flat_Su2010", "chz_cocoons_pub", "chz_inner_pub",
              "gas_slz6r20", "ics_slz6r20"):
        if not (products["templates"] / f"mu_{n}.json").exists():
            if n.startswith("gas") and not (products["galprop"] / cz.GalpropComponent.FILES[n][0]).exists():
                pytest.skip("GALPROP maps not available")
            cz.build_template(n, products, nside=64 if not n.startswith("chz") else 128, n_sub_pix=1,
                              log=lambda *a: None)
    truth = {n: 1.0 for n in cz.MODELS["m8_E_final"]}
    truth["chz_flat_E"], truth["chz_inner_pub"], truth["chz_cocoons_pub"] = 30.0, 3.0, 2.0
    cubes = {n: fits.getdata(products["templates"] / f"mu_{n}_psf_counts.fits").astype(float) for n in truth}
    mu = sum(truth[n] * cubes[n] for n in truth) * 50.0           # 50x exposure for statistics
    rng = np.random.default_rng(7)
    _ccube(products["ccube"], rng.poisson(mu))
    for n in cubes:   # rescale the templates to the 50x exposure by rewriting them
        p = products["templates"] / f"mu_{n}_psf_counts.fits"
        with fits.open(p) as h:
            h[0].data = (h[0].data * 50.0).astype(np.float32)
            h.writeto(p, overwrite=True)
    cz.build_mask(products)
    res = cz.run_fits(products, models=["m8_E_final", "m8_E_hle_coc"], bins=[11, 12])
    for r in res["models"]["m8_E_final"]["bins"]:
        th = dict(zip(r["labels"], r["theta"]))
        er = dict(zip(r["labels"], r["err"]))
        for n in ("chz_flat_E", "chz_cocoons_pub", "iso_modelA"):
            assert abs(th[n] - truth[n]) < 5 * er[n] + 0.05 * truth[n], (r["k"], n, th[n], er[n])
        assert r["success"]
    v = cz.validate(res)
    assert "V4_inner_for_hle" in v["likelihood"]
    assert v["likelihood"]["V4_inner_for_hle"]["ours"] < 0          # truth contains the Inner Bubbles
    json.dumps(v)


# ----------------------------------------------------------------------------- 3D foregrounds and the scan

def test_models_for_3d_swap_only_gas_and_ics():
    m2, m3 = cz.models_for("slz6r20"), cz.models_for("sa50_r12")
    for k in m2:
        assert [x for x in m3[k] if not x.startswith(("gas_", "ics_"))] == [x for x in m2[k] if not x.startswith(("gas_", "ics_"))]
        assert "gas_sa50_r12" in m3[k] and "ics_sa50_r12" in m3[k]
    assert cz.templates_for("sa50_r12") == ["gas_sa50_r12", "ics_sa50_r12"]
    assert cz.valid_template("chz_cocoons_scan_sa50_r12") and not cz.valid_template("chz_cocoons_scan_nope")


def test_v57_reader_path(products, tmp_path, monkeypatch):
    """A v57-named output folder (here the 2012 maps renamed) goes through galprop_v57_io with the unit
    check, and gives the same maps as the 2012 reader."""
    src = products["galprop"]
    if not (src / cz.GalpropComponent.FILES["gas_slz6r20"][0]).exists():
        pytest.skip("GALPROP maps not available")
    run = tmp_path / "out" / cz.GP_RUN_3D["sa50_r12"]
    run.mkdir(parents=True)
    for comp, f in (("pi0", "pi0_decay"), ("bremss", "bremss"), ("ics", "ics_isotropic")):
        (run / f"{cz.V57_PREFIX[comp]}test.gz").symlink_to(src / f"{f}_healpix_54_Lorimer_z6kpc_R20kpc_Ts100000K_EBV5mag.gz")
    monkeypatch.setenv("CHZ2D_GP_OUT", str(tmp_path / "out"))
    g3 = cz.GalpropComponent("gas_sa50_r12", products)
    g2 = cz.GalpropComponent("gas_slz6r20", products)
    assert g3.nside == g2.nside and not g3.nest
    assert np.allclose(g3.at_energy(20.0), g2.at_energy(20.0))
    g3.at_energy(0.03)                                            # below the grid: extrapolated and flagged
    assert g3.extrapolated


def test_scan_runs_one_parameter(products, monkeypatch):
    """The scan machinery end to end on the synthetic products, one parameter, one pass, nside 32."""
    import cholis_stagec as cs
    if not (products["templates"] / "mu_gas_slz6r20.json").exists():
        pytest.skip("needs the templates of the fit test")
    monkeypatch.setattr(cs, "PARAMS", {"cocoon.ratio": ("cocoons", "south_over_north", 10.0, "rel")})
    st = cz.scan_geometry(products, "slz6r20", nside=32, passes=1, log=lambda *a: None)
    assert st["finished"]
    assert len(st["history"]) == 1 and len(st["history"][0]["profile"]) == 8      # 7 grid points + ratio 1
    assert set(st["edges_m2lnL"]) == {"E", "Su2010", "hand"}
    assert np.isfinite(st["m2lnL_final"])
