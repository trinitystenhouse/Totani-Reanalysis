"""d2_validate.py on synthetic GALPROP-style HEALPix files: ratio statistics, the fixed 20% test, energy grids, Fig. 8 leg."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import d2_validate as d2  # noqa: E402

NSIDE = 16
NPIX = 12 * NSIDE ** 2
E0, FAC, NE = 50.0, 1.2996566, 38
E_GRID = E0 * FAC ** np.arange(NE)


def lonlat():
    return d2.lonlat(NSIDE)


def write_skymap(path: Path, spectra: np.ndarray, E=E_GRID, ordering="RING", nside=NSIDE):
    """A GALPROP-style file: SKYMAP with one vector column 'Spectra' (as the 2012 v54 maps) and an ENERGIES extension."""
    hdr = fits.Header()
    for k, v in (("PIXTYPE", "HEALPIX"), ("ORDERING", ordering), ("NSIDE", nside), ("INDXSCHM", "IMPLICIT"), ("COORDSYS", "G"),
                 ("NBRBINS", len(E)), ("EMIN", float(E[0])), ("DELTAE", float(np.mean(np.diff(np.log(E)))))):
        hdr[k] = v
    sky = fits.BinTableHDU.from_columns([fits.Column(name="Spectra", format=f"{len(E)}D", unit="Intensity", array=spectra)], header=hdr, name="SKYMAP")
    en = fits.BinTableHDU.from_columns([fits.Column(name="MeV", format="D", array=E)], name="ENERGIES")
    fits.HDUList([fits.PrimaryHDU(), sky, en]).writeto(path, overwrite=True)


def spectrum(index, amp=1e-9, pattern=None, E=E_GRID):
    """dN/dE = amp (E/1 GeV)^index, times a per-pixel pattern."""
    base = amp * (E / 1e3) ** index
    pat = np.ones(NPIX) if pattern is None else pattern
    return pat[:, None] * base[None, :]


INDEX = {"pi0": -2.7, "bremss": -3.1, "ics": -2.4}                       # inside the dN/dE slope window of galprop_v57_io
PREF = {c: d2.PREFIX[54][c] for c in d2.COMPONENTS}


def make_run(folder: Path, version: int, factors: dict, E=E_GRID, pattern=None, pat_factors=None):
    folder.mkdir(parents=True, exist_ok=True)
    for c in d2.COMPONENTS:
        sp = spectrum(INDEX[c], pattern=pattern, E=E) * factors.get(c, 1.0)
        if pat_factors and c in pat_factors:
            sp = sp * pat_factors[c][:, None]
        write_skymap(folder / f"{d2.PREFIX[version][c]}tag.fits.gz".replace(".fits.gz", ".gz"), sp, E=E)
    return folder


def latitude_pattern():
    lon, lat = lonlat()
    return 1.0 + 0.5 * np.cos(np.radians(lat))


# ------------------------------------------------------------------ the statistic

def test_ratio_stats_basic_and_both_numbers_are_needed():
    pix = np.arange(NPIX) < NPIX
    ref = np.ones(NPIX)
    s = d2.ratio_stats(ref * 1.1, ref, pix)
    assert s["integrated_ratio"] == pytest.approx(1.1) and s["median_pixel_ratio"] == pytest.approx(1.1) and s["pass"]
    assert not d2.ratio_stats(ref * 1.3, ref, pix)["pass"]
    # integrated flux within 20% but the median pixel is not: most pixels are faint and 30% high, a few bright ones are 40% low
    f_ref = np.where(np.arange(NPIX) < 100, 100.0, 1.0)
    f_new = np.where(np.arange(NPIX) < 100, 100.0 * 0.6, 1.0 * 1.3)
    mixed = d2.ratio_stats(f_new, f_ref, pix)
    assert mixed["integrated_within_20pct"] is False or mixed["median_within_20pct"] is False
    bright_low = d2.ratio_stats(np.where(np.arange(NPIX) < 100, 100.0, 1.0 * 1.3), f_ref, pix)
    assert bright_low["integrated_within_20pct"] and not bright_low["median_within_20pct"] and not bright_low["pass"]


def test_ratio_stats_ignores_nonfinite_and_zero_reference_pixels():
    ref = np.ones(NPIX)
    ref[:10] = 0.0
    new = np.ones(NPIX)
    new[10:20] = np.nan
    s = d2.ratio_stats(new, ref, np.ones(NPIX, bool))
    assert s["n_pixels"] == NPIX - 20


def test_only_the_10_to_40_gev_planes_enter():
    sel = d2.band_planes(E_GRID)
    assert E_GRID[sel].min() >= 1e4 * 0.999999 and E_GRID[sel].max() <= 4e4 * 1.000001 and sel.sum() >= 3
    flux = d2.band_flux(np.ones((NPIX, NE)), E_GRID, sel)
    assert flux[0] == pytest.approx(E_GRID[sel].sum())


# ------------------------------------------------------------------ the v57 leg on synthetic files

def run_leg(tmp, v57_factors, ref_pattern=None, **kw):
    ref = make_run(tmp / "ref", 54, {}, pattern=ref_pattern)
    new = make_run(tmp / "new", 57, v57_factors, pattern=ref_pattern, **kw)
    return d2.v57_leg(new, ref, "dnde", nside=NSIDE, ordering="RING")


def test_v57_leg_passes_when_pi0_bremss_and_ic_are_within_20_percent(tmp_path):
    res = run_leg(tmp_path, {"pi0": 1.08, "bremss": 0.93, "ics": 1.15})
    c = res["criterion"]
    assert c["pass"] and c["per_quantity"]["ics"]["integrated_ratio"] == pytest.approx(1.15, rel=1e-6)
    q = res["quantities"]["pi0+bremss"]["all_b10"]
    assert 0.93 < q["integrated_ratio"] < 1.08                                        # the sum of the two maps, not an average
    assert set(res["quantities"]) == {"pi0", "bremss", "ics", "pi0+bremss"} and res["energy_grid_interpolated"] is False


def test_v57_leg_fails_when_ic_is_out_even_if_pi0_bremss_is_fine(tmp_path):
    res = run_leg(tmp_path, {"pi0": 1.0, "bremss": 1.0, "ics": 1.3})
    assert not res["criterion"]["pass"] and res["criterion"]["per_quantity"]["pi0+bremss"]["pass"]
    assert not res["criterion"]["per_quantity"]["ics"]["pass"]


def test_v57_leg_reports_offsets_by_latitude_band_and_plane(tmp_path):
    lon, lat = lonlat()
    res = run_leg(tmp_path, {}, ref_pattern=latitude_pattern(), pat_factors={"ics": 1.0 + 0.4 * (np.abs(lat) > 40)})
    ics = res["quantities"]["ics"]
    assert ics["by_latitude_band"]["b10_20"]["integrated_ratio"] == pytest.approx(1.0, rel=1e-6)
    assert ics["by_latitude_band"]["b60_90"]["integrated_ratio"] == pytest.approx(1.4, rel=1e-6)
    assert len(ics["integrated_ratio_by_plane_b10"]) >= 10 and all(np.isfinite(v) for v in ics["integrated_ratio_by_plane_b10"].values())


def test_a_different_energy_grid_is_interpolated_and_flagged(tmp_path):
    ref = make_run(tmp_path / "ref", 54, {})
    E2 = E0 * 1.2 ** np.arange(46)                                                       # a different grid, same range of interest
    new = make_run(tmp_path / "new", 57, {"ics": 1.1}, E=E2)
    res = d2.v57_leg(new, ref, "dnde", nside=NSIDE, ordering="RING")
    assert res["energy_grid_interpolated"] is True
    assert res["quantities"]["ics"]["all_b10"]["integrated_ratio"] == pytest.approx(1.1, rel=1e-3)         # power laws interpolate exactly


def test_wrong_units_nside_or_ordering_fail_loudly(tmp_path):
    ref = make_run(tmp_path / "ref", 54, {})
    new = make_run(tmp_path / "new", 57, {})
    with pytest.raises(d2.gio.GalpropFormatError):                                          # E^2 dN/dE declared for dN/dE data
        d2.v57_leg(new, ref, "e2dnde", nside=NSIDE, ordering="RING")
    with pytest.raises(d2.gio.GalpropFormatError):
        d2.v57_leg(new, ref, "dnde", nside=NSIDE * 2, ordering="RING")
    with pytest.raises(d2.gio.GalpropFormatError):
        d2.v57_leg(new, ref, "dnde", nside=NSIDE, ordering="NESTED")


def test_missing_or_ambiguous_files_are_reported(tmp_path):
    ref = make_run(tmp_path / "ref", 54, {})
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit, match="expected exactly one"):
        d2.v57_leg(empty, ref, "dnde", nside=NSIDE)
    write_skymap(ref / "pi0_decay_healpix_54_other.gz", spectrum(-2.7))                      # a second pi0 file
    with pytest.raises(SystemExit, match="expected exactly one"):
        d2.load_components(ref, 54, "dnde")


# ------------------------------------------------------------------ the Fig. 8 leg

def test_interpolation_is_log_log_and_never_extrapolates():
    sp = spectrum(-2.7)
    got = d2.interp_to_energy(sp, E_GRID, 1184.057105)
    assert got[0] == pytest.approx(1e-9 * (1184.057105 / 1e3) ** -2.7, rel=1e-9)
    assert d2.interp_to_energy(sp, E_GRID, 10.579315) is None                                 # below our 50 MeV grid
    assert d2.interp_to_energy(sp, E_GRID, 1e7) is None


def test_degrade_averages_and_censoring_follows_the_digitiser():
    m = np.arange(12 * 128 ** 2, dtype=float)
    d = d2.degrade(m, 64)
    assert d.size == 12 * 64 ** 2 and np.mean(d) == pytest.approx(np.mean(m))
    step = 0.0024
    th = np.array([0.0, 0.1, 0.2963, 0.2965, -0.3, np.nan])
    assert d2.censor_saturated(th, step).tolist() == [True, True, True, False, False, False]


def fig8_fixture(tmp_path, ratio_fn, noise=0.0):
    """SA0 and SA50 runs whose total-intensity ratio (SA50 - SA0)/SA0 is ratio_fn(lon, lat) at every energy, plus a digitised panel."""
    lon, lat = lonlat()
    r = ratio_fn(lon, lat)
    for name, f in (("sa0", np.ones(NPIX)), ("sa50", 1.0 + r)):
        run = tmp_path / "out" / d2.GP_RUN[name]
        make_run(run, 57, {}, pat_factors={c: f for c in d2.COMPONENTS})
    dig = tmp_path / "dig"
    dig.mkdir()
    import healpy as hp
    lon64, lat64 = d2.lonlat(64)
    r64 = ratio_fn(lon64, lat64) + noise * np.sin(np.arange(12 * 64 ** 2))
    summary = {"panels": {}}
    for lab in d2.FIG8_LABELS:
        m = np.clip(r64, -0.3, 0.3)
        hp.write_map(str(dig / f"fig8_SA50_{lab}_nside64.fits"), m, coord="G", dtype=np.float64, overwrite=True)
        summary["panels"][f"SA50_{lab}"] = {"level_step": 0.0024}
    (dig / "fig8_digitised_summary.json").write_text(json.dumps(summary))
    return tmp_path / "out", dig, ratio_fn


def smooth_ratio(lon, lat):
    return 0.12 * np.cos(np.radians(lat)) - 0.05 * np.cos(np.radians(lon)) * (np.abs(lat) < 30) + 0.02


def test_fig8_leg_matches_when_the_maps_agree_and_flags_the_unavailable_plane(tmp_path):
    out, dig, _ = fig8_fixture(tmp_path, smooth_ratio)
    res = d2.fig8_leg("sa0,sa50", out, "dnde", dig, NSIDE, "RING")
    assert res["verdict"] is None and "the authors" in res["verdict_note"] and res["digitised_panel"] == "SA50"
    assert res["planes"]["10.6MeV"]["status"] == "not available" and "50 MeV" in res["planes"]["10.6MeV"]["reason"]
    for lab in ("1.2GeV", "79GeV"):
        p = res["planes"][lab]
        assert p["status"] == "compared" and p["sign_agreement_fraction"] > 0.99
        assert abs(p["slope_ours_on_theirs"] - 1.0) < 0.05 and p["pearson_r"] > 0.98                                    # NSIDE 16 maps against a smooth NSIDE 64 truth
        assert abs(p["ours_minus_theirs_in_levels"]["median"]) < 3.0


def test_fig8_leg_flags_a_sign_flip_and_a_size_error(tmp_path):
    out, dig, _ = fig8_fixture(tmp_path, lambda lon, lat: -smooth_ratio(lon, lat))            # the digitised panel has the opposite sign
    import healpy as hp
    lon64, lat64 = d2.lonlat(64)
    for lab in d2.FIG8_LABELS:
        hp.write_map(str(dig / f"fig8_SA50_{lab}_nside64.fits"), smooth_ratio(lon64, lat64), coord="G", dtype=np.float64, overwrite=True)
    flipped = d2.fig8_leg("sa0,sa50", out, "dnde", dig, NSIDE, "RING")["planes"]["1.2GeV"]
    assert flipped["sign_agreement_fraction"] < 0.1 and flipped["slope_ours_on_theirs"] < 0
    out2, dig2, _ = fig8_fixture(tmp_path / "b", lambda lon, lat: 2.0 * smooth_ratio(lon, lat))
    import healpy as hp                                                                       # noqa: F811
    for lab in d2.FIG8_LABELS:
        hp.write_map(str(dig2 / f"fig8_SA50_{lab}_nside64.fits"), smooth_ratio(lon64, lat64), coord="G", dtype=np.float64, overwrite=True)
    big = d2.fig8_leg("sa0,sa50", out2, "dnde", dig2, NSIDE, "RING")["planes"]["1.2GeV"]
    assert big["sign_agreement_fraction"] > 0.99 and big["slope_ours_on_theirs"] == pytest.approx(2.0, rel=0.1)


def test_saturated_digitised_pixels_are_censored(tmp_path):
    out, dig, _ = fig8_fixture(tmp_path, lambda lon, lat: 0.5 * np.cos(np.radians(lat)))      # exceeds the +-0.3 colour scale at low latitude
    res = d2.fig8_leg("sa0,sa50", out, "dnde", dig, NSIDE, "RING")["planes"]["1.2GeV"]
    assert res["n_censored_or_missing_in_b10"] > 0 and res["n_pixels_compared"] > 0


def test_pair_must_have_a_fig8_panel_and_known_models(tmp_path):
    with pytest.raises(SystemExit):
        d2.fig8_leg("sa0,nonsense", tmp_path, "dnde", tmp_path)
    with pytest.raises(SystemExit, match="no Fig. 8 panel"):
        d2.fig8_leg("sa50,sa0", tmp_path, "dnde", tmp_path)


# ------------------------------------------------------------------ report and bookkeeping

def test_report_leaves_the_fig8_verdict_and_d2_verdict_null_and_lists_both_pairs(tmp_path):
    out, dig, _ = fig8_fixture(tmp_path, smooth_ratio)
    r1 = d2.fig8_leg("sa0,sa50", out, "dnde", dig, NSIDE, "RING")
    r2 = dict(r1, pair="sa0_r12,sa50_r12", gas_and_isrf_note="R12 pair")
    v57 = run_leg(tmp_path / "v", {"ics": 1.05})
    rep = d2.build_report(v57, None, [r1, r2])
    assert rep["d2_verdict"] is None and rep["fig8_leg"]["verdict"] is None and rep["v57_leg_pass"] is True
    assert set(rep["fig8_leg"]["pairs"]) == {"sa0,sa50", "sa0_r12,sa50_r12"}
    assert all(p["verdict"] is None for p in rep["fig8_leg"]["pairs"].values())
    assert rep["v54_leg"]["status"] == "not run"
    md = d2.to_markdown(rep)
    assert "Verdict of the leg: PASS" in md and "SA0 with 2D ring gas" in md and "left for the authors" in md


def test_v54_leg_is_skipped_without_a_webrun_id_and_never_invented():
    r = d2.v54_leg(None, None, Path("."))
    assert r["status"] == "SKIPPED" and "Not invented" in r["reason"] and "WebRun run id" in r["reason"]


def test_run_names_and_prefixes_match_d3_pipeline():
    try:
        sys.path.insert(0, str(HERE))
        import d3_pipeline as d3
    except Exception as e:                                                                    # d3_pipeline needs the A8 stack
        pytest.skip(f"d3_pipeline not importable: {e}")
    # d2 may name extra runs (the exact Fig. 8 SA0, 29 Oct); every d3 name must agree
    assert {k: d2.GP_RUN.get(k) for k in d3.GP_RUN} == d3.GP_RUN and d2.PREFIX[57] == d3.PREFIX


def test_figures_are_written(tmp_path):
    out, dig, _ = fig8_fixture(tmp_path, smooth_ratio)
    keep = {}
    res8 = d2.fig8_leg("sa0,sa50", out, "dnde", dig, NSIDE, "RING", keep=keep)
    assert set(keep) == {"1.2GeV", "79GeV"}
    d2.figure_fig8(res8, keep, tmp_path / "f8.png")
    ref = make_run(tmp_path / "r", 54, {})
    new = make_run(tmp_path / "n", 57, {"ics": 1.05})
    d2.v57_leg(new, ref, "dnde", nside=NSIDE, ordering="RING", figure=tmp_path / "f57.png", map_dir=tmp_path / "maps")
    assert (tmp_path / "f8.png").stat().st_size > 1000 and (tmp_path / "f57.png").stat().st_size > 1000
    assert len(list((tmp_path / "maps").glob("d2_ratio_*.fits"))) == 4
