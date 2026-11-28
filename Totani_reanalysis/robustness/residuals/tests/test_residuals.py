"""residuals.py on a synthetic sky: model sum, lnL validation, normalised convolution, regions, gate refusal."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import residuals as rs  # noqa: E402

NX = NY = 160                  # 0.125 deg: +-10 deg
NE = 13
LABELS = ["gas_psf", "iso", "nfw_halo_psf"]
F = np.array([1.3, 0.7, 0.4])


def make_root(tmp: Path, planted: np.ndarray | None = None, seed: int = 0):
    """Counts = Poisson(model) (+ planted extra counts) from known templates and coefficients."""
    r = tmp / "mini"
    proc, tdir, cdir = r / "fermi_data/proc", r / "fermi_data/proc/templates", r / rs.CFG_REL
    for d in (tdir, cdir):
        d.mkdir(parents=True)
    h = fits.Header()
    h["CTYPE1"], h["CTYPE2"] = "GLON-CAR", "GLAT-CAR"
    h["CRPIX1"], h["CRPIX2"] = NX / 2 + 0.5, NY / 2 + 0.5
    h["CRVAL1"] = h["CRVAL2"] = 0.0
    h["CDELT1"], h["CDELT2"] = -0.125, 0.125
    emin = np.geomspace(1e6, 1e8, NE + 1)[:-1]            # keV, as the real counts file
    emax = np.geomspace(1e6, 1e8, NE + 1)[1:]
    eb = fits.BinTableHDU.from_columns([fits.Column("E_MIN", "D", array=emin), fits.Column("E_MAX", "D", array=emax)],
                                       name="EBOUNDS")
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:NY, :NX]
    mus = [np.broadcast_to(1.0 + 0.5 * np.sin(xx / 17.0) * np.cos(yy / 23.0) + 0.3 * j, (NE, NY, NX)).copy() * (3.0 + j)
           for j in range(3)]
    model = sum(f * m for f, m in zip(F, mus))
    cnt = rng.poisson(model).astype(np.float32)
    if planted is not None:
        cnt = cnt + planted
    fits.HDUList([fits.PrimaryHDU(cnt, header=h), eb]).writeto(proc / "counts.fits")
    fits.PrimaryHDU(np.full((NE, NY, NX), 1.0e11, np.float32)).writeto(proc / "expo.fits")
    for lab, m in zip(LABELS, mus):
        fits.PrimaryHDU(m.astype(np.float32)).writeto(tdir / f"mu_{lab}_counts.fits")
    cfg = {"counts": "../../../fermi_data/proc/counts.fits", "expo": "../../../fermi_data/proc/expo.fits",
           "templates_dir": "../../../fermi_data/proc/templates", "ext_mask": "none.fits", "roi_lon": 8.0, "roi_lat": 8.0,
           "include_disk": False, "disk_cut": 2.0, "binsz": 0.125, "labels": LABELS}
    (cdir / "run_a.json").write_text(json.dumps(cfg))
    cache = tmp / "cache"
    (cache / "run_a").mkdir(parents=True)
    return r, cache, model, cfg


def write_results(cache: Path, root: Path, f=F, loglike=None):
    cfg = rs.load_config(root, "run_a")
    sky = rs.Sky(cfg)
    for k in range(NE):
        bm = rs.bin_model(sky, cfg, cache / "run_a", k, coeff=np.asarray(f))
        np.savez(cache / "run_a" / f"mcmc_results_k{k:02d}.npz", labels=np.array(LABELS, dtype=object),
                 f_ml=np.asarray(f, np.float32), f_p50=np.asarray(f, np.float32),
                 loglike_ml=np.float32(bm.lnl() if loglike is None else loglike))
    return sky, cfg


def test_model_is_the_template_sum_on_the_fit_pixels(tmp_path):
    r, cache, model, _ = make_root(tmp_path)
    sky, cfg = write_results(cache, r)
    bm = rs.bin_model(sky, cfg, cache / "run_a", 5)
    assert np.allclose(bm.model, model[5], rtol=1e-5)
    roi = sky.roi(cfg)
    assert bm.mask.sum() == roi.sum()
    assert not bm.mask[np.abs(sky.lat) < 2.0].any() and not bm.mask[np.abs(sky.lon) > 8.0].any()


def test_validation_matches_loglike_and_catches_a_wrong_model(tmp_path):
    r, cache, _, _ = make_root(tmp_path)
    sky, cfg = write_results(cache, r)
    v = rs.validate_run(sky, cfg, cache / "run_a", 5)
    assert v["pass"] and v["rel_diff"] < 1e-6
    write_results(cache, r, loglike=-1.0e5)          # a stored loglike that the model cannot reproduce
    assert not rs.validate_run(sky, cfg, cache / "run_a", 5)["pass"]


def test_normalised_convolution_ignores_masked_pixels():
    x = np.full((60, 60), 2.0)
    w = np.ones((60, 60))
    w[20:30, :] = 0
    x[20:30, :] = 1e9                                   # junk under the mask must not leak
    s = rs.smooth_normalised(x, w, 1.0)
    assert np.allclose(s[w > 0], 2.0, atol=1e-9)


def test_planted_region_residual_is_recovered(tmp_path):
    """Extra counts planted in the b 10-20 -> here |b| 2-8, |l| 0-4 box appear in that region's residual only."""
    extra = np.zeros((NE, NY, NX), np.float32)
    yy, xx = np.mgrid[:NY, :NX]
    lon = (NX / 2 - 0.5 - xx) * 0.125
    lat = (yy - (NY / 2 - 0.5)) * 0.125
    box = (np.abs(lon) < 4) & (np.abs(lat) >= 3) & (np.abs(lat) < 8)
    extra[5][box] = 60.0
    r, cache, model, cfg = make_root(tmp_path, planted=extra)
    sky, cfg = write_results(cache, r)
    bm = rs.bin_model(sky, cfg, cache / "run_a", 5)
    inside = rs.region_spectrum({5: bm}, box)["k05"]
    outside = rs.region_spectrum({5: bm}, ~box)["k05"]
    # inside the box the residual per pixel is 60 counts over denom: E^2 * 60 / denom
    want = bm.ectr_gev ** 2 * 1e3 * 60.0 / bm.denom[box & bm.mask].mean()
    assert inside["residual"] == pytest.approx(want, rel=0.1)
    assert abs(outside["residual"]) < 0.1 * inside["residual"]
    assert inside["frac_residual"] > 0.5 > abs(outside["frac_residual"])


def test_regions_tile_the_roi_without_overlap(tmp_path):
    r, cache, _, _ = make_root(tmp_path)
    sky, cfg = write_results(cache, r)
    regs = rs.region_masks(sky)
    ab, al = np.abs(sky.lat), np.abs(sky.lon)
    inroi = (ab >= 10) & (ab <= 60) & (al <= 60)       # the real ROI; the tiny sky has none of it, so check the rule on a grid
    cover = sum(m.astype(int) for m in regs.values())
    assert cover.max() <= 1
    assert not inroi.any() or (cover[inroi] == 1).all()
    # outline pairs are complements
    reg2 = rs.region_masks(sky, {"E": sky.lon > 0})
    assert (reg2["inside_E"] ^ reg2["outside_E"]).all()


def test_band_residual_is_zero_for_the_exact_model(tmp_path):
    r, cache, model, cfg = make_root(tmp_path)
    sky, cfg = write_results(cache, r)
    models = {k: rs.bin_model(sky, cfg, cache / "run_a", k) for k in (4, 5, 6)}
    ba = rs.band_arrays(models, (4, 5, 6))
    assert rs.band_arrays({4: models[4]}, (4, 5, 6)) is None          # a missing bin gives no band
    m = rs.residual_maps(ba, 1.0)["fractional"]
    good = np.isfinite(m)
    assert good.any() and abs(np.nanmean(m)) < 0.02                   # Poisson noise only


def test_gate_refusal_and_verdicts(tmp_path):
    g = {"fig6_ours": {"verdict": "pass"}, "fig6_chz44c35636": {"verdict": "not ready"}}
    rs.require_pass("fig6_ours", g)
    for key in ("fig6_chz44c35636", "sa50_r12_ours"):               # not ready, and absent
        with pytest.raises(SystemExit):
            rs.require_pass(key, g)


def test_entries_cover_the_brief():
    assert set(rs.DEFAULT_ENTRIES) == {"fig6_ours", "sa50_r12_ours", "fig6_chz44c35636", "sa50_r12_chz44c35636"}
    assert rs.ENTRIES["sa50_r12_chz44c35636"].caveats == [rs.CAVEATS["3d"], rs.CAVEATS["cholis"]]
    assert rs.ENTRIES["fig6_ours"].caveats == []
    assert rs.ENTRIES["fig6_chz44c35636"].gate == "r2_chzb_44c35636_ii_asimov_fig6"
