"""Unit tests of the Stage C fitter and verdict logic (synthetic data, no data files)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cholis_stagec as sc  # noqa: E402


def synthetic(theta, npix=4000, seed=0):
    rng = np.random.default_rng(seed)
    P = np.stack([rng.uniform(5, 10, npix), np.full(npix, 3.0), rng.uniform(0, 4, npix) * (np.arange(npix) % 3 == 0)])
    return P, np.asarray(theta) @ P


def test_fit_recovers_asimov_truth():
    theta = np.array([1.3, 0.7, 2.0])
    P, mu = synthetic(theta)
    r = sc.fit_bin(mu, P, ["gas_x_psf", "iso", "chz_flat"])
    assert np.allclose(r["theta"], theta, rtol=1e-5)
    assert r["success"] and r["start_spread_m2lnL"] < 1e-6


def test_fisher_errors_match_poisson_scatter():
    theta = np.array([1.0, 1.0, 1.0])
    P, mu = synthetic(theta)
    r0 = sc.fit_bin(mu, P, ["gas_x_psf", "iso", "chz_flat"])
    rng = np.random.default_rng(5)
    fits = np.array([sc.fit_bin(rng.poisson(mu).astype(float), P, ["gas_x_psf", "iso", "chz_flat"])["theta"]
                     for _ in range(40)])
    assert np.allclose(fits.std(axis=0), r0["err"], rtol=0.35)


def test_nonnegative_bound_and_flag():
    theta = np.array([1.0, 1.0, 0.0])
    P, mu = synthetic(theta)
    mu = mu - 0.05 * P[2]                       # data want a negative third coefficient
    r = sc.fit_bin(np.maximum(mu, 0), P, ["gas_x_psf", "iso", "chz_flat"])
    assert r["theta"][2] == pytest.approx(0.0, abs=1e-8) and r["at_bound"][2]


def test_penalty_pulls_and_is_counted():
    theta = np.array([1.0, 1.0, 1.0])
    P, mu = synthetic(theta)
    free = sc.fit_bin(mu, P, ["gas_x_psf", "iso", "chz_flat"])
    tight = sc.fit_bin(mu, P, ["gas_x_psf", "iso", "chz_flat"], {"iso": (1.5, 1e-4, 1e-4)})
    assert tight["theta"][1] == pytest.approx(1.5, abs=1e-3)
    assert tight["m2lnL"] > free["m2lnL"] and tight["penalty_chi2"] > 0
    loose = sc.fit_bin(mu, P, ["gas_x_psf", "iso", "chz_flat"], {"iso": (1.5, 1e6, 1e6)})
    assert loose["theta"][1] == pytest.approx(1.0, rel=1e-4)


def test_grids():
    g = sc.grid(2.0, "rel")
    assert g[3] == pytest.approx(2.0) and g[0] == pytest.approx(1.0) and g[-1] == pytest.approx(3.0)
    a = sc.grid(-29.0, "ang")
    assert a[3] == pytest.approx(-29.0) and a[0] == pytest.approx(-59.0)


def _prof(name, best_index, extra=None):
    comp, field, value, kind = sc.PARAMS[name]
    g = list(sc.grid(value, kind))
    pts = [{"value": v, "m2lnL": (i - best_index) ** 2 * 10.0} for i, v in enumerate(g)]
    if extra is not None:
        pts.insert(0, {"value": 1.0, "m2lnL": extra})
    return {"param": name, "their_value": value, "grid": g, "points": pts}


def test_c2_verdict_logic():
    profs = [_prof(n, 3, extra=50.0 if n == "cocoon.ratio" else None) for n in sc.PARAMS]
    v = sc.c2_verdict(profs)
    assert v["pass"] and v["complete"]
    profs[0] = _prof("cocoon.a", 5)
    assert not sc.c2_verdict(profs)["pass"]
    profs = [_prof(n, 4, extra=-1.0 if n == "cocoon.ratio" else None) for n in sc.PARAMS]
    v = sc.c2_verdict(profs)
    assert not v["params"]["cocoon.ratio"]["ratio_gt_1"] and not v["pass"]
    assert v["params"]["inner.a"]["within_one_step"]


def test_table_ix_rows_hold_our_gate_bins():
    ectr = [12.29, 20.76, 35.06]   # our k04-k06 centres, GeV
    for e in ectr:
        assert sum(t["E"][0] <= e < t["E"][1] for t in sc.TABLE_IX) == 1


def test_stage_g_coordinate_scan_finds_target(tmp_path, monkeypatch):
    """Stage G logic with the templates and the fit replaced by a quadratic cost: the scan must land on
    the grid points nearest the target and report convergence and the edges family."""
    import cholis_stagec as cs
    import cholis_geometry as cg
    tgt = {"cocoons": {"a": 2.0 * 1.1667, "b": 1.0, "z0": 3.5, "pitch": 45.0, "yaw": -29.0, "south_over_north": 10.0},
           "inner": {"a": 2.5 * 0.8333, "b": 4.3, "z0": 6.2}}
    scale = {"a": 0.3, "b": 0.3, "z0": 0.5, "pitch": 10.0, "yaw": 10.0, "south_over_north": 3.0}

    def cost(comp, g):
        return sum(((getattr(g, f) - v) / scale[f]) ** 2 for f, v in tgt[comp].items())

    def fake_cubes(coc, inn, outline, *, inner_outline=None, components=("flat", "cocoons", "inner"), bins=None,
                   n_sub=3, psf=True):
        out = {}
        for c in components:
            if c == "flat":
                out[c] = np.array([{"E": 0.0, "Su2010": 4.0, "hand": 7.0}[outline.name]])
            else:
                out[c] = np.array([cost(c, coc if c == "cocoons" else inn)])
        return out

    class D:
        mask_md5 = "x"
        emin = np.ones(13)
        emax = np.ones(13) * 2

    monkeypatch.setattr(cs, "Data", lambda *a, **k: D())
    monkeypatch.setattr(cs, "load_planes", lambda l, bins: np.zeros(len(bins)))
    monkeypatch.setattr(cs, "builder_flat_plateau", lambda data, bins: np.ones(len(bins)))
    monkeypatch.setattr(cg, "template_cubes", fake_cubes)
    monkeypatch.setattr(cs, "fit_model", lambda data, bins, base, bub, fl, pl: {
        "m2lnL_total": float(sum(v.sum() for v in bub.values())), "bins": [{"success": True}]})
    monkeypatch.setattr(cs, "OUTLINES", {"E": cg.Outline, "Su2010": cg.su2010_outline,
                                         "hand": lambda: cg.Outline(name="hand")})
    out = tmp_path / "g.json"
    st = cs.stage_g(n_sub=1, passes=2, out=out)
    assert st["finished"] and st["converged"]
    assert st["geometry"]["cocoons"]["a"] == pytest.approx(2.0 * np.linspace(0.5, 1.5, 7)[4])
    assert st["geometry"]["cocoons"]["pitch"] == pytest.approx(45.0)
    assert st["geometry"]["inner"]["a"] == pytest.approx(2.5 * np.linspace(0.5, 1.5, 7)[2])
    assert st["delta_final_minus_published"] < 0
    assert st["edges_delta_vs_Su2010"]["E"] == pytest.approx(-4.0)
    assert len([h for h in st["history"] if h["pass"] == 2]) == len(cs.PARAMS)
    # resuming a finished file does nothing
    assert cs.stage_g(n_sub=1, passes=2, out=out)["finished"]


def _patch_stage_g(monkeypatch, tgt):
    import cholis_stagec as cs
    import cholis_geometry as cg
    scale = {"a": 0.3, "b": 0.3, "z0": 0.5, "pitch": 10.0, "yaw": 10.0, "south_over_north": 3.0}

    def cost(comp, g):
        return sum(((getattr(g, f) - v) / scale[f]) ** 2 for f, v in tgt[comp].items())

    def fake_cubes(coc, inn, outline, *, inner_outline=None, components=("flat", "cocoons", "inner"), bins=None,
                   n_sub=3, psf=True):
        return {c: (np.array([{"E": 0.0, "Su2010": 4.0, "hand": 7.0}[outline.name]]) if c == "flat"
                    else np.array([cost(c, coc if c == "cocoons" else inn)])) for c in components}

    class D:
        mask_md5 = "x"
        emin = np.ones(13)
        emax = np.ones(13) * 2

    monkeypatch.setattr(cs, "Data", lambda *a, **k: D())
    monkeypatch.setattr(cs, "load_planes", lambda l, bins: np.zeros(len(bins)))
    monkeypatch.setattr(cs, "builder_flat_plateau", lambda data, bins: np.ones(len(bins)))
    monkeypatch.setattr(cg, "template_cubes", fake_cubes)
    monkeypatch.setattr(cs, "fit_model", lambda data, bins, base, bub, fl, pl: {
        "m2lnL_total": float(sum(v.sum() for v in bub.values())), "bins": [{"success": True}]})
    monkeypatch.setattr(cs, "OUTLINES", {"E": cg.Outline, "Su2010": cg.su2010_outline,
                                         "hand": lambda: cg.Outline(name="hand")})
    return cs


def test_stage_g_edge_extension_and_resume(tmp_path, monkeypatch):
    """Targets outside the fixed grids (inner.b = 1.0 kpc, ratio = 2.0): the 27 Oct rule stops at the edge;
    resuming under the 28 Oct rule extends the grids, reaches the targets' grid points and converges."""
    tgt = {"cocoons": {"a": 2.0, "b": 1.0, "z0": 3.5, "pitch": 35.0, "yaw": -29.0, "south_over_north": 2.0},
           "inner": {"a": 2.5, "b": 1.0, "z0": 6.2}}
    cs = _patch_stage_g(monkeypatch, tgt)
    out = tmp_path / "g.json"
    st = cs.stage_g(n_sub=1, passes=2, out=out)
    assert st["geometry"]["inner"]["b"] == pytest.approx(2.15)            # stuck on the lower edge
    assert "inner.b" in st["params_at_edge"]
    st = cs.stage_g(n_sub=1, out=out, max_passes=6, extend_edges=True, resume=True)
    step_b = 4.3 / 6
    assert abs(st["geometry"]["inner"]["b"] - 1.0) <= step_b / 2 + 1e-9
    assert abs(st["geometry"]["cocoons"]["south_over_north"] - 2.0) <= (10.0 / 6) / 2 + 1e-9
    assert st["converged"] and not st["params_at_edge"]
    assert set(st["params_at_limit"]) <= {"inner.b", "cocoon.ratio"}
    assert min(st["grids"]["inner.b"]) >= 0.1 and "resumed_from" in st
    assert st["rule"].startswith("28 Oct")


def test_stage_g_limits_respected(tmp_path, monkeypatch):
    """A target below the length floor: extension stops at the floor (0.1 kpc) and the parameter is reported
    at the edge."""
    tgt = {"cocoons": {"a": 2.0, "b": 1.0, "z0": 3.5, "pitch": 35.0, "yaw": -29.0, "south_over_north": 10.0},
           "inner": {"a": 2.5, "b": -3.0, "z0": 6.2}}
    cs = _patch_stage_g(monkeypatch, tgt)
    st = cs.stage_g(n_sub=1, out=tmp_path / "g.json", max_passes=4, extend_edges=True)
    assert st["geometry"]["inner"]["b"] >= 0.1 - 1e-9
    assert st["geometry"]["inner"]["b"] < 0.1 + 4.3 / 6
    assert "inner.b" in st["params_at_limit"] and "inner.b" not in st["params_at_edge"]


def test_stage_g_limit_point_evaluated_and_refine(tmp_path, monkeypatch):
    """Limit fix of 28 Oct (evening): when a full step would cross a limit, the limit itself joins the grid, so a
    parameter is at its limit only if the limit was evaluated and best. Then g-refine moves a coarse result
    to within half a fine step of the target."""
    tgt = {"cocoons": {"a": 2.0, "b": 1.0, "z0": 3.5, "pitch": 35.0, "yaw": -29.0, "south_over_north": 1.3},
           "inner": {"a": 2.5, "b": 4.3, "z0": 6.2}}
    cs = _patch_stage_g(monkeypatch, tgt)
    out = tmp_path / "g.json"
    st = cs.stage_g(n_sub=1, out=out, max_passes=6, extend_edges=True)
    assert st["geometry"]["cocoons"]["south_over_north"] == pytest.approx(1.0)   # 1.0 beats 1.667 for 1.3
    assert "cocoon.ratio" in st["params_at_limit"]
    st = cs.refine_g(n_sub=1, out=out)
    fine = (10.0 / 6) / 3
    assert abs(st["geometry"]["cocoons"]["south_over_north"] - 1.3) <= fine / 2 + 1e-9
    assert "cocoon.ratio" not in st["refine"]["params_at_limit"]
    assert st["refine"]["converged"] and st["refine"]["delta_refined_minus_coarse"] <= 0
    assert st["coarse"]["geometry"]["cocoons"]["south_over_north"] == pytest.approx(1.0)
    assert cs.refine_g(n_sub=1, out=out)["refine"]["finished"]        # a second call does nothing


def test_next_edge_value_rules():
    import cholis_stagec as cs
    assert cs._next_edge_value([1.667, 3.333], 0, 2, 1.667, 1.0, None) == pytest.approx(1.0)
    assert cs._next_edge_value([1.0, 1.667], 0, 2, 1.667, 1.0, None) is None
    assert cs._next_edge_value([60.0, 80.0], 1, 2, 20.0, 0.0, 90.0) == pytest.approx(90.0)
    assert cs._next_edge_value([2.0, 3.0, 4.0], 1, 3, 1.0, 0.1, None) is None
    assert cs._next_edge_value([2.0, 3.0], 0, 2, 1.0, 0.1, None) == pytest.approx(1.0)


def test_refine_per_outline_best_against_best(tmp_path, monkeypatch):
    """Option 2 (29 Oct): each outline is refined from the same coarse geometry in its own file. In the fake
    cost the outline only adds a constant (E 0, Su2010 4, hand 7), so every outline reaches the same geometry
    and the final -2lnL differ by exactly those constants."""
    tgt = {"cocoons": {"a": 2.0, "b": 1.0, "z0": 3.5, "pitch": 35.0, "yaw": -29.0, "south_over_north": 3.0},
           "inner": {"a": 2.5, "b": 3.0, "z0": 6.2}}
    cs = _patch_stage_g(monkeypatch, tgt)
    out = tmp_path / "stage_g_x.json"
    cs.stage_g(n_sub=1, out=out, max_passes=6, extend_edges=True)
    coarse_geom = __import__("json").loads(out.read_text())["geometry"]
    sE = cs.refine_g(n_sub=1, out=out)
    sS = cs.refine_g(n_sub=1, out=out, outline="Su2010")
    sH = cs.refine_g(n_sub=1, out=out, outline="hand")
    assert (tmp_path / "stage_g_x_Su2010.json").exists() and (tmp_path / "stage_g_x_hand.json").exists()
    assert sS["coarse"]["geometry"] == coarse_geom == sH["coarse"]["geometry"]
    assert sS["geometry"] == sE["geometry"] == sH["geometry"]
    assert sS["m2lnL_final"] - sE["m2lnL_final"] == pytest.approx(4.0)
    assert sH["m2lnL_final"] - sE["m2lnL_final"] == pytest.approx(7.0)
    assert sS["outline"] == "Su2010" and sE["outline"] == "E"
