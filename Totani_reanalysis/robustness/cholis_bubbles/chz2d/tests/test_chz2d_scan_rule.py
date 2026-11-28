"""The C2D geometry scan under the Stage G rule (chz2d.drive_scan), mirroring tests/test_cholis_stagec.py on a synthetic
quadratic likelihood. No Fermi data and no templates: the driver takes callbacks."""
from __future__ import annotations

import copy
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import chz2d as cz  # noqa: E402
import cholis_geometry as cg  # noqa: E402
import cholis_stagec as cs  # noqa: E402


def fresh_state():
    return {"foreground": "2d", "geometry": {"cocoons": cg.asdict(cg.COCOONS_PUBLISHED), "inner": cg.asdict(cg.INNER_PUBLISHED)},
            "history": [], "position": [0, 0], "finished": False}


class FakeCtx:
    """-2lnL = sum_params w (value - target)^2. An outline adds its own offset to the targets (outline-dependent best)."""

    def __init__(self, target, geom, outline="E", offsets=None, fail_after=None, counter=None, drift=0.0):
        self.target, self.outline, self.offsets, self.drift, self.recommits = target, outline, offsets or {}, drift, 0
        self.geom, self.fail_after, self.counter = dict(geom), fail_after, counter if counter is not None else [0]

    def f(self, g):
        tot = 0.0
        for name, (comp, field, value, kind) in cs.PARAMS.items():
            t = (self.target[name] + self.offsets.get(self.outline, {}).get(name, 0.0)) * (1.0 + self.drift * (self.recommits // len(cs.PARAMS)))
            tot += (getattr(g[comp], field) - t) ** 2
        return tot

    def evaluate(self, geom, comp, field, v):
        self.counter[0] += 1
        if self.fail_after is not None and self.counter[0] > self.fail_after:
            raise RuntimeError("interrupted")
        g = dict(geom)
        g[comp] = replace(geom[comp], **{field: float(v)})
        return self.f(g), True

    def recommit(self, geom):
        self.geom = dict(geom)
        self.recommits += 1

    def m2_final(self):
        return self.f(self.geom), True

    def edges(self):
        return {"E": 10.0, "Su2010": 12.0, "hand": 11.0}


def factory(target, **kw):
    return lambda oname, geom: FakeCtx(target, geom, oname, **kw)


def target_near_published(**over):
    t = {n: v for n, (c, f, v, k) in cs.PARAMS.items()}
    t.update(over)
    return t


def run(tmp, target, **kw):
    st = kw.pop("st", None) or fresh_state()
    out = tmp / "scan.json"
    fk = {k: kw.pop(k) for k in ("offsets", "fail_after", "counter", "drift") if k in kw}
    return cz.drive_scan(st, out, factory(target, **fk), log=lambda *a: None, **kw), out


def test_state_layout_and_finding_a_target_inside_the_grid(tmp_path):
    tgt = target_near_published(**{"cocoon.a": 2.35})
    st, out = run(tmp_path, tgt, refine=False)
    assert {"rule", "grids", "history", "position", "passes_run", "converged", "m2lnL_final", "edges_m2lnL",
            "edges_delta_vs_Su2010", "coarse_done", "finished", "params_at_edge", "params_at_limit"} <= set(st)
    assert st["finished"] and st["coarse_done"] and st["passes_run"] >= 2 and st["converged"]
    assert abs(st["geometry"]["cocoons"]["a"] - 2.35) <= 2.0 / 6 + 1e-9                       # within one coarse step
    assert st["edges_delta_vs_Su2010"]["Su2010"] == 0.0 and st["edges_delta_vs_Su2010"]["E"] == -2.0
    assert json.loads(out.read_text())["m2lnL_final"] == st["m2lnL_final"]


def test_edge_extension_reaches_a_target_beyond_the_grid(tmp_path):
    tgt = target_near_published(**{"cocoon.a": 4.4, "cocoon.pitch": 85.0})                    # a grid tops out at 3.0 and pitch at 65
    st, _ = run(tmp_path, tgt, refine=False, max_passes=6)
    assert abs(st["geometry"]["cocoons"]["a"] - 4.4) <= 2.0 / 6 + 1e-9
    assert abs(st["geometry"]["cocoons"]["pitch"] - 85.0) <= 10.0 + 1e-9
    assert st["grids"]["cocoon.a"] and max(st["grids"]["cocoon.a"]) > 3.0
    assert "cocoon.a" not in st["params_at_edge"] and st["converged"]


def test_limits_respected_and_the_limit_is_evaluated(tmp_path):
    tgt = target_near_published(**{"cocoon.ratio": 0.2, "inner.z0": -3.0, "cocoon.pitch": 200.0})
    st, _ = run(tmp_path, tgt, refine=False, max_passes=4)
    g = st["geometry"]
    assert g["cocoons"]["south_over_north"] == pytest.approx(1.0) and g["inner"]["z0"] == pytest.approx(0.1)
    assert g["cocoons"]["pitch"] == pytest.approx(90.0)
    h = [x for x in st["history"] if x["param"] == "cocoon.ratio"][-1]
    assert h["at_limit"] and not h["at_edge"] and any(np.isclose(v, 1.0) for v in h["grid"])      # evaluated, not assumed
    assert set(st["params_at_limit"]) >= {"cocoon.ratio", "inner.z0", "cocoon.pitch"}


def test_passes_stop_when_nothing_moves_more_than_one_step_and_not_before_two(tmp_path):
    st, _ = run(tmp_path, target_near_published(), refine=False, max_passes=6)                 # target = published: moves nothing
    assert st["passes_run"] == 2 and st["converged"]
    (tmp_path / "b").mkdir()
    st2, _ = run(tmp_path / "b", target_near_published(), refine=False, max_passes=3, drift=0.6)   # the target keeps moving every pass
    assert st2["passes_run"] == 3 and not st2["converged"]                                    # capped at max_passes, still moving


def test_27_oct_rule_has_fixed_grids_and_exactly_the_requested_passes(tmp_path):
    tgt = target_near_published(**{"cocoon.a": 4.4})
    st, _ = run(tmp_path, tgt, refine=False, extend_edges=False, passes=2)
    assert st["passes_run"] == 2 and st["rule"].startswith("27 Oct") and not st["grids"]
    assert st["geometry"]["cocoons"]["a"] == pytest.approx(3.0)                              # stuck on the edge of the fixed grid
    assert st["history"][-1]["steps_moved"] <= 1 and all("grid" in h for h in st["history"])


def test_a_finished_old_rule_file_is_not_touched_without_resume_and_continues_with_it(tmp_path):
    tgt = target_near_published(**{"cocoon.a": 4.4})
    old, out = run(tmp_path, tgt, refine=False, extend_edges=False, passes=2)
    old = {k: v for k, v in old.items() if k not in ("rule", "coarse_done", "grids", "passes_run", "params_at_edge", "params_at_limit",
                                                       "max_passes", "outline")}
    old["finished"] = True                                                                   # as the 27 Oct scan wrote it
    same, _ = run(tmp_path, tgt, st=copy.deepcopy(old), refine=False)
    assert same["geometry"] == old["geometry"] and "rule" not in same
    cont, _ = run(tmp_path, tgt, st=copy.deepcopy(old), refine=False, resume=True, max_passes=6)
    assert cont["rule"].startswith("28 Oct") and abs(cont["geometry"]["cocoons"]["a"] - 4.4) <= 2.0 / 6 + 1e-9
    assert "resumed_from" in cont


def test_refinement_improves_within_one_fine_step_and_keeps_the_coarse_result(tmp_path):
    tgt = target_near_published(**{"cocoon.a": 2.37, "inner.b": 4.01, "cocoon.pitch": 41.3})
    coarse, _ = run(tmp_path, tgt, refine=False)
    st, out = run(tmp_path, tgt, st=copy.deepcopy(coarse), refine=True)
    rf = st["refine"]
    assert rf["finished"] and rf["converged"] and rf["passes_run"] >= 2 and st["finished"]
    assert st["coarse"]["geometry"] == coarse["geometry"] and st["coarse"]["m2lnL_final"] == coarse["m2lnL_final"]
    assert st["m2lnL_final"] <= coarse["m2lnL_final"] and rf["delta_refined_minus_coarse"] <= 0
    assert abs(st["geometry"]["cocoons"]["a"] - 2.37) <= (2.0 / 6) / 3 + 1e-9
    assert abs(st["geometry"]["cocoons"]["pitch"] - 41.3) <= 10.0 / 3 + 1e-9
    again, _ = run(tmp_path, tgt, st=copy.deepcopy(st), refine=True)
    assert again["refine"] == st["refine"] and again["geometry"] == st["geometry"]            # a second call does nothing


def test_refinement_respects_the_limits(tmp_path):
    tgt = target_near_published(**{"cocoon.ratio": 0.3})
    st, _ = run(tmp_path, tgt, refine=True)
    assert st["geometry"]["cocoons"]["south_over_north"] == pytest.approx(1.0)
    assert "cocoon.ratio" in st["refine"]["params_at_limit"]


def test_each_outline_is_refined_from_the_same_coarse_geometry_and_compared_best_against_best(tmp_path):
    offsets = {"Su2010": {"cocoon.a": 0.5}, "hand": {"cocoon.a": -0.4}}
    tgt = target_near_published(**{"cocoon.a": 2.8})
    main, _ = run(tmp_path, tgt, refine=False)
    results = {}
    for o in ("E", "Su2010", "hand"):
        if o == "E":
            st, _ = run(tmp_path, tgt, st=copy.deepcopy(main), refine=True, offsets=offsets, outline="E")
        else:
            st0 = cz.outline_start_state(main, "chz2d_scan_2d.json", o)
            assert st0["geometry"] == main["geometry"] and st0["outline"] == o and st0["coarse_done"]
            st, _ = run(tmp_path, tgt, st=st0, refine=True, offsets=offsets, outline=o)
        results[o] = st
        assert st["coarse"]["geometry"] == main["geometry"]                                  # the same coarse start
    assert abs(results["Su2010"]["geometry"]["cocoons"]["a"] - 3.3) <= 0.2
    assert abs(results["hand"]["geometry"]["cocoons"]["a"] - 2.4) <= 0.2
    assert abs(results["E"]["geometry"]["cocoons"]["a"] - 2.8) <= 0.2
    assert all(r["m2lnL_final"] < 0.2 for r in results.values())                              # each is best for its own outline


def test_an_interrupted_scan_resumes_to_the_same_result(tmp_path):
    tgt = target_near_published(**{"cocoon.a": 4.4, "inner.b": 6.0})
    full, _ = run(tmp_path, tgt, refine=True)
    out = tmp_path / "scan.json"
    out.unlink()
    st = fresh_state()
    with pytest.raises(RuntimeError):
        cz.drive_scan(st, out, factory(tgt, fail_after=40), log=lambda *a: None)
    saved = json.loads(out.read_text())
    assert not saved["finished"] and saved["position"] != [0, 0]
    done, _ = run(tmp_path, tgt, st=saved)
    assert done["geometry"] == full["geometry"] and done["m2lnL_final"] == pytest.approx(full["m2lnL_final"])


def test_outline_state_needs_a_finished_coarse_scan_on_disk(tmp_path):
    P = {"results": tmp_path}
    with pytest.raises(SystemExit, match="coarse scan has not finished"):
        cz.scan_geometry(P, "2d", outline="Su2010")


# ------------------------------------------------------------------ scan_geometry glue with a fake renderer and a fake bin fit

class FakeRenderer:
    def __init__(self, P, nside=32, log=print):
        n = 6
        self.l, self.b = np.meshgrid(np.linspace(-40, 40, n), np.linspace(-45, 45, n))
        self.grid = type("G", (), {"roi_c": staticmethod(lambda: np.ones((n, n), bool))})()

    def spatial(self, fn):
        return np.asarray(fn(self.l, self.b), float)

    def render(self, smap):
        return np.stack([smap] * cz.NBIN)


@pytest.fixture
def fake_products(tmp_path, monkeypatch):
    from astropy.io import fits
    n = 6
    (tmp_path / "res").mkdir()
    fits.PrimaryHDU(np.ones((cz.NBIN, n, n), np.float32)).writeto(tmp_path / "c.fits")
    fits.PrimaryHDU(np.ones((cz.NBIN, n, n), np.uint8)).writeto(tmp_path / "m.fits")
    monkeypatch.setattr(cz, "FastRenderer", FakeRenderer)
    monkeypatch.setattr(cz, "base_for", lambda fg: ["gas"])
    monkeypatch.setattr(cz, "load_template", lambda P, name: (np.ones((cz.NBIN, n, n)), {"bins": []}))
    monkeypatch.setattr(cz, "penalties", lambda *a, **k: {})
    monkeypatch.setattr(cs, "fit_bin", lambda d, Pm, labels, pen: {"m2lnL": float((Pm[-2].sum() - 5.0) ** 2 + (Pm[-1].sum() - 4.0) ** 2
                                                                                  + 0.01 * Pm[-3].sum()), "success": True})
    monkeypatch.setattr(cs, "PARAMS", {"cocoon.ratio": ("cocoons", "south_over_north", 10.0, "rel"),
                                        "inner.b": ("inner", "b", 4.3, "rel")})
    return {"results": tmp_path / "res", "ccube": tmp_path / "c.fits", "mask": tmp_path / "m.fits"}


def test_scan_geometry_runs_the_new_rule_end_to_end_and_per_outline(fake_products):
    P = fake_products
    st = cz.scan_geometry(P, "2d", nside=8, log=lambda *a: None)
    main = P["results"] / "chz2d_scan_2d.json"
    assert main.exists() and st["finished"] and st["coarse_done"] and st["refine"]["finished"]
    assert "m2lnL_published" in st and set(st["edges_m2lnL"]) == {"E", "Su2010", "hand"} and "coarse" in st
    assert st["rule"].startswith("28 Oct")
    with pytest.raises(SystemExit):                                          # per-outline files need the coarse E scan first
        cz.scan_geometry({"results": P["results"] / "nowhere"}, "2d", outline="hand")
    for o in ("Su2010", "hand"):
        so = cz.scan_geometry(P, "2d", nside=8, log=lambda *a: None, outline=o)
        f = P["results"] / f"chz2d_scan_2d_{o}.json"
        assert f.exists() and so["outline"] == o and so["refine"]["finished"] and so["coarse"]["geometry"] == st["coarse"]["geometry"]
    again = cz.scan_geometry(P, "2d", nside=8, log=lambda *a: None)
    assert again["geometry"] == st["geometry"] and again["refine"] == st["refine"]


def test_scan_geometry_27_oct_rule_and_no_refine(fake_products):
    P = fake_products
    st = cz.scan_geometry(P, "2d", nside=8, passes=2, log=lambda *a: None, extend_edges=False, refine=False)
    assert st["finished"] and st["passes_run"] == 2 and "refine" not in st and st["rule"].startswith("27 Oct")
