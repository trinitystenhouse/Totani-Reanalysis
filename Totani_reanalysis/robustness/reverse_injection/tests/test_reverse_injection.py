"""reverse_injection.py: mock arithmetic, gates, refusal, peak and fraction arithmetic, and the fitter on a synthetic sky."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reverse_injection as ri  # noqa: E402


def synthetic(ny=40, nx=50, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:ny, :nx]
    mus = [3.0 + 0.5 * np.sin(xx / (7.0 + 3 * j)) * np.cos(yy / (5.0 + j)) + 0.4 * j for j in range(3)]
    mask = rng.random((ny, nx)) > 0.2
    data = rng.poisson(10.0, (ny, nx)).astype(float)
    return mus, mask, data


def test_halo_zero_mock_reproduces_the_generator_model_in_the_fit_pixels():
    mus, mask, data = synthetic()
    f = np.array([1.3, 0.7, 0.4])
    model = sum(fj * m for fj, m in zip(f, mus))
    halo = mus[2]
    truth = ri.injected_truth(model, halo, 0.0)
    assert np.allclose(truth, ri.clip_truth(model))
    mock = ri.overlay(data, truth, mask)
    assert np.allclose(mock[mask], model[mask])                   # the generator's counts, noiseless
    assert np.array_equal(mock[~mask], data[~mask])               # pixels outside the mask keep the data


def test_injected_halo_adds_the_template_and_clips_at_zero():
    mus, mask, _ = synthetic()
    model = 2.0 * mus[0]
    t = ri.injected_truth(model, mus[1], 0.4)
    assert np.allclose(t, model + 0.4 * mus[1])
    assert ri.injected_truth(np.full((2, 2), -1.0), np.ones((2, 2)), 0.5).min() == 0.0


def test_overlay_matches_null_mocks_build_mock_when_available():
    nm_dir = Path(__file__).resolve().parents[2] / "null_mocks"
    sys.path.insert(1, str(nm_dir))
    try:
        import null_mocks as nm
    except Exception:
        pytest.skip("null_mocks (and its imports) not importable here")
    mus, mask, data = synthetic()
    truth = ri.clip_truth(1.3 * mus[0])
    cube = np.stack([data, data])
    got, _ = nm.build_mock(cube, {1: (truth, mask, data)})
    assert np.allclose(got[1], ri.overlay(data, truth, mask)) and np.array_equal(got[0], data)


def _write_gate(work: Path, ok: bool):
    work.mkdir(parents=True, exist_ok=True)
    (work / "gate.json").write_text(json.dumps({"pass": ok}))


def test_report_refuses_unless_the_gates_passed(tmp_path):
    with pytest.raises(SystemExit):
        ri.require_gate(tmp_path)                                  # no gate.json
    _write_gate(tmp_path, False)
    with pytest.raises(SystemExit):
        ri.require_gate(tmp_path)                                  # failed gate
    _write_gate(tmp_path, True)
    assert ri.require_gate(tmp_path)["pass"]

    class A:
        work = tmp_path / "other"
    _write_gate(A.work, False)
    with pytest.raises(SystemExit):
        ri.cmd_report(A)                                           # report itself refuses before reading anything


def test_gate_v0_boundaries():
    ok = ri.gate_v0({4: 0.01, 5: -0.01, 6: 0.0})
    assert ok["pass"]
    bad = ri.gate_v0({4: 0.0, 5: 0.0101, 6: 0.0})
    assert not bad["pass"] and [r["pass"] for r in bad["rows"]] == [True, False, True]


def test_gate_v1_boundaries():
    inj = {4: 0.30, 5: 0.40, 6: 0.20}
    assert ri.gate_v1({4: 0.329, 5: 0.361, 6: 0.20}, inj)["pass"]        # just inside 10 %
    g = ri.gate_v1({4: 0.30, 5: 0.40, 6: 0.17}, inj)                    # 15 % low in k06
    assert not g["pass"] and g["rows"][2]["rel_diff"] == pytest.approx(0.15)


def _ind(vals):
    return {k: v for k, v in zip(ri.ALL_BINS, vals)}


def test_peak_bin_and_fraction_arithmetic():
    data = _ind([0.1, 0.1, 0.1, 0.2, 0.3, 0.4, 0.3, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0])         # 10-40 sum 1.0, peak k05
    ind = _ind([0.0, 0.0, 0.0, 0.1, 0.2, 0.3, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])          # 10-40 sum 0.6, peak k05
    s = ri.summarise(ind, data)
    assert s["peak_bin"] == 5 and s["data_peak_bin"] == 5
    assert s["induced_sum_10_40"] == pytest.approx(0.6) and s["data_sum_10_40"] == pytest.approx(1.0)
    assert s["fraction_of_data_10_40"] == pytest.approx(0.6)
    assert s["outcome_class"] == "peak_k05_ge_half" and "60%" in s["statement"]
    low = ri.summarise(_ind([0, 0, 0, 0.05, 0.1, 0.2, 0.05, 0, 0, 0, 0, 0, 0]), data)      # sum 0.35
    assert low["outcome_class"] == "peak_k05_lt_half" and "35%" in low["statement"]
    other = ri.summarise(_ind([0, 0, 0, 0.1, 0.4, 0.2, 0.1, 0, 0, 0, 0, 0, 0]), data)      # peaks in k04
    assert other["peak_bin"] == 4 and other["outcome_class"] == "no_k05_peak" and "k04" in other["statement"]
    assert "consistency not detection" in s["statement"]


def test_half_is_inclusive_and_negative_peak_is_signed():
    data = _ind([0, 0, 0, 0, 0.5, 0.5, 0, 0, 0, 0, 0, 0, 0])
    exactly = ri.summarise(_ind([0, 0, 0, 0, 0.2, 0.3, 0, 0, 0, 0, 0, 0, 0]), data)         # fraction 0.5
    assert exactly["outcome_class"] == "peak_k05_ge_half"
    neg = ri.summarise(_ind([-0.1] * 13), data)                                              # all negative: argmax is k00
    assert neg["peak_bin"] == 0 and neg["outcome_class"] == "no_k05_peak"


def test_fit_arrays_recovers_a_planted_halo_on_a_synthetic_sky():
    pytest.importorskip("scipy")
    paths = ri.default_paths()
    try:
        rg, _tio, _b = ri.setup_imports(paths)
    except Exception as exc:                                       # pragma: no cover
        pytest.skip(f"run_global_fit not importable: {exc}")
    rng = np.random.default_rng(1)
    npix = 4000
    t = np.abs(rng.normal(1.0, 0.3, (4, npix))) * np.array([[20.0], [8.0], [3.0], [5.0]])
    true = np.array([1.2, 0.8, 0.4, 0.6])                          # gas, iso, halo, fb_neg magnitude (pos for the test)
    labels = ["gas", "iso", "nfw_test", "ps"]
    d = true @ t
    res = ri.fit_arrays(rg, d, t, np.full(npix, 1.0e8), 2.0e4, labels, ["nfw", "fb_neg"])
    assert np.allclose(res["theta"], true, rtol=1e-3, atol=1e-3)
    assert res["success"] and res["npix"] == npix
