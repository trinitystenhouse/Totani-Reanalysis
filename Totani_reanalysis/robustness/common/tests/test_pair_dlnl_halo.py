"""pair_dlnl_report.py --pair-halo: a per-pair halo label, default unchanged."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pair_dlnl_report as P  # noqa: E402

R085 = "nfw_NFW_g1_rho2_rs21_R08.5_rvir402_ns2048_normpole_pheno_psf"


def run(monkeypatch, tmp_path, extra):
    seen = []
    monkeypatch.setattr(P.M, "two_dlnl", lambda a, b, bins: {k: 1.0 for k in bins})

    def coef(run, k, label):
        seen.append((run, k, label))
        return (0.9, 1.0, 1.1) if label in (P.M.HALO, R085) else None
    monkeypatch.setattr(P.M, "coef", coef)
    out = tmp_path / "o.json"
    P.main(["--pair", "a=r2_x:r2_y", "--pair", "b=r2_R085_x:r2_y", "--bins", "4-6", "--out", str(out), *extra])
    return json.loads(out.read_text()), seen


def test_default_uses_one_label_for_every_pair(monkeypatch, tmp_path):
    res, seen = run(monkeypatch, tmp_path, [])
    assert {l for _, _, l in seen} == {P.M.HALO}
    assert "halo_label_of_A" not in res["pairs"]["a"]


def test_pair_halo_overrides_only_that_pair(monkeypatch, tmp_path):
    res, seen = run(monkeypatch, tmp_path, ["--pair-halo", f"b={R085}"])
    assert {(r, l) for r, _, l in seen} == {("r2_x", P.M.HALO), ("r2_R085_x", R085)}
    assert res["pairs"]["b"]["halo_label_of_A"] == R085 and sorted(res["pairs"]["b"]["halo_p16_p50_p84_of_A"]) == ["k04", "k05", "k06"]
    assert res["pairs"]["a"]["band_10_40"] == 3.0 and "halo_label_of_A" not in res["pairs"]["a"]
