"""Fit logs of run_r2.qsub jobs submitted with -N (D3 chains, R1/R2) are read for N/tau."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import collect_results as cr  # noqa: E402

LOG = ("task {t}: {run}  bin k={k}  (cfg)  host node\n"
       "autocorr status: converged (min N/tau=61.2)\n")


def test_patterns_from_registry():
    reg = cr.load_registry()
    pats = cr.fit_job_patterns(reg)
    assert pats[0] == reg["fit_job_name"]
    assert {"d3_own_*", "r2_R2", "r2_R2gate"} <= set(pats)


def test_scan_logs_reads_renamed_fit_jobs(tmp_path):
    (tmp_path / "r2_R2.o15306.5").write_text(LOG.format(t=5, run="r2_fbnegsub_data", k=3))
    (tmp_path / "d3_own_sa0.o15310.2").write_text(LOG.format(t=2, run="r2_g3d_own_sa0", k=1))
    (tmp_path / "r2_latband.o100.1").write_text(LOG.format(t=1, run="r2_mask_default", k=0))
    (tmp_path / "d3p_fits_sa0.o15309").write_text("d3_prep fits sa0\n")
    logs = cr.scan_logs(tmp_path, ["r2_latband", "r2_R2", "d3_own_*"])
    assert set(logs["fits"]) == {("r2_fbnegsub_data", 3), ("r2_g3d_own_sa0", 1), ("r2_mask_default", 0)}
    assert logs["fits"][("r2_fbnegsub_data", 3)]["n_tau"] == 61.2
    assert "d3p_fits_sa0" in logs["builds"]
    # a single name still works as before
    assert set(cr.scan_logs(tmp_path, "r2_latband")["fits"]) == {("r2_mask_default", 0)}


def test_local_logs_and_newest_wins(tmp_path):
    import os
    logs = cr.scan_logs(tmp_path / "none", ["r2_latband"])
    loc = tmp_path / "logs_local"
    loc.mkdir()
    (loc / "r2_cholis_ii_nohalo_data_k03.log").write_text(LOG.format(t=4, run="r2_cholis_ii_nohalo_data", k=3))
    (loc / "notes.txt").write_text("not a log")
    out = cr.scan_local_logs(loc, logs)
    r = out["fits"][("r2_cholis_ii_nohalo_data", 3)]
    assert r["n_tau"] == 61.2 and r["local"] and r["job"] == 0
    assert len(out["fits"]) == 1


def test_replacement_lookup():
    reg = {"replacements": {"r2_x:k12": {"run": "r2_x_long", "why": "longer"}, "r2_y:k01": "r2_y2"}}
    assert cr.replacement(reg, "r2_x", 12) == "r2_x_long"
    assert cr.replacement(reg, "r2_y", 1) == "r2_y2"
    assert cr.replacement(reg, "r2_x", 11) == "r2_x"
    assert cr.replacement({}, "r2_x", 12) == "r2_x"
    real = cr.load_registry()
    assert cr.replacement(real, "r2_cholis_iii_data", 12) == "r2_cholis_iii_data_long"
