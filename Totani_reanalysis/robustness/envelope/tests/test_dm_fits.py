"""dm_fits.py on synthetic spectra: the fit recovers a known WIMP, the gate refuses, bands and the Sun-position shift."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cascade_spectra"))
import dm_fits as d  # noqa: E402
import envelope as ev  # noqa: E402
from test_envelope import checks_gate, fake_reg  # noqa: E402

W = d._wp4()
ECTR = np.array([1.51, 2.55, 4.31, 7.28, 12.29, 20.76, 35.06, 59.22, 100.0, 168.9, 285.3, 481.9, 814.0])


def synth_rec(m=700.0, sigmav=1.0e-24, frac_err=0.1, channel="bb", scale=1.0, drop=()):
    """A halo_spectrum-style record whose spectrum is exactly the PPPC pole spectrum of (m, sigma v), 10% errors."""
    dnde = d.dnde_for(channel)
    t = W.pole_flux_ref(ECTR, m, dnde) * (sigmav / W.SIGMA_V_REF) * scale
    iso = np.full(13, 1e-4)
    f50 = t / iso
    rec = {"E_GeV": ECTR.copy(), "iso_target_e2": iso, "f_p50": f50.copy(), "f_p16": f50 * (1 - frac_err), "f_p84": f50 * (1 + frac_err)}
    for k in drop:
        for key in ("f_p50", "f_p16", "f_p84"):
            rec[key][k] = np.nan
    return rec


def test_fit_recovers_a_known_wimp_on_the_published_grid():
    halo = d.fit_arrays_from_rec(synth_rec(m=d.MASSES[70], sigmav=1.0e-24))
    b = d.scan(halo, d.MASSES, d.dnde_for("bb"))
    assert b["m"] == pytest.approx(d.MASSES[70]) and b["sigmav"] == pytest.approx(1.0e-24, rel=1e-6) and b["chi2"] < 1e-8
    assert sum(v["chi2"] for v in b["chi2_by_range"].values()) == pytest.approx(b["chi2"], abs=1e-12)


def test_scan_matches_wp4_scan_without_refinement_and_uses_the_published_grid():
    halo = d.fit_arrays_from_rec(synth_rec(m=612.0, sigmav=7e-25))
    halo["phi"] = halo["phi"] * (1 + 0.05 * np.sin(np.arange(halo["phi"].size)))        # make chi^2 non-zero
    ours = d.scan(halo, d.MASSES, d.dnde_for("WW"))
    theirs, *_ = W.scan(halo, d.MASSES, d.dnde_for("WW"), refine=False)
    assert ours["m"] == pytest.approx(theirs["m"]) and ours["chi2"] == pytest.approx(theirs["chi2"]) and ours["sigmav"] == pytest.approx(theirs["sigmav"])
    assert d.MASSES[0] == 20.0 and d.MASSES[-1] == 2000.0 and np.allclose(np.diff(d.MASSES), 1980 / 199)


def test_wwzz_default_is_two_cw4_on_shell():
    E = ECTR[3:]
    assert d.WWZZ_RATIO_DEFAULT == 1.21 and d.WWZZ_RATIO == 1.21
    f = 1.21 / 2.21
    mix = d.dnde_for("WWZZ")(E, 600.0)
    assert np.allclose(mix, f * W.pppc_dnde(E, 600.0, "WW") + (1 - f) * W.pppc_dnde(E, 600.0, "ZZ"))


def test_wwzz_ratio_two_is_the_old_two_to_one_mixture(monkeypatch):
    E = ECTR[3:]
    monkeypatch.setattr(d, "WWZZ_RATIO", 2.0)
    mix = d.dnde_for("WWZZ")(E, 600.0)
    assert np.array_equal(mix, (2.0 / 3.0) * W.pppc_dnde(E, 600.0, "WW") + (1.0 / 3.0) * W.pppc_dnde(E, 600.0, "ZZ"))
    assert d.wwzz_name() == "WW:ZZ = 2:1"


def test_fit_arrays_equal_halo_spectrum_fit_arrays():
    import halo_spectrum as HS
    rec = synth_rec(frac_err=0.2)
    rec["f_p50"][0] = -1e-3                                                     # a negative bin is dropped as in the paper
    spec = dict(rec, draws=np.zeros((2, 13)))
    ref = HS.fit_arrays(spec)
    mine = d.fit_arrays_from_rec(rec)
    for key in ("E", "phi", "sig", "k"):
        assert np.allclose(mine[key], ref[key])
    assert 0 not in mine["k"]                                                   # (a 700 GeV spectrum has no flux above 700 GeV either)


def test_unconverged_bins_are_left_out_of_the_fit():
    rec = synth_rec(m=1500.0)
    base = d.fit_arrays_from_rec(rec)["k"].tolist()
    assert base == list(range(13))
    assert d.fit_arrays_from_rec(rec, drop=(5, 9))["k"].tolist() == [k for k in base if k not in (5, 9)]


# ------------------------------------------------------------------ gate and refusal

def only_gates():
    """fig6/ours, fig6/cholis_public and sa50_r12/ours are gated, nothing else."""
    return ev.GateBook({("test", "C"): True, ("test", "A8F"): True, ("test", "A8"): True, ("check", "D3", "r2_g3d_asimov_sa50_r12"): True})


def _val_ok(**kw):
    return {"pass": True, "target": "brief", "checks": {}, "tolerance": "", "brief_criteria_pass": True, "published_scan_pass": True,
            "target_note": "", **kw}


class Loader:
    def __init__(self, recs):
        self.recs, self.calls = recs, []

    def __call__(self, run, bins, strict=True):
        self.calls.append(run)
        if run == "r2_R085_fig6":
            raise FileNotFoundError(run)                                              # not run yet
        return self.recs.get(run) or synth_rec(m=900.0, sigmav=4e-25)               # any other gated run: some spectrum


def test_a_failed_validation_reads_no_member(monkeypatch):
    monkeypatch.setattr(d, "validate", lambda loader, target="brief": {**_val_ok(), "pass": False})
    loader = Loader({})
    env = d.build(fake_reg(), checks_gate([]), {}, loader)
    assert env["status"].startswith("REFUSED") and env["members"] == [] and loader.calls == []
    assert "REFUSED" in d.to_markdown(env)


def test_default_target_is_the_published_scan_and_the_brief_criteria_stay_reported():
    import inspect
    assert inspect.signature(d.validate).parameters["target"].default == "published_scan"
    assert inspect.signature(d.build).parameters["target"].default == "published_scan"
    rec = synth_rec(m=d.MASSES[70], sigmav=9.7617e-25)
    v_pub, v_brief = d.validate(lambda run, bins, strict=True: rec), d.validate(lambda run, bins, strict=True: rec, "brief")
    assert v_pub["target"] == "published_scan" and v_brief["target"] == "brief"
    assert {"brief_criteria_pass", "published_scan_pass"} <= set(v_pub)
    assert v_pub["pass"] == v_pub["published_scan_pass"] and v_brief["pass"] == v_brief["brief_criteria_pass"]


def test_validate_flags_a_spectrum_that_is_not_the_paper_one():
    rec = synth_rec(m=d.MASSES[70], sigmav=9.7617e-25)                                       # bb-like, but not the paper's WW
    v = d.validate(lambda run, bins, strict=True: rec, "brief")
    assert not v["brief_criteria_pass"] and not v["pass"] and v["target"] == "brief"
    assert not d.validate(lambda run, bins, strict=True: rec)["pass"]                      # nor the published scan, by default


def _members_env(monkeypatch, n_tau=None, drop=()):
    monkeypatch.setattr(d, "validate", lambda loader, target="brief": _val_ok())
    recs = {"fig6": synth_rec(m=d.MASSES[70], sigmav=9.76e-25),
            "r2_mask_default": synth_rec(m=d.MASSES[70], sigmav=9.0e-25),
            "r2_cholis_ii_data": synth_rec(m=d.MASSES[70], sigmav=3.0e-25, drop=(0, 1, 2, 8, 9, 10, 11, 12)),     # partial
            "r2_g3d_own_sa50_r12": synth_rec(m=d.MASSES[60], sigmav=9.5e-25, drop=drop)}
    loader = Loader(recs)
    return d.build(fake_reg(), only_gates(), n_tau or {}, loader), loader


def test_members_partial_unconverged_and_ranges(monkeypatch):
    env, loader = _members_env(monkeypatch, n_tau={("r2_g3d_own_sa50_r12", 7): 31.0})
    by = {r["id"]: r for r in env["members"]}
    assert by["fig6/ours"]["complete"] and not by["fig6/cholis_public"]["complete"] and not by["sa50_r12/ours"]["complete"]
    assert by["sa50_r12/ours"]["bins_dropped_unconverged"] == [7] and 7 not in by["sa50_r12/ours"]["bins_in_fit"]
    assert by["fig6/cholis_public"]["note"].startswith("partial spectrum")
    assert set(env["ranges"]["bb"]) >= {"m", "sigmav", "R", "n_members"} and env["ranges"]["bb"]["n_members"] == 1      # only fig6/ours is complete
    assert "r2_g3d_own_sa100" not in loader.calls                                         # ungated: never read
    assert env["status"] == "validated" and any(p["id"] == "sa100/ours" for p in env["pending"])


def test_ranges_skip_inadmissible_and_report_the_edge_members(monkeypatch):
    monkeypatch.setattr(d, "validate", lambda loader, target="brief": _val_ok())
    recs = {"fig6": synth_rec(m=d.MASSES[70], sigmav=9.76e-25), "r2_mask_default": synth_rec(m=d.MASSES[70], sigmav=9.0e-25),
            "r2_g3d_own_sa50_r12": synth_rec(m=d.MASSES[40], sigmav=5.0e-25), "r2_cholis_ii_data": synth_rec(m=d.MASSES[90], sigmav=2e-25)}
    gates = only_gates()
    adm = {"members": {"fig6/cholis_public": "not admissible (test)"}}
    env = d.build(fake_reg(), gates, {}, Loader(recs), adm)
    rb = env["ranges"]["bb"]
    assert rb["n_members"] == 2 and rb["m"]["min_member"] == "sa50_r12/ours" and rb["m"]["max_member"] == "fig6/ours"
    assert rb["R"]["min"] <= rb["R"]["max"] and "R_total_band_paper_style" in rb


def test_paper_style_band_reproduces_the_published_band():
    # the published (first version) band has the dwarf J leg, now retired (26 Nov 2026): it is kept beside the new band
    b = d.paper_style_band(5.121, 0.375 * 5.121, 1.320 * 5.121)["total_quadrature_with_dwarf_leg_retired"]
    assert b[0] == pytest.approx(1.6, abs=0.05) and b[1] == pytest.approx(9.8, abs=0.05)


# ------------------------------------------------------------------ Sun position

def test_j_scale_changes_sigma_v_exactly_for_an_unchanged_spectrum():
    halo = d.fit_arrays_from_rec(synth_rec(m=d.MASSES[70]))
    a, b = d.scan(halo, d.MASSES, d.dnde_for("bb")), d.scan(halo, d.MASSES, d.dnde_for("bb"), d.J_POLE_R0_85 / d.J_POLE_R0_8)
    assert b["m"] == a["m"] and b["sigmav"] == pytest.approx(a["sigmav"] * d.J_POLE_R0_8 / d.J_POLE_R0_85, rel=1e-9)


def test_sun_position_is_pending_without_a_gated_converged_r085_fit():
    base = synth_rec(m=d.MASSES[70])
    fits = d.fit_all(d.fit_arrays_from_rec(base))
    assert d.sun_position(base, None, None, fits)["status"] == "pending"
    r085 = synth_rec(m=d.MASSES[70], scale=0.97)
    low = d.sun_position(base, r085, {4: 80.0, 5: 20.0, 6: 80.0}, fits)
    assert low["status"] == "pending" and "k05" in low["waits_on"]
    assert d.sun_position(base, r085, {4: 80.0, 5: 80.0}, fits)["status"] == "pending"      # k06 unknown counts as not met


def test_sun_position_shift_for_a_three_percent_lower_halo():
    base = synth_rec(m=d.MASSES[70], sigmav=1e-24)
    fits = d.fit_all(d.fit_arrays_from_rec(base))
    r085 = synth_rec(m=d.MASSES[70], sigmav=1e-24, scale=0.97)
    sp = d.sun_position(base, r085, {4: 80.0, 5: 80.0, 6: 80.0}, fits)
    assert sp["status"] == "computed" and sp["k04_k06_mean_ratio_R085_over_R08"] == pytest.approx(0.97)
    s = sp["shift"]["bb"]
    j = d.J_POLE_R0_8 / d.J_POLE_R0_85
    assert s["m_relative_shift"] == pytest.approx(0.0, abs=1e-9)                       # the spectrum shape is unchanged
    assert s["sigmav_relative_shift"] == pytest.approx(0.97 * j - 1, rel=1e-6)           # +11.7%: lower halo, smaller J
    assert "Via Lactea II profile held fixed" in sp["assumption"]


def test_a_fit_at_the_edge_of_the_mass_grid_is_flagged():
    edge = d.fit_all(d.fit_arrays_from_rec(synth_rec(m=d.MASSES[0], sigmav=1e-26, channel="tautau")), channels=("tautau",))
    mid = d.fit_all(d.fit_arrays_from_rec(synth_rec(m=d.MASSES[70])), channels=("bb",))
    assert edge["tautau"]["at_grid_edge"] is True and mid["bb"]["at_grid_edge"] is False


# ------------------------------------------------------------------ 2D IEM grid members (24 Nov 2026 rule)

def _grid_env(monkeypatch, n_tau=None, grid_drop=tuple(range(10, 13))):
    monkeypatch.setattr(d, "validate", lambda loader, target="brief": _val_ok())
    reg = fake_reg()
    reg["tests"]["SCAN10"] = {"runs": {"r2_scan10_ss_z10_rho2": "0-9", "r2_scan10_ss_z10_nohalo": "0-9"}}
    recs = {"fig6": synth_rec(m=d.MASSES[70], sigmav=9.76e-25), "r2_mask_default": synth_rec(m=d.MASSES[70], sigmav=9.0e-25),
            "r2_cholis_ii_data": synth_rec(m=d.MASSES[90], sigmav=2e-25, drop=(0, 1, 2, 8, 9, 10, 11, 12)),
            "r2_g3d_own_sa50_r12": synth_rec(m=d.MASSES[60], sigmav=9.5e-25),
            "r2_scan10_ss_z10_rho2": synth_rec(m=d.MASSES[20], sigmav=3e-25, frac_err=0.3, drop=grid_drop)}
    gates = only_gates()
    gates.passes[("check", "CHZB44", "r2_chzb_44c35636_ii_asimov_fig6")] = True
    gates.checks = {"CHZB44": ["r2_chzb_44c35636_ii_asimov_fig6"]}
    return d.build(reg, gates, n_tau or {}, Loader(recs))


def test_a_grid_member_with_k00_k09_enters_m_sigmav_and_R_but_no_chi2_nu_range(monkeypatch):
    env = _grid_env(monkeypatch)
    by = {r["id"]: r for r in env["members"]}
    g = by["ss_z10/ours"]
    assert g["grid"] and not g["complete"] and g["in_ranges"] and not g["chi2_nu_comparable"] and g["bins_in_fit"] == list(range(10))
    assert by["fig6/ours"]["in_ranges"] and by["fig6/ours"]["chi2_nu_comparable"]
    assert not by["fig6/cholis_public"]["in_ranges"]                         # the partial 13-bin rule is unchanged
    rb = env["ranges"]["bb"]
    n13 = sum(r["complete"] and not r["inadmissible"] for r in env["members"])
    assert rb["n_members"] == n13 + 1 and rb["m"]["min_member"] == "ss_z10/ours"
    assert rb["chi2_nu"]["n_members"] == n13 and rb["chi2_nu"]["excluded_not_comparable"] == ["ss_z10/ours"]
    assert "ss_z10/ours" not in (rb["chi2_nu"]["min_member"], rb["chi2_nu"]["max_member"])
    assert "chi^2/nu not comparable" in d.to_markdown(env)


def test_a_grid_member_missing_a_bin_or_unconverged_stays_out(monkeypatch):
    env = _grid_env(monkeypatch, grid_drop=(3, 10, 11, 12))
    assert not {r["id"]: r for r in env["members"]}["ss_z10/ours"]["in_ranges"]
    env = _grid_env(monkeypatch, n_tau={("r2_scan10_ss_z10_rho2", 5): 40.0})
    g = {r["id"]: r for r in env["members"]}["ss_z10/ours"]
    assert g["bins_dropped_unconverged"] == [5] and not g["in_ranges"]
    n13 = sum(r["complete"] and not r["inadmissible"] for r in env["members"])
    assert env["ranges"]["bb"]["n_members"] == n13 and "excluded_not_comparable" not in env["ranges"]["bb"]["chi2_nu"]


def test_ranges_of_an_older_file_without_the_new_keys_are_unchanged():
    f = {"bb": {"m_GeV": 700.0, "sigmav_cm3s": 1e-24, "R": 5.0, "chi2_nu": 7.5}}
    rows = [{"id": "a", "complete": True, "inadmissible": False, "fits": f},
            {"id": "b", "complete": False, "inadmissible": False, "fits": {"bb": {**f["bb"], "m_GeV": 100.0}}}]
    rb = d.ranges(rows, {})["bb"]
    assert rb["n_members"] == 1 and rb["m"]["min"] == 700.0 and "excluded_not_comparable" not in rb["chi2_nu"]
