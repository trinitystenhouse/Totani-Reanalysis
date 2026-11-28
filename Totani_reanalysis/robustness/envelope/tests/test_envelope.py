"""envelope.py with a fake registry, fake gates and a fake reader: members, gating, N/tau, sidebands, markdown."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import envelope as ev  # noqa: E402

TAG = "44c35636"
RUNS = ["r2_mask_default", "r2_fig4_edep", "r2_cholis_ii_data", "r2_cholis_ii_nohalo_data",
        f"r2_chzb_{TAG}_ii_fig6", f"r2_chzb_{TAG}_ii_nohalo_fig6", f"r2_chzb_{TAG}_ii_asimov_fig6",
        f"r2_chzb_{TAG}_ii_sa50_r12", f"r2_chzb_{TAG}_ii_nohalo_sa50_r12", f"r2_chzb_{TAG}_ii_asimov_sa50_r12",
        "r2_env_so_z6_ours_halo", "r2_env_so_z6_ours_nohalo", f"r2_env_so_z6_chzb{TAG}_halo", f"r2_env_so_z6_chzb{TAG}_nohalo",
        "r2_g3d_own_sa50_r12", "r2_g3d_nohalo_sa50_r12", "r2_g3d_asimov_sa50_r12",
        "r2_g3d_own_sa100", "r2_g3d_nohalo_sa100", "r2_g3d_asimov_sa100",
        "r2_cholis3d_ii_sa50_r12", "r2_cholis3d_ii_nohalo_sa50_r12", "r2_cholis3d_asimov_ii",
        "r2_chzb_a179500e_ii_sa50_r12", "r2_chzb_a179500e_ii_nohalo_sa50_r12", "r2_chzb_a179500e_ii_asimov_sa50_r12",
        "r2_env_giem_ours_halo"]                                 # giem has no no-halo twin: not a member


def fake_reg():
    return {"tests": {"X": {"runs": {r: "0-12" for r in RUNS}}}}


def checks_gate(ok_checks):
    passes = {("check", "CHZB44", f"r2_chzb_{TAG}_ii_asimov_fig6"): True,
              ("check", "CHZB44", f"r2_chzb_{TAG}_ii_asimov_sa50_r12"): True,
              ("test", "C"): True, ("test", "A8F"): True, ("test", "A8"): True}
    passes.update({k: True for k in ok_checks})
    return ev.GateBook(passes, checks={"CHZB44": [f"r2_chzb_{TAG}_ii_asimov_fig6", f"r2_chzb_{TAG}_ii_asimov_sa50_r12"]})


class FakeM:
    """Per run: halo coefficient (p16, p50, p84) per bin and loglike_ml per bin. Records every run it is asked to read."""
    HALO = "halo"

    def __init__(self, data):
        self.data, self.read = data, []

    def present_bins(self, run, bins):
        self.read.append(run)
        return [k for k in bins if k in self.data.get(run, {})]

    def coef(self, run, k, label):
        self.read.append(run)
        r = self.data.get(run, {}).get(k)
        return None if r is None or r[0] is None else np.array(r[0])

    def load(self, run, k):
        self.read.append(run)
        r = self.data.get(run, {}).get(k)
        return None if r is None else {"loglike_ml": r[1]}

    def two_dlnl(self, a, b, bins):
        self.read.extend([a, b])
        return {k: 2 * (self.data[a][k][1] - self.data[b][k][1]) for k in bins if k in self.data.get(a, {}) and k in self.data.get(b, {})}

    def spectrum(self, sky, run, label, tag, bins=()):
        self.read.append(run)
        ks = [k for k in bins if self.data.get(run, {}).get(k, (None,))[0] is not None]
        if not ks:
            return None
        E = np.array([sky.ectr[k] / 1e3 for k in ks])
        q = np.array([self.data[run][k][0] for k in ks]) * 1e-4
        return E, q[:, 0], q[:, 1], q[:, 2]


SKY = SimpleNamespace(ectr=np.array([1.5e3, 2.6e3, 4.3e3, 7.3e3, 12.3e3, 20.8e3, 35.1e3, 59.2e3, 100e3, 169e3, 285e3, 482e3, 814e3]))


def pair(halo_c, ll_halo, ll_no, bins=range(13)):
    h = {k: ((halo_c * 0.9, halo_c, halo_c * 1.1), ll_halo - k) for k in bins}
    n = {k: (None, ll_no - k) for k in bins}
    return h, n


def make_data():
    d = {}
    for halo, no, c, lh, ln in [("r2_mask_default", "r2_fig4_edep", 0.40, 1000.0, 500.0),
                                 (f"r2_chzb_{TAG}_ii_fig6", f"r2_chzb_{TAG}_ii_nohalo_fig6", 0.20, 800.0, 700.0),
                                 ("r2_g3d_own_sa50_r12", "r2_g3d_nohalo_sa50_r12", 0.30, 900.0, 600.0)]:
        d[halo], d[no] = pair(c, lh, ln)
    return d


def reader(data, n_tau=None):
    m = FakeM(data)
    return ev.Reader(M=m, sky=SKY, n_tau=n_tau or {}), m


def test_members_are_built_from_the_registry_runs():
    ms = ev.members_from_registry(fake_reg())
    ids = [m["id"] for m in ms]
    assert ids[0] == "fig6/ours" and ids[:3] == ["fig6/ours", "fig6/cholis_public", "fig6/cholis_44c35636"]
    assert "giem/ours" not in ids                                           # no no-halo twin in the registry
    assert {"so_z6/ours", "so_z6/cholis_44c35636", "sa50_r12/ours", "sa50_r12/cholis_public", "sa50_r12/cholis_44c35636",
            "sa50_r12/cholis_a179500e", "sa100/ours"} <= set(ids)
    fam = [m["family"] for m in ms]
    assert fam == sorted(fam, key=ev.FAMILY_ORDER.index)
    by = {m["id"]: m for m in ms}
    assert by["sa100/ours"]["family"] == "v57 other" and ev.D2 in by["sa100/ours"]["caveats"]
    assert ev.C1 in by["so_z6/cholis_44c35636"]["caveats"] and by["fig6/cholis_public"]["preliminary"]
    assert by["fig6/cholis_44c35636"]["gate_rule"] == ("check", "CHZB44", f"r2_chzb_{TAG}_ii_asimov_fig6")
    assert by["so_z6/ours"]["gate_rule"] == ("env",)


def test_ungated_members_are_pending_and_never_read():
    gates = checks_gate([("check", "D3", "r2_g3d_asimov_sa50_r12")])
    rd, m = reader(make_data())
    env = ev.build(fake_reg(), gates, rd)
    pend = {p["id"]: p["waits_on"] for p in env["pending"]}
    assert "sa100/ours" in pend and "no gate defined" in pend["sa100/ours"][0]
    assert "sa50_r12/cholis_a179500e" in pend
    for row in env["members"]:
        if row["gate"]["status"] == "pending":
            assert "halo_coefficient" not in row and "two_dlnl" not in row and "spectrum_e2dnde" not in row
    assert "r2_g3d_own_sa100" not in m.read and f"r2_chzb_a179500e_ii_sa50_r12" not in m.read
    assert "r2_g3d_own_sa50_r12" in m.read                                   # the gated one was read


def test_env_rule_waits_on_every_chzb44_gate():
    passes = {("check", "CHZB44", f"r2_chzb_{TAG}_ii_asimov_fig6"): True,
              ("check", "CHZB44", f"r2_chzb_{TAG}_ii_asimov_sa50_r12"): False}
    g = ev.GateBook(passes, checks={"CHZB44": [f"r2_chzb_{TAG}_ii_asimov_fig6", f"r2_chzb_{TAG}_ii_asimov_sa50_r12"]})
    ok, waits = g.resolve(("env",))
    assert not ok and waits == [f"CHZB44 gate r2_chzb_{TAG}_ii_asimov_sa50_r12"]
    assert ev.GateBook({}, checks={}).resolve(("env",))[0] is False


def test_numbers_of_a_gated_member():
    rd, _ = reader(make_data(), {("r2_mask_default", k): 80.0 for k in range(13)} | {("r2_fig4_edep", k): 70.0 for k in range(13)})
    env = ev.build(fake_reg(), checks_gate([]), rd)
    row = next(r for r in env["members"] if r["id"] == "fig6/ours")
    assert row["gate"]["status"] == "pass" and row["halo_coefficient"]["k05"] == pytest.approx([0.36, 0.40, 0.44])
    # 2 Delta lnL = 2 (1000 - k - (500 - k)) = 1000 per bin
    assert row["two_dlnl"]["band_10_40"] == 3000.0 and row["two_dlnl"]["all_common_bins_sum"] == 13000.0
    assert row["n_tau_halo"]["min"] == 80.0 and row["n_tau_nohalo"]["min"] == 70.0 and not row["n_tau_halo"]["unknown"]
    assert len(row["spectrum_e2dnde"]["E_GeV"]) == 13 and row["spectrum_e2dnde"]["p50"][5] == pytest.approx(0.40e-4)


def test_unconverged_bin_is_not_quoted_and_unknown_n_tau_is_flagged():
    nt = {("r2_mask_default", k): 80.0 for k in range(13)}
    nt[("r2_mask_default", 5)] = 33.0                                          # k05 unconverged
    rd, _ = reader(make_data(), nt)                                           # r2_fig4_edep has no logs at all
    row = next(r for r in ev.build(fake_reg(), checks_gate([]), rd)["members"] if r["id"] == "fig6/ours")
    assert "k05" not in row["halo_coefficient"] and row["not_quoted_unconverged"]["halo"] == [5]
    assert row["two_dlnl"]["band_10_40"] is None and 5 not in row["two_dlnl"]["common_bins"]
    assert 20.76 not in [round(e, 2) for e in row["spectrum_e2dnde"]["E_GeV"]] and len(row["spectrum_e2dnde"]["E_GeV"]) == 12
    assert row["n_tau_nohalo"]["unknown"] == list(range(13))
    md = ev.to_markdown(ev.build(fake_reg(), checks_gate([]), rd))
    assert "halo N/tau < 50 in k05 (not quoted)" in md and "nohalo N/tau unknown in 13 bins" in md


def test_sideband_comparison_between_sets():
    rd, _ = reader(make_data())
    env = ev.build(fake_reg(), checks_gate([]), rd)
    sb = env["sidebands"]["fig6"]
    assert sb["reference_set"] == "ours" and set(sb["sets"]) == {"ours", "cholis_44c35636"}
    # no-halo loglike per bin: ours 500-k, chz 700-k. -2 lnL over k00-k02 = -2 (3*500 - 3) and -2 (3*700 - 3)
    assert sb["sets"]["ours"]["k00_k02"]["minus2lnL"] == -2 * (1500 - 3)
    assert sb["sets"]["cholis_44c35636"]["k00_k02"]["minus_reference"] == pytest.approx(-2 * 600)
    assert sb["lowest_k00_k02"] == "cholis_44c35636" and sb["lowest_k08_k12"] == "cholis_44c35636"


def test_sideband_sum_is_none_when_a_bin_is_missing():
    d = make_data()
    del d["r2_fig4_edep"][9]
    rd, _ = reader(d)
    row = next(r for r in ev.build(fake_reg(), checks_gate([]), rd)["members"] if r["id"] == "fig6/ours")
    assert row["sidebands"]["k08_k12"] is None and row["sidebands"]["k08_k12_missing"] == [9]
    assert row["sidebands"]["k00_k02"] is not None


def test_range_skips_not_admissible_members_and_markdown_lists_pending():
    adm = {"default": "admissible, PROPOSED", "members": {"fig6/ours": "not admissible (test label)"}}
    rd, _ = reader(make_data())
    env = ev.build(fake_reg(), checks_gate([("check", "D3", "r2_g3d_asimov_sa50_r12")]), rd, adm)
    rg = env["range_10_40_halo_k05"]
    assert rg["min"] == pytest.approx(0.20) and rg["max"] == pytest.approx(0.30) and rg["n_members"] == 2
    md = ev.to_markdown(env)
    assert md.index("fig6/ours") < md.index("sa50_r12/ours")                      # fig6 first
    assert "pending: no gate defined for r2_g3d_asimov_sa100 in D3" in md and "not admissible (test label)" in md
    assert "## Sidebands" in md and ev.SIDEBAND_NOTE in md


# ------------------------------------------------------------------ 2D IEM grid members (24 Nov 2026)

def test_grid_runs_become_2d_members_with_the_env_gate_and_the_k00_k09_caveat():
    reg = {"tests": {"X": {"runs": {r: "0-12" for r in RUNS}},
                     "SCAN10": {"runs": {"r2_scan10_sl_z4_rho2": "0-9", "r2_scan10_sl_z4_nohalo": "0-9",
                                         "r2_scan10_sy_z6_c5_rho2": "0-9"}}}}      # sy_z6_c5 has no no-halo twin
    by = {m["id"]: m for m in ev.members_from_registry(reg)}
    m = by["sl_z4/ours"]
    assert m["grid"] and m["family"] == ev.GRID_FAMILY and m["gate_rule"] == ("env",)
    assert (m["halo_run"], m["nohalo_run"]) == ("r2_scan10_sl_z4_rho2", "r2_scan10_sl_z4_nohalo")
    assert ev.GRID_CAVEAT in m["caveats"] and not ev.is_3d("sl_z4")
    assert "sy_z6_c5/ours" not in by
    assert not any(x["grid"] for i, x in by.items() if i != "sl_z4/ours")
    fams = [x["family"] for x in ev.members_from_registry(reg)]
    assert fams.index(ev.GRID_FAMILY) > max(i for i, f in enumerate(fams) if f == "2D band edge")


def test_grid_family_never_catches_the_existing_foregrounds():
    for fg in ("fig6", "so_z6", "giem", "sa0", "sa0_f98", "sa0_r12", "sa50", "sa50_f98", "sa50_r12", "sa50std",
               "sa100", "sa100_f98", "sa100_r12"):
        assert ev.family_of(fg) != ev.GRID_FAMILY
    for fg in ("sl_z10", "sl_z6_c5", "sl_z6_r20", "sl_z6_tinf", "ss_z4", "sy_z6"):
        assert ev.family_of(fg) == ev.GRID_FAMILY


def test_scan_aliases_and_alias_n_tau(tmp_path):
    target = tmp_path / "iem_sl_z4_bubbles_reextracted_bcut10_rho2"
    target.mkdir()
    (tmp_path / "r2_scan10_sl_z4_rho2").symlink_to(target)
    (tmp_path / "r2_env_so_z6_ours_halo").mkdir()                  # not a scan run: ignored
    al = ev.scan_aliases(tmp_path)
    assert al == {"r2_scan10_sl_z4_rho2": "iem_sl_z4_bubbles_reextracted_bcut10_rho2"}
    nt = {("iem_sl_z4_bubbles_reextracted_bcut10_rho2", 5): 61.0, ("iem_sl_z4_bubbles_reextracted_bcut10_rho2", 6): 42.0,
          ("r2_scan10_sl_z4_rho2", 6): 55.0, ("other", 5): 1.0}
    out = ev.alias_n_tau(nt, al)
    assert out[("r2_scan10_sl_z4_rho2", 5)] == 61.0 and out[("r2_scan10_sl_z4_rho2", 6)] == 55.0   # a value under the alias wins
    assert out[("other", 5)] == 1.0 and nt.get(("r2_scan10_sl_z4_rho2", 5)) is None                 # input not modified
