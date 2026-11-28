"""The R085 (Sun-position) registry entry matches its brief and the config script, and stays out of the envelope lists."""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import collect_results as cr  # noqa: E402

REG = cr.load_registry()
T = REG["tests"]["R085"]
NEW = "nfw_NFW_g1_rho2_rs21_R08.5_rvir402_ns2048_normpole_pheno_psf"
SCRIPT = cr.YEAR2 / REG["paths"]["staging"] / "jobs" / "make_r085_configs.py"


def test_entry_matches_the_brief():
    assert T["category"] == "sun_position" and T["dir"] == "sun_position"
    assert T["runs"] == {"r2_R085_fig6": "4-6", "r2_R085_chzb44c35636_fig6": "4-6"}
    assert T["gate"]["type"] == "convergence" and T["gate"]["min_n_tau"] == 50
    argv = T["report"][0]["argv"]
    pairs = [argv[i + 1] for i, a in enumerate(argv) if a == "--pair"]
    assert pairs == ["r085_fig6=r2_R085_fig6:r2_fig4_edep", "r0_fig6=r2_mask_default:r2_fig4_edep",
                     "r085_chz=r2_R085_chzb44c35636_fig6:r2_chzb_44c35636_ii_nohalo_fig6",
                     "r0_chz=r2_chzb_44c35636_ii_fig6:r2_chzb_44c35636_ii_nohalo_fig6"]
    assert argv[argv.index("--bins") + 1] == "4-6" and argv[-1] == "{out}/R085_check.json"
    assert [argv[i + 1] for i, a in enumerate(argv) if a == "--pair-halo"] == [f"r085_fig6={NEW}", f"r085_chz={NEW}"]
    assert NEW != REG["halo_label"]                                           # the existing halo label is untouched


def test_r085_runs_are_in_no_envelope_or_s3d_entry():
    for tid, t in REG["tests"].items():
        if tid == "R085" or t.get("category") == "r085_3d":     # B12 members are their own category, not the 8.0 envelope
            continue
        used = set(t.get("runs") or {}) | set(t.get("extra_runs") or {})
        assert not [r for r in used if "R085" in r], tid


@pytest.mark.skipif(not SCRIPT.exists(), reason="make_r085_configs.py not in the staging mirror")
def test_runs_and_bins_match_the_config_script():
    src = SCRIPT.read_text()
    runs = re.search(r"PAIRS = \{(.*?)\}", src, re.S).group(1)
    assert set(re.findall(r'"(r2_R085[^"]*)"', runs)) == set(T["runs"])
    assert re.search(r"BINS = \((.*?)\)", src).group(1).replace(" ", "") == "4,5,6"
    assert f'NEW = "{NEW}"' in src


def test_b12_members_are_their_own_category_and_never_the_8_0_runs():
    mine = {k: t for k, t in REG["tests"].items() if t.get("category") == "r085_3d"}
    assert set(mine) == {"R085_3D_OURS", "R085_3D_CHZ"}
    for t in mine.values():
        assert t["runs"] and all(r.endswith("_R085") for r in t["runs"])
