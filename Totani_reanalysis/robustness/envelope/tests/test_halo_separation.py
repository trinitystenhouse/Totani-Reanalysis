"""halo_separation.py on a fake reader: set comparison sign, unconverged bins dropped, correlations from the chain."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import halo_separation as hs  # noqa: E402

H = "nfw_halo"


class FakeM:
    HALO = H

    def __init__(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(4000, 3))
        x[:, 1] = -0.8 * x[:, 0] + 0.6 * x[:, 1]          # halo vs bubble r = -0.8
        self.runs = {
            ("ours_h", 5): dict(labels=["ics_psf", H, "fb_pos"], loglike_ml=-100.0, chain=x[:, [2, 0, 1]] + 1),
            ("ours_n", 5): dict(labels=["ics_psf", "fb_pos"], loglike_ml=-150.0, chain=x[:, [2, 1]] + 1),
            ("chz_h", 5): dict(labels=["ics_psf", H, "chz_flat"], loglike_ml=-110.0, chain=x[:, [2, 0, 1]] + 1),
            ("chz_n", 5): dict(labels=["ics_psf", "chz_flat"], loglike_ml=-120.0, chain=x[:, [2, 1]] + 1),
        }

    def load(self, run, k):
        return self.runs.get((run, k))

    def coef(self, run, k, label):
        r = self.runs[(run, k)]
        return np.percentile(r["chain"][:, r["labels"].index(label)], [16, 50, 84])


def member(i, s, h, n, bad=()):
    return {"id": i, "foreground": "fg", "family": "fg", "set": s, "halo_run": h, "nohalo_run": n, "caveats": [],
            "gate": {"status": "pass"}, "bins_halo": [4, 5, 6], "bins_nohalo": [4, 5, 6],
            "not_quoted_unconverged": {"halo": list(bad), "nohalo": []}}


def test_comparison_and_correlation():
    env = {"members": [member("fg/ours", "ours", "ours_h", "ours_n", bad=(4, 6)),
                       member("fg/chz", "cholis_x", "chz_h", "chz_n", bad=(4, 6))]}
    out = hs.build(env, FakeM())
    e = out["set_comparison_10_40"]["fg"]["sets"]["cholis_x"]
    assert e["common_bins"] == [5]
    assert e["nohalo_minus_ours"] == -60.0                 # Cholis lower -2lnL without the halo
    assert e["halo_minus_ours"] == 20.0                    # ours lower with the halo
    c = out["members"][1]["correlations"]["k05"]
    assert abs(c["r_halo"]["chz_flat"] + 0.8) < 0.05
    assert abs(c["sum_r2_bubbles"] - 0.64) < 0.08
