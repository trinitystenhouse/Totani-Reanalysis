"""Tests for the A5c ICS column builder and its the cluster staging (the scope note Secs. 2-4)."""
from __future__ import annotations

import hashlib
import json
import sys
import os
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_split_halo_templates as msh  # noqa: E402
import make_split_ics_templates as msi  # noqa: E402

REPO_TR = Path(__file__).resolve().parents[3]          # Totani_reanalysis
MIRROR = Path(os.environ.get("HALO_LOCAL_DATA") or REPO_TR.parent.parent / "local_data") / "cluster_run_tree"  # local the cluster staging mirror
SEED = REPO_TR / "mcmc/global_systematics/r2_icssplit_seed_fig6"
COLS = ["ics_lsplit_l00_20_psf", "ics_lsplit_l20_40_psf", "ics_lsplit_l40_180_psf"]
HALO = [f"nfw_rho2split_b{b}_l{l}_psf" for b in ("00_20", "20_90") for l in ("00_20", "20_40", "40_180")]
RESCALE_TARGETS = ("loopa", "loopb", "fb_flat", "fb", "nfw")  # run_mcmc.rescale_templates_to_data_sum
needs_counts = pytest.mark.skipif(not msh.COUNTS.exists(), reason="counts cube not present")
needs_ics = pytest.mark.skipif(not (msh.TDIR / "mu_ics_counts.fits").exists(), reason="ICS parent not present")
needs_mirror = pytest.mark.skipif(not MIRROR.exists(), reason="staging mirror not present")


def test_column_labels_and_bounds():
    specs = msi.column_specs(msh.parse_edges(msi.EDGES_L))
    labs = [msi.column_label(s["tag"]) + "_psf" for s in specs]
    assert labs == COLS
    for lab in labs:
        low = lab.lower()
        # stays bounded at zero like ics_psf (negative_keys nfw, fb_neg) and is never rescaled
        assert not low.startswith("nfw") and "fb_neg" not in low and "loop" not in low
        assert not any(t in low for t in RESCALE_TARGETS)


@needs_counts
def test_columns_tile_the_sky():
    hdr = fits.getheader(msh.COUNTS)
    coords = msh.sky_coords(WCS(hdr).celestial, hdr["NAXIS2"], hdr["NAXIS1"])
    specs = msi.column_specs(msh.parse_edges(msi.EDGES_L))
    n = sum(msh.piece_mask(s, coords).astype(int) for s in specs)
    assert np.all(n == 1)
    # same |l| cuts as the A5 halo pieces
    halo = msh.piece_specs("absb_absl", [0, 20, 90.1], [0, 20, 40, 180.1])
    for s in specs:
        (_, lo, hi), = s["cuts"]
        assert any(c == ("absl", lo, hi) for h in halo for c in h["cuts"])


@needs_counts
@needs_ics
def test_build_checks_pass_on_the_real_template():
    """Scope Sec. 4 template criteria on the real parent: refold reproduces the published
    ics_psf (< 1e-4), raw columns sum to the parent exactly, folded columns within 1e-2."""
    Ectr, binsz = msi.psf_utils._read_ectr_mev_and_binsz(str(msh.COUNTS))
    parent = np.asarray(fits.getdata(msh.TDIR / "mu_ics_counts.fits"), float)
    pub = np.asarray(fits.getdata(msh.TDIR / "mu_ics_psf_counts.fits"), float)
    hdr = fits.getheader(msh.COUNTS)
    coords = msh.sky_coords(WCS(hdr).celestial, *parent.shape[1:])
    specs = msi.column_specs(msh.parse_edges(msi.EDGES_L))
    raw, psf, refold, c = msi.build(parent, pub, Ectr, binsz, coords, specs)
    msi.assert_checks(c)
    assert c["check1"] < 1e-4 and c["check2"] == 0.0 and c["check3"] < 1e-2
    assert fits.getheader(msh.TDIR / "mu_ics_psf_counts.fits")["PSFSRC"] == "mu_ics_counts.fits"


def test_seed_vectors_mapping():
    labels = ["gas_psf", "iso", "ics_psf", "nfw_NFW_x_psf", "fb_pos", "fb_neg"]
    f = np.array([1.0, 2.0, 0.45, 0.40, 0.9, -0.1])
    specs = msi.column_specs(msh.parse_edges(msi.EDGES_L))
    new_l, new_f = msi.seed_vectors(labels, f, specs)
    assert new_l == ["gas_psf", "iso"] + COLS + HALO + ["fb_pos", "fb_neg"]
    assert np.allclose(new_f, [1.0, 2.0] + [0.45] * 3 + [0.40] * 6 + [0.9, -0.1])


@pytest.mark.skipif(not SEED.exists() or not msh.FIG6.exists(), reason="seed or fig6 results not present")
def test_seed_is_fig6_f_ml():
    for k in range(13):
        d = np.load(SEED / f"mcmc_results_k{k:02d}.npz", allow_pickle=True)
        s = dict(zip([str(x) for x in d["labels"]], np.asarray(d["f_ml"], float)))
        g = np.load(msh.FIG6 / f"mcmc_results_k{k:02d}.npz", allow_pickle=True)
        f6 = dict(zip([str(x) for x in g["labels"]], np.asarray(g["f_ml"], float)))
        halo = [v for l, v in f6.items() if l.startswith("nfw")]
        assert len(halo) == 1
        assert all(s[c] == f6["ics_psf"] for c in COLS)
        assert all(s[h] == halo[0] for h in HALO)
        for l, v in f6.items():
            if l != "ics_psf" and not l.startswith("nfw"):
                assert s[l] == v
        assert np.all(np.isfinite(list(s.values())))


@needs_mirror
def test_configs_differ_from_a5_only_where_scoped():
    cdir = MIRROR / "Totani_reanalysis/mcmc/configs"
    for which in ("asimov", "data"):
        a5 = json.loads((cdir / f"r2_lonlat_{which}.json").read_text())
        a5c = json.loads((cdir / f"r2_icssplit_{which}.json").read_text())
        assert set(a5) == set(a5c)
        changed = {k for k in a5 if a5[k] != a5c[k]}
        assert changed == {"_comment", "name", "mcmc_dir", "init_from_dir", "labels"}
        assert a5c["name"] == f"pixelwise_r2_icssplit_{which}"
        assert a5c["mcmc_dir"] == f"../pixelwise_r2/r2_icssplit_{which}"
        assert a5c["init_from_dir"] == "../global_systematics/r2_icssplit_seed_fig6"
        i = a5["labels"].index("ics_psf")
        assert a5c["labels"] == a5["labels"][:i] + COLS + a5["labels"][i + 1:]
        if SEED.exists():
            d = np.load(SEED / "mcmc_results_k05.npz", allow_pickle=True)
            assert set(a5c["labels"]) <= {str(x) for x in d["labels"]}


@needs_mirror
def test_manifest_sixteen_tasks_asimov_first():
    rows = [l.split("\t") for l in (MIRROR / "jobs/r2_manifest_A5c.tsv").read_text().splitlines()
            if l and not l.startswith("#")]
    assert len(rows) == 16
    want = ([("r2_icssplit_asimov", k) for k in (4, 5, 6)] + [("r2_icssplit_data", k) for k in range(13)])
    assert [(r[2], int(r[1])) for r in rows] == want
    assert all(r[0] == f"Totani_reanalysis/mcmc/configs/{r[2]}.json" for r in rows)


@needs_mirror
def test_staged_md5_list_matches_the_mirror():
    lst = MIRROR / "jobs/r2_A5c_staged.md5"
    lines = [l.split() for l in lst.read_text().splitlines() if l.strip()]
    assert len(lines) > 0
    for h, p in lines:
        assert hashlib.md5((MIRROR / p).read_bytes()).hexdigest() == h, p
    paths = {p for _, p in lines}
    for need in ("jobs/r2_manifest_A5c.tsv", "jobs/submit_r2_A5c.sh", "jobs/build_split_templates_A5c.qsub",
                 "Totani_reanalysis/robustness_r2/make_split_ics_templates.py",
                 "Totani_reanalysis/mcmc/configs/r2_icssplit_asimov.json",
                 "Totani_reanalysis/mcmc/configs/r2_icssplit_data.json"):
        assert need in paths
    assert sum(p.startswith("Totani_reanalysis/mcmc/global_systematics/r2_icssplit_seed_fig6/") for p in paths) == 13
    # the staged builder is the repo builder
    repo = (REPO_TR / "robustness/common/make_split_ics_templates.py").read_bytes()
    assert (MIRROR / "Totani_reanalysis/robustness_r2/make_split_ics_templates.py").read_bytes() == repo
