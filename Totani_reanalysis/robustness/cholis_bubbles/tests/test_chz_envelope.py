"""chz_envelope.py plan / write on a tiny fake mini repo."""
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chz_envelope as ce  # noqa: E402

TAG = ce.co.PUBLISHED_TAG


def fake(tmp: Path):
    r = tmp / "mini"
    (r / ce.co.CFG_REL).mkdir(parents=True)
    (r / ce.co.TPL_REL).mkdir(parents=True)
    (r / "jobs").mkdir()
    sk = {"_comment": "s", "base_config": "base_pixelwise.json", "ext_mask": "edep", "disk_cut": 10.0,
          "negative_keys": ["nfw", "fb_neg"],
          "labels": ["gas_psf", "iso", "ps", "loopA_psf", "loopB_psf", "ics_psf", ce.HALO, "fb_pos", "fb_neg"]}
    (r / ce.co.CFG_REL / "r2_mask_default.json").write_text(json.dumps(sk))
    for m in ("sa50_r12", "sa50_f98", "sa0_r12"):
        c = dict(sk, labels=[f"gas_v57_{m}_psf", "iso", "ps", "loopA_psf", "loopB_psf", f"ics_v57_{m}_psf", ce.HALO,
                             f"fb_pos_v57_{m}", f"fb_neg_v57_{m}"])
        (r / ce.co.CFG_REL / f"r2_g3d_own_{m}.json").write_text(json.dumps(c))
        if m != "sa50_r12":
            (r / ce.co.CFG_REL / f"r2_g3d_nohalo_{m}.json").write_text(json.dumps(c))
    labs = set()
    for fg in ce.FG:
        for ts in ("ours", "chzb"):
            for st in ("halo", "nohalo", "split"):
                labs |= set(ce.labels_for(r, fg, ts, st, TAG))
    for l in labs:
        fits.PrimaryHDU(np.ones((13, 4, 4), np.float32)).writeto(r / ce.co.TPL_REL / f"mu_{l}_counts.fits")
    d = r / ce.MCMC_REL / "pixelwise_r2" / "r2_mask_default"
    d.mkdir(parents=True)
    for k in range(13):
        np.savez(d / f"mcmc_results_k{k:02d}.npz", labels=np.array(sk["labels"], dtype=object), f_ml=np.arange(9.0))
    return r


def test_labels():
    import tempfile
    r = fake(Path(tempfile.mkdtemp()))
    bl = ce.co.builder_labels(TAG)
    l = ce.labels_for(r, "so_z6", "chzb", "split", TAG)
    assert l[:6] == ["gas_iem_so_z6_psf", "iso", "ps", "loopA_psf", "loopB_psf", "ics_iem_so_z6_psf"]
    assert l[6:12] == ce.A5 and l[12:] == [bl["flat"], bl["inner"], bl["cocoons"]]
    assert ce.labels_for(r, "giem", "ours", "halo", TAG) == ["giem", "iso", "ps", ce.HALO]
    assert ce.labels_for(r, "giem", "chzb", "nohalo", TAG) == ["giem", "iso", "ps", bl["flat"], bl["inner"], bl["cocoons"]]
    assert ce.labels_for(r, "sa0_r12", "ours", "nohalo", TAG)[-2:] == ["fb_pos_v57_sa0_r12", "fb_neg_v57_sa0_r12"]
    assert ce.run_name("fig6", "chzb", "halo", TAG) == "r2_chzb_44c35636_ii_fig6"


def test_write(tmp_path):
    r = fake(tmp_path)
    class A: pass
    a = A(); a.root, a.tag, a.items = r, TAG, [2, 3, 4]
    assert ce.cmd_plan_or_write(a, True) == 0
    m4 = [l for l in (r / "jobs/r2_manifest_ENV_item4.tsv").read_text().splitlines() if not l.startswith("#")]
    assert len(m4) == 2 * 2 * 2 * 13
    m3 = [l for l in (r / "jobs/r2_manifest_ENV_item3.tsv").read_text().splitlines() if not l.startswith("#")]
    assert len(m3) == 2 * 2 * 13 + 2 * 8
    m2 = [l for l in (r / "jobs/r2_manifest_ENV_item2.tsv").read_text().splitlines() if not l.startswith("#")]
    assert len(m2) == 26
    cfg = json.loads((r / ce.co.CFG_REL / "r2_env_fig6_chzb44c35636_split.json").read_text())
    assert cfg["negative_keys"] == ["nfw"] and cfg["ext_mask"] == "edep"
    z = np.load(r / ce.co.GSYS_REL / "r2_env_fig6_chzb44c35636_split_seed/mcmc_results_k05.npz", allow_pickle=True)
    f = dict(zip(z["labels"], z["f_ml"]))
    assert f["gas_psf"] == 0.0 and f[ce.A5[0]] == 6.0          # split pieces start at the halo value
    noh = json.loads((r / ce.co.CFG_REL / "r2_env_giem_ours_nohalo.json").read_text())
    assert noh["negative_keys"] == ["fb_neg"]   # never empty: an empty list hangs the fit (30 Oct) and ce.HALO not in noh["labels"]
