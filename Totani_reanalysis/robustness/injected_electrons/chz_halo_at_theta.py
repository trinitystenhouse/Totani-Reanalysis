"""Halo coefficient at theta_best against theta = 0, per signal-band bin, for each CHZ single-normalisation cell (22 Nov 2026).
Uses the reader's own surfaces, Gaussian-or-KDE methods and profiling (ie_chz_constnorm_read), so the halo is the maximising value
at fixed theta. Statistical only, template-level. Writes CHZ_HALO_AT_THETA.json."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ie_chz_constnorm_read as R
cache = Path(sys.argv[1]); skip = {12}
res = json.loads((HERE / "CHZ_CONSTNORM_STAGE2.json").read_text())
out = {}
for key, cell in res["cells"].items():
    m, t = key.rsplit("_", 1)
    surfs = R.load_cell_surfaces(cache, R.run_data(m, t), R.inj_label(t), 1.0, bins=[k for k in R.ALL_BINS if k not in skip])
    methods = {int(k[1:]): v for k, v in cell["methods"].items()}
    tb = cell["theta_best"]
    idx = [k for k, s in enumerate(surfs) if s is not None]
    _, H0 = R.lnl_matrix(surfs, methods, [0.0]); _, Hb = R.lnl_matrix(surfs, methods, [tb]); _, H1 = R.lnl_matrix(surfs, methods, [1.0])
    rows = {f"k{k:02d}": dict(halo_theta0=float(H0[j, 0]), halo_theta_best=float(Hb[j, 0]), halo_theta1=float(H1[j, 0]))
            for j, k in enumerate(idx)}
    band = [f"k{k:02d}" for k in (4, 5, 6)]
    r_b = [rows[b]["halo_theta_best"] / rows[b]["halo_theta0"] for b in band]
    r_1 = [rows[b]["halo_theta1"] / rows[b]["halo_theta0"] for b in band]
    out[key] = dict(theta_best=tb, per_bin=rows, signal_band_ratio_best_over_0=r_b, signal_band_ratio_1_over_0=r_1)
    print(f"{key:15s} theta_best {tb:.3f} | halo(best)/halo(0) k04-k06 {np.round(r_b,3)} | halo(1)/halo(0) {np.round(r_1,3)} | halo(0) k05 {rows['k05']['halo_theta0']:.3f}")
(HERE / "CHZ_HALO_AT_THETA.json").write_text(json.dumps(out, indent=1) + "\n")
