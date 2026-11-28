import sys, numpy as np
sys.path.insert(0, '.')
import reverse_injection as ri
from pathlib import Path
paths = ri.default_paths()
env = ri.get_env(paths)
tio = env.tio
from totani_helpers.fit_utils import build_fit_mask3d
from astropy.wcs import WCS
_, hdr, *_ = tio.read_counts_and_ebounds(env.cfg["counts"])
w = WCS(hdr).celestial
lon, lat = tio.lonlat_grids(w, env.ny, env.nx)
roi = (np.abs(lon) <= 60) & (np.abs(lat) <= 60) & (np.abs(lat) >= 10)
ext = str(Path(env.cfg["ext_mask"]).parent / "mask_extended_sources.fits")
src = tio.load_mask_any_shape(ext, env.counts.shape)
mask_ext = build_fit_mask3d(roi2d=roi, srcmask3d=src, counts=env.counts, expo=env.expo)
H = "nfw_NFW_g1_rho2_rs21_R08_rvir402_ns2048_normpole_pheno"
sets = {"giem_nopsf": ["giem", "iso", "ps", H], "giem_psf": ["giem", "iso", "ps", H + "_psf"],
        "base_nopsf": ["gas", "iso", "ps", "loopA", "loopB", "ics", H, "fb_pos", "fb_neg"],
        "base_psf": ["gas_psf", "iso", "ps", "loopA_psf", "loopB_psf", "ics_psf", H + "_psf", "fb_pos", "fb_neg"]}
res = {}
for mname, M in (("edep", env.mask3d), ("ext", mask_ext)):
    for sname, T in sets.items():
        h = []
        for k in (4, 5, 6):
            try:
                mus = [env.template(t, k) for t in T]
            except Exception as e:
                h.append(np.nan); continue
            m = M[k].copy()
            for mu in mus: m &= np.isfinite(mu)
            fr = ri.fit_arrays(env.rg, env.counts[k][m].astype(float), np.stack([mu[m] for mu in mus]), env.denom(k)[m], float(env.ectr_mev[k]),
                               ri.unsuffixed(T), ["nfw", "fb_neg"])
            h.append(fr["theta"][[i for i, l in enumerate(fr["labels"]) if l.startswith("nfw")][0]])
        res[(mname, sname)] = np.array(h)
        print(mname, sname, np.round(h, 3), flush=True)
for mname in ("edep", "ext"):
    for p in ("nopsf", "psf"):
        g = res[(mname, "giem_" + p)]; b = res[(mname, "base_" + p)]
        print(f"RATIO mask={mname} halo={p}: sum k04-06 {g.sum()/b.sum():.3f}  k05 {g[1]/b[1]:.3f}")
