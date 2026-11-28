#!/usr/bin/env python3
"""Rewrite only the R-band fields of DM_FITS.json and DM_FITS.md with the dwarf J leg retired (26 Nov 2026).

Why this and not `dm_fits.py`: a full rerun of dm_fits.py on 26 Nov 2026 found the registry gates unresolved ("C gate",
"A8F gate") and so fitted no members, so it cannot reproduce the stored DM_FITS.json. The band is a pure function of
R0 (published_fig6_through_this_code) and the stored min and max of R, so it is recomputed from those with
dm_fits.paper_style_band, which writes the new band and the old one (total_quadrature_with_dwarf_leg_retired).
Nothing else in the JSON is touched. Then run split_ranges.py to rebuild RANGES_2D_3D.json and .md.
    python3 robustness/envelope/rband_retire_dwarf_leg.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dm_fits as dm  # noqa: E402

p = HERE / "DM_FITS.json"
d = json.loads(p.read_text())
R0 = {ch: v["R"] for ch, v in d["published_fig6_through_this_code"].items() if isinstance(v, dict) and "R" in v}
for ch, blk in d["ranges"].items():
    old = blk["R_total_band_paper_style"]
    new = dm.paper_style_band(R0[ch], blk["R"]["min"], blk["R"]["max"])
    # the old band must reproduce what is stored, otherwise the inputs changed
    assert all(abs(a - b) < 1e-9 for a, b in zip(old["total_quadrature"], new["total_quadrature_with_dwarf_leg_retired"])), ch
    blk["R_total_band_paper_style"] = new
p.write_text(json.dumps(d, indent=1, default=float) + "\n")
(HERE / "DM_FITS.md").write_text(dm.to_markdown(d))
print("band fields rewritten in DM_FITS.json and DM_FITS.md")
