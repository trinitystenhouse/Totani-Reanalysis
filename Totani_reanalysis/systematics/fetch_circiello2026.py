#!/usr/bin/env python3
r"""
Download the Circiello et al. (2026) dSph data release from figshare.

Reference
---------
A. Circiello, M. Di Mauro, M. Ajello, C. Karwin, A. Drlica-Wagner and
M. A. Sanchez-Conde, "Legacy Analysis of Milky Way Dwarf Spheroidal Satellite
Galaxies: An Update", Astrophys. J. Lett. 1004, L33 (2026),
arXiv:2605.25586 [astro-ph.HE], DOI 10.3847/2041-8213/ae71c7.

Data release
------------
figshare DOI 10.6084/m9.figshare.32304966  (article id 32304966, CC BY 4.0),
listed as the "data" DOI on the INSPIRE record (recid 3159392).

What the release contains (verified against the figshare API file listing on
1 September 2026):

    <Dwarf>_bb.npy      per-dSph DM TS profile, bb channel     (19328 B each)
    <Dwarf>_tau.npy     per-dSph DM TS profile, tautau channel (19328 B each)
    <Dwarf>_sed.fits    per-dSph Fermipy SED
    dSphs.csv           dSph catalogue with J-factors
    BlankFields.csv     blank-field catalogue
    BlankFields.tar.gz  blank-field TS profiles  (10.3 GB -- skipped by default)

THERE IS NO PUBLISHED UPPER-LIMIT CURVE IN THE RELEASE.  The limits shown in
their Fig. 2 have to be rebuilt by stacking the per-dSph TS profiles, which is
what ``build_circiello_limits.py`` does.

NOTE ON CHANNELS
----------------
The release ships bb and tautau only.  There is no W+W- product, exactly as for
the McDaniel 2024 release.  Any W+W- statement in the paper therefore cannot be
re-derived on the Circiello limits and must stay on Hoof, or be quoted as a
bb-only comparison.  Do not silently fall back without saying so in the text.

Usage
-----
    python3 systematics/fetch_circiello2026.py                  # profiles + csv
    python3 systematics/fetch_circiello2026.py --with-seds      # + the SEDs
    python3 systematics/fetch_circiello2026.py --with-blank     # + the 10.3 GB tarball
    python3 systematics/fetch_circiello2026.py --dest /some/path

Default destination is ``<repo>/dSphs_circiello2026/``, which deliberately does
NOT overwrite the existing McDaniel release in ``dSphs/``.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

FIGSHARE_ARTICLE_ID = 32304966
FIGSHARE_API = f"https://api.figshare.com/v2/articles/{FIGSHARE_ARTICLE_ID}"
BLANK_FIELD_TARBALL = "BlankFields.tar.gz"

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
DEFAULT_DEST = _REPO / "dSphs_circiello2026"


def _fetch_manifest() -> list[dict]:
    with urllib.request.urlopen(FIGSHARE_API, timeout=60) as fh:
        meta = json.load(fh)
    files = meta.get("files", [])
    if not files:
        raise SystemExit("figshare returned no file list; check the article id.")
    return files


def _wanted(name: str, *, with_seds: bool, with_blank: bool) -> bool:
    if name == BLANK_FIELD_TARBALL:
        return with_blank
    if name.endswith("_sed.fits"):
        return with_seds
    if name.endswith(".npy") or name.endswith(".csv"):
        return True
    return False


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    p.add_argument("--with-seds", action="store_true",
                   help="also download the per-dSph SED FITS files.")
    p.add_argument("--with-blank", action="store_true",
                   help="also download the 10.3 GB blank-field tarball. "
                        "Only needed for containment bands, not for the limits.")
    p.add_argument("--dry-run", action="store_true",
                   help="list what would be downloaded and stop.")
    a = p.parse_args(argv)

    files = _fetch_manifest()
    todo = [f for f in files
            if _wanted(f["name"], with_seds=a.with_seds, with_blank=a.with_blank)]
    total = sum(int(f.get("size", 0)) for f in todo)

    print(f"figshare article {FIGSHARE_ARTICLE_ID}: {len(files)} files, "
          f"{len(todo)} selected, {total/1e6:.1f} MB")
    n_bb = sum(1 for f in todo if f["name"].endswith("_bb.npy"))
    n_tau = sum(1 for f in todo if f["name"].endswith("_tau.npy"))
    print(f"  TS profiles: {n_bb} bb, {n_tau} tautau")

    if a.dry_run:
        for f in todo:
            print(f"  {f['name']:40s} {int(f.get('size', 0)):>12d} B")
        return 0

    a.dest.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(todo, 1):
        out = a.dest / f["name"]
        if out.exists() and out.stat().st_size == int(f.get("size", -1)):
            continue
        print(f"[{i}/{len(todo)}] {f['name']}", flush=True)
        urllib.request.urlretrieve(f["download_url"], out)

    print(f"\nDone. Files in {a.dest}")
    print("Next: python3 systematics/build_circiello_limits.py "
          f"--release {a.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
