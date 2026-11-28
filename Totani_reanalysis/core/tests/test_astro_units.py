"""core/astro_units.py: the one Msun kpc^-3 to GeV cm^-3 conversion (16 Nov 2026, robustness/the working notes (not distributed) sec. 38).

1. The constant equals the value derived from the stated physical constants (the eft-scan values).
2. The pinned correction factor K equals the ratio of the pre-fix pole J (as recorded in WP4_cascade.json before the
   fix) to the corrected one.
3. No hand-typed copy of the old conversion (or of the old inverse used by velocity_dep/compute_u_halo.py) is left in
   the tracked or new .py files, outside _superseded folders and backups.
"""
from __future__ import annotations

import io
import subprocess
import sys
import tokenize
from pathlib import Path

import pytest

TR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TR))
from core import astro_units as U  # noqa: E402

# The banned values are built from strings so this file does not itself contain them as literals.
BANNED_TEXT = ("3.817" + "e-8", "3.817" + "e-08", "2.6358" + "e7", "2.6358" + "e+07", "2.6358" + "e+7")
BANNED_VALUES = (float("3.817" + "e-8"), float("2.6358" + "e7"))

# conventions.J_pole_GeV2_cm5 of robustness/cascade_spectra/WP4_cascade.json as written before the fix
# (copy in robustness/cascade_spectra/_superseded_20261116_unitfactor/), 8.93e14 Msun^2 kpc^-5 through the old factor
J_POLE_PRE_FIX_GEV2_CM5 = 4.0146665481118894e21


def test_conversion_from_physical_constants():
    expected = 1.98841e30 * 5.60959e26 / 3.0857e21 ** 3
    assert U.MSUN_KPC3_TO_GEV_CM3 == pytest.approx(expected, rel=1e-15)
    assert U.MSUN_KPC3_TO_GEV_CM3 == pytest.approx(3.796435e-8, rel=2e-7)       # the eft-scan value
    assert U.GEV_CM3_TO_MSUN_KPC3 * U.MSUN_KPC3_TO_GEV_CM3 == pytest.approx(1.0, rel=1e-15)


def test_j_and_d_helpers():
    assert U.j_msun2_kpc5_to_gev2_cm5(1.0) == pytest.approx(U.MSUN_KPC3_TO_GEV_CM3 ** 2 * U.KPC_TO_CM, rel=1e-15)
    assert U.d_msun_kpc2_to_gev_cm2(1.0) == pytest.approx(U.MSUN_KPC3_TO_GEV_CM3 * U.KPC_TO_CM, rel=1e-15)
    assert U.j_msun2_kpc5_to_gev2_cm5(8.93e14) == pytest.approx(3.9715e21, rel=1e-4)


def test_correction_factor():
    k = J_POLE_PRE_FIX_GEV2_CM5 / U.j_msun2_kpc5_to_gev2_cm5(8.93e14)
    assert U.K_UNIT_FIX_20261116 == pytest.approx(k, rel=1e-9)
    assert U.K_UNIT_FIX_20261116 == pytest.approx(1.010863, abs=1e-6)


def _python_files():
    out = subprocess.run(["git", "-C", str(TR), "ls-files", "--cached", "--others", "--exclude-standard", "*.py"],
                         capture_output=True, text=True, check=True).stdout.split()
    return [TR / p for p in out if "_superseded" not in p and ".bak" not in p]


def test_no_hand_typed_conversion_left():
    files = _python_files()
    assert files, "git ls-files returned nothing"
    bad = []
    for f in files:
        try:
            src = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for t in BANNED_TEXT:
            if t in src:
                bad.append(f"{f.relative_to(TR)}: text {t}")
        try:
            toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
        except (tokenize.TokenError, SyntaxError, IndentationError):
            continue
        for tok in toks:
            if tok.type == tokenize.NUMBER:
                try:
                    v = float(tok.string.replace("_", ""))
                except ValueError:
                    continue
                if any(v == b for b in BANNED_VALUES):
                    bad.append(f"{f.relative_to(TR)}:{tok.start[0]}: literal {tok.string}")
    assert not bad, "hand-typed unit conversion left:\n" + "\n".join(bad)
