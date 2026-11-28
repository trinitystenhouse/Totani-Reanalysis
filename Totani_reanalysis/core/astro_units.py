"""Unit conversions for the dark-matter density, J- and D-factors. The one place these numbers are defined.

Every script that turns a density in Msun kpc^-3 into GeV cm^-3, or a J-factor in Msun^2 kpc^-5 into GeV^2 cm^-5,
imports from here. Do not type the conversion anywhere else (core/tests/test_astro_units.py checks the tracked .py files).

Constants (matches eft-scan r1/UNITS, 16 Nov 2026, so that both papers share J_pole exactly):
    1 Msun = 1.98841e30 kg
    1 kg c^2 = 5.60959e26 GeV
    1 kpc = 3.0857e21 cm
giving 1 Msun kpc^-3 = 3.796435e-8 GeV cm^-3.

History (the working notes (not distributed) sec. 38, 16 Nov 2026): until this date five scripts typed the conversion by hand as 3.817 x 10^-8
GeV cm^-3, 0.54% high. J carries it squared, so every pole J was high by K = (3.817 x 10^-8 / 3.796435e-8)^2 =
1.010863 and every sigma v, R and boost fitted through it was low by the same factor (sigma v scales as 1 / J).
Masses, chi^2 and ratios of two sigma v were unaffected. A decay lifetime scales with D, so it moves by sqrt(K).
K is kept here only so the validation gates can state the pre-fix published references times K.
"""
from __future__ import annotations

MSUN_KG = 1.98841e30                 # kg
KG_TO_GEV = 5.60959e26               # GeV per kg (c^2 = 1)
KPC_TO_CM = 3.0857e21                # cm per kpc

MSUN_TO_GEV = MSUN_KG * KG_TO_GEV                                  # 1.115416e57 GeV
MSUN_KPC3_TO_GEV_CM3 = MSUN_TO_GEV / KPC_TO_CM ** 3                # 3.796435e-8 GeV cm^-3 per Msun kpc^-3
GEV_CM3_TO_MSUN_KPC3 = 1.0 / MSUN_KPC3_TO_GEV_CM3                  # 2.634050e7 Msun kpc^-3 per GeV cm^-3

# Ratio of the pre-16-Nov-2026 pole J to the corrected one (the kpc conversion did not change). Multiply a pre-fix
# sigma v, R or boost by K to get the corrected one. Pinned to 10 digits, checked against the constants above by
# core/tests/test_astro_units.py.
K_UNIT_FIX_20261116 = 1.010863244


def j_msun2_kpc5_to_gev2_cm5(j_msun2_kpc5: float) -> float:
    """J-factor (integral of rho^2 along the line of sight) from Msun^2 kpc^-5 to GeV^2 cm^-5."""
    return float(j_msun2_kpc5) * MSUN_KPC3_TO_GEV_CM3 ** 2 * KPC_TO_CM


def d_msun_kpc2_to_gev_cm2(d_msun_kpc2: float) -> float:
    """D-factor (integral of rho along the line of sight) from Msun kpc^-2 to GeV cm^-2."""
    return float(d_msun_kpc2) * MSUN_KPC3_TO_GEV_CM3 * KPC_TO_CM
