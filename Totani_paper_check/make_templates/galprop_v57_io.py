"""Read and validate GALPROP v57 HEALPix skymaps, checking every convention at run time.

Used by build_iem_grid_template.py --galprop-version 57, by
Totani_reanalysis/robustness_r2/d2_compare_v54.py and by
Totani_reanalysis/robustness_r2/tests/test_galprop_v57_convert.py.

Nothing about the v57 file layout is assumed silently. Status of each convention (21 Oct 2026):

- Verified on disk (v54, the 2012 grid of Ackermann et al. 2012): extension SKYMAP, one vector
  column 'Spectra' (TFORM '38D', TUNIT 'Intensity'), PIXTYPE HEALPIX, ORDERING RING, NSIDE 128,
  NBRBINS, EMIN [MeV], DELTAE (natural-log step), plus an ENERGIES extension with one column
  'MeV'. Values are dN/dE [ph cm^-2 s^-1 sr^-1 MeV^-1] (pixel comparison against the CAR files,
  see build_iem_grid_template.py).
- Not documented for v57. Porter et al. 2022 (ApJS 262, 30, arXiv:2112.12745) say only that
  v57 writes HEALPix or Mapcube FITS through GalToolsLib (Secs. 2-3 and App. A). A second
  GALPROP HEALPix layout is known from third-party readers: gammapy (maps/hpx/io.py, conventions
  'galprop' and 'galprop2') reads extension SKYMAP2 with one scalar column per energy plane
  ('Bin0', 'Bin1', ...), an ENERGIES extension and differential quantities, and tells the two
  apart by a COORDTYPE keyword. Which one v57 writes must be checked on the first real output
  (`python3 -c "from astropy.io import fits; fits.info('<file>')"`).
- So both layouts are accepted, everything else is rejected, and NSIDE, ORDERING, coordinate
  frame, the energy grid and the units are checked against what the caller expects. Units are
  never taken from the file alone: the caller must declare dnde or e2dnde, and a spectral-slope
  test on the all-sky mean between 1 and 100 GeV must agree with that declaration (dN/dE of
  pi0, bremsstrahlung and IC falls as E^-2.4 to E^-3.2 there; E^2 dN/dE as E^-0.4 to E^-1.2).
"""
import gzip
import io
import math
import re

import numpy as np
from astropy.io import fits

VALID_ORDERINGS = ("RING", "NESTED")
# All-sky-mean log-log slope windows, 1-100 GeV. Measured on the 2012 v54 maps (dN/dE):
# pi0 -2.70, bremss -3.18, IC -2.41. E^2 dN/dE is the same plus 2.
SLOPE_WINDOW = {"dnde": (-3.6, -1.7), "e2dnde": (-1.6, 0.3)}
SLOPE_EMIN_MEV, SLOPE_EMAX_MEV = 1.0e3, 1.0e5


class GalpropFormatError(RuntimeError):
    """A GALPROP output file does not match the expected conventions. Never caught silently."""


def _open(path_or_bytes):
    if isinstance(path_or_bytes, (bytes, bytearray)):
        raw = bytes(path_or_bytes)
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        return fits.open(io.BytesIO(raw))
    return fits.open(path_or_bytes)


def _energies(hdul, label):
    if "ENERGIES" not in hdul:
        raise GalpropFormatError("%s: no ENERGIES extension (HDUs: %s)" % (label, [h.name for h in hdul]))
    en = hdul["ENERGIES"]
    if not isinstance(en, fits.BinTableHDU) or len(en.columns) != 1:
        raise GalpropFormatError("%s: ENERGIES must be a one-column binary table" % label)
    col = en.columns[0]
    unit = (col.unit or "").strip()
    name = col.name.strip()
    if "mev" not in (unit.lower(), name.lower()):
        raise GalpropFormatError(
            "%s: ENERGIES column '%s' unit '%s': neither says MeV, refusing to guess" % (label, name, unit))
    E = np.asarray(en.data[col.name], dtype=np.float64).ravel()
    if E.size < 2 or not np.all(np.isfinite(E)) or not np.all(np.diff(E) > 0) or E[0] <= 0:
        raise GalpropFormatError("%s: ENERGIES not positive and strictly increasing" % label)
    return E


def read_skymap(path_or_bytes, label=None):
    """Read one GALPROP HEALPix skymap. Returns a dict with keys

    spectra (npix, nE) float64 as stored, E_mev (nE,), nside, ordering, layout, header, tunit.
    Raises GalpropFormatError for anything that is not one of the two known HEALPix layouts.
    """
    label = label or (path_or_bytes if isinstance(path_or_bytes, str) else "<bytes>")
    with _open(path_or_bytes) as h:
        names = [x.name for x in h]
        if "SKYMAP" in h:
            ext = "SKYMAP"
        elif "SKYMAP2" in h:
            ext = "SKYMAP2"
        else:
            if h[0].header.get("NAXIS", 0) == 3:
                raise GalpropFormatError(
                    "%s: primary HDU is a 3D image (mapcube/CAR), not HEALPix. Rerun with skymap_format=3" % label)
            raise GalpropFormatError("%s: no SKYMAP or SKYMAP2 extension (HDUs: %s)" % (label, names))
        hdu = h[ext]
        hdr = hdu.header.copy()
        if str(hdr.get("PIXTYPE", "")).strip().upper() != "HEALPIX":
            raise GalpropFormatError("%s: %s PIXTYPE is '%s', not HEALPIX" % (label, ext, hdr.get("PIXTYPE")))
        if str(hdr.get("INDXSCHM", "IMPLICIT")).strip().upper() != "IMPLICIT":
            raise GalpropFormatError("%s: INDXSCHM %s (partial-sky maps not supported)" % (label, hdr.get("INDXSCHM")))
        cols = hdu.columns
        cnames = [c.name for c in cols]
        if len(cols) == 1 and cols[0].name == "Spectra":
            layout = "spectra-vector"
            spectra = np.asarray(hdu.data["Spectra"], dtype=np.float64)
            if spectra.ndim == 1:
                spectra = spectra[:, None]
            tunit = (cols[0].unit or "").strip()
        else:
            binre = re.compile(r"^Bin(\d+)$")
            idx = [binre.match(c) for c in cnames]
            if not all(idx):
                raise GalpropFormatError("%s: %s columns %s are neither ['Spectra'] nor Bin0..BinN" % (label, ext, cnames[:6]))
            order = [int(m.group(1)) for m in idx]
            if order != list(range(len(order))):
                raise GalpropFormatError("%s: Bin columns not in order Bin0..Bin%d" % (label, len(order) - 1))
            layout = "bin-columns"
            spectra = np.stack([np.asarray(hdu.data[c], dtype=np.float64).ravel() for c in cnames], axis=1)
            units = set((c.unit or "").strip() for c in cols)
            if len(units) != 1:
                raise GalpropFormatError("%s: Bin columns carry different units %s" % (label, sorted(units)))
            tunit = units.pop()
        E = _energies(h, label)
    try:
        nside = int(hdr["NSIDE"])
        ordering = str(hdr["ORDERING"]).strip().upper()
    except KeyError as e:
        raise GalpropFormatError("%s: header lacks %s" % (label, e))
    if ordering not in VALID_ORDERINGS:
        raise GalpropFormatError("%s: ORDERING '%s'" % (label, ordering))
    if nside < 1 or nside & (nside - 1):
        raise GalpropFormatError("%s: NSIDE %d is not a power of two" % (label, nside))
    if spectra.shape[0] != 12 * nside * nside:
        raise GalpropFormatError("%s: %d rows, expected %d for NSIDE %d" % (label, spectra.shape[0], 12 * nside ** 2, nside))
    if spectra.shape[1] != E.size:
        raise GalpropFormatError("%s: %d energy planes but ENERGIES has %d" % (label, spectra.shape[1], E.size))
    for kw in ("COORDSYS", "COORDTYPE"):
        if kw in hdr:
            c = str(hdr[kw]).strip().upper()
            if c not in ("G", "GAL", "GALACTIC"):
                raise GalpropFormatError("%s: %s = '%s', not Galactic" % (label, kw, hdr[kw]))
    if "NBRBINS" in hdr and int(hdr["NBRBINS"]) != E.size:
        raise GalpropFormatError("%s: NBRBINS %s but ENERGIES has %d" % (label, hdr["NBRBINS"], E.size))
    if "EMIN" in hdr and abs(float(hdr["EMIN"]) - E[0]) > 1e-6 * E[0]:
        raise GalpropFormatError("%s: EMIN %s but ENERGIES[0] = %r" % (label, hdr["EMIN"], E[0]))
    if "DELTAE" in hdr:
        step_ln = float(np.mean(np.diff(np.log(E))))
        d = float(hdr["DELTAE"])
        if not (abs(d - step_ln) <= 1e-6 * step_ln or abs(d - step_ln / math.log(10)) <= 1e-6 * step_ln):
            raise GalpropFormatError("%s: DELTAE %r matches neither the ln step %r nor the log10 step" % (label, d, step_ln))
    return {"spectra": spectra, "E_mev": E, "nside": nside, "ordering": ordering,
            "layout": layout, "header": hdr, "tunit": tunit, "label": label}


def spectral_slope(spectra, E_mev, emin=SLOPE_EMIN_MEV, emax=SLOPE_EMAX_MEV):
    sel = (E_mev >= emin) & (E_mev <= emax)
    if sel.sum() < 3:
        raise GalpropFormatError("fewer than 3 energy planes between %g and %g MeV, cannot test units" % (emin, emax))
    m = np.mean(spectra[:, sel], axis=0)
    if not np.all(m > 0):
        raise GalpropFormatError("non-positive all-sky mean intensity, cannot test units")
    return float(np.polyfit(np.log(E_mev[sel]), np.log(m), 1)[0])


def check_units(sm, declared):
    """declared is 'dnde' or 'e2dnde'. Fails loudly if the header or the spectral slope disagree."""
    if declared not in SLOPE_WINDOW:
        raise GalpropFormatError("units must be one of %s, got %r" % (sorted(SLOPE_WINDOW), declared))
    tu = sm["tunit"].lower().replace(" ", "")
    hints_e2 = any(s in tu for s in ("mev2", "mev^2", "mev**2", "e^2", "e2dn"))
    hints_dnde = any(s in tu for s in ("mev-1", "mev^-1", "/mev", "mev**-1")) and not hints_e2
    if declared == "dnde" and hints_e2:
        raise GalpropFormatError("%s: TUNIT '%s' says E^2 dN/dE but dnde was declared" % (sm["label"], sm["tunit"]))
    if declared == "e2dnde" and hints_dnde:
        raise GalpropFormatError("%s: TUNIT '%s' says dN/dE but e2dnde was declared" % (sm["label"], sm["tunit"]))
    s = spectral_slope(sm["spectra"], sm["E_mev"])
    lo, hi = SLOPE_WINDOW[declared]
    if not (lo <= s <= hi):
        raise GalpropFormatError(
            "%s: all-sky 1-100 GeV slope %.3f is outside the %s window [%g, %g]. The declared units are "
            "probably wrong (dN/dE expects about -2.4 to -3.2, E^2 dN/dE about -0.4 to -1.2)"
            % (sm["label"], s, declared, lo, hi))
    return s


def to_dnde(sm, declared):
    """dN/dE [ph cm^-2 s^-1 sr^-1 MeV^-1], (npix, nE), after check_units."""
    check_units(sm, declared)
    if declared == "dnde":
        return sm["spectra"]
    return sm["spectra"] / (sm["E_mev"][None, :] ** 2)


def check_expectations(sm, expect_nside, expect_ordering, galdef=None):
    """Compare with what the run was configured to produce. galdef: dict from parse_galdef_values."""
    if sm["nside"] != int(expect_nside):
        raise GalpropFormatError("%s: NSIDE %d, expected %d" % (sm["label"], sm["nside"], int(expect_nside)))
    if sm["ordering"] != str(expect_ordering).upper():
        raise GalpropFormatError("%s: ORDERING %s, expected %s" % (sm["label"], sm["ordering"], expect_ordering))
    if galdef:
        if "healpix_order" in galdef:
            want = 2 ** int(float(galdef["healpix_order"]))
            if sm["nside"] != want:
                raise GalpropFormatError("%s: NSIDE %d but galdef healpix_order gives %d" % (sm["label"], sm["nside"], want))
        if all(k in galdef for k in ("E_gamma_min", "E_gamma_factor")):
            e0 = float(galdef["E_gamma_min"])
            fac = float(galdef["E_gamma_factor"])
            want = e0 * fac ** np.arange(sm["E_mev"].size)
            if not np.allclose(sm["E_mev"], want, rtol=1e-5):
                raise GalpropFormatError(
                    "%s: energy grid %r..%r (%d) does not follow galdef E_gamma_min=%g, E_gamma_factor=%g"
                    % (sm["label"], sm["E_mev"][0], sm["E_mev"][-1], sm["E_mev"].size, e0, fac))
            if "E_gamma_max" in galdef and sm["E_mev"][-1] > float(galdef["E_gamma_max"]) * (1 + 1e-6):
                raise GalpropFormatError("%s: top energy above galdef E_gamma_max" % sm["label"])


def check_same_grid(maps):
    ref = maps[0]
    for m in maps[1:]:
        if m["nside"] != ref["nside"] or m["ordering"] != ref["ordering"]:
            raise GalpropFormatError("%s and %s differ in NSIDE/ORDERING" % (ref["label"], m["label"]))
        if m["E_mev"].shape != ref["E_mev"].shape or not np.allclose(m["E_mev"], ref["E_mev"], rtol=1e-10):
            raise GalpropFormatError("%s and %s have different energy grids" % (ref["label"], m["label"]))


def parse_galdef_values(path):
    """name -> first value token, as galdef_v54_to_v57_check.py reads it."""
    out = {}
    with open(path) as f:
        for raw in f:
            if "=" not in raw:
                continue
            name, _, rhs = raw.partition("=")
            name = name.strip()
            if not name or " " in name:
                continue
            toks = rhs.split()
            out.setdefault(name, toks[0] if toks else "")
    return out
