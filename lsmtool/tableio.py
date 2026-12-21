"""
Defines astropy.table reader and writer functions for the following formats
  - makesourcedb/BBS (reader and writer)
  - ds9 (writer only)
  - kvis (writer only)
"""

import numbers
import os
import re
import urllib.parse

import astropy.io.ascii as ascii
import astropy.units as u
import numpy as np
import numpy.ma as ma
import pyvo as vo
from astropy.coordinates import Angle, SkyCoord
from astropy.table import Column, MaskedColumn, Table
from packaging.version import Version

from .operations_lib import normalize_ra_dec


_EXPECTED_LSM_COLUMN_NAMES = [
    "component_id",
    "source_id",
    "ra_deg",
    "dec_deg",
    "a_arcsec",
    "b_arcsec",
    "pa_deg",
    "spec_idx",
    "log_spec_idx",
    "i_pol_jy",
    "ref_freq_hz",
    "epoch",
]

def raformat(val):
    """
    Column formatter for RA values.

    Parameters
    ----------
    val : float
        Input RA value in deg

    Returns
    -------
    valstr : str
        Formatted string as 'hh:mm:ss.s'

    """
    return Angle(val, unit="degree").to_string(unit="hourangle", sep=":")


def decformat(val):
    """
    Column formatter for Dec values.

    Parameters
    ----------
    val : float
        Input Dec value in deg

    Returns
    -------
    valstr : str
        Formatted string as 'dd.mm.ss.s'

    """
    return Angle(val, unit="degree").to_string(unit="degree", sep=".")


def fluxformat(val):
    """
    Column formatter for flux density values.

    Parameters
    ----------
    val : float
        Input flux density value in Jy

    Returns
    -------
    valstr : str
        Formatted string to 3 digits

    """
    if type(val) is ma.core.MaskedConstant:
        return "{}".format(val)
    else:
        return "{0:0.3f}".format(val)


# Restrict the fast path to ordinary sexagesimal coordinates. Astropy handles
# other formats and boundary values (including its warnings for 60 seconds).
_SEXAGESIMAL = re.compile(
    r"([+-]?[0-9]{1,3})([:.])([0-5][0-9])\2([0-5][0-9](?:\.[0-9]+)?)"
)


def _parse_sexagesimal(values, hourangle=False):
    """Return an Angle array for common sky-model strings, or None to defer."""
    components = np.empty((3, len(values)))
    for i, value in enumerate(values):
        if not isinstance(value, str):
            return None

        match = _SEXAGESIMAL.fullmatch(value)
        if match is None or (hourangle and match[2] != ":"):
            return None

        first = float(match[1])
        if hourangle and abs(first) >= 24:
            return None

        seconds = float(match[4])
        if seconds >= 60:
            # Decimal values just below 60 can round to 60 in float64.
            return None

        components[:, i] = first, float(match[3]), seconds

    first, minutes, seconds = components
    # Use the same operation order and unit conversion as Astropy, including
    # the sign of negative zero in coordinates such as -00:30:00.
    magnitude = np.abs(first) + minutes / 60.0
    magnitude += seconds / 3600.0
    values = np.copysign(magnitude, first)
    return Angle(values, unit="hourangle" if hourangle else "deg").to("deg")


def _is_scalar(x):
    if isinstance(x, np.ndarray):  # Includes Astropy Angle and Quantity
        return x.ndim == 0
    return isinstance(x, (str, numbers.Real))


def RADec2Angle(RA, Dec):
    """
    Returns normalized Angle objects for input RA, Dec values.

    Parameters
    ----------
    RA : str, float or array-like
        Values of RA to convert. Can be strings in makesourcedb format or
        floats in degrees (`astropy.coordinates.Angle` are also supported)
    Dec : str, float or array-like
        Values of Dec to convert. Can be strings in makesourcedb format or
        floats in degrees (`astropy.coordinates.Angle` are also supported)

    Returns
    -------
    RAAngle : astropy.coordinates.Angle
        The RA, normalized to [0, 360)
    DecAngle : astropy.coordinates.Angle
        The Dec, normalized to [-90, 90].
    """

    if _is_scalar(RA):
        RA = [RA]
    if _is_scalar(Dec):
        Dec = [Dec]

    if len(RA) and isinstance(RA[0], str):
        try:
            RAAngle = _parse_sexagesimal(RA, hourangle=True)
            if RAAngle is None:
                RAAngle = Angle(Angle(RA, unit=u.hourangle), unit=u.deg)
        except Exception as e:
            raise ValueError(
                "RA not understood (must be string in "
                "makesourcedb format or float in degrees): {0}".format(e)
            )
    else:
        RAAngle = Angle(RA, unit=u.deg)

    if len(Dec) and isinstance(Dec[0], str):
        try:
            DecAngle = _parse_sexagesimal(Dec)
            if DecAngle is None:
                DecAngle = Angle(Dec, unit=u.deg)
        except ValueError:
            try:
                DecSex = [decstr.replace(".", ":", 2) for decstr in Dec]
                DecAngle = Angle(DecSex, unit=u.deg)
            except Exception as e:
                raise ValueError(
                    "Dec not understood (must be string in "
                    "makesourcedb format or float in degrees): {0}".format(e)
                )
        except Exception as e:
            raise ValueError(
                "Dec not understood (must be string in "
                "makesourcedb format or float in degrees): {0}".format(e)
            )
    else:
        DecAngle = Angle(Dec, unit=u.deg)

    # Match the paired-coordinate behavior of zip, without constructing an
    # Angle object for every individual coordinate. Work in degrees so input
    # Angle arrays in other units are handled consistently.
    size = min(len(RAAngle), len(DecAngle))
    RANorm, DecNorm = normalize_ra_dec(
        RAAngle.degree[:size], DecAngle.degree[:size]
    )

    return Angle(RANorm, unit=u.deg), Angle(DecNorm, unit=u.deg)


def broadcastTable(fileName):
    """
    Sends a table via SAMP.

    Parameters
    ----------
    fileName : str
        Name of sky model file to broadcast

    """

    client = vo.samp.SAMPIntegratedClient()
    client.connect()

    params = {}
    params["url"] = urllib.parse.urljoin("file:", os.path.abspath(fileName))
    params["name"] = "LSMTool sky model"
    message = {}
    message["samp.mtype"] = "table.load.votable"
    message["samp.params"] = params

    # Send message
    client.call_all("lsmtool", message)

    # Disconnect from the SAMP hub
    client.disconnect()


def makeEmptyTable():
    """
    Returns an empty sky model table.
    """
    outlines = ["Z, Z, 0.0, 0.0, 0.0\n"]
    colNames = ["Name", "Type", "Ra", "Dec", "I"]
    converters = {}
    nameCol = "col{0}".format(colNames.index("Name") + 1)
    converters[nameCol] = [ascii.convert_numpy("U100")]
    typeCol = "col{0}".format(colNames.index("Type") + 1)
    converters[typeCol] = [ascii.convert_numpy("U100")]
    table = Table.read(
        outlines,
        guess=False,
        format="ascii.no_header",
        delimiter=",",
        names=colNames,
        comment="#",
        data_start=0,
        converters=converters,
    )
    table.remove_rows(0)
    return table
