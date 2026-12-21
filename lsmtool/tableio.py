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

TGSS_URL = "https://tgssadr.strw.leidenuniv.nl/cgi-bin/gsmv5.cgi"
GSM_URL = "https://lcs165.lofar.eu/cgi-bin/gsmv1.cgi"
LOTSS_URL = "https://vo.astron.nl/lotss_dr3/q/gaus_cone/form"
VIZIER_URL = "https://vizier.u-strasbg.fr/viz-bin/votable/-A?-source=VIII"

ALLOWED_VO_SERVICES = {
    "nvss": f"{VIZIER_URL}/65&amp;",
    "wenss": f"{VIZIER_URL}/62A&amp;",
    "vlssr": f"{VIZIER_URL}/97&amp;",
}

ALLOWED_SURVEYS = {"lotss": "LoTSS", "tgss": "TGSS", "gsm": "GSM", }
ALLOWED_REMOTE_SERVICES = {*ALLOWED_VO_SERVICES, *ALLOWED_SURVEYS}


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


def coneSearch(VOService, position, radius):
    """
    Returns table from a VO cone search.

    Parameters
    ----------
    VOService : str
        Name of VO service to query (must be one of ALLOWED_VO_SERVICES)
    position : list of floats
        A list specifying a position as [RA, Dec] in either makesourcedb
        format (e.g., ['12:23:43.21', '+22.34.21.2']) or in degrees (e.g.,
        [123.2312, 23.3422])
    radius : float or str, optional
        Radius in degrees (if float) or 'value unit' (if str; e.g.,
        '30 arcsec') for cone search region

    """

    log = logging.getLogger("LSMTool.Load")

    # Define the mapping to go from the VO catalog column names to the
    # makesourcedb column names
    columnMapping = {
        "nvss": {
            "NVSS": "name",
            "RAJ2000": "ra",
            "DEJ2000": "dec",
            "S1.4": "i",
            "MajAxis": "majoraxis",
            "MinAxis": "minoraxis",
        },
        "wenss": {
            "Name": "name",
            "RAJ2000": "ra",
            "DEJ2000": "dec",
            "Sint": "i",
            "MajAxis": "majoraxis",
            "MinAxis": "minoraxis",
            "PA": "orientation",
        },
        "vlssr": {
            "Name": "name",
            "RAJ2000": "ra",
            "DEJ2000": "dec",
            "Sp": "i",
            "MajAx": "majoraxis",
            "MinAx": "minoraxis",
            "PA": "orientation",
        },
    }

    # Define various properties of the VO catalog:
    #   fluxtype - type of flux density: "int" for total integrated flux,
    #              "peak" for peak flux density
    #   fluxunits - units of flux density
    #   deconvolved - whether the semimajor and semiminor axes are deconvolved or not
    #   psf - the point spread function in degrees
    #   referencefrequency - the reference frequency in Hz
    catalogProperties = {
        "nvss": {
            "fluxtype": "int",
            "fluxunits": "mJy",
            "deconvolved": True,
            "psf": 0.0125,
            "referencefrequency": 1.4e9,
        },
        "wenss": {
            "fluxtype": "int",
            "fluxunits": "mJy",
            "deconvolved": True,
            "psf": 0.015,
            "referencefrequency": 325e6,
        },
        "vlssr": {
            "fluxtype": "peak",
            "fluxunits": "Jy",
            "deconvolved": False,
            "psf": 0.0208,
            "referencefrequency": 74e6,
        },
    }

    if VOService.lower() in ALLOWED_VO_SERVICES:
        url = ALLOWED_VO_SERVICES[VOService.lower()]
    else:
        raise ValueError(
            "VO query service not known. Allowed services are: {0}".format(
                ALLOWED_VO_SERVICES.keys()
            )
        )

    # Get raw VO catalog
    log.debug("Querying VO service...")
    try:
        RANorm, DecNorm = RADec2Angle(position[0], position[1])
        position = [RANorm[0].value, DecNorm[0].value]
    except TypeError:
        raise ValueError("VO query positon not understood.")
    try:
        radius = Angle(radius, unit="degree").value
    except TypeError:
        raise ValueError("VO query radius not understood.")
    try:
        VOcatalog = vo.conesearch(url, position, radius=radius)
    except vo.dal.exceptions.DALAccessError as e:
        # DALAccessError is the base class for all PyVO exceptions,
        # so catching it should catch all of them
        raise ConnectionError(
            "Problem communicating with the VO service: {0}".format(e)
        )

    log.debug("Creating table...")
    try:
        table = Table.read(VOcatalog.votable)
    except IndexError:
        # Empty query result
        log.error("No sources found. Sky model is empty.")
        table = makeEmptyTable()
        return table
    table = convertExternalTable(
        table,
        columnMapping[VOService.lower()],
        catalogProperties[VOService.lower()],
    )

    return table


def convertExternalTable(table, columnMapping, catalogProperties):
    """
    Converts an external table to a makesourcedb compatible one.

    Parameters
    ----------
    table : Table
        External table to convert
    columnMapping : dict
        Dict that defines the column name mapping from external table to
        makesourcedb columns
    catalogProperties : dict
        Dict that defines the catalog properties. Currently, these consist
        of 'fluxtype', 'deconvolved', 'psf', 'referencefrequency', and
        'fluxunits'
    """
    log = logging.getLogger("LSMTool.Load")

    # Add required columns
    for colName in REQUIRED_COLUMN_NAMES:
        for k, v in columnMapping.items():
            if v == colName.lower():
                tableColname = k
                break
        if tableColname not in table.colnames:
            if colName.lower() == "name":
                # If the "name" column is missing, generate simple source names
                col = Column(
                    name=tableColname,
                    data=[f"source_{indx}" for indx in range(len(table))],
                )
                table.add_column(col)
            elif colName.lower() != "type":
                # If any other column is missing (except "type", which is set
                # later), raise an error
                raise ValueError(
                    f'VO table lacks the expected column "{tableColname}". '
                    "Please check the VO service for problems."
                )

    # Remove unneeded columns
    colsToRemove = []
    for colName in table.colnames:
        if colName not in columnMapping:
            colsToRemove.append(colName)
        elif columnMapping[colName] not in ALLOWED_COLUMN_NAMES:
            colsToRemove.append(colName)
    for colName in colsToRemove:
        table.remove_column(colName)

    # Rename columns to match makesourcedb conventions
    for colName in table.colnames:
        if colName != ALLOWED_COLUMN_NAMES[columnMapping[colName]]:
            table.rename_column(
                colName, ALLOWED_COLUMN_NAMES[columnMapping[colName]]
            )

    # Convert RA and Dec to Angle objects
    log.debug("Converting RA and Dec...")
    RARaw = table["Ra"].data.tolist()
    DecRaw = table["Dec"].data.tolist()
    RANorm, DecNorm = RADec2Angle(RARaw, DecRaw)

    RACol = Column(name="Ra", data=RANorm)
    RACol.format = raformat
    RAIndx = table.keys().index("Ra")
    table.remove_column("Ra")
    table.add_column(RACol, index=RAIndx)

    DecCol = Column(name="Dec", data=DecNorm)
    DecCol.format = decformat
    DecIndx = table.keys().index("Dec")
    table.remove_column("Dec")
    table.add_column(DecCol, index=DecIndx)

    # Make sure Name is a str column
    NameRaw = table["Name"].data.tolist()
    NameCol = Column(name="Name", data=NameRaw, dtype="U100")
    table.remove_column("Name")
    table.add_column(NameCol, index=0)

    # Convert flux and axis values to floats
    for name in ["I", "MajorAxis", "MinorAxis", "Orientation"]:
        if name in table.colnames:
            indx = table.index_column(name)
            intRaw = table[name].data.tolist()
            floatCol = Column(name=name, data=intRaw, dtype="float")
            table.remove_column(name)
            table.add_column(floatCol, index=indx)

    # Add source-type column and convert fluxes to integrated values if needed
    types = ["POINT"] * len(table)
    if (
        "minoraxis" in columnMapping.values()
        and "majoraxis" in columnMapping.values()
    ):
        for i, (minor, major) in enumerate(
            zip(
                table[ALLOWED_COLUMN_NAMES["minoraxis"]],
                table[ALLOWED_COLUMN_NAMES["majoraxis"]],
            )
        ):
            if (catalogProperties["deconvolved"] and minor > 0.0) or (
                not catalogProperties["deconvolved"]
                and minor > catalogProperties["psf"]
            ):
                types[i] = "GAUSSIAN"
                if catalogProperties["fluxtype"] == "peak":
                    # For extended sources in catalogs with peak flux, we need
                    # to correct from peak to total flux using the source size
                    table.columns[ALLOWED_COLUMN_NAMES["i"]][i] *= (
                        minor * major / catalogProperties["psf"] ** 2
                    )
            else:
                # Make sure semimajor and semiminor axes and orientation are 0 for POINT type
                table[ALLOWED_COLUMN_NAMES["minoraxis"]][i] = 0.0
                table[ALLOWED_COLUMN_NAMES["majoraxis"]][i] = 0.0
                if "orientation" in columnMapping.values():
                    table[ALLOWED_COLUMN_NAMES["orientation"]][i] = 0.0
    col = Column(name="Type", data=types, dtype="U100")
    table.add_column(col, index=1)

    # Add reference-frequency column if missing
    if not "referencefrequency" in columnMapping.values():
        refFreq = catalogProperties["referencefrequency"]
        col = Column(
            name="ReferenceFrequency",
            data=np.array([refFreq] * len(table), dtype=float),
        )
        table.add_column(col)

    # Set column units and default values
    for i, colName in enumerate(table.colnames):
        log.debug(
            "Setting units for column '{0}' to {1}".format(
                colName, ALLOWED_COLUMN_UNITS[colName.lower()]
            )
        )
        if colName == "I":
            table.columns[colName].unit = catalogProperties["fluxunits"]
            table.columns[colName].convert_unit_to("Jy")
            table.columns[colName].format = fluxformat
        else:
            table.columns[colName].unit = ALLOWED_COLUMN_UNITS[colName.lower()]

        if (
            hasattr(table.columns[colName], "filled")
            and ALLOWED_COLUMN_DEFAULTS[colName.lower()] is not None
        ):
            # Note: we used deepcopy() here to ensure that the original
            # is not altered by later changes to fillVal
            fillVal = deepcopy(ALLOWED_COLUMN_DEFAULTS)[colName.lower()]
            log.debug(
                "Setting default value for column '{0}' to {1}".format(
                    colName, fillVal
                )
            )
            if colName == "SpectralIndex":
                # We cannot set the fill value to a list/array, so just use a float
                fillVal = 0.0
            table.columns[colName].set_fill_value(fillVal)

    return table


def getQueryInputs(position, radius):
    """
    Returns the inputs for a non-VO-compatible catalog search.

    Parameters
    ----------
    position : list of floats
        A list specifying a position as [RA, Dec] in either makesourcedb
        format (e.g., ['12:23:43.21', '+22.34.21.2']) or in degrees (e.g.,
        [123.2312, 23.3422])
    radius : float or str
        Radius in degrees (if float) or 'value unit' (if str; e.g.,
        '30 arcsec') for cone search region

    Returns
    -------
    RA : float
        RA in degrees of query position
    Dec : float
        Dec in degrees of query position
    radius : float
        Radius in degrees of query cone

    Raises
    ------
    ValueError
        Raised when the input radius cannot be converted to degrees,
        usually due to improperly specified units
    """
    RANorm, DecNorm = RADec2Angle(position[0], position[1])
    try:
        radius = Angle(radius, unit="degree").value
    except TypeError:
        raise ValueError('Query radius "{}" not understood.'.format(radius))

    return (RANorm[0].value, DecNorm[0].value, radius)


def queryNonVOService(url, format="makesourcedb"):
    """
    Returns the table from a non-VO service.

    Parameters
    ----------
    url : str
        URL of catalog
    format : str, optional
        Format to use when reading the catalog. Any format accepted by
        Table.read() is valid

    Raises
    ------
    ConnectionError
        Raised when the wget call returns a nonzero return code, indicating
        a problem with the connection to the service

    """

    # Use a temp file in the current working directory, as typical temp
    # directories like /tmp may be too small
    with tempfile.NamedTemporaryFile(dir=os.getcwd()) as outFile:
        cmd = ["wget", "-nv", "-O", outFile.name, url]

        try:
            cp = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired as e:
            raise ConnectionError("Catalog download timed out.") from e

        if cp.returncode != 0:
            raise ConnectionError(cp.stderr)

        # Read the first character to check for an empty file, as VO queries
        # that return no sources result in empty files
        if not outFile.read(1):
            table = makeEmptyTable()
        else:
            table = Table.read(outFile.name, format=format, header_start=0)

    return table


def getTGSS(position, radius):
    """
    Returns the table from a TGSS search.

    Parameters
    ----------
    position : list of floats
        A list specifying a position as [RA, Dec] in either makesourcedb
        format (e.g., ['12:23:43.21', '+22.34.21.2']) or in degrees (e.g.,
        [123.2312, 23.3422])
    radius : float or str
        Radius in degrees (if float) or 'value unit' (if str; e.g.,
        '30 arcsec') for cone search region

    """
    log = logging.getLogger("LSMTool.Load")

    log.debug("Querying TGSS...")
    RA, Dec, radius = getQueryInputs(position, radius)
    url = TGSS_URL + "?coord={0},{1}&radius={2}&unit=deg&deconv=y".format(
        RA, Dec, radius
    )
    table = queryNonVOService(url, format="makesourcedb")

    return table


def getGSM(position, radius):
    """
    Returns the table from a GSM search.

    Parameters
    ----------
    position : list of floats
        A list specifying a position as [RA, Dec] in either makesourcedb
        format (e.g., ['12:23:43.21', '+22.34.21.2']) or in degrees (e.g.,
        [123.2312, 23.3422])
    radius : float or str
        Radius in degrees (if float) or 'value unit' (if str; e.g.,
        '30 arcsec') for cone search region

    """
    log = logging.getLogger("LSMTool.Load")

    log.debug("Querying GSM...")
    RA, Dec, radius = getQueryInputs(position, radius)
    url = GSM_URL + "?coord={0},{1}&radius={2}&unit=deg&deconv=y".format(
        RA, Dec, radius
    )
    table = queryNonVOService(url, format="makesourcedb")

    return table


def getLoTSS(position, radius):
    """
    Returns table from a LoTSS search.

    Parameters
    ----------
    position : list of floats
        A list specifying a position as [RA, Dec] in either makesourcedb
        format (e.g., ['12:23:43.21', '+22.34.21.2']) or in degrees (e.g.,
        [123.2312, 23.3422])
    radius : float or str
        Radius in degrees (if float) or 'value unit' (if str; e.g.,
        '30 arcsec') for cone search region

    """
    log = logging.getLogger("LSMTool.Load")

    columnMapping = {
        "Source_Name": "name",
        "RA": "ra",
        "DEC": "dec",
        "Total_flux": "i",
        "DC_Maj": "majoraxis",
        "DC_Min": "minoraxis",
        "PA": "orientation",
    }
    catalogProperties = {
        "fluxtype": "int",
        "fluxunits": "mJy",
        "deconvolved": True,
        "psf": 0.00167,
        "referencefrequency": 1.4e8,
    }

    log.debug("Querying LoTSS...")
    RA, Dec, radius = getQueryInputs(position, radius)
    radius *= 60  # LoTSS query requires arcmin, not degrees
    url = (
        LOTSS_URL
        + "?__nevow_form__=genForm&"
        "hscs_pos={0}%2C%20{1}&hscs_sr={2}&_DBOPTIONS_ORDER=&"
        "_DBOPTIONS_DIR=ASC&MAXREC=100000&_FORMAT=CSV&submit=Go".format(
            RA, Dec, radius
        )
    )
    table = queryNonVOService(url, format="ascii.csv")
    table = convertExternalTable(table, columnMapping, catalogProperties)

    return table



def get_survey(survey, position, radius):
    """
    Query a remote astronomical survey for sources within a specified region and
    return the results as an astropy Table.

    Parameters
    ----------
    survey : str
        Name of the survey to query (e.g.,'LOTSS', 'NVSS' or 'TGSS').
    position :  list of floats
        A list specifying a position as [RA, Dec] in either makesourcedb
        format (e.g., ['12:23:43.21', '+22.34.21.2']) or in degrees (e.g.,
        [123.2312, 23.3422]).
    radius : float or str
        Radius in degrees (if float) or 'value unit' (if str; e.g., '30 arcsec')
        for cone search region.


    Returns
    -------
    Table
        Catalog of sources within the specified region.

    Raises
    ------
    ValueError
        If the specified survey is not recognized. 
    """
    
    if survey := ALLOWED_SURVEYS.get(survey.lower()):
        query_method = getattr(sys.modules[__name__], f"get{survey}")
        return query_method(position, radius)

    raise ValueError(
            f"Survey {survey} is not recognized. Allowed surveys are: "
            f"{ALLOWED_SURVEYS}")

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
