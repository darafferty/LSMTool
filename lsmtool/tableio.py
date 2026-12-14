"""
Defines astropy.table reader and writer functions for the following formats
  - makesourcedb/BBS (reader and writer)
  - ds9 (writer only)
  - kvis (writer only)
"""

import io
import itertools
import sys
import logging
import numbers
import os
import re
import subprocess
import tempfile
import urllib.parse
from ast import literal_eval
from copy import deepcopy

import astropy
import astropy.io.ascii as ascii
import astropy.units as u
import numpy as np
import numpy.ma as ma
import pyvo as vo
from astropy.coordinates import Angle, SkyCoord
from astropy.io import registry
from astropy.table import Column, MaskedColumn, Table
from packaging.version import Version

from .operations_lib import normalize_ra_dec

try:
    from . import _skymodel
except ImportError:
    _skymodel = None


# Define the valid columns here as dictionaries. The entry key is the lower-case
# name of the column, the entry value is the key used in the astropy table of the
# SkyModel object. For details, see:
# https://www.astron.nl/lofarwiki/doku.php?id=public:user_software:documentation:makesourcedb
ALLOWED_COLUMN_NAMES = {
    "name": "Name",
    "type": "Type",
    "patch": "Patch",
    "ra": "Ra",
    "dec": "Dec",
    "i": "I",
    "q": "Q",
    "u": "U",
    "v": "V",
    "majoraxis": "MajorAxis",
    "minoraxis": "MinorAxis",
    "orientation": "Orientation",
    "orientationisabsolute": "OrientationIsAbsolute",
    "ishapelet": "IShapelet",
    "qshapelet": "QShapelet",
    "ushapelet": "UShapelet",
    "vshapelet": "VShapelet",
    "category": "Category",
    "logarithmicsi": "LogarithmicSI",
    "rotationmeasure": "RotationMeasure",
    "polarizationangle": "PolarizationAngle",
    "polarizedfraction": "PolarizedFraction",
    "referencewavelength": "ReferenceWavelength",
    "referencefrequency": "ReferenceFrequency",
    "spectralindex": "SpectralIndex",
}

ALLOWED_COLUMN_UNITS = {
    "name": None,
    "type": None,
    "patch": None,
    "ra": "degree",
    "dec": "degree",
    "i": "Jy",
    "i-apparent": "Jy",
    "q": "Jy",
    "u": "Jy",
    "v": "Jy",
    "majoraxis": "arcsec",
    "minoraxis": "arcsec",
    "orientation": "degree",
    "orientationisabsolute": None,
    "ishapelet": None,
    "qshapelet": None,
    "ushapelet": None,
    "vshapelet": None,
    "category": None,
    "logarithmicsi": None,
    "rotationmeasure": "rad/m^2",
    "polarizationangle": "rad",
    "polarizedfraction": "PolarizedFraction",
    "referencewavelength": "ReferenceWavelength",
    "referencefrequency": "Hz",
    "spectralindex": None,
}

ALLOWED_COLUMN_DEFAULTS = {
    "name": "N/A",
    "type": "N/A",
    "patch": "N/A",
    "ra": 0.0,
    "dec": 0.0,
    "i": 0.0,
    "q": 0.0,
    "u": 0.0,
    "v": 0.0,
    "majoraxis": 0.0,
    "minoraxis": 0.0,
    "orientation": 0.0,
    "orientationisabsolute": "false",
    "ishapelet": "N/A",
    "qshapelet": "N/A",
    "ushapelet": "N/A",
    "vshapelet": "N/A",
    "category": 2,
    "logarithmicsi": "true",
    "rotationmeasure": 0.0,
    "polarizationangle": 0.0,
    "polarizedfraction": 0.0,
    "referencewavelength": "N/A",
    "referencefrequency": 0.0,
    "spectralindex": [0.0],
}

REQUIRED_COLUMN_NAMES = ["Name", "Type", "Ra", "Dec", "I"]

ALLOWED_VO_SERVICES = {
    "nvss": "http://vizier.u-strasbg.fr/viz-bin/votable/-A?-source=VIII/65&amp;",
    "wenss": "http://vizier.u-strasbg.fr/viz-bin/votable/-A?-source=VIII/62A&amp;",
    "vlssr": "http://vizier.u-strasbg.fr/viz-bin/votable/-A?-source=VIII/97&amp;",
}
ALLOWED_SURVEYS = {"lotss": "LoTSS", "tgss": "TGSS", "gsm": "GSM", }
ALLOWED_REMOTE_SERVICES = {*ALLOWED_VO_SERVICES, *ALLOWED_SURVEYS}


# Define the various non-VO URLs used for downloading sky models
TGSS_URL = "http://tgssadr.strw.leidenuniv.nl/cgi-bin/gsmv5.cgi"
GSM_URL = "https://lcs165.lofar.eu/cgi-bin/gsmv1.cgi"
LOTSS_URL = "https://vo.astron.nl/lotss_dr3/q/gaus_cone/form"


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

FORMAT_LINE_REGEX = re.compile(
    r"""(?xsmi)
    \#?\s*                      # optional comment opens format string
    (?P<fmt>format\s*=\s*)?     # optional opening "format" specifier
    (?P<bracket>\()?            # optional opening bracket "("
        (?P<columns>[^\n\)]+?)  # column definitions (match anything except
                                # newline non-greedily)
    (?(bracket)\)|)             # optional closing bracket matched only if
                                # opening bracket present
    (?P<fmt_tail>               # optional format specifier following column
      (?(fmt)|(\s*=\s*)format)  # definitions. Only matched if opening "format"
    )                           # is missing.
    \s*$                        # trailing whitespace up to line end
    """
)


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


def skyModelReader(fileName, header_start=0):
    """
    Reads a makesourcedb sky model file into an astropy table.

    See https://www.astron.nl/lofarwiki/doku.php?id=public:user_software:documentation:makesourcedb
    for details. Note that source names, types, and patch names are limited to
    a length of 100 characters.

    Parameters
    ----------
    fileName : str
        Input ASCII file from which the sky model is read. Must
        respect the makesourcedb format
    header_start : int, optional
        Line number at which header starts

    Returns
    -------
    table : astropy.table.Table

    """
    if (
        _skymodel is not None
        and isinstance(fileName, (str, bytes, os.PathLike))
        and isinstance(header_start, int)
        and header_start == 0
    ):
        try:
            return _read_skymodel_native(fileName)
        except (ValueError, _skymodel.ReadError) as error:
            logging.getLogger("LSMTool.Load").debug(
                "Using Python sky model reader: %s", error
            )
    return _read_skymodel_python(fileName, header_start)


def _read_skymodel_native(fileName):
    log = logging.getLogger("LSMTool.Load")
    columns, (_, _, defaults, meta), patches, skipped = _skymodel.read_columns(
        os.fsencode(fileName), processFormatString, u.hourangle.to(u.deg)
    )
    for _ in range(skipped):
        log.warning(
            "One or more NaNs found in the sky model. Sources and "
            "patches with NaNs will be ignored."
        )
    if not len(columns[0][1]):
        log.warning(
            "Sky model contains no sources. Check that it is a valid skymodel for this dataset"
        )
        return makeEmptyTable()

    table_columns = []
    for (name, values, mask), fill in zip(columns, defaults):
        unit = ALLOWED_COLUMN_UNITS[name.lower()]
        if mask is None:
            column = Column(values, name=name, unit=unit, copy=False)
        else:
            column = MaskedColumn(
                values, mask=mask, name=name, unit=unit, copy=False
            )
            column.set_fill_value(0.0 if name == "SpectralIndex" else fill)
        table_columns.append(column)
    if patches:
        # Convert the [ra, dec] pairs with numpy in one go: astropy converts
        # each pair of a nested list separately.
        positions = np.array(list(patches.values()), dtype=float)
        ras = _scalar_angles(Angle(positions[:, 0], unit=u.deg))
        decs = _scalar_angles(Angle(positions[:, 1], unit=u.deg))
        meta.update(
            (name, [ra, dec]) for name, ra, dec in zip(patches, ras, decs)
        )
    table = Table(table_columns, meta=meta, copy=False)
    table["Ra"].format = raformat
    table["Dec"].format = decformat
    table["I"].format = fluxformat
    return table


def _read_skymodel_python(fileName, header_start=0):
    log = logging.getLogger("LSMTool.Load")

    # Open the input file
    with open(fileName) as modelFile:
        log.debug("Reading {0}".format(fileName))
        text = modelFile.read()
        has_quotes = '"' in text
        lines = text.split("\n")
        del text

        # Read format line
        formatString = None
        for line in lines[header_start:]:
            if "format" in line.lower():
                formatString = line
                break
    if formatString is None:
        raise IOError(
            "No valid format line found in file '{0}'.".format(fileName)
        )

    # Process the header
    colNames, hasPatches, colDefaults, metaDict = processFormatString(
        formatString
    )

    # Split the source lines into fields, and store the patch positions
    log.debug("Reading file...")
    rows = _split_lines(lines, metaDict, colNames)
    del lines

    # Handle empty skymodels
    if len(rows) == 0:
        log.warning(
            "Sky model contains no sources. Check that it is a valid skymodel for this dataset"
        )
        return makeEmptyTable()

    # Astropy handles CSV quoting. Inspect fields only if the file has quotes,
    # since those in the header or comments do not affect the source rows.
    if has_quotes and any('"' in "".join(row) for row in rows):
        outlines = [",".join(row) for row in rows] + ["\n"]
        return createTable(outlines, metaDict, colNames, colDefaults)
    return createTable(None, metaDict, colNames, colDefaults, rows)


def createTable(outlines, metaDict, colNames, colDefaults, rows=None):
    """
    Creates an astropy table from inputs.

    Parameters
    ----------
    outlines : list of str
        Input lines. Can be None if ``rows`` is given.
    metaDict : dict
        Input meta data
    colNames : list of str
        Input column names
    colDefaults : list
        Input column default values
    rows : list of list of str, optional
        Fields of the input lines. If given, the table is created from these
        directly, if possible.

    Returns
    -------
    table : astropy.table.Table

    """
    log = logging.getLogger("LSMTool.Load")

    # Before loading table into an astropy Table object, set lengths of Name,
    # Patch, and Type columns to 100 characters to ensure long names are not
    # truncated. The LogarithmicSI and OrientationIsAbsolute columns are set
    # to 5 characters to allow true/false values to be stored as strings without
    # truncation. Due to a change in the astropy table API with v4.1, we have to
    # check the version and use the appropriate column names
    if Version(astropy.__version__) < Version("4.1"):
        # Use the input column names for the converters
        nameCol = "col{0}".format(colNames.index("Name") + 1)
        typeCol = "col{0}".format(colNames.index("Type") + 1)
        if "Patch" in colNames:
            patchCol = "col{0}".format(colNames.index("Patch") + 1)
        if "LogarithmicSI" in colNames:
            logSICol = "col{0}".format(colNames.index("LogarithmicSI") + 1)
        if "OrientationIsAbsolute" in colNames:
            orienCol = "col{0}".format(
                colNames.index("OrientationIsAbsolute") + 1
            )
    else:
        # Use the output column names for the converters
        nameCol = "Name"
        typeCol = "Type"
        patchCol = "Patch"
        logSICol = "LogarithmicSI"
        orienCol = "OrientationIsAbsolute"
    converters = {}
    converters[nameCol] = [ascii.convert_numpy("U100")]
    converters[typeCol] = [ascii.convert_numpy("U100")]
    if "Patch" in colNames:
        converters[patchCol] = [ascii.convert_numpy("U100")]
    if "LogarithmicSI" in colNames:
        converters[logSICol] = [ascii.convert_numpy("U5")]
    if "OrientationIsAbsolute" in colNames:
        converters[orienCol] = [ascii.convert_numpy("U5")]

    log.debug("Creating table...")
    table = None
    if rows is not None:
        table = _table_from_rows(rows, colNames, converters)
    if table is None:
        if outlines is None:
            outlines = [",".join(row) for row in rows]
            outlines.append("\n")  # needed in case of single-line sky models
        table = Table.read(
            "\n".join(outlines),
            guess=False,
            format="ascii.no_header",
            delimiter=",",
            names=colNames,
            comment="#",
            data_start=0,
            converters=converters,
        )

    # Convert spectral index values from strings to arrays.
    if "SpectralIndex" in table.keys():
        log.debug("Converting spectral indices...")
        spec_data, spec_mask = _parse_spectral_index(
            table["SpectralIndex"], colDefaults[colNames.index("SpectralIndex")]
        )
        log.debug(
            "Maximum number of spectral-index terms in model: {0}".format(
                spec_data.shape[1]
            )
        )
        specCol = MaskedColumn(name="SpectralIndex", data=spec_data)
        specCol.mask = spec_mask
        specIndx = table.keys().index("SpectralIndex")
        table.remove_column("SpectralIndex")
        table.add_column(specCol, index=specIndx)

    # Convert RA and Dec to Angle objects
    log.debug("Converting RA and Dec...")
    # The fast path gives the coordinates in degrees already: converting those
    # to lists would make RADec2Angle create an Angle for each value
    ra_raw, dec_raw = (
        data
        if data.dtype.kind == "f" and not ma.isMaskedArray(data)
        else data.tolist()
        for data in (table["Ra"].data, table["Dec"].data)
    )
    RANorm, DecNorm = RADec2Angle(ra_raw, dec_raw)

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

    table.columns["I"].format = fluxformat

    # Set column units and default values
    for i, colName in enumerate(colNames):
        log.debug(
            "Setting units for column '{0}' to {1}".format(
                colName, ALLOWED_COLUMN_UNITS[colName.lower()]
            )
        )
        table.columns[colName].unit = ALLOWED_COLUMN_UNITS[colName.lower()]

        if (
            hasattr(table.columns[colName], "filled")
            and colDefaults[i] is not None
        ):
            fillVal = colDefaults[i]
            log.debug(
                "Setting default value for column '{0}' to {1}".format(
                    colName, fillVal
                )
            )
            if colName == "SpectralIndex":
                # We cannot set the fill value to a list/array, so just use a float
                fillVal = 0.0
            table.columns[colName].set_fill_value(fillVal)
    table.meta = metaDict

    return table


def processFormatString(formatString):
    """
    Proccesses the header string.

    Parameters
    ----------
    formatString : str
        Header line

    Returns
    -------
    colNames : list of str
        Output column names
    hasPatches : bool
        Flag for patches
    colDefaults : dict
        Default values
    metaDict : dict
        Output meta data

    """
    formatString = formatString.strip()
    formatString = formatString.strip("# ")
    if formatString.lower().endswith("format"):
        parts = formatString.split("=")[:-1]
        formatString = "FORMAT = " + "=".join(parts).strip("# ()")
    elif formatString.lower().startswith("format"):
        parts = formatString.split("=")[1:]
        formatString = "FORMAT = " + "=".join(parts).strip("# ()")
    else:
        raise IOError("Format line not understood.")

    # Check whether sky model has patches
    if "Patch" in formatString:
        hasPatches = True
    else:
        hasPatches = False

    # Get column names and default values. Non-string columns have default
    # values of 0.0 unless a different value is given in the header.
    if "," not in formatString:
        raise IOError("Sky model must use ',' as a field separator.")
    colNames = formatString.split(",")

    # Check if a default value in the format string is a list. If it is, make
    # sure the list is complete
    cnStart = None
    cnEnd = None
    for cn in colNames:
        if "[" in cn and "]" not in cn:
            cnStart = cn
        if "]" in cn and "[" not in cn:
            cnEnd = cn
    if cnStart is not None:
        indx1 = colNames.index(cnStart)
        indx2 = colNames.index(cnEnd)
        colNamesFixed = []
        toJoin = []
        for i, cn in enumerate(colNames):
            if i < indx1:
                colNamesFixed.append(cn)
            elif i >= indx1 and i <= indx2:
                toJoin.append(cn)
                if i == len(colNames) - 1:
                    colNamesFixed.append(",".join(toJoin))
            elif i > indx2:
                if i == indx2 + 1:
                    colNamesFixed.append(",".join(toJoin))
                    colNamesFixed.append(cn)
                else:
                    colNamesFixed.append(cn)
        colNames = colNamesFixed

    # Now get the defaults
    colDefaults = [None] * len(colNames)
    metaDict = {}
    colNames[0] = colNames[0].split("=")[1]
    for i in range(len(colNames)):
        parts = colNames[i].split("=")
        colName = parts[0].strip().lower()
        if len(parts) == 2:
            try:
                if "[" in parts[1]:
                    # Default is a list
                    defParts = parts[1].strip("'[]").split(",")
                    defaultVal = []
                    for p in defParts:
                        defaultVal.append(float(p.strip()))
                elif "true" in parts[1].lower():
                    defaultVal = True
                elif "false" in parts[1].lower():
                    defaultVal = False
                else:
                    defaultVal = float(parts[1].strip("'"))
            except ValueError:
                defaultVal = None
        else:
            defaultVal = None

        if colName == "":
            raise IOError("Skipping of columns is not yet supported.")
        if colName not in ALLOWED_COLUMN_NAMES:
            raise IOError(
                "Column '{0}' is not currently allowed".format(colName)
            )
        else:
            colNames[i] = ALLOWED_COLUMN_NAMES[colName]
            if defaultVal is not None:
                colDefaults[i] = defaultVal
                metaDict[colNames[i]] = defaultVal
            elif ALLOWED_COLUMN_DEFAULTS[colName] is not None:
                # Note: we used deepcopy() here to ensure that the original
                # is not altered by later changes to colDefaults
                colDefaults[i] = deepcopy(ALLOWED_COLUMN_DEFAULTS)[colName]

    # Check for required columns
    for reqCol in REQUIRED_COLUMN_NAMES:
        if reqCol not in colNames:
            raise IOError("Sky model must have a '{0}' column.".format(reqCol))

    return colNames, hasPatches, colDefaults, metaDict


def processLine(line, metaDict, colNames):
    """
    Processes a makesourcedb line.

    Parameters
    ----------
    line : str
        Data line
    metaDict : dict
        Input meta data
    colNames : list of str
        Input column names

    Returns
    -------
    line : str
        Processed line
    metaDict : dict
        Output meta data

    """
    rows = _split_lines([line.strip("\n")], metaDict, colNames)
    return (",".join(rows[0]) if rows else None), metaDict


def _split_lines(lines, metaDict, colNames):
    """Return padded source rows and store patch positions in ``metaDict``."""
    log = logging.getLogger("LSMTool.Load")
    n_cols = len(colNames)
    name_index = colNames.index("Name")
    # Columns that may not contain 'nan': all except string columns
    # (indicated by 'N/A' in the defaults dict)
    nan_indices = [
        colNames.index(name)
        for name in colNames
        if ALLOWED_COLUMN_DEFAULTS[name.lower()] != "N/A"
    ]
    rows = []
    patches = []
    for raw_line in lines:
        # Ignore format line and comments
        if (
            not raw_line
            or raw_line[0] == "#"
            or (raw_line[0] in "fF" and raw_line[:6].lower() == "format")
        ):
            continue

        # Protect commas inside a bracketed spectral index before splitting.
        before, _, rest = raw_line.partition("[")
        entry, closing, after = rest.rpartition("]")
        line = (
            before + entry.strip("[]").replace(",", ";") + after
            if closing
            else raw_line
        )
        fields = line.split(",")
        n_fields = len(fields)

        # Check for 'nan' in any column that may not contain it
        if "nan" in line and any(
            "nan" in fields[i] for i in nan_indices if i < n_fields
        ):
            log.warning(
                "One or more NaNs found in the sky model. Sources and "
                "patches with NaNs will be ignored."
            )
            continue

        # Check for patch lines as any non-empty line with an empty Name
        # entry. Patch positions are stored in the table meta data.
        if n_fields > name_index and fields[name_index].strip():
            if n_fields < n_cols:
                fields += [" "] * (n_cols - n_fields)
            # Tuples of strings are not tracked by the garbage collector,
            # which would otherwise scan the rows repeatedly
            rows.append(tuple(fields))
        elif n_fields > 4 and line.replace(",", "").strip():
            patches.append(
                [
                    fields[colNames.index(name)].strip()
                    for name in ("Patch", "Ra", "Dec")
                ]
            )

    _add_patch_positions(patches, metaDict)
    return rows


def _table_from_rows(rows, colNames, converters):
    """Convert split rows using Astropy's whitespace, mask and type rules.

    Returns None, to defer to the ASCII reader, for rows with a wrong number
    of fields, and for integers that overflow (see ``_convert_column``).
    Coordinates that ``_parse_sexagesimal`` does not handle, and quoted fields
    (see ``skyModelReader``), are left to astropy as well.
    """
    n_cols = len(colNames)
    if any(len(row) != n_cols for row in rows):
        return None
    values = list(itertools.chain.from_iterable(rows))
    default_converters = [ascii.convert_numpy(t) for t in (int, float, str)]
    size = len(rows)

    columns = []
    for i, name in enumerate(colNames):
        # Like astropy, strip whitespace from each line, then spaces and tabs
        # from each value. Empty values are masked and replaced by "0".
        vals = values[i::n_cols]
        is_coordinate = name in ("Ra", "Dec")
        # A constant column needs only one strip and conversion.
        if (
            not is_coordinate
            and size > 1
            and vals[0] == vals[-1]
            and vals.count(vals[0]) == size
        ):
            vals = vals[:1]
        column_converters = converters.get(name) or converters.get(
            f"col{i + 1}", default_converters
        )
        infer_type = column_converters is default_converters
        vals = _strip_values(vals, first=i == 0, last=i == n_cols - 1)
        # Convert ordinary coordinates before building the table, avoiding
        # a temporary Unicode column and its conversion back to Python strings.
        if is_coordinate:
            angles = _parse_sexagesimal(vals, hourangle=name == "Ra")
            if angles is not None:
                columns.append(angles.degree)
                continue
        mask = [v == "" for v in vals] if "" in vals else None
        if mask is not None:
            vals = ["0" if v == "" else v for v in vals]

        data = _convert_column(vals, column_converters, deduplicate=infer_type)
        if data is None:
            return None
        if size != len(vals):
            data = np.repeat(data, size)
            if mask is not None:
                mask = mask[0]
        columns.append(data if mask is None else ma.MaskedArray(data, mask))

    # The columns are new arrays, so the table need not copy them
    return Table(columns, names=colNames, copy=False)


def _strip_values(values, first, last):
    """
    Strips values like astropy: spaces and tabs from each value, and all
    whitespace from the start and end of each line (the first and last value).
    """
    if first and last:
        return [v.strip() for v in values]
    if first:
        return [v.lstrip().rstrip(" \t") for v in values]
    if last:
        return [v.rstrip().lstrip(" \t") for v in values]
    return [v.strip(" \t") for v in values]


def _convert_column(values, converters, deduplicate):
    """Apply Astropy converters, reusing conversions for repeated values."""
    count = len(values)
    inputs = values
    # Sample long columns before collecting distinct values.
    if deduplicate and count >= 128 and len(set(values[:: count // 16])) <= 8:
        distinct = list(dict.fromkeys(values))
        if len(distinct) <= 32:
            inputs = distinct

    for converter, _ in converters:
        try:
            data = converter(inputs)
        except OverflowError:
            return None
        except (TypeError, ValueError) as err:
            if str(err).startswith("Exceeds the limit"):
                return None
            continue
        if inputs is values:
            return data
        lookup = dict(zip(inputs, data, strict=True))
        return np.fromiter(map(lookup.__getitem__, values), data.dtype, count)
    return None


def _parse_spectral_index(column, default):
    """
    Converts a SpectralIndex column to a 2D array and its mask.

    Parameters
    ----------
    column : astropy.table.Column or MaskedColumn
        Entries with one number, or strings with terms separated by ';'.
        Masked entries, and entries that cannot be parsed, get the default.
    default : list of float
        Default spectral index

    Returns
    -------
    data : numpy.ndarray
        Spectral indices, padded with zeros to the largest number of terms
        (or that of the default, if larger)
    mask : numpy.ndarray
        True for the padded values
    """
    row_mask = ma.getmaskarray(column)
    values = ma.getdata(column)[~row_mask]
    if values.dtype.kind != "U":
        terms, lengths = values.astype(float), 1
    else:
        entries = values.tolist()
        try:
            # Convert all terms in one go
            terms = np.array(";".join(entries).split(";"), dtype=float)
            lengths = [entry.count(";") + 1 for entry in entries]
        except ValueError:
            parsed = []
            for entry in entries:
                try:
                    parsed.append([float(term) for term in entry.split(";")])
                except ValueError:
                    parsed.append(default)
            terms = list(itertools.chain.from_iterable(parsed))
            lengths = [len(entry) for entry in parsed]

    all_lengths = np.full(len(row_mask), len(default))
    all_lengths[~row_mask] = lengths
    max_len = max(all_lengths.max(initial=0), len(default))
    mask = np.arange(max_len) >= all_lengths[:, np.newaxis]
    data = np.zeros(mask.shape)
    data[row_mask, : len(default)] = default
    data[~mask & ~row_mask[:, np.newaxis]] = terms
    return data, mask


def _scalar_angles(angles):
    """Create scalar Angles without validating their shared unit repeatedly.

    Fall back to Astropy iteration if its private representation changes.
    """
    scalars = [np.array(value).view(type(angles)) for value in angles.value]
    for scalar in scalars:
        scalar._unit = angles.unit

    def properties(angle):
        return type(angle), vars(angle), angle.shape

    if scalars and properties(scalars[0]) != properties(angles[0]):
        return list(angles)
    return scalars


def _add_patch_positions(patches, metaDict):
    """
    Stores the patch positions in ``metaDict``, as [RA, Dec] scalar Angles.

    Parameters
    ----------
    patches : list
        Name, RA and Dec strings of each patch. Empty RA or Dec strings give
        a position of (0, 0).
    metaDict : dict
        Meta data
    """
    coords = [(ra, dec) for _, ra, dec in patches if ra and dec]
    if coords:
        # Convert all positions in one go if they are ordinary sexagesimal
        # strings, else each one separately
        ras, decs = zip(*coords)
        ra_angle = _parse_sexagesimal(ras, hourangle=True)
        dec_angle = _parse_sexagesimal(decs)
        if ra_angle is not None and dec_angle is not None:
            ra_norm, dec_norm = normalize_ra_dec(
                ra_angle.degree, dec_angle.degree
            )
            positions = zip(
                _scalar_angles(Angle(ra_norm, unit=u.deg)),
                _scalar_angles(Angle(dec_norm, unit=u.deg)),
            )
        else:
            positions = (
                (ra[0], dec[0])
                for ra, dec in itertools.starmap(RADec2Angle, coords)
            )
    for name, ra, dec in patches:
        if ra and dec:
            metaDict[name] = list(next(positions))
        else:
            metaDict[name] = [Angle(0.0, unit="degree") for _ in range(2)]


# Restrict the fast path to ordinary sexagesimal coordinates. Astropy handles
# other formats and boundary values (including its warnings for 60 seconds).
# The patterns find invalid lines. Both separators must be ":" for RA and
# either both ":" or both "." for Dec.
_INVALID_SEXAGESIMAL = {
    hourangle: re.compile(
        r"^(?![+-]?[0-9]{1,3}(" + sep + r")[0-5][0-9]\1"
        r"[0-5][0-9](?:\.[0-9]+)?$)",
        re.MULTILINE,
    )
    for hourangle, sep in ((True, ":"), (False, "[:.]"))
}


def _parse_sexagesimal(values, hourangle=False):
    """Return an Angle array for common sky-model strings, or None to defer."""
    # Validate all values in one pass without allocating a match for each line.
    try:
        text = "\n".join(values)
    except TypeError:
        return None  # not all values are strings
    if (
        text.count("\n") != len(values) - 1
        or _INVALID_SEXAGESIMAL[hourangle].search(text) is not None
    ):
        return None

    if not hourangle and "." in text:
        # In dotted declinations only the first two dots are separators.
        text = "\n".join(
            value if ":" in value else value.replace(".", ":", 2)
            for value in values
        )
    first, minutes, seconds = (
        np.fromstring(text.replace(":", " "), sep=" ").reshape(-1, 3).T
    )
    if hourangle and np.any(np.abs(first) >= 24):
        return None
    if np.any(seconds >= 60):
        # Decimal values just below 60 can round to 60 in float64.
        return None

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


def skyModelIdentify(origin, *args, **kwargs):
    """
    Identifies valid makesourcedb sky model files.
    """
    # Search for a format line. If found, assume file is valid
    try:
        if isinstance(args[0], (str, bytes)):
            f = open(args[0])
        elif isinstance(args[0], io.IOBase):
            f = args[0]
        else:
            return False
        for line in f:
            if line.startswith("FORMAT") or line.startswith("format"):
                return True
        return False
    except UnicodeDecodeError:
        return False


def skyModelWriter(table, fileName):
    """
    Writes table to a makesourcedb sky model file.

    Parameters
    ----------
    fileName : str
        Output ASCII file to which the sky model is written

    """
    log = logging.getLogger("LSMTool.Write")

    modelFile = open(fileName, "w")
    log.debug("Writing model to {0}".format(fileName))

    # Make sure all columns have the correct makesourcedb units
    for colName in table.columns:
        units = ALLOWED_COLUMN_UNITS[colName.lower()]
        if units is not None and len(table) > 0:
            table[colName].convert_unit_to(units)

    # Add format line
    outLines = []
    formatString = []
    for colKey in table.keys():
        if colKey.lower() not in ALLOWED_COLUMN_NAMES:
            continue
        colName = ALLOWED_COLUMN_NAMES[colKey.lower()]

        if colName in table.meta and colName != "Patch":
            colHeader = "{0}='{1}'".format(colName, table.meta[colName])
        elif colName == "SpectralIndex":
            colHeader = "{0}='[]'".format(colName)
        else:
            colHeader = colName
        formatString.append(colHeader)
    outLines.append("FORMAT = {0}".format(", ".join(formatString)))
    if "History" in table.meta:
        outLines.append("\n\n# LSMTool history:\n# ")
        outLines.append("\n# ".join(table.meta["History"]))
    outLines.append("\n")
    outLines.append("\n")

    # Add source lines
    if "Patch" in table.keys():
        table = table.group_by("Patch")
        patchNames = table.groups.keys["Patch"]
        for i, patchName in enumerate(patchNames):
            if patchName in table.meta:
                try:
                    gRA, gDec = table.meta[patchName]
                except ValueError:
                    raise ValueError(
                        "Multiple positions per patch. Please set"
                        "the patch positions."
                    )
            else:
                gRA = 0.0
                gDec = 0.0
            gRADec = normalize_ra_dec(gRA, gDec)
            gRAStr = Angle(gRADec.ra, unit="degree").to_string(
                unit="hourangle", sep=":", precision=4
            )
            gDecStr = Angle(gRADec.dec, unit="degree").to_string(
                unit="degree", sep=".", precision=4
            )

            outLines.append(
                " , , {0}, {1}, {2}\n".format(patchName, gRAStr, gDecStr)
            )
        for row in table.filled(fill_value=-9999):
            line = rowStr(row, table.meta)
            outLines.append(", ".join(line))
            outLines.append("\n")
    else:
        for row in table.filled(fill_value=-9999):
            line = rowStr(row, table.meta)
            outLines.append(", ".join(line))
            outLines.append("\n")

    modelFile.writelines(outLines)
    modelFile.close()


def rowStr(row, metaDict):
    """
    Returns makesourcedb representation of a row.

    Parameters
    ----------
    row : astropy.table.Row
        Row to process
    metaDict : dict
        Table meta dictionary

    Returns
    -------
    line : str
        Sting representing a row in a makesourcedb sky model file

    """
    line = []
    for colKey in row.columns:
        try:
            colName = ALLOWED_COLUMN_NAMES[colKey.lower()]
        except KeyError:
            continue

        # Determine whether the header (metaDict) defined a fill value and,
        # if so, use that for blank entries. If not, use the default value
        defaultVal = ALLOWED_COLUMN_DEFAULTS[colName.lower()]
        if colName in metaDict:
            fillVal = metaDict[colName]
            hasfillVal = True
        else:
            fillVal = defaultVal
            hasfillVal = False

        d = row[colKey]
        if str(d).startswith("-9999"):
            if hasfillVal:
                dstr = " "
            else:
                dstr = str(fillVal)
        else:
            if type(d) is np.ndarray:
                if np.all(d == -9999):
                    if hasfillVal:
                        dstr = " "
                    else:
                        dstr = str(fillVal)
                else:
                    dlist = d.tolist()
                    # Blank the value if it's equal to fill values
                    if hasfillVal and dlist == fillVal:
                        dlist = []
                    # Remove blanked values
                    if len(dlist) > 0:
                        while dlist[-1] == -9999:
                            dlist.pop()
                            if len(dlist) == 0:
                                break
                    dstr = str(dlist)
            else:
                if colKey == "Ra":
                    dstr = Angle(d, unit="degree").to_string(
                        unit="hourangle", sep=":"
                    )
                elif colKey == "Dec":
                    dstr = Angle(d, unit="degree").to_string(
                        unit="degree", sep="."
                    )
                else:
                    dstr = str(d)
        line.append("{0}".format(dstr))

    while line[-1] == " ":
        line.pop()
    return line


def ds9RegionWriter(table, fileName):
    """
    Writes table to a ds9 region file.

    Parameters
    ----------
    table : astropy.table.Table
        Input sky model table
    fileName : str
        Output file to which the sky model is written

    """
    log = logging.getLogger("LSMTool.Write")

    regionFile = open(fileName, "w")
    log.debug("Writing ds9 region file to {0}".format(fileName))

    outLines = []
    outLines.append(
        "# Region file format: DS9 version 4.0\nglobal color=green "
        'font="helvetica 10 normal" select=1 highlite=1 edit=1 '
        "move=1 delete=1 include=1 fixed=0 source\nfk5\n"
    )

    # Make sure all columns have the correct units
    for colName in table.columns:
        units = ALLOWED_COLUMN_UNITS[colName.lower()]
        if units is not None:
            table[colName].convert_unit_to(units)

    for row in table:
        ra = row["Ra"]
        dec = row["Dec"]
        name = row["Name"]
        if row["Type"].lower() == "gaussian":
            a = row["MajorAxis"] / 3600.0  # deg
            b = row["MinorAxis"] / 3600.0  # deg
            pa = row["Orientation"]  # deg

            # ds9 can't handle 1-D Gaussians, so make sure they are 2-D
            if a < 1.0 / 3600.0:
                a = 1.0 / 3600.0  # deg
            if b < 1.0 / 3600.0:
                b = 1.0 / 3600.0  # deg
            region = "ellipse({0}, {1}, {2}, {3}, {4}) # text={{{5}}}\n".format(
                ra, dec, a, b, pa + 90.0, name
            )
        else:
            region = (
                "point({0}, {1}) # point=cross width=2 text={{{2}}}\n".format(
                    ra, dec, name
                )
            )
        outLines.append(region)

    regionFile.writelines(outLines)
    regionFile.close()


def kvisAnnWriter(table, fileName):
    """
    Writes table to a kvis annotation file.

    Parameters
    ----------
    table : astropy.table.Table
        Input sky model table
    fileName : str
        Output file to which the sky model is written

    """
    log = logging.getLogger("LSMTool.Write")

    kvisFile = open(fileName, "w")
    log.debug("Writing kvis annotation file to {0}".format(fileName))

    # Make sure all columns have the correct units
    for colName in table.columns:
        units = ALLOWED_COLUMN_UNITS[colName.lower()]
        if units is not None:
            table[colName].convert_unit_to(units)

    outLines = []
    for row in table:
        ra = row["Ra"]
        dec = row["Dec"]
        name = row["Name"]

        if row["Type"].lower() == "gaussian":
            a = row["MajorAxis"] / 3600.0  # degree
            b = row["MinorAxis"] / 3600.0  # degree
            pa = row["Orientation"]  # degree
            outLines.append(
                "ELLIPSE W {0} {1} {2} {3} {4}\n".format(ra, dec, a, b, pa)
            )
        else:
            outLines.append("CIRCLE W {0} {1} 0.02\n".format(ra, dec))
        outLines.append("TEXT W {0} {1} {2}\n".format(ra - 0.07, dec, name))

    kvisFile.writelines(outLines)
    kvisFile.close()


def casaRegionWriter(table, fileName):
    """
    Writes model to a casa region file.

    Parameters
    ----------
    table : astropy.table.Table
        Input sky model table
    fileName : str
        Output file to which the sky model is written

    """
    log = logging.getLogger("LSMTool.Write")

    casaFile = open(fileName, "w")
    log.debug("Writing CASA box file to {0}".format(fileName))

    outLines = []
    outLines.append("#CRTFv0\n")
    outLines.append("global coord=J2000\n\n")

    # Make sure all columns have the correct units
    for colName in table.columns:
        units = ALLOWED_COLUMN_UNITS[colName.lower()]
        if units is not None:
            table[colName].convert_unit_to(units)

    minSize = 10.0 / 3600.0  # min size in degrees
    for row in table:
        ra = row["Ra"]
        dec = row["Dec"]

        if row["Type"].lower() == "gaussian":
            a = row["MajorAxis"] / 3600.0  # degree
            if a < minSize:
                a = minSize
            b = row["MinorAxis"] / 3600.0  # degree
            if b < minSize:
                b = minSize

            pa = row["Orientation"]  # degree
            outLines.append(
                "ellipse[[{0}deg, {1}deg], [{2}deg, {3}deg], {4}deg]\n".format(
                    ra, dec, a, b, pa
                )
            )
        else:
            outLines.append(
                "ellipse[[{0}deg, {1}deg], [{2}deg, {3}deg], {4}deg]\n".format(
                    ra, dec, minSize, minSize, 0.0
                )
            )

    casaFile.writelines(outLines)
    casaFile.close()


def factorDirectionsWriter(table, fileName):
    """
    Writes patches to a Factor directions file.

    Note that Factor respects the order of patches and they are sorted here by
    apparent flux from brightest to faintest.

    Parameters
    ----------
    table : astropy.table.Table
        Input sky model table; must have patches defined
    fileName : str
        Output file to which the sky model is written

    """
    log = logging.getLogger("LSMTool.Write")

    regionFile = open(fileName, "w")
    log.debug("Writing Factor directions file to {0}".format(fileName))

    outLines = []
    outLines.append(
        "# name position atrous_do mscale_field_do cal_imsize "
        "solint_ph solint_amp dynamic_range region_selfcal "
        "region_facet peel_skymodel outlier_source cal_size_deg cal_flux_mJy\n"
    )
    if "History" in table.meta:
        outLines.append("\n# LSMTool history:\n# ")
        outLines.append("\n# ".join(table.meta["History"]))
    outLines.append("\n")
    outLines.append("\n")

    # Make sure all columns have the correct units
    for colName in table.columns:
        units = ALLOWED_COLUMN_UNITS[colName.lower()]
        if units is not None:
            table[colName].convert_unit_to(units)

    table = table.group_by("Patch")
    patchNames = table.groups.keys["Patch"]
    if "patch_order" in table.meta:
        indx = table.meta["patch_order"]
    else:
        indx = range(len(table.groups))
    if "patch_size" in table.meta:
        sizes = table.meta["patch_size"]
    else:
        sizes = [""] * len(table.groups)
    if "patch_flux" in table.meta:
        fluxes = table.meta["patch_flux"]
    else:
        fluxes = [""] * len(table.groups)
    for patchName, size, flux in zip(
        patchNames[indx], sizes[indx], fluxes[indx]
    ):
        if patchName in table.meta:
            gRA, gDec = table.meta[patchName]
        else:
            gRA = Angle(0.0, unit="degree")
            gDec = Angle(0.0, unit="degree")
        outLines.append(
            "{0} {1},{2} {3} {4} {5} {6} {7} {8} {9} {10} {11} {12} "
            "{13} {14}\n".format(
                patchName,
                gRA.to_string(unit="hourangle", sep="hms"),
                gDec.to_string(sep="dms"),
                "empty",
                "empty",
                0,
                0,
                0,
                "LD",
                "empty",
                "empty",
                "empty",
                False,
                size,
                flux,
            )
        )

    regionFile.writelines(outLines)
    regionFile.close()


def facetRegionWriter(table, fileName):
    """
    Writes the model patches to a ds9 facet region file.

    The resulting file is suitable for use with WSClean in faceting mode.

    Parameters
    ----------
    table : astropy.table.Table
        Input sky model table; must have patches defined
    fileName : str
        Output file to which the sky model is written

    """
    # TODO: Fix circular import and move to module scope
    from lsmtool.facet import tessellate

    log = logging.getLogger("LSMTool.Write")

    # Get the positions of the calibration patches
    table = table.group_by("Patch")
    patchNames = table.groups.keys["Patch"]
    patchRA = []
    patchDec = []
    for patchName in patchNames:
        gRA, gDec = table.meta[patchName]
        gRADec = normalize_ra_dec(gRA, gDec)
        patchRA.append(gRADec.ra)
        patchDec.append(gRADec.dec)

    # Do the tessellation
    facet_points, facet_polys = tessellate(
        SkyCoord(patchRA, patchDec, unit="deg"),
        SkyCoord(table.meta["refRA"], table.meta["refDec"], unit="deg"),
        [table.meta["width"], table.meta["width"]],
    )

    # For each facet, match the correct name (some patches in the sky model may have
    # been filtered out if they lie outside the bounding box)
    facet_names = []
    for ra, dec, name in zip(patchRA, patchDec, patchNames):
        for facet_point in facet_points:
            if np.isclose(ra, facet_point[0]) and np.isclose(
                dec, facet_point[1]
            ):
                facet_names.append(name)
                break

    # Make the ds9 region file
    lines = []
    lines.append(
        "# Region file format: DS9 version 4.0\nglobal color=green "
        'font="helvetica 10 normal" select=1 highlite=1 edit=1 '
        "move=1 delete=1 include=1 fixed=0 source=1\nfk5\n"
    )
    for name, center_coord, vertices in zip(
        facet_names, facet_points, facet_polys
    ):
        radec_list = []
        RAs = vertices.T[0]
        Decs = vertices.T[1]
        for ra, dec in zip(RAs, Decs):
            radec_list.append("{0}, {1}".format(ra, dec))
        lines.append("polygon({0})\n".format(", ".join(radec_list)))
        if name is None:
            lines.append(
                "point({0}, {1})\n".format(center_coord[0], center_coord[1])
            )
        else:
            lines.append(
                "point({0}, {1}) # text={{{2}}}\n".format(
                    center_coord[0], center_coord[1], name
                )
            )

    log.debug("Writing facet region file to {0}".format(fileName))
    with open(fileName, "w") as f:
        f.writelines(lines)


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
        cp = subprocess.run(cmd, capture_output=True, text=True)
        if cp.returncode != 0:
            raise ConnectionError(cp.stderr)

        # Read the first character to check for an empty file, as VO queries that return no sources
        # result in empty files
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


def _readLSMFormatLine(lsm_path):
    with open(lsm_path, "r") as f_stream:
        for line in f_stream:
            if match := FORMAT_LINE_REGEX.match(line):
                return match["columns"]

        raise IOError(f"Format line not found in: {lsm_path}")


def _parseLSMFormatLine(lsm_format):
    return lsm_format.split(",")


def _columnNamesFromLSM(lsm_path):
    return _parseLSMFormatLine(_readLSMFormatLine(lsm_path))


def validateLSMFormat(lsm_path):
    try:
        columns = _columnNamesFromLSM(lsm_path)
        return (set(columns) ^ set(_EXPECTED_LSM_COLUMN_NAMES)) == set()
    except ValueError:
        return False


def loadAstropyTableFromLSM(lsm_path):
    colnames = _columnNamesFromLSM(lsm_path)

    table = Table.read(
        lsm_path,
        format="ascii.csv",
        delimiter=",",
        comment="#",
        fast_reader=False,
        header_start=None,
        data_start=0,
        names=colnames,
    )
    return table


def parseSpectralIndex(spectral_index_string):
    returned = [
        literal_eval(x)
        for x in spectral_index_string.strip("[]").split(",")
        if x
    ]
    if returned:
        return returned
    else:
        return []


def loadTableFromLSM(lsm_path):

    columnMapping = {
        "component_id": "name",
        "source_id": "patch",
        "ra_deg": "ra",
        "dec_deg": "dec",
        "i_pol_jy": "i",
        "a_arcsec": "majoraxis",
        "b_arcsec": "minoraxis",
        "pa_deg": "orientation",
        "ref_freq_hz": "referencefrequency",
        "spec_idx": "spectralindex",
        "log_spec_idx": "logarithmicsi",
    }
    catalogProperties = {
        "fluxunits": "Jy",
        "deconvolved": False,
        "psf": 0,
        "fluxtype": "total",
    }
    table = loadAstropyTableFromLSM(lsm_path)
    table["source_id"] = table["source_id"].astype("str")
    table["component_id"] = table["component_id"].astype("str")
    table["spec_idx"] = [parseSpectralIndex(x) for x in table["spec_idx"]]
    table = convertExternalTable(table, columnMapping, catalogProperties)

    # Reorder columns to match expected schema
    expected_order = [
        "Name",
        "Type",
        "Patch",
        "Ra",
        "Dec",
        "I",
        "SpectralIndex",
        "LogarithmicSI",
        "ReferenceFrequency",
        "MajorAxis",
        "MinorAxis",
        "Orientation",
    ]
    table = table[expected_order]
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


def lsmWriter(table, fileName):
    """
    Writes table to an LSM (LOFAR Sky Model) file.

    Parameters
    ----------
    table : astropy.table.Table
        Input sky model table
    fileName : str
        Output ASCII file to which the sky model is written

    """
    log = logging.getLogger("LSMTool.Write")

    with open(fileName, "w") as lsmFile:
        log.debug("Writing LSM model to {0}".format(fileName))

        lsmColumnNames = [
            "component_id",
            "source_id",
            "ra_deg",
            "dec_deg",
            "i_pol_jy",
            "ref_freq_hz",
            "epoch",
            "a_arcsec",
            "b_arcsec",
            "pa_deg",
            "spec_idx",
            "log_spec_idx",
        ]

        # Write format line
        format_line = "# ({0}) = format\n".format(",".join(lsmColumnNames))
        lsmFile.write(format_line)

        # Write metadata comments if available
        if "History" in table.meta:
            lsmFile.write("# LSMTool history:\n# ")
            lsmFile.write("\n# ".join(table.meta["History"]))
            lsmFile.write("\n")

        # Write data rows
        for row in table:
            # spec_idx
            if isinstance((spec_idx := row["SpectralIndex"]), np.ndarray):
                spec_str = spec_idx.tolist()
            else:
                spec_str = spec_idx
            spec_str = ",".join(
                [
                    str(spec_str[idx]) if idx < len(spec_str) else ""
                    for idx in range(5)
                ]
            )

            # (component_id,source_id,ra_deg,dec_deg,i_pol_jy,ref_freq_hz,epoch,a_arcsec,b_arcsec,pa_deg,spec_idx,log_spec_idx) = format

            lsmFile.write(
                # component_id (Name)
                f"{row['Name'] if row['Name'] != '--' else ''},"
                # source_id (Patch)
                f"{row['Patch'] if row['Patch'] != '--' else ''},"
                # ra_deg, dec_deg
                f"{float(row['Ra'])},"
                f"{float(row['Dec'])},"
                # i_pol_jy, ref_freq_hz
                f"{float(row['I'])},"
                f"{float(row['ReferenceFrequency'])},"
                # epoch (default to 0)
                "0,"
                # a_arcsec, b_arcsec, pa_deg
                f"{float(row['MajorAxis'])},"
                f"{float(row['MinorAxis'])},"
                f"{float(row['Orientation'])},"
                # spec_idx (as quoted string)
                f'"[{spec_str}]",'
                # log_spec_idx
                f"{row['LogarithmicSI']}\n"
            )


# Register the file reader, identifier, and writer functions with astropy.io
registry.register_reader("makesourcedb", Table, skyModelReader)
registry.register_identifier("makesourcedb", Table, skyModelIdentify)
registry.register_writer("makesourcedb", Table, skyModelWriter)
registry.register_writer("lsm", Table, lsmWriter)
registry.register_writer("ds9", Table, ds9RegionWriter)
registry.register_writer("kvis", Table, kvisAnnWriter)
registry.register_writer("casa", Table, casaRegionWriter)
registry.register_writer("factor", Table, factorDirectionsWriter)
registry.register_writer("facet", Table, facetRegionWriter)
