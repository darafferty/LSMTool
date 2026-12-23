import io
import logging
import re
from copy import deepcopy

import astropy
import numpy as np
from astropy.coordinates import Angle
from astropy.table import Column, MaskedColumn, Table
from packaging.version import Version

from ..operations_lib import normalize_ra_dec
from .specification import (
    ALLOWED_COLUMN_DEFAULTS,
    ALLOWED_COLUMN_NAMES,
    ALLOWED_COLUMN_UNITS,
    REQUIRED_COLUMN_NAMES,
)
from .utils import RADec2Angle, decformat, fluxformat, makeEmptyTable, raformat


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
    log = logging.getLogger("LSMTool.Load")

    # Ignore format line and comments
    if line.lower().startswith("format") or line.startswith("#"):
        return None, metaDict

    # Check for SpectralIndex entries, which are unreadable as they use
    # the same separator for multiple orders as used for the columns
    line = line.strip("\n")
    a = re.search(r"\[.*\]", line)
    if a is not None:
        b = line[a.start() : a.end()]
        c = b.strip("[]")
        if "," in c:
            c = c.replace(",", ";")
        line = line.replace(b, c)
    colLines = line.split(",")

    # Skip empty lines
    if all([col.strip() == "" for col in colLines]):
        return None, metaDict

    # Check for 'nan' in any column except string columns (indicated by 'N/A' in
    # the defaults dict)
    checkColNames = [
        name
        for name in colNames
        if ALLOWED_COLUMN_DEFAULTS[name.lower()] != "N/A"
    ]
    for name in checkColNames:
        try:
            if "nan" in colLines[colNames.index(name)]:
                log.warning(
                    "One or more NaNs found in the sky model. Sources and "
                    "patches with NaNs will be ignored."
                )
                return None, metaDict
        except IndexError:
            # Line does not contain this column
            pass

    # Check for patch lines as any line with an empty Name entry. If found,
    # store patch positions in the table meta data.
    nameIndx = colNames.index("Name")
    if colLines[nameIndx].strip() == "":
        if len(colLines) > 4:
            patchIndx = colNames.index("Patch")
            patchName = colLines[patchIndx].strip()
            RAIndx = colNames.index("Ra")
            DecIndx = colNames.index("Dec")
            if (
                colLines[RAIndx].strip() == ""
                or colLines[DecIndx].strip() == ""
            ):
                patchRA = [Angle(0.0, unit="degree")]
                patchDec = [Angle(0.0, unit="degree")]
            else:
                patchRA, patchDec = RADec2Angle(
                    colLines[RAIndx].strip(), colLines[DecIndx].strip()
                )
            metaDict[patchName] = [patchRA[0], patchDec[0]]
        return None, metaDict

    while len(colLines) < len(colNames):
        colLines.append(" ")

    return ",".join(colLines), metaDict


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
    log = logging.getLogger("LSMTool.Load")

    # Open the input file
    with open(fileName) as modelFile:
        log.debug("Reading {0}".format(fileName))

        # Read format line
        formatString = None
        for line in modelFile.readlines()[header_start:]:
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

    # Read model into astropy table object
    outlines = []
    log.debug("Reading file...")
    with open(fileName) as f:
        for line in f:
            outline, metaDict = processLine(line, metaDict, colNames)
            if outline is not None:
                outlines.append(outline)

    # Handle empty skymodels
    if len(outlines) == 0:
        log.warning(
            "Sky model contains no sources. Check that it is a valid skymodel for this dataset"
        )
        return makeEmptyTable()

    outlines.append("\n")  # needed in case of single-line sky models

    # Create table
    table = createTable(outlines, metaDict, colNames, colDefaults)

    return table


def createTable(outlines, metaDict, colNames, colDefaults):
    """
    Creates an astropy table from inputs.

    Parameters
    ----------
    outlines : list of str
        Input lines
    metaDict : dict
        Input meta data
    colNames : list of str
        Input column names
    colDefaults : list
        Input column default values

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
    converters[nameCol] = [astropy.io.ascii.convert_numpy("U100")]
    converters[typeCol] = [astropy.io.ascii.convert_numpy("U100")]
    if "Patch" in colNames:
        converters[patchCol] = [astropy.io.ascii.convert_numpy("U100")]
    if "LogarithmicSI" in colNames:
        converters[logSICol] = [astropy.io.ascii.convert_numpy("U5")]
    if "OrientationIsAbsolute" in colNames:
        converters[orienCol] = [astropy.io.ascii.convert_numpy("U5")]

    log.debug("Creating table...")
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
        specOld = table["SpectralIndex"].data.tolist()
        specVec = []
        maskVec = []
        maxLen = 0
        for entry in specOld:
            try:
                if type(entry) is float or type(entry) is int:
                    maxLen = 1
                else:
                    specEntry = [float(f) for f in entry.split(";")]
                    if len(specEntry) > maxLen:
                        maxLen = len(specEntry)
            except:
                pass
        defSpeclen = len(colDefaults[colNames.index("SpectralIndex")])
        if defSpeclen > maxLen:
            maxLen = defSpeclen
        log.debug(
            "Maximum number of spectral-index terms in model: {0}".format(
                maxLen
            )
        )
        for entry in specOld:
            try:
                # Take existing entry and fix type
                if type(entry) is float or type(entry) is int:
                    specEntry = [float(entry)]
                    specMask = [False]
                else:
                    specEntry = [float(f) for f in entry.split(";")]
                    specMask = [False] * len(specEntry)
            except:
                # No entry in table, so use default value
                specEntry = colDefaults[colNames.index("SpectralIndex")]
                specMask = [False] * len(specEntry)
            while len(specEntry) < maxLen:
                # Add masked values to any entries that are too short
                specEntry.append(0.0)
                specMask.append(True)
            specVec.append(specEntry)
            maskVec.append(specMask)
        specCol = MaskedColumn(
            name="SpectralIndex", data=np.array(specVec, dtype=float)
        )
        specCol.mask = maskVec
        specIndx = table.keys().index("SpectralIndex")
        table.remove_column("SpectralIndex")
        table.add_column(specCol, index=specIndx)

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
