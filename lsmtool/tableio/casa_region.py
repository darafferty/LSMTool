import logging

from .specification import ALLOWED_COLUMN_UNITS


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
