import logging

from .specification import ALLOWED_COLUMN_UNITS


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
