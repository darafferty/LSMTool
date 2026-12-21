import logging

from .specification import ALLOWED_COLUMN_UNITS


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
