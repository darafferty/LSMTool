import logging

from astropy.coordinates import Angle

from .specification import ALLOWED_COLUMN_UNITS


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
