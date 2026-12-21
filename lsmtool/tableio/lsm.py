import logging
from ast import literal_eval

import numpy as np
from astropy.table import Table

from .query import convertExternalTable
from .specification import FORMAT_LINE_REGEX

COLUMN_NAMES = [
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


def _readLSMFormatLine(lsm_path):
    with open(lsm_path, "r") as f_stream:
        for line in f_stream:
            if match := FORMAT_LINE_REGEX.match(line):
                return match["columns"]

        raise IOError(f"Format line not found in: {lsm_path}")


def _parseLSMFormatLine(lsm_format):
    return lsm_format.split(",")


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

        # Write format line
        format_line = "# ({0}) = format\n".format(",".join(COLUMN_NAMES))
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
