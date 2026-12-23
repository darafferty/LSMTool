"""
Defines astropy.table reader and writer functions for the following formats
  - makesourcedb/BBS (reader and writer)
  - ds9 (writer only)
  - kvis (writer only)
"""

from astropy.io import registry
from astropy.table import Table

from .casa_region import casaRegionWriter
from .ds9 import ds9RegionWriter
from .factor_directions import factorDirectionsWriter
from .kvis import kvisAnnWriter
from .lsm import lsmWriter
from .makesourcedb import skyModelIdentify, skyModelReader, skyModelWriter
from .vo import coneSearch
from .specification import FORMAT_LINE_REGEX

__all__ = [
    "casaRegionWriter",
    "ds9RegionWriter",
    "factorDirectionsWriter",
    "kvisAnnWriter",
    "lsmWriter",
    "skyModelIdentify",
    "skyModelReader",
    "skyModelWriter",
    "coneSearch",
    "FORMAT_LINE_REGEX",
]

from .specification import FORMAT_LINE_REGEX


__all__ = [
    "casaRegionWriter",
    "ds9RegionWriter",
    "factorDirectionsWriter",
    "kvisAnnWriter",
    "lsmWriter",
    "skyModelIdentify",
    "skyModelReader",
    "skyModelWriter",
    "FORMAT_LINE_REGEX",
]

# ---------------------------------------------------------------------------- #


# Register the file reader, identifier, and writer functions with astropy.io
registry.register_reader("makesourcedb", Table, skyModelReader)
registry.register_identifier("makesourcedb", Table, skyModelIdentify)
registry.register_writer("makesourcedb", Table, skyModelWriter)
registry.register_writer("lsm", Table, lsmWriter)
registry.register_writer("ds9", Table, ds9RegionWriter)
registry.register_writer("kvis", Table, kvisAnnWriter)
registry.register_writer("casa", Table, casaRegionWriter)
registry.register_writer("factor", Table, factorDirectionsWriter)
