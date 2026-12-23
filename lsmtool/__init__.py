# -*- coding: utf-8 -*-

"""
This initializes the LSMTool module by importing the necessary submodules
containing utility (:py:mod:`lsmtool.utils`) and input-output
(:py:mod:`lsmtool.io`) functions. Table input-output operations using
makesourcedb format are registered with astropy upon import.

.. moduleauthor:: David Rafferty <drafferty@hs.uni-hamburg.de>
"""

# NOTE: tableio import below registers makesourcedb reader/writer in
# astropy.table

from . import _logging as logger
from . import facet
from . import io, tableio, utils
from .io import load

from astropy.io import registry
from astropy.table import Table


__all__ = ["io", "utils", "load", "tableio"]

logger.setLevel("info")


# registers facet region writer
registry.register_writer("facet", Table, facet.write_region)
