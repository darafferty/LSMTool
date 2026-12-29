"""
Utilities for generating random skymodel data
"""

import io
import itertools as itt
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.stats import binned_statistic_2d
from scipy.stats._distn_infrastructure import rv_sample
from scipy.stats.distributions import rv_continuous, rv_frozen, uniform

from ..io import PathLike
from ..utils import format_coordinates


class Constant(rv_sample):
    """
    A frozen constant distribution that always returns the same value.
    """

    def __init__(self, value: float):
        super().__init__(values=([value], [1]))


class Uniform(rv_continuous):
    def __new__(cls, a: float, b: float):
        """
        Return a frozen uniform distribution with the specified range.

        Parameters
        ----------
        a : float
            The lower bound of the uniform distribution.
        b : float
            The upper bound of the uniform distribution.

        Returns
        -------
        rv_frozen
            A frozen uniform distribution object.
        """
        return uniform(loc=a, scale=b - a)


RandomState = Optional[int | np.random.RandomState | np.random.Generator]
RandomVariate = Optional[rv_frozen | Constant]


@dataclass
class SkyModelGenerator:
    """
    Class for generating random skymodel data for testing purposes.

    SkyModelGenerator objects should be initialized with random variable
    distributions from `scipy.stats.distributions`) for each parameter of the
    skymodel, or with the custom `rv_constant` class for parameters that should
    take a constant value.
    - If a parameter is set to `None`, it will be ignored and not included in
      the generated skymodel.
    - If the method `get_<parameter>` is defined for a parameter, it will
      be used to generate the values for that parameter.

    Attributes
    ----------
    ra : RandomVariate
        Distribution for Right ascension (in degrees). Default: uniform(0, 360).
    dec : RandomVariate
        Distribution for Declination (in degrees). Default: uniform(-90, 90).
    i : RandomVariate
        Distribution for Stokes I flux (in Jy). Default: uniform(0.001, 20).
    q : RandomVariate
        Distribution for Stokes Q flux (in Jy). Default: constant(0).
    u : RandomVariate
        Distribution for Stokes U flux (in Jy). Default: constant(0).
    v : RandomVariate
        Distribution for Stokes V flux (in Jy). Default: constant(0).
    reference_frequency : RandomVariate
        Distribution for Reference frequency (in Hz). Default: constant(1.44e8).
    spectral_index : RandomVariate
        Distribution for Spectral index. Default: uniform(-1, 0).
    rotation_measure : RandomVariate
        Distribution for Rotation measure. Default: constant(0).
    major_axis : RandomVariate
        Distribution for Major axis in arcsec. Default: uniform(0.01, 20).
    minor_axis : RandomVariate
        Distribution for Minor axis as a fraction of major axis. Default:
        uniform(0, 1).
    orientation : RandomVariate
        Position angle in degrees. Default: uniform(0, 180).
    """

    ra: RandomVariate = Uniform(0, 360)
    dec: RandomVariate = Uniform(-90, 90)
    i: RandomVariate = Uniform(0.001, 20)
    q: RandomVariate = Constant(0)
    u: RandomVariate = Constant(0)
    v: RandomVariate = Constant(0)
    reference_frequency: RandomVariate = Constant(1.44e8)
    spectral_index: RandomVariate = Uniform(-1, 0)
    rotation_measure: RandomVariate = Constant(0)
    major_axis: RandomVariate = Uniform(0.01, 20)
    minor_axis: RandomVariate = Uniform(0, 1)
    orientation: RandomVariate = Uniform(0, 180)

    def __call__(
        self,
        n_sources: int,
        n_patches: Optional[int] = None,
        random_state: RandomState = None,
        **kws,
    ):
        """
        Generate a random skymodel.

        Parameters
        ----------
        n_sources : int
            The number of sources to generate in the skymodel.
        random_state : int, RandomState instance or None, optional
            The random state to use for reproducibility. If None (or
            np.random), the numpy.random.RandomState singleton is used.

        Returns
        -------
        samples : dict[str, numpy.ndarray]
            A dictionary with arrays of `n_sources` sampled values for each
            parameter.
        patches : np.ndarray
            The patch definitions as a (n, 5) array of strings.
        """
        samples, patches = self.sample(
            n_sources, n_patches, random_state=random_state, **kws
        )

        ra, dec = self.get_coords(samples)
        samples.update(ra=ra, dec=dec)

        # NOTE: LSMTool expects a specific order of the items in the dictionary:
        # The "name" and "type" keys should go first.
        samples = {
            "name": self.get_names(samples),
            "type": self.get_types(samples),
            **samples,
        }
        return samples, patches

    def sample(
        self,
        n_sources: int,
        n_patches=None,
        random_state: RandomState = None,
        **kws,
    ):
        """
        Generate a random sample of sources from the specified distributions,
        returning a dictionary with parameter names as keys and arrays of
        sampled values as values.

        Parameters
        ----------
        n_sources : int
            The number of sources to generate in the skymodel.
        random_state : int, RandomState instance or None, optional
            The random state to use for reproducibility. If None (or
            np.random), the numpy.random.RandomState singleton is used.

        Returns
        -------
        samples : dict[str, numpy.ndarray]
            A dictionary with arrays of `n_sources` sampled values for each
            parameter.
        patches : np.ndarray
            The patch definitions as a (n, 5) array of strings.
        """
        samples = {}
        for name, dist in asdict(self).items():
            if dist is None:
                continue

            if dist := getattr(self, name):
                samples[name] = dist.rvs(
                    size=n_sources, random_state=random_state
                )

            if sampler := getattr(self, f"get_{name}", None):
                samples[name] = sampler(samples, **kws)

        if n_patches:
            # Get patch definitions
            patch_defs, patch_col = self.get_patches(samples, n_patches)
            # NOTE: LSMTool expects a specific order of the items in the
            # dictionary: The "patch" key should go first.
            samples = {"patch": patch_col, **samples}
        else:
            patch_defs = None

        return samples, patch_defs

    def get_coords(self, samples: dict):
        """
        Generate the RA and Dec coordinates for the sources in the skymodel.

        Parameters
        ----------
        samples : dict
            A dictionary containing the random samples of other parameters.

        Returns
        -------
        coords : tuple[numpy.ndarray, numpy.ndarray]
            Arrays of RA and Dec coordinates for the sources.
        """
        return format_coordinates(samples["ra"], samples["dec"], pad=True)

    def get_names(self, samples: dict):
        """
        Generate unique source names for the specified number of sources.

        Each name is generated from the RA and Dec of the source using
        J-coordinate formatting, eg J012345+012345.

        Parameters
        ----------
        samples : dict
            A dictionary containing the random samples of other parameters.

        Returns
        -------
        names : numpy.ndarray
            An array of unique source names as strings.
        """
        ra, dec = np.array(
            np.char.rsplit([samples["ra"], samples["dec"]], ".", 1).tolist()
        )[..., 0]
        return np.char.add(
            "J",
            np.char.add(
                np.char.replace(ra, ":", ""),
                np.char.replace(dec, ".", ""),
            ),
        )

    def get_types(self, samples: dict):
        """
        Generate source types for the specified number of sources.

        The source types are generated as "GAUSSIAN" for all sources, but this
        method can be modified to generate different types if needed.

        Parameters
        ----------
        samples : dict
            A dictionary containing the random samples of other parameters.

        Returns
        -------
        types : numpy.ndarray
            An array of source types as strings.
        """
        n_sources = len(samples["ra"])
        return np.full(n_sources, "GAUSSIAN")

    def get_patches(self, samples: dict, n_patches):
        """
        Get the patch definitions and the patch column for the given samples.

        Parameters`
        ----------
        samples : dict
            A dictionary containing the source samples with keys "ra" and "dec".
        n_patches : tuple of int
            The number of patches along each axis.

        Returns
        -------
        patch_defs : np.ndarray
            The patch definitions as a (n, 5) array of strings.
        patch_col : ndarray
            The patch column corresponding to each source.
        """
        stat, xedge, yedge, binnumber = binned_statistic_2d(
            (ra := samples["ra"]),
            (dec := samples["dec"]),
            np.ones(ra.shape),
            "count",
            n_patches,
            expand_binnumbers=True,
        )

        n_patches_total = np.prod(n_patches)
        patch_names = np.char.add(
            "Patch", np.arange(n_patches_total).astype(str)
        )

        xcenter = xedge[:-1] + np.diff(xedge) / 2
        ycenter = yedge[:-1] + np.diff(yedge) / 2
        ra_patch, dec_patch = np.array(list(itt.product(xcenter, ycenter))).T
        ra_patch, dec_patch = self.get_coords(
            {"ra": ra_patch, "dec": dec_patch}
        )

        patch_defs = np.empty((n_patches_total, 5), object)
        patch_defs[:, 0] = " "
        patch_defs[:, 1] = ""
        patch_defs[:, 2] = patch_names
        patch_defs[:, 3] = ra_patch
        patch_defs[:, 4] = dec_patch

        patch_col = patch_names.reshape(n_patches)[tuple(binnumber - 1)]

        return patch_defs, patch_col

    def get_minor_axis(self, samples: dict):
        """
        Generate values for the minor axis of the sources, ensuring that they
        are smaller than the corresponding major axis values.

        Parameters
        ----------
        samples : dict
            A dictionary containing the random samples of other parameters.

        Returns
        -------
        minor_axis : numpy.ndarray
            An array of values for the minor axis of the sources.
        """
        major_axis = samples["major_axis"]
        return major_axis * self.minor_axis.rvs(size=len(major_axis))

    def get_header(self, samples: dict):
        """
        Generate the makesourcedb format string for the header.

        Parameters
        ----------
        samples : dict
            A dictionary containing the random samples of other parameters.

        Returns
        -------
        header : str
            The makesourcedb format string for the header.
        """
        return "FORMAT = " + ", ".join(
            np.char.replace(np.char.title(list(samples.keys())), "_", "")
        )

    def to_file(
        self,
        filename: PathLike,
        n_sources: int,
        n_patches: Optional[int] = None,
        random_state: RandomState = None,
        **kws,
    ):
        """
        Generate a random skymodel and save it to a file.

        Parameters
        ----------
        filename : str or pathlib.Path
            The path to the file where the generated skymodel should be saved.
            File will be saved as text file in CSV format.
        n_sources : int
            The number of sources to generate in the skymodel.
        random_state : int, RandomState instance or None, optional
            The random state to use for reproducibility. If None (or
            np.random), the numpy.random.RandomState singleton is used.
        """

        samples, patches = self(
            n_sources, n_patches, random_state=random_state, **kws
        )

        np.savetxt(
            filename,
            np.column_stack(list(samples.values())),
            header=self.get_header(samples),
            delimiter=", ",
            fmt="%s",
        )

        if patches is not None:
            lines = Path(filename).read_text().splitlines()
            patch_defs = io.StringIO()
            np.savetxt(patch_defs, patches, delimiter=", ", fmt="%s")

            content = "\n".join(
                [
                    *lines[:1],
                    "",
                    *patch_defs.getvalue().splitlines(),
                    *lines[1:],
                ]
            )
            Path(filename).write_text(content)
