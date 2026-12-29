"""
Utility functions used for testing.
"""

import contextlib

import numpy as np
import pytest
from astropy.coordinates import Angle

from .io import PathLike, load
from .skymodel import SkyModel


def get_context(expected: Exception | object, **kws):
    """
    Get the appropriate runtime context for executing test code based on
    whether the expected result is an exception or not.

    Parameters
    ----------
    expected : Exception or object
        The expected result of the test. If this object is an exception class,
        the context manager will be `pytest.raises(expected, **kws)`.
        Otherwise, it will be a do-nothing context manager
        `contextlib.nullcontext(expected)` that simply returns the input value.
        If `expected` is already a context manager, it will be returned as-is.

    Examples
    --------
    For tests that are expected to succeed:
    >>> @pytest.mark.parametrize("expected", [1])
    ... def test_success(expected):
    ...     with get_context(expected):
    ...         assert expected == 1

    For tests that are expected to fail:
    The following example will raise an IndexError, which will get caught by
    the `pytest.raises` context manager, leading to a successful test
    >>> @pytest.mark.parametrize("expected", [LookupError])
    ... def test_expected_failure(expected):
    ...     with get_context(expected):
    ...         [][1]

    Returns
    -------
    context: contextlib.AbstractContextManager or object
        Object that acts like a context manager.
    """
    # pass exisiting context managers through unchanged
    if hasattr(expected, "__enter__") and hasattr(expected, "__exit__"):
        return expected

    if isinstance(expected, type):
        if issubclass(expected, Warning):
            # For warning classes, return a pytest.warns context manager
            return pytest.warns(expected, **kws)

        if issubclass(expected, BaseException):
            # For exception classes, return a pytest.raises context manager
            return pytest.raises(expected, **kws)

    return contextlib.nullcontext(expected)


def check_skymodels_equal(
    left_filename: PathLike,
    right_filename: PathLike,
    check_patch_names_sizes: bool = True,
):
    """
    Compares the contents of two skymodels to check for equality.

    This function loads two skymodels and compares their contents, ignoring
    comments since they contain log messages which vary depending on run time.

    Parameters
    ----------
    left_filename : str or pathlib.Path
        Path to the first skymodel file.
    right_filename : str or pathlib.Path
        Path to the second skymodel file.
    check_patch_names_sizes : bool
        Whether to check patch names and sizes.
    """
    left = load(str(left_filename))
    right = load(str(right_filename))

    # Check the default (static) values
    return bool(
        left.getDefaultValues() == right.getDefaultValues()
        and check_columns_equal(left, right, check_patch_names_sizes)
        and check_patches_equal(left, right, check_patch_names_sizes)
    )


def check_columns_equal(
    left: SkyModel, right: SkyModel, check_patch_names_sizes: bool
):
    """
    Checks the columns of two skymodels for equality.

    Parameters
    ----------
    left : Skymodel
        The first skymodel to compare.
    right : Skymodel
        The second skymodel to compare.
    check_patch_names_sizes : bool
        Whether to check patch names and sizes.

    Returns
    -------
    bool
        True if the columns are considered equal, False otherwise.
    """
    # Check column names (ignoring the Patch column if needed)
    ignore = set() if check_patch_names_sizes else {"Patch"}
    left_column_names = set(left.getColNames()) - ignore
    right_column_names = set(right.getColNames()) - ignore
    if left_column_names != right_column_names:
        return False

    for name in left_column_names:
        left_values = left.getColValues(name)
        right_values = right.getColValues(name)
        equals = (
            np.isclose
            if np.issubdtype(left_values.dtype, np.inexact)
            else np.equal
        )
        if not equals(left_values, right_values).all():
            return False

    return True


def check_patches_equal(
    left: SkyModel, right: SkyModel, check_patch_names_sizes: bool
):
    """
    Checks the patches of two skymodels for equality.

    Parameters
    ----------
    left : Skymodel
        The first skymodel to compare.
    right : Skymodel
        The second skymodel to compare.
    check_patch_names_sizes : bool
        Whether to check patch names and sizes.

    Returns
    -------
    bool
        True if the patches are considered equal, False otherwise.
    """

    # Check patch positions. If they are defined (not None), check if they are
    # the same shape, and if so, if they are approximately equal to within some
    # tolerance
    patch_positions_equal = True
    if (left_patch_pos := left.getPatchPositions()) and (
        right_patch_pos := right.getPatchPositions()
    ):
        patch_positions_equal = len(left_patch_pos) == len(
            right_patch_pos
        ) and np.allclose(
            # Need to convert list of lists of Angle object to Angle array for
            # element-wise comparison to work as expected here
            Angle(left_patch_pos.values()),
            Angle(right_patch_pos.values()),
        )
    if patch_positions_equal and check_patch_names_sizes:
        # Check patch names and sizes
        return np.all(left.getPatchNames() == right.getPatchNames()) and np.all(
            left.getPatchSizes() == right.getPatchSizes()
        )
    return patch_positions_equal
