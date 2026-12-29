"""
Tests for the SkyModelGenerator class.
"""

import numpy as np
import pytest
from scipy.stats import kstest
from scipy.stats.distributions import uniform

from lsmtool import load
from lsmtool.testing import (
    SkyModelGenerator,
    Uniform,
    check_skymodels_equal,
)


class TestSkyModelGenerator:
    """
    Test the SkyModelGenerator class.
    """

    def test_minimal(self, tmp_path, rng):
        """
        Test that we can generate a minimal random skymodel and that we can
        load it.
        """

        # create skymodel generator and sample 100 sources
        generator = SkyModelGenerator(
            q=None,
            u=None,
            v=None,
            reference_frequency=None,
            spectral_index=None,
            rotation_measure=None,
            major_axis=None,
            minor_axis=None,
            orientation=None,
        )
        # check that we can write and read the skymodel without errors
        path = tmp_path / "test_skymodel_generator.txt"
        generator.to_file(path, 10, random_state=rng)

        skymodel = load(path)
        assert skymodel.getColNames() == ["Name", "Type", "Ra", "Dec", "I"]
        assert len(skymodel) == 10

    @pytest.fixture(
        params=[
            pytest.param({}, id="default"),
            pytest.param(
                {"ra": Uniform(0, 45), "dec": Uniform(-45, 45)},
                id="custom",
            ),
        ],
    )
    def config(self, request):
        return request.param

    def test_skymodel_generator_samples(self, config, rng):
        # create skymodel generator and draw a random sample of sources
        generator = SkyModelGenerator(**config)
        samples, _ = generator.sample(n_sources=1_000, random_state=rng)

        # Check that the samples are within the expected ranges and have the
        # expected distribution.
        ra0 = generator.ra.kwds["loc"]
        ra1 = ra0 + generator.ra.kwds["scale"]
        dec0 = generator.dec.kwds["loc"]
        dec1 = dec0 + generator.dec.kwds["scale"]

        assert np.all((ra0 < samples["ra"]) & (samples["ra"] < ra1))
        assert np.all((dec0 < samples["dec"]) & (samples["dec"] < dec1))
        assert not any(
            map(len, np.nonzero([samples["q"], samples["u"], samples["v"]]))
        )
        assert np.all(samples["reference_frequency"] == 1.44e8)
        assert np.all(samples["minor_axis"] < samples["major_axis"])

        # test that samples are drawn from the correct distributions
        assert kstest(samples["ra"], uniform(ra0, ra1 - ra0).cdf).pvalue > 0.05
        assert (
            kstest(samples["dec"], uniform(dec0, dec1 - dec0).cdf).pvalue > 0.05
        )

    @pytest.mark.parametrize("n_sources", [1, 1000])
    def test_read_write(self, tmp_path, config, n_sources, rng):
        # create skymodel generator and draw a random sample of sources
        generator = SkyModelGenerator(**config)
        generator.to_file(
            path := tmp_path / "test_skymodel_generator.txt",
            n_sources=n_sources,
            random_state=rng,
        )
        assert path.exists()

        skymodel = load(path)
        assert skymodel.getColNames() == [
            "Name",
            "Type",
            "Ra",
            "Dec",
            "I",
            "Q",
            "U",
            "V",
            "ReferenceFrequency",
            "SpectralIndex",
            "RotationMeasure",
            "MajorAxis",
            "MinorAxis",
            "Orientation",
        ]
        assert len(skymodel) == n_sources

    @pytest.mark.parametrize(
        "n_sources, n_patches",
        [
            [1, (2, 2)],
            [10, (2, 2)],
            [100, (2, 3)],
            [1000, (11, 9)],
            [10_000, (20, 20)],
        ],
    )
    def test_patches(self, pytestconfig, rng, n_sources, n_patches):
        """
        Test that we can generate a random skymodel with patches and that we can
        load it.
        """
        x_patches, y_patches = n_patches
        path = (
            pytestconfig.resource_dir
            / "generated_skymodels"
            / f"skymodel_{n_sources}_{x_patches}x{y_patches}.txt"
        )
        path.parent.mkdir(exist_ok=True)

        # Generate the skymodel file with the specified number of sources and
        # patches
        generator = SkyModelGenerator()
        generator.to_file(path, n_sources, n_patches, rng)

        # Check that we can load the skymodel
        assert path.exists()
        skymodel = load(path)

        # check the number of sources
        assert len(skymodel) == n_sources

        # check number of patches
        assert "Patch" in skymodel.getColNames()
        assert len(skymodel.table.meta) == x_patches * y_patches

        # check number of sources per patch
        n_sources_per_patch = [
            sum(skymodel.table["Patch"] == patch_name)
            for patch_name in skymodel.table.meta
        ]
        assert sum(n_sources_per_patch) == n_sources
