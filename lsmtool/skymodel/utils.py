"""
Utility functions for working with SkyModel objects.
"""

import os

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

from lsmtool.facet import tessellate

from ..operations_lib import (
    gaussian_fcn,
    make_template_image,
)


def rasterize(
    skymodel, cellsize, fileRoot=None, writeRegionFile=False, clobber=False
):
    """
    Rasterize the sky model to FITS images (one image per spectral term).

    The resulting images can be used with DDECal in DP3 for prediction using
    IDG. If the sky model is grouped into contiguous patches, a ds9 region
    file defining the Voronoi patches can also written (this file is
    required for use with IDG predict).

    Note: currently, when writing the FITS images, only sky models with
    LogarithmicSI = False are supported.

    Parameters
    ----------
    skymodel : SkyModel
        The sky model to rasterize.
    cellsize : float
        The cellsize in degrees for the output image.
    fileRoot : str, optional
        Filename root for the output FITS images. The images will be named
        file_root + '_0.fits', file_root + '_1.fits', etc. (one for each
        spectral term in the sky model). If write_region_file is True, a ds9
        region file is also written as file_root + '.reg'. If not given, the
        root is taken from the filename of the input sky model (with its
        extension, if any, removed), if available, and otherwise is set to
        'skymodel'
    writeRegionFile : bool, optional
        If True and the sky model is grouped into contiguous patches, a ds9
        region file defining the Voronoi patches will be written (this file
        is required for DDECal)
    clobber : bool, optional
        If True, existing files are overwritten.
    """

    file_root = fileRoot
    write_region_file = writeRegionFile
    overwrite = clobber

    # Check inputs
    if write_region_file and not skymodel.hasPatches:
        raise ValueError(
            "writeRegionFile = True but sky model is not grouped into patches."
        )
    if file_root is None:
        if skymodel._filename is None:
            file_root = "skymodel"
        else:
            file_root = os.path.splitext(skymodel._filename)[0]

    # Make a blank image for each spectral term
    reference_frequency = skymodel.getColValues("ReferenceFrequency")
    ref_freq = reference_frequency[0]  # TODO: allow per-source ref freq
    fluxes = skymodel.getColValues("I")
    types = skymodel.getColValues("Type")
    nsources = len(fluxes)
    if "SpectralIndex" in skymodel.getColNames():
        spectral_indices = skymodel.getColValues("SpectralIndex")
    else:
        spectral_indices = [[]] * nsources
    nterms = len(spectral_indices[0]) + 1

    # Check that LogarithmicSI = False for all entries
    if nterms > 1:
        logsi = skymodel.getColValues("LogarithmicSI")
        if np.any(logsi == "true"):
            raise RuntimeError(
                "Sky model has one or more sources with "
                "LogarithmicSI = True. Only sky models with "
                "LogarithmicSI = False are supported at this time."
            )

    image_names = [f"{file_root}_{i}.fits" for i in range(nterms)]
    for image_name in image_names:
        if os.path.exists(image_name):
            if overwrite:
                os.remove(image_name)
            else:
                raise IOError(
                    f"The output file {image_name!r} exists and "
                    "clobber = False."
                )

    x, y, wcs = skymodel._get_xy(crdelt=cellsize)
    if "GAUSSIAN" in types:
        fwhm = np.max(
            skymodel.getColValues("MajorAxis", units="degree") * cellsize
        )
        max_source_size = int(np.ceil(fwhm * 1.5))
    else:
        max_source_size = 2
    xpadding = int(0.2 * (np.max(x) - np.min(x)))
    ypadding = int(0.2 * (np.max(y) - np.min(y)))
    xpadding += max_source_size
    if xpadding % 2:
        xpadding += 1
    ypadding += max_source_size
    if ypadding % 2:
        ypadding += 1
    xsize = int(np.max(x) - np.min(x)) + xpadding
    ysize = int(np.max(y) - np.min(y)) + ypadding

    # Now we have the size, refine the RA, Dec of the image center
    xcen = np.min(x) + (np.max(x) - np.min(x)) / 2.0
    ycen = np.min(y) + (np.max(y) - np.min(y)) / 2.0
    ref_ra, ref_dec = wcs.wcs_pix2world(xcen, ycen, 0)
    ra = skymodel.getColValues("Ra")
    dec = skymodel.getColValues("Dec")

    for image_name in image_names:
        make_template_image(
            image_name,
            ref_ra,
            ref_dec,
            ref_freq,
            ximsize=xsize,
            yimsize=ysize,
            cellsize_deg=cellsize,
        )

    # Build each image, one at a time (to minimize memory usage)
    for t, image_name in enumerate(image_names):
        # Read in image data
        hdu = fits.open(image_name, memmap=False)
        imdata = hdu[0].data
        w = WCS(hdu[0].header)

        # Loop over sources, adding them to the images (note that the
        # spectral terms sum together when summing polynomials, just as the
        # flux densities do)
        if t == 0:
            # Flux densities
            itervalues = fluxes
        else:
            # Spectral terms
            itervalues = spectral_indices
        for i, (ra_src, dec_src, val, type_) in enumerate(
            zip(ra, dec, itervalues, types, strict=True)
        ):
            if t > 0:
                v = val[t - 1]
                const = True
            else:
                v = val
                const = False
            ra_dec = np.array([[ra_src, dec_src, 0.0, 0.0]])
            xs, ys = (
                w.wcs_world2pix(ra_dec, 0)[0][0],
                w.wcs_world2pix(ra_dec, 0)[0][1],
            )
            if type_ == "POINT":
                imdata[0, 0, int(np.round(ys)), int(np.round(xs))] += v
            elif type_ == "GAUSSIAN":
                s1 = (
                    skymodel.getColValues("MajorAxis", units="degree")[i]
                    / cellsize
                )  # pixels
                s2 = (
                    skymodel.getColValues("MinorAxis", units="degree")[i]
                    / cellsize
                )  # pixels
                th = skymodel.getColValues("Orientation")[i]  # degrees
                c1, c2 = ys, xs
                b = np.ceil(s1 * 2.5)
                bbox = np.s_[
                    max(0, int(c1 - b)) : min(xsize, int(c1 + b + 1)),
                    max(0, int(c2 - b)) : min(ysize, int(c2 + b + 1)),
                ]
                x_ax, y_ax = np.mgrid[bbox]
                g = [v, c1, c2, s1, s2, th]
                ffimg = gaussian_fcn(g, x_ax, y_ax, const=const)
                imdata[0, 0, :, :][bbox] += ffimg
        hdu[0].data = imdata
        hdu.writeto(image_name, overwrite=True)

    # Make region file if needed
    if write_region_file and skymodel.hasPatches:
        ra, dec = skymodel.getPatchPositions(asArray=True)
        patch_names = skymodel.getPatchNames()
        x_pix_list = []
        y_pix_list = []
        for ra_src, dec_src in zip(ra, dec, strict=True):
            ra_dec = np.array([[ra_src, dec_src, 0.0, 0.0]])
            y_pix, x_pix = (
                w.wcs_world2pix(ra_dec, 0)[0][0],
                w.wcs_world2pix(ra_dec, 0)[0][1],
            )
            x_pix_list.append(x_pix)
            y_pix_list.append(y_pix)
        dist_pix = np.sqrt(xsize**2 + ysize**2)
        width_pix = dist_pix * cellsize
        _, vertices = tessellate(
            SkyCoord(ra, dec, unit="deg"),
            SkyCoord(ref_ra[0], ref_dec[0], unit="deg"),
            [width_pix, width_pix],
        )
        lines = []
        lines.append(
            "# Region file format: DS9 version 4.0\nglobal color=green "
            'font="helvetica 10 normal" select=1 highlite=1 edit=1 '
            "move=1 delete=1 include=1 fixed=0 source=1\nfk5\n"
        )
        for verts, pname in zip(vertices, patch_names, strict=True):
            xylist = []
            varray = np.array(verts).T
            ras = varray[0]
            decs = varray[1]
            for x, y in zip(ras, decs, strict=True):
                xylist.append(f"{x}, {y}")
            lines.append(f"polygon({', '.join(xylist)}) # text={{{pname}}}\n")

        outputfile = f"{file_root}.reg"
        if os.path.exists(outputfile):
            if overwrite:
                os.remove(outputfile)
            else:
                raise IOError(
                    f"The output file {outputfile!r} exists and "
                    "clobber = False."
                )
        with open(outputfile, "w") as f:
            f.writelines(lines)
