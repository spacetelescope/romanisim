"""Roman WFI simulator functions for Level 3 mosaics.

Based on galsim's implementation of Roman image simulation.  Uses galsim Roman modules
for most of the real work.
"""

import copy
import math
import numpy as np
import galsim

from . import log
import romanisim.catalog
import romanisim.models.wcs
import romanisim.l1
import romanisim.models.bandpass
import romanisim.psf
import romanisim.image
import romanisim.persistence
import romanisim.models.parameters
from roman_datamodels.datamodels import MosaicModel
import romanisim.util
import astropy.units as u
import astropy
from astropy import table
import astropy.coordinates


def add_objects_to_l3(l3_mos, source_cat, exptimes, xpos, ypos, psf,
                      etomjysr=1.0, maggytoes=1.0,
                      filter_name=None, bandpass=None,
                      rng=None, seed=None):
    """Add objects to a Level 3 mosaic

    Parameters
    ----------
    l3_mos : MosaicModel or galsim.Image
        Mosaic of images
    source_cat : list[CatalogObject]
        List of catalog objects to add to l3_mos
    exptimes : list
        Exposure times to scale back to rate units
    xpos, ypos : array_like
        x & y positions of sources (pixel) at which sources should be added
    psf : galsim.Profile
        PSF to use
    etomjysr: float
        Factor to convert electrons to MJy / sr
    maggytoes : float
        Factor to convert maggies to e/s
    filter_name : str
        Filter to use to select appropriate flux from objlist. This is only
        used when achromatic PSFs and sources are being rendered.
    bandpass : galsim.Bandpass
        Bandpass in which mosaic is being rendered. This is used only in cases
        where chromatic profiles & PSFs are being used.
    rng : galsim.BaseDeviate
        random number generator to use
    seed : int
        seed to use for random number generator

    Returns
    -------
    outinfo: Information from romanisim.image.add_objects_to_image.  Note
        that l3_mos is updated in place.
    """
    # Obtain optical element
    if filter_name is None:
        filter_name = l3_mos.meta.instrument.optical_element

    # Create Image canvas to add objects to
    if isinstance(l3_mos, (MosaicModel, MosaicModel._node_type)):
        sourcecountsall = galsim.ImageF(
            np.array(l3_mos.data), wcs=romanisim.models.wcs.GWCS(l3_mos.meta.wcs),
            xmin=0, ymin=0)
    else:
        sourcecountsall = l3_mos

    # Add sources to the original mosaic data array
    outinfo = romanisim.image.add_objects_to_image(
        sourcecountsall, source_cat, xpos, ypos,
        psf, flux_to_counts_factor=[xpt * maggytoes for xpt in exptimes],
        outputunit_to_electrons=[xpt / etomjysr for xpt in exptimes],
        bandpass=bandpass, filter_name=filter_name,
        rng=rng, seed=seed, add_noise=True)

    # Save array with added sources
    if isinstance(l3_mos, (MosaicModel, MosaicModel._node_type)):
        l3_mos.data = sourcecountsall.array

    return outinfo


def inject_sources_into_l3(model, cat, x=None, y=None, psf=None, rng=None,
                           psftype='galsim', exptimes=None, seed=None, return_info=False):
    """Inject sources into an L3 image.

    This routine allows sources to be injected onto an existing L3 image.
    Source injection into an L3 image relies on knowing the objects'
    x and y locations, the PSF, and the exposure time; if these are not
    provided, reasonable defaults are generated.

    The simulation proceeds by (optionally) using the model WCS to generate the
    x & y locations.  It also optionally computes an appropriate pixel-convolved
    PSF for the image.  It optionally uses the model Poisson variances and
    model fluxes to estimate the per-source exposure times appropriate
    for injecting the sources in the catalog onto the image.  Finally,
    it updates the var_poisson of the input image to account for the additional
    variance from the added sources.

    Parameters
    ----------
    model: roman_datamodels.datamodels.WfiMosaic
        model into which to inject sources
    cat: astropy.table.Table
        catalog of sources to inject into image
    x: list[float] or None
        x coordinates of catalog locations in image
    y: list[float] or None
        y coordinates of catalog locations in image
    exptimes : list[float] or None
        exposure times of each source.  Computed from model.var_poisson
        and model.flux at each source location if not specified.
    psf: galsim.gsobject.GSObject
        PSF to use
    rng: galsim.BaseDeviate
        galsim random number generator to use
    seed : int
        Seed to use for rng
    psftype : One of ['epsf', 'galsim', 'stpsf']
        How to determine the PSF.
    return_info: bool
        if True, return information from romanisim.image.add_objects_to_image.

    Returns
    -------
    res_model : roman_datamodels.datamodels.WfiMosaic
        model with additional sources
    res : bool (optional)
        information from romanisim.image.add_objects_to_image.
    """

    res_model = copy.deepcopy(model)

    if seed is None:
        seed = 125
    if rng is None:
        rng = galsim.UniformDeviate(seed)

    if x is None or y is None:
        ra, dec = romanisim.catalog.radec_deg(cat)
        x, y = res_model.meta.wcs.numerical_inverse(
            ra.to_value(u.deg), dec.to_value(u.deg), with_bounding_box=False)

    filter_name = res_model.meta.instrument.optical_element
    cat = romanisim.catalog.table_to_catalog(cat, [filter_name])

    wcs = romanisim.models.wcs.GWCS(res_model.meta.wcs)
    pixscalefrac = get_pixscalefrac(wcs, res_model.data.shape)
    if psf is None:
        if (pixscalefrac > 1) or (pixscalefrac < 0):
            raise ValueError('weird pixscale!')
        psf = l3_psf(filter_name, pixscalefrac, psftype=psftype, chromatic=False, date=model.meta.coadd_info.time_mean)
    sca = romanisim.models.parameters.default_sca
    maggytoes = romanisim.models.bandpass.get_abflux(filter_name, sca)
    etomjysr = romanisim.models.bandpass.etomjysr(filter_name, sca) / pixscalefrac ** 2

    if exptimes is None:
        Ct = []
        for idx, (x0, y0) in enumerate(zip(x, y)):
            # Set scaling factor for injected sources
            # Flux / sigma_p^2
            xidx, yidx = int(np.round(x0)), int(np.round(y0))
            if res_model.var_poisson[yidx, xidx] != 0:
                Ct.append(math.fabs(
                    res_model.data[yidx, xidx] /
                    res_model.var_poisson[yidx, xidx]))
            else:
                Ct.append(1.0)
        Ct = np.array(Ct)
        # etomjysr = 1/C; C converts fluxes to electrons
        exptimes = Ct * etomjysr

    Ct_all = (res_model.data /
              (res_model.var_poisson + (res_model.var_poisson == 0)))

    # compute the total number of counts we got from the source
    res = add_objects_to_l3(
        res_model, cat, exptimes, x, y, psf, etomjysr=etomjysr,
        maggytoes=maggytoes, filter_name=filter_name, bandpass=None,
        rng=rng)

    res_model.var_poisson = (res_model.data / Ct_all)

    if return_info:
        return res_model, res
    else:
        return res_model



def generate_exptime_array(cat, meta):
    """ To be updated.
    Function to ascertain / set exposure time in each pixel
    Present code is placeholder to be built upon
    """

    # Get wcs for this metadata
    twcs = romanisim.models.wcs.GWCS(romanisim.models.wcs.get_mosaic_wcs(meta))

    # Obtain sky positions for objects
    coords = np.array([[o.sky_pos.ra.rad, o.sky_pos.dec.rad]
                       for o in cat])

    # Calculate x,y positions for objects
    allx, ally = twcs.radecToxy(coords[:, 0], coords[:, 1], 'rad')

    # Obtain the sample extremums
    xmin = min(allx)
    xmax = max(allx)
    ymin = min(ally)
    ymax = max(ally)

    # Obtain WCS center
    xcen, ycen = twcs.radecToxy(twcs.center.ra, twcs.center.dec, 'rad')

    # Determine maximum extremums from WCS center
    xdiff = max([math.ceil(xmax - xcen), math.ceil(xcen - xmin)])
    ydiff = max([math.ceil(ymax - ycen), math.ceil(ycen - ymin)])

    # Create context map preserving WCS center
    context = np.ones((1, 2 * ydiff, 2 * xdiff), dtype=np.uint32)

    return context


def l3_psf(bandpass, scale=0, chromatic=False, **kw):
    """Construct a PSF for an L3 image.

    The challenge here is that the L3 PSF has gone through drizzling which
    broadens the PSF relative to the native PSF.  We treat this here by doing
    the following:

    * we start with the native PSF for the appropriate bandpass for SCA 2
      (no pixel convolution)
    * we convolve that with a box of size sqrt(1-scale**2) pixel
    * we return the result

    So for a very small scale you still get a convolution by the full
    native pixel scaling (since the image was ultimately observed with the
    Roman detectors and needs to be seen through that grid), but you get
    oversampled output.  There will
    always be an additional convolution with the output pixel scale.  In
    the limit that the output pixel scale is 1, this does nothing, but
    provides undersampled output.

    A pixel-convolved ePSF already includes the pixel response function
    and can be rendered directly using GalSim's no_pixel mode.

    A mosaic may combine many detectors and roll angles, so there is no single
    detector WCS to give the PSF.  We pass none, so the PSF has the nominal
    native pixel scale, no shear, and an arbitrary orientation; see
    `romanisim.psf.psf_stamp_wcs`.

    Extra arguments are passed to romanisim.psf.make_psf.

    Parameters
    ----------
    scale : float
        The output mosaic pixel scale.  Must be between 0 and 1.
    bandpass : str
        The filter to use
    chromatic : bool
        if True, generate a chromatic PSF rather than an achromatic PSF.
        This is intended for use with galsim chromatic sources.

    Returns
    -------
    galsim.Profile object for use as the PSF
    """

    if scale < 0 or scale > 1:
        raise ValueError('scale must be between 0 and 1')
    if kw.get('variable', False):
        # A VariablePSF interpolates between the PSFs at the four corners of
        # an SCA using detector pixel positions which isn't right for a mosaic.
        raise ValueError('l3_psf does not support variable PSFs; the mosaic '
                         'grid is not the detector grid')
    psf = romanisim.psf.make_psf(filter_name=bandpass,
                                 sca=romanisim.models.parameters.default_sca,
                                 chromatic=chromatic, **kw)

    if getattr(psf, 'pixel_convolved', False):
        # A pixel-convolved ePSF does not require an additional convolution
        # to account for the difference between the mosaic pixel scale and the
        # native pixel scale
        return psf

    # convscale is already an angle; galsim.Pixel wants one.  Multiplying by
    # pixel_scale a second time here made the box 0.11 times too small, so
    # that for scale < 1 the mosaic PSF was missing almost the whole native
    # pixel.
    convscale = romanisim.models.parameters.pixel_scale * np.sqrt(
        1 - scale**2)
    if scale != 1:
        psf = romanisim.psf.ConstantPSF(
            galsim.Convolve(psf.profile, galsim.Pixel(convscale)))
    # galsim.Convolve returns a new object, so set the flag on the result
    # rather than relying on it being carried over.
    psf.pixel_convolved = False
    return psf


def simulate(shape, wcs, efftimes, filter_name, catalog, nexposures=1,
             metadata={},
             effreadnoise=None, sky=None, psf=None,
             bandpass=None, seed=None, rng=None, psftype='galsim',
             **kwargs):
    """Simulate a sequence of observations on a field in different bandpasses.

    Parameters
    ----------
    shape : tuple
        Array shape of mosaic to simulate.
    wcs : gwcs.wcs.WCS
        WCS corresponding to image.  Will only work well with square pixels.
    efftimes : np.ndarray or float
        Time Roman spent observing each part of the sky.
        If an array, shape must match shape parameter.
    filter_name : str
        Filter to use to select appropriate flux from objlist. This is only
        used when achromatic PSFs and sources are being rendered.
    catalog : list[CatalogObject] or Table
        List of catalog objects to add to l3_mos
    nexposures : int
        Number of exposures on the field.  Used to compute effreadnoise
        estimate if not explicitly set, otherwise not used.
    metadata : dict
        Metadata structure for Roman asdf file.
    effreadnoise : float
        Effective read noise for mosaic (MJy / sr)
    sky : float or array_like
        Image or constant with sky and other backgrounds (MJy / sr).  If None, then
        sky will be generated from galsim's getSkyLevel for Roman for the
        date provided in metadata['coadd_info']['time_mean'].
    psf : galsim.Profile or None
        PSF for image
    bandpass : galsim.Bandpass
        Bandpass in which mosaic is being rendered. This is used only in cases
        where chromatic profiles & PSFs are being used.
    rng : galsim.BaseDeviate
        random number generator to use
    psftype : One of ['epsf', 'galsim', 'stpsf']
        How to determine the PSF.
    seed : int
        seed to use for random number generator

    Returns
    -------
    mosaic_node : roman_datamodels WfiMosaic node
        simulated mosaic
    extras : dict
        Dictionary of additionally valuable quantities.  Includes at least
        simcatobj, the image positions and fluxes of simulated objects.  It may
        also include information on persistence and cosmic ray hits.
    """

    # Create metadata object
    mosaic_node = MosaicModel._node_type.create_fake_data()
    meta = mosaic_node.meta

    # add romanisim defaults
    for key in romanisim.models.parameters.default_mosaic_parameters_dictionary.keys():
        meta[key].update(
            romanisim.models.parameters.default_mosaic_parameters_dictionary[key])

    # add user-specified metadata
    romanisim.util.merge_dicts(meta, metadata)

    add_more_metadata(meta, efftimes, filter_name, wcs, shape, nexposures)
    meta['wcs'] = wcs
    meta['instrument']['optical_element'] = filter_name

    log.info('Simulating filter {0}...'.format(filter_name))

    # Get filter and bandpass
    galsim_filter_name = romanisim.models.bandpass.roman2galsim_bandpass[filter_name]
    if bandpass is None:
        bandpass = romanisim.models.bandpass.getBandpasses(AB_zeropoint=True)[galsim_filter_name]

    # Create initial galsim image; galsim wants x/y instead of normal shape
    image = galsim.ImageF(shape[1], shape[0], wcs=romanisim.models.wcs.GWCS(wcs),
                          xmin=0, ymin=0)

    # Using the default SCA
    sca = romanisim.models.parameters.default_sca
    pixscalefrac = get_pixscalefrac(image.wcs, shape)
    etomjysr = romanisim.models.bandpass.etomjysr(filter_name, sca) / pixscalefrac ** 2
    # this should really be per-pixel to deal with small distortions,
    # but these are 0.01% 1 degree away in a tangent plane projection,
    # and we ignore them.

    # Create sky for this mosaic, if not provided (in cps)
    if sky is None:
        date = meta['coadd_info']['time_mean']
        if not isinstance(date, astropy.time.Time):
            date = astropy.time.Time(date, format='mjd')

        mos_cent_pos = image.wcs.toWorld(image.true_center)
        sky_level = romanisim.models.backgrounds.getSkyLevel(bandpass, world_pos=mos_cent_pos,
                                      exptime=1, date=date.to_datetime())
        sky_level *= (1.0 + romanisim.models.parameters.stray_light_fraction)
        sky = image * 0
        image.wcs.makeSkyImage(sky, sky_level)
        sky += romanisim.models.backgrounds.thermal_backgrounds[galsim_filter_name] * pixscalefrac ** 2
    else:
        sky = sky * pixscalefrac ** 2 / etomjysr
        # convert to electrons / s / output pixel

    # Flux in AB mags to electrons
    maggytoes = romanisim.models.bandpass.get_abflux(filter_name, sca)

    # Set effective read noise
    if effreadnoise is None:
        readnoise = np.median(romanisim.models.parameters.reference_data['readnoise'])
        # read noise in DN
        gain = np.median(romanisim.models.parameters.reference_data['gain'])
        effreadnoise = (
            np.sqrt(2) * readnoise * gain)  # electron, difference of two reads
        # sqrt(2) from subtracting one read from another
        effreadnoise /= (np.median(efftimes * pixscalefrac ** 2) / nexposures)
        # divided by the typical exposure length
        # the efftimes are multiplied by the square of the pixscalefrac
        # to reflect the fact that if pixscalefrac < 1, each output pixel
        # sees less of the total exposure time than the input pixels.
        effreadnoise /= np.sqrt(nexposures)
        # averaging down like the sqrt of the number of exposures
        # note that we are ignoring all of the individual reads, which also
        # contribute to reducing the effective read noise.  Pass --effreadnoise
        # if you want to do better than this!
        effreadnoise = effreadnoise * etomjysr * pixscalefrac ** 2  # electron -> MJy/sr
        # factor of pixfrac ** 2 because etomjysr is per L3 pixel, but
        # this effreadnoise calculation is per native pixel
        # converting to MJy/sr units

    chromatic = False
    if (len(catalog) > 0 and not isinstance(catalog, astropy.table.Table)
            and catalog[0].profile.spectral):
        chromatic = True

    if psf is None:
        if (pixscalefrac > 1) or (pixscalefrac < 0):
            raise ValueError('weird pixscale!')
        psf = l3_psf(filter_name, pixscalefrac, psftype=psftype,
                     chromatic=chromatic, date=meta['coadd_info']['time_mean'])

    # Simulate mosaic cps
    mosaic, extras = simulate_cps(
        image, filter_name, efftimes, objlist=catalog, psf=psf,
        sky=sky,
        effreadnoise=effreadnoise, bandpass=bandpass,
        rng=rng, seed=seed,
        maggytoes=maggytoes, etomjysr=etomjysr,
        **kwargs)

    # Create Mosaic Model
    var_poisson = extras.pop('var_poisson')
    var_rnoise = extras.pop('var_rnoise')
    context = np.ones((1,) + mosaic.array.shape, dtype=np.uint32)
    if not isinstance(var_rnoise, np.ndarray):
        var_rnoise = np.full(mosaic.array.shape, var_rnoise, np.float32)
    if not isinstance(var_poisson, np.ndarray):
        var_poisson = np.full(mosaic.array.shape, var_poisson, np.float32)
    mosaic_node = make_l3(mosaic_node, mosaic, efftimes, var_poisson=var_poisson,
                          var_rnoise=var_rnoise, context=context)

    log.info('Simulation complete.')
    return mosaic_node, extras


def get_pixscalefrac(wcs, shape):
    """Compute pixel scale from WCS, scaled to nominal units of 0.11".

    Computes the difference in arcseconds between the central pixels.
    Assumes square pixels.  Scales this so that a nominal WCS with 0.11"
    pixels gives a value of 1.

    Parameters
    ----------
    wcs : galsim.WCS
        WCS to get pixel scale for
    shape : tuple
        image shape
    """
    cenpix = shape[0] // 2, shape[1] // 2
    pos1 = wcs.toWorld(galsim.PositionD(cenpix[0], cenpix[1]))
    pos2 = wcs.toWorld(galsim.PositionD(cenpix[0], (cenpix[1] + 1)))
    pixscale = pos1.distanceTo(pos2).deg * 60 * 60  # arcsec
    pixscale /= romanisim.models.parameters.pixel_scale
    if (pixscale > 1 and pixscale < 1.05):
        pixscale = 1
        log.info('Setting pixscale to match default.')
    return pixscale


def simulate_cps(image, filter_name, efftimes, objlist=None, psf=None,
                 xpos=None, ypos=None, coord=None, sky=0, bandpass=None,
                 effreadnoise=None, maggytoes=None, etomjysr=None,
                 rng=None, seed=None, ignore_distant_sources=10,):
    """Simulate average MJy/sr in a single SCA.

    Parameters
    ----------
    image : galsim.Image
        Image onto which other effects should be added, with associated WCS.
    filter_name : str
        filter to simulate
    efftimes : np.ndarray or float
        Time Roman spent observing each part of the sky.
        If an array, shape must match shape parameter.
    objlist : list[CatalogObject], Table, or None
        Sources to render
    psf : galsim.Profile
        PSF to use when rendering sources
    xpos, ypos : array_like (float)
        x, y positions of each source in objlist
    coord : array_like (float)
        ra, dec positions of each source in objlist (deg)
    sky : float or array_like
        Image or constant with the electron / pix / sec from sky.
    bandpass : galsim.Bandpass
        bandpass being used.  Only used for chromatic objects
    effreadnoise : float
        Effective read noise for mosaic (MJy / sr)
    maggytoes: float
        Factor to convert e/s to MJy / sr; one maggy makes
        this many e/s.
    etomjysr : float
        Factor to convert e/s to MJy / sr; one e/s/coadd pix corresponds
        to this MJy/sr.
    rng : galsim.BaseDeviate
        random number generator
    seed : int
        seed for random number generator
    ignore_distant_sources : int
        Ignore sources more than this distance off image.

    Returns
    -------
    image : galsim.Image
        Idealized image of scene as seen by Roman (MJy / sr)
    extras : dict
        catalog of simulated objects in image, noise, and misc. debug
    """
    # Using the default SCA
    sca = romanisim.models.parameters.default_sca

    if rng is None and seed is None:
        seed = 144
        log.warning(
            'No RNG set, constructing a new default RNG from default seed.')
    if rng is None:
        rng = galsim.UniformDeviate(seed)

    if etomjysr is None:
        etomjysr = romanisim.models.bandpass.etomjysr(filter_name, sca)

    if maggytoes is None:
        maggytoes = romanisim.models.bandpass.get_abflux(filter_name, sca)

    # Dictionary to hold simulation artifacts
    extras = {}

    # Objlist wcs check
    if (objlist is not None and len(objlist) > 0
            and image.wcs is None and (xpos is None or ypos is None)):
        raise ValueError('xpos and ypos must be set if rendering objects '
                         'without a WCS.')
    if objlist is None:
        objlist = []
    if len(objlist) > 0 and xpos is None:
        if isinstance(objlist, table.Table):
            objlist = romanisim.image.trim_objlist(objlist, image)
            ra, dec = romanisim.catalog.radec_deg(objlist)
            coord = np.stack(
                [ra.to_value(u.deg), dec.to_value(u.deg)], axis=-1)
        else:
            coord = np.array([[o.sky_pos.ra.deg, o.sky_pos.dec.deg]
                             for o in objlist])
        # trim_objlist can leave nothing behind if the catalog doesn't
        # overlap the mosaic; keep the shape two dimensional in that case.
        coord = coord.reshape(-1, 2)
        xpos, ypos = image.wcs.radecToxy(coord[:, 0], coord[:, 1], 'deg')

    # Check for objects outside the image boundary (+ consideration)
    if len(objlist) > 0:
        xpos = np.array(xpos)
        ypos = np.array(ypos)
        keep = romanisim.image.in_bounds(xpos, ypos, image.bounds,
                                         ignore_distant_sources)

        if isinstance(objlist, astropy.table.Table):
            objlist = objlist[keep]
        else:
            objlist = [o for (o, k) in zip(objlist, keep) if k]
        xpos = xpos[keep]
        ypos = ypos[keep]

    if len(objlist) > 0:
        # Pixelized object locations
        xpos_idx = np.round(xpos).astype('i4')
        ypos_idx = np.round(ypos).astype('i4')

        offedge = romanisim.image.in_bounds(xpos, ypos, image.bounds, 0)
        # Set exposure time per source
        if isinstance(efftimes, np.ndarray):
            src_exptimes = [
                efftimes[y, x] if onframe else -1
                for x, y, onframe in zip(xpos_idx, ypos_idx, ~offedge)]
            avg_exptime = np.average(efftimes[efftimes > 0])
        else:
            src_exptimes = [efftimes] * len(xpos)
            avg_exptime = efftimes
        src_exptimes = np.array(src_exptimes)
        src_exptimes[src_exptimes == -1] = avg_exptime

        if isinstance(objlist, astropy.table.Table):
            objlist = romanisim.catalog.table_to_catalog(objlist, [filter_name])

        # Add objects to mosaic
        chromatic = objlist[0].profile.spectral
        maggytoes0 = maggytoes if not chromatic else 1
        objinfo0 = add_objects_to_l3(
            image, objlist, src_exptimes, xpos=xpos, ypos=ypos,
            filter_name=filter_name, psf=psf, bandpass=bandpass, rng=rng,
            maggytoes=maggytoes0, etomjysr=etomjysr)
        objinfo = np.zeros(
            len(objlist),
            dtype=[('source_id', 'i8'), ('x', 'f4'), ('y', 'f4'),
                   ('counts', 'f4'), ('time', 'f4')])
        objinfo['source_id'] = [o.source_id for o in objlist]
        objinfo['x'] = xpos
        objinfo['y'] = ypos
        objinfo['counts'] = objinfo0['counts']
        objinfo['time'] = objinfo0['time']
        extras['simcatobj'] = objinfo

    if sky is not None:
        # in e / s / output pixel
        poisson_noise = galsim.PoissonNoise(rng)
        workim = image * 0
        workim += sky * efftimes
        workim.addNoise(poisson_noise)
        image += (workim * etomjysr / efftimes)

    # Add readnoise
    if effreadnoise is not None:
        # in MJy / sr
        readnoise = np.zeros(image.array.shape, dtype='f4')
        rn_rng = galsim.GaussianDeviate(seed)
        rn_rng.generate(readnoise)
        readnoise = readnoise * effreadnoise
        image += readnoise
    else:
        effreadnoise = 0
    extras['var_rnoise'] = effreadnoise ** 2

    var_poisson_factor = (efftimes / etomjysr) * etomjysr ** 2 / efftimes ** 2
    # goofy game with etomjysr: image * (efftimes / etomjysr)
    # -> number of photons entering each pixel
    # then we interpret this as a variance (since mean = variance for a
    # Poisson distribution), and convert the variance image
    # to the final units with two factors of etomjysr and the effective time

    extras['var_poisson'] = (
        np.clip(image.array, 0, np.inf) * var_poisson_factor)

    # Return image and artifacts
    return image, extras


def make_l3(mosaic_node, image, efftimes, var_poisson=None,
            var_flat=None, var_rnoise=None, context=None):
    """
    Populate a MosaicModel with image and noises.

    Parameters
    ----------
    mosaic_node : MosaicModel
        MosaicModel to update
    image : galsim.Image
        Image containing mosaic data (MJy / sr)
    metadata : dict
        Metadata structure for Roman asdf file.
    efftimes : np.ndarray or float
        Time Roman spent observing each part of the sky.
        If an array, shape must match shape parameter.
    var_poisson : np.ndarray
        Poisson variance for each pixel
    var_flat : np.ndarray
        Flat variance for each pixel
    var_rnoise : np.ndarray
        Read Noise variance for each pixel
    context : np.ndarray
        File number(s) for each pixel

    Returns
    -------
    image : roman_datamodels.datamodels.MosaicModel
        Mosaic datamodel
    """

    # Create mosaic data object
    mosaic = image.array.copy()

    # Ensure that effective times are an array
    if isinstance(efftimes, np.ndarray):
        efftimes_arr = efftimes
    else:
        efftimes_arr = efftimes * np.ones(mosaic.shape, dtype=np.float32)

    # Set data
    mosaic_node.data = mosaic

    empty_var = np.zeros(mosaic.shape, dtype=np.float32)
    var_poisson = empty_var if var_poisson is None else var_poisson
    var_rnoise = empty_var if var_rnoise is None else var_rnoise
    var_flat = empty_var if var_flat is None else var_flat
    context = (np.ones((1,) + mosaic.shape, dtype=np.uint32)
               if context is None else context)

    mosaic_node.var_poisson = var_poisson.copy().astype('f4')
    mosaic_node.var_rnoise = var_rnoise.copy().astype('f4')
    mosaic_node.var_flat = var_flat.copy().astype('f4')
    mosaic_node.err = np.sqrt(
        var_poisson + var_rnoise + var_flat).astype('f4')
    mosaic_node.context = context

    # Weight
    # Use exptime weight
    # could scale this down by pixfrac ** 2
    mosaic_node.weight = efftimes_arr.astype(np.float32)

    return mosaic_node


def add_more_metadata(metadata, efftimes, filter_name, wcs, shape, nexposures):
    """Fill in the L3 metadata for simulations.

    Updates the 'metadata' array in place.  Touches a number of fields in
    metadata.coadd_info, metadata.photometry, metadata.resample, metadata.wcsinfo
    and the metadata root.

    Parameters
    ----------
    metadata
        metadata to update
    efftimes : np.ndarray
        exposure time on each pixel
    filter_name : str
        name of filter
    wcs : gwcs.wcs.WCS
        WCS for mosaic
    shape : tuple[2]
        shape of mosaic
    nexposures : int
        number of exposures contributing to mosaic
    """
    maxtime = np.max(efftimes)
    meantime = metadata['coadd_info']['time_mean'].mjd
    meanexptime = (efftimes if np.isscalar(efftimes) else
                   np.mean(efftimes[efftimes > 0]))
    # guesses at the first and last times; do not really make sense
    # for this kind of simulation
    from astropy.time import Time
    metadata['coadd_info']['time_first'] = Time(
        meantime - maxtime / 24 / 60 / 60 / 2, format='mjd')
    metadata['coadd_info']['time_last'] = Time(
        meantime + maxtime / 24 / 60 / 60 / 2, format='mjd')
    for field_name in ['time_first', 'time_last']:
        metadata['coadd_info'][field_name] = Time(
            metadata['coadd_info'][field_name].isot)
    metadata['coadd_info']['max_exposure_time'] = maxtime
    metadata['coadd_info']['exposure_time'] = meanexptime
    for step in ['flux', 'outlier_detection', 'skymatch', 'resample']:
        metadata['cal_step'][step] = 'COMPLETE'
    metadata['coadd_info']['individual_image_meta'] = None
    metadata['model_type'] = 'WfiMosaic'

    cenx, ceny = ((shape[1] - 1) / 2, (shape[0] - 1) / 2)
    c1 = wcs.pixel_to_world(cenx, ceny)
    c2 = wcs.pixel_to_world(cenx + 1, ceny)
    pscale = c1.separation(c2)

    metadata['resample']['pixel_scale_ratio'] = (
        pscale.to(u.arcsec).value / romanisim.models.parameters.pixel_scale)
    metadata['resample']['pixfrac'] = 0
    # our simulations sort of imply idealized 0 droplet size
    metadata['resample']['pointings'] = nexposures
    xref, yref = wcs.world_to_pixel_values(
        metadata['wcsinfo']['ra_ref'], metadata['wcsinfo']['dec_ref'])
    if not np.isfinite([xref, yref]).all():
        # the reference point doesn't project onto the mosaic's tangent
        # plane at all, so the WCS and the wcsinfo describing it disagree.
        log.warning(
            'wcsinfo ra_ref, dec_ref of '
            f"{metadata['wcsinfo']['ra_ref']}, "
            f"{metadata['wcsinfo']['dec_ref']} does not land on the mosaic; "
            'the WCS and the wcsinfo metadata describing it disagree.')
    metadata['wcsinfo']['x_ref'] = xref
    metadata['wcsinfo']['y_ref'] = yref
    metadata['wcsinfo']['rotation_matrix'] = [[1, 0], [0, 1]]
    metadata['wcsinfo']['pixel_scale'] = pscale.to(u.arcsec).value
    metadata['wcsinfo']['pixel_scale_ref'] = metadata['wcsinfo']['pixel_scale']
    metadata['wcsinfo']['s_region'] = romanisim.models.wcs.create_s_region(wcs, shape)
    metadata['wcsinfo']['image_shape'] = shape
    metadata['wcsinfo']['ra'] = c1.ra.to(u.degree).value
    metadata['wcsinfo']['dec'] = c1.dec.to(u.degree).value
    metadata['wcsinfo']['orientation_ref'] = 0
    metadata['wcsinfo']['orientation'] = 0
    metadata['wcsinfo']['projection'] = 'TAN'
