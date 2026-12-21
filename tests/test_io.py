"""Tests for rvfitter.io: synthetic files in every supported format, medium handling and the local test data."""
import logging
import os
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from rvfitter import barycentric, io
from rvfitter.medium import air_to_vac

WAVE = np.linspace(7000., 9000., 400)
FLUX = 1. + 0.1 * np.sin(WAVE / 50.)
IVAR = np.full_like(WAVE, 400.)
TESTDATA = os.environ.get('RVFITTER_TESTDATA')


def _spec1d(path: Path, header: dict | None = None, ext_header: dict | None = None, vel: bool = False) -> Path:
    cols = [fits.Column(name=n, format='D', array=a) for n, a in (
        ('OPT_WAVE', WAVE), ('OPT_FLAM', FLUX), ('OPT_FLAM_IVAR', IVAR), ('BOX_WAVE', WAVE), ('BOX_FLAM', FLUX * 2),
        ('BOX_FLAM_IVAR', IVAR))]
    tab = fits.BinTableHDU.from_columns(cols)
    prim = fits.PrimaryHDU()
    prim.header.update({'RA': 266.43, 'DEC': -16.64, 'MJD': 57238.0, 'AIRMASS': 1.5, 'TELESCOP': 'GTC',
                        'EXPTIME': 750., 'TARGET': 'My  Star'})
    prim.header.update(header or {})
    if vel:
        tab.header['VEL_TYPE'] = 'barycentric'
        tab.header['VEL_CORR'] = 0.99993
    tab.header.update(ext_header or {})
    fits.HDUList([prim, tab]).writeto(path)
    return path


def test_pypeit_spec1d(tmp_path):
    spec = io.read_spectrum(_spec1d(tmp_path / 's.fits', vel=True))
    np.testing.assert_allclose(spec.wave, WAVE)
    np.testing.assert_allclose(spec.flux, FLUX)
    np.testing.assert_allclose(spec.sigma, 1. / 20.)
    m = spec.meta
    assert m['object'] == 'My  Star' and m['site'] == 'GTC' and m['airmass'] == 1.5
    assert m['ra'] == pytest.approx(266.43) and m['dec'] == pytest.approx(-16.64)
    assert m['mjd_mid'] == pytest.approx(57238.0 + 375. / 86400.)
    assert m['frame_in'] == 'barycentric' and m['vel_corr'] == pytest.approx(0.99993)
    f2 = 0.99993 ** 2
    assert m['vel_corr_kms'] == pytest.approx(299792.458 * (f2 - 1) / (f2 + 1))
    assert m['medium_in'] == 'vacuum' and m['medium_source'] == 'default:pypeit_spec1d'
    assert m['resolution_source'] == 'estimated' and spec.resolution == pytest.approx(io.estimate_resolution(WAVE))
    assert m['telluric_corrected'] is False  # a spec1d is written before any telluric step


def test_pypeit_hdu_selection_and_box(tmp_path):
    path = _spec1d(tmp_path / 's.fits')
    with fits.open(path, mode='update') as h:
        h[1].data['OPT_WAVE'][:] = 0.  # unusable optimal extraction -> BOX
    spec = io.read_spectrum(path)
    np.testing.assert_allclose(spec.flux, FLUX * 2)
    assert io.read_spectrum(path, hdu=1).flux.shape == spec.flux.shape
    with pytest.raises(ValueError):
        io.read_spectrum(path, hdu=7)


def test_sigma_nan_where_ivar_nonpositive(tmp_path):
    path = _spec1d(tmp_path / 's.fits')
    with fits.open(path, mode='update') as h:
        h[1].data['OPT_FLAM_IVAR'][[3, 4]] = [0., -1.]
    spec = io.read_spectrum(path)
    assert np.isnan(spec.sigma[[3, 4]]).all() and np.isfinite(spec.sigma[5:]).all()


def test_pypeit_header_medium_overrides_default(tmp_path):
    path = _spec1d(tmp_path / 's.fits', header={'AIRORVAC': 'air'})
    spec = io.read_spectrum(path)
    assert spec.meta['medium_in'] == 'air'
    np.testing.assert_allclose(spec.wave, air_to_vac(WAVE), rtol=1e-12)


def test_explicit_medium_conflict_warns(tmp_path, caplog):
    path = _spec1d(tmp_path / 's.fits', header={'AIRORVAC': 'vac'})
    with caplog.at_level(logging.WARNING, logger='rvfitter.io'):
        spec = io.read_spectrum(path, medium='air')
    assert 'header' in caplog.text and spec.meta['medium_source'] == 'user'
    assert spec.wave[0] > WAVE[0]


def test_coadd_table(tmp_path):
    mask = np.ones(len(WAVE), dtype=bool)
    mask[:10] = False
    cols = [fits.Column(name=n, format='D', array=a) for n, a in (('wave', WAVE), ('flux', FLUX), ('ivar', IVAR))]
    cols.append(fits.Column(name='mask', format='L', array=mask))
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)]).writeto(tmp_path / 'c.fits')
    spec = io.read_spectrum(tmp_path / 'c.fits')
    assert len(spec.wave) == len(WAVE) - 10
    assert spec.meta['medium_in'] == 'vacuum' and spec.meta['reader'] == 'pypeit_coadd'


def _image(path, header, data=FLUX):
    hdu = fits.PrimaryHDU(np.asarray(data, dtype='f8'))
    hdu.header.update(header)
    hdu.writeto(path)
    return path


def test_wcs_linear_needs_medium(tmp_path):
    path = _image(tmp_path / 'i.fits', {'CRVAL1': 7000., 'CDELT1': 5., 'CRPIX1': 1., 'OBJECT': 'X'})
    with pytest.raises(ValueError, match="medium='air'"):
        io.read_spectrum(path)
    spec = io.read_spectrum(path, medium='vacuum')
    np.testing.assert_allclose(spec.wave, 7000. + 5. * np.arange(len(FLUX)))
    assert np.isnan(spec.sigma).all() and spec.meta['object'] == 'X'
    air = io.read_spectrum(path, medium='air')
    assert air.wave[0] > spec.wave[0]


@pytest.mark.parametrize('extra, medium, source', [
    ({'INSTRUME': 'DESI', 'TARGETID': 7}, 'vacuum', 'default:DESI'),
    ({'FIBERID': 300, 'V_APRED': '0.17.16'}, 'vacuum', 'default:APOGEE'),
    ({'INSTRUME': 'DESI', 'TARGETID': 7, 'AIRORVAC': 'air'}, 'air', 'header:AIRORVAC'),  # a header statement wins
])
def test_medium_of_survey_products_needs_no_setting(tmp_path, extra, medium, source):
    path = _image(tmp_path / 'i.fits', {'CRVAL1': 7000., 'CDELT1': 5., 'CRPIX1': 1., 'OBJECT': 'X', **extra})
    spec = io.read_spectrum(path)
    assert (spec.meta['medium_in'], spec.meta['medium_source']) == (medium, source)


@pytest.mark.parametrize('extra, frame', [
    ({'INSTRUME': 'DESI', 'TARGETID': 7}, 'barycentric'),
    ({'TELESCOP': 'SDSS 2.5-M', 'FIBERID': 3, 'VERS2D': 'v5_3_12', 'SPEC_ID': '1', 'VACUUM': True}, 'heliocentric'),
    ({'TELESCOP': 'SDSS 2.5-M', 'FIBERID': 3, 'BOSSVER': 'x', 'RUN2D': 'v5_13_2', 'VACUUM': True}, 'heliocentric'),
    ({'INSTRUME': 'DESI', 'TARGETID': 7, 'SPECSYS': 'HELIOCEN'}, 'heliocentric'),  # a header statement wins
    ({'FIBERID': 300, 'V_APRED': '0.17.16', 'TELESCOP': 'apo25m'}, None),  # visit spectra: observed frame
])
def test_velocity_frame_of_survey_products_is_their_documented_one(tmp_path, extra, frame):
    path = _image(tmp_path / 'i.fits', {'CRVAL1': 7000., 'CDELT1': 5., 'CRPIX1': 1., 'OBJECT': 'X', **extra})
    spec = io.read_spectrum(path)
    assert spec.meta['frame_in'] == frame
    assert barycentric.status(spec).state == ('unknown' if frame is None else 'corrected')


def test_mase_spectra_are_not_corrected_twice(tmp_path):
    """MASE (MagE) applies the heliocentric correction and marks its files only with 'mage_pipe:' comments"""
    head = {'CRVAL1': 7000., 'CDELT1': 5., 'CRPIX1': 1., 'RA': '00:24:24.6', 'DEC': '-01:58:21.4', 'EXPTIME': 450.,
            'DATE-OBS': '2009-08-27T07:56:31', 'SITELAT': -29.01423, 'SITELONG': -70.69242}
    plain = io.read_spectrum(_image(tmp_path / 'plain.fits', head), medium='vacuum')
    assert barycentric.status(plain).state == 'computed'
    path = _image(tmp_path / 'mase.fits', head)
    with fits.open(path, mode='update') as hdul:
        hdul[0].header.add_comment('mage_pipe: v0.3, Build June 2009')
    spec = io.read_spectrum(path)
    assert (spec.meta['medium_in'], spec.meta['medium_source']) == ('vacuum', 'default:MASE')
    st = barycentric.status(spec)
    assert (st.state, st.kms, st.frame) == ('corrected', 0., 'heliocentric')


def test_resolving_power_recorded_or_documented_by_the_product(tmp_path):
    """SDSS: from the per-pixel line width, weighted to where the star is bright; MASE: its FWHM; APOGEE: documented"""
    loglam = 3.6 + 1e-4 * np.arange(3000)
    r_true = np.where(loglam < 3.75, 1800., 2400.)
    width = 1. / (2.354820045 * r_true * 1e-4 * np.log(10.))
    width[:3] = 0.  # bad pixels have no width
    flux = np.where(loglam < 3.75, 1e-6, 50.)  # a red star
    arrays = {'flux': flux, 'loglam': loglam, 'ivar': np.ones(3000), 'wdisp': width, 'model': flux,
              'and_mask': np.zeros(3000)}
    cols = [fits.Column(name=n, format='E', array=a) for n, a in arrays.items()]
    head = fits.Header({'TELESCOP': 'SDSS 2.5-M', 'FIBERID': 3, 'VERS2D': 'v5_3_12', 'SPEC_ID': '1', 'VACUUM': True})
    path = tmp_path / 'spec-0266-51602-0003.fits'
    fits.HDUList([fits.PrimaryHDU(header=head), fits.BinTableHDU.from_columns(cols, name='COADD')]).writeto(path)
    spec = io.read_spectrum(path)
    assert spec.resolution == pytest.approx(2400., rel=0.01) and spec.meta['resolution_source'] == 'header'
    assert io.read_spectrum(path, resolution=2000.).resolution == 2000.
    wcs = {'CRVAL1': 7000., 'CDELT1': 5., 'CRPIX1': 1.}
    apogee = io.read_spectrum(_image(tmp_path / 'a.fits', {**wcs, 'FIBERID': 300, 'V_APRED': '0.17.16'}))
    assert (apogee.resolution, apogee.meta['resolution_source']) == (22500., 'documented')
    path = _image(tmp_path / 'mase.fits', {**wcs, 'RESVEL': 51.1841})
    with fits.open(path, mode='update') as hdul:
        hdul[0].header.add_comment('mage_pipe: v0.3')
    mage = io.read_spectrum(path)
    assert mage.resolution == pytest.approx(5857., abs=1.) and mage.meta['resolution_source'] == 'header'


def test_combined_apogee_spectra_are_refused(tmp_path):
    path = _image(tmp_path / 'apStar.fits', {'CRVAL1': 4.179, 'CDELT1': 6e-6, 'CRPIX1': 1., 'CTYPE1': 'LOG-LINEAR',
                                             'NVISITS': 19, 'VSCATTER': 0.28, 'VHELIO': -40.3})
    with pytest.raises(ValueError, match='apVisit'):
        io.read_spectrum(path, medium='vacuum')


def _two_wave_table(path, ucds):
    """A table with columns WAVE, FLUX, ERR, WAVE_AIR whose TUCDn are ``ucds`` (ESO Phase 3 writes them)"""
    wave = 7000. + 5. * np.arange(len(FLUX))
    tab = fits.BinTableHDU.from_columns([fits.Column(name=n, format='D', array=a) for n, a in (
        ('WAVE', wave), ('FLUX', FLUX), ('ERR', 0.1 * FLUX), ('WAVE_AIR', wave - 2.))])
    for n, ucd in enumerate(ucds, 1):
        tab.header[f'TUCD{n}'] = ucd
    fits.HDUList([fits.PrimaryHDU(), tab]).writeto(path)
    return path


def test_air_is_read_from_the_ucd_of_the_wavelength_column_that_is_read(tmp_path):
    flux_ucd = 'phot.flux.density;em.wl;src.net;meta.main'
    eso = _two_wave_table(tmp_path / 'eso.fits', ['em.wl;obs.atmos', flux_ucd])  # ESO Phase 3: WAVE in air
    spec = io.read_spectrum(eso)
    assert (spec.meta['medium_in'], spec.meta['medium_source']) == ('air', 'header:TUCD1')
    # the UCD of another wavelength column, of the flux column, or 'em.wl' alone says nothing about the one read
    other = _two_wave_table(tmp_path / 'other.fits', ['em.wl', flux_ucd + ';obs.atmos', '', 'em.wl;obs.atmos'])
    with pytest.raises(ValueError, match="medium='air'"):
        io.read_spectrum(other)
    picked = io.read_spectrum(other, columns={'wave': 'WAVE_AIR', 'flux': 'FLUX'})
    assert (picked.meta['medium_in'], picked.meta['medium_source']) == ('air', 'header:TUCD4')


def test_wcs_cd11_crpix_and_ctype_medium(tmp_path):
    path = _image(tmp_path / 'i.fits', {'CRVAL1': 7000., 'CD1_1': 5., 'CRPIX1': 11., 'CTYPE1': 'AWAV'})
    spec = io.read_spectrum(path)  # AWAV -> air, found automatically
    assert spec.meta['medium_in'] == 'air' and spec.meta['medium_source'] == 'header:CTYPE1'
    np.testing.assert_allclose(spec.wave, air_to_vac(7000. + 5. * (np.arange(len(FLUX)) - 10.)))
    path2 = _image(tmp_path / 'j.fits', {'CRVAL1': 7000., 'CDELT1': 5., 'CTYPE1': 'WAVE'})
    assert io.read_spectrum(path2).meta['medium_in'] == 'vacuum'


def test_wcs_log_dcflag_and_ctype_log(tmp_path):
    n = len(FLUX)
    path = _image(tmp_path / 'i.fits', {'CRVAL1': np.log10(7000.), 'CDELT1': 1e-5, 'DC-FLAG': 1, 'AIRORVAC': 'vac'})
    spec = io.read_spectrum(path)
    np.testing.assert_allclose(spec.wave, 10 ** (np.log10(7000.) + 1e-5 * np.arange(n)))
    path2 = _image(tmp_path / 'j.fits', {'CRVAL1': 7000., 'CDELT1': 0.5, 'CTYPE1': 'WAVE-LOG'})
    spec2 = io.read_spectrum(path2)
    np.testing.assert_allclose(spec2.wave, 7000. * np.exp(0.5 * np.arange(n) / 7000.))
    assert np.all(np.diff(np.log(spec2.wave)) > 0)


@pytest.mark.parametrize('nrow', [2, 3])
@pytest.mark.parametrize('transpose', [False, True])
def test_spextool_array_microns(tmp_path, nrow, transpose):
    rows = [WAVE / 1e4, FLUX, IVAR * 0 + 0.05][:nrow]
    data = np.array(rows)
    path = _image(tmp_path / 'sp.fits', {'XUNITS': 'um', 'YUNITS': 'erg', 'AIRORVAC': 'vac'},
                  data.T if transpose else data)
    spec = io.read_spectrum(path)
    np.testing.assert_allclose(spec.wave, WAVE)
    if nrow == 3:
        np.testing.assert_allclose(spec.sigma, 0.05)
    else:
        assert np.isnan(spec.sigma).all()


def test_binary_table_case_insensitive(tmp_path):
    cols = [fits.Column(name='Wavelength', format='D', unit='nm', array=WAVE / 10.),
            fits.Column(name='FLAM', format='D', array=FLUX),
            fits.Column(name='Sigma', format='D', array=IVAR * 0 + 0.1)]
    hdr = fits.Header({'WAVE_MED': 'VACUUM'})
    tab = fits.BinTableHDU.from_columns(cols, header=hdr)
    fits.HDUList([fits.PrimaryHDU(), tab]).writeto(tmp_path / 't.fits')
    spec = io.read_spectrum(tmp_path / 't.fits')
    np.testing.assert_allclose(spec.wave, WAVE)
    np.testing.assert_allclose(spec.sigma, 0.1)
    assert spec.meta['reader'] == 'fits_generic'


def test_table_ivar_and_columns_override(tmp_path):
    cols = [fits.Column(name='lam_obs', format='D', array=WAVE), fits.Column(name='f', format='D', array=FLUX),
            fits.Column(name='iv', format='D', array=IVAR)]
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)]).writeto(tmp_path / 't.fits')
    with pytest.raises(ValueError):
        io.read_spectrum(tmp_path / 't.fits', medium='vacuum')
    cmap = {'wave': 'lam_obs', 'flux': 'f', 'ivar': 'iv'}
    spec = io.read_spectrum(tmp_path / 't.fits', medium='vacuum', columns=cmap)
    np.testing.assert_allclose(spec.sigma, 0.05)


def test_cleaning(tmp_path):
    wave = np.array([5., 3., 4., 4., np.nan, 6., 7.]) * 1e3
    flux = np.array([1., 2., 3., 9., 4., np.nan, 6.])
    sig = np.array([.1, .2, .3, .9, .4, .5, .6])
    path = tmp_path / 'm.txt'
    np.savetxt(path, np.c_[wave, flux, sig], header='AIRORVAC = vac\nwave flux err')
    spec = io.read_spectrum(path)
    np.testing.assert_array_equal(spec.wave, [3000., 4000., 5000., 7000.])
    np.testing.assert_array_equal(spec.flux, [2., 3., 1., 6.])  # first duplicate kept
    np.testing.assert_allclose(spec.sigma, [.2, .3, .1, .6])


def test_ascii_variants(tmp_path):
    # comma-separated with header row and micron unit in column name
    body = '\n'.join(f'{w/1e4},{f},0.1' for w, f in zip(WAVE, FLUX, strict=True))
    (tmp_path / 'a.csv').write_text('wave_um,flux,err\n' + body)
    with pytest.raises(ValueError, match='air or vacuum'):
        io.read_spectrum(tmp_path / 'a.csv')
    spec = io.read_spectrum(tmp_path / 'a.csv', medium='vacuum')
    np.testing.assert_allclose(spec.wave, WAVE)
    np.testing.assert_allclose(spec.sigma, 0.1)
    # tab separated, two columns, comments with key = value and medium hint
    lines = ['# OBJECT = TestObj', '# wavelength in Angstrom', '# medium: air', '# MJD = 58000.5', '# EXPTIME = 100',
             '# RESOLUTION = 3000'] + [f'{w}\t{f}' for w, f in zip(WAVE, FLUX, strict=True)]
    (tmp_path / 'b.tsv').write_text('\n'.join(lines))
    spec = io.read_spectrum(tmp_path / 'b.tsv')
    assert spec.meta['medium_in'] == 'air' and spec.meta['object'] == 'TestObj'
    assert spec.resolution == 3000.
    assert spec.meta['mjd_mid'] == pytest.approx(58000.5 + 50. / 86400.)
    assert np.isnan(spec.sigma).all()
    np.testing.assert_allclose(spec.wave, air_to_vac(WAVE), rtol=1e-12)
    # a comment word alone is not enough to infer the medium
    body = '\n'.join(f'{w} {f}' for w, f in zip(WAVE, FLUX, strict=True))
    (tmp_path / 'd.txt').write_text('# spectrum in vacuum\n' + body)
    with pytest.raises(ValueError, match='air or vacuum'):
        io.read_spectrum(tmp_path / 'd.txt')
    # ivar column by name, nm units
    (tmp_path / 'c.dat').write_text('# wave[nm] flux ivar\n# medium = vacuum\n' +
                                    '\n'.join(f'{w/10} {f} 100' for w, f in zip(WAVE, FLUX, strict=True)))
    spec = io.read_spectrum(tmp_path / 'c.dat')
    np.testing.assert_allclose(spec.wave, WAVE)
    np.testing.assert_allclose(spec.sigma, 0.1)


def test_resolution_header_and_override(tmp_path):
    path = _spec1d(tmp_path / 's.fits', header={'SPECRES': 2500.})
    assert io.read_spectrum(path).resolution == 2500.
    assert io.read_spectrum(path, resolution=4000.).resolution == 4000.
    with pytest.raises(ValueError):
        io.read_spectrum(path, resolution=-1.)


def test_mjd_mid_keywords(tmp_path):
    path = _spec1d(tmp_path / 's.fits', header={'MJD_MID': 55555.5})
    assert io.read_spectrum(path).meta['mjd_mid'] == 55555.5
    path = _spec1d(tmp_path / 't.fits', header={'MJD': None, 'DATE-OBS': '2015-08-04T00:32:33', 'EXPTIME': 0.})
    meta = io.read_spectrum(path).meta
    assert meta['mjd_mid'] == pytest.approx(57238.0226042, abs=1e-6) and 'DATE-OBS' in meta['mjd_source']


def test_sexagesimal_coordinates_and_airmass(tmp_path):
    path = _spec1d(tmp_path / 's.fits', header={'RA': '17:45:43.08', 'DEC': '-16:38:09.3', 'AIRMASS': None,
                                                 'AMSTART': 1.2, 'AMEND': 1.4, 'OBSERVAT': 'LCO'})
    m = io.read_spectrum(path).meta
    assert m['ra'] == pytest.approx(266.4295, abs=1e-4) and m['dec'] == pytest.approx(-16.6359, abs=1e-4)
    assert m['airmass'] == pytest.approx(1.3) and m['site'] == 'LCO' and m['telescope'] == 'GTC'


def test_bad_inputs(tmp_path):
    with pytest.raises(FileNotFoundError):
        io.read_spectrum(tmp_path / 'nope.fits')
    (tmp_path / 'junk.txt').write_text('hello world\nthis is not a spectrum\n')
    with pytest.raises(ValueError, match='Could not read'):
        io.read_spectrum(tmp_path / 'junk.txt', medium='vacuum')
    with pytest.raises(ValueError, match="medium must be"):
        io.read_spectrum(tmp_path / 'junk.txt', medium='mud')


def test_unparseable_header_values_warn(caplog):
    meta = io._meta_from_header({'RA': 'north', 'DEC': '95', 'DATE-OBS': 'last tuesday'})
    assert meta['ra'] is None and meta['dec'] is None and meta['mjd_mid'] is None
    for text in ("unparseable RA 'north'", "out-of-range Dec '95'", "unparseable DATE-OBS 'last tuesday'"):
        assert text in caplog.text


def test_ascii_rows_with_wrong_column_count_warn(tmp_path, caplog):
    (tmp_path / 'a.txt').write_text('5000 1 0.1\n5001 1 0.1\n5002 1\n5003 1 0.1\n')
    assert len(io.read_spectrum(tmp_path / 'a.txt', medium='vacuum').wave) == 3
    assert 'dropped 1 row' in caplog.text


def test_specutils_fallback(tmp_path):
    """A FITS file the built-in readers do not recognise is handed to specutils (which may also refuse it)"""
    hdu = fits.PrimaryHDU(np.zeros((5, 5, 5)))
    hdu.writeto(tmp_path / 'cube.fits')
    with pytest.raises(ValueError, match='specutils'):
        io.read_spectrum(tmp_path / 'cube.fits', medium='vacuum')


def _multi_spec1d(path: Path, snrs: list[float], names: list[str], objtypes: list[str], target: str = 'My Star',
                  maskdef: list[str] | None = None) -> Path:
    """A PypeIt spec1d with one object table per S/N (flux 1, ivar = S/N²)"""
    prim = fits.PrimaryHDU()
    prim.header.update({'TARGET': target, 'TELESCOP': 'GTC'})
    hdus = [prim]
    for k, (snr, name, ot) in enumerate(zip(snrs, names, objtypes, strict=True)):
        cols = [fits.Column(name=n, format='D', array=a) for n, a in (
            ('OPT_WAVE', WAVE), ('OPT_FLAM', np.ones_like(WAVE) * (k + 1)),
            ('OPT_FLAM_IVAR', np.full_like(WAVE, (snr / (k + 1)) ** 2)))]
        tab = fits.BinTableHDU.from_columns(cols, name=name)
        tab.header.update({'NAME': name, 'OBJTYPE': ot})
        if maskdef:
            tab.header['MASKDEF_OBJNAME'] = maskdef[k]
        hdus.append(tab)
    fits.HDUList(hdus).writeto(path)
    return path


def test_pypeit_multi_object_picks_highest_snr(tmp_path, caplog):
    path = _multi_spec1d(tmp_path / 'm.fits', [17., 86.], ['SPAT0168-SLIT0457-DET02', 'SPAT0240-SLIT0457-DET02'],
                         ['science', 'science'])
    caplog.set_level(logging.INFO, logger='rvfitter')
    spec = io.read_spectrum(path)
    assert spec.meta['hdu'] == 2 and spec.meta['extname'] == 'SPAT0240-SLIT0457-DET02' and spec.meta['n_objects'] == 2
    assert 'highest-S/N science object' in caplog.text and 'HDU 1 SPAT0168' in caplog.text
    assert io.read_spectrum(path, hdu=1).meta['hdu'] == 1  # input.hdu overrides


def test_pypeit_multi_object_prefers_science_and_warns_when_close(tmp_path, caplog):
    path = _multi_spec1d(tmp_path / 'm.fits', [200., 120., 100.], ['A', 'B', 'C'], ['standard', 'science', 'science'])
    caplog.set_level(logging.INFO, logger='rvfitter')
    spec = io.read_spectrum(path)
    assert spec.meta['hdu'] == 2  # the brightest table is not a science object
    assert 'less than twice as bright' in caplog.text


def test_pypeit_multi_object_matches_target_name(tmp_path):
    path = _multi_spec1d(tmp_path / 'm.fits', [100., 10.], ['SPAT0100', 'SPAT0200'], ['science', 'science'],
                         target='J1745-1640', maskdef=['other star', 'J1745-1640'])
    assert io.read_spectrum(path).meta['hdu'] == 2  # the name wins over S/N


@pytest.mark.data
@pytest.mark.skipif(not TESTDATA, reason='RVFITTER_TESTDATA not set')
class TestLocalData:
    base = Path(TESTDATA or '.') / 'pypeit/R2500I/GTC54-15A0/OB0055'

    def test_spec1d_target_is_the_bright_trace(self):
        """J1745's spec1d holds SPAT0168 (S/N 17) first and the target SPAT0240 (S/N 86) second"""
        path = next((self.base / 'Science').glob('spec1d_*DENIS*.fits'))
        spec = io.read_spectrum(path)
        assert spec.meta['hdu'] == 2 and spec.meta['extname'].startswith('SPAT0240')
        assert np.nanmedian(spec.flux / spec.sigma) > 50.
        assert io.read_spectrum(path, hdu=1).meta['extname'].startswith('SPAT0168')

    def test_tellcorr_empty_header(self):
        path = self.base / 'Science/DENISJ174534.6-164053_tellcorr.fits'
        # Decision: wave/flux/ivar tables are PypeIt coadd/tellcorr products and are vacuum by default
        spec = io.read_spectrum(path)
        assert spec.meta['medium_in'] == 'vacuum' and spec.meta['medium_source'] == 'default:pypeit_coadd'
        assert len(spec.wave) > 1000 and np.all(np.diff(spec.wave) > 0)
        assert 7000 < spec.wave[0] < 8000 and 9500 < spec.wave[-1] < 11000
        assert np.isfinite(spec.sigma).any()
        air = io.read_spectrum(path, medium='air')
        assert np.all(air.wave > spec.wave)

    def test_coadd_and_tellcorr_inherit_vel_corr(self):
        """coadd1d writes no VEL_CORR: the coadd takes it from its spec1d (HISTORY), the tellcorr from the coadd"""
        spec1d = io.read_spectrum(next((self.base / 'Science').glob('spec1d_*DENIS*.fits')))
        for name in ('DENISJ174534.6-164053.fits', 'DENISJ174534.6-164053_tellcorr.fits'):
            m = io.read_spectrum(self.base / 'Science' / name).meta
            assert m['vel_corr'] == spec1d.meta['vel_corr'] and m['frame_in'] == 'heliocentric'
            assert m['raw_files'] == ['0000809229-20150803-OSIRIS-OsirisLongSlitSpectroscopy.fits']

    @pytest.mark.parametrize('sub, vtype', [('nopipecorr', None), ('yespipecorr', 'barycentric'),
                                            ('yespipecorrhelio', 'heliocentric')])
    def test_spec1d_vel_keywords(self, sub, vtype):
        files = sorted((self.base / 'sciencebk' / sub).glob('spec1d_*DENIS*.fits'))
        assert files
        spec = io.read_spectrum(files[0])
        m = spec.meta
        assert m['object'] == 'DENISJ174534.6-164053' and m['site'] == 'GTC'
        assert m['ra'] == pytest.approx(266.4295, abs=1e-3) and m['airmass'] == pytest.approx(1.8807, abs=1e-3)
        assert m['mjd_mid'] == pytest.approx(57238.0226151791 + 375. / 86400., abs=1e-8)
        assert m['frame_in'] == vtype
        if vtype is None:
            assert m['vel_corr'] is None and 'VEL_CORR' not in m['velocity_keywords']
        else:
            assert m['vel_corr'] == pytest.approx(0.99993, abs=1e-5)
        assert np.isfinite(spec.sigma).sum() > 1000


# ---- PypeIt masks and arc-line range ---------------------------------------------------------------------------
def test_pypeit_opt_mask_drops_masked_pixels(tmp_path):
    path = _spec1d(tmp_path / 's.fits')
    bad = np.zeros(len(WAVE), bool)
    bad[[10, 11, 300]] = True
    with fits.open(path, mode='update') as h:
        t = h[1].data
        cols = [fits.Column(name=n, format='D', array=t[n]) for n in t.columns.names]
        cols += [fits.Column(name='OPT_MASK', format='L', array=~bad),
                 fits.Column(name='BOX_MASK', format='L', array=np.ones(len(WAVE), bool))]
        t['OPT_FLAM'][bad] = -2.4e4  # a wild flux with a finite ivar, as PypeIt leaves it
        new = fits.BinTableHDU.from_columns(cols)
        new.data['OPT_FLAM'][:] = t['OPT_FLAM']
        h[1] = new
    spec = io.read_spectrum(path)
    assert len(spec.wave) == len(WAVE) - 3
    assert not np.any(np.isin(spec.wave, WAVE[bad])) and spec.flux.min() > 0
    # box extraction uses BOX_MASK, which is all good here
    with fits.open(path, mode='update') as h:
        h[1].data['OPT_WAVE'][:] = 0.
    assert len(io.read_spectrum(path).wave) == len(WAVE)


def _wvcalib(path: Path, waves=(7500., 8000., 9000.), spat_id=0, extra=None) -> Path:
    exts = [fits.PrimaryHDU()]
    for sid, w in [(spat_id, waves), *(extra or [])]:
        col = fits.Column(name='wave_fit', format=f'{len(w)}D', array=np.array([w]))
        exts.append(fits.BinTableHDU.from_columns([col], name=f'SPAT_ID-{sid}_WAVEFIT'))
        exts.append(fits.BinTableHDU.from_columns([fits.Column(name='xval', format='D', array=np.zeros(1))],
                                                  name=f'SPAT_ID-{sid}_PYPEITFIT'))  # ignored
    fits.HDUList(exts).writeto(path)
    return path


def test_arc_range_from_calibrations_dir(tmp_path):
    (tmp_path / 'Science').mkdir()
    (tmp_path / 'Calibrations').mkdir()
    _wvcalib(tmp_path / 'Calibrations' / 'WaveCalib_A_0_DET01.fits')
    spec = io.read_spectrum(_spec1d(tmp_path / 'Science' / 's.fits'))
    assert spec.meta['arc_range'] == (7500., 9000.)
    assert spec.meta['arc_file'].endswith('WaveCalib_A_0_DET01.fits')


def test_arc_range_absent_without_calibration(tmp_path):
    assert 'arc_range' not in io.read_spectrum(_spec1d(tmp_path / 's.fits')).meta


def test_arc_range_same_directory_slit_match_and_air(tmp_path):
    _wvcalib(tmp_path / 'wvcalib.fits', waves=(7000., 7100.), spat_id=168, extra=[(240, (7600., 9400.))])
    path = _spec1d(tmp_path / 's.fits')
    with fits.open(path, mode='update') as h:
        h[1].name = 'SPAT0240-SLIT0457-DET02'
    assert io.read_spectrum(path).meta['arc_range'] == (7600., 9400.)  # the slit's own lines only
    # PypeIt arc solutions are vacuum whatever the spectrum's medium, so they are never converted
    assert io.read_spectrum(path, medium='air').meta['arc_range'] == (7600., 9400.)


@pytest.mark.data
@pytest.mark.skipif(not TESTDATA, reason='RVFITTER_TESTDATA not set')
def test_j1745_arc_range_and_mask():
    base = Path(TESTDATA) / 'pypeit/R2500I/GTC54-15A0/OB0055'
    path = next((base / 'Science').glob('spec1d_*DENIS*.fits'))
    spec = io.read_spectrum(path)
    lo, hi = spec.meta['arc_range']
    assert lo == pytest.approx(7437.416, abs=1e-3) and hi == pytest.approx(9925.919, abs=1e-3)
    assert spec.meta['arc_file'].endswith('OB0055/wvcalib.fits')
    assert spec.flux.min() > -100.  # HDU 2's OPT_MASK removes the pixel at -7e7 (flux/sigma -24745)
    nopipe = next((base / 'sciencebk/nopipecorr').glob('spec1d_*DENIS*.fits'))
    assert io.read_spectrum(nopipe).meta['arc_range'] == (lo, hi)  # found three levels up
    tell = io.read_spectrum(base / 'Science/DENISJ174534.6-164053_tellcorr.fits')
    assert tell.meta['arc_range'] == (lo, hi)
    assert tell.meta['wave_rms'] == pytest.approx(0.0714, abs=1e-3)  # arc-fit residual RMS [Å], ~2.5 km/s


def _spextool(path: Path, data: np.ndarray, header: dict) -> Path:
    prim = fits.PrimaryHDU(data)
    prim.header.update({'NORDERS': data.shape[0] if data.ndim == 3 else 1, 'XUNITS': 'um', 'WAVETYPE': 'Vacuum',
                        'RP': 2000, 'SLTW_ARC': 0.5, 'OBJECT': 'X', **header})
    prim.writeto(path)
    return path


def test_spextool_single_and_multi_order(tmp_path):
    """Spextool 4xN and orders x 4 x N images: µm -> Å, vacuum, R, slit, TCS coordinates, average time, site"""
    from rvfitter import barycentric
    um = WAVE / 1e4
    one = np.vstack([um, FLUX, np.full_like(um, 0.05), np.zeros_like(um)])
    spec = io.read_spectrum(_spextool(tmp_path / 'sxd.fits', one, {
        'TELESCOP': 'NASA IRTF', 'TCS_RA': ' 05:08:55.40', 'TCS_DEC': ' 33:19:08.2', 'MJD_OBS': 58912.2375949,
        'ITOT': 956.}))
    np.testing.assert_allclose(spec.wave, WAVE)
    assert spec.resolution == 2000. and spec.meta['medium_in'] == 'vacuum' and spec.meta['reader'] == 'spextool'
    assert spec.meta['ra'] == pytest.approx(77.2308, abs=1e-4) and spec.meta['dec'] == pytest.approx(33.3189, abs=1e-4)
    assert spec.meta['mjd_mid'] == 58912.2375949 and spec.meta['slit_width_arcsec'] == 0.5
    # two overlapping orders (red first): the bluer order's pixels are kept in the overlap; ARCoIRIS: DATE + UT, CTIO
    blue, red = one[:, :150].copy(), one[:, 100:250].copy()
    red[1] *= 2.
    spec = io.read_spectrum(_spextool(tmp_path / 'xtc.fits', np.stack([red, blue]), {
        'INSTR': 'ARCoIRIS', 'RA': '05:26:50.13', 'DEC': '-50:27:23.7', 'DATE': '2018-04-04', 'UT': '01:34:45.8'}))
    np.testing.assert_allclose(spec.wave, WAVE[:250])
    np.testing.assert_allclose(spec.flux, np.concatenate([FLUX[:150], 2. * FLUX[150:250]]))
    assert spec.meta['site'] == 'ctio' and spec.meta['mjd_source'] == 'DATE+UT (average)'
    assert spec.meta['mjd_mid'] == pytest.approx(58212.065808, abs=1e-6)
    assert barycentric.correction(spec, 'auto', 'barycentric')[1] == 'computed'


@pytest.mark.data
@pytest.mark.skipif(not TESTDATA, reason='RVFITTER_TESTDATA not set')
@pytest.mark.parametrize('name, r, site', [('sxd_J0508+3319', 2000., 'NASA IRTF'),
                                           ('prism_J1143+5324', 220., 'NASA IRTF'), ('xtc_J0526-5026', 3500., 'ctio')])
def test_spextool_files(name, r, site):
    from rvfitter import barycentric
    spec = io.read_spectrum(Path(TESTDATA) / f'gemma_spectra/spectra/{name}.fits')
    assert spec.resolution == r and spec.meta['site'] == site and spec.meta['medium_source'] == 'header:WAVETYPE'
    assert 6500. < spec.wave[0] < 9000. and 24000. < spec.wave[-1] < 26000.
    assert barycentric.correction(spec, 'auto', 'barycentric')[1] == 'computed'


def test_two_row_image_with_wcs_is_flux_and_sigma_bands(tmp_path):
    """A 2-row image whose first row is not a wavelength array (Magellan MagE/MASE: flux, uncertainty) takes its
    wavelengths from the log-linear WCS; without a WCS it fails loudly rather than sorting fluxes into wavelengths"""
    n = 2000
    flux = 1. + 0.1 * np.random.default_rng(0).standard_normal(n)
    hdr = fits.Header({'CRVAL1': 3.8, 'CDELT1': 2e-5, 'CRPIX1': 1, 'DC-FLAG': 1, 'AIRORVAC': 'vac'})
    p = tmp_path / 'mage.fits'
    fits.PrimaryHDU(np.vstack([flux, np.full(n, 0.05)]), header=hdr).writeto(p)
    s = io.read_spectrum(p)
    assert s.wave[0] == pytest.approx(10 ** 3.8) and s.wave[-1] == pytest.approx(10 ** (3.8 + 2e-5 * (n - 1)))
    assert np.allclose(s.sigma, 0.05) and len(s.wave) == n
    for k in ('CRVAL1', 'CDELT1', 'DC-FLAG'):
        del hdr[k]
    q = tmp_path / 'nowcs.fits'
    fits.PrimaryHDU(np.vstack([flux, np.full(n, 0.05)]), header=hdr).writeto(q)
    with pytest.raises(ValueError, match='not a monotonic wavelength array'):
        io.read_spectrum(q)
    # an explicit wavelength row with a NaN and one swapped pair stays wavelengths even with a WCS present
    wave = np.linspace(7000., 9000., n)
    wave[100], (wave[200], wave[201]) = np.nan, (wave[201], wave[200])
    r = tmp_path / 'rows.fits'
    fits.PrimaryHDU(np.vstack([wave, flux, np.full(n, 0.05)]),
                    header=fits.Header({'CRVAL1': 3.8, 'CDELT1': 2e-5, 'AIRORVAC': 'vac'})).writeto(r)
    s = io.read_spectrum(r)
    assert 7000. <= s.wave[0] and s.wave[-1] <= 9000. and np.allclose(s.sigma, 0.05)


@pytest.mark.parametrize('header, mjd, day_only', [
    ({'DATE-OBS': '2009-01-11', 'UT-TIME': '01:02:48'}, 54842.04361, False),  # MagE
    ({'DATE-OBS': '2009-01-11'}, 54842., True),
    ({'MJD': 51602}, 51602., True),  # SDSS: the night
    ({'MJD': 57238., 'DATE-OBS': '2015-08-04T00:32:33'}, 57238.022604, False),
    ({'MJD-OBS': 55216.05069781, 'DATE-OBS': '2010-01-20'}, 55216.0506978, False),
    ({'MJD-OBS': 55216., 'EXPTIME': 864.}, 55216.005, False)])  # began at exactly 0 h UT
def test_date_without_time_of_day(header, mjd, day_only):
    meta = io._meta_from_header(header)
    assert meta['mjd_mid'] == pytest.approx(mjd, abs=1e-5) and meta['mjd_day_only'] is day_only
