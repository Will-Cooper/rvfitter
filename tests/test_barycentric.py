"""Tests for rvfitter.barycentric"""
import glob
import logging
import os

import numpy as np
import pytest
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time

from rvfitter.barycentric import (
    SITES,
    apply,
    correction,
    lookup_site,
    settle_airmass,
    settle_shift,
    unknown_shift,
    vel_corr_to_kms,
)
from rvfitter.constants import C_KMS
from rvfitter.types import Spectrum


def _spec(**meta):
    wave = np.linspace(7000., 9000., 50)
    return Spectrum(wave, np.ones(50), np.ones(50), 2500., meta, 'test')


FULL = dict(ra=10.6847083, dec=41.26875, mjd_mid=57798.0, site='Keck')


def test_astropy_documented_example():
    # astropy docs: M31, Keck, 2017-02-14 -> -22.359784554780255 km/s (doc value uses the of_site Keck, SIMBAD M31)
    kms, src = correction(_spec(**FULL), 'auto')
    assert src == 'computed'
    loc = EarthLocation.from_geodetic(-155.47833, 19.82833, 4160.)
    ref = SkyCoord(10.6847083, 41.26875, unit='deg').radial_velocity_correction(
        obstime=Time('2017-02-14'), location=loc).to('km/s').value
    assert abs(ref - -22.359784554780255) < 1e-3  # our environment reproduces the documented value to 1 m/s
    assert abs(kms - ref) < 1e-3


def test_offline_table():
    assert len(SITES) >= 15
    for name in ('GTC', 'IRTF', 'Keck', 'Gemini-North', 'VLT', 'Magellan', 'Calar Alto', 'McDonald', 'Palomar',
                 'Kitt Peak', 'La Silla', 'SALT', 'Subaru', 'LBT', 'Gemini South'):
        assert lookup_site(name) is not None, name
    assert lookup_site('nowhere') is None


@pytest.mark.parametrize('key', ['frame_in', 'vel_type', 'VHELIO'])
def test_auto_skips_when_corrected(key):
    value = 'barycentric' if key in ('frame_in', 'vel_type') else -12.3
    assert correction(_spec(**{key: value}, **FULL), 'auto') == (0., 'header')


def test_frame_mismatch_is_noted(caplog):
    with caplog.at_level(logging.INFO):
        assert correction(_spec(frame_in='heliocentric', **FULL), 'auto', 'barycentric') == (0., 'header')
    assert any('requested' in r.message for r in caplog.records)


@pytest.mark.parametrize('key', ['BERV', 'HIERARCH ESO DRS BERV', 'QC BERV'])
def test_berv_is_fallback_only(key, caplog):
    # no coordinates: the BERV header value (RV_bary = RV_obs + BERV) is the fallback, with a WARNING
    with caplog.at_level(logging.WARNING):
        assert correction(_spec(**{key: -12.3}), 'auto') == (-12.3, 'header')
        assert correction(_spec(**{key: -12.3}), 'apply') == (-12.3, 'header')
    assert any(r.levelno == logging.WARNING and key in r.message for r in caplog.records)
    # with coordinates and a site the correction is always computed, never taken from the header
    assert correction(_spec(**{key: -12.3}, **FULL), 'auto')[1] == 'computed'
    assert correction(_spec(**{key: -12.3}, **FULL), 'apply')[1] == 'computed'
    # a heliocentric request does not use a barycentric value
    assert correction(_spec(**{key: -12.3}), 'auto', 'heliocentric') == (0., 'unknown')


@pytest.mark.parametrize('key', ['BCV', 'HCV', 'HIERARCH ESO QC VRAD BARYCOR'])
def test_uncited_sign_keywords_ignored(key):
    assert correction(_spec(**{key: -12.3}), 'auto') == (0., 'unknown')


def test_site_alias_is_whole_word():
    assert lookup_site('SALT') is not None
    assert lookup_site('basalt hill') is None


def test_auto_unknown_warns_loudly(caplog):
    with caplog.at_level(logging.WARNING):
        kms, src = correction(_spec(), 'auto')
    assert (kms, src) == (0., 'unknown')
    assert any(r.levelno == logging.WARNING and 'missing' in r.message for r in caplog.records)


def test_skip_never_corrects():
    assert correction(_spec(**FULL), 'skip') == (0., 'skipped')


def test_apply_mode_errors_and_overrides(caplog):
    with pytest.raises(ValueError, match='missing'):
        correction(_spec(), 'apply')
    with caplog.at_level('WARNING'):
        kms, src = correction(_spec(), 'apply', overrides=FULL)
    assert src == 'computed' and abs(kms) > 1. and not caplog.records
    # forced computation even when the header says corrected: loud, since it may correct twice
    with caplog.at_level('WARNING'):
        kms2, src2 = correction(_spec(frame_in='barycentric', **FULL), 'apply')
    assert src2 == 'computed' and kms2 == kms and 'although the header says' in caplog.text
    # lat/lon/alt instead of a site name
    lat, lon, alt = SITES['keck']
    kms3, _ = correction(_spec(), 'apply', overrides=dict(FULL, site=None, lat=lat, lon=lon, alt=alt))
    assert abs(kms3 - kms) < 1e-6
    # the config/io override names, with and without an altitude
    kms5, _ = correction(_spec(), 'apply', overrides=dict(FULL, site=None, site_lat=lat, site_lon=lon, site_alt=alt))
    assert abs(kms5 - kms) < 1e-6
    kms6, _ = correction(_spec(), 'apply', overrides=dict(FULL, site='Nowhere', site_lat=lat, site_lon=lon))
    assert abs(kms6 - kms) < 0.01
    kms7, _ = correction(_spec(), 'apply', overrides={**FULL, 'mjd': FULL['mjd_mid'], 'mjd_mid': None})
    assert kms7 == kms
    # sexagesimal coordinates
    kms4, _ = correction(_spec(), 'apply', overrides=dict(FULL, ra='00:42:44.33', dec='+41:16:07.5'))
    assert abs(kms4 - kms) < 0.01


def test_heliocentric_differs_from_barycentric():
    kb, _ = correction(_spec(**FULL), 'auto', 'barycentric')
    kh, _ = correction(_spec(**FULL), 'auto', 'heliocentric')
    assert 0. < abs(kb - kh) < 0.02


def test_vel_corr_factor_roundtrip():
    beta = -21.0 / C_KMS
    factor = np.sqrt((1 + beta) / (1 - beta))
    assert abs(vel_corr_to_kms(factor) - -21.0) < 1e-9


def test_sign_convention():
    # Observed line at RV_obs = 30 km/s, observer moving at v_corr = -21 km/s => RV_bary = RV_obs + v_corr = 9 km/s
    rest, rv_obs, v_corr = 8000., 30., -21.
    wave = np.linspace(7990., 8010., 4001)
    flux = 1. - 0.5 * np.exp(-0.5 * ((wave - rest * np.sqrt((1 + rv_obs / C_KMS) / (1 - rv_obs / C_KMS))) / 0.3) ** 2)
    spec = Spectrum(wave, flux, np.full_like(wave, 0.01), 5000., {}, 'x')
    new = apply(spec, v_corr)
    depth = 1. - new.flux
    core = np.sum(new.wave * depth) / np.sum(depth)
    rv_new = C_KMS * (core ** 2 - rest ** 2) / (core ** 2 + rest ** 2)
    assert abs(rv_new - (rv_obs + v_corr)) < 0.01
    assert np.array_equal(new.flux, spec.flux)
    assert apply(spec, 0.).wave.tolist() == spec.wave.tolist()


# ---------------------------------------------------------------- data test
DATA = os.environ.get('RVFITTER_TESTDATA')


@pytest.mark.data
@pytest.mark.skipif(DATA is None, reason='RVFITTER_TESTDATA not set')
def test_j1745_matches_pypeit():
    """
    PypeIt writes VEL_CORR = sqrt((1+v/c)/(1-v/c)) = 0.99992993... => v = -21.01 km/s (heliocentric), i.e. kms to
    add is NEGATIVE (RV_helio = RV_obs - 21 km/s) for this target and date.
    PypeIt's header has LON-OBS = +17.877 (GTC lies at 17.89 deg WEST), so PypeIt used a wrong longitude; to
    reproduce its value we therefore pass its lat/lon/alt keys verbatim (the barycentric file matches to <1 m/s).
    """
    from astropy.io import fits
    base = os.path.join(DATA, 'pypeit/R2500I/GTC54-15A0/OB0055/sciencebk')
    pat = 'spec1d_*DENIS*.fits'
    path = glob.glob(os.path.join(base, 'nopipecorr', pat))[0]
    with fits.open(path) as hdul:
        h = hdul[0].header
        meta = dict(ra=h['RA'], dec=h['DEC'], mjd_mid=h['MJD'] + h['EXPTIME'] / 2. / 86400.,
                    lat=h['LAT-OBS'], lon=h['LON-OBS'], alt=h['ALT-OBS'])
        assert 'VEL_TYPE' not in h
    spec = _spec(**meta)
    for sub, frame, tol in (('yespipecorr', 'barycentric', 2e-3), ('yespipecorrhelio', 'heliocentric', 0.03)):
        with fits.open(glob.glob(os.path.join(base, sub, pat))[0]) as hdul:
            expected = vel_corr_to_kms(hdul[1].header['VEL_CORR'])
        kms, src = correction(spec, 'auto', frame)
        assert src == 'computed'
        assert abs(kms - expected) < tol, (frame, kms, expected)
    assert abs(vel_corr_to_kms(0.9999299355651026) - -21.0055) < 1e-3
    # with a correct (west) longitude from the built-in table the answer moves by ~0.15 km/s
    kms_site, _ = correction(_spec(**{k: v for k, v in meta.items() if k not in ('lat', 'lon', 'alt')}, site='GTC'),
                             'auto', 'heliocentric')
    assert 0.1 < abs(kms_site - expected) < 0.2
    # the headers of PypeIt-corrected files are recognised
    with fits.open(glob.glob(os.path.join(base, 'yespipecorrhelio', pat))[0]) as hdul:
        corrected = _spec(vel_type=hdul[1].header['VEL_TYPE'], **meta)
    assert correction(corrected, 'auto') == (0., 'header')


def test_coadd_without_spec1d_frame_message(tmp_path, caplog):
    """A PypeIt tellcorr file without its spec1d: the frame is unknown (PypeIt default heliocentric), not 'observed';
    the airmass default names what it is used for"""
    from astropy.io import fits

    from rvfitter import io, regions
    cols = [fits.Column(name=n, format='D', array=a) for n, a in (('wave', np.linspace(7000., 9000., 50)),
                                                                  ('flux', np.ones(50)), ('ivar', np.ones(50)))]
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)]).writeto(tmp_path / 'X_tellcorr.fits')
    spec = io.read_spectrum(tmp_path / 'X_tellcorr.fits')
    assert 'probably heliocentric' in spec.meta['frame_note']
    caplog.clear()
    caplog.set_level(logging.INFO)
    assert correction(spec, 'auto') == (0., 'unknown')
    assert 'probably heliocentric' in caplog.text and 'observed' not in caplog.text
    assert regions.meta_airmass(spec.meta, 1., 'the telluric band depths') == 1.
    assert 'the telluric band depths assume airmass 1.0' in caplog.text


def test_status_corrected_names_the_keyword_and_frame():
    from rvfitter.barycentric import status
    st = status(_spec(frame_in='heliocentric', frame_source='header:VEL_TYPE', **FULL))
    assert (st.state, st.kms, st.frame) == ('corrected', 0., 'heliocentric')
    assert st.text == 'Already heliocentric (VEL_TYPE): no correction applied'


def test_status_computable_gives_the_value():
    from rvfitter.barycentric import status
    st = status(_spec(**FULL))
    assert st.state == 'computed' and st.kms == pytest.approx(correction(_spec(**FULL))[0])
    assert st.text == f"Not corrected: rvfitter applies {st.kms:+.1f} km/s (RA/Dec, time, site)".replace('-', '−')


def test_status_unknown_bound_from_the_ecliptic_latitude():
    from rvfitter.barycentric import EARTH_ORBIT_KMS, status
    st = status(_spec(ra=FULL['ra'], dec=FULL['dec']))  # no time or site: cannot compute
    beta = SkyCoord(FULL['ra'], FULL['dec'], unit='deg').barycentricmeanecliptic.lat.radian
    assert st.state == 'unknown' and st.bound_kms == pytest.approx(EARTH_ORBIT_KMS * np.cos(beta))
    assert 0. < st.bound_kms < EARTH_ORBIT_KMS
    assert 'mjd_mid' in st.detail and f'±{st.bound_kms:.1f} km/s' in st.text and 'choose before measuring' in st.text
    assert status(_spec()).bound_kms == 30.  # no coordinates
    assert status(_spec(), 'skip').state == 'skip'


def test_auto_unknown_logs_the_bound(caplog):
    with caplog.at_level(logging.WARNING):
        assert correction(_spec(ra=FULL['ra'], dec=FULL['dec']), 'auto') == (0., 'unknown')
    assert 'VELOCITY FRAME UNKNOWN for test' in caplog.text and 'frame_unknown' in caplog.text


def _zenith_spec(airmass, dec_offset=0.):
    """McDonald at MJD 57000.3, the star on the meridian at Dec = latitude + dec_offset (zenith when 0)"""
    lat, lon, _ = SITES['mcdonald']
    lst = Time(57000.3, format='mjd', scale='utc').sidereal_time('apparent', longitude=lon).deg
    return _spec(ra=lst, dec=lat + dec_offset, mjd_mid=57000.3, site='mcdonald', airmass=airmass)


@pytest.mark.parametrize('airmass', [-1., None])
def test_airmass_computed_when_missing_or_placeholder(airmass, caplog):
    caplog.set_level(logging.INFO)
    out = settle_airmass(_zenith_spec(airmass), None, 'X')
    assert out.meta['airmass_source'] == 'computed' and abs(out.meta['airmass'] - 1.) < 1e-3
    assert any('computed from RA/Dec' in r.message for r in caplog.records)
    tilted = settle_airmass(_zenith_spec(airmass, dec_offset=-30.), None, 'X')  # 30 deg from the zenith
    assert abs(tilted.meta['airmass'] - 1. / np.cos(np.radians(30.))) < 2e-3


def test_valid_header_airmass_or_incomplete_inputs_unchanged():
    spec = _zenith_spec(1.4)
    assert settle_airmass(spec, None, 'X') is spec
    bare = _spec(airmass=-1.)  # no RA/Dec, time or site
    assert settle_airmass(bare, None, 'X') is bare
    for bad in ('n/a', float('nan')):  # malformed: left for regions.meta_airmass to raise
        spec = _zenith_spec(bad)
        assert settle_airmass(spec, None, 'X') is spec


def test_airmass_from_overrides_and_below_horizon_raises():
    spec = _zenith_spec(-1.)
    no_coord = _spec(**{k: v for k, v in spec.meta.items() if k not in ('ra', 'dec')})
    out = settle_airmass(no_coord, dict(ra=spec.meta['ra'], dec=spec.meta['dec']), 'X')
    assert abs(out.meta['airmass'] - 1.) < 1e-3
    with pytest.raises(ValueError, match='below the horizon'):
        settle_airmass(_zenith_spec(-1., dec_offset=-100.), None, 'X')


CORRECTED = dict(FULL, frame_in='heliocentric')


@pytest.mark.parametrize('meta, mode, known', [
    (CORRECTED, 'auto', True),
    (CORRECTED, 'skip', True),
    (FULL, 'skip', True),  # skip: a pipeline corrected them without recording it
    (dict(CORRECTED, site=None), 'auto', False),
    (dict(CORRECTED, mjd_day_only=True), 'skip', False)])
def test_shift_already_in_the_wavelengths(meta, mode, known):
    spec = settle_shift(_spec(**meta), mode, 'heliocentric', None, 'X')
    if known:
        expected = correction(_spec(**FULL), 'apply', 'heliocentric')[0]
        assert spec.meta['vel_corr_kms'] == pytest.approx(expected) and abs(expected) > 20.
        assert unknown_shift(spec.meta) == ''
    else:
        assert spec.meta.get('vel_corr_kms') is None
        assert ('site' if meta['site'] is None else 'no time') in unknown_shift(spec.meta)


def test_no_shift_where_none_was_applied():
    raw = _spec(**FULL)
    assert settle_shift(raw, 'auto', 'barycentric', None, 'X') is raw and unknown_shift(raw.meta) == ''
    said_uncorrected = settle_shift(_spec(**CORRECTED), 'apply', 'barycentric', None, 'X')
    assert said_uncorrected.meta['vel_corr_kms'] == 0.
    recorded = _spec(**CORRECTED, vel_corr=1.00005)
    assert settle_shift(recorded, 'auto', 'barycentric', None, 'X') is recorded
    assert 'does not record' in unknown_shift(CORRECTED)  # never settled


def test_a_date_without_a_time_is_no_time():
    day = dict(FULL, mjd_day_only=True)
    with pytest.raises(ValueError, match='no time'):
        correction(_spec(**day), 'apply')
    assert settle_airmass(_spec(**day), None, 'X').meta.get('airmass') is None
    kms, _ = correction(_spec(**day), 'apply', overrides={'mjd_mid': FULL['mjd_mid']})
    assert kms == correction(_spec(**FULL), 'apply')[0]
