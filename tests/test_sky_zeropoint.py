"""Tests of the OH sky-line wavelength zero point, its measurement (never applied) and the io sky column."""
import logging
from dataclasses import replace

import numpy as np
import pytest

from rvfitter import broadening, config, io
from rvfitter.calibration import sky_zeropoint as Z
from rvfitter.calibration import wavelength_correction as wcorr
from rvfitter.types import Spectrum


def _dv_true(w):
    return 15. + 12. * (w - 8400.) / 1000.  # km/s: offset plus a linear trend


def _sky_spectrum(dv_func=_dv_true, fwhm=5.5, snr=200., frame_kms=0., rng=None):
    """A spectrum whose sky lines appear at λ_true × D(Δv(λ)) (and × D(frame_kms) if a correction was applied)"""
    rng = rng or np.random.default_rng(0)
    wave_obs = broadening.log_wave_grid(7300., 10100., 299792.458 / 1600. / 2.5)
    wave_true = wave_obs / broadening.doppler_factor(dv_func(wave_obs))
    sky = Z.model_sky(wave_true, fwhm) * 100. + 5.
    sky = sky + rng.normal(0., 1., len(sky)) * np.sqrt(sky) * 100. / snr / 10.
    meta = {}
    if frame_kms:
        f = broadening.doppler_factor(frame_kms)
        wave_obs = wave_obs * f
        meta = {'vel_corr': f, 'vel_corr_kms': frame_kms, 'frame_in': 'heliocentric'}
    return Spectrum(wave_obs, np.ones_like(wave_obs), np.full_like(wave_obs, 0.01), 1600., meta, 'synthetic', sky)


def test_oh_list_is_vacuum_and_cited():
    w, a = Z.oh_lines()
    assert len(w) > 150 and w.min() < 6500 and w.max() > 10500 and a.max() == 1.
    from importlib import resources
    text = resources.files('rvfitter').joinpath('data', 'oh_sky_vacuum.csv').read_text()
    assert 'Rousselot' in text and 'BSD' in text
    assert resources.files('rvfitter').joinpath('data', 'PYPEIT_LICENSE.txt').is_file()


@pytest.mark.parametrize('frame_kms', [0., -21.])
def test_recovers_zero_point_curve(frame_kms):
    spec = _sky_spectrum(frame_kms=frame_kms)
    zp = Z.measure(spec)
    assert zp is not None and zp.n_used >= 3
    assert abs(zp.fwhm - 5.5) < 0.6
    for lam in np.linspace(*zp.main_span, 5):
        err = float(zp.dv_err(lam))
        assert abs(float(zp.dv(lam)) - _dv_true(lam)) < 3. * err, (lam, float(zp.dv(lam)), _dv_true(lam), err)
    # the strong telluric bands are cut out before segmenting: no segment overlaps O2 A or the 9300 Å H2O band
    from rvfitter.features import features
    tell = [(f.wmin, f.wmax) for f in features() if f.kind == 'telluric' and f.depth >= 0.3]
    assert not any(s['wmin'] < b and s['wmax'] > a for s in zp.segments for a, b in tell)
    assert len(set(zp.node_span)) >= 2


def test_curve_is_local_per_span():
    from rvfitter.calibration.sky_zeropoint import _curve
    nw, nd, ne, ns = [7500., 7800., 8000., 8200.], [-100., 10., 12., 14.], [1., 1., 1., 1.], [0, 1, 1, 1]
    bounds = {0: (7400., 7600.), 1: (7700., 8300.)}
    dv, err = _curve([7750., 7710., 7650., 7550., 8250.], nw, nd, ne, ns, 0.1, bounds)
    assert dv[0] == 10. and dv[1] == 10.  # held at span 1's first node out to its boundary: not bridged
    assert dv[2] == pytest.approx(-45.)  # inside the unmeasured gap: a ramp keeps the curve continuous
    assert dv[3] == -100. and dv[4] == 14.
    assert err[1] > err[0] > 1.  # grows with the distance from the nearest node


def test_curve_error_is_the_best_constraining_node():
    from rvfitter.calibration.sky_zeropoint import _curve
    nw, ne = [7300., 8200., 9000.], [40., 3., 1.]  # a weak band (±40 km/s) next to well-measured ones
    _, err = _curve([7300., 7700., 8200., 8600., 9000., 9500.], nw, [0., 0., 0.], ne, [0, 0, 0], 0.004)
    assert err[0] == pytest.approx(np.hypot(3., 0.004 * 900.))  # the weak node is itself better known from 8200 Å
    assert err[1] == pytest.approx(np.hypot(3., 0.004 * 500.))  # not the 24 km/s a linear interpolation gives
    assert err[2] == 3.
    assert err[3] == pytest.approx(np.hypot(1., 0.004 * 400.))  # the 9000 Å node says more than the nearer ±3
    assert err[4] == 1. and err[5] == pytest.approx(np.hypot(1., 0.004 * 500.))
    # between equally good nodes the interpolated error stands: no drift is added inside the measured range
    assert _curve([8000.], [7500., 8500.], [0., 0.], [1., 1.], [0, 0], 0.004)[1][0] == 1.


def test_no_sky_returns_none():
    spec = _sky_spectrum()
    assert Z.measure(Spectrum(spec.wave, spec.flux, spec.sigma)) is None


def test_measure_never_changes_the_spectrum(caplog):
    caplog.set_level(logging.INFO, logger='rvfitter')
    raw = _sky_spectrum()
    out, info = wcorr.measure(raw, raw, config.Config(), 'X')
    np.testing.assert_array_equal(out.wave, raw.wave)
    np.testing.assert_array_equal(out.flux, raw.flux)
    assert abs(info['zp_sky_kms'] - np.mean(_dv_true(np.linspace(7900., 8800.)))) < 4.
    assert 'sky_zeropoint' in out.meta and 'wavelength_correction' not in out.meta
    assert np.isnan(info['zp_star_sky']) and not {'mode', 'applied', 'sky_tests'} & set(info)
    assert 'rvfitter does not change wavelengths and that offset is not in the errors' in caplog.text
    from rvfitter import systematics
    # a measured offset's value is never an error: only the curve's uncertainty is counted
    assert systematics.wavelength_zero_point(out) == pytest.approx(info['zp_sky_err'])
    assert systematics.wavelength_zero_point(out) < abs(info['zp_sky_kms'])
    nosky = Spectrum(raw.wave, raw.flux, raw.sigma, raw.resolution, {}, 'x')
    _, info_n = wcorr.measure(nosky, nosky, config.Config(), 'X')
    assert info_n['zp_flags'] & wcorr.ZP_FLAGS['no_sky'] and np.isnan(info_n['zp_sky_kms'])


def test_measure_sky_without_telluric_coverage():
    """A sky band but no telluric measurement (no telluric_source): the sky zero point is measured, the telluric
    terms are NaN and the wavelengths are untouched"""
    raw = _sky_spectrum()
    out, info = wcorr.measure(raw, raw, config.Config(), 'X')
    assert np.isfinite(info['zp_sky_kms']) and np.isfinite(info['zp_sky_err'])
    assert np.isnan(info['zp_tell_kms']) and np.isnan(info['zp_tell_err']) and np.isnan(info['zp_star_sky'])
    assert 'telluric_zeropoint' not in out.meta
    np.testing.assert_array_equal(out.wave, raw.wave)


def test_valid_range_drops_segments_beyond_the_arcs():
    raw = _sky_spectrum()
    full = Z.measure(raw)
    cut = Z.measure(raw, valid_range=(7400., 9500.))
    assert cut.n_used < full.n_used
    assert all(s['reason'].startswith('outside the calibrated range') for s in cut.segments
               if not 7400. <= s['centre'] <= 9500.)


def test_pipeline_sky_source_file(tmp_path):
    raw = _sky_spectrum()
    path = tmp_path / 'sky.csv'
    np.savetxt(path, np.c_[raw.wave, raw.flux, raw.sigma, raw.sky], delimiter=',', header='wave,flux,err,sky',
               comments='')
    read = io.read_spectrum(path, medium='vacuum')
    assert read.sky is not None and np.allclose(read.sky, raw.sky)
    cfg = config.Config()
    cfg.input.medium = 'vacuum'
    cfg.calibration.sky_source = str(path)
    nosky = Spectrum(raw.wave, raw.flux, raw.sigma, raw.resolution, {}, 'x')
    out, info = wcorr.measure(nosky, nosky, cfg, 'X')
    assert np.isfinite(info['zp_sky_kms']) and 'sky_zeropoint' in out.meta


def test_wavelength_zero_point_systematic():
    from rvfitter import systematics
    raw = _sky_spectrum()
    c = Z.measure(raw).as_dict()
    spec = replace(raw, meta={**raw.meta, 'sky_zeropoint': c})
    assert systematics.wavelength_zero_point(spec) == pytest.approx(c['zp_sky_err'])
    # at the measurements' wavelengths: the curve's own error there, with the curve-model spread
    lam = np.array([8190., 8520.])
    at = systematics.wavelength_zero_point(spec, wave=lam)
    expect = np.hypot(np.sqrt(np.mean(Z.curve_at(c, lam)[1] ** 2)), c['zp_sky_model_spread'])
    assert at == pytest.approx(expect)
    assert at < np.min(np.abs(_dv_true(lam)))  # never the offset's value
    big = Spectrum(spec.wave, spec.flux, spec.sigma, 1600., {**spec.meta, 'wave_rms': 2.}, 'x')
    assert systematics.wavelength_zero_point(big) == pytest.approx(299792.458 * 2. / np.median(spec.wave))
