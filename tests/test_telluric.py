"""
Tests of the telluric transmission model, the telluric (star's own) wavelength zero point, the star − sky constant,
the 'telluric'/'auto' wavelength corrections and the telluric_ref method.

The tests use the tiny synthetic transmission model of `telluric_synth` (conftest); the HITRAN-derived model is
built on demand and tested only where marked (the real model in the cache, or a network build).

The synthetic spectra are built on a 100 000-resolution grid in the observed frame: tellurics at λ_t·D(Δv(λ)),
stellar lines at λ_rest·D(rv)·D(Δv(λ)) (the same distortion, as for light sharing the slit position), multiplied,
convolved with the LSF and averaged over the pixels.
"""
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from injection import cfg_of
from rvfitter import broadening, config, medium, systematics
from rvfitter.calibration import sky_zeropoint, telluric
from rvfitter.calibration import telluric_zeropoint as TZ
from rvfitter.calibration import wavelength_correction as wcorr
from rvfitter.methods._common import template_from_spectrum
from rvfitter.types import Region, Spectrum
from synth import make_template

R = 2500.
AIRMASS, PWV = 1.6, 4.


def _dv_true(w):
    return 10. + 20. * (np.asarray(w) - 8500.) / 1000.  # km/s: a zero point plus a distortion


def _observed(dv_func=_dv_true, rv_star=None, snr=80., rng=None, frame_kms=0., with_sky=False,
              star=None, resolution=None, pixel=1.39) -> Spectrum:
    """A synthetic observed spectrum (7300–10 150 Å, 1.39 Å pixels) with tellurics and optionally a star"""
    rng = rng or np.random.default_rng(1)
    wave = 7300. * np.exp(np.arange(int(2050 * 1.39 / pixel)) * pixel / 8600.)
    step = 299792.458 / 100_000.
    hr = broadening.log_wave_grid(wave[0] - 20., wave[-1] + 20., step)
    f_dv = broadening.doppler_factor(dv_func(hr))
    flux_hr = telluric.transmission(hr / f_dv, AIRMASS, PWV) * (1. + 0.3 * (hr - 8500.) / 1500.)
    if rv_star is not None:
        sw, sf = star
        flux_hr = flux_hr * np.interp(hr / f_dv / broadening.doppler_factor(rv_star), sw, sf)
    flux_hr = broadening.broaden_loglam(flux_hr, step, resolution=resolution or R)
    flux = broadening.rebin(hr, flux_hr, wave)
    sigma = flux / snr
    flux = flux + rng.normal(0., 1., len(wave)) * sigma
    meta = {'airmass': AIRMASS}
    sky = None
    if with_sky:
        sky = sky_zeropoint.model_sky(wave / broadening.doppler_factor(dv_func(wave)), 5.5) * 100. + 5.
    if frame_kms:
        f = broadening.doppler_factor(frame_kms)
        wave = wave * f
        meta.update(vel_corr=f, vel_corr_kms=frame_kms, frame_in='heliocentric')
    return Spectrum(wave, flux, sigma, None, meta, 'synthetic', sky)


# ----------------------------------------------------------------------------------------------------- model
def _check_vacuum_and_cited(m) -> None:
    assert m.wmin == pytest.approx(6000., abs=1.) and m.wmax == pytest.approx(25000., abs=1.)
    assert 'HITRAN' in m.meta['citation'] and 'citepolicy' in m.meta['terms']
    assert {'H2O', 'O2', 'CO2', 'CH4'} <= set(m.meta['molecules'])
    # the blue edges of the O2 A and B bands sit just redward of the Fraunhofer A and B lines in vacuum, and far
    # from their air values (an air-wavelength model would put them ~2 Å bluer)
    w = broadening.log_wave_grid(6800., 7700., 299792.458 / 400_000.)
    t = telluric.transmission(w, 1., 2.5, resolution=20_000.)
    for lo, air in ((7580., 7593.70), (6855., 6867.19)):
        s = w > lo
        edge = w[s][np.argmax(t[s] < 0.5)]
        vac = float(medium.air_to_vac(np.array([air]))[0])
        assert 0. < edge - vac < 1.6, (edge, vac)
        assert edge - air > 2.5


def test_cached_model_is_vacuum_and_cited(real_telluric_model):
    """The model built in the user cache (skipped if it has not been built)"""
    if 'terms' not in real_telluric_model.meta:
        pytest.skip('the cached model predates the provenance metadata; rebuild it')
    _check_vacuum_and_cited(real_telluric_model)


@pytest.mark.network
@pytest.mark.slow
def test_build_from_hitran(tmp_path, monkeypatch):
    """The real build from HITRANonline (a few minutes; about 90 MB of line lists)"""
    from rvfitter.calibration import telluric_build
    out = tmp_path / 'telluric_hitran.npz'
    monkeypatch.setenv('RVFITTER_TELLURIC_MODEL', str(out))
    try:
        telluric_build.build(out, line_cache=tmp_path / 'lines')
    except OSError as exc:
        pytest.skip(f'HITRAN unreachable: {exc}')
    _check_vacuum_and_cited(telluric.model())
    assert all(v['sha256'] and v['fetched'] for v in telluric.model().meta['molecules'].values())


def _record(nu: float, s: float, mol: int = 7, iso: int = 1) -> str:
    """One HITRAN 160-character record (the fields the builder reads)"""
    rec = (f'{mol:2d}{iso:1d}{nu:12.6f}{s:10.3E}{1.0:10.3E}{0.05:5.3f}{0.08:5.3f}{100.:10.4f}{0.7:4.2f}'
           f'{-0.005:8.6f}')
    return rec.ljust(160)


def test_build_offline_with_fake_lines(tmp_path, monkeypatch):
    """The build pipeline, provenance and loading, with the HTTP layer replaced by a one-line fake"""
    from rvfitter.calibration import telluric_build
    nu_o2 = 1e8 / 7621.  # an O2 line at 7621 Å (vacuum)
    calls = []

    def fake_get(url):
        calls.append(url)
        lo = float(url.split('numin=')[1].split('&')[0])
        hi = float(url.split('numax=')[1].split('&')[0])
        if 'iso_ids_list=36' in url and lo <= nu_o2 < hi:
            return (_record(nu_o2, 1e-22) + '\n').encode()
        return None  # the API's 404: no lines in the interval

    out = tmp_path / 'model.npz'
    monkeypatch.setenv('RVFITTER_TELLURIC_MODEL', str(out))
    path = telluric_build.build(out, line_cache=tmp_path / 'lines', get=fake_get)
    assert path == out and out.is_file() and calls
    m = telluric.model()
    assert m.meta['citation'] == telluric_build.CITATION and 'not be redistributed' in m.meta['terms']
    assert m.meta['molecules']['O2']['n_lines_file'] == 1 and len(m.meta['molecules']['O2']['sha256']) == 64
    w = np.linspace(7615., 7627., 400)
    t = telluric.transmission(w, 1., 2.5, resolution=20_000.)
    assert abs(w[np.argmin(t)] - 7621.) < 0.3 and t.min() < 0.99
    # a second build reuses the cached line files (no network) and is identical
    n_calls = len(calls)
    telluric_build.build(tmp_path / 'again.npz', line_cache=tmp_path / 'lines', get=fake_get)
    assert len(calls) == n_calls
    a, b = np.load(out), np.load(tmp_path / 'again.npz')
    assert np.array_equal(a['tau_dry'], b['tau_dry']) and np.array_equal(a['tau_h2o'], b['tau_h2o'])


def test_unavailable_model_skips_cleanly(tmp_path, monkeypatch, caplog):
    """Without the model the telluric terms log how to build it and skip; nothing crashes"""
    monkeypatch.setenv('RVFITTER_TELLURIC_MODEL', str(tmp_path / 'missing.npz'))
    assert not telluric.available()
    with pytest.raises(telluric.TelluricModelUnavailable, match='templates telluric --build'):
        telluric.model()
    w = np.linspace(7300., 10000., 2000)
    spec = Spectrum(w, np.ones_like(w), np.full_like(w, 0.01), 2500., {'airmass': 1.2}, 'flat')
    caplog.set_level('WARNING')
    assert TZ.measure(spec) is None
    assert 'templates telluric --build' in caplog.text
    from rvfitter.methods import REGISTRY
    res = REGISTRY['telluric_ref'](spec, [], cfg_of({'input': {'resolution': 2500.}}), rng=np.random.default_rng(0))
    assert not np.isfinite(res.rv) and res.measurements[0].flag & 1
    cfg = config.Config()
    cfg.calibration.telluric_source = 'telluric.fits'  # the telluric term is only measured when asked for
    out, info = wcorr.measure(spec, spec, cfg, 'X')
    assert info['zp_flags'] & wcorr.ZP_FLAGS['telluric_unavailable'] and np.isnan(info['zp_tell_kms'])
    np.testing.assert_array_equal(out.wave, spec.wave)


def test_transmission_scaling_and_shift():
    w = broadening.log_wave_grid(7550., 7750., 299792.458 / 200_000.)
    t1 = telluric.transmission(w, 1., 2.5, resolution=R)
    t2 = telluric.transmission(w, 2., 2.5, resolution=R)
    assert t2.min() < t1.min() < 0.5 and np.all(t1 <= 1. + 1e-9)
    # a positive dv moves the band to the red
    ts = telluric.transmission(w, 1., 2.5, resolution=R, dv=50.)
    edge = lambda tt: w[np.argmax(tt < 0.6)]  # noqa: E731
    assert edge(ts) - edge(t1) == pytest.approx(7600. * 50. / 299792.458, abs=0.3)
    assert np.all(telluric.transmission(np.array([5000., 30000.]), 1., 2.5) == 1.)  # outside the coverage


# ---------------------------------------------------------------------------------------- telluric zero point
@pytest.mark.parametrize('frame_kms', [0., -21.])
def test_recovers_zero_point_and_distortion(frame_kms):
    spec = _observed(frame_kms=frame_kms)
    zp = TZ.measure(spec, resolution=R)
    assert zp is not None and zp.n_used >= 5
    for s in zp.segments:
        if s['used']:
            assert abs(s['dv'] - _dv_true(s['centre'])) < 3.5 * s['err'] + 0.5, s
    assert abs(zp.dv(9300.) - _dv_true(9300.)) < 4.
    dv, err = zp  # unpacks as the architecture's (dv, err)
    assert np.isfinite(dv) and err > 0


def _template(star):
    toy = Spectrum(star[0], star[1], np.full(len(star[0]), np.nan), None, {'object': 'toy'}, 'toy')
    return template_from_spectrum(toy, R, (7300., 10150.))


def test_star_has_one_velocity_in_all_nodes(star):
    """At R 2500 a node alone took chance matches of the star up to 90 km/s from the others, and its telluric velocity
    moved with them; seen in 2MASS J1412+1633, whose star - sky offset jumped by 45 km/s"""
    template = _template(star)
    dv, err = [], []
    for k in range(4):
        spec = _observed(rv_star=30., star=star, snr=15., rng=np.random.default_rng(k))
        zp = TZ.measure(spec, resolution=R, template=template)
        used = [s for s in zp.segments if s['used']]
        assert len(used) >= 4 and len({s['star_minus_tell'] for s in used}) == 1
        assert abs(used[0]['star_minus_tell'] - 30.) < 4. * used[0]['star_minus_tell_err']
        assert zp.node_common == pytest.approx([s['err_common'] for s in used]) and np.all(zp.node_common != 0.)
        dv += [s['dv'] - _dv_true(s['centre']) for s in used]
        err += [s['err'] for s in used]
    assert np.max(np.abs(np.array(dv) / err)) < 4.5


def test_segment_without_tellurics_in_its_fit_is_not_a_node(star):
    """X-shooter's 40 Å of the 7250 Å band fitted with no water at all gave a zero point of +54 km/s"""
    spec = _observed(rv_star=30., star=star, snr=50.)
    bare = (spec.wave > 8100.) & (spec.wave < 8400.)
    clear = telluric.transmission(spec.wave[bare] / broadening.doppler_factor(_dv_true(spec.wave[bare])), AIRMASS, PWV,
                                  resolution=R)
    spec.flux[bare] /= clear
    zp = TZ.measure(spec, resolution=R, template=_template(star))
    (empty,) = [s for s in zp.segments if s['band'] == 'H2O 8200']
    assert not empty['used'] and 'fitted telluric depth' in empty['reason']
    used = [s for s in zp.segments if s['used']]
    assert len(used) >= 3 and all(abs(s['dv'] - _dv_true(s['centre'])) < 4. * s['err'] for s in used)


def test_telluric_velocity_beyond_the_slit_is_not_a_node(star):
    """The star cannot sit further from the slit's centre than about one resolution element: X-shooter's 40 Å of the
    7250 Å band gave -113 km/s at R 14000"""
    def one_band_off(wave):
        return np.where((wave > 8100.) & (wave < 8400.), 80., 0.)
    spec = _observed(dv_func=one_band_off, star=star, rv_star=30., snr=50., resolution=8000., pixel=0.45)
    toy = Spectrum(star[0], star[1], np.full(len(star[0]), np.nan), None, {'object': 'toy'}, 'toy')
    zp = TZ.measure(spec, resolution=8000., template=template_from_spectrum(toy, 8000., (7300., 10150.)))
    (off,) = [s for s in zp.segments if s['band'] == 'H2O 8200']
    assert not off['used'] and 'beyond the slit' in off['reason']
    assert zp.n_used >= 3 and np.all(np.abs(zp.node_dv) < 4. * zp.node_err)


def test_common_error_does_not_average_down():
    err, common = np.full(4, 5.), np.full(4, 3.)
    alone = TZ._fit_constant_dar(np.zeros(4), TZ._covariance(err, np.zeros(4)), None, None)
    shared = TZ._fit_constant_dar(np.zeros(4), TZ._covariance(err, common), None, None)
    assert alone['var_a'] == pytest.approx(25. / 4) and shared['var_a'] == pytest.approx(16. / 4 + 9.)


def test_segment_scan_is_the_fit_chi2(star):
    spec = _observed(rv_star=30., star=star)
    *_, usable = TZ._segments(spec, None, R, 250., 2, 150., _template(star), None)
    lags, deltas = np.arange(-40., 41., 20.), np.arange(-100., 101., 20.)
    c2 = usable[0].scan(lags, deltas, 1.2, 4., R)
    direct = [[usable[0].chi2(v, v + d, 1.2, 4., R) for d in deltas] for v in lags]
    assert c2 == pytest.approx(np.array(direct), rel=1e-6)


def test_estimates_resolution_from_tellurics():
    zp = TZ.measure(_observed())
    assert zp.resolution_source == 'telluric lines' and abs(zp.resolution / R - 1.) < 0.1


def test_o2a_dropped_for_cool_targets():
    """The catalogue marks O2 A as a safe zero-point reference only above 2800 K (the K I wings fill it below)"""
    spec = _observed()
    warm = TZ.measure(spec, resolution=R, teff=3200.)
    cool = TZ.measure(spec, resolution=R, teff=2500.)
    assert any(s['band'] == 'O2 A' and s['used'] for s in warm.segments)
    assert not any(s['band'] == 'O2 A' for s in cool.segments)
    assert cool.n_used == warm.n_used - sum(1 for s in warm.segments if s['band'] == 'O2 A' and s['used'])


def test_h2o_9300_dropped_for_l_dwarfs():
    """The catalogue marks the 9300 Å H2O band as a safe zero-point reference only above 2300 K: in L dwarfs the
    star's own H2O (and FeH, CrH, Cs I) in the band biased the GTC star-sky constant by -6 to -13 km/s"""
    spec = _observed()
    warm = TZ.measure(spec, resolution=R, teff=2400.)
    cool = TZ.measure(spec, resolution=R, teff=2200.)
    assert any(s['band'] == 'H2O 9300' and s['used'] for s in warm.segments)
    assert not any(s['band'] == 'H2O 9300' for s in cool.segments)
    assert any(s['band'] == 'H2O 8200' and s['used'] for s in cool.segments)


# ------------------------------------------------------------------------------- the absolute zero-point budget
REGS = [Region('Na I', 'line', 8175., 8205.), Region('Rb I', 'line', 7940., 7960.),
        Region('Cs I', 'line', 8515., 8530.)]
SLIT_META = dict(slit_width_arcsec=1.23, slit_width_key='DECKER', binning_spec=2, binning_spat=2,
                 instrument='OSIRIS', pypeit_spec='gtc_osiris', trace_fwhm_pix=3.06)


def _star_and_sky(constant: float, slit_meta: bool = True) -> Spectrum:
    """The star sees the sky's distortion plus `constant` [km/s] (slit centring); the sky sees the distortion only"""
    sky = _observed(with_sky=True).sky
    star = _observed(dv_func=lambda w: _dv_true(w) + constant)
    meta = {**star.meta, **(SLIT_META if slit_meta else {})}
    return Spectrum(star.wave, star.flux, star.sigma, None, meta, 'synthetic', sky)


def _budget_cfg() -> config.Config:
    cfg = config.Config()
    cfg.input.resolution = R
    cfg.calibration.telluric_template = False
    return cfg


def _expected_slit_prior(wave: np.ndarray, at: np.ndarray) -> float:
    from rvfitter.calibration import slit
    sig = slit.centroid_rms(1.23, 3.06 * 0.254)
    v = 299792.458 * sig / 0.254 * np.interp(at, wave, np.gradient(wave)) / at
    return float(np.sqrt(np.mean(v * v)))


def test_unmeasured_constant_uses_slit_prior(caplog):
    """No telluric constraint (the input is telluric-corrected): sys_star_sky = the slit-centring prior"""
    raw = _star_and_sky(25.)
    cfg = _budget_cfg()
    cfg.input.telluric_corrected = True
    spec, info = wcorr.measure(raw, raw, cfg, 'X')
    assert np.isnan(info['zp_star_sky']) and np.isfinite(info['zp_sky_kms'])
    at = np.array([8190., 7950., 8520.])
    term = wcorr.star_sky_term(info, spec, at, cfg, 'X')
    dc = wcorr._dar_nodes(info, at) - np.mean(wcorr._dar_nodes(info, at))
    dar_term = np.sqrt(np.mean(dc ** 2) / 2.)  # PA unknown: s is the sine of an unknown angle
    assert term['dar'] == pytest.approx(dar_term) and dar_term > 0.
    assert term['value'] == pytest.approx(np.hypot(_expected_slit_prior(raw.wave, at), dar_term), rel=1e-6)
    assert term['flags'] & wcorr.ZP_FLAGS['slit_prior'] and 'slit prior' in term['term']
    assert 15. < term['value'] < 40.  # ~0.5 binned pixel at 1.4 Å per pixel
    # a number overrides; zero_point_known (fibre/IFU) removes the term; missing inputs: NaN with a WARNING
    cfg.calibration.slit_prior = 7.5
    assert wcorr.star_sky_term(info, spec, at, cfg, 'X')['value'] == 7.5
    cfg.calibration.slit_prior = 'auto'
    cfg.calibration.zero_point_known = True
    known = wcorr.star_sky_term(info, spec, at, cfg, 'X')
    assert known['value'] == 0. and known['flags'] == 0  # the term is defined as 0, not unknown
    cfg.calibration.zero_point_known = False
    bare = _star_and_sky(25., slit_meta=False)
    _, info2 = wcorr.measure(bare, bare, cfg, 'X')
    caplog.set_level('INFO')
    t2 = wcorr.star_sky_term(info2, bare, at, cfg, 'X')
    assert np.isnan(t2['value']) and t2['flags'] & wcorr.ZP_FLAGS['zp_unconstrained']
    assert 'unconstrained' in t2['term'] and 'absolute wavelength zero point is unconstrained' in caplog.text


def test_unapplied_star_shift_enters_sys_wavezp_only(monkeypatch):
    """The star's own shift, which is not applied, is an error of the RV: it enters sys_wavezp, not the slit prior"""
    terms = []
    for constant in (0., 60.):
        raw = _star_and_sky(constant)
        cfg = _budget_cfg()
        cfg.calibration.telluric_source = 'telluric.fits'  # measured from the input itself (patched below)
        monkeypatch.setattr(wcorr, 'matching_object', lambda *a, _raw=raw, **k: _raw)
        spec, info = wcorr.measure(raw, raw, cfg, 'X')
        assert abs(info['zp_star_sky'] - constant) < 10.  # measured
        assert info['star_sky']['method'] == 'direct sky' and info['zp_star_sky_n'] >= 2
        np.testing.assert_array_equal(spec.wave, raw.wave)
        at = np.array([8190., 8520.])
        term = wcorr.star_sky_term(info, spec, at, cfg, 'X')
        terms.append((term['value'], systematics.wavelength_zero_point(spec, wave=at)))
    (s0, w0), (s60, w60) = terms
    assert s0 == pytest.approx(s60) and s0 < 40.  # the slit prior both times
    assert w60 > 45. and w0 < w60 - 30.  # the star's telluric lines carry the constant, not the sky lines


def _no_sky_input(corrected=None) -> Spectrum:
    """A synthetic input with telluric bands and no sky spectrum; `telluric_corrected` only when given"""
    raw = _observed()
    meta = {**raw.meta} if corrected is None else {**raw.meta, 'telluric_corrected': corrected}
    return Spectrum(raw.wave, raw.flux, raw.sigma, None, meta, 'synthetic', None)


def _arc_cfg(declared=None) -> config.Config:
    cfg = _budget_cfg()
    cfg.calibration.wave_rms_kms = 1.
    cfg.input.telluric_corrected = declared
    return cfg


def test_telluric_curve_measured_from_an_uncorrected_input_without_sky():
    raw = _no_sky_input(corrected=False)
    spec, info = wcorr.measure(raw, raw, _arc_cfg(), 'X')
    assert np.isfinite(info['zp_tell_kms']) and 'telluric_zeropoint' in spec.meta
    assert not info['zp_flags'] & wcorr.ZP_FLAGS['wavezp_arc_only']
    assert systematics.wavelength_zero_point(spec) > wcorr.arc_kms(spec)


@pytest.mark.parametrize('resolution, pixel', [(6000., 0.55), (R, 1.39)])
def test_the_shift_of_the_stars_own_telluric_lines_is_removed_where_resolved(resolution, pixel):
    """
    A resolved spectrum shifted by 25 km/s gives the wavelengths and the error of the same spectrum without the shift.
    At low R, where the star's blends move the shift, it stays, and the RV is wrong by it: sys_wavezp is at least that
    """
    terms, cfg = {}, _arc_cfg()
    cfg.input.resolution = resolution
    for shift in (0., 25.):
        raw = _observed(lambda w, s=shift: np.full_like(np.asarray(w, float), s), resolution=resolution, pixel=pixel)
        raw = replace(raw, meta={**raw.meta, 'telluric_corrected': False})
        spec, info = wcorr.measure(raw, raw, cfg, 'X')
        assert abs(info['zp_tell_kms'] - shift) < 3. * info['zp_tell_err'] + 1.
        if resolution == R:
            np.testing.assert_array_equal(spec.wave, raw.wave)
            assert np.isnan(info['zp_applied_kms'])
            terms[shift] = [systematics.wavelength_zero_point(spec, wave=w) for w in (None, np.array([8190., 8520.]))]
            continue
        assert info['zp_applied_kms'] == info['zp_tell_kms'] == spec.meta['zp_applied_kms']
        np.testing.assert_allclose(raw.wave / spec.wave, broadening.doppler_factor(info['zp_tell_kms']), rtol=1e-12)
        assert wcorr.star_sky_term(info, spec, None, cfg, 'X')['value'] == 0.  # nor is the slit an error now
        terms[shift] = [systematics.wavelength_zero_point(spec, wave=w) for w in (None, np.array([8190., 8520.]))]
    assert all(t < 12. for t in terms[0.])
    if resolution == R:
        assert all(24. < t < 32. for t in terms[25.])
    else:
        assert terms[25.] == pytest.approx(terms[0.], abs=2.)


def test_scalings_leave_out_fits_at_a_bound_and_species_not_fitted():
    def seg(free, dry, h2o):
        return dict(used=True, free=free, a_dry=dry, a_h2o=h2o)
    tzp = TZ.TelluricZeroPoint(*np.zeros((4, 3)), [seg('dry', 10., 3.), seg('h2o', 1.2, 4.), seg('h2o', 1.2, 200.)],
                               airmass=1.2)
    assert tzp.scalings() == (1.2, 4.)


def test_the_measured_absorption_is_divided_out():
    """The pixels of a star without lines are flat again at the scalings its own telluric lines give"""
    from rvfitter.methods import _common as C
    raw = _no_sky_input(corrected=False)
    spec, _ = wcorr.measure(raw, raw, _arc_cfg(), 'X')
    air = spec.meta['telluric_absorption']
    t = telluric.transmission(spec.wave / air['factor'], air['dry'], air['h2o'] / air['dry'],
                              resolution=air['resolution'])
    window = Region('all', 'custom', spec.wave[0], spec.wave[-1])
    p = C.prepare(replace(spec, flux=t, sigma=0.01 * np.ones(len(t))), window, [])
    assert t.min() < 0.8
    np.testing.assert_allclose(p.flux[p.mask], 1., atol=1e-12)
    np.testing.assert_allclose(p.sigma[p.mask], 0.01 / t[p.mask])
    np.testing.assert_array_equal(p.mask, t > C.MIN_TRANSMISSION)


@pytest.mark.parametrize('dv, err', [([25.], 40.), ([0., 60.], 1.)])
def test_a_shift_the_telluric_bands_do_not_fix_stays_an_error(dv, err, caplog):
    """An uncertain shift says less than the slit does; bands that disagree show a distorted solution, not a shift"""
    n = len(dv)
    tzp = TZ.TelluricZeroPoint(np.linspace(7600., 9300., n), np.array(dv), np.ones(n), np.zeros(n), resolution=6000.,
                               zp_kms=float(np.mean(dv)), zp_err=err)
    raw = _no_sky_input(corrected=False)
    info = {}
    assert wcorr._remove_shift(raw, tzp, 'X', info) is raw
    assert 'zp_applied_kms' not in info and 'it is not removed' in caplog.text


def test_without_the_telluric_model_the_arc_rms_is_flagged_as_all_there_is(monkeypatch):
    raw = _no_sky_input(corrected=False)
    monkeypatch.setattr(wcorr.telluric, 'available', lambda *a, **k: False)
    _, info = wcorr.measure(raw, raw, _arc_cfg(), 'X')
    assert {'telluric_unavailable', 'wavezp_arc_only'} <= set(wcorr.zp_flag_names(info['zp_flags']))


def test_unmeasurable_tellurics_allow_for_a_star_anywhere_in_the_slit(monkeypatch, caplog):
    """No usable telluric segment: the arc RMS says nothing about the star's shift, the slit width does"""
    raw = _no_sky_input(corrected=False)
    monkeypatch.setattr(wcorr, '_telluric_zeropoint', lambda *a, **k: None)
    cfg = _arc_cfg()
    cfg.input.resolution = 3000.
    spec, info = wcorr.measure(raw, raw, cfg, 'X')
    names = wcorr.zp_flag_names(info['zp_flags'])
    assert 'telluric_unmeasured' in names and 'wavezp_arc_only' not in names
    assert systematics.wavelength_zero_point(spec) == pytest.approx(299792.458 / 3000. / np.sqrt(12.))
    assert any(r.levelname == 'WARNING' and 'anywhere in the slit' in r.message for r in caplog.records)
    cfg.calibration.zero_point_known = True  # a fibre has no slit to sit in: the arc RMS is all there is
    spec, info = wcorr.measure(raw, raw, cfg, 'X')
    assert info['zp_flags'] & wcorr.ZP_FLAGS['wavezp_arc_only']
    assert systematics.wavelength_zero_point(spec) == pytest.approx(wcorr.arc_kms(spec))


@pytest.mark.parametrize('offset, warned', [(15., True), (0., False)])
def test_a_telluric_offset_of_another_file_warns(offset, warned, caplog, monkeypatch):
    raw = _observed(dv_func=lambda w: np.full_like(w, offset))
    raw = Spectrum(raw.wave, raw.flux, raw.sigma, None, {**raw.meta, 'telluric_corrected': False}, 'synthetic', None)
    cfg = _arc_cfg()
    cfg.calibration.telluric_source = 'telluric.fits'
    monkeypatch.setattr(wcorr, 'matching_object', lambda *a, **k: raw)
    spec, info = wcorr.measure(raw, raw, cfg, 'X')
    np.testing.assert_array_equal(spec.wave, raw.wave)
    assert abs(info['zp_tell_kms'] - offset) < 3. * info['zp_tell_err'] + 1.
    hits = [r for r in caplog.records if r.levelname == 'WARNING' and 'telluric lines say' in r.message]
    assert bool(hits) == warned


def test_tellurics_of_a_corrected_spectrum_are_measured_in_the_observatory_frame(caplog):
    """The heliocentric correction in the wavelengths is not a wavelength error (MagE spectra reduced with MASE)"""
    from rvfitter import barycentric
    where = dict(ra=10.68, dec=41.27, mjd_mid=57798., site='Keck', frame_in='heliocentric', telluric_corrected=False)
    raw = _observed(dv_func=lambda w: np.full_like(w, 5.))
    kms = barycentric.correction(raw, 'apply', 'heliocentric', overrides=where)[0]
    raw = Spectrum(raw.wave, raw.flux, raw.sigma, None, {**raw.meta, **where}, 'synthetic', None)
    raw = barycentric.apply(raw, kms)
    assert abs(kms) > 20.
    settled = barycentric.settle_shift(raw, 'auto', 'heliocentric', None, 'X')
    _, info = wcorr.measure(settled, settled, _arc_cfg(), 'X')
    assert abs(info['zp_tell_kms'] - 5.) < 3. * info['zp_tell_err'] + 1.
    lost = barycentric.settle_shift(Spectrum(raw.wave, raw.flux, raw.sigma, None, {**raw.meta, 'site': None},
                                             'synthetic', None), 'auto', 'heliocentric', None, 'X')
    spec, info = wcorr.measure(lost, lost, _arc_cfg(), 'X')
    assert np.isnan(info['zp_tell_kms']) and systematics.wavelength_zero_point(spec) == wcorr.arc_kms(spec)
    assert {'frame_shift_unknown', 'wavezp_arc_only'} <= set(wcorr.zp_flag_names(info['zp_flags']))
    assert 'telluric zero point is not measured' in caplog.text and 'site' in caplog.text
    with pytest.raises(ValueError, match='cannot be measured'):
        TZ.measure(lost)


@pytest.mark.parametrize('corrected', [True, None])
def test_telluric_not_measured_when_corrected_or_unknown(corrected, caplog):
    caplog.set_level('INFO')
    raw = _no_sky_input(corrected)
    spec, info = wcorr.measure(raw, raw, _arc_cfg(), 'X')
    assert np.isnan(info['zp_tell_kms']) and 'telluric_zeropoint' not in spec.meta
    assert info['zp_flags'] & wcorr.ZP_FLAGS['wavezp_arc_only']
    assert systematics.wavelength_zero_point(spec) == pytest.approx(wcorr.arc_kms(spec))
    assert any(r.levelname == 'INFO' and 'cannot be checked' in r.message and 'lower bound' in r.message
               for r in caplog.records)


def test_default_is_unset_and_behaves_as_before():
    assert config.Config().input.telluric_corrected is None
    raw = _no_sky_input()
    _, info = wcorr.measure(raw, raw, _arc_cfg(None), 'X')
    assert np.isnan(info['zp_tell_kms']) and info['zp_flags'] & wcorr.ZP_FLAGS['wavezp_arc_only']


def test_explicit_false_without_reader_evidence_is_measured(caplog):
    raw = _no_sky_input()  # the reader says nothing
    caplog.set_level('INFO')
    spec, info = wcorr.measure(raw, raw, _arc_cfg(False), 'X')
    assert np.isfinite(info['zp_tell_kms']) and not info['zp_flags'] & wcorr.ZP_FLAGS['wavezp_arc_only']
    assert 'from input.telluric_corrected' in caplog.text


def test_explicit_true_is_not_measured():
    raw = _no_sky_input()
    _, info = wcorr.measure(raw, raw, _arc_cfg(True), 'X')
    assert np.isnan(info['zp_tell_kms']) and info['zp_flags'] & wcorr.ZP_FLAGS['wavezp_arc_only']


def test_config_contradicting_the_reader_wins_with_a_warning(caplog):
    raw = _no_sky_input(corrected=False)
    _, info = wcorr.measure(raw, raw, _arc_cfg(True), 'X')  # reader: uncorrected; config: corrected
    assert np.isnan(info['zp_tell_kms']) and info['zp_flags'] & wcorr.ZP_FLAGS['wavezp_arc_only']
    assert any(r.levelname == 'WARNING' and 'contradicts the reader' in r.message for r in caplog.records)
    raw = _no_sky_input(corrected=True)
    _, info = wcorr.measure(raw, raw, _arc_cfg(False), 'X')  # reader: corrected; config: uncorrected
    assert np.isfinite(info['zp_tell_kms'])


def test_input_with_sky_is_unchanged_by_the_header_flag(caplog):
    raw = _star_and_sky(0.)
    raw = Spectrum(raw.wave, raw.flux, raw.sigma, None, {**raw.meta, 'telluric_corrected': False}, 'synthetic', raw.sky)
    _, info = wcorr.measure(raw, raw, _arc_cfg(), 'X')
    assert np.isnan(info['zp_tell_kms']) and np.isfinite(info['zp_sky_kms'])
    assert not info['zp_flags'] & wcorr.ZP_FLAGS['wavezp_arc_only'] and 'cannot be checked' not in caplog.text


def test_telluric_source_takes_precedence(monkeypatch, caplog):
    raw = _no_sky_input(corrected=True)  # the header would forbid measuring the input; the named file decides
    other = _no_sky_input()
    monkeypatch.setattr(wcorr, 'matching_object', lambda *a, **k: other)
    cfg = _arc_cfg()
    cfg.calibration.telluric_source = 'telluric.fits'
    _, info = wcorr.measure(raw, raw, cfg, 'X')
    assert np.isfinite(info['zp_tell_kms']) and not info['zp_flags'] & wcorr.ZP_FLAGS['wavezp_arc_only']
    assert 'cannot be checked' not in caplog.text


def test_star_minus_sky_direct_needs_two_consistent_nodes(caplog):
    tell = TZ.measure(_observed(dv_func=lambda w: _dv_true(w) + 10.), resolution=R)
    n = len(tell.node_wave)
    good = [dict(dv=float(_dv_true(x)), err=2., used=True, reason='ok') for x in tell.node_wave]
    ss = TZ.star_minus_sky_direct(tell, good)
    assert ss['n_nodes'] == n and abs(ss['zp_star_sky'] - 10.) < 3. * ss['zp_star_sky_err'] + 1.
    one = [dict(g, used=(k == 0)) for k, g in enumerate(good)]
    caplog.set_level('INFO')
    s1 = TZ.star_minus_sky_direct(tell, one)
    assert np.isnan(s1['zp_star_sky']) and s1['n_nodes'] == 1 and 'not measured' in caplog.text
    # nodes that disagree (alternating ± 30 km/s): flagged and Birge-inflated
    bad = [dict(g, dv=g['dv'] + (30. if k % 2 else -30.)) for k, g in enumerate(good)]
    sb = TZ.star_minus_sky_direct(tell, bad)
    assert not sb['consistent'] and sb['p'] <= 0.01 and sb['birge'] > 1.
    assert sb['zp_star_sky_err'] == pytest.approx(sb['birge'] * ss['zp_star_sky_err'], rel=0.05)


# ------------------------------------------------------------------------------------------------ telluric_ref
@pytest.fixture(scope='module')
def star():
    return make_template((7000., 10500.), n_random=400, rng=np.random.default_rng(3))


def test_telluric_ref_recovers_rv_despite_distortion(star, monkeypatch):
    from rvfitter.methods import REGISTRY, _common, telluric_ref
    prior = telluric_ref.prior_template

    def in_hole(*a, **k):  # a template from a grid hole (nearest point used) must be flagged
        t = prior(*a, **k)
        t.params['grid_hole'] = True
        return t
    monkeypatch.setattr(telluric_ref, 'prior_template', in_hole)
    rv_true, frame = 30., -21.
    spec = _observed(rv_star=rv_true, star=star, frame_kms=frame, snr=100.)
    tmpl = Spectrum(star[0], star[1], np.full(len(star[0]), np.nan), None, {'object': 'toy'}, 'toy')
    cfg = cfg_of({'input': {'resolution': R}, 'methods': {'options': {'telluric_ref': {'template': tmpl}}}})
    res = REGISTRY['telluric_ref'](spec, [], cfg, rng=np.random.default_rng(0))
    assert res.n_regions >= 4
    expected = float(299792.458 * np.tanh(np.arctanh(rv_true / 299792.458) + np.arctanh(frame / 299792.458)))
    assert abs(res.rv - expected) < 3. * res.rv_err + 0.5, (res.rv, res.rv_err, expected)
    m = [x for x in res.measurements if np.isfinite(x.rv)]
    assert all(x.flag & _common.FLAG_GRID_HOLE for x in m)
    # each segment's telluric zero point is the injected distortion (observatory frame)
    assert all(abs(x.diagnostics['dv'] - _dv_true(x.diagnostics['wave_centre'])) < 4. * x.diagnostics['err'] + 1.
               for x in m)


def test_telluric_ref_segments_share_one_stellar_velocity(star):
    # UVES: segments alone took chance matches of the star hundreds of km/s away
    from rvfitter.methods import REGISTRY
    spec = _observed(dv_func=np.zeros_like, rv_star=30., star=star, snr=0.5, resolution=20000., pixel=0.17)
    tmpl = Spectrum(star[0], star[1], np.full(len(star[0]), np.nan), None, {'object': 'toy'}, 'toy')
    cfg = cfg_of({'input': {'resolution': 20000.}, 'methods': {'options': {'telluric_ref': {'template': tmpl}}}})
    res = REGISTRY['telluric_ref'](spec, [], cfg, rng=np.random.default_rng(0))
    assert len(res.measurements) == 7 and res.n_regions >= 6  # 4 alone; one has its telluric lag wrong either way
    assert abs(res.rv - 30.) < 3. * res.rv_err and res.rv_err < 4.


def test_joint_star_range_is_the_given_one_at_low_resolution(monkeypatch):
    monkeypatch.setattr(TZ, '_scalings', lambda *a: ({}, {}, ['h2o']))
    assert TZ._joint_star_range([None] * 5, R, 1., 1., 0.05, (-400., 400.)) == (-400., 400.)


# --------------------------------------------------------------------------------------------------- pull test
def _effective_truth(seg: dict) -> float:
    """
    The Δv a segment measures when Δv varies across it: the mean over its pixels weighted by the shift
    information (dT/dλ)² of the telluric lines, not the value at the segment centre
    """
    pad = 15. * 0.5 * (seg['wmin'] + seg['wmax']) / R
    w = 7300. * np.exp(np.arange(2050) * 1.39 / 8600.)
    w = w[(w >= seg['wmin'] - pad) & (w <= seg['wmax'] + pad)]
    info = np.gradient(telluric.transmission(w, AIRMASS, PWV, resolution=R), w) ** 2
    return float(np.sum(info * _dv_true(w)) / np.sum(info))


@pytest.mark.slow
@pytest.mark.parametrize('distorted', [False, True])
def test_injection_pulls(distorted):
    """A constant zero point, or the zero point plus distortion, in 30 noise realisations: bias and pull width"""
    pulls = []
    for k in range(30):
        func = _dv_true if distorted else (lambda w: np.full(np.shape(w), 15.))
        zp = TZ.measure(_observed(dv_func=func, rng=np.random.default_rng(100 + k), snr=60.), resolution=R)
        for s in zp.segments:
            if s['used'] and s['err'] < 20.:
                truth = _effective_truth(s) if distorted else 15.
                pulls.append((s['dv'] - truth) / s['err'])
    pulls = np.asarray(pulls)
    assert len(pulls) > 150
    assert abs(np.mean(pulls)) < 0.25 and 0.7 < np.std(pulls) < 1.3, (np.mean(pulls), np.std(pulls))


# --------------------------------------------------------------------------------------------------- J1745 data
REL = Path('pypeit/R2500I/GTC54-15A0/OB0055/sciencebk/nopipecorr/'
           'spec1d_0000809229-20150803-OSIRIS-OsirisLongSlitSpectroscopy-DENISJ174534.6-164053_OSIRIS_20150804T003233'
           '.951.fits')
TELLCORR = Path('pypeit/R2500I/GTC54-15A0/OB0055/Science/DENISJ174534.6-164053_tellcorr.fits')


@pytest.mark.data
def test_j1745_telluric_zero_point(real_telluric_model):
    root = os.environ.get('RVFITTER_TESTDATA')
    if not root:
        pytest.skip('RVFITTER_TESTDATA not set')
    from rvfitter import io
    target = io.read_spectrum(Path(root) / TELLCORR, medium='vacuum')
    cfg = config.Config()
    cfg.input.medium = 'vacuum'
    # the spec1d holds two objects; the one matching the (target) coadd is HDU 2, not the first
    src = wcorr.matching_object(str(Path(root) / REL), target, cfg, 'J1745')
    assert src.source.endswith('.fits') and np.nanmedian(src.flux / src.sigma) > 50.
    zp = TZ.measure(src, resolution=2602.)
    assert zp is not None and zp.n_used >= 5
    assert all(abs(s['dv']) < 100. for s in zp.segments if s['used'])


def test_family_templates_are_the_configured_grids(tmp_path, monkeypatch):
    """The telluric-fit families: a smooth star, and the other configured grids only; a downloaded grid in the
    cache that is not configured is not a family (it used to be, so a Sonora grid joined every fit)"""
    from types import SimpleNamespace
    (tmp_path / 'sonora-bobcat').mkdir()
    (tmp_path / 'sonora-bobcat' / 'rvfitter_grid.toml').write_text('name = "sonora-bobcat"\n')
    monkeypatch.setenv('RVFITTER_CACHE', str(tmp_path))
    raw = _observed()
    cfg = _budget_cfg()
    cfg.calibration.telluric_template = True
    fams = wcorr._family_templates(raw, cfg, 'X', SimpleNamespace(template='bt 2100/5.0', resolution=R))
    assert fams == [('smooth star', None)]
    assert wcorr._family_templates(raw, _budget_cfg(), 'X', SimpleNamespace(template=None, resolution=R)) == []
