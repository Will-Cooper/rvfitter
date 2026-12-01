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
from pathlib import Path

import numpy as np
import pytest

from injection import cfg_of
from rvfitter import broadening, config, medium, systematics
from rvfitter.calibration import sky_zeropoint, telluric
from rvfitter.calibration import telluric_zeropoint as TZ
from rvfitter.calibration import wavelength_correction as wcorr
from rvfitter.types import Region, Spectrum
from synth import make_template

R = 2500.
AIRMASS, PWV = 1.6, 4.


def _dv_true(w):
    return 10. + 20. * (np.asarray(w) - 8500.) / 1000.  # km/s: a zero point plus a distortion


def _observed(dv_func=_dv_true, rv_star=None, snr=80., rng=None, frame_kms=0., with_sky=False,
              star=None) -> Spectrum:
    """A synthetic observed spectrum (7300–10 150 Å, 1.39 Å pixels) with tellurics and optionally a star"""
    rng = rng or np.random.default_rng(1)
    wave = 7300. * np.exp(np.arange(2050) * 1.39 / 8600.)
    step = 299792.458 / 100_000.
    hr = broadening.log_wave_grid(wave[0] - 20., wave[-1] + 20., step)
    f_dv = broadening.doppler_factor(dv_func(hr))
    flux_hr = telluric.transmission(hr / f_dv, AIRMASS, PWV) * (1. + 0.3 * (hr - 8500.) / 1500.)
    if rv_star is not None:
        sw, sf = star
        flux_hr = flux_hr * np.interp(hr / f_dv / broadening.doppler_factor(rv_star), sw, sf)
    flux_hr = broadening.broaden_loglam(flux_hr, step, resolution=R)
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
    cfg.calibration.wavelength_correction = 'telluric'
    _, info = wcorr.correct(spec, spec, cfg, 'X')
    assert info['applied'] == 'none' and info['zp_flags'] & wcorr.ZP_FLAGS['telluric_unavailable']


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


def test_pipeline_telluric_and_auto_modes():
    raw = _observed(with_sky=True)
    cfg = config.Config()
    cfg.input.resolution = R
    cfg.calibration.telluric_template = False
    cfg.calibration.wavelength_correction = 'none'
    spec0, info0 = wcorr.correct(raw, raw, cfg, 'X')  # 'none': the telluric term is not measured
    assert info0['applied'] == 'none' and np.isnan(info0['zp_tell_kms'])
    cfg.calibration.wavelength_correction = 'telluric'
    spec, info = wcorr.correct(raw, raw, cfg, 'X')
    assert info['applied'] == 'telluric' and np.isfinite(info['zp_tell_kms'])
    assert np.isfinite(info['zp_star_sky']) and abs(info['zp_star_sky']) < 3. * info['zp_star_sky_err'] + 2.
    assert info['zp_star_sky_n'] >= 1 and info['zp_flags'] & wcorr.ZP_FLAGS['telluric_applied']
    lam = 9300.
    corrected = float(np.interp(lam, raw.wave, spec.wave))
    assert (lam / corrected - 1.) * 299792.458 == pytest.approx(_dv_true(lam), abs=5.)
    # 'auto' (opt-in): the sky curve when needed, plus the star - sky constant when measured
    regs = [Region('Na I', 'line', 8175., 8205.), Region('Rb I', 'line', 7940., 7960.),
            Region('Cs I', 'line', 8515., 8530.)]
    # sky-if-needed applies the sky curve only; the constant is measured and reported, not applied
    cfg.calibration.wavelength_correction = 'sky-if-needed'
    spec_d, info_d = wcorr.correct(raw, raw, cfg, 'X', regions=regs)
    assert info_d['applied'] == 'sky' and not info_d.get('star_sky_applied')
    assert np.isfinite(info_d['zp_star_sky']) and info_d['zp_star_sky_n'] >= 2
    for mode in ('auto',):
        cfg.calibration.wavelength_correction = mode
        spec_a, info_a = wcorr.correct(raw, raw, cfg, 'X', regions=regs)
        assert info_a['applied'] == 'sky+star' and info_a['star_sky_applied']
        assert info_a['zp_flags'] & wcorr.ZP_FLAGS['star_sky_applied']
        assert info_a['zp_star_sky_n'] >= 2 and info_a['star_sky']['method'] == 'direct sky'
        assert abs(info_a['zp_star_sky']) < 3. * info_a['zp_star_sky_err'] + 2.  # the star sees the sky's curve
        wc = spec_a.meta['wavelength_correction']
        assert wc['constant_kms'] == pytest.approx(info_a['zp_star_sky']) and wc['sky'] is not None
        # the constant's error is sys_star_sky, not part of sys_wavezp, which is the applied per-region sky's
        assert set(info_a['sky_windows']) == {r.name for r in regs}
        assert systematics.wavelength_zero_point(spec_a) == pytest.approx(wc['sky']['zp_sky_err'])
    nosky = Spectrum(raw.wave, raw.flux, raw.sigma, None, raw.meta, 'x')
    _, info_t = wcorr.correct(nosky, nosky, cfg, 'X', regions=regs)
    assert info_t['applied'] == 'none' and info_t['zp_flags'] & wcorr.ZP_FLAGS['no_sky']


def test_telluric_curve_refused_far_from_nodes(caplog):
    """A region far from every telluric node is not corrected by the telluric curve; the WARNING names the region,
    its nearest usable node and the distance"""
    raw = _observed()
    cfg = config.Config()
    cfg.input.resolution = R
    cfg.calibration.telluric_template = False
    cfg.calibration.wavelength_correction = 'telluric'
    _, ok = wcorr.correct(raw, raw, cfg, 'X', regions=[Region('Na I', 'line', 8180., 8200.)])
    assert ok['applied'] == 'telluric'
    out, bad = wcorr.correct(raw, raw, cfg, 'X', regions=[Region('X', 'line', 10700., 10720.)])
    assert bad['applied'] == 'none' and bad['zp_flags'] & wcorr.ZP_FLAGS['telluric_refused']
    assert np.array_equal(out.wave, raw.wave)
    tzp = out.meta['telluric_zeropoint']
    k = int(np.argmax(tzp['node_wave']))
    msg = next(r.getMessage() for r in caplog.records if 'not applied' in r.getMessage())
    node = tzp['node_wave'][k]
    assert f'X: {10710. - node:.0f} Å from H2O' in msg and f'(node at {node:.0f} Å)' in msg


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


def _budget_cfg(mode: str = 'sky-if-needed') -> config.Config:
    cfg = config.Config()
    cfg.input.resolution = R
    cfg.calibration.telluric_template = False
    cfg.calibration.wavelength_correction = mode
    return cfg


def _expected_slit_prior(wave: np.ndarray, at: np.ndarray) -> float:
    from rvfitter.calibration import slit
    sig = slit.centroid_rms(1.23, 3.06 * 0.254)
    v = 299792.458 * sig / 0.254 * np.interp(at, wave, np.gradient(wave)) / at
    return float(np.sqrt(np.mean(v * v)))


def test_distortion_plus_constant_recovered_and_applied():
    """Sky = distortion; star = distortion + 25 km/s: 'auto' applies both, the constant's error is sys_star_sky"""
    raw = _star_and_sky(25.)
    spec, info = wcorr.correct(raw, raw, _budget_cfg('auto'), 'X', regions=REGS)
    assert info['applied'] == 'sky+star' and info['star_sky_applied']
    ss = info['star_sky']
    assert ss['n_nodes'] >= 2 and ss['consistent'] and ss['p'] > 0.01
    assert abs(info['zp_star_sky'] - 25.) < 3. * info['zp_star_sky_err'] + 1., ss
    # the spread over the telluric-fit star models (template families, smooth star) is in the constant's error
    assert ss['family'] and ss['zp_star_sky_err'] == pytest.approx(np.hypot(ss['err_fit'], ss['err_family']))
    # the applied correction is the distortion plus the constant, wherever the sky is measured
    for lam in (7950., 8190., 8520.):
        applied = float(sky_zeropoint.applied_dv(spec.meta, lam))
        assert applied == pytest.approx(_dv_true(lam) + 25., abs=3. * info['zp_star_sky_err'] + 3.), lam
    lam = np.array([8190., 8520.])
    term = wcorr.star_sky_term(info, spec, lam, _budget_cfg(), 'X')
    # no slit PA: s is fitted, and the term is the RMS of σ(a + s·D) at the measurements' wavelengths
    d = wcorr._dar_nodes(info, lam)
    var = info['zp_star_sky_err'] ** 2 + d ** 2 * ss['s_err'] ** 2 + 2. * d * ss['cov_as']
    assert info['zp_flags'] & wcorr.ZP_FLAGS['dar_pa_unknown'] and abs(ss['s']) < 3. * ss['s_err'] + 0.1
    assert term['value'] == pytest.approx(np.sqrt(np.mean(var))) and 'measured' in term['term']
    assert np.isfinite(term['prior'])  # the slit prior is reported even when the constant was measured


def test_auto_applies_constant_on_sky_tied_spectrum():
    """A spectrum already tied to the sky (no sky distortion; the star 25 km/s off it): the sky tests find nothing
    to correct, and 'auto' still applies the measured star - sky constant, alone ('star'); sky-if-needed does not"""
    flat = lambda w: 0. * w  # noqa: E731
    sky = _observed(dv_func=flat, with_sky=True).sky
    star = _observed(dv_func=lambda w: 25. + 0. * w)
    raw = Spectrum(star.wave, star.flux, star.sigma, None, {**star.meta, **SLIT_META}, 'synthetic', sky)
    spec, info = wcorr.correct(raw, raw, _budget_cfg('auto'), 'X', regions=REGS)
    assert info['zp_flags'] & wcorr.ZP_FLAGS['sky_not_needed'] and not info['zp_flags'] & wcorr.ZP_FLAGS['sky_applied']
    assert info['applied'] == 'star' and info['star_sky_applied']
    assert info['zp_flags'] & wcorr.ZP_FLAGS['star_sky_applied']
    assert abs(info['zp_star_sky'] - 25.) < 3. * info['zp_star_sky_err'] + 1.
    wc = spec.meta['wavelength_correction']
    assert wc['sky'] is None and wc['constant_kms'] == pytest.approx(info['zp_star_sky'])
    assert wc['constant_err'] == pytest.approx(info['zp_star_sky_err'])
    for lam in (7950., 8520.):  # the constant (plus the fitted DAR term) everywhere
        applied = float(sky_zeropoint.applied_dv(spec.meta, lam))
        assert applied == pytest.approx(25., abs=3. * info['zp_star_sky_err'] + 3.)
    # its error is sys_star_sky (measured), and sys_wavezp still carries the measured, unapplied sky curve's error
    term = wcorr.star_sky_term(info, spec, np.array([8190., 8520.]), _budget_cfg('auto'), 'X')
    assert 'measured' in term['term'] and term['value'] >= info['zp_star_sky_err'] - 1e-9
    assert np.isfinite(systematics.wavelength_zero_point(spec))
    _, info_s = wcorr.correct(raw, raw, _budget_cfg(), 'X', regions=REGS)
    assert info_s['applied'] == 'none' and not info_s['star_sky_applied']


def test_unmeasured_constant_uses_slit_prior(caplog):
    """No telluric constraint (the input is telluric-corrected): sky applied, sys_star_sky = the slit-centring prior"""
    raw = _star_and_sky(25.)
    cfg = _budget_cfg()
    cfg.input.telluric_corrected = True
    spec, info = wcorr.correct(raw, raw, cfg, 'X', regions=REGS)
    assert info['applied'] == 'sky' and not info['star_sky_applied'] and np.isnan(info['zp_star_sky'])
    at = np.array([8190., 7950., 8520.])
    term = wcorr.star_sky_term(info, spec, at, cfg, 'X')
    dc = wcorr._dar_nodes(info, at) - np.mean(wcorr._dar_nodes(info, at))
    dar_term = np.sqrt(np.mean(dc ** 2) / 3.)  # PA unknown: s uniform in [-1, 1]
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
    _, info2 = wcorr.correct(bare, bare, cfg, 'X', regions=REGS)
    caplog.set_level('WARNING')
    t2 = wcorr.star_sky_term(info2, bare, at, cfg, 'X')
    assert np.isnan(t2['value']) and t2['flags'] & wcorr.ZP_FLAGS['zp_unconstrained']
    assert 'unconstrained' in t2['term'] and 'absolute wavelength zero point is unconstrained' in caplog.text


@pytest.mark.parametrize('mode', ['sky', 'none'])
def test_measured_offset_value_never_enters_the_error(mode, monkeypatch):
    """A measured but unapplied star - sky constant (0 or 60 km/s) gives the same error terms: never its value"""
    terms = []
    for constant in (0., 60.):
        raw = _star_and_sky(constant)
        cfg = _budget_cfg(mode)
        cfg.calibration.telluric_source = 'telluric.fits'  # measured from the input itself (patched below)
        monkeypatch.setattr(wcorr, 'matching_object', lambda *a, _raw=raw, **k: _raw)
        spec, info = wcorr.correct(raw, raw, cfg, 'X', regions=REGS)
        assert not info['star_sky_applied'] and abs(info['zp_star_sky'] - constant) < 10.  # measured
        assert info['applied'] == ('sky' if mode == 'sky' else 'none')
        from rvfitter import systematics
        at = np.array([8190., 8520.])
        term = wcorr.star_sky_term(info, spec, at, cfg, 'X')
        terms.append((term['value'], systematics.wavelength_zero_point(spec, wave=at)))
    (s0, w0), (s60, w60) = terms
    assert s0 == pytest.approx(s60) and s0 < 40.  # the slit prior both times
    assert w0 == pytest.approx(w60, rel=1e-6)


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
