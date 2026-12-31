"""Line centring: injection–recovery pulls per profile, flags, the joint fit and J1745−1640."""
import logging
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.special import voigt_profile

import injection
import synth
from rvfitter import config, regions
from rvfitter.constants import C_KMS
from rvfitter.methods import REGISTRY, linecentre
from rvfitter.methods import _common as C
from rvfitter.types import Spectrum

log = logging.getLogger(__name__)
RV = 23.4
# intrinsic widths [km/s]: the Lorentzian is wide, so that it dominates the Gaussian LSF (c/R/2.355 ≈ 51 km/s)
WIDTH = {'gaussian': 15., 'voigt': 15., 'lorentzian': 100.}


def _template(profile: str, wave_range=(7500., 9000.)):
    """Rest-frame anchor lines with the given profile (depth 0.5) on a sloped continuum"""
    wave = np.exp(np.arange(np.log(wave_range[0] * 0.98), np.log(wave_range[1] * 1.02), 1. / 600_000))
    flux = 1. + 0.1 * (wave - wave.mean()) / (wave_range[1] - wave_range[0])
    s, g = profile != 'lorentzian', profile != 'gaussian'
    for c in synth.ANCHOR_LINES:
        if wave_range[0] < c < wave_range[1]:
            w = c * WIDTH[profile] / C_KMS
            flux *= 1. - 0.5 * voigt_profile(wave - c, s * w, g * w) / voigt_profile(0., s * w, g * w)
    return wave, flux


def _line_regions(spec):
    return regions.select(spec, methods=['linecentre'])['linecentre']


def _measure(spec, regs, **opts):
    cfg = injection.cfg_of({'methods': {'options': {'linecentre': opts}}})
    return linecentre.measure(spec, regs, cfg, rng=np.random.default_rng(0))


def test_registered_and_default():
    assert REGISTRY['linecentre'] is linecentre.measure
    assert 'linecentre' in config.Config().methods.enabled


@pytest.mark.parametrize('profile', sorted(linecentre.PROFILES))
def test_recovers_rv(profile):
    spec, _ = synth.make_spectrum(rv=RV, snr=300., template=_template(profile), rng=np.random.default_rng(1))
    res = _measure(spec, _line_regions(spec), profile=profile)
    assert res.n_regions >= 4
    assert abs(res.rv - RV) < 3. * res.rv_err and res.rv_err < 3.
    for m in res.measurements:
        assert m.diagnostics['profile'] == profile and len(m.diagnostics['rest_wave']) == 1


def test_joint():
    spec, _ = synth.make_spectrum(rv=RV, snr=30., template=_template('voigt'), rng=np.random.default_rng(2))
    regs = _line_regions(spec)
    per_line = _measure(spec, regs)
    joint = _measure(spec, regs, joint=True)
    assert len(joint.measurements) == 1 and joint.measurements[0].region.startswith('joint: ')
    assert set(joint.measurements[0].diagnostics['lines']) == {m.region for m in per_line.measurements}
    assert abs(joint.rv - RV) < 3. * joint.rv_err
    # the joint error matches the inverse-variance combination of the per-line errors
    ivar = 1. / np.sqrt(sum(m.rv_err ** -2 for m in per_line.measurements if not m.flag))
    assert joint.rv_err == pytest.approx(ivar, rel=0.25)


def test_failed_and_edge_lines_flagged():
    # high SNR, so that the edge window cannot settle on a noise dip instead
    spec, _ = synth.make_spectrum(rv=RV, snr=300., template=_template('gaussian'), rng=np.random.default_rng(3))
    regs = _line_regions(spec)
    line = regs[0]
    shift = 40.  # Å: a line-free copy of the window
    empty = replace(line, name='empty', wmin=line.wmin + shift, wmax=line.wmax + shift, centre=line.centre + shift,
                    continuum=tuple((a + shift, b + shift) for a, b in line.continuum))
    # the window ends 1 Å blueward of the true (redshifted) centre: the fit runs into the window edge
    edge = replace(line, name='edge', wmin=line.centre - 8., wmax=line.centre - 1.,
                   continuum=tuple(w for w in line.continuum if w[1] < line.centre))
    res = _measure(spec, [*regs, empty, edge], profile='gaussian')
    flags = {m.region: m.flag for m in res.measurements}
    assert flags['empty'] & (C.FLAG_FIT_FAILED | C.FLAG_EDGE)
    assert flags['edge'] & C.FLAG_EDGE
    assert abs(res.rv - RV) < 3. * res.rv_err  # the flagged lines are excluded


def test_unusable_inputs_raise():
    spec, _ = synth.make_spectrum(rv=RV, snr=30., template=_template('gaussian'), rng=np.random.default_rng(4))
    regs = _line_regions(spec)
    with pytest.raises(ValueError, match='profile'):
        _measure(spec, regs, profile='moffat')
    with pytest.raises(ValueError, match='no fittable line'):
        _measure(spec, [replace(r, continuum=()) for r in regs])


@pytest.mark.parametrize(('line', 'profile'), [('gaussian', 'gaussian'), ('lorentzian', 'voigt')])
def test_each_line_keeps_the_profile_that_describes_it(line, profile):
    """By default all three are fitted. The Voigt profile contains the Gaussian but does not win for being freer; a
    Lorentzian line seen through the (Gaussian) spectrograph is a Voigt profile"""
    spec, _ = synth.make_spectrum(rv=RV, snr=300., template=_template(line), rng=np.random.default_rng(1))
    res = _measure(spec, _line_regions(spec))
    chosen = [m.diagnostics['profile'] for m in res.measurements]
    assert chosen.count(profile) > len(chosen) / 2
    assert all(set(m.diagnostics['rv_profiles']) == set(linecentre.PROFILES) for m in res.measurements)
    assert abs(res.rv - RV) < 3. * res.rv_err


def _pulls(profile: str, n: int, seed: int = 100, **opts):
    """Pulls (RV − truth)/σ of the unflagged measurements (per line, or the joint one) over n synthetic spectra"""
    tpl = _template(profile)
    out = []
    for i in range(n):
        spec, _ = synth.make_spectrum(rv=RV, snr=30., template=tpl, rng=np.random.default_rng(seed + i))
        try:
            res = _measure(spec, _line_regions(spec), profile=profile, **opts)
        except ValueError as err:  # the noise hides every line of this spectrum: no RV, so no pull
            if 'none of the lines is detected' not in str(err):
                raise
            continue
        out += [(m.rv - RV) / m.rv_err for m in res.measurements if not m.flag]
    return np.array(out)


@pytest.mark.slow
@pytest.mark.parametrize(('profile', 'joint'), [(p, False) for p in sorted(linecentre.PROFILES)] + [('voigt', True)])
def test_pulls(profile, joint):
    """R 2500, SNR 30: the errors (fit covariance, √(χ²/ν) when > 1) are calibrated, per line and jointly"""
    pull = _pulls(profile, 200 if joint else 60, joint=joint)  # one pull per spectrum when joint
    log.info('%s%s: %d pulls, mean %.3f, std %.3f', profile, ' joint' if joint else '', len(pull), pull.mean(),
             pull.std(ddof=1))
    assert len(pull) > 190  # at least 4 lines per spectrum
    assert abs(pull.mean()) < 0.2
    assert 0.8 < pull.std(ddof=1) < 1.2


J1745 = Path('pypeit/R2500I/GTC54-15A0/OB0055/Science')


@pytest.mark.data
@pytest.mark.slow
def test_j1745(caplog):
    """J1745−1640: per-line and method RVs (reported, not tuned)"""
    from rvfitter import pipeline, results
    root = os.environ.get('RVFITTER_TESTDATA')
    if not root:
        pytest.skip('RVFITTER_TESTDATA not set')
    sci = Path(root) / J1745
    c = config.Config()
    c.input.telluric_corrected = True
    c.velocity_frame.correction = 'skip'
    c.velocity_frame.frame = 'heliocentric'
    c.input.resolution = 2602.
    c.methods.enabled = ['linecentre']
    c.calibration.sky_source = str(next(sci.glob('spec1d_*.fits')))
    obj = pipeline.run(c, [str(sci / 'DENISJ174534.6-164053_tellcorr.fits')], n_procs=1)[0]
    m = obj.methods['linecentre']
    total = float(results.to_table([obj]).iloc[0]['rv_total_err'])
    for x in m.measurements:
        log.info('%s: %.2f ± %.2f km/s (flag %d)', x.region, x.rv, x.rv_err, x.flag)
    log.info('%.2f ± %.2f km/s (total %.2f; z %.2f)', m.rv, m.rv_err, total,
             abs(m.rv - 26.2) / np.hypot(2.3, total))
    assert m.n_regions >= 3 and np.isfinite(m.rv) and np.isfinite(total)


def _blended(shift_aa: float = 0.6, ratio: float = 0.6):
    """Anchor lines each with a weaker companion `shift_aa` redward: a line shape a single profile fits off-centre"""
    wave, flux = _template('gaussian')
    for c in synth.ANCHOR_LINES:
        if 7500. < c < 9000.:
            w = c * WIDTH['gaussian'] / C_KMS
            flux *= 1. - 0.5 * ratio * np.exp(-0.5 * ((wave - c - shift_aa) / w) ** 2)
    return wave, flux


def test_default_is_model_free_and_shape_correction_opt_in(monkeypatch, caplog):
    """
    Blended lines bias the profile fit. The default never touches a template (model-free: shape_correction False in
    every measurement); the opt-in subtracts the offset measured on the noise-free template and adds the spread
    over its grid neighbours to each line's error
    """
    from rvfitter.methods import telluric_ref
    from rvfitter.types import Spectrum
    wave, flux = _blended()
    spec, _ = synth.make_spectrum(rv=RV, snr=500., template=(wave, flux), rng=np.random.default_rng(2))
    regs = _line_regions(spec)

    def no_templates(*a, **k):
        raise AssertionError('the default must not use templates')
    monkeypatch.setattr(telluric_ref, 'prior_template', no_templates)
    free = _measure(spec, regs, profile='gaussian')
    assert all(m.diagnostics['shape_correction'] is False for m in free.measurements)
    bias = free.rv - RV
    assert abs(bias) > 3. * free.rv_err  # the blends shift the model-free centres

    def tpl(f):
        return C.template_from_spectrum(Spectrum(wave, f, np.full_like(f, np.nan), None, {}, 'tpl'), 2500.,
                                        (spec.wave[0], spec.wave[-1]), label='blend')
    alt = _blended(ratio=0.5)[1]
    monkeypatch.setattr(telluric_ref, 'prior_template', lambda cfg, r, wr, opts=None: tpl(flux))
    monkeypatch.setattr(telluric_ref, 'neighbour_templates', lambda cfg, r, wr, opts=None: [tpl(alt)])
    caplog.set_level(logging.INFO, logger='rvfitter')
    on = _measure(spec, regs, profile='gaussian', shape_correction=True)
    assert 'template-dependent' in caplog.text
    assert abs(on.rv - RV) < 3. * on.rv_err and abs(on.rv - RV) < abs(bias) / 3.
    for m, m0 in zip(on.measurements, free.measurements, strict=True):
        d = m.diagnostics
        assert d['shape_correction'] and d['shape_spread'] > 0. and m.rv_err > m0.rv_err
        assert m.rv == pytest.approx(m0.rv - d['shape_offset'])


def test_lines_not_for_line_centring():
    """The catalogue keeps blended lines, and lithium, out of line centring"""
    from rvfitter.features import features
    blocked = {'K I 11776', 'Fe I 11886', 'Fe I 11887', 'Li I 6710'}
    assert {f.name for f in features() if f.kind == 'line' and not f.line_centring} == blocked
    spec, _ = synth.make_spectrum(rv=RV, snr=300., wave_range=(11600., 12600.), rng=np.random.default_rng(1))
    names = {r.name for r in regions.select(spec, teff=2000., methods=['linecentre'])['linecentre']}
    assert 'K I 11693' in names and 'K I 11776' not in names


@pytest.mark.parametrize(('resolution', 'used'), [(2602., False), (8000., True)])
def test_cs_8946_needs_the_resolution_to_part_from_its_blend(resolution, used):
    spec, _ = synth.make_spectrum(rv=RV, resolution=resolution, snr=300., wave_range=(8400., 9000.),
                                  rng=np.random.default_rng(1))
    names = {r.name for r in regions.select(spec, teff=2000., methods=['linecentre'])['linecentre']}
    assert 'Cs I 8523' in names and ('Cs I 8946' in names) == used


def test_a_line_that_is_not_there_is_not_measured():
    """Noise in the window of a line the star lacks is flagged, not given a velocity; without any line, the method says
    that it found none, which is no evidence against another method's velocity"""
    spec, _ = synth.make_spectrum(rv=RV, snr=50., template=_template('gaussian'), rng=np.random.default_rng(1))
    lines = _line_regions(spec)
    gone = spec.flux.copy()
    noise = np.random.default_rng(2).normal(1., 1. / 50., len(gone))
    absent = lines[0]
    lo, hi = (f([w for a in [(absent.wmin, absent.wmax), *absent.continuum] for w in a]) for f in (min, max))
    here = (spec.wave >= lo) & (spec.wave <= hi)
    gone[here] = (np.median(gone[here]) * noise)[here]
    by = {m.region: m for m in _measure(replace(spec, flux=gone), lines).measurements}
    assert by[absent.name].flag & C.FLAG_FIT_FAILED and by[absent.name].diagnostics['detection'] < linecentre.DETECTION
    assert any(not m.flag for m in by.values())
    with pytest.raises(ValueError, match='none of the lines is detected'):
        _measure(replace(spec, flux=np.median(spec.flux) * noise), lines)


def test_line_outside_its_window():
    """A line shifted out of its window: the fit stops at the velocity bound, flagged with a finite error, never 0;
    further out nothing is detected"""
    def shifted(rv):
        spec, _ = synth.make_spectrum(rv=rv, snr=100., template=_template('gaussian'), rng=np.random.default_rng(1))
        return spec
    lines = _line_regions(shifted(0.))
    hits = [m for m in _measure(shifted(350.), lines).measurements if m.flag & C.FLAG_EDGE]
    assert hits and all(np.isfinite(m.rv_err) and m.rv_err >= 100. for m in hits)
    with pytest.raises(ValueError, match='none of the lines is detected'):
        _measure(shifted(900.), lines)


def test_low_resolution_windows_follow_the_star():
    """A blend beside each line shifts its RV equally at every velocity of the star, as the windows move with it"""
    wave, flux = _template('gaussian')
    for c in synth.ANCHOR_LINES:
        flux = flux * (1. - 0.2 * np.exp(-0.5 * ((wave - c * (1. + 350. / C_KMS)) / 0.5) ** 2))
    offsets = []
    for rv in (-120., 0., 120.):
        spec, _ = synth.make_spectrum(rv=rv, snr=1e4, template=(wave, flux), rng=np.random.default_rng(1))
        offsets.append(_measure(spec, _line_regions(spec)).rv - rv)
    assert np.ptp(offsets) < 2.


@pytest.mark.parametrize('rv', [-180., 0., 95.])
def test_high_resolution_finds_a_fast_star(rv):
    """At R 40 000 a window at rest is ±7 km/s wide: the lines are searched for the star's velocity first"""
    spec, _ = synth.make_spectrum(rv=rv, snr=40., resolution=40000., template=_template('gaussian'),
                                  rng=np.random.default_rng(3))
    res = _measure(spec, _line_regions(spec))
    assert abs(res.rv - rv) < 4. * res.rv_err + 0.3 and res.rv_err < 2.


def test_high_resolution_windows_keep_to_the_core():
    """A blend in the wing of every pressure-broadened line does not move the line's core"""
    wave, flux = _template('lorentzian')
    for c in synth.ANCHOR_LINES:
        flux = flux * (1. - 0.1 * np.exp(-0.5 * ((wave / c - 1. - 130. / C_KMS) * C_KMS / 15.) ** 2))
    spec, _ = synth.make_spectrum(rv=RV, resolution=20_000., snr=500., template=(wave, flux),
                                  rng=np.random.default_rng(1))
    assert abs(_measure(spec, _line_regions(spec)).rv - RV) < 2.


def test_high_resolution_without_lines_has_no_velocity():
    wave, _ = _template('gaussian')
    spec, _ = synth.make_spectrum(rv=0., snr=40., resolution=40000., template=(wave, np.ones_like(wave)),
                                  rng=np.random.default_rng(3))
    with pytest.raises(ValueError, match='do not show the velocity'):
        _measure(spec, _line_regions(spec))


@pytest.mark.data
@pytest.mark.slow
def test_j1745_rereduced():
    """J1745−1640 on the re-reduced spectra (examples/gtc_osiris_rereduced): the science value, 27.1 km/s
    (literature 26.2 ± 2.3), line centring + the template fit, star-sky and sky-tie
    errors from the reduction headers. Pinned to catch change, not tuned.
    It was 29.3 with the line windows at rest: moved to the star, the K I lines give 31 and 36 km/s, not 37 and 41, and
    Na I 8197 (54) has too few unmasked pixels. It was 27.0 with a Voigt profile for every
    line, not the best of three."""
    from rvfitter import pipeline, results, templates
    ex = Path(__file__).parent.parent / 'examples' / 'gtc_osiris_rereduced'
    if not os.environ.get('RVFITTER_TESTDATA') or not (templates.cache_dir() / 'bt-settl-cifist').is_dir():
        pytest.skip('RVFITTER_TESTDATA not set, or the template grid is not in the cache (RVFITTER_CACHE)')
    c = config.load(ex / 'rvfitter.toml')
    obj = pipeline.run(c, [str(ex / 'DENISJ174534.6-164053_tellcorr.fits')], n_procs=1)[0]
    row = results.to_table([obj]).iloc[0]
    assert float(row['rv_adopted']) == pytest.approx(27.13, abs=0.1)
    assert float(row['rv_adopted_err']) == pytest.approx(5.75, abs=0.1)
    assert float(row['rv_total_err']) == pytest.approx(7.77, abs=0.1)


def test_a_band_is_not_a_line():
    """A dip at Rb I 7802 as deep as the molecular bands around it is not a line, however well it is detected; the
    same dip in a smooth spectrum is one"""
    wave = np.exp(np.arange(np.log(7600.), np.log(8000.), 1. / 7800.))
    velocity = C_KMS * np.log(wave / 7802.41)
    dip = 1. - 0.3 * np.exp(-0.5 * (velocity / 80.) ** 2)
    rng = np.random.default_rng(4)
    places = [v for v in np.arange(-3600., 3601., 400.) if v]
    bands = np.prod([1. - d * np.exp(-0.5 * ((velocity - v) / 80.) ** 2)
                     for v, d in zip(places, rng.uniform(0.1, 0.5, len(places)), strict=True)], axis=0)
    region = regions.Region('Rb I 7802', 'line', 7797., 7808., centre=7802.41,
                            continuum=((7789., 7796.), (7809., 7816.)), reason='test')
    for flux, found in ((dip, True), (dip * bands, False)):
        spec = Spectrum(wave, flux, np.full(len(wave), 0.005), 2600., {}, 'x')
        trial, sigmas = linecentre._stands_out(spec, region, [], 2600.)
        assert (np.interp(0., trial, sigmas) >= linecentre.STANDS_OUT) == found
