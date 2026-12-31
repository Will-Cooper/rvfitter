"""Tests for rvfitter.features and rvfitter.regions"""
import dataclasses
import logging

import numpy as np
import pytest

from rvfitter.features import features, load_catalogue
from rvfitter.regions import SelectOptions, der_snr, select, signal_refusal
from rvfitter.types import Spectrum
from synth import make_spectrum

METHODS = ['linecentre', 'ccf', 'template_fit', 'forward_mcmc', 'telluric_ref']


def _synth(wave_range, R=2500., snr=60., **kw):
    spec, _ = make_spectrum(0., R, snr, wave_range=wave_range, rng=np.random.default_rng(3), **kw)
    return spec


def _inside(spec, regions):
    return all(r.wmin >= spec.wmin and r.wmax <= spec.wmax for r in regions)


def test_catalogue_loads_and_is_cached():
    t = load_catalogue()
    assert {'name', 'species', 'kind', 'wave_vac', 'wmin', 'wmax', 'teff_min', 'teff_max', 'r_min', 'rest_ref',
            'caveat'} <= set(t.colnames)
    assert set(t['kind']) == {'line', 'band', 'bandhead', 'telluric'}
    assert features() is features()
    kI = next(f for f in features() if f.name == 'K I 7701')
    assert kI.core_only and kI.teff_ok(2000.) and not kI.teff_ok(500.)
    assert all(f.rest_ref for f in features())


def test_der_snr():
    rng = np.random.default_rng(0)
    f = 100. + rng.normal(0., 2., 5000)
    assert der_snr(f) == pytest.approx(50., rel=0.1)
    assert np.isnan(der_snr(np.ones(3)))


def test_optical_only():
    spec = _synth((7400., 9000.))
    res = select(spec, teff=1800., methods=METHODS)
    names = [r.name for r in res['linecentre']]
    assert {'Rb I 7802', 'Rb I 7949', 'Na I 8185', 'Cs I 8523'} <= set(names) and 'Na I 8197' not in names  # a blend
    assert not any(n.startswith(('K I 11', 'K I 12', 'Al', 'Fe')) for n in names)
    for m, regs in res.items():
        assert _inside(spec, regs), m
        assert all(r.reason for r in regs)
    for r in res['linecentre']:
        assert r.centre is not None and r.wmin < r.centre < r.wmax
    assert res['ccf'] and res['template_fit']
    assert res['telluric_ref'] == []  # R=2500 is below every telluric r_min


def test_nir_only():
    spec = _synth((10000., 13500.))
    res = select(spec, teff=1800., methods=METHODS)
    names = {r.name for r in res['linecentre']}
    assert {'K I 11693', 'K I 12436', 'K I 12526'} <= names and 'K I 11776' not in names  # a blend
    assert 'Na I 11385' not in names  # inside the 1.11-1.16 um water band
    assert not any(n.startswith(('Rb', 'Cs')) for n in names)
    for regs in res.values():
        assert _inside(spec, regs)
    # the 1.11-1.16 um water band is masked out of the spans
    for r in res['ccf']:
        assert not (r.wmin < 11600. and r.wmax > 11100.)


def test_combined():
    spec = _synth((7400., 13500.), snr=80.)
    res = select(spec, teff=1800., methods=['linecentre', 'ccf'])
    names = {r.name for r in res['linecentre']}
    assert {'Rb I 7802', 'K I 11693', 'Al I 13127'} - {'Al I 13127'} <= names
    assert any(r.wmax < 9000. for r in res['ccf']) and any(r.wmin > 9900. for r in res['ccf'])


def test_telluric_masking_and_strictness():
    spec = _synth((7400., 9000.))
    std = {r.name for r in select(spec, teff=1800., methods=['linecentre'])['linecentre']}
    assert 'K I 7701' not in std and 'K I 7667' not in std  # in the O2 A band
    off = {r.name for r in select(spec, teff=1800., methods=['linecentre'],
                                  options=SelectOptions(telluric='off'))['linecentre']}
    assert {'K I 7701', 'K I 7667'} <= off
    strict = {r.name for r in select(spec, teff=1800., methods=['linecentre'],
                                     options=SelectOptions(telluric='strict'))['linecentre']}
    assert strict <= std
    assert 'Cs I 8946' not in strict  # next to the strong 8950-9900 A water band
    # spans never overlap the O2 A band
    for r in select(spec, methods=['ccf'])['ccf']:
        assert r.wmax <= 7592. or r.wmin >= 7702.
    with pytest.raises(ValueError):
        select(spec, methods=['ccf'], options=SelectOptions(telluric='bogus'))


def test_unmasked_telluric_overlap_is_reported(caplog):
    """The Na I doublet sits in the weak H2O 8200 band, left unmasked: named in the reason and logged, with one
    WARNING for the spectrum unless it is telluric-corrected; Rb I 7802 is clear of every band"""
    spec = _synth((7400., 9000.))
    with caplog.at_level(logging.INFO, logger='rvfitter.regions'):
        res = select(spec, teff=1800., methods=['linecentre', 'template_fit'])
    lines = {r.name: r for r in res['linecentre']}
    assert 'H2O 8200' in lines['Na I 8185'].reason and 'telluric band' not in lines['Rb I 7802'].reason
    assert any('H2O 8200' in r.reason for r in res['template_fit'])
    assert any('unmasked telluric band' in r.getMessage() for r in caplog.records)
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warned) == 1 and 'Na I 8185' in warned[0] and 'Rb I 7802' not in warned[0]
    caplog.clear()
    with caplog.at_level(logging.INFO, logger='rvfitter.regions'):
        select(spec, teff=1800., methods=['linecentre'], options=SelectOptions(telluric_corrected=True))
    assert any('unmasked telluric band' in r.getMessage() for r in caplog.records)
    assert not any(r.levelno == logging.WARNING for r in caplog.records)


def test_continuum_windows_are_feature_free():
    spec = _synth((7400., 9000.))
    for r in select(spec, teff=1800., methods=['linecentre'])['linecentre']:
        assert r.continuum
        for lo, hi in r.continuum:
            assert hi <= r.wmin or lo >= r.wmax
            assert spec.wmin <= lo < hi <= spec.wmax


def test_low_resolution_drops_high_r_lines():
    wr = (10000., 13500.)
    hi = {r.name for r in select(_synth(wr, R=6000.), teff=2500., methods=['linecentre'])['linecentre']}
    lo = {r.name for r in select(_synth(wr, R=1200.), teff=2500., methods=['linecentre'])['linecentre']}
    assert any(n.startswith('Fe I') for n in hi)
    assert not any(n.startswith('Fe I') for n in lo)
    assert not any(n.startswith('Na I') for n in lo)  # r_min 1500
    assert lo & {'K I 11693', 'K I 12436'}


def test_teff_prior():
    spec = _synth((7400., 9000.))
    cool = {r.name for r in select(spec, teff=900., methods=['linecentre'])['linecentre']}
    assert not cool  # all optical alkali lines are for Teff >= 1200 K
    none = {r.name for r in select(spec, teff=None, methods=['linecentre'])['linecentre']}
    assert 'Rb I 7802' in none


def test_gaps_and_nan(caplog):
    spec = _synth((7400., 9000.))
    flux = spec.flux.copy()
    i = np.searchsorted(spec.wave, 7802.4)
    flux[i - 20:i + 20] = np.nan  # NaN gap on Rb I 7802
    wave = spec.wave.copy()
    j = np.searchsorted(wave, 8523.)
    wave[j:] += 40.  # chip gap just before Cs I 8523 (jump of 40 A >> 5x the step)
    s2 = Spectrum(wave, flux, spec.sigma, spec.resolution, spec.meta, 'x')
    names = {r.name for r in select(s2, teff=1800., methods=['linecentre'])['linecentre']}
    assert 'Rb I 7802' not in names and 'Rb I 7949' in names
    res = select(s2, teff=1800., methods=['ccf'])['ccf']
    for r in res:  # no span straddles the gaps
        assert not (r.wmin < 7802. < r.wmax) and not (r.wmin < 8520. < r.wmax)


def test_overrides_on_top_of_auto():
    spec = _synth((7400., 9000.))
    auto = select(spec, teff=1800., methods=['linecentre', 'ccf'])
    names = [r.name for r in auto['linecentre']]
    assert 'Rb I 7802' in names and 'Cs I 8523' in names
    ov = {'linecentre': [{'name': 'Rb I 7802', 'kind': 'line', 'wmin': 7798., 'wmax': 7806., 'centre': 7802.4148},
                         {'name': 'mine', 'kind': 'line', 'wmin': 8300., 'wmax': 8310., 'centre': 8305.},
                         {'name': 'Cs I 8523', 'remove': True},
                         {'name': 'K I 7701', 'kind': 'line', 'wmin': 7695., 'wmax': 7705.}],  # centre from catalogue
          'ccf': [(8000., 8500.)]}
    res = select(spec, teff=1800., methods=['linecentre', 'ccf'], overrides=ov)
    new = {r.name: r for r in res['linecentre']}
    assert 'Cs I 8523' not in new and 'mine' in new
    assert new['Rb I 7802'].reason == 'user override'
    assert (new['Rb I 7802'].wmin, new['Rb I 7802'].wmax) == (7798., 7806.)
    assert new['K I 7701'].centre == pytest.approx(7701.0835)
    assert new['Rb I 7949'].reason != 'user override'  # untouched auto regions stay
    assert new['mine'].continuum  # feature-free continuum is built for line overrides
    assert len(res['ccf']) == len(auto['ccf']) + 1 and res['ccf'][-1].reason.startswith('user override')
    # removing something not selected only warns
    select(spec, methods=['linecentre'], overrides={'linecentre': [{'name': 'nothing', 'remove': True}]})


def test_line_override_needs_centre():
    spec = _synth((7400., 9000.))
    with pytest.raises(ValueError, match='centre'):
        select(spec, methods=['linecentre'], overrides={'linecentre': [{'name': 'x', 'kind': 'line', 'wmin': 8000.,
                                                                       'wmax': 8010.}]})
    with pytest.raises(ValueError, match='centre'):
        select(spec, methods=['linecentre'], overrides={'linecentre': [(8000., 8010.)]})


def test_override_outside_coverage_warns(caplog):
    spec = _synth((7400., 9000.))
    with caplog.at_level(logging.WARNING):
        res = select(spec, methods=['ccf'], overrides={'ccf': [(20000., 21000.), (8900., 9500.)]})
    assert res['ccf'][-1].wmax == pytest.approx(spec.wmax)
    assert any('outside the coverage' in r.message for r in caplog.records)


def test_options_from_config():
    class Cfg:
        min_snr = 7.
        telluric_strictness = 'strict'

    o = SelectOptions.from_config(Cfg())
    assert (o.snr_min, o.telluric) == (7., 'strict')
    o = SelectOptions.from_config({'min_snr': 4., 'k_line': 3.})
    assert (o.snr_min, o.k_line, o.telluric) == (4., 3., 1.)
    spec = _synth((7400., 9000.))
    assert select(spec, teff=1800., methods=['linecentre'], options=Cfg())['linecentre'] == select(
        spec, teff=1800., methods=['linecentre'], options=SelectOptions(snr_min=7., telluric='strict'))['linecentre']


def test_missing_band_never_raises(caplog):
    # no catalogued feature in 5000-5500 A; all-NaN spectrum; unknown resolution; unknown method
    wave = np.linspace(5000., 5500., 400)
    spec = Spectrum(wave, np.ones(400) + np.random.default_rng(0).normal(0, 0.01, 400), np.full(400, 0.01), 2000.)
    with caplog.at_level(logging.WARNING):
        res = select(spec, teff=1500., methods=METHODS + ['mystery'])
    assert res['linecentre'] == [] and res['telluric_ref'] == []
    assert any(r.levelno == logging.WARNING for r in caplog.records)
    nan = Spectrum(wave, np.full(400, np.nan), np.full(400, np.nan), 2000.)
    assert all(v == [] for v in select(nan, methods=METHODS).values())
    unknown_r = (lambda s: Spectrum(s.wave, s.flux, s.sigma))(_synth((7400., 9000.)))
    assert select(unknown_r, teff=1800., methods=['linecentre'])['linecentre']


def test_low_snr_drops():
    spec = _synth((7400., 9000.), snr=1.5)
    assert select(spec, teff=1800., methods=['linecentre'])['linecentre'] == []


def test_ranking_and_logging(caplog):
    spec = _synth((7400., 9000.), snr=100.)
    with caplog.at_level(logging.DEBUG, logger='rvfitter.regions'):
        res = select(spec, teff=1800., methods=['linecentre'])
    sig = [float(r.reason.split('sigma_RV~')[1].split()[0]) for r in res['linecentre']]
    assert sig == sorted(sig)
    assert any(r.levelno == logging.INFO and 'linecentre' in r.message for r in caplog.records)
    assert any(r.levelno == logging.DEBUG and 'selected' in r.message for r in caplog.records)
    # airmass deepens the water bands: a high-airmass spectrum cannot gain lines
    hi = Spectrum(spec.wave, spec.flux, spec.sigma, spec.resolution, {'airmass': 2.5}, 'x')
    assert {r.name for r in select(hi, teff=1800., methods=['linecentre'])['linecentre']} <= {
        r.name for r in res['linecentre']}


def test_strictness_float_and_aliases():
    spec = _synth((7400., 9000.))

    def names(**kw):
        return {r.name for r in select(spec, teff=1800., methods=['linecentre'],
                                       options=SelectOptions(**kw))['linecentre']}

    assert names(telluric=1.) == names(telluric='standard')
    assert names(telluric=0.) == names(telluric='off') and 'K I 7701' in names(telluric=0.)
    assert names(telluric=2.) == names(telluric='strict')
    assert names(telluric=0.5) == names(telluric='loose')
    assert names(telluric=3.) <= names(telluric=1.) <= names(telluric=0.5) <= names(telluric=0.)
    with pytest.raises(ValueError):
        select(spec, methods=['ccf'], options=SelectOptions(telluric=-1.))


def test_real_config_regions():
    """The repository's own Config().regions (P1) must be accepted"""

    Config = pytest.importorskip('rvfitter.config').Config
    cfg = Config().regions
    spec = _synth((7400., 13500.))
    res = select(spec, teff=1800., methods=['linecentre', 'ccf', 'template_fit'], overrides=cfg.overrides, options=cfg)
    assert res['linecentre'] and res['ccf']
    o = SelectOptions.from_config(cfg)
    assert (o.snr_min, o.telluric, o.cont_fwhm) == (cfg.min_snr, cfg.telluric_strictness, cfg.continuum_fwhm)


def test_config_region_options_take_effect():
    """options_for (the pipeline's and the systematics' one source) passes every regions setting; the defaults
    are the options the pipeline used before max_regions and continuum_fwhm were passed, so results do not change"""
    from rvfitter import config, pipeline
    from rvfitter.regions import options_for
    cfg = config.Config()
    assert options_for(cfg) == SelectOptions(snr_min=5.)
    cfg.regions.max_regions, cfg.regions.continuum_fwhm, cfg.input.telluric_corrected = 1, 4., True
    o = options_for(cfg)
    assert (o.max_regions, o.cont_fwhm, o.telluric_corrected) == (1, 4., True)
    res = pipeline.region_selector(cfg, ['linecentre', 'ccf'])(_synth((7400., 13500.)))
    assert res['linecentre'] and all(len(v) == 1 for v in res.values())


def test_feature_windows_end_where_vsini_is_freed():
    from rvfitter import config
    assert SelectOptions().template_windows_r_max == config.REGIME_EDGES[0]


def test_telluric_corrected_relaxes_only_o2_for_lines():
    """H2O stays masked for spans and lines on a telluric-corrected spectrum; only O2 is relaxed, for lines only"""
    spec = _synth((7300., 10100.), snr=100.)
    tell = [f for f in features() if f.kind == 'telluric' and f.wmin < spec.wmax and f.wmax > spec.wmin]
    h2o = [f for f in tell if f.species == 'H2O' and f.depth >= 0.3]
    o2 = [f for f in tell if f.species == 'O2']
    assert h2o and o2

    def covers(regs, f):
        centre = 0.5 * (f.wmin + f.wmax)
        return any(r.wmin < centre < r.wmax for r in regs)

    for corrected in (False, True):
        sel = select(spec, teff=2000., methods=['ccf', 'linecentre'],
                     options=SelectOptions(telluric_corrected=corrected))
        assert not any(covers(sel['ccf'], f) or covers(sel['linecentre'], f) for f in h2o), corrected
        assert not any(covers(sel['ccf'], f) for f in o2), corrected
    off = select(spec, teff=2000., methods=['linecentre'], options=SelectOptions())['linecentre']
    on = select(spec, teff=2000., methods=['linecentre'], options=SelectOptions(telluric_corrected=True))['linecentre']
    in_o2 = lambda rs: [r.name for r in rs if any(f.wmin <= r.centre <= f.wmax for f in o2)]  # noqa: E731
    assert not in_o2(off) and in_o2(on)


def test_template_windows_features_vs_full():
    """Template methods get windows around well-modelled features at low R, full spans otherwise"""
    spec = _synth((7300., 10100.), snr=100.)
    good = {f.name for f in features() if f.model_fidelity == 'good'}
    feat = select(spec, teff=2000., methods=['ccf', 'template_fit'], options=SelectOptions())
    full = select(spec, teff=2000., methods=['ccf'], options=SelectOptions(template_windows='full'))
    assert feat['ccf'] and feat['template_fit']
    for r in feat['ccf']:
        assert set(r.name.split(' ', 1)[1].split('+')) <= good, r.name
        assert ctx_resel(r, spec.resolution) <= 2 * SelectOptions().template_window_resel + 1 + 30  # merged pairs
    assert sum(r.wmax - r.wmin for r in full['ccf']) > sum(r.wmax - r.wmin for r in feat['ccf'])
    high = _synth((8000., 8600.), R=20000., snr=100.)
    assert select(high, teff=2000., methods=['ccf'])['ccf'][0].name.startswith('CCF ')  # spans at high R
    assert not select(high, teff=2000., methods=['ccf'])['ccf'][0].name[4:].startswith(('Rb', 'Cs', 'Na', 'K '))
    with pytest.raises(ValueError):
        select(spec, methods=['ccf'], options=SelectOptions(template_windows='bands'))


def test_lithium_is_a_centred_line_but_no_template_window():
    """Li I 6710 at R 3000 and 2600 K (a DESI late-M dwarf): line centring may try it, the template methods do not"""
    spec = _synth((6400., 8600.), R=3000., snr=100.)
    sel = select(spec, teff=2600., methods=['template_fit', 'ccf', 'linecentre'], options=SelectOptions())
    assert 'Li I 6710' in {r.name for r in sel['linecentre']}
    assert not [r.name for m in ('template_fit', 'ccf') for r in sel[m] if 'Li I' in r.name]
    assert [r.name for r in sel['template_fit']] == ['BAND Na I 8185+Na I 8197']


def ctx_resel(region, resolution):
    return resolution * np.log(region.wmax / region.wmin)


def test_model_fidelity_column():
    f = {x.name: x for x in features()}
    assert f['K I 7667'].model_fidelity == 'good' and f['TiO 7591'].model_fidelity == 'poor'
    assert f['O2 A'].model_fidelity == 'n/a'
    assert f['Li I 6710'].model_fidelity == 'poor'  # the grids keep their lithium; most field dwarfs have not
    assert {x.model_fidelity for x in features()} == {'good', 'poor', 'n/a'}


def test_unknown_resolution_is_estimated_as_io_does():
    from rvfitter import io
    from rvfitter.regions import _Context
    spec = _synth((7600., 7800.))
    spec = Spectrum(spec.wave, spec.flux, spec.sigma, None, spec.meta)
    assert _Context(spec, SelectOptions()).R == io.estimate_resolution(spec.wave)


def test_a_spectrum_without_signal_is_refused_in_plain_words():
    spec = _synth((7400., 9000.))
    opts = SelectOptions()
    assert signal_refusal(spec, teff=1800., method='linecentre', options=opts) is None
    noise = dataclasses.replace(spec, flux=np.random.default_rng(1).normal(0.5, 1., len(spec.flux)))
    why = signal_refusal(noise, teff=1800., method='linecentre', options=opts)
    assert why.startswith('too little signal: the S/N is 0.')
    empty = _synth((9950., 10050.))  # no line there at any S/N: not a question of signal
    assert signal_refusal(empty, teff=3800., method='linecentre', options=opts) is None


def test_prior_refusal_names_the_prior_and_features():
    """A prior that empties linecentre fails it, naming the prior and the features with their Teff ranges"""
    from rvfitter import config, pipeline
    from rvfitter.regions import prior_refusal
    spec = _synth((7400., 9000.))
    assert prior_refusal(spec, teff=None, method='linecentre') is None
    assert prior_refusal(spec, teff=1800., method='linecentre') is None  # the prior leaves lines
    assert prior_refusal(_synth((9950., 10050.)), teff=3800., method='linecentre') is None  # no lines at all
    why = prior_refusal(spec, teff=3800., method='linecentre')
    assert 'Teff prior 3800 K' in why and 'Na I 8185 (1300-3650 K)' in why
    cfg = config.Config()
    cfg.templates.teff_prior = 3800.
    failures = []
    sel = select(spec, teff=3800., methods=['linecentre'])
    pipeline._run_methods(spec, sel, ['linecentre'], cfg, None, None, {'linecentre': np.random.default_rng(1)}, 'x',
                          None, failures)
    assert failures == [('x linecentre', f'ValueError: {why}')]
