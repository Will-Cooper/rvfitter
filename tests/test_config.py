"""Tests for rvfitter.config: round trips, validation messages, hashing and regime defaults."""
import numpy as np
import pytest

from rvfitter import config
from rvfitter.config import Config, ConfigError, default_for, regime_for
from rvfitter.types import Spectrum


def _full() -> Config:
    cfg = Config(seed=42)
    cfg.input.paths = ['a.fits', 'dir/']
    cfg.input.medium = 'air'
    cfg.input.medium_method = 'edlen'
    cfg.input.hdu = 'SPAT0168-SLIT0457-DET02'
    cfg.input.resolution = 2500.
    cfg.velocity_frame.correction = 'skip'
    cfg.velocity_frame.frame = 'heliocentric'
    cfg.velocity_frame.overrides = {'ra': 266.4, 'dec': -16.6, 'mjd': 57238.1, 'site': 'GTC'}
    cfg.grouping.override = {'a.fits': 'Star A', 'b': 'Star A'}
    cfg.templates.local_dir = '/tmp/t'
    cfg.templates.medium = 'air'
    cfg.templates.teff_range = (1500., 2500.)
    cfg.templates.teff_prior = 1900.
    cfg.templates.logg_prior = 5.
    cfg.methods.enabled = ['template_fit', 'ccf']
    cfg.methods.options = {'ccf': {'oversample': 5, 'mask': [1.0, 2.0], 'sub': {'x': True}}}
    cfg.regions.overrides = {'ccf': [{'name': 'K I', 'kind': 'line', 'wmin': 7660., 'wmax': 7710., 'centre': 7701.,
                                      'continuum': [[7600., 7650.], [7720., 7760.]]},
                                     {'name': 'bad', 'remove': True}]}
    cfg.regions.telluric_strictness = 1.5
    cfg.combine.tau_scale = 2.
    cfg.combine.systematic_floor = 1.5
    cfg.parallel.n_procs = 3
    cfg.output.formats = ['csv', 'html']
    cfg.output.medium = 'air'
    return cfg


def test_round_trip(tmp_path):
    cfg = _full()
    config.dump(cfg, tmp_path / 'c.toml')
    back = config.load(tmp_path / 'c.toml')
    assert config.loads(config.dumps(cfg)) == cfg  # the text round trip is exact
    assert back.input.paths == [str(tmp_path / p) for p in cfg.input.paths]  # file locations: relative to the TOML
    assert back.hash() == cfg.hash()  # ...and not part of the analysis hash
    assert isinstance(back.templates.teff_range, tuple)
    assert back.regions.overrides['ccf'][0]['continuum'] == [[7600., 7650.], [7720., 7760.]]
    assert back.grouping.override == {'a.fits': 'Star A', 'b': 'Star A'}


def test_default_round_trip_and_loads(tmp_path):
    cfg = Config()
    config.dump(cfg, tmp_path / 'd.toml')
    back = config.load(tmp_path / 'd.toml')
    assert back.output.path == str(tmp_path / 'results.csv') and back.hash() == cfg.hash()
    assert config.loads(config.dumps(cfg)) == cfg
    assert config.loads('') == cfg  # everything has a default


def test_relative_locations_follow_the_toml(tmp_path):
    (tmp_path / 'run').mkdir()
    (tmp_path / 'run' / 'c.toml').write_text('[input]\npaths = ["s.fits", "/abs/t.fits"]\n'
                                            '[calibration]\nsky_source = "sky.fits"\n'
                                            '[templates]\nlocal_dir = {bt = "grids/bt"}\n')
    cfg = config.load(tmp_path / 'run' / 'c.toml')
    base = tmp_path / 'run'
    assert cfg.input.paths == [str(base / 's.fits'), '/abs/t.fits']
    assert cfg.calibration.sky_source == str(base / 'sky.fits')
    assert cfg.templates.local_dir == {'bt': str(base / 'grids/bt')}
    moved = config.loads((tmp_path / 'run' / 'c.toml').read_text())
    assert moved.hash() == cfg.hash()  # where the files are does not change the analysis


def test_file_qualified_object_selectors_follow_the_toml(tmp_path):
    (tmp_path / 'c.toml').write_text('[input]\npaths = ["night.fits"]\nobjects = ["night.fits[1]", "1229_9", 2]\n')
    cfg = config.load(tmp_path / 'c.toml')
    assert cfg.input.objects == [f'{tmp_path / "night.fits"}[1]', '1229_9', 2]


def test_relative_locations_in_refits_and_grouping(tmp_path):
    (tmp_path / 'c.toml').write_text('[input]\npaths = ["night1/a.fits"]\n'
                                     '[grouping.override]\n"night1/a.fits" = "X"\n"b.fits" = "Y"\n'
                                     '[[refits]]\nobject = "X"\npatch = {calibration = {sky_source = "s.fits"}}\n')
    cfg = config.load(tmp_path / 'c.toml')
    assert cfg.grouping.override == {str(tmp_path / 'night1/a.fits'): 'X', 'b.fits': 'Y'}
    assert cfg.refits[0]['patch']['calibration']['sky_source'] == str(tmp_path / 's.fits')


def test_hash_properties():
    a, b = Config(), Config()
    assert len(a.hash()) == 64 and a.hash() == b.hash()
    b.seed = 1
    assert a.hash() != b.hash()
    c = Config()
    c.methods.options = {'ccf': {'b': 1, 'a': 2}}
    d = Config()
    d.methods.options = {'ccf': {'a': 2, 'b': 1}}
    assert c.hash() == d.hash()  # canonical: key order does not matter


def test_partial_file_uses_defaults(tmp_path):
    (tmp_path / 'p.toml').write_text('seed = 7\n[methods]\nenabled = ["ccf"]\n')
    cfg = config.load(tmp_path / 'p.toml')
    assert cfg.seed == 7 and cfg.methods.enabled == ['ccf'] and cfg.input.medium == 'auto'


def test_velocity_overrides():
    cfg = Config()
    assert cfg.velocity_frame.overrides == {} and cfg.grouping.override is None
    cfg.velocity_frame.overrides = {'ra': 10., 'site': 'LCO'}
    assert config.loads(config.dumps(cfg)).velocity_frame.overrides == {'ra': 10., 'site': 'LCO'}


@pytest.mark.parametrize('text, needle', [
    ('[input]\nmedum = "air"\n', "did you mean 'medium'"),
    ('[nonsense]\nx = 1\n', "Unknown key in the top level"),
    ('[input]\nmedium = "mud"\n', "input.medium = 'mud' is not one of auto, air, vacuum"),
    ('[input]\nmedium = 3\n', 'input.medium: expected a string'),
    ('seed = "x"\n', 'seed: expected an integer'),
    ('[parallel]\nn_procs = 0\n', 'parallel.n_procs = 0 must be >= 1'),
    ('[methods]\nenabled = ["ccf", "ccf"]\n', 'duplicates'),
    ('[methods]\nenabled = ["cff"]\n', "did you mean 'ccf'"),
    ('[methods]\nenabled = []\n', 'methods.enabled is empty'),
    ('[methods.options.bogus]\nx = 1\n', 'methods.options key'),
    ('[templates]\nteff_range = [2500, 1500]\n', 'templates.teff_range'),
    ('[templates]\nteff_range = [1500, 2000, 2500]\n', 'templates.teff_range: expected a list of 2'),
    ('[templates]\nteff_prior = [2000, 100]\n', 'templates.teff_prior: expected'),
    ('[templates]\nteff_prior = -5.0\n', 'positive temperature'),
    ('[output]\nformats = ["pdf"]\n', "output.formats[0] = 'pdf'"),
    ('[velocity_frame.overrides]\ndec = 120.0\n', 'velocity_frame.overrides.dec'),
    ('[velocity_frame.overrides]\nsite_lat = 10.0\n', 'site_lat and site_lon must be given together'),
    ('[velocity_frame.overrides]\nrra = 10.0\n', "did you mean 'ra'"),
    ('[[regions.overrides.ccf]]\nname = "x"\nkind = "line"\nwmin = 8000.0\nwmax = 7000.0\n',
     'regions.overrides.ccf[0]'),
    ('[[regions.overrides.ccf]]\nname = "x"\n', 'needs kind, wmin, wmax'),
    ('[[regions.overrides.cff]]\nname = "x"\nremove = true\n', "did you mean 'ccf'"),
    ('[regions]\ntelluric_strictness = 0.0\n', 'regions.telluric_strictness'),
    ('[grouping.override]\na = 3\n', 'grouping.override: expected'),
    ('[combine]\ntau_scale = -1.0\n', 'combine.tau_scale'),
    ('schema_version = 99\n', 'schema_version'),
    ('seed = [\n', 'Invalid TOML'),
])
def test_validation_errors(text, needle, tmp_path):
    with pytest.raises(ConfigError) as exc:
        config.loads(text)
    assert needle in str(exc.value)
    (tmp_path / 'bad.toml').write_text(text)
    with pytest.raises(ConfigError, match='bad.toml'):
        config.load(tmp_path / 'bad.toml')


def test_all_problems_reported_together():
    with pytest.raises(ConfigError) as exc:
        config.loads('[parallel]\nn_procs = 0\n[combine]\ntau_scale = 0.0\n')
    assert 'n_procs' in str(exc.value) and 'tau_scale' in str(exc.value)


def test_dump_refuses_invalid(tmp_path):
    cfg = Config()
    cfg.parallel.n_procs = -2
    with pytest.raises(ConfigError):
        config.dump(cfg, tmp_path / 'x.toml')
    assert not (tmp_path / 'x.toml').exists()


def test_load_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        config.load(tmp_path / 'absent.toml')


def _spec(wmin, wmax, R, medium='vacuum'):
    w = np.linspace(wmin, wmax, 50)
    return Spectrum(w, np.ones(50), np.ones(50), R, {'medium_in': medium}, 'x.fits')


@pytest.mark.parametrize('R, wr, expect', [
    (2500., (7300., 10150.), ('low', 'optical')),
    (None, (7300., 10150.), ('low', 'optical')),
    (150., (7000., 25000.), ('low', 'mixed')),
    (2000., (10000., 24000.), ('low', 'nir')),
    (4100., (3500., 9000.), ('low', 'optical')),
    (6000., (7000., 9000.), ('mid', 'optical')),
    (20000., (11500., 13000.), ('mid', 'nir')),
    (50000., (8000., 25000.), ('high', 'mixed')),
])
def test_regime_for(R, wr, expect):
    assert regime_for(R, wr) == expect


def test_default_for_regimes():
    opt = default_for(_spec(7300., 10150., 2500.))
    assert opt.methods.enabled == ['template_fit', 'ccf', 'linecentre'] and opt.input.resolution == 2500.
    assert opt.input.medium == 'vacuum'
    nir = default_for(_spec(10000., 24000., 2000., medium='air'))
    assert nir.methods.enabled == ['template_fit', 'ccf', 'linecentre']
    assert not nir.methods.options and nir.input.medium == 'air'
    mid = default_for(_spec(7000., 9000., 6000.))
    assert mid.methods.enabled == ['template_fit', 'ccf', 'linecentre']
    assert mid.methods.options['template_fit']['fit_vsini'] is True
    high = default_for(_spec(9000., 25000., 60000.))
    assert high.methods.enabled == ['template_fit', 'telluric_ref', 'linecentre']
    for cfg in (opt, nir, mid, high):
        cfg.validate()
        assert config.loads(config.dumps(cfg)) == cfg


@pytest.mark.parametrize('R, enabled, options', [
    (2500., ['template_fit', 'ccf', 'linecentre'], {}),
    (None, ['template_fit', 'ccf', 'linecentre'], {}),
    (6000., ['template_fit', 'ccf', 'linecentre'], {'template_fit': {'fit_vsini': True}}),
    (60000., ['template_fit', 'telluric_ref', 'linecentre'], {'template_fit': {'fit_vsini': True}}),
])
@pytest.mark.parametrize('wr', [(7300., 10150.), (10000., 24000.), (6000., 24000.)])
def test_default_for_methods_unchanged_in_every_regime_and_band(R, enabled, options, wr):
    cfg = default_for(_spec(*wr, R))
    assert cfg.methods.enabled == enabled and cfg.methods.options == options


@pytest.mark.parametrize('regime, recommended', [('low', {'template_fit', 'ccf', 'linecentre'}),
                                                 ('mid', {'template_fit', 'ccf', 'linecentre'}),
                                                 ('high', {'template_fit', 'telluric_ref', 'linecentre'})])
def test_method_advice_covers_every_method_with_a_reason(regime, recommended):
    advice = config.method_advice(regime)
    assert set(advice) == set(config.METHOD_NAMES) == set(config.METHOD_LABELS)
    assert {m for m, a in advice.items() if a.recommended} == recommended
    assert all(a.reason.startswith('Recommended' if a.recommended else ('Optional', 'Not recommended'))
               for a in advice.values())
    assert 'rvfitter templates telluric --build' in advice['telluric_ref'].reason
    assert 'no model' in advice['linecentre'].reason and 'slow' in advice['forward_mcmc'].reason


def test_method_advice_rejects_an_unknown_regime():
    with pytest.raises(ValueError, match='regime'):
        config.method_advice('medium')


def test_config_defaults_are_the_low_resolution_advice():
    advice = config.method_advice('low')
    assert Config().methods.enabled == [m for m, a in advice.items() if a.recommended]


def test_default_for_unknown_resolution_warns(caplog):
    import logging
    with caplog.at_level(logging.WARNING, logger='rvfitter.config'):
        cfg = default_for(_spec(7300., 10150., None))
    assert 'unknown' in caplog.text and cfg.input.resolution is None
    assert 'resolution' not in cfg.to_dict()['input']  # None is omitted from the TOML


def test_hash_ignores_paths_and_output():
    a, b = Config(), Config()
    b.input.paths = ['x.fits']
    b.output.path = 'other.csv'
    b.output.formats = ['json']
    assert a.hash() == b.hash()
    b.input.medium = 'air'
    assert a.hash() != b.hash()


def test_only_implemented_methods():
    from rvfitter.methods import REGISTRY
    assert set(config.METHOD_NAMES) == set(REGISTRY) and set(Config().methods.enabled) <= set(REGISTRY)
    with pytest.raises(ValueError, match='bisector'):
        config.loads('[methods]\nenabled = ["ccf", "bisector"]\n')


def test_docs_box_states_the_defaults():
    """The 'Two settings that move RVs' box follows the one default constant"""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for doc in ('README.md', 'docs/settings.md'):
        text = (root / doc).read_text()
        assert 'One setting that moves RVs by tens of km/s' in text
        assert f'default `{config.Config().velocity_frame.correction}`' in text


def test_removed_wavelength_correction_key_raises():
    with pytest.raises(ConfigError, match=r"\[calibration\] wavelength_correction was removed"):
        config.loads('[calibration]\nwavelength_correction = "none"\n')


def test_a_measured_teff_needs_its_prior_and_excludes_a_range():
    ok = config.loads('[templates]\nteff_prior = 1880.0\nlogg_prior = 5.2\nteff_prior_err = 110.0\n')
    assert ok.templates.teff_prior_err == 110.
    for bad in ('teff_prior_err = 110.0', 'teff_prior = 1880.0\nteff_prior_err = -1.0'):
        with pytest.raises(config.ConfigError, match='must be positive, with that prior set'):
            config.loads(f'[templates]\n{bad}\n')
    with pytest.raises(config.ConfigError, match='exclude each other'):
        config.loads('[templates]\nteff_prior = 1880.0\nteff_prior_err = 110.0\nteff_range = 1900.0\n')
