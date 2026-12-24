"""config.setting_advice and grid_advice: the per-setting recommendations of the Advanced dialog."""
import dataclasses
from pathlib import Path

import pytest

from rvfitter import config
from rvfitter.gui.backend import LazyBackend

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'
SKIPPED = {'config.schema_version', 'config.refits'}


def _example(name):
    """The example's config and the first spectrum of its first object, read through the real GUI backend"""
    be = LazyBackend()
    cfg = config.load(EXAMPLES / name / 'rvfitter.toml')
    files = [f for p in cfg.input.paths for f in be.collect_inputs(Path(p))]
    sources = next(iter(be.group_objects(files, cfg).values()))
    return be, cfg, be.read_spectrum(sources[0], cfg)


def _values(advice):
    return {k: a.value for k, a in advice.items()}


@pytest.mark.parametrize('name, expected', [
    ('gtc_osiris', {'input.telluric_corrected': True,
                    'velocity_frame.correction': None, 'templates.grid': 'bt-settl-cifist',
                    'templates.teff_range': None, 'templates.logg_range': (4.5, 5.5),
                    'regions.template_windows': 'features', 'calibration.zero_point_known': None,
                    'methods.enabled': ['template_fit', 'ccf', 'linecentre']}),
    ('near_infrared', {'input.medium': None, 'input.telluric_corrected': None, 'velocity_frame.correction': 'auto',
                       'templates.teff_range': None}),
    ('jwst_ifu', {'input.telluric_corrected': True, 'velocity_frame.correction': 'skip',
                  'velocity_frame.frame': 'barycentric',
                  'calibration.zero_point_known': True}),
    ('jwst_mos', {'input.telluric_corrected': True, 'velocity_frame.correction': 'skip',
                  'calibration.zero_point_known': None, 'input.medium': 'vacuum'}),
])
def test_setting_advice_for_the_examples(name, expected):
    be, cfg, spec = _example(name)
    advice = be.setting_advice(spec, cfg)
    assert {k: _values(advice)[k] for k in expected} == expected
    if name == 'gtc_osiris':  # the velocity frame is unknown: the reader's note says what to do
        assert 'heliocentric' in advice['velocity_frame.correction'].reason
        assert advice['templates.grid'].reason.startswith('Cloud-condensate settling')
        assert advice['templates.teff_range'].reason.startswith('Leave unset: Teff is fitted within 2100 K ± 300 K')
    if name == 'jwst_mos':
        assert 'below 500' in advice['input.resolution'].reason
    if name == 'near_infrared':
        assert advice['templates.teff_range'].reason == advice['templates.logg_range'].reason == ''


def test_advice_follows_a_typed_resolution():
    """input.resolution overrides the spectrum's R in the run, so the advice must use it too (here 50 000: high R)"""
    _, cfg, spec = _example('gtc_osiris')
    cfg.input.resolution = 50000.
    advice = config.setting_advice(spec, cfg)
    assert advice['input.resolution'].reason == ''  # the user's own value: nothing to add
    assert advice['methods.enabled'].value == [m for m, a in config.method_advice('high', 50000.).items()
                                               if a.recommended]


def test_advice_paths_are_fixed_settings():
    """setting_advice always gives the same paths, each a setting the Advanced dialog shows"""
    pytest.importorskip('PySide6')  # TIPS lives with the GUI forms
    from rvfitter.gui.forms import TIPS
    _, cfg, spec = _example('jwst_ifu')
    advised = set(config.setting_advice(spec, cfg))
    assert advised == set(config.setting_advice(spec, config.Config(), fit_teff=1500.)) and advised <= set(TIPS)


@pytest.mark.parametrize('teff, met, grids', [
    (5800., None, ['bt-settl-agss2009', 'bt-settl-cifist']),
    (3200., None, ['phoenix-newera']),
    (2400., None, ['phoenix-newera', 'sonora-diamondback']),  # the 100 K where the two overlap
    (2200., None, ['sonora-diamondback']),  # below NewEra
    (1500., None, ['sonora-diamondback', 'sonora-elfowl']),
    (1000., None, ['sonora-elfowl', 'sonora-bobcat', 'sonora-diamondback']),
    (300., None, ['sonora-elfowl', 'sonora-bobcat']),
    (3000., -1., ['sand', 'bt-settl-agss2009', 'phoenix-newera']),
    (1000., -1., ['sand', 'lowz', 'bt-settl-agss2009', 'sonora-elfowl', 'sonora-bobcat', 'sonora-diamondback']),
    (100., None, []),
])
def test_grid_advice_by_teff(teff, met, grids):
    from rvfitter.templates import KNOWN_GRIDS
    ranked = config.grid_advice(teff, met, regime='high', band='nir')
    assert [g for g, _ in ranked] == grids
    assert all(KNOWN_GRIDS[g].coverage['teff'][0] <= teff <= KNOWN_GRIDS[g].coverage['teff'][1] for g in grids)


@pytest.mark.parametrize('teff, met, R, wave, grids', [
    (1500., None, 2602., (7300., 10150.), ['bt-settl-cifist']),
    (2299., None, 2602., (7300., 10150.), ['bt-settl-cifist']),
    (2300., None, 2602., (7300., 10150.), ['phoenix-newera', 'sonora-diamondback']),
    (1499., None, 2602., (7300., 10150.), ['sonora-diamondback', 'sonora-elfowl']),
    (1700., None, 4500., (7300., 10150.), ['sonora-diamondback', 'sonora-elfowl']),  # its fits use the molecular bands
    (1700., None, 2000., (9500., 24000.), ['sonora-diamondback', 'sonora-elfowl']),  # BT-Settl's water lines
    (1700., -1., 2602., (7300., 10150.), ['sand', 'bt-settl-agss2009', 'bt-settl-cifist']),
])
def test_low_resolution_optical_l_dwarfs_get_bt_settl(teff, met, R, wave, grids):
    regime, band = config.regime_for(R, wave)
    assert [g for g, _ in config.grid_advice(teff, met, regime=regime, band=band)] == grids


def test_template_advice_follows_the_teff_source():
    _, cfg, spec = _example('jwst_ifu')
    fit = config.setting_advice(spec, cfg, fit_teff=1000.)
    assert fit['templates.grid'].value == 'sonora-elfowl' and 'last-fit Teff' in fit['templates.teff_range'].reason
    assert fit['templates.teff_range'].value == (700., 1300.)
    cfg.templates.teff_prior = 5800.  # the prior wins over the fit; FGK: no catalogue features at this Teff
    hot = config.setting_advice(spec, cfg, fit_teff=1000.)
    assert hot['templates.grid'].value == 'bt-settl-agss2009' and hot['regions.template_windows'].value == 'full'
    assert hot['templates.logg_range'].value is None
    cfg.templates.teff_prior = 100.  # no grid covers it: said plainly, nothing to apply
    cold = config.setting_advice(spec, cfg)
    assert cold['templates.grid'].value is None and cold['templates.teff_range'] == (None, '')
    assert 'No known grid covers 100 K' in cold['templates.grid'].reason


@pytest.mark.parametrize('name', ['gtc_osiris', 'near_infrared', 'jwst_ifu', 'jwst_mos'])
def test_default_for_agrees_with_setting_advice(name):
    """default_for takes its methods from setting_advice; every other value both set is the same"""
    _, _, spec = _example(name)
    defaults = config.default_for(spec)
    for path, (value, _) in config.setting_advice(spec, config.Config()).items():
        section, *rest = path.split('.')
        default = getattr(getattr(defaults, section), rest[0])
        if value is not None and default != getattr(getattr(config.Config(), section), rest[0]):
            assert default == value, path
    assert defaults.methods.enabled == config.setting_advice(spec, config.Config())['methods.enabled'].value


def test_location_fields_name_real_fields():
    for (section, name), kind in config.LOCATION_FIELDS.items():
        assert name in {f.name for f in dataclasses.fields(getattr(config.Config(), section))}
        assert kind in ('files', 'file', 'folder', 'save')
