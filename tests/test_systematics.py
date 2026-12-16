"""Tests of rvfitter.systematics"""
import logging

import numpy as np
import pytest

from rvfitter import config, regions, systematics
from rvfitter import templates as T
from rvfitter.methods import REGISTRY
from rvfitter.methods import _common as C
from rvfitter.methods.guidance import TEMPLATE_COLUMNS as TEMPLATE_AXES
from rvfitter.types import Measurement, MethodResult, Spectrum
from test_templates import _make_grid


def _toy(tmp_path):
    """A synthetic spectrum at 10 km/s from a toy grid, and a config using that grid"""
    grid_dir = _make_grid(tmp_path / 'g')
    grid = T.TemplateGrid(grid_dir)
    tpl = C.build_template(C.Candidate('t', grid=grid, params=(1900., 5.0, 0.)), 3000., (7600., 9000.))
    wave = np.exp(np.arange(np.log(7600.), np.log(9000.), 1. / 3000. / 2.5))
    flux = tpl.at(wave, 10.)
    rng = np.random.default_rng(0)
    sigma = flux / 100.
    spec = Spectrum(wave, flux + rng.normal(0., 1., len(wave)) * sigma, sigma, 3000., {}, 'synthetic')
    cfg = config.Config()
    cfg.templates.local_dir, cfg.templates.teff_prior = str(grid_dir), 1900.
    return spec, cfg


def test_template_spread_components(tmp_path):
    spec, cfg = _toy(tmp_path)
    cfg.methods.options['template_fit'] = {'poly_degree': 2}  # an option only template_fit has is not refused
    sel = regions.select(spec, teff=1900., methods=['template_fit'])
    out = systematics.template_spread_details(spec, sel, cfg, rng=np.random.default_rng(1))
    assert len(out['templates']) == 6 and all(np.isfinite(v) for v in out['templates'].values())
    assert set(out['window_modes']) == {'features', 'full'}
    assert np.isfinite(out['total']) and out['total'] < 5. and np.isfinite(out['delta_modes'])


def test_template_spread_with_ccf_on_its_own_regions(tmp_path):
    spec, cfg = _toy(tmp_path)
    sel = regions.select(spec, teff=1900., methods=['ccf'])
    out = systematics.template_spread_details(spec, sel, cfg, rng=np.random.default_rng(1), method='ccf')
    assert len(out['teff_steps']) >= 2 and np.isfinite(out['total'])


def test_telluric_ref_template_spread_one_teff_step_of_the_star_model(tmp_path, monkeypatch):
    """telluric_ref alone (high R): the star model nearest the 1900 K prior moved one Teff step (1800, 2000 K)
    changes the RV by ∓2 km/s, so the term is 2 km/s; a given star model has no template choice (0, not NaN)"""
    from rvfitter.methods import telluric_ref
    spec, cfg = _toy(tmp_path)

    def fake(spectrum, regs, c, *, executor=None, rng=None):
        teff = telluric_ref.prior_candidate(c, C.options(c, 'telluric_ref', telluric_ref.DEFAULTS)).param_dict['teff']
        return MethodResult('telluric_ref', 10. + 2. * (teff - 1900.) / 100., 1., 1, [])

    monkeypatch.setattr(telluric_ref, 'measure', fake)
    assert systematics.telluric_ref_template_spread(spec, [], cfg, rng=np.random.default_rng(1)) == 2.
    cfg.methods.options['telluric_ref'] = {'template': (spec.wave, spec.flux)}
    assert systematics.telluric_ref_template_spread(spec, [], cfg, rng=np.random.default_rng(1)) == 0.


def test_grid_opened_once_and_reruns_at_debug(tmp_path, monkeypatch, caplog):
    spec, cfg = _toy(tmp_path)
    cfg.templates.grid = 'toy'  # as the variants pin it: one grid name, one cache entry
    opened = []

    class Counting(T.TemplateGrid):
        def __init__(self, *args, **kwargs):
            opened.append(args[0])
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(T, 'TemplateGrid', Counting)
    sel = regions.select(spec, teff=1900., methods=['template_fit', 'ccf'])
    with caplog.at_level(logging.DEBUG, logger='rvfitter'):
        for method in ('template_fit', 'ccf'):
            REGISTRY[method](spec, sel[method], cfg, rng=np.random.default_rng(0))
        systematics.template_spread_details(spec, sel, cfg, rng=np.random.default_rng(1))
    assert len(opened) == 1  # two methods and every systematics variant share one grid
    summaries = [r.levelno for r in caplog.records
                 if r.name.endswith('template_fit') and r.getMessage().startswith('template_fit: ')
                 and 'km/s (template' in r.getMessage()]
    assert len(summaries) > 2 and summaries == [logging.INFO] + [logging.DEBUG] * (len(summaries) - 1)


def test_template_spread_one_teff_step_about_the_best_fit(tmp_path, monkeypatch):
    """A 1500-4500 K grid, best fit at 2000 K/5.0: the term is the RV change one Teff step either side, at log g
    5.0, measured when outside the candidates (prior 1700 K); catastrophic templates (4400 K, and 2100 K/4.5)
    at +437 km/s never enter, with or without a prior, and nor does a catastrophic full-span fit"""
    spec, cfg = _toy(tmp_path)
    sel = regions.select(spec, teff=1900., methods=['template_fit'])
    pts = np.array([(t, g, 0., 0.) for t in np.arange(1500., 4501., 100.) for g in (4.5, 5.)])

    class Grid:
        name, axes, points = 'fake', TEMPLATE_AXES, pts

        def params(self, **p):
            return dict(dict(logg=5., met=0., alpha=0.), **p)

        def wave_range(self, **p):
            return 3000., 30000.

    def cands(cfg, opts):
        t0 = cfg.templates.teff_prior
        return [C.Candidate(f'fake {t:g}/{g:g}/0/0', grid=Grid(), params=(t, g)) for t, g, _, _ in pts
                if t0 is None or abs(t - t0) <= opts['teff_window']]

    def fake(spectrum, regs, c, *, executor=None, rng):
        t, g = (c.templates.teff_range[0], c.templates.logg_range[0]) if c.templates.teff_range else (2000., 5.)
        rv = 437. if t == 4400. or (t, g) == (2100., 4.5) or len(regs) != len(sel['template_fit']) \
            else 10. + (t - 2000.) / 100.
        chi2 = 1000. + 50. * ((t - 2000.) / 100.) ** 2 + (0. if g == 5. else 10.)
        return MethodResult('template_fit', rv, 1., 2, [Measurement('template_fit', w, rv, 1., 0,
                                                                    dict(chi2=chi2, dof=1000)) for w in 'wv'])

    monkeypatch.setattr(C, 'candidates', cands)
    monkeypatch.setitem(REGISTRY, 'template_fit', fake)
    for prior in (None, 1700.):
        cfg.templates.teff_prior = prior
        out = systematics.template_spread_details(spec, sel, cfg, rng=np.random.default_rng(1))
        assert out['teff_steps'] == {'fake 2000/5/0/0': 10., 'fake 1900/5/0/0': 9., 'fake 2100/5/0/0': 11.}
        assert out['delta_modes'] == 427. and out['sd_templates'] == 1. and out['total'] == 1.
    # two grids: their offset is a model choice, reported as sd_grids but not in sys_template (in-grid Teff step only)
    monkeypatch.setattr(systematics, 'grid_names', lambda t: ['fake', 'other'])
    monkeypatch.setitem(REGISTRY, 'template_fit', lambda s, r, c, **k: fake(s, r, c, **k) if c.templates.grid != 'other'
                        else MethodResult('template_fit', 18., 1., 2, [Measurement('template_fit', w, 18., 1., 0,
                                                                                   dict(chi2=1e6, dof=1000))
                                                                              for w in 'wv']))
    out = systematics.template_spread_details(spec, sel, cfg, rng=np.random.default_rng(1))
    assert out['grids'] == {'fake': 10., 'other': 18.}
    assert out['sd_grids'] == pytest.approx(np.std([10., 18.], ddof=1)) and out['total'] == 1.


def test_template_spread_is_nan_when_an_expected_neighbour_cannot_be_measured(tmp_path, monkeypatch, caplog):
    """Interior best fit (2000 K), both Teff neighbours expected: one (2100 K) raises ValueError, so the all-three
    rule fails: sys_template NaN, a WARNING naming it, and the failed template reported (a grid edge is different)"""
    spec, cfg = _toy(tmp_path)
    sel = regions.select(spec, teff=1900., methods=['template_fit'])
    pts = np.array([(t, g, 0., 0.) for t in np.arange(1500., 4501., 100.) for g in (4.5, 5.)])

    class Grid:
        name, axes, points = 'fake', TEMPLATE_AXES, pts

        def params(self, **p):
            return dict(dict(logg=5., met=0., alpha=0.), **p)

        def wave_range(self, **p):
            return 3000., 30000.

    def cands(cfg, opts):
        t0 = cfg.templates.teff_prior
        return [C.Candidate(f'fake {t:g}/{g:g}/0/0', grid=Grid(), params=(t, g)) for t, g, _, _ in pts
                if t0 is None or abs(t - t0) <= opts['teff_window']]

    def fake(spectrum, regs, c, *, executor=None, rng):
        t = c.templates.teff_range[0] if c.templates.teff_range else 2000.
        if t == 2100.:
            raise ValueError('no usable window')
        return MethodResult('template_fit', 10. + (t - 2000.) / 100., 1., 2, [
            Measurement('template_fit', w, 10. + (t - 2000.) / 100., 1., 0,
                        dict(chi2=1000. + 50. * ((t - 2000.) / 100.) ** 2, dof=1000)) for w in 'wv'])

    monkeypatch.setattr(C, 'candidates', cands)
    monkeypatch.setitem(REGISTRY, 'template_fit', fake)
    cfg.templates.teff_prior = 2000.
    with caplog.at_level(logging.WARNING, logger='rvfitter'):
        out = systematics.template_spread_details(spec, sel, cfg, rng=np.random.default_rng(1))
    assert np.isnan(out['total']) and out['failed_templates'] == ['fake 2100/4.5/0/0']
    assert 'fake 2100/4.5/0/0' in caplog.text and 'no usable window' in caplog.text


def test_spread_follows_a_methods_override(tmp_path):
    """A methods= override that runs template_fit on a linecentre-only config still measures the template spread"""
    from rvfitter import pipeline, results
    spec, cfg = _toy(tmp_path)
    cfg.methods.enabled = ['linecentre']
    res = pipeline.measure_object([spec], cfg, None, np.random.default_rng(0), methods=['template_fit'])
    sys_template = results.to_table([res])['sys_template'].iloc[0]
    assert np.isfinite(sys_template) and sys_template > 0


def test_grid_reopened_when_a_template_file_is_overwritten(tmp_path):
    """An in-place overwrite leaves the directory mtime alone; the cached grid and its medium check must not survive"""
    _, cfg = _toy(tmp_path)
    cfg.templates.grid = 'toy'
    first = C.open_grid(cfg.templates)
    assert C.open_grid(cfg.templates) is first  # cached
    path = sorted(p for p in (tmp_path / 'g').iterdir() if p.name.startswith('lte'))[0]
    path.write_text(path.read_text() + '\n')  # same file, new contents
    assert C.open_grid(cfg.templates) is not first


def test_wavelength_zero_point():
    spec = Spectrum(np.linspace(8000., 9000., 10), np.ones(10), np.ones(10), 2000., {'wave_rms': 0.085}, '')
    assert abs(systematics.wavelength_zero_point(spec) - 299792.458 * 0.085 / 8500.) < 1e-6
    assert np.isnan(systematics.wavelength_zero_point(Spectrum(spec.wave, spec.flux, spec.sigma)))


def _res(rvs, flags=None):
    """A template_fit result with one window 'w<i>' per RV (err 1 km/s), flags per window"""
    flags = flags or [0] * len(rvs)
    ms = [Measurement('template_fit', f'w{i}', v, 1., f, {}) for i, (v, f) in enumerate(zip(rvs, flags, strict=True))]
    return MethodResult('template_fit', np.nan, np.nan, len(ms), ms)


def _sd3(*results):
    return np.std([C.finish('template_fit', list(r.measurements), 0).rv for r in results], ddof=1)


def test_common_windows_drops_a_jump_beyond_one_resolution_element(caplog):
    """R 3000 (c/R = 100 km/s): window w3 at 186 km/s in one neighbour is a failed fit, dropped from all three"""
    best, lo, hi = _res([10., 11., 9., 12.]), _res([11., 12., 10., 186.]), _res([9., 10., 8., 13.])
    with caplog.at_level(logging.INFO, logger='rvfitter'):
        out = systematics.common_window_rvs([best, lo, hi], 3000., 'template_fit')
    assert out['n_dropped'] == 1 and list(out['dropped']) == ['w3'] and out['n_common'] == 3
    assert 'w3' in caplog.text
    ref = lambda r: _res([m.rv for m in r.measurements[:3]])  # noqa: E731
    assert np.std(out['rvs'], ddof=1) == pytest.approx(_sd3(ref(best), ref(lo), ref(hi)))


def test_common_windows_leaves_out_windows_excluded_in_any_template():
    ex = C.FLAG_FIT_FAILED
    best, lo, hi = _res([10., 11., 9.]), _res([11., 12., 30.], [0, 0, ex]), _res([9., 10., 8.])
    out = systematics.common_window_rvs([best, lo, hi], 3000., 'template_fit')
    assert out['n_common'] == 2 and out['n_dropped'] == 0
    assert out['rvs'] == pytest.approx([10.5, 11.5, 9.5])


def test_common_windows_none_is_nan_with_a_warning(caplog):
    ex = C.FLAG_FIT_FAILED
    best, lo, hi = _res([10., 11.]), _res([11., 12.], [ex, 0]), _res([9., 10.], [0, ex])
    with caplog.at_level(logging.WARNING, logger='rvfitter'):
        out = systematics.common_window_rvs([best, lo, hi], 3000., 'template_fit')
    assert out['n_common'] == 0 and np.isnan(systematics._sd(out['rvs']))
    assert 'no window is usable' in caplog.text


def test_common_windows_one_window_gives_the_sd_of_its_three_rvs():
    best, lo, hi = _res([10., 11.]), _res([11., 12.], [0, C.FLAG_FIT_FAILED]), _res([9., 10.], [0, C.FLAG_FIT_FAILED])
    out = systematics.common_window_rvs([best, lo, hi], 3000., 'template_fit')
    assert out['n_common'] == 1 and systematics._sd(out['rvs']) == pytest.approx(1.)


def test_common_windows_keeps_a_smooth_sub_resolution_slope():
    best = _res([10., 20., 30.])
    out = systematics.common_window_rvs([best, _res([15., 25., 35.]), _res([5., 15., 25.])], 3000., 'template_fit')
    assert out['n_dropped'] == 0 and out['rvs'] == pytest.approx([20., 25., 15.]) and \
        systematics._sd(out['rvs']) == pytest.approx(5.)

