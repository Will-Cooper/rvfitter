"""Unit 3b: N-dimensional grids, best-template parameters, edge guidance, results columns and refit_object."""

import sys

import numpy as np
import pytest

from conftest import reachable
from injection import cfg_of
from rvfitter import config, pipeline, refit, results
from rvfitter import templates as T
from rvfitter.medium import vac_to_air
from rvfitter.methods import _common as C
from rvfitter.types import Measurement, MethodResult, ObjectResult, Spectrum

TEFFS, LOGGS, METS, ALPHAS = (1800., 1900., 2000.), (4.5, 5.0, 5.5), (-1.0, -0.5, 0.0), (0.0, 0.2)


def _model(p, medium='air'):
    """Continuum linear in every parameter; the NIST alkali lines in the given medium, depth set by teff"""
    wave = np.arange(7500., 9100., 0.05)
    flux = np.full_like(wave, p['teff'] / 1000. + p['logg'] + p['met'] + p['alpha'] + p.get('co', 0.))
    for _, lam in T.medium_check_lines():
        c = float(vac_to_air(lam)) if medium == 'air' else lam
        flux *= 1. - (0.3 + 0.2 * (p['teff'] - 1800.) / 200.) * np.exp(-0.5 * ((wave - c) / 0.6) ** 2)
    return wave, flux


def _grid4(directory, medium='air', extra=None):
    directory.mkdir(parents=True, exist_ok=True)
    extra = extra or {}
    for t in TEFFS:
        for g in LOGGS:
            for m in METS:
                for a in ALPHAS:
                    for co in extra.get('co', [None]):
                        p = dict(teff=t, logg=g, met=m, alpha=a, **({} if co is None else {'co': co}))
                        np.savetxt(directory / T._generic_name(p), np.c_[_model(p, medium)])
    meta = T.GridMeta('toy4', medium, pattern=T.GENERIC_PATTERN, teff_scale=1.,
                      extra_axes=('co',) if extra else (), extra_defaults={'co': 0.5} if extra else {},
                      coverage={'teff': (1800., 2000.), 'logg': (4.5, 5.5), 'met': (-1., 0.), 'alpha': (0., 0.2)})
    T.write_metadata(directory, meta)
    return directory


pytestmark = pytest.mark.usefixtures('clear_template_cache')


def test_metadata_roundtrip_with_extra_axes(tmp_path):
    grid = T.TemplateGrid(_grid4(tmp_path / 'g', extra={'co': [0.5, 1.0]}))
    assert grid.axes == ('teff', 'logg', 'met', 'alpha', 'co')
    assert T._read_metadata(tmp_path / 'g').coverage['met'] == (-1., 0.)
    assert grid.bounds()['co'] == (0.5, 1.0)


def test_multilinear_interpolation_4d_and_extra(tmp_path):
    grid = T.TemplateGrid(_grid4(tmp_path / 'g', extra={'co': [0.5, 1.0]}))
    p = dict(teff=1930., logg=4.8, met=-0.7, alpha=0.05, co=0.6)  # 2^5 = 32 corners
    spec = grid.get(p['teff'], p['logg'], p['met'], alpha=p['alpha'], co=p['co'], wave_range=(7600., 7620.))
    np.testing.assert_allclose(spec.flux, sum(v / (1000. if k == 'teff' else 1.) for k, v in p.items()), rtol=1e-12)
    assert len(spec.meta['files']) == 32 and spec.meta['interpolated']
    assert spec.meta['params'] == p
    out = grid.get(1930., 4.8, -1.5, wave_range=(7600., 7620.))  # met below the grid: nearest, flagged
    assert out.meta['outside_grid']


def test_grid_hole_is_flagged_not_renormalised(tmp_path, caplog):
    d = _grid4(tmp_path / 'g')
    hole = dict(teff=1900., logg=5.0, met=-0.5, alpha=0.0)
    (d / T._generic_name(hole)).unlink()
    grid = T.TemplateGrid(d)
    spec = grid.get(1930., 4.8, -0.7, alpha=0.05, wave_range=(7600., 7620.))
    assert spec.meta['grid_hole'] and not spec.meta['outside_grid']
    assert spec.meta['missing_corners'] == [[1900., 5.0, -0.5, 0.0]]
    assert T._generic_name(hole) in caplog.text and 'hole' in caplog.text
    assert len(spec.meta['files']) == 1  # the nearest point, not a renormalised partial interpolation
    out = grid.get(2050., 4.8, -0.7, wave_range=(7600., 7620.))  # within one Teff step of the edge
    assert out.meta['outside_grid'] and not out.meta['grid_hole']


def test_select_holds_unranged_axes(tmp_path):
    grid = T.TemplateGrid(_grid4(tmp_path / 'g'))
    pts = grid.select(teff=1900.)
    assert {p[2] for p in pts} == {0.0} and {p[3] for p in pts} == {0.0}  # met, alpha at defaults
    assert len(pts) == len(TEFFS) * len(LOGGS)
    pts = grid.select(teff=1900., met_range=(-1., 0.), alpha_range=(0., 0.2))
    assert len(pts) == len(TEFFS) * len(LOGGS) * len(METS) * len(ALPHAS)
    assert {p[2] for p in grid.select(teff=1900., priors={'met': -0.6})} == {-0.5}
    with pytest.raises(ValueError):
        grid.select(ranges={'kzz': (1., 2.)})


def test_auto_medium_is_measured(tmp_path):
    d = _grid4(tmp_path / 'v', medium='vacuum')
    T.write_metadata(d, T.GridMeta('toy4', 'auto', pattern=T.GENERIC_PATTERN, teff_scale=1.))
    assert T.TemplateGrid(d).meta.medium == 'vacuum'


def _cands(grid, **ranges):
    return [C.Candidate(f'{grid.name} {p}', grid=grid, params=p) for p in grid.select(**ranges)]


def test_edge_guidance_widen(tmp_path, caplog):
    grid = T.TemplateGrid(_grid4(tmp_path / 'g'))
    cands = _cands(grid, teff_range=(1800., 1900.), met_range=(-0.5, 0.))
    best = next(c for c in cands if c.param_dict == dict(teff=1900., logg=5.0, met=-0.5, alpha=0.))
    scores = [10. if c is best else 50. for c in cands]
    s = C.template_summary('template_fit', cands, scores, best, 1000, config.TemplatesConfig(grid='toy4'))
    assert s['template_at_edge'] and s['template_met'] == -0.5 and s['template_teff'] == 1900.
    assert not np.isnan(s['template_alpha'])  # alpha is encoded in the generic names
    (edge,) = s['edges']  # [M/H] -0.5 ends the [M/H] searched too: only Teff counts
    assert edge['axis'] == 'teff' and edge['direction'] == 'high' and edge['action'] == 'widen'
    assert edge['cfg_patch'] == {'templates': {'teff_range': [1800.0, 2000.0]}}
    assert 'widen templates.teff_range to [1800, 2000]' in edge['message']
    assert 'Teff' in caplog.text and 'edge' in caplog.text
    assert s['estimate']['teff'][0] == pytest.approx(1900., abs=1e-3)


def test_edge_guidance_download(tmp_path):
    grid = T.TemplateGrid(_grid4(tmp_path / 'g'))
    cands = _cands(grid, teff_range=(1800., 2000.))
    best = next(c for c in cands if c.param_dict == dict(teff=1800., logg=5.0, met=0., alpha=0.))
    scores = [10. if c is best else 50. for c in cands]
    s = C.template_summary('ccf', cands, scores, best, 1000, config.TemplatesConfig(grid='toy4'))
    (edge,) = s['edges']
    assert edge['axis'] == 'teff' and edge['direction'] == 'low' and edge['action'] == 'download'
    grid_name = edge['download']['grid']
    meta = T.KNOWN_GRIDS[grid_name]
    assert meta.coverage['teff'][0] < 1800. and meta.coverage['logg'][0] <= 5. <= meta.coverage['logg'][1]
    assert edge['command'].startswith(f'rvfitter templates download --grid {grid_name} --teff ')
    assert '--logg 4.5 5.5' in edge['command']
    assert edge['cfg_patch']['templates']['grid'] == ['toy4', grid_name]
    lo, hi = edge['cfg_patch']['templates']['teff_range']
    assert lo < 1800. and hi == 2000.
    assert f'templates.grid = {["toy4", grid_name]}' in edge['message']


def test_edge_guidance_offers_more_of_a_partly_downloaded_grid(tmp_path, monkeypatch):
    """At the end of the files on disk, the same grid comes first when its published coverage goes on"""
    grid = T.TemplateGrid(_grid4(tmp_path / 'g'))
    monkeypatch.setitem(T.KNOWN_GRIDS, 'toy4', T.GridMeta('toy4', 'air', reference='toy', coverage={
        'teff': (1500., 2000.), 'logg': (4.5, 5.5), 'met': (-1., 0.), 'alpha': (0., 0.2)}))
    cands = _cands(grid, teff_range=(1800., 2000.))
    best = next(c for c in cands if c.param_dict == dict(teff=1800., logg=5.0, met=0., alpha=0.))
    s = C.template_summary('ccf', cands, [10. if c is best else 50. for c in cands], best, 1000,
                           config.TemplatesConfig(grid='toy4'))
    (edge,) = s['edges']
    assert edge['action'] == 'download' and edge['download']['grid'] == 'toy4'
    assert edge['download']['teff_range'] == (1500., 1800.)
    assert edge['cfg_patch']['templates'] == {'grid': ['toy4'], 'teff_range': [1500., 2000.]}
    assert 'on disk' in edge['message']


def test_logg_and_met_at_the_grid_end_are_no_edge(tmp_path):
    """log g 5.5 and [M/H] -1 end this grid, but only a Teff edge casts doubt on the best fit"""
    grid = T.TemplateGrid(_grid4(tmp_path / 'g'))
    cands = _cands(grid, teff_range=(1800., 2000.), met_range=(-1., 0.))
    best = next(c for c in cands if c.param_dict == dict(teff=1900., logg=5.5, met=-1., alpha=0.))
    s = C.template_summary('ccf', cands, [10. if c is best else 50. for c in cands], best, 1000)
    assert s['edges'] == [] and not s['template_at_edge']
    assert (s['template_logg'], s['template_met']) == (5.5, -1.)


def test_no_edge_inside(tmp_path):
    grid = T.TemplateGrid(_grid4(tmp_path / 'g'))
    cands = _cands(grid, teff_range=(1800., 2000.))
    best = next(c for c in cands if c.param_dict['teff'] == 1900. and c.param_dict['logg'] == 5.0)
    scores = [10. if c is best else 50. for c in cands]
    s = C.template_summary('ccf', cands, scores, best, 100)
    assert s['edges'] == [] and not s['template_at_edge']


def test_template_fit_flags_edge_and_results_columns(tmp_path):
    from rvfitter.methods import template_fit
    from rvfitter.types import Region
    grid_dir = _grid4(tmp_path / 'g')
    grid = T.TemplateGrid(grid_dir)
    tpl = C.build_template(C.Candidate('truth', grid=grid, params=(1800., 5.0, 0., 0.)), 3000., (7600., 9000.))
    wave = np.exp(np.arange(np.log(7650.), np.log(8950.), 1. / 3000. / 2.5))
    flux = tpl.at(wave, 12.)
    sigma = flux / 200.
    spec = Spectrum(wave, flux + np.random.default_rng(0).normal(0., 1., len(wave)) * sigma, sigma, 3000., {}, 's')
    cfg = cfg_of({'templates': {'local_dir': str(grid_dir), 'grid': 'toy4', 'teff_range': (1800., 2000.)},
                  'methods': {'options': {'template_fit': {'segment_res': 0}}}})
    res = template_fit.measure(spec, [Region('all', 'band', 7700., 8900.)], cfg, rng=np.random.default_rng(1))
    m = res.measurements[0]
    assert m.diagnostics['template_teff'] == 1800. and m.flag & results.FLAGS['template_param_edge']
    assert m.diagnostics['template_summary']['edges'][0]['axis'] == 'teff'
    obj = ObjectResult('X', ['s'], methods={'template_fit': res})
    row = results.to_table([obj]).iloc[0]
    assert row['template_method'] == 'template_fit' and row['template_grid'] == 'toy4'
    assert row['template_teff'] == 1800. and bool(row['template_at_edge'])
    assert np.isfinite(row['template_chi2'])
    det = results.details_table([obj])
    assert 'diag_template_teff' in det.columns
    acts = refit.suggested_refits(obj)
    assert acts and acts[0]['axis'] == 'teff' and acts[0]['action'] in ('download', 'none')


def test_refit_object_applies_and_records_patch(monkeypatch):
    from rvfitter import config
    cfg = config.Config()
    seen = {}
    spec = Spectrum(np.linspace(8000., 8100., 50), np.ones(50), np.full(50, 0.01), 2000., {}, 'f.fits')
    monkeypatch.setattr(pipeline, '_read_all', lambda c, inputs, medium: [spec])

    def fake_measure(spectra, c, ex, rng, *, name=None, methods=None, bary=None, cancel=None):
        seen['cfg'], seen['rng'] = c, rng.integers(1 << 30)
        return ObjectResult(name, [s.source for s in spectra])

    monkeypatch.setattr(pipeline, 'measure_object', fake_measure)
    old = ObjectResult('J1745', ['f.fits'], methods={'ccf': MethodResult('ccf', 1., 1., 1, [Measurement('ccf', 'a',
                                                                                                         1., 1.)])})
    patch = {'templates': {'met_range': [-1.0, 0.0], 'grid': ['bt-settl-cifist', 'sand']}}
    res, new = pipeline.refit_object(old, cfg, patch)
    assert res.object == 'J1745'
    obj = seen['cfg']  # the object's configuration has the patch; the global values do not
    assert obj.templates.met_range == (-1.0, 0.0) and obj.templates.grid == ['bt-settl-cifist', 'sand']
    assert new.templates.met_range is None and new.templates.grid == 'bt-settl-cifist'
    assert cfg.templates.met_range is None and cfg.refits == []  # the original is untouched
    assert new.refits == [{'object': 'J1745', 'patch': patch}]
    assert refit.config_for_object(new, 'other').templates.met_range is None
    text = config.dumps(new)
    assert '[[refits]]' in text and config.loads(text).refits == new.refits
    first = seen['rng']
    pipeline.refit_object(old, cfg, patch)
    assert seen['rng'] == first  # deterministic


@pytest.mark.slow
@pytest.mark.network
def test_svo_known_models_live():
    """Live check of the SVO model ids (unverified ids are reported, not asserted, except CIFIST)"""
    if not reachable('svo2.cab.inta-csic.es', 80):
        pytest.skip('SVO not reachable')
    status = T.available(grids=list(T.KNOWN_GRIDS))
    err = status['bt-settl-cifist']['error']
    if not status['bt-settl-cifist']['ok'] and any(k in err for k in ('403', 'timed out', 'urlopen error')):
        pytest.skip(f'SVO refuses or times out from here: {err}')
    assert status['bt-settl-cifist']['ok'], status
    for name, st in status.items():
        print(f'{name}: {st}')


def test_searched_teff_is_kept_per_grid(tmp_path):
    """Each grid's own searched range: sys_template must not give one grid the range another was widened to"""
    one, two = _grid4(tmp_path / 'one'), _grid4(tmp_path / 'two')
    toml = two / 'rvfitter_grid.toml'
    toml.write_text(toml.read_text().replace('toy4', 'toy5'))
    cands = (_cands(T.TemplateGrid(one), teff_range=(1800., 1900.), met_range=(0., 0.))
             + _cands(T.TemplateGrid(two), teff_range=(1900., 2000.), met_range=(0., 0.)))
    s = C.template_summary('ccf', cands, [10.] + [50.] * (len(cands) - 1), cands[0], 1000)
    assert s['teff_searched'] == {'toy4': (1800., 1900.), 'toy5': (1900., 2000.)}


def test_teff_window_from_the_prior_widens_to_the_best_fit(tmp_path, monkeypatch):
    """A window teff_prior ± teff_window is widened while the best template sits at its edge; a set range is not"""
    from rvfitter.methods import template_fit
    from rvfitter.types import Region
    monkeypatch.setattr(sys.modules[__name__], 'TEFFS', (1800., 1900., 2000., 2100., 2200., 2300.))
    grid_dir = _grid4(tmp_path / 'g')
    grid = T.TemplateGrid(grid_dir)
    wave = np.exp(np.arange(np.log(7650.), np.log(8950.), 1. / 3000. / 2.5))

    def fit(truth, window=100., **templates):
        tpl = C.build_template(C.Candidate('truth', grid=grid, params=(truth, 5.0, 0., 0.)), 3000., (7600., 9000.))
        flux = tpl.at(wave, 12.)
        sigma = flux / 200.
        spec = Spectrum(wave, flux + np.random.default_rng(0).normal(0., 1., len(wave)) * sigma, sigma, 3000., {}, 's')
        cfg = cfg_of({'templates': {'local_dir': str(grid_dir), 'grid': 'toy4', **templates},
                      'methods': {'options': {'template_fit': {'segment_res': 0, 'teff_window': window}}}})
        res = template_fit.measure(spec, [Region('all', 'band', 7700., 8900.)], cfg, rng=np.random.default_rng(1))
        return res.measurements[0].diagnostics['template_summary']

    s = fit(2200., teff_prior=1900.)  # the window 1800-2000 K does not hold the star
    assert s['template_teff'] == 2200. and s['teff_searched'] == {'toy4': (1800., 2300.)}
    assert not [e for e in s['edges'] if e['axis'] == 'teff']
    s = fit(2300., teff_prior=1900.)  # the grid ends at the best fit: still an edge, and flagged
    assert s['template_teff'] == 2300. and [e['direction'] for e in s['edges'] if e['axis'] == 'teff'] == ['high']
    s = fit(2100., window=50., teff_prior=1900.)  # one Teff in the window: both sides, to the grid's next Teff
    assert s['template_teff'] == 2100. and s['teff_searched'] == {'toy4': (1800., 2200.)}
    s = fit(2200., teff_prior=1900., teff_range=(1800., 2000.))  # a range the user set is a limit
    assert s['template_teff'] == 2000. and s['teff_searched'] == {'toy4': (1800., 2000.)}
