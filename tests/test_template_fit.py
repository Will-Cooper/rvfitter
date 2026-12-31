"""Tests of rvfitter.methods.template_fit: injection–recovery, vsini, bootstrap, resolution and executor use."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import injection
import synth
from rvfitter.config import Config
from rvfitter.methods import REGISTRY, template_fit
from rvfitter.methods import _common as C


def _cfg(tpl, **kw):
    return injection.cfg_of({'methods': {'options': {'template_fit': {'template': tpl, **kw}}}})


def test_registry_and_diagnostics():
    spec, truth = synth.make_spectrum(rv=-40., snr=50., rng=np.random.default_rng(3))
    res = REGISTRY['template_fit'](spec, injection.full_region(spec), _cfg(truth['template']),
                                   rng=np.random.default_rng(0))
    assert abs(res.rv + 40.) < 5.
    d = res.measurements[0].diagnostics
    assert 0.7 < d['chi2_red'] < 1.3
    for key in ('chi2_scan', 'rv_grid', 'model', 'data', 'wave', 'poly_coef', 'err_cov'):
        assert key in d


def test_injection_recovery_fast():
    _, _, s = injection.run(template_fit.measure, lambda t: {'template': t}, n=200, method='template_fit', seed=99)
    injection.check(s)


def test_injection_recovery_segmented_is_conservative():
    _, _, s = injection.run(template_fit.measure, lambda t: {'template': t}, n=200, method='template_fit', seed=99,
                            segment_res=None)
    injection.check(s, pull_range=(0.65, 1.2))  # the Birge factor over three segments is >= 1 by construction


SLOW_CASES = [(2500., 15., 0., (7500., 9000.)), (6000., 40., 20., (7500., 9000.)), (20000., 30., 30., (8000., 8500.))]


@pytest.mark.slow
@pytest.mark.parametrize('resolution,snr,vsini,wave_range', SLOW_CASES)
def test_injection_recovery_slow(resolution, snr, vsini, wave_range):
    opts = lambda t: {'template': t, 'fit_vsini': vsini > 0, 'vsini': 10. if vsini else 0.}  # noqa: E731
    _, _, s = injection.run(template_fit.measure, opts, n=120, resolution=resolution, snr=snr, vsini=vsini,
                            wave_range=wave_range,
                            method='template_fit', seed=22)
    injection.check(s)


def test_vsini_recovered_at_high_resolution():
    spec, truth = synth.make_spectrum(rv=12., resolution=20000., snr=60., vsini=25., wave_range=(8000., 8600.),
                                      rng=np.random.default_rng(4))
    res = template_fit.measure(spec, injection.full_region(spec), _cfg(truth['template'], fit_vsini=True, vsini=10.),
                               rng=np.random.default_rng(0))
    d = res.measurements[0].diagnostics
    assert abs(res.rv - 12.) < 3 * res.rv_err
    assert abs(d['vsini'] - 25.) < max(3 * d['vsini_err'], 2.)


def test_bootstrap_matches_covariance_and_is_executor_independent():
    spec, truth = synth.make_spectrum(rv=3., snr=30., rng=np.random.default_rng(8))
    cfg = _cfg(truth['template'], bootstrap=80)
    serial = template_fit.measure(spec, injection.full_region(spec), cfg, rng=np.random.default_rng(2))
    with ThreadPoolExecutor(4) as ex:
        par = template_fit.measure(spec, injection.full_region(spec), cfg, executor=ex, rng=np.random.default_rng(2))
    assert serial.rv_err == par.rv_err
    d = serial.measurements[0].diagnostics
    assert 0.7 < d['err_bootstrap'] / d['err_cov'] < 1.4


def test_measure_resolution():
    spec, truth = synth.make_spectrum(rv=3., resolution=3000., snr=80., rng=np.random.default_rng(8))
    out = template_fit.measure_resolution(spec, injection.full_region(spec), _cfg(truth['template']))
    assert abs(out['resolution'] - 3000.) < max(3 * out['resolution_err'], 150.)


def test_edge_flag_when_outside_search_range():
    spec, truth = synth.make_spectrum(rv=180., snr=50., rng=np.random.default_rng(3))
    res = template_fit.measure(spec, injection.full_region(spec), _cfg(truth['template'], rv_min=-100., rv_max=100.),
                               rng=np.random.default_rng(0))
    assert all(m.flag & C.FLAG_EDGE for m in res.measurements) and res.n_regions == 0


def test_segments_and_outlier_rejection():
    from rvfitter.types import Measurement
    spec, truth = synth.make_spectrum(rv=3., snr=40., rng=np.random.default_rng(8))
    segs = C.segment(injection.full_region(spec), 2500., 150.)
    assert len(segs) == 3 and segs[0].wmin == injection.full_region(spec)[0].wmin
    np.testing.assert_allclose([s.wmax for s in segs[:-1]], [s.wmin for s in segs[1:]])
    assert C.segment(injection.full_region(spec), 2500., 0) == injection.full_region(spec)
    ms = [Measurement('x', str(i), v, 2.) for i, v in enumerate([20., 22., 25., 21., 400.])]
    res = C.finish('x', ms)
    assert ms[-1].flag & C.FLAG_OUTLIER and res.n_regions == 4 and abs(res.rv - 22.) < 2.


def test_outlier_cannot_mask_itself():
    """Leave-one-out: a displaced line among few (J1331 line centres; Rb I 7802 at -253) inflates the MAD of all
    five RVs (s = 42 km/s, not rejected) but not the MAD of the other four (s = 21 km/s)"""
    from rvfitter.types import Measurement
    rvs, errs = [-73.6, -70.7, -252.9, -45.0, -108.2], [5.1, 7.2, 8.7, 17.8, 44.4]
    ms = [Measurement('linecentre', str(i), v, e) for i, (v, e) in enumerate(zip(rvs, errs, strict=True))]
    C.reject_outliers(ms, 5.)
    assert [bool(m.flag & C.FLAG_OUTLIER) for m in ms] == [False, False, True, False, False]


def test_two_regions_must_agree(caplog):
    """Two regions far apart (a DESI late-M dwarf: Na I at 4 km/s, a spurious Li I minimum at 466) give no RV: nothing
    says which is right. Two that differ within their errors combine"""
    from rvfitter.types import Measurement
    apart = [Measurement('template_fit', 'Na I', 4.3, 1.6), Measurement('template_fit', 'Li I', 465.8, 9.0)]
    res = C.finish('template_fit', apart)
    assert all(m.flag & C.FLAG_OUTLIER for m in apart) and res.n_regions == 0 and np.isnan(res.rv)
    assert 'its two regions disagree' in caplog.text
    caplog.clear()
    close = [Measurement('template_fit', 'Na I', 4.3, 1.6), Measurement('template_fit', 'Rb I', 9.0, 3.0)]
    res = C.finish('template_fit', close)
    assert not any(m.flag & C.FLAG_OUTLIER for m in close) and res.n_regions == 2 and 4. < res.rv < 9.


def test_few_regions_are_said_in_plain_words():
    """Fewer than three usable regions is no cut-off: the RV is kept and the user is told what it rests on"""
    from rvfitter import results
    from rvfitter.types import Measurement, MethodResult, ObjectResult

    def method(name, regions, flags=()):
        ms = [Measurement(name, r, 5., 1., f) for r, f in zip(regions, [*flags, *[0] * len(regions)], strict=False)]
        return MethodResult(name, 5., 1., len(ms), ms)

    one = method('template_fit', ['BAND Na I 8185+Na I 8197', 'BAND Rb I 7949'], [0, results.FLAGS['fit_failed']])
    assert results.few_regions_text(one.measurements) == 'based on only one region (Na I 8185+Na I 8197)'
    res = ObjectResult('X', ['x.fits', 'y.fits'], methods={
        'template_fit': one, 'ccf': method('ccf', ['CCF Na I 8185+Na I 8197'] * 2),  # two epochs of one region
        'linecentre': method('linecentre', ['Na I 8197', 'Na I 8185']),
        'lsd': method('lsd', ['a', 'b', 'c'])})
    assert results.few_regions_note(res) == ('template_fit and ccf: based on only one region (Na I 8185+Na I 8197). '
                                             'linecentre: based on only two regions (Na I 8197, Na I 8185).')
    enough = ObjectResult('Y', ['y.fits'], methods={'lsd': method('lsd', ['a', 'b', 'c'])})
    assert results.few_regions_note(enough) == ''


@pytest.mark.parametrize('method', ['template_fit', 'ccf', 'linecentre', 'lsd'])
def test_low_resolution_refused(method):
    """Below the smallest catalogue r_min of a method's features (1000) the method refuses with a clear ValueError"""
    spec, truth = synth.make_spectrum(rv=10., resolution=500., snr=50., rng=np.random.default_rng(1))
    assert C.min_resolution(method) == 1000.
    opts = {} if method == 'linecentre' else {'template': truth['template']}
    cfg = injection.cfg_of({'methods': {'options': {method: opts}}})
    with pytest.raises(ValueError, match='R = 500 is below the minimum R 1000'):
        REGISTRY[method](spec, injection.full_region(spec), cfg, rng=np.random.default_rng(0))


@pytest.mark.parametrize('method', ['template_fit', 'ccf'])
def test_windows_outside_the_template_are_dropped(method, caplog):
    """A window the template does not cover is dropped with a WARNING naming it; none covered: a clear ValueError"""
    from rvfitter.types import Region
    spec, truth = synth.make_spectrum(rv=10., snr=50., rng=np.random.default_rng(1))
    w, f = truth['template']
    tpl = (w[w < 8300.], f[w < 8300.])
    cfg = injection.cfg_of({'methods': {'options': {method: {'template': tpl}}}})
    inside, outside = Region('in', method, 7600., 8000.), Region('out', method, 8500., 8900.)
    res = REGISTRY[method](spec, [inside, outside], cfg, rng=np.random.default_rng(0))
    assert [m.region for m in res.measurements] == ['in'] and abs(res.rv - 10.) < 5.
    assert 'dropping out (8500-8900 Å)' in caplog.text
    with pytest.raises(ValueError, match='contains no window: out'):
        REGISTRY[method](spec, [outside], cfg, rng=np.random.default_rng(0))


def test_covered_regions_skips_species_a_grid_lacks():
    """Diamondback has no Rb I/Cs I opacity: alone, those lines are masked (a window holding little else is
    dropped); with another grid it leaves the choice"""
    from rvfitter.types import Region

    class Grid:
        axes = ('teff',)

        def __init__(self, name):
            self.name = name

        def params(self, **p):
            return p

        def wave_range(self, **p):
            return 6000., 10000.

    rb = Region('BAND Rb I 7802', 'band', 7795., 7810., 7802.4)
    na = Region('BAND Na I 8185+Na I 8197', 'band', 8178., 8204., 8191.)
    db = C.Candidate('db', grid=Grid('sonora-diamondback'), params=(2000.,))
    ci = C.Candidate('ci', grid=Grid('bt-settl-cifist'), params=(2000.,))
    cfg = Config()  # template_window_resel 10
    cover = dict(resolution=5000., cfg=cfg, rv_range=(-100., 100.))  # 7800 Å: ±16 Å + ±2.6 Å
    regs, cands = C.covered_regions('template_fit', [rb, na], [db], **cover)
    assert [r for r in regs if r.kind != 'unmodelled'] == [na] and cands == [db]
    assert not [r for r in regs if r.kind == 'unmodelled']  # a mask outside every kept window is not kept
    regs, cands = C.covered_regions('template_fit', [rb, na], [db, ci], **cover)
    assert regs == [rb, na] and [c.label for c in cands] == ['ci']
    with pytest.raises(ValueError, match='no template grid models'):
        C.covered_regions('template_fit', [rb], [db], **cover)
    # a full span (from R 4500) keeps everything but the unmodelled lines, so Diamondback alone still fits it
    span = Region('BAND 7702-8952', 'band', 7702., 8952.)
    regs, cands = C.covered_regions('template_fit', [span], [db], **cover)
    masks = [r for r in regs if r.kind == 'unmodelled']
    assert regs[0] == span and cands == [db] and {m.name.rsplit(' ', 1)[0] for m in masks} == {'Rb I', 'Cs I'}
    w = [(m.wmax - m.wmin) / m.centre for m in masks]  # every shift of ±100 km/s, and ±10 resolution elements
    assert w == pytest.approx([4e-3 + 2 * 100. / 299792.458] * len(masks), rel=1e-3)
    assert C.split_regions(regs) == ([span], masks)  # the fits mask them like telluric bands
    # a window split across a gap keeps its name: species are per piece, so the K I piece stays
    k = Region('BAND K I 7701+Rb I 7802', 'band', 7690., 7712., 7701.)
    r = Region('BAND K I 7701+Rb I 7802', 'band', 7795., 7810., 7802.)
    assert C.covered_regions('template_fit', [k, r], [db], **cover)[0] == [k]
    assert C.covered_regions('template_fit', [r, k], [db], **cover)[0] == [k]
    # the grids SD compares like with like: every grid on the windows they all model
    assert C.shared_regions([rb, na], ['bt-settl-cifist', 'sonora-diamondback'], **cover) == [na]
    assert C.shared_regions([rb, na], ['bt-settl-cifist'], **cover) == [rb, na]
    # below R 4500 the Na I doublet is one blend with molecular lines no grid has right: masked for an L dwarf
    low = dict(cover, resolution=2602.)
    assert C.covered_regions('template_fit', [rb, na], [ci], **low) == ([rb, na], [ci])  # no Teff prior
    for teff, windows in ((1499., [rb, na]), (1500., [rb]), (2299., [rb]), (2300., [rb, na])):
        cfg.templates.teff_prior = teff
        assert C.covered_regions('template_fit', [rb, na], [db, ci], **low) == (windows, [ci])
        assert C.shared_regions([rb, na], ['bt-settl-cifist'], **low) == windows
    cfg.templates.teff_prior = 1700.
    assert C.covered_regions('template_fit', [rb, na], [ci], **cover) == ([rb, na], [ci])
    for cand in (ci, db):
        with pytest.raises(ValueError, match='no template grid models'):
            C.covered_regions('template_fit', [na], [cand], **low)
    shared = C.shared_regions([span], ['bt-settl-cifist', 'sonora-diamondback'], **cover)
    assert shared[0] == span and {r.kind for r in shared[1:]} == {'unmodelled'}


@pytest.mark.parametrize('method', ['ccf', 'template_fit'])
def test_segments_share_one_velocity(method):
    # UVES: each ~35 A segment alone often took a chance match anywhere in the search range, and the combination of
    # right and chance velocities had errors of tens of km/s
    from rvfitter.methods import REGISTRY
    spec, truth = synth.make_spectrum(rv=30., resolution=20000., snr=2., wave_range=(8000., 8600.),
                                      rng=np.random.default_rng(1))
    opts = {'template': truth['template'], 'rv_min': -300., 'rv_max': 300., 'segment_res': 60.}
    cfg = injection.cfg_of({'methods': {'options': {method: opts | ({'n_mc': 20} if method == 'ccf' else {})}}})
    res = REGISTRY[method](spec, injection.full_region(spec), cfg, rng=np.random.default_rng(0))
    assert len(res.measurements) > 15 and res.n_regions > 0.7 * len(res.measurements)
    assert abs(res.rv - 30.) < 3 * res.rv_err and res.rv_err < 3.


@pytest.mark.parametrize('method', ['ccf', 'template_fit'])
def test_segments_without_a_common_velocity_are_refused(method):
    # confined to a chance velocity the segments would agree on it, with a small error
    from dataclasses import replace

    from rvfitter.methods import REGISTRY
    spec, truth = synth.make_spectrum(resolution=20000., snr=2., wave_range=(8000., 8600.),
                                      rng=np.random.default_rng(1))
    spec = replace(spec, flux=1. + np.random.default_rng(2).normal(0., 0.5, len(spec.wave)))
    opts = {'template': truth['template'], 'rv_min': -300., 'rv_max': 300., 'segment_res': 60.}
    cfg = injection.cfg_of({'methods': {'options': {method: opts}}})
    with pytest.raises(ValueError, match='no velocity stands out'):
        REGISTRY[method](spec, injection.full_region(spec), cfg, rng=np.random.default_rng(0))


def test_joint_velocity():
    rv = np.arange(-500., 501., 1.)
    rng = np.random.default_rng(0)
    segs = [100. + rng.normal(0., 1., len(rv)) - 20. * np.exp(-0.5 * ((rv - 40.) / 6.) ** 2) for _ in range(6)]
    segs[0][rng.integers(len(rv))] = 50.  # a chance match, deeper than the star
    segs[1][:100] = np.inf  # the template does not cover this part
    segs.append(np.zeros(len(rv)))  # no flux
    lo, hi = C.joint_velocity('x', rv, segs, [100] * len(segs), 30000.)
    assert abs(0.5 * (lo + hi) - 40.) < 5. and abs(hi - lo - 6 * 299792.458 / 30000.) < 1e-6
    assert C.joint_applies(6, -500., 500., 30000.)
    assert not C.joint_applies(6, -500., 500., 6000.) and not C.joint_applies(1, -500., 500., 30000.)


def test_a_window_cut_from_a_long_template_gives_the_same_chi2():
    """Cropping the template to the window ± pad_kms changes no χ², with or without rotation"""
    rng = np.random.default_rng(3)
    dlnw = 1e-6
    lnw = np.log(8000.) + dlnw * np.arange(400_000)  # ~120000 km/s, as a template spanning many segments
    tpl = C.Template(float(lnw[0]), dlnw, 1. - 0.3 * rng.random(len(lnw)), 'noise')
    wave = np.exp(np.log(9000.) + 2e-6 * np.arange(2000))
    data = template_fit._Data(wave=wave, flux=tpl.at(wave, 30.), w=np.ones(len(wave)), x=np.linspace(-1, 1, len(wave)),
                              sigma_known=False)
    cut = template_fit._Model(data, tpl, 3, 0.6, 1500.)
    whole = template_fit._Model(data, tpl, 3, 0.6, 1e5)  # the pad reaches past both ends: no cut
    assert len(cut.tpl.flux) < len(whole.tpl.flux) == len(tpl.flux)
    for v, vsini in ((30., 0.), (-500., 0.), (500., 150.), (12.3, 37.)):
        assert np.isclose(cut.chi2(v, vsini), whole.chi2(v, vsini), rtol=1e-9)
    with pytest.raises(ValueError, match='does not cover'):
        tpl.crop(20000., 21000.)


def test_segment_fits_on_worker_processes_match_the_serial_ones():
    """The segments' scans and rotation fits run on the executor (pickled models); results never depend on it"""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    spec, truth = synth.make_spectrum(rv=30., resolution=20000., snr=20., wave_range=(8000., 8300.),
                                      rng=np.random.default_rng(1))
    cfg = _cfg(truth['template'], rv_min=-300., rv_max=300., segment_res=60., fit_vsini=True)
    serial = template_fit.measure(spec, injection.full_region(spec), cfg, rng=np.random.default_rng(0))
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context('fork')) as ex:
        par = template_fit.measure(spec, injection.full_region(spec), cfg, executor=ex, rng=np.random.default_rng(0))
    assert len(serial.measurements) > 5
    assert [m.rv for m in par.measurements] == [m.rv for m in serial.measurements]
    assert [m.diagnostics['vsini'] for m in par.measurements] == [m.diagnostics['vsini'] for m in serial.measurements]
    assert (par.rv, par.rv_err) == (serial.rv, serial.rv_err)


def test_templates_are_compared_at_the_stars_vsini(tmp_path):
    """Scored without rotation, a rotating star's broad lines choose a template with broader lines (here a higher
    log g: the line width grows with it, and the alternate lines' strengths change, which rotation cannot mimic).
    With vsini free, each template is scored with its own best vsini, and the star's template is found."""
    from rvfitter import star
    from rvfitter import templates as T
    from rvfitter.medium import vac_to_air
    from rvfitter.types import Region, Spectrum
    wave = np.arange(7500., 9100., 0.02)
    for logg, width in ((4.5, 0.15), (5.0, 0.35), (5.5, 0.55)):  # Gaussian σ of the lines [Å]
        flux = np.ones_like(wave)
        for i, (_, lam) in enumerate(T.medium_check_lines()):
            ew = 0.075 * (1. + (-1) ** i * 0.3 * (logg - 4.5))  # equivalent width / √(2π) [Å]
            flux *= 1. - ew / width * np.exp(-0.5 * ((wave - float(vac_to_air(lam))) / width) ** 2)
        np.savetxt(tmp_path / T._generic_name(dict(teff=2000., logg=logg, met=0., alpha=0.)), np.c_[wave, flux])
    T.write_metadata(tmp_path, T.GridMeta('toyrot', 'air', pattern=T.GENERIC_PATTERN, teff_scale=1., coverage={
        'teff': (2000., 2000.), 'logg': (4.5, 5.5), 'met': (0., 0.), 'alpha': (0., 0.)}))
    grid = T.TemplateGrid(tmp_path)
    truth = C.build_template(C.Candidate('truth', grid=grid, params=(2000., 4.5, 0., 0.)), 20000., (7600., 9000.),
                             vsini=40.)
    obs = np.exp(np.arange(np.log(7650.), np.log(8950.), 1. / 20000. / 2.5))
    flux = truth.at(obs, 12.)
    sigma = flux / 100.
    spec = Spectrum(obs, flux + np.random.default_rng(0).normal(0., 1., len(obs)) * sigma, sigma, 20000., {}, 's')

    def chosen(**opts):
        cfg = injection.cfg_of({'templates': {'local_dir': str(tmp_path), 'grid': 'toyrot'},
                                'methods': {'options': {'template_fit': {'segment_res': 0, **opts}}}})
        fixed = star.fix([spec], cfg)
        res = template_fit.measure(spec, [Region('all', 'band', 7700., 8900.)], fixed.cfg,
                                   rng=np.random.default_rng(1))
        return fixed.candidate.param_dict['logg'], res

    assert chosen(fit_vsini=False)[0] > 4.5  # no rotation: broader lines win
    logg, res = chosen(fit_vsini=True)
    assert logg == 4.5 and abs(res.measurements[0].diagnostics['vsini'] - 40.) < 3. and abs(res.rv - 12.) < 1.


def test_a_slow_rotator_keeps_its_windows_and_errors():
    """With vsini free, a star too slow to broaden the lines is best fitted at vsini ≈ 0, where χ² does not constrain
    it: the RV is measured all the same, with the error its scatter shows (no window lost as a failed fit)"""
    pulls, no_vsini = [], 0
    for k in range(40):
        spec, truth = synth.make_spectrum(rv=12., resolution=9000., snr=25., wave_range=(8100., 8300.),
                                          rng=np.random.default_rng(100 + k))
        res = template_fit.measure(spec, injection.full_region(spec), _cfg(truth['template'], fit_vsini=True),
                                   rng=np.random.default_rng(0))
        m = res.measurements[0]
        assert C.usable(m), (k, m.flag)
        pulls.append((m.rv - 12.) / m.rv_err)
        no_vsini += not np.isfinite(m.diagnostics['vsini_err'])
    assert no_vsini > 5  # the case under test occurs
    assert 0.7 < np.std(pulls) < 1.35 and abs(np.mean(pulls)) < 0.5


def _fast_rotator(seed, vsini=75.):
    tpl = synth.make_template((8000., 8300.), n_random=900, rng=np.random.default_rng(5))
    spec, _ = synth.make_spectrum(rv=12., resolution=30000., snr=40., vsini=vsini, wave_range=(8000., 8300.),
                                  template=tpl, rng=np.random.default_rng(seed))
    return spec, dict(template=tpl, rv_min=-300., rv_max=300., segment_res=150.)


def test_a_fast_rotator_finds_its_velocity_with_rotated_lines():
    """The segments' joint velocity is found with the star's rotation: with an unrotated template it is wrong for a
    fast rotator, and the segments confined near it scatter by km/s"""
    for seed in range(3):
        spec, opts = _fast_rotator(seed)
        cfg = _cfg(opts.pop('template'), fit_vsini=True, **opts)
        res = template_fit.measure(spec, injection.full_region(spec), cfg, rng=np.random.default_rng(0))
        assert res.n_regions == len(res.measurements)  # none lost
        assert abs(res.rv - 12.) < 0.6 and res.rv_err < 0.25, (seed, res.rv, res.rv_err)
        assert template_fit.rotation(res) == pytest.approx(75., abs=5.)


def test_an_unresolved_rotation_is_zero():
    spec, opts = _fast_rotator(0, vsini=0.)
    res = template_fit.measure(spec, injection.full_region(spec), _cfg(opts.pop('template'), fit_vsini=True, **opts),
                               rng=np.random.default_rng(0))
    assert template_fit.rotation(res) == 0.
