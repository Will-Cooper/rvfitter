"""
Orchestration of an analysis: objects, methods, combination and output.

Objects are processed sequentially; parallelism is used inside an object (a process pool passed down to the
methods), so results do not depend on ``n_procs``.
"""
import copy
import logging
import multiprocessing
import os
import threading
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__, archives, barycentric, combine, regions, resolution, spectral_type, systematics
from .calibration import wavelength_correction as wcorr
from .config import resolution_too_low
from .constants import C_KMS
from .methods import REGISTRY, binary, forward, template_fit
from .methods._common import check_grid_coverage, resolution_of
from .refit import apply_patch, config_for_object, object_seed, plain
from .results import EXCLUDE_FLAGS, FLAGS, METHOD_AGREEMENT_RESEL, few_regions_note, total_err
from .star import Star, fix
from .types import Measurement, MethodResult, NoVelocityError, ObjectResult, Spectrum

__all__ = ['run', 'measure_object', 'refit_object', 'enabled_methods', 'region_selector', 'NoMethodsError']

log = logging.getLogger(__name__)

Failures = list[tuple[str, str]]
StepCallback = Callable[[str, str], None]  # (object, method), called just before the method starts


class NoMethodsError(ValueError):
    """No method, or an unknown one, is requested; the message is user-ready"""


class _Cancelled(Exception):
    """Raised inside measure_object when the cancel event is set"""


def enabled_methods(cfg: Any, override: Sequence[str] | None = None) -> list[str]:
    """Names of the methods to run, from ``override`` or ``cfg.methods.enabled``; none or an unknown one raises"""
    names = list(override or cfg.methods.enabled)
    unknown = [m for m in names if m not in REGISTRY]
    if not names or unknown:
        raise NoMethodsError('no RV methods available: ' + (f'unknown {", ".join(unknown)}' if unknown else
                                                            'none is enabled') +
                             f' (implemented: {", ".join(sorted(REGISTRY))})')
    return names


def template_methods(cfg: Any, names: Sequence[str] | None = None) -> list[str]:
    """
    Of ``names`` (default the enabled methods), those that read the template grid: all but linecentre (unless its
    shape_correction is on), and none given its own template by the method option ``template``
    """
    out = []
    for m in names if names is not None else cfg.methods.enabled:
        opts = cfg.methods.options.get(m, {})
        if opts.get('template') is not None:
            continue
        if m != 'linecentre' or opts.get('shape_correction'):
            out.append(m)
    return out


def needs_templates(cfg: Any, names: Sequence[str] | None = None) -> bool:
    """Whether the run reads the template grid: a template method"""
    return bool(template_methods(cfg, names))


def _failed(method: str, exc: Exception) -> MethodResult:
    meas = Measurement(method, '', float('nan'), float('nan'), FLAGS['fit_failed'],
                       {'error': f'{type(exc).__name__}: {exc}', 'no_velocity': isinstance(exc, NoVelocityError)})
    return MethodResult(method, float('nan'), float('nan'), 0, [meas])


def _found_none(res: MethodResult) -> bool:
    """Whether a method without a velocity searched the data and found none (NoVelocityError, or every region it
    measured failed or was excluded), as opposed to one that could not run on it (`_failed`: no region)"""
    return any(m.diagnostics.get('no_velocity') or m.region for m in res.measurements)


def methods_verdict(results: dict[str, MethodResult], resolution: float) -> str | None:
    """
    `resolution` (the lowest R the methods used) is needed only when two or more methods give a velocity.
    Why the methods' velocities do not make an RV, else None. Methods that disagree by more than
    METHOD_AGREEMENT_RESEL resolution elements (c/R) measure different things, so at least one is a chance match;
    one method's velocity alone is not adopted when another method searched the same data and found none. A method
    that could not run on the spectrum (no grid coverage, no regions) says nothing either way.
    """
    found = {m: r.rv for m, r in results.items() if np.isfinite(r.rv)}
    if len(found) > 1 and not (np.isfinite(resolution) and resolution > 0):
        raise ValueError(f'resolution must be positive, not {resolution}')
    resel = C_KMS / resolution if len(found) > 1 else np.nan
    if len(found) > 1 and (spread := max(found.values()) - min(found.values())) > METHOD_AGREEMENT_RESEL * resel:
        return (f'the methods disagree by {spread:.0f} km/s, {spread / resel:.1f} resolution elements of '
                f'{resel:.1f} km/s (at most {METHOD_AGREEMENT_RESEL:g}): '
                + ', '.join(f'{m} {v:+.1f}' for m, v in found.items()))
    none = [m for m, r in results.items() if m not in found and _found_none(r)]
    if len(found) == 1 and none:
        (m, v), = found.items()
        return f'only {m} finds a velocity ({v:+.1f} km/s); {", ".join(none)} searched the same data and found none'
    return None


def _barycentric(spectra: Sequence[Spectrum], cfg: Any, mode: str, name: str) -> tuple[list[Spectrum], dict]:
    """The spectra in the requested frame, and the record of what was applied (the mean over epochs)"""
    frame = cfg.velocity_frame.frame
    corrected, kmss, sources = [], [], []
    for spec in spectra:
        kms, source = barycentric.correction(spec, mode=mode, frame=frame, overrides=cfg.velocity_frame.overrides)
        log.info('%s: barycentric correction %.3f km/s (%s)', name, kms, source)
        if source != 'skipped' and kms:  # recorded, so the telluric zero point can return to the observatory frame
            shifted = barycentric.apply(spec, kms)
            corrected.append(replace(shifted, meta={**shifted.meta, 'barycentric_applied_kms': float(kms)}))
        else:
            corrected.append(spec)
        kmss.append(float(kms))
        sources.append(source)
    return corrected, {'applied_kms': float(np.mean(kmss)), 'source': sources[0], 'frame': frame,
                       'frame_unknown': 'unknown' in sources}


def region_selector(cfg: Any, names: list[str], overrides: bool = True) -> Callable[[Spectrum], dict]:
    """`regions.select` for these methods with the configured options (and ``regions.overrides`` if `overrides`)"""
    opts = regions.options_for(cfg)
    ov = cfg.regions.overrides if overrides else None
    return lambda spec: regions.select(spec, teff=cfg.templates.teff_prior, methods=names, overrides=ov, options=opts)


def _fix_star(spectra: Sequence[Spectrum], cfg: Any, names: list[str], name: str, executor: Executor | None,
              cancel: threading.Event | None) -> Star | Exception | None:
    """The star's one template (`star.fix`) if anything enabled reads the grid; the error if it cannot be had, which
    each method that needs it then reports"""
    binary_reads_grid = cfg.methods.binary and (cfg.methods.options.get('template_fit') or {}).get('template') is None
    if not (needs_templates(cfg, names) or binary_reads_grid):
        return None
    if cancel is not None and cancel.is_set():
        raise _Cancelled
    try:
        return fix(spectra, cfg, executor=executor)
    except Exception as exc:  # noqa: BLE001 - raised again in, and recorded by, each method that needs it (_star_for)
        return exc


def _star_for(fixed: Star | Exception | None, method: str, cfg: Any) -> Star | None:
    """The star whose template `method` measures with, None if it reads no grid; raises if the star was not fitted"""
    if not template_methods(cfg, [method]):
        return None
    if isinstance(fixed, Exception):
        raise fixed
    return fixed


def _record_star(res: MethodResult, fixed: Star | None) -> MethodResult:
    """The fit of the star's template on each of the method's measurements"""
    if fixed is not None:
        for meas in res.measurements:
            meas.flag |= fixed.flag
            meas.diagnostics.update(fixed.diagnostics)
    return res


def _run_methods(spec: Spectrum, sel: dict, names: list[str], cfg: Any, fixed: Star | Exception | None,
                 executor: Executor | None, rngs: dict[str, np.random.Generator], name: str,
                 cancel: threading.Event | None, failures: Failures,
                 on_step: StepCallback | None = None) -> dict[str, MethodResult]:
    """
    Each method's result, those that read the grid with the star's template (``fixed``). template_fit runs first: the
    rotation it resolves broadens the templates of ccf and telluric_ref, unless their own `vsini` option is set. With
    an unrotated template the ccf locked on to a wrong velocity for a fast rotator (2MASS J1807+5015, 73.6 km/s,
    IGRINS: 10 km/s off)
    """
    def run(m: str) -> MethodResult:
        regs = sel.get(m, [])
        if not regs:
            given = dict(teff=cfg.templates.teff_prior, method=m, options=regions.options_for(cfg))
            if why := regions.signal_refusal(spec, **given) or regions.prior_refusal(spec, **given):
                raise ValueError(why)
        of_star = _star_for(fixed, m, cfg)
        cfg_m = cfg if of_star is None else of_star.cfg
        if m in ('ccf', 'telluric_ref') and 'template_fit' in out and 'vsini' not in cfg.methods.options.get(m, {}):
            if vsini := template_fit.rotation(out['template_fit']):
                log.info('%s: %s uses the vsini of the template fit, %.0f km/s', name, m, vsini)
                cfg_m = copy.deepcopy(cfg_m)
                cfg_m.methods.options.setdefault(m, {})['vsini'] = vsini
        return _record_star(REGISTRY[m](spec, regs, cfg_m, executor=executor, rng=rngs[m]), of_star)

    out: dict[str, MethodResult] = {}
    for m in sorted(names, key=lambda m: m != 'template_fit'):
        if cancel is not None and cancel.is_set():
            raise _Cancelled
        if on_step is not None:
            on_step(name, m)
        out[m] = _guarded(lambda m=m: run(m), m, name, failures)
    return {m: out[m] for m in names}


def _binary(spectra: list[Spectrum], cfg: Any, fixed: Star | Exception | None, name: str,
            failures: Failures) -> dict:
    """The single- versus two-template test of each epoch (`methods.binary`): the largest ΔBIC, flag if any"""
    select = region_selector(cfg, ['template_fit'])
    try:
        of_star = _star_for(fixed, 'template_fit', cfg)
        cfg_b = cfg if of_star is None else of_star.cfg
        tests = [binary.test(s, select(s)['template_fit'], cfg_b) for s in spectra]
    except ValueError as exc:  # the test cannot run on these data
        log.error('%s: binary test failed: %s', name, exc)
        failures.append((f'{name} binary', f'ValueError: {exc}'))
        return {}
    return dict(dbic=max(t['dbic'] for t in tests), flag=any(t['flag'] for t in tests), epochs=tests)


def _guarded(call: Callable[[], Any], method: str, name: str, failures: Failures, n: int | None = None) -> Any:
    """call(); if it raises, the failure is logged and recorded and `_failed` is returned (a list of n with n)"""
    try:
        return call()
    except Exception as exc:  # noqa: BLE001 - the one (object, method) guard: a failure never stops a batch
        if isinstance(exc, ValueError):  # a method's documented refusal ("cannot measure"): its message says why
            log.error('%s: method %s failed: %s', name, method, exc)
            log.debug('%s: method %s traceback', name, method, exc_info=exc)  # ValueError may also be a bug
        else:
            log.exception('%s: method %s failed', name, method)
        failures.append((f'{name} {method}', f'{type(exc).__name__}: {exc}'))
        return _failed(method, exc) if n is None else [_failed(method, exc) for _ in range(n)]


def _measurement_wave(meas: Measurement) -> float:
    """A representative wavelength of a measurement's region (line centre, else the median fitted wavelength)"""
    d = meas.diagnostics
    for key in ('centre', 'wave_centre'):
        if d.get(key) is not None and np.isfinite(d[key]):
            return float(d[key])
    w = d.get('wave')
    return float(np.median(np.asarray(w, dtype=float))) if w is not None and len(w) else float('nan')


def _measurement_waves(per_epoch: list[dict[str, MethodResult]]) -> list[list[float]]:
    """The wavelengths of each epoch's usable measurements"""
    return [[lam for res in res_by_method.values() for meas in res.measurements
             if np.isfinite(lam := _measurement_wave(meas)) and np.isfinite(meas.rv) and not meas.flag & EXCLUDE_FLAGS]
            for res_by_method in per_epoch]


def _wavelength_term(spec: Spectrum, w: np.ndarray | None, cfg: Any, name: str) -> tuple[float, str]:
    """
    sys_wavezp of one epoch and what it is: ``calibration.zero_point_tied`` (the error of the reduction's tie to the
    sky, whose wavelengths are those in use); else `systematics.wavelength_zero_point`
    """
    measured = float(systematics.wavelength_zero_point(spec, wave=w))
    tied = cfg.calibration.zero_point_tied
    if tied is None:
        if spec.meta.get('sky_zeropoint') or spec.meta.get('telluric_zeropoint'):
            return measured, 'measured'
        return measured, 'star anywhere in the slit' if 'star_in_slit_kms' in spec.meta else 'arc RMS only'
    value = wcorr.setting_kms(tied, spec, 'calibration.zero_point_tied')
    log.info('%s: sys_wavezp = %.1f km/s, the reduction\'s tie to the sky (calibration.zero_point_tied = %s), '
             'replacing the measured %.1f km/s (the sky curve is reported as a check)', name, value, tied, measured)
    return value, f'tied (calibration.zero_point_tied = {tied})'


def _zero_point_terms(corrected: list[Spectrum], infos: list[dict], waves: list[list[float]], cfg: Any,
                      name: str) -> list[dict]:
    """The zero-point systematics of each epoch, at the wavelengths of its measurements"""
    out = []
    for spec, info, lams in zip(corrected, infos, waves, strict=True):
        w = np.asarray(lams) if lams else None
        term = wcorr.star_sky_term(info, spec, w, cfg, name)
        wzp, wterm = _wavelength_term(spec, w, cfg, name)
        out.append({**{key: info[key] for key in wcorr.ZP_KEYS}, 'zp_flags': int(info['zp_flags']) | term['flags'],
                    'wavelength_zero_point': wzp, 'wavezp_term': wterm,
                    'star_sky': term['value'], 'star_sky_term': term['term'], 'slit_prior': term['prior'],
                    'slit': term['slit']})
    return out


def measure_object(spectra: Sequence[Spectrum], cfg: Any, executor: Executor | None, rng: np.random.Generator, *,
                   name: str | None = None, methods: Sequence[str] | None = None, bary: str | None = None,
                   cancel: threading.Event | None = None, failures: Failures | None = None,
                   on_step: StepCallback | None = None) -> ObjectResult:
    """
    Measure one object (one or more spectra)

    Runs the barycentric correction, the wavelength zero point, region selection, each enabled method, the
    combination and the systematics. A method that raises is logged with its traceback, recorded as a failed
    measurement (flag fit_failed) and appended to ``failures``; the object carries on. If ``cancel`` is set
    between methods, ``_Cancelled`` is raised (handled by ``run``). ``on_step(name, method)`` is called in this
    process just before each method of each epoch (the methods run one after another here; ``executor`` only
    parallelises inside a method). Several spectra are epochs: each is measured
    on its own and the epochs are combined in a second level (random effects over the epochs' RVs), so a common
    per-epoch offset is not averaged down by the number of regions.
    """
    names = enabled_methods(cfg, methods)
    failures = [] if failures is None else failures
    name = name or str(spectra[0].meta.get('object', Path(spectra[0].source).stem))
    spectra = [barycentric.settle_airmass(s, cfg.velocity_frame.overrides, name) for s in spectra]  # R needs it
    mode = bary or cfg.velocity_frame.correction
    spectra = [barycentric.settle_shift(s, mode, cfg.velocity_frame.frame, cfg.velocity_frame.overrides, name)
               for s in spectra]  # the telluric and sky lines are measured in the observatory frame
    spectra = [resolution.settle(s, cfg, name) for s in spectra]  # before any template is broadened to R
    corrected, bary_info = _barycentric(spectra, cfg, mode, name)
    bary_info.update(resolution=spectra[0].resolution, resolution_source=';'.join(
        s.meta.get('resolution_source', '') for s in spectra))
    config_hash = _config_hash(cfg)  # of the settings as given
    cfg, star_note = spectral_type.settle(cfg, corrected)
    if star_note:
        log.warning('%s: %s', name, star_note)
    select = region_selector(cfg, names)

    # wavelength zero point: measured, and removed where the star's own telluric lines fix it
    cal_infos = []
    for k, (raw, spec) in enumerate(zip(spectra, corrected, strict=True)):
        corrected[k], info = wcorr.measure(raw, spec, cfg, name)
        corrected[k] = resolution.check_seeing(corrected[k], info['slit'], name)
        cal_infos.append(info)

    method_rngs = dict(zip(names, rng.spawn(len(names)), strict=True))
    sels = [select(spec) for spec in corrected]
    fixed = _fix_star(corrected, cfg, names, name, executor, cancel)
    joint = forward.METHOD in names and len(corrected) > 1  # one forward model shared by the epochs
    per_epoch = [_run_methods(spec, sel, [m for m in names if not (joint and m == forward.METHOD)], cfg, fixed,
                              executor, method_rngs, name, cancel, failures, on_step)
                 for spec, sel in zip(corrected, sels, strict=True)]
    if joint:
        if cancel is not None and cancel.is_set():
            raise _Cancelled
        if on_step is not None:
            on_step(name, forward.METHOD)

        def fit_epochs() -> list[MethodResult]:
            of_star = _star_for(fixed, forward.METHOD, cfg)
            res = forward.fit_epochs(corrected, [s.get(forward.METHOD, []) for s in sels],
                                     cfg if of_star is None else of_star.cfg, executor=executor,
                                     rng=method_rngs[forward.METHOD])
            return [_record_star(r, of_star) for r in res]

        fits = _guarded(fit_epochs, forward.METHOD, name, failures, n=len(corrected))
        for res, fit in zip(per_epoch, fits, strict=True):
            res[forward.METHOD] = fit
    for res_by_method, spec in zip(per_epoch, corrected, strict=True):  # an estimated R flags every measurement
        too_low = resolution_too_low(spec.resolution)
        if too_low:
            log.warning('%s: %s', name, too_low)
        bits = (FLAGS['resolution_estimated'] * (spec.meta.get('resolution_source') == 'estimated')
                | FLAGS['resolution_implausible'] * bool(spec.meta.get('resolution_implausible'))
                | FLAGS['resolution_too_low'] * bool(too_low)
                | FLAGS['resolution_measured'] * bool(spec.meta.get('resolution_measured'))
                | FLAGS['resolution_seeing_limited'] * bool(spec.meta.get('resolution_seeing_limited'))
                | FLAGS['resolution_unphysical'] * bool(spec.meta.get('resolution_unphysical')))
        for meas in (m for r in res_by_method.values() for m in r.measurements):
            meas.flag |= bits
    zp_epochs = _zero_point_terms(corrected, cal_infos, _measurement_waves(per_epoch), cfg, name)

    # several epochs: regions become '<epoch>:<region>', and the epochs are combined in a second level
    labels = combine.epoch_labels(corrected)
    per_method = {m: [r[m] for r in per_epoch] for m in names}
    epoch_info: dict[str, Any] = {}
    if len(corrected) > 1:
        epoch_info = combine.epoch_summaries(per_method, labels, cfg.combine.tau_scale, name,
                                             sys=[z['wavelength_zero_point'] for z in zp_epochs])
        for lst in per_method.values():
            for label, res in zip(labels, lst, strict=True):
                for meas in res.measurements:
                    meas.diagnostics['epoch'] = label
                    meas.region = f'{label}:{meas.region}'
    results = {m: lst[0] if len(lst) == 1 else combine.method_over_epochs(m, lst, labels, name)
               for m, lst in per_method.items()}
    for m, res in results.items():
        if np.isfinite(res.rv):
            log.info('%s: %.1f ± %.1f km/s', m, res.rv, res.rv_err)
        else:
            log.info('%s: no result', m)

    good = {m: r for m, r in results.items() if np.isfinite(r.rv)}
    # the R the velocities were measured at, from each method's own options; needed only to compare two or more
    r_used = (min(resolution_of(s, cfg, cfg.methods.options.get(m) or {}) for s in corrected for m in good)
              if len(good) > 1 else np.nan)
    verdict = methods_verdict(results, r_used)
    if verdict:
        failures.append((f'{name} adopted RV', f'NoVelocityError: {verdict}'))
        good = {}
    elif len(good) == 1 and len(results) > 1:
        log.warning('%s: only %s gives a velocity (%s could not run on this spectrum), so no other method checks it',
                    name, *good, ', '.join(m for m in results if m not in good))
    adopted: dict[str, Any] = {}
    if good and epoch_info:
        adopted = combine.adopted_over_epochs(epoch_info, cfg.combine.tau_scale, name)
    elif good:  # every usable per-region measurement of those methods; flagged ones are excluded (and logged)
        adopting = {m: r for m, r in combine.adopting(results).items() if m in good}
        if adopting:
            adopted = combine.hierarchical_from_methods(adopting, tau_scale=cfg.combine.tau_scale)
            if not np.isfinite(adopted['median']):  # nothing usable after the exclusions
                adopted = {}
        else:
            why = f'only {", ".join(good)} gave a velocity; it needs one of {", ".join(combine.ADOPTED_METHODS)}'
            failures.append((f'{name} adopted RV', why))
    if adopted and epoch_info:
        adopted['epochs'] = epoch_info
    if adopted:
        log.info('%s: adopted RV %.2f ± %.2f km/s', name, adopted['median'], adopted['err'])
    else:
        log.warning('%s: no adopted RV%s', name, f': {verdict}' if verdict else '')

    binary_info = _binary(corrected, cfg, fixed, name, failures) if cfg.methods.binary else {}
    sysd = wcorr.combine_epochs(zp_epochs)
    frame_flag = wcorr.ZP_FLAGS['frame_unknown'] * bary_info.pop('frame_unknown')
    bary_info['zp_flags'] = int(sysd.pop('zp_flags')) | frame_flag
    if 'linecentre' in results:  # True only with the opt-in, template-calibrated shape correction
        sysd['linecentre_shape_correction'] = any(m.diagnostics.get('shape_correction')
                                                  for m in results['linecentre'].measurements)
    # methods that contributed a usable measurement (an enabled template method that failed everywhere does not)
    used = {m for m, r in results.items()
            if any(np.isfinite(x.rv) and not x.flag & EXCLUDE_FLAGS for x in r.measurements)}
    # the spread is measured with a used grid-template method on its own regions: template_fit when used, else the
    # first enabled one; telluric_ref (a star model nearest the priors) and shape-corrected linecentre (templates
    # calibrate the line shapes only) have their own one-Teff-step terms
    grid_methods = [m for m in template_methods(cfg, names) if m in used and m not in ('linecentre', 'telluric_ref')]
    spread_method = 'template_fit' if 'template_fit' in grid_methods else next(iter(grid_methods), None)
    if spread_method is None and 'telluric_ref' in used:  # its star model is the template varied
        sysd['template_spread'] = systematics.telluric_ref_template_spread(
            corrected[0], sels[0].get('telluric_ref', []), fixed, executor=executor, rng=rng.spawn(1)[0])
    elif spread_method is None and not sysd.get('linecentre_shape_correction'):
        sysd['template_spread'] = 0.  # model-free line centring alone: no template term (absent, not unknown)
    elif spread_method is None:  # shape-corrected line centring alone: its templates shift every line coherently
        sysd['template_spread'] = systematics.shape_template_spread(
            [x for x in results['linecentre'].measurements if np.isfinite(x.rv) and not x.flag & EXCLUDE_FLAGS])
    else:
        spread = systematics.template_spread_details(corrected[0], sels[0], fixed, executor=executor,
                                                     rng=rng.spawn(1)[0], method=spread_method)
        sysd['template_spread'] = float(spread['total'])
        sysd['template_window_delta'] = float(spread['delta_modes'])  # a diagnostic, not in sys_template
        sysd['template_grid_sd'] = float(spread['sd_grids'])  # a diagnostic (model choice), not in sys_template
        sysd['template_windows_dropped'] = int(spread['n_windows_dropped'])  # failed fits left out of sys_template
        if spread['n_windows_common'] < 1:
            bary_info['zp_flags'] |= wcorr.ZP_FLAGS['template_windows_none']
        if spread['failed_templates']:
            bary_info['zp_flags'] |= wcorr.ZP_FLAGS['template_neighbour_failed']
    sysd['floor'] = float(cfg.combine.systematic_floor)
    delta, total = sysd.get('template_window_delta', np.nan), total_err(adopted.get('err'), sysd)
    if abs(delta) > 3. * total:  # False when either is NaN
        win = spread['window_modes']
        log.warning('%s: the full-span template fit (%.2f km/s) differs from the features fit (%.2f km/s) by '
                    '%.2f km/s, more than 3 × rv_total_err (%.2f km/s): the grid models the molecular bands poorly '
                    '(not in sys_template)', name, win['full'], win['features'], delta, total)
    unknown = [k for k, v in (('the adopted error', adopted.get('err')), ('sys_template', sysd['template_spread']),
                              ('sys_wavezp', sysd.get('wavelength_zero_point')),
                              ('sys_star_sky', sysd.get('star_sky_systematic')))
               if v is None or not np.isfinite(v)]
    if unknown:  # results._quad never counts an unknown term as 0
        bary_info['zp_flags'] |= wcorr.ZP_FLAGS['total_err_undefined']
        log.warning('%s: no total error can be given, because %s cannot be computed for this spectrum: the RV error '
                    'is the measurement error only (the log says what is missing)', name, ', '.join(unknown))
    result = ObjectResult(object=name, files=[s.source for s in spectra], methods=results, adopted=adopted,
                          systematics=sysd, barycentric=bary_info, binary=binary_info, config_hash=config_hash,
                          version=__version__, star_note=star_note)
    if note := few_regions_note(result):  # kept, and said: nothing in such a method checks one region with another
        log.warning('%s: %s', name, note)
    return result


def _config_hash(cfg: Any) -> str:
    try:
        return str(cfg.hash())
    except TypeError as exc:  # option values that are not TOML data, e.g. an in-memory template Spectrum
        log.warning('the configuration cannot be hashed (%s): config_hash is empty', exc)
        return ''


def _read_all(cfg: Any, inputs: Iterable[str | Path], medium: str, failures: Failures | None = None
              ) -> list[Spectrum]:
    """The spectra of ``inputs`` (files, directories, archives, or 'file.fits[hdu]' sources) as ``cfg.input`` says"""
    spectra = []
    for inp in ([inputs] if isinstance(inputs, (str, Path)) else inputs):
        spectra += archives.load_spectra(archives.collect_inputs(Path(inp)), failures, medium=medium,
                                         hdu=cfg.input.hdu, resolution=cfg.input.resolution,
                                         objects=cfg.input.objects, cube=cfg.input.cube)
    return spectra


def _measure(spectra: Sequence[Spectrum], cfg: Any, n_procs: int | None, rng: np.random.Generator, **kw
             ) -> ObjectResult:
    """
    `measure_object` with a spawn-context process pool (safe with Qt threads) when ``n_procs`` > 1, after checking
    that the configured grids cover the object's priors when the run reads them (GridCoverageError otherwise)
    """
    if needs_templates(cfg, enabled_methods(cfg, kw.get('methods'))):
        check_grid_coverage(cfg.templates)
    pool = (ProcessPoolExecutor(n_procs, mp_context=multiprocessing.get_context('spawn'))
            if n_procs and n_procs > 1 else nullcontext())
    with pool as ex:
        return measure_object(spectra, cfg, ex, rng, **kw)


def run(cfg: Any, inputs: str | Path | Iterable[str | Path] | None = None, *, n_procs: int | None = None,
        medium: str | None = None, methods: Sequence[str] | None = None, bary: str | None = None,
        on_object: Callable[[ObjectResult], None] | None = None, cancel: threading.Event | None = None,
        failures: Failures | None = None, on_step: StepCallback | None = None) -> list[ObjectResult]:
    """
    Run the analysis on all spectra found in ``inputs`` (default ``cfg.input.paths``)

    Objects are processed one after another (``[i/N] name``). ``n_procs``, ``medium``, ``methods`` and ``bary``
    override the config. ``on_object`` is called with each finished object, ``on_step(object, method)`` (in this
    process) just before each method of each epoch; if ``cancel`` is set (checked between
    objects and between methods) the results so far are returned and the interrupted object is dropped. Every
    skipped file and failed (object, method) is appended to ``failures`` as ``(what, why)`` and summarised at
    ERROR at the end. When the run reads templates, a configured grid more than one grid step from the priors stops
    it before anything is read (GridCoverageError).
    """
    names_enabled = enabled_methods(cfg, methods)  # fail before reading anything
    if needs_templates(cfg, names_enabled):
        check_grid_coverage(cfg.templates)
    failures = [] if failures is None else failures
    n_procs = cfg.parallel.n_procs if n_procs is None else n_procs
    if n_procs is None:  # automatic: a pool only pays off for the MCMC
        n_procs = max(1, (os.cpu_count() or 1) - 1) if 'forward_mcmc' in names_enabled else 1
    spectra = _read_all(cfg, cfg.input.paths if inputs is None else inputs, medium or cfg.input.medium, failures)
    groups = archives.group_by_object(spectra, cfg.grouping.override)
    names = sorted(groups)
    log.info('Read %d spectra of %d objects', len(spectra), len(names))
    out: list[ObjectResult] = []
    for i, name in enumerate(names, start=1):
        if cancel is not None and cancel.is_set():
            log.warning('Cancelled after %d of %d objects', len(out), len(names))
            break
        log.info('[%d/%d] %s', i, len(names), name)
        obj_cfg = config_for_object(cfg, name)
        try:
            res = _measure(groups[name], obj_cfg, n_procs, np.random.default_rng(object_seed(cfg.seed, name)),
                           name=name, methods=methods, bary=bary, cancel=cancel, failures=failures, on_step=on_step)
        except _Cancelled:
            log.warning('Cancelled during %s', name)
            break
        res.refitted = obj_cfg is not cfg  # `config_for_object` returns cfg itself when no patch applies
        out.append(res)
        if on_object is not None:
            on_object(res)
    if failures:
        log.error('%d failure(s) during the run:', len(failures))
        for what, why in failures:
            log.error('  %s: %s', what, why)
    return out


def refit_object(result: ObjectResult, cfg: Any, cfg_patch: dict, *, inputs: Sequence[str | Path] | None = None,
                 n_procs: int | None = 1, medium: str | None = None, methods: Sequence[str] | None = None,
                 bary: str | None = None) -> tuple[ObjectResult, Any]:
    """
    Rerun one object with ``cfg_patch`` merged into ``cfg`` (not modified); returns the result and the new Config

    The patch (e.g. from `refit.suggested_refits`, after downloading any grid it needs) is recorded as
    ``{'object': name, 'patch': ...}`` in ``new_cfg.refits`` (written as ``[[refits]]``), so `run` applies it to
    that object only. The seed is `refit.object_seed`, so running the written TOML on any inputs containing this
    object reproduces the refit.
    """
    new_cfg = apply_patch(cfg, {})
    new_cfg.refits.append({'object': result.object, 'patch': plain(cfg_patch)})
    obj_cfg = config_for_object(new_cfg, result.object)
    obj_cfg.validate()
    log.info('Refitting %s with %s', result.object, plain(cfg_patch))
    spectra = _read_all(obj_cfg, list(inputs or result.files), medium or obj_cfg.input.medium)
    if not spectra:
        raise FileNotFoundError(f'none of the files of {result.object} could be read: {result.files}')
    res = _measure(spectra, obj_cfg, n_procs, np.random.default_rng(object_seed(new_cfg.seed, result.object)),
                   name=result.object, methods=methods, bary=bary)
    res.refitted = True
    return res, new_cfg
