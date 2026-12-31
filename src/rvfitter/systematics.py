"""
Systematic error terms, kept separate from the statistical errors: the statistical,
template-spread and wavelength zero-point terms are reported separately, plus their quadrature total.

- `template_spread_details`: what an error in the Teff of the star's fixed template (one grid step, or the error of
  a measured Teff) does to the RV, measured with a template method (template_fit by default; it is fast); the other
  grids and the other template-window mode as diagnostics.
- `wavelength_zero_point`: the uncertainty of the wavelength zero point at the measurements' wavelengths.
"""
import dataclasses
import logging
from collections.abc import Sequence
from concurrent.futures import Executor
from typing import Any

import numpy as np

from . import regions as _regions
from .calibration.sky_zeropoint import curve_at
from .calibration.telluric_zeropoint import frame_factor
from .calibration.wavelength_correction import arc_kms
from .constants import C_KMS
from .logging_setup import demoted
from .methods import REGISTRY
from .methods import _common as C
from .numerics import rms
from .star import Star, pin
from .types import MethodResult, Region, Spectrum

__all__ = ['shape_template_spread', 'telluric_ref_template_spread', 'template_spread_details',
           'common_window_rvs', 'wavelength_zero_point']

log = logging.getLogger(__name__)


def _sd(vals) -> float:
    v = np.array([x for x in vals if np.isfinite(x)])
    return float(np.std(v, ddof=1)) if len(v) > 1 else np.nan


def common_window_rvs(results: Sequence[MethodResult | None], resolution: float, method: str) -> dict:
    """
    The RVs of one method's results (the best template's first, then its Teff neighbours') on the windows they share,
    so that the spread measures the change of template alone: only windows usable (`methods._common.usable`) in
    every result; a window whose RV at a neighbour differs from the best template's by more than one resolution
    element (c/R) has jumped to another minimum, which a one-step Teff change cannot do, so it is a failed fit and is
    dropped from all (logged at INFO). The rest are combined as the method does (`methods._common.finish`, without a
    new outlier rejection, which would let the window sets differ again).

    Returns 'rvs' (one per result, NaN for a None result; all NaN when no window remains, with a
    WARNING), 'dropped' {window: reason},
    'n_dropped' and 'n_common'.
    """
    have = [i for i, r in enumerate(results) if r is not None]  # a variant that could not be measured is NaN
    ok = [{m.region: m for m in results[i].measurements if C.usable(m)} for i in have]
    names = [n for n in ok[0] if all(n in u for u in ok[1:])] if ok else []
    limit = C_KMS / resolution
    dropped = {}
    for n in names:
        jumps = [u[n].rv - ok[0][n].rv for u in ok[1:]]
        if any(abs(j) > limit for j in jumps):
            dropped[n] = (f'RV {ok[0][n].rv:.1f} km/s at the best template, '
                          f'{", ".join(f"{u[n].rv:.1f}" for u in ok[1:])} km/s at its neighbours '
                          f'(more than c/R = {limit:.1f} km/s)')
    keep = [n for n in names if n not in dropped]
    for n, why in dropped.items():
        log.info('template spread: window %s dropped from all templates (failed fit, not template sensitivity): %s',
                 n, why)
    if not keep:
        log.warning('template spread: no window is usable at every template and not a failed fit; '
                    'sys_template is NaN')
        return dict(rvs=[np.nan] * len(results), dropped=dropped, n_dropped=len(dropped), n_common=len(keep))
    rvs = [np.nan] * len(results)
    for i, u in zip(have, ok, strict=True):  # copies: finish() records the combination on the measurements
        rvs[i] = C.finish(method, [dataclasses.replace(u[n], diagnostics=dict(u[n].diagnostics)) for n in keep],
                          0).rv
    return dict(rvs=rvs, dropped=dropped, n_dropped=len(dropped), n_common=len(keep))

def template_spread_details(spectrum: Spectrum, regions: dict[str, list[Region]], star: Star, *,
                            executor: Executor | None = None, rng: np.random.Generator,
                            method: str = 'template_fit') -> dict:
    """
    What an error in the star's Teff does to one template method's RV, and two diagnostics of the model

    Returns 'teff_steps' {label: rv} for the star's template (`star.fix`) and its Teff neighbours at its other
    parameters (`methods._common.teff_neighbours`: one grid step, or the error of a measured Teff,
    templates.teff_prior_err), 'grids' {grid: rv} for the best template of each configured grid (when several; each
    on the windows every grid models, `methods._common.shared_regions`), 'window_modes' {mode: rv} for 'features'
    and 'full', and [km/s] 'total' (sys_template), the standard deviation (ddof = 1) of the template's and its
    neighbours' RVs on the windows they share, each neighbour's change scaled to the Teff error (NaN without a
    neighbour), 'sd_grids' (the SD of the grids' RVs; NaN with one grid) and 'delta_modes' (full − features RV).
    The last two are diagnostics only: the grids differ in their physics, so their offsets are a model choice, not a
    measurement error of this spectrum; and below R 4500 'features' is used because the grids model the molecular
    bands poorly, so a 'full' fit that disagrees is a model failure (from R 4500 up both are the full spans). A
    variant that cannot be measured (ValueError) is NaN with a WARNING.
    """
    measure, cfg = REGISTRY[method], star.cfg
    regs = regions.get(method, [])
    out: dict[str, Any] = dict(teff_steps={}, grids={}, window_modes={}, sd_grids=np.nan, delta_modes=np.nan,
                               total=np.nan, windows_dropped={}, n_windows_dropped=0, n_windows_common=0,
                               failed_templates=[])
    if not regs:
        return out
    seeds = rng.spawn(3)
    opts = cfg.methods.options.get(method) or {}  # the method's RV search range [km/s] (the default is the widest)
    search = tuple(opts.get(k, C.TEMPLATE_DEFAULTS[k]) for k in ('rv_min', 'rv_max'))
    resolution = C.resolution_of(spectrum, cfg, opts)

    def run(c, rgs, seed, what):  # the variants' logs repeat the main run's: DEBUG
        try:
            with demoted():
                return measure(spectrum, rgs, c, executor=executor, rng=np.random.default_rng(seed))
        except ValueError as exc:
            log.warning('template spread: %s could not be measured (%s)', what, exc)
            return None

    def rv(res) -> float:
        return np.nan if res is None else float(res.rv)

    # (1) the RV change for the error of the Teff
    best = star.candidate
    near = C.teff_neighbours(best, C.teff_sigma(cfg.templates, best.param_dict['teff']))
    cands = [best, *(c for c, _ in near)]
    fits = [run(pin(cfg, c), regs, seed, f'template {c.label}')
            for c, seed in zip(cands, seeds[0].spawn(len(cands)), strict=True)]
    out['teff_steps'] = {c.label: rv(f) for c, f in zip(cands, fits, strict=True)}
    out['failed_templates'] = [c.label for c, f in zip(cands, fits, strict=True) if f is None]
    # the template's change alone, on the windows every template fits and none has failed
    common = common_window_rvs(fits, resolution, method)
    out.update(windows_dropped=common['dropped'], n_windows_dropped=common['n_dropped'],
               n_windows_common=common['n_common'])
    if out['failed_templates']:  # without an expected neighbour the templates are not all compared
        log.warning('template spread: sys_template is NaN, since it needs %s too', ', '.join(out['failed_templates']))
    else:
        v0, *vs = common['rvs']
        out['total'] = _sd([v0, *(v0 + k * (v - v0) for v, (_, k) in zip(vs, near, strict=True))])
    # (2) the best template of each grid (when several are configured), all on the windows every grid models, so their
    # spread is the model physics; the line-to-line spread is already tau_line
    if len(star.by_grid) > 1:
        shared = C.shared_regions(regs, list(star.by_grid), resolution, cfg, search)
        for (grid, cand), seed in zip(star.by_grid.items(), seeds[1].spawn(len(star.by_grid)), strict=True):
            out['grids'][grid] = rv(run(pin(cfg, cand), shared, seed, f'grid {grid}'))
        out['sd_grids'] = _sd(out['grids'].values())
    # (3) the other window mode
    mode = cfg.regions.template_windows
    other = 'full' if mode == 'features' else 'features'
    with demoted():
        sel = _regions.select(spectrum, teff=cfg.templates.teff_prior, methods=[method],
                              options=dataclasses.replace(_regions.options_for(cfg), template_windows=other))
    out['window_modes'] = {mode: rv(run(cfg, regs, seeds[2], f'window mode {mode}')),
                           other: rv(run(cfg, sel.get(method, []), seeds[2], f'window mode {other}'))}
    out['delta_modes'] = float(out['window_modes']['full'] - out['window_modes']['features'])
    log.info('template spread (%s): %.2f km/s about %s; grids SD %.2f km/s and full − features windows %.2f km/s '
             '(diagnostics, not in the spread)', method, out['total'], best.label, out['sd_grids'], out['delta_modes'])
    return out


def telluric_ref_template_spread(spectrum: Spectrum, regions: Sequence[Region], star: Star | None, *,
                                 executor: Executor | None = None, rng: np.random.Generator) -> float:
    """
    The template systematic [km/s] of telluric_ref: the RMS of the RV change when its star model is a Teff neighbour
    of the star's template (`methods._common.teff_neighbours`, scaled to the Teff error), on the same spectrum. 0 when
    the star model is a given `template` option or the grid has no Teff neighbour (no Teff choice to make).
    """
    from .methods import telluric_ref as T
    if star is None or C.options(star.cfg, T.METHOD, T.DEFAULTS)['template'] is not None:
        log.info('template spread: telluric_ref has a given star model, so no template choice: 0')
        return 0.
    near = C.teff_neighbours(star.candidate, C.teff_sigma(star.cfg.templates, star.candidate.param_dict['teff']))
    if not near:
        log.info('template spread: no Teff grid neighbour of the telluric_ref star model: 0')
        return 0.
    rvs = []
    for c in (star.candidate, *(c for c, _ in near)):
        try:
            with demoted():
                rvs.append(T.measure(spectrum, regions, pin(star.cfg, c), executor=executor, rng=rng).rv)
        except ValueError as exc:
            log.warning('template spread: telluric_ref with %s could not be measured (%s)', c.label, exc)
            rvs.append(np.nan)
    dv = [k * (v - rvs[0]) for v, (_, k) in zip(rvs[1:], near, strict=True)]
    dv = [v for v in dv if np.isfinite(v)]
    out = float(np.sqrt(np.mean(np.square(dv)))) if dv else np.nan
    log.info('template spread (telluric_ref): %.2f km/s about %s (%s)', out, star.candidate.label,
             ', '.join(c.label for c, _ in near))
    return out


def shape_template_spread(measurements: Sequence) -> float:
    """
    The template systematic [km/s] of shape-corrected line centring: the RMS, over the shape template's ±1 Teff-step
    neighbours, of the inverse-variance weighted mean change of the lines' shape offsets from the nominal template's.
    A template shifts every line coherently, so this is the method-level analogue of `template_spread_details`'
    one-step term (no template_fit RV exists to vary). NaN without neighbours or usable lines.
    """
    ms = [m for m in measurements if m.diagnostics.get('shape_offsets') and np.isfinite(m.rv_err) and m.rv_err > 0]
    if not ms:
        return np.nan
    nominal = ms[0].diagnostics['shape_template']
    alts = [t for t in ms[0].diagnostics['shape_offsets'] if t != nominal]
    shifts = []
    for t in alts:
        d = np.array([m.diagnostics['shape_offsets'][t] - m.diagnostics['shape_offsets'][nominal] for m in ms])
        w = np.array([m.rv_err ** -2. for m in ms])
        ok = np.isfinite(d)
        if ok.any():
            shifts.append(float(np.sum(w[ok] * d[ok]) / np.sum(w[ok])))
    return float(np.sqrt(np.mean(np.square(shifts)))) if shifts else np.nan


def wavelength_zero_point(spectrum: Spectrum, *, wave: np.ndarray | Sequence[float] | None = None) -> float:
    """
    The wavelength zero-point systematic [km/s]: the larger of the arc-RMS term and the zero-point term

    - Arc RMS (`wavelength_correction.arc_kms`): a lower bound, since an internally consistent arc fit can hide a
      distortion of the whole solution (J1745: arc RMS ≈3 km/s against a +10 to +25 km/s sky-line distortion).
    - Zero point: the RMS, over the measurements' wavelengths `wave`, of the uncertainty σ(λ) of the measured curve
      (sky, else telluric), with its model spread for a sky curve, and of what is left of the shift Δv(λ) in the
      wavelengths (`wavelength_correction._remove_shift`), since the RV is wrong by it. The shift is the star's own
      (telluric curve); the sky's without one, or when the reduction applied the star - sky offset. Without `wave`,
      the curves' summary values.
    - Tellurics that could not be measured: a star anywhere in the slit (``meta['star_in_slit_kms']``).

    NaN if neither term is known.
    """
    meta = spectrum.meta
    arc = arc_kms(spectrum)
    lam = None if wave is None else np.asarray(wave, dtype=float)
    if lam is not None:
        lam = lam[np.isfinite(lam)]
        lam = lam if len(lam) else None
    sky, star = meta.get('sky_zeropoint'), meta.get('telluric_zeropoint')
    from_star = bool(star) and not (sky and meta.get('star_sky_applied'))
    zp = meta.get('star_in_slit_kms', np.nan)
    if (sky or star) and lam is None:
        err = sky['zp_sky_err'] if sky else star['zp_tell_err']
        zp = float(np.hypot(err, star['zp_tell_kms'] if from_star else sky['zp_sky_kms']))
    elif sky or star:
        lam = lam / frame_factor(meta)  # observatory frame
        spread = sky.get('zp_sky_model_spread') if sky else None
        spread = float(spread) if spread is not None and np.isfinite(spread) else 0.
        err = np.hypot(rms(curve_at(sky or star, lam)[1]), spread)
        zp = float(np.hypot(err, rms(curve_at(star if from_star else sky, lam)[0])))
    vals = [v for v in (arc, zp) if np.isfinite(v)]
    return float(max(vals)) if vals else np.nan
