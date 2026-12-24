"""The best template's parameters and, at an edge of the Teff searched, guidance for a refit."""
import logging
import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from .. import templates as T

__all__ = ['TEMPLATE_COLUMNS', 'template_summary', 'grid_names']

log = logging.getLogger(__name__)

TEMPLATE_COLUMNS = ('teff', 'logg', 'met', 'alpha')


def grid_names(tcfg: Any) -> list[str]:
    """The configured grid names (``templates.grid`` may be one name or a list)"""
    return [tcfg.grid] if isinstance(tcfg.grid, str) else [str(x) for x in tcfg.grid]


def _encoded_axes(grid) -> set[str]:
    """Axes a grid really has: encoded in its file names, or taking more than one value"""
    named = set(re.compile(grid.meta.pattern).groupindex)
    return {a for a in grid.axes if a in named or len(grid.axis_values(a)) > 1}


def template_summary(method: str, cands: Sequence, scores: Sequence[float], best: Any, dof: int,
                     tcfg: Any = None) -> dict:
    """
    The best template, its χ², χ²-weighted parameter estimates and any Teff edge, with guidance

    Weights over the candidates of the best grid are exp(−Δχ²/(2s)), with s = max(1, χ²_min/ν), so that a fit
    dominated by model mismatch does not give unrealistically sharp parameters. If the best candidate is at the
    low or high end of the Teff searched (at least two values), the edge is reported with guidance: widen
    `templates.teff_range` if the grid extends further, otherwise a known grid that covers the region (download
    command and configuration patch, also as data for a GUI). Only Teff counts: log g, [M/H] and the other axes
    may end at the best fit (the grids end at field-dwarf gravity, log g 5.5), which is no reason to doubt it.
    ``tcfg`` (the TemplatesConfig) gives the grids to keep in such a patch; None keeps the best grid only.

    Returns 'template_grid', 'template_label', 'template_<axis>' for teff, logg, met and alpha (NaN where the grid
    has no such axis), 'template_chi2', 'template_at_edge', 'teff_searched' {grid: (lowest, highest Teff tried in
    it)}, 'estimate' {axis: (mean, sd)} and 'edges' [dict].
    """
    scores = np.asarray(scores, dtype=float)
    ibest = cands.index(best)
    out: dict[str, Any] = dict(template_grid=best.grid.name if best.grid is not None else 'user',
                               template_label=best.label,
                               template_chi2=float(scores[ibest]) if len(scores) > ibest else np.nan,
                               estimate={}, edges=[], teff_searched={})
    for a in TEMPLATE_COLUMNS:
        out[f'template_{a}'] = np.nan
    if best.grid is None:
        out['template_at_edge'] = False
        return out
    grid = best.grid
    has = _encoded_axes(grid)
    for a in TEMPLATE_COLUMNS:
        if a in has:
            out[f'template_{a}'] = float(best.param_dict[a])
    same = [i for i, c in enumerate(cands) if c.grid is grid and np.isfinite(scores[i] if len(scores) > i else np.nan)]
    if len(same) > 1:
        chi = scores[same]
        s = max(1., float(np.nanmin(chi)) / max(dof, 1))
        w = np.exp(-(chi - np.nanmin(chi)) / (2. * s))
        w /= w.sum()
        for a in grid.axes:
            vals = np.array([cands[i].param_dict[a] for i in same])
            if a in has:
                mean = float(np.sum(w * vals))
                out['estimate'][a] = (mean, float(np.sqrt(np.sum(w * (vals - mean) ** 2))))
    for g in {c.grid.name: c.grid for c in cands if c.grid is not None}.values():
        teffs = [c.param_dict['teff'] for c in cands if c.grid is g]
        out['teff_searched'][g.name] = (float(min(teffs)), float(max(teffs)))
    grids = grid_names(tcfg) if tcfg is not None else [grid.name]
    searched = sorted({c.param_dict['teff'] for c in cands if c.grid is grid})
    v = best.param_dict['teff']
    direction = None if len(searched) < 2 else 'low' if np.isclose(v, searched[0]) else (
        'high' if np.isclose(v, searched[-1]) else None)
    if direction is not None:
        prior = tcfg.teff_prior if tcfg is not None and tcfg.teff_range is None else None
        out['edges'].append(_edge_guidance(grid, v, direction, (searched[0], searched[-1]), best, grids, prior))
    out['template_at_edge'] = bool(out['edges'])
    est = ', '.join(f'{a} {m:.4g} ± {sd:.2g}' for a, (m, sd) in out['estimate'].items())
    log.info('%s: best template %s (χ² %.1f over %d candidates)%s', method, best.label, out['template_chi2'],
             len(cands), f'; χ²-weighted {est}' if est else '')
    for e in out['edges']:
        log.warning('%s: %s', method, e['message'])
    return out


def _edge_guidance(grid, v: float, direction: str, searched: tuple[float, float], best, grids: list[str],
                   prior: float | None = None) -> dict:
    """Guidance for a best Teff at an edge of the Teff searched, about its `prior` or (None) in the range set"""
    gvals = grid.axis_values('teff')
    glo, ghi = float(gvals[0]), float(gvals[-1])
    step = float(np.median(np.diff(gvals))) if len(gvals) > 1 else T.AXIS_SCALE['teff']
    e = dict(axis='teff', direction=direction, value=float(v), searched=tuple(map(float, searched)), grid=grid.name,
             grid_bounds=(glo, ghi), action='', cfg_patch={}, download=None, command='', message='')
    where = (f'best Teff {v:g} K ({best.label}) is at the {direction} edge of the Teff searched, '
             f'{searched[0]:g} to {searched[1]:g} K')
    if (v < ghi - 1e-9) if direction == 'high' else (v > glo + 1e-9):  # the grid extends further
        if prior is not None:  # further is unphysical for the spectral type
            e.update(action='none', message=f'the best template ({v:g} K) is as far from the expected {prior:.0f} K as '
                                            'the fit may go, so the Teff is not well fitted; the RV is kept. Check '
                                            'the spectral type (or the Teff prior)')
            return e
        lo, hi = searched
        lo, hi = (max(glo, lo - 2 * step), hi) if direction == 'low' else (lo, min(ghi, hi + 2 * step))
        e.update(action='widen', cfg_patch={'templates': {'teff_range': [float(lo), float(hi)]}})
        e['message'] = (f'{where}; grid {grid.name} extends to {glo if direction == "low" else ghi:g} K: widen '
                        f'templates.teff_range to [{lo:g}, {hi:g}] and refit')
        return e
    # the grid on disk ends here: suggest more of it if the published grid goes on (a partial download), else
    # another known grid that extends further at this log g
    logg = best.param_dict['logg']
    options = []
    for name, meta in sorted(T.KNOWN_GRIDS.items(), key=lambda item: item[0] != grid.name):
        cov, gcov = meta.coverage.get('teff'), meta.coverage.get('logg', (-np.inf, np.inf))
        if cov is None:
            continue
        beyond = cov[0] < v - 1e-9 if direction == 'low' else cov[1] > v + 1e-9
        if beyond and gcov[0] - 1e-9 <= logg <= gcov[1] + 1e-9:
            options.append((name, meta, cov))
    if not options:
        e.update(action='none', message=f'{where}, which is also the edge of grid {grid.name} on disk; no known grid '
                                        f'extends further: consider a custom local grid (templates.local_dir)')
        return e
    name, meta, cov = options[0]
    width = 3 * T.AXIS_SCALE['teff']
    new = (max(cov[0], v - width), v) if direction == 'low' else (v, min(cov[1], v + width))
    dl = {'grid': name, 'teff_range': new, 'logg_range': (logg - 0.5, logg + 0.5)}
    cmd = (f'rvfitter templates download --grid {name} --teff {new[0]:g} {new[1]:g} '
           f'--logg {dl["logg_range"][0]:g} {dl["logg_range"][1]:g}')
    pr = (min(new[0], searched[0]), max(new[1], searched[1]))
    grids = list(dict.fromkeys([*grids, name]))
    e.update(action='download', download=dl, command=cmd,
             cfg_patch={'templates': {'grid': grids, 'teff_range': [float(pr[0]), float(pr[1])]}})
    e['message'] = (f'{where}, which is also the edge of grid {grid.name} on disk. Grid {name} ({meta.reference}) '
                    f'covers Teff {cov[0]:g} to {cov[1]:g} K: run "{cmd}", then set templates.grid = {grids} '
                    f'and templates.teff_range = [{pr[0]:g}, {pr[1]:g}], and refit'
                    + ('' if meta.verified else f' (the SVO id of {name} is not yet verified)'))
    return e
