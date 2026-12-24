"""
The star's template: Teff, log g and [M/H] fitted once, then held for every velocity.

The parameters come from all the usable spectrum, the velocities from a few narrow windows. Choosing the template again
in those windows let one or two lines decide the Teff: on the GTC sample 17 of 18 stars of 2000-2900 K were fitted on
the Na I 8190 doublet alone and ran to 3000-3200 K.
"""
import copy
import dataclasses
import logging
from collections.abc import Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import numpy as np

from . import regions as _regions
from .logging_setup import demoted
from .methods import _common as C
from .methods import template_fit
from .methods.guidance import TEMPLATE_COLUMNS, template_summary
from .types import Spectrum

__all__ = ['Star', 'fix', 'pin']

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Star:
    """The template fixed for one star"""
    cfg: Any  # the Config with every template range pinned to it
    candidate: C.Candidate
    flag: int = 0  # template_param_edge, for every measurement made with it
    diagnostics: dict = field(default_factory=dict)  # the fit's summary and scores, for those measurements
    by_grid: dict[str, C.Candidate] = field(default_factory=dict)  # the best template of each configured grid


def pin(cfg: Any, cand: C.Candidate) -> Any:
    """A copy of cfg whose only template candidate is the grid point `cand`; the priors, which choose the lines, stay"""
    new = copy.deepcopy(cfg)
    t, p = new.templates, cand.param_dict
    t.grid = cand.grid.name
    for a in TEMPLATE_COLUMNS:
        setattr(t, f'{a}_range', (p[a], p[a]))
    t.ranges = {a: (v, v) for a, v in p.items() if a not in TEMPLATE_COLUMNS}
    return new


def _score(cand: C.Candidate, epochs: Sequence[dict], opts: dict) -> float:
    """χ² of one template summed over the epochs, each window at its own velocity"""
    return sum(template_fit._score_candidate(cand, opts=opts, **e) for e in epochs)


def fix(spectra: Sequence[Spectrum], cfg: Any, *, executor: Executor | None = None) -> Star:
    """
    The one template of a star, for every method and every epoch

    Every candidate (`methods._common.candidates`: Teff within TEFF_WINDOW of its prior or in templates.teff_range,
    every log g, [M/H] in its range) is fitted to all the non-telluric spectrum of every epoch together, with
    `template_fit`'s model (a polynomial continuum per window, velocity and at high R vsini free), and the lowest χ²
    is kept. With one candidate (every value given, or a measured Teff and log g: templates.teff_prior_err) nothing
    is fitted. ValueError when no epoch has a usable window.
    """
    opts = C.options(cfg, template_fit.METHOD, template_fit.DEFAULTS) | dict(template=None)
    cands = C.candidates(cfg, opts)
    if len(cands) == 1:
        log.info('template: %s, as given', cands[0].label)
        summary = template_summary('template', cands, [np.nan], cands[0], 0, cfg.templates)
        return _star(cfg, cands, [np.nan], cands[0], summary)
    epochs, n_pix = [], 0
    for spec in spectra:
        resolution = C.resolution_of(spec, cfg, opts)
        with demoted():
            sel = _regions.select(spec, teff=cfg.templates.teff_prior, methods=[template_fit.METHOD],
                                  options=dataclasses.replace(_regions.options_for(cfg), template_windows='full'))
        regs = sel.get(template_fit.METHOD, [])
        if not regs:
            continue
        regs, cands = C.covered_regions('template', regs, cands, resolution, cfg, (opts['rv_min'], opts['rv_max']))
        datas, _, joint = template_fit._prepare(spec, regs, opts, resolution)
        if not datas:
            continue
        n_pix += sum(len(d.wave) for d in datas)
        epochs.append(dict(datas=datas, resolution=resolution, joint=joint, rv_grid=template_fit._rv_grid(spec, opts),
                           wave_range=(min(d.wave[0] for d in datas), max(d.wave[-1] for d in datas))))
    if not epochs:
        raise ValueError('the template cannot be fitted: the spectrum has no usable window outside the telluric bands')
    scores = C.pmap(partial(_score, epochs=epochs, opts=opts), cands, executor)
    if not np.isfinite(scores).any():
        raise ValueError(f'the template cannot be fitted: none of {len(cands)} templates fits the spectrum')
    best = cands[int(np.argmin(scores))]
    return _star(cfg, cands, scores, best, template_summary('template', cands, scores, best, n_pix, cfg.templates))


def _star(cfg: Any, cands: list[C.Candidate], scores: Sequence[float], best: C.Candidate, summary: dict) -> Star:
    by_grid = {}
    for i in np.argsort(scores):
        by_grid.setdefault(cands[i].grid.name, cands[i])
    diag = dict(template_summary=summary, **{k: v for k, v in summary.items() if k.startswith('template_')},
                template_scores=dict(zip([c.label for c in cands], map(float, scores), strict=True)))
    return Star(pin(cfg, best), best, C.FLAG_PARAM_EDGE if summary['template_at_edge'] else 0, diag, by_grid)
