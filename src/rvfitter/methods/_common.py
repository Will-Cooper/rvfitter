"""
Helpers shared by the template-based methods: options, regions, window data, template candidates and their
selection, deterministic parallel maps, and the per-window and per-method results.
"""
import copy
import functools
import logging
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from .. import broadening
from .. import features as _features
from .. import regions as _regions
from .. import templates as T
from ..combine import combine_regions
from ..config import REGIME_EDGES, is_l_dwarf
from ..constants import C_KMS
from ..results import FLAGS as _FLAGS
from ..types import Measurement, MethodResult, NoVelocityError, Region, Spectrum
from .guidance import grid_names, template_summary

log = logging.getLogger(__name__)

# measurement flag bits, from results.FLAGS
FLAG_FIT_FAILED = _FLAGS['fit_failed']  # the fit failed or gave a non-finite error
FLAG_FEW_PIXELS = _FLAGS['few_regions']  # too few usable pixels/regions
FLAG_OUTSIDE_GRID = _FLAGS['template_grid_edge']  # template requested outside the grid: nearest point used
FLAG_EDGE = _FLAGS['not_converged']  # optimum at the edge of the search range
FLAG_POOR_FIT = _FLAGS['poor_fit']  # reduced χ² > 3 (the error is scaled; check the template)
FLAG_OUTLIER = _FLAGS['outlier']  # gross outlier among the method's regions (excluded)
FLAG_GRID_HOLE = _FLAGS['template_grid_hole']  # template in a hole of the grid (missing corner): nearest used
FLAG_PARAM_EDGE = _FLAGS['template_param_edge']  # best template's Teff at the edge of the Teff searched
SERIOUS = FLAG_EDGE | FLAG_FIT_FAILED | FLAG_FEW_PIXELS

JOINT_RESEL = 3.  # segments are refined within ± this many resolution elements of their joint velocity
JOINT_MIN_SIGMA = 5.  # a joint velocity must beat the best one elsewhere by this much, √(2 Δln L)

MASK_KINDS = ('telluric', 'unmodelled')  # masked out of the fitting windows
SKIP_KINDS = ('telluric', 'continuum', 'unmodelled')

#: options shared by the template methods (ccf, template_fit)
TEFF_STEP = 100.  # [K], the spacing of the model grids
TEMPLATE_DEFAULTS: dict[str, Any] = dict(
    resolution=None,  # override the data's R
    rv_min=-500., rv_max=500.,  # search range [km/s]
    rv_step=None,  # RV grid step [km/s]; the default is the method's
    n_chunks=8,  # parallel tasks (fixed, so results do not depend on the executor)
    template=None, templates=None,  # a rest-frame Spectrum or (wave, flux), or a list of them, instead of the grid
    teff_window=300.,  # grid candidates within teff_prior ± this [K] when templates.teff_range is unset
    segment_res=150.,  # split windows longer than this many resolution elements (0: never)
    outlier_k=5.,  # gross-outlier rejection among regions (0: off)
    pad_kms=1500.,  # template coverage beyond the data [km/s]
)


def options(cfg: Any, method: str, defaults: Mapping[str, Any]) -> dict:
    """The method's options: `defaults` updated by cfg.methods.options[method]; unknown keys raise"""
    given = cfg.methods.options.get(method) or {}
    unknown = set(given) - set(defaults)
    if unknown:
        raise ValueError(f'unknown {method} options {sorted(unknown)}; valid: {sorted(defaults)}')
    return {**defaults, **given}


_ESTIMATED_R: dict[tuple, float] = {}


def resolution_of(spectrum: Spectrum, cfg: Any, opts: Mapping[str, Any], *, estimate: bool = True) -> float:
    """
    The data's resolving power: the method option, else cfg.input.resolution, else spectrum.resolution, else
    (if `estimate`) `template_fit.estimate_resolution`, cached per spectrum and logged as a warning
    """
    for r in (opts.get('resolution'), cfg.input.resolution, spectrum.resolution):
        if r is not None and np.isfinite(r) and r > 0:
            return float(r)
    if not estimate:
        raise ValueError('the spectral resolution is unknown: set input.resolution or the method option '
                         '"resolution"')
    key = (spectrum.source, len(spectrum.wave), spectrum.wmin, spectrum.wmax, float(np.nansum(spectrum.flux)))
    if key not in _ESTIMATED_R:
        from .template_fit import estimate_resolution
        est_cfg = cfg
        given = {k: opts[k] for k in ('template', 'templates') if opts.get(k) is not None}
        if given:  # estimate with the calling method's own template
            est_cfg = copy.deepcopy(cfg)
            est_cfg.methods.options = {'template_fit': given}
        out = estimate_resolution(spectrum, cfg=est_cfg)
        if not np.isfinite(out['resolution']):
            raise ValueError('the spectral resolution is unknown and could not be estimated: set input.resolution')
        log.warning('Resolution of %s unknown: estimated R = %.0f ± %.0f from a template fit (set input.resolution '
                    'to override)', spectrum.source or 'the spectrum', out['resolution'], out['resolution_err'])
        _ESTIMATED_R[key] = out['resolution']
    return _ESTIMATED_R[key]


def min_resolution(method: str) -> float:
    """
    The lowest resolving power a method accepts: the smallest catalogue ``r_min`` of the features it measures
    (linecentre: the atomic lines; the template methods: the model_fidelity 'good' features their windows are built
    on, i.e. atomic lines and CO bandheads). Below it every such feature is unresolved by the catalogue's own
    criterion (Kirkpatrick et al. 1999; McLean et al. 2003): R 1000 is an instrumental FWHM of 300 km/s, already
    wider than the alkali line cores, so an RV would come from blends and the broad molecular shape
    """
    use = [f.r_min for f in _features.features()
           if (f.kind == 'line' if method == 'linecentre' else f.model_fidelity == 'good') and np.isfinite(f.r_min)]
    return float(min(use))


def check_resolution(method: str, resolution: float) -> None:
    """ValueError when `resolution` is below the method's `min_resolution`"""
    r_min = min_resolution(method)
    if resolution < r_min:
        raise ValueError(f'{method}: R = {resolution:.0f} is below the minimum R {r_min:.0f} for this method (the '
                         'smallest catalogue r_min of the features it measures): refused')


def split_regions(regions: Sequence[Region]) -> tuple[list[Region], list[Region]]:
    """The fitting windows (all but telluric and continuum regions) and the telluric regions masked out of them"""
    return [r for r in regions if r.kind not in SKIP_KINDS], [r for r in regions if r.kind in MASK_KINDS]


def in_any(wave: np.ndarray, intervals: Iterable[tuple[float, float]]) -> np.ndarray:
    """Boolean mask of wavelengths inside any of the [wmin, wmax] intervals"""
    out = np.zeros(len(wave), dtype=bool)
    for lo, hi in intervals:
        out |= (wave >= lo) & (wave <= hi)
    return out


@dataclass
class Prepared:
    """A window's data on its own pixels, with a usable-pixel mask and the median velocity step `dv` [km/s]"""
    wave: np.ndarray
    flux: np.ndarray
    sigma: np.ndarray
    mask: np.ndarray
    dv: float
    sigma_known: bool
    region: Region

    @property
    def n(self) -> int:
        return int(self.mask.sum())


def prepare(spectrum: Spectrum, window: Region, masks: Sequence[Region], flux: np.ndarray | None = None
            ) -> Prepared:
    """
    The part of a spectrum in `window`, on its own pixels; masked or non-finite pixels are masked out

    The observed pixels keep the noise independent and avoid the extra smoothing of a resampling, which the
    template rows would not share (on J1745-like BT-Settl injections the resampling biased the CCF by −0.1 to
    −0.55 km/s per feature window, noiseless). `flux` replaces the spectrum's flux (Monte Carlo trials).
    """
    flux = spectrum.flux if flux is None else flux
    inwin = (spectrum.wave >= window.wmin) & (spectrum.wave <= window.wmax)
    if inwin.sum() < 4:
        raise ValueError(f'window {window.name} covers fewer than 4 pixels')
    w = spectrum.wave[inwin]
    sigma_known = bool(np.any(np.isfinite(spectrum.sigma) & (spectrum.sigma > 0)))
    f, s = np.asarray(flux, dtype=float)[inwin], spectrum.sigma[inwin]
    mask = np.isfinite(f) & ~in_any(w, [(m.wmin, m.wmax) for m in masks])
    if sigma_known:
        mask &= np.isfinite(s) & (s > 0)
    return Prepared(w, f, s, mask, float(np.median(np.diff(np.log(w)))) * C_KMS, sigma_known, window)


@dataclass
class Template:
    """A rest-frame template on a uniform ln λ grid, already broadened to the data's resolution"""
    lnw0: float
    dlnw: float
    flux: np.ndarray
    label: str
    params: dict = field(default_factory=dict)

    @property
    def wave(self) -> np.ndarray:
        return np.exp(self.lnw0 + self.dlnw * np.arange(len(self.flux)))

    def crop(self, wave_lo: float, wave_hi: float) -> 'Template':
        """The part of the template covering [wave_lo, wave_hi] (one spare pixel each side), on the same grid"""
        i = max(int(np.floor((np.log(wave_lo) - self.lnw0) / self.dlnw)) - 1, 0)
        j = min(int(np.ceil((np.log(wave_hi) - self.lnw0) / self.dlnw)) + 2, len(self.flux))
        if j - i < 2:
            raise ValueError(f'template {self.label} does not cover {wave_lo:.2f}-{wave_hi:.2f}')
        return Template(self.lnw0 + i * self.dlnw, self.dlnw, self.flux[i:j], self.label, self.params)

    @functools.cached_property
    def _index(self) -> np.ndarray:
        return np.arange(len(self.flux), dtype=float)

    @functools.cached_property
    def _cumulative(self) -> tuple[np.ndarray, np.ndarray]:
        """Running integral of the flux (index units) and running count of non-finite intervals"""
        finite = np.isfinite(self.flux)
        f = np.where(finite, self.flux, 0.)
        cum = np.concatenate([[0.], np.cumsum(0.5 * (f[1:] + f[:-1]))])
        bad = np.concatenate([[0.], np.cumsum(~finite[1:] | ~finite[:-1])]).astype(float)
        return cum, bad

    def at(self, wave: np.ndarray, v: float | np.ndarray = 0.) -> np.ndarray:
        """
        Template flux at observed pixels for radial velocities v (scalar → 1D, array → (len(v), len(wave)))

        The shifted template is averaged over each observed pixel (edges half-way between centres in ln λ, and
        extrapolated by half a pixel at the two ends, which makes the first and last pixels very slightly
        asymmetric; negligible), matching pixel-integrated data. A single pixel is point-sampled.
        """
        lnw = np.log(np.asarray(wave, dtype=float))
        v = np.asarray(v, dtype=float)
        shift = np.atleast_1d(np.log(broadening.doppler_factor(v)))
        idx = self._index
        if len(lnw) < 2:
            x = ((lnw[None, :] - shift[:, None]) - self.lnw0) / self.dlnw
            out = np.interp(x.ravel(), idx, self.flux, left=np.nan, right=np.nan).reshape(x.shape)
            return out[0] if v.ndim == 0 else out
        mid = 0.5 * (lnw[1:] + lnw[:-1])
        edges = np.concatenate([[2 * lnw[0] - mid[0]], mid, [2 * lnw[-1] - mid[-1]]])
        cum, bad = self._cumulative
        x = ((edges[None, :] - shift[:, None]) - self.lnw0) / self.dlnw
        inside = (x >= 0) & (x <= len(self.flux) - 1)
        cx = np.interp(x.ravel(), idx, cum).reshape(x.shape)
        bx = np.interp(x.ravel(), idx, bad).reshape(x.shape)
        width = np.diff(x, axis=1)
        with np.errstate(invalid='ignore', divide='ignore'):
            out = np.diff(cx, axis=1) / width
        ok = inside[:, :-1] & inside[:, 1:] & (np.diff(bx, axis=1) == 0)
        out[~ok] = np.nan
        return out[0] if v.ndim == 0 else out


def template_from_spectrum(spec: Spectrum, resolution: float, wave_range: tuple[float, float], *,
                           vsini: float = 0., label: str | None = None, dv: float | None = None,
                           pad_kms: float = 1500.) -> Template:
    """
    Broaden a rest-frame (vacuum) template spectrum to R (and vsini) on a uniform ln λ grid of step `dv` [km/s;
    default c/(10 R)] covering wave_range ± pad_kms; its own `resolution` (None = infinite) is removed in quadrature
    """
    dv = C_KMS / (10. * resolution) if dv is None else dv
    lo = wave_range[0] * broadening.doppler_factor(-pad_kms)
    hi = wave_range[1] * broadening.doppler_factor(pad_kms)
    sel = (spec.wave >= lo * 0.999) & (spec.wave <= hi * 1.001)
    w, f = spec.wave[sel], spec.flux[sel]
    if len(w) < 4 or w[0] > lo or w[-1] < hi:
        raise ValueError(f'template does not cover {lo:.1f}–{hi:.1f} Å')
    dv_fine = min(float(np.median(np.diff(np.log(w)))) * C_KMS, dv)
    fine = broadening.log_wave_grid(w[0], w[-1], dv_fine)
    ff = broadening.rebin(w, f, fine)
    native = spec.resolution if spec.resolution and np.isfinite(spec.resolution) else None
    ff = broadening.broaden_loglam(ff, dv_fine, resolution=resolution, vsini=vsini, resolution_native=native)
    grid = broadening.log_wave_grid(lo, hi, dv)
    out = broadening.rebin(fine, ff, grid)
    return Template(float(np.log(grid[0])), dv / C_KMS, out, label or str(spec.meta.get('object', 'template')),
                    dict(spec.meta))


@dataclass(frozen=True)
class Candidate:
    """A template candidate: either a given spectrum or a grid point (params in the grid's axes order)"""
    label: str
    spectrum: Spectrum | None = None
    grid: Any = None
    params: tuple[float, ...] | None = None

    @property
    def param_dict(self) -> dict[str, float]:
        """{axis: value} for a grid point, {} otherwise"""
        if self.grid is None or self.params is None:
            return {}
        given = dict(zip(self.grid.axes, self.params, strict=False))  # trailing axes may be omitted: defaults
        return self.grid.params(**given)

    @property
    def wave_range(self) -> tuple[float, float]:
        """Vacuum wavelength range [Å] of the template"""
        if self.spectrum is not None:
            return float(self.spectrum.wave[0]), float(self.spectrum.wave[-1])
        return self.grid.wave_range(**self.param_dict)


def _absent(cand: Candidate) -> set[str]:
    return set(T.ABSENT_SPECIES.get(cand.grid.name, ())) if cand.grid is not None else set()


def _blended(grids: Iterable[str], resolution: float, cfg: Any) -> set[str]:
    """The lines (`templates.BLENDED_LINES`) that any of `grids` cannot measure in this spectrum"""
    if resolution >= REGIME_EDGES[0] or not is_l_dwarf(cfg.templates.teff_prior):
        return set()
    return {line for g in grids for line in T.BLENDED_LINES.get(g, ())}


def _lines(window: Region, masks: Sequence[Region] = ()) -> list[_features.Feature]:
    """The catalogue lines inside `window` and outside every mask"""
    return [f for f in _features.features() if f.kind == 'line' and window.wmin <= f.wave_vac <= window.wmax
            and not any(m.wmin <= f.wave_vac <= m.wmax for m in masks)]


def _line_species(window: Region, masks: Sequence[Region] = ()) -> set[str]:
    return {f.species for f in _lines(window, masks)}


def _resel_left(window: Region, masks: Sequence[Region], resolution: float) -> float:
    """Resolution elements of `window` outside the masks"""
    cuts = sorted((max(m.wmin, window.wmin), min(m.wmax, window.wmax)) for m in masks
                  if m.wmax > window.wmin and m.wmin < window.wmax)
    left, start = 0., window.wmin
    for a, b in cuts:
        left += np.log(a / start) if a > start else 0.
        start = max(start, b)
    return resolution * (left + (np.log(window.wmax / start) if window.wmax > start else 0.))


def _names(species: Iterable[str]) -> set[str]:
    """The catalogue lines of `species`"""
    species = set(species)
    return {f.name for f in _features.features() if f.kind == 'line' and f.species in species}


def mask_unmodelled(regions: Sequence[Region], lines: set[str], resolution: float, half_resel: float,
                    rv_range: tuple[float, float]) -> tuple[list[Region], list[Region]]:
    """
    `lines` (names) that a template does not model must not take part in its fit: each is
    masked ('unmodelled' regions, `MASK_KINDS`) wherever it can fall, i.e. shifted to any velocity of `rv_range`
    [km/s] (the search range) and ± `half_resel` resolution elements beyond (the half-width of a feature window).
    A window a mask cuts into is dropped if fewer than `half_resel` resolution elements (half a feature window)
    are left.

    Returns (regions without the dropped windows, with the masks added; the dropped windows).
    """
    windows, _ = split_regions(regions)
    h = half_resel / resolution
    shift = broadening.doppler_factor(np.asarray(rv_range, dtype=float))
    masks = {f.name: Region(f.name, 'unmodelled', f.wave_vac * shift[0] * (1. - h), f.wave_vac * shift[1] * (1. + h),
                            f.wave_vac, (),
                            f'{f.name}: not modelled by the template grid')
             for w in windows for f in _lines(w) if f.name in lines}
    def overlap(m, w):
        return m.wmax > w.wmin and m.wmin < w.wmax

    hit = [w for w in windows if any(overlap(m, w) for m in masks.values())]  # others are left as they are
    dropped = [w for w in hit if _resel_left(w, list(masks.values()), resolution) < half_resel]
    used = [m for m in masks.values() if any(overlap(m, w) for w in hit if w not in dropped)]
    return [r for r in regions if r not in dropped] + used, dropped


def shared_regions(regions: Sequence[Region], grids: Sequence[str], resolution: float, cfg: Any,
                   rv_range: tuple[float, float]) -> list[Region]:
    """The regions with the lines that any of `grids` does not model in this spectrum masked (`mask_unmodelled`)"""
    lines = _names(s for g in grids for s in T.ABSENT_SPECIES.get(g, ())) | _blended(grids, resolution, cfg)
    return mask_unmodelled(regions, lines, resolution, mask_resel(cfg), rv_range)[0]


def covered_regions(method: str, regions: Sequence[Region], cands: Sequence[Candidate], resolution: float,
                    cfg: Any, rv_range: tuple[float, float]) -> tuple[list[Region], list[Candidate]]:
    """
    The regions and candidates a template method can use:

    - fitting windows not wholly inside every candidate template's wavelength range are dropped (WARNING; e.g. NIR
      data with an optical grid);
    - a template cannot measure an RV from a line its grid has no opacity for (`templates.ABSENT_SPECIES`): the
      lines no candidate models are masked over `rv_range` [km/s] (`mask_unmodelled`; a window left too short
      is dropped), then the
      candidates whose grid lacks a line of the windows are left out (WARNING for each);
    - lines that a remaining grid has blended with wrong molecular lines (`templates.BLENDED_LINES`, for the Teff
      prior and R of `config.LOW_R_OPTICAL_L`) are masked in the same way for all of them.

    ValueError when no window or no candidate remains.
    """
    lo = max(c.wave_range[0] for c in cands)
    hi = min(c.wave_range[1] for c in cands)
    windows, _ = split_regions(regions)
    dropped = [r for r in windows if not lo <= r.wmin < r.wmax <= hi]
    if dropped:
        names = ', '.join(f'{r.name} ({r.wmin:.0f}-{r.wmax:.0f} Å)' for r in dropped)
        if len(dropped) == len(windows):
            raise ValueError(f'{method}: the templates cover {lo:.0f}-{hi:.0f} Å, which contains no window: {names}')
        log.warning('%s: the templates cover %.0f-%.0f Å: dropping %s', method, lo, hi, names)
    regions = [r for r in regions if r not in dropped]
    def mask(lines: set[str]) -> tuple[list[Region], list[Region], list[Region]]:
        kept, unmodelled = mask_unmodelled(regions, lines, resolution, mask_resel(cfg), rv_range)
        masks = [r for r in kept if r.kind == 'unmodelled' and r not in regions]
        if masks:
            log.info('%s: masking %s: no template grid models them', method, ', '.join(m.name for m in masks))
        windows, _ = split_regions(kept)
        if unmodelled:
            names = ', '.join(r.name for r in unmodelled)
            if not windows:
                raise ValueError(f'{method}: no template grid models the lines of any window ({names})')
            log.warning('%s: no template grid models the lines of %s: dropping them', method, names)
        return kept, windows, [r for r in kept if r.kind == 'unmodelled']

    regions, windows, masks = mask(_names(set.intersection(*(_absent(c) for c in cands))))
    needed = set().union(*(_line_species(w, masks) for w in windows))
    kept = [c for c in cands if not needed & _absent(c)]
    left_out = sorted({c.grid.name for c in cands if needed & _absent(c)})
    if left_out:
        log.warning('%s: %s left out of the template choice: no opacity for %s', method, ', '.join(left_out),
                    ', '.join(sorted(needed & set().union(*(_absent(c) for c in cands)))))
    regions, _, _ = mask(_blended({c.grid.name for c in kept if c.grid is not None}, resolution, cfg))
    return regions, kept


def mask_resel(cfg: Any) -> float:
    """Half-width [resolution elements] of the mask around a line no template models: a feature window's"""
    return _regions.options_for(cfg).template_window_resel


def candidates(cfg: Any, opts: Mapping[str, Any]) -> list[Candidate]:
    """
    Template candidates from the method options or the config

    - opts['template']: a rest-frame Spectrum, or a (wave, flux) tuple, used alone;
    - opts['templates']: a list of such;
    - otherwise every configured grid (templates.grid: a name or a list) is opened and its points within the
      ranges become candidates: teff within teff_range (default teff_prior ± teff_window), log g within
      logg_range (default all), and met, alpha and extra axes within their ranges or held at the value nearest
      their prior/default (templates.met_prior, alpha_prior; extra-axis ranges in templates.ranges). With no
      point in the ranges, the point nearest teff_prior (and logg_prior, else 5.0 dex) is used (WARNING), unless
      the priors lie more than one grid step beyond the grid (GridCoverageError).
    """
    def as_spec(t, i):
        if isinstance(t, Spectrum):
            return t
        w, f = t
        return Spectrum(w, f, np.full(len(w), np.nan), None, {'object': f'template{i}'}, 'user')

    if opts.get('template') is not None:
        s = as_spec(opts['template'], 0)
        return [Candidate(str(s.meta.get('object', 'template')), spectrum=s)]
    if opts.get('templates'):
        specs = [as_spec(t, i) for i, t in enumerate(opts['templates'])]
        return [Candidate(str(s.meta.get('object', f'template{i}')), spectrum=s) for i, s in enumerate(specs)]
    t = cfg.templates
    teff_range = t.teff_range
    if teff_range is None and t.teff_prior is not None:
        teff_range = (t.teff_prior - opts['teff_window'], t.teff_prior + opts['teff_window'])
    out = []
    for name in grid_names(t):
        grid = open_grid(t, name)
        found = _grid_candidates(t, grid, teff_range)
        if not found:
            if t.teff_prior is None:
                raise ValueError(f'{grid.name}: no grid points in the template ranges; widen them or set '
                                 'templates.teff_prior')
            grid.check_covers(prior_request(t, grid))
            point = grid.nearest(t.teff_prior, t.logg_prior or 5., **_axis_priors(t))
            log.warning('%s: no grid points in the prior ranges: using %s', grid.name, point)
            found = [_candidate(grid, point)]
        out += found
    return out


def _axis_priors(t: Any) -> dict[str, float]:
    return {k: getattr(t, f'{k}_prior') for k in ('met', 'alpha') if getattr(t, f'{k}_prior') is not None}


def _candidate(grid: T.TemplateGrid, point: tuple[float, ...]) -> Candidate:
    return Candidate(f'{grid.name} ' + '/'.join(f'{v:g}' for v in point), grid=grid, params=point)


def _grid_candidates(t: Any, grid: T.TemplateGrid, teff_range: tuple[float, float] | None) -> list[Candidate]:
    """The points of `grid` within `teff_range` and the other configured ranges, as candidates"""
    extra = {k: tuple(v) for k, v in t.ranges.items() if k in grid.axes}
    return [_candidate(grid, p) for p in grid.select(
        teff_range=teff_range, logg_range=t.logg_range, met_range=t.met_range, alpha_range=t.alpha_range,
        ranges=extra, priors=_axis_priors(t))]


def _widen_teff(method: str, cands: list[Candidate], scores: list[float], score: Callable[[Candidate], float],
                cfg: Any, opts: Mapping[str, Any], executor: Executor | None) -> tuple[list[Candidate], list[float]]:
    """
    The candidates and scores with the Teff window widened until the best candidate is inside it

    The window teff_prior ± teff_window is a first guess, not a limit: while the best candidate has the lowest or
    highest Teff searched in its grid and the grid goes on, the grid points of the next teff_window [K] on that side
    (at least the grid's next Teff) are scored too. A `templates.teff_range` the user set is a limit and is never
    widened. What is left at an edge afterwards is at the end of the grid (or of that range), and is flagged as
    before.
    """
    t = cfg.templates
    if t.teff_range is not None or t.teff_prior is None:
        return cands, scores
    while True:
        best = cands[int(np.argmin(scores))]
        if best.grid is None:
            return cands, scores
        searched = sorted({c.param_dict['teff'] for c in cands if c.grid is best.grid})
        v = best.param_dict['teff']
        teffs = np.asarray(best.grid.axis_values('teff'), dtype=float)
        new = []
        for edge, sign in ((searched[0], -1.), (searched[-1], 1.)):  # one Teff searched: the best fit is at both
            further = np.abs(teffs[(teffs - edge) * sign > 1e-6] - edge)
            if np.isclose(v, edge) and len(further):
                reach = max(opts['teff_window'], float(further.min()))  # at least the grid's next Teff
                new += _grid_candidates(t, best.grid, tuple(sorted((edge + sign * 1e-6, edge + sign * reach))))
        if not new:
            return cands, scores
        log.info('%s: the best template (%s) is at the edge of the Teff window %g to %g K: also trying %g to %g K',
                 method, best.label, searched[0], searched[-1], min(c.param_dict['teff'] for c in new),
                 max(c.param_dict['teff'] for c in new))
        cands, scores = cands + new, scores + list(pmap(score, new, executor))


def prior_request(tcfg: Any, grid: T.TemplateGrid) -> dict[str, float]:
    """The priors that are set (teff, logg, met, alpha) on the grid's axes"""
    return {a: float(v) for a in ('teff', 'logg', 'met', 'alpha')
            if a in grid.axes and (v := getattr(tcfg, f'{a}_prior')) is not None}


def check_grid_coverage(tcfg: Any) -> None:
    """
    GridCoverageError if templates.teff_prior (or another set prior) lies more than one grid step beyond any
    configured grid that is available, so a run stops before its first fit instead of fitting with the edge template
    """
    if tcfg.teff_prior is None:
        return
    for name in grid_names(tcfg):
        directory = grid_directory(tcfg, name)
        if directory is not None and directory.expanduser().is_dir():
            grid = open_grid(tcfg, name)
            grid.check_covers(prior_request(tcfg, grid))


def search_teff_range(tcfg: Any, margin: float = 0.) -> tuple[float, float] | None:
    """The Teff range [K] a run with these settings starts from: ``teff_range``, else the prior's window (widened by
    ``margin``), else None (no prior: the whole grid)"""
    if tcfg.teff_range is not None or tcfg.teff_prior is None:
        return tcfg.teff_range and tuple(tcfg.teff_range)
    half = TEMPLATE_DEFAULTS['teff_window'] + margin
    return max(tcfg.teff_prior - half, 0.), tcfg.teff_prior + half


def download_teff_range(tcfg: Any) -> tuple[float, float] | None:
    """The Teff range [K] to download: `search_teff_range` and one grid step, which shows whether the fit wants to go
    beyond the window. Not the whole widening (`_widen_teff`): a model can be a 125 MB download, and a best fit at
    the edge of the files on disk is reported with the command that fetches more"""
    return search_teff_range(tcfg, margin=TEFF_STEP)


def grid_directory(tcfg: Any, name: str) -> Path | None:
    """The directory of configured grid `name`: its `local_dir`, else the download cache if a download finished there
    (it has the manifest that `templates.download` writes last; a failed download's leftovers count as missing), else
    None"""
    local = tcfg.local_dir
    directory = local.get(name) if isinstance(local, Mapping) else (local if name == grid_names(tcfg)[0] else None)
    if directory:
        return Path(directory)
    cached = T.cache_dir() / name
    return cached if (cached / 'manifest.json').is_file() else None


def open_grid(tcfg: Any, name: str | None = None):
    """
    The TemplateGrid for one configured grid (``tcfg`` is the TemplatesConfig): its local directory, else the
    downloaded grid in the cache. `local_dir` may be a directory (used for the first grid) or a mapping
    grid → directory; a `medium` given in the config overrides the first grid's declared medium.

    Each grid is opened (and its medium verified) once per process: the grid is shared, so callers must not modify
    it. Changing the directory, its metadata, its manifest or any template file in it (even overwritten in place)
    opens it afresh, so the medium is re-verified.
    """
    names = grid_names(tcfg)
    name = name or names[0]
    directory = grid_directory(tcfg, name)
    if directory is None:
        teff = download_teff_range(tcfg)
        span = '' if teff is None else f' --teff {teff[0]:.0f} {teff[1]:.0f}'
        raise ValueError(f'no templates for grid {name}: set templates.local_dir, or run "rvfitter templates '
                         f'download --grid {name}{span}", or give the method option "template"')
    directory = directory.expanduser().resolve()
    # every file's (name, mtime, size): an in-place overwrite changes no directory mtime but does change these
    with os.scandir(directory) as entries:
        stamps = tuple(sorted((e.name, e.stat().st_mtime_ns, e.stat().st_size) for e in entries if e.is_file()))
    return _open_grid(directory, name, tcfg.medium if name == names[0] else None, stamps)


@functools.lru_cache(maxsize=16)
def _open_grid(directory: Path, name: str, medium: str | None, stamps: tuple) -> T.TemplateGrid:
    """open_grid's cached factory: `stamps` (the mtimes) only key the cache"""
    meta = None
    if medium:
        base = T._read_metadata(directory) or T.KNOWN_GRIDS.get(name)
        if base is None:
            raise ValueError(f'unknown grid {name!r} and no metadata in {directory}')
        meta = replace(base, medium=medium)
    return T.TemplateGrid(directory, grid=name, meta=meta)


def build_template(cand: Candidate, resolution: float, wave_range: tuple[float, float], *, vsini: float = 0.,
                   pad_kms: float = 1500.) -> Template:
    """Broadened Template for a candidate covering wave_range ± pad_kms"""
    if cand.spectrum is not None:
        return template_from_spectrum(cand.spectrum, resolution, wave_range, vsini=vsini, label=cand.label,
                                      pad_kms=pad_kms)
    lo = wave_range[0] * broadening.doppler_factor(-pad_kms)
    hi = wave_range[1] * broadening.doppler_factor(pad_kms)
    spec = cand.grid.broadened(**cand.param_dict, resolution=resolution, wave_range=(lo, hi), vsini=vsini)
    lnw = np.log(spec.wave)
    return Template(float(lnw[0]), float(lnw[1] - lnw[0]), np.asarray(spec.flux), cand.label,
                    {**spec.meta, **cand.param_dict})


def choose_template(method: str, cands: list[Candidate], score: Callable[[Candidate], float], cfg: Any,
                    opts: Mapping[str, Any], resolution: float, wave_range: tuple[float, float], n_pix: int,
                    executor: Executor | None, vsini: float = 0.) -> tuple[Template, int, dict]:
    """
    The candidate with the lowest `score` (χ²; scored only when there are several), broadened; its grid flags
    (outside the grid, in a hole, at a Teff edge) and the template diagnostics shared by every window. A Teff
    window that came from the prior is widened first, while the best candidate sits at its edge (`_widen_teff`)
    """
    if len(cands) > 1:
        cands, scores = _widen_teff(method, cands, list(pmap(score, cands, executor)), score, cfg, opts, executor)
        best = cands[int(np.argmin(scores))]
        log.info('%s: template %s chosen by χ² from %d candidates', method, best.label, len(cands))
    else:
        best, scores = cands[0], [np.nan]
    tpl = build_template(best, resolution, wave_range, vsini=vsini, pad_kms=opts['pad_kms'])
    summary = template_summary(method, cands, scores, best, n_pix, cfg.templates)
    flag = ((FLAG_OUTSIDE_GRID if tpl.params.get('outside_grid') else 0)
            | (FLAG_GRID_HOLE if tpl.params.get('grid_hole') else 0)
            | (FLAG_PARAM_EDGE if summary['template_at_edge'] else 0))
    diag = dict(template_summary=summary, **{k: v for k, v in summary.items() if k.startswith('template_')},
                template=tpl.label, template_params=tpl.params,
                template_scores=dict(zip([c.label for c in cands], map(float, scores), strict=False)))
    return tpl, flag, diag


def pmap(fn: Callable, items: Sequence, executor: Executor | None = None) -> list:
    """Map fn over items in order, serially or with an executor; results never depend on which"""
    if executor is None or len(items) < 2:
        return [fn(x) for x in items]
    return list(executor.map(fn, items))


def child_seeds(rng: np.random.Generator, n: int) -> list[np.random.SeedSequence]:
    """n independent seed sequences derived from rng (deterministic for a given rng state)"""
    entropy = [int(x) for x in rng.integers(0, 2 ** 63 - 1, size=4)]
    return np.random.SeedSequence(entropy).spawn(n)


def run_chunks(fn: Callable, n_total: int, seeds: Sequence, args: tuple, executor: Executor | None) -> np.ndarray:
    """``n_total`` trials split over ``len(seeds)`` tasks ``fn((seed, n, *args)) -> list``, concatenated in order"""
    n_each = np.diff(np.linspace(0, n_total, len(seeds) + 1).astype(int))
    tasks = [(seeds[j], int(n), *args) for j, n in enumerate(n_each) if n > 0]
    return np.concatenate([np.asarray(x, float) for x in pmap(fn, tasks, executor)])


def at_bound(v: float, lo: float, hi: float, step: float) -> bool:
    """An optimum v at, beyond or within half a search step of a search bound [lo, hi]"""
    return not lo + 0.5 * step < v < hi - 0.5 * step


def bound_error(err: float, lo: float, hi: float) -> float:
    """
    The error of an optimum at a search bound: at least half the search range, since the optimum may lie anywhere
    in it or beyond (a covariance error there is 0 or undefined); finite, so it is never mistaken for a precise value
    """
    return float(max(err, 0.5 * (hi - lo))) if np.isfinite(err) else 0.5 * float(hi - lo)


def window_measurement(method: str, window: Region, rv: float, err: float, flag: int, chi2_red: float,
                       sigma_known: bool, diag: dict) -> Measurement:
    """One window's measurement: fit_failed for a non-finite error, poor_fit for χ²/ν > 3 with known errors"""
    if not np.isfinite(err):
        flag |= FLAG_FIT_FAILED
    if np.isfinite(chi2_red) and chi2_red > 3. and sigma_known:
        flag |= FLAG_POOR_FIT
    m = Measurement(method, window.name, float(rv), float(err), int(flag), {'continuum': window.continuum, **diag})
    log.debug('%s %s: %.2f ± %.2f km/s (χ²/ν %.2f, flag %d)', method, window.name, m.rv, m.rv_err, chi2_red, flag)
    return m


def segment(windows: Sequence[Region], resolution: float, n_res: float | None) -> list[Region]:
    """
    Split windows longer than n_res resolution elements (None or ≤ 0: never) into near-equal segments named
    "<name> [a-b]"

    Each segment is a separate measurement, so the segment-to-segment scatter enters the random-effects
    combinations, and a region that disagrees (e.g. telluric residuals or a badly matched molecular band) is
    visible instead of being averaged into one number.
    """
    if not n_res or n_res <= 0:
        return list(windows)
    out = []
    for w in windows:
        n_elem = np.log(w.wmax / w.wmin) * resolution
        k = int(np.ceil(n_elem / n_res - 1e-9))
        if k <= 1:
            out.append(w)
            continue
        edges = w.wmin * (w.wmax / w.wmin) ** (np.arange(k + 1) / k)
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            out.append(Region(f'{w.name} [{a:.0f}-{b:.0f}]', w.kind, float(a), float(b), w.centre, w.continuum,
                              f'{w.reason}; segment {a:.0f}-{b:.0f} of {k}'.lstrip('; ')))
    return out


def joint_applies(n_segments: int, rv_min: float, rv_max: float, resolution: float) -> bool:
    """
    Whether `joint_velocity` can work: several segments, and ±JOINT_RESEL resolution elements no more than a quarter
    of the search range (R > 7200 for ±500 km/s); with fewer resolution elements left, chance matches are few and the
    rest of the range cannot show whether the maximum stands out
    """
    return n_segments > 1 and 2. * JOINT_RESEL * C_KMS / resolution <= 0.25 * (rv_max - rv_min)


def joint_velocity(method: str, rv: np.ndarray, chi2s: Sequence[np.ndarray], n_pix: Sequence[int], resolution: float,
                   check: bool = True) -> tuple[float, float]:
    """
    The range (lo, hi) [km/s] around the one velocity that all the segments of a spectrum support together

    A short segment of a high-R spectrum holds few lines, so its own optimum over the whole search range is often a
    chance match. Each segment's χ² over the grid `rv` (up to a constant factor) gives ln L = −(n/2) ln χ², its noise
    level profiled out (Zucker 2003, MNRAS 342, 1291), and the velocity maximises the sum; a segment without flux
    (χ² = 0) says nothing. The range is ±JOINT_RESEL resolution elements. With `check`, a maximum less than
    JOINT_MIN_SIGMA = √(2 Δln L) above the best velocity elsewhere raises NoVelocityError: segments confined to a chance
    velocity would agree on it.
    """
    half = JOINT_RESEL * C_KMS / resolution
    total = np.zeros(len(rv))
    for c, n in zip(chi2s, n_pix, strict=True):
        ok = np.isfinite(c)
        if ok.any() and c[ok].min() > 0:
            total -= 0.5 * n * np.log(np.where(ok, c, c[ok].max()))
    v = float(rv[int(np.argmax(total))])
    if check:
        sigma = float(np.sqrt(2. * (total.max() - total[np.abs(rv - v) > half].max())))
        log.info('%s: %d segments together give %.1f km/s (%.1f σ above the runner-up)', method, len(chi2s), v, sigma)
        if not sigma >= JOINT_MIN_SIGMA:
            raise NoVelocityError(f'no velocity stands out from the {len(chi2s)} segments together: the best, '
                                  f'{v:.1f} km/s, is {sigma:.1f} σ (< {JOINT_MIN_SIGMA:g}) above the runner-up')
    return max(v - half, float(rv[0])), min(v + half, float(rv[-1]))


def reject_outliers(measurements: list[Measurement], k: float = 5.) -> list[Measurement]:
    """
    Flag gross outliers among a method's usable measurements, so that the regions it combines agree

    With three or more, a measurement is an outlier if |rv − median| > k √(s² + σ²), with the median and
    s = 1.4826 × MAD of the other measurements' RVs (leave-one-out: with few regions, an outlier inflates the MAD
    it would be judged against and masks itself; task 14, Rb I 7802 on distorted blue ends). With two, there is no
    majority to say which is right: if they differ by more than k times their combined error, both are outliers
    and the method has no RV. With k = 5 this only catches failures (e.g. a fit locked on a wrong optimum or a
    feature displaced by a bad wavelength solution), not ordinary scatter, which the Birge and hierarchical
    combinations handle. Outliers get the `FLAG_OUTLIER` bit (excluded from the combination).
    """
    usable = [m for m in measurements if not (m.flag & SERIOUS) and np.isfinite(m.rv) and np.isfinite(m.rv_err)]
    if len(usable) == 2:
        a, b = usable
        if abs(a.rv - b.rv) > k * np.hypot(a.rv_err, b.rv_err):
            a.flag |= FLAG_OUTLIER
            b.flag |= FLAG_OUTLIER
            log.warning('%s: its two regions disagree (%s %.1f ± %.1f and %s %.1f ± %.1f km/s) and nothing says '
                        'which is right; both excluded', a.method, a.region, a.rv, a.rv_err, b.region, b.rv, b.rv_err)
    if len(usable) < 3:
        return measurements
    rvs = np.array([m.rv for m in usable])
    for j, m in enumerate(usable):
        others = np.delete(rvs, j)
        med = float(np.median(others))
        s = 1.4826 * float(np.median(np.abs(others - med)))
        if abs(m.rv - med) > k * np.hypot(s, m.rv_err):
            m.flag |= FLAG_OUTLIER
            log.warning('%s %s: %.1f km/s is a gross outlier (median %.1f, robust scatter %.1f); excluded',
                        m.method, m.region, m.rv, med, s)
    return measurements


def usable(m: Measurement) -> bool:
    """Whether a measurement enters its method's combination: finite, and not seriously flagged or an outlier"""
    return not (m.flag & (SERIOUS | FLAG_OUTLIER)) and bool(np.isfinite(m.rv) and np.isfinite(m.rv_err))


def finish(method: str, measurements: list[Measurement], outlier_k: float | None = 5.) -> MethodResult:
    """Combine a method's per-region measurements (random effects), ignoring seriously flagged ones and outliers"""
    if outlier_k:
        reject_outliers(measurements, outlier_k)
    good = [m for m in measurements if usable(m)]
    details: dict = {}
    rv, err = combine_regions(good, details=details)
    for m in measurements:  # the combination is method-level; recorded on every row for the details table
        m.diagnostics.update(method_tau=details.get('tau_line', np.nan), method_birge_rv=details.get('birge_rv'),
                             method_birge_err=details.get('birge_err'))
    if len(good) > 1:
        log.info('%s: random-effects %.2f ± %.2f km/s (τ %.1f km/s over %d regions; Birge %.2f ± %.2f km/s)', method,
                 rv, err, details.get('tau_line', np.nan), len(good), details.get('birge_rv', np.nan),
                 details.get('birge_err', np.nan))
    return MethodResult(method, rv, err, len(good), measurements)
