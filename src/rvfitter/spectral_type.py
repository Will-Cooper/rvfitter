"""
Effective temperature of a dwarf spectral type, from E. Mamajek's mean dwarf sequence
(``data/mamajek_teff.csv``: version 2022.04.16; cite Pecaut & Mamajek 2013, ApJS 208, 9).

The Teff is a starting point for `templates.teff_prior`, not a measurement: the star's template is fitted
within a window around it (`star.fix`).

Without a type, `settle` estimates one from the spectrum with published spectral indices (`estimate`).
"""
import copy
import csv
import functools
import logging
import re
from collections.abc import Callable, Sequence
from importlib import resources
from typing import Any, NamedTuple

import numpy as np

from .types import Spectrum

__all__ = ['Estimate', 'estimate', 'settle', 'teff']

log = logging.getLogger(__name__)

_CLASSES = 'OBAFGKMLTY'
_SPT = re.compile(rf'\s*([{_CLASSES}])(\d+(?:\.\d+)?)')


def _number(letter: str, subtype: str) -> float:
    """A spectral type on one scale: ten per class, O0 = 0 (M8 = 68, L2.5 = 72.5)"""
    return 10. * _CLASSES.index(letter) + float(subtype)


@functools.cache
def _table() -> tuple[np.ndarray, np.ndarray]:
    text = resources.files('rvfitter.data').joinpath('mamajek_teff.csv').read_text()
    rows = list(csv.DictReader(line for line in text.splitlines() if not line.startswith('#')))
    return (np.array([_number(r['spt'][0], r['spt'][1:]) for r in rows]), np.array([float(r['teff']) for r in rows]))


def teff(spt: str) -> float:
    """
    Teff [K] of a dwarf spectral type such as 'M8', 'L2.5' or 'M7.5e', interpolated linearly between the table's
    types. What follows the subtype is ignored ('V', 'e', 'pec', ':', a companion's type; also 'IV', which catalogues
    give to young late-M objects), except a giant or supergiant class (I to III), which raises `ValueError`, as do
    a string that does not start with a type (a subdwarf's 'sd' included) and a type outside O3 to Y4.
    """
    m = _SPT.match(spt)
    if m is None:
        raise ValueError(f'{spt!r} does not start with a spectral type (class {_CLASSES} and a subtype, e.g. M8)')
    if re.match(r'\s*I(?!V)', spt[m.end():]):
        raise ValueError(f'{spt!r} is a giant or supergiant: the table holds the dwarf sequence only')
    number, (numbers, teffs) = _number(*m.groups()), _table()
    if not numbers[0] <= number <= numbers[-1]:
        raise ValueError(f'{spt!r} is outside the table (O3 to Y4)')
    return float(np.interp(number, numbers, teffs))


def _pc3(x: float) -> float:
    """Martin et al. 1999, AJ 118, 2466: the second relation from L1, its lower limit, on. T dwarfs exceed 7"""
    if x > 7.:
        return np.nan
    return -6.685 + 11.715 * x - 2.024 * x ** 2 if x < 2.3 else 8.557 + 1.181 * x - 0.047 * x ** 2


def _polynomial(*coefficients: float, x0: float = 0.) -> Callable[[float], float]:
    """Σ c_i (x - x0)^i"""
    return lambda x: float(sum(c * (x - x0) ** i for i, c in enumerate(coefficients)))


def _testi(c0: float, c1: float) -> Callable[[float], float]:
    """Testi et al. 2001, ApJ 552, L147: 10 (c0 + c1 y), with y = 2 (a - b) / (a + b) of the two bands"""
    return lambda x: 10. * (c0 + c1 * 2. * (x - 1.) / (x + 1.))


class _Index(NamedTuple):
    """A spectral index: the mean flux of some bands over that of others, and its spectral type (M0 = 0, L0 = 10)"""
    name: str
    numerator: tuple[tuple[float, float], ...]  # [Å]; the bands are so wide that air or vacuum makes no difference
    denominator: tuple[tuple[float, float], ...]
    types: tuple[float, float]  # the calibrated spectral types
    rms: float  # of the calibration [subtypes]
    spt: Callable[[float], float]


_VO_A = ((7350., 7370.), (7550., 7570.)), ((7430., 7470.),)
_J, _H = ((12600., 12850.),), ((15600., 16000.),)  # Burgasser's
_J_T, _H_T, _K_T = (12650., 13050.), (16000., 17000.), (21200., 21600.)  # Testi's
_INDICES = (
    # red optical
    _Index('PC3', ((8230., 8270.),), ((7540., 7580.),), (2.5, 16.), 0.54, _pc3),
    # Cruz & Reid 2002 (astro-ph/0202461), whose index is the sum of the two bands, not their mean
    _Index('VO-a', *_VO_A, (4., 9.), 0.82, _polynomial(-16.272, 2. * 10.511)),
    _Index('VO-a', *_VO_A, (9., 15.), 0.50, _polynomial(26.737, -2. * 7.037)),
    # Lepine et al. 2003, AJ 125, 1598
    _Index('VO1', ((7430., 7470.),), ((7550., 7570.),), (2., 8.), 0.5, _polynomial(32.2, -30.5)),
    _Index('VO2', ((7920., 7960.),), ((8130., 8150.),), (3., 9.), 0.5, _polynomial(12.4, -10.5)),
    _Index('TiO7', ((8440., 8470.),), ((8400., 8420.),), (3., 9.), 0.5, _polynomial(13.7, -11.0)),
    # Riddick et al. 2007, MNRAS 381, 1067
    _Index('TiO 8465', ((8405., 8425.),), ((8455., 8475.),), (3., 8.), 1.,
           _polynomial(3.2147, 8.7311, -10.142, 5.6765, x0=1.085)),
    _Index('c81', ((8115., 8165.),), ((7865., 7915.), (8490., 8540.)), (2.5, 8.), 1.,
           _polynomial(2.4331, 8.0558, -6.8171, 3.0567, x0=1.036)),
    # near infrared. Burgasser 2007, ApJ 659, 655; H2O-H is published from L0 and holds from M4 (852 SpeX spectra)
    _Index('H2O-J', ((11400., 11650.),), _J, (10., 28.), 0.8, _polynomial(29.49, -39.19, 131.2, -215.6, 103.8)),
    _Index('H2O-H', ((14800., 15200.),), _H, (4., 28.), 1.0, _polynomial(37.08, -84.50, 242.4, -338.1, 149.1)),
    _Index('CH4-J', ((13150., 13400.),), _J, (20., 28.), 0.7, _polynomial(30.98, -19.78, 25.27, -32.21, 0.9087)),
    _Index('CH4-H', ((16350., 16750.),), _H, (21., 28.), 0.3, _polynomial(30.13, -22.91, 43.61, -50.68, 20.84)),
    _Index('CH4-K', ((22150., 22550.),), ((20800., 21200.),), (10., 27.), 1.1,
           _polynomial(28.85, -22.46, 25.34, -4.734, -12.59)),
    # Reid et al. 2001, AJ 121, 1710
    _Index('H2O-A', ((13300., 13500.),), ((12800., 13000.),), (8., 16.), 1.18, _polynomial(33.4, -32.1)),
    _Index('H2O-B', ((14700., 14900.),), ((15900., 16100.),), (8., 18.), 1.02, _polynomial(30.7, -24.9)),
    # Allers & Liu 2013, ApJ 772, 79 (H2OD of McLean et al. 2003, H2O-1 and H2O-2 of Slesnick et al. 2004)
    _Index('H2O', ((15500., 15600.),), ((14920., 15020.),), (5., 14.), 0.39,
           _polynomial(-83.5437, 169.388, -104.424, 24.0476)),
    _Index('H2OD', ((19510., 19770.),), ((20620., 20880.),), (10., 18.), 0.757,
           _polynomial(79.4477, -202.245, 229.884, -97.230)),
    _Index('H2O-1', ((13350., 13450.),), ((12950., 13050.),), (4., 15.), 1.097,
           _polynomial(12.1927, 39.3513, -80.7404, 28.5982)),
    _Index('H2O-2', ((20350., 20450.),), ((21450., 21550.),), (4., 12.), 0.501,
           _polynomial(10.8822, 55.4580, -97.8144, 37.5013)),
    # Slesnick et al. 2004, ApJ 610, 1045
    _Index('FeH', ((11935., 12065.),), ((12235., 12365.),), (3., 13.), 0.66, _polynomial(36.31, -31.59)),
    _Index('sHJ', (_J_T,), (_H_T,), (10., 16.), 0.5, _testi(1.67, -1.87)),
    _Index('sKJ', (_J_T,), (_K_T,), (10., 16.), 0.5, _testi(2.01, -1.20)),
    _Index('sH2O-J', (_J_T,), ((10900., 11300.),), (10., 16.), 0.5, _testi(0.98, 1.54)),
    _Index('sH2O-H1', (_H_T,), ((14500., 14800.),), (10., 16.), 0.5, _testi(0.76, 1.27)),
    _Index('sH2O-H2', (_H_T,), ((17700., 18100.),), (10., 16.), 0.5, _testi(0.29, 2.11)),
    _Index('sH2O-K', (_K_T,), ((19600., 19900.),), (10., 16.), 0.5, _testi(0.60, 2.36)),
)
_TRIAL_TYPES = np.arange(4., 28.1, 0.25)  # M4 to T8
_MIN_RMS = 1.  # [subtypes] what the types themselves are good to
_MAX_ERROR = 3.  # [subtypes] about the ±300 K within which the star's template is then fitted


class Estimate(NamedTuple):
    """A spectral type estimated from a spectrum"""
    spt: str
    error: float  # [subtypes]
    indices: tuple[str, ...]


def _band(spectrum: Spectrum, band: tuple[float, float]) -> tuple[float, float] | None:
    """Mean flux in a band and its error (0 without flux errors); None unless good pixels cover it throughout"""
    inside = (spectrum.wave >= band[0]) & (spectrum.wave <= band[1])
    use = inside & np.isfinite(spectrum.flux)
    if use.sum() < 2:
        return None
    pixel = float(np.median(np.diff(spectrum.wave[inside])))  # coarse pixels (a prism's) are no gap, missing ones are
    if np.diff(np.r_[band[0], spectrum.wave[use], band[1]]).max() > max(0.2 * (band[1] - band[0]), 1.5 * pixel):
        return None
    sigma = spectrum.sigma[use]
    return float(np.mean(spectrum.flux[use])), float(np.sqrt(np.nansum(sigma ** 2)) / len(sigma))


def _measured(spectrum: Spectrum, index: _Index) -> tuple[float, float] | None:
    """The type an index gives and its error [subtypes]; None where the spectrum does not cover it, or has no positive
    flux there, or the noise leaves it open"""
    sides = []
    for bands in (index.numerator, index.denominator):
        found = [_band(spectrum, b) for b in bands]
        if None in found or (flux := float(np.mean([f for f, _ in found]))) <= 0.:
            return None
        sides.append((flux, float(np.sqrt(np.sum([e ** 2 for _, e in found]))) / len(found)))
    (a, da), (b, db) = sides
    x, dx = a / b, a / b * float(np.hypot(da / a, db / b))
    error = float(np.hypot(max(index.rms, _MIN_RMS), 0.5 * abs(index.spt(x + dx) - index.spt(x - dx))))
    return (index.spt(x), error) if error <= _MAX_ERROR else None  # False for a NaN


def estimate(spectrum: Spectrum) -> Estimate | None:
    """
    The spectral type of an M4 to T8 dwarf from every spectral index of `_INDICES` that ``spectrum`` covers

    An index means nothing outside the types it is calibrated for (many turn back there), so for each trial type the
    indices calibrated for it are compared with it. The type which most of them agree on, within their errors, is kept,
    as the weighted mean of those within 3 subtypes of it.

    None if no index is covered and well measured, if fewer than half of them agree, or at R of 20 000 and more: an
    index compares the flux at two wavelengths, which echelle reductions do not keep (H2O-H failed on 73 of 135 IGRINS
    spectra).
    """
    from .config import REGIME_EDGES
    if spectrum.resolution is not None and spectrum.resolution >= REGIME_EDGES[1]:
        return None
    found = [(i, *got) for i in _INDICES if (got := _measured(spectrum, i)) is not None]
    if not found:
        return None
    spt, error = np.array([f[1] for f in found]), np.array([f[2] for f in found])
    lo, hi = np.array([f[0].types for f in found]).T
    applies = (lo <= _TRIAL_TYPES[:, None]) & (_TRIAL_TYPES[:, None] <= hi)
    agree = np.exp(-0.5 * ((spt - _TRIAL_TYPES[:, None]) / error) ** 2) * applies
    k = int(np.argmax(agree.sum(axis=1) / (applies.sum(axis=1) + 1.)))  # + 1: one index always agrees with itself
    use = applies[k] & (np.abs(spt - _TRIAL_TYPES[k]) <= _MAX_ERROR) & (spt >= lo - error) & (spt <= hi + error)
    if use.sum() < 0.5 * applies[k].sum():
        return None
    mean = float(np.average(spt[use], weights=error[use] ** -2.))
    scatter = float(np.sqrt(np.average((spt[use] - mean) ** 2, weights=error[use] ** -2.)))
    number = round(mean)
    return Estimate(f'{"MLT"[number // 10]}{number % 10}', max(scatter, float(error[use].min())),
                    tuple(dict.fromkeys(f[0].name for f, u in zip(found, use, strict=True) if u)))


def settle(cfg: Any, spectra: Sequence[Spectrum]) -> tuple[Any, str]:
    """
    ``cfg`` for a star whose temperature the user did not give, and what to tell them (``cfg`` itself and '' if they
    did, by `templates.teff_prior` or `templates.teff_range`)

    With an estimated type the Teff prior is that type's, and a grid that does not reach it is replaced by the
    recommended one. Without, the recommended grids are all tried, unless the user chose a grid.
    """
    from .config import GRID_ORDER, TemplatesConfig, grid_advice
    from .templates import KNOWN_GRIDS
    t = cfg.templates
    if t.teff_prior is not None or t.teff_range is not None:
        return cfg, ''
    cfg = copy.deepcopy(cfg)
    t = cfg.templates
    found = [e for e in map(estimate, spectra) if e is not None]
    if not found:
        if t.grid == TemplatesConfig.grid and not t.local_dir:
            t.grid = list(GRID_ORDER[0][1])
        return cfg, ('No spectral type was given and this spectrum does not tell it: every template temperature is '
                     'tried, which can move the RV by about 2 km/s. Give the type if you know it.')
    best = min(found, key=lambda e: e.error)
    t.teff_prior = teff(best.spt)
    names = [t.grid] if isinstance(t.grid, str) else t.grid
    known = [KNOWN_GRIDS[g].coverage['teff'] for g in names if g in KNOWN_GRIDS]
    if len(known) == len(names) and not t.local_dir and not any(lo <= t.teff_prior <= hi for lo, hi in known):
        ranked = grid_advice(t.teff_prior, t.met_prior)
        t.grid = ranked[0][0] if ranked else t.grid  # none reaches its [M/H] either: the run says so
    return cfg, (f'No spectral type was given: the spectrum looks like {best.spt} ± {best.error:.0f} subtypes, from '
                 f'{len(best.indices)} spectral indices ({", ".join(best.indices)}), so templates around '
                 f'{t.teff_prior:.0f} K are used. Give the type if you know it.')
