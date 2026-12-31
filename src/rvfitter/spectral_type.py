"""
Effective temperature of a dwarf spectral type, from E. Mamajek's mean dwarf sequence
(``data/mamajek_teff.csv``: version 2022.04.16; cite Pecaut & Mamajek 2013, ApJS 208, 9).

The Teff is a starting point for `templates.teff_prior`, not a measurement: the star's template is fitted
within a window around it (`star.fix`).

Without a type, `settle` estimates one from the spectrum with a published spectral index (`estimate`).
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
    """M2.5 to L6, 0.28 and 0.54 subtypes rms: the second relation from where it gives L1 (its lower limit)"""
    return -6.685 + 11.715 * x - 2.024 * x ** 2 if x < 2.3 else 8.557 + 1.181 * x - 0.047 * x ** 2


def _h2o_h(x: float) -> float:
    """L0 to T8, 1.0 subtype rms"""
    return 37.08 - 84.50 * x + 242.4 * x ** 2 - 338.1 * x ** 3 + 149.1 * x ** 4


class _Index(NamedTuple):
    """A spectral index: the mean flux in one band over that in another, and its spectral type (M0 = 0, L0 = 10)"""
    name: str
    source: str
    numerator: tuple[float, float]  # [Å]; the bands are so wide that air or vacuum makes no difference
    denominator: tuple[float, float]
    valid: tuple[float, float]  # the index values of the calibration
    rms: float  # of the type, on the public spectra below [subtypes]
    spt: Callable[[float], float]


# The first that a spectrum covers is used. Tested on public spectra of known type below R 20 000, as the fraction
# within 300 K of the type's Teff: PC3 91 % of 392 (DESI, SDSS, BOSS, MagE and X-shooter; good from M4 to L5, whilst
# later L dwarfs come out up to 5 subtypes early and most T dwarfs lie outside its range), H2O-H 89 % of 1632 (SpeX
# prism library, M4 to T8, so also earlier than it was calibrated for).
_INDICES = (
    _Index('PC3', 'Martin et al. 1999, AJ 118, 2466', (8230., 8270.), (7540., 7580.), (0.94, 7.), 1., _pc3),
    _Index('H2O-H', 'Burgasser 2007, ApJ 659, 655', (14800., 15200.), (15600., 16000.), (0.15, 1.05), 1.5, _h2o_h),
)
_MAX_ERROR = 3.  # [subtypes] about the ±300 K within which the star's template is then fitted


class Estimate(NamedTuple):
    """A spectral type estimated from a spectrum"""
    spt: str
    error: float  # [subtypes]
    index: str


def _band(spectrum: Spectrum, band: tuple[float, float]) -> tuple[float, float] | None:
    """Mean flux in a band and its error (0 without flux errors); None unless good pixels cover it throughout"""
    use = (spectrum.wave >= band[0]) & (spectrum.wave <= band[1]) & np.isfinite(spectrum.flux)
    if np.diff(np.r_[band[0], spectrum.wave[use], band[1]]).max() > 0.2 * (band[1] - band[0]):
        return None
    sigma = spectrum.sigma[use]
    return float(np.mean(spectrum.flux[use])), float(np.sqrt(np.nansum(sigma ** 2)) / len(sigma))


def estimate(spectrum: Spectrum) -> Estimate | None:
    """
    The spectral type of an M4 to T8 dwarf from the first spectral index that ``spectrum`` covers; None if it covers
    none, if the index is outside its calibration or too noisy, or at R of 20 000 and more: an index compares the flux
    at two wavelengths, which echelle reductions do not keep (H2O-H failed on 73 of 135 IGRINS spectra)
    """
    from .config import REGIME_EDGES
    if spectrum.resolution is not None and spectrum.resolution >= REGIME_EDGES[1]:
        return None
    for index in _INDICES:
        bands = [_band(spectrum, b) for b in (index.numerator, index.denominator)]
        if None in bands or min(f for f, _ in bands) <= 0.:
            continue
        (a, da), (b, db) = bands
        x, dx = a / b, a / b * np.hypot(da / a, db / b)
        if not index.valid[0] <= x <= index.valid[1]:
            continue
        noise = 0.5 * abs(index.spt(x + dx) - index.spt(x - dx))
        if (error := float(np.hypot(index.rms, noise))) > _MAX_ERROR:
            continue
        number = round(index.spt(x))
        return Estimate(f'{"MLT"[number // 10]}{number % 10}', error, index.name)
    return None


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
    return cfg, (f'No spectral type was given: the spectrum looks like {best.spt} ± {best.error:.0f} subtypes (index '
                 f'{best.index}), so templates around {t.teff_prior:.0f} K are used. Give the type if you know it.')
