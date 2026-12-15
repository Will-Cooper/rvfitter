"""
Effective temperature of a dwarf spectral type, from E. Mamajek's mean dwarf sequence
(``data/mamajek_teff.csv``: version 2022.04.16; cite Pecaut & Mamajek 2013, ApJS 208, 9).

The Teff is a starting point for `templates.teff_prior`, not a measurement: the template search starts from the
window around it and widens the window while the best template sits at its edge (`methods._common._widen_teff`).
"""
import csv
import functools
import re
from importlib import resources

import numpy as np

__all__ = ['teff']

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
