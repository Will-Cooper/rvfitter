"""Every NIR band has an RV feature for the Teff range the literature supports; every row cites its source"""
import math

import pytest

from rvfitter.features import features

# band limits [A] and a Teff [K] inside the range the cited literature supports (M7-L)
BANDS = {'far-red': (7000., 10000., 2400.), 'Y': (9500., 11000., 2400.), 'J': (11000., 13500., 2400.),
         'H': (14800., 18000., 2400.), 'K': (19500., 24500., 2400.)}


def _wave(f):
    return f.wave_vac if math.isfinite(f.wave_vac) else f.wmin


@pytest.mark.parametrize('band', BANDS)
def test_band_has_line_or_bandhead(band):
    lo, hi, teff = BANDS[band]
    hits = [f for f in features() if f.kind in ('line', 'bandhead') and lo <= f.wave_vac <= hi and f.teff_ok(teff)]
    assert hits, f'no line or bandhead feature in the {band} band at {teff} K'


def test_h_band_has_late_m_and_l_dwarf_features():
    names = {f.name for f in features() if 14800. <= _wave(f) <= 18000.}
    assert {'K I 15167', 'K I 15173', 'FeH 15831', 'FeH 15923', 'FeH 16250'} <= names
    assert any(f.teff_ok(1800.) for f in features() if f.name.startswith('K I 151'))


def test_l_band_has_only_the_ch4_band():
    """No line or bandhead with a sourced wavelength exists at 2.9-4.2 um or 4.4-5.3 um (documented gap)"""
    hits = [f.name for f in features() if f.kind != 'telluric' and 29000. <= _wave(f) <= 53000.]
    assert hits == ['CH4 3.3um']


def test_every_row_has_a_source_and_valid_teff_range():
    for f in features():
        assert f.rest_ref.strip() and f.rest_ref != 'nan', f.name
        if not (math.isnan(f.teff_min) or math.isnan(f.teff_max)):
            assert f.teff_min < f.teff_max, f.name
