"""The Teff of a dwarf spectral type (Mamajek's sequence)."""
import pytest

from rvfitter import spectral_type


@pytest.mark.parametrize('spt, teff', [
    ('M8', 2570.), ('M8V', 2570.), (' M7.5e', 2630.), ('L0', 2270.), ('L6', 1550.), ('T4.5', 1170.), ('G2V', 5770.),
    ('M8.25', 2495.),  # between M8 (2570) and M8.5 (2420)
    ('M9+L3', 2380.), ('K9', 3930.), ('Y4', 250.), ('M8IVe', 2570.),
])
def test_teff_of_a_dwarf_type(spt, teff):
    assert spectral_type.teff(spt) == pytest.approx(teff)


@pytest.mark.parametrize('spt, why', [('sdM7', 'does not start'), ('M7III', 'giant'), ('M2 Iab', 'giant'),
                                      ('O1', 'outside'), ('Y5', 'outside'), ('late M', 'does not start')])
def test_teff_refuses_what_the_table_lacks(spt, why):
    with pytest.raises(ValueError, match=why):
        spectral_type.teff(spt)
