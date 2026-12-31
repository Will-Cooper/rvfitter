"""The Teff of a dwarf spectral type (Mamajek's sequence)."""
import numpy as np
import pytest

from rvfitter import config, spectral_type
from rvfitter.types import Spectrum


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


def _with_index(numerator, denominator, value, resolution=2000., snr=100.):
    """A flat spectrum whose flux in the numerator's band is `value` times that in the denominator's"""
    lo, hi = min(numerator[0], denominator[0]) - 100., max(numerator[1], denominator[1]) + 100.
    wave = np.arange(lo, hi, 2.)
    flux = np.where((wave >= numerator[0]) & (wave <= numerator[1]), value, 1.)
    return Spectrum(wave, flux, flux / snr, resolution, {}, 'synthetic')


PC3, H2O_H = ((8230., 8270.), (7540., 7580.)), ((14800., 15200.), (15600., 16000.))


@pytest.mark.parametrize('bands, value, spt', [
    (PC3, 1.5, 'M6'), (PC3, 2.0, 'M9'), (PC3, 3.0, 'L2'),
    (H2O_H, 0.92, 'M8'), (H2O_H, 0.74, 'L5'), (H2O_H, 0.37, 'T5')])
def test_type_estimated_from_an_index(bands, value, spt):
    """PC3: Martin et al. 1999; H2O-H: Burgasser 2007 (the median index of SpeX spectra of M7-9, L3-5 and T3-5)"""
    assert spectral_type.estimate(_with_index(*bands, value)).spt == spt


def test_every_index_of_the_type_is_used():
    """The indices calibrated for the type they agree on; one more than 3 subtypes off is left out"""
    spec = _with_index(*PC3, 2.)
    assert spectral_type.estimate(spec).indices == ('PC3',)  # flat elsewhere: VO2 says M2
    wave = np.arange(7300., 8700., 2.)
    flux = np.where((wave >= 8230.) & (wave <= 8270.), 1.9, 1.)
    flux[(wave >= 7430.) & (wave <= 7470.)] = 0.84  # VO-a 1.19 (mean of its bands): M8.8
    flux[(wave >= 7920.) & (wave <= 7960.)] = 0.4  # VO2: M8.2
    flux[(wave >= 8440.) & (wave <= 8470.)] = 0.5  # TiO7: M8.2
    est = spectral_type.estimate(Spectrum(wave, flux, flux / 100., 2000., {}, 'synthetic'))
    assert est.spt == 'M8' and est.indices == ('PC3', 'VO-a', 'VO2', 'TiO7')


@pytest.mark.parametrize('kw', [dict(value=20.), dict(value=-1.), dict(value=2., snr=0.3),
                                dict(value=2., resolution=40000.)])
def test_no_type_where_the_index_does_not_hold(kw):
    """Outside its calibration (a T dwarf's PC3), negative flux, noise alone, or an echelle spectrum"""
    assert spectral_type.estimate(_with_index(*PC3, **kw)) is None


def test_no_type_from_a_band_with_a_gap():
    spec = _with_index(*PC3, 2.)
    spec.flux[(spec.wave > 8240.) & (spec.wave < 8260.)] = np.nan
    assert spectral_type.estimate(spec) is None


def test_settle_keeps_what_the_user_gave():
    spec = _with_index(*PC3, 2.)
    for change in (dict(teff_prior=2000.), dict(teff_range=(1800., 2200.))):
        cfg = config.Config()
        for k, v in change.items():
            setattr(cfg.templates, k, v)
        assert spectral_type.settle(cfg, [spec]) == (cfg, '')


def test_settle_without_a_type():
    """An estimated type sets the Teff and, where the grid does not reach it, the grid; a grid that does is kept"""
    cfg = config.Config()
    late_m, note = spectral_type.settle(cfg, [_with_index(*PC3, 2.)])
    assert (late_m.templates.teff_prior, late_m.templates.grid) == (2380., 'phoenix-newera')
    assert 'looks like M9' in note and cfg.templates.teff_prior is None
    assert spectral_type.settle(cfg, [_with_index(*PC3, 3.)])[0].templates.grid == 'sonora-diamondback'
    cfg.templates.grid = ['sonora-flameskimmer']
    assert spectral_type.settle(cfg, [_with_index(*PC3, 3.)])[0].templates.grid == ['sonora-flameskimmer']


def test_settle_tries_the_recommended_grids_without_an_index():
    echelle = _with_index(*PC3, 2., resolution=40000.)
    cfg = config.Config()
    out, note = spectral_type.settle(cfg, [echelle])
    assert out.templates.grid == list(config.GRID_ORDER[0][1]) and out.templates.teff_prior is None
    assert 'every template temperature' in note
    cfg.templates.grid = 'sand'  # chosen by the user
    assert spectral_type.settle(cfg, [echelle])[0].templates.grid == 'sand'


def test_no_index_goes_first():
    """Three indices that agree outvote PC3, however wide its calibration"""
    wave = np.arange(7300., 8700., 2.)
    flux = np.ones(len(wave))
    flux[(wave >= 8230.) & (wave <= 8270.)] = 4.5  # PC3: L3
    flux[(wave >= 7430.) & (wave <= 7470.)] = 0.84  # VO-a: M9, and VO1: M7
    flux[(wave >= 7920.) & (wave <= 7960.)] = 0.4  # VO2: M8.2
    flux[(wave >= 8440.) & (wave <= 8470.)] = 0.5  # TiO7: M8.2
    est = spectral_type.estimate(Spectrum(wave, flux, flux / 100., 2000., {}, 'synthetic'))
    assert est.spt == 'M8' and 'PC3' not in est.indices and {'VO2', 'TiO7'} <= set(est.indices)


def test_coarse_pixels_are_no_gap():
    """A prism's pixels (35 A) are a third of the narrow bands: these indices still count"""
    wave = np.arange(10000., 24000., 35.)
    names = spectral_type.estimate(Spectrum(wave, np.ones(len(wave)), np.full(len(wave), 0.01), 120., {}, 'x')).indices
    assert {'H2O-1', 'H2O-2', 'FeH'} & set(names)
