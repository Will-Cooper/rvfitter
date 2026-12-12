"""Tests for the echelle (2-D FITS, VOTable), positional-column and ESO Phase 3 readers in rvfitter.io."""
import logging

import numpy as np
import pytest
from astropy.io import fits
from astropy.io.votable import from_table
from astropy.table import Table

from rvfitter import io

NORD, NPIX = 4, 300


def _orders(overlap: float = 0.) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Four orders, listed red to blue (as IGRINS), in µm, each 300 pixels, with a flux that identifies the order"""
    start = np.array([2.0, 1.8, 1.6, 1.4])
    wave = start[:, None] + np.linspace(0., 0.19 + overlap, NPIX)[None]
    flux = np.repeat(np.arange(NORD, 0, -1.)[:, None] * 10., NPIX, axis=1)
    return wave, flux, np.full_like(flux, 4.)


def _igrins(path, wave_name='WAVELENGTH', extra=True):
    wave, flux, var = _orders()
    hdus = [fits.PrimaryHDU(),
            fits.ImageHDU(flux, name='SPEC_DIVIDE_A0V'), fits.ImageHDU(var, name='SPEC_DIVIDE_A0V_VARIANCE'),
            fits.ImageHDU(wave, name=wave_name)]
    if extra:
        hdus += [fits.ImageHDU(flux * 100, name='TGT_SPEC'), fits.ImageHDU(var * 100, name='TGT_SPEC_VARIANCE')]
    fits.HDUList(hdus).writeto(path)
    return path


def test_echelle_2d_images(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        spec = io.read_spectrum(_igrins(tmp_path / 'sdch.fits'), medium='vacuum')
    assert spec.meta['reader'] == 'echelle' and np.all(np.diff(spec.wave) > 0)
    assert spec.wave[0] == pytest.approx(14000.) and len(spec.wave) == NORD * NPIX
    # the flux with a named error plane: SPEC_DIVIDE_A0V (10-40), not TGT_SPEC (x100); sigma = sqrt(variance)
    assert set(np.unique(spec.flux)) == {10., 20., 30., 40.} and spec.flux[0] == 10.
    np.testing.assert_allclose(spec.sigma, 2.)
    assert 'no wavelength unit' in caplog.text  # µm guessed from the magnitude, loudly


def test_echelle_a0v_divided_product_is_telluric_corrected(tmp_path):
    assert io.read_spectrum(_igrins(tmp_path / 'a.fits'), medium='vacuum').meta['telluric_corrected'] is True
    spec = io.read_spectrum(_igrins(tmp_path / 'b.fits'), medium='vacuum',
                            columns={'flux': 'TGT_SPEC', 'var': 'TGT_SPEC_VARIANCE'})
    assert 'telluric_corrected' not in spec.meta  # the raw extraction: no evidence either way


def test_echelle_overlap_keeps_bluer_order(tmp_path):
    wave, flux, var = _orders(overlap=0.1)  # each order runs 0.1 µm into the next, bluer one
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(flux, name='FLUX'), fits.ImageHDU(var, name='FLUX_VARIANCE'),
                  fits.ImageHDU(wave, name='WAVELENGTH')]).writeto(tmp_path / 'o.fits')
    spec = io.read_spectrum(tmp_path / 'o.fits', medium='vacuum')
    assert np.all(np.diff(spec.wave) > 0) and len(spec.wave) < NORD * NPIX
    assert spec.flux[0] == 10. and spec.flux[-1] == 40.


def test_echelle_columns_override(tmp_path):
    spec = io.read_spectrum(_igrins(tmp_path / 's.fits'), medium='vacuum',
                            columns={'flux': 'TGT_SPEC', 'var': 'TGT_SPEC_VARIANCE'})
    assert spec.flux.max() == 4000. and spec.sigma[0] == pytest.approx(20.)


def test_echelle_needs_an_error_plane(tmp_path):
    wave, flux, _ = _orders()
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(flux, name='FLUX'),
                  fits.ImageHDU(wave, name='WAVELENGTH')]).writeto(tmp_path / 'n.fits')
    with pytest.raises(ValueError, match='Could not read'):
        io.read_spectrum(tmp_path / 'n.fits', medium='vacuum')


def _votable(path, order_per_table=True, unit='Angstrom'):
    from astropy.io.votable.tree import Resource, VOTableFile
    wave, flux, sig = _orders()
    wave = wave * 1e4
    if order_per_table:
        vot = VOTableFile()
        res = Resource()
        vot.resources.append(res)
        for k in range(NORD):
            tab = Table({'spectral': wave[k], 'flux': flux[k], 'err_flux': sig[k]})
            tab['spectral'].unit = unit
            node = from_table(tab).resources[0].tables[0]
            node.ID = f'order-{k}'
            res.tables.append(node)
    else:
        tab = Table({'order': np.repeat(np.arange(NORD), NPIX), 'wave': wave.ravel(), 'flux': flux.ravel(),
                     'error': sig.ravel()})
        tab['wave'].unit = unit
        vot = from_table(tab)
    vot.to_xml(str(path))
    return path


@pytest.mark.parametrize('per_table', [True, False])
def test_votable_orders(tmp_path, per_table):
    spec = io.read_spectrum(_votable(tmp_path / 'c.vot', per_table), medium='vacuum')
    assert spec.meta['reader'] == 'votable' and len(spec.wave) == NORD * NPIX
    assert spec.wave[0] == pytest.approx(14000.) and spec.flux[0] == 10. and spec.flux[-1] == 40.
    np.testing.assert_allclose(spec.sigma, 4.)


def test_votable_unit_mismatch_raises(tmp_path):
    from astropy.io.votable import parse
    path = _votable(tmp_path / 'c.vot')
    vot = parse(path)
    vot.resources[0].tables[1].fields[0].unit = 'nm'
    vot.to_xml(str(tmp_path / 'm.vot'))
    with pytest.raises(ValueError, match='differ'):
        io.read_spectrum(tmp_path / 'm.vot', medium='vacuum')


def test_votable_unit_none_then_declared_raises(tmp_path):
    from astropy.io.votable import parse
    vot = parse(_votable(tmp_path / 'c.vot'))
    vot.resources[0].tables[0].fields[0].unit = None
    vot.to_xml(str(tmp_path / 'm.vot'))
    with pytest.raises(ValueError, match='differ'):
        io.read_spectrum(tmp_path / 'm.vot', medium='vacuum')


def test_echelle_flux_unit_and_wave_header(tmp_path):
    wave, flux, var = _orders()
    wh = fits.ImageHDU(wave * 1e4, name='WAVELENGTH')
    wh.header.update({'AIRORVAC': 'vac', 'BUNIT': 'Angstrom'})
    fh = fits.ImageHDU(flux, name='FLUX')
    fh.header['BUNIT'] = 'Jy'
    fits.HDUList([fits.PrimaryHDU(), fh, fits.ImageHDU(var, name='FLUX_VARIANCE'), wh]).writeto(tmp_path / 'j.fits')
    spec = io.read_spectrum(tmp_path / 'j.fits')  # medium from the WAVELENGTH header, no medium=
    assert spec.meta['medium_in'] == 'vacuum' and 'flux_conversion' in spec.meta
    assert spec.flux[0] == pytest.approx(10. * 1e-23 * 2.99792458e18 / spec.wave[0] ** 2)


# ----------------------------------------------------------------------------------------------------------------------
# positional columns
# ----------------------------------------------------------------------------------------------------------------------

W = np.linspace(5000., 6000., 200)
F = 1. + 0.1 * np.sin(W / 30.)


def _table(path, names, cols):
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(
        [fits.Column(name=n, format='D', array=c) for n, c in zip(names, cols, strict=True)])]).writeto(path)
    return path


def test_unnamed_fits_table_by_position(tmp_path, caplog):
    path = _table(tmp_path / 't.fits', ['col1', 'col2', 'col3'], [W, F, np.full_like(W, 0.05)])
    with caplog.at_level(logging.INFO, logger='rvfitter.io'):
        spec = io.read_spectrum(path, medium='vacuum')
    np.testing.assert_allclose(spec.wave, W)
    np.testing.assert_allclose(spec.sigma, 0.05)
    assert 'by position' in caplog.text


def test_unnamed_votable_by_position(tmp_path):
    tab = Table({'col1': W, 'col2': F, 'col3': np.full_like(W, 0.05)})
    from_table(tab).to_xml(str(tmp_path / 'u.vot'))
    spec = io.read_spectrum(tmp_path / 'u.vot', medium='vacuum')
    np.testing.assert_allclose(spec.flux, F)
    np.testing.assert_allclose(spec.sigma, 0.05)


def test_four_unnamed_columns_need_sky_role(tmp_path):
    cols = [W, F, np.full_like(W, 0.05), np.ones_like(W)]
    path = _table(tmp_path / 't4.fits', ['col1', 'col2', 'col3', 'col4'], cols)
    with pytest.raises(ValueError, match='fourth'):
        io.read_spectrum(path, medium='vacuum')
    spec = io.read_spectrum(path, medium='vacuum', columns={'sky': 3})
    np.testing.assert_allclose(spec.sky, 1.)


def test_positional_failures(tmp_path):
    rng = np.random.default_rng(1)
    err = np.full_like(W, 0.05)
    cases = {'unsorted': ([rng.permutation(W), F, err], 'monotonic'),
             'negative': ([W, F, -err], 'negative'),
             'five': ([W, F, err, err, err], 'five|5 columns')}
    for name, (cols, match) in cases.items():
        path = _table(tmp_path / f'{name}.fits', [f'col{i}' for i in range(len(cols))], cols)
        with pytest.raises(ValueError, match=match):
            io.read_spectrum(path, medium='vacuum')


def test_text_with_comments_by_position(tmp_path, caplog):
    path = tmp_path / 's.txt'
    path.write_text('# a spectrum\n# observed 2020-01-01\n' + '\n'.join(
        f'{w:.3f} {f:.5f} 0.05' for w, f in zip(W, F, strict=True)) + '\n')
    with caplog.at_level(logging.INFO, logger='rvfitter.io'):
        spec = io.read_spectrum(path, medium='vacuum')
    np.testing.assert_allclose(spec.wave, W, rtol=1e-6)
    np.testing.assert_allclose(spec.sigma, 0.05)
    assert 'by position' in caplog.text


def test_text_failures(tmp_path):
    body = [f'{w:.3f} {f:.5f} 0.05' for w, f in zip(W, F, strict=True)]
    (tmp_path / 'five.txt').write_text('\n'.join(f'{w:.3f} 1 2 3 4' for w in W))
    (tmp_path / 'neg.txt').write_text('\n'.join(f'{w:.3f} {f:.5f} -0.05' for w, f in zip(W, F, strict=True)))
    (tmp_path / 'shuf.txt').write_text('\n'.join(body[::-1][::3] + body[::3]))
    for name, match in (('five', '5 columns'), ('neg', 'negative'), ('shuf', 'monotonic')):
        with pytest.raises(ValueError, match=match):
            io.read_spectrum(tmp_path / f'{name}.txt', medium='vacuum')


def test_named_but_unrecognised_raises(tmp_path):
    # an ivar column under an unknown name must not be misread as the error
    path = _table(tmp_path / 'n.fits', ['lam_obs', 'f', 'iv'], [W, F, np.full_like(W, 400.)])
    with pytest.raises(ValueError, match='Could not read'):
        io.read_spectrum(path, medium='vacuum')
    rows = '\n'.join(f'{w:.3f} {f:.5f} 400' for w, f in zip(W, F, strict=True))
    (tmp_path / 'n.txt').write_text('# lam f iv\n' + rows)
    with pytest.raises(ValueError, match='columns='):
        io.read_spectrum(tmp_path / 'n.txt', medium='vacuum')
    from_table(Table({'lam_obs': W, 'f': F, 'iv': np.full_like(W, 400.)})).to_xml(str(tmp_path / 'n.vot'))
    with pytest.raises(ValueError, match='columns='):
        io.read_spectrum(tmp_path / 'n.vot', medium='vacuum')


# ----------------------------------------------------------------------------------------------------------------------
# ESO Phase 3
# ----------------------------------------------------------------------------------------------------------------------

def _eso(path, names, calibrated):
    n = len(W)
    cols = [fits.Column(name=nm, format=f'{n}D', array=a[None]) for nm, a in zip(names, calibrated, strict=True)]
    tab = fits.BinTableHDU.from_columns(cols)
    tab.header['TUNIT1'] = 'angstrom'
    fits.HDUList([fits.PrimaryHDU(), tab]).writeto(path)
    return path


def test_eso_phase3_reduced_only(tmp_path):
    path = _eso(tmp_path / 'r.fits', ['WAVE', 'FLUX_REDUCED', 'ERR_REDUCED', 'BGFLUX_REDUCED'],
                [W, F * 1000., np.full_like(W, 5.), np.ones_like(W)])
    spec = io.read_spectrum(path, medium='vacuum')
    np.testing.assert_allclose(spec.flux, F * 1000.)
    np.testing.assert_allclose(spec.sigma, 5.)


def test_eso_phase3_prefers_flux_calibrated(tmp_path):
    path = _eso(tmp_path / 'c.fits', ['WAVE', 'FLUX_REDUCED', 'ERR_REDUCED', 'FLUX', 'ERR'],
                [W, F * 1000., np.full_like(W, 5.), F, np.full_like(W, 0.005)])
    spec = io.read_spectrum(path, medium='vacuum')
    np.testing.assert_allclose(spec.flux, F)
    np.testing.assert_allclose(spec.sigma, 0.005)


def test_igrins_slit_profile_gives_the_seeing(tmp_path):
    import json
    path = _igrins(tmp_path / 'SDCK_20180422_0134.spec_a0v.fits')
    with fits.open(path, mode='update') as h:
        h[0].header.update(INSTRUME='IGRINS', TELESCOP='Gemini South')
    x = (np.arange(40) + 0.5) / 40
    y = np.exp(-0.5 * ((x - 0.25) / 0.05) ** 2) - np.exp(-0.5 * ((x - 0.75) / 0.05) ** 2)  # A positive, B negative
    (tmp_path / 'SDCK_20180422_0134.slit_profile.json').write_text(json.dumps(
        {'ab_mode': True, 'profile_x': list(x), 'profile_y': list(y)}))
    meta = io.read_spectrum(path, medium='vacuum').meta
    assert meta['instrument_names'][0] == 'IGRINS_GS'
    assert meta['trace_fwhm_slit_fraction'] == pytest.approx(0.05 * np.sqrt(8 * np.log(2)), rel=0.03)
