"""Slit width, arm, fibre and arc-RMS cards of the validation instruments (X-shooter, UVES, MagE, BOSS, DESI, APOGEE)"""
import numpy as np
import pytest
from astropy.io import fits

from rvfitter import io
from rvfitter.calibration import slit

XSH = {'INSTRUME': 'XSHOOTER', 'ORIGIN': 'ESO', 'DISPELEM': 'VIS', 'ESO INS PATH': 'SLITSPEC'}


@pytest.mark.parametrize('cards, width, key', [
    ({'ESO QC SLITW': '0.9x11'}, 0.9, 'ESO QC SLITW'),
    ({'ESO QC SLITW': '5.0x11'}, 5.0, 'ESO QC SLITW'),
    ({'ESO QC SLIT WIDTH': '1.2'}, 1.2, 'ESO QC SLIT WIDTH'),
    ({'ESO QC SLITW': 'junk'}, None, None),
    ({}, None, None)])
def test_xshooter_slit_width(cards, width, key):
    m = io._slit_meta({**XSH, **cards})
    assert (m['slit_width_arcsec'], m['slit_width_key']) == (width, key)


@pytest.mark.parametrize('path, card, width', [('RED', 'ESO INS SLIT3 WID', 0.8), ('BLUE', 'ESO INS SLIT2 WID', 1.2)])
def test_uves_slit_width_by_arm(path, card, width):
    head = {'INSTRUME': 'UVES', 'ORIGIN': 'ESO', 'ESO INS PATH': path, 'ESO INS SLIT3 WID': 0.8,
            'ESO INS SLIT2 WID': 1.2}
    m = io._slit_meta(head)
    assert (m['slit_width_arcsec'], m['slit_width_key']) == (width, card)
    assert f'UVES_{path}' in m['instrument_names']


def test_mage_slit_name_is_arcsec():
    assert io._slit_meta({'INSTRUME': 'MagE', 'SLITNAME': '0.70'})['slit_width_arcsec'] == 0.7


def test_xshooter_arm_key_and_binning():
    m = io._slit_meta({**XSH, 'ESO DET WIN1 BINX': 2, 'ESO DET WIN1 BINY': 2})
    assert 'XSHOOTER_VIS' in m['instrument_names'] and (m['binning_spec'], m['binning_spat']) == (2, 2)
    assert io._slit_meta({**XSH, 'ESO DET WIN1 BINX': 1, 'ESO DET WIN1 BINY': 2})['binning_spec'] is None


def test_eso_product_slit_prior_needs_no_binning():
    from rvfitter.types import Spectrum
    head = {**XSH, 'ESO QC SLITW': '0.9x11', 'ESO TEL IA FWHM': 0.7, 'ESO DET WIN1 BINX': 1, 'ESO DET WIN1 BINY': 2,
            'SPEC_RES': 8935.}
    assert 'slit_resolution' not in io._slit_meta(head)  # SPEC_RES of anything but a Phase 3 spectrum is not used
    m = io._slit_meta({**head, 'PRODCATG': 'SCIENCE.SPECTRUM'})
    assert (m['slit_resolution'], m['slit_resolution_key'], m['binning_spec']) == (8935., 'SPEC_RES', None)
    wave = np.arange(5600., 10200., 0.2)  # the product's 0.02 nm bins, not the detector's pixels
    inp = slit.inputs([Spectrum(wave, np.ones(len(wave)), np.ones(len(wave)), 8935., m, 'x')])
    seeing = 0.7 * (np.median(wave) / 6500.) ** -0.2  # the image-analysis value, measured at 0.65 µm
    assert slit.prior_kms(inp, wave) == pytest.approx(slit.centroid_rms(0.9, seeing) * 299792.458 / (8935. * 0.9))


def test_lamrms_is_nm_to_angstrom():
    assert io._meta_from_header({'LAMRMS': 0.013})['wave_rms'] == pytest.approx(0.13)
    assert 'wave_rms' not in io._meta_from_header({'INSTRUME': 'UVES'})


@pytest.mark.parametrize('head, name, no_slit', [
    ({'FIBERID': 876, 'VERS2D': 'v5_13_2', 'PLATETYP': 'eBOSS'}, 'BOSS', 'FIBERID 876'),
    ({'FIBERID': 300, 'V_APRED': '0.17.16'}, 'APOGEE', 'FIBERID 300'),
    ({'TARGETID': 1056931997286400, 'SURVEY': 'sv3', 'PROGRAM': 'bright'}, 'DESI', 'TARGETID 1056931997286400'),
    ({'INSTRUME': 'DESI', 'TARGETID': 7}, 'DESI', 'TARGETID 7')])
def test_fibre_instruments(head, name, no_slit):
    m = io._slit_meta(head)
    assert name in m['instrument_names'] and no_slit in m['no_slit']


def test_targetid_alone_is_not_desi():
    m = io._slit_meta({'TARGETID': 1056931997286400, 'SLITNAME': 'LongSlits1.23Arcsec'})
    assert 'no_slit' not in m and m['slit_width_arcsec'] == 1.23 and 'DESI' not in m['instrument_names']
    assert 'no_slit' not in io._slit_meta({'TARGETID': 1056931997286400})


LEGACY = {'TELESCOP': 'SDSS 2.5-M', 'FIBERID': 312, 'VERS2D': 'v5_3_12', 'SPEC_ID': 349114760140187648}


def test_legacy_sdss():
    assert 'SDSS' in io._slit_meta(LEGACY)['instrument_names']
    assert slit.instrument(None, 'SDSS').wave_rms_kms == 1  # '2 km/s or better', an upper bound: 2 sigma


def test_boss_is_not_sdss():
    boss = {'FIBERID': 876, 'VERS2D': 'v5_13_2', 'PLATETYP': 'eBOSS', 'RUN2D': 'v5_13_2', 'TELESCOP': 'SDSS 2.5-M'}
    names = io._slit_meta(boss)['instrument_names']
    assert 'BOSS' in names and 'SDSS' not in names


SDSS3 = {'TELESCOP': 'SDSS 2.5-M', 'FIBERID': 680, 'VERS2D': 'v5_13_2', 'RUN2D': 'v5_13_2', 'BOSSVER': 'v1'}


def test_boss_without_platetyp():
    assert 'BOSS' in io._slit_meta(SDSS3)['instrument_names']
    assert 'SDSS' not in io._slit_meta(SDSS3)['instrument_names']


@pytest.mark.parametrize('drop', ['TELESCOP', 'FIBERID', 'BOSSVER', 'RUN2D'])
def test_weak_boss_evidence_is_unknown(drop):
    assert io._slit_meta({k: v for k, v in SDSS3.items() if k != drop})['instrument_names'] == ()


def test_conflicting_boss_and_legacy_keys_are_unknown():
    assert io._slit_meta({**SDSS3, 'SPEC_ID': 1})['instrument_names'] == ()


@pytest.mark.parametrize('drop', ['TELESCOP', 'FIBERID', 'VERS2D', 'SPEC_ID'])
def test_weak_sdss_evidence_is_unknown(drop):
    assert io._slit_meta({k: v for k, v in LEGACY.items() if k != drop})['instrument_names'] == ()


@pytest.mark.parametrize('key', ['XSHOOTER_VIS', 'UVES_RED', 'MagE', 'BOSS', 'SDSS', 'DESI', 'APOGEE', 'IGRINS'])
def test_new_rows_load(key):
    assert slit.instrument(None, key).key == key


def test_sourced_values():
    for key in ('UVES_RED', 'MagE', 'BOSS', 'SDSS', 'DESI', 'APOGEE', 'IGRINS'):
        row = slit.instrument(None, key)
        assert row.wave_rms_kms > 0 and row.wave_rms_source
    for key in ('XSHOOTER_VIS', 'UVES_RED', 'MagE'):
        row = slit.instrument(None, key)
        assert row.pixscale_spat > 0 and row.pixscale_source
    assert slit.instrument(None, 'XSHOOTER_VIS').wave_rms_kms is None  # the file's LAMRMS is used


@pytest.mark.parametrize('telescope, key, width', [('Gemini South', 'IGRINS_GS', 0.32),
                                                    ('Discovery Channel', 'IGRINS_LDT', 0.63),
                                                    ('2.7-m Harlen J. Smith', 'IGRINS_HJST', 1.0)])
def test_igrins_slit_by_telescope(telescope, key, width):
    from rvfitter.types import Spectrum
    m = io._slit_meta({'INSTRUME': 'IGRINS', 'TELESCOP': telescope})
    assert m['instrument_names'][0] == key
    wave = np.linspace(16000., 16100., 200)
    spec = Spectrum(wave, np.ones(200), np.ones(200), 45000., dict(m, trace_fwhm_slit_fraction=0.13), 'x')
    inp = slit.inputs([spec])
    row = slit.instrument(None, key)
    assert inp.width_arcsec == width and inp.fwhm_arcsec == pytest.approx(0.13 * row.slit_length_arcsec)
    assert inp.scale_spec == row.pixscale_disp and np.isfinite(slit.prior_kms(inp, wave))
    assert io._slit_meta({'INSTRUME': 'IGRINS', 'TELESCOP': 'elsewhere'})['instrument_names'] == ('IGRINS',)


@pytest.mark.parametrize('software, corrected', [('uves/5.10.13', False), ('xshoo/3.5.0', False),
                                                 ('esotk/0.8.4', False), ('molecfit/4.2', None)])
def test_eso_reductions_keep_their_tellurics(tmp_path, software, corrected):
    """ESO's single spectra and its stacks of them (esotk) are known to keep the telluric lines; others are not"""
    wave = np.linspace(7000., 9000., 500)
    head = fits.Header({'ORIGIN': 'ESO', 'INSTRUME': 'UVES', 'PRODCATG': 'SCIENCE.SPECTRUM', 'PROCSOFT': software,
                        'SPECSYS': 'TOPOCENT', 'SPEC_RES': 40000.})
    cols = [fits.Column(n, '500D', unit=u, array=[a]) for n, u, a in (
        ('WAVE', 'Angstrom', wave), ('FLUX', 'adu', np.ones(500)), ('ERR', 'adu', np.full(500, 0.01)))]
    path = tmp_path / 'ADP.fits'
    fits.HDUList([fits.PrimaryHDU(header=head), fits.BinTableHDU.from_columns(cols, name='SPECTRUM')]).writeto(path)
    assert io.read_spectrum(path, medium='air').meta.get('telluric_corrected') is corrected
