"""Seeing-limited resolution: a telluric-measured R replaces a disagreeing header R; otherwise the header is kept"""
import logging
from dataclasses import replace

import numpy as np
import pytest

import test_telluric as TT
from rvfitter import config
from rvfitter.calibration import slit
from rvfitter.resolution import check_seeing, settle
from rvfitter.types import Spectrum


def _spec(monkeypatch, true_r, header_r, **meta):
    monkeypatch.setattr(TT, 'R', true_r)
    s = TT._observed()
    return replace(s, resolution=header_r, meta={**s.meta, 'resolution_source': 'header', **meta})


def _cfg(r=None):
    cfg = config.Config()
    cfg.input.resolution = r
    return cfg


def _warned(caplog, text):
    return any(r.levelno == logging.WARNING and text in r.message for r in caplog.records)


def test_measured_r_replaces_slit_limited_header(monkeypatch, caplog):
    out = settle(_spec(monkeypatch, 5000., 1500., slit_width_arcsec=5., seeing_arcsec=0.8), _cfg(), 'X')
    assert abs(out.resolution / 5000. - 1) < 0.15
    assert out.meta['resolution_source'] == 'telluric' and out.meta['resolution_measured']
    assert out.meta['resolution_header'] == 1500.
    assert _warned(caplog, 'disagrees') and _warned(caplog, 'slit 5.00 arcsec, header seeing 0.80 arcsec')


def test_agreeing_header_is_kept(monkeypatch, caplog):
    out = settle(_spec(monkeypatch, 5000., 5000.), _cfg(), 'X')
    assert out.resolution == 5000. and out.meta['resolution_source'] == 'header'
    assert not out.meta.get('resolution_measured') and abs(out.meta['resolution_telluric'] / 5000. - 1) < 0.15
    assert not _warned(caplog, 'disagrees')



@pytest.mark.parametrize('true_r, header_r, meta, text', [
    (5000., 15000., {}, 'below the slit-limited header R'),  # the star cannot be worse than the slit
    (5000., 1500., dict(slit_width_arcsec=1., seeing_arcsec=0.9), 'above header R x max(1, slit 1.00'),
])
def test_unphysical_measured_r_is_rejected(monkeypatch, caplog, true_r, header_r, meta, text):
    out = settle(_spec(monkeypatch, true_r, header_r, **meta), _cfg(), 'X')
    assert out.resolution == header_r and out.meta['resolution_source'] == 'header'
    assert out.meta['resolution_unphysical'] and not out.meta.get('resolution_measured')
    assert abs(out.meta['resolution_telluric'] / true_r - 1) < 0.15
    assert _warned(caplog, text)


def test_estimated_r_sets_no_slit_bound(monkeypatch):
    spec = _spec(monkeypatch, 5000., 15000.)  # a pixel-spacing estimate can exceed the true R (oversampling)
    out = settle(replace(spec, meta={**spec.meta, 'resolution_source': 'estimated'}), _cfg(), 'X')
    assert out.meta['resolution_measured'] and abs(out.resolution / 5000. - 1) < 0.15

def test_config_resolution_wins(monkeypatch):
    spec = _spec(monkeypatch, 5000., 1500.)
    assert settle(spec, _cfg(2600.), 'X') is spec


def test_declared_corrected_is_not_measured(monkeypatch):
    spec = _spec(monkeypatch, 5000., 1500., telluric_corrected=True)
    assert settle(spec, _cfg(), 'X') is spec


def _slit(width, fwhm=None):
    return slit.SlitInputs(width_arcsec=width, fwhm_arcsec=fwhm, fwhm_source='trace' if fwhm else '')


def test_wide_slit_without_tellurics_warns_and_flags(caplog):
    spec = replace(TT._observed(), resolution=1500., meta={'resolution_source': 'header', 'seeing_arcsec': 0.8})
    out = check_seeing(spec, _slit(5., 0.8), 'X')
    assert out.meta['resolution_seeing_limited'] and out.resolution == 1500.
    assert _warned(caplog, 'probably the slit-limited')


def test_narrow_slit_or_telluric_r_not_flagged():
    spec = replace(TT._observed(), resolution=1500., meta={'resolution_source': 'header', 'seeing_arcsec': 1.5})
    assert not check_seeing(spec, _slit(0.9, 1.5), 'X').meta.get('resolution_seeing_limited')
    measured = replace(spec, meta={**spec.meta, 'seeing_arcsec': 0.8, 'resolution_telluric': 1500.})
    assert not check_seeing(measured, _slit(5., 0.8), 'X').meta.get('resolution_seeing_limited')


def test_assumed_seeing_is_not_evidence():
    spec = replace(TT._observed(), resolution=1500., meta={'resolution_source': 'header'})
    s = slit.SlitInputs(width_arcsec=5., fwhm_arcsec=0.8, fwhm_source='assumed (calibration.seeing_fwhm)')
    assert not check_seeing(spec, s, 'X').meta.get('resolution_seeing_limited')


def test_fibre_is_not_measured(monkeypatch):
    spec = _spec(monkeypatch, 5000., 1500., no_slit='fibre spectrum')
    assert settle(spec, _cfg(), 'X') is spec


def test_implausible_measured_r_is_ignored(monkeypatch, caplog):
    from rvfitter import io
    spec = _spec(monkeypatch, 5000., 1500.)
    monkeypatch.setattr(io, 'implausible_resolution', lambda r, meta: 'outside the documented range')
    monkeypatch.setattr(slit, 'instrument', lambda *a: type('Row', (), {'resolution_min': 1.})())
    out = settle(spec, _cfg(), 'X')
    assert out.resolution == 1500. and out.meta['resolution_unphysical'] and not out.meta.get('resolution_measured')
    assert _warned(caplog, 'keeping R = 1500')


def test_no_preset_r_uses_the_measured_one(monkeypatch):
    out = settle(replace(_spec(monkeypatch, 5000., 1500.), resolution=None), _cfg(), 'X')
    assert abs(out.resolution / 5000. - 1) < 0.15 and out.meta['resolution_source'] == 'telluric'


def _meta(**kw):
    return {'slit_width_arcsec': 5., 'pixscale_arcsec': 0.25, **kw}


def test_slit_prior_seeing_precedence():
    both = slit.inputs([Spectrum(np.arange(5000., 5010.), np.ones(10), np.ones(10), None,
                                 _meta(trace_fwhm_pix=4., seeing_arcsec=1.31, seeing_key='TEL IA FWHM'), 'f')])
    assert both.fwhm_arcsec == 1.0 and both.fwhm_source.startswith('trace')
    hdr = slit.inputs([Spectrum(np.arange(5000., 5010.), np.ones(10), np.ones(10), None,
                                _meta(seeing_arcsec=1.31, seeing_key='TEL IA FWHM'), 'f')])
    assert hdr.fwhm_source.startswith('header (TEL IA FWHM)')  # the Shack-Hartmann sensor measures at 0.65 µm
    assert hdr.fwhm_arcsec == pytest.approx(1.31 * (5004.5 / 6500.) ** -0.2) and '6500 to 5004 Å' in hdr.fwhm_source
    linobs = slit.inputs([Spectrum(np.arange(15995., 16005.), np.ones(10), np.ones(10), None,
                                   _meta(seeing_arcsec=1., seeing_key='TEL IA FWHMLINOBS'), 'f')])
    assert linobs.fwhm_arcsec == pytest.approx((15999.5 / 6500.) ** -0.2)
    dimm = slit.inputs([Spectrum(np.arange(15995., 16005.), np.ones(10), np.ones(10), None,
                                 _meta(seeing_arcsec=1., seeing_key='TEL AMBI FWHM × airmass^0.6'), 'f')])
    assert dimm.fwhm_arcsec == pytest.approx(3.2 ** -0.2, rel=1e-4) and 'λ^-0.2' in dimm.fwhm_source  # 0.5 µm → H
    none = slit.inputs([Spectrum(np.arange(5000., 5010.), np.ones(10), np.ones(10), None, _meta(), 'f')])
    assert none.fwhm_arcsec is None


def test_header_seeing_prefers_image_quality_over_dimm():
    from rvfitter.io import _header_seeing
    h = {'ESO TEL IA FWHM': 1.31, 'ESO TEL AMBI FWHM START': 0.9, 'ESO TEL AMBI FWHM END': 1.1}
    assert _header_seeing(h) == (1.31, 'TEL IA FWHM')
    assert _header_seeing({k: v for k, v in h.items() if 'IA' not in k}) == (pytest.approx(1.0), 'TEL AMBI FWHM')
    air = {'ESO TEL AIRM START': 1.4, 'ESO TEL AIRM END': 1.6}  # the zenith values go to the pointing
    assert _header_seeing({**h, **air}) == (pytest.approx(1.31 * 1.5 ** 0.6), 'TEL IA FWHM × airmass^0.6')
    assert _header_seeing({**h, **air, 'ESO TEL IA FWHMLINOBS': 1.7}) == (1.7, 'TEL IA FWHMLINOBS')  # measured there
    assert _header_seeing({'ESO TEL AMBI FWHM START': -1.}) == (None, '')


def test_slit_inputs_flags(caplog):
    from rvfitter.calibration import wavelength_correction as wcorr
    cfg = config.Config()

    def flags(**kw):
        info = {'zp_flags': 0}
        s = Spectrum(np.arange(5000., 5010.), np.ones(10), np.ones(10), None, _meta(**kw), 'f')
        wcorr._slit_inputs([s], [], cfg, 'X', info)
        return info['zp_flags']
    assert flags(trace_fwhm_pix=4.) == 0
    hdr = flags(seeing_arcsec=1.31, seeing_key='TEL IA FWHM')
    assert hdr & wcorr.ZP_FLAGS['seeing_header'] and not hdr & wcorr.ZP_FLAGS['seeing_assumed']
    assert flags() == wcorr.ZP_FLAGS['seeing_assumed']
