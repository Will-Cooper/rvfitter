"""
Wavelength zero-point measurement: measure the sky and telluric zero points of a spectrum (`measure`) and give the
star's absolute zero-point term (`star_sky_term`).

The atmosphere's lines are at rest in the observatory frame, so the shift they show in the star's own spectrum is an
error of its wavelengths, and it is removed (`_remove_shift`) when they fix it better than the slit does. A shift from a
sky spectrum or another file (`calibration.telluric_source`) is only measured, and counted as an error.
"""
import logging
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter

from .. import barycentric, broadening, io
from ..config import HEADER_PREFIX, REGIME_EDGES
from ..constants import C_KMS
from ..features import features
from ..numerics import rms
from ..templates import GridCoverageError
from ..types import Spectrum
from . import dar, sky_zeropoint, slit, telluric, telluric_zeropoint

__all__ = ['measure', 'star_sky_term', 'combine_epochs', 'setting_value', 'setting_kms', 'arc_kms',
           'valid_range', 'matching_object', 'ZP_KEYS',
           'ZP_FLAGS', 'zp_flag_names']

log = logging.getLogger(__name__)

STAR_RV_RANGE = (-400., 400.)  # [km/s] the star's velocity in the telluric fit
ZP_KEYS = ('zp_sky_kms', 'zp_sky_err', 'zp_sky_slope', 'zp_sky_model_spread', 'zp_tell_kms', 'zp_tell_err',
           'zp_applied_kms', 'zp_star_sky', 'zp_star_sky_err', 'zp_star_sky_n', 'zp_dar_s', 'zp_dar_s_err')

#: Bits of the ``zp_flags`` results column: what the wavelength zero-point step did, and why
ZP_FLAGS: dict[str, int] = {
    'sky_not_needed': 8,  # sky-if-needed: the offset is not significant or below the practical floor
    'sky_unsafe': 16,  # sky-if-needed: too few sky segments, or the regions rely on unmeasured parts of the curve
    'telluric_unavailable': 32,  # the telluric model is not built: telluric terms skipped
    'star_sky_unmeasured': 128,  # fewer than 2 telluric nodes with the sky measured in the same window: NaN
    'no_sky': 256,  # no sky spectrum: the sky zero point is not measured
    'star_sky_inconsistent': 512,  # the star − sky nodes disagree (χ² p ≤ 0.01): error Birge-inflated
    'zp_unconstrained': 1024,  # neither the star − sky constant nor the slit prior is available: not in the errors
    'slit_prior': 2048,  # sys_star_sky is the slit-centring prior (or a user value), not a measurement
    'dar_pa_unknown': 4096,  # no slit PA (raw header): the DAR factor s is fitted (star - sky) or marginalised (prior)
    'dar_unknown': 8192,  # no zenith distance or plate scale: the DAR across the slit is not modelled
    'sky_window_fallback': 16384,  # a region's own sky window failed: the sky curve is used there instead
    'seeing_assumed': 32768,  # no trace FWHM: the slit prior uses calibration.seeing_fwhm
    'frame_shift_unknown': 8388608,  # corrected wavelengths, by an unknown velocity: sky and tellurics not measured
    'wave_rms_assumed': 131072,  # no arc RMS in the file: calibration.wave_rms_kms or the instrument-typical value
    'frame_unknown': 262144,  # velocity_frame.correction auto could not tell the input frame: nothing applied
    'seeing_header': 4194304,  # no trace FWHM: the slit prior uses the header's seeing (TEL IA FWHM or TEL AMBI FWHM)
    'telluric_unmeasured': 16777216,  # tried, but no usable telluric line: sys_wavezp has the star anywhere in the slit
    'wavezp_arc_only': 524288,  # neither the sky nor the tellurics can be measured: sys_wavezp is only the arc RMS
    'template_windows_none': 1048576,  # no window usable at all three templates: sys_template is NaN
    'template_neighbour_failed': 2097152,  # a Teff neighbour of the best template could not be fitted: sys_template NaN
    'total_err_undefined': 65536,  # a term of rv_total_err is NaN (unknown), so the total is NaN (results.to_table)
}

def zp_flag_names(flags: int) -> list[str]:
    """Names of the bits set in a ``zp_flags`` value"""
    return [k for k, b in ZP_FLAGS.items() if int(flags) & b]


def arc_kms(spec: Spectrum) -> float:
    """
    The arc-solution RMS as a velocity [km/s]: ``meta['wave_rms']`` (Å, at the median wavelength), else the assumed
    ``meta['wave_rms_kms']`` (`_assume_arc`); NaN if unknown
    """
    r = spec.meta.get('wave_rms')
    if r is not None and np.isfinite(r):
        return float(C_KMS * r / np.median(spec.wave))
    return float(spec.meta.get('wave_rms_kms') or float('nan'))

def _assume_arc(spec: Spectrum, cfg: Any, name: str, info: dict) -> Spectrum:
    """
    A file with no arc RMS gets ``calibration.wave_rms_kms``, else the instrument-typical value of
    ``data/instruments.csv`` (WARNING naming value and source, zp flag wave_rms_assumed); neither: unchanged (NaN)
    """
    r = spec.meta.get('wave_rms')
    if r is not None and np.isfinite(r):
        return spec
    if cfg.calibration.wave_rms_kms is not None:
        value, source = float(cfg.calibration.wave_rms_kms), 'calibration.wave_rms_kms'
    else:
        row = slit.instrument(spec.meta.get('pypeit_spec'), *spec.meta.get('instrument_names', ()))
        if row is None or row.wave_rms_kms is None:
            return spec
        value, source = row.wave_rms_kms, f'data/instruments.csv[{row.key}]: {row.wave_rms_source}'
    info['zp_flags'] |= ZP_FLAGS['wave_rms_assumed']
    log.info('%s: the file records no arc RMS: assuming a wavelength-calibration accuracy of %.2f km/s (%s)',
                name, value, source)
    return replace(spec, meta={**spec.meta, 'wave_rms_kms': value, 'wave_rms_source': source})


def _warn_unapplied(name: str, what: str, zp_kms: float, zp_err: float, span: tuple[float, float]) -> None:
    """WARNING for a measured zero point beyond 3σ: rvfitter leaves it in the wavelengths and counts it as an error"""
    if abs(zp_kms) > 3. * zp_err:
        log.warning('%s: the %s say the wavelength solution is offset by %+.1f ± %.1f km/s (%.0f-%.0f Å); that is '
                    'not removed, so sys_wavezp includes it (correct it in the reduction)',
                    name, what, zp_kms, zp_err, *span)


def _read_source(path: str, cfg: Any, resolution: float, hdu: int | None = None) -> Spectrum:
    """Read a calibration file the user named (sky_source, telluric_source) at the science spectrum's
    ``resolution`` (same exposure: no second header lookup or estimate); a failure raises"""
    spec = io.read_spectrum(path, medium=cfg.input.medium, medium_method=cfg.input.medium_method, hdu=hdu,
                            resolution=resolution)
    return barycentric.settle_shift(spec, 'auto', cfg.velocity_frame.frame, cfg.velocity_frame.overrides, path)


def _shift_known(spec: Spectrum, what: str, name: str, info: dict) -> bool:
    """Whether `spec` can be taken back to the observatory frame, where `what` is at rest (else WARNING and flag)"""
    why = barycentric.unknown_shift(spec.meta)
    if why:
        info['zp_flags'] |= ZP_FLAGS['frame_shift_unknown']
        log.warning('%s: the %s zero point is not measured, because %s; give it in velocity_frame.overrides', name,
                    what, why)
    return not why


def _object_tables(spec: Spectrum, cfg: Any) -> list[tuple[int, Spectrum]]:
    """Every object table of a multi-object PypeIt file (hdu, spectrum), the one read first included"""
    path = io.split_source(spec.source)[0]
    if int(spec.meta.get('n_objects', 1) or 1) < 2 or not path.is_file():
        return [(spec.meta.get('hdu', -1), spec)]
    with fits.open(path) as hdul:
        tables = [i for i in range(1, len(hdul)) if getattr(hdul[i], 'columns', None) is not None
                  and ('OPT_WAVE' in hdul[i].columns.names or 'BOX_WAVE' in hdul[i].columns.names)]
    out = []
    for k in tables:
        if k == spec.meta.get('hdu'):
            out.append((k, spec))
            continue
        try:
            out.append((k, _read_source(str(path), cfg, spec.resolution, hdu=k)))
        except (ValueError, KeyError) as exc:  # not an object table
            log.debug('object table %d of %s unreadable: %s', k, path, exc)
    return out


def valid_range(cfg: Any, name: str, *spectra: Spectrum | None) -> tuple[float, float] | None:
    """``calibration.wave_valid_range`` if set, else the arc-line range found next to a PypeIt file (INFO-logged)"""
    if cfg.calibration.wave_valid_range:
        return cfg.calibration.wave_valid_range
    for s in spectra:
        arc = s.meta.get('arc_range') if s is not None else None
        if arc:
            log.info('%s: calibration.wave_valid_range not set; using the arc-line range %.0f-%.0f Å of %s', name,
                     arc[0], arc[1], s.meta.get('arc_file', 'wvcalib'))
            return (float(arc[0]), float(arc[1]))
    return None


def _measure_sky(src: Spectrum, cfg: Any, name: str, fallback: Spectrum | None = None):
    """
    The sky zero point of `src`; for a multi-object PypeIt file, every object's sky is measured (the same slit and
    wavelength solution) and the best measured (most usable segments, then the smallest node errors) is used
    """
    kw = dict(seg_width=cfg.calibration.sky_segment_width, valid_range=valid_range(cfg, name, src, fallback))
    tables = [(h, s) for h, s in _object_tables(src, cfg) if s.sky is not None]
    if len(tables) < 2:
        zp = sky_zeropoint.measure(src, **kw)
        if zp is not None:
            zp.source_hdu = src.meta.get('hdu')
            zp.source_spectrum = src
        return zp
    found = []
    for h, s in tables:
        z = sky_zeropoint.measure(s, **kw)
        if z is not None:
            z.source_hdu = h
            z.source_spectrum = s
            found.append(z)
    if not found:
        return None
    best = max(found, key=lambda z: (z.n_used, -float(np.mean(z.node_err))))
    log.info('%s: sky zero point from the sky of HDU %s of %s (%s)', name, best.source_hdu, Path(str(src.source)).name,
             '; '.join(f'HDU {z.source_hdu}: {z.n_used} segments, mean node error {np.mean(z.node_err):.1f} km/s'
                       for z in found))
    return best


def _highpass(f: np.ndarray) -> np.ndarray:
    """Stellar features only: flux calibration and slopes divided out"""
    g = np.where(np.isfinite(f), f, np.nanmedian(f))
    return g / np.maximum(median_filter(g, size=51, mode='nearest'), 1e-30) - 1.


def matching_object(path: str, raw: Spectrum, cfg: Any, name: str, what: str = 'telluric_source') -> Spectrum:
    """
    The object of a calibration file whose flux best matches the input (a PypeIt spec1d holds one table per
    object in the slit, and the highest-S/N one is not necessarily the input's target)
    """
    first = _read_source(path, cfg, raw.resolution)
    found = _object_tables(first, cfg)
    if len(found) == 1:
        return first
    ref = _highpass(raw.flux)
    tell = np.zeros(len(raw.wave), dtype=bool)
    for f in features():
        if f.kind == 'telluric':
            tell |= (raw.wave > f.wmin) & (raw.wave < f.wmax)

    def score(s: Spectrum) -> float:
        """Correlation of the high-passed fluxes outside the telluric bands, less |ln| of the flux-level ratio"""
        f = np.interp(raw.wave, s.wave, s.flux, left=np.nan, right=np.nan)
        ok = np.isfinite(f) & np.isfinite(raw.flux) & ~tell
        if ok.sum() < 10:
            return -np.inf
        corr = float(np.corrcoef(_highpass(f)[ok], ref[ok])[0, 1])
        ratio = np.nanmedian(f[ok]) / np.nanmedian(raw.flux[ok])
        return corr - (abs(float(np.log(ratio))) if ratio > 0 else np.inf)

    scores = [score(s) for _, s in found]
    k = int(np.argmax(scores))
    log.info('%s: calibration.%s %s: object HDU %d matches the input best (score %.3f: high-pass '
             'correlation − |ln flux ratio|; others %s)', name, what, path, found[k][0], scores[k],
             ', '.join(f'{h}: {c:.3f}' for (h, _), c in zip(found, scores, strict=True) if h != found[k][0]))
    return found[k][1]


def _telluric_zeropoint(src: Spectrum, cfg: Any, name: str):
    """
    The star's telluric zero point; the star is modelled with the template nearest the priors when available, and
    each node's error includes the spread over the neighbouring templates (± one Teff grid step). Where the lines are
    resolved they stand out by themselves: the star is taken as smooth, so the shift depends on no model.
    """
    from ..methods._common import range_resolved
    from ..methods.telluric_ref import neighbour_templates, prior_template
    width = cfg.calibration.telluric_segment_width
    teff = cfg.templates.teff_prior
    resolution = cfg.input.resolution or src.resolution
    template, alts = None, []
    if cfg.calibration.telluric_template and not (resolution and range_resolved(*STAR_RV_RANGE, resolution)):
        if resolution is None:  # a first pass without the template measures R from the telluric lines
            first = telluric_zeropoint.measure(src, seg_width=width, teff=teff)
            resolution = first.resolution if first is not None else None
        if resolution is not None:
            wr = (float(src.wave[0]), float(src.wave[-1]))
            try:
                template = prior_template(cfg, resolution, wr)
                alts = neighbour_templates(cfg, resolution, wr)
            except GridCoverageError:  # the prior is beyond the grid: never silently a smooth star
                raise
            except ValueError as exc:  # no template covers the spectrum: a smooth stellar continuum
                log.warning('%s: no template for the telluric zero point (%s); assuming a smooth star', name, exc)
    return telluric_zeropoint.measure(src, resolution=resolution, template=template, seg_width=width, teff=teff,
                                      spread_templates=alts)


def _check_sky_source(raw: Spectrum, other: Spectrum, name: str, path: str) -> None:
    """Warn if a calibration file does not look like it shares the input's wavelength solution"""
    lo, hi = max(raw.wmin, other.wmin), min(raw.wmax, other.wmax)
    overlap = max(0., hi - lo) / (raw.wmax - raw.wmin)
    ratio = len(other.wave) / max(len(raw.wave), 1)
    if overlap < 0.9 or not 0.67 < ratio < 1.5:
        log.warning('%s: calibration.sky_source %s covers %.0f per cent of the input range with %d pixels against %d; '
                    'it should share the input\'s wavelength solution (e.g. the spec1d of a coadd)', name, path,
                    100 * overlap, len(other.wave), len(raw.wave))


def _telluric_corrected(raw: Spectrum, cfg: Any, name: str) -> bool | None:
    """
    Whether the input is telluric-corrected: ``input.telluric_corrected`` when set (it wins, with a WARNING if the
    reader says otherwise), else the reader's or header's ``meta['telluric_corrected']``, else None (unknown)
    """
    reader, explicit = raw.meta.get('telluric_corrected'), cfg.input.telluric_corrected
    if explicit is not None:
        if reader is not None and reader != explicit:
            log.warning('%s: input.telluric_corrected = %s contradicts the reader (%s): using the setting', name,
                        explicit, reader)
        log.info('%s: telluric-corrected = %s, from input.telluric_corrected', name, explicit)
        return explicit
    if reader is not None:
        log.info('%s: telluric-corrected = %s, from the reader or header', name, reader)
    return reader

def measure(raw: Spectrum, spec: Spectrum, cfg: Any, name: str = '') -> tuple[Spectrum, dict]:
    """
    Measure the wavelength zero point of one spectrum, and remove the shift its own telluric lines show

    ``raw`` is the spectrum as read, ``spec`` as it will be measured (e.g. barycentric-corrected). The sky is
    measured when a sky spectrum exists (in the file, else ``calibration.sky_source``), the star's telluric zero
    point when ``calibration.telluric_source`` is given or, with no sky, when the input is known to be uncorrected
    (``input.telluric_corrected`` or the reader's ``meta['telluric_corrected']`` False), and the star − sky constant
    when both curves exist. Returns the spectrum
    (with meta['sky_zeropoint'], ['telluric_zeropoint'] and ['star_minus_sky'] when measured, and its wavelengths
    corrected when its own telluric lines fix their shift: `_remove_shift`) and {'zp_flags', 'star_sky', 'slit',
    'dar', *ZP_KEYS}.
    """
    cal = cfg.calibration
    nan = float('nan')
    info: dict[str, Any] = {'zp_flags': 0, 'star_sky': {}, 'slit': None, **dict.fromkeys(ZP_KEYS, nan)}
    spec = _assume_arc(spec, cfg, name, info)
    # sky: the shape of the wavelength solution
    zp = None
    src = raw if raw.sky is not None else None
    if src is None and cal.sky_source:
        other = _read_source(cal.sky_source, cfg, raw.resolution)
        if other.sky is None:
            log.warning('%s: calibration.sky_source %s has no sky spectrum', name, cal.sky_source)
        else:
            _check_sky_source(raw, other, name, cal.sky_source)
            src = other
    if src is not None:
        zp = _measure_sky(src, cfg, name, raw) if _shift_known(src, 'sky', name, info) else None
    else:
        info['zp_flags'] |= ZP_FLAGS['no_sky']
        log.info('%s: no sky spectrum: the sky zero point is not measured', name)
    if zp is not None:
        info.update(zp_sky_kms=zp.zp_kms, zp_sky_err=zp.zp_err, zp_sky_slope=zp.slope,
                    zp_sky_model_spread=zp.model_spread)
        spec = replace(spec, meta={**spec.meta, 'sky_zeropoint': {**zp.as_dict(), 'source_hdu': zp.source_hdu}})
    # telluric (the star's own zero point): from telluric_source; else, with no sky spectrum, from the input itself when
    # its reader or header says it is not telluric-corrected (a corrected input has the bands divided out)
    tzp, tsrc = None, None
    source = cal.telluric_source
    if not source and src is None:
        corrected = _telluric_corrected(raw, cfg, name)
        if corrected is False:
            tsrc = raw
        else:
            info['zp_flags'] |= ZP_FLAGS['wavezp_arc_only']
            log.info('%s: no sky spectrum, no calibration.telluric_source, and the input is %s: the tellurics '
                        'cannot be checked, so sys_wavezp is the arc RMS, a lower bound', name,
                        'telluric-corrected' if corrected else 'not known to be uncorrected')
    if source or tsrc is not None:
        if not telluric.available():
            tsrc = None
            info['zp_flags'] |= ZP_FLAGS['telluric_unavailable']
            if zp is None:
                info['zp_flags'] |= ZP_FLAGS['wavezp_arc_only']
            log.warning('%s: telluric zero point skipped: %s', name, telluric.unavailable_message())
        else:
            if source:
                tsrc = matching_object(source, raw, cfg, name)
                _check_sky_source(raw, tsrc, name, source)
            if _shift_known(tsrc, 'telluric', name, info):
                tzp = _telluric_zeropoint(tsrc, cfg, name)
                if tzp is None and zp is None:
                    spec = _star_anywhere_in_slit(spec, cfg, name, info)
            elif zp is None:
                info['zp_flags'] |= ZP_FLAGS['wavezp_arc_only']
    # inputs of the slit-centring prior and of the DAR (always reported when available): the target's own spec1d
    # table first (the telluric match, else the sky_source object matching the input), then the input
    cands = [tsrc, raw]
    if tsrc is None and cal.sky_source and not raw.meta.get('trace_fwhm_pix'):
        cands.insert(0, matching_object(cal.sky_source, raw, cfg, name, what='sky_source'))
    if raw.meta.get('no_slit'):  # e.g. an IFU cube: no slit centring, no DAR across a slit, no star - sky offset
        info['slit'] = info['dar'] = None
        log.info('%s: %s: no slit inputs, DAR across the slit or star - sky offset', name, raw.meta['no_slit'])
    else:
        meta, heads = _raw_headers(raw, tsrc, cfg, name)
        info['slit'] = _slit_inputs(cands, heads, cfg, name, info)
        info['dar'] = _dar_geometry(meta, heads, name, info)
    if tzp is not None:
        info.update(zp_tell_kms=tzp.zp_kms, zp_tell_err=tzp.zp_err)
        spec = replace(spec, meta={**spec.meta, 'telluric_zeropoint': tzp.as_dict()})
        if zp is not None and info['dar'] is not None:
            ss = _star_minus_sky(tzp, zp, info, tsrc, cfg, name)
            info.update(zp_star_sky=ss['zp_star_sky'], zp_star_sky_err=ss['zp_star_sky_err'],
                        zp_star_sky_n=ss['n_nodes'], zp_dar_s=ss['s'], zp_dar_s_err=ss['s_err'], star_sky=ss)
            if not np.isfinite(ss['zp_star_sky']):
                info['zp_flags'] |= ZP_FLAGS['star_sky_unmeasured']
            elif not ss['consistent']:
                info['zp_flags'] |= ZP_FLAGS['star_sky_inconsistent']
            spec = replace(spec, meta={**spec.meta, 'star_minus_sky': ss})
    if zp is not None:
        _warn_unapplied(name, 'OH sky lines', zp.zp_kms, zp.zp_err, zp.main_span)
    if tzp is not None and not source and src is None:  # from this spectrum itself, which has no sky
        spec = _with_absorption(_remove_shift(spec, tzp, name, info), tzp)
    elif tzp is not None:
        _warn_unapplied(name, 'telluric lines', tzp.zp_kms, tzp.zp_err, (tzp.node_wave.min(), tzp.node_wave.max()))
    if np.isfinite(info['zp_star_sky']) and _star_sky_done(spec, cfg, name, info):
        spec = replace(spec, meta={**spec.meta, 'star_sky_applied': True})  # only the sky's shift is left
    elif np.isfinite(info['zp_star_sky']):
        log.info('%s: the measured star - sky offset %+.1f ± %.1f km/s (%d nodes) is not applied: it is part of '
                 "the star's telluric shift, an error in sys_wavezp", name, info['zp_star_sky'],
                 info['zp_star_sky_err'], info['zp_star_sky_n'])
    return spec, info


def _slit_kms(resolution: float) -> float:
    """Standard deviation [km/s] of the shift of a star anywhere in a slit of one resolution element"""
    return float(C_KMS / resolution / np.sqrt(12.))


def _remove_shift(spec: Spectrum, tzp: telluric_zeropoint.TelluricZeroPoint, name: str, info: dict) -> Spectrum:
    """
    ``spec`` with the shift of the star's own telluric lines (`tzp`, one velocity) taken out of its wavelengths

    Only where the lines are resolved (`config.REGIME_EDGES`: at R 2602 the star's own lines among them move the shift
    by +3 to +4 km/s), and what the bands leave uncertain (the error and the scatter of the bands, which is large for a
    distorted wavelength solution) is less than the slit allows without them (`_slit_kms`). What is left
    of the curve stays in ``meta['telluric_zeropoint']``: `systematics.wavelength_zero_point` takes the error from it.
    """
    v = tzp.zp_kms
    left = float(np.hypot(tzp.zp_err, rms(tzp.node_dv - v)))
    if tzp.resolution < REGIME_EDGES[0]:
        _warn_unapplied(name, 'telluric lines', v, tzp.zp_err, (tzp.node_wave.min(), tzp.node_wave.max()))
        return spec
    if not left < _slit_kms(tzp.resolution):
        log.warning('%s: the telluric lines show a shift of the wavelengths of %+.1f km/s but do not fix it (%d '
                    'band(s), uncertain by %.1f km/s): it is not removed, and is part of the error', name, v,
                    len(tzp.node_dv), left)
        return spec
    info['zp_applied_kms'] = v
    log.info('%s: the telluric lines are at %+.2f ± %.2f km/s: the wavelengths are corrected for it', name, v, left)
    curve = {**spec.meta['telluric_zeropoint'], 'zp_tell_kms': 0., 'node_dv': tzp.node_dv - v}
    return replace(spec, wave=spec.wave / broadening.doppler_factor(v),
                   meta={**spec.meta, 'telluric_zeropoint': curve, 'zp_applied_kms': v})


def _with_absorption(spec: Spectrum, tzp: telluric_zeropoint.TelluricZeroPoint) -> Spectrum:
    """``spec`` with the absorption its telluric lines show (``meta['telluric_absorption']``), at its wavelengths"""
    dry, h2o = tzp.scalings()
    factor = float(telluric_zeropoint.frame_factor(spec.meta) * broadening.doppler_factor(
        tzp.zp_kms - spec.meta.get('zp_applied_kms', 0.)))
    return replace(spec, meta={**spec.meta, 'telluric_absorption': dict(dry=dry, h2o=h2o, resolution=tzp.resolution,
                                                                      factor=factor)})


def _star_anywhere_in_slit(spec: Spectrum, cfg: Any, name: str, info: dict) -> Spectrum:
    """
    The tellurics were tried and do not give the star's shift: ``meta['star_in_slit_kms']`` is the shift's standard
    deviation for a star anywhere in the slit, whose width is one resolution element: c/(R √12) (WARNING, zp flag
    telluric_unmeasured). Without a slit or a known R there is no such bound: the arc RMS alone (wavezp_arc_only)
    """
    resolution = cfg.input.resolution or spec.resolution
    if spec.meta.get('no_slit') or cfg.calibration.zero_point_known or not resolution:
        info['zp_flags'] |= ZP_FLAGS['wavezp_arc_only']
        log.warning('%s: the telluric lines do not give the shift of the wavelengths; sys_wavezp is the arc RMS, a '
                    'lower bound', name)
        return spec
    kms = _slit_kms(resolution)
    info['zp_flags'] |= ZP_FLAGS['telluric_unmeasured']
    log.warning('%s: the telluric lines do not give the shift of the wavelengths, so sys_wavezp allows for a star '
                'anywhere in the slit: %.1f km/s', name, kms)
    return replace(spec, meta={**spec.meta, 'star_in_slit_kms': kms})


def setting_value(value: Any, spec: Spectrum) -> Any:
    """A calibration setting's value for one spectrum: itself, or for 'header:KEY' its header card KEY"""
    if isinstance(value, str) and value.startswith(HEADER_PREFIX):
        return io.header_value(spec, value.removeprefix(HEADER_PREFIX).strip().upper())
    return value


def setting_kms(value: Any, spec: Spectrum, setting: str) -> float:
    """`setting_value` as a velocity >= 0 [km/s]; anything else raises naming the file, setting and value"""
    v = setting_value(value, spec)
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.number)) or not np.isfinite(v) or v < 0:
        raise ValueError(f'{spec.source or "the spectrum"}: {setting} = {value!r} gives {v!r}, not a velocity >= 0 '
                         '[km/s]')
    return float(v)


def _star_sky_done(spec: Spectrum, cfg: Any, name: str, info: dict) -> bool:
    """Whether ``calibration.star_sky_applied`` says the reduction already applied the star − sky offset (logged)"""
    setting = cfg.calibration.star_sky_applied
    done = setting_value(setting, spec)
    if not isinstance(done, (bool, np.bool_)):
        raise ValueError(f'{spec.source or "the spectrum"}: calibration.star_sky_applied = {setting!r} gives '
                         f'{done!r}, not true or false')
    if done:
        log.info('%s: the star - sky offset was already applied in the reduction (calibration.star_sky_applied = '
                 '%r): the measured constant %+.1f ± %.1f km/s (%d nodes) is a check, not applied again; the slit '
                 'term is calibration.slit_prior', name, setting, info['zp_star_sky'], info['zp_star_sky_err'],
                 info['zp_star_sky_n'])
    return bool(done)


def _raw_headers(raw: Spectrum, tsrc: Spectrum | None, cfg: Any, name: str) -> tuple[dict, list[dict]]:
    """
    The input's meta, with the items it lacks (a tellcorr file has almost none) from the telluric source (the
    target's own spec1d table), and the raw headers of its frames (`io.raw_headers`)
    """
    # an item the input lacks is None or an empty list (io's `raw_files`); `v != []` would compare numpy values
    # elementwise and raise
    meta = {**(tsrc.meta if tsrc is not None else {}),
            **{k: v for k, v in raw.meta.items() if v is not None and not (isinstance(v, list) and not v)}}
    meta.setdefault('object', name)
    return meta, io.raw_headers(meta, cfg.input.raw_header, cfg.input.raw_header_dir)


def _slit_inputs(cands: Sequence[Spectrum | None], heads: Sequence[dict], cfg: Any, name: str,
                 info: dict) -> slit.SlitInputs:
    """
    `slit.inputs` from the candidate spectra, then the raw headers; with a slit width but no trace FWHM the seeing
    is the header's seeing (zp flag seeing_header), else ``calibration.seeing_fwhm`` (WARNING, zp flag seeing_assumed)
    """
    inp = slit.inputs(cands, [{**io._slit_meta(h), 'source': h['RVF_FILE']} for h in heads])
    if inp.fwhm_source.startswith('header'):
        info['zp_flags'] |= ZP_FLAGS['seeing_header']
    if inp.fwhm_arcsec is None and inp.width_arcsec is not None:
        inp.fwhm_arcsec, inp.fwhm_source = float(cfg.calibration.seeing_fwhm), 'assumed (calibration.seeing_fwhm)'
        info['zp_flags'] |= ZP_FLAGS['seeing_assumed']
        log.warning('%s: no trace FWHM: the slit-centring prior assumes a seeing FWHM of %.2f arcsec '
                    '(calibration.seeing_fwhm)', name, inp.fwhm_arcsec)
    return inp


def _dar_geometry(meta: dict, heads: list[dict], name: str, info: dict) -> dict:
    """The DAR geometry (`dar.geometry`) from the raw headers of the input's frames"""
    geo = dar.geometry(heads, {**meta, 'object': name})
    if not geo['pa_known']:
        info['zp_flags'] |= ZP_FLAGS['dar_pa_unknown']
    if not np.isfinite(geo['zenith_deg']) or not info['slit'].has_velocity_scale:
        info['zp_flags'] |= ZP_FLAGS['dar_unknown']
        log.info('%s: the DAR across the slit cannot be modelled (no zenith distance, or no plate scale or slit '
                    'resolution): it is left out of the star - sky fit and the slit prior', name)
    elif geo['pa_known']:
        log.info('%s: DAR across the slit: s = %+.3f ± %.3f (slit PA %.1f deg east of north, parallactic angle '
                 '%.1f-%.1f deg, zenith distance %.1f deg; %s)', name, geo['s'], geo['s_err'],
                 geo['pa_disp_deg'][0] + 90., min(min(q) for q in geo['q_deg']), max(max(q) for q in geo['q_deg']),
                 geo['zenith_deg'], geo['source'])
    else:
        log.info('%s: the slit PA is unknown (no raw header: set input.raw_header or input.raw_header_dir): the '
                    'DAR factor s is fitted with a uniform prior in [-1, 1] (star - sky) or marginalised over it '
                    '(slit prior)', name)
    return geo


def _dar_nodes(info: dict, lam: np.ndarray) -> np.ndarray | None:
    """
    D(λ) [km/s per unit s] at observatory-frame `lam` relative to info['dar_ref'] (the star − sky fit's reference;
    without it the mean of `lam`, for the prior, which only uses D − mean D); None if unknown
    """
    if info['zp_flags'] & ZP_FLAGS['dar_unknown']:
        return None
    return dar.dar_kms(info['dar'], info['slit'], lam, info.get('dar_ref', float(np.mean(lam))))


def _star_minus_sky(tzp: Any, zp: Any, info: dict, tsrc: Spectrum, cfg: Any, name: str) -> dict:
    """
    The star − sky fit a + s·D(λ) on the telluric nodes, the sky measured directly in each node's window. The
    telluric fit is repeated with the other template families (`_family_templates`), and the standard deviation of
    a over the families (`err_family`) is added in quadrature to its error.
    """
    info['dar_ref'] = float(np.mean(tzp.node_wave))
    geo = info['dar']
    s_prior = (geo['s'], geo['s_err']) if geo['pa_known'] else None

    def fit(t: Any) -> dict:
        windows = sky_zeropoint.measure_windows(zp.source_spectrum, telluric_zeropoint.node_windows(t), zp.fwhm)
        return telluric_zeropoint.star_minus_sky_direct(t, windows, _dar_nodes(info, t.node_wave), s_prior)

    ss = fit(tzp)
    ss['dar_ref'] = info['dar_ref']
    if not np.isfinite(ss['zp_star_sky']):
        return ss
    family = {tzp.template or 'smooth star': ss['zp_star_sky']}
    for label, template in _family_templates(tsrc, cfg, name, tzp):
        alt = telluric_zeropoint.measure(tsrc, resolution=tzp.resolution, template=template,
                                         teff=cfg.templates.teff_prior,
                                         seg_width=cfg.calibration.telluric_segment_width)
        family[label] = fit(alt)['zp_star_sky'] if alt is not None else float('nan')
    vals = [v for v in family.values() if np.isfinite(v)]
    spread = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.
    log.info('%s: star - sky constant over the telluric-fit template families: %s; spread %.1f km/s added in '
             'quadrature to its error', name, ', '.join(f'{k} {v:+.1f}' for k, v in family.items()), spread)
    ss.update(family=family, err_family=spread, err_fit=ss['zp_star_sky_err'],
              zp_star_sky_err=float(np.hypot(ss['zp_star_sky_err'], spread)))
    return ss


def _family_templates(tsrc: Spectrum, cfg: Any, name: str, tzp: Any) -> list[tuple[str, Any]]:
    """
    The other star models of the telluric fit: a smooth star, and the prior template of every other configured grid
    (templates.grid, e.g. SAND next to BT-Settl); a grid with no template for the spectrum is skipped (INFO), one
    more than a grid step from the priors raises GridCoverageError
    """
    import copy

    from ..methods.guidance import grid_names
    from ..methods.telluric_ref import prior_template
    out: list[tuple[str, Any]] = [('smooth star', None)] if tzp.template is not None else []
    if not cfg.calibration.telluric_template or not np.isfinite(tzp.resolution):
        return out
    wr = (float(tsrc.wave[0]), float(tsrc.wave[-1]))
    for grid in grid_names(cfg.templates)[1:]:
        alt = copy.deepcopy(cfg)
        alt.templates.grid = grid
        if not isinstance(alt.templates.local_dir, dict):
            alt.templates.local_dir, alt.templates.medium = None, None  # that directory was the first grid's
        try:
            t = prior_template(alt, tzp.resolution, wr)
        except GridCoverageError:
            raise
        except ValueError as exc:
            log.info('%s: grid %s gives no telluric-fit template (%s)', name, grid, exc)
            continue
        out.append((t.label, t))
    return out


def star_sky_term(info: dict, spec: Spectrum, waves: np.ndarray | None, cfg: Any, name: str) -> dict[str, Any]:
    """
    The star's absolute zero-point term (``sys_star_sky``) of one epoch

    None (0) for a spectrum without a slit (``meta['no_slit']``, e.g. an IFU cube extraction), when the star's own
    telluric lines gave the shift that was removed (they share its place in the slit; only the DAR term is left), with
    ``calibration.zero_point_known`` or with slit_prior 'none' (warned); otherwise the
    slit-centring prior (``calibration.slit_prior``: a number [km/s], or 'auto' for `slit.prior_kms` at the
    measurements' wavelengths, with the assumed ``calibration.seeing_fwhm`` when the trace FWHM is unknown). The
    'auto' prior gains the DAR term in quadrature: the RMS over those wavelengths of s·(D − mean D) (the constant
    part is inside the position prior), with s² + σ_s² for a known slit PA and ⟨s²⟩ = 1/2 (s is the sine of an
    angle, here unknown) otherwise. When it cannot be computed (no slit width) a WARNING says the absolute zero
    point is unconstrained (NaN, flag zp_unconstrained, so rv_total_err is NaN). The computed prior is always
    reported (``prior``) when its inputs exist.
    """
    choice = cfg.calibration.slit_prior
    nan = float('nan')
    inp = info.get('slit')
    lam = waves if waves is not None and len(waves) else np.array([float(np.median(spec.wave))])
    lam = lam / float(telluric_zeropoint.frame_factor(spec.meta))  # the slit offset is in the observatory frame
    prior = slit.prior_kms(inp, lam) if inp is not None else nan
    out = dict(value=nan, term='', prior=prior, dar=nan, flags=0, slit=inp.as_dict() if inp is not None else None)
    if np.isfinite(prior):
        log.info('%s: slit-centring prior %.1f km/s (slit %.2f arcsec from %s; seeing FWHM %.2f arcsec from %s; '
                 'σ_x = %.3f arcsec; %s)', name, prior, inp.width_arcsec, inp.width_source, inp.fwhm_arcsec,
                 inp.fwhm_source, inp.sigma_arcsec, inp.scale_text)
    dar_d = _dar_nodes(info, lam) if info.get('dar') is not None else None
    if dar_d is not None:  # the DAR's share of the term (see dar.py and the docstring)
        dc = dar_d - np.mean(dar_d)
        if info['dar']['pa_known']:
            out['dar'] = float(np.hypot(info['dar']['s'], info['dar']['s_err']) * np.sqrt(np.mean(dc * dc)))
        else:
            out['dar'] = float(np.sqrt(np.mean(dc * dc) / 2.))  # s = sin(angle), the angle unknown: <s²> = 1/2
    if spec.meta.get('no_slit'):
        out.update(value=0., term=f"none: {spec.meta['no_slit']} (no slit)")
        log.info('%s: %s: no slit, so no slit-centring term', name, spec.meta['no_slit'])
    elif 'zp_applied_kms' in spec.meta:
        out.update(value=out['dar'] if np.isfinite(out['dar']) else 0.,
                   term="DAR (the star's telluric lines give the rest)")
    elif cfg.calibration.zero_point_known:
        out.update(value=0., term='none: calibration.zero_point_known')
        log.info('%s: calibration.zero_point_known: no slit-centring term', name)
    elif choice not in ('auto', 'none'):  # a number or 'header:KEY'
        out.update(value=setting_kms(choice, spec, 'calibration.slit_prior'),
                   term=f'slit prior (calibration.slit_prior = {choice})', flags=ZP_FLAGS['slit_prior'])
    elif str(choice) == 'none':
        out.update(value=0., term='none: calibration.slit_prior = "none"', flags=ZP_FLAGS['zp_unconstrained'])
        log.warning('%s: calibration.slit_prior = "none": the absolute wavelength zero point (slit centring) is '
                    'unconstrained and not in the errors', name)
    elif np.isfinite(prior):
        # an unmodelled DAR (dar_unknown, warned) is left out of the prior, not NaN
        out.update(value=float(np.hypot(prior, out['dar'] if np.isfinite(out['dar']) else 0.)),
                   term='slit prior ⊕ DAR',
                   flags=ZP_FLAGS['slit_prior'])
    else:
        if inp is None:
            why = 'no slit information'
        elif inp.missing:
            why = 'missing ' + '; '.join(inp.missing)
        else:  # W and F are known (an overfilled slit still has a finite prior), so the wavelengths are at fault
            why = 'no finite wavelength to evaluate it at'
        out.update(term=f'unconstrained ({why})', flags=ZP_FLAGS['zp_unconstrained'])
        log.info('%s: the absolute wavelength zero point is unconstrained: the slit-centring prior cannot '
                    'be computed (%s); sys_star_sky, and so rv_total_err, is '
                    'NaN. Set calibration.slit_prior [km/s], or calibration.zero_point_known = true for fibre/IFU '
                    'data', name, why)
    log.info('%s: sys_star_sky = %.1f km/s (%s; DAR share %.1f km/s)', name, out['value'], out['term'],
             out['dar'])
    return out


def combine_epochs(zp_epochs: list[dict]) -> dict[str, Any]:
    """
    One set of zero-point terms for the object: an epoch's own with one epoch; with several, the mean of the
    offsets, the RMS of the errors and systematics, the flags OR-ed
    """
    if len(zp_epochs) == 1:
        z = dict(zp_epochs[0])
    else:
        z = {}
        for key in ZP_KEYS:
            vals = [e[key] for e in zp_epochs]
            fin = [v for v in vals if np.isfinite(v)]
            if key.endswith(('_err', '_spread')):
                z[key] = rms(vals)
            elif key == 'zp_star_sky_n':
                z[key] = float(np.sum(fin)) if fin else float('nan')
            else:
                z[key] = float(np.mean(fin)) if fin else float('nan')
        for key in ('wavelength_zero_point', 'star_sky', 'slit_prior'):
            z[key] = rms([e[key] for e in zp_epochs])
        for key in ('star_sky_term', 'wavezp_term'):
            z[key] = '/'.join(dict.fromkeys(e[key] for e in zp_epochs))
        z['slit'] = zp_epochs[0]['slit']
        z['zp_flags'] = int(np.bitwise_or.reduce([e['zp_flags'] for e in zp_epochs]))
    z['star_sky_systematic'] = z.pop('star_sky')
    return z
