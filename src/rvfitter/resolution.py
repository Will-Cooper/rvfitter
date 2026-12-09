"""
The resolving power of a spectrum when the header's value may be the slit's, not the star's.

A header R (e.g. an ESO Phase 3 SPEC_RES) is usually that of the slit. If the star's image is narrower than the slit
(seeing < slit width) the line-spread function is seeing-limited and R is higher. Telluric ABSORPTION lines are
imprinted on the star's light, so they trace the star's own LSF; sky EMISSION lines fill the slit and give the
slit-limited R, so they are never used to measure it. `settle` measures R from the telluric absorption
(`calibration.telluric_zeropoint.measure_resolution`) and replaces a disagreeing header R; without telluric coverage,
`check_seeing` only warns and flags. ``input.resolution`` always wins.
"""
import logging
from dataclasses import replace
from typing import Any

import numpy as np

from . import io
from .calibration import slit, telluric_zeropoint
from .types import Spectrum

log = logging.getLogger(__name__)

#: A measured R replaces the header's only if ln(R_measured / R_header) exceeds this as well as the measured error.
#: The formal error is only the χ² curvature of a smooth-star model, whereas the Gaussian-LSF assumption, residual
#: stellar lines and the continuum degree each move R by roughly 10 per cent; 30 per cent is about three of those.
R_TOLERANCE = float(np.log(1.3))
#: Wavelength [Å] of the header seeing (DIMM and image-analysis values are optical), scaled as λ^-0.2 from here
SEEING_WAVE = 5000.


def _implausible(r: float, meta: dict) -> str | None:
    """Why a measured R is outside the documented range of a KNOWN instrument (an unknown one has no range)"""
    row = slit.instrument(meta.get('pypeit_spec'), *meta.get('instrument_names', ()))
    return io.implausible_resolution(r, meta) if row is not None and row.resolution_min is not None else None


def _unphysical(r: float, header: float | None, meta: dict, wave: float) -> str | None:
    """
    Why a measured R cannot be the star's, given the header (slit-limited) R: the star's image can only narrow the
    line-spread function, so R lies between the header R and header R x slit width / seeing FWHM, each widened by
    `R_TOLERANCE`. The seeing is the header's (optical, taken at 500 nm) scaled to the spectrum's central
    wavelength `wave` [Å] as λ^-0.2 (Kolmogorov turbulence); without it or the slit width there is no upper limit.
    Only a header R is a slit value: an R estimated from the pixel spacing (or none) sets no bound.
    """
    if header is None or meta.get('resolution_source') != 'header':
        return None
    tol = float(np.exp(R_TOLERANCE))
    if r < header / tol:
        return f'below the slit-limited header R / {tol:.1f} = {header / tol:.0f}'
    slit, seeing = meta.get('slit_width_arcsec'), meta.get('seeing_arcsec')
    if slit and seeing:
        seeing = seeing * (wave / SEEING_WAVE) ** -0.2
        hi = header * max(1., slit / seeing) * tol
        if r > hi:
            return (f'above header R x max(1, slit {slit:.2f} / seeing {seeing:.2f} arcsec at {wave:.0f} Å) x '
                    f'{tol:.1f} = {hi:.0f}')
    return None


def _seeing_note(meta: dict) -> str:
    slit, seeing = meta.get('slit_width_arcsec'), meta.get('seeing_arcsec')
    return (f'slit {slit:.2f} arcsec' if slit else 'slit width unknown') + (
        f', header seeing {seeing:.2f} arcsec' if seeing else ', no header seeing')


def settle(spec: Spectrum, cfg: Any, name: str) -> Spectrum:
    """
    The spectrum with its R settled: ``input.resolution`` (kept), else the header's/estimated R unless the telluric
    absorption lines measure one that disagrees by more than its error and `R_TOLERANCE` (then meta
    ``resolution_source`` 'telluric', ``resolution_measured`` True, WARNING). The measurement, when made, is in
    meta ``resolution_telluric`` and ``resolution_telluric_err`` either way. Not measured when ``input.resolution`` is
    set, the input is declared telluric-corrected or it is fibre-fed. A measured R outside the instrument's documented
    range (`io.implausible_resolution`, known instruments only) or the physical range (`_unphysical`) is ignored with
    a WARNING and meta ``resolution_unphysical`` True (flag resolution_unphysical).
    """
    if cfg.input.resolution is not None:
        return spec
    corrected = cfg.input.telluric_corrected if cfg.input.telluric_corrected is not None else spec.meta.get(
        'telluric_corrected')
    if corrected or spec.meta.get('no_slit'):  # a fibre's LSF is not seeing-limited
        return spec
    found = telluric_zeropoint.measure_resolution(spec, teff=cfg.templates.teff_prior)
    if found is None:
        return spec
    r, err_ln = found
    header = spec.resolution  # None: no R was preset, so the measured one is used
    meta = {**spec.meta, 'resolution_telluric': r, 'resolution_telluric_err': r * err_ln}
    if (why := _implausible(r, spec.meta) or _unphysical(r, header, spec.meta, float(np.median(spec.wave)))):
        log.warning('%s: the R = %.0f measured from the telluric lines is %s: keeping R = %s (%s); flag '
                    'resolution_unphysical', name, r, why, header, spec.meta.get('resolution_source'))
        return replace(spec, meta={**meta, 'resolution_unphysical': True})
    if header is not None and abs(np.log(r / header)) <= max(err_ln, R_TOLERANCE):
        log.info('%s: R = %.0f (%s) agrees with the telluric-line value %.0f ± %.0f', name, header,
                 spec.meta['resolution_source'], r, r * err_ln)
        return replace(spec, meta=meta)
    if header is None:
        log.warning('%s: no R preset; using %.0f ± %.0f measured from the telluric absorption lines', name, r,
                    r * err_ln)
        meta.update(resolution_source='telluric', resolution_measured=True)
        return replace(spec, resolution=r, meta=meta)
    log.warning('%s: R = %.0f (%s) disagrees with %.0f ± %.0f measured from the telluric absorption lines, which '
                'trace the star\'s own line-spread function (%s): using the measured R (%s)', name, header,
                spec.meta['resolution_source'], r, r * err_ln, _seeing_note(spec.meta),
                'seeing-limited, above the header value' if r > header else 'below the header value')
    meta.update(resolution_source='telluric', resolution_measured=True, resolution_header=header)
    return replace(spec, resolution=r, meta=meta)


def check_seeing(spec: Spectrum, slit: Any, name: str) -> Spectrum:
    """
    Without a telluric R (and with the header's): if the slit is wider than the seeing FWHM (the trace's, else the
    header's) the header R is probably the slit-limited one and below the truth; WARNING and meta
    ``resolution_seeing_limited``. `slit` is the `calibration.slit.SlitInputs`. R is never changed.
    """
    if spec.meta.get('resolution_source') != 'header' or 'resolution_telluric' in spec.meta or slit is None:
        return spec
    fwhm = None if slit.fwhm_source.startswith('assumed') else slit.fwhm_arcsec  # trace or header, never assumed
    if slit.width_arcsec is None or not fwhm or slit.width_arcsec <= fwhm:
        return spec
    log.warning('%s: the slit (%.2f arcsec) is wider than the seeing (FWHM %.2f arcsec) and no telluric lines '
                'measure R: the header R = %.0f is probably the slit-limited value and the true R higher; set '
                'input.resolution if known', name, slit.width_arcsec, fwhm, spec.resolution)
    return replace(spec, meta={**spec.meta, 'resolution_seeing_limited': True})
