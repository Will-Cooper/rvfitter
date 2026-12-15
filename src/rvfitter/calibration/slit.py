"""
Slit-centring prior on a star's absolute wavelength zero point.

A point source in a slit of width W [arcsec] with seeing FWHM F is placed somewhere across the slit, while the
uniformly illuminated sky (and the arc lamp) fills it. The light that passes the slit then has its centroid
displaced along the dispersion, so the star's wavelength zero point differs from the sky's by an unknown constant.
We take the profile centre x as uniform within ±δ, δ = (W − F)/2 kept between `ACQUISITION_ARCSEC` and
`CENTRING_MAX_ARCSEC`: anywhere the whole core fits, but never better than the acquisition accuracy, and never
further from the slit centre than an acquired, guided star can be (a wide slit does not make the centring worse).
The profile is a Gaussian clipped by the slit edges. The centroid of the transmitted light is

    c(x) = x + σ [φ(a) − φ(b)] / [Φ(b) − Φ(a)],   a = (−W/2 − x)/σ,  b = (W/2 − x)/σ,  σ = F/√(8 ln 2),

and σ_x is the RMS of c(x) over the prior. For F ≪ W, c(x) = x and σ_x = δ/√3; when the star
overfills the slit (F ≥ W) the clipping damps the shift, so σ_x stays finite and small rather than undefined.
σ_x becomes a velocity through the plate scale along the dispersion (arcsec per binned pixel) and the dispersion
D(λ) [Å per pixel] of the wavelength solution:

    σ_v(λ) = c · (σ_x / s_spec) · D(λ) / λ.

The pixels are assumed square on the sky and the anamorphic magnification of the grating is ignored.

Inputs:
- W: the header (``SLITW``, ``SLTW_ARC``, else 'N.NNarcsec' in ``MASKNAME``/``DECKER``…; `rvfitter.io`) of the
  spectrum or of its raw frames;
- F: the object's spatial FWHM along the slit (PypeIt ``FWHMFIT``) times the spatial plate scale, else the header's
  seeing at the observation's airmass (`rvfitter.io`), scaled from the wavelength it was measured at
  (`SEEING_WAVE`) to the spectrum's median wavelength by λ^-0.2, else the assumed ``calibration.seeing_fwhm``
  (`rvfitter.calibration.wavelength_correction`);
- the plate scales: ``PIXSCALE``-like header keywords, else the unbinned scale of the instrument in
  ``data/instruments.csv`` times the header binning;
- D(λ): the spacing of the native wavelength solution of the spectrum that provided the header.

When an input is missing the prior cannot be computed and NaN is returned (the caller warns that the absolute
zero point is unconstrained).
"""
import functools
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
from scipy.special import ndtr

from ..constants import C_KMS

__all__ = ['SlitInputs', 'ACQUISITION_ARCSEC', 'CENTRING_MAX_ARCSEC', 'centroid_rms', 'centroid_gain', 'Instrument',
           'instrument', 'inputs', 'prior_kms']

log = logging.getLogger(__name__)

#: The smallest half-range of the star's position across the slit: the accuracy of target acquisition (X-shooter
#: User Manual, issue 10, A&G camera: targets are centred 'to < 0.1 arcsec accuracy in all seeing conditions')
ACQUISITION_ARCSEC = 0.1
#: The largest: five times that, for guiding drift and flexure over an exposure. Without it a 5 arcsec slit would
#: put the star anywhere within ±2 arcsec (40 to 50 km/s for X-shooter), which no acquisition does
CENTRING_MAX_ARCSEC = 0.5
#: [Å] the wavelength at which each ESO header seeing is measured: the DIMM at 0.5 µm, the active optics'
#: Shack-Hartmann sensor (image analysis) at 0.65 µm (ESO quality control, 'Image Quality')
SEEING_WAVE = {'TEL AMBI FWHM': 5000., 'TEL IA FWHM': 6500.}


class Instrument(NamedTuple):
    """One row of ``data/instruments.csv``; None = not sourced"""
    key: str
    pixscale_spat: float | None  # [arcsec per unbinned pixel] along the slit
    pixscale_disp: float | None  # along the dispersion; the spatial scale when the CSV leaves it empty
    default_binning: int | None
    wave_rms_kms: float | None
    pixscale_source: str
    wave_rms_source: str
    resolution_min: float | None = None  # documented R range over the instrument's modes
    resolution_max: float | None = None
    resolution_source: str = ''
    slit_width_arcsec: float | None = None  # a fixed slit, used when the header gives no width
    slit_length_arcsec: float | None = None


@functools.lru_cache(maxsize=1)
def _table() -> dict[str, Instrument]:
    import csv
    from importlib import resources

    def num(text: str, kind: type = float):
        return kind(text) if text.strip() else None
    with resources.files('rvfitter').joinpath('data', 'instruments.csv').open() as fh:
        rows = csv.DictReader(line for line in fh if not line.startswith('#'))
        out = {}
        for r in rows:
            spat = num(r['pixscale_spat_arcsec'])
            rmin, rmax = num(r['resolution_min']), num(r['resolution_max'])
            if (rmin is None) != (rmax is None) or (rmin is not None and not 0 < rmin <= rmax):
                raise ValueError(f'data/instruments.csv[{r["key"]}]: resolution_min/max must both be empty or '
                                 f'0 < min <= max, not {rmin}, {rmax}')
            out[r['key'].strip().lower()] = Instrument(
                r['key'].strip(), spat, num(r['pixscale_disp_arcsec']) or spat, num(r['default_binning'], int),
                num(r['wave_rms_kms']), r['pixscale_source'].strip(), r['wave_rms_source'].strip(), rmin, rmax,
                r['resolution_source'].strip(), num(r['slit_width_arcsec']), num(r['slit_length_arcsec']))
        return out

def instrument(pypeit_spec: str | None, *names: str | None) -> Instrument | None:
    """The ``data/instruments.csv`` row for PYP_SPEC, else the first of the INSTRUME/INSTR `names` that has one"""
    table = _table()
    for key in (pypeit_spec, *names):
        if key and str(key).strip().lower() in table:
            return table[str(key).strip().lower()]
    return None

@dataclass
class SlitInputs:
    """The inputs of the slit-centring prior, with where each came from (None when unknown)"""
    width_arcsec: float | None = None
    width_source: str = ''
    fwhm_arcsec: float | None = None
    fwhm_source: str = ''
    scale_spat: float | None = None  # arcsec per binned pixel along the slit
    scale_spec: float | None = None  # arcsec per binned pixel along the dispersion
    scale_source: str = ''
    disp_wave: np.ndarray | None = field(default=None, repr=False)  # [Å] where the dispersion is tabulated
    disp: np.ndarray | None = field(default=None, repr=False)  # [Å per binned pixel]
    disp_source: str = ''
    resolution: float | None = None  # slit-limited R of a resampled spectrum (its pixels are not the detector's)
    resolution_source: str = ''

    @property
    def missing(self) -> list[str]:
        out = []
        if self.width_arcsec is None:
            out.append('slit width (SLITW, or MASKNAME/DECKER with "arcsec")')
        if self.fwhm_arcsec is None:
            out.append('seeing FWHM (PypeIt FWHMFIT and a plate scale)')
        if not self._slit_limited:
            if self.scale_spec is None:
                out.append('plate scale (PIXSCALE, or the instrument table and BINNING)')
            if self.disp is None:
                out.append('dispersion')
        return out

    @property
    def _slit_limited(self) -> bool:
        return self.resolution is not None and bool(self.width_arcsec)

    @property
    def has_velocity_scale(self) -> bool:
        """Whether `kms_per_arcsec` can be computed"""
        return self._slit_limited or (self.scale_spec is not None and self.disp is not None)

    def kms_per_arcsec(self, wave: np.ndarray) -> np.ndarray:
        """
        Velocity shift per arcsec across the slit at `wave` [Å]; NaN if unknown

        A slit of width W is one resolution element of a slit-limited spectrum, so the shift is c / (R W) (used for
        a resampled spectrum, whose pixels are not the detector's). Otherwise c D(λ) / (λ s_spec), from the
        dispersion D per binned pixel and the plate scale s_spec.
        """
        lam = np.asarray(wave, dtype=float)
        if self._slit_limited:
            return np.full(lam.shape, C_KMS / (self.resolution * self.width_arcsec))
        if not self.has_velocity_scale:
            return np.full(lam.shape, np.nan)
        return C_KMS * np.interp(lam, self.disp_wave, self.disp) / (lam * self.scale_spec)

    @property
    def scale_text(self) -> str:
        """How `kms_per_arcsec` was obtained, for the log"""
        if self._slit_limited:
            return (f'c/(R W) = {C_KMS / (self.resolution * self.width_arcsec):.1f} km/s per arcsec, '
                    f'R = {self.resolution:g} from {self.resolution_source}')
        return (f'{self.scale_spec:.3f} arcsec per spectral pixel from {self.scale_source}; dispersion from the '
                f'{self.disp_source}')

    @property
    def sigma_arcsec(self) -> float:
        """RMS centroid offset of the transmitted light across the slit [arcsec]; NaN if W or F is unknown"""
        if self.width_arcsec is None or self.fwhm_arcsec is None or not (self.width_arcsec > 0
                                                                         and self.fwhm_arcsec > 0):
            return float('nan')
        return centroid_rms(self.width_arcsec, self.fwhm_arcsec)

    def as_dict(self) -> dict[str, Any]:
        return dict(slit_width_arcsec=self.width_arcsec, slit_width_source=self.width_source,
                    seeing_fwhm_arcsec=self.fwhm_arcsec, seeing_fwhm_source=self.fwhm_source,
                    scale_spat_arcsec=self.scale_spat, scale_spec_arcsec=self.scale_spec,
                    scale_source=self.scale_source, disp_source=self.disp_source,
                    slit_resolution=self.resolution, slit_resolution_source=self.resolution_source,
                    disp_median=float(np.median(self.disp)) if self.disp is not None else None,
                    sigma_arcsec=self.sigma_arcsec, missing=self.missing)


def _scales(meta: dict) -> tuple[float | None, float | None, str]:
    """(arcsec per binned spatial pixel, arcsec per binned spectral pixel, source) from one spectrum's meta"""
    hdr = meta.get('pixscale_arcsec')
    if hdr is not None and np.isfinite(hdr) and hdr > 0:
        return float(hdr), float(hdr), 'header PIXSCALE/PLATESCL/SECPIX (binned)'
    row = instrument(meta.get('pypeit_spec'), *(meta.get('instrument_names') or (meta.get('instrument'),)))
    if row is None or row.pixscale_disp is None:
        return None, None, ''
    source = f'data/instruments.csv[{row.key}]: {row.pixscale_source}'
    bspat, bspec = meta.get('binning_spat'), meta.get('binning_spec')
    if bspat is None or bspec is None:
        bspat = bspec = row.default_binning
    if bspat is None or bspec is None:
        return None, None, f'{source}; binning unknown'
    return (row.pixscale_spat * bspat if row.pixscale_spat is not None else None, row.pixscale_disp * bspec,
            f'{source} × BINNING {bspec},{bspat} (spectral,spatial)')

def inputs(spectra: Sequence[Any], headers: Sequence[dict] = ()) -> SlitInputs:
    """
    Collect the prior's inputs from candidate spectra, in order of preference (e.g. the target's own spec1d table,
    then the input spectrum), then from `headers` (`io._slit_meta` dicts of the raw frames, with their 'source');
    each input is taken from the first that has it, and the dispersion from the first spectrum that gave a slit
    width (its native wavelength solution), else the first spectrum
    """
    out = SlitInputs()
    first_with_width = None
    items = [(s, s.meta if hasattr(s.meta, 'get') else {}) for s in spectra if s is not None]
    for s, meta in [*items, *((None, h) for h in headers)]:
        src = (str(getattr(s, 'source', '')) if s is not None else str(meta.get('source', ''))) + (
            f" HDU {meta['hdu']}" if meta.get('hdu') is not None else '')
        if out.width_arcsec is None and meta.get('slit_width_arcsec'):
            out.width_arcsec = float(meta['slit_width_arcsec'])
            out.width_source = f"{meta.get('slit_width_key')} of {src}"
            first_with_width = s
        if out.resolution is None and meta.get('slit_resolution'):
            out.resolution = float(meta['slit_resolution'])
            out.resolution_source = f"{meta['slit_resolution_key']} of {src}"
        if out.scale_spec is None:
            sp, ss, why = _scales(meta)
            if ss is not None:
                out.scale_spat, out.scale_spec, out.scale_source = sp, ss, why
        row = instrument(meta.get('pypeit_spec'), *(meta.get('instrument_names') or (meta.get('instrument'),)))
        if out.width_arcsec is None and row is not None and row.slit_width_arcsec:
            out.width_arcsec, out.width_source = row.slit_width_arcsec, f'data/instruments.csv[{row.key}] (fixed slit)'
            first_with_width = s
        length = row.slit_length_arcsec if row is not None else None
        if out.fwhm_arcsec is None and meta.get('trace_fwhm_slit_fraction') and length:
            out.fwhm_arcsec = float(meta['trace_fwhm_slit_fraction']) * length
            out.fwhm_source = (f"profile FWHM {float(meta['trace_fwhm_slit_fraction']):.3f} of the "
                               f"{row.slit_length_arcsec} arcsec slit (data/instruments.csv[{row.key}]) of {src}")
        if out.fwhm_arcsec is None and meta.get('trace_fwhm_pix'):
            sp, _, _ = _scales(meta)
            if sp is not None:
                out.fwhm_arcsec = float(meta['trace_fwhm_pix']) * sp
                out.fwhm_source = f"trace FWHM {float(meta['trace_fwhm_pix']):.2f} pix × {sp:.3f} arcsec/pix of {src}"
    if out.fwhm_arcsec is None:  # no trace FWHM: the header's seeing, if any
        for s, meta in items:
            if meta.get('seeing_arcsec'):
                out.fwhm_arcsec = float(meta['seeing_arcsec'])
                out.fwhm_source = f"header ({meta['seeing_key']}) of {getattr(s, 'source', '')}"
                break
        else:
            for meta in headers:
                if meta.get('seeing_arcsec'):
                    out.fwhm_arcsec = float(meta['seeing_arcsec'])
                    out.fwhm_source = f"header ({meta['seeing_key']}) of {meta.get('source', '')}"
                    break
    disp_spec = first_with_width or next((s for s, _ in items), None)
    if disp_spec is not None and len(disp_spec.wave) > 2:
        w = np.asarray(disp_spec.wave, dtype=float)
        out.disp_wave, out.disp = w, np.gradient(w)
        out.disp_source = f'wavelength solution of {getattr(disp_spec, "source", "")}'
        measured_at = next((v for k, v in SEEING_WAVE.items() if k in out.fwhm_source), None)
        if measured_at is not None:  # a header seeing is an optical measurement; seeing goes as λ^-0.2
            lam = float(np.nanmedian(w))
            out.fwhm_arcsec *= (lam / measured_at) ** -0.2
            out.fwhm_source += f', scaled from {measured_at:.0f} to {lam:.0f} Å by λ^-0.2'
    return out


def centroid_rms(width: float, fwhm: float) -> float:
    """
    RMS [arcsec] of the transmitted-light centroid c(x) of a Gaussian profile (FWHM `fwhm` > 0) clipped by a slit
    of width `width`, for a profile centre x uniform within ±(width − fwhm)/2, kept between `ACQUISITION_ARCSEC` and
    `CENTRING_MAX_ARCSEC`
    """
    n = 401
    half = min(max((width - fwhm) / 2., ACQUISITION_ARCSEC), CENTRING_MAX_ARCSEC)
    x = half * ((2. * np.arange(n) + 1.) / n - 1.)  # midpoints of n equal bins: an unbiased uniform average
    c = _centroid(x, width, fwhm)
    return float(np.sqrt(np.mean(c * c)))


def _centroid(x: np.ndarray, width: float, fwhm: float) -> np.ndarray:
    """Centroid c(x) [arcsec] of the light a slit of width `width` transmits from a Gaussian centred at x"""
    sig = fwhm / np.sqrt(8. * np.log(2.))
    a, b = (-width / 2. - x) / sig, (width / 2. - x) / sig
    pdf = np.exp(-0.5 * a * a) - np.exp(-0.5 * b * b)
    return x + sig * pdf / np.sqrt(2. * np.pi) / np.maximum(ndtr(b) - ndtr(a), 1e-300)


def centroid_gain(width: float, fwhm: float) -> float:
    """dc/dx at the slit centre: how much of a small image displacement (e.g. DAR) moves the transmitted centroid"""
    h = 1e-3 * width
    return float(np.diff(_centroid(np.array([-h, h]), width, fwhm))[0] / (2. * h))


def prior_kms(inp: SlitInputs, wave: np.ndarray | Sequence[float] | float) -> float:
    """
    The slit-centring prior σ_v [km/s]: the RMS over `wave` [Å] of σ_x times `SlitInputs.kms_per_arcsec`; NaN if
    unavailable
    """
    lam = np.atleast_1d(np.asarray(wave, dtype=float))
    lam = lam[np.isfinite(lam)]
    if not len(lam):
        return float('nan')
    v = inp.sigma_arcsec * inp.kms_per_arcsec(lam)
    return float(np.sqrt(np.mean(v * v)))
