"""
Barycentric velocity correction from header information (auto, apply or skip).

Sign convention
---------------
The correction ``v_corr`` is the value returned by ``SkyCoord.radial_velocity_correction``: the velocity that must
be *added* to a measured radial velocity to refer it to the barycentre (or the Sun), i.e.
``RV_bary = RV_obs + v_corr`` (to first order; the shift is applied relativistically).
`apply` therefore multiplies the wavelengths by ``sqrt((1 + v_corr/c) / (1 - v_corr/c))``, so that a line seen at
``RV_obs`` is afterwards seen at ``RV_obs + v_corr``.
This is also PypeIt's convention: its ``VEL_CORR`` header value is the multiplicative factor
``sqrt((1 + v/c) / (1 - v/c))`` with the same ``v``, so ``v = c (VEL_CORR**2 - 1) / (VEL_CORR**2 + 1)``.
"""
import dataclasses
import logging
import math
import re
from collections.abc import Mapping
from typing import Any

import numpy as np

from .constants import C_KMS
from .types import Spectrum

__all__ = ['SITES', 'lookup_site', 'status', 'FrameStatus', 'correction', 'apply', 'vel_corr_to_kms',
           'EARTH_ORBIT_KMS', 'settle_airmass', 'settle_shift', 'unknown_shift']

log = logging.getLogger(__name__)

# Built-in offline observatory table: key -> (geodetic latitude [deg], east longitude [deg], altitude [m]).
# Values are rounded public coordinates (good to ~0.01 deg, i.e. << 1 m/s in the correction).
SITES: dict[str, tuple[float, float, float]] = {
    'gtc': (28.7622, -17.8920, 2267.),  # Gran Telescopio Canarias, Roque de los Muchachos
    'irtf': (19.8263, -155.4720, 4168.),  # NASA IRTF, Mauna Kea
    'keck': (19.82833, -155.47833, 4160.),
    'gemini_north': (19.8238, -155.4690, 4213.),
    'gemini_south': (-30.2407, -70.7367, 2722.),
    'vlt': (-24.6272, -70.4042, 2635.),  # Paranal
    'magellan': (-29.0146, -70.6926, 2282.),  # Las Campanas
    'calar_alto': (37.2236, -2.5463, 2168.),
    'mcdonald': (30.6714, -104.0225, 2075.),
    'palomar': (33.3564, -116.8650, 1712.),
    'kitt_peak': (31.9583, -111.5967, 2096.),
    'la_silla': (-29.2563, -70.7380, 2400.),
    'salt': (-32.3760, 20.8120, 1798.),
    'subaru': (19.8255, -155.4761, 4163.),
    'lbt': (32.7013, -109.8891, 3221.),
    'apo': (32.7803, -105.8203, 2788.),  # Apache Point (SDSS 2.5 m, APOGEE-North)
    'ctio': (-30.1653, -70.8150, 2215.),  # Cerro Tololo (Blanco 4-m, ARCoIRIS): astropy EarthLocation.of_site('ctio')
}
# Lower-case substrings found in TELESCOP/OBSERVAT strings -> key of SITES (first match wins)
_ALIASES: tuple[tuple[str, str], ...] = (
    ('gtc', 'gtc'), ('gran telescopio', 'gtc'), ('roque de los muchachos', 'gtc'),
    ('irtf', 'irtf'), ('infrared telescope facility', 'irtf'), ('mauna kea', 'irtf'), ('maunakea', 'irtf'),
    ('keck', 'keck'),
    ('gemini-n', 'gemini_north'), ('gemini_n', 'gemini_north'), ('gemini north', 'gemini_north'),
    ('gemini-s', 'gemini_south'), ('gemini_s', 'gemini_south'), ('gemini south', 'gemini_south'),
    ('vlt', 'vlt'), ('paranal', 'vlt'),
    ('magellan', 'magellan'), ('las campanas', 'magellan'), ('lco', 'magellan'),
    ('calar alto', 'calar_alto'), ('calar_alto', 'calar_alto'),
    ('mcdonald', 'mcdonald'), ('palomar', 'palomar'), ('kitt peak', 'kitt_peak'), ('kpno', 'kitt_peak'),
    ('la silla', 'la_silla'), ('lasilla', 'la_silla'), ('salt', 'salt'), ('southern african large', 'salt'),
    ('subaru', 'subaru'), ('lbt', 'lbt'), ('large binocular', 'lbt'),
    ('apo25m', 'apo'), ('lco25m', 'magellan'),  # TELESCOP of the APOGEE visit spectra
    ('ctio', 'ctio'), ('cerro tololo', 'ctio'), ('blanco', 'ctio'),
)

# Header keywords, compared case-insensitively against raw header keys or `Spectrum.meta` names.
# Already corrected: `frame_in` / PypeIt VEL_TYPE ('heliocentric' | 'barycentric'), IRAF VHELIO.
# Fallback VALUES, used (with a WARNING) only when the correction cannot be computed: ESO DRS BERV [km/s], with
# RV_bary = RV_obs + BERV (indirect evidence: arXiv:1601.05646; check your DRS manual).
# Not used: IRAF BCV/HCV and ESO QC VRAD BARYCOR (sign convention not citable). No Spextool velocity keyword could be
# verified, so SpeX spectra are treated as uncorrected: use mode='skip' if yours already are.
_CORRECTED_FRAMES = {'barycentric': 'barycentric', 'bary': 'barycentric', 'heliocentric': 'heliocentric',
                     'helio': 'heliocentric'}
_CORRECTED_NUMERIC = ('VHELIO',)
_VALUE_KEYS = {
    'barycentric': ('BERV', 'QC BERV', 'HIERARCH ESO QC BERV', 'ESO QC BERV', 'HIERARCH ESO DRS BERV',
                    'ESO DRS BERV'),
    'heliocentric': (),
}


def vel_corr_to_kms(vel_corr: float) -> float:
    """Convert a PypeIt ``VEL_CORR`` factor, sqrt((1+β)/(1-β)), to the velocity v [km/s] it applies."""
    f2 = float(vel_corr) ** 2
    return C_KMS * (f2 - 1.) / (f2 + 1.)


def _alias_match(alias: str, text: str) -> bool:
    """Alias at a word start (and a word end too for short aliases such as 'salt')"""
    return re.search(r'\b' + re.escape(alias) + (r'\b' if len(alias) <= 4 else ''), text) is not None


def lookup_site(name: str):
    """
    Find a site in the built-in offline table

    Parameters
    ----------
    name
        Telescope or observatory name (case-insensitive substring match, e.g. 'GTC', 'IRTF', 'Mauna Kea')

    Returns
    -------
    location
        `astropy.coordinates.EarthLocation`, or None if the site is unknown
    """
    from astropy.coordinates import EarthLocation
    low = str(name).strip().lower()
    key = low if low in SITES else next((k for a, k in _ALIASES if _alias_match(a, low)), None)
    if key is None:
        return None
    lat, lon, alt = SITES[key]
    return EarthLocation.from_geodetic(lon, lat, alt)


def _meta_get(meta: Mapping[str, Any], *keys: str) -> Any:
    """First non-empty value among ``keys``; ``meta`` must have lower-case keys"""
    for k in keys:
        v = meta.get(k.lower())
        if v is None or (isinstance(v, str) and not v.strip()) or (isinstance(v, float) and math.isnan(v)):
            continue
        return v
    return None


def _merged(spectrum: Spectrum, overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    """The spectrum's meta with ``overrides`` on top, lower-case keys; an overriding time is a full time"""
    over = {str(k).lower(): v for k, v in (overrides or {}).items()}
    meta = {str(k).lower(): v for k, v in spectrum.meta.items()} | over
    if 'mjd_mid' in over:
        meta['mjd_day_only'] = False
    return meta


def _mid_time(meta: Mapping[str, Any]) -> float | None:
    """The mid-exposure MJD, or None if unknown or only the date is known"""
    v = _meta_get(meta, 'mjd')
    if v is None and not meta.get('mjd_day_only'):
        v = _meta_get(meta, 'mjd_mid')
    return None if v is None else float(v)


def _finite(v: Any) -> float | None:
    try:
        return float(v) if v is not None and np.isfinite(float(v)) else None
    except (TypeError, ValueError):
        return None


def _already_corrected(meta: Mapping[str, Any]) -> tuple[str, str | None] | None:
    """Return (description, frame or None) if the metadata show the spectrum has been corrected, else None"""
    for key in ('frame_in', 'vel_type'):
        v = _meta_get(meta, key)
        if v is not None and str(v).strip().lower() in _CORRECTED_FRAMES:
            return f'{key}={v}', _CORRECTED_FRAMES[str(v).strip().lower()]
    for key in _CORRECTED_NUMERIC:
        v = _meta_get(meta, key)
        if _finite(v) is not None:
            return f'{key}={v}', 'heliocentric'
    return None


def _header_value(meta: Mapping[str, Any], frame: str) -> tuple[float, str] | None:
    """A correction value [km/s] written by the reduction pipeline for ``frame``, with its keyword"""
    for key in _VALUE_KEYS[frame]:
        v = _finite(_meta_get(meta, key))
        if v is not None:
            return v, key
    return None


def _location(meta: Mapping[str, Any]):
    from astropy.coordinates import EarthLocation
    lat = _meta_get(meta, 'site_lat', 'lat', 'lat-obs', 'latitude', 'sitelat')
    lon = _meta_get(meta, 'site_lon', 'lon', 'long', 'lon-obs', 'long-obs', 'longitude', 'sitelong')
    alt = _meta_get(meta, 'site_alt', 'site_height', 'alt', 'alt-obs', 'altitude', 'sitealt')
    if lat is not None and lon is not None:
        if alt is None:
            log.warning('Site latitude and longitude given without an altitude; assuming sea level')
        # Longitude is taken as degrees east (some headers, e.g. GTC's, are west-positive: use `site` there).
        return EarthLocation.from_geodetic(float(lon), float(lat), float(alt or 0.))
    for key in ('site', 'telescop', 'observat'):
        name = _meta_get(meta, key)
        if name is not None:
            loc = lookup_site(name)
            if loc is not None:
                return loc
            log.debug('site %r (%s) is not in the built-in table', name, key)
    return None


def _coord(meta: Mapping[str, Any]):
    from astropy.coordinates import SkyCoord
    ra, dec = _meta_get(meta, 'ra'), _meta_get(meta, 'dec')
    if ra is None or dec is None:
        return None
    if isinstance(ra, str):
        try:
            ra = float(ra)
            dec = float(dec)
        except ValueError:
            return SkyCoord(ra, dec, unit=('hourangle', 'deg'))
    return SkyCoord(float(ra), float(dec), unit='deg')


def _compute(meta: Mapping[str, Any], frame: str) -> tuple[float | None, list[str]]:
    """Compute the correction [km/s]; return (None, missing items) if inputs are incomplete"""
    from astropy.time import Time
    coord, loc, mjd = _coord(meta), _location(meta), _mid_time(meta)
    when = 'mjd_mid (the header gives the date but no time)' if meta.get('mjd_day_only') else 'mjd_mid'
    missing = [n for n, v in (('ra/dec', coord), (when, mjd), ('site (or lat/lon/alt)', loc)) if v is None]
    if missing:
        return None, missing
    obstime = Time(mjd, format='mjd', scale='utc')
    return float(coord.radial_velocity_correction(kind=frame, obstime=obstime, location=loc).to('km/s').value), []


# Earth's mean orbital speed [km/s]: the barycentric correction of a target at ecliptic latitude β is at most about
# this × cos β (plus < 0.5 km/s from the Earth's rotation), so a wrong frame choice shifts RVs by up to that much
EARTH_ORBIT_KMS = 29.8
UNKNOWN_BOUND_KMS = 30.  # the bound without RA/Dec
FRAMES = ('barycentric', 'heliocentric')
# FrameStatus.state -> the `correction` source recorded in the results (bary_source)
_SOURCES = {'corrected': 'header', 'header_value': 'header', 'computed': 'computed', 'skip': 'skipped',
            'unknown': 'unknown'}


@dataclasses.dataclass(frozen=True)
class FrameStatus:
    """What the velocity correction does for one spectrum (`status`)"""
    state: str  # 'corrected' (a header keyword says so), 'computed', 'header_value' (ESO BERV), 'skip', 'unknown'
    kms: float  # the correction applied, RV = RV_obs + kms (0 unless computed or header_value)
    detail: str  # the keyword, the inputs used, or what is missing
    bound_kms: float  # the largest correction for this target (EARTH_ORBIT_KMS cos β; UNKNOWN_BOUND_KMS without RA/Dec)
    frame: str  # the frame of the wavelengths ('corrected') or the requested one
    header_says: str = ''  # 'computed' under 'apply' although this header keyword says the spectrum is corrected

    @property
    def bound_text(self) -> str:
        return f'±{self.bound_kms:.1f} km/s'

    @property
    def text(self) -> str:
        """One plain line: what will happen and its size"""
        kms = f'{self.kms:+.1f}'.replace('-', '−')
        return {
            'corrected': f'Already {self.frame} ({self.detail}): no correction applied',
            'computed': f'Not corrected: rvfitter applies {kms} km/s ({self.detail})',
            'header_value': f'Not corrected: rvfitter applies {kms} km/s from the header ({self.detail})',
            'skip': f'You said already corrected ({self.frame}): none applied; if it is not, RVs are off by up to '
                    f'{self.bound_text}',
            'unknown': f'Unknown ({self.detail}): a wrong choice shifts RVs by up to {self.bound_text} — choose '
                       'before measuring',
        }[self.state]


def _bound(meta: Mapping[str, Any]) -> float:
    coord = _coord(meta)
    if coord is None:
        return UNKNOWN_BOUND_KMS
    return EARTH_ORBIT_KMS * math.cos(math.radians(float(coord.barycentricmeanecliptic.lat.deg)))


def settle_airmass(spectrum: Spectrum, overrides: Mapping[str, Any] | None, name: str) -> Spectrum:
    """
    The spectrum with meta ``airmass`` computed (sec z at mid-exposure from RA/Dec, time and site, ``overrides`` as
    in `status`; meta ``airmass_source`` 'computed', INFO) when the header's is missing or a number below 1 (a
    placeholder such as -1); unchanged when the header value is valid, malformed or NaN, or the inputs are
    incomplete (then `regions.meta_airmass` assumes or raises as before). A star below the horizon raises.
    """
    from astropy.coordinates import AltAz
    from astropy.time import Time
    am = spectrum.meta.get('airmass')
    if am is not None and not (_finite(am) is not None and _finite(am) < 1.):
        return spectrum  # valid, or malformed/NaN (`regions.meta_airmass` raises on those)
    meta = _merged(spectrum, overrides)
    coord, loc, mjd = _coord(meta), _location(meta), _mid_time(meta)
    if coord is None or loc is None or mjd is None:
        return spectrum
    altaz = coord.transform_to(AltAz(obstime=Time(mjd, format='mjd', scale='utc'), location=loc))
    if altaz.alt.deg <= 0.:
        raise ValueError(f'{name}: the star is {altaz.alt.deg:.1f} deg below the horizon at MJD {mjd:.5f}: '
                         'the RA/Dec, time or site is wrong')
    x = float(altaz.secz)
    log.info('%s: header airmass %r; using %.3f computed from RA/Dec, mid-exposure time and site', name,
                spectrum.meta.get('airmass'), x)
    return dataclasses.replace(spectrum, meta={**spectrum.meta, 'airmass': x, 'airmass_source': 'computed'})


def settle_shift(spectrum: Spectrum, mode: str, frame: str, overrides: Mapping[str, Any] | None,
                 name: str) -> Spectrum:
    """
    The spectrum with meta ``vel_corr_kms``, the velocity already in its wavelengths, so that the sky and telluric
    lines, which are at rest in the observatory frame, can be measured (`calibration.sky_zeropoint.frame_factor`)

    Needed when the wavelengths are already corrected (a header keyword or the product's convention says so, or
    ``mode`` 'skip', whose documented meaning is that) but no VEL_CORR records by how much, e.g. MagE spectra
    reduced with MASE: computed from RA/Dec, mid-exposure time and site (``overrides`` as in `status`). When it
    cannot be, meta ``vel_corr_missing`` says why (`unknown_shift`). ``mode`` 'apply' says they are not corrected.
    """
    if spectrum.meta.get('vel_corr') is not None or spectrum.meta.get('vel_corr_kms') is not None:
        return spectrum
    meta, mode = _merged(spectrum, overrides), mode.lower()
    done = _already_corrected(meta)
    if mode == 'apply':
        return dataclasses.replace(spectrum, meta={**spectrum.meta, 'vel_corr_kms': 0.}) if done else spectrum
    if not done and mode == 'auto':
        return spectrum
    into = done[1] if done else frame
    new = {**spectrum.meta, 'frame_in': into}
    kms, missing = _compute(meta, into)
    if kms is None:
        new['vel_corr_missing'] = ', '.join(missing)
    else:
        new['vel_corr_kms'] = kms
        log.info('%s: the wavelengths are already %s; the correction in them, computed from RA/Dec, time and site, is '
                 '%+.3f km/s', name, into, kms)
    return dataclasses.replace(spectrum, meta=new)


def unknown_shift(meta: Mapping[str, Any]) -> str:
    """Why the velocity already in the wavelengths is unknown ('' if it is known, or none was applied)"""
    if meta.get('vel_corr') is not None or meta.get('vel_corr_kms') is not None:
        return ''
    done = _already_corrected({str(k).lower(): v for k, v in meta.items()})
    if not done:
        return ''
    return (f'the wavelengths are already {done[1]} ({done[0]}), but the file does not record the velocity applied, '
            f'and it was not computed (missing: {meta.get("vel_corr_missing") or "barycentric.settle_shift"})')


def status(spectrum: Spectrum, mode: str = 'auto', frame: str = 'barycentric',
           overrides: Mapping[str, Any] | None = None) -> FrameStatus:
    """
    What `correction` does for ``spectrum``, never a silent guess: 'auto' takes a header keyword saying the spectrum
    is corrected (frame_in / PypeIt VEL_TYPE, IRAF VHELIO), else computes the correction from RA/Dec, mid-exposure
    time and site, else uses an ESO BERV value, else the frame is 'unknown' (the user must say which). 'apply'
    always computes ('unknown' if it cannot), 'skip' never corrects. Nothing is logged.
    """
    if frame not in FRAMES:
        raise ValueError(f"frame must be 'barycentric' or 'heliocentric', not {frame!r}")
    mode = mode.lower()
    if mode not in ('auto', 'apply', 'skip'):
        raise ValueError(f"mode must be 'auto', 'apply' or 'skip', not {mode!r}")
    meta = _merged(spectrum, overrides)
    bound = _bound(meta)
    if mode == 'skip':
        return FrameStatus('skip', 0., 'velocity_frame.correction = skip', bound, frame)
    done = _already_corrected(meta)
    if mode == 'auto' and done:  # io records which header keyword gave frame_in (frame_source)
        src = meta.get('frame_source') if done[0].startswith('frame_in') else None
        return FrameStatus('corrected', 0., str(src or done[0]).removeprefix('header:'), bound, done[1])
    kms, missing = _compute(meta, frame)
    if kms is not None:
        return FrameStatus('computed', kms, 'RA/Dec, time, site' + (f'; although the header says {done[0]}'
                                                                     if done else ''), bound, frame,
                           header_says=done[0] if done else '')
    hv = _header_value(meta, frame)
    if hv:
        return FrameStatus('header_value', hv[0], f'{hv[1]}; cannot compute it: missing {", ".join(missing)}',
                           bound, frame)
    note = meta.get('frame_note')
    return FrameStatus('unknown', 0., f'no header keyword says corrected, and {", ".join(missing)} missing to '
                                      'compute it' + (f'; {note}' if note else ''), bound, frame)


def correction(spectrum: Spectrum, mode: str = 'auto', frame: str = 'barycentric',
               overrides: Mapping[str, Any] | None = None) -> tuple[float, str]:
    """
    Decide on and compute the velocity correction [km/s] for a spectrum (`status`), and its source.

    ``spectrum.meta`` may hold ra, dec [deg], mjd_mid, site, site_lat/site_lon (east, deg), site_alt [m], frame_in
    and the raw keywords listed above; ``overrides`` (same names, plus ``mjd``) replace them.
    RV_frame = RV_obs + kms; the source is 'header' (already corrected, so 0, or a pipeline value), 'computed',
    'skipped' or 'unknown' ('auto' could not tell: nothing applied, with a loud WARNING). 'apply' that cannot
    compute raises `ValueError`.
    """
    st = status(spectrum, mode, frame, overrides)
    name = spectrum.source or 'spectrum'
    if st.state == 'unknown' and mode.lower() == 'apply':
        raise ValueError(f'Cannot compute the velocity correction for {name}: {st.detail} (supply them in '
                         'velocity_frame.overrides)')
    if st.state == 'corrected' and st.frame != frame:
        log.info('%s: already corrected to the %s frame (%s) but %s was requested; the difference is up to '
                 '~0.02 km/s and is not corrected', name, st.frame, st.detail, frame)
    elif st.header_says:
        log.warning("%s: velocity_frame.correction = 'apply' adds %+.3f km/s although the header says the spectrum "
                    'is already corrected (%s); if the header is right, the RVs are off by that amount', name, st.kms,
                    st.header_says)
    elif st.state == 'header_value':
        log.warning('%s: using %+.3f km/s for the %s correction (%s; RV = RV_obs + value)', name, st.kms, frame,
                    st.detail)
    elif st.state == 'unknown':
        log.warning('VELOCITY FRAME UNKNOWN for %s: %s. Nothing is applied, so the RVs are in the frame of the '
                    'input wavelengths; if that is not %s they are off by up to %s. Say which: '
                    "velocity_frame.correction = 'skip' (already corrected) or 'apply' (not corrected; give "
                    'velocity_frame.overrides if needed). Results flag: frame_unknown', name, st.detail, frame,
                    st.bound_text)
    else:
        log.info('%s: %s', name, st.text)
    return st.kms, _SOURCES[st.state]

def apply(spectrum: Spectrum, kms: float) -> Spectrum:
    """
    Shift a spectrum so that its radial velocities increase by ``kms`` (relativistic)

    Wavelengths are multiplied by sqrt((1+β)/(1-β)), β = kms/c, so RV_new = RV_old + kms.
    """
    beta = kms / C_KMS
    return dataclasses.replace(spectrum, wave=spectrum.wave * math.sqrt((1. + beta) / (1. - beta)))
