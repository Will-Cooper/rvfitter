"""
Automatic, band-agnostic selection of line, continuum and fitting regions for each method.

No wavelength is written here: every window comes from the feature catalogue (`rvfitter.features`) intersected with
the spectrum.
The selection follows five steps:

1. Intersect with the coverage, minus NaN gaps, chip gaps (a step > 5x the median) and the edges.
2. Filter by resolving power (R >= r_min), signal-to-noise ratio (a robust ``der_snr`` estimate) and Teff prior.
3. Mask telluric bands (strictness is configurable and scaled with airmass).
4. Rank by the Bouchy et al. (2001) RV information content, computed on the smoothed observed spectrum.
5. Build windows scaled to the resolution element.
"""
import dataclasses
import logging
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import find_objects, gaussian_filter1d, label

from .broadening import FWHM_TO_SIGMA
from .config import REGIME_EDGES
from .constants import C_KMS
from .features import Feature, features
from .io import estimate_resolution
from .types import Region, Spectrum

__all__ = ['SelectOptions', 'select', 'prior_refusal', 'signal_refusal', 'der_snr', 'rv_precision', 'LINE_METHODS',
           'TELLURIC_METHODS']

log = logging.getLogger(__name__)

LINE_METHODS = frozenset({'linecentre'})
# template-based methods whose windows follow `template_windows`
TEMPLATE_METHODS = frozenset({'ccf', 'template_fit', 'forward_mcmc'})
TEMPLATE_WINDOW_MODES = ('features', 'full')
_EDGE_RESEL = 3.  # a feature within this many resolution elements of a mask-clipped window edge is dropped
TELLURIC_METHODS = frozenset({'telluric_ref'})
# Named telluric strictness levels (aliases for the float scale: 0 = off, larger masks more)
_STRICTNESS = {'off': 0., 'loose': 0.5, 'standard': 1., 'strict': 2.}
_RELAXED_SPECIES = ('O2',)  # telluric bands relaxed for line regions when the spectrum is telluric-corrected
_CORRECTED_SCALE = 0.25  # strictness factor for line regions when the spectrum is already telluric-corrected
_BASE_DEPTH = 0.15  # effective band depth masked at strictness 1 (airmass-scaled); the threshold is this / strictness


def _strictness(value: float | str) -> float:
    """Telluric strictness as a float, from a number or one of the names 'off', 'loose', 'standard', 'strict'"""
    if isinstance(value, str):
        try:
            return _STRICTNESS[value.lower()]
        except KeyError:
            raise ValueError(f'telluric must be a number >= 0 or one of {sorted(_STRICTNESS)}, not {value!r}') from None
    value = float(value)
    if not math.isfinite(value) or value < 0.:
        raise ValueError(f'telluric strictness must be a finite number >= 0, not {value!r}')
    return value


@dataclass
class SelectOptions:
    """
    Tunable knobs of `select`; the defaults were chosen by experiment on synthetic spectra

    Attributes
    ----------
    snr_min
        Minimum robust SNR per pixel in the neighbourhood of a window
    k_line, k_core
        Line-window half-width in units of the instrumental FWHM: ``k_line`` (plus the intrinsic width) for normal
        lines, ``k_core`` (and no intrinsic width) for 'core-only window' lines
    intrinsic_kms
        Intrinsic half-width [km/s] added to normal line windows (rotation plus thermal and pressure broadening)
    cont_fwhm, cont_gap_fwhm
        Width of each continuum window and its gap from the line window, in FWHM
    edge_fwhm
        Trim applied at the ends of every usable segment, in FWHM
    telluric
        Telluric strictness, a float scale (the config's ``telluric_strictness``): bands whose airmass-scaled depth
        is >= 0.15 / strictness are masked, bands are padded by 2 (strictness - 1) FWHM when strictness > 1, and a
        line is rejected if a masked band overlaps its centre (strictness < 0.75), its core (< 1.5) or its whole
        window. 0 switches masking off. The names 'off' (0), 'loose' (0.5), 'standard' (1) and 'strict' (2) are
        aliases
    telluric_corrected
        The spectrum has already been telluric-corrected (``input.telluric_corrected``): line regions use
        ``telluric`` x 0.25 for the O2 bands only. H2O (and every other) band stays masked as usual, for lines
        and for ccf/fit spans alike, because residuals of a telluric correction are not random noise: on
        J1745−1640 the unmasked H2O region pulled the template RVs to ≈ −45 km/s (docs/methods.md)
    min_span_resel, max_span_resel
        Minimum and maximum length of a span for ccf/template_fit/forward, in resolution elements
    snr_window_fwhm
        Half-width of the neighbourhood used to estimate the SNR, in FWHM
    smooth_fwhm
        Gaussian smoothing (sigma = smooth_fwhm x FWHM / 2.355) applied before the information content is computed
    gap_factor, nan_gap_pix
        A step larger than ``gap_factor`` x the median step is a chip gap; NaN runs of at least ``nan_gap_pix``
        pixels are gaps
    exclude_species
        Line species never chosen automatically (H-alpha is chromospheric)
    max_lines
        Keep only the best N lines per method (None = all)
    max_regions
        Keep only the best N automatic regions of any method (None = all); overrides are added afterwards
    template_windows
        Windows for the template methods (ccf, template_fit, forward_mcmc): 'features' (default) uses windows of
        ±``template_window_resel`` resolution elements around catalogue features with ``model_fidelity ==
        'good'`` (atomic lines, CO bandheads), merged where they overlap, when R < ``template_windows_r_max``.
        Synthetic grids reproduce molecular bands (TiO, VO, CrH, FeH, H2O) poorly in late-M/L dwarfs, which
        shifts template RVs band by band.
        'full' uses every non-telluric span. From ``template_windows_r_max`` up the full spans are always used
        (at high R the forward model handles mismatch with many resolved lines)
    template_window_resel, template_windows_r_max
        Half-width of a feature window in resolution elements, and the R up to which 'features' applies
    """
    snr_min: float = 3.
    k_line: float = 2.5
    k_core: float = 1.
    intrinsic_kms: float = 20.
    cont_fwhm: float = 3.
    cont_gap_fwhm: float = 0.5
    edge_fwhm: float = 2.
    telluric: float | str = 1.
    telluric_corrected: bool = False
    min_span_resel: float = 30.
    max_span_resel: float = 2000.
    snr_window_fwhm: float = 10.
    smooth_fwhm: float = 0.5
    gap_factor: float = 5.
    nan_gap_pix: int = 3
    exclude_species: tuple[str, ...] = ('H I',)
    max_lines: int | None = None
    max_regions: int | None = None
    template_windows: str = 'features'
    template_window_resel: float = 10.
    template_windows_r_max: float = REGIME_EDGES[0]  # the low-R edge, where vsini is freed too

    @classmethod
    def from_config(cls, cfg: Any = None) -> 'SelectOptions':
        """
        Build options from a config section (attribute object or mapping)

        Config names are mapped as ``min_snr`` -> ``snr_min``, ``telluric_strictness`` -> ``telluric`` and
        ``continuum_fwhm`` -> ``cont_fwhm`` (``max_regions`` keeps its name), so ``Config().regions`` can be passed;
        any field of this class may also be given by its own name. Missing or None entries keep the defaults.
        """
        if cfg is None:
            return cls()
        alias = {'min_snr': 'snr_min', 'telluric_strictness': 'telluric', 'continuum_fwhm': 'cont_fwhm'}
        names = {f.name for f in dataclasses.fields(cls)}
        if isinstance(cfg, Mapping):
            def get(k):
                return cfg.get(k)
        else:
            def get(k):
                return getattr(cfg, k, None)
        kwargs = {}
        for key in [*names, *alias]:
            val = get(key)
            if val is not None:
                kwargs[alias.get(key, key)] = val
        return cls(**kwargs)


def options_for(cfg: Any) -> SelectOptions:
    """The selection options of a Config: its ``regions`` section and ``input.telluric_corrected`` (the one place
    every caller builds them)"""
    return dataclasses.replace(SelectOptions.from_config(cfg.regions),
                               telluric_corrected=bool(cfg.input.telluric_corrected))


# ---------------------------------------------------------------------------------------------------- statistics
def der_snr(flux: np.ndarray) -> float:
    """
    Robust SNR per pixel from the DER_SNR algorithm (Stoehr et al. 2008)

    The noise is the median of |2 f_i - f_(i-2) - f_(i+2)| scaled by 1.482602/sqrt(6), so smooth spectral structure
    cancels. Returns NaN with fewer than five finite pixels, and 0 for a non-positive median.
    """
    f = np.asarray(flux, dtype=float)
    f = f[np.isfinite(f)]
    if f.size < 5:
        return float('nan')
    signal = float(np.median(f))
    noise = 1.482602 / math.sqrt(6.) * float(np.median(np.abs(2. * f[2:-2] - f[:-4] - f[4:])))
    if signal <= 0.:
        return 0.
    return math.inf if noise == 0. else signal / noise


def rv_precision(wave: np.ndarray, flux_smooth: np.ndarray, snr: float) -> float:
    """
    Photon-noise RV precision [km/s] of a window (Bouchy et al. 2001)

    The per-pixel weight is W_i = (lambda_i dA_i/dlambda)^2 / var_i with photon noise var_i = A_i / snr^2 x A_c,
    where A_c is the median flux (so snr is the continuum SNR per pixel); sigma_RV = c / sqrt(sum W_i).
    Returns inf if the window has fewer than three usable pixels or no gradient.
    """
    ok = np.isfinite(flux_smooth) & (flux_smooth > 0.05 * np.nanmedian(flux_smooth))
    if ok.sum() < 3 or not np.isfinite(snr) or snr <= 0.:
        return math.inf
    grad = np.gradient(flux_smooth, wave)
    cont = float(np.nanmedian(flux_smooth[ok]))
    w = (wave[ok] * grad[ok]) ** 2 / (flux_smooth[ok] * cont) * snr ** 2
    total = float(np.sum(w))
    return C_KMS / math.sqrt(total) if total > 0. else math.inf


# ---------------------------------------------------------------------------------------------------- helpers
class _Context:
    """Everything derived once per spectrum"""

    def __init__(self, spec: Spectrum, opts: SelectOptions):
        self.spec, self.opts = spec, opts
        self.wave, self.flux = spec.wave, spec.flux
        step = float(np.median(np.diff(self.wave)))
        if spec.resolution:
            self.R = float(spec.resolution)
            self.r_note = 'given'
        else:
            self.R = estimate_resolution(self.wave)
            self.r_note = 'ESTIMATED from the pixel scale (resolution unknown)'
            log.warning('Spectrum has no resolution; assuming R~%.0f from the pixel scale', self.R)
        sigma_pix = max(opts.smooth_fwhm * float(np.median(self.wave)) / self.R / step * FWHM_TO_SIGMA, 0.5)
        good = np.isfinite(self.flux)
        filled = np.interp(self.wave, self.wave[good], self.flux[good]) if good.sum() >= 2 else np.full_like(
            self.flux, np.nan)
        self.smooth = np.where(good, gaussian_filter1d(filled, sigma_pix, mode='nearest'), np.nan)
        self.airmass = meta_airmass(spec.meta, 1., 'the telluric band depths that decide the masking')
        self.segments = self._segments()

    def fwhm(self, w: float) -> float:
        """Instrumental FWHM [Å] at ``w``"""
        return w / self.R

    def _segments(self) -> list[tuple[float, float]]:
        o, w = self.opts, self.wave
        good = np.isfinite(self.flux)
        steps = np.diff(w)
        big = steps > o.gap_factor * np.median(steps)
        # break points: after pixel i where there is a chip gap, or at NaN runs of >= nan_gap_pix pixels
        cut = np.zeros(len(w), dtype=bool)  # cut[i]: a break between i and i+1
        cut[:-1] |= big
        for (run,) in find_objects(label(~good)[0]):
            if run.stop - run.start >= o.nan_gap_pix:  # a long NaN run is a gap; shorter runs are simply left out
                cut[max(run.start - 1, 0):run.stop] = True
        segs: list[tuple[float, float]] = []
        start = 0
        for k in range(len(w)):
            if cut[k] or k == len(w) - 1:
                idx = np.arange(start, k + 1)
                idx = idx[good[idx]]
                if idx.size >= 5:
                    lo, hi = w[idx[0]], w[idx[-1]]
                    # a run of NaN shorter than the gap threshold does not split; a long run's pixels are not good
                    lo += o.edge_fwhm * self.fwhm(lo)
                    hi -= o.edge_fwhm * self.fwhm(hi)
                    if hi > lo:
                        segs.append((float(lo), float(hi)))
                start = k + 1
        return segs

    def covered(self, a: float, b: float) -> bool:
        return any(lo <= a and b <= hi for lo, hi in self.segments)

    def snr_low(self, snr: float) -> bool:
        return math.isnan(snr) or snr < self.opts.snr_min

    def snr(self, a: float, b: float) -> float:
        """Robust SNR in the neighbourhood [a, b] widened by the SNR window"""
        pad = self.opts.snr_window_fwhm * self.fwhm(0.5 * (a + b))
        m = (self.wave >= a - pad) & (self.wave <= b + pad)
        return der_snr(self.flux[m])

    def sigma_rv(self, a: float, b: float, snr: float) -> float:
        m = (self.wave >= a) & (self.wave <= b)
        return rv_precision(self.wave[m], self.smooth[m], snr)


def meta_airmass(meta: Any, default: float, use: str) -> float:
    """meta['airmass'], or `default` (an INFO line names its `use`) when absent; a malformed or < 1 value raises"""
    am = (meta or {}).get('airmass')
    if am is None:
        log.info('%s: no airmass in the header; %s assume airmass %.1f', (meta or {}).get('object', 'spectrum'),
                    use, default)
        return default
    try:
        x = float(am)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'malformed airmass {am!r} in the header') from exc
    if not x >= 1.:
        raise ValueError(f'invalid airmass {am!r} in the header (must be ≥ 1)')
    return x


def _tellurics(ctx: _Context, feats: Sequence[Feature], strict: float | None = None,
               min_depth: float | None = None) -> list[tuple[float, float, str]]:
    """
    Masked telluric intervals within the coverage

    By default for the configured strictness; ``strict`` overrides it, and ``min_depth`` masks (without padding) only
    bands whose airmass-scaled effective depth is at least that.
    """
    if strict is None:
        strict = _strictness(ctx.opts.telluric)
    if strict == 0.:
        return []
    threshold, pad_fwhm = _BASE_DEPTH / strict, 2. * max(strict - 1., 0.)
    if min_depth is not None:
        threshold, pad_fwhm = min_depth, 0.
    out = []
    for f in feats:
        if f.kind != 'telluric':
            continue
        eff = 1. - (1. - min(f.depth, 0.999)) ** ctx.airmass  # deeper at higher airmass
        if eff < threshold:
            continue
        lo = f.wmin - pad_fwhm * ctx.fwhm(f.wmin)
        hi = f.wmax + pad_fwhm * ctx.fwhm(f.wmax)
        if any(hi > s_lo and lo < s_hi for s_lo, s_hi in ctx.segments):
            out.append((lo, hi, f.name))
    return out


IN_TELLURIC = 'in unmasked telluric band(s)'  # in the reason of a region that overlaps one


def _note_tellurics(ctx: _Context, feats: Sequence[Feature], masks, method: str, region: Region) -> Region:
    """
    `region`, with the catalogue telluric bands it overlaps but that are not masked (too weak for the threshold)
    named in its reason and logged: their lines stay in the fit, fixed in the observatory frame, and distort the
    stellar profiles by an amount that changes as the stellar lines shift across them, so the RV bias depends on
    the RV (e.g. H2O 8200 under the Na I doublet); `_warn_tellurics` says so once for uncorrected input.
    """
    masked = {m[2] for m in masks}
    hits = [f for f in feats if f.kind == 'telluric' and f.name not in masked
            and f.wmax > region.wmin and f.wmin < region.wmax]
    if not hits:
        return region
    bands = ', '.join(f'{f.name} (depth ~{1. - (1. - min(f.depth, 0.999)) ** ctx.airmass:.2f} at airmass '
                      f'{ctx.airmass:.2f})' for f in hits)
    corrected = ctx.opts.telluric_corrected
    log.info('%s region %s lies in the unmasked telluric band(s) %s: its %s stay in the fit', method, region.name,
             bands, 'correction residuals' if corrected else 'telluric lines')
    return dataclasses.replace(region, reason=f'{region.reason}; {IN_TELLURIC} {bands}')


def _warn_tellurics(result: Mapping[str, Sequence[Region]]) -> None:
    """One WARNING for a spectrum that is not telluric-corrected and has regions in unmasked telluric bands"""
    hits = sorted({line for regs in result.values() for r in regs if IN_TELLURIC in r.reason
                   for line in r.name.removeprefix('BAND ').removeprefix('CCF ').split('+')})
    if hits:
        log.warning("The Earth's atmosphere also absorbs, weakly, in %s: unless the spectrum is telluric-corrected "
                    'this can shift those RVs by a few km/s (up to ~1-4 km/s for the Na I doublet at R ~2600). If it '
                    'is corrected, say so: input.telluric_corrected = true, or --telluric-corrected', ', '.join(hits))


def _overlaps(a: float, b: float, intervals: Iterable[tuple[float, float, str]]) -> str | None:
    for lo, hi, name in intervals:
        if b > lo and a < hi:
            return name
    return None


def _line_window(ctx: _Context, f: Feature) -> tuple[float, float]:
    o = ctx.opts
    fwhm = ctx.fwhm(f.wave_vac)
    if f.core_only:
        half = o.k_core * fwhm
    else:
        half = o.k_line * fwhm + f.wave_vac * o.intrinsic_kms / C_KMS
    return f.wave_vac - half, f.wave_vac + half


def _continuum(ctx: _Context, wmin: float, wmax: float, avoid: Sequence[tuple[float, float, str]]
               ) -> tuple[tuple[float, float], ...]:
    """Feature-free continuum windows either side of a line window"""
    o = ctx.opts
    fw = ctx.fwhm(0.5 * (wmin + wmax))
    width, gap = o.cont_fwhm * fw, o.cont_gap_fwhm * fw
    out = []
    for side in (-1, 1):
        for shift in range(4):
            if side < 0:
                hi = wmin - gap - shift * width
                lo = hi - width
            else:
                lo = wmax + gap + shift * width
                hi = lo + width
            if ctx.covered(lo, hi) and _overlaps(lo, hi, avoid) is None:
                out.append((float(lo), float(hi)))
                break
    return tuple(sorted(out))


def _rejected(f: Feature, teff: float | None, ctx: _Context) -> str | None:
    """Why a feature is not used at this Teff and R (excluded species, Teff prior, R < r_min), else None"""
    if f.species in ctx.opts.exclude_species:
        return 'excluded species'
    if not f.teff_ok(teff):
        return 'Teff prior'
    return 'R < r_min' if ctx.R < f.r_min else None


def _feature_list(feats: Sequence[Feature], lo: float, hi: float, teff: float | None, ctx: _Context) -> list[str]:
    """Names of non-telluric catalogue features passing the R and Teff filters that fall in [lo, hi]"""
    names = []
    for f in feats:
        if f.kind == 'telluric' or _rejected(f, teff, ctx):
            continue
        a, b = f.span
        if b >= lo and a <= hi:
            names.append(f.name)
    return names


def _default_kind(method: str) -> str:
    return 'line' if method in LINE_METHODS else ('telluric' if method in TELLURIC_METHODS else 'band')


def _avoid_windows(ctx: _Context, masks) -> list[tuple[float, float, str]]:
    """Windows (all catalogue lines plus masked tellurics) that continuum windows must avoid"""
    out = []
    for f in features():
        if f.kind == 'line':
            a, b = _line_window(ctx, f)
            out.append((a - ctx.fwhm(f.wave_vac), b + ctx.fwhm(f.wave_vac), f.name))
    return out + list(masks)


def _make_override(item: Any, method: str, ctx: _Context, masks) -> Region | None:
    """
    Turn one override entry (Region, mapping or (wmin, wmax)) into a Region clipped to the coverage

    A line override without a centre takes it from the catalogue entry of the same name; failing that a
    `ValueError` is raised. A line override without continuum windows gets feature-free ones.
    """
    kind = _default_kind(method)
    if isinstance(item, Region):
        d = dict(name=item.name, kind=item.kind, wmin=item.wmin, wmax=item.wmax, centre=item.centre,
                 continuum=item.continuum)
    elif isinstance(item, Mapping):
        d = dict(item)
        d.setdefault('kind', kind)
        if 'name' not in d and 'wmin' in d and 'wmax' in d:
            d['name'] = f"{method} {d['wmin']:.0f}-{d['wmax']:.0f}"
    else:
        wmin, wmax = (float(x) for x in item)
        d = dict(name=f'{method} {wmin:.0f}-{wmax:.0f}', kind=kind, wmin=wmin, wmax=wmax)
    for key in ('name', 'wmin', 'wmax'):
        if key not in d:
            raise ValueError(f"override for {method!r} lacks {key!r}: {d}")
    extra = set(d) - {'name', 'kind', 'wmin', 'wmax', 'centre', 'continuum', 'reason', 'remove'}
    if extra:
        raise ValueError(f'override for {method!r} region {d["name"]!r} has unknown keys {sorted(extra)}')
    centre = d.get('centre')
    if d['kind'] == 'line' and centre is None:
        match = [f for f in features() if f.kind == 'line' and f.name == d['name']]
        if not match:
            raise ValueError(f"line override {d['name']!r} for {method!r} needs a 'centre' (it is not a catalogue "
                             'line name)')
        centre = match[0].wave_vac
    lo, hi = max(float(d['wmin']), ctx.wave[0]), min(float(d['wmax']), ctx.wave[-1])
    if hi <= lo:
        log.warning('Override region %s (%.1f-%.1f A) lies outside the coverage (%.1f-%.1f A); dropped',
                    d['name'], d['wmin'], d['wmax'], ctx.wave[0], ctx.wave[-1])
        return None
    if (lo, hi) != (float(d['wmin']), float(d['wmax'])):
        log.warning('Override region %s clipped to the coverage: %.1f-%.1f A', d['name'], lo, hi)
    cont = tuple((float(c[0]), float(c[1])) for c in d.get('continuum', ()))
    if d['kind'] == 'line' and not cont:
        cont = _continuum(ctx, lo, hi, [w for w in _avoid_windows(ctx, masks) if w[2] != d['name']])
    return Region(str(d['name']), str(d['kind']), float(lo), float(hi), None if centre is None else float(centre),
                  cont, 'user override')


def _apply_overrides(auto: list[Region], entries: Sequence[Any], method: str, ctx: _Context, masks
                     ) -> list[Region]:
    """Apply override entries on top of the automatic regions: replace by name, add, or remove"""
    regs = list(auto)
    for item in entries:
        if isinstance(item, Mapping) and item.get('remove'):
            name = item.get('name')
            keep = [r for r in regs if r.name != name]
            if len(keep) == len(regs):
                log.warning('%s: cannot remove region %r (not selected)', method, name)
            regs = keep
            continue
        new = _make_override(item, method, ctx, masks)
        if new is None:
            continue
        idx = next((i for i, r in enumerate(regs) if r.name == new.name), None)
        if idx is None:
            regs.append(new)
        else:
            regs[idx] = new
    return regs


# ---------------------------------------------------------------------------------------------------- per method
def _select_lines(ctx: _Context, feats: Sequence[Feature], masks, teff, drops: Counter,
                  strict: float | None = None) -> list[Region]:
    o = ctx.opts
    lines = [f for f in feats if f.kind == 'line']
    avoid = _avoid_windows(ctx, masks)  # all catalogue lines and the masks: continuum windows stay feature-free
    mode = _strictness(o.telluric) if strict is None else strict
    cands = []
    for f in lines:
        a, b = _line_window(ctx, f)
        why = cat = (_rejected(f, teff, ctx) or (None if f.line_centring else 'not for line centring')
                     or (None if ctx.covered(a, b) else 'outside coverage'))
        if why is None:
            half = (0. if mode < 0.75 else o.k_core * ctx.fwhm(f.wave_vac) if mode < 1.5 else b - f.wave_vac)
            hit = _overlaps(f.wave_vac - half, f.wave_vac + half, masks)
            if hit:
                why, cat = f'telluric ({hit})', 'telluric'
        if why is None:
            snr = ctx.snr(a, b)
            if ctx.snr_low(snr):
                why, cat = f'SNR {snr:.1f} < {o.snr_min:g}', 'SNR'
            else:
                cands.append((f, a, b, snr))
        if why:
            drops[cat] += 1
            log.debug('line %s dropped: %s', f.name, why)
    ranked = []
    for f, a, b, snr in cands:
        sig = ctx.sigma_rv(a, b, snr)
        ranked.append((sig, f, a, b, snr))
    ranked.sort(key=lambda t: t[0])
    if o.max_lines is not None:
        ranked = ranked[:o.max_lines]
    regions = []
    for sig, f, a, b, snr in ranked:
        cont = _continuum(ctx, a, b, [w for w in avoid if w[2] != f.name])
        width = 'core-only' if f.core_only else f'+-{o.k_line:g} FWHM + {o.intrinsic_kms:g} km/s'
        reason = (f'{f.species} line, Teff {f.teff_min:.0f}-{f.teff_max:.0f} K, R {ctx.R:.0f} >= {f.r_min:.0f}; '
                  f'window {width}; SNR {snr:.1f}; sigma_RV~{sig:.2f} km/s (Bouchy)'
                  f'; {len(cont)} continuum window(s)')
        regions.append(Region(f.name, 'line', float(a), float(b), float(f.wave_vac), cont, reason))
        log.debug('line %s selected: %s', f.name, reason)
    return regions


def _split_spans(ctx: _Context, masks) -> list[tuple[float, float]]:
    """Coverage minus masked tellurics, as spans of at least min_span_resel resolution elements, chunked"""
    o = ctx.opts
    spans = []
    for lo, hi in _split_spans_any(ctx, masks):
        n = ctx.R * math.log(hi / lo)
        if n < o.min_span_resel:
            continue
        k = max(1, math.ceil(n / o.max_span_resel))
        edges = np.exp(np.linspace(math.log(lo), math.log(hi), k + 1))
        edges[0], edges[-1] = lo, hi  # no rounding error at the ends
        spans.extend((float(edges[i]), float(edges[i + 1])) for i in range(k))
    return spans


def _select_spans(ctx: _Context, feats: Sequence[Feature], masks, teff, method: str, drops: Counter) -> list[Region]:
    kind = 'ccf' if method == 'ccf' else 'band'
    out = []
    for lo, hi in _split_spans(ctx, masks):
        snr = ctx.snr(lo, hi)
        if ctx.snr_low(snr):
            drops['SNR'] += 1
            log.debug('span %.0f-%.0f dropped: SNR %.1f', lo, hi, snr)
            continue
        sig = ctx.sigma_rv(lo, hi, snr)
        names = _feature_list(feats, lo, hi, teff, ctx)
        n = ctx.R * math.log(hi / lo)
        shown = ', '.join(names[:6]) + (f' (+{len(names) - 6} more)' if len(names) > 6 else '')
        reason = (f'non-telluric span of {n:.0f} resolution elements, SNR {snr:.1f}, sigma_RV~{sig:.2f} km/s '
                  f'(Bouchy); features: {shown or "none catalogued"}')
        out.append((sig, Region(f'{kind.upper()} {lo:.0f}-{hi:.0f}', kind, lo, hi,
                                None, (), reason)))
    out.sort(key=lambda t: t[0])
    return [r for _, r in out]


def _select_feature_windows(ctx: _Context, feats: Sequence[Feature], masks, teff, method: str,
                            drops: Counter) -> list[Region]:
    """Windows around well-modelled catalogue features (model_fidelity 'good'), merged, outside telluric masks"""
    o = ctx.opts
    kind = 'ccf' if method == 'ccf' else 'band'
    wins = []
    for f in feats:
        if f.kind == 'telluric' or f.model_fidelity != 'good':
            continue
        why = _rejected(f, teff, ctx)
        if why:
            drops[why] += 1
            continue
        a, b = (f.wave_vac, f.wave_vac) if f.kind in ('line', 'bandhead') and math.isfinite(f.wave_vac) else (
            f.wmin, f.wmax)
        if f.kind == 'bandhead' and math.isfinite(f.wmax):
            b = f.wmax
        half = o.template_window_resel * ctx.fwhm(0.5 * (a + b))
        wins.append([a - half, b + half, [f.name], [0.5 * (a + b)]])
    wins.sort(key=lambda w: w[0])
    merged: list[list] = []
    for w in wins:
        if merged and w[0] <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], w[1])
            merged[-1][2] += w[2]
            merged[-1][3] += w[3]
        else:
            merged.append(w)
    spans = _split_spans_any(ctx, masks)
    out = []
    for lo0, hi0, names, centres in merged:
        for slo, shi in spans:
            lo, hi = max(lo0, slo), min(hi0, shi)
            if hi <= lo:
                continue
            # a feature too close to an edge clipped by a mask cannot be shifted fairly within the window
            clipped = [e for e, was in ((lo, lo > lo0), (hi, hi < hi0)) if was]
            if any(abs(c - e) < _EDGE_RESEL * ctx.fwhm(c) for c in centres if lo <= c <= hi for e in clipped):
                drops['feature at a masked edge'] += 1
                continue
            if ctx.R * math.log(hi / lo) < o.template_window_resel:  # less than half a nominal window left
                drops['window masked'] += 1
                continue
            snr = ctx.snr(lo, hi)
            if ctx.snr_low(snr):
                drops['SNR'] += 1
                continue
            sig = ctx.sigma_rv(lo, hi, snr)
            label = '+'.join(names)
            reason = (f'feature window {label} (+-{o.template_window_resel:g} resolution elements; model_fidelity '
                      f'good: atomic/CO features, which synthetic grids reproduce well, unlike molecular bands); '
                      f'SNR {snr:.1f}, sigma_RV~{sig:.2f} km/s (Bouchy)')
            # continuum windows: the outer cont_fwhm resolution elements at each end (for a linear continuum)
            c = o.cont_fwhm * ctx.fwhm(0.5 * (lo + hi))
            cont = ((float(lo), float(lo + c)), (float(hi - c), float(hi))) if hi - lo > 3 * c else ()
            out.append((sig, Region(f'{kind.upper()} {label}', kind, float(lo),
                                    float(hi), None, cont, reason)))
    out.sort(key=lambda t: t[0])
    return [r for _, r in out]


def _split_spans_any(ctx: _Context, masks) -> list[tuple[float, float]]:
    """Coverage minus masked tellurics, without a minimum length"""
    pieces = []
    for lo, hi in ctx.segments:
        cuts = sorted((max(a, lo), min(b, hi)) for a, b, _ in masks if b > lo and a < hi)
        start = lo
        for a, b in cuts:
            if a > start:
                pieces.append((start, a))
            start = max(start, b)
        if hi > start:
            pieces.append((start, hi))
    return pieces


def _select_telluric(ctx: _Context, feats: Sequence[Feature], drops: Counter) -> list[Region]:
    out = []
    for f in feats:
        if f.kind != 'telluric':
            continue
        if ctx.R < f.r_min:
            drops['R < r_min'] += 1
            continue
        pieces = [(max(f.wmin, lo), min(f.wmax, hi)) for lo, hi in ctx.segments if f.wmax > lo and f.wmin < hi]
        if not pieces:
            continue
        lo, hi = max(pieces, key=lambda p: p[1] - p[0])
        if ctx.R * math.log(hi / lo) < ctx.opts.min_span_resel / 3.:
            drops['too short'] += 1
            continue
        snr = ctx.snr(lo, hi)
        if ctx.snr_low(snr):
            drops['SNR'] += 1
            continue
        sig = ctx.sigma_rv(lo, hi, snr)
        part = '' if (lo, hi) == (f.wmin, f.wmax) else ' (partly covered)'
        reason = (f'telluric {f.species} band as wavelength reference{part}; R {ctx.R:.0f} >= {f.r_min:.0f}; '
                  f'SNR {snr:.1f}')
        out.append((sig, Region(f.name, 'telluric', float(lo), float(hi), None, (), reason)))
    out.sort(key=lambda t: t[0])
    return [r for _, r in out]


# ---------------------------------------------------------------------------------------------------- public
def select(spectrum: Spectrum, *, teff: float | None = None, methods: Iterable[str],
           overrides: Mapping[str, Sequence[Any]] | None = None,
           options: Any = None) -> dict[str, list[Region]]:
    """
    ``{method: [Region, ...]}`` for a vacuum spectrum, best (smallest photon-noise σ_RV) first.

    'linecentre' gets line windows with continuum, 'telluric_ref' telluric bands, every other method non-telluric
    spans. A spectrum without a resolution has it estimated from the pixel scale. Features whose Teff range
    excludes `teff` [K] are dropped (None: no prior). `overrides` maps a method to entries applied on top: a
    mapping ``{'name', 'kind', 'wmin', 'wmax'[, 'centre', 'continuum']}`` (adds, or replaces the region of that
    name), ``{'name', 'remove': True}``, a `Region` or a ``(wmin, wmax)`` tuple, clipped to the coverage (wholly
    uncovered ones are dropped with a warning); a 'linecentre' entry without a centre takes the catalogue line's,
    else raises `ValueError`. `options` is a `SelectOptions` or config-style names (`SelectOptions.from_config`).
    A method with nothing usable gets an empty list and a warning; missing bands never raise.
    """
    opts = options if isinstance(options, SelectOptions) else SelectOptions.from_config(options)
    methods = list(methods)
    overrides = dict(overrides or {})
    ctx = _Context(spectrum, opts)
    feats = features()
    result: dict[str, list[Region]] = {}
    if not ctx.segments:
        log.warning('No usable coverage in %s (all NaN or too short); no regions selected',
                    spectrum.source or 'spectrum')
        return {m: [] for m in methods}
    masks = _tellurics(ctx, feats)
    line_strict = None
    span_masks = masks
    if opts.telluric_corrected and masks:
        # only the O2 bands (stable, well corrected) are relaxed, and only for line regions
        line_strict = _strictness(opts.telluric) * _CORRECTED_SCALE
        o2 = {f.name for f in feats if f.kind == 'telluric' and f.species in _RELAXED_SPECIES}
        line_masks = ([m for m in masks if m[2] not in o2]
                      + [m for m in _tellurics(ctx, feats, strict=line_strict) if m[2] in o2])
        log.info('Spectrum is telluric-corrected: O2 line masking x%.2f (%d band(s) masked for lines); ccf/fit '
                 'spans keep every telluric mask (%d)', _CORRECTED_SCALE, len(line_masks), len(span_masks))
    else:
        line_masks = masks
    if opts.template_windows not in TEMPLATE_WINDOW_MODES:
        raise ValueError(f'template_windows must be one of {TEMPLATE_WINDOW_MODES}, not {opts.template_windows!r}')
    use_features = opts.template_windows == 'features' and ctx.R < opts.template_windows_r_max
    if any(m in TEMPLATE_METHODS for m in methods):
        if use_features:
            log.info('Template methods use feature windows (+-%g resolution elements around atomic/CO features): '
                     'synthetic grids reproduce molecular bands poorly in late-M/L dwarfs at R %.0f < %.0f '
                     '(regions.template_windows = "full" to use every non-telluric span)',
                     opts.template_window_resel, ctx.R, opts.template_windows_r_max)
        else:
            log.info('Template methods use the full non-telluric spans (template_windows=%s, R %.0f)',
                     opts.template_windows, ctx.R)
    cov = ', '.join(f'{a:.0f}-{b:.0f}' for a, b in ctx.segments)
    log.info('Region selection: usable coverage %s A, R=%.0f (%s), telluric=%s (%d band(s) masked), Teff prior %s',
             cov, ctx.R, ctx.r_note, opts.telluric, len(masks), 'none' if teff is None else f'{teff:.0f} K')
    for name, lo, hi in ((m[2], m[0], m[1]) for m in masks):
        log.debug('telluric mask %s: %.1f-%.1f A', name, lo, hi)
    for method in methods:
        drops: Counter = Counter()
        if method in LINE_METHODS:
            regs = _select_lines(ctx, feats, line_masks, teff, drops, line_strict)
        elif method in TELLURIC_METHODS:
            regs = _select_telluric(ctx, feats, drops)
        else:
            regs = []
            if method in TEMPLATE_METHODS and use_features:
                regs = _select_feature_windows(ctx, feats, span_masks, teff, method, drops)
                if not regs:
                    log.warning('%s: no usable well-modelled feature windows; falling back to the full spans', method)
            if not regs:
                regs = _select_spans(ctx, feats, span_masks, teff, method, drops)
        if opts.max_regions is not None:
            regs = regs[:opts.max_regions]
        how = 'auto'
        if overrides.get(method):
            regs = _apply_overrides(regs, overrides[method], method, ctx,
                                    line_masks if method in LINE_METHODS else span_masks)
            how = 'auto + overrides'
        if method not in TELLURIC_METHODS:
            regs = [_note_tellurics(ctx, feats, line_masks if method in LINE_METHODS else span_masks, method, r)
                    for r in regs]
        result[method] = regs
        if not regs:
            log.warning('%s: no usable regions (%s)', method, dict(drops) or 'none available in the coverage')
        log.info('%s (%s): %d region(s): %s%s', method, how, len(regs), ', '.join(r.name for r in regs[:8]) +
                 (' ...' if len(regs) > 8 else ''), f'; dropped {dict(drops)}' if drops else '')
        for r in regs:
            log.debug('  %s [%s] %.2f-%.2f: %s', r.name, r.kind, r.wmin, r.wmax, r.reason)
    if not opts.telluric_corrected and 'telluric_absorption' not in spectrum.meta:
        _warn_tellurics(result)
    return result


def signal_refusal(spectrum: Spectrum, *, teff: float | None, method: str, options: SelectOptions) -> str | None:
    """Why `method` has no regions when the S/N threshold alone empties its selection, else None"""
    anything = dataclasses.replace(options, snr_min=-math.inf)
    if select(spectrum, teff=teff, methods=[method], options=options)[method] \
            or not select(spectrum, teff=teff, methods=[method], options=anything)[method]:
        return None
    return (f'too little signal: the S/N is {der_snr(spectrum.flux):.1f} per pixel (median), and no region reaches the '
            f'{options.snr_min:g} that a measurement needs (regions.min_snr)')


def prior_refusal(spectrum: Spectrum, *, teff: float | None, method: str, options: Any = None) -> str | None:
    """
    Why `method` has no regions when the Teff prior alone empties its selection: the prior and the features it
    drops with their catalogue Teff ranges. None without a prior, if the method has regions with it, or if it has
    none without it either.
    """
    if teff is None or select(spectrum, teff=teff, methods=[method], options=options)[method]:
        return None
    free = select(spectrum, teff=None, methods=[method], options=options)[method]
    if not free:
        return None
    feats = {f.name: f for f in features()}
    named = [f'{r.name} ({feats[r.name].teff_min:.0f}-{feats[r.name].teff_max:.0f} K)' if r.name in feats
             else r.name for r in free]
    return (f'the Teff prior {teff:.0f} K (templates.teff_prior) drops every feature {method} needs: '
            f'{", ".join(named)}; set a prior inside their Teff ranges or disable {method}')
