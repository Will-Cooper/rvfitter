"""
Line centring: per line window, a σ-weighted least-squares fit of m(λ) = (c₀ + c₁ x) · (1 − W φ(λ − λ_c)), with
x = λ − λ_rest, λ_c = λ_rest D(v) (D the relativistic Doppler factor) and φ an area-normalised Gaussian,
Lorentzian or Voigt profile (`scipy.special.voigt_profile`). By default all three are fitted and each line keeps
the one that describes it best (`_fit_profile`). The fit uses the line window (the core the catalogue
gives; pressure-broadened alkali lines get core-only windows) and the region's continuum windows. The error is
the covariance of v scaled by √max(1, χ²/ν). With `joint`, every line shares one v (the multi-feature fit).

At high R (`_common.range_resolved`) a line window at rest is narrower than the star's velocity and than the line
itself. There every line is first searched over `rv_min`-`rv_max` for the one velocity they share (`_at_star`:
absorption at the NIST wavelengths, no template), and its window is moved to it and widened to the width found.
Below it the lines are fitted at rest, and their windows moved to the velocity they give until it settles (`_follow`).

By default the method is model-free: the RVs come from the NIST rest wavelengths alone, with no template
involvement, so it is the template-independent cross-check of the template methods. With `shape_correction`
(opt-in) each line's RV is corrected for the bias of the profile fit on the line's real, asymmetric or blended
shape: the template nearest the priors, at the spectrum's R on its pixels, noise-free and unshifted, is fitted
exactly like the data, its RV (truth 0) is subtracted, and the standard deviation of that offset over the
template and its ±1 Teff-step grid neighbours is added in quadrature to the error. The method then depends on
the template models (logged at INFO).

A resolving power below `_common.min_resolution` (the smallest catalogue r_min of the lines) is refused; an unknown
R is estimated by the template fit first (WARNING), as for the template methods.
"""
import logging
from collections.abc import Callable, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import voigt_profile

from .. import broadening
from ..constants import C_KMS
from ..features import features
from ..types import MethodResult, NoVelocityError, Region, Spectrum
from . import _common as C

__all__ = ['measure', 'DEFAULTS', 'PROFILES']

log = logging.getLogger(__name__)

METHOD = 'linecentre'
PROFILES = {'gaussian': ('sigma',), 'lorentzian': ('gamma',), 'voigt': ('sigma', 'gamma')}  # free widths [Å]
BEST = 'best'  # every profile is fitted, and each line keeps the one that describes it best
DEFAULTS: dict[str, Any] = dict(
    profile=BEST,  # 'best' | 'gaussian' | 'lorentzian' | 'voigt'
    rv_min=-500., rv_max=500.,  # the velocity search at high R [km/s]
    joint=False,  # one RV shared by every line (per-line depth, widths and continuum)
    outlier_k=5.,  # gross-outlier rejection among lines (0: off)
    shape_correction=False,  # subtract the template-calibrated per-line fit bias (makes the method model-dependent)
)
# [km/s] the widest line of the search: an alkali line's core. Wider windows reach its blends, which moved Na I 8185 and
# 8197 by -5 and +3 km/s on noise-free models of 1800-2600 K (now within about 1, and 2 at R 8900)
MAX_FWHM = 60.
# [σ] a line must stand out this far of the star's own spectrum around it, else it may be a molecular band, so that no
# line needs a list of spectral types. Of 0, 3, 4 and 5, 4 kept the RVs of 489 public spectra at R 2602 closest to those
# of the same star at full R; 5 loses a quarter of the late M dwarfs
STANDS_OUT = 4.
AROUND = 3000.  # [km/s] how far around a line its surroundings reach
BLENDED = 100.  # [km/s] surroundings this close to a catalogue line are not used
DETECTION = 5.  # [σ] a weaker line is not there, and its fit takes any dip of the window (√Δχ², as `C.joint_velocity`)
FOLLOW_STEPS = 6  # at low R, the most times the windows are moved to the lines' velocity
_EDGE_FRAC = 0.01  # v within this fraction of its range from a bound: at the edge of the line window


def _velocity(ratio: float | np.ndarray) -> float | np.ndarray:
    """Radial velocity [km/s] for λ_obs / λ_rest (the inverse of `broadening.doppler_factor`)"""
    r2 = np.asarray(ratio, float) ** 2
    return C_KMS * (r2 - 1.) / (r2 + 1.)


@dataclass
class _Line:
    """A line's used pixels (line window and continuum windows), flux and σ divided by the continuum level"""
    region: Region
    wave: np.ndarray
    flux: np.ndarray
    sigma: np.ndarray
    core: np.ndarray  # pixels in the line window
    p0: tuple[float, float, float, float]  # initial W, width, c0, c1
    v0: float
    v_bounds: tuple[float, float]


def _stands_out(spectrum: Spectrum, region: Region, masks: Sequence[Region], resolution: float
                ) -> tuple[np.ndarray, np.ndarray]:
    """
    How far an absorption line at the velocities (first array, km/s) stands out of the star's own spectrum around it
    (second array, σ); NaN where too little of it is covered

    The depth of a window of ± 1 FWHM against its two sides is measured at the line and everywhere within `AROUND` of
    it, away from other catalogue lines. The scatter of those depths, less that of the photon noise (`DETECTION` deals
    with it), is what the star's molecular bands do; a line has to beat it. A band at the wavelength of a line can be
    deep, but it does not stand out of its like. inf where the spectrum around the line is smooth within the noise.
    """
    fwhm = float(np.hypot(C_KMS / resolution, MAX_FWHM))
    reach = (AROUND + 3. * fwhm) / C_KMS
    span = replace(region, wmin=region.centre * (1. - reach), wmax=region.centre * (1. + reach))
    p = C.prepare(spectrum, span, masks)
    v, flux = _velocity(p.wave[p.mask] / region.centre), p.flux[p.mask]
    variance = p.sigma[p.mask] ** 2 if p.sigma_known else np.zeros(len(flux))
    trial = np.arange(-AROUND, AROUND + 1., fwhm / 5.)

    def mean(lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
        """The mean flux between trial + lo and trial + hi FWHM, and its variance"""
        a, b = np.searchsorted(v, trial + lo * fwhm), np.searchsorted(v, trial + hi * fwhm)
        n = np.where(b - a >= 3, b - a, np.nan)
        return tuple((np.r_[0., np.cumsum(x)][b] - np.r_[0., np.cumsum(x)][a]) / k
                     for x, k in ((flux, n), (variance, n ** 2)))
    (core, var_core), *sides = mean(-1., 1.), mean(-3., -1.5), mean(1.5, 3.)
    level = 0.5 * (sides[0][0] + sides[1][0])
    ratio = core / level
    noise = (var_core + ratio ** 2 * 0.25 * (sides[0][1] + sides[1][1])) / level ** 2  # variance of the depth
    lines = [float(_velocity(f.wave_vac / region.centre)) for f in features() if f.kind == 'line']
    at_line = np.min(np.abs(trial[:, None] - np.array([*lines, 0.])), axis=1) < BLENDED + fwhm
    around = ~at_line & np.isfinite(ratio)
    if around.sum() < 10:
        return trial, np.full(len(trial), np.nan)
    middle = float(np.median(ratio[around]))
    scatter = 1.4826 * float(np.median(np.abs(ratio[around] - middle)))
    bands = float(np.sqrt(max(scatter ** 2 - float(np.median(noise[around])), 0.)))
    return trial, (middle - ratio) / bands if bands > 0. else np.full(len(trial), np.inf)


def _core_pixels(profile: str) -> int:
    """The fewest line pixels a profile can be fitted to: its v, W and widths come from them"""
    return 2 + len(PROFILES[profile])


def _line(spectrum: Spectrum, region: Region, masks: Sequence[Region]) -> _Line:
    """The pixels of a line and its initial parameters; ValueError if it cannot be fitted"""
    if region.centre is None:
        raise ValueError('no rest wavelength')
    if not region.continuum:
        raise ValueError('no continuum windows')
    windows = [(region.wmin, region.wmax), *region.continuum]
    span = replace(region, wmin=min(w[0] for w in windows), wmax=max(w[1] for w in windows))
    p = C.prepare(spectrum, span, masks)
    core = (p.wave >= region.wmin) & (p.wave <= region.wmax)
    cont = C.in_any(p.wave, region.continuum) & ~core
    use = p.mask & (core | cont)
    n_core, n_cont = int((use & core).sum()), int((use & cont).sum())
    if n_core < _core_pixels('gaussian') or n_cont < 2:
        raise ValueError(f'{n_core} usable line pixels and {n_cont} continuum pixels')
    wave, flux = p.wave[use], p.flux[use]
    sigma = p.sigma[use] if p.sigma_known else np.ones(len(wave))
    core, cont = core[use], cont[use]
    x = wave - region.centre
    c1, c0 = np.polyfit(x[cont], flux[cont], 1, w=1. / sigma[cont])
    level = c0 + c1 * x
    if not np.all(level > 0):
        raise ValueError('non-positive continuum')
    scale = float(np.median(level))
    depth = np.clip(1. - flux[core] / level[core], 0., None)
    ew = float(np.sum(depth * np.gradient(wave)[core]))
    width0 = (region.wmax - region.wmin) / 6.
    v_bounds = (float(_velocity(region.wmin / region.centre)), float(_velocity(region.wmax / region.centre)))
    v0 = float(_velocity(wave[core][np.argmin(flux[core] / level[core])] / region.centre))
    return _Line(region, wave, flux / scale, sigma / scale, core,
                 (max(ew, 1e-3 * width0), width0, c0 / scale, c1 / scale), v0, v_bounds)


def _absorption_scan(p: C.Prepared, centres: Sequence[float], rv: np.ndarray, fwhms: np.ndarray
                     ) -> tuple[np.ndarray, np.ndarray]:
    """
    χ² [velocity] of a quadratic continuum with a Gaussian absorption line at every rest wavelength of `centres`, all
    of one width, and the best width [km/s FWHM] at each velocity; without absorption in every line, the continuum's χ²
    """
    w, f = p.wave[p.mask], p.flux[p.mask]
    s = p.sigma[p.mask] if p.sigma_known else np.ones(len(w))
    x = (w - w.mean()) / np.ptp(w)
    cont = np.vander(x, 3) / s[:, None]
    y = f / s
    flat = float(np.sum((y - cont @ np.linalg.lstsq(cont, y, rcond=None)[0]) ** 2))
    velocity = np.array([_velocity(w / c) for c in centres])
    chi2, width = np.full(len(rv), flat), np.full(len(rv), fwhms[0])
    for i, v in enumerate(rv):
        for fwhm in fwhms:
            lines = np.exp(-4. * np.log(2.) * ((velocity - v) / fwhm) ** 2)
            if not np.all(lines.max(axis=1) > 0.5):  # no pixels in the core of a line
                continue
            a = np.column_stack([cont, -(lines / s).T])
            coef = np.linalg.lstsq(a, y, rcond=None)[0]
            c = float(np.sum((y - a @ coef) ** 2))
            if np.all(coef[3:] > 0) and c < chi2[i]:
                chi2[i], width[i] = c, fwhm
    return chi2, width


def _at_star(spectrum: Spectrum, lines: Sequence[Region], masks: Sequence[Region], resolution: float,
             rv_min: float, rv_max: float) -> list[Region]:
    """
    The line regions moved to the velocity that the lines show together and widened to the width of each line there

    Lines within reach of each other over the search range are fitted together, since one would be found at the
    other's place. ValueError if no velocity stands out (`_common.joint_velocity`).
    """
    fwhm = C_KMS / resolution
    rv = np.arange(rv_min, rv_max + 1e-9, fwhm / 3.)
    fwhms = np.geomspace(fwhm, max(MAX_FWHM, 2. * fwhm), 6)
    lo, hi = broadening.doppler_factor(rv_min - MAX_FWHM), broadening.doppler_factor(rv_max + MAX_FWHM)
    groups: list[list[Region]] = []
    for r in sorted((r for r in lines if r.centre is not None), key=lambda r: r.centre):
        if groups and r.centre * lo < groups[-1][-1].centre * hi:
            groups[-1].append(r)
        else:
            groups.append([r])
    scans, n_pix, kept = [], [], []
    for g in groups:
        span = replace(g[0], wmin=g[0].centre * lo, wmax=g[-1].centre * hi)
        try:
            p = C.prepare(spectrum, span, masks)
        except ValueError as err:
            log.warning('%s: skipping %s (%s)', METHOD, ', '.join(r.name for r in g), err)
            continue
        if p.mask.sum() < 10 * len(g):
            log.warning('%s: skipping %s (%d usable pixels)', METHOD, ', '.join(r.name for r in g), p.mask.sum())
            continue
        scans.append(_absorption_scan(p, [r.centre for r in g], rv, fwhms))
        n_pix.append(int(p.mask.sum()))
        kept.append(g)
    if not kept:
        raise ValueError('no line has usable pixels over the velocity search range')
    try:
        v = float(np.mean(C.joint_velocity(METHOD, rv, [c for c, _ in scans], n_pix, resolution)))
    except NoVelocityError as err:  # a few lines, not the spectrum: no evidence against another method's velocity
        raise ValueError(f'the atomic lines do not show the velocity by themselves ({err})') from err
    at = int(np.argmin(np.abs(rv - v)))
    out = []
    for g, (_, width) in zip(kept, scans, strict=True):
        for r in g:
            out.append(_moved(r, v, max(1., width[at] / C_KMS * r.centre / (0.5 * (r.wmax - r.wmin)))))
    return out


def _moved(region: Region, v: float, stretch: float = 1.) -> Region:
    """A line region at the velocity v [km/s], its windows `stretch` times wider about the line"""
    factor = broadening.doppler_factor(v)

    def move(w: float) -> float:
        return float(factor * (region.centre + stretch * (w - region.centre)))
    return replace(region, wmin=move(region.wmin), wmax=move(region.wmax),
                   continuum=tuple((move(a), move(b)) for a, b in region.continuum),
                   reason=f'{region.reason}; moved to {v:.1f} km/s, window x {stretch:.1f}')


def _model(lines: list[_Line], profile: str, params: np.ndarray) -> np.ndarray:
    """The concatenated model of every line for params [v, block₁, block₂, ...], block = [W, *widths, c0, c1]"""
    names = PROFILES[profile]
    nb = len(names) + 3
    factor = broadening.doppler_factor(params[0])
    out = []
    for k, ln in enumerate(lines):
        w, *widths, c0, c1 = params[1 + k * nb:1 + (k + 1) * nb]
        width = dict(zip(names, widths, strict=True))
        phi = voigt_profile(ln.wave - ln.region.centre * factor, width.get('sigma', 0.), width.get('gamma', 0.))
        out.append((c0 + c1 * (ln.wave - ln.region.centre)) * (1. - w * phi))
    return np.concatenate(out)


def _detection(lines: list[_Line], chi2: float, dof: int, sigma_known: bool) -> float:
    """How significant the fitted lines are [σ]: √(Δχ²) against their continuum alone, in units of √(χ²/ν) (when > 1)"""
    flat = 0.
    for ln in lines:
        a = np.vander(ln.wave - ln.region.centre, 2) / ln.sigma[:, None]
        y = ln.flux / ln.sigma
        flat += float(np.sum((y - a @ np.linalg.lstsq(a, y, rcond=None)[0]) ** 2))
    noise = max(1., chi2 / dof) if sigma_known else chi2 / dof
    return float(np.sqrt(max(flat - chi2, 0.) / noise))


def _fit(lines: list[_Line], profile: str, sigma_known: bool, name: str) -> tuple[float, float, int, float, dict]:
    """Fit lines sharing one v: (v, error, flag, χ²/ν, diagnostics)"""
    names = PROFILES[profile]
    v_lo, v_hi = max(ln.v_bounds[0] for ln in lines), min(ln.v_bounds[1] for ln in lines)
    if v_lo >= v_hi:
        raise ValueError(f'{name}: the line windows have no velocity in common')
    pad = 1e-6 * (v_hi - v_lo)
    v0 = float(np.clip(np.median([ln.v0 for ln in lines]), v_lo + pad, v_hi - pad))
    lo, hi, p0 = [v_lo], [v_hi], [v0]
    # an unresolved width (< half a pixel) lets a huge, narrow profile fit one pixel with a spurious tiny error
    half_pix = np.array([0.5 * float(np.median(np.diff(ln.wave))) for ln in lines])
    for ln, hp in zip(lines, half_pix, strict=True):
        span = ln.region.wmax - ln.region.wmin
        lo += [0., hp, *[0.] * (len(names) - 1), -np.inf, -np.inf]
        hi += [np.inf, *[2. * span] * len(names), np.inf, np.inf]
        w0, width0, *cont0 = ln.p0
        p0 += [w0, *[width0] * len(names), *cont0]
    flux = np.concatenate([ln.flux for ln in lines])
    sigma = np.concatenate([ln.sigma for ln in lines])
    nb = len(names) + 3
    try:
        params, cov = curve_fit(lambda _, *p: _model(lines, profile, np.array(p)), np.zeros(len(flux)), flux,
                                p0=p0, sigma=sigma, absolute_sigma=sigma_known, bounds=(lo, hi), method='trf',
                                x_scale='jac')
    except RuntimeError as err:  # no convergence
        return np.nan, np.nan, C.FLAG_FIT_FAILED, np.nan, dict(profile=profile, no_line=f'fit failed: {err}')
    fit = _model(lines, profile, params)
    chi2 = float(np.sum(((flux - fit) / sigma) ** 2))
    dof = max(len(flux) - len(params), 1)
    chi2_scale = float(np.sqrt(max(1., chi2 / dof))) if sigma_known else 1.  # unknown σ: curve_fit already scales
    v = float(params[0])
    err = float(np.sqrt(cov[0, 0])) * chi2_scale
    flag = C.FLAG_EDGE if min(v - v_lo, v_hi - v) < _EDGE_FRAC * (v_hi - v_lo) else 0
    if flag:  # at the window's velocity bound: the covariance error there is 0
        err = C.bound_error(err, v_lo, v_hi)
    absent = params[1::nb] <= 1e-6 * np.array([ln.p0[0] for ln in lines])  # no absorption
    widths = sum(params[2 + j::nb] for j in range(len(names)))  # σ + γ for a Voigt profile
    unresolved = widths <= half_pix * (1. + 1e-3)  # a width at its bound: a noise spike, not a line
    detection = _detection(lines, chi2, dof, sigma_known)
    no_line = ('no absorption' if absent.all() else 'unresolved' if unresolved.any() else
               f'detected at {detection:.1f} σ, needs {DETECTION:g}' if detection < DETECTION else '')
    if no_line:
        flag |= C.FLAG_FIT_FAILED
    per_line = {ln.region.name: dict(zip(['ew', *names, 'c0', 'c1'], map(float, params[1 + k * nb:1 + (k + 1) * nb]),
                                         strict=True)) for k, ln in enumerate(lines)}
    diag = dict(profile=profile, lines=per_line, rest_wave=[ln.region.centre for ln in lines],
                fit_wave=[ln.region.centre * broadening.doppler_factor(v) for ln in lines],
                chi2=chi2, dof=dof, bic=len(flux) * np.log(chi2) + len(params) * np.log(len(flux)), no_line=no_line,
                detection=detection, chi2_scale=chi2_scale, cov_err=float(np.sqrt(cov[0, 0])), v_bounds=(v_lo, v_hi),
                n_pix=len(flux), wave=np.concatenate([ln.wave for ln in lines]), data=flux, model=fit, sigma=sigma)
    return v, err, flag, chi2 / dof, diag


def _fit_profile(lines: list[_Line], profile: str, sigma_known: bool, name: str
                 ) -> tuple[float, float, int, float, dict]:
    """
    `_fit` with `profile`, or with `BEST` the fit that describes the lines best: of those that found a line (if any
    did), the lowest Bayesian information criterion n ln χ² + k ln n (Schwarz 1978), which does not need the scale of
    the errors. The RV of every profile is kept in the diagnostics (`rv_profiles`).
    """
    n_core = min(int(ln.core.sum()) for ln in lines)
    fits = [_fit(lines, q, sigma_known, name) for q in (PROFILES if profile == BEST else [profile])
            if n_core >= _core_pixels(q)]
    if not fits:
        raise ValueError(f'{name}: {n_core} usable line pixels, too few for a {profile} profile')
    v, err, flag, chi2_red, diag = min(fits, key=lambda f: (bool(f[2] & C.SERIOUS), f[4].get('bic', np.inf)))
    if diag['no_line']:
        log.warning('%s %s: no line fitted (%s)', METHOD, name, diag['no_line'])
    return v, err, flag, chi2_red, {**diag, 'rv_profiles': {f[4]['profile']: f[0] for f in fits}}


def _shape_offsets(spectrum: Spectrum, template: Any, groups: list[list[_Line]], names: list[str],
                   masks: Sequence[Region], profiles: list[str]) -> np.ndarray:
    """
    The error [km/s] of the RV the fit measures on a noise-free template on the data's pixels, per group and with the
    profile of its fit; the template is at the velocity of the group's windows
    """
    out = []
    for g, n, profile in zip(groups, names, profiles, strict=True):
        ref = g[0].region
        v = float(_velocity(0.5 * (ref.wmin + ref.wmax) / ref.centre))
        flux = template.at(spectrum.wave, v)
        synth = replace(spectrum, flux=flux, sigma=np.abs(flux) * 1e-3,
                        meta={**spectrum.meta, 'telluric_absorption': None})  # the template has no atmosphere
        try:
            sg = [_line(synth, ln.region, masks) for ln in g]
            out.append(_fit_profile(sg, profile, True, f'{n} (template {template.label})')[0] - v)
        except ValueError as err:
            log.warning('%s %s: no shape offset from template %s (%s)', METHOD, n, template.label, err)
            out.append(np.nan)
    return np.array(out)


def _shape_corrected(spectrum: Spectrum, cfg: Any, groups: list[list[_Line]], names: list[str], fits: list,
                     masks: Sequence[Region]) -> list:
    """`fits` with each group's template-calibrated offset subtracted and its grid-neighbour spread in the error"""
    from .telluric_ref import neighbour_templates, prior_template
    res = spectrum.resolution or cfg.input.resolution
    if not res:
        raise ValueError('linecentre shape_correction needs the resolving power (input.resolution)')
    wr = (float(spectrum.wave[0]), float(spectrum.wave[-1]))
    nominal = prior_template(cfg, res, wr)
    alts = neighbour_templates(cfg, res, wr)
    tpls = [nominal, *alts]
    profiles = [diag['profile'] for *_, diag in fits]
    offs = np.array([_shape_offsets(spectrum, t, groups, names, masks, profiles) for t in tpls])
    log.info('%s: shape_correction on: per-line offsets from template %s (spread over %s) are subtracted; the '
             'method is now template-dependent and no longer a model-free cross-check', METHOD, nominal.label,
             ', '.join(t.label for t in alts) or 'no neighbours')
    out = []
    for k, (v, err, flag, chi2_red, diag) in enumerate(fits):
        off = float(offs[0, k])
        fin = offs[:, k][np.isfinite(offs[:, k])]
        spread = float(np.std(fin, ddof=1)) if len(fin) > 1 else 0.
        if not np.isfinite(off):
            flag |= C.FLAG_FIT_FAILED
        diag = {**diag, 'shape_correction': True, 'shape_offset': off, 'shape_spread': spread,
                'shape_template': nominal.label, 'rv_uncorrected_shape': v,
                'shape_offsets': {t.label: float(o) for t, o in zip(tpls, offs[:, k], strict=True)}}
        log.info('%s %s: shape offset %+.1f km/s (spread %.1f) subtracted', METHOD, names[k], off, spread)
        out.append((v - off, float(np.hypot(err, spread)), flag, chi2_red, diag))
    return out


def _fit_all(spectrum: Spectrum, targets: Sequence[Region], masks: Sequence[Region], profile: str, joint: bool,
             sigma_known: bool, prominence: dict[str, tuple[np.ndarray, np.ndarray]]
             ) -> tuple[list[list[_Line]], list[str], list]:
    """
    The lines fitted together (each alone, or all with `joint`), the name of each group and its fit

    A line which does not stand out at the fitted velocity (`prominence`, from `_stands_out`) is flagged, or left out of
    a joint fit.
    """
    lines = []
    for region in targets:
        try:
            lines.append(_line(spectrum, region, masks))
        except ValueError as err:
            log.warning('%s: skipping %s (%s)', METHOD, region.name, err)
    if not lines:
        raise ValueError('no fittable line regions (each needs a rest wavelength, line pixels and continuum windows)')
    groups = [lines] if joint else [[ln] for ln in lines]
    names = [('joint: ' if joint else '') + ', '.join(ln.region.name for ln in g) for g in groups]
    out = []
    for g, n in zip(groups, names, strict=True):
        try:
            found = _fit_profile(g, profile, sigma_known, n)
            sigmas = {ln.region.name: float(np.interp(found[0], *prominence[ln.region.name])) for ln in g}
            clear = [ln for ln in g if not sigmas[ln.region.name] < STANDS_OUT]  # NaN, too little around it: kept
            if clear and len(clear) < len(g):
                g, n = clear, 'joint: ' + ', '.join(ln.region.name for ln in clear)
                found = _fit_profile(g, profile, sigma_known, n)
            v, err, flag, chi2_red, diag = found
            if not clear:
                flag |= C.FLAG_FIT_FAILED
                diag['no_line'] = diag['no_line'] or (
                    f'stands out of the spectrum around it by {max(sigmas.values()):.1f} σ, needs {STANDS_OUT:g}')
            out.append((g, n, (v, err, flag, chi2_red, {**diag, 'stands_out': sigmas})))
        except ValueError as err:
            log.warning('%s: skipping %s (%s)', METHOD, n, err)
    if not out:
        raise ValueError('no line has the pixels its profile needs')
    groups, names, fits = map(list, zip(*out, strict=True))
    return groups, names, fits


def _combined(groups: list[list[_Line]], names: list[str], fits: list, sigma_known: bool, opts: dict
              ) -> MethodResult:
    """The method's result from the fit of each group"""
    windows = [g[0].region if len(g) == 1 else
               Region(n, 'line', min(ln.region.wmin for ln in g), max(ln.region.wmax for ln in g),
                      reason=f'joint {opts["profile"]} fit of {len(g)} lines')
               for g, n in zip(groups, names, strict=True)]
    return C.finish(METHOD, [C.window_measurement(METHOD, win, v, err, flag, chi2_red, sigma_known, diag)
                             for win, (v, err, flag, chi2_red, diag) in zip(windows, fits, strict=True)],
                    opts['outlier_k'])


def _follow(fit: Callable[[Sequence[Region]], tuple], targets: Sequence[Region], resolution: float, opts: dict
            ) -> tuple[list[list[_Line]], list[str], list]:
    """
    The fits with every window at the velocity which the lines give together

    A window left at rest cuts a moving star's lines off-centre, with other blends in it: the Na I doublet of an M8
    dwarf at R 2602 then changed by over 20 km/s between -60 and +60 km/s.
    """
    v, tolerance = 0., 0.02 * C_KMS / resolution
    for _ in range(FOLLOW_STEPS):
        out = fit([_moved(r, v) if r.centre is not None else r for r in targets])
        new = _combined(*out, True, opts).rv
        if not np.isfinite(new) or abs(new - v) < tolerance:
            break
        v = float(np.clip(new, opts['rv_min'], opts['rv_max']))
    return out


def measure(spectrum: Spectrum, regions: Sequence[Region], cfg: Any, *, executor: Executor | None = None,
            rng: np.random.Generator) -> MethodResult:
    """
    Line-centre RVs, one per 'line' region (telluric regions are masked), combined by random effects, or one joint
    RV with `joint`; options in cfg.methods.options['linecentre'] (`DEFAULTS`). `executor` and `rng` are unused
    (a few fast, deterministic fits); they keep the method signature.
    """
    opts = C.options(cfg, METHOD, DEFAULTS)
    resolution = C.resolution_of(spectrum, cfg, opts)  # an unknown R is estimated (WARNING)
    C.check_resolution(METHOD, resolution)
    profile = opts['profile']
    if profile not in (BEST, *PROFILES):
        raise ValueError(f'linecentre profile must be one of {[BEST, *sorted(PROFILES)]}, not {profile!r}')
    masks = [r for r in regions if r.kind in C.MASK_KINDS]
    targets = [r for r in regions if r.kind == 'line']
    sigma_known = bool(np.any(np.isfinite(spectrum.sigma) & (spectrum.sigma > 0)))
    if not sigma_known:
        log.warning('%s: no flux errors; errors scaled by the fit residuals', METHOD)

    prominence = {r.name: _stands_out(spectrum, r, masks, resolution) for r in targets if r.centre is not None}

    def fit(regs: Sequence[Region]) -> tuple[list[list[_Line]], list[str], list]:
        return _fit_all(spectrum, regs, masks, profile, opts['joint'], sigma_known, prominence)
    if targets and C.range_resolved(opts['rv_min'], opts['rv_max'], resolution):
        groups, names, fits = fit(_at_star(spectrum, targets, masks, resolution, opts['rv_min'], opts['rv_max']))
    else:
        groups, names, fits = _follow(fit, targets, resolution, opts)
    if all(d['no_line'] for *_, d in fits):  # says nothing about another method's velocity
        raise ValueError('none of the lines is detected: '
                         + '; '.join(f'{n} {d["no_line"]}' for n, (*_, d) in zip(names, fits, strict=True)))
    if opts['shape_correction']:
        fits = _shape_corrected(spectrum, cfg, groups, names, fits, masks)
    else:  # model-free: NIST rest wavelengths only
        fits = [(v, e, f, c, {**d, 'shape_correction': False}) for v, e, f, c, d in fits]
    result = _combined(groups, names, fits, sigma_known, opts)
    log.info('%s: %.2f ± %.2f km/s (%s profile, %d line(s)%s)', METHOD, result.rv, result.rv_err, profile,
             sum(map(len, groups)),
             ', joint' if opts['joint'] else '')
    return result
