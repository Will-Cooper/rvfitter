"""
Template grids (BT-Settl, SAND, Sonora, LOWZ, user-supplied): metadata, medium check, multilinear interpolation
over any number of parameter axes, broadening cache and download from the SVO theory server.

A grid is a local directory of two-column (wavelength [Å], flux) text files, plus a metadata file
`rvfitter_grid.toml` declaring:

- `name`: the grid name;
- `medium`: "air", "vacuum" or "auto" (measured from the alkali line minima on first use);
- `flux_units`: free text;
- `pattern`: a regular expression on the file name with named groups for the axes: `teff`, `logg` and
  optionally `met`, `alpha` and any `extra_axes` (e.g. `co`, `kzz`, `fsed`);
- `teff_scale`: the factor turning the `teff` group into kelvin (100 for Lyon `lte020.0` names);
- `met_default`, `alpha_default`, `extra_defaults`: values of axes the pattern does not encode;
- `resolution_native`: the model's resolving power, if finite;
- `coverage`: the documented extent of the full grid per axis (used for guidance when a fit hits an edge).

The parameter axes are always teff, logg, met and alpha, plus the grid's `extra_axes`. Axes other than teff and
log g are held at their prior (or default) unless a range is configured, so a solar-only grid behaves exactly
as before. Directories without a metadata file can be opened with a known grid name (`KNOWN_GRIDS`).
Wavelengths are converted to vacuum on reading, with `rvfitter.medium`.
"""
import functools
import hashlib
import http.client
import json
import logging
import os
import re
import tempfile
import tomllib
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from xml.parsers.expat import ExpatError

import numpy as np
import pandas as pd

from . import broadening
from .constants import C_KMS
from .medium import to_vacuum, vac_to_air
from .numerics import parabola_vertex
from .types import Spectrum

__all__ = ['GridMeta', 'TemplateGrid', 'KNOWN_GRIDS', 'STANDARD_AXES', 'AXIS_SCALE', 'medium_check_lines',
           'MediumMismatchError', 'GridCoverageError', 'METADATA_FILE', 'read_two_column', 'write_metadata',
           'verify_medium',
           'measure_medium', 'download', 'available', 'cache_dir', 'cli_main', 'SVO_SSAP_URL', 'GENERIC_PATTERN']

log = logging.getLogger(__name__)

METADATA_FILE = 'rvfitter_grid.toml'
SVO_SSAP_URL = 'https://svo2.cab.inta-csic.es/theory/newov2/ssap.php'
_LYON_PATTERN = r'^lte(?P<teff>\d+(?:\.\d+)?)-(?P<logg>\d+(?:\.\d+)?)(?P<met>[-+]\d+(?:\.\d+)?)?.*\.(?:txt|dat)$'
#: file names written by `download`: t2000_g5.0_m-0.5_a+0.2[_co0.5][_kzz7].txt (teff in K)
GENERIC_PATTERN = (r'^t(?P<teff>[\d.]+)_g(?P<logg>[-\d.]+)_m(?P<met>[-+\d.]+)_a(?P<alpha>[-+\d.]+)'
                   r'(?:_co(?P<co>[\d.]+))?(?:_kzz(?P<kzz>[-\d.]+))?(?:_fsed(?P<fsed>[\d.]+))?\.txt$')
STANDARD_AXES = ('teff', 'logg', 'met', 'alpha')
#: distance scales for the nearest grid point and the guidance (100 K ≡ 0.5 dex in log g ≡ 0.5 dex in [M/H] ...)
AXIS_SCALE = {'teff': 100., 'logg': 0.5, 'met': 0.5, 'alpha': 0.2, 'co': 0.2, 'kzz': 2., 'fsed': 2.}

_MEDIUM_CHECK_SPECIES = ('Na I', 'K I', 'Rb I', 'Cs I')
_MEDIUM_CHECK_MIN_AKI = 2.5e7  # s^-1: only the strongest alkali transitions, which have deep, isolated cores


@functools.lru_cache(maxsize=1)
def medium_check_lines() -> tuple[tuple[str, float], ...]:
    """
    (species, vacuum λ [Å]) of the strong alkali lines that identify a model's wavelength medium, sorted by λ.

    From the NIST ASD reference `data/nist_lines.csv`: the Na I, K I, Rb I and Cs I transitions with
    A_ki ≥ 2.5e7 s⁻¹ that have an air wavelength.
    """
    from importlib import resources
    with resources.files('rvfitter').joinpath('data', 'nist_lines.csv').open() as fh:
        df = pd.read_csv(fh)
    aki = pd.to_numeric(df['aki'], errors='coerce')
    sel = df['species'].isin(_MEDIUM_CHECK_SPECIES) & (aki >= _MEDIUM_CHECK_MIN_AKI) & df['wave_air'].notna()
    df = df[sel].sort_values('wave_vac')
    return tuple((str(sp), float(w)) for sp, w in zip(df['species'], df['wave_vac'], strict=True))


class MediumMismatchError(ValueError):
    """The declared wavelength medium of a grid disagrees with the measured one"""


class GridCoverageError(ValueError):
    """A requested template lies beyond a grid's range by more than one grid step"""


@dataclass(frozen=True)
class GridMeta:
    """The metadata of a template grid (see the module docstring)"""
    name: str
    medium: str
    flux_units: str = 'erg/s/cm2/A'
    pattern: str = _LYON_PATTERN
    teff_scale: float = 100.
    met_default: float = 0.
    resolution_native: float | None = None
    svo_model: str | None = None
    alpha_default: float = 0.
    extra_axes: tuple[str, ...] = ()
    extra_defaults: Mapping[str, float] = field(default_factory=dict)
    coverage: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    verified: bool = True  # False: the SVO model id, medium or coverage still need a live check
    reference: str = ''
    upstream: str = ''  # where the grid is published (DOI or URL), for manual downloads
    license: str = ''  # provenance of a downloaded copy (set by `download`): licence, record id(s), DOI, citation
    record: str = ''
    doi: str = ''
    citation: str = ''

    def __post_init__(self):
        if self.medium not in ('air', 'vacuum', 'auto'):
            raise ValueError(f"grid medium must be 'air', 'vacuum' or 'auto', not {self.medium!r}")
        re.compile(self.pattern)
        object.__setattr__(self, 'extra_axes', tuple(self.extra_axes))
        object.__setattr__(self, 'extra_defaults', dict(self.extra_defaults))
        object.__setattr__(self, 'coverage', {k: tuple(v) for k, v in dict(self.coverage).items()})
        bad = set(self.extra_axes) & set(STANDARD_AXES)
        if bad:
            raise ValueError(f'extra axes {sorted(bad)} duplicate the standard axes')

    @property
    def axes(self) -> tuple[str, ...]:
        """All parameter axes: teff, logg, met, alpha, then the extra axes"""
        return STANDARD_AXES + self.extra_axes

    def defaults(self) -> dict[str, float]:
        """Values of the axes that a file name does not encode"""
        return {'met': self.met_default, 'alpha': self.alpha_default, **self.extra_defaults}

    def parse(self, filename: str) -> tuple[float, ...] | None:
        """Parameter values (in `axes` order) from a file name, or None if it does not match"""
        m = re.match(self.pattern, filename)
        if m is None:
            return None
        groups = m.groupdict()
        defaults = self.defaults()
        out = []
        for axis in self.axes:
            val = groups.get(axis)
            if val is None:
                if axis not in defaults:
                    raise ValueError(f'grid {self.name}: no value or default for axis {axis!r} in {filename}')
                out.append(float(defaults[axis]))
            else:
                out.append(float(val) * (self.teff_scale if axis == 'teff' else 1.))
        return tuple(out)


# Known grids. `coverage` is the documented extent of the full grid (from the model papers and the SVO pages);
# it is only used to advise which grid to download when a fit reaches the edge of the current one.
# verified=False: the medium and/or the coverage have not been checked; the medium is always measured on first use.
# SVO ids checked against a live SSAP query (2026-11-13): only the BT-Settl grids are served there; the Sonora,
# SAND and LOWZ grids are not (svo_model=None: Zenodo or a manual download). `templates list --available` re-checks.
KNOWN_GRIDS: dict[str, GridMeta] = {
    # Lyon BT-Settl-CIFIST: air above 2000 Å (verified on the local grid: alkali minima within 0.03 Å of NIST air)
    'bt-settl-cifist': GridMeta('bt-settl-cifist', 'air', svo_model='bt-settl-cifist',
                                coverage={'teff': (1200., 7000.), 'logg': (2.5, 5.5), 'met': (0., 0.),
                                          'alpha': (0., 0.)},
                                reference='Allard et al. 2012; Caffau et al. 2011 (CIFIST solar abundances)',
                                upstream='https://phoenix.ens-lyon.fr/Grids/BT-Settl/CIFIST2011_2015/'),
    # BT-Settl with Asplund et al. (2009) abundances: [M/H] and [alpha/M] vary
    'bt-settl-agss2009': GridMeta('bt-settl-agss2009', 'auto', svo_model='bt-settl-agss',
                                  coverage={'teff': (400., 70000.), 'logg': (-0.5, 6.), 'met': (-4., 0.5),
                                            'alpha': (0., 0.4)}, verified=False,
                                  reference='Allard et al. 2012 (BT-Settl, AGSS2009 abundances)',
                                  upstream='https://phoenix.ens-lyon.fr/Grids/BT-Settl/AGSS2009/'),
    # SAND: metal-poor, alpha-enhanced PHOENIX-based grid for cool dwarfs
    # SAND chemistries are specific ([M/H], [alpha/M]) pairs, not a regular met x alpha grid; the defaults are the
    # near-solar chemistry with the most "recommended" models (coverage from the Zenodo file list, 2026-10-27)
    'sand': GridMeta('sand', 'auto', met_default=0.1, alpha_default=0.15,
                     coverage={'teff': (700., 4000.), 'logg': (2., 6.), 'met': (-2.4, 0.3), 'alpha': (-0.05, 0.4)},
                     verified=False, reference='Alvarado et al. 2024, RNAAS 8, 134',
                     upstream='https://doi.org/10.5281/zenodo.11582126'),
    'sonora-bobcat': GridMeta('sonora-bobcat', 'auto', extra_axes=('co',),
                              extra_defaults={'co': 1.},
                              coverage={'teff': (200., 2400.), 'logg': (3., 5.5), 'met': (-0.5, 0.5),
                                        'alpha': (0., 0.), 'co': (0.5, 1.5)}, verified=False,
                              reference='Marley et al. 2021', upstream='https://doi.org/10.5281/zenodo.5063476'),
    'sonora-diamondback': GridMeta('sonora-diamondback', 'auto',
                                   extra_axes=('fsed',), extra_defaults={'fsed': 2.},
                                   coverage={'teff': (900., 2400.), 'logg': (3.5, 5.5), 'met': (-0.5, 0.5),
                                             'alpha': (0., 0.), 'fsed': (0., 8.)}, verified=False,
                                   reference='Morley et al. 2024 (fsed = 0: cloud-free)',
                                   upstream='https://doi.org/10.5281/zenodo.12735103'),
    'sonora-elfowl': GridMeta('sonora-elfowl', 'auto', extra_axes=('co', 'kzz'),
                              extra_defaults={'co': 1., 'kzz': 4.},
                              coverage={'teff': (275., 2400.), 'logg': (3.25, 5.5), 'met': (-1., 1.),
                                        'alpha': (0., 0.), 'co': (0.22, 1.14), 'kzz': (2., 9.)}, verified=False,
                              reference='Mukherjee et al. 2024; Wogan et al. 2025 (Elf Owl, Paper IV)',
                              upstream='https://doi.org/10.5281/zenodo.15150881'),
    # Sonora Flame Skimmer, the cloud-free successor of Bobcat and Elf Owl: the disequilibrium models at R 30 000
    'sonora-flameskimmer': GridMeta('sonora-flameskimmer', 'auto', extra_axes=('co', 'kzz'),
                                    extra_defaults={'co': 1., 'kzz': 4.},
                                    coverage={'teff': (50., 2400.), 'logg': (2., 5.5), 'met': (-1., 2.),
                                              'alpha': (0., 0.), 'co': (0.5, 2.5), 'kzz': (2., 9.)}, verified=False,
                                    reference='Mang et al. 2026, arXiv:2608.06454',
                                    upstream='https://doi.org/10.5281/zenodo.20030439'),
    # PHOENIX NewEra: ExoMol line lists (the models' logs name POKAZATEL for H2O); the HSR spectra are in vacuum.
    # [alpha/Fe] varies only for [M/H] -2 to 0 and part of the (Teff, log g) plane. From the Hamburg repository (FDR).
    'phoenix-newera': GridMeta('phoenix-newera', 'vacuum',
                               coverage={'teff': (2300., 12000.), 'logg': (0., 6.), 'met': (-4., 0.5),
                                         'alpha': (-0.2, 1.2)}, verified=False,
                               reference='Hauschildt et al. 2025, A&A 698, A47',
                               upstream='https://doi.org/10.25592/uhhfdm.16722'),
    # LOWZ: metal-poor cool atmospheres; not on SVO or Zenodo: download manually, then open the directory
    'lowz': GridMeta('lowz', 'auto', extra_axes=('co', 'kzz'),
                     extra_defaults={'co': 0.55, 'kzz': -1.},
                     coverage={'teff': (500., 1600.), 'logg': (3.5, 5.25), 'met': (-2.5, 1.), 'alpha': (0., 0.),
                               'co': (0.1, 0.85), 'kzz': (-1., 10.)}, verified=False,
                     reference='Meisner et al. 2021', upstream='https://dataverse.harvard.edu/dataverse/lowz'),
}

# Line species a published grid has no opacity for, so its spectra have no such lines and a template from it cannot
# measure an RV there (keyed by grid name: a property of the models, not of a local copy's metadata file).
# Sonora Diamondback: the opacity list in each spectrum's header has Na and K but no Li, Rb or Cs; at 2000 K and
# R 2500 its Rb I 7802/7949 depths are 0.04/0.00 (0.4-0.9 in BT-Settl, SAND, Bobcat and Elf Owl).
ABSENT_SPECIES: dict[str, tuple[str, ...]] = {'sonora-diamondback': ('Li I', 'Rb I', 'Cs I')}
# Lines (features.ecsv names) a grid has at the right wavelength but among molecular lines it has wrong; at low R they
# are one blend. BT-Settl-CIFIST's Na I doublet agrees with NewEra's and Sonora's within 1 km/s at R 40 000, but in 30 L
# dwarfs at R 2602 its window was +17 km/s (median) from the line centres (Cs I 8523: +1). Left out only for the spectra
# of `config.LOW_R_OPTICAL_L`, where this was measured.
BLENDED_LINES: dict[str, tuple[str, ...]] = {'bt-settl-cifist': ('Na I 8185', 'Na I 8197')}


def write_metadata(directory: str | Path, meta: GridMeta) -> Path:
    """Write `rvfitter_grid.toml` into a grid directory and return its path"""
    import tomli_w
    path = Path(directory) / METADATA_FILE
    path.write_text(tomli_w.dumps({k: v for k, v in asdict(meta).items() if v is not None}))
    return path


def _read_metadata(directory: Path) -> GridMeta | None:
    path = directory / METADATA_FILE
    if not path.exists():
        return None
    data = tomllib.loads(path.read_text())
    return GridMeta(**data)


# ---------------------------------------------------------------------------------------------------------------
# reading and caching
# ---------------------------------------------------------------------------------------------------------------
def read_two_column(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """(wave, flux) of a whitespace-separated two-column file ('#' comments): λ > 0, strictly increasing."""
    df = pd.read_csv(path, sep=r'\s+', comment='#', header=None, usecols=[0, 1], dtype=float, engine='c')
    wave, flux = df[0].to_numpy(), df[1].to_numpy()
    good = np.isfinite(wave) & np.isfinite(flux) & (wave > 0)
    wave, flux = wave[good], flux[good]
    wave, i = np.unique(wave, return_index=True)  # sorted; the first of duplicates kept
    return wave, flux[i]


def _first_wave(lines) -> float | None:
    """λ of the first line read by `read_two_column` (finite λ > 0 and flux; '#' comments skipped), None if none"""
    for line in lines:
        cols = line.split(b'#', 1)[0].split()
        if len(cols) < 2:
            continue
        try:
            wave, flux = float(cols[0]), float(cols[1])
        except ValueError:
            continue
        if np.isfinite(wave) and np.isfinite(flux) and wave > 0:
            return wave
    return None

@functools.cache
def _file_wave_range(path: str, mtime_ns: int, size: int, medium: str) -> tuple[float, float]:
    """
    Vacuum λ range [Å] of a template file from its first and last data lines only (the key includes mtime and size)

    Assumes the file ascends in λ; `_load_vacuum` checks this when it reads the whole file.
    """
    with open(path, 'rb') as fh:
        lo = _first_wave(fh)
        start = max(size - 65536, 0)
        fh.seek(start)
        tail = fh.read().splitlines()
    hi = _first_wave(reversed(tail[1:] if start else tail))  # the first tail line may be cut
    if lo is None or hi is None or hi <= lo:
        raise ValueError(f'template {path}: no valid ascending wavelength range in its first and last lines')
    wmin, wmax = to_vacuum(np.array([lo, hi]), medium)
    return float(wmin), float(wmax)

# Sized to hold a ±300 K prior window of a 50 K-step grid over three log g (39 files) plus template-spread variants,
# so the per-method passes over the candidates do not thrash it
@functools.lru_cache(maxsize=64)
def _load_vacuum(path: str, mtime_ns: int, size: int, medium: str) -> tuple[np.ndarray, np.ndarray]:
    """Cached read of one template file, converted to vacuum (the key includes mtime and size)"""
    wave, flux = read_two_column(path)
    wave = to_vacuum(wave, medium)
    keep = np.concatenate([[True], np.diff(wave) > 0])  # rounding may merge neighbours: rebin needs strict order
    wave, flux = wave[keep], flux[keep]
    if not np.allclose((wave[0], wave[-1]), _file_wave_range(path, mtime_ns, size, medium), rtol=1e-9, atol=0):
        raise ValueError(f'template {path} is not in ascending wavelength order: its first and last lines are not '
                         f'its λ range ({wave[0]:.6g}–{wave[-1]:.6g} Å)')
    wave.setflags(write=False)
    flux.setflags(write=False)
    return wave, flux


def _file_key(path: Path) -> tuple[str, int, int]:
    st = path.stat()
    return str(path.resolve()), st.st_mtime_ns, st.st_size


@functools.lru_cache(maxsize=256)  # small entries: one per file and output grid (method window)
def _broadened_file(path: str, mtime_ns: int, size: int, medium: str, grid: str, resolution: float | None,
                    resolution_native: float | None, wmin: float, wmax: float, dv: float) -> np.ndarray:
    """
    Cached LSF-broadened template on the uniform ln λ grid log_wave_grid(wmin, wmax, dv)

    Keyed on the file (path, mtime, size), the grid name, R and the output grid.
    """
    wave, flux = _load_vacuum(path, mtime_ns, size, medium)
    out_grid = broadening.log_wave_grid(wmin, wmax, dv)
    pad = 10. * (C_KMS / resolution if resolution else dv)
    lo, hi = wmin * broadening.doppler_factor(-pad), wmax * broadening.doppler_factor(pad)
    sel = slice(max(np.searchsorted(wave, lo) - 1, 0), np.searchsorted(wave, hi) + 1)
    w, f = wave[sel], flux[sel]
    if len(w) < 2:
        raise ValueError(f'template {path} does not cover {wmin:.1f}–{wmax:.1f} Å')
    dv_fine = min(float(np.median(np.diff(np.log(w)))) * C_KMS, dv)
    fine = broadening.log_wave_grid(w[0], w[-1], dv_fine)
    f_fine = broadening.rebin(w, f, fine)
    if resolution:
        f_fine = broadening.broaden_loglam(f_fine, dv_fine, resolution=resolution,
                                           resolution_native=resolution_native)
    out = broadening.rebin(fine, f_fine, out_grid)
    out.setflags(write=False)
    log.debug('broadened %s (%s) to R=%s on %d pixels', Path(path).name, grid, resolution, len(out))
    return out


def clear_cache() -> None:
    """Empty the in-memory template and broadening caches"""
    _file_wave_range.cache_clear()
    _load_vacuum.cache_clear()
    _broadened_file.cache_clear()


# ---------------------------------------------------------------------------------------------------------------
# the grid
# ---------------------------------------------------------------------------------------------------------------
class TemplateGrid:
    """
    A grid of model spectra in a local directory (not searched recursively), over the axes of its GridMeta.

    The metadata come from `meta`, else the directory's metadata file, else the known grid named `grid`. With
    `verify`, the declared medium is checked before first use (an 'auto' medium is measured instead).
    """

    def __init__(self, directory: str | Path, grid: str | None = None, meta: GridMeta | None = None,
                 verify: bool = True):
        self.directory = Path(directory).expanduser()
        if not self.directory.is_dir():
            raise FileNotFoundError(f'template directory {self.directory} does not exist')
        if meta is None:
            meta = _read_metadata(self.directory)
        if meta is None:
            if grid is None or grid not in KNOWN_GRIDS:
                raise FileNotFoundError(f'{self.directory} has no {METADATA_FILE}; pass a known grid name '
                                        f'({sorted(KNOWN_GRIDS)}) or a GridMeta')
            meta = KNOWN_GRIDS[grid]
            log.warning('%s has no %s: assuming the %s defaults (medium %s)', self.directory, METADATA_FILE,
                        grid, meta.medium)
        files, points = [], []
        for path in sorted(self.directory.iterdir()):
            p = meta.parse(path.name) if path.is_file() else None
            if p is not None:
                files.append(path)
                points.append(p)
        if not files:
            raise FileNotFoundError(f'no files in {self.directory} match the pattern {meta.pattern!r}')
        self.files = files
        self.points = np.array(points, dtype=float)
        self._axis_values = {a: np.unique(self.points[:, i]) for i, a in enumerate(meta.axes)}  # hot in corners()
        self._index = {tuple(p): f for p, f in zip(points, files, strict=True)}
        self.meta = meta
        self._verify = verify
        self._verified = not verify and meta.medium != 'auto'
        if meta.medium == 'auto':
            self._resolve_auto_medium()
        log.debug('grid %s: %d templates, %s', meta.name, len(files),
                  ', '.join(f'{a} {lo:g}-{hi:g}' for a, (lo, hi) in self.bounds().items()))

    def __repr__(self) -> str:
        return f'TemplateGrid({self.meta.name!r}, {len(self.files)} files, medium={self.meta.medium})'

    def _resolve_auto_medium(self) -> None:
        mid = {a: 0.5 * (lo + hi) for a, (lo, hi) in self.bounds().items()}
        path = self._index[self.nearest(**mid)]
        res = measure_medium(*read_two_column(path))
        if res['medium'] is None:
            raise MediumMismatchError(f'grid {self.name}: the wavelength medium could not be measured from '
                                      f'{path.name}; declare it in {METADATA_FILE}')
        log.info('Grid %s: medium measured as %s from %s (%d air vs %d vacuum alkali lines)', self.name,
                 res['medium'], path.name, res['n_air'], res['n_vacuum'])
        self.meta = replace(self.meta, medium=res['medium'])
        self._verified = True

    @property
    def name(self) -> str:
        return self.meta.name

    @property
    def axes(self) -> tuple[str, ...]:
        return self.meta.axes

    @property
    def key(self) -> str:
        """A string identifying the grid (name and directory) for caches and provenance"""
        return f'{self.meta.name}:{self.directory.resolve()}'

    def axis_values(self, axis: str) -> np.ndarray:
        """The distinct values of one axis"""
        return self._axis_values[axis]

    def bounds(self) -> dict[str, tuple[float, float]]:
        """{axis: (min, max)} over the files present"""
        return {a: (float(self.points[:, i].min()), float(self.points[:, i].max())) for i, a in enumerate(self.axes)}

    def _ensure_verified(self) -> None:
        if not self._verified:
            verify_medium(self)
            self._verified = True

    def params(self, teff: float, logg: float = 5., met: float | None = None, **extra: float | None) -> dict:
        """A full parameter dict: missing or None axes take the grid's defaults"""
        unknown = set(extra) - set(self.axes)
        if unknown:
            raise ValueError(f'grid {self.name} has no axes {sorted(unknown)} (axes: {self.axes})')
        p = dict(self.meta.defaults())
        p.update(teff=float(teff), logg=float(logg))
        if met is not None:
            p['met'] = float(met)
        p.update({k: float(v) for k, v in extra.items() if v is not None})
        return {a: p[a] for a in self.axes}

    def nearest(self, teff: float, logg: float = 5., met: float | None = None, **extra) -> tuple[float, ...]:
        """The grid point nearest to the request (distance scaled by `AXIS_SCALE`)"""
        p = self.params(teff, logg, met, **extra)
        d = np.zeros(len(self.points))
        for i, a in enumerate(self.axes):
            d += ((self.points[:, i] - p[a]) / AXIS_SCALE.get(a, 1.)) ** 2
        return tuple(float(x) for x in self.points[np.argmin(d)])

    def check_covers(self, p: Mapping[str, float]) -> None:
        """
        GridCoverageError if a requested value lies beyond the grid's range by more than one grid step (the spacing
        of the two outermost values on that side; a single-valued axis has none) on any axis of `p`. Within one step,
        the callers use the nearest grid point and flag it.
        """
        for a, v in p.items():
            vals = self.axis_values(a)
            if vals[0] - 1e-9 <= v <= vals[-1] + 1e-9:
                continue
            edge, inner = (vals[0], vals[1:2]) if v < vals[0] else (vals[-1], vals[-2:-1])
            step = float(abs(edge - inner[0])) if len(inner) else 0.
            if abs(v - edge) > step + 1e-9:
                raise GridCoverageError(
                    f'grid {self.name} covers {a} {vals[0]:g}-{vals[-1]:g} (step {step:g} at that edge), but '
                    f'{a} = {v:g} was requested, more than one grid step beyond it: add the missing models '
                    f'("rvfitter templates download --grid {self.name}", or --from a local folder), configure a '
                    f'grid that covers it, or change the prior')

    def corners(self, p: dict):
        """
        (corners, missing): the multilinear [(path, weight)] over every axis, and the parameter tuples of missing
        corner files. corners is None outside the grid's range on some axis (missing = []) or at a hole.
        """
        per_axis = []
        for a in self.axes:
            axis, value = self.axis_values(a), p[a]
            if value < axis[0] - 1e-9 or value > axis[-1] + 1e-9:
                return None, []
            j = int(np.clip(np.searchsorted(axis, value), 1, max(len(axis) - 1, 1)))
            if len(axis) == 1 or np.isclose(value, axis[j - 1]) or np.isclose(value, axis[min(j, len(axis) - 1)]):
                per_axis.append(((float(axis[np.argmin(np.abs(axis - value))]), 1.),))
            else:
                lo, hi = axis[j - 1], axis[j]
                t = (value - lo) / (hi - lo)
                per_axis.append(((float(lo), 1. - t), (float(hi), t)))
        corners, missing = [], []
        for combo in np.ndindex(*[len(x) for x in per_axis]):
            key = tuple(per_axis[i][k][0] for i, k in enumerate(combo))
            w = float(np.prod([per_axis[i][k][1] for i, k in enumerate(combo)]))
            if w <= 0:
                continue
            if key not in self._index:
                missing.append(key)
            else:
                corners.append((self._index[key], w))
        return (None, missing) if missing else (corners, [])

    def _resolve(self, p: dict, method: str):
        """
        Corners for a request, with fallbacks: (corners, outside, missing)

        More than one grid step outside the grid's range → GridCoverageError (`check_covers`); within one step →
        nearest point, outside=True (flag template_grid_edge). Inside the range but
        with a missing corner file (a hole) → nearest point, missing lists the absent corners (flag
        template_grid_hole). Renormalising over the corners that exist is not done: it would bias the template.
        """
        self.check_covers(p)
        corners, missing = (None, []) if method == 'nearest' else self.corners(p)
        outside = False
        if corners is None:
            point = self.nearest(**p)
            near = _fmt_params(dict(zip(self.axes, point, strict=True)))
            if method != 'nearest' and missing:
                names = [_generic_name(dict(zip(self.axes, m, strict=True))) for m in missing]
                log.warning('%s lies in a hole of grid %s (missing corner%s: %s): using the nearest point %s',
                            _fmt_params(p), self.name, 's' if len(missing) > 1 else '', ', '.join(names), near)
            elif method != 'nearest':
                outside = True
                log.warning('%s is outside grid %s: using the nearest point %s', _fmt_params(p), self.name, near)
            corners = [(self._index[point], 1.)]
        return corners, outside, missing

    def _meta(self, p, corners, outside, missing=(), **extra) -> dict:
        return dict(object=f'{self.name} {_fmt_params(p, short=True)}', grid=self.name, params=dict(p), **p,
                    medium_in=self.meta.medium, files=[c[0].name for c in corners],
                    weights=[float(c[1]) for c in corners], interpolated=len(corners) > 1, outside_grid=outside,
                    grid_hole=bool(missing), missing_corners=[list(m) for m in missing], **extra)

    def wave_range(self, teff: float, logg: float = 5., met: float | None = None, **extra: float
                   ) -> tuple[float, float]:
        """Vacuum wavelength range [Å] of the grid file nearest the parameters"""
        return _file_wave_range(*_file_key(self._index[self.nearest(teff, logg, met, **extra)]), self.meta.medium)

    def get(self, teff: float, logg: float = 5., met: float | None = None, *,
            wave_range: tuple[float, float] | None = None, method: str = 'linear', **extra: float) -> Spectrum:
        """
        The template at the parameters (vacuum λ, NaN σ), multilinearly interpolated in flux or ('nearest') the
        nearest grid point.

        Within one grid step outside the grid, or at a hole (a missing corner), 'linear' falls back to the nearest
        point with a WARNING and meta['outside_grid'] or meta['grid_hole']; further out it raises GridCoverageError
        (`check_covers`). Unset axes (met, alpha, `extra`) take the grid defaults.
        """
        if method not in ('linear', 'nearest'):
            raise ValueError(f"method must be 'linear' or 'nearest', not {method!r}")
        self._ensure_verified()
        p = self.params(teff, logg, met, **extra)
        corners, outside, missing = self._resolve(p, method)
        wave_full, flux = _load_vacuum(*_file_key(corners[0][0]), self.meta.medium)
        if wave_range is not None:
            sel = (wave_full >= wave_range[0]) & (wave_full <= wave_range[1])
        else:
            sel = np.ones(len(wave_full), dtype=bool)
        wave = wave_full[sel]
        total = corners[0][1] * flux[sel]
        for path, w in corners[1:]:
            w2, f2 = _load_vacuum(*_file_key(path), self.meta.medium)
            total = total + w * (f2[sel] if np.array_equal(w2, wave_full) else np.interp(wave, w2, f2))
        return Spectrum(wave, total, np.full(len(wave), np.nan), self.meta.resolution_native,
                        self._meta(p, corners, outside, missing), str(corners[0][0]))

    def broadened(self, teff: float, logg: float = 5., met: float | None = None, *, resolution: float | None,
                  wave_range: tuple[float, float], dv: float | None = None, vsini: float = 0., epsilon: float = 0.6,
                  method: str = 'linear', **extra: float) -> Spectrum:
        """
        As `get`, broadened to `resolution` (None: no LSF) and `vsini` on a uniform ln λ grid over `wave_range`.

        The step `dv` [km/s] defaults to c/(10 R), or 1 km/s without R. The LSF-broadened grid points are cached
        (keyed on the file, R and the output grid) and interpolated after broadening, which is equivalent because
        both are linear; rotation is applied after the cache.
        """
        self._ensure_verified()
        p = self.params(teff, logg, met, **extra)
        corners, outside, missing = self._resolve(p, method)
        if dv is None:
            dv = C_KMS / (10. * resolution) if resolution else 1.
        wmin, wmax = (float(x) for x in wave_range)
        flux = None
        for path, w in corners:
            f = _broadened_file(*_file_key(path), self.meta.medium, self.key,
                                None if resolution is None else float(resolution),
                                self.meta.resolution_native, wmin, wmax, float(dv))
            flux = w * f if flux is None else flux + w * f
        wave = broadening.log_wave_grid(wmin, wmax, dv)
        if vsini > 0:
            flux = broadening.broaden_loglam(flux, dv, vsini=vsini, epsilon=epsilon)
        return Spectrum(wave, flux, np.full(len(wave), np.nan), resolution,
                        self._meta(p, corners, outside, missing, vsini=vsini, dv=dv), str(corners[0][0]))

    def select(self, teff: float | None = None, teff_range: tuple[float, float] | None = None,
               logg_range: tuple[float, float] | None = None, met_range: tuple[float, float] | None = None,
               alpha_range: tuple[float, float] | None = None,
               ranges: Mapping[str, tuple[float, float]] | None = None,
               priors: Mapping[str, float] | None = None) -> list[tuple[float, ...]]:
        """
        Grid points within the given ranges (inclusive)

        teff and log g without a range take every value (teff: ±300 K around `teff` if given). Every other
        axis (met, alpha, extra axes) without a range is held at the grid value nearest its prior (if given in
        `priors`) or its default, so the candidate count does not multiply over axes the user did not ask for.
        Returns sorted tuples in `axes` order.
        """
        if teff_range is None and teff is not None:
            teff_range = (teff - 300., teff + 300.)
        rng = dict(ranges or {})
        rng.update({k: v for k, v in (('teff', teff_range), ('logg', logg_range), ('met', met_range),
                                      ('alpha', alpha_range)) if v is not None})
        unknown = set(rng) - set(self.axes)
        if unknown:
            raise ValueError(f'grid {self.name} has no axes {sorted(unknown)} (axes: {self.axes})')
        priors = dict(priors or {})
        defaults = self.meta.defaults()
        keep = np.ones(len(self.points), dtype=bool)
        for i, a in enumerate(self.axes):
            if a in rng:
                lo, hi = rng[a]
                vals = self.axis_values(a)
                if lo == hi and not np.isclose(vals, lo, rtol=0., atol=1e-9).any():  # a single value: exactly it
                    near = vals[np.argsort(np.abs(vals - lo))[:2]]
                    raise ValueError(f'grid {self.name} has no {a} = {lo:g}; the nearest values are '
                                     f'{", ".join(f"{v:g}" for v in sorted(near))}')
                keep &= (self.points[:, i] >= lo - 1e-9) & (self.points[:, i] <= hi + 1e-9)
            elif a not in ('teff', 'logg'):
                vals = self.axis_values(a)
                target = priors.get(a, defaults.get(a, vals[len(vals) // 2]))
                keep &= np.isclose(self.points[:, i], vals[np.argmin(np.abs(vals - target))])
        singles = {a: lo for a, (lo, hi) in rng.items() if lo == hi}
        if singles and not keep.any():  # never let a caller's nearest-point fallback break a single-value constraint
            raise ValueError(f'grid {self.name} has no model with '
                             f'{", ".join(f"{a} = {v:g}" for a, v in singles.items())} within the other ranges '
                             f'({", ".join(f"{a} {lo:g}-{hi:g}" for a, (lo, hi) in rng.items() if lo != hi)})')
        return sorted(tuple(float(x) for x in p) for p in self.points[keep])


def _fmt_params(p: Mapping[str, float], short: bool = False) -> str:
    if short:
        return '/'.join(f'{v:g}' for v in p.values())
    return ', '.join(f'{k} {v:g}' for k, v in p.items())


# ---------------------------------------------------------------------------------------------------------------
# medium verification
# ---------------------------------------------------------------------------------------------------------------
def _line_minimum(wave: np.ndarray, flux: np.ndarray, centre: float, half: float) -> float | None:
    """Wavelength of the flux minimum within ±half of centre, refined by a parabola; None if not a clear dip"""
    sel = np.flatnonzero(np.abs(wave - centre) <= half)
    if len(sel) < 5:
        return None
    i = sel[np.argmin(flux[sel])]
    if i in (sel[0], sel[-1]) or i == 0 or i == len(wave) - 1:
        return None
    x0, _, curv = parabola_vertex(wave[i - 1:i + 2] - wave[i], flux[i - 1:i + 2])
    return float(wave[i] + x0) if curv > 0 else float(wave[i])


def measure_medium(wave: np.ndarray, flux: np.ndarray) -> dict:
    """
    Decide whether a model's wavelengths are in air or vacuum from the minima of the alkali resonance lines

    Each line minimum is located within ±(|λ_vac − λ_air| + 1 Å) of the mid-point and assigned to the closer
    of the NIST vacuum and air wavelengths. `wave` is the model's own (unconverted) λ [Å]. Returns 'medium'
    ('air', 'vacuum', or None if no line could be measured), 'n_air', 'n_vacuum' and the per-line
    'offsets_air' and 'offsets_vacuum' [Å].
    """
    n_air = n_vac = 0
    off_air, off_vac = [], []
    for _, lam_vac in medium_check_lines():
        lam_air = float(vac_to_air(lam_vac))
        mid, half = 0.5 * (lam_vac + lam_air), 0.5 * abs(lam_vac - lam_air) + 1.
        lam_min = _line_minimum(wave, flux, mid, half)
        if lam_min is None:
            continue
        d_air, d_vac = lam_min - lam_air, lam_min - lam_vac
        off_air.append(d_air)
        off_vac.append(d_vac)
        if abs(d_air) < abs(d_vac):
            n_air += 1
        else:
            n_vac += 1
    medium = None if n_air + n_vac == 0 else ('air' if n_air > n_vac else 'vacuum' if n_vac > n_air else None)
    return dict(medium=medium, n_air=n_air, n_vacuum=n_vac, offsets_air=off_air, offsets_vacuum=off_vac)


def verify_medium(grid: TemplateGrid, teff: float | None = None, logg: float | None = None) -> dict:
    """
    Check a grid's declared medium against the alkali minima of one template (default: nearest the grid's middle).

    Returns `measure_medium`'s result plus 'declared' and 'file'; raises `MediumMismatchError` on a disagreement.
    """
    b = grid.bounds()
    mid = {a: 0.5 * (lo + hi) for a, (lo, hi) in b.items()}
    if teff is not None:
        mid['teff'] = teff
    if logg is not None:
        mid['logg'] = logg
    path = grid._index[grid.nearest(**mid)]
    wave, flux = read_two_column(path)
    res = measure_medium(wave, flux)
    res.update(declared=grid.meta.medium, file=path.name)
    if res['medium'] is None:
        log.warning('Could not measure the wavelength medium of %s from %s; trusting the declared %s',
                    grid.name, path.name, grid.meta.medium)
    elif res['medium'] != grid.meta.medium:
        raise MediumMismatchError(f'grid {grid.name} declares {grid.meta.medium} wavelengths but the alkali minima in '
                                  f'{path.name} match {res["medium"]} ({res["n_air"]} air vs {res["n_vacuum"]} '
                                  f'vacuum lines)')
    else:
        offs = res['offsets_air'] if res['medium'] == 'air' else res['offsets_vacuum']
        log.info('Grid %s: declared medium %s confirmed (%d lines, median offset %.3f Å)', grid.name,
                 grid.meta.medium, len(offs), float(np.median(offs)))
    return res


# ---------------------------------------------------------------------------------------------------------------
# download from SVO
# ---------------------------------------------------------------------------------------------------------------
def cache_dir() -> Path:
    """The user cache directory for downloaded templates (platformdirs; overridable with $RVFITTER_CACHE)"""
    import platformdirs
    env = os.environ.get('RVFITTER_CACHE')
    return Path(env) if env else Path(platformdirs.user_cache_dir('rvfitter')) / 'templates'


def _fetch(url: str) -> bytes:
    """GET a URL, transient errors retried"""
    from .grid_sources import fetch
    return fetch(url, f'GET {url}')


def _parse_ssap(votable_bytes: bytes) -> list[dict]:
    """Rows of an SSAP VOTable as dicts with 'url' and every numeric parameter column (lower-case names)"""
    import io

    from astropy.io.votable import parse_single_table
    table = parse_single_table(io.BytesIO(votable_bytes)).to_table()
    names = {n.lower(): n for n in table.colnames}

    def find(*cands):
        for c in cands:
            for low, orig in names.items():
                if low == c or low.endswith(c):
                    return orig
        return None

    url_col = find('access_url', 'access.reference', 'acref', 'spectrum', 'url')
    teff_col, logg_col = find('teff'), find('logg')
    if url_col is None or teff_col is None or logg_col is None:
        raise ValueError(f'unrecognised SSAP response columns: {table.colnames}')
    aliases = {'met': ('meta', 'met', 'feh', 'mh', 'z'), 'alpha': ('alpha', 'afe'), 'co': ('co', 'c_o', 'c/o'),
               'kzz': ('kzz', 'logkzz'), 'fsed': ('fsed',)}
    cols = {'teff': teff_col, 'logg': logg_col}
    for axis, cands in aliases.items():
        col = find(*cands)
        if col is not None and col not in cols.values():
            cols[axis] = col
    rows = []
    for row in table:
        d = {'url': str(row[url_col])}
        d.update({axis: float(row[col]) for axis, col in cols.items()})
        rows.append(d)
    return rows


def _svo_two_column(votable_bytes: bytes) -> bytes:
    """An SVO spectrum (VOTable: WAVELENGTH [Å], FLUX) as the two-column text `read_two_column` reads"""
    import io

    from astropy.io.votable import parse_single_table
    t = parse_single_table(io.BytesIO(votable_bytes)).to_table()
    if not {'WAVELENGTH', 'FLUX'} <= set(t.colnames):
        raise ValueError(f'unexpected SVO spectrum columns: {t.colnames}')
    if str(t['WAVELENGTH'].unit).lower() not in ('angstrom', 'a'):
        raise ValueError(f'unexpected SVO wavelength unit: {t["WAVELENGTH"].unit}')
    out = io.BytesIO()
    np.savetxt(out, np.column_stack([np.asarray(t['WAVELENGTH'], float), np.asarray(t['FLUX'], float)]),
               fmt='%.6f %.6e')
    return out.getvalue()


def _generic_name(p: Mapping[str, float]) -> str:
    p = {a: float(p[a]) + 0. for a in (*STANDARD_AXES, 'co', 'kzz', 'fsed') if a in p}  # -0.0 (Lyon "-0.0") → +0.00
    name = f't{p["teff"]:g}_g{p["logg"]:.2f}_m{p.get("met", 0.):+.2f}_a{p.get("alpha", 0.):+.2f}'
    for axis in ('co', 'kzz', 'fsed'):
        if axis in p:
            name += f'_{axis}{p[axis]:g}'
    return name + '.txt'


def download(grid: str = 'bt-settl-cifist', teff_range: tuple[float, float] = (1200., 3000.),
             logg_range: tuple[float, float] = (4.5, 5.5), met_range: tuple[float, float] | None = None,
             alpha_range: tuple[float, float] | None = None, *, ranges: Mapping[str, tuple[float, float]] | None = None,
             directory: str | Path | None = None, fetch: Callable[[str], bytes] | None = None, verify: bool = True,
             source: str = 'auto', source_dir: str | Path | None = None) -> TemplateGrid:
    """
    Download a template grid into the cache (`directory`, default `cache_dir() / grid`) and open it.

    The ranges are inclusive; an unranged met/alpha (or extra axis, e.g. ``ranges={'co': (0.5, 1.)}``) is held at
    the grid default. `source` is 'svo', 'zenodo' or 'auto' (the grid's one source: SVO if it serves the
    grid, else Zenodo, or the Hamburg repository for PHOENIX NewEra; the manifest records the source). `source_dir`
    instead takes the models from a local
    folder, with no download: a Zenodo grid's original distributed files (the archives, or the files extracted
    from them; `grid_sources.convert_folder`), else two-column spectra under the SVO/Lyon names or a folder in
    rvfitter's own format, merged into the cached grid (`_merge_folder`). `fetch` (URL → bytes) replaces the SVO
    GET (tests, proxies); `verify` verifies, or for 'auto' measures, the medium.
    """
    from . import grid_sources
    if source not in ('auto', 'svo', 'zenodo'):
        raise ValueError(f"source must be 'auto', 'svo' or 'zenodo', not {source!r}")
    meta = KNOWN_GRIDS.get(grid)
    if meta is None:
        raise ValueError(f'unknown grid {grid!r}; choose from {sorted(KNOWN_GRIDS)}')
    defaults = meta.defaults()
    # an unranged met/alpha is held at the grid default (solar, unenhanced), not the whole axis
    want = {'teff': tuple(teff_range), 'logg': tuple(logg_range),
            'met': tuple(met_range) if met_range is not None else (defaults['met'],) * 2,
            'alpha': tuple(alpha_range) if alpha_range is not None else (defaults['alpha'],) * 2,
            **{a: tuple(r) for a, r in (ranges or {}).items()}}
    directory = Path(directory) if directory is not None else cache_dir() / grid
    if source_dir is not None:
        if source != 'auto':
            raise ValueError(f'source_dir converts files from a folder; source={source!r} does not apply')
        for axis in meta.extra_axes:
            want.setdefault(axis, (defaults[axis],) * 2)
        folder = Path(source_dir)
        if grid in grid_sources.ZENODO_GRIDS and not (folder / METADATA_FILE).is_file():
            return _convert_folder(meta, want, folder, directory, verify)
        return _merge_folder(meta, want, folder, directory, verify)
    directory.mkdir(parents=True, exist_ok=True)
    # each known grid has one automatic source: SVO if it serves the grid, else its Zenodo record
    if meta.svo_model is not None and source in ('auto', 'svo'):
        return _download_svo(meta, want, directory, fetch or _fetch, verify)
    if source == 'svo':
        raise ValueError(f'grid {grid} is not served by SVO; use source="zenodo" or "auto"')
    if grid == grid_sources.NEWERA:
        if source == 'zenodo':
            raise ValueError(f'grid {grid} is not on Zenodo (it is in the Hamburg repository); use source="auto"')
    elif grid not in grid_sources.ZENODO_GRIDS:
        raise ValueError(f'grid {grid} has no automatic upstream source: download it manually from {meta.upstream} '
                         f'and open the directory with a GridMeta (templates.local_dir)')
    for axis in meta.extra_axes:
        want.setdefault(axis, (defaults[axis],) * 2)
    return _download_converted(meta, want, directory, verify)


def _manifest(directory: Path) -> tuple[Path, dict]:
    """`manifest.json` of a download directory (file → sha256, source and parameters) and its contents"""
    path = directory / 'manifest.json'
    return path, json.loads(path.read_text()) if path.exists() else {}


def _finish(directory: Path, meta: GridMeta, manifest_path: Path, manifest: dict, verify: bool) -> TemplateGrid:
    """Write the manifest and the metadata of a downloaded grid (generic file names) and open it"""
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    tg = TemplateGrid(directory, meta=replace(meta, pattern=GENERIC_PATTERN, teff_scale=1.), verify=verify)
    if verify:
        tg._ensure_verified()  # an 'auto' medium is measured here
    write_metadata(directory, tg.meta)
    return tg


def _generic_writer(meta: GridMeta, directory: Path, manifest: dict, media: set) -> Callable:
    """The `write` callback of `grid_sources`: a model → '<directory>/<generic name>.part', recorded in `manifest`
    (and its declared medium in `media`); returns the final path"""
    defaults = meta.defaults()

    def write(params, wave, flam, medium, prov):
        p = {a: params.get(a, defaults.get(a, 0.)) for a in meta.axes}
        path = directory / _generic_name(p)
        part = path.with_name(path.name + '.part')  # grid_sources renames it once its checksum has passed
        with open(part, 'w') as fh:
            np.savetxt(fh, np.c_[wave, flam], fmt='%.6f %.6e')
        manifest[path.name] = dict(sha256=hashlib.sha256(part.read_bytes()).hexdigest(), **p, **prov)
        if medium:
            media.add(medium)
        return path
    return write


def _finish_converted(meta: GridMeta, directory: Path, manifest_path: Path, manifest: dict, media: set,
                      verify: bool) -> TemplateGrid:
    """`_finish` for a grid converted from its upstream files: the provenance and any declared medium"""
    from . import grid_sources
    pv = grid_sources.provenance(meta.name)
    log.info('%s: licence %s, record %s, DOI %s; please cite: %s', meta.name, pv['license'], pv['record'],
             pv['doi'], pv['citation'])
    medium = media.pop() if len(media) == 1 else meta.medium  # a header-declared medium is still verified
    return _finish(directory, replace(meta, medium=medium, **pv), manifest_path, manifest, verify)


def _download_converted(meta: GridMeta, want: dict, directory: Path, verify: bool) -> TemplateGrid:
    """Download from the grid's Zenodo record, or the Hamburg repository for PHOENIX NewEra (see `grid_sources`);
    files are written in the generic format"""
    from . import grid_sources
    manifest_path, manifest = _manifest(directory)
    media = set()
    write = _generic_writer(meta, directory, manifest, media)
    if meta.name == grid_sources.NEWERA:  # one file per model: those the manifest already vouches for are kept
        cached = frozenset(e['checksum'] for name, e in manifest.items() if (directory / name).is_file()
                           and hashlib.sha256((directory / name).read_bytes()).hexdigest() == e['sha256'])
        paths = grid_sources.download_newera(want, directory, axes=meta.axes, write=write, cached=cached)
    else:
        paths = grid_sources.download_zenodo(meta.name, want, directory, axes=meta.axes, write=write)
    log.info('%s: %d models downloaded to %s', meta.name, len(paths), directory)
    return _finish_converted(meta, directory, manifest_path, manifest, media, verify)


def _merge_folder(meta: GridMeta, want: dict, folder: Path, directory: Path, verify: bool) -> TemplateGrid:
    """
    Add the models of a local `folder` within the `want` ranges to the grid in `directory` (created if absent).

    The folder holds either rvfitter's own format (generic names with its `rvfitter_grid.toml`, e.g. another
    cache) or two-column text spectra (wavelength [Å], flux) under the names SVO and Lyon use (lte020-5.0-0.0a+0.0
    ... .txt or .dat; the grid's known medium). The models are written in the generic format and added to the
    manifest; the points already there are kept. With `verify`, the folder's declared medium is checked on its
    spectra, and it must equal the cached grid's (MediumMismatchError). A point already cached with different
    values raises ValueError before anything is written.
    """
    own = (folder / METADATA_FILE).is_file()
    src = TemplateGrid(folder, meta=None if own else meta, verify=verify)
    if src.name != meta.name:
        raise ValueError(f'{folder} holds grid {src.name}, not {meta.name}')
    if verify:
        src._ensure_verified()
    dest = _read_metadata(directory) if directory.is_dir() else None
    if dest is not None and dest.medium != src.meta.medium:
        raise MediumMismatchError(f'{folder} is in {src.meta.medium} wavelengths but the grid in {directory} is in '
                                  f'{dest.medium}: convert one of them first')
    picked: dict[str, tuple[Path, dict]] = {}
    for path, point in zip(src.files, src.points, strict=True):
        p = dict(zip(src.axes, map(float, point), strict=True))
        if all(lo - 1e-9 <= p[a] <= hi + 1e-9 for a, (lo, hi) in want.items() if a in p):
            name = _generic_name(p)
            if name in picked:
                raise ValueError(f'{folder}: {picked[name][0].name} and {path.name} are the same grid point ({name})')
            picked[name] = (path, p)
    if not picked:
        raise FileNotFoundError(f'{folder} has no {meta.name} models in the requested ranges '
                                f'({", ".join(f"{a} {lo:g}-{hi:g}" for a, (lo, hi) in want.items())})')
    new, conflicts = {}, []
    for name, (path, p) in picked.items():
        if not (directory / name).is_file():
            new[name] = (path, p)
            continue
        (w0, f0), (w1, f1) = read_two_column(directory / name), read_two_column(path)
        if not (len(w0) == len(w1) and np.allclose(w0, w1, rtol=0., atol=1e-5) and np.allclose(f0, f1, rtol=1e-5)):
            conflicts.append(f'{path.name} → {name}')
    if conflicts:
        raise ValueError(f'{len(conflicts)} model(s) in {folder} differ from those already in {directory}: '
                         f'{"; ".join(conflicts)}. Nothing was written; remove one of each pair first')
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path, manifest = _manifest(directory)
    _, src_manifest = _manifest(folder)
    for name, (path, p) in new.items():
        wave, flux = read_two_column(path)
        with open(directory / name, 'w') as fh:
            np.savetxt(fh, np.c_[wave, flux], fmt='%.6f %.6e')
        manifest[name] = {**src_manifest.get(path.name, {}), **p, 'from': str(path.resolve()),
                          'sha256': hashlib.sha256((directory / name).read_bytes()).hexdigest()}
    log.info('%s: %d model(s) added from %s to %s (%d already there)', meta.name, len(new), folder, directory,
             len(picked) - len(new))
    return _finish(directory, dest or src.meta, manifest_path, manifest, verify)


def _lattice(lo: float, hi: float, step: float) -> np.ndarray:
    """The multiples of `step` within [lo, hi], or [lo] for a single value"""
    if lo == hi:
        return np.array([lo])
    return np.arange(np.ceil(lo / step - 1e-9) * step, hi + 1e-9, step)


def _convert_folder(meta: GridMeta, want: dict, folder: Path, directory: Path, verify: bool) -> TemplateGrid:
    """
    Convert the grid's original files in `folder` (`grid_sources.convert_folder`) into `directory`. The models are
    converted into a temporary folder next to `directory` and moved into place only if every requested Teff/log g
    point (the multiples of `AXIS_SCALE` within the ranges) is present; otherwise nothing is written and the error
    names the missing points and the expected files.
    """
    from . import grid_sources
    spec = grid_sources.ZENODO_GRIDS[meta.name]
    directory.parent.mkdir(parents=True, exist_ok=True)
    manifest, media = {}, set()
    with tempfile.TemporaryDirectory(prefix=f'.{directory.name}-', dir=directory.parent) as tmp:
        paths = grid_sources.convert_folder(meta.name, folder, want, axes=meta.axes,
                                            write=_generic_writer(meta, Path(tmp), manifest, media))
        have = [(manifest[p.name]['teff'], manifest[p.name]['logg']) for p in paths]
        missing = [(t, g) for t in _lattice(*want['teff'], AXIS_SCALE['teff'])
                   for g in _lattice(*want['logg'], AXIS_SCALE['logg'])
                   if not any(abs(t - a) < 1e-6 and abs(g - b) < 0.01 for a, b in have)]
        if not paths or missing:
            what = (f'models at Teff/log g {", ".join(f"{t:g}/{g:g}" for t, g in missing)}' if paths and missing
                    else f'models within {want}')
            raise FileNotFoundError(f'{folder} has no {meta.name} {what}; expected {spec.files}. Nothing was '
                                    f'written; add the files or narrow the ranges')
        directory.mkdir(exist_ok=True)
        for p in paths:
            os.replace(p, directory / p.name)
    manifest_path, old = _manifest(directory)
    log.info('%s: %d models converted from %s into %s', meta.name, len(paths), folder, directory)
    return _finish_converted(meta, directory, manifest_path, {**old, **manifest}, media, verify)


def _nearest(rows: Sequence[Mapping[str, float]], axis: str, value: float) -> list[float]:
    """The (up to two) values of ``axis`` in ``rows`` nearest ``value``"""
    vals = sorted({float(r[axis]) for r in rows if axis in r}, key=lambda x: abs(x - value))
    return sorted(vals[:2])


def _download_svo(meta: GridMeta, want: dict, directory: Path, fetch: Callable[[str], bytes],
                  verify: bool) -> TemplateGrid:
    """Download from the SVO theory server; cached files whose SHA-256 matches the manifest are not refetched"""
    if not meta.verified:
        log.warning('Grid %s: the SVO model id %r is not yet verified; if the query fails, check '
                    '"rvfitter templates list --available"', meta.name, meta.svo_model)
    params = dict(model=meta.svo_model, REQUEST='queryData')
    svo_names = {'teff': 'teff', 'logg': 'logg', 'met': 'meta', 'alpha': 'alpha'}
    for axis, (lo, hi) in want.items():
        params[f'{svo_names.get(axis, axis)}_min'] = lo
        params[f'{svo_names.get(axis, axis)}_max'] = hi
    log.info('Querying SVO for %s (%s)', meta.name, ', '.join(f'{a} {lo:g} to {hi:g}' for a, (lo, hi) in want.items()))
    rows = _parse_ssap(fetch(f'{SVO_SSAP_URL}?{urllib.parse.urlencode(params)}'))
    rows = [r for r in rows if all(lo - 1e-9 <= r.get(a, lo) <= hi + 1e-9 for a, (lo, hi) in want.items())]
    if not rows:
        points = {a: lo for a, (lo, hi) in want.items() if lo == hi}
        near = ''
        if points:  # a single value with no model: ask again without it and name the nearest values SVO has
            wide = {k: v for k, v in params.items() if k.rsplit('_', 1)[0] not in
                    {svo_names.get(a, a) for a in points}}
            seen = _parse_ssap(fetch(f'{SVO_SSAP_URL}?{urllib.parse.urlencode(wide)}'))
            near = '; '.join(f'{a} = {v:g}: nearest {", ".join(f"{x:g}" for x in _nearest(seen, a, v))}'
                             for a, v in points.items() if _nearest(seen, a, v) not in ([], [v]))
        raise FileNotFoundError(f'SVO returned no {meta.name} models in the requested ranges' +
                                (f' (no grid point at {near})' if near else ''))
    manifest_path, manifest = _manifest(directory)
    for i, r in enumerate(rows, 1):
        name = _generic_name(r)
        path = directory / name
        known = manifest.get(name)
        if path.exists() and known and hashlib.sha256(path.read_bytes()).hexdigest() == known['sha256']:
            log.debug('[%d/%d] %s cached', i, len(rows), name)
            continue
        log.info('[%d/%d] downloading %s', i, len(rows), name)
        data = _svo_two_column(fetch(r['url']))
        path.write_bytes(data)
        manifest[name] = dict(sha256=hashlib.sha256(data).hexdigest(), **r)
    return _finish(directory, meta, manifest_path, manifest, verify)


def available(fetch: Callable[[str], bytes] | None = None, grids: Sequence[str] | None = None) -> dict[str, dict]:
    """{grid: {'svo_model', 'ok', 'n' (rows at 1900–2100 K), 'error'}} from a small SVO SSAP query per grid."""
    fetch = fetch or _fetch
    out = {}
    for name in grids or sorted(KNOWN_GRIDS):
        meta = KNOWN_GRIDS[name]
        if meta.svo_model is None:
            continue
        q = urllib.parse.urlencode(dict(model=meta.svo_model, REQUEST='queryData', teff_min=1900, teff_max=2100))
        try:
            rows = _parse_ssap(fetch(f'{SVO_SSAP_URL}?{q}'))
            out[name] = dict(svo_model=meta.svo_model, ok=bool(rows), n=len(rows), error='')
        except (OSError, ValueError, ExpatError, http.client.HTTPException) as exc:  # reported per grid
            out[name] = dict(svo_model=meta.svo_model, ok=False, n=0, error=str(exc)[:200])
    return out


def _cli_telluric(args) -> int:
    """`rvfitter templates telluric [--build]`: the model's status and provenance, or build it"""
    from .calibration import telluric, telluric_build
    path = Path(args.out).resolve() if args.out else telluric.cache_path()
    if args.build:
        try:
            telluric_build.build(path, line_cache=args.line_cache, force=args.force)
        except (OSError, http.client.HTTPException) as exc:
            log.error('Building the telluric model failed: %s', exc)
            return 1
    if not path.is_file():
        log.info('Telluric model: not built (%s); build it with `%s`', path, telluric.BUILD_COMMAND)
        return 0
    m = telluric._load(str(path))
    log.info('Telluric model: %s (%.0f-%.0f Å)', path, m.wmin, m.wmax)
    for key in ('source', 'builder', 'built', 'citation', 'terms'):
        if m.meta.get(key):
            log.info('  %s: %s', key, m.meta[key])
    return 0


def cli_main(argv: Sequence[str] | None = None) -> int:
    """`rvfitter templates download|list|verify|telluric`; returns the exit code."""
    import argparse
    parser = argparse.ArgumentParser(prog='rvfitter templates', description='Manage template grids.')
    sub = parser.add_subparsers(dest='action', required=True)
    d = sub.add_parser('download', help='download a grid (SVO, Zenodo or the Hamburg repository), or convert its '
                                        'original files (--from)')
    d.add_argument('--grid', default='bt-settl-cifist', choices=sorted(KNOWN_GRIDS))
    d.add_argument('--teff', nargs=2, type=float, default=(1200., 3000.), metavar=('MIN', 'MAX'), help='K')
    d.add_argument('--logg', nargs=2, type=float, default=(4.5, 5.5), metavar=('MIN', 'MAX'))
    d.add_argument('--met', nargs=2, type=float, default=None, metavar=('MIN', 'MAX'), help='[M/H]')
    d.add_argument('--alpha', nargs=2, type=float, default=None, metavar=('MIN', 'MAX'), help='[alpha/M]')
    d.add_argument('--range', nargs=3, action='append', default=[], metavar=('AXIS', 'MIN', 'MAX'),
                   help='range of an extra axis (e.g. --range co 0.5 1.0)')
    d.add_argument('--dir', default=None)
    d.add_argument('--source', choices=('auto', 'svo', 'zenodo'), default='auto',
                   help='where to download from (auto: SVO for the BT-Settl grids, the Hamburg repository for '
                        'PHOENIX NewEra, Zenodo for the others)')
    d.add_argument('--from', dest='source_dir', default=None, metavar='DIR',
                   help="take the models from DIR instead of downloading: a Zenodo grid's original files (the "
                        'archives, or the files extracted from them), or two-column spectra under the SVO/Lyon names, '
                        "or a folder in rvfitter's format, merged into the cached grid")
    ls = sub.add_parser('list', help='list the grids in the cache or a directory, or those available on SVO')
    ls.add_argument('--dir', default=None)
    ls.add_argument('--available', action='store_true', help='query SVO for the known grids')
    v = sub.add_parser('verify', help='check the declared wavelength medium of a grid')
    v.add_argument('directory')
    v.add_argument('--grid', default=None)
    t = sub.add_parser('telluric', help='show, or build (--build), the HITRAN telluric transmission model')
    t.add_argument('--build', action='store_true', help='build it from HITRAN line lists (fetched once, ~90 MB)')
    t.add_argument('--force', action='store_true', help='rebuild even if it exists')
    t.add_argument('--out', default=None, help='model file (default: the user cache)')
    t.add_argument('--line-cache', default=None, help='directory of the HITRAN line files (default: next to --out)')
    args = parser.parse_args(argv)

    if args.action == 'telluric':
        return _cli_telluric(args)

    if args.action == 'download':
        extra = {a: (float(lo), float(hi)) for a, lo, hi in args.range}
        tg = download(args.grid, tuple(args.teff), tuple(args.logg), None if args.met is None else tuple(args.met),
                      None if args.alpha is None else tuple(args.alpha), ranges=extra, directory=args.dir,
                      source=args.source, source_dir=args.source_dir)
        log.info('%s: %d templates in %s (medium %s)', tg.name, len(tg.files), tg.directory, tg.meta.medium)
    elif args.action == 'list':
        if args.available:
            for name, st in available().items():
                note = '' if KNOWN_GRIDS[name].verified else ' (id unverified)'
                log.info('%-20s SVO model %-22s %s%s', name, st['svo_model'],
                         f'available ({st["n"]} models at 1900-2100 K)' if st['ok'] else
                         f'NOT available: {st["error"] or "no rows"}', note)
            return 0
        root = Path(args.dir) if args.dir else cache_dir()
        dirs = [root] + sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
        for d_ in dirs:
            if (d_ / METADATA_FILE).exists():
                tg = TemplateGrid(d_, verify=False)
                log.info('%s: %d templates, %s (%s)', tg.name, len(tg.files),
                         ', '.join(f'{a} {lo:g}-{hi:g}' for a, (lo, hi) in tg.bounds().items()), d_)
    else:
        tg = TemplateGrid(args.directory, grid=args.grid, verify=False)
        try:
            verify_medium(tg)
        except MediumMismatchError as err:
            log.error('%s', err)
            return 1
    return 0
