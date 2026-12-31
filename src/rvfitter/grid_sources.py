"""
Upstream sources of template grids other than SVO: the Zenodo records of the model papers, and the Hamburg research
data repository (FDR) for PHOENIX NewEra (`download_newera`).

Each supported grid maps to its Zenodo record(s) (verified live, see `ZENODO_GRIDS`), a rule choosing the record
files that cover the requested parameters, a file-name parser and a reader for the native format. Downloads:

- zip archives (SAND, Diamondback) are read remotely through HTTP range requests, so only the selected members
  are transferred; each member is checked by its zip CRC-32;
- tar.gz archives (Bobcat, Elf Owl) are streamed once; the selected members are converted on the fly, and the
  whole stream is checked against the MD5 checksum that Zenodo publishes (a mismatch deletes the converted
  files and raises).

`convert_folder` reads the same distributed files (the archives, or the model files extracted from them) from a
local folder instead, through the same parsers, readers and checks.

Every file is first written under a temporary name ('.part') in its final directory and renamed into place only
after its checksum has passed, so the cache never holds an unverified model; on any error the files written by
the call are removed. Transient network errors (timeouts, connection errors, HTTP 429 and 5xx) are retried
three times with exponential backoff; other HTTP errors are not.

Members are never extracted to their archive paths: only regular files whose names parse as models are read,
names are checked with the same rules as `archives` (no absolute paths, no '..'), a member above
`MAX_MEMBER_BYTES` is refused, and the output names are generated from the parsed parameters. The spectra keep
their native sampling and resolution; wavelengths are converted to Å and fluxes to F_λ (arbitrary scale), and the
medium is measured from the alkali lines when the grid is opened ('auto').

PHOENIX NewEra is one HDF5 file per model (about 125 MB, 13 million wavelengths from 900 Å to 930 µm), listed with
its MD5 checksum in the index file of the access record. Each file is streamed to a temporary file, checked against
that checksum, cut to `NEWERA_RANGE` and averaged into bins of λ/Δλ = `NEWERA_BINS` (the native spectrum is opacity
sampled at λ/Δλ ≥ 10⁶, and its authors advise a target resolution below a tenth of that); the wavelengths are vacuum.

All records are licensed CC-BY-4.0; cite the model papers (`templates.KNOWN_GRIDS[...].reference`). The
licence, record id(s), DOI and a citation string are returned by `provenance` and stored with the downloaded grid.
"""
import gzip
import hashlib
import http.client
import io
import json
import logging
import os
import re
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np

__all__ = ['ZENODO_API', 'ZenodoGrid', 'ZENODO_GRIDS', 'download_zenodo', 'convert_folder', 'record_files',
           'provenance', 'MAX_MEMBER_BYTES', 'LICENCE', 'RETRIES', 'NEWERA', 'NEWERA_INDEX', 'NEWERA_RANGE',
           'NEWERA_BINS', 'download_newera', 'newera_index', 'parse_newera', 'read_newera']

log = logging.getLogger(__name__)

ZENODO_API = 'https://zenodo.org/api/records/'
MAX_MEMBER_BYTES = 500 * 1024 ** 2
FLAMESKIMMER_R = 60_000.  # of the grid the published R 30 000 spectra were binned from (their 'rebinned_from')
LICENCE = 'CC-BY-4.0'
RETRIES = 3  # attempts per network operation
_BACKOFF = 2.  # s; the wait before attempt n + 1 is _BACKOFF * 2 ** (n - 1) seconds
_C_ANGSTROM = 2.99792458e18  # Å/s
USER_AGENT = 'rvfitter (github.com/Will-Cooper/rvfitter)'


# ---------------------------------------------------------------------------------------------------------------
# network entry points, shared by templates (SVO) and calibration.telluric_build (HITRAN); patched in tests
# ---------------------------------------------------------------------------------------------------------------
class RangeError(OSError):
    """A range request was not honoured by the server (not retried)"""


def _sleep(seconds: float) -> None:
    time.sleep(seconds)  # patched in tests


def _transient(exc: BaseException) -> bool:
    """Whether a network error may succeed on retry: timeouts, connection errors, HTTP 429 and 5xx"""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code == 429 or exc.code >= 500
    return isinstance(exc, (TimeoutError, ConnectionError, urllib.error.URLError, http.client.HTTPException))


def _retry(func: Callable, what: str, *, attempts: int = RETRIES):
    """Call `func()`, retrying transient errors with exponential backoff (1, 2, ... times `_BACKOFF` seconds)"""
    for attempt in range(1, attempts + 1):
        try:
            return func()
        except (OSError, http.client.HTTPException) as exc:
            if attempt == attempts or not _transient(exc):
                raise
            wait = _BACKOFF * 2 ** (attempt - 1)
            log.warning('%s failed (%s); retrying in %.0f s (attempt %d of %d)', what, exc, wait, attempt + 1,
                        attempts)
            _sleep(wait)


def urlopen(url: str, *, headers: Mapping[str, str] | None = None, timeout: float = 60.):
    """GET `url` with the rvfitter User-Agent (not retried; wrap in `_retry`)."""
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT, **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310 (fixed http(s) URLs)


def fetch(url: str, what: str, timeout: float = 60.) -> bytes:
    """The body of `url`, transient errors retried."""
    def get():
        with urlopen(url, timeout=timeout) as resp:
            return resp.read()
    return _retry(get, what)


def _fetch_json(url: str, timeout: float = 60.) -> dict:
    return json.loads(fetch(url, f'Zenodo query {url}', timeout))


def _open_stream(url: str, timeout: float = 120.):
    """A readable binary stream of a whole file"""
    return _retry(lambda: urlopen(url, timeout=timeout), f'Opening {url}')


class _RangeFile(io.RawIOBase):
    """
    A seekable read-only view of a remote file through HTTP range requests (for zipfile)

    Each request must be answered with HTTP 206 and, where the server sends it, a Content-Range that matches the
    request and the file size; otherwise `RangeError` is raised (a server that ignores 'Range' would send the
    whole file). Transient errors are retried.
    """

    def __init__(self, url: str, size: int):
        self.url, self.size, self.pos = url, int(size), 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def tell(self) -> int:
        return self.pos

    def _get(self, start: int, end: int) -> bytes:
        with urlopen(self.url, headers={'Range': f'bytes={start}-{end}'}, timeout=120) as r:
            status = getattr(r, 'status', None)
            if status != 206:
                raise RangeError(f'{self.url}: range request bytes={start}-{end} answered with HTTP {status}, '
                                 'not 206 (the server does not support range requests)')
            crange = r.headers.get('Content-Range') if getattr(r, 'headers', None) is not None else None
            if crange:
                m = re.match(r'^bytes (\d+)-(\d+)/(\d+|\*)$', crange.strip())
                if m is None or int(m[1]) != start or int(m[2]) > end or (m[3] != '*' and int(m[3]) != self.size):
                    raise RangeError(f'{self.url}: Content-Range {crange!r} does not match the request '
                                     f'bytes={start}-{end} of a {self.size}-byte file')
            data = r.read()
        if len(data) > end - start + 1:
            raise RangeError(f'{self.url}: {len(data)} bytes returned for the {end - start + 1}-byte range '
                             f'{start}-{end}')
        return data

    def readinto(self, b) -> int:
        if self.pos >= self.size or len(b) == 0:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        data = _retry(lambda: self._get(self.pos, end), f'Range read of {self.url}')
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def _open_zip(url: str, size: int) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(_RangeFile(url, size), buffer_size=1 << 20))


# ---------------------------------------------------------------------------------------------------------------
# native formats → (wavelength [Å], F_λ, medium or None)
# ---------------------------------------------------------------------------------------------------------------
def _text_columns(data: bytes, skip: int) -> tuple[np.ndarray, np.ndarray]:
    arr = np.loadtxt(io.BytesIO(data), skiprows=skip, usecols=(0, 1))
    return arr[:, 0], arr[:, 1]


def _sorted(w: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w, i = np.unique(w, return_index=True)  # sorted, duplicates dropped
    return w, f[i]


def read_bobcat(data: bytes) -> tuple[np.ndarray, np.ndarray, str | None]:
    """Sonora Bobcat: two header lines; wavelength [μm] (descending), F_ν [erg/cm²/s/Hz]; the record's members are
    gzip-compressed"""
    if data[:2] == b'\x1f\x8b':
        data = gzip.decompress(data)
    um, fnu = _text_columns(data, 2)
    w = um * 1e4
    return (*_sorted(w, fnu * _C_ANGSTROM / w ** 2), None)


def read_diamondback(data: bytes) -> tuple[np.ndarray, np.ndarray, str | None]:
    """Sonora Diamondback: three header lines; wavelength [μm], F_λ [W/m²/m]"""
    um, flam = _text_columns(data, 3)
    return (*_sorted(um * 1e4, flam * 1e-7), None)


def read_elfowl(data: bytes) -> tuple[np.ndarray, np.ndarray, str | None]:
    """Sonora Elf Owl: netCDF-4 (HDF5) with 'wavelength' [μm] and 'flux' [erg/s/cm²/cm]"""
    import h5py
    with h5py.File(io.BytesIO(data), 'r') as h:
        um = np.asarray(h['wavelength'][()], dtype=float)
        flux = np.asarray(h['flux'][()], dtype=float)
    return (*_sorted(um * 1e4, flux * 1e-8), None)


def read_flameskimmer(data: bytes) -> tuple[np.ndarray, np.ndarray, str | None]:
    """
    Sonora Flame Skimmer: netCDF-4 (HDF5) with 'wavelength' [μm] and 'flux_emission' [erg/s/cm²/cm]

    The published wavelengths are half a pixel of the original R 60 000 grid (2.50 km/s) too short, and are corrected
    here: every molecular band and atomic line, from 1200 to 2400 K at [M/H] -0.5, 0 and 0.5, is 2.5 km/s (median of
    399 windows; quartiles 2.4 and 2.7) blue of Sonora Diamondback's and NewEra's, which agree with each other within
    0.1 km/s. A line list would shift each species differently. Measured on Zenodo record 20030439, 2026-12-31.
    """
    import h5py
    with h5py.File(io.BytesIO(data), 'r') as h:
        um = np.asarray(h['wavelength'][()], dtype=float)
        flux = np.asarray(h['flux_emission'][()], dtype=float)
    return (*_sorted(um * 1e4 * (1. + 0.5 / FLAMESKIMMER_R), flux * 1e-8), None)


def read_sand(data: bytes) -> tuple[np.ndarray, np.ndarray, str | None]:
    """SAND: FITS, extension 1 'Wavelength' [Å] and 'Flux density' [erg/s/cm²/Å]; AIRORVAC in the primary header"""
    from astropy.io import fits
    with fits.open(io.BytesIO(data)) as h:
        med = str(h[0].header.get('AIRORVAC', '')).strip().lower()
        d = h[1].data
        w = np.asarray(d['Wavelength'], dtype=float)
        f = np.asarray(d['Flux density'], dtype=float)
    medium = 'vacuum' if med.startswith('vac') else 'air' if med.startswith('air') else None
    return (*_sorted(w, f), medium)


# ---------------------------------------------------------------------------------------------------------------
# member-name parsers → parameters
# ---------------------------------------------------------------------------------------------------------------
def _logg_from_mks(g: str) -> float:
    return float(np.round(np.log10(float(g)) + 2., 2))


def parse_bobcat(name: str) -> dict | None:
    # the members are 'spectra/sp_t1000g316nc_m0.0.gz' (gzip-compressed; checked against record 5063476)
    m = re.match(r'^sp_t(?P<teff>\d+)g(?P<g>\d+)nc_m(?P<met>[-+]?\d+\.\d+)(?:_co(?P<co>\d+(?:\.\d+)?))?(?:\.gz)?$',
                 name)
    if m is None:
        return None
    return dict(teff=float(m['teff']), logg=_logg_from_mks(m['g']), met=float(m['met']), alpha=0.,
                co=float(m['co']) if m['co'] else 1.0)


def parse_diamondback(name: str) -> dict | None:
    m = re.match(r'^t(?P<teff>\d+)g(?P<g>\d+)(?:f(?P<fsed>\d+)|nc)_m(?P<met>[-+]?\d+\.\d+)_co(?P<co>[\d.]+)\.spec$',
                 name)
    if m is None:
        return None
    # fsed = 0 encodes the cloud-free ("nc") models
    return dict(teff=float(m['teff']), logg=_logg_from_mks(m['g']), met=float(m['met']), alpha=0.,
                fsed=float(m['fsed']) if m['fsed'] else 0.)


def parse_elfowl(name: str) -> dict | None:
    m = re.match(r'^spectra_logzz_(?P<kzz>[\d.]+)_teff_(?P<teff>[\d.]+)_grav_(?P<g>[\d.]+)_mh_(?P<met>[-+\d.]+)'
                 r'_co_(?P<co>[\d.]+)\.nc$', name)
    if m is None:
        return None
    return dict(teff=float(m['teff']), logg=_logg_from_mks(m['g']), met=float(m['met']), alpha=0.,
                co=float(m['co']), kzz=float(m['kzz']))


def parse_flameskimmer(name: str) -> dict | None:
    """The disequilibrium models only: their names carry the mixing strength log K_zz"""
    m = re.match(r'^spectra_logkzz_(?P<kzz>[\d.]+)_teff_(?P<teff>[\d.]+)_grav_(?P<g>[\d.]+)_mh_(?P<met>[-+\d.]+)'
                 r'_co_(?P<co>[\d.]+)_R30000\.nc$', name)
    if m is None:
        return None
    return dict(teff=float(m['teff']), logg=_logg_from_mks(m['g']), met=float(m['met']), alpha=0.,
                co=float(m['co']), kzz=float(m['kzz']))


def parse_sand(name: str) -> dict | None:
    m = re.match(r'^SAND_z(?P<met>[-+]?[\d.]+)_a(?P<alpha>[-+]?[\d.]+)_t(?P<teff>\d+)_g(?P<logg>[\d.]+)_(?P<conv>\w+)'
                 r'\.fits$', name)
    if m is None:
        return None
    return dict(teff=float(m['teff']), logg=float(m['logg']), met=float(m['met']), alpha=float(m['alpha']))


# ---------------------------------------------------------------------------------------------------------------
# record-file selection
# ---------------------------------------------------------------------------------------------------------------
def _within(v: float, rng: tuple[float, float] | None, tol: float = 1e-6) -> bool:
    return rng is None or rng[0] - tol <= v <= rng[1] + tol


def files_bobcat(key: str, want: Mapping[str, tuple[float, float]]) -> bool:
    m = re.match(r'^spectra_m(?P<met>[-+]\d\.\d)(?:_co(?P<co>[\d.]+)_g1000nc)?\.tar\.gz$', key)
    if m is None:
        return False
    co = float(m['co']) if m['co'] else 1.0
    return _within(float(m['met']), want.get('met')) and _within(co, want.get('co', (1.0, 1.0)))


def files_elfowl(key: str, want: Mapping[str, tuple[float, float]]) -> bool:
    m = re.match(r'^teff_(?P<lo>\d+)_(?P<hi>\d+)\.tar\.gz$', key)
    if m is None:
        return False
    lo, hi = want.get('teff', (0., np.inf))
    return float(m['lo']) <= hi and float(m['hi']) >= lo


def files_flameskimmer(key: str, want: Mapping[str, tuple[float, float]]) -> bool:
    m = re.match(r'^spectra_R30k_set\d+_teff_(?P<lo>\d+)-(?P<hi>\d+)_deq\.zip$', key)
    if m is None:
        return False
    lo, hi = want.get('teff', (0., np.inf))
    return float(m['lo']) <= hi and float(m['hi']) >= lo


def _single(name: str) -> Callable[[str, Mapping], bool]:
    return lambda key, want: key == name


@dataclass(frozen=True)
class ZenodoGrid:
    """How to fetch one grid from Zenodo"""
    records: tuple[str, ...]  # Zenodo record ids (verified live)
    select_file: Callable[[str, Mapping[str, tuple[float, float]]], bool]
    parse: Callable[[str], dict | None]
    read: Callable[[bytes], tuple[np.ndarray, np.ndarray, str | None]]
    member_filter: Callable[[str], bool] = staticmethod(lambda path: True)
    files: str = ''  # the distributed files, as `convert_folder` expects them in a folder (for error messages)
    doi: str = ''
    citation: str = ''  # what to cite for the models (the record is CC-BY-4.0)


# record ids verified against the live Zenodo API on 2026-10-27 (titles, CC-BY-4.0 licences and file lists)
ZENODO_GRIDS: dict[str, ZenodoGrid] = {
    'sonora-bobcat': ZenodoGrid(('5063476',), files_bobcat, parse_bobcat, read_bobcat,
                                files="the record's spectra_m<[M/H]>.tar.gz, or its extracted "
                                      'sp_t<Teff>g<g>nc_m<[M/H]>[.gz] files',
                                doi='10.5281/zenodo.5063476',
                                citation='Marley et al. 2021, ApJ 920, 85 (Sonora Bobcat); Zenodo record 5063476'),
    'sonora-diamondback': ZenodoGrid(('12735103',), _single('spectra.zip'), parse_diamondback, read_diamondback,
                                     files="the record's spectra.zip, or its extracted "
                                           't<Teff>g<g>{f<fsed>|nc}_m<[M/H]>_co<C/O>.spec files',
                                     doi='10.5281/zenodo.12735103',
                                     citation='Morley et al. 2024, ApJ 975, 59 (Sonora Diamondback); '
                                              'Zenodo record 12735103'),
    'sonora-elfowl': ZenodoGrid(('15150865', '15150874', '15150881'), files_elfowl, parse_elfowl, read_elfowl,
                                files="the records' teff_<min>_<max>.tar.gz, or their extracted "
                                      'spectra_logzz_<kzz>_teff_<Teff>_grav_<g>_mh_<[M/H]>_co_<C/O>.nc files',
                                doi='10.5281/zenodo.15150865 / 15150874 / 15150881',
                                citation='Mukherjee et al. 2024, ApJ 963, 73 (Sonora Elf Owl); Zenodo records '
                                         '15150865, 15150874, 15150881'),
    'sonora-flameskimmer': ZenodoGrid(('20030439',), files_flameskimmer, parse_flameskimmer, read_flameskimmer,
                                      files="the record's spectra_R30k_set<n>_teff_<min>-<max>_deq.zip, or their "
                                            'extracted spectra_logkzz_<kzz>_teff_<Teff>_grav_<g>_mh_<[M/H]>_co_<C/O>'
                                            '_R30000.nc files',
                                      doi='10.5281/zenodo.20030439',
                                      citation='Mang et al. 2026, arXiv:2608.06454 (Sonora Flame Skimmer); Zenodo '
                                               'record 20030439'),
    # SAND: only the "recommended" models (continuous synthetic photometry; see the record's README)
    'sand': ZenodoGrid(('11582126',), _single('SAND.zip'), parse_sand, read_sand,
                       member_filter=staticmethod(lambda path: '/recommended/' in f'/{path}'),
                       files="the record's SAND.zip, or a folder holding its extracted recommended/ folder of "
                             'SAND_z<[M/H]>_a<[a/M]>_t<Teff>_g<logg>_*.fits files',
                       doi='10.5281/zenodo.11582126',
                       citation='Alvarado et al. 2024, RNAAS 8, 134 (SAND; doi:10.3847/2515-5172/ad4bd7); '
                                'Zenodo record 11582126'),
}


# PHOENIX NewEra: the index of the access record (version 3.5, FDR record 18108, checked 2026-12-14) lists every
# model file of the two data records with its MD5 checksum, size and URL
NEWERA = 'phoenix-newera'
NEWERA_HOST = 'https://www.fdr.uni-hamburg.de/record/'
NEWERA_INDEX = NEWERA_HOST + '18108/files/list_of_available_NewEraV3_models.txt'
NEWERA_RANGE = (3000., 55000.)  # [Å, vacuum] kept of each model
NEWERA_BINS = 5e5  # λ/Δλ of the stored bins
_NEWERA_DOI = '10.25592/uhhfdm.16722'
_NEWERA_CITATION = ('Hauschildt et al. 2025, A&A 698, A47 (PHOENIX NewEra; doi:10.1051/0004-6361/202554171); '
                    f'FDR Hamburg doi:{_NEWERA_DOI}')
_NEWERA_NAME = re.compile(r'^lte(?P<teff>\d{5})-(?P<logg>\d\.\d\d)(?P<met>[-+]\d\.\d)'
                          r'(?:\.alpha=(?P<alpha>[-+]?\d\.\d))?\.PHOENIX-NewEra-ACES-COND-2023\.HSR\.h5$')


def provenance(grid: str) -> dict[str, str]:
    """The licence, record id(s), DOI and citation string of a grid, for its cache metadata and manifest"""
    if grid == NEWERA:
        return dict(license=LICENCE, record='FDR Hamburg 16738 / 17670', doi=_NEWERA_DOI, citation=_NEWERA_CITATION)
    spec = ZENODO_GRIDS[grid]
    return dict(license=LICENCE, record=' / '.join(spec.records), doi=spec.doi, citation=spec.citation)


def parse_newera(name: str) -> dict | None:
    """The parameters in a NewEra file name (None if it is not a model's; no alpha in the name is [α/Fe] = 0)"""
    m = _NEWERA_NAME.match(name)
    return None if m is None else {k: float(v or 0.) for k, v in m.groupdict().items()}


def newera_index() -> list[dict]:
    """The model files of the NewEra index: [{key, checksum (MD5), size, url}]"""
    lines = fetch(NEWERA_INDEX, 'Fetching the NewEra index', 300.).decode().splitlines()
    if not lines or lines[0].split()[:4] != ['indx', 'filename', 'MD5', 'checksum']:
        raise ValueError(f'{NEWERA_INDEX}: not the NewEra index (its first line is {lines[:1]})')
    rows = [dict(key=p[1], checksum=p[2], size=int(p[3]), url=p[4]) for p in map(str.split, lines[1:]) if len(p) == 5]
    bad = [r['url'] for r in rows if not r['url'].startswith(NEWERA_HOST)]
    if not rows or bad:
        raise ValueError(f'{NEWERA_INDEX}: {len(rows)} model files, {len(bad)} outside {NEWERA_HOST} (e.g. {bad[:1]})')
    return rows


def read_newera(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """
    (vacuum wavelength [Å], F_λ [erg/s/cm²/Å]) of a NewEra HSR file (wl [Å], log10 of the flux per cm), cut to
    `NEWERA_RANGE` and averaged, flux-conserving, into bins of λ/Δλ = `NEWERA_BINS`
    """
    import h5py

    from .broadening import log_wave_grid, rebin
    from .constants import C_KMS
    with h5py.File(path, 'r') as f:
        wave, flux = f['PHOENIX_SPECTRUM/wl'][:], f['PHOENIX_SPECTRUM/flux'][:]
    lo, hi = NEWERA_RANGE
    if not (wave[0] <= lo and wave[-1] >= hi and np.all(np.diff(wave) > 0)):
        raise ValueError(f'{path}: its wavelengths ({wave[0]:g}-{wave[-1]:g} Å) do not cover {lo:g}-{hi:g} Å in '
                         'ascending order')
    keep = slice(np.searchsorted(wave, lo) - 1, np.searchsorted(wave, hi) + 2)
    grid = log_wave_grid(lo, hi, C_KMS / NEWERA_BINS)
    return grid, rebin(wave[keep], 10. ** (flux[keep] - 8.), grid)


def download_newera(want: Mapping[str, tuple[float, float]], directory: Path, *, axes: tuple[str, ...],
                    write: Callable, cached: frozenset[str] = frozenset()) -> list[Path]:
    """
    Download the NewEra models within `want` ({axis: (min, max)}) into `directory`: as `download_zenodo`, with each
    model's file streamed to a temporary file and checked against the index's MD5 before it is converted. A model
    whose index checksum ('md5:...') is in `cached` is already in the directory and is not fetched again.
    """
    stage = _Staging()
    written: list[Path] = []
    found = False

    def one(f: dict, params: dict) -> Path:
        # a folder, so that the file is closed before h5py opens it (Windows cannot reopen an open temporary file)
        with tempfile.TemporaryDirectory(dir=directory, suffix='.part') as tmp:
            h5 = Path(tmp) / 'model.h5'
            with _open_stream(f['url']) as resp, open(h5, 'wb') as fh:
                reader = _HashingReader(resp)
                while chunk := reader.read(1 << 20):
                    fh.write(chunk)
            if reader.md5.hexdigest() != f['checksum']:
                raise OSError(f'MD5 mismatch for {f["key"]}: {reader.md5.hexdigest()} (index {f["checksum"]})')
            wave, flam = read_newera(h5)
        path = write(params, wave, flam, 'vacuum', dict(
            source='fdr', file=f['key'], url=f['url'], checksum=f'md5:{f["checksum"]}', license=LICENCE,
            doi=_NEWERA_DOI))
        stage.add(path)
        stage.commit([path])
        return path

    try:
        for f in newera_index():
            params = parse_newera(f['key'])
            if params is None or not _wanted(params, want, axes):
                continue
            found = True
            if f'md5:{f["checksum"]}' in cached:
                log.debug('NewEra: %s cached', f['key'])
                continue
            log.info('NewEra: %s (%.0f MB)', f['key'], f['size'] / 1e6)
            written.append(_retry(lambda f=f, params=params: one(f, params), f'Downloading {f["key"]}'))
        if not found:
            raise FileNotFoundError(f'no {NEWERA} models in the index within {dict(want)}')
    except BaseException:
        stage.rollback()
        raise
    return written


def record_files(record: str) -> list[dict]:
    """The files of a Zenodo record: [{'key', 'size', 'checksum' ('md5:...'), 'url'}]"""
    d = _fetch_json(f'{ZENODO_API}{record}')
    return [dict(key=f['key'], size=int(f['size']), checksum=f['checksum'], url=f['links']['self'])
            for f in d['files']]


# ---------------------------------------------------------------------------------------------------------------
# download
# ---------------------------------------------------------------------------------------------------------------
class _HashingReader(io.RawIOBase):
    """Wraps a stream and accumulates its MD5"""

    def __init__(self, raw):
        self.raw, self.md5, self.n = raw, hashlib.md5(), 0  # noqa: S324 (Zenodo publishes MD5 checksums)

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        data = self.raw.read(len(b))
        b[:len(data)] = data
        self.md5.update(data)
        self.n += len(data)
        return len(data)

    def drain(self) -> None:
        while self.raw.read(1 << 20):
            pass


def _safe_name(path: str) -> str | None:
    """The member's base name if its path is safe (relative, no '..'), else None"""
    from .archives import UnsafeArchiveError, _check_name
    try:
        _check_name(path)
    except UnsafeArchiveError:
        log.warning('Skipping unsafe archive member name %r', path)
        return None
    return PurePosixPath(path).name


def _wanted(params: dict, want: Mapping[str, tuple[float, float]], axes: tuple[str, ...]) -> bool:
    return all(_within(params.get(a, np.nan), rng) for a, rng in want.items() if a in axes and a in params)


class _Staging:
    """
    The files written by one download call. Models are written to '<name>.part' and renamed into place by
    `commit` once verified; `rollback` removes every staged file and every committed file that did not exist
    before this call (a cached model that was overwritten by a verified copy is kept).
    """

    def __init__(self):
        self.staged: list[Path] = []
        self.committed: list[Path] = []

    @staticmethod
    def part(path: Path) -> Path:
        return path.with_name(path.name + '.part')

    def add(self, path: Path) -> None:
        self.staged.append(path)

    def commit(self, paths: Sequence[Path]) -> None:
        for p in paths:
            existed = p.exists()
            os.replace(self.part(p), p)
            if not existed:
                self.committed.append(p)
        self.staged = [p for p in self.staged if p not in paths]

    def rollback(self) -> None:
        for p in self.staged:
            self.part(p).unlink(missing_ok=True)
        for p in self.committed:
            p.unlink(missing_ok=True)
        self.staged, self.committed = [], []


def download_zenodo(grid: str, want: Mapping[str, tuple[float, float]], directory: Path, *, axes: tuple[str, ...],
                    write: Callable[[dict, np.ndarray, np.ndarray, str | None, dict], Path]) -> list[Path]:
    """
    Fetch the models of `grid` within `want` from Zenodo and write them with `write`

    Each model is written by `write` to the temporary name ``<path>.part`` (see `_Staging.part`) and renamed to
    ``<path>`` only once its checksum has passed (MD5 of the whole tar.gz stream, CRC-32 of each zip member). If
    anything fails (after the retries of transient errors), every file written by this call is removed and the
    exception is re-raised. `want` holds {axis: (min, max)} (axes absent from a model's parameters are ignored).
    `write(params, wave [Å], F_λ, medium or None, provenance)` returns the final path and must write the data to
    ``<final path>.part``. Returns the written paths.
    """
    spec = ZENODO_GRIDS[grid]
    stage = _Staging()
    written: list[Path] = []

    def accept(params: dict) -> bool:
        return _wanted(params, want, axes)

    try:
        for record in spec.records:
            for f in record_files(record):
                if not spec.select_file(f['key'], want):
                    continue
                log.info('Zenodo %s: %s (%.0f MB)', record, f['key'], f['size'] / 1e6)
                prov = dict(source='zenodo', record=record, file=f['key'], checksum=f['checksum'],
                            license=LICENCE, doi=f'10.5281/zenodo.{record}')
                if f['key'].endswith('.zip'):
                    # range reads retry individually
                    with _open_zip(f['url'], f['size']) as z:
                        written += _from_zip(spec, z, f['key'], accept, write, prov, stage)
                elif f['key'].endswith(('.tar.gz', '.tgz')):
                    # a dropped stream restarts the file
                    md5 = f['checksum'].split(':', 1)[-1]
                    written += _retry(lambda f=f, prov=prov, md5=md5: _from_targz(
                        spec, lambda: _open_stream(f['url']), f['key'], md5, accept, write, prov, stage),
                        f'Streaming {f["key"]}')
                else:
                    log.warning('Zenodo %s: unsupported file type %s', record, f['key'])
        if not written:
            raise FileNotFoundError(f'no {grid} models on Zenodo within {dict(want)}')
    except BaseException:
        stage.rollback()
        raise
    return written


def convert_folder(grid: str, folder: Path, want: Mapping[str, tuple[float, float]], *, axes: tuple[str, ...],
                   write: Callable[[dict, np.ndarray, np.ndarray, str | None, dict], Path]) -> list[Path]:
    """
    Convert the models of `grid` within `want` from a folder of the files its Zenodo record distributes (searched
    recursively): the extracted model files (e.g. 'sp_t1000g316nc_m0.0.gz', 'spectra_logzz_..._co_1.0.nc') or the
    record's archives (e.g. 'spectra_m+0.0.tar.gz', 'spectra.zip'). Extracted files are used when any lies within
    `want`; the archives are read only otherwise. A model found twice is converted once (first path in sorted
    order). Zip members are checked by their CRC-32; a local tar.gz has no published checksum to check against.
    `write` and the clean-up on failure are as in `download_zenodo`.
    """
    spec = ZENODO_GRIDS[grid]
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f'{folder} is not a folder')
    files = sorted(p for p in folder.rglob('*') if p.is_file())
    seen: set[tuple] = set()

    def accept(params: dict) -> bool:
        key = tuple(sorted(params.items()))
        if key in seen or not _wanted(params, want, axes):
            return False
        seen.add(key)
        return True

    stage = _Staging()
    written: list[Path] = []
    prov = dict(source='folder', folder=str(folder.resolve()), license=LICENCE)
    try:
        for path in files:
            rel = path.relative_to(folder).as_posix()
            params = _member_params(spec, rel, path.stat().st_size)
            if params is not None and accept(params):
                w, flam, medium = spec.read(path.read_bytes())
                out = write(params, w, flam, medium, {**prov, 'file': rel})
                stage.add(out)
                stage.commit([out])
                written.append(out)
        if not written:
            for path in (p for p in files if spec.select_file(p.name, want)):
                log.info('%s: reading %s (%.0f MB)', grid, path, path.stat().st_size / 1e6)
                fprov = {**prov, 'file': path.relative_to(folder).as_posix()}
                if path.name.endswith('.zip'):
                    with zipfile.ZipFile(path) as z:
                        written += _from_zip(spec, z, path.name, accept, write, fprov, stage)
                elif path.name.endswith(('.tar.gz', '.tgz')):
                    written += _from_targz(spec, lambda path=path: open(path, 'rb'), path.name, None, accept,
                                           write, fprov, stage)
    except BaseException:
        stage.rollback()
        raise
    return written


def _member_params(spec: ZenodoGrid, path: str, size: int) -> dict | None:
    """The parameters of the archive member or extracted file `path`, or None if it is not a model to convert"""
    if not spec.member_filter(path):
        return None
    name = _safe_name(path)
    params = spec.parse(name) if name else None
    if params is not None and size > MAX_MEMBER_BYTES:
        log.warning('Skipping %s: %d bytes exceeds the member limit', path, size)
        return None
    return params


def _from_zip(spec, z: zipfile.ZipFile, key: str, accept, write, prov, stage) -> list[Path]:
    out = []
    for info in z.infolist():
        if info.is_dir():
            continue
        params = _member_params(spec, info.filename, info.file_size)
        if params is None or not accept(params):
            continue
        data = z.read(info)  # zipfile checks the member's CRC-32; repeated here so that it is explicit
        if zlib.crc32(data) != info.CRC:
            raise OSError(f'CRC-32 mismatch for {info.filename} in {key}')
        w, flam, medium = spec.read(data)
        path = write(params, w, flam, medium, {**prov, 'member': info.filename, 'crc32': f'{info.CRC:08x}'})
        stage.add(path)
        stage.commit([path])  # the member has been verified
        out.append(path)
    return out


def _from_targz(spec, open_raw: Callable, key: str, md5: str | None, accept, write, prov, stage) -> list[Path]:
    """Convert the accepted members of a tar.gz stream; given `md5` (Zenodo's), the whole stream is checked"""
    out = []
    mark = len(stage.staged)
    raw = open_raw()
    reader = _HashingReader(raw)
    try:
        with tarfile.open(fileobj=io.BufferedReader(reader, buffer_size=1 << 20), mode='r|gz') as tar:
            for member in tar:
                if not member.isfile():
                    continue
                params = _member_params(spec, member.name, member.size)
                if params is None or not accept(params):
                    continue
                data = tar.extractfile(member).read()
                w, flam, medium = spec.read(data)
                path = write(params, w, flam, medium, {**prov, 'member': member.name})
                stage.add(path)
                out.append(path)
        reader.drain()
    except BaseException:
        _discard(stage, mark)
        raise
    finally:
        raw.close()
    if md5 is not None and reader.md5.hexdigest() != md5:
        _discard(stage, mark)
        raise OSError(f'MD5 mismatch for {key} (Zenodo {md5}, got {reader.md5.hexdigest()}); the '
                      f'{len(out)} converted file(s) were deleted')
    stage.commit(out)  # only now do the models appear under their final names
    log.info('%s: %s%d model(s) converted', key, f'MD5 verified ({md5}), ' if md5 else '', len(out))
    return out


def _discard(stage: _Staging, mark: int) -> None:
    """Remove the files staged since `mark` (one failed attempt at one archive)"""
    for p in stage.staged[mark:]:
        stage.part(p).unlink(missing_ok=True)
    del stage.staged[mark:]
