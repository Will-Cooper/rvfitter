"""Tests of the Zenodo grid source (mocked archives; one live test marked network + slow)."""
import gzip
import hashlib
import io
import json
import logging
import tarfile
import tomllib
import urllib.error
import urllib.request
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from conftest import reachable
from rvfitter import grid_sources as G
from rvfitter import templates as T
from rvfitter.constants import C_KMS
from rvfitter.medium import vac_to_air


def _bobcat_text(teff, g, met='0.0', co=None):
    um = np.linspace(1.2, 0.6, 20000)  # descending, as in the files
    w = um * 1e4
    flam = np.ones_like(w) * (teff / 1000.)
    for _, lam in T.medium_check_lines():
        flam *= 1. - 0.5 * np.exp(-0.5 * ((w - lam) / 0.8) ** 2)  # vacuum lines
    fnu = flam * w ** 2 / 2.99792458e18
    head = (f' {teff:.0f}.  {g}.  0.28 0.00 1.0E+05 0.00 0.50 1.00  Teff, grav (MKS), ...\n'
            '    microns  Flux (erg/cm^2/s/Hz)\n')
    body = '\n'.join(f'{a:.7f} {b:.5E}' for a, b in zip(um, fnu, strict=True))
    # as in Zenodo record 5063476: 'spectra/sp_t1000g316nc_m0.0.gz', each member gzip-compressed
    name = f'spectra/sp_t{teff:.0f}g{g}nc_m{met}' + (f'_co{co}' if co else '') + '.gz'
    return name, gzip.compress((head + body + '\n').encode())


def _sand_fits(teff, logg, z, a, medium='VAC'):
    from astropy.io import fits
    w = np.linspace(6000., 12000., 30000)
    f = np.ones_like(w)
    for _, lam in T.medium_check_lines():
        c = lam if medium == 'VAC' else float(vac_to_air(lam))
        f *= 1. - 0.5 * np.exp(-0.5 * ((w - c) / 0.8) ** 2)
    prim = fits.PrimaryHDU()
    prim.header['AIRORVAC'] = medium
    tab = fits.BinTableHDU.from_columns([fits.Column('Wavelength', 'D', 'AA', array=w),
                                         fits.Column('Flux density', 'D', 'ERG/S/CM2/AA', array=f)])
    buf = io.BytesIO()
    fits.HDUList([prim, tab]).writeto(buf)
    return f'SAND_z{z}_a{a}_t{teff}_g{logg}_gold.fits', buf.getvalue()


@pytest.fixture
def fake_zenodo(monkeypatch, tmp_path):
    """Serve fake Bobcat (tar.gz) and SAND (zip) records from local files"""
    store = {}
    tar_path = tmp_path / 'spectra_m+0.0.tar.gz'
    with tarfile.open(tar_path, 'w:gz') as tar:
        for teff in (1800, 1900, 2000):
            for g in (316, 1000):
                name, data = _bobcat_text(teff, g)
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        params = tarfile.TarInfo('spectra/parameters')  # a non-model member, as in the real archive
        params.size = 5
        tar.addfile(params, io.BytesIO(b'xxxxx'))
        evil = tarfile.TarInfo('../sp_t1900g1000nc_m0.0.gz')  # an unsafe member name: must be skipped
        evil.size = 5
        tar.addfile(evil, io.BytesIO(b'xxxxx'))
    zip_path = tmp_path / 'SAND.zip'
    with zipfile.ZipFile(zip_path, 'w') as z:
        for teff in (1900, 2000):
            name, data = _sand_fits(teff, 5.0, 0.1, 0.15)
            z.writestr(f'SAND/recommended/{name}', data)
        name, data = _sand_fits(2000, 5.0, -0.6, 0.2)
        z.writestr(f'SAND/rest/{name}', data)  # not "recommended": skipped
    for path, rec in ((tar_path, '5063476'), (zip_path, '11582126')):
        data = path.read_bytes()
        store[rec] = [dict(key=path.name, size=len(data), checksum='md5:' + hashlib.md5(data).hexdigest(),
                           url=str(path))]
    monkeypatch.setattr(G, 'record_files', lambda record: store.get(record, []))
    monkeypatch.setattr(G, '_open_stream', lambda url: open(url, 'rb'))
    monkeypatch.setattr(G, '_open_zip', lambda url, size: zipfile.ZipFile(url))
    return store


def test_bobcat_from_targz(fake_zenodo, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger='rvfitter')
    tg = T.download('sonora-bobcat', (1800., 1900.), (5.0, 5.0), directory=tmp_path / 'bob', source='zenodo')
    assert len(tg.files) == 2 and tg.bounds()['logg'] == (5.0, 5.0) and tg.meta.medium == 'vacuum'
    assert 'MD5 verified' in caplog.text and 'unsafe' in caplog.text
    spec = tg.get(1850., 5.0, wave_range=(7600., 7620.))
    assert np.all(spec.flux > 0)


def test_md5_mismatch_deletes(fake_zenodo, tmp_path):
    fake_zenodo['5063476'][0]['checksum'] = 'md5:' + '0' * 32
    with pytest.raises(OSError, match='MD5 mismatch'):
        T.download('sonora-bobcat', (1800., 1900.), (5.0, 5.0), directory=tmp_path / 'bob', source='zenodo')
    assert not list((tmp_path / 'bob').glob('t*.txt'))


def test_sand_from_zip_members(fake_zenodo, tmp_path):
    tg = T.download('sand', (1900., 2000.), (5.0, 5.0), directory=tmp_path / 'sand', source='zenodo')
    assert len(tg.files) == 2 and tg.meta.medium == 'vacuum'
    assert tg.bounds()['met'] == (0.1, 0.1) and tg.bounds()['alpha'] == (0.15, 0.15)
    man = json.loads((tmp_path / 'sand' / 'manifest.json').read_text())
    assert all(v['source'] == 'zenodo' and v['record'] == '11582126' and 'crc32' in v for v in man.values())


def test_auto_uses_the_one_source(fake_zenodo, tmp_path):
    def never(url):
        raise AssertionError('SVO must not be queried for a grid it does not serve')
    tg = T.download('sand', (1900., 2000.), (5.0, 5.0), directory=tmp_path / 'sand', fetch=never)
    assert len(tg.files) == 2
    with pytest.raises(ValueError, match='not served by SVO'):
        T.download('sand', (1900., 2000.), (5.0, 5.0), directory=tmp_path / 's2', fetch=never, source='svo')


def test_no_upstream_source_message(tmp_path):
    with pytest.raises(ValueError, match='dataverse'):
        T.download('lowz', (1000., 1100.), (5.0, 5.0), directory=tmp_path / 'l', source='zenodo')


def test_parsers():
    assert G.parse_bobcat('sp_t1900g316nc_m-0.5_co1.5') == dict(teff=1900., logg=4.5, met=-0.5, alpha=0., co=1.5)
    # the real member names end in '.gz' (the cause of "0 model(s) converted"); g = 316 is log g 4.5
    assert G.parse_bobcat('sp_t1000g316nc_m0.0.gz') == dict(teff=1000., logg=4.5, met=0., alpha=0., co=1.)
    assert G.parse_bobcat('sp_t1000g1000nc_m0.0_co0.5.gz')['co'] == 0.5
    assert G.parse_bobcat('parameters') is None
    assert G.parse_diamondback('t1500g31f3_m-0.5_co1.0.spec')['fsed'] == 3.
    assert G.parse_diamondback('t1100g31nc_m0.0_co1.0.spec')['fsed'] == 0.
    p = G.parse_elfowl('spectra_logzz_9.0_teff_450.0_grav_31.0_mh_-1.0_co_0.5.nc')
    assert p['kzz'] == 9. and p['logg'] == pytest.approx(3.49) and p['met'] == -1.
    p = G.parse_flameskimmer('spectra_logkzz_4_teff_500_grav_31_mh_+0.5_co_1.0_R30000.nc')
    assert p == dict(teff=500., logg=3.49, met=0.5, alpha=0., co=1., kzz=4.)
    assert G.parse_flameskimmer('spectra_teff_500_grav_31_mh_+0.5_co_1.0_R30000.nc') is None  # equilibrium: no K_zz
    want = {'teff': (1250., 1300.)}
    assert [n for n in ('1000-1200_deq', '1300-1500_deq', '1300-1500_eq', '1600-1800_deq')
            if G.files_flameskimmer(f'spectra_R30k_set12_teff_{n}.zip', want)] == ['1300-1500_deq']
    assert G.parse_sand('SAND_z-0.15_a-0.05_t700_g4.0_inconclusive.fits')['alpha'] == -0.05


@pytest.mark.slow
@pytest.mark.network
def test_live_sand_from_zenodo(tmp_path):
    if not reachable('zenodo.org', 443):
        pytest.skip('Zenodo not reachable')
    tg = T.download('sand', (2000., 2000.), (5.0, 5.0), directory=tmp_path / 'sand', source='zenodo')
    assert len(tg.files) >= 1 and tg.meta.medium == 'vacuum'


# ---------------------------------------------------------------------------------------------------------------
# atomic writes, retries, range requests and provenance (all mocked)
# ---------------------------------------------------------------------------------------------------------------
class _Resp:
    """A minimal urlopen response"""

    def __init__(self, body=b'', status=206, headers=None):
        self.body, self.status, self.headers = body, status, headers or {}

    def read(self, n=-1):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def sleeps(monkeypatch):
    waits = []
    monkeypatch.setattr(G, '_sleep', waits.append)
    return waits


def _no_files(directory):
    return not [p for p in directory.iterdir() if p.suffix in ('.txt', '.part')]


def test_targz_files_appear_only_after_md5(fake_zenodo, tmp_path, monkeypatch):
    seen = []
    commit = G._Staging.commit

    def spy(self, paths):
        seen.append((sorted(p.suffix for p in (tmp_path / 'bob').iterdir()), len(paths)))
        return commit(self, paths)
    monkeypatch.setattr(G._Staging, 'commit', spy)
    T.download('sonora-bobcat', (1800., 1900.), (5.0, 5.0), directory=tmp_path / 'bob', source='zenodo')
    assert seen == [(['.part', '.part'], 2)]  # staged under temporary names until the checksum had passed
    assert not list((tmp_path / 'bob').glob('*.part'))


def test_md5_mismatch_leaves_no_part_files(fake_zenodo, tmp_path):
    fake_zenodo['5063476'][0]['checksum'] = 'md5:' + '0' * 32
    (tmp_path / 'bob').mkdir()
    with pytest.raises(OSError, match='MD5 mismatch'):
        T.download('sonora-bobcat', (1800., 1900.), (5.0, 5.0), directory=tmp_path / 'bob', source='zenodo')
    assert _no_files(tmp_path / 'bob') and not (tmp_path / 'bob' / 'manifest.json').exists()


def test_dropped_stream_retried_then_cleaned(fake_zenodo, tmp_path, sleeps, monkeypatch):
    path = fake_zenodo['5063476'][0]['url']
    calls = []

    class Dropping(io.RawIOBase):
        def __init__(self):
            self.f = open(path, 'rb')

        def readable(self):
            return True

        def readinto(self, b):
            data = self.f.read(min(len(b), 100000))
            if self.f.tell() > 200000:
                raise ConnectionResetError('connection dropped')
            b[:len(data)] = data
            return len(data)

        def read(self, n=-1):
            data = self.f.read(min(n, 100000))
            if self.f.tell() > 200000:
                raise ConnectionResetError('connection dropped')
            return data
    monkeypatch.setattr(G, '_open_stream', lambda url: calls.append(1) or Dropping())
    (tmp_path / 'bob').mkdir()
    with pytest.raises(ConnectionResetError):
        T.download('sonora-bobcat', (1800., 1900.), (5.0, 5.0), directory=tmp_path / 'bob', source='zenodo')
    assert len(calls) == 3 and sleeps == [2., 4.]
    assert _no_files(tmp_path / 'bob')


def test_zip_failure_removes_verified_members(fake_zenodo, tmp_path, monkeypatch):
    spec = G.ZENODO_GRIDS['sand']
    n = []

    def flaky(data):
        n.append(1)
        if len(n) == 2:
            raise ValueError('bad member')
        return spec.read(data)
    monkeypatch.setitem(G.ZENODO_GRIDS, 'sand', replace(spec, read=flaky))
    (tmp_path / 'sand').mkdir()
    with pytest.raises(ValueError, match='bad member'):
        T.download('sand', (1900., 2000.), (5.0, 5.0), directory=tmp_path / 'sand', source='zenodo')
    assert len(n) == 2 and _no_files(tmp_path / 'sand')  # the first (already renamed) model was removed too


def test_rollback_keeps_previously_cached_models(tmp_path):
    old, new = tmp_path / 'old.txt', tmp_path / 'new.txt'
    old.write_text('cached')
    stage = G._Staging()
    for p in (old, new):
        stage.part(p).write_text('verified')
        stage.add(p)
    stage.commit([old, new])
    stage.rollback()
    assert old.read_text() == 'verified' and not new.exists()  # overwritten cache kept, new file removed


def _http(code):
    return urllib.error.HTTPError('u', code, 'x', {}, None)


def _sequence(errors):
    it = iter(errors)

    def f():
        e = next(it)
        if e is not None:
            raise e
        return 'ok'
    return f


def test_retry_transient_only(sleeps):
    assert G._retry(_sequence([_http(503), TimeoutError(), None]), 'x') == 'ok' and sleeps == [2., 4.]
    assert G._retry(_sequence([_http(429), urllib.error.URLError('refused'), None]), 'x') == 'ok'
    with pytest.raises(urllib.error.HTTPError):  # three attempts, then the last error is raised
        G._retry(_sequence([_http(500)] * 3), 'x')
    calls = []

    def not_found():
        calls.append(1)
        raise _http(404)
    with pytest.raises(urllib.error.HTTPError):
        G._retry(not_found, 'x')
    assert len(calls) == 1  # a 4xx other than 429 is final


def test_fetch_json_retries(monkeypatch, sleeps):
    n = []

    def urlopen(req, timeout):
        n.append(1)
        if len(n) < 3:
            raise urllib.error.HTTPError(req.full_url, 502, 'bad gateway', {}, None)
        return _Resp(b'{"files": []}', status=200)
    monkeypatch.setattr(urllib.request, 'urlopen', urlopen)
    assert G._fetch_json('https://zenodo.org/api/records/1') == {'files': []} and len(n) == 3


def test_rangefile_requires_206(monkeypatch, sleeps):
    monkeypatch.setattr(urllib.request, 'urlopen', lambda req, timeout: _Resp(b'x' * 100, status=200))
    with pytest.raises(G.RangeError, match='HTTP 200, not 206'):
        G._RangeFile('https://z/f', 100).readinto(bytearray(10))
    assert not sleeps  # not a transient error


def test_rangefile_checks_content_range(monkeypatch, sleeps):
    def serve(content_range):
        monkeypatch.setattr(urllib.request, 'urlopen', lambda req, timeout: _Resp(
            b'a' * 10, headers={'Content-Range': content_range} if content_range else {}))
        return G._RangeFile('https://z/f', 100).readinto(bytearray(10))
    assert serve('bytes 0-9/100') == 10 and serve(None) == 10
    for bad in ('bytes 5-14/100', 'bytes 0-9/999', 'garbage'):
        with pytest.raises(G.RangeError, match='Content-Range'):
            serve(bad)


def test_rangefile_retries_timeouts(monkeypatch, sleeps):
    n = []

    def urlopen(req, timeout):
        n.append(1)
        if len(n) == 1:
            raise TimeoutError('timed out')
        return _Resp(b'b' * 10, headers={'Content-Range': 'bytes 0-9/100'})
    monkeypatch.setattr(urllib.request, 'urlopen', urlopen)
    buf = bytearray(10)
    assert G._RangeFile('https://z/f', 100).readinto(buf) == 10 and bytes(buf) == b'b' * 10 and len(sleeps) == 1


def test_provenance_recorded(fake_zenodo, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger='rvfitter')
    tg = T.download('sand', (1900., 2000.), (5.0, 5.0), directory=tmp_path / 'sand', source='zenodo')
    man = json.loads((tmp_path / 'sand' / 'manifest.json').read_text())
    assert all(v['license'] == 'CC-BY-4.0' and v['doi'] == '10.5281/zenodo.11582126' for v in man.values())
    meta = tomllib.loads((tmp_path / 'sand' / T.METADATA_FILE).read_text())
    assert meta['license'] == 'CC-BY-4.0' and meta['record'] == '11582126'
    assert meta['doi'] == '10.5281/zenodo.11582126' and 'Alvarado' in meta['citation']
    assert tg.meta.license == 'CC-BY-4.0'
    assert 'licence CC-BY-4.0' in caplog.text and '11582126' in caplog.text and 'please cite' in caplog.text
    assert T.TemplateGrid(tmp_path / 'sand').meta.doi == '10.5281/zenodo.11582126'


# ---------------------------------------------------------------------------------------------------------------
# the original files from a folder (templates.download(source_dir=...)): the same conversion, no download
# ---------------------------------------------------------------------------------------------------------------
def _converted(directory):
    """{file name: bytes} of the converted models of a grid directory"""
    return {p.name: p.read_bytes() for p in sorted(directory.glob('t*.txt'))}


def _vacuum_lines(w):
    f = np.ones_like(w)
    for _, lam in T.medium_check_lines():
        f *= 1. - 0.5 * np.exp(-0.5 * ((w - lam) / 0.8) ** 2)
    return f


def _raw_bobcat_archive(tmp_path):
    raw = tmp_path / 'raw'
    raw.mkdir()
    (raw / 'spectra_m+0.0.tar.gz').write_bytes((tmp_path / 'spectra_m+0.0.tar.gz').read_bytes())
    return raw


@pytest.mark.parametrize('layout', ['archive', 'extracted'])
def test_bobcat_folder_equals_zenodo(fake_zenodo, tmp_path, layout):
    zen = T.download('sonora-bobcat', (1800., 1900.), (4.5, 5.0), directory=tmp_path / 'zen', source='zenodo')
    if layout == 'archive':
        raw = _raw_bobcat_archive(tmp_path)
    else:  # the members as extracted from the same archive, with its non-model 'parameters' file
        raw = tmp_path / 'raw'
        with tarfile.open(tmp_path / 'spectra_m+0.0.tar.gz') as tar:
            for m in tar.getmembers():
                if not m.name.startswith('..'):
                    (raw / m.name).parent.mkdir(parents=True, exist_ok=True)
                    (raw / m.name).write_bytes(tar.extractfile(m).read())
    tg = T.download('sonora-bobcat', (1800., 1900.), (4.5, 5.0), directory=tmp_path / 'loc', source_dir=raw)
    assert len(tg.files) == 4 and _converted(tmp_path / 'loc') == _converted(tmp_path / 'zen')
    assert tg.meta.medium == zen.meta.medium == 'vacuum' and tg.meta.doi == zen.meta.doi
    man = json.loads((tmp_path / 'loc' / 'manifest.json').read_text())
    assert all(v['source'] == 'folder' and v['folder'] == str(raw.resolve()) for v in man.values())


def test_sand_folder_equals_zenodo(fake_zenodo, tmp_path):
    T.download('sand', (1900., 2000.), (5.0, 5.0), directory=tmp_path / 'zen', source='zenodo')
    raw = tmp_path / 'raw'
    raw.mkdir()
    (raw / 'SAND.zip').write_bytes((tmp_path / 'SAND.zip').read_bytes())
    T.download('sand', (1900., 2000.), (5.0, 5.0), directory=tmp_path / 'loc', source_dir=raw)
    assert len(_converted(tmp_path / 'loc')) == 2 and _converted(tmp_path / 'loc') == _converted(tmp_path / 'zen')


def test_extracted_files_preferred_over_archives(tmp_path):
    raw = tmp_path / 'raw'
    (raw / 'spectra').mkdir(parents=True)
    (raw / 'spectra_m+0.0.tar.gz').write_bytes(b'not a tar.gz')  # Bobcat's folders hold both: never opened
    for teff in (1800, 1900):
        name, data = _bobcat_text(teff, 1000)
        (raw / name.removesuffix('.gz')).write_bytes(gzip.decompress(data))  # the m-0.5 folder: uncompressed
    tg = T.download('sonora-bobcat', (1800., 1900.), (5.0, 5.0), directory=tmp_path / 'loc', source_dir=raw)
    assert len(tg.files) == 2


def test_sonora_folders(tmp_path):
    import h5py
    um = np.linspace(0.6, 1.2, 20000)
    raw = tmp_path / 'db'
    raw.mkdir()
    with zipfile.ZipFile(raw / 'spectra.zip', 'w') as z:  # as in record 12735103: spectra/<name>.spec
        for teff in (1300, 1400):
            body = '\n'.join(f'{a:.6f} {b:.6e}' for a, b in zip(um, _vacuum_lines(um * 1e4), strict=True))
            z.writestr(f'spectra/t{teff}g1000f2_m0.0_co1.0.spec', 'h1\nh2\nh3\n' + body + '\n')
    tg = T.download('sonora-diamondback', (1300., 1400.), (5.0, 5.0), directory=tmp_path / 'dbo', source_dir=raw)
    assert len(tg.files) == 2 and tg.meta.medium == 'vacuum' and tg.bounds()['fsed'] == (2., 2.)
    raw = tmp_path / 'eo'
    raw.mkdir()
    for teff in (1300., 1400.):  # as extracted from the records' teff_<min>_<max>.tar.gz
        with h5py.File(raw / f'spectra_logzz_4.0_teff_{teff}_grav_1000.0_mh_0.0_co_1.0.nc', 'w') as h:
            h['wavelength'] = um
            h['flux'] = _vacuum_lines(um * 1e4)
    tg = T.download('sonora-elfowl', (1300., 1400.), (5.0, 5.0), directory=tmp_path / 'eoo', source_dir=raw)
    assert len(tg.files) == 2 and tg.meta.medium == 'vacuum' and tg.bounds()['kzz'] == (4., 4.)
    raw = tmp_path / 'fs'
    raw.mkdir()
    for teff in (1300, 1400):  # as extracted from the record's spectra_R30k_set<n>_teff_<min>-<max>_deq.zip
        with h5py.File(raw / f'spectra_logkzz_4_teff_{teff}_grav_1000_mh_+0.0_co_1.0_R30000.nc', 'w') as h:
            h['wavelength'] = um
            h['flux_emission'] = _vacuum_lines(um * 1e4)
    tg = T.download('sonora-flameskimmer', (1300., 1400.), (5.0, 5.0), directory=tmp_path / 'fso', source_dir=raw)
    # the published wavelengths are half a pixel short
    assert tg.get(1300., 5.).wave[0] == pytest.approx(um[0] * 1e4 * (1. + 2.4983 / C_KMS), rel=1e-8)
    assert len(tg.files) == 2 and tg.meta.medium == 'vacuum' and tg.bounds()['kzz'] == (4., 4.)


def test_folder_missing_points_writes_nothing(fake_zenodo, tmp_path):
    raw = _raw_bobcat_archive(tmp_path)
    out = tmp_path / 'cache' / 'sonora-bobcat'
    with pytest.raises(FileNotFoundError, match=r'2100/5.*spectra_m<\[M/H\]>\.tar\.gz.*Nothing was written'):
        T.download('sonora-bobcat', (1800., 2100.), (5.0, 5.0), directory=out, source_dir=raw)
    assert not out.exists() and not list(out.parent.iterdir())  # no temporary folder left either
    with pytest.raises(FileNotFoundError, match='no sonora-bobcat models within'):
        T.download('sonora-bobcat', (1800., 1900.), (5.0, 5.0), directory=out, source_dir=out.parent)


def _bt_folder(directory: Path, teffs, medium: str = 'air', scale: float = 1.) -> Path:
    """Two-column BT-Settl spectra under the SVO/Lyon names (lte020.0-5.0-0.0a+0.0.BT-Settl.7.dat.txt)"""
    directory.mkdir(parents=True)
    wave = np.arange(7500., 9100., 0.05)
    for t in teffs:
        flux = np.full_like(wave, scale * t / 1000.)
        for _, lam in T.medium_check_lines():
            c = float(vac_to_air(lam)) if medium == 'air' else lam
            flux *= 1. - 0.6 * np.exp(-0.5 * ((wave - c) / 0.4) ** 2)
        np.savetxt(directory / f'lte{t / 100:05.1f}-5.0-0.0a+0.0.BT-Settl.7.dat.txt', np.c_[wave, flux],
                   header='SVO theory server: WAVELENGTH [A] FLUX [erg/s/cm2/A]')
    return directory


def test_folder_merges_local_bt_settl(tmp_path):
    """Local BT-Settl spectra (SVO/Lyon names, or a folder in rvfitter's format) are merged into the cached grid:
    existing points kept, the manifest updated, the medium checked, conflicting duplicates refused"""
    cache = tmp_path / 'cache' / 'bt-settl-cifist'
    warm = _bt_folder(tmp_path / 'warm', (2600., 2700.))
    tg = T.download('bt-settl-cifist', (1200., 3000.), (5.0, 5.0), directory=cache, source_dir=warm)
    assert sorted(tg.axis_values('teff')) == [2600., 2700.] and tg.meta.medium == 'air'
    cool = _bt_folder(tmp_path / 'cool', (1700., 1800., 2600.))  # 2600 K identical to the cached one
    tg = T.download('bt-settl-cifist', (1200., 3000.), (5.0, 5.0), directory=cache, source_dir=cool)
    assert sorted(tg.axis_values('teff')) == [1700., 1800., 2600., 2700.]
    manifest = json.loads((cache / 'manifest.json').read_text())
    assert set(manifest) == {T._generic_name(dict(teff=t, logg=5., met=0., alpha=0.)) for t in (1700, 1800, 2600, 2700)}
    assert manifest['t1700_g5.00_m+0.00_a+0.00.txt']['from'].endswith('lte017.0-5.0-0.0a+0.0.BT-Settl.7.dat.txt')
    assert T._read_metadata(cache).pattern == T.GENERIC_PATTERN
    # a folder in rvfitter's format (e.g. another cache) merges the same way
    other = tmp_path / 'other' / 'bt-settl-cifist'
    T.download('bt-settl-cifist', (1200., 3000.), (5.0, 5.0), directory=other,
               source_dir=_bt_folder(tmp_path / 'hot', (2900.,)))
    tg = T.download('bt-settl-cifist', (1200., 3000.), (5.0, 5.0), directory=cache, source_dir=other)
    assert sorted(tg.axis_values('teff')) == [1700., 1800., 2600., 2700., 2900.]
    # a different model at a cached point: nothing written
    before = sorted(p.name for p in cache.iterdir())
    clash = _bt_folder(tmp_path / 'clash', (1700., 2000.), scale=1.1)
    with pytest.raises(ValueError, match=r'differ from those already.*lte017.0.*t1700_g5.00.*Nothing was written'):
        T.download('bt-settl-cifist', (1200., 3000.), (5.0, 5.0), directory=cache, source_dir=clash)
    assert sorted(p.name for p in cache.iterdir()) == before
    # spectra in vacuum wavelengths under the air-declared BT-Settl names fail the medium check
    vac = _bt_folder(tmp_path / 'vac', (2000.,), medium='vacuum')
    with pytest.raises(T.MediumMismatchError):
        T.download('bt-settl-cifist', (1200., 3000.), (5.0, 5.0), directory=cache, source_dir=vac)
    assert sorted(p.name for p in cache.iterdir()) == before
    with pytest.raises(FileNotFoundError, match='no bt-settl-cifist models in the requested ranges'):
        T.download('bt-settl-cifist', (3500., 4000.), (5.0, 5.0), directory=cache, source_dir=cool)
    with pytest.raises(ValueError, match='holds grid bt-settl-cifist, not bt-settl-agss2009'):
        T.download('bt-settl-agss2009', directory=tmp_path / 'agss', source_dir=other)


def test_folder_merge_cli(tmp_path):
    cache = tmp_path / 'c'
    src = _bt_folder(tmp_path / 'svo', (1500., 1600.))
    assert T.cli_main(['download', '--grid', 'bt-settl-cifist', '--from', str(src), '--teff', '1500', '2500',
                       '--logg', '5.0', '5.0', '--dir', str(cache)]) == 0
    assert len(T.TemplateGrid(cache).files) == 2


def test_cli_from(fake_zenodo, tmp_path):
    raw = _raw_bobcat_archive(tmp_path)
    assert T.cli_main(['download', '--grid', 'sonora-bobcat', '--from', str(raw), '--teff', '1800', '2000',
                       '--logg', '5', '5', '--dir', str(tmp_path / 'out')]) == 0
    assert len(_converted(tmp_path / 'out')) == 3


# PHOENIX NewEra (Hamburg repository): one HDF5 file per model, listed in an index with MD5 checksums
NEWERA_NAME = 'lte{:05d}-{:.2f}{:+.1f}{}.PHOENIX-NewEra-ACES-COND-2023.HSR.h5'


def _newera_h5(path, level):
    import h5py
    w = np.arange(5900., 12100., 0.02)  # vacuum, finer than the stored bins
    f = np.full_like(w, level)
    for _, lam in T.medium_check_lines():
        f *= 1. - 0.5 * np.exp(-0.5 * ((w - lam) / 0.8) ** 2)
    with h5py.File(path, 'w') as h:
        h['PHOENIX_SPECTRUM/wl'], h['PHOENIX_SPECTRUM/flux'] = w, np.log10(f) + 8.  # per cm, as PHOENIX writes
    return path.read_bytes()


@pytest.fixture
def fake_newera(monkeypatch, tmp_path):
    """Serve a fake NewEra index and its model files from local files; the kept range is cut to the fake spectra's"""
    store, lines = {}, ['  indx  filename   MD5 checksum     filesize    download link ']
    models = [(2600, 5.0, 0.0, ''), (2700, 5.0, 0.0, ''), (2700, 5.0, 0.0, '.alpha=0.2'), (2700, 5.0, -0.5, ''),
              (2800, 5.0, 0.0, '')]
    for i, (teff, logg, met, alpha) in enumerate(models):
        name = NEWERA_NAME.format(teff, logg, met, alpha)
        data = _newera_h5(tmp_path / name, teff / 1000.)
        url = G.NEWERA_HOST + '16738/files/' + name.replace('=', '%3D')
        store[url] = tmp_path / name
        lines.append(f'  {i:4d}  {name}  {hashlib.md5(data).hexdigest()}  {len(data)}  {url} ')
    lines.append(f'  {len(models)}  Vega.PHOENIX-NewEra-ACES-COND-2023.HSR.h5  0  1  '
                 f'{G.NEWERA_HOST}16738/files/Vega.h5 ')
    store[G.NEWERA_INDEX] = '\n'.join(lines).encode()
    monkeypatch.setattr(G, 'fetch', lambda url, what, timeout=60.: store[url])
    monkeypatch.setattr(G, '_open_stream', lambda url: open(store[url], 'rb'))
    monkeypatch.setattr(G, 'NEWERA_RANGE', (6000., 12000.))
    return store


def test_newera_names():
    assert G.parse_newera(NEWERA_NAME.format(2400, 5.0, 0.0, '')) == dict(teff=2400., logg=5., met=0., alpha=0.)
    assert G.parse_newera(NEWERA_NAME.format(4400, 4.5, -1.0, '.alpha=-0.2')) == dict(teff=4400., logg=4.5, met=-1.,
                                                                                    alpha=-0.2)
    assert G.parse_newera('Vega.PHOENIX-NewEra-ACES-COND-2023.HSR.h5') is None


def test_newera_download(fake_newera, tmp_path, caplog):
    out = tmp_path / 'ne'
    with caplog.at_level(logging.INFO):
        tg = T.download('phoenix-newera', (2600., 2700.), (5.0, 5.0), directory=out)
    # the solar, unenhanced models in the Teff range only
    assert sorted(p.name for p in out.glob('t*.txt')) == ['t2600_g5.00_m+0.00_a+0.00.txt',
                                                          't2700_g5.00_m+0.00_a+0.00.txt']
    assert not list(out.glob('*.part')) and tg.meta.medium == 'vacuum'  # declared, and verified on the alkali lines
    w, f = T.read_two_column(out / 't2600_g5.00_m+0.00_a+0.00.txt')
    assert w[0] == pytest.approx(6000.) and w[-1] <= 12000.
    assert np.median(w[1:] / np.diff(w)) == pytest.approx(5e5, 1e-3)
    lam = next(v for _, v in T.medium_check_lines() if 7000. < v < 9000.)
    near = np.abs(w - lam) < 3.
    assert w[near][np.argmin(f[near])] == pytest.approx(lam, abs=0.02)  # the line stays at its vacuum wavelength
    assert np.median(f) == pytest.approx(2.6, 1e-3)
    entry = json.loads((out / 'manifest.json').read_text())['t2600_g5.00_m+0.00_a+0.00.txt']
    assert entry['source'] == 'fdr' and entry['checksum'].startswith('md5:') and entry['doi'] == '10.25592/uhhfdm.16722'
    meta = tomllib.loads((out / 'rvfitter_grid.toml').read_text())
    assert meta['license'] == 'CC-BY-4.0' and 'Hauschildt et al. 2025' in meta['citation']
    assert 'please cite: Hauschildt et al. 2025' in caplog.text
    with pytest.raises(ValueError, match='not on Zenodo'):
        T.download('phoenix-newera', (2600., 2700.), (5.0, 5.0), directory=tmp_path / 'z', source='zenodo')
    with pytest.raises(FileNotFoundError, match='no phoenix-newera models'):
        T.download('phoenix-newera', (5000., 5100.), (5.0, 5.0), directory=tmp_path / 'none')


def test_newera_cached_models_are_not_fetched_again(fake_newera, tmp_path, monkeypatch):
    out, opened = tmp_path / 'ne', []
    stream = G._open_stream
    monkeypatch.setattr(G, '_open_stream', lambda url: opened.append(url) or stream(url))
    T.download('phoenix-newera', (2600., 2700.), (5.0, 5.0), directory=out)
    assert len(opened) == 2
    tg = T.download('phoenix-newera', (2600., 2800.), (5.0, 5.0), directory=out)  # a wider range: one new model
    assert len(opened) == 3 and '02800' in opened[-1] and len(tg.files) == 3
    (out / 't2600_g5.00_m+0.00_a+0.00.txt').write_text('1 1\n2 1\n')  # no longer what the manifest recorded
    T.download('phoenix-newera', (2600., 2600.), (5.0, 5.0), directory=out, verify=False)
    assert len(opened) == 4 and '02600' in opened[-1]


def test_newera_bad_checksum_or_index_writes_nothing(fake_newera, tmp_path):
    url = next(u for u in fake_newera if '02700-5.00+0.0.PHOENIX' in u)
    fake_newera[url].write_bytes(fake_newera[url].read_bytes()[:-1] + b'x')  # the second model is corrupted
    out = tmp_path / 'ne'
    with pytest.raises(OSError, match='MD5 mismatch'):
        T.download('phoenix-newera', (2600., 2700.), (5.0, 5.0), directory=out)
    assert not list(out.glob('t*')) and not list(out.glob('*.part'))  # the verified first model is removed too
    index = fake_newera[G.NEWERA_INDEX]
    fake_newera[G.NEWERA_INDEX] = index.replace(G.NEWERA_HOST.encode(), b'https://elsewhere.example/record/', 1)
    with pytest.raises(ValueError, match='1 outside'):
        G.newera_index()
    fake_newera[G.NEWERA_INDEX] = b'<html>moved</html>'
    with pytest.raises(ValueError, match='not the NewEra index'):
        G.newera_index()
