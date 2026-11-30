import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ocr.risks.hurricane import intensity, landfall, report, store, tcgi, team, validate

FILES = 12  # more than our runs' 10 realizations


def track_file(i: int) -> xr.Dataset:
    """One track west along 30N onto the US in 2000, and i more starting on the equator in 2001,
    in the layout of the CHAZ team's files."""
    n = 1 + i
    lon = np.repeat(np.linspace(290.0, 270.0, 6)[:, None], n, axis=1)
    lat = np.full_like(lon, 30.0)
    lat[:, 1:] = 0.0
    time = np.repeat(18262.0 + 0.25 * np.arange(6)[:, None], n, axis=1)
    wind = np.full((2, 6, n), 70.0 + i)
    node = ('lifelength', 'stormID')
    return xr.Dataset(
        {
            'time': (node, time),
            'longitude': (node, lon),
            'latitude': (node, lat),
            'Mwspd': (('ensembleNum', *node), wind),
            'year': ('stormID', np.array([2000] + [2001] * i, dtype='int32')),
        }
    )


def empty_cache(tmp_path, monkeypatch):
    """Read what was pushed, not what the writer left in its cache."""
    monkeypatch.setattr(store, 'CACHE', tmp_path / 'empty')
    monkeypatch.setattr(store, '_checked', set())


@pytest.fixture
def files(tmp_path, monkeypatch):
    """FILES track files, with S3 a local directory and a fresh cache."""
    import fsspec

    shared = tmp_path / 'shared'
    shared.mkdir()
    for i in range(FILES):
        track_file(i).to_netcdf(
            shared / f'global_2019_2ens{i:03d}_pre.nc', engine='scipy', format='NETCDF3_CLASSIC'
        )
    monkeypatch.setattr(store, 'PUBLISHED_TRACKS', str(shared))
    monkeypatch.setattr(store, 'S3_ROOT', str(tmp_path / 'root'))
    monkeypatch.setattr(store, 'CACHE', tmp_path / 'cache')
    monkeypatch.setattr(store, 's3', lambda: fsspec.filesystem('file', auto_mkdir=True))
    monkeypatch.setattr(store, '_checked', set())
    monkeypatch.setattr(store, 'OFFLINE', False)
    monkeypatch.setattr(team, 'FILES', FILES)


class InProcess:
    """ProcessPoolExecutor in this process, where the tests' patches apply."""

    def __init__(self, workers=None, initializer=None):
        initializer()

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return None

    map = staticmethod(map)


class Land:
    """US land from 100W to 80W between 25N and 45N."""

    def __call__(self, lat, lon):
        lon = landfall.wrap(lon)
        return np.isfinite(lat) & (lon >= -100) & (lon < -80) & (lat >= 25) & (lat < 45)

    anywhere = __call__

    def water(self, lat, lon):
        return np.isfinite(lat) & ~self(lat, lon)

    def inside(self, lat, lon):
        return np.isfinite(lat)

    def atlantic_km(self, lat, lon):
        return np.where(np.isfinite(lat), np.where(self(lat, lon), 0.0, 1000.0), np.nan)

    def lee(self, lat, lon):
        return self(lat, lon), self(lat, lon)


def test_the_name_of_the_tables_states_the_number_of_files():
    assert team.FILES == 40
    assert team.NAME == 'chaz-team-40-files'


def test_positions_are_the_files_without_their_winds(files, tmp_path, monkeypatch):
    team.save_positions()
    empty_cache(tmp_path, monkeypatch)
    for i in range(FILES):
        got = team.positions(i)
        assert set(got.variables) == set(team.POSITIONS)
        for name in team.POSITIONS:
            np.testing.assert_array_equal(got[name].values, track_file(i)[name].values)


def test_storm_counts_and_seed_filters_cover_every_file(files):
    team.save_positions()
    counts = tcgi.team_counts([2000, 2001])
    assert counts.loc[2000].tolist() == [1] * FILES
    assert counts.loc[2001].tolist() == list(range(FILES))
    filters = tcgi.team_seed_filters((2000, 2001))
    assert filters['storms'].tolist() == [1 + i for i in range(FILES)]
    assert filters['first node within 2° of the equator'].tolist() == list(range(FILES))


def test_landfall_tables_cover_every_file(files, tmp_path, monkeypatch):
    monkeypatch.setattr(landfall, 'ProcessPoolExecutor', InProcess)
    monkeypatch.setattr(landfall, 'USLand', Land)
    monkeypatch.setattr(landfall, 'ibtracs_csv', lambda fs: b'')
    ds = track_file(0).isel(ensembleNum=[0])
    observed = landfall.chaz_rows(ds, Land(), 'IBTrACS', 'ibtracs')
    monkeypatch.setattr(landfall, 'observed', lambda land, csv: observed)
    table = landfall.run_team()
    empty_cache(tmp_path, monkeypatch)
    rows = pd.read_parquet(store.path(f'{landfall.OUT}/rows_{team.NAME}.parquet'))
    assert rows['unit'].unique().tolist() == [f'ens{i:03d}' for i in range(FILES)]
    lee = pd.read_parquet(store.path(f'{landfall.OUT}/lee_{team.NAME}.parquet'))
    assert lee['unit'].nunique() == FILES
    # one landfall in each of 12 x 2 members over 39 years, as in the observed single member
    assert table.loc['US landfalls/yr >= 64 kt', 'CHAZ team (raw)'] == pytest.approx(1 / 39)
    saved = pd.read_csv(store.path(f'{landfall.OUT}/summary_{team.NAME}.csv'), index_col=0)
    assert list(saved) == list(table)


def test_intensity_tables_cover_every_file(files, tmp_path, monkeypatch):
    monkeypatch.setattr(intensity, 'ocean_mask', lambda: np.ones((90, 180), bool))
    monkeypatch.setattr(intensity, 'Coast', lambda ocean: None)
    intensity.run_team()
    empty_cache(tmp_path, monkeypatch)
    for kind, wind in (('steps', 'v0'), ('members', 'peak')):
        table = pd.read_parquet(store.path(f'{intensity.OUT}/{kind}_{team.NAME}.parquet'))
        assert sorted(table[wind].unique()) == [70.0 + i for i in range(FILES)]


def test_validation_and_report_counts_cover_every_file(files, monkeypatch):
    monkeypatch.setattr(validate, 'natural_earth', lambda: None)
    grid = np.zeros((180, 360), dtype='int16')
    for module in (validate, report):
        monkeypatch.setattr(module, 'ProcessPoolExecutor', InProcess)
        monkeypatch.setattr(module, '_land', Land())
        monkeypatch.setattr(module, '_init', lambda: None)
    monkeypatch.setattr(validate, '_grid', grid)
    realizations = validate.by_realization(team.NAME)
    assert realizations.loc[2000].index.tolist() == list(range(2 * FILES))
    assert realizations.loc[2000, 'NA TS'].tolist() == [1] * (2 * FILES)
    counts = report.annual(team.NAME)
    assert counts.loc[2000, ['members', 'na']].tolist() == [2 * FILES, 2 * FILES]
