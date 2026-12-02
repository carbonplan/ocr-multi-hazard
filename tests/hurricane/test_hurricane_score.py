from pathlib import Path

import icechunk
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely
import xarray as xr
import zarr

from ocr import stages
from ocr.buildings import _layers, _validate_dataset
from ocr.config import INPUT_PREFIX, OutputPaths, Risk, StorageConfig
from ocr.regions import RegionLevel
from ocr.risks.hurricane import impact, score
from ocr.risks.hurricane.config import BANDS, COORDS, DIMS, GCMS, STORE, group_name

OUT = OutputPaths(Risk.HURRICANE, 'v0.0.1')
STEP = 1 / 12
# GCM points sit on -59 + k/12, ERA5 points half a cell off; both cover BBOX.
GCM_LAT, GCM_LON = 25 + np.arange(12) * STEP, -80 + np.arange(12) * STEP
ERA5_LAT, ERA5_LON = 25 - STEP / 2 + np.arange(13) * STEP, -80 - STEP / 2 + np.arange(13) * STEP
BBOX = (-80.0, 25.0, -79.5, 25.5)
US = shapely.box(-80.0, 25.0, -79.76, 25.5)  # touches the grid's six western columns
MISSING_GCM = 'CNRM-CM6-1'


def _wind(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Return-level winds along a leading axis, rising with return period, NaN at a few points."""
    base = rng.uniform(15, 50, shape)
    steps = rng.uniform(0, 6, (5, *shape))
    wind = np.concatenate([base[None], base + np.cumsum(steps, axis=0)]).astype('float32')
    wind[:, rng.random(shape) < 0.2] = np.nan
    return wind


def _write_inputs(cfg: StorageConfig) -> None:
    rng = np.random.default_rng(0)
    repo = icechunk.Repository.create(cfg.icechunk_storage(f'{INPUT_PREFIX}/{STORE}'))
    session = repo.writable_session('main')
    shape = tuple(len(v) for v in COORDS.values()) + (GCM_LAT.size, GCM_LON.size)
    wind = _wind(rng, shape)
    wind[:, :, :, :, GCMS.index(MISSING_GCM)] = np.nan
    gcm_coords = COORDS | {'lat': GCM_LAT, 'lon': GCM_LON}
    era5 = _wind(rng, (ERA5_LAT.size, ERA5_LON.size))
    era5_coords = {'lat': ERA5_LAT, 'lon': ERA5_LON}
    for metric, data, dims, coords, era in (
        ('exceedance_intensity', wind, DIMS, gcm_coords, False),
        ('exceedance_intensity', era5, ('lat', 'lon'), era5_coords, True),
    ):
        ds = xr.Dataset({b: (dims, a) for b, a in zip(BANDS[metric], data)}, coords=coords)
        ds.to_zarr(session.store, group=group_name(metric, 'points', era), consolidated=False)
        # recurrence: NaN where the wind never reaches the threshold
        thr = {
            f'thr_{t}': np.where(data[-1] >= t, rng.uniform(5, 500, data[0].shape), np.nan)
            for t in (33, 50)
        }
        rp = xr.Dataset({b: (dims, a.astype('float32')) for b, a in thr.items()}, coords=coords)
        rp.to_zarr(
            session.store, group=group_name('return_periods', 'points', era), consolidated=False
        )
    session.commit('inputs')
    table = pa.table({'GEOID': ['US'], 'geometry': [shapely.to_wkb(US)]})
    path = cfg.local_root / RegionLevel.NATION.key
    path.parent.mkdir(parents=True)
    pq.write_table(table, path)


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StorageConfig:
    monkeypatch.setenv('OCR_STORAGE_LOCAL_ROOT', str(tmp_path))
    monkeypatch.setattr(score, 'BBOX', BBOX)
    cfg = StorageConfig()
    _write_inputs(cfg)
    return cfg


def _inputs(cfg: StorageConfig) -> tuple[xr.Dataset, ...]:
    repo = icechunk.Repository.open(cfg.icechunk_storage(f'{INPUT_PREFIX}/{STORE}'))
    store = repo.readonly_session('main').store
    return tuple(
        xr.open_zarr(store, group=group_name(m, 'points', era), consolidated=False).load()
        for m in ('exceedance_intensity', 'return_periods')
        for era in (True, False)
    )


def _open(cfg: StorageConfig, group: str) -> xr.Dataset:
    repo = icechunk.Repository.open(cfg.icechunk_storage(OUT.store))
    return xr.open_zarr(repo.readonly_session('main').store, group=group, consolidated=False)


def test_score(cfg: StorageConfig) -> None:
    snapshot = score.score(OUT)
    base = _open(cfg, '0').load()
    era5, gcm, thr_era5, thr_gcm = _inputs(cfg)
    fine = 25 + (np.arange(12) + 0.5) / 24
    np.testing.assert_allclose(base.lat, fine)
    np.testing.assert_allclose(base.lon, fine - 105)
    assert list(base.return_period.values) == list(impact.RETURN_PERIODS)
    assert set(base.data_vars) == {f'{v}_{p}' for v in score.MAP for p in ('2000', '2050', '2090')}
    assert base.attrs['input_snapshot'] == icechunk.Repository.open(
        cfg.icechunk_storage(f'{INPUT_PREFIX}/{STORE}')
    ).lookup_branch('main')

    keep = base.lon.values < -79.75
    assert np.isnan(base['ead_2000'].values[:, ~keep]).all()
    wind_bands = BANDS['exceedance_intensity']
    for i, lat in enumerate(base.lat.values):
        for j, lon in enumerate(base.lon.values[keep]):
            # ERA5: the input cell holding this one, unchanged, and its ead
            src = era5.sel(lat=lat, lon=lon, method='nearest')
            assert abs(src.lat - lat) < STEP / 2 and abs(src.lon - lon) < STEP / 2
            w = np.array([src[b].values for b in wind_bands], 'float32')
            got = base['wind_speed_2000'].values[:, i, j]
            np.testing.assert_array_equal(got, w)
            want = impact.ead(w[:, None]).astype('float32')[0]
            np.testing.assert_array_equal(base['ead_2000'].values[i, j], want)
            # GCM: the median over GCMs of each variable
            cell = gcm.sel(lat=lat, lon=lon, method='nearest').sel(
                scenario='ssp370', period='fut2', variant='CRH'
            )
            w = np.stack([cell[b].values for b in wind_bands]).astype('float32')  # (rp, gcm)
            if np.isnan(w).all():
                assert np.isnan(base['ead_2090'].values[i, j])
                continue
            np.testing.assert_array_equal(
                base['wind_speed_2090'].values[:, i, j], np.nanmedian(w, axis=1)
            )
            eads = impact.ead(w, impact.V_HALF_UPPER).astype('float32')
            np.testing.assert_array_equal(base['ead_upper_2090'].values[i, j], np.nanmedian(eads))

    point = _open(cfg, 'point').load()
    names = point.layer.attrs['flag_meanings'].split()
    assert len(names) == 3 * 17 + 2 * 12
    values = dict(zip(names, point['values'].values))
    np.testing.assert_array_equal(values['ead_2050'], base['ead_2050'].values)
    np.testing.assert_array_equal(
        values['wind_speed_2050_100'], base['wind_speed_2050'].sel(return_period=100).values
    )
    assert 'wind_speed_lower_2000_10' not in values and 'wind_speed_upper_2090_1000' in values
    # recurrence is set only where the wind reaches the threshold
    rp33 = values['rp_exceed_33_2000']
    assert np.isfinite(rp33).any() and not (np.isfinite(rp33) & np.isnan(values['ead_2000'])).any()

    repo = icechunk.Repository.open(cfg.icechunk_storage(OUT.store))
    assert [s.id for s in repo.ancestry(branch='main')][0] == snapshot


def test_score_layers_sample_as_buildings(cfg: StorageConfig) -> None:
    score.score(OUT)
    repo = icechunk.Repository.open(cfg.icechunk_storage(OUT.store))
    ds = xr.open_zarr(
        repo.readonly_session('main').store, group='0', consolidated=False, chunks=None
    )
    _validate_dataset(ds)
    names = [name for name, _ in _layers(ds, ('lat', 'lon'))]
    assert 'ead_2000' in names and 'wind_speed_2050_250' in names and len(names) == 3 * 9


def test_score_feeds_pyramid_and_keeps_point(cfg: StorageConfig) -> None:
    score.score(OUT)
    spec = stages.RISKS[Risk.HURRICANE]
    stages.pyramid(spec, OUT, overwrite=False, x_dim='lon', y_dim='lat', levels=2)
    stages.pyramid(spec, OUT, overwrite=True, x_dim='lon', y_dim='lat', levels=2)
    repo = icechunk.Repository.open(cfg.icechunk_storage(OUT.store))
    root = zarr.open_group(repo.readonly_session('main').store, mode='r')
    assert sorted(root.group_keys()) == ['0', '1', 'point']
    assert 'multiscales' in root.attrs
    lvl1 = _open(cfg, '1').load()
    assert lvl1.sizes == {'lat': 6, 'lon': 6, 'return_period': 6}
    assert set(lvl1.data_vars) == set(_open(cfg, '0').data_vars)


def test_score_scenario_and_variant(cfg: StorageConfig) -> None:
    score.score(OUT, scenario='ssp585', variant='SD')
    base = _open(cfg, '0').load()
    assert base.attrs['scenario'] == 'ssp585' and base.attrs['variant'] == 'SD'
    _, gcm, _, _ = _inputs(cfg)
    cell = gcm.sel(lat=base.lat[0], lon=base.lon[0], method='nearest').sel(
        scenario='ssp585', period='fut1', variant='SD'
    )
    w = np.stack([cell[b].values for b in BANDS['exceedance_intensity']]).astype('float32')
    np.testing.assert_array_equal(base['wind_speed_2050'].values[:, 0, 0], np.nanmedian(w, axis=1))


def test_score_refuses_an_existing_store(cfg: StorageConfig) -> None:
    score.score(OUT)
    with pytest.raises(icechunk.IcechunkError):
        score.score(OUT)


def test_check_stops_before_writing(cfg: StorageConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    real = score._period

    def falling(wind, thr):
        out = real(wind, thr)
        out['wind_speed'] = out['wind_speed'][::-1].copy()
        return out

    monkeypatch.setattr(score, '_period', falling)
    with pytest.raises(ValueError, match='wind_speed falls with return period'):
        score.score(OUT)
    assert not (cfg.local_root / OUT.store).exists()


def test_nest() -> None:
    coarse = 25 + np.arange(12) * STEP
    fine = 25 + (np.arange(4) + 0.5) / 24
    np.testing.assert_array_equal(score._nest(coarse, fine), [0, 1, 1, 2])
    with pytest.raises(ValueError, match='straddles'):
        score._nest(coarse + STEP / 4, fine)
    with pytest.raises(ValueError, match='does not cover'):
        score._nest(coarse[2:], fine)


def test_us_mask_keeps_every_cell_the_outline_touches(cfg: StorageConfig) -> None:
    # Wide in the south, a point in the north; its edges cross cells without covering their centres.
    poly = shapely.Polygon([(-79.997, 25.003), (-79.763, 25.011), (-79.991, 25.413)])
    nation = pa.table({'GEOID': ['US'], 'geometry': [shapely.to_wkb(poly)]})
    pq.write_table(nation, cfg.local_root / RegionLevel.NATION.key)
    lat = 25 + (np.arange(12) + 0.5) / 24
    lon = -80 + (np.arange(12) + 0.5) / 24
    h = 1 / 48
    touched = np.array(
        [[shapely.box(x - h, y - h, x + h, y + h).intersects(poly) for x in lon] for y in lat]
    )
    centres = np.array([[poly.contains(shapely.Point(x, y)) for x in lon] for y in lat])
    assert (touched != centres).any() and (touched != touched[::-1]).any()
    np.testing.assert_array_equal(score.us_mask(cfg, lat, lon), touched)
