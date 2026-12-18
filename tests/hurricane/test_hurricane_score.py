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
ERA5_STEP = 1 / 20
# GCM points sit on -59 + k/12, ERA5 raster on -60 + k/20; both cover BBOX.
GCM_LAT, GCM_LON = 25 + np.arange(12) * STEP, -80 + np.arange(12) * STEP
ERA5_LAT, ERA5_LON = 25 + np.arange(11) * ERA5_STEP, -80 + np.arange(11) * ERA5_STEP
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
    for metric, rep, data, dims, coords, era in (
        ('exceedance_intensity', 'points', wind, DIMS, gcm_coords, False),
        ('exceedance_intensity', 'raster', era5, ('lat', 'lon'), era5_coords, True),
    ):
        ds = xr.Dataset({b: (dims, a) for b, a in zip(BANDS[metric], data)}, coords=coords)
        ds.to_zarr(session.store, group=group_name(metric, rep, era), consolidated=False)
        # recurrence: NaN where the wind never reaches the threshold
        thr = {
            f'thr_{t}': np.where(data[-1] >= t, rng.uniform(5, 500, data[0].shape), np.nan)
            for t in (33, 50)
        }
        rp = xr.Dataset({b: (dims, a.astype('float32')) for b, a in thr.items()}, coords=coords)
        rp.to_zarr(session.store, group=group_name('return_periods', rep, era), consolidated=False)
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
        xr.open_zarr(
            store, group=group_name(m, 'raster' if era else 'points', era), consolidated=False
        ).load()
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

    keep = base.lon < -79.75
    assert base['ead_2000'].isel(lon=~keep).isnull().all()
    got = base.isel(lon=keep).drop_vars('spatial_ref')
    wind_bands = BANDS['exceedance_intensity']
    rp = xr.DataArray(np.array(impact.RETURN_PERIODS, 'int32'), dims='return_period')

    # ERA5: the nearest 1/20 deg raster cell, unchanged, and its ead
    src = era5.sel(
        lat=got.lat, lon=got.lon, method='nearest', tolerance=ERA5_STEP / 2 + 1e-6
    ).assign_coords(lat=got.lat, lon=got.lon)
    w_era5 = xr.concat([src[b] for b in wind_bands], dim=rp).astype('float32')
    xr.testing.assert_equal(got['wind_speed_2000'], w_era5)
    xr.testing.assert_equal(
        got['ead_2000'],
        xr.DataArray(
            impact.ead(w_era5.values).astype('float32'), coords={'lat': got.lat, 'lon': got.lon}
        ),
    )

    # GCM: the median over GCMs of each variable
    cell = (
        gcm.sel(scenario='ssp370', period='fut2', variant='CRH', drop=True)
        .sel(lat=got.lat, lon=got.lon, method='nearest', tolerance=(STEP - score.STEP) / 2 + 1e-6)
        .assign_coords(lat=got.lat, lon=got.lon)
    )
    w_gcm = xr.concat([cell[b] for b in wind_bands], dim=rp).astype('float32')
    xr.testing.assert_equal(got['wind_speed_2090'], w_gcm.median('gcm'))
    eads = xr.DataArray(
        impact.ead(w_gcm.values, impact.V_HALF_UPPER).astype('float32'),
        dims=w_gcm.dims[1:],
        coords={d: w_gcm.coords[d] for d in w_gcm.dims[1:]},
    )
    xr.testing.assert_equal(got['ead_upper_2090'], eads.median('gcm'))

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

    def falling(wind: xr.DataArray, thr: xr.Dataset) -> xr.Dataset:
        out = real(wind, thr)
        return out.assign(
            wind_speed=(out['wind_speed'].dims, out['wind_speed'].values[::-1].copy())
        )

    monkeypatch.setattr(score, '_period', falling)
    with pytest.raises(ValueError, match='wind_speed falls with return period'):
        score.score(OUT)
    assert not (cfg.local_root / OUT.store).exists()


def test_read_inputs_rejects_uncovered_and_straddling_grids(cfg: StorageConfig) -> None:
    lat = score._fine_axis(BBOX[1], BBOX[3], score.STEP)
    lon = score._fine_axis(BBOX[0], BBOX[2], score.STEP)
    # Outside the input coverage (caught on ERA5 period 2000)
    with pytest.raises(ValueError, match='2000: input grid does not match output grid'):
        score.read_inputs(cfg, 'ssp370', 'CRH', lat + 10.0, lon)
    # Fine grid shifted by a quarter GCM cell straddles two 1/12 deg cells (caught on GCM 2050)
    with pytest.raises(ValueError, match='2050: input grid does not match output grid'):
        score.read_inputs(cfg, 'ssp370', 'CRH', lat + STEP / 4, lon)


def test_gcm_exceedance_median_counts_zero_exceedance_models() -> None:
    # 6 covering GCMs: cell (0, 0) only 1 reaches 50 m/s -> median rate is 0 -> NaN RP;
    # cell (0, 1) 4 reach 50 m/s -> median rate is avg of 3rd & 4th sorted rates.
    rp = np.array(impact.RETURN_PERIODS, 'int32')
    wind = xr.DataArray(
        np.broadcast_to(
            np.linspace(20.0, 60.0, rp.size, dtype='float32')[:, None, None, None],
            (rp.size, 6, 1, 2),
        ).copy(),
        dims=('return_period', 'gcm', 'lat', 'lon'),
        coords={'return_period': rp},
    )
    thr_33 = np.full((6, 1, 2), 10.0, dtype='float32')
    thr_50 = np.full((6, 1, 2), np.nan, dtype='float32')
    thr_50[0, 0, 0] = 50.0  # 1 of 6 -> rates [0, 0, 0, 0, 0, 1/50] -> median 0 -> NaN
    thr_50[:4, 0, 1] = [10.0, 20.0, 50.0, 100.0]  # rates [0, 0, 0.01, 0.02, 0.05, 0.1] -> med 0.015
    thr = xr.Dataset(
        {'thr_33': (('gcm', 'lat', 'lon'), thr_33), 'thr_50': (('gcm', 'lat', 'lon'), thr_50)}
    )
    out = score._period(wind, thr)
    assert np.isnan(out['rp_exceed_50'].values[0, 0])
    np.testing.assert_allclose(out['rp_exceed_50'].values[0, 1], 1.0 / 0.015, rtol=1e-5)


def test_check_rejects_out_of_range_ead_and_infinities() -> None:
    rp = np.array(impact.RETURN_PERIODS, 'int32')
    wind = xr.DataArray(
        np.broadcast_to(
            np.linspace(20.0, 40.0, rp.size, dtype='float32')[:, None, None], (rp.size, 2, 2)
        ).copy(),
        dims=('return_period', 'lat', 'lon'),
        coords={'return_period': rp},
    )
    thr = xr.Dataset(
        {
            'thr_33': (('lat', 'lon'), np.full((2, 2), 100.0, dtype='float32')),
            'thr_50': (('lat', 'lon'), np.full((2, 2), np.nan, dtype='float32')),
        }
    )
    p = score._period(wind, thr)
    assert score.check({'2000': p}) == []

    bad_ead = p.assign(ead=(('lat', 'lon'), np.full((2, 2), 1.5, dtype='float32')))
    assert any('ead outside [0, 1]' in f for f in score.check({'2000': bad_ead}))

    bad_inf = p.assign(rp_exceed_50=(('lat', 'lon'), np.full((2, 2), np.inf, dtype='float32')))
    assert any('rp_exceed_50 has infinite values' in f for f in score.check({'2000': bad_inf}))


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
