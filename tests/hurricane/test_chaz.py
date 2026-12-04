from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from ocr.risks.hurricane import chaz, store

NEIGHBORS = ((0, 1), (0, -1), (1, 0), (-1, 0))


def test_fill_missing_fills_from_neighbours():
    x = np.ones((2, 4, 5))
    x[1, 2, 3] = np.nan
    got = chaz.fill_missing(x, NEIGHBORS)
    assert np.isfinite(got).all()
    assert got[1, 2, 3] == 1.0


@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_fill_missing_refuses_a_month_missing_everywhere(bad):
    x = np.ones((2, 4, 5))
    x[0] = bad
    x[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        chaz.fill_missing(x, NEIGHBORS)


def test_fill_missing_fills_infinities_and_prefers_the_first_neighbour():
    x = np.arange(20.0).reshape(1, 4, 5)
    x[0, 2, 2] = np.inf
    assert chaz.fill_missing(x, NEIGHBORS)[0, 2, 2] == x[0, 1, 2]  # fillinNaN's (0, 1): row before


@pytest.fixture
def no_beta(monkeypatch):
    monkeypatch.setattr(chaz.gv, 'uBeta', 0.0)
    monkeypatch.setattr(chaz.gv, 'vBeta', 0.0)


def test_track_moves_with_the_steering_wind_in_metres(no_beta):
    t0 = datetime(2000, 8, 1)
    lon, lat, t = chaz.getTrackPrediction(10.0, 0.0, 10.0, 0.0, 3600.0, 300.0, 20.0, t0)
    metres_per_degree = 2 * np.pi * 6371000 * np.cos(np.radians(20.0)) / 360
    assert lon - 300.0 == pytest.approx(36000 / metres_per_degree)
    assert lat == pytest.approx(20.0)
    assert t == t0 + timedelta(hours=1)


@pytest.mark.parametrize('lat0', [20.0, -20.0])
def test_beta_drift_is_westward_and_poleward(lat0):
    lon, lat, _ = chaz.getTrackPrediction(
        0.0, 0.0, 0.0, 0.0, 3600.0, 300.0, lat0, datetime(2000, 1, 1)
    )
    assert lon < 300.0
    assert abs(lat) > abs(lat0)


def test_to_dataset_keeps_storms_and_members_by_the_notebook_rules():
    n_t, n_m = 30, 2
    # 0 develops; 1 never reaches 35 kt; 2 seeded at 1N; 3 member 0 blows up; 4 seeded at 60N
    lon0 = np.array([300.0, 300.0, 300.0, 300.0, 300.0])
    lat0 = np.array([20.0, 20.0, 1.0, 20.0, 60.0])
    wind = np.full((n_t, 5, n_m), 50.0)
    wind[:, 1] = 20.0
    wind[10, 3, 0] = 400.0
    t = np.array([[datetime(2000, 8, 1) + timedelta(hours=6 * i)] * 5 for i in range(n_t)])
    bt1 = SimpleNamespace(
        stochastic=wind,
        StormLon=np.tile(lon0, (n_t, 1)),
        StormLat=np.tile(lat0, (n_t, 1)),
        Time=t,
        StormYear=np.full(5, 2000),
    )
    ds = chaz.to_dataset(bt1)
    assert ds.sizes == {'ensembleNum': n_m, 'lifelength': n_t, 'stormID': 3}
    assert ds['latitude'].values[0].tolist() == [20.0, 20.0, 20.0]
    w = ds['Mwspd'].values  # member, time, storm
    assert np.isfinite(w[:, :, 0]).all()
    assert np.isnan(w[:, :, 1]).all()
    assert np.isnan(w[0, :, 2]).all() and np.isfinite(w[1, :, 2]).all()


@pytest.fixture
def tutorial_landmask(monkeypatch):
    monkeypatch.setattr(store, 'OFFLINE', True)
    if not (store.CACHE / store.TUTORIAL / 'landmask.nc').exists():
        pytest.skip('needs the CHAZ tutorial files in the local cache')
    monkeypatch.setattr(chaz.gv, 'ldmask', None)
    chaz._load_landmask()


@pytest.mark.parametrize(
    ('lat', 'lon', 'land'),
    [(39, 262, True), (23, 10, True), (29, 320, False), (-21, 134, True), (-31, 260, False)],
)
def test_land_mask_rows_run_south_to_north_on_the_2_degree_grid(tutorial_landmask, lat, lon, land):
    # Kansas, the Sahara, the Atlantic, central Australia, the South Pacific
    assert bool(chaz.gv.ldmask[(lat + 89) // 2, lon // 2] > 0) is land


def test_a_seeded_realization_repeats_exactly(monkeypatch, tmp_path):
    import xarray as xr

    monkeypatch.setattr(store, 'OFFLINE', True)
    if not (store.CACHE / store.FORCING / '2017' / 'A_201712.nc').exists():
        pytest.skip('needs the 2017 forcing in the local cache')
    runs = []
    for k in range(2):
        out = tmp_path / str(k)
        out.mkdir()
        monkeypatch.setattr(chaz, 'run_dir', lambda name, out=out: out)
        t = chaz.run_one((2017, 0, 0.15, 2, 'TCGI_CRH_PI', {}, chaz.ERA5))
        assert t['storms_kept'] > 0
        runs.append(xr.open_dataset(out / '2017_r000.nc').load())
    a, b = runs
    for v in a.data_vars:
        np.testing.assert_array_equal(a[v].values, b[v].values)
    assert a.attrs['random_seed'] == 2017000 and a.attrs['seeding_ratio'] == 0.15


def test_diagonal_steering_zeroes_only_the_off_diagonal_entries(monkeypatch):
    import xarray as xr

    a = xr.DataArray(np.arange(1.0, 11.0)[:, None, None, None] * np.ones((10, 2, 3, 4)))
    monkeypatch.setattr(chaz.gv, 'steering', 'lower')
    assert chaz.steering_factor(a) is a
    monkeypatch.setattr(chaz.gv, 'steering', 'diagonal')
    got = chaz.steering_factor(a)
    assert got[:, 0, 0, 0].values.tolist() == [1, 0, 3, 0, 0, 6, 0, 0, 0, 10]
    assert a[1, 0, 0, 0] == 2  # the forcing is left alone
    assert chaz.run_name('TCGI_CRH_PI', steering='diagonal') == 'TCGI_CRH_PI-steering-diagonal'
    assert chaz.run_name('TCGI_CRH_PI') == 'TCGI_CRH_PI'
    assert (
        chaz.run_name('TCGI_CRH_PI', steering='lower', land='separate')
        == 'TCGI_CRH_PI-land-separate'
    )
    with pytest.raises(ValueError):
        chaz.run_name('TCGI_CRH_PI', land='radius')


@pytest.mark.parametrize(
    ('land', 'shared'), [('shared', True), ('separate', False), ('half', False)]
)
def test_land_mean_shares_the_centre_cell_array_only_by_default(monkeypatch, land, shared):
    from datetime import datetime

    monkeypatch.setattr(chaz.gv, 'land', land)
    t = np.array([[datetime(2000, 8, 1)], [datetime(2000, 8, 1, 6)]], dtype=object)
    bt = chaz.fst2bt(
        {
            'lon': np.array([[300.0], [299.0]]),
            'lat': np.array([[20.0], [20.5]]),
            'Time': t,
            'ldmask': np.zeros((2, 1)),
        }
    )
    assert (bt.landmask is bt.landmaskMean) is shared


def test_half_degree_cells_are_land_from_three_of_their_36_mask_cells():
    mask = np.zeros((2160, 4320))
    mask[-1, :3] = mask[-7, 6:8] = 3  # the mask's last row is its southernmost
    half = chaz.half_degree_land(mask)
    assert half.shape == (360, 720)
    assert half[0, 0] == 0
    assert half[1, 1] == -1
    assert (half == 0).sum() == 1


def test_half_degree_land_mean_covers_300_km_across_the_meridian(monkeypatch):
    half = np.full((360, 720), -1.0)
    half[:, :360] = 0.0  # land from 0E to 180E
    monkeypatch.setattr(chaz.gv, 'halfmask', half)
    assert chaz.half_degree_land_mean(20.0, 90.0) == 0
    assert chaz.half_degree_land_mean(20.0, 270.0) == -1
    assert chaz.half_degree_land_mean(20.0, 0.0) == pytest.approx(-0.5, abs=0.06)
    assert chaz.half_degree_land_mean(20.0, 360.0) == chaz.half_degree_land_mean(20.0, 0.0)
    assert chaz.half_degree_land_mean(20.0, 4.0) == 0  # about 418 km from the edge
    assert -1 < chaz.half_degree_land_mean(60.0, 355.0) < 0  # about 278 km from the edge


def test_half_degree_land_matches_the_observed_tracks_stored_mean(tutorial_landmask):
    from ocr.risks.hurricane import meanstd

    bt = meanstd.observed()
    lat, lon, stored = (bt[k].values for k in ('StormLat', 'StormLon', 'landmaskMean'))
    later = ((bt['StormYear'] >= 1999) & (bt['StormYear'] <= 2012)).values
    near = np.argwhere(np.isfinite(lat) & (stored > -1) & (stored < 0) & later)[::20]
    ours = [chaz.half_degree_land_mean(lat[i, j], lon[i, j]) for i, j in near]
    assert np.abs(ours - stored[tuple(near.T)]).mean() < 0.02


def test_the_land_change_option_ends_at_the_step(monkeypatch):
    monkeypatch.setattr(chaz.gv, 'intensity', 'tutorial')
    bt = SimpleNamespace(
        Time=np.array([[datetime(2017, 9, 1)]] * 4),
        landmaskMean=np.array([[-1.0], [-1.0], [0.0], [-1.0]]),
    )
    z, one = np.zeros(2), np.array([0.0, 1.0])

    def change():
        _, winds = chaz.getPrediction_v0input_result(
            bt, z, 0.0, one, 1.0, 0, 0, [12], one, ['landmaskMean'], [], 50.0, 0.0
        )
        return winds[1] - 50.0

    monkeypatch.setattr(chaz.gv, 'landchange', 'next')
    assert change() == 0.0
    monkeypatch.setattr(chaz.gv, 'landchange', 'step')
    assert change() == 1.0


@pytest.mark.parametrize('option', [{'landchange': 'step'}, {'pi': 'nonzero'}])
def test_the_fit_options_are_not_for_a_refit(option):
    with pytest.raises(ValueError):
        chaz.apply_options({'intensity': 'refit', 'land': 'fine', **option})
    chaz.apply_options({})


def test_pi_nonzero_leaves_out_zero_cells_unless_all_are_zero(monkeypatch):
    cells = np.array([0.0, 100.0, 140.0, 0.0])
    assert chaz.pi_mean(cells) == 60
    monkeypatch.setattr(chaz.gv, 'pi', 'nonzero')
    assert chaz.pi_mean(cells) == 120
    assert chaz.pi_mean(np.zeros(3)) == 0
    assert chaz.run_name('TCGI_CRH_PI', pi='nonzero') == 'TCGI_CRH_PI-pi-nonzero'


@pytest.mark.parametrize(
    ('options', 'recorded'),
    [
        ({'pi': 'nonzero'}, {'pi_mean': 'nonzero'}),
        (
            {'land': 'half', 'landchange': 'step'},
            {'land_mean': 'half', 'land_change_end': 'step'},
        ),
    ],
)
def test_the_fit_options_change_winds_and_not_tracks(monkeypatch, tmp_path, options, recorded):
    import xarray as xr

    monkeypatch.setattr(store, 'OFFLINE', True)
    if not (store.CACHE / store.FORCING / '2017' / 'A_201712.nc').exists():
        pytest.skip('needs the 2017 forcing in the local cache')
    runs = []
    for chosen in (chaz.PUBLIC, {**chaz.PUBLIC, **options}):
        out = tmp_path / chaz.run_name('T', **chosen)
        out.mkdir()
        monkeypatch.setattr(chaz, 'run_dir', lambda name, out=out: out)
        chaz.run_one((2017, 0, 0.15, 2, 'TCGI_CRH_PI', chosen, chaz.ERA5))
        runs.append(xr.open_dataset(out / '2017_r000.nc').load())
    chaz.apply_options({})
    public, changed = runs
    for name, value in recorded.items():
        assert changed.attrs[name] == value != public.attrs[name]
    for name in ('longitude', 'latitude', 'time', 'year'):
        np.testing.assert_array_equal(public[name].values, changed[name].values)
    assert not np.array_equal(public['Mwspd'].values, changed['Mwspd'].values, equal_nan=True)


UKESM = 'cmip6/UKESM1-0-LL/r1i1p1f2/historical'


def test_era5_runs_with_the_shipped_regressions_default_to_the_fit_settings():
    assert chaz.resolve({}, chaz.ERA5) == {**chaz.PUBLIC, **chaz.FIT_SETTINGS}
    assert chaz.resolve({'land': 'fine'}, chaz.ERA5)['land'] == 'fine'
    assert chaz.resolve({'land': None}, chaz.ERA5)['land'] == 'half'
    refit = chaz.resolve({'intensity': 'refit', 'land': 'fine'}, chaz.ERA5)
    assert refit == {**chaz.PUBLIC, 'intensity': 'refit', 'land': 'fine'}
    chaz.apply_options(refit)
    chaz.apply_options({})
    assert chaz.resolve({}, UKESM) == chaz.PUBLIC
    for options in ({'pi': 'nonzero'}, {'land': 'half'}):
        with pytest.raises(ValueError):
            chaz.resolve(options, UKESM)
    with pytest.raises(ValueError):
        chaz.resolve({'radius': '300'}, chaz.ERA5)
    with pytest.raises(ValueError):
        chaz.resolve({'land': 'radius'}, chaz.ERA5)


def test_run_names_list_the_settings_that_differ_from_the_public_code():
    assert chaz.run_name('TCGI_CRH_PI', **chaz.PUBLIC) == 'TCGI_CRH_PI'
    assert (
        chaz.default_run()
        == 'TCGI_CRH_PI-land-half-landchange-step-pi-nonzero-normalization-training'
    )
    assert chaz.default_run(source=UKESM) == 'TCGI_CRH_PI'


@pytest.mark.parametrize(
    ('argv', 'expected'),
    [
        ([], {**chaz.PUBLIC, **chaz.FIT_SETTINGS}),
        (['--land', 'shared'], {**chaz.PUBLIC, **chaz.FIT_SETTINGS, 'land': 'shared'}),
        (['--source', UKESM], chaz.PUBLIC),
    ],
)
def test_the_command_line_hands_launch_every_setting(monkeypatch, argv, expected):
    import sys

    launched = {}
    monkeypatch.setattr(sys, 'argv', ['chaz', 'launch', '--years', '2017', *argv])
    monkeypatch.setattr(chaz, 'launch', lambda *args: launched.update(args[-1]))
    chaz.main()
    chaz.apply_options({})
    assert launched == expected


def test_launch_passes_every_setting_to_the_tasks(monkeypatch):
    from ocr.risks.hurricane import batch

    calls = []
    monkeypatch.setattr(batch, 'run', lambda module, args, **kw: calls.append((args, kw)))
    monkeypatch.setattr(chaz.gv, 'source', chaz.ERA5)
    chaz.launch([2017], 'TCGI_CRH_PI', 'm8g.xlarge', 1)
    args, kw = calls[0]
    assert {f'--{k}={v}' for k, v in chaz.resolve({}, chaz.ERA5).items()} <= set(args)
    assert kw['name'] == f'chaz-run-era5-{chaz.default_run()}-2017-2017'


def test_a_run_with_no_options_uses_the_fit_settings(monkeypatch, tmp_path):
    import xarray as xr

    monkeypatch.setattr(store, 'OFFLINE', True)
    if not (store.CACHE / store.FORCING / '2017' / 'A_201712.nc').exists():
        pytest.skip('needs the 2017 forcing in the local cache')
    names = []
    monkeypatch.setattr(chaz, 'run_dir', lambda name: names.append(name) or tmp_path)
    chaz.run_one((2017, 0, 0.15, 2, 'TCGI_CRH_PI', {}, chaz.ERA5))
    chaz.apply_options({})
    attrs = xr.open_dataset(tmp_path / '2017_r000.nc').attrs
    assert names == [chaz.default_run()]
    assert attrs['predictor_normalization'] == f'{store.TUTORIAL}/observed_data.nc'
    assert (attrs['land_mean'], attrs['land_change_end'], attrs['pi_mean']) == (
        'half',
        'step',
        'nonzero',
    )


def test_training_normalization_is_the_tutorial_observed_data():
    assert chaz.meanstd_for(chaz.ERA5, 'training') == f'{store.TUTORIAL}/observed_data.nc'
    with pytest.raises(ValueError):
        chaz.meanstd_for('cmip6/UKESM1-0-LL/r1i1p1f2/historical', 'training')


def _write_normalization(path, suffix, y_shape):
    import netCDF4 as nc

    with nc.Dataset(path, 'w') as f:
        f.createDimension('w', 3)
        f.createDimension('l', 4)
        f.createDimension('one', 1)
        for k, (tag, dim) in enumerate((('w', 'w'), ('l', 'l'))):
            for j, name in enumerate(('meanX', 'stdX')):
                f.createVariable(f'{name}_{tag}{suffix}', 'f8', (dim,))[:] = (
                    10 * k + j + np.arange(len(f.dimensions[dim]))
                )
            for j, name in enumerate(('meanY', 'stdY')):
                v = f.createVariable(f'{name}_{tag}{suffix}', 'f8', y_shape)
                v[:] = 100 * k + j


@pytest.mark.parametrize('suffix, y_shape', [('', ()), ('_obs', ('one',))])
def test_read_normalization_reads_both_layouts(tmp_path, suffix, y_shape):
    import netCDF4 as nc

    path = tmp_path / 'n.nc'
    _write_normalization(path, suffix, y_shape)
    with nc.Dataset(path) as f:
        mx_w, sx_w, my_w, sy_w, mx_l, sx_l, my_l, sy_l = chaz.read_normalization(f)
    np.testing.assert_array_equal(mx_w, [0, 1, 2])
    np.testing.assert_array_equal(sx_l, [11, 12, 13, 14])
    assert my_w.shape == () and float(my_w) == 0 and float(sy_w) == 1
    assert float(my_l) == 100 and float(sy_l) == 101


def test_forward_speed_runs_from_each_point_to_the_next_and_leaves_the_last_two():
    from ocr.risks.hurricane import meanstd

    lat = np.array([[0.0], [0.0], [0.0], [0.0], [np.nan]])
    lon = np.array([[100.0], [101.0], [103.0], [104.0], [np.nan]])
    days = np.arange(5.0).reshape(-1, 1) * 0.25
    got = meanstd.forward_speed(lon, lat, days)[:, 0]
    km_per_degree = 2 * np.pi * 6371.0 / 360
    np.testing.assert_allclose(got[:2], np.array([1, 2]) * km_per_degree * 1000 / 21600)
    assert np.isnan(got[2:]).all()
