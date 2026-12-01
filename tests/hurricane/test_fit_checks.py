from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from ocr.risks.hurricane import chaz, fit_checks, meanstd, refit, store


@pytest.fixture
def tutorial(monkeypatch):
    monkeypatch.setattr(store, 'OFFLINE', True)
    names = ('bt_global_predictors.nc', 'observed_data.nc', 'result_w.nc', 'landmask.nc')
    if not all((store.CACHE / store.TUTORIAL / name).exists() for name in names):
        pytest.skip('needs the CHAZ tutorial files in the local cache')


def test_the_shipped_coefficients_are_the_fit_of_1982_to_1998(tutorial):
    gaps = fit_checks.refit_gaps(fit_checks.FIT_YEARS)
    assert (gaps.loc['largest coefficient gap'] < 1e-9).all()
    assert (gaps.loc['largest relative gap, observed_data.nc'] < 1e-9).all()
    assert (gaps.loc['largest relative gap, coefficient_meanstd.nc'] > 0.1).all()
    other = fit_checks.refit_gaps((1981, 1999))
    assert (other.loc['largest coefficient gap'] > 1e-3).all()


def test_the_shipped_land_coefficients_come_from_the_steps_end(tutorial):
    assert fit_checks.land_refit_gap(fit_checks.FIT_YEARS, 'step') < 1e-9
    assert fit_checks.land_refit_gap(fit_checks.FIT_YEARS, 'next') > 1e-3


def test_scored_steps_are_12_hours_long_and_stay_in_the_storms_year(monkeypatch):
    import xarray as xr

    hours = np.array(
        [
            [0.0, 0.0, 24 * 364 + 12, 0.0],
            [6.0, 6.0, 24 * 364 + 18, 6.0],
            [12.0, 9.0, 24 * 365.0, np.nan],
            [18.0, 15.0, 24 * 365 + 6.0, np.nan],
            [24.0, 21.0, 24 * 365 + 12.0, np.nan],
        ]
    )
    start = (datetime(1999, 1, 1) - fit_checks.EPOCH).days
    track = xr.Dataset(
        {
            'Time': (('node', 'storm'), start + hours / 24),
            'StormLon': (('node', 'storm'), np.where(np.isfinite(hours), 300.0, np.nan)),
            'StormYear': ('storm', [1999] * 4),
        }
    )
    monkeypatch.setattr(meanstd, 'observed', lambda: track)
    np.testing.assert_array_equal(
        fit_checks.scored_steps(),
        [[True, False, False, False], [True, False, False, False]],
    )
    np.testing.assert_array_equal(fit_checks.six_hours_after(2)[:, 0], [True, True])


@pytest.mark.parametrize('file', fit_checks.NORMALIZATIONS)
@pytest.mark.parametrize('landchange', ['next', 'step'])
def test_predict_is_the_intensity_models_prediction(tutorial, monkeypatch, file, landchange):
    stored = refit.tutorial_env()
    pi, land = stored['PIwspdMean'], stored['landmaskMean']
    predicted, uses_water = fit_checks.predict(pi, land, stored, file, landchange)
    track = meanstd.observed()
    chaz.apply_options({'landchange': landchange})
    monkeypatch.setattr(chaz, 'bt', bt := type('Track', (), {})(), raising=False)
    for name in ('StormMwspd', 'trSpeed'):
        setattr(bt, name, track[name].values)
    for name, values in stored.items():
        setattr(bt, name, values)
    bt.landmask = land
    bt.Time = np.full(land.shape, np.datetime64('2000-01-01').astype(object), dtype=object)
    norm, shipped = fit_checks.normalization(file), refit.shipped()
    for tag, suffix in (('w', 'w'), ('l', 'l')):
        for name, value in zip(
            ('meanX', 'stdX', 'meanY', 'stdY', 'result'),
            (*norm[tag], shipped[tag]['params']),
            strict=True,
        ):
            monkeypatch.setattr(chaz, f'{name}_{suffix}', value, raising=False)
    rng = np.random.default_rng(0)
    for water in (True, False):
        steps = np.argwhere(np.isfinite(predicted) & (uses_water == water))
        for node, storm in rng.choice(steps, 25, replace=False):
            predictors, result, mean_x, mean_y, std_x, std_y = chaz._regression(node, 2, storm)
            assert (predictors is chaz.PREDICTORS_W) == water
            wind = float(track['StormMwspd'].values[node, storm])
            _, winds = chaz.getPrediction_v0input_result(
                bt, mean_x, mean_y, std_x, std_y, node, storm, [12], result, predictors,
                chaz.TIME_DEPENDS, wind, float(track['dVdt'].values[node, storm]),
            )  # fmt: skip
            assert winds[1] - wind == pytest.approx(predicted[node, storm], abs=1e-9)
    chaz.apply_options({})


def test_along_tracks_averages_pi_as_the_run_options_do(tutorial, monkeypatch):
    if not (store.CACHE / 'forcing/era5/1997/I_MLR_1997.nc').exists():
        pytest.skip('needs the 1997 forcing in the local cache')
    ours = fit_checks.along_tracks((1997, 1997))
    in_year = fit_checks.node_years() == 1997
    here = fit_checks.in_years((1997, 1997))[None, :] & np.isfinite(ours['half'])
    assert (here & ~in_year).any()
    assert np.isnan(ours['pi_all'][here & ~in_year]).all()
    assert np.isfinite(ours['pi_all'][here & in_year]).all()
    mixed = (ours['zero_share'] > 0) & (ours['zero_share'] < 1)
    kept = 1 - ours['zero_share'][mixed]
    np.testing.assert_allclose(ours['pi_nonzero'][mixed] * kept, ours['pi_all'][mixed])
    every = ours['zero_share'] == 1
    assert (ours['pi_nonzero'][every] == 0).all()
    era5 = fit_checks.era5_environment()['PIwspdMean']
    here = np.isfinite(ours['pi_all'])
    np.testing.assert_allclose(ours['pi_all'][here], era5[here])
    assert set(np.unique(ours['centre'][here])) == {-1.0, 0.0}


def test_window_mean_covers_a_steps_three_nodes_and_ignores_missing_values():
    values = np.array([[1.0], [2.0], [np.nan], [9.0], [9.0]])
    np.testing.assert_array_equal(fit_checks.window_mean(values), [[1.5], [5.5]])


def test_by_track_set_pools_members_and_scales_to_the_observed_storms():
    index = pd.MultiIndex.from_product(
        [[2000, 2001], [0, chaz.MEMBERS - 1, chaz.MEMBERS]], names=['year', 'realization']
    )
    counts = {
        f'Atl+Gulf landfalls >= {threshold} kt': [1, 2, 4, 0, 1, 2]
        for threshold in fit_checks.validate.THRESHOLDS
    }
    realizations = pd.DataFrame({**counts, 'NA TS': [5, 5, 10, 5, 5, 10]}, index=index)
    observed = pd.DataFrame({'NA TS': [10, 20], 'members': [1, 1]}, index=[2000, 2001])
    assert len(fit_checks.by_track_set(realizations, observed, members=20)) == 3
    got = fit_checks.by_track_set(realizations, observed)
    assert got.index.tolist() == [0, 1]
    np.testing.assert_allclose(got[64], [4 / 20 * 15, 6 / 20 * 15])
