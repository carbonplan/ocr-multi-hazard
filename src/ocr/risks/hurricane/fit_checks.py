"""What CHAZ's shipped intensity coefficients were fit on, and how well they predict with inputs
closer to it.

The tutorial's observed-track file (bt_global_predictors.nc) stores the predictors along the
observed tracks. refit_gaps refits the shipped coefficients (result_w.nc, result_l.nc) on them, and
land_refit_gap tests where their land change ends.
along_tracks takes our ERA5 potential intensity (PI) and our land values at the same positions, as
chaz takes them along a synthetic track, to compare with the stored ones. predict makes one
12-hour prediction at each observed step with the shipped coefficients, for a choice of PI, land
values, land change and normalization, as chaz's options choose them. by_track_set gives a run's
landfall rates for each set of tracks, so that runs with the same tracks can be compared in pairs.

The refits use meanstd's steps: two records of the track file, whatever their times. predict's
scores use scored_steps: two 6-hour intervals, at positions in the year the storm formed, because
the stored ERA5 shear and humidity come from that year's forcing.
"""

from __future__ import annotations

import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ocr.risks.hurricane import chaz, meanstd, refit, store, validate

FIT_YEARS = (1982, 1998)
LATER_YEARS = (1999, 2012)
NORMALIZATIONS = ('coefficient_meanstd.nc', 'observed_data.nc')
EPOCH = datetime(1800, 1, 1)


def normalization(file: str) -> dict[str, tuple]:
    """meanX, stdX, meanY and stdY of a tutorial normalization file, for water ('w') and land
    ('l')."""
    with chaz.nc.Dataset(chaz.static(file)) as f:
        values = chaz.read_normalization(f)
    return {'w': values[:4], 'l': values[4:]}


def refit_gaps(years: tuple[int, int]) -> pd.DataFrame:
    """The largest gaps between a refit of the tutorial's stored predictors over `years` and the
    shipped coefficients, and between the refit's normalization and each tutorial file's (the
    largest relative difference of any mean or standard deviation)."""
    fitted, shipped = refit.fit(refit.tutorial_env(), years), refit.shipped()
    rows = {}
    for tag, name in (('w', 'water'), ('l', 'land')):
        sample = fitted[tag]
        row = {
            'steps': sample['n'],
            'largest coefficient gap': np.abs(sample['params'] - shipped[tag]['params']).max(),
        }
        ours = np.r_[sample['meanX'][1:], sample['stdX'][1:], sample['meanY'], sample['stdY']]
        for file in NORMALIZATIONS:
            mean_x, std_x, mean_y, std_y = normalization(file)[tag]
            theirs = np.r_[mean_x[1:], std_x[1:], mean_y, std_y]
            row[f'largest relative gap, {file}'] = np.abs(theirs / ours - 1).max()
        rows[name] = row
    return pd.DataFrame(rows)


def land_refit_gap(years: tuple[int, int], landchange: str) -> float:
    """The largest gap between the shipped land coefficients and a refit over `years` whose land
    change ends as chaz's `landchange` option says."""
    stored = refit.tutorial_env()
    land = stored['landmaskMean']
    values, change, complete = meanstd.samples(stored, meanstd.LAND, False, years)
    storm, end = meanstd.steps(land, False, years).T
    if landchange == 'next':
        after = np.minimum(end + 1, len(land) - 1)
        ends = np.where(after > end, land[after, storm], np.nan)
        values[:, -1] = ends - land[end - meanstd.LEAD, storm]
        complete = complete & np.isfinite(values[:, -1])
    values, change = values[complete], change[complete]
    standardized = (values - values.mean(0)) / values.std(0)
    design = np.c_[np.ones(len(change)), standardized]
    params = np.linalg.lstsq(design, (change - change.mean()) / change.std(), rcond=None)[0]
    return np.abs(params - refit.shipped()['l']['params']).max()


def node_years() -> np.ndarray:
    """The calendar year of each observed position, 0 where there is none."""
    track = meanstd.observed()
    days, lon = track['Time'].values, track['StormLon'].values
    years = np.zeros(lon.shape, dtype=int)
    for node in zip(*np.nonzero(np.isfinite(lon) & (days > 0)), strict=True):
        years[node] = (EPOCH + timedelta(hours=int(days[node] * 24))).year
    return years


def six_hours_after(offset: int) -> np.ndarray:
    """Whether the record after each of predict's steps' node at `offset` is 6 hours later."""
    days = meanstd.observed()['Time'].values.astype(float)
    last = len(days) - 3 + offset
    with np.errstate(invalid='ignore'):
        return np.abs((days[offset + 1 : last + 1] - days[offset:last]) * 24 - 6) < 0.1


def scored_steps() -> np.ndarray:
    """Which of predict's steps span two 6-hour intervals, with all three positions in the year
    their storm formed."""
    same_year = node_years() == meanstd.observed()['StormYear'].values[None, :]
    return (
        six_hours_after(0) & six_hours_after(1) & same_year[:-3] & same_year[1:-2] & same_year[2:-1]
    )


def along_tracks(years: tuple[int, int]) -> dict[str, np.ndarray]:
    """At each observed position of `years`, on the track file's (node, storm) grid:

    - pi_all, pi_nonzero: mean ERA5 PI (kt) within 500 km, with and without the cells where it is
      0 (both 0 where every cell is). Like zero_share and near_land, missing at positions outside
      the year the storm formed
    - zero_share: the share of those cells where PI is 0
    - near_land: whether any of them is land on the 2-degree mask
    - centre, half: the land value chaz --land shared and --land half use
    """
    track = meanstd.observed()
    lon, lat, days = (track[name].values for name in ('StormLon', 'StormLat', 'Time'))
    storm_year, position_year = track['StormYear'].values, node_years()
    chaz._load_landmask()
    land = np.where(chaz.gv.ldmask == 3, 0.0, -1.0)
    names = ('pi_all', 'pi_nonzero', 'zero_share', 'near_land', 'centre', 'half')
    out = {name: np.full(lon.shape, np.nan) for name in names}
    for year in range(years[0], years[1] + 1):
        with xr.open_dataset(chaz.forcing(f'I_MLR_{year}.nc', year, chaz.ERA5)) as fields:
            grid_lon, grid_lat = np.meshgrid(fields['lon'].values, fields['lat'].values)
            monthly = fields['PI'].values * meanstd.KT
        km_per_degree = 2 * np.pi * 6371.0 * np.cos(grid_lat / 180 * np.pi) / 360
        by_date = {}
        here = (storm_year == year)[None, :] & np.isfinite(lon) & (days > 0)
        for node in zip(*np.nonzero(here), strict=True):
            distance = np.hypot(
                km_per_degree * (grid_lon - lon[node]), 110 * (grid_lat - lat[node])
            )
            out['centre'][node] = land.flat[distance.argmin()]
            out['half'][node] = chaz.half_degree_land_mean(lat[node], lon[node])
            if position_year[node] != year:
                continue
            date = EPOCH + timedelta(hours=int(days[node] * 24))
            field = by_date.setdefault(date.date(), chaz.date_interpolation(date, monthly))
            ring = (distance <= 500) & np.isfinite(field)
            cells = field[ring]
            positive = cells[cells != 0]
            out['pi_all'][node] = cells.mean()
            out['pi_nonzero'][node] = positive.mean() if positive.size else 0.0
            out['zero_share'][node] = np.mean(cells == 0)
            out['near_land'][node] = (land[ring] == 0).any()
    return out


def era5_environment() -> dict[str, np.ndarray]:
    """The stored ERA5 shear and humidity (and PI and land) along the observed tracks."""
    with np.load(store.path(str(Path(meanstd.ERA5_PORT).with_suffix('.env.npz')))) as f:
        return {name: f[name] for name in meanstd.ENV}


def window_mean(values: np.ndarray) -> np.ndarray:
    """The mean, ignoring missing values, over the three nodes of each of predict's steps."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # an all-missing step stays missing
        return np.nanmean(np.stack([values[:-3], values[1:-2], values[2:-1]]), axis=0)


def predict(
    pi: np.ndarray,
    land: np.ndarray,
    environment: dict[str, np.ndarray],
    file: str,
    landchange: str = 'next',
) -> tuple[np.ndarray, np.ndarray]:
    """The shipped coefficients' 12-hour wind change (kt) over each step of two records, for every
    starting node but the grid's last three, and whether each step used the water regression. `pi`
    and `land` are taken at the nodes, `file` is the tutorial normalization, and `landchange` is
    chaz's option. With 'next', a land step needs a position 6 hours after its end."""
    track = meanstd.observed()
    wind, change, speed = (
        track[name].values.astype(float) for name in ('StormMwspd', 'dVdt', 'trSpeed')
    )
    start = slice(None, -3)
    gap = window_mean(pi) - wind[start]
    shear = np.hypot(environment['UShearMean'], environment['VShearMean'])
    water = [
        wind[start],
        change[start],
        speed[start],
        gap,
        window_mean(shear),
        window_mean(environment['rhMean']),
        gap**2,
        gap**3,
        change[start] ** 2,
    ]
    land_end = (
        np.where(six_hours_after(2), land[3:], np.nan) if landchange == 'next' else land[2:-1]
    )
    predictors = {'w': np.stack(water), 'l': np.stack([*water, land_end - land[start]])}
    shipped, norm = refit.shipped(), normalization(file)
    predicted = {}
    for tag, values in predictors.items():
        mean_x, std_x, mean_y, std_y = norm[tag]
        params = shipped[tag]['params']
        standardized = (values - mean_x[1:, None, None]) / std_x[1:, None, None]
        predicted[tag] = (params[0] + np.tensordot(params[1:], standardized, 1)) * std_y + mean_y
    threshold = chaz.gv.landThreshold
    uses_water = (land[start] <= threshold) & (land[2:-1] <= threshold)
    return np.where(uses_water, predicted['w'], predicted['l']), uses_water


def observed_change() -> np.ndarray:
    """The observed 12-hour wind change (kt) over predict's steps."""
    wind = meanstd.observed()['StormMwspd'].values.astype(float)
    return wind[2:-1] - wind[:-3]


def in_years(years: tuple[int, int]) -> np.ndarray:
    """Which storms of the observed-track file formed in `years`."""
    storm_year = meanstd.observed()['StormYear'].values
    return (storm_year >= years[0]) & (storm_year <= years[1])


def by_track_set(
    realizations: pd.DataFrame, observed: pd.DataFrame, members: int = chaz.MEMBERS
) -> pd.DataFrame:
    """US Atlantic and Gulf landfalls a year at each of validate.THRESHOLDS, for each track set of
    a run with `members` intensity members per track, scaled to the observed North Atlantic storm
    count. `realizations` and `observed` are validate's counts, by year and realization and by
    year."""
    track_set = realizations.index.get_level_values('realization') // members
    total = realizations.groupby(track_set).sum()
    storms = observed['NA TS'].sum() / observed['members'].sum()
    return pd.DataFrame(
        {
            threshold: total[f'Atl+Gulf landfalls >= {threshold} kt'] / total['NA TS'] * storms
            for threshold in validate.THRESHOLDS
        }
    )
