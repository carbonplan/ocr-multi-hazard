"""Run the CHAZ model (genesis, tracks, intensity) on our forcing, one year at a time.

A port of the CHAZ downscaling tutorial notebook (github.com/cl3225/CHAZ,
Turtorial_chaz_downscaling_colab.ipynb, MIT). The model code is the notebook's, with these
changes:

  - numpy 2 spellings (np.float64, np.nan)
  - dask map_blocks with the synchronous scheduler became plain loops, which is what that
    scheduler ran
  - each track realization draws its own genesis seeds, as CHAZvBeta/CHAZ.py does; the notebook
    seeds once and reuses them. Each realization gets a fixed random seed, so runs repeat.
  - missing steering winds are filled from neighbouring cells, which the notebook computes and
    then discards, and a missing forcing file fails the run where the notebook ends the track

Each track file records what it was made from in its attributes (`provenance`).

Forcing comes from forcing.py or cmip.py (S3_ROOT/forcing/{source}/{year}/); the intensity regressions,
best-track predictors and land mask from the tutorial's Zenodo record (11631930, CC BY 4.0). The
seeding ratio follows CHAZvBeta's get_seeding_ratio: observed storms 1981-2005 over a survival
rate of 0.78, divided by the seeds our TCGI gives over those years. Storms that run past
31 December stop there, as in the notebook.

ERA5 runs with the shipped intensity regressions default to the settings of the sample those
regressions were fit on (`FIT_SETTINGS`, fit-match.ipynb); other runs default to the public code's.

Output goes to S3_ROOT/runs/{source}/{run}/{year}_r{NNN}.nc (`run_name`: the TCGI variant, plus
each setting that differs from the public code's), in the layout of the published ERA5 track files,
with each year's stage times in {year}_timing.csv.

    python -m ocr.risks.hurricane.chaz <command>

    run      one year locally, one process per track realization
    task     one year on a Coiled VM (year from $COILED_BATCH_TASK_INPUT), then push
    launch   one Coiled batch task per year (batch.py; needs a Coiled login)

Run in the `hurricane` pixi environment.
"""

from __future__ import annotations

import argparse
import calendar
import copy
import gc
import os
import random
import time
from bisect import bisect_left, bisect_right
from datetime import UTC, datetime, timedelta
from pathlib import Path

import netCDF4 as nc
import numpy as np
import numpy.ma as ma
import pandas as pd
import xarray as xr
from netCDF4 import date2num
from numpy import nanmean
from scipy import stats
from scipy.io import netcdf_file

from ocr.risks.hurricane import batch, store

ERA5 = 'era5'
REALIZATIONS = 10  # track realizations per year, as in the published ERA5 set
MEMBERS = 40  # intensity members per realization


def static(name: str) -> Path:
    return store.path(f'{store.TUTORIAL}/{name}')


def forcing(name: str, year: int, source: str | None = None) -> Path:
    return store.path(f'forcing/{source or gv.source}/{year}/{name}')


def normalization() -> Path:
    """The intensity predictors' normalization: the tutorial's for ERA5, else the model's."""
    return store.path(gv.meanstd) if gv.meanstd else static('coefficient_meanstd.nc')


def read_normalization(f: nc.Dataset) -> tuple[np.ndarray, ...]:
    """meanX_w, stdX_w, meanY_w, stdY_w and the same for land from a coefficient_meanstd.nc, or
    from observed_data.nc, which names them with an _obs suffix and keeps each Y in a length-1
    array."""
    suffix = '_obs' if 'meanX_w_obs' in f.variables else ''
    out = []
    for tag in ('w', 'l'):
        for name in ('meanX', 'stdX', 'meanY', 'stdY'):
            values = ma.getdata(f[f'{name}_{tag}{suffix}'][:])
            out.append(values.reshape(()) if name.endswith('Y') else values)
    return tuple(out)


def ratio_source(source: str) -> str:
    """Where the seeding ratio comes from: a model's historical run, for any of its experiments."""
    if source == ERA5:
        return ERA5
    return '/'.join([*source.split('/')[:-1], 'historical'])


def meanstd_for(
    source: str, normalization: str = 'model', intensity: str = 'tutorial', fit: str = '1981-2012'
) -> str | None:
    """Key of a source's predictor normalization; None means the tutorial's. 'model' is the
    tutorial's for ERA5 and the model's own for a model; for ERA5, 'port' is meanstd's port of
    getMeanStd, 'env' the tutorial's with the port's environment entries, and 'training' the
    tutorial's observed_data.nc, the normalization of the sample the shipped coefficients were
    fit on. The refit
    regressions (intensity 'refit') carry their own normalization, that of their fit years."""
    if intensity != 'tutorial':
        if source != ERA5 or normalization != 'model':
            raise ValueError(f'intensity={intensity} is only for ERA5 with its own normalization')
        from ocr.risks.hurricane import refit

        return refit.key(refit.name(fit), 'coefficient_meanstd.nc')
    if source == ERA5:
        return {
            'port': 'validation/meanstd/era5.nc',
            'env': 'validation/meanstd/era5_env.nc',
            'training': f'{store.TUTORIAL}/observed_data.nc',
        }.get(normalization)
    if normalization == 'tutorial':
        return None
    if normalization in ('port', 'env', 'training'):
        raise ValueError(f'normalization={normalization!r} is only defined for ERA5')
    _, model, member, _ = source.split('/')
    return f'forcing/cmip6/{model}/{member}/coefficient_meanstd.nc'


OFF_DIAGONAL = [1, 3, 4, 6, 7, 8]  # of A's 10 lower-triangle entries over (u250, v250, u850, v850)


def steering_factor(a: xr.DataArray) -> xr.DataArray:
    """A month of A (10, day, lat, lon) as gv.steering reads it."""
    if gv.steering == 'lower':
        return a
    if gv.steering != 'diagonal':
        raise ValueError(f'unknown steering {gv.steering!r}')
    a = a.copy()
    a[OFF_DIAGONAL] = 0.0
    return a


# the public CHAZ code's setting first; normalization: see meanstd_for
OPTIONS = {
    'steering': ('lower', 'diagonal'),
    'land': ('shared', 'separate', 'fine', 'half'),
    'landchange': ('next', 'step'),
    'pi': ('all', 'nonzero'),
    'normalization': ('model', 'tutorial', 'port', 'env', 'training'),
    'genesis': ('tcgi', 'calibrated'),
    'intensity': ('tutorial', 'refit', 'refit-pi', 'refit-basin'),
    'fit': ('1981-2012', '1981-1999'),
}


PUBLIC = {key: choices[0] for key, choices in OPTIONS.items()}

# the settings of the sample the shipped intensity regressions were fit on (fit-match.ipynb)
FIT_SETTINGS = {'land': 'half', 'landchange': 'step', 'pi': 'nonzero', 'normalization': 'training'}


def resolve(options: dict[str, str | None], source: str) -> dict[str, str]:
    """Every setting of a run on `source`: the chosen ones, and defaults for the rest. ERA5 runs
    with the shipped regressions default to FIT_SETTINGS, other runs to the public code's."""
    chosen = {key: value for key, value in options.items() if value is not None}
    unknown = sorted(set(chosen) - set(OPTIONS))
    if unknown:
        raise ValueError(f'unknown options {unknown}')
    settings = dict(PUBLIC)
    if source == ERA5 and chosen.get('intensity', PUBLIC['intensity']) == 'tutorial':
        settings.update(FIT_SETTINGS)
    settings.update(chosen)
    for key, value in settings.items():
        if value not in OPTIONS[key]:
            raise ValueError(f'{key}={value!r}; expected one of {OPTIONS[key]}')
    if source != ERA5 and (settings['pi'] == 'nonzero' or settings['land'] == 'half'):
        raise ValueError(
            "a climate model's normalization is built from PI averages that include zeros and the "
            '2-degree land mean; pi=nonzero and land=half need a normalization built to match'
        )
    return settings


def default_run(tcgi_name: str = 'TCGI_CRH_PI', source: str = ERA5) -> str:
    """Name of the run `chaz` makes on `source` with no options."""
    return run_name(tcgi_name, **resolve({}, source))


def run_name(tcgi_name: str, **options: str) -> str:
    """Directory of a run under RUNS: the TCGI variant, then each setting that differs from the
    public code's. A setting left out counts as the public code's, so pass a run's full settings
    (resolve)."""
    parts = [tcgi_name]
    for key, choices in OPTIONS.items():
        value = options.get(key, choices[0])
        if value not in choices:
            raise ValueError(f'{key}={value!r}; expected one of {choices}')
        if value != choices[0]:
            parts.append(f'{key}-{value}')
    return '-'.join(parts)


def get_landmask():
    f = netcdf_file(static('landmask.nc'), mmap=False)
    lon = f.variables['lon'][:]
    lat = f.variables['lat'][:]
    landmask = f.variables['landmask'][:, :]
    f.close()
    return lon, lat, landmask


class gv:
    Model = 'ERA5'
    ENS = 'r1i1p1f1'
    TCGIinput = 'TCGI_CRH_PI'  # or 'TCGI_SD_PI'
    CHAZ_Int_ENS = 40
    uBeta = -1.5
    vBeta = 2.0
    # steering noise: 'lower' reads A as the lower Cholesky factor the forcing files hold;
    # 'diagonal' zeroes its off-diagonal entries, as the tutorial notebook's transposed factor
    # does (the published ERA5 tracks are consistent with it; tracks notebook, section 3)
    steering = 'lower'
    # 'shared': get_predictors writes the 300 km land mean and then the centre cell into one array
    # that landmask and landmaskMean share, as the public code does, so the intensity model reads
    # the centre cell; 'separate' keeps the mean in its own array; 'fine' is 'shared' with the
    # centre value read at the storm's own position on the 1/12-degree mask instead of one sample
    # per 2-degree cell, so open water near a coast stays water; 'half' is 'separate' with the
    # mean taken over half-degree cells (half_degree_land), the closest of these to the land
    # values in the observed-track file the regressions were fit on
    land = 'shared'
    # where the land regression's land-change predictor ends: 'next' reads the node after the
    # 12-hour step's end, as the public code does; 'step' reads the step's end, as the
    # regressions were fit on
    landchange = 'next'
    # potential intensity (PI) averaged over the cells within 500 km of a storm: 'all' includes
    # the cells where PI is 0 (those the PI field's ocean mask excludes, and some ocean cells),
    # as the public code does; 'nonzero' leaves them out unless every cell is 0. Neither wraps
    # across 0 degrees longitude, as the public code doesn't
    pi = 'all'
    # land in the intensity model (ocean -1, land 0). With land 'shared' or 'fine',
    # get_predictors writes the mean over cells within landRadius km and then the
    # centre value into one array that bt.landmask and bt.landmaskMean share, as
    # upstream CHAZ does (CHAZvBeta/src/module_GenBamPred.py), so everything below
    # reads the centre value and landRadius and landSwitch have no effect. The
    # land regression applies when the value is above landThreshold at either
    # end of a step; its land-change predictor is scaled by landDelta.
    landRadius = 300.0
    landThreshold = -0.5
    landSwitch = 'mean'
    landDelta = 1.0
    survivalrate = 0.78
    obpath = 'bt_global_predictors.nc'
    source = 'era5'  # forcing/{source}/, runs/{source}/: 'era5' or 'cmip6/{model}/{member}/{exp}'
    meanstd = None  # key of the predictor normalization; None for the tutorial's
    normalization = 'model'  # see meanstd_for
    # 'calibrated' multiplies the genesis index by calibrate.py's regional map when seeding
    genesis = 'tcgi'
    # 'refit': refit.py's regressions, normalization and error pool; 'refit-pi' also splits the
    # error pool by ring PI (error_pool_pi); 'refit-basin' splits it by basin as well
    intensity = 'tutorial'
    fit = '1981-2012'  # years of the observed tracks the refit variants were fit on
    llon = llat = lldmask = ldmask = halfmask = None


def _load_landmask():
    if gv.ldmask is None:
        gv.llon, gv.llat, lldmask = get_landmask()
        gv.ldmask = lldmask[-12::-24, ::24]
        gv.lldmask = lldmask[::-1, :]
        gv.halfmask = half_degree_land(lldmask)


HALF_DEGREE_LAND_CELLS = 3


def half_degree_land(mask: np.ndarray) -> np.ndarray:
    """Land (0) and ocean (-1) on half-degree cells, rows south to north, from the 1/12-degree
    mask (rows north to south). A cell is land when at least HALF_DEGREE_LAND_CELLS of its 36
    mask cells are: of 1 to 4, the count whose 300 km mean is closest to the observed-track
    file's landmaskMean at its near-land positions of 1982-1998, the years of the fit."""
    cells = (mask[::-1] == 3).reshape(360, 6, 720, 6).sum(axis=(1, 3))
    return np.where(cells >= HALF_DEGREE_LAND_CELLS, 0.0, -1.0)


def half_degree_land_mean(lat: float, lon: float) -> float:
    """Mean of gv.halfmask over the cells centred within landRadius km of a point."""
    lats, lons = np.arange(-89.75, 90, 0.5), np.arange(0.25, 360, 0.5)
    rows = np.abs(lats - lat) <= gv.landRadius / 110
    row_lats = lats[rows][:, None]
    dlon = (lons - lon + 180) % 360 - 180
    dx = 2 * np.pi * 6371.0 * np.cos(row_lats / 180 * np.pi) / 360 * dlon
    return gv.halfmask[rows][np.hypot(dx, 110 * (row_lats - lat)) <= gv.landRadius].mean()


yearTC = None

# ---------------------------------------------------------------------------
# genesis


def TCgiSeeding(gxlon, gxlat, gi, climInitLon, climInitLat, climInitDate, ratio, iy):
    for im in range(12):
        xk, pk = np.arange(gi[im, :, :].size), gi[im, :, :].ravel()
        dummy = xk * pk
        xk, pk = xk[dummy == dummy], pk[dummy == dummy]
        custm = stats.rv_discrete(name='custm', values=(xk, pk / pk.sum()))
        r = custm.rvs(size=np.int_(np.rint(pk.sum() * ratio)))
        iix = gxlon.ravel()[r.ravel()]
        iiy = gxlat.ravel()[r.ravel()]
        iday = np.random.choice(
            np.arange(calendar.monthrange(iy, im + 1)[1]),
            size=np.int_(np.rint(pk.sum() * ratio)),
            replace=True,
        )
        if iday.size > 0:
            for id in range(iday.size):
                x1 = np.arange(iix[id] - 1, iix[id] + 1.01, 0.01)
                y1 = np.arange(iiy[id] - 1, iiy[id] + 1.01, 0.01)
                xx = np.random.choice(x1, 1)
                yy = np.random.choice(y1, 1)
                climInitDate.append(datetime(iy, im + 1, iday[id] + 1, 0, 0))
                climInitLon.append(xx)
                climInitLat.append(yy)
    return climInitLon, climInitLat, climInitDate


def genesis_multiplier(tcgi_name: str) -> np.ndarray | float:
    """calibrate.py's map on the TCGI grid when gv.genesis is 'calibrated', else 1."""
    if gv.genesis != 'calibrated':
        return 1.0
    from ocr.risks.hurricane import calibrate

    with xr.open_dataset(store.path(calibrate.key(tcgi_name))) as ds:
        return ds['multiplier'].values


def apply_options(options: dict[str, str]) -> None:
    """Set gv from a run's settings (resolve); a setting left out is the public code's."""
    for key, choices in OPTIONS.items():
        setattr(gv, key, options.get(key, choices[0]))
    if gv.intensity != 'tutorial' and gv.land != 'fine':
        raise ValueError(f'intensity={gv.intensity} was fit on the land values of land=fine')
    if gv.intensity != 'tutorial' and gv.landchange != OPTIONS['landchange'][0]:
        raise ValueError('a refit always ends the land change at the step; landchange has no use')
    if gv.intensity != 'tutorial' and gv.pi != OPTIONS['pi'][0]:
        raise ValueError(f'intensity={gv.intensity} was fit on PI averages that include zeros')
    if gv.intensity == 'tutorial' and gv.fit != OPTIONS['fit'][0]:
        raise ValueError('fit chooses the years of a refit; intensity=tutorial has none')


def intensity_file(name: str) -> Path:
    """result_w.nc, result_l.nc, or the error pool (bt_global_predictors.nc's errors, or the
    refit's errors.nc), for gv.intensity."""
    if gv.intensity == 'tutorial':
        return static(gv.obpath if name == 'errors.nc' else name)
    from ocr.risks.hurricane import refit

    return store.path(refit.key(refit.name(gv.fit), name))


def getSeeding(iy, ratio):
    climInitLon, climInitLat, climInitDate = [], [], []
    ds = xr.open_dataset(forcing(f'{gv.TCGIinput}_{iy:04d}.nc', iy))
    gi = ds.TCGI.values * genesis_multiplier(gv.TCGIinput)
    gxlon, gxlat = np.meshgrid(ds['lon'], ds['lat'])
    climInitLon, climInitLat, climInitDate = TCgiSeeding(
        gxlon, gxlat, gi, climInitLon, climInitLat, climInitDate, ratio, iy
    )
    return (
        np.array(climInitDate).ravel(),
        np.array(climInitLon).ravel(),
        np.array(climInitLat).ravel(),
    )


# ---------------------------------------------------------------------------
# tracks: beta-advection model


def func_first(x):
    return None if x.first_valid_index() is None else x.first_valid_index()


def func_last(x):
    return None if x.last_valid_index() is None else x.last_valid_index()


def removeland(iS):
    b = np.int_(iS.mean(keepdims=True))
    iT3 = -1
    if b < fstldmask.shape[1]:
        a = np.argwhere(fstldmask[:, b] == 3).ravel()
        if a.size:
            if a.size > 3:
                iT3 = a[0] + 2
                fstlon[iT3:, b] = np.nan
                fstlat[iT3:, b] = np.nan
    return iT3


def calF(nday):
    """Fourier series with random phases (Emanuel et al. 2006), hourly."""
    dt = 1.0 * 60 * 60
    T = np.float64(15)
    N = 15
    nt = np.arange(0, nday * 60 * 60 * 24, dt)
    F = np.zeros([nt.shape[0], 4])
    for iff in range(0, 4, 1):
        X = [random.uniform(0, 1) for iN in range(N)]
        for itt in range(nt.shape[0]):
            F[itt, iff] = np.sqrt(
                2.0 / np.sum([iN ** (-3.0) for iN in range(1, N + 1, 1)])
            ) * np.sum(
                [
                    (iN ** (-3.0 / 2.0)) * np.sin(2.0 * np.pi * (iN * itt / (24.0 * T) + X[iN - 1]))
                    for iN in range(1, N + 1, 1)
                ]
            )
    return F


def fillinNaN(var, neighbors):
    for ii in range(var.shape[0]):
        a = var[ii, :, :]
        while np.any(a.mask):
            a_copy = a.copy()
            for hor_shift, vert_shift in neighbors:
                if not np.any(a.mask):
                    break
                a_shifted = np.roll(
                    np.roll(a_copy, shift=hor_shift, axis=1), shift=vert_shift, axis=0
                )
                idx = a.mask & ~a_shifted.mask
                a[idx] = a_shifted[idx]
        var[ii, :, :] = a
    return var


def fill_missing(x: np.ndarray, neighbors) -> np.ndarray:
    """Non-finite cells of each (month, lat, lon) slice filled from their neighbours by
    fillinNaN."""
    missing = ~np.isfinite(x)
    if not missing.any():
        return x
    if missing.all(axis=(1, 2)).any():
        raise ValueError('a month of steering winds is missing everywhere')
    return fillinNaN(np.ma.masked_invalid(x), neighbors).filled(np.nan)


def date_interpolation(dateInput, fileInput):
    """Monthly fields interpolated linearly to the date; December holds."""
    if dateInput.day >= 15:
        if dateInput.month < 12:
            date0 = datetime(dateInput.year, dateInput.month, 15, 0, 0)
            date1 = datetime(dateInput.year, dateInput.month + 1, 15, 0, 0)
            dfdays = (dateInput - date0).days
            xp = [0, (date1 - date0).days]
            ratio = np.interp(dfdays, xp, [0, 1])
            fileOutput = (
                fileInput[dateInput.month - 1, :, :] * (1 - ratio)
                + fileInput[dateInput.month, :, :] * ratio
            )
        else:
            fileOutput = fileInput[dateInput.month - 1, :, :]
    else:
        if dateInput.month == 1:
            fileOutput = fileInput[dateInput.month - 1, :, :]
        else:
            date0 = datetime(dateInput.year, dateInput.month - 1, 15, 0, 0)
            date1 = datetime(dateInput.year, dateInput.month, 15, 0, 0)
            dfdays = (dateInput - date0).days
            xp = [0, (date1 - date0).days]
            ratio = np.interp(dfdays, xp, [0, 1])
            fileOutput = (
                fileInput[dateInput.month - 2, :, :] * (1 - ratio)
                + fileInput[dateInput.month - 1, :, :] * ratio
            )
    return fileOutput


def getTrackPrediction(u250, v250, u850, v850, dt, fstLon, fstLat, fstDate):
    earth_rate = 7.2921150e-5
    r0 = 6371000
    lat0 = np.arange(-90, 100, 10)
    phi0 = lat0 / 180.0 * np.pi
    beta0 = 2.0 * earth_rate * np.cos(phi0) / r0
    beta0 = beta0 / beta0[10]
    ratio = np.interp(fstLat, np.arange(-90, 100, 10), beta0)
    uBeta = gv.uBeta * ratio
    vBeta = gv.vBeta * ratio
    alpha = 0.8
    uTrack = alpha * u850 + (1.0 - alpha) * u250 + uBeta
    vTrack = alpha * v850 + (1.0 - alpha) * v250 + vBeta * np.sign(np.sin(fstLat * np.pi / 180.0))
    dx = uTrack * dt
    dy = vTrack * dt
    lon2, lat2 = getLonLatfromDistance(fstLon, fstLat, dx, dy)
    fstDate += timedelta(seconds=dt)
    return lon2, lat2, fstDate


def getLonLatfromDistance(lonInit, latInit, dx, dy):
    er = 6371000
    londis = 2 * np.pi * er * np.cos(latInit / 180 * np.pi) / 360.0
    lon2 = lonInit + dx / londis
    latdis = 2 * np.pi * er / 360.0
    lat2 = latInit + dy / latdis
    return lon2, lat2


def bam(iS):
    neighbors = (
        (0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, 1),
        (1, -1), (-1, -1), (0, 2), (0, -2), (2, 0), (-2, 0),
    )  # fmt: skip
    dt = 1.0 * 60 * 60
    T = np.float64(15)
    F = calF(15)
    nt = np.arange(0, T * 60 * 60 * 24, dt)
    b = np.int_(iS.mean(keepdims=True)[0])
    fstDate = climInitDate[b]
    fstLon = climInitLon[b]
    fstLat = climInitLat[b]
    fstlon[0, b] = fstLon
    fstlat[0, b] = fstLat
    fstldmask[0, b] = 0
    endhours = fstlon.shape[0] - 1
    endDate = climInitDate[b] + timedelta(hours=endhours)
    count, year0, month0, day0 = 1, 0, 0, 0

    dsA = xr.open_dataset(forcing(f'A_{fstDate.year:04d}{fstDate.month:02d}.nc', fstDate.year))
    A_matrix = steering_factor(dsA.variables['A'].load())
    dsA.close()
    month0 = fstDate.month

    while fstDate < endDate and fstDate.year == yearTC:
        if fstDate.year != year0:
            with xr.open_dataset(forcing(f'I_MLR_{fstDate.year:04d}.nc', fstDate.year)) as ds:
                u250m, u850m, v250m, v850m = (
                    fill_missing(ds[v].values, neighbors) for v in ('u250', 'u850', 'v250', 'v850')
                )
                xxlong, xxlat = np.meshgrid(ds['lon'].values, ds['lat'].values)
            year0 = fstDate.year
        if fstDate.day != day0:
            u250m2d = date_interpolation(fstDate, u250m)
            v250m2d = date_interpolation(fstDate, v250m)
            u850m2d = date_interpolation(fstDate, u850m)
            v850m2d = date_interpolation(fstDate, v850m)
            day0 = fstDate.day

        if fstDate.month != month0:
            dsA = xr.open_dataset(
                forcing(f'A_{fstDate.year:04d}{fstDate.month:02d}.nc', fstDate.year)
            )
            A_matrix = steering_factor(dsA.variables['A'].load())
            dsA.close()
            month0 = fstDate.month
        A = A_matrix[:, fstDate.day - 1, :, :]
        day0 = fstDate.day

        distance = np.sqrt((fstLon - xxlong) ** 2 + (fstLat - xxlat) ** 2)
        iy, ix = np.unravel_index(np.argmin(distance), distance.shape)
        iy1, ix1 = np.max([iy - 2, 0]), np.max([ix - 2, 0])
        iy2, ix2 = np.min([iy + 2, distance.shape[0]]), np.min([ix + 2, distance.shape[1]])

        iit = np.mod(count, nt.shape[0])
        box = (slice(iy1, iy2 + 1), slice(ix1, ix2 + 1))
        u250 = u250m2d[box] + A[0][box] * F[iit, 0]
        v250 = v250m2d[box] + A[1][box] * F[iit, 0] + A[2][box] * F[iit, 1]
        u850 = u850m2d[box] + A[3][box] * F[iit, 0] + A[4][box] * F[iit, 1] + A[5][box] * F[iit, 2]
        v850 = (
            v850m2d[box]
            + A[6][box] * F[iit, 0]
            + A[7][box] * F[iit, 1]
            + A[8][box] * F[iit, 2]
            + A[9][box] * F[iit, 3]
        )
        u250 = np.nanmean(u250)
        u850 = np.nanmean(u850)
        v250 = np.nanmean(v250)
        v850 = np.nanmean(v850)

        fstLon, fstLat, fstDate = getTrackPrediction(
            u250, v250, u850, v850, dt, fstLon, fstLat, fstDate
        )
        if (fstLon < 0.0) or (fstLon > 360) or (fstLat < -60) or (fstLat > 60):
            break
        fstlon[count, b] = fstLon
        fstlat[count, b] = fstLat
        fstldmask[count, b] = np.rint(np.nanmean(gv.ldmask[iy1 : iy2 + 1, ix1 : ix2 + 1]))
        count += 1
    return b


def getBam(cDate, cLon, cLat):
    global climInitDate, climInitLon, climInitLat, fstlon, fstlat, fstldmask
    climInitDate, climInitLon, climInitLat = cDate, cLon, cLat
    nnt = np.int_(31)  # longest track, days
    nS = climInitLon.shape[0]
    fstlon = np.zeros([nnt * 24 + 1, nS]) * np.nan
    fstlat = np.zeros([nnt * 24 + 1, nS]) * np.nan
    fstldmask = np.zeros(fstlat.shape)
    niS = np.arange(0, nS, 1).astype(dtype=np.int32)
    for iS in niS:
        bam(np.array([iS], dtype=np.int32))
    fstlon = fstlon[::6, :]
    fstlat = fstlat[::6, :]
    fstldmask = fstldmask[::6, :]
    for iS in niS:
        removeland(np.array([iS], dtype=np.int32))
    fsttime = np.empty(fstlon.shape, dtype=object)
    fsttime[0, :] = climInitDate
    dummy = pd.DataFrame(fstlon)
    iT1 = np.int16(dummy.apply(func_first, axis=0)) + 1
    iT2 = np.int16(dummy.apply(func_last, axis=0))
    for iS in niS:
        fsttime[iT1[iS] : iT2[iS] + 1, iS] = [
            climInitDate[iS] + timedelta(hours=6 * iit) for iit in range(iT1[iS], iT2[iS] + 1, 1)
        ]
    return {'lon': fstlon, 'lat': fstlat, 'Time': fsttime, 'ldmask': fstldmask}


# ---------------------------------------------------------------------------
# predictors along the tracks


class fst2bt:
    """Track dictionary to the best-track layout the intensity model reads."""

    def __init__(self, data):
        nan = np.float64('nan')
        self.StormId = np.arange(0, data['lon'].shape[1], 1)
        self.StormYear = []
        self.StormInitMonth = []
        for iS in self.StormId:
            if data['Time'][0, iS] is not None:
                self.StormYear.append(data['Time'][0, iS].year)
                self.StormInitMonth.append(data['Time'][0, iS].month)
            else:
                self.StormYear.append(1800)
                self.StormInitMonth.append(1)
        self.StormYear = np.array(self.StormYear)
        self.StormInitMonth = np.array(self.StormInitMonth)
        for iS in range(data['Time'].shape[1]):
            data['Time'][:, iS] = np.array(
                [datetime(1800, 1, 1, 0) if v is None else v for v in data['Time'][:, iS]]
            )
        data['Time'][data['lon'] != data['lon']] = datetime(1800, 1, 1, 0)
        data['lon'][data['Time'] == datetime(1800, 1, 1, 0)] = nan
        self.StormLon = data['lon']
        self.StormLat = data['lat']
        self.Time = data['Time']
        shape = data['lon'].shape
        for name in (
            'PIwspd', 'PIslp', 'PIwspdMean', 'dPIwspd', 'PIslpMean', 'UShearMean', 'UShear',
            'VShearMean', 'VShear', 'div200Mean', 'div200', 'T200Mean', 'T200',
            'rh500_300Mean', 'rh500_300', 'rhMean', 'rh', 'T100Mean', 'T100',
            'dThetaEMean', 'dThetaE', 'dThetaEs', 'dThetaEsMean',
        ):  # fmt: skip
            setattr(self, name, np.empty(shape, dtype=float) * nan)
        self.landmask = data['ldmask']
        shared = gv.land in ('shared', 'fine')
        self.landmaskMean = data['ldmask'] if shared else data['ldmask'].copy()
        self.trSpeed = np.zeros(shape) * nan
        self.trDir = np.zeros(shape) * nan
        self.dVdt = np.zeros(shape)


def getSpeedDir(iiS):
    iS = np.int_(iiS.mean(keepdims=True)[0])
    if (bt.StormLat[:, iS] == bt.StormLat[:, iS]).any():
        it1 = np.argwhere(bt.StormLat[:, iS] == bt.StormLat[:, iS])[0, 0]
        it2 = np.argwhere(bt.StormLat[:, iS] == bt.StormLat[:, iS])[-1, 0]
        if it2 - it1 >= 2:
            bt.trDir[it1:it2, iS], bt.trSpeed[it1:it2, iS] = getStormTranslation(
                bt.StormLon[it1:it2, iS], bt.StormLat[it1:it2, iS], bt.Time[it1:it2, iS]
            )
    return iS


def getStormTranslation(lon, lat, time):
    er = 6371.0
    timeInt, lonInt, latInt = [], [], []
    for iN in range(time.shape[0] - 1):
        timeInt.append(time[iN])
        lonInt.append(lon[iN])
        latInt.append(lat[iN])
        delt = 6
        inv = 1.0 / np.float64(delt)
        for iM in range(1, delt, 1):
            timeInt.append(time[iN] + timedelta(hours=iM))
            lonInt.append((1.0 - iM * inv) * lon[iN] + iM * inv * lon[iN + 1])
            latInt.append((1.0 - iM * inv) * lat[iN] + iM * inv * lat[iN + 1])
    speed = np.zeros(lon.shape[0], dtype=float) + float('nan')
    sdir = np.zeros(lon.shape[0], dtype=float) + float('nan')
    count = 0
    for it in time:
        nup = argminDatetime(it + timedelta(hours=3), timeInt)
        ndn = argminDatetime(it - timedelta(hours=3), timeInt)
        londis = 2 * np.pi * er * np.cos(latInt[nup] / 180 * np.pi) / 360
        dlon = lonInt[nup] - lonInt[ndn]
        dlat = latInt[nup] - latInt[ndn]
        dx = londis * (lonInt[nup] - lonInt[ndn])
        dy = 110 * (latInt[nup] - latInt[ndn])
        distance = np.sqrt(dx * dx + dy * dy)
        sdir[count] = np.arctan2(dlat, dlon)
        speed[count] = distance * 1000.0 / (nup - ndn + 1) / 60 / 60
        count += 1
    return sdir, speed


def argminDatetime(time0, time):
    time = np.array(time)
    n0 = 0
    delt = np.abs(time[-1] - time[0])
    for n in range(time.size):
        if np.abs(time0 - time[n]) < delt:
            delt = np.abs(time0 - time[n])
            n0 = n
    return n0


def pi_mean(cells: np.ndarray) -> float:
    """The PI of the cells around a storm, averaged as gv.pi says."""
    if gv.pi == 'nonzero' and (cells != 0).any():
        cells = cells[cells != 0]
    return np.mean(cells)


def get_predictors(iiS):
    iS = np.int_(iiS.mean(keepdims=True)[0])
    if bt.StormYear[iS] == yearTC:
        ds = xr.open_dataset(forcing(f'I_MLR_{bt.StormYear[iS]:04d}.nc', bt.StormYear[iS]))
        xlong = ds['lon'].values
        xlat = ds['lat'].values
        PIVmax = ds['PI'].values * 1.94384449  # m/s -> kt
        u = ds['u250'].values - ds['u850'].values
        v = ds['v250'].values - ds['v850'].values
        meanrh = ds['hur'].values
        xxlong, xxlat = np.meshgrid(xlong, xlat)
        ds.close()
        for it in range(0, bt.StormLon[:, iS].shape[0], 1):
            if bt.Time[it, iS] != datetime(1800, 1, 1, 0):
                er = 6371.0
                londis = 2 * np.pi * er * np.cos(xxlat / 180 * np.pi) / 360
                dx = londis * (xxlong - bt.StormLon[it, iS])
                dy = 110 * (xxlat - bt.StormLat[it, iS])
                distance = np.sqrt(dx * dx + dy * dy)
                (j0, i0) = np.unravel_index(np.argmin(distance), distance.shape)

                var, radius1, radius2 = date_interpolation(bt.Time[it, iS], PIVmax), 0, 500
                ring = (distance <= radius2) & (distance >= radius1) & (var == var)
                bt.PIwspdMean[it, iS] = pi_mean(var[ring])
                bt.PIwspd[it, iS] = var[j0, i0]

                var, radius1, radius2 = date_interpolation(bt.Time[it, iS], u), 200, 800
                ring = (distance <= radius2) & (distance >= radius1) & (var == var)
                bt.UShearMean[it, iS] = np.mean(var[ring])
                bt.UShear[it, iS] = var[j0, i0]

                var, radius1, radius2 = date_interpolation(bt.Time[it, iS], v), 200, 800
                ring = (distance <= radius2) & (distance >= radius1) & (var == var)
                bt.VShearMean[it, iS] = np.mean(var[ring])
                bt.VShear[it, iS] = var[j0, i0]

                var, radius1, radius2 = date_interpolation(bt.Time[it, iS], meanrh), 200, 800
                ring = (distance <= radius2) & (distance >= radius1) & (var == var)
                bt.rhMean[it, iS] = np.mean(var[ring])
                bt.rh[it, iS] = var[j0, i0]

                var, radius1, radius2 = copy.copy(gv.ldmask), 0, gv.landRadius
                var[var == 0] = -1.0
                var[var == 3] = 0.0
                ring = (distance <= radius2) & (distance >= radius1) & (var == var)
                bt.landmaskMean[it, iS] = np.mean(var[ring])
                bt.landmask[it, iS] = var[j0, i0]
                if gv.land == 'fine':
                    bt.landmask[it, iS] = fine_land(bt.StormLat[it, iS], bt.StormLon[it, iS])
                elif gv.land == 'half':
                    bt.landmaskMean[it, iS] = half_degree_land_mean(
                        bt.StormLat[it, iS], bt.StormLon[it, iS]
                    )
    return iS


def fine_land(lat: float, lon: float) -> float:
    """Land at a point on the 1/12-degree mask: -1 ocean, 0 land. gv.lldmask's rows run south to
    north (the file's run north to south)."""
    n_lat, n_lon = gv.lldmask.shape
    row = n_lat - 1 - int(np.floor((90.0 - lat) * 12))
    col = int(np.floor((lon % 360) * 12)) % n_lon
    return 0.0 if gv.lldmask[min(max(row, 0), n_lat - 1), col] == 3 else -1.0


def calPredictors(fst):
    global bt
    bt = fst2bt(fst)
    nS = fst['lon'].shape[1]
    for iS in range(nS):
        getSpeedDir(np.array([iS], dtype=np.int32))
    gc.collect()
    for iS in range(nS):
        get_predictors(np.array([iS], dtype=np.int32))
    gc.collect()


# ---------------------------------------------------------------------------
# intensity: deterministic and stochastic autoregressive model


def get_E1(bt):
    NS = np.argwhere((bt['StormYear'][:] >= 1981) & (bt['StormYear'][:] <= 2012))[:, 0]
    data = bt['errors'][:, NS]
    data2 = bt['StormMwspd'][:, NS]
    E1 = E0 = v0E = None
    for it in range(0, data.shape[1], 1):
        data1 = data[:, it]
        data4 = data2[:, it]
        data4 = data4[data1 == data1]
        data1 = data1[data1 == data1]
        if E1 is None:
            E1 = data1[0 : data1.shape[0]]
            E0 = data1[0 : data1.shape[0]]
            v0E = data4[0 : data4.shape[0]]
        else:
            E1 = np.hstack([E1, data1[0 : data1.shape[0]]])
            E0 = np.hstack([E0, data1[0 : data1.shape[0]]])
            v0E = np.hstack([v0E, data4[0 : data4.shape[0]]])
    E2 = E0 * E1 * v0E
    E0 = E0[E2 == E2]
    E1 = E1[E2 == E2]
    v0E = v0E[E2 == E2]
    return E0, v0E, wind_bins(v0E)


def wind_bins(v0E):
    """findError's 10 kt bin edges of starting wind, the end bins holding at least 50 errors."""
    c1 = v0E.min()
    c2 = v0E.max()
    for iC in np.arange(v0E.min(), v0E.max(), 10):
        if v0E[v0E < iC].shape[0] > 50:
            c1 = iC
            break
    for iC in np.arange(v0E.max(), v0E.min(), -10):
        if v0E[v0E > iC].shape[0] > 50:
            c2 = iC
            break
    return np.arange(c1, c2 + 10, 10)


PI_BINS = 3
PI_BIN_MIN = 150


BASINS = ('NA', 'EP', 'WP', 'NI', 'SH')
BASIN_MIN = 500


def basin(lat, lon) -> np.ndarray:
    """Index into BASINS of each position, -1 where it is missing. The North Atlantic is the
    Atlantic side of the Central American divide, 100W to 30E; the North Indian Ocean 30-100E,
    the western Pacific 100-180E, the eastern Pacific the rest of the Northern Hemisphere."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float) % 360
    w = (lon + 180) % 360 - 180
    pacific = ((w < -84) & (lat < 9)) | ((w < -90) & (lat < 15)) | ((w < -98) & (lat < 18))
    out = np.full(lat.shape, -1)
    north = np.isfinite(lat) & np.isfinite(lon) & (lat >= 0)
    out[north] = 1
    out[north & (w >= -100) & (w < 30) & ~pacific] = 0
    out[north & (lon >= 30) & (lon < 100)] = 3
    out[north & (lon >= 100) & (lon < 180)] = 2
    out[np.isfinite(lat) & np.isfinite(lon) & (lat < 0)] = 4
    return out


def _pi_pool(er, vr, pr):
    """(cat1, per wind bin (PI edges, cells, whole bin)) for one pool of errors."""
    cat1 = wind_bins(vr)
    k = wind_bin(vr, cat1)
    pools = []
    for j in range(len(cat1)):
        ej, pj = er[k == j], pr[k == j]
        edges = (
            np.unique(np.quantile(pj, np.arange(1, PI_BINS) / PI_BINS))
            if ej.size >= PI_BIN_MIN
            else np.array([])
        )
        cell = np.searchsorted(edges, pj, side='right')
        pools.append((edges, [ej[cell == i] for i in range(len(edges) + 1)], ej))
    filled = [j for j, pool in enumerate(pools) if pool[2].size]
    return cat1, [pools[min(filled, key=lambda i: abs(i - j))] for j in range(len(pools))]


def error_pool_pi(f, basins=None):
    """intensity 'refit-pi': separate error pools for water and land steps (refit's errors.nc
    'water'). A step draws from errors of steps of its regime that start in its wind bin and the
    same tercile of ring PI over the step (PIstep). Wind bins: below cat1[1],
    [cat1[j], cat1[j + 1]), and at or above cat1[-1]; a bin with fewer than PI_BIN_MIN errors is
    not split, repeated terciles merge, a draw from an empty cell takes the whole wind bin, and an
    empty wind bin takes the nearest populated one (the lower on a tie). Returns {True: water
    pool, False: land pool}, each (cat1, per-bin (PI edges, cells, whole bin)).

    With `basins` (basin() of each step's first node, on errors.nc's grid), for 'refit-basin',
    it also holds a pool per (basin, regime) with at least BASIN_MIN errors whose winds give
    wind_bins at least one bin."""
    NS = np.argwhere((f['StormYear'][:] >= 1981) & (f['StormYear'][:] <= 2012))[:, 0]
    keys = ('errors', 'StormMwspd', 'PIstep', 'water')
    e, v, pi, water = (ma.getdata(f[k][:])[:, NS].ravel() for k in keys)
    ok = np.isfinite(e) & np.isfinite(v) & np.isfinite(pi) & np.isfinite(water)
    out = {}
    for regime in (True, False):
        sel = ok & ((water == 1) == regime)
        if not sel.any():
            raise ValueError(f'no {"water" if regime else "land"} errors in the error pool')
        out[regime] = _pi_pool(e[sel], v[sel], pi[sel])
        if basins is None:
            continue
        b = np.asarray(basins)[:, NS].ravel()
        for i in range(len(BASINS)):
            here = sel & (b == i)
            if here.sum() >= BASIN_MIN:
                cat1, pools = _pi_pool(e[here], v[here], pi[here])
                if pools:
                    out[(i, regime)] = (cat1, pools)
    return out


def wind_bin(v, cat1):
    return np.clip(np.searchsorted(cat1, v, side='right') - 1, 0, len(cat1) - 1)


def find_error_pi(v0, pi, water: bool, basin_index=None):
    """findError for 'refit-pi', and for 'refit-basin' with the step's basin (the regime's
    pool where its basin has none); v0 and pi may be one-element arrays, as get_stochastic has
    them."""
    v0, pi = np.asarray(v0, dtype=float).item(), np.asarray(pi, dtype=float).item()
    if v0 != v0:
        return 0
    key = water if basin_index is None else (int(basin_index), water)
    cat1, pools = pool_pi.get(key, pool_pi[water])
    edges, cells, everything = pools[int(wind_bin(v0, cat1))]
    pool = everything if pi != pi else cells[int(np.searchsorted(edges, pi, side='right'))]
    return random.choice(pool if len(pool) else everything)


def findError(errort, v0E, v0, cat1):
    if v0 == v0:
        if v0 <= cat1.min():
            j0 = 0
            error1 = errort[v0E < cat1[j0 + 1]]
        elif v0 >= cat1.max():
            j0 = len(cat1) - 1
            error1 = errort[v0E >= cat1[j0]]
        else:
            [j0, j1] = find_range(cat1, v0)
            error1 = errort[((v0E >= cat1[j0]) & (v0E < cat1[j0 + 1]))]
        error = random.choice(error1)
    else:
        error = 0
    return error


def find_range(array, a):
    if (np.diff(array) < 0).any():
        start = bisect_right(array[::-1], a)
        end = array.shape[0] - start
        start = end
    else:
        start = bisect_right(array, a)
        end = bisect_left(array, a)
    return (start - 1, end)


def getPrediction_v0input_result(
    bt, meanX, meanY, stdX, stdY, it, index, fstperiod, result, predictors, TimeDepends, v0, dvdt
):
    v1 = [v0]
    h1 = [bt.Time[it, index]]
    for ih in fstperiod:
        h1.append(bt.Time[it, index] + timedelta(hours=ih))
        lT = int(ih / 6)
        dy = result[0]
        count2 = 0
        for var in predictors:
            if var in 'SHRD':
                rvar = nanmean(
                    np.sqrt(
                        bt.UShearMean[it : it + lT + 1, index] ** 2
                        + bt.VShearMean[it : it + lT + 1, index] ** 2
                    )
                )
            elif var in 'dPIwspd':
                rvar = nanmean(bt.PIwspdMean[it : it + lT + 1, index]) - v0
            elif var in TimeDepends:
                rvar = nanmean(getattr(bt, var)[it : it + lT + 1, index])
            elif var in 'StormMwspd':
                rvar = v0
            elif var in 'dVdt':
                rvar = dvdt
            elif var in 'landmaskMean':
                # the refits were fit on the change over the step itself
                past_end = gv.intensity == 'tutorial' and gv.landchange == 'next'
                end = it + lT + past_end
                rvar = gv.landDelta * (getattr(bt, var)[end, index] - getattr(bt, var)[it, index])
            elif var in 'StormMwspd2':
                rvar = (getattr(bt, 'StormMwspd')[it, index]) ** 2
            elif var in 'StormMwspd3':
                rvar = (getattr(bt, 'StormMwspd')[it, index]) ** 3
            elif var in 'MPI':
                rvar = nanmean(bt.PIwspdMean[it : it + lT + 1, index])
            elif var in 'MPI2':
                rvar = nanmean(bt.PIwspdMean[it : it + lT + 1, index]) ** 2
            elif var in 'dPIwspd2':
                rvar = (nanmean(bt.PIwspdMean[it : it + lT + 1, index]) - v0) ** 2
            elif var in 'dPIwspd3':
                rvar = (nanmean(bt.PIwspdMean[it : it + lT + 1, index]) - v0) ** 3
            elif 'dVdt2' in var:
                rvar = dvdt**2
            elif 'dVdt3' in var:
                rvar = dvdt**3
            else:
                rvar = getattr(bt, var)[it, index]
            rvar = (rvar - meanX[count2 + 1]) / stdX[count2 + 1]
            dy = dy + rvar * result[count2 + 1]
            count2 = count2 + 1
        dy = (dy * stdY) + meanY
        v1.append(v0 + dy)
    return h1, v1


PREDICTORS_W = [
    'StormMwspd',
    'dVdt',
    'trSpeed',
    'dPIwspd',
    'SHRD',
    'rhMean',
    'dPIwspd2',
    'dPIwspd3',
    'dVdt2',
]
PREDICTORS_L = PREDICTORS_W + ['landmaskMean']
TIME_DEPENDS = ['dThetaEsMean', 'T200Mean', 'rhMean', 'rh500_300Mean', 'div200Mean']


def _regression(it, lT, iS):
    mask = bt.landmask if gv.landSwitch == 'center' else bt.landmaskMean
    if (mask[it + lT, iS] <= gv.landThreshold) & (mask[it, iS] <= gv.landThreshold):
        return PREDICTORS_W, result_w, meanX_w, meanY_w, stdX_w, stdY_w
    return PREDICTORS_L, result_l, meanX_l, meanY_l, stdX_l, stdY_l


def get_stochastic(iiS):
    iS = np.int_(iiS.mean(keepdims=True))
    dummy = bt.StormLon[:, iS][bt.StormLon[:, iS] == bt.StormLon[:, iS]]
    if (dummy.any()) and (np.abs(bt.StormLat[0, iS]) >= 5.0):
        it1 = 0
        it2 = np.min(
            [np.argwhere(bt.StormLon[:, iS] == dummy[-1])[-1, 0], bt.StormLon.shape[0] - 5]
        )
        if (
            (bt.StormLat[0, iS] >= 0)
            and (bt.StormLon[0, iS] >= 120)
            and (bt.StormLon[0, iS] <= 180)
        ):
            bt.stochastic[0, iS, iNN] = np.max([20, random.choice(intV[intV == intV])])  # kt
        else:
            bt.stochastic[0, iS, iNN] = np.max([25, random.choice(intV[intV == intV])])  # kt
        ih = 12
        lT = np.int_(ih / 6)
        v0 = bt.stochastic[0, iS, iNN]
        dvdt = 0.0
        for it in range(it1, it2 + 2, 2):
            if (
                (it + lT < bt.StormLon.shape[0])
                and (bt.StormLon[it, iS] == bt.StormLon[it, iS])
                and (bt.landmaskMean[it, iS] == bt.landmaskMean[it, iS])
                and (bt.landmaskMean[it + lT, iS] == bt.landmaskMean[it + lT, iS])
                and not np.isnan(v0)
            ):
                predictors, result, meanX, meanY, stdX, stdY = _regression(it, lT, iS)
                h1, v1 = getPrediction_v0input_result(
                    bt,
                    meanX,
                    meanY,
                    stdX,
                    stdY,
                    it,
                    iS,
                    [ih],
                    result,
                    predictors,
                    TIME_DEPENDS,
                    v0,
                    dvdt,
                )
                if gv.intensity in ('refit-pi', 'refit-basin'):
                    error = find_error_pi(
                        v0,
                        nanmean(bt.PIwspdMean[it : it + lT + 1, iS]),
                        predictors is PREDICTORS_W,
                        basin(bt.StormLat[it, iS], bt.StormLon[it, iS]).item()
                        if gv.intensity == 'refit-basin'
                        else None,
                    )
                else:
                    error = findError(E0, v0E, v0, cat1)
                bt.error[it, iS, iNN] = error
                v1 = v1[1] - error
                if v1 < 10:
                    break
                bt.stochastic[it + lT, iS, iNN] = v1
                if (
                    (bt.stochastic[it1 : it + lT : lT, iS, iNN].max() > 35)
                    and (bt.stochastic[it, iS, iNN] <= 35)
                    and (bt.stochastic[it - lT, iS, iNN] <= 35)
                ):
                    break
                dvdt = v1 - v0
                v0 = v1
        for iit in range(it1 + 1, np.min([it2 + 1, bt.StormLon.shape[0] - 2]), 2):
            a = bt.stochastic[iit - 1, iS, iNN] * bt.stochastic[iit + 1, iS, iNN]
            if a == a:
                bt.stochastic[iit, iS, iNN] = 0.5 * (
                    bt.stochastic[iit - 1, iS, iNN] + bt.stochastic[iit + 1, iS, iNN]
                )
    return iS


def calIntensity(n_members: int):
    """Stochastic intensity members along the tracks in the global `bt`. The
    notebook's deterministic pass fills `determin`, which nothing downstream
    reads, so it is skipped."""
    global result_w, meanY_w, stdX_w, meanX_w, stdY_w
    global result_l, meanY_l, stdX_l, meanX_l, stdY_l
    global E0, v0E, cat1, intV, iNN, pool_pi

    bt2 = nc.Dataset(static(gv.obpath), 'r')
    with nc.Dataset(intensity_file('result_w.nc'), 'r') as f:
        result_w = ma.getdata(f['params'][:])
    with nc.Dataset(intensity_file('result_l.nc'), 'r') as f:
        result_l = ma.getdata(f['params'][:])
    # a refit's seeded storms start from the observed first winds of its own fit years
    y0, y1 = (1981, 2012) if gv.intensity == 'tutorial' else map(int, gv.fit.split('-'))
    NS = np.argwhere((bt2['StormYear'][:] >= y0) & (bt2['StormYear'][:] <= y1))[:, 0]
    intV = bt2['StormMwspd'][:][0, NS]
    basins = (
        basin(*(ma.filled(bt2[k][:].astype(float), np.nan) for k in ('StormLat', 'StormLon')))
        if gv.intensity == 'refit-basin'
        else None
    )
    bt2.close()
    with nc.Dataset(intensity_file('errors.nc'), 'r') as f:
        E0, v0E, cat1 = get_E1(f)
        pool_pi = error_pool_pi(f, basins) if gv.intensity in ('refit-pi', 'refit-basin') else None

    with nc.Dataset(normalization(), 'r') as f:
        meanX_w, stdX_w, meanY_w, stdY_w, meanX_l, stdX_l, meanY_l, stdY_l = read_normalization(f)

    shape = bt.StormLon.shape
    bt.stochastic = np.zeros([shape[0], shape[1], n_members]) * np.nan
    bt.error = np.zeros([shape[0], shape[1], n_members]) * np.nan
    for iNN in range(n_members):
        for iS in range(shape[1]):
            get_stochastic(np.array([iS], dtype=np.int32))
        gc.collect()
    return bt


# ---------------------------------------------------------------------------
# clean-up and output, as in the notebook


def getbasinMap():
    xbin, ybin = np.arange(0, 365, 5), np.arange(-90, 95, 5)
    xcenter = 0.5 * (xbin[0:-1] + xbin[1:])
    ycenter = 0.5 * (ybin[0:-1] + ybin[1:])
    basinMap = np.zeros([xcenter.shape[0], ycenter.shape[0]])
    lonc, latc = np.meshgrid(xcenter, ycenter)
    regions = [
        (1, (lonc >= 235) & (latc >= 0) & (latc <= 45)),
        (2, (lonc >= 180) & (lonc < 235) & (latc >= 0) & (latc <= 45)),
        (3, (lonc >= 100) & (lonc < 180) & (latc >= 0) & (latc <= 45)),
        (4, (lonc < 100) & (latc >= 0) & (latc <= 45)),
        (5, (lonc < 90) & (latc < 0) & (latc >= -45)),
        (6, (lonc >= 90) & (lonc < 160) & (latc < 0) & (latc >= -45)),
        (7, (lonc >= 160) & (lonc < 240) & (latc < 0) & (latc >= -45)),
    ]
    for code, m in regions:
        n = np.argwhere(m)
        basinMap[n[:, 1], n[:, 0]] = code
    a = np.arange(xcenter.shape[0] * ycenter.shape[0]).reshape(xcenter.shape[0], ycenter.shape[0])
    # cells of the notebook's hand-drawn East Pacific / Atlantic boundary
    ep_cells = [
        1710, 1711, 1712, 1713, 1714, 1715, 1716, 1717, 1718, 1719, 1746, 1747, 1748, 1749,
        1750, 1751, 1752, 1753, 1754, 1755, 1782, 1783, 1784, 1785, 1786, 1787, 1818, 1819,
        1820, 1821, 1822, 1823, 1854, 1855, 1856, 1857, 1890, 1891, 1892, 1893, 1926, 1927,
        1928, 1962, 1963, 1964, 1998, 1999,
    ]  # fmt: skip
    basinMap[np.isin(a, ep_cells)] = 2
    return xbin, ybin, basinMap


BASIN_NAMES = {0: 'none', 1: 'NA', 2: 'EP', 3: 'WP', 4: 'NI', 5: 'SI', 6: 'AU', 7: 'SP'}


def defineBasin(lon0_obs, lat0_obs, basinlon, basinlat, basinMap):
    basin = np.zeros(lon0_obs.shape)
    lat0_obs = np.clip(lat0_obs, -89.9, 89.9)
    notNaN_arg = np.where(~np.isnan(lon0_obs * lat0_obs))
    x = np.floor(lon0_obs[notNaN_arg] / np.diff(basinlon)[0])
    y = np.floor((lat0_obs[notNaN_arg] - basinlat[0]) / np.diff(basinlat)[0])
    x[x == basinMap.shape[0]] = basinMap.shape[0] - 1
    y[y == basinMap.shape[1]] = basinMap.shape[1] - 1
    basin[notNaN_arg] = basinMap[np.int_(x), np.int_(y)]
    return basin


def to_dataset(bt1) -> xr.Dataset:
    nan = np.float64('nan')
    xbin, ybin, basinMap = getbasinMap()
    basin = defineBasin(bt1.StormLon[0, :], bt1.StormLat[0, :], xbin, ybin, basinMap)

    # storms that never developed
    bt1.stochastic[bt1.stochastic == 0] = nan
    max5 = np.nanmax(bt1.stochastic[0:21, :, :], axis=0)
    bt1.stochastic[:, *np.nonzero(max5 < 35)] = nan
    # storms that became unstable
    maxall = np.nanmax(bt1.stochastic, axis=0)
    bt1.over_300 = int((maxall > 300).sum())
    bt1.stochastic[:, *np.nonzero(maxall > 300)] = nan
    # storms seeded within 2 degrees of the equator, or outside every basin
    iS1 = np.argwhere(np.abs(bt1.StormLat[0, :]) < 2)[:, 0]
    bt1.stochastic[:, iS1, :] = nan
    bt1.StormLon[0, iS1] = nan
    bt1.StormLon[0, np.argwhere(basin == 0)] = nan
    # storms with no intensity record
    maxall = np.nanmax(bt1.stochastic, axis=0)
    bt1.stochastic[:, *np.nonzero(maxall <= 0)] = nan
    arg = np.argwhere(bt1.StormLon[0, :] == bt1.StormLon[0, :])[:, 0]

    newwspd = bt1.stochastic[:, arg]
    newdatenum = bt1.Time[:, arg]
    dims2 = ['lifelength', 'stormID']
    ds = xr.Dataset(
        {
            'longitude': (dims2, bt1.StormLon[:, arg], {'units': 'degrees east'}),
            'latitude': (dims2, bt1.StormLat[:, arg], {'units': 'degrees north'}),
            'Mwspd': (['ensembleNum', *dims2], np.rollaxis(newwspd, 2, 0), {'units': 'kt'}),
            'year': (['stormID'], bt1.StormYear[arg], {'units': 'year'}),
            'time': (
                dims2,
                date2num(newdatenum, units='days since 1950-01-01 00:00', calendar='standard'),
                {'units': 'days since 1950-01-01 00:00'},
            ),
        }
    )
    return ds


# ---------------------------------------------------------------------------
# driver


def run_one(task):
    """One track realization with its intensity members; returns stage times."""
    global yearTC
    year, ichaz, ratio, n_members, tcgi_name, options, source = task
    settings = resolve(options, source)
    gv.source = source
    gv.meanstd = meanstd_for(
        source, settings['normalization'], settings['intensity'], settings['fit']
    )
    out = run_dir(run_name(tcgi_name, **settings)) / f'{year}_r{ichaz:03d}.nc'
    if out.exists():
        return None
    yearTC = year
    gv.TCGIinput = tcgi_name
    apply_options(settings)
    seed = year * 1000 + ichaz
    random.seed(seed)
    np.random.seed(seed)
    _load_landmask()
    t = {'year': year, 'realization': ichaz, 'seed': seed, 'ratio': ratio}
    t0 = time.perf_counter()
    cDate, cLon, cLat = getSeeding(year, ratio)
    t['seeds'] = cLon.size
    t['s_genesis'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    fst = getBam(cDate, cLon, cLat)
    t['s_tracks'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    calPredictors(fst)
    t['s_predictors'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    calIntensity(n_members)
    t['s_intensity'] = time.perf_counter() - t0
    ds = to_dataset(bt)
    ds.attrs.update(provenance(year, ichaz, seed, ratio, n_members, tcgi_name))
    t['storms_kept'] = ds.sizes['stormID']
    t['members_over_300kt'] = bt.over_300
    ds.attrs['members_dropped_over_300kt'] = bt.over_300
    tmp = out.with_suffix('.nc.part')
    ds.to_netcdf(tmp)
    tmp.rename(out)
    return t


def provenance(year, realization, seed, ratio, n_members, tcgi_name) -> dict:
    """What a track file was made from, as netCDF attributes."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        ocr_version = version('ocr')
    except PackageNotFoundError:
        ocr_version = 'unknown'
    return {
        'tcgi': tcgi_name,
        'year': year,
        'realization': realization,
        'random_seed': seed,
        'seeding_ratio': ratio,
        'intensity_members': n_members,
        'beta_drift_uv_ms': f'{gv.uBeta}, {gv.vBeta}',
        'steering_noise': gv.steering,
        'land_mean': gv.land,
        'land_change_end': gv.landchange if gv.intensity == 'tutorial' else 'step',
        'pi_mean': gv.pi,
        'genesis': gv.genesis,
        'intensity_regressions': gv.intensity,
        'result_w_sha256': store._hash(intensity_file('result_w.nc')),
        'result_l_sha256': store._hash(intensity_file('result_l.nc')),
        **(
            {}
            if gv.intensity == 'tutorial'
            else {
                'error_pool': str(intensity_file('errors.nc')),
                'error_pool_sha256': store._hash(intensity_file('errors.nc')),
            }
        ),
        'survival_rate': gv.survivalrate,
        'forcing': f'{store.S3_ROOT}/forcing/{gv.source}/{year}',
        'predictor_normalization': gv.meanstd or f'{store.TUTORIAL}/coefficient_meanstd.nc',
        'predictor_normalization_sha256': store._hash(normalization()),
        f'{tcgi_name}_sha256': store._hash(forcing(f'{tcgi_name}_{year}.nc', year)),
        'I_MLR_sha256': store._hash(forcing(f'I_MLR_{year}.nc', year)),
        'chaz_py_sha256': store._hash(Path(__file__)),
        'ocr_version': ocr_version,
        'created': datetime.now(UTC).isoformat(timespec='seconds'),
    }


def run_dir(name: str) -> Path:
    out = store.CACHE / 'runs' / gv.source / name
    out.mkdir(parents=True, exist_ok=True)
    return out


def seeding_ratio(tcgi_name: str, source: str = ERA5) -> float:
    """CHAZvBeta's get_seeding_ratio: observed storms 1981-2005 / survival rate, over the seeds
    our TCGI gives over those years at ratio 1 (each month rint of its global total). A model
    run takes the ratio of its historical run, so a future run keeps it."""
    source = ratio_source(source)
    with nc.Dataset(static(gv.obpath), 'r') as bt_obs:
        years = np.asarray(bt_obs['StormYear'][:])
    observed = ((years >= 1981) & (years <= 2005)).sum()
    seeds = 0.0
    m = genesis_multiplier(tcgi_name)
    for year in range(1981, 2006):
        with xr.open_dataset(forcing(f'{tcgi_name}_{year}.nc', year, source)) as ds:
            seeds += np.rint((ds['TCGI'] * m).sum(('lat', 'lon')).values).sum()
    return float(observed / gv.survivalrate / seeds)


def run(
    year: int,
    tcgi_name: str,
    realizations: list[int],
    members: int,
    workers: int,
    ratio: float,
    options: dict[str, str] | None = None,
) -> Path:
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    settings = resolve(options or {}, gv.source)
    out_dir = run_dir(run_name(tcgi_name, **settings))
    tasks = [(year, r, ratio, members, tcgi_name, settings, gv.source) for r in realizations]
    timing_path = out_dir / f'{year}_timing.csv'
    t_start = time.perf_counter()
    # a worker killed by the OS breaks the pool and raises here, so the task fails and retries
    with ProcessPoolExecutor(
        workers, mp_context=mp.get_context('spawn'), max_tasks_per_child=1
    ) as pool:
        for future in as_completed([pool.submit(run_one, x) for x in tasks]):
            t = future.result()
            if t is None:
                continue
            t['s_total'] = t['s_genesis'] + t['s_tracks'] + t['s_predictors'] + t['s_intensity']
            print(
                f'{t["year"]} r{t["realization"]:03d}: {t["seeds"]} seeds, {t["storms_kept"]} kept; '
                f'{t["s_total"]:.0f}s ({time.perf_counter() - t_start:.0f}s elapsed)',
                flush=True,
            )
            pd.DataFrame([t]).to_csv(
                timing_path, mode='a', header=not timing_path.exists(), index=False
            )
    return out_dir


STATIC = [
    'landmask.nc',
    'bt_global_predictors.nc',
    'result_w.nc',
    'result_l.nc',
    'coefficient_meanstd.nc',
]


def prefetch(year: int, tcgi_name: str) -> None:
    """Cache a year's inputs before the worker pool starts, so workers only read them."""
    for name in STATIC:
        static(name)
    for name in ('result_w.nc', 'result_l.nc', 'errors.nc'):
        intensity_file(name)
    normalization()
    genesis_multiplier(tcgi_name)
    for name in [
        f'{tcgi_name}_{year}.nc',
        f'I_MLR_{year}.nc',
        *(f'A_{year}{m:02d}.nc' for m in range(1, 13)),
    ]:
        forcing(name, year)


def task(year: int, tcgi_name: str, options: dict[str, str] | None = None) -> None:
    settings = resolve(options or {}, gv.source)
    apply_options(settings)
    ratio = seeding_ratio(tcgi_name, gv.source)
    print(f'{gv.source} {tcgi_name}: seeding ratio {ratio:.4f}; settings {settings}', flush=True)
    prefetch(year, tcgi_name)
    run(year, tcgi_name, list(range(REALIZATIONS)), MEMBERS, os.cpu_count() or 1, ratio, settings)
    name = run_name(tcgi_name, **settings)
    files = store.push(
        f'runs/{gv.source}/{name}',
        fragment=f'run-{gv.source.replace("/", "-")}-{name}-{year}',
        pattern=f'{year}_*',
        replace=True,
    )
    print(f'{year}: {len(files)} files on S3', flush=True)


def launch(
    years: list[int],
    tcgi_name: str,
    vm_type: str,
    max_workers: int,
    spot: bool = True,
    options: dict[str, str] | None = None,
) -> None:
    settings = resolve(options or {}, gv.source)
    name = run_name(tcgi_name, **settings)
    batch.run(
        'chaz',
        [
            'task',
            '--tcgi',
            tcgi_name,
            '--source',
            gv.source,
            *(f'--{k}={v}' for k, v in settings.items()),
        ],
        name=f'chaz-run-{gv.source}-{name}-{years[0]}-{years[-1]}',
        over=years,
        vm_type=vm_type,
        max_workers=max_workers,
        spot=spot,
    )


def add_source(parser) -> None:
    parser.add_argument(
        '--source', default=ERA5, help="forcing source: 'era5' or 'cmip6/{model}/{member}/{exp}'"
    )


def add_options(parser) -> None:
    for key, choices in OPTIONS.items():
        parser.add_argument(f'--{key}', choices=choices, help='default: see resolve')


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest='cmd', required=True)
    q = sub.add_parser('run')
    q.add_argument('--year', type=int, required=True)
    q.add_argument('--realizations', type=int, default=REALIZATIONS)
    q.add_argument('--members', type=int, default=MEMBERS)
    q.add_argument('--tcgi', default='TCGI_CRH_PI', choices=['TCGI_CRH_PI', 'TCGI_SD_PI'])
    q.add_argument('--workers', type=int, default=max((os.cpu_count() or 2) - 2, 1))
    q.add_argument('--ratio', type=float, help='seeding ratio; default from 1981-2005 TCGI')
    add_options(q)
    add_source(q)
    t = sub.add_parser('task')
    t.add_argument('--tcgi', default='TCGI_CRH_PI', choices=['TCGI_CRH_PI', 'TCGI_SD_PI'])
    t.add_argument('--year', type=int)
    add_options(t)
    add_source(t)
    la = sub.add_parser('launch')
    la.add_argument('--years', default='1981-2019')
    la.add_argument('--tcgi', default='TCGI_CRH_PI', choices=['TCGI_CRH_PI', 'TCGI_SD_PI'])
    la.add_argument('--vm-type', default='m8g.xlarge')
    la.add_argument('--max-workers', type=int, default=20)
    la.add_argument('--on-demand', action='store_true', help='on-demand VMs instead of spot')
    add_options(la)
    add_source(la)
    a = p.parse_args()
    options = resolve({key: getattr(a, key) for key in OPTIONS}, a.source)
    gv.source = a.source
    gv.meanstd = meanstd_for(
        a.source, options['normalization'], options['intensity'], options['fit']
    )
    apply_options(options)
    if a.cmd == 'run':
        ratio = a.ratio if a.ratio is not None else seeding_ratio(a.tcgi, a.source)
        prefetch(a.year, a.tcgi)
        realizations = list(range(a.realizations))
        print(run(a.year, a.tcgi, realizations, a.members, a.workers, ratio, options))
    elif a.cmd == 'task':
        task(a.year or int(os.environ['COILED_BATCH_TASK_INPUT']), a.tcgi, options)
    else:
        years = batch.parse_years(a.years)
        launch(years, a.tcgi, a.vm_type, a.max_workers, not a.on_demand, options)


if __name__ == '__main__':
    main()
