"""Hurricane `score` stage: expected annual damage from the CHAZ wind hazard maps of Meiler et al.
(2026) through the NA2 impact function (`impact`). Ported from carbonplan/ocr branch Shane98c/chaz
(chaz_damage.py, chaz_v2.py), which built the hurricane layers on the ocr-web staging map.

Reads the input store (`etl.chaz`): ERA5 (1981-2019) from the 1/20 deg raster groups (continuous
across CONUS with no coastal holes or interior NaN gaps), and one scenario and variant's 2041-2060
(fut1) and 2081-2100 (fut2) runs of six GCMs from the 1/12 deg points groups. For each period P,
named by its middle year as fire's rps_2011 (2000, 2050, 2090), group "0" of the hurricane store
holds:

    ead_P         (lat, lon)                 expected annual damage at unit exposure, per year
    ead_lower_P   (lat, lon)                 ead with v_half at its 75th percentile
    ead_upper_P   (lat, lon)                 ead with v_half at its 25th percentile
    wind_speed_P  (return_period, lat, lon)  1-min sustained 10-m wind, m/s

Group "point" holds every layer of a cell in one (layer, lat, lon) array for the map's click
query, named by the `layer` coordinate's flag_meanings: those, damage_fraction_P_T,
rp_exceed_33_P and rp_exceed_50_P (years between winds of at least 33 and 50 m/s), and for the GCM
periods wind_speed_lower_P_T and wind_speed_upper_P_T, the min and max over the GCMs.

A GCM period is the NaN-aware median over the GCMs of each variable, taken after each GCM goes
through the impact function, so median damage is not the damage of the median wind.

The grid is 1/24 deg. Each 1/24 deg cell lies inside exactly one 1/12 deg GCM cell and takes its
nearest 1/20 deg ERA5 raster cell unchanged. Only cells touching CONUS (the TIGER nation outline)
are kept: NA2's function is fit to the USA and Canada, so Mexico and the Bahamas, which have their
own, are dropped, with open water and Canada.
"""

import io
import warnings
from typing import Literal

import icechunk
import numpy as np
import obstore
import pyarrow.parquet as pq
import shapely
import xarray as xr
import xproj  # noqa: F401 - registers the .proj accessor
from rasterio.features import rasterize
from rasterio.transform import from_origin
from topozarr import attach_geozarr_metadata, recommend_encoding

from ocr.buildings import CONUS
from ocr.config import INPUT_PREFIX, TIGER_VINTAGE, OutputPaths, StorageConfig
from ocr.regions import RegionLevel
from ocr.risks.hurricane import impact
from ocr.risks.hurricane.config import BANDS, GCMS, SCENARIOS, STORE, VARIANTS, group_name
from ocr.risks.hurricane.etl.fetch import DRYAD_VERSION

CRS = 'EPSG:4326'
BBOX = CONUS.bbox  # lon/lat xmin, ymin, xmax, ymax of the grid
STEP = 1 / 24  # deg
# Period name (middle year) -> the input store's period, None for ERA5.
PERIODS: dict[str, str | None] = {'2000': None, '2050': 'fut1', '2090': 'fut2'}
YEARS = {'2000': '1981-2019', '2050': '2041-2060', '2090': '2081-2100'}
WIND = BANDS['exceedance_intensity']  # rp_10 .. rp_1000, impact.RETURN_PERIODS order
EXCEED = {'rp_exceed_33': 'thr_33', 'rp_exceed_50': 'thr_50'}
CURVES = ('wind_speed', 'damage_fraction')  # over return_period
BOUNDS = ('wind_speed_lower', 'wind_speed_upper')  # GCM periods only
EADS = {
    'ead': impact.V_HALF,
    'ead_lower': impact.V_HALF_LOWER,
    'ead_upper': impact.V_HALF_UPPER,
}
MAP = ('ead', 'ead_lower', 'ead_upper', 'wind_speed')  # group "0"; the rest only in "point"
POINT = 'point'
VALUES = 'values'
POINT_CHUNK = 16  # cells per side: one click reads 16 x 16 x 75 float32 (77 KB raw)
POINT_SHARD = 256
ATTRS = {
    'ead': {'long_name': 'expected annual damage at unit exposure', 'units': 'yr-1'},
    'ead_lower': {'long_name': 'ead with v_half at its 75th percentile', 'units': 'yr-1'},
    'ead_upper': {'long_name': 'ead with v_half at its 25th percentile', 'units': 'yr-1'},
    'wind_speed': {
        'long_name': '1-min sustained 10-m wind at each return period',
        'units': 'm s-1',
    },
}


def _fine_axis(lo: float, hi: float, step: float) -> np.ndarray:
    """Cell centres from lo to hi, both snapped outward to the step's lattice."""
    i0, i1 = np.floor(lo / step + 1e-9), np.ceil(hi / step - 1e-9)
    return (np.arange(i0, i1) + 0.5) * step


def _nest(coarse: np.ndarray, fine: np.ndarray) -> np.ndarray:
    """Index into `coarse` (evenly spaced cell centres) of the cell holding each `fine` cell.
    Raises unless every fine cell lies inside one coarse cell and the coarse axis covers them."""
    step = (coarse[-1] - coarse[0]) / (coarse.size - 1)
    if np.abs(np.diff(coarse) - step).max() > 1e-6 * abs(step):
        raise ValueError('input coordinate is not evenly spaced')
    half = abs(fine[1] - fine[0]) / 2
    first = np.floor((fine - half - coarse[0]) / step + 0.5 + 1e-6)
    last = np.floor((fine + half - coarse[0]) / step + 0.5 - 1e-6)
    if (first != last).any():
        raise ValueError('a grid cell straddles two input cells')
    if first.min() < 0 or first.max() >= coarse.size:
        raise ValueError(f'input axis [{coarse[0]}, {coarse[-1]}] does not cover the grid')
    return first.astype(int)


def _nearest(axis: np.ndarray, fine: np.ndarray) -> np.ndarray:
    """Nearest index into evenly spaced `axis` for each `fine` cell centre; raises unless covered."""
    step = (axis[-1] - axis[0]) / (axis.size - 1)
    if np.abs(np.diff(axis) - step).max() > 1e-6 * abs(step):
        raise ValueError('input coordinate is not evenly spaced')
    idx = np.rint((fine - axis[0]) / step).astype(int)
    lo, hi = min(axis[0], axis[-1]) - abs(step) / 2, max(axis[0], axis[-1]) + abs(step) / 2
    if fine.min() < lo - 1e-6 or fine.max() > hi + 1e-6:
        raise ValueError(f'input axis [{axis[0]}, {axis[-1]}] does not cover the grid')
    return np.clip(idx, 0, axis.size - 1)


def us_mask(cfg: StorageConfig, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Cells of the (ascending lat, lon) grid touching the TIGER nation outline (CONUS)."""
    raw = obstore.get(cfg.object_store(), RegionLevel.NATION.key).bytes()
    geoms = shapely.from_wkb(pq.read_table(io.BytesIO(raw), columns=['geometry'])['geometry'])
    res = lon[1] - lon[0]
    north_up = rasterize(
        geoms,
        out_shape=(lat.size, lon.size),
        transform=from_origin(lon[0] - res / 2, lat[-1] + res / 2, res, res),
        all_touched=True,
        fill=0,
        default_value=1,
        dtype='uint8',
    )
    return north_up[::-1].astype(bool)


def _median(a: np.ndarray, axis: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN cells stay NaN
        return np.nanmedian(a, axis=axis).astype('float32')


def _period(wind: np.ndarray, thr: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Every variable of one period on the input grid. `wind` is (return_period, [gcm,] lat, lon);
    with a gcm axis, each variable is the median over it and the wind gets its GCM bounds."""
    out = {
        'wind_speed': wind,
        'damage_fraction': impact.damage_fraction(wind).astype('float32'),
        **{name: impact.ead(wind, v).astype('float32') for name, v in EADS.items()},
        **{name: thr[band] for name, band in EXCEED.items()},
    }
    if wind.ndim == 3:
        return out
    # Recurrence bands: a model covering the cell (`wind[0]` finite) with NaN recurrence never
    # reaches the threshold (annual exceedance rate 0, RP = inf). Take the median in rate space so
    # zero-exceedance models are counted rather than dropped, then invert back to return period.
    covered = np.isfinite(wind[0])
    exceed = {}
    for name in EXCEED:
        rp = out.pop(name)
        rate = np.where(covered, np.float32(0.0), np.float32('nan'))
        np.divide(np.float32(1.0), rp, out=rate, where=np.isfinite(rp) & (rp > 0))
        med_rate = _median(rate, axis=0)
        exceed[name] = np.divide(
            np.float32(1.0),
            med_rate,
            out=np.full(med_rate.shape, np.float32('nan'), dtype='float32'),
            where=med_rate > 0,
        )
    curves = {n: _median(out.pop(n), axis=1) for n in CURVES}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        bounds = {
            'wind_speed_lower': np.nanmin(wind, axis=1),
            'wind_speed_upper': np.nanmax(wind, axis=1),
        }
    return {**curves, **{n: _median(a, axis=0) for n, a in out.items()}, **exceed, **bounds}


def read_inputs(
    cfg: StorageConfig, scenario: str, variant: str, lat: np.ndarray, lon: np.ndarray
) -> tuple[dict[str, dict[str, np.ndarray]], dict]:
    """Per period, every variable on the (lat, lon) grid, NaN off the US; and provenance attrs."""
    repo = icechunk.Repository.open(cfg.icechunk_storage(f'{INPUT_PREFIX}/{STORE}'))
    snapshot = repo.lookup_branch('main')
    store = repo.readonly_session(snapshot_id=snapshot).store
    keep = us_mask(cfg, lat, lon)

    def open_group(metric: str, era5: bool) -> xr.Dataset:
        # ERA5 uses the 1/20 deg raster groups (continuous across CONUS, no coastal or interior holes);
        # GCMs use the 1/12 deg points groups (exceedance_intensity_raster is not yet in the input store).
        rep = 'raster' if era5 else 'points'
        name = group_name(metric, rep, era5=era5)
        return xr.open_zarr(store, group=name, consolidated=False, chunks=None)

    periods = {}
    for name, period in PERIODS.items():
        era5 = period is None
        wind_ds = open_group('exceedance_intensity', era5)
        thr_ds = open_group('return_periods', era5)
        index = _nearest if era5 else _nest
        iy, ix = index(wind_ds.lat.values, lat), index(wind_ds.lon.values, lon)
        if not (
            np.array_equal(thr_ds.lat, wind_ds.lat) and np.array_equal(thr_ds.lon, wind_ds.lon)
        ):
            raise ValueError(f'{name}: return_periods and exceedance_intensity grids differ')
        crop = {'lat': slice(iy.min(), iy.max() + 1), 'lon': slice(ix.min(), ix.max() + 1)}
        sel = {} if period is None else {'scenario': scenario, 'period': period, 'variant': variant}
        wind_ds, thr_ds = (ds.sel(sel).isel(crop) for ds in (wind_ds, thr_ds))
        if period is not None:
            wind_ds, thr_ds = (ds.transpose('gcm', 'lat', 'lon') for ds in (wind_ds, thr_ds))
        wind = np.stack([wind_ds[b].values.astype('float32') for b in WIND])
        thr = {b: thr_ds[b].values.astype('float32') for b in EXCEED.values()}
        iy, ix = iy - iy.min(), ix - ix.min()
        periods[name] = {
            v: np.where(keep, a[..., iy[:, None], ix[None, :]], np.float32('nan'))
            for v, a in _period(wind, thr).items()
        }
    attrs = {
        'input_store': cfg.uri(f'{INPUT_PREFIX}/{STORE}'),
        'input_snapshot': snapshot,
        'mask': f'cells touching the TIGER {TIGER_VINTAGE} nation outline (CONUS)',
    }
    return periods, attrs


def check(periods: dict[str, dict[str, np.ndarray]]) -> list[str]:
    """Problems with the computed layers: ranges, return-period order, shared NaN masks, the
    ead and GCM envelopes, and recurrence bands inside the wind mask."""
    fails = []
    for p, v in periods.items():
        wind, dmg = v['wind_speed'], v['damage_fraction']
        mask = np.isnan(wind[0])
        if mask.all():
            fails.append(f'{p}: no cells with values')
            continue
        for name, a in v.items():
            if np.isinf(a).any():
                fails.append(f'{p}: {name} has infinite values')
        if (d := dmg[np.isfinite(dmg)]).size and (d.min() < 0 or d.max() > 1):
            fails.append(f'{p}: damage_fraction outside [0, 1]')
        if (w := wind[np.isfinite(wind)]).size and (w.min() < 0 or w.max() >= impact.WIND_CAP):
            fails.append(f'{p}: wind_speed outside [0, WIND_CAP {impact.WIND_CAP:g})')
        curves = [('damage_fraction', 1e-6), ('wind_speed', 1e-4)]
        curves += [(n, 1e-4) for n in BOUNDS if n in v]
        for name, tol in curves:
            a = v[name]
            if (drops := a[:-1] > a[1:] + tol).any():
                fails.append(f'{p}: {name} falls with return period at {int(drops.sum())} cells')
            if any(not np.array_equal(np.isnan(s), mask) for s in a):
                fails.append(f'{p}: {name} NaN mask differs from wind_speed')
        for name in EADS:
            e = v[name]
            if not np.array_equal(np.isnan(e), mask):
                fails.append(f'{p}: {name} NaN mask differs from wind_speed')
            if (ef := e[np.isfinite(e)]).size and (ef.min() < 0 or ef.max() > 1):
                fails.append(f'{p}: {name} outside [0, 1]')
        if ((v['ead_lower'] > v['ead'] + 1e-9) | (v['ead'] > v['ead_upper'] + 1e-9)).any():
            fails.append(f'{p}: ead outside [ead_lower, ead_upper]')
        if all(n in v for n in BOUNDS):
            lo, hi = v['wind_speed_lower'], v['wind_speed_upper']
            if ((lo > wind + 1e-4) | (wind > hi + 1e-4)).any():
                fails.append(f'{p}: wind_speed outside its GCM bounds')
        for name in EXCEED:
            a = v[name]
            if (a[np.isfinite(a)] <= 0).any():
                fails.append(f'{p}: {name} not positive')
            if (np.isfinite(a) & mask).any():
                fails.append(f'{p}: {name} set outside the wind mask')
    return fails


def _point_layers(periods: dict[str, dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Every 2D layer for group "point", in order: per period, eads, recurrence bands, curves."""
    layers = {}
    for p, v in periods.items():
        for name in (*EADS, *EXCEED):
            layers[f'{name}_{p}'] = v[name]
        for name in (*CURVES, *BOUNDS):
            if name in v:
                for t, a in zip(impact.RETURN_PERIODS, v[name]):
                    layers[f'{name}_{p}_{t}'] = a
    return layers


def _geo(ds: xr.Dataset) -> xr.Dataset:
    return attach_geozarr_metadata(
        ds.proj.assign_crs(spatial_ref=CRS).proj.write_crs_info(), x_dim='lon', y_dim='lat'
    )


def datasets(
    periods: dict[str, dict[str, np.ndarray]], lat: np.ndarray, lon: np.ndarray, attrs: dict
) -> tuple[xr.Dataset, xr.Dataset]:
    """Groups "0" and "point" of the store."""
    rp = xr.DataArray(np.array(impact.RETURN_PERIODS, 'int32'), dims='return_period')
    coords = {'lat': lat, 'lon': lon, 'return_period': rp.assign_attrs(units='yr')}
    data = {}
    for p, v in periods.items():
        for name in MAP:
            dims = ('return_period', 'lat', 'lon') if name in CURVES else ('lat', 'lon')
            data[f'{name}_{p}'] = (dims, v[name], ATTRS[name] | {'period': YEARS[p]})
    base = _geo(xr.Dataset(data, coords=coords, attrs=attrs))

    layers = _point_layers(periods)
    names = list(layers)
    point = _geo(
        xr.Dataset(
            {VALUES: (('layer', 'lat', 'lon'), np.stack(list(layers.values())))},
            coords={
                'lat': lat,
                'lon': lon,
                'layer': (
                    'layer',
                    np.arange(len(names), dtype='int16'),
                    {'flag_values': list(range(len(names))), 'flag_meanings': ' '.join(names)},
                ),
            },
        )
    )
    return base, point


def score(
    out: OutputPaths,
    scenario: Literal[*SCENARIOS] = 'ssp370',
    variant: Literal[*VARIANTS] = 'CRH',
) -> str:
    """Write groups "0" and "point" of `out.store` from the CHAZ input store, for ERA5 and
    `scenario`/`variant`'s GCM median, and return the snapshot id. Refuses an existing store (the
    stage's `--overwrite` deletes it first). Checks the layers before writing and raises one
    ValueError listing every problem found."""
    cfg = StorageConfig()
    lat = _fine_axis(BBOX[1], BBOX[3], STEP)
    lon = _fine_axis(BBOX[0], BBOX[2], STEP)
    periods, provenance = read_inputs(cfg, scenario, variant, lat, lon)
    if fails := check(periods):
        raise ValueError('hurricane check failed:\n  ' + '\n  '.join(fails))
    attrs = {
        'title': 'Hurricane expected annual damage from the CHAZ wind hazard maps',
        'source': 'https://doi.org/10.5061/dryad.qfttdz0vz',
        'source_version': DRYAD_VERSION,
        'paper_doi': 'https://doi.org/10.1038/s41597-025-06452-0',
        'scenario': scenario,
        'variant': variant,
        'periods': {
            p: 'ERA5 ' + YEARS[p]
            if period is None
            else f'{scenario} {YEARS[p]} ({period}), {variant}, median of {", ".join(GCMS)}'
            for p, period in PERIODS.items()
        },
        'impact_function': (
            'Eberenz et al. 2021 (doi:10.5194/nhess-21-393-2021), region NA2, sampled every '
            '5 m/s and linearly interpolated as in CLIMADA'
        ),
        'v_thresh': impact.V_THRESH,
        'v_half': impact.V_HALF,
        'v_half_lower': impact.V_HALF_LOWER,
        'v_half_upper': impact.V_HALF_UPPER,
        'ead_convention': impact.EAD_CONVENTION,
        'wind_cap': impact.WIND_CAP,
        **provenance,
    }
    base, point = datasets(periods, lat, lon, attrs)

    repo = icechunk.Repository.create(cfg.icechunk_storage(out.store))
    session = repo.writable_session('main')
    encoding = recommend_encoding(base, x_dim='lon', y_dim='lat')
    for name, enc in encoding.items():  # one return period per chunk, as flood's drivers
        if base[name].dims[0] == 'return_period':
            for k in ('chunks', 'shards'):
                enc[k] = (1, *enc[k][1:])
    base.to_zarr(session.store, group='0', mode='w', consolidated=False, encoding=encoding)
    n = point.sizes['layer']
    point_enc = {'chunks': (n, POINT_CHUNK, POINT_CHUNK), 'shards': (n, POINT_SHARD, POINT_SHARD)}
    point.to_zarr(
        session.store, group=POINT, mode='w', consolidated=False, encoding={VALUES: point_enc}
    )
    return session.commit(
        f'CHAZ {scenario} {variant} damage, inputs {provenance["input_snapshot"]}'
    )
