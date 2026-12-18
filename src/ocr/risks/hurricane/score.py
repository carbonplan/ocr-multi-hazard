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
from typing import Literal

import icechunk
import numpy as np
import obstore
import pyarrow.parquet as pq
import shapely
import xarray as xr
import xproj  # noqa: F401 - registers the .proj accessor
from odc.geo.geom import Geometry
from odc.geo.xr import rasterize
from topozarr import attach_geozarr_metadata, recommend_encoding

from ocr.buildings import CONUS
from ocr.config import INPUT_PREFIX, TIGER_VINTAGE, OutputPaths, StorageConfig
from ocr.regions import RegionLevel
from ocr.risks.hurricane import impact
from ocr.risks.hurricane.config import (
    BANDS,
    DRYAD_VERSION,
    GCMS,
    SCENARIOS,
    STORE,
    VARIANTS,
    group_name,
)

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


def us_mask(cfg: StorageConfig, lat: np.ndarray, lon: np.ndarray) -> xr.DataArray:
    """Cells of the (ascending lat, lon) grid touching the TIGER nation outline (CONUS)."""
    raw = obstore.get(cfg.object_store(), RegionLevel.NATION.key).bytes()
    geoms = shapely.from_wkb(pq.read_table(io.BytesIO(raw), columns=['geometry'])['geometry'])
    grid = xr.Dataset(coords={'lat': lat, 'lon': lon}).odc.assign_crs(CRS).odc.geobox
    mask = rasterize(Geometry(shapely.union_all(geoms), CRS), grid, all_touched=True)
    return xr.DataArray(mask.values, dims=('lat', 'lon'), coords={'lat': lat, 'lon': lon})


def _ead(wind: xr.DataArray, v_half: float) -> xr.DataArray:
    w = wind.transpose('return_period', ...)
    return xr.DataArray(
        impact.ead(w.values, v_half).astype('float32'),
        dims=w.dims[1:],
        coords={d: w.coords[d] for d in w.dims[1:]},
    )


def _period(wind: xr.DataArray, thr: xr.Dataset) -> xr.Dataset:
    """Every variable of one period on the input grid. `wind` has dims
    (return_period, [gcm,] lat, lon); with a gcm dim, each variable is the median over it and the
    wind gets its GCM bounds."""
    ds = xr.Dataset(
        {
            'wind_speed': wind,
            'damage_fraction': impact.damage_fraction(wind).astype('float32'),
            **{name: _ead(wind, v) for name, v in EADS.items()},
            **{name: thr[band] for name, band in EXCEED.items()},
        }
    )
    if 'gcm' not in wind.dims:
        return ds
    # Recurrence bands: a model covering the cell (`wind[0]` finite) with NaN recurrence never
    # reaches the threshold (annual exceedance rate 0, RP = inf). Take the median in rate space so
    # zero-exceedance models are counted rather than dropped, then invert back to return period.
    covered = np.isfinite(wind.isel(return_period=0, drop=True))
    exceed = {}
    for name in EXCEED:
        rp = ds[name]
        pos = np.isfinite(rp) & (rp > 0)
        rate = (np.float32(1.0) / rp.where(pos)).fillna(np.float32(0.0)).where(covered)
        med_rate = rate.median('gcm')
        exceed[name] = (np.float32(1.0) / med_rate.where(med_rate > 0)).astype('float32')
    med = ds.drop_vars(list(EXCEED)).median('gcm')
    return med.assign(
        **exceed,
        wind_speed_lower=wind.min('gcm'),
        wind_speed_upper=wind.max('gcm'),
    )


def read_inputs(
    cfg: StorageConfig, scenario: str, variant: str, lat: np.ndarray, lon: np.ndarray
) -> tuple[dict[str, xr.Dataset], dict]:
    """Per period, every variable on the (lat, lon) grid, NaN off the US; and provenance attrs."""
    repo = icechunk.Repository.open(cfg.icechunk_storage(f'{INPUT_PREFIX}/{STORE}'))
    snapshot = repo.lookup_branch('main')
    store = repo.readonly_session(snapshot_id=snapshot).store
    keep = us_mask(cfg, lat, lon)
    rp = xr.DataArray(
        np.array(impact.RETURN_PERIODS, 'int32'), dims='return_period', attrs={'units': 'yr'}
    )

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
        if not (
            np.array_equal(thr_ds.lat, wind_ds.lat) and np.array_equal(thr_ds.lon, wind_ds.lon)
        ):
            raise ValueError(f'{name}: return_periods and exceedance_intensity grids differ')
        res = abs(float(wind_ds.lat[1] - wind_ds.lat[0]))
        # ERA5 takes the nearest 1/20 deg cell; GCM (1/12 deg) requires each 1/24 deg cell to lie
        # strictly inside one coarse cell without straddling a boundary.
        tol = (res / 2 if era5 else (res - STEP) / 2) + 1e-6
        try:
            wind_ds[['lat', 'lon']].sel(lat=lat, lon=lon, method='nearest', tolerance=tol)
        except KeyError as exc:
            raise ValueError(f'{name}: input grid does not match output grid ({exc})') from exc
        sel = {} if era5 else {'scenario': scenario, 'period': period, 'variant': variant}
        crop = {
            'lat': slice(lat.min() - res, lat.max() + res),
            'lon': slice(lon.min() - res, lon.max() + res),
        }
        wind_ds, thr_ds = (
            ds.sel(sel, drop=True).sel(crop).drop_vars('spatial_ref', errors='ignore').load()
            for ds in (wind_ds, thr_ds)
        )
        wind = (
            xr.concat([wind_ds[b] for b in WIND], dim=rp, combine_attrs='drop')
            .transpose(..., 'lat', 'lon')
            .astype('float32')
        )
        thr = thr_ds[list(EXCEED.values())].transpose(..., 'lat', 'lon').astype('float32')
        periods[name] = (
            _period(wind, thr)
            .sel(lat=lat, lon=lon, method='nearest', tolerance=tol)
            .assign_coords(lat=lat, lon=lon)
            .where(keep)
        )
    attrs = {
        'input_store': cfg.uri(f'{INPUT_PREFIX}/{STORE}'),
        'input_snapshot': snapshot,
        'mask': f'cells touching the TIGER {TIGER_VINTAGE} nation outline (CONUS)',
    }
    return periods, attrs


def check(periods: dict[str, xr.Dataset]) -> list[str]:
    """Problems with the computed layers: ranges, return-period order, shared NaN masks, the
    ead and GCM envelopes, and recurrence bands inside the wind mask."""
    fails = []
    for p, ds in periods.items():
        wind, dmg = ds['wind_speed'], ds['damage_fraction']
        mask = wind.isel(return_period=0, drop=True).isnull()
        if bool(mask.all()):
            fails.append(f'{p}: no cells with values')
            continue
        for name, a in ds.data_vars.items():
            if bool(np.isinf(a).any()):
                fails.append(f'{p}: {name} has infinite values')
        if bool(((dmg < 0) | (dmg > 1)).any()):
            fails.append(f'{p}: damage_fraction outside [0, 1]')
        if bool(((wind < 0) | (wind >= impact.WIND_CAP)).any()):
            fails.append(f'{p}: wind_speed outside [0, WIND_CAP {impact.WIND_CAP:g})')
        curves = [('damage_fraction', 1e-6), ('wind_speed', 1e-4)]
        curves += [(n, 1e-4) for n in BOUNDS if n in ds]
        for name, tol in curves:
            a = ds[name]
            drops = a.diff('return_period') < -tol
            if bool(drops.any()):
                fails.append(f'{p}: {name} falls with return period at {int(drops.sum())} cells')
            if bool((a.isnull() != mask).any()):
                fails.append(f'{p}: {name} NaN mask differs from wind_speed')
        for name in EADS:
            e = ds[name]
            if bool((e.isnull() != mask).any()):
                fails.append(f'{p}: {name} NaN mask differs from wind_speed')
            if bool(((e < 0) | (e > 1)).any()):
                fails.append(f'{p}: {name} outside [0, 1]')
        if bool(
            ((ds['ead_lower'] > ds['ead'] + 1e-9) | (ds['ead'] > ds['ead_upper'] + 1e-9)).any()
        ):
            fails.append(f'{p}: ead outside [ead_lower, ead_upper]')
        if all(n in ds for n in BOUNDS):
            lo, hi = ds['wind_speed_lower'], ds['wind_speed_upper']
            if bool(((lo > wind + 1e-4) | (wind > hi + 1e-4)).any()):
                fails.append(f'{p}: wind_speed outside its GCM bounds')
        for name in EXCEED:
            a = ds[name]
            if bool((a <= 0).any()):
                fails.append(f'{p}: {name} not positive')
            if bool((np.isfinite(a) & mask).any()):
                fails.append(f'{p}: {name} set outside the wind mask')
    return fails


def _point_layers(periods: dict[str, xr.Dataset]) -> dict[str, xr.DataArray]:
    """Every 2D layer for group "point", in order: per period, eads, recurrence bands, curves."""
    layers = {}
    for p, ds in periods.items():
        for name in (*EADS, *EXCEED):
            layers[f'{name}_{p}'] = ds[name]
        for name in (*CURVES, *BOUNDS):
            if name in ds:
                for t in impact.RETURN_PERIODS:
                    layers[f'{name}_{p}_{t}'] = ds[name].sel(return_period=t, drop=True)
    return layers


def _geo(ds: xr.Dataset) -> xr.Dataset:
    return attach_geozarr_metadata(
        ds.proj.assign_crs(spatial_ref=CRS).proj.write_crs_info(), x_dim='lon', y_dim='lat'
    )


def datasets(periods: dict[str, xr.Dataset], attrs: dict) -> tuple[xr.Dataset, xr.Dataset]:
    """Groups "0" and "point" of the store."""
    data = {
        f'{name}_{p}': ds[name].assign_attrs(ATTRS[name] | {'period': YEARS[p]})
        for p, ds in periods.items()
        for name in MAP
    }
    base = _geo(xr.Dataset(data, attrs=attrs))

    layers = _point_layers(periods)
    names = list(layers)
    layer_coord = xr.DataArray(
        np.arange(len(names), dtype='int16'),
        dims='layer',
        attrs={'flag_values': list(range(len(names))), 'flag_meanings': ' '.join(names)},
    )
    point = _geo(xr.Dataset({VALUES: xr.concat(list(layers.values()), dim=layer_coord)}))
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
    base, point = datasets(periods, attrs)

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
