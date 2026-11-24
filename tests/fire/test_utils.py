import numpy as np
import pyproj
import pytest
import xarray as xr

from ocr.risks.fire.utils import geo_sel


def _make_geo_dataset():
    # Create a small projected grid (use EPSG:4326 to keep transforms trivial)
    y = xr.DataArray([35.0, 36.0], dims=('y',), name='y')
    x = xr.DataArray([-120.0, -119.0], dims=('x',), name='x')
    data = xr.DataArray(np.random.rand(2, 2), dims=('y', 'x'), name='dummy')
    wkt = pyproj.CRS.from_epsg(4326).to_wkt()
    crs = xr.DataArray(0, name='crs')
    crs.attrs['crs_wkt'] = wkt
    ds = xr.Dataset({'dummy': data, 'crs': crs}, coords={'y': y, 'x': x})
    ds = ds.set_coords(['crs'])  # mimic load_conus404 behavior
    return ds


def test_geo_sel_point():
    ds = _make_geo_dataset()
    # Choose point near first grid cell
    out = geo_sel(ds, lon=-119.2, lat=35.2, method='nearest')
    assert 'dummy' in out
    assert out.dims.get('x') is None and out.dims.get('y') is None  # reduced to scalars
    assert out.attrs['requested_lon'] == -119.2
    assert out.attrs['requested_lat'] == 35.2


def test_geo_sel_bbox():
    ds = _make_geo_dataset()
    # Bbox that spans entire domain
    out = geo_sel(ds, bbox=(-121.0, 34.5, -118.5, 36.5))
    assert out.dims['x'] == 2 and out.dims['y'] == 2


def test_geo_sel_invalid_conflict():
    ds = _make_geo_dataset()
    with pytest.raises(ValueError, match='Provide either bbox OR a point'):
        geo_sel(ds, lon=-119, lat=35, bbox=(-121, 34, -118, 36))


def test_geo_sel_invalid_missing():
    ds = _make_geo_dataset()
    with pytest.raises(ValueError, match='You must supply'):
        geo_sel(ds)
