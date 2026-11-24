import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path

import duckdb
import pytest
import shapely

from ocr.duck import duckdb_connect
from ocr.geoparquet import bbox_sql


@pytest.fixture
def local_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """StorageConfig's local root, beside (not over) the test's own files in tmp_path."""
    root = tmp_path / 'store'
    monkeypatch.setenv('OCR_STORAGE_LOCAL_ROOT', str(root))
    return root


@pytest.fixture
def overture_source(tmp_path: Path) -> Callable[[Mapping[str, shapely.Geometry]], Path]:
    """Writes Overture-like buildings: id, CRS84 geometry, bbox."""

    def write(geoms: Mapping[str, shapely.Geometry]) -> Path:
        out = tmp_path / 'source.parquet'
        rows = ', '.join(f"('{k}', '{g.wkt}')" for k, g in geoms.items())
        with duckdb_connect() as con:
            con.sql(f"""
                COPY (SELECT id, geometry, {bbox_sql('geometry')} AS bbox FROM (
                    SELECT id, ST_SetCRS(ST_GeomFromText(wkt), 'OGC:CRS84') AS geometry
                    FROM (VALUES {rows}) t(id, wkt)))
                TO '{out}' (FORMAT parquet)
            """)
        return out

    return write


@pytest.fixture
def zip_shapefile(tmp_path: Path) -> Callable[[duckdb.DuckDBPyConnection, str, str], Path]:
    """Writes the connection's `src` table as a zipped shapefile."""

    def write(con: duckdb.DuckDBPyConnection, shapefile: str, zip_name: str) -> Path:
        shp_dir = tmp_path / 'shp'
        shp_dir.mkdir()
        con.sql(
            f"""
            COPY (SELECT * FROM src) TO '{shp_dir}/{shapefile}'
            (FORMAT GDAL, DRIVER 'ESRI Shapefile')
            """
        )
        zip_path = tmp_path / zip_name
        with zipfile.ZipFile(zip_path, 'w') as z:
            for f in shp_dir.iterdir():
                z.write(f, f.name)
        return zip_path

    return write
