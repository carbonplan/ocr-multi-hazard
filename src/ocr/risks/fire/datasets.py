import re
import typing

import duckdb
import icechunk as ic
import pydantic
import xarray as xr

# Public Source Coop bucket; read anonymously
SOURCE_COOP_BUCKET = 'us-west-2.opendata.source.coop'
SOURCE_COOP_PREFIX = 'carbonplan/carbonplan-ocr'


class Dataset(pydantic.BaseModel):
    """
    Base class for datasets.
    """

    name: str
    description: str
    bucket: str
    prefix: str
    data_format: typing.Literal['geoparquet', 'zarr']
    version: str = 'v1'
    license: str | None = None

    def to_xarray(self, *, xarray_open_kwargs: dict | None = None) -> xr.Dataset:
        """Open the dataset's icechunk repo (branch main) lazily as an xarray.Dataset.

        Source Coop datasets are read anonymously. `xarray_open_kwargs` override the
        defaults passed to `xarray.open_dataset`.
        """
        if self.data_format != 'zarr':
            raise ValueError("Dataset must be in 'zarr' format to convert to xarray.")

        is_public = self.bucket == SOURCE_COOP_BUCKET
        storage_kwargs = {'anonymous': True, 'region': 'us-west-2'} if is_public else {}
        storage = ic.s3_storage(bucket=self.bucket, prefix=self.prefix, **storage_kwargs)
        session = ic.Repository.open(storage=storage).readonly_session('main')
        open_kwargs = {'consolidated': False, 'engine': 'zarr', 'chunks': {}}
        return xr.open_dataset(session.store, **(open_kwargs | (xarray_open_kwargs or {})))

    def query_geoparquet(
        self,
        query: str | None = None,
    ) -> 'duckdb.DuckDBPyRelation':
        """
        Query a geoparquet file using DuckDB.

        Parameters
        ----------
        query : str, optional
            SQL query to execute. If not provided, returns all data.

        Returns
        -------
        duckdb.DuckDBPyRelation
            Result of the DuckDB query.

        Raises
        ------
        ValueError
            If dataset is not in 'geoparquet' format.

        Example
        -------

        Example of querying buildings with a converted geometry column:

        >>> buildings = catalog.get_dataset('conus-overture-buildings', 'v2025-09-24.0')
        >>> result = buildings.query_geoparquet(\"\"\"
        ...     SELECT
        ...         id,
        ...         roof_material,
        ...         geometry
        ...     FROM read_parquet('{s3_path}')
        ...     WHERE roof_material = 'concrete'
        ... \"\"\")

        """
        from ocr.duck import duckdb_connect

        if self.data_format != 'geoparquet':
            raise ValueError("Dataset must be in 'geoparquet' format to query with DuckDB.")

        s3_path = f's3://{self.bucket}/{self.prefix}'
        con = duckdb_connect()

        if query is None:
            return con.sql(f"SELECT * FROM read_parquet('{s3_path}')")
        else:
            # Replace placeholder in query if present
            if '{s3_path}' in query:
                query = query.format(s3_path=s3_path)
            return con.sql(query)


class Catalog(pydantic.BaseModel):
    """
    Base class for datasets catalog.
    """

    datasets: list[Dataset]

    def get_dataset(
        self,
        name: str,
        version: str | None = None,
        *,
        case_sensitive: bool = True,
        latest: bool = False,
    ) -> Dataset:
        """
        Get a dataset by name and optionally version.

        Parameters
        ----------
        name : str
            Name of the dataset to retrieve
        version : str, optional
            Specific version of the dataset. If not provided, returns the dataset
            if only one version exists, or raises an error if multiple versions exist,
            unless latest=True.
        case_sensitive : bool, default True
            Whether to match dataset names case-sensitively
        latest : bool, default False
            If True and version=None, returns the latest version instead of raising
            an error when multiple versions exist


        Returns
        -------
        Dataset
            The matched dataset

        Raises
        ------
        ValueError
            If multiple versions exist and version is not specified (and latest=False)
        KeyError
            If no matching dataset is found

        Examples
        --------
        >>> # Get a dataset with a specific version
        >>> catalog.get_dataset('conus-overture-buildings', 'v2025-09-24.0')
        >>>
        >>> # Get latest version of a dataset
        >>> catalog.get_dataset('conus-overture-buildings', latest=True)
        """

        found_datasets = []
        name_matches = []

        for dataset in self.datasets:
            dataset_name = dataset.name if case_sensitive else dataset.name.lower()
            search_name = name if case_sensitive else name.lower()

            if dataset_name == search_name:
                name_matches.append(dataset.name)
                if version is None or dataset.version == version:
                    found_datasets.append(dataset)

        if version is None:
            if len(found_datasets) == 1:
                return found_datasets[0]
            elif len(found_datasets) > 1:
                if latest:
                    # Compare numeric parts so v10 > v2 and v2025-09-24.0 > v2025-03-19.1.
                    return max(
                        found_datasets,
                        key=lambda x: tuple(int(n) for n in re.findall(r'\d+', x.version)),
                    )
                else:
                    found_versions = {dataset.version for dataset in found_datasets}
                    raise ValueError(
                        f"Multiple versions found for dataset '{name}'. "
                        f'Please specify a version: {sorted(found_versions)} '
                        f'or use latest=True to automatically select the latest version.'
                    )

        if found_datasets:
            return found_datasets[0]

        if name_matches:
            # We found the name but not the specific version
            found_versions = {
                dataset.version
                for dataset in self.datasets
                if (
                    dataset.name == name if case_sensitive else dataset.name.lower() == name.lower()
                )
            }
            raise KeyError(
                f"Dataset '{name}' exists, but version '{version}' was not found. "
                f'Available versions: {sorted(found_versions)}'
            )

        raise KeyError(f"Dataset '{name}' not found in the catalog.")

    def __iter__(self) -> typing.Iterator[Dataset]:
        return iter(self.datasets)

    def __str__(self) -> str:
        """
        Return a string representation of the catalog.
        """
        return self.__repr__()

    def __repr__(self) -> str:
        """
        Return a string representation of the catalog.
        """
        try:
            from io import StringIO

            from rich.console import Console
            from rich.table import Table

            output = StringIO()
            console = Console(file=output)

            # Create the table
            table = Table(
                title=f'📊 OCR Dataset Catalog ({len(self.datasets)} datasets)',
                show_lines=True,
                expand=True,
            )

            # Add columns
            table.add_column('Name', style='cyan bold', ratio=3, overflow='fold')
            table.add_column('Description', style='green', ratio=4, overflow='fold')
            table.add_column('Format', style='magenta', ratio=1, overflow='fold')
            table.add_column('Version', style='blue', ratio=2, overflow='fold')
            table.add_column('Storage Location', style='yellow', ratio=5, overflow='fold')

            # Add rows
            for ds in self.datasets:
                table.add_row(
                    ds.name,
                    ds.description,
                    f'{ds.data_format}',
                    ds.version,
                    f's3://{ds.bucket}/{ds.prefix}',
                )

            console.print(table)
            return output.getvalue()
        except ImportError:
            # Fallback if rich is not available
            result = [f'📊 OCR Dataset Catalog ({len(self.datasets)} datasets)']
            for ds in self.datasets:
                result.append(f'- {ds.name}: {ds.description} [{ds.data_format}]')
            return '\n'.join(result)


datasets = [
    Dataset(
        name='conus-overture-buildings',
        description='CONUS Overture Buildings',
        bucket=SOURCE_COOP_BUCKET,
        prefix=f'{SOURCE_COOP_PREFIX}/input/fire-risk/vector/overture-maps/CONUS-overture-buildings-2025-09-24.0.parquet',
        data_format='geoparquet',
        version='v2025-09-24.0',
    ),
    Dataset(
        name='conus404-hourly-Q2',
        description='Q2 variable from CONUS404 hourly data in Icechunk format',
        bucket=SOURCE_COOP_BUCKET,
        prefix=f'{SOURCE_COOP_PREFIX}/input/conus404-hourly-icechunk/Q2',
        data_format='zarr',
    ),
    Dataset(
        name='conus404-hourly-TD2',
        description='TD2 variable from CONUS404 hourly data in Icechunk format',
        bucket=SOURCE_COOP_BUCKET,
        prefix=f'{SOURCE_COOP_PREFIX}/input/conus404-hourly-icechunk/TD2',
        data_format='zarr',
    ),
    Dataset(
        name='conus404-hourly-PSFC',
        description='PSFC variable from CONUS404 hourly data in Icechunk format',
        bucket=SOURCE_COOP_BUCKET,
        prefix=f'{SOURCE_COOP_PREFIX}/input/conus404-hourly-icechunk/PSFC',
        data_format='zarr',
    ),
    Dataset(
        name='conus404-hourly-T2',
        description='T2 variable from CONUS404 hourly data in Icechunk format',
        bucket=SOURCE_COOP_BUCKET,
        prefix=f'{SOURCE_COOP_PREFIX}/input/conus404-hourly-icechunk/T2',
        data_format='zarr',
    ),
    Dataset(
        name='conus404-hourly-V10',
        description='V10 variable from CONUS404 hourly data in Icechunk format',
        bucket=SOURCE_COOP_BUCKET,
        prefix=f'{SOURCE_COOP_PREFIX}/input/conus404-hourly-icechunk/V10',
        data_format='zarr',
    ),
    Dataset(
        name='conus404-hourly-U10',
        description='U10 variable from CONUS404 hourly data in Icechunk format',
        bucket=SOURCE_COOP_BUCKET,
        prefix=f'{SOURCE_COOP_PREFIX}/input/conus404-hourly-icechunk/U10',
        data_format='zarr',
    ),
    Dataset(
        name='us-census-tracts',
        description='US Census Tracts',
        bucket=SOURCE_COOP_BUCKET,
        prefix=f'{SOURCE_COOP_PREFIX}/input/fire-risk/vector/census-tiger/tracts/tracts.parquet',
        data_format='geoparquet',
    ),
    # CONUS404 Fosberg Fire Weather Index (FFWI) datasets
    Dataset(
        name='conus404-ffwi',
        description='Fosberg Fire Weather Index (FFWI) on CONUS404 native grid',
        bucket=SOURCE_COOP_BUCKET,
        prefix=f'{SOURCE_COOP_PREFIX}/input/fire-risk/tensor/conus404-ffwi/fosberg-fire-weather-index.icechunk',
        data_format='zarr',
    ),
    Dataset(
        name='conus404-ffwi-p99',
        description='FFWI p99 (99th percentile) on CONUS404 native grid',
        bucket=SOURCE_COOP_BUCKET,
        prefix=f'{SOURCE_COOP_PREFIX}/input/fire-risk/tensor/conus404-ffwi/fosberg-fire-weather-index-p99.icechunk',
        data_format='zarr',
    ),
    Dataset(
        name='conus404-ffwi-p99-wind-direction-distribution',
        description='Wind direction distribution during FFWI p99 conditions on CONUS404 native grid',
        bucket=SOURCE_COOP_BUCKET,
        prefix=f'{SOURCE_COOP_PREFIX}/input/fire-risk/tensor/conus404-ffwi/fosberg-fire-weather-index-p99-wind-direction-distribution.icechunk',
        data_format='zarr',
    ),
    Dataset(
        name='conus404-ffwi-winds',
        description='Wind variables associated with FFWI computations on CONUS404 native grid',
        bucket=SOURCE_COOP_BUCKET,
        prefix=f'{SOURCE_COOP_PREFIX}/input/fire-risk/tensor/conus404-ffwi/winds.icechunk',
        data_format='zarr',
    ),
    Dataset(
        name='conus404-ffwi-p99-wind-direction-distribution-30m-4326',
        description='Wind direction distribution during FFWI p99 conditions reprojected to USFS wildfire risk geobox (EPSG:4326)',
        bucket=SOURCE_COOP_BUCKET,
        prefix=f'{SOURCE_COOP_PREFIX}/input/fire-risk/tensor/conus404-ffwi/fosberg-fire-weather-index-p99-wind-direction-distribution-30m-4326.icechunk',
        data_format='zarr',
    ),
    # USFS Scott et al. 2024 (RDS-2020-0016-02)
    Dataset(
        name='scott-et-al-2024',
        description='USFS Wildfire Risk to Communities (2nd Edition, RDS-2020-0016-02, EPSG:5070)',
        bucket=SOURCE_COOP_BUCKET,
        prefix=f'{SOURCE_COOP_PREFIX}/input/fire-risk/tensor/USFS/scott-et-al-2024/processed.icechunk',
        data_format='zarr',
    ),
    Dataset(
        name='scott-et-al-2024-30m-4326',
        description='USFS Wildfire Risk to Communities (2nd Edition, RDS-2020-0016-02, EPSG:4326, 30m)',
        bucket=SOURCE_COOP_BUCKET,
        prefix=f'{SOURCE_COOP_PREFIX}/input/fire-risk/tensor/USFS/scott-et-al-2024/processed-30m-4326.icechunk',
        data_format='zarr',
    ),
    # USFS Riley et al. 2025 (RDS-2025-0006)
    Dataset(
        name='riley-et-al-2025-2011-270m-5070',
        description='USFS Riley et al. 2025 2011 Climate Run (EPSG:5070)',
        bucket=SOURCE_COOP_BUCKET,
        prefix=f'{SOURCE_COOP_PREFIX}/input/fire-risk/tensor/USFS/riley-et-al-2025/2011-climate-run-270m-5070.icechunk',
        data_format='zarr',
    ),
    Dataset(
        name='riley-et-al-2025-2047-270m-5070',
        description='USFS Riley et al. 2025 2047 Climate Run (EPSG:5070)',
        bucket=SOURCE_COOP_BUCKET,
        prefix=f'{SOURCE_COOP_PREFIX}/input/fire-risk/tensor/USFS/riley-et-al-2025/2047-climate-run-270m-5070.icechunk',
        data_format='zarr',
    ),
    Dataset(
        name='riley-et-al-2025-2011-30m-4326',
        description='USFS Riley et al. 2025 2011 Climate Run (EPSG:4326, 30m)',
        bucket=SOURCE_COOP_BUCKET,
        prefix=f'{SOURCE_COOP_PREFIX}/input/fire-risk/tensor/USFS/riley-et-al-2025/2011-climate-run-30m-4326.icechunk',
        data_format='zarr',
    ),
    Dataset(
        name='riley-et-al-2025-2047-30m-4326',
        description='USFS Riley et al. 2025 2047 Climate Run (EPSG:4326, 30m)',
        bucket=SOURCE_COOP_BUCKET,
        prefix=f'{SOURCE_COOP_PREFIX}/input/fire-risk/tensor/USFS/riley-et-al-2025/2047-climate-run-30m-4326.icechunk',
        data_format='zarr',
    ),
    Dataset(
        name='dillon-et-al-2023-270m-5070',
        description='USFS Dillon et al. 2023 Wildfire Risk to Communities (EPSG:5070)',
        bucket=SOURCE_COOP_BUCKET,
        prefix=f'{SOURCE_COOP_PREFIX}/input/fire-risk/tensor/USFS/dillon-et-al-2023/processed-270m-5070.icechunk',
        data_format='zarr',
    ),
    Dataset(
        name='dillon-et-al-2023-30m-4326',
        description='USFS Dillon et al. 2023 Wildfire Risk to Communities (EPSG:4326, 30m)',
        bucket=SOURCE_COOP_BUCKET,
        prefix=f'{SOURCE_COOP_PREFIX}/input/fire-risk/tensor/USFS/dillon-et-al-2023/processed-30m-4326.icechunk',
        data_format='zarr',
    ),
    Dataset(
        name='calfire-fhsz-3310',
        description='California Fire Hazard Severity Zones (FHSZ) in EPSG 3310',
        bucket='carbonplan-ocr',
        prefix='input/fire-risk/tensor/calfire-fhsz/calfire-risk-raster-3310.icechunk',
        data_format='zarr',
    ),
    Dataset(
        name='calfire-fhsz-4326',
        description='California Fire Hazard Severity Zones (FHSZ) in EPSG 4326',
        bucket='carbonplan-ocr',
        prefix='input/fire-risk/tensor/calfire-fhsz/calfire-risk-raster-4326.icechunk',
        data_format='zarr',
    ),
]


catalog = Catalog(datasets=sorted(datasets, key=lambda x: x.name))
