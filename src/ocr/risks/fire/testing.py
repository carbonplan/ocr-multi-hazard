import os
import typing

import upath
import xarray as xr
from syrupy.data import SnapshotCollection
from syrupy.extensions.single_file import SingleFileSnapshotExtension
from syrupy.location import PyTestLocation
from syrupy.types import SerializableData, SnapshotIndex


class XarraySnapshotExtension(SingleFileSnapshotExtension):
    """Snapshot extension for xarray DataArrays and Datasets stored as zarr.

    Supports both local and remote (S3) storage via environment variable configuration:
    - SNAPSHOT_STORAGE_PATH: Base path for snapshots (local or s3://bucket/path)
      Default: s3://carbonplan-ocr/integration-tests/snapshots/ (set in tests/fire/conftest.py)

    Examples:
        # Use default S3 storage (no env var needed)
        pytest tests/fire/risks/test_fire_snapshots.py --snapshot-update

        # Override with local storage
        SNAPSHOT_STORAGE_PATH=tests/__snapshots__ pytest tests/

        # Override with different S3 bucket
        SNAPSHOT_STORAGE_PATH=s3://my-bucket/snapshots pytest tests/
    """

    file_extension = 'zarr'

    @classmethod
    def _get_base_snapshot_path(cls) -> upath.UPath | None:
        """Get the base snapshot storage path from environment or use default local path."""
        storage_path = os.environ.get('SNAPSHOT_STORAGE_PATH')
        if storage_path:
            return upath.UPath(storage_path)
        return None

    @classmethod
    def dirname(cls, *, test_location: PyTestLocation) -> str:
        """Return the directory for storing snapshots."""
        base_path = cls._get_base_snapshot_path()
        test_file = upath.UPath(test_location.filepath).stem

        if base_path:
            # Remote storage: use configured base path with test file subdirectory
            return str(upath.UPath(base_path) / test_file)
        # Local storage: use __snapshots__ dir next to test file
        return str(upath.UPath(test_location.filepath).parent / '__snapshots__')

    @classmethod
    def get_snapshot_name(cls, *, test_location: PyTestLocation, index: SnapshotIndex = 0) -> str:
        """Generate snapshot name based on test name.

        Sanitizes the test name to replace problematic characters (e.g., brackets from
        parametrized tests) with underscores for valid file paths.
        """
        test_name = test_location.testname
        # Replace brackets and other problematic characters with underscores
        sanitized_name = test_name.replace('[', '_').replace(']', '').replace('/', '_')
        if index == 0:
            return sanitized_name
        return f'{sanitized_name}.{index}'

    @classmethod
    def get_location(cls, *, test_location: PyTestLocation, index: SnapshotIndex = 0) -> str:
        """Get the full snapshot location path.

        Override to properly handle S3 paths using upath instead of os.path.join.
        """
        dirname = cls.dirname(test_location=test_location)
        basename = cls.get_snapshot_name(test_location=test_location, index=index)
        filename = f'{basename}.{cls.file_extension}'

        # Use upath for proper S3/remote path handling
        snapshot_path = upath.UPath(dirname) / filename
        return str(snapshot_path)

    @classmethod
    def _warn_on_snapshot_name(cls, *, snapshot_name: str, test_location: PyTestLocation) -> None:
        """Override to disable snapshot name validation warnings.

        The base class warns if snapshot name doesn't contain test name, but our
        naming convention intentionally uses just the test name for cleaner organization.
        """
        pass

    def serialize(self, data: SerializableData, **kwargs: typing.Any) -> typing.Any:
        """Convert DataArray to Dataset for consistent zarr storage. Returns the data unchanged."""
        if isinstance(data, xr.DataArray):
            return data.to_dataset(name='data')
        elif isinstance(data, xr.Dataset):
            return data
        raise TypeError(f'Expected xr.DataArray or xr.Dataset, got {type(data)}')

    def matches(
        self,
        *,
        serialized_data: typing.Any,
        snapshot_data: typing.Any,
    ) -> bool:
        """Approximate match; see `_mismatch`."""
        return snapshot_data is not None and _mismatch(serialized_data, snapshot_data) is None

    def read_snapshot_data_from_location(
        self, *, snapshot_location: str, snapshot_name: str, session_id: str
    ) -> xr.Dataset | None:
        """Read zarr snapshot from disk."""
        try:
            return xr.open_dataset(snapshot_location, engine='zarr', chunks={})
        except (OSError, FileNotFoundError, IsADirectoryError):
            return None

    @classmethod
    def write_snapshot_collection(cls, *, snapshot_collection: SnapshotCollection) -> None:
        """Write snapshot collection to zarr format (local or remote)."""
        filepath = snapshot_collection.location
        data = next(iter(snapshot_collection)).data

        snapshot_path = upath.UPath(filepath)
        if snapshot_path.exists():
            snapshot_path.fs.rm(snapshot_path.path, recursive=True)

        if isinstance(data, xr.Dataset):
            data.to_zarr(str(snapshot_path), mode='w')

    def diff_lines(
        self, serialized_data: typing.Any, snapshot_data: typing.Any
    ) -> typing.Iterator[str]:
        """Generate diff lines for test output."""
        error = _mismatch(serialized_data, snapshot_data)
        if error is None:
            return iter([])
        sep = '-------------------------------'
        return iter(
            [f'Snapshot comparison failed (rtol={RTOL}, atol={ATOL})', sep, 'Snapshot:']
            + str(snapshot_data).split('\n')
            + [sep, 'Serialized:']
            + str(serialized_data).split('\n')
            + [sep, 'Error:']
            + str(error).split('\n')
        )


# float32 tolerance; absorbs OpenCV/scipy differences between macOS and Linux.
RTOL = 1e-6
ATOL = 1e-8


def _mismatch(serialized: xr.Dataset, snapshot: xr.Dataset) -> AssertionError | None:
    """Return the comparison error, or None on match. Non-numeric data is compared exactly."""
    serialized, snapshot = serialized.compute(), snapshot.compute()
    try:
        try:
            xr.testing.assert_allclose(serialized, snapshot, rtol=RTOL, atol=ATOL)
        except TypeError:
            xr.testing.assert_equal(serialized, snapshot)
    except AssertionError as error:
        return error
    return None
