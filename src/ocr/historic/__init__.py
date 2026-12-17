"""Helpers shared by the historic sources."""

import hashlib
import urllib.request
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from importlib import metadata as importlib_metadata
from pathlib import Path

import obstore
import typer

from ocr.config import StorageConfig
from ocr.duck import duckdb_connect
from ocr.geoparquet import kv_metadata

# pyproject.toml [tool.setuptools_scm] fallback_version: what a build without repository metadata reports.
SCM_FALLBACK_VERSION = '999'


def source_date(last_modified: str | None, *, today: date | None = None) -> date:
    """The HTTP Last-Modified header's date (in UTC), or `today` when the header is missing."""
    if not last_modified:
        return today or datetime.now(UTC).date()
    return parsedate_to_datetime(last_modified).astimezone(UTC).date()


def ocr_version() -> str:
    """The ocr version, whose commit also pins tiled-geoparquet in pyproject.toml."""
    version = importlib_metadata.version('ocr')
    return f'unknown ({version})' if version == SCM_FALLBACK_VERSION else version


def download(url: str, dest: Path) -> tuple[str, str | None]:
    """Stream `url` to `dest`; returns its sha256 and Last-Modified header (None if absent)."""
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=300) as resp, dest.open('wb') as f:
        last_modified = resp.headers.get('Last-Modified')
        while chunk := resp.read(1 << 20):
            digest.update(chunk)
            f.write(chunk)
    return digest.hexdigest(), last_modified


def mirror(zip_path: Path, key: str) -> None:
    """Upload the raw zip to `key` unless it is already there. Mirrors are never overwritten."""
    if not StorageConfig().exists(key):
        obstore.put(StorageConfig().object_store(), key, zip_path)
        typer.echo(f'mirrored {key}')


def built_from_sha256(key: str, field: str) -> str | None:
    """The source zip's sha256 recorded as metadata `field` in the output at `key`
    (reads only the parquet footer)."""
    with duckdb_connect() as con:
        return kv_metadata(con, StorageConfig().uri(key)).get(field)
