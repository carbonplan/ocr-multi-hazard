"""The ERA5 track files the CHAZ team shared in September 2026: 40 files, each 1951-2019 with 40
intensity members.

Every table made from them uses all FILES and carries NAME, so tables made from another number
of files have other names. We don't know whether all the files come from one run with the same
settings.

  positions  each file's times, positions and years without its winds, under
             validation/chaz/team, for the review notebooks (a whole file is 393 MB)
"""

from __future__ import annotations

import argparse

import fsspec
import xarray as xr

from ocr.risks.hurricane import store

FILES = 40
NAME = f'chaz-team-{FILES}-files'
OUT = 'validation/chaz/team'
POSITIONS = ['time', 'longitude', 'latitude', 'year']


def load(i: int) -> xr.Dataset:
    """Track file `i`, in memory."""
    with fsspec.open(f'{store.PUBLISHED_TRACKS}/global_2019_2ens{i:03d}_pre.nc', 'rb') as f:
        return xr.open_dataset(f, engine='scipy', decode_times=False).load()


def positions_key(i: int) -> str:
    return f'{OUT}/positions_{i:03d}.nc'


def positions(i: int) -> xr.Dataset:
    """Track file `i` without its winds and environment, in memory."""
    with xr.open_dataset(store.path(positions_key(i)), decode_times=False) as ds:
        return ds.load()


def save_positions() -> None:
    for i in range(FILES):
        local = store.CACHE / positions_key(i)
        local.parent.mkdir(parents=True, exist_ok=True)
        encoding = {name: {'zlib': True, 'complevel': 4} for name in POSITIONS}
        load(i)[POSITIONS].to_netcdf(local, encoding=encoding)
        print('positions of file', i, flush=True)
    store.push(
        keys=[positions_key(i) for i in range(FILES)], fragment='team-positions', replace=True
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('positions')
    p.parse_args()
    save_positions()


if __name__ == '__main__':
    main()
