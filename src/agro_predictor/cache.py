"""Manage cached raw MODIS tile files."""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

RAW_TIF_PATTERN: re.Pattern[str] = re.compile(
    r"TERRA_MODIS_(?P<tile>\d{6})_"
    r"(?P<band>NDVI|EVI|BLUE|RED|NIR|MIR|pixel_reliability)_"
    r"(?P<date>\d{4}-\d{2}-\d{2})\.tif"
)


@dataclass(frozen=True)
class PurgeResult:
    deleted: list[Path]
    kept: list[Path]
    bytes_freed: int


def purge_crop_year(
    cache_dir: Path,
    start_date: str,
    end_date: str,
    *,
    keep_tiles: Iterable[str] = (),
    dry_run: bool = False,
) -> PurgeResult:
    """Remove matching raw tiles in an inclusive date window."""
    if not cache_dir.is_dir():
        return PurgeResult(deleted=[], kept=[], bytes_freed=0)

    kept_tile_ids = set(keep_tiles)
    deleted: list[Path] = []
    kept: list[Path] = []
    bytes_freed = 0

    for path in cache_dir.iterdir():
        if not path.is_file():
            continue
        match = RAW_TIF_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        in_window = start_date <= match["date"] <= end_date
        if in_window and match["tile"] not in kept_tile_ids:
            bytes_freed += path.stat().st_size
            deleted.append(path)
        else:
            kept.append(path)

    deleted.sort()
    kept.sort()
    if not dry_run:
        for path in deleted:
            path.unlink()

    return PurgeResult(deleted=deleted, kept=kept, bytes_freed=bytes_freed)


def _parse_keep_tiles(value: str) -> tuple[str, ...]:
    return tuple(tile_id for tile_id in value.split(",") if tile_id)


def main(argv: list[str] | None = None) -> int:
    """Run the raw-cache management command-line interface."""
    parser = argparse.ArgumentParser(description="manage cached raw MODIS tiles")
    subparsers = parser.add_subparsers(dest="command", required=True)
    purge_parser = subparsers.add_parser("purge", help="purge raw tiles in a date window")
    purge_parser.add_argument("--start", required=True, help="inclusive start date (YYYY-MM-DD)")
    purge_parser.add_argument("--end", required=True, help="inclusive end date (YYYY-MM-DD)")
    purge_parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/mod13q1"))
    purge_parser.add_argument("--keep-tiles", type=_parse_keep_tiles, default=())
    purge_parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    result = purge_crop_year(
        args.cache_dir,
        args.start,
        args.end,
        keep_tiles=args.keep_tiles,
        dry_run=args.dry_run,
    )
    gigabytes_freed = result.bytes_freed / 1e9
    if args.dry_run:
        print(
            f"cache purge {args.start}..{args.end}: would delete {len(result.deleted)} files "
            f"and free {gigabytes_freed:.2f} GB"
        )
    else:
        print(
            f"cache purge {args.start}..{args.end}: deleted {len(result.deleted)} files "
            f"and freed {gigabytes_freed:.2f} GB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
