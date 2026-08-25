"""List, download, and remove monthly timelapse source assets."""

from dataclasses import dataclass
from pathlib import Path

from agro_predictor import config, prefetch
from agro_predictor.timelapse import months

TIMELAPSE_BANDS = ("EVI", "pixel_reliability")


class NoAssetsPublished(RuntimeError):
    pass


@dataclass(frozen=True)
class FetchResult:
    month: str
    dates: tuple[str, ...]
    tiles: tuple[str, ...]
    downloaded: int
    missing_items: tuple[str, ...]


def list_month_assets(month: str, roi=None) -> list[dict]:
    """List the EVI and reliability assets for one calendar month."""
    dates = months.composite_dates_for_month(month)
    if not dates:
        raise ValueError(f"Month {month!r} is outside the collection coverage")

    bbox = (
        config.BRAZIL_BBOX["lon_min"],
        config.BRAZIL_BBOX["lat_min"],
        config.BRAZIL_BBOX["lon_max"],
        config.BRAZIL_BBOX["lat_max"],
    )
    try:
        assets = prefetch.list_assets(
            "mod13q1-6.1",
            bbox,
            dates[0].isoformat(),
            dates[-1].isoformat(),
            TIMELAPSE_BANDS,
        )
    except RuntimeError as exc:
        raise NoAssetsPublished(str(exc)) from exc
    if roi is not None:
        assets = prefetch.filter_assets_to_roi(assets, roi)

    expected_dates = {date.isoformat() for date in dates}
    return [asset for asset in assets if asset["date"] in expected_dates]


def _missing_items(assets: list[dict], dates: tuple[str, ...]) -> tuple[str, ...]:
    tiles = {asset["tile"] for asset in assets}
    listed = {(asset["tile"], asset["band"], asset["date"]) for asset in assets}
    expected = {
        (tile, band, date)
        for tile in tiles
        for band in TIMELAPSE_BANDS
        for date in dates
    }
    return tuple(sorted(f"{tile}/{band}/{date}" for tile, band, date in expected - listed))


def fetch_month(
    month: str,
    cache_dir: Path = config.TIMELAPSE_CACHE_DIR,
    roi=None,
) -> FetchResult:
    """Download and verify every listed source asset for one month."""
    assets = list_month_assets(month, roi)
    cache_dir = Path(cache_dir)
    prefetch._download_missing_assets(assets, cache_dir)

    corrupt = prefetch._remove_corrupt_files(assets, cache_dir)
    if corrupt:
        prefetch._download_missing_assets(corrupt, cache_dir)
        still_corrupt = prefetch._remove_corrupt_files(corrupt, cache_dir)
        if still_corrupt:
            names = ", ".join(
                prefetch._destination_path(asset, cache_dir).name for asset in still_corrupt
            )
            raise RuntimeError(f"GeoTIFF integrity check failed after retry: {names}")

    dates = tuple(
        date.isoformat() for date in sorted(months.composite_dates_for_month(month))
    )
    tiles = tuple(sorted({asset["tile"] for asset in assets}))
    downloaded = sum(
        prefetch._destination_path(asset, cache_dir).exists() for asset in assets
    )
    return FetchResult(
        month=month,
        dates=dates,
        tiles=tiles,
        downloaded=downloaded,
        missing_items=_missing_items(assets, dates),
    )


def delete_month_tiles(month: str, cache_dir: Path) -> int:
    """Delete only cached timelapse bands belonging to one month."""
    deleted = 0
    cache_dir = Path(cache_dir)
    dates = (date.isoformat() for date in months.composite_dates_for_month(month))
    for date in dates:
        for band in TIMELAPSE_BANDS:
            for path in cache_dir.glob(f"TERRA_MODIS_*_{band}_{date}.tif"):
                if not path.is_file():
                    continue
                path.unlink()
                deleted += 1
    return deleted
