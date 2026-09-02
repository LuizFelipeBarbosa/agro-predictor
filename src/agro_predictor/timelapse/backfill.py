"""Manifest-driven orchestration for monthly timelapse backfills."""

import logging
import shutil
import sys
from collections.abc import Callable
from concurrent.futures import Executor, ProcessPoolExecutor
from datetime import date, timedelta

from agro_predictor import config
from agro_predictor.timelapse import composite, fetch, grid, manifest, months
from agro_predictor.timelapse.grid import GridSpec
from agro_predictor.timelapse.render import composite_path, render_range

log = logging.getLogger(__name__)

MIN_FREE_BYTES = 10 * 1024**3


def _configure_worker_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)


def month_is_open(month: str, today: date | None = None) -> bool:
    """Return whether BDC may still be receiving composites for ``month``."""
    composite_dates = months.composite_dates_for_month(month)
    if not composite_dates:
        raise ValueError(f"Month {month!r} has no composite dates")
    return composite_dates[-1] + timedelta(days=16) > (
        today or date.today()  # noqa: DTZ011 -- the interface specifies local calendar date
    )


def process_month(
    month: str,
    grid: GridSpec,
    *,
    keep_tiles: bool = False,
    force: bool = False,
) -> str:
    """Fetch, composite, verify, and optionally clean up one month."""
    month_manifest = manifest.load_manifest(month, grid.grid_id)
    composite_stage = month_manifest.data["stages"].get("composite", {})
    if (
        not force
        and composite_stage.get("state") == "done"
        and manifest.artifact_ok(month_manifest, "composite")
    ):
        log.info(f"{month}: done (skipped)")
        return "done"

    config.TIMELAPSE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(config.TIMELAPSE_CACHE_DIR).free
    if free_bytes < MIN_FREE_BYTES:
        raise RuntimeError(
            f"Insufficient free space at {config.TIMELAPSE_CACHE_DIR}: "
            f"{free_bytes} bytes free, {MIN_FREE_BYTES} bytes required"
        )

    try:
        result = fetch.fetch_month(month, config.TIMELAPSE_CACHE_DIR)
    except fetch.NoAssetsPublished:
        if not month_is_open(month):
            raise
        log.info(f"{month}: open, no composites published yet; skipping")
        manifest.mark_stage(month_manifest, "fetch", state="pending")
        return "open"

    month_manifest.data["composite_dates"] = list(result.dates)
    manifest.mark_stage(
        month_manifest,
        "fetch",
        state="done",
        tiles=list(result.tiles),
        missing_items=list(result.missing_items),
        downloaded=result.downloaded,
    )

    destination = composite_path(month)
    stats = composite.build_month_composite(
        month,
        grid,
        config.TIMELAPSE_CACHE_DIR,
        destination,
    )
    if not composite.verify_composite(destination, grid):
        raise RuntimeError(f"Composite verification failed for {month}: {destination}")

    if month_is_open(month):
        state = "open"
    elif result.missing_items:
        state = "partial"
    else:
        state = "done"
    manifest.mark_stage(
        month_manifest,
        "composite",
        state=state,
        path=str(destination),
        size=destination.stat().st_size,
        valid_px_frac=stats.valid_px_frac,
        tiles_included=list(stats.tiles_included),
    )

    if not keep_tiles:
        deleted = fetch.delete_month_tiles(month, config.TIMELAPSE_CACHE_DIR)
        manifest.mark_stage(
            month_manifest,
            "tiles_deleted",
            state="done",
            count=deleted,
        )

    log.info(
        f"{month}: {state} valid_px_frac={stats.valid_px_frac:.3f} "
        f"tiles={len(stats.tiles_included)}"
    )
    return state


def run_backfill(
    months: list[str],
    *,
    ufs: tuple[str, ...] = (),
    render: bool = True,
    keep_tiles: bool = False,
    style: str = "natural",
    force: bool = False,
    workers: int = 1,
    pool_factory: Callable[..., Executor] = ProcessPoolExecutor,
) -> None:
    """Process a sequence of months, then render the entire range once."""
    if workers < 1:
        raise ValueError("workers must be at least 1")

    national_grid = grid.load_grid()
    if workers == 1:
        for month in months:
            process_month(month, national_grid, keep_tiles=keep_tiles, force=force)
    else:
        with pool_factory(workers, initializer=_configure_worker_logging) as pool:
            futures = [
                pool.submit(
                    process_month,
                    month,
                    national_grid,
                    keep_tiles=keep_tiles,
                    force=force,
                )
                for month in months
            ]
            for future in futures:
                future.result()

    if render:
        targets = {"national"} | ({"uf"} if ufs else set())
        render_range(months, targets=targets, ufs=ufs, style_name=style)
