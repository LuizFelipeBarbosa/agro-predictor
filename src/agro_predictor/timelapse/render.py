"""Render gap-filled monthly EVI composites as national and state frames."""

import logging
import os
import tempfile
from collections.abc import Collection
from datetime import date
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

from agro_predictor import config
from agro_predictor.timelapse.annotate import (
    CounterSeries,
    load_counter,
    overlay_boundaries,
    stamp_counter,
    stamp_month,
)
from agro_predictor.timelapse.grid import (
    GridSpec,
    boundary_overlay,
    load_grid,
    national_mask,
    state_mask,
    state_window,
)
from agro_predictor.timelapse.manifest import load_manifest, save_manifest
from agro_predictor.timelapse.styles import OUTSIDE_COLOR, STYLES, Style

log = logging.getLogger(__name__)


class FillState:
    """Carry the most recent EVI observation forward for a bounded number of months."""

    _NEVER_OBSERVED = np.iinfo(np.uint16).max

    def __init__(
        self,
        grid: GridSpec,
        max_age_months: int = 12,
        shape: tuple[int, int] | None = None,
    ):
        if not 0 <= max_age_months < self._NEVER_OBSERVED - 1:
            raise ValueError("max_age_months must be between 0 and 65533")
        self.grid = grid
        self.max_age_months = max_age_months
        if shape is None:
            shape = (grid.height, grid.width)
        self._filled = np.full(shape, grid.nodata, dtype=np.int16)
        self._age = np.full(shape, self._NEVER_OBSERVED, dtype=np.uint16)

    def update(self, composite: np.ndarray) -> None:
        """Incorporate one monthly composite and age carried observations."""
        if composite.shape != self._filled.shape:
            raise ValueError(
                f"composite shape {composite.shape} does not match grid shape {self._filled.shape}"
            )

        observed = composite != self.grid.nodata
        known_missing = ~observed & (self._age != self._NEVER_OBSERVED)
        ages = self._age[known_missing]
        self._age[known_missing] = np.minimum(ages + 1, self.max_age_months + 1)
        self._filled[observed] = composite[observed]
        self._age[observed] = 0

    @property
    def filled(self) -> np.ndarray:
        """Return the last observed EVI value for every pixel."""
        return self._filled

    @property
    def valid(self) -> np.ndarray:
        """Return pixels observed no more than ``max_age_months`` ago."""
        return self._age <= self.max_age_months


def composite_path(month: str) -> Path:
    """Return the monthly composite GeoTIFF path."""
    return config.TIMELAPSE_ROOT / "composites" / f"{month}.tif"


def national_frame_paths(month: str, style: str) -> tuple[Path, Path]:
    """Return the annotated and no-boundaries national frame paths."""
    directory = config.OUTPUT_ROOT / "timelapse" / "frames" / "national" / style
    return directory / f"{month}.png", directory / f"{month}_nb.png"


def state_frame_path(month: str, uf: str, style: str) -> Path:
    """Return one state's transparent frame path."""
    return config.OUTPUT_ROOT / "timelapse" / "frames" / "uf" / uf.upper() / style / f"{month}.png"


def _save_png_atomic(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        img.save(temporary_path, format="PNG")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _read_composite(path: Path) -> np.ndarray:
    with rasterio.open(path) as source:
        return source.read(1).astype(np.int16, copy=False)


def _preceding_months(month: str, count: int = 12) -> list[str]:
    year_text, month_text = month.split("-")
    current = date(int(year_text), int(month_text), 1)
    preceding = []
    for _ in range(count):
        if current.month == 1:
            current = date(current.year - 1, 12, 1)
        else:
            current = date(current.year, current.month - 1, 1)
        preceding.append(current.strftime("%Y-%m"))
    return list(reversed(preceding))


def _trim_even(array: np.ndarray) -> np.ndarray:
    height = array.shape[0] - array.shape[0] % 2
    width = array.shape[1] - array.shape[1] % 2
    return array[:height, :width]


def _crop_to_shape(array: np.ndarray, shape: tuple[int, int], name: str) -> np.ndarray:
    if array.shape[0] < shape[0] or array.shape[1] < shape[1]:
        raise ValueError(f"{name} shape {array.shape} is smaller than frame shape {shape}")
    return array[: shape[0], : shape[1]]


def _annotate_national(
    img: Image.Image,
    month: str,
    annotations: Collection[str],
    counter: CounterSeries | None,
) -> None:
    if "stamp" in annotations:
        stamp_month(img, month)
    if "counter" in annotations and counter is not None:
        stamp_counter(img, month, counter)


def _render_national_frames(
    *,
    month: str,
    grid: GridSpec,
    fill: FillState,
    style: Style,
    paths: tuple[Path, Path],
    annotations: Collection[str],
    counter: CounterSeries | None,
    force: bool,
) -> None:
    annotated_path, no_boundaries_path = paths
    render_annotated = force or not annotated_path.exists()
    render_no_boundaries = force or not no_boundaries_path.exists()
    if not render_annotated and not render_no_boundaries:
        return

    decimation = max(1, round(grid.width / 2160))
    evi = _trim_even(fill.filled[::decimation, ::decimation])
    valid = _crop_to_shape(
        fill.valid[::decimation, ::decimation], evi.shape, "decimated validity mask"
    )
    rgb = style.rgb(evi, valid)
    land = _crop_to_shape(national_mask(grid, decimation), evi.shape, "national mask")
    rgb[~land] = OUTSIDE_COLOR

    if render_no_boundaries:
        no_boundaries = Image.fromarray(rgb.copy(), mode="RGB")
        _annotate_national(no_boundaries, month, annotations, counter)
        _save_png_atomic(no_boundaries, no_boundaries_path)

    if render_annotated:
        annotated = Image.fromarray(rgb.copy(), mode="RGB")
        if "boundaries" in annotations:
            alpha = _crop_to_shape(
                boundary_overlay(grid, decimation), evi.shape, "boundary overlay"
            )
            overlay_boundaries(annotated, alpha)
        _annotate_national(annotated, month, annotations, counter)
        _save_png_atomic(annotated, annotated_path)


def _render_state_frame(
    *,
    month: str,
    uf: str,
    grid: GridSpec,
    fill: FillState,
    style: Style,
    path: Path,
    annotations: Collection[str],
    force: bool,
) -> None:
    if path.exists() and not force:
        return

    window = state_window(grid, uf)
    row_start = int(window.row_off)
    row_stop = row_start + int(window.height)
    column_start = int(window.col_off)
    column_stop = column_start + int(window.width)
    values = fill.filled[row_start:row_stop, column_start:column_stop]
    valid = fill.valid[row_start:row_stop, column_start:column_stop]
    mask = state_mask(grid, uf)
    if mask.shape != values.shape:
        raise ValueError(
            f"state mask shape {mask.shape} does not match window shape {values.shape}"
        )

    rgb = style.rgb(values, valid)
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    eroded = mask & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    edge = mask & ~eroded
    rgb[edge] = (60, 60, 65)
    alpha = np.where(mask, 255, 0).astype(np.uint8)
    rgba = np.dstack((rgb, alpha))
    img = Image.fromarray(rgba, mode="RGBA")
    if "stamp" in annotations:
        before_rgb = np.array(img)[..., :3]
        stamp_month(img, month, corner="bottom-right")
        stamped = np.array(img)
        changed = np.any(stamped[..., :3] != before_rgb, axis=-1)
        stamped[..., 3] = np.where(changed, 255, alpha)
        img = Image.fromarray(stamped, mode="RGBA")
    _save_png_atomic(img, path)


def render_range(
    months: list[str],
    *,
    targets: set[str],
    ufs: tuple[str, ...] = (),
    style_name: str = "natural",
    annotations: Collection[str] = frozenset({"stamp", "counter", "boundaries"}),
    force: bool = False,
) -> None:
    """Render requested national and state targets for a sequence of months."""
    if not months or not targets:
        return

    grid = load_grid()
    style = STYLES[style_name]
    fill = FillState(grid)
    for warmup_month in _preceding_months(months[0]):
        path = composite_path(warmup_month)
        if path.exists():
            fill.update(_read_composite(path))

    counter = None
    if "counter" in annotations:
        counter = load_counter(config.TIMELAPSE_ROOT / "counter.json")

    for month in months:
        path = composite_path(month)
        if not path.exists():
            log.info(f"Composite missing for {month}; skipping frame rendering")
            continue

        fill.update(_read_composite(path))
        manifest = load_manifest(month, grid.grid_id)

        if "national" in targets:
            paths = national_frame_paths(month, style_name)
            _render_national_frames(
                month=month,
                grid=grid,
                fill=fill,
                style=style,
                paths=paths,
                annotations=annotations,
                counter=counter,
                force=force,
            )
            render_stages = (
                manifest.data["stages"].setdefault("render", {}).setdefault(style_name, {})
            )
            render_stages["national"] = True
            render_stages["national_nb"] = True
            save_manifest(manifest)

        if "uf" in targets:
            for uf in ufs:
                normalized_uf = uf.upper()
                output_path = state_frame_path(month, normalized_uf, style_name)
                _render_state_frame(
                    month=month,
                    uf=normalized_uf,
                    grid=grid,
                    fill=fill,
                    style=style,
                    path=output_path,
                    annotations=annotations,
                    force=force,
                )
                render_stages = (
                    manifest.data["stages"].setdefault("render", {}).setdefault(style_name, {})
                )
                render_stages[f"uf.{normalized_uf}"] = True
                save_manifest(manifest)
