"""Create a map-class-stratified MapBiomas reference holdout."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window

from agro_predictor import areas, config, mapbiomas
from agro_predictor.geo import grid_cells
from agro_predictor.labels import LABELS_SCHEMA
from agro_predictor.runs import LegendEntry, load_manifest

_DRAW_COLUMNS = ["longitude", "latitude", "map_label", "row", "col"]
_OUTPUT_COLUMNS = [*LABELS_SCHEMA, "map_label", "purity", "mapbiomas_code"]


def _add_to_reservoir(
    reservoir: list[tuple[int, int]],
    position: tuple[int, int],
    seen: int,
    capacity: int,
    rng: np.random.Generator,
) -> None:
    if len(reservoir) < capacity:
        reservoir.append(position)
        return

    replacement = int(rng.integers(seen))
    if replacement < capacity:
        reservoir[replacement] = position


def _build_buffer_exclusion(
    training_points: np.ndarray,
    buffer_m: float,
) -> tuple[set[tuple[int, int]], float]:
    points = np.asarray(training_points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("training_points must have shape (n, 2)")

    # This treats longitude spacing as equal to latitude spacing. Across Brazil this is off by
    # roughly a factor of up to 1.1, causing slight east-west over- or under-exclusion.
    fine_deg = buffer_m / 111_000.0
    if len(points) == 0:
        return set(), fine_deg

    cell_cols, cell_rows = grid_cells(points[:, 0], points[:, 1], fine_deg)
    occupied = set(zip(cell_cols.tolist(), cell_rows.tolist(), strict=True))
    return occupied, fine_deg


def _buffer_exclusion_mask(
    longitudes: np.ndarray,
    latitudes: np.ndarray,
    occupied_cells: set[tuple[int, int]],
    fine_deg: float,
) -> np.ndarray:
    if not occupied_cells:
        return np.zeros(len(longitudes), dtype=bool)

    cell_cols, cell_rows = grid_cells(longitudes, latitudes, fine_deg)
    excluded = np.zeros(len(longitudes), dtype=bool)
    # The 3x3 lookup intentionally over-excludes diagonal candidates beyond the true radius,
    # by up to about 1.4x buffer_m in the corner case.
    for col_offset in (-1, 0, 1):
        for row_offset in (-1, 0, 1):
            excluded |= np.fromiter(
                (
                    (int(col + col_offset), int(row + row_offset)) in occupied_cells
                    for col, row in zip(cell_cols, cell_rows, strict=True)
                ),
                dtype=bool,
                count=len(cell_cols),
            )
    return excluded


def draw_map_stratified_points(
    class_tif: Path,
    legend: Sequence[LegendEntry],
    *,
    per_class: int,
    seed: int,
    excluded_cells: set[tuple[int, int]] = frozenset(),
    training_points: np.ndarray | None = None,
    buffer_m: float = 1000.0,
    cell_deg: float = 0.5,
    oversample: int = 20,
) -> pd.DataFrame:
    """Draw a uniform-random reference sample of pixel centres per mapped class."""
    if per_class < 0:
        raise ValueError("per_class must be non-negative")
    if oversample < 1:
        raise ValueError("oversample must be at least 1")
    if buffer_m <= 0:
        raise ValueError("buffer_m must be positive")
    if cell_deg <= 0:
        raise ValueError("cell_deg must be positive")

    candidate_count = per_class * oversample
    rng = np.random.default_rng(seed)
    entries = [entry for entry in legend]
    buffer_cells: set[tuple[int, int]] = set()
    fine_deg = buffer_m / 111_000.0
    if training_points is not None:
        buffer_cells, fine_deg = _build_buffer_exclusion(training_points, buffer_m)
    buffer_rejections = 0
    cell_rejections = 0

    with rasterio.open(class_tif) as src:
        if src.crs is None:
            raise ValueError(f"Class raster has no CRS: {class_tif}")

        active_entries = [entry for entry in entries if entry.code != src.nodata]
        reservoirs = {entry.code: [] for entry in active_entries}
        seen = {entry.code: 0 for entry in active_entries}

        for _, window in src.block_windows(1):
            values = src.read(1, window=window)
            for entry in active_entries:
                matches = np.argwhere(values == entry.code)
                for local_row, local_col in matches:
                    code = entry.code
                    seen[code] += 1
                    position = (
                        int(window.row_off + local_row),
                        int(window.col_off + local_col),
                    )
                    _add_to_reservoir(reservoirs[code], position, seen[code], candidate_count, rng)

        rows = []
        for entry in active_entries:
            candidates = reservoirs[entry.code]
            selected_count = 0
            if candidates:
                order = rng.permutation(len(candidates))
                candidate_rows = [candidates[index][0] for index in order]
                candidate_cols = [candidates[index][1] for index in order]
                xs, ys = src.xy(candidate_rows, candidate_cols)
                if src.crs.is_geographic:
                    longitudes, latitudes = list(xs), list(ys)
                else:
                    longitudes, latitudes = warp_transform(src.crs, "EPSG:4326", list(xs), list(ys))

                longitude_array = np.asarray(longitudes)
                latitude_array = np.asarray(latitudes)
                cell_cols, cell_rows = grid_cells(longitude_array, latitude_array, cell_deg)
                cell_excluded = np.fromiter(
                    (
                        (int(cell_col), int(cell_row)) in excluded_cells
                        for cell_col, cell_row in zip(cell_cols, cell_rows, strict=True)
                    ),
                    dtype=bool,
                    count=len(cell_cols),
                )
                buffer_excluded = _buffer_exclusion_mask(
                    longitude_array,
                    latitude_array,
                    buffer_cells,
                    fine_deg,
                )
                cell_rejections += int(cell_excluded.sum())
                buffer_rejections += int(buffer_excluded.sum())
                for longitude, latitude, row, col, rejected_by_cell, rejected_by_buffer in zip(
                    longitudes,
                    latitudes,
                    candidate_rows,
                    candidate_cols,
                    cell_excluded,
                    buffer_excluded,
                    strict=True,
                ):
                    if rejected_by_cell or rejected_by_buffer:
                        continue
                    rows.append(
                        {
                            "longitude": longitude,
                            "latitude": latitude,
                            "map_label": entry.name,
                            "row": row,
                            "col": col,
                        }
                    )
                    selected_count += 1
                    if selected_count >= per_class:
                        break

            if selected_count < per_class:
                shortfall = per_class - selected_count
                print(
                    f"warning: {entry.name} is short by {shortfall} sample(s) "
                    f"({selected_count}/{per_class})",
                    file=sys.stderr,
                )

    result = pd.DataFrame(rows, columns=_DRAW_COLUMNS)
    result.attrs["exclusion_rejections"] = {
        "buffer": buffer_rejections,
        "cells": cell_rejections,
    }
    return result


def label_from_mapbiomas(
    points: pd.DataFrame,
    uf: str,
    year: int,
    *,
    purity_min: float = 0.6,
    mapbiomas_open=rasterio.open,
) -> pd.DataFrame:
    """Label each point from the MapBiomas Collection 10 COG for ``year``."""
    if not 0 <= purity_min <= 1:
        raise ValueError("purity_min must be between 0 and 1")

    class_map = mapbiomas.class_map_for_state(uf)
    kept_positions = []
    labels = []
    purities = []
    modal_codes = []
    url = mapbiomas.MAPBIOMAS_URL.format(year=year)

    with mapbiomas_open(url) as src:
        for position, point in enumerate(points.itertuples(index=False)):
            center_row, center_col = rasterio.transform.rowcol(
                src.transform, point.longitude, point.latitude
            )
            row_start = max(0, min(src.height, center_row - mapbiomas.BLOCK // 2))
            row_stop = max(
                0,
                min(src.height, center_row - mapbiomas.BLOCK // 2 + mapbiomas.BLOCK),
            )
            col_start = max(0, min(src.width, center_col - mapbiomas.BLOCK // 2))
            col_stop = max(
                0,
                min(src.width, center_col - mapbiomas.BLOCK // 2 + mapbiomas.BLOCK),
            )
            if row_start >= row_stop or col_start >= col_stop:
                continue

            block = src.read(
                1,
                window=Window(
                    col_start,
                    row_start,
                    col_stop - col_start,
                    row_stop - row_start,
                ),
            )
            if block.size == 0:
                continue

            raw_codes, raw_counts = np.unique(block, return_counts=True)
            label_counts: dict[str, int] = {}
            codes_for_label: dict[str, list[tuple[int, int]]] = {}
            for raw_code, raw_count in zip(raw_codes, raw_counts, strict=True):
                raw_code_int = int(raw_code)
                label = class_map.get(raw_code_int)
                if label is None:
                    continue
                count = int(raw_count)
                label_counts[label] = label_counts.get(label, 0) + count
                codes_for_label.setdefault(label, []).append((raw_code_int, count))

            if not label_counts:
                continue
            majority_label = max(label_counts, key=label_counts.get)
            purity = label_counts[majority_label] / block.size
            if purity < purity_min:
                continue

            modal_code = max(codes_for_label[majority_label], key=lambda item: item[1])[0]
            kept_positions.append(position)
            labels.append(majority_label)
            purities.append(float(purity))
            modal_codes.append(modal_code)

    result = points.iloc[kept_positions].copy()
    result["label"] = labels
    result["purity"] = purities
    result["mapbiomas_code"] = modal_codes
    return result


def _resolve_class_raster(run_dir: Path) -> Path:
    clipped = run_dir / f"{run_dir.name}_class_mosaic_clipped.tif"
    return clipped if clipped.exists() else areas.find_or_build_mosaic(run_dir)


def _resolve_training_csv(
    run_dir: Path,
    explicit_path: Path | None,
    uf: str,
    start_date: str,
    end_date: str,
) -> Path:
    if explicit_path is not None:
        return explicit_path

    training_manifest = run_dir / "training_manifest.json"
    if training_manifest.exists():
        try:
            payload = json.loads(training_manifest.read_text(encoding="utf-8"))
            return Path(payload["merged"]["path"])
        except (json.JSONDecodeError, KeyError, TypeError, OSError) as error:
            raise ValueError(f"Could not read {training_manifest}: {error}") from error

    training_points = run_dir / "training_points.csv"
    if training_points.exists():
        return training_points

    filename = f"mapbiomas_{uf.lower()}_{start_date}_{end_date}_train.csv"
    return config.LABELS_DIR / filename


def _training_points_from_csv(path: Path) -> np.ndarray:
    if not path.exists():
        print(
            f"warning: training CSV not found at {path}; no training points will be excluded",
            file=sys.stderr,
        )
        return np.empty((0, 2), dtype=float)

    training = pd.read_csv(path)
    missing = {"longitude", "latitude"} - set(training.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"Training CSV {path} is missing required column(s): {missing_text}")

    return training.loc[:, ["longitude", "latitude"]].to_numpy(dtype=float)


def _excluded_cells_from_points(
    training_points: np.ndarray,
    cell_deg: float = 0.5,
) -> set[tuple[int, int]]:
    cols, rows = grid_cells(training_points[:, 0], training_points[:, 1], cell_deg)
    return set(zip(cols.tolist(), rows.tolist(), strict=True))


def _print_summary(
    drawn: pd.DataFrame,
    kept: pd.DataFrame,
    legend: Sequence[LegendEntry],
) -> None:
    drawn_counts = drawn["map_label"].value_counts().to_dict()
    kept_counts = kept["map_label"].value_counts().to_dict()
    print(
        "Drawn per map class:",
        {entry.name: int(drawn_counts.get(entry.name, 0)) for entry in legend},
    )
    print(
        "Kept per map class:", {entry.name: int(kept_counts.get(entry.name, 0)) for entry in legend}
    )
    if kept.empty:
        print("Purity: no rows kept")
        return

    purity = kept["purity"]
    print(
        "Purity: "
        f"min={purity.min():.3f}, median={purity.median():.3f}, "
        f"mean={purity.mean():.3f}, max={purity.max():.3f}"
    )


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def _purity(value: str) -> float:
    parsed = float(value)
    if not 0 <= parsed <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create a map-class-stratified MapBiomas reference holdout."
    )
    parser.add_argument("--run", required=True, help="run directory name under output/")
    parser.add_argument("--state", required=True, help="two-letter state code (UF)")
    parser.add_argument("--per-class", type=_positive_int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-csv", type=Path)
    parser.add_argument(
        "--exclusion",
        choices=("buffer", "cells", "both"),
        default="buffer",
        help="training-point exclusion mode (default: buffer)",
    )
    parser.add_argument(
        "--buffer-m",
        type=_positive_float,
        default=1000.0,
        help="training-point buffer in metres (default: 1000)",
    )
    parser.add_argument("--purity-min", type=_purity, default=0.6)
    parser.add_argument("--out", type=Path)
    return parser


def main(argv=None) -> int:
    """Create and write a map-stratified reference holdout CSV."""
    args = _parser().parse_args(argv)
    run_dir = config.OUTPUT_ROOT / args.run
    if not run_dir.is_dir():
        print(f"error: run directory not found: {run_dir}", file=sys.stderr)
        return 1

    try:
        manifest = load_manifest(run_dir)
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    if not manifest.start_date or not manifest.end_date:
        print(
            f"error: run manifest in {run_dir} is missing start_date or end_date", file=sys.stderr
        )
        return 1

    try:
        class_tif = _resolve_class_raster(run_dir)
        training_csv = _resolve_training_csv(
            run_dir,
            args.train_csv,
            args.state.upper(),
            manifest.start_date,
            manifest.end_date,
        )
        training_coordinates = _training_points_from_csv(training_csv)
        training_points = training_coordinates if args.exclusion in {"buffer", "both"} else None
        excluded_cells = (
            _excluded_cells_from_points(training_coordinates)
            if args.exclusion in {"cells", "both"}
            else set()
        )
        drawn = draw_map_stratified_points(
            class_tif,
            manifest.legend,
            per_class=args.per_class,
            seed=args.seed,
            excluded_cells=excluded_cells,
            training_points=training_points,
            buffer_m=args.buffer_m,
        )
        print(f"Exclusion mode: {args.exclusion}")
        rejection_counts = drawn.attrs["exclusion_rejections"]
        if args.exclusion in {"buffer", "both"}:
            print(f"Buffer exclusion rejected {rejection_counts['buffer']} candidate(s)")
        if args.exclusion in {"cells", "both"}:
            print(f"Cell exclusion rejected {rejection_counts['cells']} candidate(s)")
        mapbiomas_year = mapbiomas.stability_years_for(config.crop_year_end(manifest.end_date))[1]
        kept = label_from_mapbiomas(
            drawn,
            args.state.upper(),
            mapbiomas_year,
            purity_min=args.purity_min,
        )
    except (OSError, RuntimeError, ValueError, rasterio.errors.RasterioError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    output = kept.copy()
    output["start_date"] = manifest.start_date
    output["end_date"] = manifest.end_date
    output = output.loc[:, _OUTPUT_COLUMNS]

    _print_summary(drawn, kept, manifest.legend)
    output_path = args.out or config.LABELS_DIR / f"mapstrat_{manifest.name}.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(f"Wrote {len(output)} rows to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
