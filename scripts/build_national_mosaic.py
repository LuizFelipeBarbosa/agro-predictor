#!/usr/bin/env python3
"""Assemble per-state classified rasters into a national crop-year mosaic."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import rasterio
from rasterio.coords import BoundingBox
from rasterio.crs import CRS
from rasterio.transform import from_origin

from agro_predictor import benchmarks, config, geo, runs

PX = geo.MODIS_PIXEL_SIZE_M
CANNED_ROTATION_CLASSES = frozenset(
    {"Soy_Corn", "Soy_Cotton", "Soy_Fallow", "Soy_Millet", "Soy_Sorghum"}
)


class StateInput(NamedTuple):
    uf: str
    run_dir: Path
    raster_path: Path
    bounds: BoundingBox
    crs: CRS
    lut: np.ndarray


class BuildResult(NamedTuple):
    tif_path: Path
    json_path: Path
    metadata: dict


def build_global_code_map(classes: Sequence) -> dict[str, int]:
    """Return the pinned one-based class codes in catalog order."""
    return {style.name: index + 1 for index, style in enumerate(classes)}


def _read_run_recipe(run_dir: Path) -> str:
    """Return a run's declared recipe, treating legacy manifests as v1."""
    try:
        manifest = json.loads((run_dir / "run_labels.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return "v1"

    if not isinstance(manifest, dict) or not isinstance(manifest.get("recipe"), str):
        return "v1"
    return manifest["recipe"]


def resolve_run_dir(
    output_root: Path,
    uf: str,
    end_year: int,
    recipe: str | None = None,
) -> Path | None:
    """Resolve a state's highest-versioned run directory, if one exists."""
    output_root = Path(output_root)
    base_name = f"{uf.lower()}-{end_year - 1}-{end_year}"
    base_dir = output_root / base_name
    candidates: list[tuple[int, Path]] = []
    if base_dir.is_dir():
        candidates.append((1, base_dir))

    prefix = f"{base_name}-v"
    for path in output_root.glob(f"{base_name}-v*"):
        if not path.is_dir():
            continue
        suffix = path.name.removeprefix(prefix)
        if suffix.isdigit() and int(suffix) >= 2:
            candidates.append((int(suffix), path))

    if recipe is not None:
        candidates = [
            candidate for candidate in candidates if _read_run_recipe(candidate[1]) == recipe
        ]

    if not candidates:
        return None
    return max(candidates, key=lambda candidate: (candidate[0], candidate[1].name))[1]


def build_lut(
    labels: Sequence[str],
    global_code: dict[str, int],
    *,
    uf: str | None = None,
    run_dir: Path | None = None,
) -> np.ndarray:
    """Build a local-to-global uint8 lookup table for one state run."""
    invalid_labels = [label for label in labels if not isinstance(label, str)]
    if invalid_labels:
        raise TypeError("run labels must all be strings")
    if len(labels) > 254:
        raise RuntimeError("run labels contain more than 254 classes; code 255 is reserved")

    unknown = list(dict.fromkeys(label for label in labels if label not in global_code))
    if unknown:
        context = ""
        if uf is not None:
            context += f" for UF {uf.upper()}"
        if run_dir is not None:
            context += f" in run directory {run_dir}"
        raise RuntimeError(f"unknown class label(s){context}: {', '.join(unknown)}")

    lut = np.zeros(256, dtype=np.uint8)
    for index, label in enumerate(labels):
        lut[index + 1] = global_code[label]
    lut[0] = 0
    lut[255] = 0
    return lut


def compute_stats(canvas: np.ndarray, px: float, legend: dict[str, int]) -> dict:
    """Compute area percentages for classes present in a canvas."""
    counts = np.bincount(canvas.ravel(), minlength=256)
    total_classified = int(np.count_nonzero(canvas))
    if total_classified == 0:
        return {}

    stats = {}
    pixel_area_km2 = px * px / 1e6
    brazil_area_km2 = benchmarks.brazil_area_km2()
    for name, code in legend.items():
        count = int(counts[code])
        if count:
            km2 = count * pixel_area_km2
            stats[name] = {
                "km2": km2,
                "pct": 100 * count / total_classified,
                "pct_brazil": 100 * km2 / brazil_area_km2,
            }
    return stats


def build_national_mosaic(
    end_year: int,
    ufs: Sequence[str],
    output_root: Path,
    out_dir: Path,
    recipe: str | None = None,
    allow_mixed: bool = False,
    allow_canned: bool = False,
) -> BuildResult:
    """Build the national raster and its pinned legend/stats metadata."""
    global_code = build_global_code_map(config.CLASSES)
    state_inputs: list[StateInput] = []
    skipped_states: list[str] = []
    sources: dict[str, str] = {}
    recipes: dict[str, str] = {}

    for uf in ufs:
        uf = uf.upper()
        run_dir = resolve_run_dir(output_root, uf, end_year, recipe=recipe)
        if run_dir is None:
            print(f"warning: skipping {uf}: no run directory found", file=sys.stderr)
            skipped_states.append(uf)
            continue

        labels_path = run_dir / "run_labels.json"
        raster_path = run_dir / f"{run_dir.name}_class_mosaic_clipped.tif"
        if not raster_path.is_file():
            tile_rasters = [
                path for path in run_dir.glob("TERRA_MODIS_*_class_*_clipped.tif") if path.is_file()
            ]
            if len(tile_rasters) == 1:
                raster_path = tile_rasters[0]
        missing = [path.name for path in (labels_path, raster_path) if not path.is_file()]
        if missing:
            print(
                f"warning: skipping {uf}: {run_dir} is missing {', '.join(missing)}",
                file=sys.stderr,
            )
            skipped_states.append(uf)
            continue

        labels = [entry.name for entry in runs.load_manifest(run_dir).legend]
        canned_labels = sorted(CANNED_ROTATION_CLASSES.intersection(labels))
        if canned_labels and not allow_canned:
            print(
                f"warning: skipping {uf}: run directory {run_dir} contains canned rotation "
                f"class(es): {', '.join(canned_labels)} "
                "(pass --allow-canned to include)",
                file=sys.stderr,
            )
            skipped_states.append(uf)
            continue
        lut = build_lut(labels, global_code, uf=uf, run_dir=run_dir)
        resolved_recipe = _read_run_recipe(run_dir)

        with rasterio.open(raster_path) as src:
            if src.count != 1 or src.dtypes[0] != "uint8":
                raise RuntimeError(f"expected a single-band uint8 raster: {raster_path}")
            state_inputs.append(StateInput(uf, run_dir, raster_path, src.bounds, src.crs, lut))
        sources[uf] = raster_path.relative_to(output_root).as_posix()
        recipes[uf] = resolved_recipe

    if not state_inputs:
        raise RuntimeError("no usable state mosaics were found")

    resolved_recipes = set(recipes.values())
    if len(resolved_recipes) > 1 and not allow_mixed:
        state_recipes = ", ".join(f"{uf}={value}" for uf, value in sorted(recipes.items()))
        raise RuntimeError(
            f"mixing recipes across states: {state_recipes} (pass --allow-mixed to override)"
        )

    left = min(state.bounds.left for state in state_inputs)
    top = max(state.bounds.top for state in state_inputs)
    right = max(state.bounds.right for state in state_inputs)
    bottom = min(state.bounds.bottom for state in state_inputs)
    width = round((right - left) / PX)
    height = round((top - bottom) / PX)
    canvas = np.zeros((height, width), dtype=np.uint8)

    for state in sorted(state_inputs, key=lambda item: item.uf):
        with rasterio.open(state.raster_path) as src:
            raster_band = src.read(1)
        data = state.lut[raster_band]
        col = round((state.bounds.left - left) / PX)
        row = round((top - state.bounds.top) / PX)
        window = canvas[row : row + data.shape[0], col : col + data.shape[1]]
        if window.shape != data.shape:
            raise RuntimeError(f"raster falls outside computed canvas: {state.raster_path}")
        np.copyto(window, data, where=(data > 0) & (window == 0))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tif_path = out_dir / f"brazil_class_mosaic_{end_year}.tif"
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="uint8",
        crs=state_inputs[0].crs,
        transform=from_origin(left, top, PX, PX),
        nodata=0,
        compress="deflate",
        tiled=True,
    ) as dest:
        dest.write(canvas, 1)

    stats = compute_stats(canvas, PX, global_code)
    metadata = {
        "legend": global_code,
        "colors": {name: config.class_style(name).color for name in global_code},
        "stats": stats,
        "skipped_states": skipped_states,
        "sources": sources,
        "recipes": recipes,
    }
    if recipe is not None:
        metadata["recipe"] = recipe
    elif len(resolved_recipes) == 1:
        metadata["recipe"] = next(iter(resolved_recipes))
    else:
        metadata["recipe"] = "mixed"
    json_path = out_dir / f"national_legend_{end_year}.json"
    json_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return BuildResult(tif_path, json_path, metadata)


def parse_ufs(value: str, all_ufs: Sequence[str]) -> tuple[str, ...]:
    """Parse an ALL or comma-separated UF selector in catalog order."""
    canonical = tuple(uf.upper() for uf in all_ufs)
    if value.strip().upper() == "ALL":
        return canonical

    requested = {uf.strip().upper() for uf in value.split(",") if uf.strip()}
    if not requested:
        raise ValueError("--ufs must be ALL or a comma-separated list of UF codes")
    unknown = sorted(requested - set(canonical))
    if unknown:
        raise ValueError(f"unknown UF code(s): {', '.join(unknown)}")
    return tuple(uf for uf in canonical if uf in requested)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Assemble one crop year's state classifications into a national mosaic."
    )
    parser.add_argument("crop_year_end", type=int, help="crop-year end year, such as 2002")
    parser.add_argument(
        "--ufs",
        default="ALL",
        help="ALL or a comma-separated list of UF codes (default: ALL)",
    )
    parser.add_argument("--out", type=Path, help="output directory")
    parser.add_argument("--recipe", help="only include state runs produced by this recipe")
    parser.add_argument(
        "--allow-mixed",
        action="store_true",
        help="allow state runs with different recipes",
    )
    parser.add_argument(
        "--allow-canned",
        action="store_true",
        help="include runs whose legends contain canned rotation classes",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        ufs = parse_ufs(args.ufs, config.ALL_UFS)
    except ValueError as error:
        parser.error(str(error))

    out_dir = args.out or config.OUTPUT_ROOT / "year-sweep" / str(args.crop_year_end)
    try:
        result = build_national_mosaic(
            args.crop_year_end,
            ufs,
            config.OUTPUT_ROOT,
            out_dir,
            recipe=args.recipe,
            allow_mixed=args.allow_mixed,
            allow_canned=args.allow_canned,
        )
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    skipped = result.metadata["skipped_states"]
    included_count = len(result.metadata["sources"])
    print(f"National mosaic: {result.tif_path}")
    print(f"Legend/stats: {result.json_path}")
    print(f"States: {included_count} included, {len(skipped)} skipped")
    print(f"Skipped states: {', '.join(skipped) if skipped else 'none'}")
    print("Class stats (classified area):")
    for name, values in sorted(
        result.metadata["stats"].items(), key=lambda item: item[1]["km2"], reverse=True
    ):
        print(f"  {name}: {values['km2']:.2f} km2 ({values['pct']:.2f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
