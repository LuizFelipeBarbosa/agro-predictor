#!/usr/bin/env python3
"""Recover classified maps from complete sits probability rasters.

The normal sits smoothing path chooses one block plan for a multi-tile cube.
This recovery tool instead smooths and labels one tile at a time, while still
reconstructing standard sits result cubes from the files in a run directory.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window

from agro_predictor import runs

STATE_FILE = "smooth_recovery_state.json"
STATE_VERSION = 2
MIN_VALID_PIXEL_RATIO = 0.5
_DECIMATED_MAX_DIM = 1024
PROBS_NAME = re.compile(
    r"^(?P<satellite>[^_]+)_(?P<sensor>[^_]+)_(?P<tile>[^_]+)_"
    r"(?P<start>\d{4}-\d{2}-\d{2})_(?P<end>\d{4}-\d{2}-\d{2})_"
    r"probs_(?P<version>[^_]+)\.tif$"
)

MODEL_INFO_R = r"""
suppressPackageStartupMessages(library(sits))
args <- commandArgs(trailingOnly = TRUE)
model <- readRDS(file.path(normalizePath(args[[1]], mustWork = TRUE), "model.rds"))
model_env <- environment(model)
samples <- get("samples", envir = model_env)
forest <- get("model", envir = model_env)
cat("RECOVERY_LABELS\t", paste(sits_labels(model), collapse = "\t"), "\n", sep = "")
cat("RECOVERY_BANDS\t", paste(sits_bands(samples), collapse = "\t"), "\n", sep = "")
cat("RECOVERY_NUM_TREES\t", forest$ntree, "\n", sep = "")
"""

PROCESS_TILE_R = r"""
suppressPackageStartupMessages(library(sits))
args <- commandArgs(trailingOnly = TRUE)
operation <- args[[1]]
out <- normalizePath(args[[2]], mustWork = TRUE)
tile_id <- args[[3]]
source_name <- args[[4]]
collection <- args[[5]]
version <- args[[6]]
memsize <- as.numeric(args[[7]])
multicores <- as.integer(args[[8]])
window_size <- suppressWarnings(as.numeric(args[[9]]))
neigh_fraction <- suppressWarnings(as.numeric(args[[10]]))
smoothness <- suppressWarnings(as.numeric(args[[11]]))

if (!(operation %in% c("smooth_label", "label"))) {
    stop("unknown operation: ", operation)
}

model <- readRDS(file.path(out, "model.rds"))
label_names <- sits_labels(model)
colors <- sits_colors()
label_colors <- colors$color[match(label_names, colors$name)]
missing_colors <- which(is.na(label_colors))
if (length(missing_colors) > 0) {
    label_colors[missing_colors] <- grDevices::hcl.colors(
        length(missing_colors), palette = "Dark 3"
    )
}
labels <- setNames(label_colors, label_names)
build_tile_cube <- function(input_band) {
    cube <- sits_cube(
        source = source_name,
        collection = collection,
        data_dir = out,
        bands = input_band,
        labels = labels,
        parse_info = c("X1", "X2", "tile", "start_date", "end_date", "band", "version"),
        version = version,
        multicores = 1L,
        progress = FALSE
    )
    tile_index <- which(as.character(cube$tile) == tile_id)
    if (length(tile_index) != 1) {
        stop("expected exactly one cube row for tile ", tile_id, ", found ", length(tile_index))
    }
    cube[tile_index, , drop = FALSE]
}

if (identical(operation, "smooth_label")) {
    probs_cube <- build_tile_cube("probs")
    smooth_args <- list(
        cube = probs_cube,
        output_dir = out,
        memsize = memsize,
        multicores = multicores,
        version = version
    )
    if (!is.na(window_size)) smooth_args$window_size <- window_size
    if (!is.na(neigh_fraction)) smooth_args$neigh_fraction <- neigh_fraction
    if (!is.na(smoothness)) smooth_args$smoothness <- smoothness
    do.call(sits_smooth, smooth_args)
}

bayes_cube <- build_tile_cube("bayes")
sits_label_classification(
    bayes_cube,
    output_dir = out,
    memsize = memsize,
    multicores = multicores,
    version = version
)
"""


@dataclass(frozen=True)
class ProbabilityTile:
    tile: str
    path: Path
    bayes_path: Path
    class_path: Path
    width: int
    height: int
    count: int


@dataclass(frozen=True)
class RunArtifacts:
    run_dir: Path
    tiles: tuple[ProbabilityTile, ...]
    labels: tuple[str, ...]
    bands: tuple[str, ...]
    num_trees: int | None
    start_date: str
    end_date: str
    version: str
    source_fingerprint: dict[str, Any]


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _multicores(value: str) -> int:
    parsed = _positive_int(value)
    if parsed > 6:
        raise argparse.ArgumentTypeError("must be at most 6")
    return parsed


def _fingerprint(path: Path) -> dict[str, int | str]:
    stat = path.stat()
    return {
        "name": path.name,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _model_info(run_dir: Path) -> tuple[tuple[str, ...], tuple[str, ...], int | None]:
    result = subprocess.run(
        ["Rscript", "--vanilla", "-", str(run_dir)],
        input=MODEL_INFO_R,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"could not inspect {run_dir / 'model.rds'}:\n{result.stdout}{result.stderr}"
        )

    values: dict[str, list[str]] = {}
    for line in result.stdout.splitlines():
        key, separator, payload = line.partition("\t")
        if separator and key.startswith("RECOVERY_"):
            values[key] = payload.split("\t") if payload else []
    try:
        labels = tuple(values["RECOVERY_LABELS"])
        bands = tuple(values["RECOVERY_BANDS"])
        tree_values = values["RECOVERY_NUM_TREES"]
    except KeyError as error:
        raise RuntimeError(f"unexpected model metadata output:\n{result.stdout}") from error

    num_trees = int(tree_values[0]) if tree_values and tree_values[0] != "NA" else None
    if not labels:
        raise RuntimeError(f"model contains no class labels: {run_dir / 'model.rds'}")
    return labels, bands, num_trees


def _inspect_run(run_dir: Path, requested_version: str | None) -> RunArtifacts:
    run_dir = run_dir.resolve()
    model_path = run_dir / "model.rds"
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run directory does not exist: {run_dir}")
    if not model_path.is_file():
        raise FileNotFoundError(f"model is missing: {model_path}")

    parsed_files = []
    for path in sorted(run_dir.glob("*_probs_*.tif")):
        match = PROBS_NAME.fullmatch(path.name)
        if match is None:
            continue
        fields = match.groupdict()
        if requested_version is None or fields["version"] == requested_version:
            parsed_files.append((path, fields))
    if not parsed_files:
        version_message = f" for version {requested_version}" if requested_version else ""
        raise FileNotFoundError(f"no probability rasters found in {run_dir}{version_message}")

    shared_fields = ("satellite", "sensor", "start", "end", "version")
    expected = {field: parsed_files[0][1][field] for field in shared_fields}
    mismatches = [
        path.name
        for path, fields in parsed_files
        if any(fields[field] != expected[field] for field in shared_fields)
    ]
    if mismatches:
        raise RuntimeError(
            "probability rasters do not describe one coherent cube: " + ", ".join(mismatches)
        )

    labels, bands, num_trees = _model_info(run_dir)
    seen_tiles: set[str] = set()
    tiles = []
    for path, fields in parsed_files:
        tile = fields["tile"]
        if tile in seen_tiles:
            raise RuntimeError(f"duplicate probability raster for tile {tile} in {run_dir}")
        seen_tiles.add(tile)
        with rasterio.open(path) as src:
            src.read(window=Window(src.width - 1, src.height - 1, 1, 1))
            if src.count != len(labels):
                raise RuntimeError(
                    f"{path.name} has {src.count} bands but model.rds has "
                    f"{len(labels)} labels: {', '.join(labels)}"
                )
            width, height, count = src.width, src.height, src.count
        tiles.append(
            ProbabilityTile(
                tile=tile,
                path=path,
                bayes_path=path.with_name(path.name.replace("_probs_", "_bayes_")),
                class_path=path.with_name(path.name.replace("_probs_", "_class_")),
                width=width,
                height=height,
                count=count,
            )
        )

    tiles.sort(key=lambda item: item.tile)
    source_fingerprint = {
        "model": _fingerprint(model_path),
        "probabilities": {tile.tile: _fingerprint(tile.path) for tile in tiles},
        "labels": list(labels),
    }
    return RunArtifacts(
        run_dir=run_dir,
        tiles=tuple(tiles),
        labels=labels,
        bands=bands,
        num_trees=num_trees,
        start_date=expected["start"],
        end_date=expected["end"],
        version=expected["version"],
        source_fingerprint=source_fingerprint,
    )


def _valid_pixel_fraction(path: Path, band: int = 1) -> float:
    with rasterio.open(path) as src:
        out_height = min(_DECIMATED_MAX_DIM, src.height)
        out_width = min(_DECIMATED_MAX_DIM, src.width)
        data = src.read(
            band,
            out_shape=(out_height, out_width),
            resampling=Resampling.nearest,
        )
        nodata = src.nodata
        if nodata is None:
            return 1.0
        return float((data != nodata).mean())


def _output_is_complete(path: Path, source: ProbabilityTile, expected_count: int) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with rasterio.open(source.path) as probs, rasterio.open(path) as output:
            if (
                output.driver != "GTiff"
                or output.width != source.width
                or output.height != source.height
                or output.count != expected_count
                or output.crs != probs.crs
                or not output.transform.almost_equals(probs.transform)
            ):
                return False
            output.read(window=Window(output.width - 1, output.height - 1, 1, 1))
        probs_valid = _valid_pixel_fraction(source.path)
        if probs_valid > 0 and _valid_pixel_fraction(path) < MIN_VALID_PIXEL_RATIO * probs_valid:
            return False
    except (OSError, rasterio.errors.RasterioError):
        return False
    return True


def _load_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _assert_sources_unchanged(artifacts: RunArtifacts) -> None:
    current = {
        "model": _fingerprint(artifacts.run_dir / "model.rds"),
        "probabilities": {tile.tile: _fingerprint(tile.path) for tile in artifacts.tiles},
        "labels": list(artifacts.labels),
    }
    if current != artifacts.source_fingerprint:
        raise RuntimeError(
            f"source artifacts changed while recovering {artifacts.run_dir}; "
            "rerun so model labels and probability bands can be checked again"
        )


def _run_r_process(command: list[str], r_source: str) -> tuple[int, str]:
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert process.stdin is not None
    assert process.stdout is not None
    process.stdin.write(r_source)
    process.stdin.close()
    lines = []
    for line in process.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    return process.wait(), "".join(lines)


def _process_tile(
    operation: str,
    artifacts: RunArtifacts,
    tile: ProbabilityTile,
    *,
    source: str,
    collection: str,
    memsize: int,
    multicores: int,
    window_size: int | None,
    neigh_fraction: float | None,
    smoothness: float | None,
) -> int:
    if operation == "smooth_label":
        output_paths = (tile.bayes_path, tile.class_path)
    elif operation == "label":
        output_paths = (tile.class_path,)
    else:
        raise ValueError(f"unknown tile operation: {operation}")
    optional = (
        str(window_size) if window_size is not None else "NA",
        str(neigh_fraction) if neigh_fraction is not None else "NA",
        str(smoothness) if smoothness is not None else "NA",
    )
    cores_to_try = (multicores, 1)
    for attempt, cores in enumerate(cores_to_try, start=1):
        for output_path in output_paths:
            output_path.unlink(missing_ok=True)
        command = [
            "Rscript",
            "--vanilla",
            "-",
            operation,
            str(artifacts.run_dir),
            tile.tile,
            source,
            collection,
            artifacts.version,
            str(memsize),
            str(cores),
            *optional,
        ]
        returncode, output = _run_r_process(command, PROCESS_TILE_R)
        if returncode == 0:
            return cores
        socket_race = "serverSocket" in output or "server socket" in output
        if not socket_race or attempt == len(cores_to_try):
            raise RuntimeError(
                f"R {operation} failed for tile {tile.tile} with exit code {returncode}"
            )
        print(f"Transient R socket startup failure; retrying tile {tile.tile} with 1 core...")
        time.sleep(5)
    raise AssertionError("unreachable")


def _checkpoint_matches(
    checkpoint: Any,
    output_path: Path,
    source: ProbabilityTile,
    expected_count: int,
) -> bool:
    return (
        (
            isinstance(checkpoint, dict)
            and checkpoint.get("output") == _fingerprint(output_path)
            and _output_is_complete(output_path, source, expected_count)
        )
        if output_path.exists()
        else False
    )


def _recover_run(args: argparse.Namespace, run_dir: Path) -> None:
    artifacts = _inspect_run(run_dir, args.version)
    print(f"\n{artifacts.run_dir}")
    print(f"Labels ({len(artifacts.labels)}): {', '.join(artifacts.labels)}")
    print(f"Probability tiles: {', '.join(tile.tile for tile in artifacts.tiles)}")

    parameters = {
        "source": args.source,
        "collection": args.collection,
        "memsize": args.memsize,
        "multicores": args.multicores,
        "version": artifacts.version,
        "smooth_window_size": args.smooth_window_size,
        "smooth_neigh_fraction": args.smooth_neigh_fraction,
        "smooth_smoothness": args.smooth_smoothness,
    }
    state_path = artifacts.run_dir / STATE_FILE
    previous = _load_state(state_path)
    state_is_current = (
        not args.force
        and previous.get("schema_version") == STATE_VERSION
        and previous.get("source") == artifacts.source_fingerprint
        and previous.get("parameters") == parameters
    )
    state = (
        previous
        if state_is_current
        else {
            "schema_version": STATE_VERSION,
            "source": artifacts.source_fingerprint,
            "parameters": parameters,
            "tiles": {},
            "complete": False,
        }
    )
    if not state_is_current:
        print("Existing derived outputs have no matching recovery checkpoint; rebuilding them.")
        _write_json(state_path, state)

    for tile in artifacts.tiles:
        tile_state = state["tiles"].setdefault(tile.tile, {})
        bayes_complete = _checkpoint_matches(
            tile_state.get("bayes"), tile.bayes_path, tile, len(artifacts.labels)
        )
        if bayes_complete:
            print(f"[{tile.tile}] Bayes raster is complete; skipping smoothing.")
            class_complete = _checkpoint_matches(
                tile_state.get("class"), tile.class_path, tile, expected_count=1
            )
            if class_complete:
                print(f"[{tile.tile}] Class raster is complete; skipping labeling.")
                continue
            operation = "label"
            print(f"[{tile.tile}] Labeling smoothed probabilities...")
        else:
            tile_state.clear()
            tile.class_path.unlink(missing_ok=True)
            _write_json(state_path, state)
            operation = "smooth_label"
            print(f"[{tile.tile}] Smoothing and labeling independently...")

        used_cores: int | None = None
        bayes_output_complete = bayes_complete
        class_output_complete = False
        try:
            used_cores = _process_tile(
                operation,
                artifacts,
                tile,
                source=args.source,
                collection=args.collection,
                memsize=args.memsize,
                multicores=args.multicores,
                window_size=args.smooth_window_size,
                neigh_fraction=args.smooth_neigh_fraction,
                smoothness=args.smooth_smoothness,
            )
        finally:
            checkpoint_cores = used_cores if used_cores is not None else args.multicores
            outputs_updated = False
            if operation == "smooth_label":
                bayes_output_complete = _output_is_complete(
                    tile.bayes_path, tile, expected_count=len(artifacts.labels)
                )
            if bayes_output_complete and operation == "smooth_label":
                tile_state["bayes"] = {
                    "output": _fingerprint(tile.bayes_path),
                    "multicores": checkpoint_cores,
                }
                outputs_updated = True
            class_output_complete = _output_is_complete(tile.class_path, tile, expected_count=1)
            if class_output_complete:
                tile_state["class"] = {
                    "output": _fingerprint(tile.class_path),
                    "multicores": checkpoint_cores,
                }
                outputs_updated = True
            if outputs_updated:
                _write_json(state_path, state)

        _assert_sources_unchanged(artifacts)
        if operation == "smooth_label" and not bayes_output_complete:
            raise RuntimeError(f"smoothing did not create a complete {tile.bayes_path}")
        if not class_output_complete:
            raise RuntimeError(f"labeling did not create a complete {tile.class_path}")

    _assert_sources_unchanged(artifacts)
    runs.write_run_manifest(
        artifacts.run_dir,
        labels=artifacts.labels,
        version=artifacts.version,
        start_date=artifacts.start_date,
        end_date=artifacts.end_date,
        bands=artifacts.bands,
        num_trees=artifacts.num_trees,
        mtry=None,
        rebalance=None,
        smooth_window_size=args.smooth_window_size,
        smooth_neigh_fraction=args.smooth_neigh_fraction,
        smooth_smoothness=args.smooth_smoothness,
        smooth_per_tile=True,
    )
    state["complete"] = True
    _write_json(state_path, state)
    print(f"Recovery complete: {artifacts.run_dir}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="smooth and label existing sits probability rasters one tile at a time"
    )
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--source", default="BDC")
    parser.add_argument("--collection", default="MOD13Q1-6.1")
    parser.add_argument("--version", help="select one probability-raster version")
    parser.add_argument("--memsize", type=_positive_int, default=12)
    parser.add_argument("--multicores", type=_multicores, default=6)
    parser.add_argument("--smooth-window-size", type=_positive_int)
    parser.add_argument("--smooth-neigh-fraction", type=float)
    parser.add_argument("--smooth-smoothness", type=float)
    parser.add_argument(
        "--force",
        action="store_true",
        help="rebuild outputs even when a matching recovery checkpoint exists",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    failures = []
    for run_dir in args.run_dirs:
        try:
            _recover_run(args, run_dir)
        except Exception as error:  # noqa: BLE001 - continue independent run directories
            print(f"ERROR: {run_dir}: {error}", file=sys.stderr)
            failures.append(run_dir)
    if failures:
        print("Recovery failed for: " + ", ".join(str(path) for path in failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
