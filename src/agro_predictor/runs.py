"""Discover completed classification runs without loading the R bridge."""

import hashlib
import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from agro_predictor import class_catalog, config

log = logging.getLogger(__name__)

RESULT_TIF_PATTERN = re.compile(
    r"^TERRA_MODIS_(?P<tile>[^_]+)_(?P<start>[^_]+)_(?P<end>[^_]+)_"
    r"(?P<kind>probs|bayes|class)_(?P<version>[^_]+)\.tif$"
)

_TAB10_COLORS = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
)


@dataclass(frozen=True)
class ResultTif:
    path: Path
    tile: str
    start_date: str
    end_date: str
    kind: str
    version: str


def parse_result_tif(path: Path) -> ResultTif | None:
    """Parse a classification result filename, or return ``None`` when it is unrelated."""
    match = RESULT_TIF_PATTERN.fullmatch(path.name)
    if match is None:
        return None
    return ResultTif(
        path=path,
        tile=match.group("tile"),
        start_date=match.group("start"),
        end_date=match.group("end"),
        kind=match.group("kind"),
        version=match.group("version"),
    )


@dataclass(frozen=True)
class LegendEntry:
    code: int
    name: str
    display: str
    color: str


@dataclass(frozen=True)
class RunManifest:
    name: str
    path: Path
    version: str
    start_date: str | None
    end_date: str | None
    bands: tuple[str, ...] | None
    recipe: str | None
    legend: tuple[LegendEntry, ...]
    rasters: dict[str, tuple[ResultTif, ...]]
    mosaic: Path | None
    manifest_hash: str


def _fallback_color(name: str) -> str:
    color_index = hashlib.sha256(name.encode("utf-8")).digest()[0] % len(_TAB10_COLORS)
    return _TAB10_COLORS[color_index]


def legend_entries(labels: Sequence[str]) -> tuple[LegendEntry, ...]:
    """Build the one-based legend for a sequence of class labels."""
    legend = []
    for code, name in enumerate(labels, start=1):
        try:
            entry = class_catalog.catalog_entry(name)
        except KeyError:
            display = name
            color = _fallback_color(name)
        else:
            display = entry.display
            color = entry.color
        legend.append(LegendEntry(code=code, name=name, display=display, color=color))
    return tuple(legend)


def write_run_manifest(
    run_dir: Path,
    *,
    labels: Sequence[str],
    version: str,
    start_date: str,
    end_date: str,
    bands: Sequence[str],
    num_trees: int | None = None,
    mtry: int | None = None,
    rebalance: tuple[int, int] | None = None,
    smooth_window_size: int | None = None,
    smooth_neigh_fraction: float | None = None,
    smooth_smoothness: float | None = None,
    smooth_per_tile: bool = False,
    prior_tau: float | None = None,
    footprint_classes: tuple[str, ...] = (),
    recipe: str | None = None,
) -> Path:
    """Write the classification run manifest and return its path."""
    manifest_path = Path(run_dir) / "run_labels.json"
    manifest = {
        "labels": list(labels),
        "version": version,
        "start_date": start_date,
        "end_date": end_date,
        "bands": list(bands),
        "num_trees": num_trees,
        "mtry": mtry,
        "rebalance": list(rebalance) if rebalance else None,
        "smooth_window_size": smooth_window_size,
        "smooth_neigh_fraction": smooth_neigh_fraction,
        "smooth_smoothness": smooth_smoothness,
        "smooth_per_tile": smooth_per_tile,
    }
    if prior_tau is not None:
        manifest["prior_tau"] = prior_tau
    if footprint_classes:
        manifest["footprint_classes"] = list(footprint_classes)
    if recipe is not None:
        manifest["recipe"] = recipe
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def _load_metadata(run_dir: Path) -> tuple[dict, bytes]:
    labels_path = run_dir / "run_labels.json"
    try:
        raw_json = labels_path.read_bytes()
    except OSError as error:
        raise RuntimeError(f"Could not load run manifest from {run_dir}: {error}") from error

    try:
        metadata = json.loads(raw_json)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise RuntimeError(
            f"Could not load run manifest from {run_dir}: invalid JSON in {labels_path.name}: {error}"
        ) from error
    if not isinstance(metadata, dict):
        raise RuntimeError(  # noqa: TRY004 - manifest failures have one public error type
            f"Could not load run manifest from {run_dir}: {labels_path.name} must contain an object"
        )
    return metadata, raw_json


def load_manifest(run_dir: Path) -> RunManifest:
    """Load one run's metadata, legend, available rasters, and content hash."""
    run_dir = Path(run_dir)
    metadata, raw_json = _load_metadata(run_dir)

    if "labels" not in metadata:
        raise RuntimeError(
            f"Could not load run manifest from {run_dir}: run_labels.json is missing 'labels'"
        )
    labels = metadata["labels"]
    if not isinstance(labels, list) or not labels:
        raise RuntimeError(
            f"Could not load run manifest from {run_dir}: 'labels' must be a non-empty list"
        )
    if any(not isinstance(label, str) or not label for label in labels):
        raise RuntimeError(
            f"Could not load run manifest from {run_dir}: every label must be a non-empty string"
        )

    version = metadata.get("version")
    if not isinstance(version, str) or not version:
        raise RuntimeError(
            f"Could not load run manifest from {run_dir}: 'version' must be a non-empty string"
        )

    bands_value = metadata.get("bands")
    if bands_value is not None and (
        not isinstance(bands_value, list) or any(not isinstance(band, str) for band in bands_value)
    ):
        raise RuntimeError(
            f"Could not load run manifest from {run_dir}: 'bands' must be a list of strings"
        )
    bands = tuple(bands_value) if bands_value is not None else None

    tif_paths = sorted(run_dir.glob("*.tif"), key=lambda path: path.name)
    rasters_by_kind: dict[str, list[ResultTif]] = {}
    for tif_path in tif_paths:
        result = parse_result_tif(tif_path)
        if result is not None:
            rasters_by_kind.setdefault(result.kind, []).append(result)
    rasters = {
        kind: tuple(sorted(results, key=lambda result: (result.tile, result.path.name)))
        for kind, results in rasters_by_kind.items()
    }

    mosaic_path = run_dir / f"{run_dir.name}_class_mosaic.tif"
    mosaic = mosaic_path if mosaic_path.exists() else None

    # The NUL separates JSON bytes from newline-delimited, name-sorted TIFF filenames.
    digest = hashlib.sha256(raw_json + b"\0")
    digest.update("\n".join(path.name for path in tif_paths).encode("utf-8"))

    return RunManifest(
        name=run_dir.name,
        path=run_dir,
        version=version,
        start_date=metadata.get("start_date"),
        end_date=metadata.get("end_date"),
        bands=bands,
        recipe=metadata.get("recipe"),
        legend=legend_entries(labels),
        rasters=rasters,
        mosaic=mosaic,
        manifest_hash=digest.hexdigest(),
    )


def discover_runs(output_root: Path = config.OUTPUT_ROOT) -> list[RunManifest]:
    """Return valid manifests from immediate child directories, sorted by run name."""
    output_root = Path(output_root)
    if not output_root.is_dir():
        return []

    manifests = []
    for run_dir in output_root.iterdir():
        if not run_dir.is_dir() or not (run_dir / "run_labels.json").is_file():
            continue
        try:
            manifests.append(load_manifest(run_dir))
        except RuntimeError:
            continue
    return sorted(manifests, key=lambda manifest: manifest.name)
