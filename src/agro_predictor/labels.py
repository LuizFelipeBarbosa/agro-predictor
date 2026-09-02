"""User-maintained ground-truth table using the sits-native CSV schema plus provenance.

The labels extend training data and support review of model predictions.
"""

import hashlib
import json
import logging
import re
from datetime import date
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from agro_predictor import config, geo
from agro_predictor.config import CANNED_CLASSES, LABELS_CSV_PATH

log = logging.getLogger(__name__)

LABELS_SCHEMA = ("longitude", "latitude", "start_date", "end_date", "label")
PROVENANCE_COLUMNS = ("source", "note", "added_on")

_ALL_COLUMNS = LABELS_SCHEMA + PROVENANCE_COLUMNS
_LABEL_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def spatial_train_holdout_split(
    df: pd.DataFrame,
    holdout_fraction: float = 0.2,
    cell_deg: float = 0.5,
    seed: int = 42,
    *,
    min_holdout_cells: int = 3,
    max_cell_share: float = 0.25,
    max_class_share: float = 0.25,
    min_train_share: float = 0.5,
    concentrated_train_share: float = 0.7,
    concentrated_cells: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split sits-schema points by spatial grid cell into train and holdout sets."""
    longitudes, latitudes = geo.grid_cells(
        df["longitude"].to_numpy(dtype=float),
        df["latitude"].to_numpy(dtype=float),
        cell_deg,
    )
    cell_keys = np.column_stack((longitudes, latitudes))
    unique_cells, cell_index = np.unique(cell_keys, axis=0, return_inverse=True)
    cell_index = np.asarray(cell_index).reshape(-1)
    cell_counts = np.bincount(cell_index, minlength=len(unique_cells))

    shuffled_cells = np.random.default_rng(seed).permutation(len(unique_cells))
    holdout_cell = np.zeros(len(unique_cells), dtype=bool)
    holdout_count = 0
    holdout_target = holdout_fraction * len(df)
    for cell_id in shuffled_cells:
        if holdout_count >= holdout_target:
            break
        holdout_cell[cell_id] = True
        holdout_count += cell_counts[cell_id]

    labels = df["label"].to_numpy()
    label_counts = cast(dict[str, int], df["label"].value_counts().to_dict())
    eligible_labels = sorted(label for label, count in label_counts.items() if count >= 5)
    label_positions = {label: labels == label for label in eligible_labels}
    label_cell_counts = {
        label: np.bincount(cell_index[positions], minlength=len(unique_cells))
        for label, positions in label_positions.items()
    }
    label_cells = {label: np.flatnonzero(counts) for label, counts in label_cell_counts.items()}
    point_assignments = np.full(len(df), -1, dtype=np.int8)
    point_level_labels: set[str] = set()

    _ensure_each_label_split(
        eligible_labels,
        label_positions,
        label_cells,
        label_cell_counts,
        cell_index,
        cell_counts,
        holdout_cell,
        point_assignments,
        point_level_labels,
        holdout_fraction,
        seed,
    )

    _apply_label_split_guards(
        eligible_labels,
        label_counts,
        label_positions,
        label_cells,
        cell_index,
        holdout_cell,
        point_assignments,
        point_level_labels,
        holdout_fraction,
        seed,
        min_holdout_cells,
        max_cell_share,
        min_train_share,
        concentrated_train_share,
        concentrated_cells,
    )

    _apply_class_share_guard(
        eligible_labels,
        label_positions,
        cell_index,
        holdout_cell,
        point_assignments,
        point_level_labels,
        holdout_fraction,
        seed,
        max_class_share,
    )

    holdout_mask = _current_holdout_mask(holdout_cell, cell_index, point_assignments)
    for label in sorted(label_counts):
        count = label_counts[label]
        if count < 5:
            log.warning(f"{label}: only {count} points (<5); keeping all in train")
            holdout_mask[labels == label] = False

    train_df = df.loc[~holdout_mask].reset_index(drop=True)
    holdout_df = df.loc[holdout_mask].reset_index(drop=True)
    return train_df, holdout_df


def _current_holdout_mask(
    holdout_cell: np.ndarray,
    cell_index: np.ndarray,
    point_assignments: np.ndarray,
) -> np.ndarray:
    holdout_mask = holdout_cell[cell_index].copy()
    overridden = point_assignments >= 0
    holdout_mask[overridden] = point_assignments[overridden].astype(bool)
    return holdout_mask


def _point_level_assignment(
    label: str,
    label_positions: dict[str, np.ndarray],
    point_assignments: np.ndarray,
    point_level_labels: set[str],
    holdout_fraction: float,
    seed: int,
) -> None:
    row_positions = np.flatnonzero(label_positions[label])
    fallback_seed = int.from_bytes(
        hashlib.sha256(f"{seed}:{label}".encode()).digest()[:8], "little"
    )
    shuffled_positions = np.random.default_rng(fallback_seed).permutation(row_positions)
    holdout_size = max(1, min(len(row_positions) - 1, round(holdout_fraction * len(row_positions))))
    point_assignments[row_positions] = 0
    point_assignments[shuffled_positions[:holdout_size]] = 1
    point_level_labels.add(label)


def _ensure_each_label_split(
    eligible_labels: list[str],
    label_positions: dict[str, np.ndarray],
    label_cells: dict[str, np.ndarray],
    label_cell_counts: dict[str, np.ndarray],
    cell_index: np.ndarray,
    cell_counts: np.ndarray,
    holdout_cell: np.ndarray,
    point_assignments: np.ndarray,
    point_level_labels: set[str],
    holdout_fraction: float,
    seed: int,
) -> None:
    """Keep every eligible label represented on both sides of the split."""
    for label in eligible_labels:
        holdout_mask = _current_holdout_mask(holdout_cell, cell_index, point_assignments)
        positions = label_positions[label]
        in_holdout = bool(holdout_mask[positions].any())
        in_train = bool((~holdout_mask[positions]).any())
        if in_holdout and in_train:
            continue

        cells_for_label = label_cells[label]
        candidate_cells = cells_for_label[
            ~holdout_cell[cells_for_label] if not in_holdout else holdout_cell[cells_for_label]
        ]
        candidate_ranks = []
        for cell_id in candidate_cells:
            trial_holdout_cell = holdout_cell.copy()
            trial_holdout_cell[cell_id] = not in_holdout
            trial_mask = _current_holdout_mask(trial_holdout_cell, cell_index, point_assignments)
            if not (trial_mask[positions].any() and (~trial_mask[positions]).any()):
                continue

            safe = True
            for other_label in eligible_labels:
                if other_label == label:
                    continue
                other_positions = label_positions[other_label]
                other_was_split = (
                    holdout_mask[other_positions].any() and (~holdout_mask[other_positions]).any()
                )
                other_stays_split = (
                    trial_mask[other_positions].any() and (~trial_mask[other_positions]).any()
                )
                if other_was_split and not other_stays_split:
                    safe = False
                    break
            if not safe:
                continue

            class_count = label_cell_counts[label][cell_id]
            other_count = cell_counts[cell_id] - class_count
            candidate_ranks.append(((-class_count, other_count, cell_id), cell_id))

        if candidate_ranks:
            _, best_cell = min(candidate_ranks)
            holdout_cell[best_cell] = not in_holdout
            continue

        _point_level_assignment(
            label,
            label_positions,
            point_assignments,
            point_level_labels,
            holdout_fraction,
            seed,
        )
        log.warning(
            f"spatial independence not achieved for {label}: all points in "
            f"{len(label_cells[label])} cell(s); using point-level split"
        )


def _apply_label_split_guards(
    eligible_labels: list[str],
    label_counts: dict[str, int],
    label_positions: dict[str, np.ndarray],
    label_cells: dict[str, np.ndarray],
    cell_index: np.ndarray,
    holdout_cell: np.ndarray,
    point_assignments: np.ndarray,
    point_level_labels: set[str],
    holdout_fraction: float,
    seed: int,
    min_holdout_cells: int,
    max_cell_share: float,
    min_train_share: float,
    concentrated_train_share: float,
    concentrated_cells: int,
) -> None:
    """Fall back when a label's spatial split is too concentrated or unbalanced."""
    for label in eligible_labels:
        if label in point_level_labels:
            continue

        holdout_mask = _current_holdout_mask(holdout_cell, cell_index, point_assignments)
        positions = label_positions[label]
        holdout_positions = np.flatnonzero(positions & holdout_mask)
        holdout_count = len(holdout_positions)
        train_count = label_counts[label] - holdout_count
        train_share = train_count / label_counts[label]

        reason = None
        if train_share < min_train_share:
            reason = f"train share {train_share:.2f} < {min_train_share:.2f}"
        elif (
            len(label_cells[label]) <= concentrated_cells and train_share < concentrated_train_share
        ):
            reason = f"train share {train_share:.2f} < {concentrated_train_share:.2f}"

        cell_holdout_counts = np.bincount(
            cell_index[holdout_positions], minlength=len(holdout_cell)
        )
        nonempty_cell_counts = cell_holdout_counts[cell_holdout_counts > 0]
        if reason is None and len(nonempty_cell_counts) < min_holdout_cells:
            reason = f"holdout spans {len(nonempty_cell_counts)} cell(s) (<{min_holdout_cells})"
        if reason is None:
            largest_cell_share = nonempty_cell_counts.max() / holdout_count
            if largest_cell_share > max_cell_share:
                reason = (
                    f"one cell holds {largest_cell_share:.2f} of holdout (>{max_cell_share:.2f})"
                )

        if reason is not None:
            log.warning(
                f"split guard violated for {label}: {train_count} train / "
                f"{holdout_count} holdout ({reason}); using point-level split"
            )
            _point_level_assignment(
                label,
                label_positions,
                point_assignments,
                point_level_labels,
                holdout_fraction,
                seed,
            )


def _apply_class_share_guard(
    eligible_labels: list[str],
    label_positions: dict[str, np.ndarray],
    cell_index: np.ndarray,
    holdout_cell: np.ndarray,
    point_assignments: np.ndarray,
    point_level_labels: set[str],
    holdout_fraction: float,
    seed: int,
    max_class_share: float,
) -> None:
    """Fall back when one label occupies too much of the complete holdout."""
    for label in eligible_labels:
        holdout_mask = _current_holdout_mask(holdout_cell, cell_index, point_assignments)
        total_holdout = int(holdout_mask.sum())
        label_holdout = int((holdout_mask & label_positions[label]).sum())
        class_share = label_holdout / total_holdout
        if class_share <= max_class_share:
            continue

        log.warning(
            f"split guard violated for {label}: {label_holdout} of {total_holdout} "
            f"holdout points ({class_share:.2f} > {max_class_share:.2f}); using "
            "point-level split"
        )
        _point_level_assignment(
            label,
            label_positions,
            point_assignments,
            point_level_labels,
            holdout_fraction,
            seed,
        )


def load_labels(path: Path = LABELS_CSV_PATH) -> pd.DataFrame:
    """Load and validate the user-maintained labels table."""
    if not path.exists():
        return pd.DataFrame(columns=_ALL_COLUMNS)

    labels = pd.read_csv(
        path,
        dtype={
            "longitude": float,
            "latitude": float,
            "start_date": str,
            "end_date": str,
            "label": str,
            "source": str,
            "note": str,
            "added_on": str,
        },
        keep_default_na=False,
    )
    errors = validate_labels(labels)
    if errors:
        raise ValueError("\n".join(errors))
    return labels


def validate_labels(df: pd.DataFrame) -> list[str]:
    """Return human-readable validation errors, using CSV-style line numbers."""
    missing_columns = [column for column in LABELS_SCHEMA if column not in df.columns]
    if missing_columns:
        return [f"Missing required column(s): {', '.join(missing_columns)}"]

    errors: list[str] = []
    canonical_classes = {label.casefold(): label for label in config.CLASS_NAMES}
    for row_number, (_, row) in enumerate(df.iterrows(), start=2):
        _validate_coordinate(
            row["longitude"],
            "longitude",
            config.BRAZIL_BBOX["lon_min"],
            config.BRAZIL_BBOX["lon_max"],
            row_number,
            errors,
        )
        _validate_coordinate(
            row["latitude"],
            "latitude",
            config.BRAZIL_BBOX["lat_min"],
            config.BRAZIL_BBOX["lat_max"],
            row_number,
            errors,
        )

        parsed_dates: dict[str, date] = {}
        for column in ("start_date", "end_date"):
            try:
                parsed_dates[column] = date.fromisoformat(row[column])
            except (TypeError, ValueError):
                errors.append(f"CSV line {row_number}: {column} must be a valid ISO date")
        if len(parsed_dates) == 2 and parsed_dates["start_date"] >= parsed_dates["end_date"]:
            errors.append(f"CSV line {row_number}: start_date must be before end_date")

        label = row["label"]
        label_text = label if isinstance(label, str) else ""
        if not label_text:
            errors.append(f"CSV line {row_number}: label must not be empty")
        if label_text == "NoClass":
            errors.append(f"CSV line {row_number}: label must not be the reserved value NoClass")
        if not _LABEL_PATTERN.fullmatch(label_text):
            errors.append(f"CSV line {row_number}: label must match ^[A-Za-z][A-Za-z0-9_]*$")

        canonical_label = canonical_classes.get(label_text.casefold())
        if canonical_label is not None and label_text != canonical_label:
            errors.append(
                f"CSV line {row_number}: use canonical label spelling {canonical_label} "
                f"instead of {label_text}"
            )

    return errors


def _validate_coordinate(
    value: object,
    name: str,
    minimum: float,
    maximum: float,
    row_number: int,
    errors: list[str],
) -> None:
    try:
        coordinate = float(cast(str | float, value))
    except (TypeError, ValueError):
        errors.append(f"CSV line {row_number}: {name} must be a valid number")
        return

    if not minimum <= coordinate <= maximum:
        errors.append(f"CSV line {row_number}: {name} must be between {minimum} and {maximum}")


def add_label(
    longitude: float,
    latitude: float,
    label: str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    source: str = "",
    note: str = "",
    path: Path = LABELS_CSV_PATH,
) -> None:
    """Validate and append one label to the ground-truth table."""
    row = pd.DataFrame(
        [
            {
                "longitude": longitude,
                "latitude": latitude,
                "start_date": config.CROP_YEAR_START if start_date is None else start_date,
                "end_date": config.CROP_YEAR_END if end_date is None else end_date,
                "label": label,
                "source": source,
                "note": note,
                "added_on": date.today().isoformat(),  # noqa: DTZ011
            }
        ],
        columns=_ALL_COLUMNS,
    )
    errors = validate_labels(row)
    if errors:
        raise ValueError("\n".join(errors))

    path.parent.mkdir(parents=True, exist_ok=True)
    row.to_csv(path, mode="a" if path.exists() else "w", header=not path.exists(), index=False)


def import_labels(src: Path, path: Path = LABELS_CSV_PATH) -> int:
    """Import labels, replacing existing rows that share the same spatial-period key."""
    incoming = pd.read_csv(src, dtype=str, keep_default_na=False)
    missing_columns = [column for column in LABELS_SCHEMA if column not in incoming.columns]
    if missing_columns:
        raise ValueError(f"Missing required column(s): {', '.join(missing_columns)}")

    for column in PROVENANCE_COLUMNS:
        if column not in incoming.columns:
            incoming[column] = ""
    incoming["added_on"] = date.today().isoformat()  # noqa: DTZ011
    incoming = incoming.loc[:, _ALL_COLUMNS].copy()

    errors = validate_labels(incoming)
    if errors:
        raise ValueError("\n".join(errors))

    incoming["longitude"] = incoming["longitude"].astype(float)
    incoming["latitude"] = incoming["latitude"].astype(float)
    return upsert_labels(incoming, path)


def upsert_labels(frame: pd.DataFrame, path: Path = LABELS_CSV_PATH) -> int:
    """Merge prepared labels into ``path`` with incoming rows taking precedence."""
    incoming = frame.loc[:, _ALL_COLUMNS].copy()
    errors = validate_labels(incoming)
    if errors:
        raise ValueError("\n".join(errors))

    existing = load_labels(path).loc[:, _ALL_COLUMNS]

    rows_by_key = dict(
        zip(
            _dedupe_keys(existing),
            existing.itertuples(index=False, name=None),
            strict=True,
        )
    )
    rows_by_key.update(
        zip(
            _dedupe_keys(incoming),
            incoming.itertuples(index=False, name=None),
            strict=True,
        )
    )

    merged = pd.DataFrame(rows_by_key.values(), columns=_ALL_COLUMNS)
    path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(path, index=False)
    return len(incoming)


def _dedupe_key(row: pd.Series) -> tuple[float, float, str, str]:
    return (
        round(float(row["longitude"]), 6),
        round(float(row["latitude"]), 6),
        str(row["start_date"]),
        str(row["end_date"]),
    )


def _dedupe_keys(frame: pd.DataFrame) -> list[tuple[float, float, str, str]]:
    """Return spatial-period dedupe keys for every row in ``frame``."""
    longitudes = np.char.mod("%.6f", frame["longitude"].to_numpy(dtype=float)).astype(float)
    latitudes = np.char.mod("%.6f", frame["latitude"].to_numpy(dtype=float)).astype(float)
    start_dates = frame["start_date"].astype(str).tolist()
    end_dates = frame["end_date"].astype(str).tolist()
    return list(
        zip(
            longitudes.tolist(),
            latitudes.tolist(),
            start_dates,
            end_dates,
            strict=True,
        )
    )


def summarize_labels(path: Path = LABELS_CSV_PATH) -> None:
    """Print a compact summary of label counts."""
    labels = load_labels(path)
    if labels.empty:
        log.info(f"No labels yet: {path}")
        return

    log.info(f"Labels: {path}")
    log.info(f"Total rows: {len(labels)}")
    for label, count in labels["label"].value_counts().items():
        note = " (new class (not in canned training set))" if label not in CANNED_CLASSES else ""
        log.info(f"{label}: {count}{note}")


def canonical_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return the deterministic, provenance-free frame consumed by extraction."""
    canonical = cast(pd.DataFrame, df.loc[:, LABELS_SCHEMA].copy())
    for column in ("start_date", "end_date"):
        canonical[column] = pd.to_datetime(canonical[column], errors="raise").dt.strftime(
            "%Y-%m-%d"
        )
    return canonical.sort_values(["longitude", "latitude", "start_date", "label"]).reset_index(
        drop=True
    )


def filter_labels_to_window(df: pd.DataFrame, start_date: str, end_date: str) -> pd.DataFrame:
    """Return labels whose periods overlap the given window."""
    overlaps = (df["end_date"] >= start_date) & (df["start_date"] <= end_date)
    return df.loc[overlaps].reset_index(drop=True).copy()


def holdout_conflicts(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    cell_deg: float = 0.5,
) -> dict:
    """Check spatial/period overlap between a train and a holdout label frame."""
    if train.empty or holdout.empty:
        return {"exact_keys": 0, "shared_cells": 0, "shared_cell_points": 0}

    train_keys = set(_dedupe_keys(train))
    holdout_keys = set(_dedupe_keys(holdout))

    def row_cells(frame: pd.DataFrame) -> list[tuple[int, int]]:
        longitudes, latitudes = geo.grid_cells(
            frame["longitude"].to_numpy(dtype=float),
            frame["latitude"].to_numpy(dtype=float),
            cell_deg,
        )
        return list(zip(longitudes, latitudes, strict=True))

    train_cells = row_cells(train)
    holdout_cells = row_cells(holdout)
    shared_cells = set(train_cells) & set(holdout_cells)
    shared_cell_points = sum(cell in shared_cells for cell in train_cells)
    shared_cell_points += sum(cell in shared_cells for cell in holdout_cells)
    return {
        "exact_keys": len(train_keys & holdout_keys),
        "shared_cells": len(shared_cells),
        "shared_cell_points": shared_cell_points,
    }


def check_holdout_conflicts(train_csv: Path, holdout_csv: Path, cell_deg: float = 0.5) -> dict:
    """Read train/holdout CSVs, guard against leakage, and return conflict counts."""
    train_csv = Path(train_csv)
    holdout_csv = Path(holdout_csv)
    train = pd.read_csv(train_csv, keep_default_na=False)
    holdout = pd.read_csv(holdout_csv, keep_default_na=False)
    conflicts = holdout_conflicts(train, holdout, cell_deg=cell_deg)
    if conflicts["exact_keys"] > 0:
        raise RuntimeError(
            f"{conflicts['exact_keys']} training point(s) share an exact spatial-period "
            f"key with the holdout set ({train_csv} vs {holdout_csv}); this is hard "
            "leakage -- remove the overlapping point(s) before validating."
        )
    if conflicts["shared_cells"] > 0:
        log.warning(
            "WARNING: holdout leakage risk detected\n"
            f"  {conflicts['shared_cells']} spatial cell(s) contain both train and "
            f"holdout points ({conflicts['shared_cell_points']} point(s) total).\n"
            "  The holdout accuracy metric below is optimistically biased by spatial "
            "autocorrelation between nearby train and holdout points.\n"
            f"  Train: {train_csv}\n"
            f"  Holdout: {holdout_csv}"
        )
    return conflicts


def holdout_conflicts_summary(conflicts: dict) -> str:
    return (
        f"Holdout conflicts: exact_keys={conflicts['exact_keys']}, "
        f"shared_cells={conflicts['shared_cells']}, "
        f"shared_cell_points={conflicts['shared_cell_points']}\n"
    )


def merge_training_points(
    base: pd.DataFrame,
    human: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> tuple[pd.DataFrame, dict]:
    """Merge window-matching human labels into base points with human precedence."""
    errors = validate_labels(human)
    if errors:
        raise ValueError("\n".join(errors))

    filtered_human = filter_labels_to_window(human, start_date, end_date)
    human_rows_in_window = len(filtered_human)
    if filtered_human.empty:
        deduped_human = cast(pd.DataFrame, filtered_human.loc[:, LABELS_SCHEMA].copy())
    else:
        human_keys = pd.Series(
            _dedupe_keys(filtered_human), index=filtered_human.index, dtype=object
        )
        deduped_human = cast(
            pd.DataFrame,
            filtered_human.loc[~human_keys.duplicated(keep="last"), LABELS_SCHEMA].copy(),
        )

    deduped_human_keys = set(_dedupe_keys(deduped_human))
    base_keys = pd.Series(_dedupe_keys(base), index=base.index, dtype=object)
    kept_base = cast(pd.DataFrame, base.loc[~base_keys.isin(deduped_human_keys), LABELS_SCHEMA])
    merged = canonical_frame(pd.concat([kept_base, deduped_human], ignore_index=True))

    human_counts = deduped_human["label"].value_counts().sort_index()
    stats = {
        "base_rows": len(base),
        "human_rows_total": len(human),
        "human_rows_in_window": human_rows_in_window,
        "human_overrides": len(set(base_keys) & deduped_human_keys),
        "merged_rows": len(merged),
        "per_class": {str(label): int(count) for label, count in human_counts.items()},
    }
    return merged, stats


def write_training_manifest(
    manifest_path: Path,
    *,
    base_csv: Path,
    human_csv: Path,
    merged_csv: Path,
    merge_stats: dict,
    bands: tuple[str, ...],
    start_date: str,
    end_date: str,
) -> dict:
    """Write the R-free audit manifest for a human-augmented training CSV.

    ``merge_stats['per_class']`` describes only the human rows. The manifest's
    ``merged.per_class`` is deliberately recomputed over the complete merged CSV.
    """
    base_csv = Path(base_csv)
    human_csv = Path(human_csv)
    merged_csv = Path(merged_csv)
    merged = pd.read_csv(merged_csv, keep_default_na=False)
    merged_counts = merged["label"].value_counts().sort_index()
    payload = {
        "base_csv": {
            "path": str(base_csv),
            "sha256": hashlib.sha256(base_csv.read_bytes()).hexdigest(),
            "rows": int(merge_stats["base_rows"]),
        },
        "human_csv": {
            "path": str(human_csv),
            "sha256": hashlib.sha256(human_csv.read_bytes()).hexdigest(),
            "rows": int(merge_stats["human_rows_total"]),
        },
        "merged": {
            "path": str(merged_csv),
            "rows": len(merged),
            "per_class": {str(label): int(count) for label, count in merged_counts.items()},
        },
        "human_rows_in_window": int(merge_stats["human_rows_in_window"]),
        "human_overrides": int(merge_stats["human_overrides"]),
        "bands": list(bands),
        "start_date": start_date,
        "end_date": end_date,
        "generated_on": date.today().isoformat(),  # noqa: DTZ011
    }
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def extraction_cache_key(
    df: pd.DataFrame,
    start_date: str,
    end_date: str,
    bands: tuple[str, ...],
    collection: str,
) -> str:
    """Hash canonical labels and extraction settings into a short stable key."""
    canonical_csv = canonical_frame(df).to_csv(index=False).encode("utf-8")
    settings = repr((start_date, end_date, tuple(bands), collection)).encode("utf-8")
    return hashlib.sha256(canonical_csv + settings).hexdigest()[:16]


def merge_review_frames(
    user_df: pd.DataFrame,
    class_df: pd.DataFrame,
    probs_df: pd.DataFrame,
) -> pd.DataFrame:
    """Combine user labels with model predictions and class probabilities."""
    join_columns = ["_join_longitude", "_join_latitude"]

    review = user_df.loc[:, ["longitude", "latitude", "label"]].copy()
    review = review.rename(columns={"label": "user_label"})
    review[join_columns[0]] = review["longitude"].round(6)
    review[join_columns[1]] = review["latitude"].round(6)

    predictions = class_df.loc[:, ["longitude", "latitude", "label"]].copy()
    predictions = predictions.rename(columns={"label": "predicted_label"})
    predictions[join_columns[0]] = predictions["longitude"].round(6)
    predictions[join_columns[1]] = predictions["latitude"].round(6)
    review = review.merge(
        predictions.loc[:, join_columns + ["predicted_label"]],
        how="left",
        on=join_columns,
    )

    class_columns = [
        column for column in probs_df.columns if column not in ("longitude", "latitude")
    ]
    probabilities = probs_df.copy()
    probabilities[join_columns[0]] = probabilities["longitude"].round(6)
    probabilities[join_columns[1]] = probabilities["latitude"].round(6)
    probability_columns = [f"prob_{column}" for column in class_columns]
    probabilities = probabilities.rename(
        columns=dict(zip(class_columns, probability_columns, strict=True))
    )
    review = review.merge(
        probabilities.loc[:, join_columns + probability_columns],
        how="left",
        on=join_columns,
    )

    predicted_labels = review["predicted_label"]
    review["match"] = predicted_labels.notna() & review["user_label"].eq(
        predicted_labels.fillna("")
    )
    review["predicted_label"] = predicted_labels.where(predicted_labels.notna(), pd.NA)
    review[probability_columns] = review[probability_columns].round(4)

    output_columns = [
        "longitude",
        "latitude",
        "user_label",
        "predicted_label",
        "match",
        *probability_columns,
    ]
    return (
        review.loc[:, output_columns]
        .sort_values(["match", "longitude", "latitude"])
        .reset_index(drop=True)
    )
