"""Export approved annotations to deterministic sits-compatible label CSVs."""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TypedDict, cast

import numpy as np
import pandas as pd
from sqlalchemy import select

from agro_predictor import config, geo, labels, runs
from agro_predictor.labeler.models import Annotation, Candidate, Export, SplitCell
from agro_predictor.labeler.models import Run as DatabaseRun

_ELIGIBLE_DECISIONS = {"confirm", "correct"}
_EXPORT_COLUMNS = labels.LABELS_SCHEMA + labels.PROVENANCE_COLUMNS
_CELL_DEGREES = 0.5
_HOLDOUT_FRACTION = 0.2
_SPLIT_SEED = 42


@dataclass(frozen=True)
class ExportResult:
    export_id: int
    training_path: Path
    holdout_path: Path
    train_count: int
    holdout_count: int
    skipped_not_eligible: int
    per_class: dict[str, int]


class _ExportRow(TypedDict):
    longitude: float
    latitude: float
    start_date: str
    end_date: str
    label: str
    source: str
    note: str
    added_on: str


def _assign_split_cells(
    session,
    point_cells: list[tuple[int, int]],
) -> dict[tuple[int, int], str]:
    stored = {
        (cell.cell_lon, cell.cell_lat): cell.bucket for cell in session.scalars(select(SplitCell))
    }
    cells = set(point_cells)
    invalid_buckets = {
        bucket
        for cell, bucket in stored.items()
        if cell in cells and bucket not in {"train", "holdout"}
    }
    if invalid_buckets:
        raise RuntimeError(
            "stored split cells contain invalid bucket(s): " + ", ".join(sorted(invalid_buckets))
        )

    counts = Counter(point_cells)
    total_points = len(point_cells)
    holdout_points = sum(count for cell, count in counts.items() if stored.get(cell) == "holdout")
    new_cells = sorted(cells - stored.keys())
    permutation = np.random.default_rng(_SPLIT_SEED).permutation(len(new_cells))
    for position in permutation:
        cell = new_cells[int(position)]
        cell_points = counts[cell]
        if (total_points >= 2 and len(cells) >= 2 and holdout_points == 0) or (
            (holdout_points + cell_points) / total_points <= _HOLDOUT_FRACTION
        ):
            bucket = "holdout"
            holdout_points += cell_points
        else:
            bucket = "train"
        stored[cell] = bucket
        session.add(SplitCell(cell_lon=cell[0], cell_lat=cell[1], bucket=bucket))
    return {cell: stored[cell] for cell in cells}


def _active_annotations(session, run_id: int) -> list[tuple[Candidate, Annotation]]:
    rows = session.execute(
        select(Candidate, Annotation)
        .join(Annotation, Annotation.candidate_id == Candidate.id)
        .where(
            Candidate.run_id == run_id,
            Annotation.superseded_at.is_(None),
        )
        .order_by(Candidate.id, Annotation.revision.desc(), Annotation.id.desc())
    )
    latest: dict[int, tuple[Candidate, Annotation]] = {}
    for candidate, annotation in rows:
        latest.setdefault(candidate.id, (candidate, annotation))
    return list(latest.values())


def _annotation_row(
    candidate: Candidate,
    annotation: Annotation,
    *,
    run_name: str,
    start_date: str,
    end_date: str,
    added_on: str,
) -> _ExportRow:
    label = (
        annotation.model_label_at_review
        if annotation.decision == "confirm"
        else annotation.selected_label
    )
    note = f"decision={annotation.decision}; candidate={candidate.id}"
    if annotation.imagery_provider and annotation.item_id and annotation.date:
        note += f"; imagery={annotation.item_id}@{annotation.date}"
    return {
        "longitude": candidate.longitude,
        "latitude": candidate.latitude,
        "start_date": start_date,
        "end_date": end_date,
        "label": cast(str, label),
        "source": f"web-labeler:{annotation.reviewer}:{run_name}",
        "note": note,
        "added_on": added_on,
    }


def _validated_export_frame(rows_to_export: list[_ExportRow]) -> pd.DataFrame:
    frame = pd.DataFrame(rows_to_export, columns=_EXPORT_COLUMNS)
    frame = frame.sort_values(["longitude", "latitude"], kind="mergesort").reset_index(drop=True)
    errors = labels.validate_labels(frame)
    if errors:
        raise RuntimeError("\n".join(errors))
    return frame


def export_run(
    run_name: str,
    created_by: str,
    *,
    session_factory,
    output_root: Path = config.OUTPUT_ROOT,
    labels_dir: Path = config.LABELS_DIR,
) -> ExportResult:
    """Export active approved annotations and persist their frozen spatial split."""
    with session_factory() as session:
        run_row = session.scalar(select(DatabaseRun).where(DatabaseRun.name == run_name))
        if run_row is None:
            raise RuntimeError(f"run '{run_name}' not found")

        manifest = runs.load_manifest(Path(output_root) / run_name)
        if manifest.start_date is None or manifest.end_date is None:
            raise RuntimeError(
                f"run '{run_name}' has no recorded start/end date window; re-run the "
                "classification to record the legend window before exporting labels"
            )

        latest_annotations = _active_annotations(session, run_row.id)
        eligible = [pair for pair in latest_annotations if pair[1].decision in _ELIGIBLE_DECISIONS]
        skipped_not_eligible = len(latest_annotations) - len(eligible)
        if not eligible:
            raise RuntimeError(f"run '{run_name}' has no eligible annotations to export")

        added_on = date.today().isoformat()  # noqa: DTZ011
        export_rows = [
            _annotation_row(
                candidate,
                annotation,
                run_name=manifest.name,
                start_date=manifest.start_date,
                end_date=manifest.end_date,
                added_on=added_on,
            )
            for candidate, annotation in eligible
        ]
        longitudes = np.array([row["longitude"] for row in export_rows], dtype=float)
        latitudes = np.array([row["latitude"] for row in export_rows], dtype=float)
        cols, rows = geo.grid_cells(longitudes, latitudes, _CELL_DEGREES)
        point_cells = list(zip(cols.tolist(), rows.tolist(), strict=True))
        buckets = _assign_split_cells(session, point_cells)

        train_rows: list[_ExportRow] = []
        holdout_rows: list[_ExportRow] = []
        for row, cell in zip(export_rows, point_cells, strict=True):
            destination = holdout_rows if buckets[cell] == "holdout" else train_rows
            destination.append(row)

        training_frame = _validated_export_frame(train_rows)
        holdout_frame = _validated_export_frame(holdout_rows)
        labels_dir = Path(labels_dir)
        labels_dir.mkdir(parents=True, exist_ok=True)
        training_path = labels_dir / f"web_{run_name}_train.csv"
        holdout_path = labels_dir / f"web_{run_name}_holdout.csv"
        training_frame.to_csv(training_path, index=False)
        holdout_frame.to_csv(holdout_path, index=False)

        hash_entries = sorted(
            f"{candidate.id}:{annotation.decision}:{row['label']}"
            for (candidate, annotation), row in zip(eligible, export_rows, strict=True)
        )
        export = Export(
            run_id=run_row.id,
            annotation_hash=hashlib.sha256("\n".join(hash_entries).encode()).hexdigest(),
            training_path=str(training_path),
            holdout_path=str(holdout_path),
            created_by=created_by,
        )
        session.add(export)
        session.commit()

        per_class = Counter(row["label"] for row in export_rows)
        return ExportResult(
            export_id=export.id,
            training_path=training_path,
            holdout_path=holdout_path,
            train_count=len(training_frame),
            holdout_count=len(holdout_frame),
            skipped_not_eligible=skipped_not_eligible,
            per_class={label: per_class[label] for label in sorted(per_class)},
        )
