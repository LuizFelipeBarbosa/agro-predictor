"""Persistent per-month resume state for the timelapse pipeline."""

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from agro_predictor import config


@dataclass
class MonthManifest:
    month: str
    grid_id: str
    data: dict


def manifest_path(month: str) -> Path:
    return config.TIMELAPSE_ROOT / "manifest" / f"{month}.json"


def load_manifest(month: str, grid_id: str) -> MonthManifest:
    """Load a month's resume state or return a new in-memory skeleton."""
    path = manifest_path(month)
    if not path.exists():
        data = {
            "month": month,
            "grid_id": grid_id,
            "composite_dates": [],
            "expected_tiles": [],
            "missing_items": [],
            "stages": {},
        }
        return MonthManifest(month=month, grid_id=grid_id, data=data)

    with path.open(encoding="utf-8") as source:
        data = json.load(source)
    if data.get("grid_id") != grid_id:
        raise ValueError(
            f"Manifest grid ID mismatch in {path}: expected {grid_id!r}, "
            f"found {data.get('grid_id')!r}"
        )
    return MonthManifest(month=month, grid_id=grid_id, data=data)


def save_manifest(m: MonthManifest) -> None:
    """Atomically persist a month's complete manifest payload."""
    m.data["month"] = m.month
    m.data["grid_id"] = m.grid_id
    path = manifest_path(m.month)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(m.data, temporary, indent=2, sort_keys=True)
            temporary.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def stage_done(m: MonthManifest, stage: str) -> bool:
    return m.data["stages"].get(stage, {}).get("state") == "done"


def artifact_ok(m: MonthManifest, stage: str) -> bool:
    if not stage_done(m, stage):
        return False
    stage_data = m.data["stages"][stage]
    path = stage_data.get("path")
    expected_size = stage_data.get("size")
    if not path or expected_size is None:
        return False
    try:
        return Path(path).stat().st_size == expected_size
    except (OSError, TypeError):
        return False


def mark_stage(
    m: MonthManifest,
    stage: str,
    *,
    state: str,
    **fields,
) -> None:
    m.data["stages"][stage] = {
        "state": state,
        "at": datetime.now(UTC).isoformat(),
        **fields,
    }
    save_manifest(m)
