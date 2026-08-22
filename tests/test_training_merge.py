import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from agro_predictor import __main__, config, validation
from agro_predictor.labels import (
    LABELS_SCHEMA,
    check_holdout_conflicts,
    holdout_conflicts,
    holdout_conflicts_summary,
    merge_training_points,
    write_training_manifest,
)


def _frame(rows):
    return pd.DataFrame(rows, columns=LABELS_SCHEMA)


def test_holdout_conflicts_counts_distinct_exact_keys():
    train = _frame(
        [
            [-54.4, -20.4, "2023-09-14", "2024-08-31", "Pasture"],
            [-54.4, -20.4, "2023-09-14", "2024-08-31", "Forest"],
        ]
    )
    holdout = _frame(
        [[-54.4, -20.4, "2023-09-14", "2024-08-31", "Cerrado"]]
    )

    assert holdout_conflicts(train, holdout) == {
        "exact_keys": 1,
        "shared_cells": 1,
        "shared_cell_points": 3,
    }


def test_holdout_conflicts_counts_shared_cell_points_without_exact_overlap():
    train = _frame(
        [
            [-54.40, -20.40, "2023-09-14", "2024-08-31", "Pasture"],
            [-54.35, -20.35, "2023-09-14", "2024-08-31", "Forest"],
            [-52.40, -22.40, "2023-09-14", "2024-08-31", "Water"],
        ]
    )
    holdout = _frame(
        [
            [-54.45, -20.45, "2023-09-14", "2024-08-31", "Cerrado"],
            [-50.40, -24.40, "2023-09-14", "2024-08-31", "Wetland"],
        ]
    )

    assert holdout_conflicts(train, holdout) == {
        "exact_keys": 0,
        "shared_cells": 1,
        "shared_cell_points": 3,
    }


def test_holdout_conflicts_returns_zeros_for_disjoint_frames():
    train = _frame(
        [[-54.4, -20.4, "2023-09-14", "2024-08-31", "Pasture"]]
    )
    holdout = _frame(
        [[-50.4, -24.4, "2023-09-14", "2024-08-31", "Forest"]]
    )

    assert holdout_conflicts(train, holdout) == {
        "exact_keys": 0,
        "shared_cells": 0,
        "shared_cell_points": 0,
    }


@pytest.mark.parametrize("empty_side", ["train", "holdout", "both"])
def test_holdout_conflicts_handles_empty_frames(empty_side):
    populated = _frame(
        [[-54.4, -20.4, "2023-09-14", "2024-08-31", "Pasture"]]
    )
    train = pd.DataFrame() if empty_side in {"train", "both"} else populated
    holdout = pd.DataFrame() if empty_side in {"holdout", "both"} else populated

    assert holdout_conflicts(train, holdout) == {
        "exact_keys": 0,
        "shared_cells": 0,
        "shared_cell_points": 0,
    }


def test_check_holdout_conflicts_rejects_exact_overlap(tmp_path):
    train_csv = tmp_path / "train.csv"
    holdout_csv = tmp_path / "holdout.csv"
    point = [-54.4, -20.4, "2023-09-14", "2024-08-31", "Pasture"]
    _frame([point, point]).to_csv(train_csv, index=False)
    _frame([point]).to_csv(holdout_csv, index=False)

    with pytest.raises(RuntimeError, match=r"1 training point\(s\)"):
        check_holdout_conflicts(train_csv, holdout_csv)


def test_check_holdout_conflicts_warns_for_shared_cell_only(
    tmp_path, capsys
):
    train_csv = tmp_path / "train.csv"
    holdout_csv = tmp_path / "holdout.csv"
    _frame(
        [
            [-54.40, -20.40, "2023-09-14", "2024-08-31", "Pasture"],
            [-54.35, -20.35, "2023-09-14", "2024-08-31", "Forest"],
        ]
    ).to_csv(train_csv, index=False)
    _frame(
        [[-54.45, -20.45, "2023-09-14", "2024-08-31", "Cerrado"]]
    ).to_csv(holdout_csv, index=False)

    conflicts = check_holdout_conflicts(train_csv, holdout_csv)

    assert conflicts == {
        "exact_keys": 0,
        "shared_cells": 1,
        "shared_cell_points": 3,
    }
    warning = capsys.readouterr().out
    assert "WARNING" in warning
    assert "1 spatial cell(s)" in warning
    assert "3 point(s) total" in warning
    assert "optimistically biased" in warning
    assert warning.count("\n") >= 4


def test_check_holdout_conflicts_returns_zeros_without_warning(tmp_path, capsys):
    train_csv = tmp_path / "train.csv"
    holdout_csv = tmp_path / "holdout.csv"
    _frame(
        [[-54.4, -20.4, "2023-09-14", "2024-08-31", "Pasture"]]
    ).to_csv(train_csv, index=False)
    _frame(
        [[-50.4, -24.4, "2023-09-14", "2024-08-31", "Forest"]]
    ).to_csv(holdout_csv, index=False)

    conflicts = check_holdout_conflicts(train_csv, holdout_csv)

    assert conflicts == {
        "exact_keys": 0,
        "shared_cells": 0,
        "shared_cell_points": 0,
    }
    assert capsys.readouterr().out == ""


def test_holdout_conflicts_are_ready_for_accuracy_and_summary_artifacts():
    conflicts = {"exact_keys": 0, "shared_cells": 2, "shared_cell_points": 7}
    payload = {"holdout_conflicts": conflicts}
    summary = holdout_conflicts_summary(conflicts)

    assert payload["holdout_conflicts"] == conflicts
    assert summary == (
        "Holdout conflicts: exact_keys=0, shared_cells=2, "
        "shared_cell_points=7\n"
    )


def test_importing_labels_holdout_helper_does_not_import_pysits():
    repo_root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from agro_predictor.labels import check_holdout_conflicts; "
                "assert callable(check_holdout_conflicts); "
                "assert 'pysits' not in sys.modules; "
                "assert 'rpy2' not in sys.modules"
            ),
        ],
        check=True,
        cwd=repo_root,
    )


def test_merge_training_points_human_precedence_window_dedupe_and_stats():
    base = _frame(
        [
            [-54.5, -20.5, "2023-09-14", "2024-08-31", "Pasture"],
            [-53.5, -21.5, "2023-09-14", "2024-08-31", "Forest"],
        ]
    )
    human = _frame(
        [
            [-54.5, -20.5, "2023-09-14", "2024-08-31", "Cerrado"],
            [-54.5, -20.5, "2023-09-14", "2024-08-31", "Soybean"],
            [-52.5, -22.5, "2024-01-01", "2024-06-01", "Water"],
            [-51.5, -23.5, "2022-01-01", "2022-06-01", "Wetland"],
        ]
    )

    merged, stats = merge_training_points(
        base, human, "2023-09-14", "2024-08-31"
    )

    assert tuple(merged.columns) == LABELS_SCHEMA
    assert merged["label"].tolist() == ["Soybean", "Forest", "Water"]
    assert stats == {
        "base_rows": 2,
        "human_rows_total": 4,
        "human_rows_in_window": 3,
        "human_overrides": 1,
        "merged_rows": 3,
        "per_class": {"Soybean": 1, "Water": 1},
    }


def test_merge_training_points_reports_all_invalid_human_fields():
    base = _frame(
        [[-54.5, -20.5, "2023-09-14", "2024-08-31", "Pasture"]]
    )
    human = _frame(
        [[-80.0, -20.5, "2023-09-14", "2024-08-31", "bad label"]]
    )

    with pytest.raises(ValueError) as raised:
        merge_training_points(base, human, "2023-09-14", "2024-08-31")

    assert "longitude" in str(raised.value)
    assert "label must match" in str(raised.value)


def test_human_labels_config_requires_base_samples():
    invalid = replace(
        config.smoke(),
        human_labels_csv=config.LABELS_DIR / "web_test_train.csv",
    )

    with pytest.raises(ValueError, match="--human-labels-csv requires --samples-csv"):
        config.validate_human_labels_config(invalid)


def test_write_training_manifest_records_hashes_counts_and_full_classes(tmp_path):
    base_csv = tmp_path / "base.csv"
    human_csv = tmp_path / "human.csv"
    merged_csv = tmp_path / "training_points.csv"
    manifest_path = tmp_path / "training_manifest.json"
    _frame(
        [
            [-54.5, -20.5, "2023-09-14", "2024-08-31", "Pasture"],
            [-53.5, -21.5, "2023-09-14", "2024-08-31", "Forest"],
        ]
    ).to_csv(base_csv, index=False)
    _frame(
        [[-54.5, -20.5, "2023-09-14", "2024-08-31", "Cerrado"]]
    ).to_csv(human_csv, index=False)
    _frame(
        [
            [-54.5, -20.5, "2023-09-14", "2024-08-31", "Cerrado"],
            [-53.5, -21.5, "2023-09-14", "2024-08-31", "Forest"],
        ]
    ).to_csv(merged_csv, index=False)
    stats = {
        "base_rows": 2,
        "human_rows_total": 1,
        "human_rows_in_window": 1,
        "human_overrides": 1,
        "merged_rows": 2,
        "per_class": {"Cerrado": 1},
    }

    payload = write_training_manifest(
        manifest_path,
        base_csv=base_csv,
        human_csv=human_csv,
        merged_csv=merged_csv,
        merge_stats=stats,
        bands=("NDVI", "EVI"),
        start_date="2023-09-14",
        end_date="2024-08-31",
    )

    assert json.loads(manifest_path.read_text()) == payload
    assert payload["base_csv"] == {
        "path": str(base_csv),
        "sha256": hashlib.sha256(base_csv.read_bytes()).hexdigest(),
        "rows": 2,
    }
    assert payload["human_csv"]["sha256"] == hashlib.sha256(
        human_csv.read_bytes()
    ).hexdigest()
    assert payload["merged"]["per_class"] == {"Cerrado": 1, "Forest": 1}
    assert payload["generated_on"] == date.today().isoformat()  # noqa: DTZ011


def test_labeler_compare_prints_before_after_deltas(monkeypatch, tmp_path, capsys):
    canned = {
        "before": {
            "overall_accuracy": 0.7,
            "kappa": 0.5,
            "per_class": {
                "Forest": {"producer_accuracy": 0.6, "user_accuracy": 0.8},
                "Pasture": {"producer_accuracy": 0.5, "user_accuracy": None},
            },
        },
        "after": {
            "overall_accuracy": 0.8,
            "kappa": 0.65,
            "per_class": {
                "Forest": {"producer_accuracy": 0.75, "user_accuracy": 0.85},
                "Water": {"producer_accuracy": 0.4, "user_accuracy": 0.3},
            },
        },
    }
    monkeypatch.setattr(
        validation,
        "validate_map",
        lambda run_dir, points_csv, state: canned[run_dir.name],
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "agro-predictor",
            "labeler",
            "compare",
            "--points",
            str(tmp_path / "points.csv"),
            "--runs",
            "before",
            "after",
            "--output-root",
            str(tmp_path),
        ],
    )

    assert __main__.main() == 0
    output = capsys.readouterr().out
    assert "before" in output and "0.7000" in output and "0.5000" in output
    assert "after" in output and "0.8000" in output and "0.6500" in output
    assert "Forest" in output
    assert "0.1500" in output
    assert "0.0500" in output
