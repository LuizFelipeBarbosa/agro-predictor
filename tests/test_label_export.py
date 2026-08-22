import json
import math
import re
import subprocess
import sys
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from agro_predictor import __main__, runs
from agro_predictor.labeler import exports
from agro_predictor.labeler.app import create_app
from agro_predictor.labeler.models import Annotation, Candidate, SplitCell
from agro_predictor.labeler.models import Run as DatabaseRun
from agro_predictor.labels import validate_labels


def _candidate(run_id, index, longitude, latitude, label="Pasture"):
    return Candidate(
        run_id=run_id,
        source_tile="fixture",
        row_idx=index,
        col_idx=0,
        longitude=longitude,
        latitude=latitude,
        footprint_geojson=json.dumps({"type": "Polygon", "coordinates": []}),
        predicted_label=label,
        probabilities_json=json.dumps({label: 1.0}),
        confidence=1.0,
        margin=1.0,
        entropy=0.0,
        strategy="uncertainty",
        priority=float(index),
        status="reviewed",
    )


def _annotation(candidate_id, *, decision="confirm", label=None, revision=1, **fields):
    return Annotation(
        candidate_id=candidate_id,
        reviewer=fields.pop("reviewer", "alice"),
        decision=decision,
        selected_label=label,
        note=None,
        model_label_at_review="Pasture",
        model_probabilities_at_review=json.dumps({"Pasture": 1.0}),
        blind_review=False,
        revision=revision,
        **fields,
    )


def _seed_run(application, run_dir):
    manifest = runs.load_manifest(run_dir)
    with application.state.session_factory() as session:
        run = DatabaseRun(
            name=manifest.name,
            path=str(manifest.path),
            start_date=manifest.start_date,
            end_date=manifest.end_date,
            version=manifest.version,
            manifest_hash=manifest.manifest_hash,
        )
        session.add(run)
        session.commit()
        return run.id


def _add_confirmed_points(application, run_id, points, *, offset=0):
    with application.state.session_factory() as session:
        candidates = [
            _candidate(run_id, offset + index, longitude, latitude)
            for index, (longitude, latitude) in enumerate(points)
        ]
        session.add_all(candidates)
        session.flush()
        session.add_all([_annotation(candidate.id) for candidate in candidates])
        session.commit()


def _export_buckets(result):
    return {
        (row.longitude, row.latitude): bucket
        for bucket, path in (
            ("train", result.training_path),
            ("holdout", result.holdout_path),
        )
        for row in pd.read_csv(path).itertuples()
    }


@pytest.fixture
def export_api_context(tmp_path, make_run_dir):
    run_dir = make_run_dir()
    application = create_app(
        db_path=tmp_path / "labeler.sqlite",
        output_root=tmp_path,
        labels_dir=tmp_path / "labels",
    )
    with TestClient(application) as client:
        yield client, application, run_dir
    application.state.engine.dispose()


def _build_and_annotate_decisions(client):
    build = client.post(
        "/api/runs/test-run/candidates/build",
        json={"count": 6, "min_distance_m": 0, "strategy": "uncertainty"},
    )
    assert build.status_code == 200, build.text
    reviewed = []
    for index, decision in enumerate(
        ("confirm", "correct", "unsure", "mixed", "bad_imagery", "skip")
    ):
        reviewer = f"reviewer-{index}"
        candidate = client.get(
            "/api/queue/next",
            params={"run": "test-run", "reviewer": reviewer},
        ).json()
        body = {"reviewer": reviewer, "decision": decision}
        if decision == "correct":
            body["selected_label"] = "Forest"
        if decision == "confirm":
            body |= {
                "imagery_provider": "bdc-s2",
                "imagery_item_id": "scene-42",
                "imagery_date": "2024-02-03",
            }
        response = client.post(
            f"/api/candidates/{candidate['id']}/annotations", json=body
        )
        assert response.status_code == 200, response.text
        reviewed.append((candidate, response.json()))
    return reviewed


def test_export_api_exports_only_confirm_correct_with_exact_provenance(
    export_api_context,
):
    client, _, _ = export_api_context
    reviewed = _build_and_annotate_decisions(client)

    response = client.post(
        "/api/runs/test-run/exports", json={"created_by": "test-suite"}
    )

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["train_count"] + result["holdout_count"] == 2
    assert result["skipped_not_eligible"] == 4
    assert result["per_class"] == dict(
        sorted(Counter((reviewed[0][0]["predicted_label"], "Forest")).items())
    )
    frames = [
        pd.read_csv(result[name], keep_default_na=False)
        for name in ("training_path", "holdout_path")
    ]
    exported = pd.concat([frame for frame in frames if not frame.empty], ignore_index=True)
    assert set(exported["label"]) == {reviewed[0][0]["predicted_label"], "Forest"}
    assert set(exported["source"]) == {
        "web-labeler:reviewer-0:test-run",
        "web-labeler:reviewer-1:test-run",
    }
    confirm_note = exported.loc[
        exported["note"].str.startswith("decision=confirm"), "note"
    ].item()
    correct_note = exported.loc[
        exported["note"].str.startswith("decision=correct"), "note"
    ].item()
    assert confirm_note == (
        f"decision=confirm; candidate={reviewed[0][0]['id']}; "
        "imagery=scene-42@2024-02-03"
    )
    assert correct_note == f"decision=correct; candidate={reviewed[1][0]['id']}"
    assert set(exported["added_on"]) == {date.today().isoformat()}  # noqa: DTZ011
    assert all(validate_labels(frame) == [] for frame in frames)

    stored = client.get(f"/api/exports/{result['export_id']}")
    assert stored.status_code == 200
    assert stored.json()["run"] == "test-run"
    assert stored.json()["created_by"] == "test-suite"
    assert re.fullmatch(r"[0-9a-f]{64}", stored.json()["annotation_hash"])
    assert client.get("/api/exports/999999").status_code == 404


def test_export_uses_latest_active_revision_and_excludes_superseded(
    tmp_path, make_run_dir
):
    run_dir = make_run_dir()
    application = create_app(
        db_path=tmp_path / "labeler.sqlite",
        output_root=tmp_path,
        labels_dir=tmp_path / "labels",
    )
    run_id = _seed_run(application, run_dir)
    with application.state.session_factory() as session:
        candidates = [
            _candidate(run_id, index, -54.0 + index, -20.0) for index in range(3)
        ]
        session.add_all(candidates)
        session.flush()
        session.add_all(
            [
                _annotation(candidates[0].id, revision=1),
                _annotation(
                    candidates[0].id,
                    decision="correct",
                    label="Forest",
                    revision=2,
                ),
                _annotation(
                    candidates[1].id,
                    superseded_at=datetime.now(UTC),
                ),
                _annotation(candidates[2].id),
            ]
        )
        session.commit()

    result = exports.export_run(
        "test-run",
        "test-suite",
        session_factory=application.state.session_factory,
        output_root=tmp_path,
        labels_dir=tmp_path / "labels",
    )
    frames = [pd.read_csv(result.training_path), pd.read_csv(result.holdout_path)]
    exported = pd.concat(
        [frame for frame in frames if not frame.empty], ignore_index=True
    )

    assert len(exported) == 2
    assert set(exported["label"]) == {"Forest", "Pasture"}
    assert candidates[1].id not in {
        int(note.split("candidate=")[1].split(";")[0]) for note in exported["note"]
    }
    application.state.engine.dispose()


def test_export_rejects_run_with_unknown_window(tmp_path, make_run_dir):
    run_dir = make_run_dir(short_form=True)
    application = create_app(
        db_path=tmp_path / "labeler.sqlite",
        output_root=tmp_path,
        labels_dir=tmp_path / "labels",
    )
    _seed_run(application, run_dir)

    with pytest.raises(RuntimeError, match="re-run the classification.*legend window"):
        exports.export_run(
            "test-run",
            "test-suite",
            session_factory=application.state.session_factory,
            output_root=tmp_path,
            labels_dir=tmp_path / "labels",
        )
    application.state.engine.dispose()


def test_frozen_split_keeps_old_and_same_cell_points_together(
    tmp_path, make_run_dir
):
    run_dir = make_run_dir()
    application = create_app(
        db_path=tmp_path / "labeler.sqlite",
        output_root=tmp_path,
        labels_dir=tmp_path / "labels",
    )
    run_id = _seed_run(application, run_dir)

    def add_points(points, offset):
        with application.state.session_factory() as session:
            candidates = [
                _candidate(run_id, offset + index, longitude, latitude)
                for index, (longitude, latitude) in enumerate(points)
            ]
            session.add_all(candidates)
            session.flush()
            session.add_all([_annotation(candidate.id) for candidate in candidates])
            session.commit()

    old_points = [(-70.0 + index * 0.5, -20.25) for index in range(20)]
    add_points(old_points, 0)
    first = exports.export_run(
        "test-run",
        "first",
        session_factory=application.state.session_factory,
        output_root=tmp_path,
        labels_dir=tmp_path / "labels",
    )
    first_buckets = {}
    for bucket, path in (("train", first.training_path), ("holdout", first.holdout_path)):
        for row in pd.read_csv(path).itertuples():
            first_buckets[(row.longitude, row.latitude)] = bucket

    same_cell_points = [(longitude + 0.01, latitude + 0.01) for longitude, latitude in old_points]
    new_cell_points = [(-60.0 + index * 0.5, -21.25) for index in range(20)]
    add_points(same_cell_points, 100)
    add_points(new_cell_points, 200)
    second = exports.export_run(
        "test-run",
        "second",
        session_factory=application.state.session_factory,
        output_root=tmp_path,
        labels_dir=tmp_path / "labels",
    )

    train = pd.read_csv(second.training_path)
    holdout = pd.read_csv(second.holdout_path)
    second_buckets = {
        (row.longitude, row.latitude): bucket
        for bucket, frame in (("train", train), ("holdout", holdout))
        for row in frame.itertuples()
    }
    for old_point, same_cell_point in zip(old_points, same_cell_points, strict=True):
        assert second_buckets[old_point] == first_buckets[old_point]
        assert second_buckets[same_cell_point] == first_buckets[old_point]

    assert len(holdout) / (len(train) + len(holdout)) == pytest.approx(0.2, abs=0.05)
    train_cells = {
        (math.floor(row.longitude / 0.5), math.floor(row.latitude / 0.5))
        for row in train.itertuples()
    }
    holdout_cells = {
        (math.floor(row.longitude / 0.5), math.floor(row.latitude / 0.5))
        for row in holdout.itertuples()
    }
    assert train_cells.isdisjoint(holdout_cells)
    with application.state.session_factory() as session:
        cells = session.query(SplitCell).all()
        assert len(cells) == len(train_cells | holdout_cells)
    application.state.engine.dispose()


def test_first_two_cell_export_has_holdout_representation(tmp_path, make_run_dir):
    run_dir = make_run_dir()
    application = create_app(
        db_path=tmp_path / "labeler.sqlite",
        output_root=tmp_path,
        labels_dir=tmp_path / "labels",
    )
    run_id = _seed_run(application, run_dir)
    _add_confirmed_points(
        application,
        run_id,
        [(-54.4, -20.4), (-53.4, -21.4)],
    )

    result = exports.export_run(
        "test-run",
        "test-suite",
        session_factory=application.state.session_factory,
        output_root=tmp_path,
        labels_dir=tmp_path / "labels",
    )

    assert result.holdout_count >= 1
    assert result.train_count >= 1
    application.state.engine.dispose()


def test_first_single_cell_export_keeps_every_point_in_train(tmp_path, make_run_dir):
    run_dir = make_run_dir()
    application = create_app(
        db_path=tmp_path / "labeler.sqlite",
        output_root=tmp_path,
        labels_dir=tmp_path / "labels",
    )
    run_id = _seed_run(application, run_dir)
    _add_confirmed_points(
        application,
        run_id,
        [(-54.40, -20.40), (-54.35, -20.35)],
    )

    result = exports.export_run(
        "test-run",
        "test-suite",
        session_factory=application.state.session_factory,
        output_root=tmp_path,
        labels_dir=tmp_path / "labels",
    )

    assert result.train_count == 2
    assert result.holdout_count == 0
    application.state.engine.dispose()


def test_starvation_guard_split_cells_remain_frozen_on_reexport(
    tmp_path, make_run_dir
):
    run_dir = make_run_dir()
    application = create_app(
        db_path=tmp_path / "labeler.sqlite",
        output_root=tmp_path,
        labels_dir=tmp_path / "labels",
    )
    run_id = _seed_run(application, run_dir)
    first_points = [(-54.4, -20.4), (-53.4, -21.4)]
    _add_confirmed_points(application, run_id, first_points)
    first = exports.export_run(
        "test-run",
        "first",
        session_factory=application.state.session_factory,
        output_root=tmp_path,
        labels_dir=tmp_path / "labels",
    )
    first_buckets = _export_buckets(first)
    with application.state.session_factory() as session:
        stored_before = {
            (cell.cell_lon, cell.cell_lat): cell.bucket
            for cell in session.query(SplitCell).all()
        }

    same_cell_points = [
        (longitude + 0.01, latitude + 0.01)
        for longitude, latitude in first_points
    ]
    _add_confirmed_points(application, run_id, same_cell_points, offset=100)
    second = exports.export_run(
        "test-run",
        "second",
        session_factory=application.state.session_factory,
        output_root=tmp_path,
        labels_dir=tmp_path / "labels",
    )
    second_buckets = _export_buckets(second)

    for old_point, same_cell_point in zip(first_points, same_cell_points, strict=True):
        assert second_buckets[old_point] == first_buckets[old_point]
        assert second_buckets[same_cell_point] == first_buckets[old_point]
    with application.state.session_factory() as session:
        stored_after = {
            (cell.cell_lon, cell.cell_lat): cell.bucket
            for cell in session.query(SplitCell).all()
        }
    assert stored_after == stored_before
    application.state.engine.dispose()


def test_labeler_export_cli_prints_summary(monkeypatch, tmp_path, capsys):
    result = exports.ExportResult(
        export_id=7,
        training_path=tmp_path / "train.csv",
        holdout_path=tmp_path / "holdout.csv",
        train_count=8,
        holdout_count=2,
        skipped_not_eligible=4,
        per_class={"Forest": 3, "Pasture": 7},
    )
    monkeypatch.setattr(exports, "export_run", lambda *args, **kwargs: result)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "agro-predictor",
            "labeler",
            "export",
            "--run",
            "test-run",
            "--db",
            str(tmp_path / "labeler.sqlite"),
            "--output-root",
            str(tmp_path),
        ],
    )

    assert __main__.main() == 0
    output = capsys.readouterr().out
    assert "Export id: 7" in output
    assert "Train: 8" in output and "Holdout: 2" in output
    assert "Forest=3, Pasture=7" in output
    assert str(result.training_path) in output
    assert str(result.holdout_path) in output


def test_importing_labeler_exports_does_not_import_pysits():
    repo_root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, agro_predictor.labeler.exports; "
                "assert 'pysits' not in sys.modules; "
                "assert 'rpy2' not in sys.modules; "
                "assert 'agro_predictor.pipeline' not in sys.modules"
            ),
        ],
        check=True,
        cwd=repo_root,
    )
