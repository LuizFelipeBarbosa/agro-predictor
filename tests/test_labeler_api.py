import io
import json
import logging
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from PIL import Image
from rasterio.transform import xy
from rasterio.warp import transform as warp_transform
from sqlalchemy import MetaData, func, select, text

from agro_predictor import class_catalog, config, runs
from agro_predictor.labeler import annotations, candidates, db
from agro_predictor.labeler.app import create_app, serve
from agro_predictor.labeler.models import Annotation, Base, Candidate
from agro_predictor.labeler.models import Run as DatabaseRun


@pytest.fixture
def api_context(tmp_path, make_run_dir):
    run_dir = make_run_dir()
    application = create_app(
        db_path=tmp_path / "labeler.sqlite",
        labels_dir=tmp_path / "labels",
        output_root=tmp_path,
    )
    with TestClient(application) as client:
        yield client, application, run_dir
    application.state.engine.dispose()


def _wait_for_build(client, job_id, *, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/api/runs/test-run/candidates/build/{job_id}")
        assert response.status_code == 200, response.text
        body = response.json()
        if body["state"] in {"done", "error"}:
            return body
        time.sleep(0.005)
    pytest.fail(f"candidate build {job_id} did not finish within {timeout} seconds")


def _build(client, *, count=6, strategy="uncertainty"):
    response = client.post(
        "/api/runs/test-run/candidates/build",
        json={
            "strategy": strategy,
            "count": count,
            "min_distance_m": 0,
            "seed": 7,
        },
    )
    assert response.status_code == 202, response.text
    job = _wait_for_build(client, response.json()["job_id"])
    assert job["state"] == "done", job
    assert job["result"] is not None
    return job["result"]


def _next(client, reviewer):
    response = client.get(
        "/api/queue/next",
        params={"run": "test-run", "reviewer": reviewer},
    )
    assert response.status_code == 200, response.text
    return response.json()


def _annotate(client, candidate_id, reviewer, decision, **fields):
    response = client.post(
        f"/api/candidates/{candidate_id}/annotations",
        json={"reviewer": reviewer, "decision": decision, **fields},
    )
    assert response.status_code == 200, response.text
    return response.json()


def _xyz(longitude, latitude, zoom):
    scale = 2**zoom
    x_coord = int((longitude + 180.0) / 360.0 * scale)
    latitude_radians = math.radians(latitude)
    y_coord = int((1.0 - math.asinh(math.tan(latitude_radians)) / math.pi) / 2.0 * scale)
    return zoom, x_coord, y_coord


def _fixture_point(run_dir, row=1, col=1):
    class_path = next(run_dir.glob("*_class_v1.tif"))
    with rasterio.open(class_path) as source:
        native_x, native_y = xy(source.transform, row, col, offset="center")
        longitude, latitude = warp_transform(
            source.crs,
            "EPSG:4326",
            [native_x],
            [native_y],
        )
        class_code = int(source.read(1)[row, col])
    return longitude[0], latitude[0], class_code


def test_run_listing_manifest_progress_and_classes(api_context):
    client, _, run_dir = api_context

    classes = client.get("/api/classes")
    run_list = client.get("/api/runs")
    manifest = client.get("/api/runs/test-run/manifest")
    progress = client.get("/api/runs/test-run/progress")

    assert classes.status_code == 200
    assert len(classes.json()) == 19
    assert run_list.status_code == 200
    assert run_list.json() == [
        {
            "name": "test-run",
            "start_date": "2023-09-14",
            "end_date": "2024-08-28",
            "version": "v1",
            "class_count": 3,
            "raster_kinds": ["bayes", "class"],
            "has_mosaic": True,
            "candidate_counts_by_status": {},
        }
    ]
    assert manifest.status_code == 200
    assert manifest.json()["rasters"] == {"bayes": ["012010"], "class": ["012010"]}
    assert manifest.json()["bands"] == ["NDVI", "EVI"]
    assert str(run_dir) not in json.dumps(manifest.json())
    assert progress.status_code == 200
    assert progress.json() == {
        "candidate_counts_by_status": {
            "available": 0,
            "claimed": 0,
            "reviewed": 0,
            "skipped": 0,
        },
        "per_predicted_class": {},
        "decision_counts": {},
    }


@pytest.mark.parametrize(
    "escaped_run",
    ["..%2F..", "..%2Fsmoke", "%2Ftmp", "%2Fetc%2Fpasswd"],
)
def test_run_path_traversal_is_rejected_without_loading_outside(
    api_context, monkeypatch, tmp_path, escaped_run
):
    client, _, _ = api_context
    loaded_paths = []
    real_load_manifest = runs.load_manifest

    def recording_load_manifest(path):
        loaded_paths.append(Path(path).resolve())
        return real_load_manifest(path)

    monkeypatch.setattr(runs, "load_manifest", recording_load_manifest)
    response = client.get(f"/api/runs/{escaped_run}/manifest")

    assert response.status_code == 404
    root = tmp_path.resolve()
    assert all(path.parent == root for path in loaded_paths)


def test_run_symlink_escape_is_rejected(api_context, monkeypatch, tmp_path):
    client, _, _ = api_context
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir(exist_ok=True)
    (outside / "run_labels.json").write_text("{}", encoding="utf-8")
    (tmp_path / "escape").symlink_to(outside, target_is_directory=True)
    loaded_paths = []
    real_load_manifest = runs.load_manifest

    def recording_load_manifest(path):
        loaded_paths.append(Path(path).resolve())
        return real_load_manifest(path)

    monkeypatch.setattr(runs, "load_manifest", recording_load_manifest)

    assert client.get("/api/runs/escape/manifest").status_code == 404
    assert loaded_paths == []


def test_candidate_build_populates_queue_and_progress(api_context):
    client, _, _ = api_context

    result = _build(client, count=5)
    candidate = _next(client, "alice")
    progress = client.get("/api/runs/test-run/progress").json()
    run_summary = client.get("/api/runs").json()[0]

    assert result["run_name"] == "test-run"
    assert result["inserted"] > 0
    assert candidate["run"] == "test-run"
    assert candidate["status"] == "claimed"
    assert candidate["claimed_by"] == "alice"
    assert progress["candidate_counts_by_status"]["claimed"] == 1
    assert sum(progress["candidate_counts_by_status"].values()) == result["inserted"]
    assert sum(run_summary["candidate_counts_by_status"].values()) == result["inserted"]


def test_candidate_build_job_lifecycle(api_context):
    client, _, _ = api_context

    response = client.post(
        "/api/runs/test-run/candidates/build",
        json={
            "strategy": "uncertainty",
            "count": 5,
            "min_distance_m": 0,
            "seed": 7,
        },
    )

    assert response.status_code == 202, response.text
    accepted = response.json()
    assert accepted["job_id"]
    assert accepted["run_name"] == "test-run"
    assert accepted["state"] in {"queued", "running"}

    finished = _wait_for_build(client, accepted["job_id"])
    assert finished["state"] == "done"
    assert finished["error"] is None
    assert finished["result"]["run_name"] == "test-run"
    assert finished["result"]["inserted"] == 5
    assert finished["result"]["skipped_existing"] == 0
    assert sum(finished["result"]["per_class"].values()) == 5
    assert finished["result"]["per_strategy"] == {"uncertainty": 5}


def test_candidate_build_rejects_duplicate_in_flight_job(api_context, monkeypatch):
    client, _, _ = api_context
    started = threading.Event()
    release = threading.Event()
    real_build_candidates = candidates.build_candidates

    def blocking_build(*args, **kwargs):
        started.set()
        if not release.wait(timeout=5):
            raise ValueError("timed out waiting to finish test build")
        return real_build_candidates(*args, **kwargs)

    monkeypatch.setattr(candidates, "build_candidates", blocking_build)
    first = client.post(
        "/api/runs/test-run/candidates/build",
        json={
            "strategy": "uncertainty",
            "count": 1,
            "min_distance_m": 0,
            "seed": 7,
        },
    )
    try:
        assert first.status_code == 202, first.text
        assert started.wait(timeout=2)
        duplicate = client.post(
            "/api/runs/test-run/candidates/build",
            json={
                "strategy": "uncertainty",
                "count": 1,
                "min_distance_m": 0,
                "seed": 7,
            },
        )
        assert duplicate.status_code == 409
    finally:
        release.set()

    finished = _wait_for_build(client, first.json()["job_id"])
    assert finished["state"] == "done"


def test_candidate_build_records_error_state(api_context, monkeypatch):
    client, _, _ = api_context

    def failing_build(*_args, **_kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(candidates, "build_candidates", failing_build)
    response = client.post(
        "/api/runs/test-run/candidates/build",
        json={
            "strategy": "uncertainty",
            "count": 1,
            "min_distance_m": 0,
            "seed": 7,
        },
    )

    assert response.status_code == 202, response.text
    finished = _wait_for_build(client, response.json()["job_id"])
    assert finished["state"] == "error"
    assert finished["result"] is None
    assert finished["error"] == "boom"


def test_latest_candidate_build(api_context):
    client, _, _ = api_context

    missing = client.get("/api/runs/test-run/candidates/build")
    assert missing.status_code == 404

    response = client.post(
        "/api/runs/test-run/candidates/build",
        json={
            "strategy": "uncertainty",
            "count": 1,
            "min_distance_m": 0,
            "seed": 7,
        },
    )
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]

    latest = client.get("/api/runs/test-run/candidates/build")
    assert latest.status_code == 200
    assert latest.json()["job_id"] == job_id

    finished = _wait_for_build(client, job_id)
    assert client.get("/api/runs/test-run/candidates/build").json() == finished


def test_init_db_adds_indexes_to_preexisting_tables(tmp_path):
    old_metadata = MetaData()
    for table in Base.metadata.sorted_tables:
        old_table = table.to_metadata(old_metadata)
        old_table.indexes.clear()

    engine = db.get_engine(tmp_path / "old-labeler.sqlite")
    index_names = {
        "ix_candidates_run_status_priority",
        "ix_candidates_run_label_status",
        "ix_annotations_candidate_superseded",
    }
    try:
        old_metadata.create_all(engine)
        with engine.connect() as connection:
            before = set(
                connection.scalars(text("SELECT name FROM sqlite_master WHERE type = 'index'"))
            )
        assert index_names.isdisjoint(before)

        db.init_db(engine)

        with engine.connect() as connection:
            after = set(
                connection.scalars(text("SELECT name FROM sqlite_master WHERE type = 'index'"))
            )
        assert index_names <= after
    finally:
        engine.dispose()


def test_progress_matches_per_row_aggregation(api_context):
    client, application, run_dir = api_context
    status_rows = [
        ("Forest", "available"),
        ("Forest", "available"),
        ("Forest", "claimed"),
        ("Forest", "reviewed"),
        ("Forest", "skipped"),
        ("Pasture", "claimed"),
        ("Pasture", "claimed"),
        ("Pasture", "reviewed"),
        ("Pasture", "reviewed"),
        ("Cerrado", "skipped"),
    ]
    manifest = runs.load_manifest(run_dir)
    with application.state.session_factory() as session:
        run_row = DatabaseRun(
            name=manifest.name,
            path=str(manifest.path),
            start_date=manifest.start_date,
            end_date=manifest.end_date,
            version=manifest.version,
            manifest_hash=manifest.manifest_hash,
        )
        session.add(run_row)
        session.flush()
        session.add_all(
            [
                Candidate(
                    run_id=run_row.id,
                    source_tile="012010",
                    row_idx=index,
                    col_idx=0,
                    longitude=-50.0,
                    latitude=-20.0,
                    footprint_geojson=json.dumps(
                        {
                            "type": "Polygon",
                            "coordinates": [[[-50, -20], [-49, -20], [-50, -20]]],
                        }
                    ),
                    predicted_label=predicted_label,
                    probabilities_json=json.dumps({predicted_label: 1.0}),
                    confidence=1.0,
                    margin=1.0,
                    entropy=0.0,
                    strategy="uncertainty",
                    priority=float(index),
                    status=status,
                )
                for index, (predicted_label, status) in enumerate(status_rows)
            ]
        )
        session.commit()

    candidate_counts = {
        "available": 0,
        "claimed": 0,
        "reviewed": 0,
        "skipped": 0,
    }
    per_class = {}
    for predicted_label, status in status_rows:
        candidate_counts[status] += 1
        class_counts = per_class.setdefault(
            predicted_label,
            {"queued": 0, "reviewed": 0, "skipped": 0},
        )
        bucket = "queued" if status in {"available", "claimed"} else status
        class_counts[bucket] += 1

    response = client.get("/api/runs/test-run/progress")

    assert response.status_code == 200
    assert response.json() == {
        "candidate_counts_by_status": candidate_counts,
        "per_predicted_class": dict(sorted(per_class.items())),
        "decision_counts": {},
    }


def test_queue_claims_in_ascending_priority_order(api_context):
    client, _, _ = api_context
    _build(client, count=6)

    first = _next(client, "alice")
    second = _next(client, "bob")

    assert first["id"] != second["id"]
    assert first["priority"] <= second["priority"]


def test_concurrent_claimers_never_receive_same_candidate(api_context):
    client, application, _ = api_context
    assert _build(client, count=1)["inserted"] == 1

    def claim(reviewer):
        with TestClient(application) as racing_client:
            response = racing_client.get(
                "/api/queue/next",
                params={"run": "test-run", "reviewer": reviewer},
            )
            return response.status_code, response.json()

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(claim, ("alice", "bob")))

    successful_ids = [payload["id"] for status, payload in results if status == 200]
    assert len(successful_ids) == 1
    assert len(set(successful_ids)) == len(successful_ids)
    assert sorted(status for status, _ in results) == [200, 404]


def test_expired_lease_can_be_reclaimed(api_context, monkeypatch):
    client, _, _ = api_context
    clock = [datetime(2026, 1, 1, tzinfo=UTC)]
    monkeypatch.setattr(annotations, "utc_now", lambda: clock[0])
    _build(client, count=1)
    first = _next(client, "alice")

    clock[0] += timedelta(minutes=16)
    reclaimed = _next(client, "bob")

    assert reclaimed["id"] == first["id"]
    assert reclaimed["claimed_by"] == "bob"
    assert reclaimed["claim_expires_at"] > first["claim_expires_at"]


def test_claim_endpoint_conflicts_and_renews_own_lease(api_context, monkeypatch):
    client, _, _ = api_context
    clock = [datetime(2026, 1, 1, tzinfo=UTC)]
    monkeypatch.setattr(annotations, "utc_now", lambda: clock[0])
    _build(client, count=1)
    candidate = _next(client, "alice")

    conflict = client.post(f"/api/candidates/{candidate['id']}/claim", params={"reviewer": "bob"})
    clock[0] += timedelta(minutes=1)
    renewed = client.post(f"/api/candidates/{candidate['id']}/claim", params={"reviewer": "alice"})

    assert conflict.status_code == 409
    assert renewed.status_code == 200
    assert renewed.json()["claim_expires_at"] > candidate["claim_expires_at"]
    assert client.get(f"/api/candidates/{candidate['id']}").json()["id"] == candidate["id"]
    assert client.get("/api/candidates/999999").status_code == 404


def test_confirm_and_correct_annotations_snapshot_model_state(api_context):
    client, application, _ = api_context
    _build(client, count=3)
    confirmed_candidate = _next(client, "alice")
    corrected_candidate = _next(client, "bob")

    confirmed = _annotate(
        client,
        confirmed_candidate["id"],
        "alice",
        "confirm",
        note="looks right",
        blind_review=True,
        imagery_provider="sentinel",
        imagery_item_id="scene-1",
        imagery_date="2026-01-02",
    )
    corrected = _annotate(
        client,
        corrected_candidate["id"],
        "bob",
        "correct",
        selected_label="Forest",
    )

    assert confirmed["decision"] == "confirm"
    assert confirmed["imagery_item_id"] == "scene-1"
    assert corrected["selected_label"] == "Forest"
    with application.state.session_factory() as session:
        first_row = session.get(Annotation, confirmed["id"])
        assert first_row.model_label_at_review == confirmed_candidate["predicted_label"]
        assert (
            json.loads(first_row.model_probabilities_at_review)
            == confirmed_candidate["probabilities"]
        )


def test_annotation_validation_and_wrong_reviewer(api_context, monkeypatch):
    client, _, _ = api_context
    _build(client, count=1)
    candidate = _next(client, "alice")
    endpoint = f"/api/candidates/{candidate['id']}/annotations"

    assert (
        client.post(endpoint, json={"reviewer": "alice", "decision": "correct"}).status_code == 422
    )
    assert (
        client.post(
            endpoint,
            json={
                "reviewer": "alice",
                "decision": "confirm",
                "selected_label": "Forest",
            },
        ).status_code
        == 422
    )
    assert (
        client.post(
            endpoint,
            json={"reviewer": "alice", "decision": "correct", "selected_label": "unknown"},
        ).status_code
        == 422
    )

    catalog = class_catalog.load_catalog()
    non_selectable = replace(catalog[0], human_selectable=False)
    monkeypatch.setattr(class_catalog, "load_catalog", lambda: (non_selectable, *catalog[1:]))
    non_selectable_response = client.post(
        endpoint,
        json={
            "reviewer": "alice",
            "decision": "correct",
            "selected_label": non_selectable.name,
        },
    )
    wrong_reviewer = client.post(endpoint, json={"reviewer": "bob", "decision": "confirm"})

    assert non_selectable_response.status_code == 422
    assert "Forest" in non_selectable_response.json()["detail"]
    assert wrong_reviewer.status_code == 409


def test_revision_and_undo_preserve_audit_history(api_context, monkeypatch):
    client, application, _ = api_context
    clock = [datetime(2026, 2, 1, tzinfo=UTC)]
    monkeypatch.setattr(annotations, "utc_now", lambda: clock[0])
    _build(client, count=1)
    candidate = _next(client, "alice")
    first = _annotate(
        client,
        candidate["id"],
        "alice",
        "correct",
        selected_label="Forest",
    )

    clock[0] += timedelta(minutes=1)
    undo = client.post(f"/api/annotations/{first['id']}/undo", json={"reviewer": "alice"})
    duplicate_undo = client.post(f"/api/annotations/{first['id']}/undo", json={"reviewer": "alice"})
    second = _annotate(
        client,
        candidate["id"],
        "alice",
        "correct",
        selected_label="Pasture",
    )

    assert first["revision"] == 1
    assert undo.status_code == 200
    assert undo.json()["status"] == "claimed"
    assert undo.json()["claimed_by"] == "alice"
    assert datetime.fromisoformat(undo.json()["claim_expires_at"]) == clock[0] + timedelta(
        minutes=15
    )
    assert duplicate_undo.status_code == 409
    assert second["revision"] == 2
    with application.state.session_factory() as session:
        rows = session.scalars(
            select(Annotation)
            .where(Annotation.candidate_id == candidate["id"])
            .order_by(Annotation.revision)
        ).all()
        assert len(rows) == 2
        assert rows[0].superseded_at is not None
        assert rows[1].superseded_at is None
        assert session.get(Candidate, candidate["id"]).status == "reviewed"
    assert (
        client.post("/api/annotations/999999/undo", json={"reviewer": "alice"}).status_code == 404
    )


@pytest.mark.parametrize(
    ("decision", "expected_status"),
    [
        ("unsure", "reviewed"),
        ("mixed", "reviewed"),
        ("bad_imagery", "reviewed"),
        ("skip", "skipped"),
    ],
)
def test_other_annotation_decisions_persist_status(api_context, decision, expected_status):
    client, application, _ = api_context
    _build(client, count=1)
    candidate = _next(client, "alice")

    annotation = _annotate(client, candidate["id"], "alice", decision)

    assert annotation["decision"] == decision
    assert client.get(f"/api/candidates/{candidate['id']}").json()["status"] == expected_status
    progress = client.get("/api/runs/test-run/progress").json()
    expected_decisions = {} if decision == "skip" else {decision: 1}
    assert progress["decision_counts"] == expected_decisions
    with application.state.session_factory() as session:
        assert (
            session.scalar(select(func.count(Annotation.id)).where(Annotation.decision == decision))
            == 1
        )


def test_class_and_confidence_tiles_and_outside_coverage(api_context):
    client, _, run_dir = api_context
    longitude, latitude, _ = _fixture_point(run_dir)
    zoom, x_coord, y_coord = _xyz(longitude, latitude, 12)

    class_response = client.get(f"/api/runs/test-run/tiles/class/{zoom}/{x_coord}/{y_coord}.png")
    confidence_response = client.get(
        f"/api/runs/test-run/tiles/confidence/{zoom}/{x_coord}/{y_coord}.png"
    )
    outside = client.get("/api/runs/test-run/tiles/class/8/0/0.png")

    assert class_response.status_code == 200
    assert class_response.headers["content-type"] == "image/png"
    assert class_response.headers["cache-control"] == "public, max-age=3600"
    decoded = np.asarray(Image.open(io.BytesIO(class_response.content)).convert("RGBA"))
    pixels = {tuple(pixel) for pixel in decoded.reshape(-1, 4)}
    expected_colors = {
        (*bytes.fromhex(entry.color[1:]), 255) for entry in runs.load_manifest(run_dir).legend
    }
    assert expected_colors <= pixels
    assert confidence_response.status_code == 200
    assert confidence_response.headers["content-type"] == "image/png"
    Image.open(io.BytesIO(confidence_response.content)).verify()
    assert outside.status_code == 404


def test_point_probe_matches_independent_rasterio_read(api_context):
    client, _, run_dir = api_context
    row, col = 1, 1
    longitude, latitude, class_code = _fixture_point(run_dir, row=row, col=col)
    probability_path = next(run_dir.glob("*_bayes_v1.tif"))
    with rasterio.open(probability_path) as source:
        values = source.read()[:, row, col].astype(float)
    expected_probabilities = values / values.sum()

    response = client.get("/api/runs/test-run/point", params={"lon": longitude, "lat": latitude})

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["class_code"] == class_code
    assert payload["predicted_label"] == "Forest"
    assert list(payload["probabilities"].values()) == pytest.approx(expected_probabilities)
    assert payload["confidence"] == pytest.approx(expected_probabilities.max())
    assert response.headers["cache-control"] == "public, max-age=3600"
    assert client.get("/api/runs/test-run/point", params={"lon": 0, "lat": 80}).status_code == 404


def test_serve_refuses_non_local_hosts(tmp_path):
    with pytest.raises(SystemExit, match="authentication is not implemented yet"):
        serve(host="0.0.0.0", db_path=tmp_path / "labeler.sqlite", output_root=tmp_path)


def test_class_tile_filter_renders_named_class(api_context):
    client, _, run_dir = api_context
    longitude, latitude, _ = _fixture_point(run_dir)
    zoom, x_coord, y_coord = _xyz(longitude, latitude, 12)
    tile_url = f"/api/runs/test-run/tiles/class/{zoom}/{x_coord}/{y_coord}.png"
    class_name = runs.load_manifest(run_dir).legend[0].name

    unfiltered = client.get(tile_url)
    filtered = client.get(tile_url, params={"classes": class_name})

    assert filtered.status_code == 200
    assert filtered.headers["content-type"] == "image/png"
    assert len(filtered.content) <= len(unfiltered.content)


def test_class_tile_filter_rejects_unknown_name(api_context):
    client, _, run_dir = api_context
    longitude, latitude, _ = _fixture_point(run_dir)
    zoom, x_coord, y_coord = _xyz(longitude, latitude, 12)
    valid_name = runs.load_manifest(run_dir).legend[0].name

    response = client.get(
        f"/api/runs/test-run/tiles/class/{zoom}/{x_coord}/{y_coord}.png",
        params={"classes": "NotARealClass"},
    )

    assert response.status_code == 422
    assert valid_name in response.json()["detail"]


def test_class_tile_without_filter_still_renders(api_context):
    client, _, run_dir = api_context
    longitude, latitude, _ = _fixture_point(run_dir)
    zoom, x_coord, y_coord = _xyz(longitude, latitude, 12)

    response = client.get(f"/api/runs/test-run/tiles/class/{zoom}/{x_coord}/{y_coord}.png")

    assert response.status_code == 200
    Image.open(io.BytesIO(response.content)).verify()


def test_unmatched_api_path_remains_json_404(api_context):
    client, _, _ = api_context

    response = client.get("/api/nope")

    assert response.status_code == 404
    assert "application/json" in response.headers["content-type"]
    assert response.json() == {"detail": "Not Found"}


@pytest.mark.parametrize(
    ("frontend_built", "expected"),
    [
        (True, "frontend: web/dist"),
        (False, "frontend not built — run: cd web && npm install && npm run build"),
    ],
    ids=["built", "not-built"],
)
def test_serve_reports_frontend_build(frontend_built, expected, monkeypatch, tmp_path, caplog):
    import uvicorn

    caplog.set_level(logging.INFO, logger="agro_predictor")
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    if frontend_built:
        (tmp_path / "web" / "dist").mkdir(parents=True)

    serve(db_path=tmp_path / "labeler.sqlite", output_root=tmp_path)

    assert "Serving on http://127.0.0.1:8000" in caplog.text
    assert expected in caplog.text
