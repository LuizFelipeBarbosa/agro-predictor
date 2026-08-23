import pytest

from agro_predictor import config
from agro_predictor.timelapse.manifest import (
    artifact_ok,
    load_manifest,
    manifest_path,
    mark_stage,
    save_manifest,
    stage_done,
)


@pytest.fixture(autouse=True)
def isolated_timelapse_root(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TIMELAPSE_ROOT", tmp_path / "timelapse")


def test_load_fresh_manifest_returns_unsaved_skeleton():
    manifest = load_manifest("2001-01", "gridA")

    assert manifest.month == "2001-01"
    assert manifest.grid_id == "gridA"
    assert manifest.data == {
        "month": "2001-01",
        "grid_id": "gridA",
        "composite_dates": [],
        "expected_tiles": [],
        "missing_items": [],
        "stages": {},
    }
    assert not manifest_path("2001-01").exists()


def test_done_stage_with_matching_artifact_is_valid(tmp_path):
    artifact = tmp_path / "download.tif"
    artifact.write_bytes(b"downloaded")
    manifest = load_manifest("2001-01", "gridA")

    mark_stage(
        manifest,
        "download",
        state="done",
        path=str(artifact),
        size=artifact.stat().st_size,
    )

    assert stage_done(manifest, "download") is True
    assert artifact_ok(manifest, "download") is True


def test_done_stage_with_missing_artifact_is_not_valid(tmp_path):
    manifest = load_manifest("2001-01", "gridA")
    mark_stage(
        manifest,
        "download",
        state="done",
        path=str(tmp_path / "missing.tif"),
        size=100,
    )

    assert artifact_ok(manifest, "download") is False


def test_atomic_save_leaves_no_temporary_file():
    manifest = load_manifest("2001-01", "gridA")
    save_manifest(manifest)

    manifest_dir = manifest_path(manifest.month).parent
    assert list(manifest_dir.glob("*.tmp")) == []
    assert list(manifest_dir.glob(".*.tmp")) == []


def test_load_rejects_manifest_from_different_grid():
    manifest = load_manifest("2001-01", "gridA")
    save_manifest(manifest)

    with pytest.raises(ValueError, match="grid ID mismatch"):
        load_manifest("2001-01", "gridB")
