import json
import subprocess
import sys
from pathlib import Path

import pytest

from agro_predictor import runs


@pytest.mark.parametrize("kind", ["probs", "bayes", "class"])
def test_parse_result_tif_accepts_supported_kinds(kind):
    path = Path(f"TERRA_MODIS_012010_2025-09-14_2026-07-28_{kind}_v1.tif")

    result = runs.parse_result_tif(path)

    assert result == runs.ResultTif(
        path=path,
        tile="012010",
        start_date="2025-09-14",
        end_date="2026-07-28",
        kind=kind,
        version="v1",
    )


@pytest.mark.parametrize(
    "filename",
    [
        "TERRA_MODIS_012011_2023-09-14_2024-08-28_class_v1.tif.aux.xml",
        "TERRA_MODIS_012011_2023-09-14_2024-08-28_mask_v1.tif",
        "TERRA_MODIS_012011_class_v1.tif",
    ],
)
def test_parse_result_tif_rejects_unrelated_files(filename):
    assert runs.parse_result_tif(Path(filename)) is None


def test_load_manifest_reads_metadata_legend_and_rasters(make_run_dir):
    run_dir = make_run_dir()

    manifest = runs.load_manifest(run_dir)

    assert manifest.name == "test-run"
    assert manifest.path == run_dir
    assert manifest.version == "v1"
    assert manifest.start_date == "2023-09-14"
    assert manifest.end_date == "2024-08-28"
    assert manifest.bands == ("NDVI", "EVI")
    assert [entry.code for entry in manifest.legend] == [1, 2, 3]
    assert [entry.name for entry in manifest.legend] == ["Cerrado", "Forest", "Pasture"]
    assert manifest.legend[0].display == "Cerrado (savanna)"
    assert manifest.legend[0].color == "#a1d99b"
    assert set(manifest.rasters) == {"class", "bayes"}
    assert manifest.rasters["class"][0].tile == "012010"
    assert manifest.rasters["bayes"][0].tile == "012010"
    assert manifest.mosaic == run_dir / "test-run_class_mosaic.tif"
    assert len(manifest.manifest_hash) == 64


def test_load_manifest_accepts_short_form_and_unknown_class(make_run_dir):
    run_dir = make_run_dir(
        short_form=True,
        labels=("Mystery",),
        with_mosaic=False,
    )

    manifest = runs.load_manifest(run_dir)
    reloaded = runs.load_manifest(run_dir)

    assert manifest.start_date is None
    assert manifest.end_date is None
    assert manifest.bands is None
    assert manifest.legend[0].display == "Mystery"
    assert manifest.legend[0].color.startswith("#")
    assert manifest.legend[0].color == reloaded.legend[0].color
    assert manifest.mosaic is None


def test_manifest_hash_includes_every_tif_filename(make_run_dir):
    run_dir = make_run_dir()
    original_hash = runs.load_manifest(run_dir).manifest_hash

    (run_dir / "unrelated.tif").touch()

    assert runs.load_manifest(run_dir).manifest_hash != original_hash


@pytest.mark.parametrize(
    ("contents", "problem"),
    [
        ("not json", "invalid JSON"),
        (json.dumps({"version": "v1"}), "missing 'labels'"),
        (json.dumps({"labels": [], "version": "v1"}), "non-empty list"),
        (json.dumps({"labels": "Cerrado", "version": "v1"}), "non-empty list"),
    ],
)
def test_load_manifest_reports_invalid_metadata(tmp_path, contents, problem):
    run_dir = tmp_path / "broken"
    run_dir.mkdir()
    (run_dir / "run_labels.json").write_text(contents, encoding="utf-8")

    with pytest.raises(RuntimeError) as raised:
        runs.load_manifest(run_dir)

    assert str(run_dir) in str(raised.value)
    assert problem in str(raised.value)


def test_load_manifest_reports_missing_file(tmp_path):
    with pytest.raises(RuntimeError) as raised:
        runs.load_manifest(tmp_path)

    assert str(tmp_path) in str(raised.value)
    assert "run_labels.json" in str(raised.value)


def test_discover_runs_sorts_and_skips_invalid_directories(tmp_path, make_run_dir):
    make_run_dir(name="zeta", with_mosaic=False)
    make_run_dir(name="alpha", short_form=True)
    invalid = tmp_path / "broken"
    invalid.mkdir()
    (invalid / "run_labels.json").write_text("not json", encoding="utf-8")
    (tmp_path / "plain-file").touch()

    manifests = runs.discover_runs(tmp_path)

    assert [manifest.name for manifest in manifests] == ["alpha", "zeta"]
    assert runs.discover_runs(tmp_path / "missing") == []


def test_labeler_runs_command_prints_manifest_summary(make_run_dir, monkeypatch, capsys):
    from agro_predictor import __main__

    run_dir = make_run_dir(short_form=True)
    monkeypatch.setattr(
        sys,
        "argv",
        ["agro-predictor", "labeler", "runs", "--output-root", str(run_dir.parent)],
    )

    assert __main__.main() == 0
    assert capsys.readouterr().out == (
        "test-run: window unknown, version v1, 3 classes, "
        "class=1 bayes=1 probs=0, mosaic yes\n"
    )


def test_importing_runs_does_not_import_heavy_modules():
    repo_root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, agro_predictor.runs; "
                "assert 'pysits' not in sys.modules; "
                "assert 'matplotlib' not in sys.modules; "
                "assert 'agro_predictor.areas' not in sys.modules; "
                "assert 'agro_predictor.pipeline' not in sys.modules"
            ),
        ],
        check=True,
        cwd=repo_root,
    )
