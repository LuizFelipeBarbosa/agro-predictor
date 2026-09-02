import json

from agro_predictor import areas, config, runs


def test_write_run_manifest_round_trip(make_run_dir):
    labels = ("Cerrado", "Forest", "Unknown_Class")
    run_dir = make_run_dir(labels=labels)

    manifest_path = runs.write_run_manifest(
        run_dir,
        labels=labels,
        version="v7",
        start_date="2025-09-14",
        end_date="2026-08-31",
        bands=("NDVI", "EVI", "NIR"),
        num_trees=500,
        mtry=2,
        rebalance=(5, 20),
        smooth_window_size=7,
        smooth_neigh_fraction=0.75,
        smooth_smoothness=15.0,
        smooth_per_tile=True,
        recipe="v3",
    )

    manifest = runs.load_manifest(run_dir)
    assert manifest_path == run_dir / "run_labels.json"
    assert [entry.name for entry in manifest.legend] == list(labels)
    assert manifest.version == "v7"
    assert manifest.start_date == "2025-09-14"
    assert manifest.end_date == "2026-08-31"
    assert manifest.bands == ("NDVI", "EVI", "NIR")
    assert manifest.recipe == "v3"
    assert [entry.code for entry in manifest.legend] == list(range(1, len(labels) + 1))


def test_legend_entries_matches_loaded_manifest(make_run_dir):
    labels = ("Cerrado", "Forest", "Pasture")
    run_dir = make_run_dir(labels=labels)

    assert runs.legend_entries(labels) == runs.load_manifest(run_dir).legend


def test_crop_year_end():
    assert config.crop_year_end("2026-08-31") == 2026
    assert config.crop_year_end("2001-09-14") == 2001
    assert config.crop_year_end("0001-01-01") == 1


def test_areas_loads_manifest_written_by_runs(make_run_dir):
    labels = ("Forest", "Unknown_Class", "Pasture")
    run_dir = make_run_dir(labels=labels)
    runs.write_run_manifest(
        run_dir,
        labels=labels,
        version="v2",
        start_date="2023-09-14",
        end_date="2024-08-31",
        bands=("NDVI", "EVI"),
    )

    expected = [
        {
            "code": entry.code,
            "name": entry.name,
            "display": entry.display,
            "color": entry.color,
        }
        for entry in runs.load_manifest(run_dir).legend
    ]
    assert areas.load_run_legend(run_dir) == expected


def test_write_run_manifest_omits_unset_postprocessing_fields(make_run_dir):
    run_dir = make_run_dir()

    manifest_path = runs.write_run_manifest(
        run_dir,
        labels=("Cerrado", "Forest", "Pasture"),
        version="v1",
        start_date="2023-09-14",
        end_date="2024-08-31",
        bands=("NDVI", "EVI"),
    )

    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "prior_tau" not in raw_manifest
    assert "footprint_classes" not in raw_manifest
    assert "recipe" not in raw_manifest
    assert runs.load_manifest(run_dir).recipe is None


def test_write_run_manifest_records_set_postprocessing_fields(make_run_dir):
    run_dir = make_run_dir()

    manifest_path = runs.write_run_manifest(
        run_dir,
        labels=("Cerrado", "Forest", "Pasture"),
        version="v1",
        start_date="2023-09-14",
        end_date="2024-08-31",
        bands=("NDVI", "EVI"),
        prior_tau=0.5,
        footprint_classes=("Urban", "Sugarcane"),
    )

    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert raw_manifest["prior_tau"] == 0.5
    assert raw_manifest["footprint_classes"] == ["Urban", "Sugarcane"]
