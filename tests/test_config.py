import re
from dataclasses import replace
from datetime import date

import pytest

from agro_predictor import config


def test_presets_construct():
    smoke = config.smoke()
    full = config.full_state()
    assert smoke.collection == "MOD13Q1-6.1"
    assert smoke.source == "BDC"
    assert full.roi == config.ROI_DIR / "ms_boundary.geojson"


def test_run_config_recipe_defaults_to_none():
    assert config.smoke().recipe is None
    assert config.full_state().recipe is None


def test_apply_recipe_sets_pinned_fields_and_preserves_other_config():
    cfg = replace(config.full_state("GO"), name="custom-run", multicores=3, memsize_gb=10)
    recipe = config.RECIPES["v3"]

    updated = config.apply_recipe(cfg, recipe)

    assert updated.bands == recipe.bands
    assert updated.num_trees == recipe.num_trees
    assert updated.smooth_window_size == recipe.smooth_window_size
    assert updated.smooth_neigh_fraction == recipe.smooth_neigh_fraction
    assert updated.smooth_smoothness == recipe.smooth_smoothness
    assert updated.prior_tau == recipe.prior_tau
    assert updated.footprint_classes == recipe.footprint_classes
    assert updated.recipe == recipe.name
    assert updated.name == "custom-run"
    assert updated.multicores == 3
    assert updated.memsize_gb == 10
    assert updated.start_date == cfg.start_date
    assert updated.end_date == cfg.end_date
    assert updated.roi == cfg.roi


def test_v3x_recipe_only_adds_other_crop_and_updates_legend():
    v3 = config.RECIPES["v3"]
    v3x = config.RECIPES["v3x"]

    assert v3x.extra_classes == ("Other_Crop",)
    assert v3x.legend_version == "mb-c10-v3x"
    assert (
        replace(
            v3x,
            name=v3.name,
            legend_version=v3.legend_version,
            extra_classes=v3.extra_classes,
        )
        == v3
    )


def test_v4_recipe_adds_calibrated_prior_tau_to_v3():
    v3 = config.RECIPES["v3"]
    v4 = config.RECIPES["v4"]

    assert v4.prior_tau == pytest.approx(0.12)
    assert replace(v4, name=v3.name, prior_tau=v3.prior_tau) == v3


def test_full_state_takes_a_state_code():
    goias = config.full_state("GO")
    assert goias.name == "go-2023-2024"
    assert goias.roi == config.ROI_DIR / "go_boundary.geojson"


def test_dates_are_valid_and_ordered():
    for cfg in (config.smoke(), config.full_state()):
        assert date.fromisoformat(cfg.start_date) < date.fromisoformat(cfg.end_date)


def test_smoke_bbox_is_ordered():
    bbox = config.SMOKE_BBOX
    assert bbox["lon_min"] < bbox["lon_max"]
    assert bbox["lat_min"] < bbox["lat_max"]


def test_output_dir_is_per_run():
    assert config.smoke().output_dir == config.OUTPUT_ROOT / "smoke"
    assert config.full_state().output_dir == config.OUTPUT_ROOT / "ms-2023-2024"


def test_labels_csv_path_is_under_data_labels():
    assert config.LABELS_CSV_PATH.parent == config.PROJECT_ROOT / "data" / "labels"
    assert config.LABELS_CSV_PATH.name == "labels.csv"


def test_brazil_bbox_contains_smoke_bbox():
    brazil = config.BRAZIL_BBOX
    smoke = config.SMOKE_BBOX
    assert brazil["lon_min"] < brazil["lon_max"]
    assert brazil["lat_min"] < brazil["lat_max"]
    assert brazil["lon_min"] <= smoke["lon_min"] <= smoke["lon_max"] <= brazil["lon_max"]
    assert brazil["lat_min"] <= smoke["lat_min"] <= smoke["lat_max"] <= brazil["lat_max"]


def test_presets_use_labels_by_default():
    assert config.smoke().use_labels is True
    assert config.full_state().use_labels is True
    assert config.smoke().num_trees == 100
    assert config.smoke().mtry is None
    assert config.smoke().rebalance is None


def test_run_config_rejects_unknown_bands():
    with pytest.raises(ValueError, match=r"Unknown band\(s\): GREEN.*Known bands:.*NDVI.*MIR"):
        config.RunConfig(
            name="invalid",
            start_date="2023-09-14",
            end_date="2024-08-31",
            roi=config.SMOKE_BBOX,
            bands=("NDVI", "GREEN"),
        )


def test_canned_sample_band_validation_rejects_red_and_blue():
    with pytest.raises(
        ValueError,
        match=r"Canned samples do not support band\(s\): BLUE, RED.*NDVI, EVI, NIR, MIR",
    ):
        config.validate_canned_sample_bands(("NDVI", "RED", "BLUE"))


def test_class_registry_invariants():
    assert len(config.CLASSES) == 19
    assert len({style.name for style in config.CLASSES}) == len(config.CLASSES)
    assert len({style.color for style in config.CLASSES}) == len(config.CLASSES)
    assert all(re.fullmatch(r"#[0-9a-fA-F]{6}", style.color) for style in config.CLASSES)
    assert all(isinstance(style.display, str) and style.display for style in config.CLASSES)


def test_canned_classes_are_a_registry_subset():
    assert config.CANNED_CLASSES == (
        "Cerrado",
        "Forest",
        "Pasture",
        "Soy_Corn",
        "Soy_Cotton",
        "Soy_Fallow",
        "Soy_Millet",
    )
    assert set(config.CANNED_CLASSES) <= set(config.CLASS_NAMES)


def test_mapbiomas_classes_are_registered():
    from agro_predictor.mapbiomas import CLASS_MAP

    assert set(CLASS_MAP.values()) <= set(config.CLASS_NAMES)


def test_smoothing_parameters_default_to_none():
    cfg = config.smoke()

    assert cfg.smooth_window_size is None
    assert cfg.smooth_neigh_fraction is None
    assert cfg.smooth_smoothness is None
    assert cfg.smooth_per_tile is False


def test_smoothing_parameters_can_be_replaced_including_zero():
    cfg = replace(
        config.smoke(),
        smooth_window_size=5,
        smooth_neigh_fraction=0.3,
        smooth_smoothness=0,
        smooth_per_tile=True,
    )

    assert cfg.smooth_window_size == 5
    assert cfg.smooth_neigh_fraction == 0.3
    assert cfg.smooth_smoothness == 0
    assert cfg.smooth_per_tile is True


def test_postprocessing_parameters_have_compatible_defaults():
    cfg = config.smoke()

    assert cfg.prior_tau is None
    assert cfg.footprint_classes == ("Urban",)


def test_postprocessing_parameters_can_be_replaced_including_zero_tau():
    cfg = replace(
        config.smoke(),
        prior_tau=0.0,
        footprint_classes=("Urban", "Sugarcane"),
    )

    assert cfg.prior_tau == 0.0
    assert cfg.prior_tau is not None
    assert cfg.footprint_classes == ("Urban", "Sugarcane")
