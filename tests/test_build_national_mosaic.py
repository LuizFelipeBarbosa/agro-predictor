import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from agro_predictor import config

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "build_national_mosaic.py"
SPEC = importlib.util.spec_from_file_location("build_national_mosaic", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
mosaic_builder = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = mosaic_builder
SPEC.loader.exec_module(mosaic_builder)

PX = mosaic_builder.PX
RASTER_CRS = CRS.from_proj4("+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs")
LEFT = -5_000_000
TOP = -2_000_000


def _write_state(
    output_root: Path,
    uf: str,
    end_year: int,
    data: np.ndarray,
    labels: list[str],
    *,
    col_offset: int = 0,
    row_offset: int = 0,
    version: int = 1,
    raster_names: tuple[str, ...] | None = None,
    recipe: str | None = None,
) -> Path:
    suffix = "" if version == 1 else f"-v{version}"
    run_dir = output_root / f"{uf.lower()}-{end_year - 1}-{end_year}{suffix}"
    run_dir.mkdir(parents=True)
    manifest = {"labels": labels, "version": "v1"}
    if recipe is not None:
        manifest["recipe"] = recipe
    (run_dir / "run_labels.json").write_text(json.dumps(manifest), encoding="utf-8")
    transform = from_origin(LEFT + col_offset * PX, TOP - row_offset * PX, PX, PX)
    if raster_names is None:
        raster_names = (f"{run_dir.name}_class_mosaic_clipped.tif",)
    for raster_name in raster_names:
        with rasterio.open(
            run_dir / raster_name,
            "w",
            driver="GTiff",
            height=data.shape[0],
            width=data.shape[1],
            count=1,
            dtype="uint8",
            crs=RASTER_CRS,
            transform=transform,
            nodata=255,
        ) as dest:
            dest.write(data, 1)
    return run_dir


def test_build_global_code_map_matches_pinned_catalog():
    expected = {style.name: index + 1 for index, style in enumerate(config.CLASSES)}

    assert mosaic_builder.build_global_code_map(config.CLASSES) == expected


def test_luts_remap_different_local_orders_and_background():
    global_code = mosaic_builder.build_global_code_map(config.CLASSES)
    first_lut = mosaic_builder.build_lut(["Forest", "Cerrado"], global_code)
    second_lut = mosaic_builder.build_lut(["Cerrado", "Forest"], global_code)

    first_local = np.array([[1, 2, 0, 255]], dtype=np.uint8)
    second_local = np.array([[2, 1, 0, 255]], dtype=np.uint8)
    expected = np.array([[global_code["Forest"], global_code["Cerrado"], 0, 0]], dtype=np.uint8)
    np.testing.assert_array_equal(first_lut[first_local], expected)
    np.testing.assert_array_equal(second_lut[second_local], expected)


def test_resolve_run_dir_uses_highest_version_and_fallback(tmp_path):
    output_root = tmp_path / "output"
    output_root.mkdir()
    base = output_root / "go-2001-2002"
    base.mkdir()

    assert mosaic_builder.resolve_run_dir(output_root, "GO", 2002) == base

    version_2 = output_root / "go-2001-2002-v2"
    version_10 = output_root / "go-2001-2002-v10"
    version_2.mkdir()
    version_10.mkdir()
    (output_root / "go-2001-2002-vbad").mkdir()

    assert mosaic_builder.resolve_run_dir(output_root, "GO", 2002) == version_10
    assert mosaic_builder.resolve_run_dir(output_root, "MT", 2002) is None


def test_resolve_run_dir_filters_recipe_before_selecting_highest_version(tmp_path):
    output_root = tmp_path / "output"
    data = np.array([[1]], dtype=np.uint8)
    _write_state(output_root, "GO", 2002, data, ["Forest"], version=2, recipe="v3")
    selected = _write_state(
        output_root,
        "GO",
        2002,
        data,
        ["Forest"],
        version=3,
        recipe="v3",
    )
    _write_state(output_root, "GO", 2002, data, ["Forest"], version=10)

    assert mosaic_builder.resolve_run_dir(output_root, "GO", 2002, recipe="v3") == selected
    assert mosaic_builder.resolve_run_dir(output_root, "GO", 2002, recipe="v2") is None


def test_build_mosaic_filters_recipe_and_records_recipe_metadata(tmp_path):
    output_root = tmp_path / "output"
    data = np.array([[1]], dtype=np.uint8)
    _write_state(output_root, "AC", 2002, data, ["Cerrado"])
    selected = _write_state(
        output_root,
        "AC",
        2002,
        data,
        ["Forest"],
        version=3,
        recipe="v3",
    )
    _write_state(output_root, "AL", 2002, data, ["Forest"], col_offset=1)

    result = mosaic_builder.build_national_mosaic(
        2002,
        ("AC", "AL"),
        output_root,
        tmp_path / "national",
        recipe="v3",
    )

    assert result.metadata["skipped_states"] == ["AL"]
    assert result.metadata["sources"] == {
        "AC": f"{selected.name}/{selected.name}_class_mosaic_clipped.tif"
    }
    assert result.metadata["recipe"] == "v3"
    assert result.metadata["recipes"] == {"AC": "v3"}


def test_build_mosaic_refuses_mixed_recipes_unless_allowed(tmp_path):
    output_root = tmp_path / "output"
    data = np.array([[1]], dtype=np.uint8)
    _write_state(output_root, "AC", 2002, data, ["Forest"])
    _write_state(
        output_root,
        "GO",
        2002,
        data,
        ["Cerrado"],
        col_offset=1,
        recipe="v3",
    )

    with pytest.raises(RuntimeError) as raised:
        mosaic_builder.build_national_mosaic(2002, ("AC", "GO"), output_root, tmp_path / "national")
    assert "AC=v1" in str(raised.value)
    assert "GO=v3" in str(raised.value)

    result = mosaic_builder.build_national_mosaic(
        2002,
        ("AC", "GO"),
        output_root,
        tmp_path / "national",
        allow_mixed=True,
    )
    assert result.metadata["recipe"] == "mixed"
    assert result.metadata["recipes"] == {"AC": "v1", "GO": "v3"}


def test_build_mosaic_skips_canned_classes_unless_allowed(tmp_path, capsys):
    output_root = tmp_path / "output"
    data = np.array([[1]], dtype=np.uint8)
    _write_state(output_root, "AC", 2002, data, ["Forest"])
    canned_run = _write_state(
        output_root,
        "GO",
        2002,
        data,
        ["Soy_Millet"],
        col_offset=1,
    )

    result = mosaic_builder.build_national_mosaic(
        2002, ("AC", "GO"), output_root, tmp_path / "national"
    )
    captured = capsys.readouterr()
    assert result.metadata["skipped_states"] == ["GO"]
    assert "GO" in captured.err
    assert str(canned_run) in captured.err
    assert "Soy_Millet" in captured.err

    allowed = mosaic_builder.build_national_mosaic(
        2002,
        ("AC", "GO"),
        output_root,
        tmp_path / "national",
        allow_canned=True,
    )
    assert allowed.metadata["skipped_states"] == []
    assert set(allowed.metadata["sources"]) == {"AC", "GO"}


def test_main_returns_two_and_prints_error_for_mixed_recipes(tmp_path, monkeypatch, capsys):
    output_root = tmp_path / "output"
    data = np.array([[1]], dtype=np.uint8)
    _write_state(output_root, "AC", 2002, data, ["Forest"])
    _write_state(output_root, "GO", 2002, data, ["Cerrado"], recipe="v3")
    monkeypatch.setattr(mosaic_builder.config, "OUTPUT_ROOT", output_root)

    exit_code = mosaic_builder.main(["2002", "--ufs", "AC,GO", "--out", str(tmp_path / "national")])

    assert exit_code == 2
    assert "error: mixing recipes across states" in capsys.readouterr().err


def test_build_mosaic_offsets_overlap_and_records_skipped_state(tmp_path):
    output_root = tmp_path / "output"
    ac_data = np.array([[1, 2, 1], [0, 255, 2]], dtype=np.uint8)
    al_data = np.array([[1, 2], [2, 255]], dtype=np.uint8)
    ac_run = _write_state(output_root, "AC", 2002, ac_data, ["Forest", "Cerrado"])
    al_run = _write_state(
        output_root,
        "AL",
        2002,
        al_data,
        ["Cerrado", "Forest"],
        col_offset=2,
    )

    result = mosaic_builder.build_national_mosaic(
        2002, ("AC", "AL", "AM"), output_root, tmp_path / "national"
    )

    global_code = mosaic_builder.build_global_code_map(config.CLASSES)
    expected = np.array(
        [
            [
                global_code["Forest"],
                global_code["Cerrado"],
                global_code["Forest"],
                global_code["Forest"],
            ],
            [0, 0, global_code["Cerrado"], 0],
        ],
        dtype=np.uint8,
    )
    with rasterio.open(result.tif_path) as src:
        np.testing.assert_array_equal(src.read(1), expected)
        assert src.nodata == 0
        assert src.dtypes == ("uint8",)
        assert src.compression.name == "deflate"
        assert src.profile["tiled"]
        assert src.crs == RASTER_CRS
        assert src.transform == from_origin(LEFT, TOP, PX, PX)

    metadata = json.loads(result.json_path.read_text(encoding="utf-8"))
    assert metadata["skipped_states"] == ["AM"]
    assert metadata["sources"] == {
        "AC": f"{ac_run.name}/{ac_run.name}_class_mosaic_clipped.tif",
        "AL": f"{al_run.name}/{al_run.name}_class_mosaic_clipped.tif",
    }
    assert metadata["legend"] == global_code
    assert set(metadata["colors"]) == set(global_code)
    assert expected[0, 2] == global_code["Forest"]


def test_build_mosaic_falls_back_to_single_tile_file(tmp_path):
    output_root = tmp_path / "output"
    data = np.array([[1, 2, 0, 255]], dtype=np.uint8)
    raster_name = "TERRA_MODIS_013010_2001-09-14_2002-08-29_class_v1_clipped.tif"
    run_dir = _write_state(
        output_root,
        "DF",
        2002,
        data,
        ["Forest", "Cerrado"],
        raster_names=(raster_name,),
    )

    result = mosaic_builder.build_national_mosaic(2002, ("DF",), output_root, tmp_path / "national")

    global_code = mosaic_builder.build_global_code_map(config.CLASSES)
    expected = np.array(
        [[global_code["Forest"], global_code["Cerrado"], 0, 0]],
        dtype=np.uint8,
    )
    with rasterio.open(result.tif_path) as src:
        np.testing.assert_array_equal(src.read(1), expected)

    metadata = json.loads(result.json_path.read_text(encoding="utf-8"))
    assert metadata["skipped_states"] == []
    assert metadata["sources"] == {"DF": f"{run_dir.name}/{raster_name}"}


def test_build_mosaic_skips_multiple_single_tile_files(tmp_path):
    output_root = tmp_path / "output"
    included_run = _write_state(
        output_root,
        "AC",
        2002,
        np.array([[1]], dtype=np.uint8),
        ["Forest"],
    )
    _write_state(
        output_root,
        "DF",
        2002,
        np.array([[1]], dtype=np.uint8),
        ["Forest"],
        raster_names=(
            "TERRA_MODIS_013010_class_v1_clipped.tif",
            "TERRA_MODIS_013011_class_v1_clipped.tif",
        ),
    )

    result = mosaic_builder.build_national_mosaic(
        2002, ("AC", "DF"), output_root, tmp_path / "national"
    )

    global_code = mosaic_builder.build_global_code_map(config.CLASSES)
    with rasterio.open(result.tif_path) as src:
        np.testing.assert_array_equal(
            src.read(1), np.array([[global_code["Forest"]]], dtype=np.uint8)
        )
    assert result.metadata["skipped_states"] == ["DF"]
    assert result.metadata["sources"] == {
        "AC": f"{included_run.name}/{included_run.name}_class_mosaic_clipped.tif"
    }


def test_unknown_run_label_fails_loudly_with_context(tmp_path):
    output_root = tmp_path / "output"
    _write_state(
        output_root,
        "RR",
        2002,
        np.array([[1]], dtype=np.uint8),
        ["Alien_Class"],
    )

    with pytest.raises(RuntimeError, match=r"UF RR.*rr-2001-2002.*Alien_Class"):
        mosaic_builder.build_national_mosaic(2002, ("RR",), output_root, tmp_path / "national")


def test_compute_stats_uses_classified_pixels_and_pinned_pixel_area():
    global_code = mosaic_builder.build_global_code_map(config.CLASSES)
    cerrado = global_code["Cerrado"]
    forest = global_code["Forest"]
    canvas = np.array([[cerrado, cerrado, forest, 0], [forest, forest, forest, 0]])

    stats = mosaic_builder.compute_stats(canvas, PX, global_code)

    assert set(stats) == {"Cerrado", "Forest"}
    assert stats["Cerrado"]["km2"] == pytest.approx(2 * PX * PX / 1e6)
    assert stats["Forest"]["km2"] == pytest.approx(4 * PX * PX / 1e6)
    assert stats["Cerrado"]["pct"] == pytest.approx(100 * 2 / 6)
    assert stats["Forest"]["pct"] == pytest.approx(100 * 4 / 6)
    assert sum(entry["pct"] for entry in stats.values()) == pytest.approx(100)
    brazil_area_km2 = mosaic_builder.benchmarks.brazil_area_km2()
    assert stats["Cerrado"]["pct_brazil"] == pytest.approx(
        100 * stats["Cerrado"]["km2"] / brazil_area_km2
    )
    assert stats["Forest"]["pct_brazil"] == pytest.approx(
        100 * stats["Forest"]["km2"] / brazil_area_km2
    )
