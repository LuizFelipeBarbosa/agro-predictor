from pathlib import Path

import pytest

from agro_predictor.__main__ import main as cli_main
from agro_predictor.cache import RAW_TIF_PATTERN, main, purge_crop_year


@pytest.mark.parametrize(
    "band",
    ["NDVI", "EVI", "BLUE", "RED", "NIR", "MIR", "pixel_reliability"],
)
def test_raw_tif_pattern_matches_every_cache_band(band: str) -> None:
    match = RAW_TIF_PATTERN.fullmatch(f"TERRA_MODIS_010008_{band}_2024-01-02.tif")

    assert match is not None
    assert match.groupdict() == {"tile": "010008", "band": band, "date": "2024-01-02"}


def test_purge_crop_year_classifies_files_and_honors_dry_run(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    inside = cache_dir / "TERRA_MODIS_010008_NDVI_2024-01-02.tif"
    pixel_reliability = cache_dir / "TERRA_MODIS_011008_pixel_reliability_2024-08-31.tif"
    outside = cache_dir / "TERRA_MODIS_012008_EVI_2024-09-01.tif"
    tile_excluded = cache_dir / "TERRA_MODIS_013008_RED_2024-03-12.tif"
    stray = cache_dir / "notes.txt"
    contents = {
        inside: b"inside",
        pixel_reliability: b"pixel-reliability",
        outside: b"outside",
        tile_excluded: b"excluded",
        stray: b"ignore me",
    }
    for path, content in contents.items():
        path.write_bytes(content)

    expected_deleted = [inside, pixel_reliability]
    expected_kept = [outside, tile_excluded]
    expected_bytes = sum(path.stat().st_size for path in expected_deleted)

    dry_result = purge_crop_year(
        cache_dir,
        "2023-09-01",
        "2024-08-31",
        keep_tiles=("013008",),
        dry_run=True,
    )

    assert dry_result.deleted == sorted(expected_deleted)
    assert dry_result.kept == sorted(expected_kept)
    assert dry_result.bytes_freed == expected_bytes
    assert all(path.exists() for path in contents)

    result = purge_crop_year(
        cache_dir,
        "2023-09-01",
        "2024-08-31",
        keep_tiles=("013008",),
    )

    assert result == dry_result
    assert all(not path.exists() for path in expected_deleted)
    assert all(path.exists() for path in [*expected_kept, stray])


def test_purge_crop_year_returns_empty_result_for_missing_directory(tmp_path: Path) -> None:
    result = purge_crop_year(tmp_path / "missing", "2023-09-01", "2024-08-31")

    assert result.deleted == []
    assert result.kept == []
    assert result.bytes_freed == 0


def test_main_purges_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    candidate = cache_dir / "TERRA_MODIS_010008_NDVI_2024-01-02.tif"
    candidate.write_bytes(b"data")

    exit_code = main(
        [
            "purge",
            "--start",
            "2023-09-01",
            "--end",
            "2024-08-31",
            "--cache-dir",
            str(cache_dir),
        ]
    )

    assert exit_code == 0
    assert not candidate.exists()
    assert "deleted 1 files" in capsys.readouterr().out


def test_main_dry_run_keeps_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    candidate = cache_dir / "TERRA_MODIS_010008_pixel_reliability_2024-01-02.tif"
    candidate.write_bytes(b"data")

    exit_code = main(
        [
            "purge",
            "--start",
            "2023-09-01",
            "--end",
            "2024-08-31",
            "--cache-dir",
            str(cache_dir),
            "--dry-run",
        ]
    )

    assert exit_code == 0
    assert candidate.exists()
    assert "would delete 1 files" in capsys.readouterr().out


def test_project_cli_dispatches_cache_purge_dry_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    candidate = cache_dir / "TERRA_MODIS_010008_NDVI_2024-01-02.tif"
    candidate.write_bytes(b"data")

    exit_code = cli_main(
        [
            "cache",
            "purge",
            "--start",
            "2023-09-01",
            "--end",
            "2024-08-31",
            "--cache-dir",
            str(cache_dir),
            "--dry-run",
        ]
    )

    assert exit_code == 0
    assert candidate.exists()
    assert (
        capsys.readouterr().out
        == "cache purge 2023-09-01..2024-08-31: would delete 1 files and free 0.00 GB\n"
    )


def test_main_accepts_missing_cache_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = main(
        [
            "purge",
            "--start",
            "2023-09-01",
            "--end",
            "2024-08-31",
            "--cache-dir",
            str(tmp_path / "missing"),
        ]
    )

    assert exit_code == 0
    assert "deleted 0 files" in capsys.readouterr().out
