import argparse
from datetime import date

import pytest

from agro_predictor import config
from agro_predictor.timelapse import cli, manifest, months


@pytest.fixture(autouse=True)
def isolated_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TIMELAPSE_ROOT", tmp_path / "timelapse")
    monkeypatch.setattr(config, "TIMELAPSE_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "OUTPUT_ROOT", tmp_path / "output")


def _parse(*arguments):
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    cli.register(subparsers)
    return parser.parse_args(["timelapse", *arguments])


def test_backfill_ufs_all_expands_to_all_27_codes(monkeypatch):
    calls = []
    monkeypatch.setattr(
        cli.backfill,
        "run_backfill",
        lambda processed_months, **kwargs: calls.append((processed_months, kwargs)),
    )

    result = cli.handle(_parse("backfill", "--from", "2020-01", "--to", "2020-01", "--ufs", "all"))

    assert result == 0
    assert len(config.ALL_UFS) == 27
    assert calls[0][1]["ufs"] == config.ALL_UFS


@pytest.mark.parametrize("bad_month", ["2020-13", "2020/01"])
def test_bad_month_format_returns_clean_error(bad_month, capsys):
    result = cli.handle(_parse("backfill", "--from", bad_month, "--to", "2020-02"))

    output = capsys.readouterr().out
    assert result == 1
    assert "Invalid month" in output
    assert "Traceback" not in output


def test_from_after_to_returns_clean_error(capsys):
    result = cli.handle(_parse("backfill", "--from", "2020-03", "--to", "2020-02"))

    output = capsys.readouterr().out
    assert result == 1
    assert "must not be after" in output
    assert "Traceback" not in output


def test_render_passes_explicit_annotations(monkeypatch):
    calls = []
    monkeypatch.setattr(
        cli.render,
        "render_range",
        lambda processed_months, **kwargs: calls.append((processed_months, kwargs)),
    )

    result = cli.handle(
        _parse(
            "render",
            "--from",
            "2020-01",
            "--to",
            "2020-02",
            "--annotations",
            "stamp,counter",
        )
    )

    assert result == 0
    assert calls == [
        (
            ["2020-01", "2020-02"],
            {
                "targets": {"national"},
                "ufs": (),
                "style_name": "natural",
                "annotations": {"stamp", "counter"},
                "force": False,
            },
        )
    ]


def test_backfill_dispatch_passes_all_flags(monkeypatch):
    calls = []
    monkeypatch.setattr(
        cli.backfill,
        "run_backfill",
        lambda processed_months, **kwargs: calls.append((processed_months, kwargs)),
    )

    result = cli.handle(
        _parse(
            "backfill",
            "--from",
            "2020-01",
            "--to",
            "2020-02",
            "--ufs",
            "mt,pa",
            "--no-render",
            "--keep-tiles",
            "--style",
            "contrast",
            "--force",
            "--workers",
            "3",
        )
    )

    assert result == 0
    assert calls == [
        (
            ["2020-01", "2020-02"],
            {
                "ufs": ("MT", "PA"),
                "render": False,
                "keep_tiles": True,
                "style": "contrast",
                "force": True,
                "workers": 3,
            },
        )
    ]


def test_backfill_dispatch_uses_default_workers(monkeypatch):
    calls = []
    monkeypatch.setattr(
        cli.backfill,
        "run_backfill",
        lambda processed_months, **kwargs: calls.append((processed_months, kwargs)),
    )

    result = cli.handle(_parse("backfill", "--from", "2020-01", "--to", "2020-01"))

    assert result == 0
    assert calls[0][1]["workers"] == 2


def test_backfill_rejects_non_positive_workers_before_dispatch(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(
        cli.backfill,
        "run_backfill",
        lambda processed_months, **kwargs: calls.append((processed_months, kwargs)),
    )

    result = cli.handle(
        _parse("backfill", "--from", "2020-01", "--to", "2020-01", "--workers", "0")
    )

    assert result == 1
    assert calls == []
    assert "--workers must be at least 1" in capsys.readouterr().out


def test_video_dispatch_uses_default_full_range(monkeypatch, tmp_path):
    class FixedDate:
        @staticmethod
        def fromisoformat(value):
            return date.fromisoformat(value)

        @staticmethod
        def today():
            return date(2020, 4, 15)

    calls = []
    output_path = tmp_path / "video.mp4"
    monkeypatch.setattr(cli, "date", FixedDate)
    monkeypatch.setattr(
        cli.video,
        "assemble",
        lambda **kwargs: calls.append(kwargs) or output_path,
    )

    result = cli.handle(
        _parse(
            "video",
            "--target",
            "mt",
            "--fps",
            "20",
            "--nb",
            "--style",
            "contrast",
            "--max-width",
            "1920",
        )
    )

    assert result == 0
    assert calls == [
        {
            "target": "MT",
            "months": months.month_range("2000-02", "2020-04"),
            "style": "contrast",
            "fps": 20,
            "max_width": 1920,
            "nb": True,
        }
    ]


def test_status_empty_range_prints_placeholder_table(capsys):
    result = cli.handle(_parse("status", "--from", "2000-02", "--to", "2000-04"))

    output = capsys.readouterr().out
    assert result == 0
    assert "month | fetch(state) | composite(state)" in output
    assert "2000-02 | - | - | - | - | -" in output
    assert "2000-03 | - | - | - | - | -" in output
    assert "2000-04 | - | - | - | - | -" in output
    assert "-=3" in output


def test_render_uf_requires_ufs(capsys):
    result = cli.handle(
        _parse(
            "render",
            "--from",
            "2020-01",
            "--to",
            "2020-01",
            "--target",
            "uf",
        )
    )

    assert result == 1
    assert "--target uf requires --ufs" in capsys.readouterr().out


def test_verify_resets_failed_composite_and_render_stages(monkeypatch, tmp_path):
    class Grid:
        grid_id = "test-grid"

    month_manifest = manifest.load_manifest("2020-01", Grid.grid_id)
    month_manifest.data["stages"]["composite"] = {
        "state": "done",
        "path": str(tmp_path / "bad.tif"),
    }
    month_manifest.data["stages"]["render"] = {"natural": {"national": True}}
    manifest.save_manifest(month_manifest)
    monkeypatch.setattr(cli.grid, "load_grid", Grid)
    monkeypatch.setattr(
        cli.composite,
        "verify_composite",
        lambda _path, _grid: False,
    )

    result = cli.handle(_parse("verify", "--from", "2020-01", "--to", "2020-01"))

    assert result == 0
    saved = manifest.load_manifest("2020-01", Grid.grid_id)
    assert "composite" not in saved.data["stages"]
    assert "render" not in saved.data["stages"]


def test_status_reads_recorded_manifest_values(capsys):
    month_manifest = manifest.load_manifest("2020-01", "test-grid")
    month_manifest.data["stages"] = {
        "fetch": {"state": "done", "missing_items": ["one", "two"]},
        "composite": {
            "state": "partial",
            "valid_px_frac": 0.5,
            "size": 2 * 1024**2,
        },
    }
    manifest.save_manifest(month_manifest)

    result = cli.handle(_parse("status", "--from", "2020-01", "--to", "2020-01"))

    output = capsys.readouterr().out
    assert result == 0
    assert "2020-01 | done | partial | 0.500 | 2.0 | 2" in output
    assert "partial=1" in output
