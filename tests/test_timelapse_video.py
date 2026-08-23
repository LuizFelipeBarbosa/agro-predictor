import shutil

import pytest
from PIL import Image

from agro_predictor import config
from agro_predictor.timelapse import render, video


@pytest.fixture(autouse=True)
def isolated_output(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUT_ROOT", tmp_path / "output")


def write_national_frames(months):
    for index, month in enumerate(months):
        path, _ = render.national_frame_paths(month, "natural")
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 24), (30 * index, 100, 150)).save(path)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_assemble_creates_nonempty_video_from_existing_frames():
    months = ["2001-01", "2001-02", "2001-03"]
    write_national_frames(months)

    output_path = video.assemble(target="national", months=months, fps=4)

    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_assemble_reports_missing_ffmpeg(monkeypatch):
    months = ["2001-01"]
    write_national_frames(months)
    monkeypatch.setattr(video.shutil, "which", lambda _name: None)

    with pytest.raises(RuntimeError, match="install.*ffmpeg|ffmpeg.*install"):
        video.assemble(target="national", months=months)
