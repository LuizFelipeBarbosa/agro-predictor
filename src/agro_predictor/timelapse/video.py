"""Assemble rendered timelapse frames into H.264 videos with ffmpeg."""

import logging
import shutil
import subprocess
from pathlib import Path

from agro_predictor import config
from agro_predictor.timelapse import render

log = logging.getLogger(__name__)


def _concat_line(path: Path) -> str:
    escaped = str(path.resolve()).replace("'", "'\\''")
    return f"file '{escaped}'"


def assemble(
    *,
    target: str,
    months: list[str],
    style: str = "natural",
    fps: int = 12,
    max_width: int = 3840,
    nb: bool = False,
) -> Path:
    """Assemble existing monthly frames in order; ``nb`` is ignored for UF targets."""
    normalized_target = target.lower()
    frame_paths = []
    for month in months:
        if normalized_target == "national":
            national_paths = render.national_frame_paths(month, style)
            frame_path = national_paths[1 if nb else 0]
        else:
            frame_path = render.state_frame_path(month, target.upper(), style)
        if frame_path.exists():
            frame_paths.append(frame_path)

    skipped = len(months) - len(frame_paths)
    log.info(f"Skipped {skipped} month(s) without rendered frames")
    if not frame_paths:
        suffix = " (no boundaries)" if nb and normalized_target == "national" else ""
        raise RuntimeError(f"No frames found for target {target!r}, style {style!r}{suffix}")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            "ffmpeg is not installed; install it first (for example: brew install ffmpeg)"
        )

    output_directory = config.OUTPUT_ROOT / "timelapse" / "video"
    output_directory.mkdir(parents=True, exist_ok=True)
    variant = "_nb" if nb and normalized_target == "national" else ""
    list_path = output_directory / f"{normalized_target}_{style}{variant}_frames.txt"
    list_path.write_text(
        "\n".join(_concat_line(path) for path in frame_paths) + "\n",
        encoding="utf-8",
    )
    output_path = output_directory / f"{normalized_target}_{style}{variant}.mp4"
    command = [
        ffmpeg,
        "-y",
        "-r",
        str(fps),
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_path),
        "-vf",
        f"scale='min({max_width},iw)':-2:flags=lanczos",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        str(output_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        stderr_tail = "\n".join(completed.stderr.splitlines()[-20:])
        raise RuntimeError(f"ffmpeg failed while assembling {output_path}:\n{stderr_tail}")
    return output_path
