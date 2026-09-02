"""Pillow-based annotations for timelapse frames."""

import json
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class CounterSeries:
    label: str
    unit: str
    values: dict[str, float]


def load_counter(path: Path) -> CounterSeries | None:
    """Load a counter series from JSON, or return None when it is absent."""
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as source:
        payload = json.load(source)
    return CounterSeries(
        label=payload["label"],
        unit=payload["unit"],
        values={key: float(value) for key, value in payload["values"].items()},
    )


def counter_value(series: CounterSeries, month: str) -> float | None:
    """Return the latest counter observation active for a month."""
    active_keys = (key for key in series.values if key <= month)
    latest_key = max(active_keys, default=None)
    if latest_key is None:
        return None
    return series.values[latest_key]


@lru_cache(maxsize=1)
def _font_path() -> str:
    properties = font_manager.FontProperties(family="DejaVu Sans")
    return font_manager.findfont(properties)


@lru_cache(maxsize=16)
def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(_font_path(), size)


def _text_colors(img: Image.Image) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if img.mode == "RGBA":
        return (20, 20, 20, 255), (255, 255, 255, 255)
    return (20, 20, 20), (255, 255, 255)


def _draw_shadowed_text(
    img: Image.Image,
    text: str,
    position: tuple[float, float],
    font: ImageFont.FreeTypeFont,
) -> None:
    draw = ImageDraw.Draw(img)
    shadow, foreground = _text_colors(img)
    x, y = position
    offset = max(1, round(img.height / 500))
    draw.text((x + offset, y + offset), text, font=font, fill=shadow)
    draw.text((x, y), text, font=font, fill=foreground)


def _positioned_text_origin(
    img: Image.Image,
    text: str,
    font: ImageFont.FreeTypeFont,
    corner: str,
) -> tuple[float, float]:
    margin = max(4, round(img.height / 60))
    left, top, right, bottom = ImageDraw.Draw(img).textbbox((0, 0), text, font=font)
    if corner == "top-left":
        return margin - left, margin - top
    if corner == "bottom-left":
        return margin - left, img.height - margin - (bottom - top) - top
    if corner == "bottom-right":
        return (
            img.width - margin - (right - left) - left,
            img.height - margin - (bottom - top) - top,
        )
    raise ValueError(f"Unsupported text corner {corner!r}")


def stamp_month(img: Image.Image, month: str, corner: str = "top-left") -> None:
    """Draw a shadowed ``YYYY · Mon`` label in the requested image corner."""
    year, month_number = month.split("-")
    abbreviation = date(int(year), int(month_number), 1).strftime("%b")
    text = f"{year} · {abbreviation}"
    font = _font(max(8, round(img.height / 18)))
    position = _positioned_text_origin(img, text, font, corner)
    _draw_shadowed_text(img, text, position, font)


def _format_counter_text(series: CounterSeries, value: float) -> str:
    return f"{series.label}: {value:,.0f} {series.unit}"


def stamp_counter(img: Image.Image, month: str, series: CounterSeries) -> None:
    """Draw the active counter value at the bottom-left of an image."""
    value = counter_value(series, month)
    if value is None:
        return
    text = _format_counter_text(series, value)
    font = _font(max(8, round(img.height / 30)))
    position = _positioned_text_origin(img, text, font, "bottom-left")
    _draw_shadowed_text(img, text, position, font)


def overlay_boundaries(img: Image.Image, alpha: np.ndarray) -> None:
    """Blend subtle gray state boundaries onto an RGB or RGBA image."""
    if alpha.shape != (img.height, img.width):
        raise ValueError("boundary alpha shape must match the image")

    pixels = np.array(img)
    selected = alpha > 0
    overlay_color = np.array((200, 200, 205), dtype=np.float32)
    pixels[selected, :3] = (
        0.6 * overlay_color + 0.4 * pixels[selected, :3].astype(np.float32)
    ).astype(np.uint8)
    img.paste(Image.fromarray(pixels, mode=img.mode))
