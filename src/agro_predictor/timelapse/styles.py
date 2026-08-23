"""Pluggable EVI-to-color styles for timelapse frames."""

from typing import Protocol

import numpy as np

NODATA_COLOR = (16, 16, 20)
OUTSIDE_COLOR = (0, 0, 0)

_NATURAL_STOPS = (
    (0.00, "#9a7b4f"),
    (0.25, "#c8bd7a"),
    (0.50, "#7fa84e"),
    (0.75, "#2f6b30"),
    (1.00, "#0b3d1e"),
)
_NATURAL_STOP_POSITIONS = np.array([position * 255 for position, _ in _NATURAL_STOPS])
_NATURAL_STOP_COLORS = np.array(
    [
        tuple(int(color[index : index + 2], 16) for index in (1, 3, 5))
        for _, color in _NATURAL_STOPS
    ]
)
NATURAL_EVI_LUT = np.column_stack(
    [
        np.interp(np.arange(256), _NATURAL_STOP_POSITIONS, _NATURAL_STOP_COLORS[:, channel])
        for channel in range(3)
    ]
).astype(np.uint8)


class Style(Protocol):
    name: str

    def rgb(self, evi: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """Convert an int16 EVI array and validity mask to an RGB image."""
        ...


class NaturalEviStyle:
    """A fixed, reproducible earth-tone EVI color ramp."""

    name = "natural"

    def rgb(self, evi: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """Map EVI values from 0..9000 through the natural-color LUT."""
        index = np.clip((evi.astype(np.int64) * 255) // 9000, 0, 255).astype(np.uint8)
        rgb = NATURAL_EVI_LUT[index].copy()
        rgb[~valid] = NODATA_COLOR
        return rgb


STYLES: dict[str, Style] = {"natural": NaturalEviStyle()}
