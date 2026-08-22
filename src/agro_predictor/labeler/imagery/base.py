"""Shared contracts for temporal imagery providers."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ImageryDate:
    item_id: str
    date: str
    cloud_cover: float | None


@dataclass(frozen=True)
class ImageryResult:
    dates: tuple[ImageryDate, ...]
    warning: str | None


class ImageryNotFoundError(Exception):
    """Raised when an imagery item or requested tile cannot be resolved."""


class ImageryProvider(Protocol):
    name: str

    def dates(self, lon: float, lat: float, start: str, end: str) -> ImageryResult: ...

    def tile(self, item_id: str, z: int, x: int, y: int) -> bytes: ...

    def item_bounds(self, item_id: str) -> tuple[float, float, float, float] | None: ...
