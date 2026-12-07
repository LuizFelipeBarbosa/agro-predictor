"""Dry-season greenness frames (August EVI) for 2000-2026 on the display grid.

Frames are 2.5 km (2x2 display cells), RGBA WebP, transparent outside the Legal Amazon,
coloured with the time-lapse "natural" ramp stretched over EVI 0.15-0.65 so pasture reads
tan against canopy. August is the late dry season in the arc of deforestation; 2026 uses
July, the last composite on disk.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ASSETS, REPO, WORK, open_plane, read_json

from agro_predictor.timelapse.styles import NATURAL_EVI_LUT

log = logging.getLogger("evi")
COMPOSITES = REPO / "data" / "timelapse" / "composites"


def la_mask_25(disp: dict) -> np.ndarray:
    """Legal-Amazon share per 2.5 km frame pixel from the native pixels' display cells."""
    cell = open_plane("cell.i32", dtype=np.int32)
    la = open_plane("la.u8")
    counts = np.zeros(disp["width"] * disp["height"], np.int64)
    inside = np.zeros_like(counts)
    for r0 in range(0, cell.shape[0], 1024):
        c = np.asarray(cell[r0 : r0 + 1024]).ravel()
        m = np.asarray(la[r0 : r0 + 1024]).ravel() == 1
        ok = c >= 0
        counts += np.bincount(c[ok], minlength=counts.size)
        inside += np.bincount(c[ok & m], minlength=counts.size)
    share = (inside / np.maximum(counts, 1)).reshape(disp["height"], disp["width"])
    h2, w2 = disp["height"] // 2, disp["width"] // 2
    return share[: h2 * 2, : w2 * 2].reshape(h2, 2, w2, 2).mean(axis=(1, 3))


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    disp = read_json(WORK / "display.json")
    mask = la_mask_25(disp)
    h2, w2 = mask.shape
    out_dir = ASSETS / "evi"
    out_dir.mkdir(parents=True, exist_ok=True)
    window = Window(disp["albers250_col0"], disp["albers250_row0"], w2 * 10, h2 * 10)
    alpha = (np.clip(mask * 2, 0, 1) * 255).astype(np.uint8)
    stats = {}
    for year in range(2000, 2027):
        months = [f"{year}-07"] if year == 2026 else [f"{year}-08"]
        best = None
        for month in months:
            path = COMPOSITES / f"{month}.tif"
            if not path.exists():
                continue
            with rasterio.open(path) as src:
                evi = src.read(1, window=window, out_shape=(h2, w2), boundless=True, fill_value=src.nodata,
                               resampling=Resampling.average)  # fmt: skip
            best = evi if best is None else np.maximum(best, evi)
        if best is None:
            continue
        valid = best > -2000
        idx = np.clip((best.astype(np.float32) - 1500) / 5000 * 255, 0, 255).astype(np.uint8)
        rgb = NATURAL_EVI_LUT[idx]
        rgb[~valid] = (40, 40, 44)
        rgba = np.dstack([rgb, np.where(valid | (mask > 0), alpha, 0)])
        Image.fromarray(rgba, "RGBA").save(
            out_dir / f"evi_{year}.webp", "WEBP", quality=80, method=6
        )
        inside = mask > 0.5
        stats[year] = float(np.mean(best[inside & valid]) / 10000)
        log.info("%d mean EVI %.3f (%.1f%% valid)", year, stats[year], 100 * valid[inside].mean())
    (WORK / "evi_stats.json").write_text(str(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
