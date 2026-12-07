"""Aggregate INPE's 30 m PRODES Legal Amazon raster onto the stack's MODIS pixels.

Each PRODES pixel centre is mapped exactly onto the sinusoidal grid (x = R*lon*cos(lat),
y = R*lat) and counted per category. Output work/prodes.u8 holds NCAT count planes
(about 61 PRODES pixels fall in one 231 m MODIS pixel, so uint8 never overflows).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW, WORK, load_grid, write_json

log = logging.getLogger("prodes")

SPHERE_R = 6371007.181
SRC = RAW / "prodes_amazonia_legal_2025_v20260408" / "prodes_amazonia_legal_2025_v20260408.tif"
# category planes: forest, non-forest, hydrography, cleared by 2007, cleared 2008..2025, residual
CATS = ["forest", "nonforest", "hydro", "d2007", *[f"d{y}" for y in range(2008, 2026)], "residual"]
NCAT = len(CATS)


def category_lut() -> np.ndarray:
    lut = np.full(256, 255, dtype=np.uint8)
    lut[100], lut[101], lut[91], lut[7] = 0, 1, 2, 3
    for year in range(2008, 2026):
        lut[year - 2000] = 4 + (year - 2008)
    lut[50:66] = NCAT - 1
    return lut


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    grid = load_grid()
    gx0, px, gy0 = grid["transform"][2], grid["transform"][0], grid["transform"][5]
    H, W = grid["height"], grid["width"]
    out = np.memmap(WORK / "prodes.u8", dtype=np.uint8, mode="w+", shape=(NCAT, H, W))
    lut = category_lut()

    with rasterio.open(SRC) as src:
        left, top = src.transform.c, src.transform.f
        res = src.transform.a
        lon = np.radians(left + (np.arange(src.width) + 0.5) * res)
        block = 256
        for r0 in range(0, src.height, block):
            r1 = min(r0 + block, src.height)
            data = src.read(1, window=Window(0, r0, src.width, r1 - r0))
            cat = lut[data]
            rows_idx, cols_idx = np.nonzero(cat != 255)
            if rows_idx.size == 0:
                continue
            lat = np.radians(top - (np.arange(r0, r1) + 0.5) * res)
            mrow = np.floor((gy0 - SPHERE_R * lat) / px).astype(np.int64)
            mcol = np.floor((SPHERE_R * np.cos(lat)[rows_idx] * lon[cols_idx] - gx0) / px).astype(
                np.int64
            )
            mr = mrow[rows_idx]
            ok = (mr >= 0) & (mr < H) & (mcol >= 0) & (mcol < W)
            mr, mc, c = mr[ok], mcol[ok], cat[rows_idx[ok], cols_idx[ok]].astype(np.int64)
            lo, hi = int(mr.min()), int(mr.max()) + 1
            flat = ((mr - lo) * W + mc) * NCAT + c
            counts = np.bincount(flat, minlength=(hi - lo) * W * NCAT)
            counts = counts.reshape(hi - lo, W, NCAT).transpose(2, 0, 1)
            target = out[:, lo:hi, :]
            np.add(target, counts.astype(np.uint8), out=target)
            if (r0 // block) % 40 == 0:
                log.info("rows %d/%d", r1, src.height)
    out.flush()
    write_json(WORK / "prodes.json", {"categories": CATS, "source": SRC.name})
    totals = {name: float(out[i].sum(dtype=np.int64)) for i, name in enumerate(CATS)}
    log.info("pixel totals %s", totals)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
