"""Static poster of the 2025/26 land story (same blend as the WebGL shader), for no-WebGL viewers."""

from __future__ import annotations

import gzip
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ASSETS, WORK, read_json

COLORS = {
    "forest": "#1d6b43",
    "savanna": "#2a8c80",
    "pasture": "#7c62ab",
    "cleared": "#ff4d57",
    "crop": "#f5bb2e",
    "water": "#2f6fcf",
}


def rgb(hexs: str) -> np.ndarray:
    v = int(hexs[1:], 16)
    return np.array([(v >> 16) & 255, (v >> 8) & 255, v & 255], np.float32)


def planes(meta: dict, name: str) -> list[np.ndarray]:
    lv = meta["levels"]["2500"]
    raw = np.frombuffer(
        gzip.decompress((ASSETS / lv["files"][name]["file"]).read_bytes()), np.uint8
    )
    n = lv["width"] * lv["height"]
    return [
        raw[i * n : (i + 1) * n].reshape(lv["height"], lv["width"]) for i in range(len(raw) // n)
    ]


def main(year_code: int = 26) -> int:
    meta = read_json(WORK / "cells_meta.json")
    t0, t1, t2, t3 = (planes(meta, k) for k in ("T0", "T1", "T2", "T3"))
    hi = lambda v: (v >> 4).astype(np.float32) / 15
    lo = lambda v: (v & 15).astype(np.float32) / 15
    forest0, sav0, anth0, crop0, water = hi(t0[0]), lo(t0[0]), hi(t0[1]), lo(t0[1]), hi(t0[2])
    clf, cls_, cropn, cropnc, regrew = lo(t0[2]), hi(t0[3]), lo(t0[3]), hi(t1[0]), lo(t1[0])
    y = year_code

    def st3(a, b, c):
        return np.where(a < 1, 0, ((y >= a).astype(np.float32) + (y >= b) + (y >= c)) / 3)

    cdf_l = st3(t1[1], t1[2], t1[3])
    cdf_k = st3(t2[0], t2[1], t2[2])
    cf, cs, cn = clf * cdf_l, cls_ * cdf_l, cropn * cdf_k
    cnc = np.minimum(cropnc * cdf_k, cf + cs)
    rg = np.where((t2[3] > 0) & (y >= t2[3]), np.minimum(regrew, cf), 0)
    shares = {
        "forest": np.maximum(forest0 - cf + rg, 0), "savanna": np.maximum(sav0 - cs, 0),
        "pasture": np.maximum(anth0 - np.maximum(cn - cnc, 0), 0), "cleared": np.maximum(cf + cs - cnc - rg, 0),
        "crop": crop0 + cn, "water": water,
    }  # fmt: skip
    tot = sum(shares.values())
    tot = np.where(tot > 0, tot, 1)
    img = sum(shares[k][..., None] / tot[..., None] * rgb(COLORS[k]) for k in shares)
    la = t3[1].astype(np.float32) / 255
    alpha = np.clip(la * 1.4, 0, 1) * (la >= 0.03)
    rgba = np.dstack([np.clip(img, 0, 255).astype(np.uint8), (alpha * 255).astype(np.uint8)])
    Image.fromarray(rgba, "RGBA").save(ASSETS / "poster_2026.webp", "WEBP", quality=88, method=6)
    print("poster", rgba.shape, (ASSETS / "poster_2026.webp").stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
