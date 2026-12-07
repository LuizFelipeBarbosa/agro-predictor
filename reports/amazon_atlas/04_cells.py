"""Display-cell textures for the WebGL map (exact aggregation of native pixels per cell).

For every Albers display cell (1.25 km, and a 2.5 km first-load version) the files hold:
  T0  4-bit shares: [forest0|savanna0] [anthro0|crop0] [water|cleared_forest]
      [cleared_savanna|crop_new]
  T1  [crop_new_on_cleared|regrew] [L25] [L50] [L75]      (loss-year quartiles, year-2000)
  T2  [K25] [K50] [K75] [G50]                            (crop-arrival quartiles, regrowth)
  T3  [pathway<<4|origin] [legal-amazon share 0-255] [state<<4|biome] [protect bits]
  M   municipality id (uint16, little-endian planes lo|hi), 1.25 km only, lazy
  P0/P1 PRODES: [forest08|cleared<=2007] [cleared08-25|nonforest] [P25] [P50] / [P75] [hydro] 0 0
Shares are of the cell's Legal-Amazon pixels. Files are planar (all R, all G, ...) gzipped
little-endian bytes; the page interleaves them into RGBA8UI textures.
"""

from __future__ import annotations

import gzip
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    ALL_UFS,
    ASSETS,
    LA_UFS,
    NY,
    WORK,
    open_plane,
    read_json,
    write_json,
)
from traj_core import ORIG, PATHWAYS, decode

log = logging.getLogger("cells")
EV = ("sub", "llo", "lhi", "klo", "khi", "g", "path", "orig", "flags", "mode")


def quartiles(hist: np.ndarray, qs=(0.25, 0.5, 0.75)) -> list[np.ndarray]:
    """Year-index quartiles (1-based year-2000 codes, 0 = no events) from per-cell histograms."""
    total = hist.sum(1)
    cdf = np.cumsum(hist, axis=1)
    out = []
    for q in qs:
        idx = np.argmax(cdf >= (q * total)[:, None] - 1e-9, axis=1)
        out.append(np.where(total > 0, idx + 2, 0).astype(np.uint8))  # idx 0 -> 2002 -> code 2
    return out


def nib(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    qa = np.clip(np.rint(a * 15), 0, 15).astype(np.uint8)
    qb = np.clip(np.rint(b * 15), 0, 15).astype(np.uint8)
    return (qa << 4) | qb


def build(scale: int, disp: dict) -> dict:
    """Aggregate native pixels into cells of `scale` display cells (1 = 1.25 km, 2 = 2.5 km)."""
    W, H = -(-disp["width"] // scale), -(-disp["height"] // scale)
    n = W * H
    cnt = {k: np.zeros(n, np.float64) for k in (
        "la", "all", "forest0", "savanna0", "anthro0", "crop0", "water", "cleared_f", "cleared_s",
        "crop_new", "crop_new_cl", "regrew")}  # fmt: skip
    hist_l = np.zeros((n, NY), np.int32)
    hist_k = np.zeros((n, NY), np.int32)
    hist_g = np.zeros((n, NY), np.int32)
    hist_path = np.zeros((n, len(PATHWAYS)), np.int32)
    hist_orig = np.zeros((n, 7), np.int32)
    state_votes = np.zeros((n, 10), np.int32)
    biome_votes = np.zeros((n, 5), np.int32)
    prot_votes = np.zeros((n, 8), np.int32)
    pr = {
        k: np.zeros(n, np.float64)
        for k in ("forest08", "d2007", "cleared", "nonforest", "hydro", "valid")
    }
    hist_p = np.zeros((n, 18), np.float64)

    planes = {k: open_plane(f"ev_{k}.u8") for k in EV}
    cell = open_plane("cell.i32", dtype=np.int32)
    la = open_plane("la.u8")
    biome = open_plane("biome.u8")
    prov = open_plane("prov.u8")
    protect = open_plane("protect.u8")
    muni = open_plane("muni.u16", dtype=np.uint16)
    cats = read_json(WORK / "prodes.json")["categories"]
    prodes = open_plane("prodes.u8", count=len(cats))
    ci = {name: i for i, name in enumerate(cats)}
    sid_to_state = np.zeros(len(ALL_UFS) + 1, np.int64)
    for i, uf in enumerate(LA_UFS):
        sid_to_state[ALL_UFS.index(uf) + 1] = i + 1
    muni_votes: dict = {}

    rows = cell.shape[0]
    for r0 in range(0, rows, 256):
        r1 = min(r0 + 256, rows)
        c = np.asarray(cell[r0:r1]).ravel()
        inside = (np.asarray(la[r0:r1]).ravel() == 1) & (c >= 0)
        if not inside.any():
            continue
        sel = np.nonzero(inside)[0]
        dc = c[sel]
        cid = ((dc // disp["width"]) // scale) * W + (dc % disp["width"]) // scale
        ev = {k: np.asarray(planes[k][r0:r1]).ravel()[sel] for k in EV}
        b = np.asarray(biome[r0:r1]).ravel()[sel]
        start = decode(ev, b == 1)[0]
        sub, lhi, khi, g = (
            ev["sub"],
            ev["lhi"].astype(np.int64),
            ev["khi"],
            ev["g"].astype(np.int64),
        )
        has_k = (khi > 0) & (khi != 255)

        def add(key, mask, w=None, *, _cid=cid):
            cnt[key] += np.bincount(_cid[mask], weights=None if w is None else w[mask], minlength=n)

        cnt["la"] += np.bincount(cid, minlength=n)
        add("forest0", (start == 1) | ((sub == 1) & (start == 5)))
        add("forest0", start == 8)  # regrowth pixels started as forest
        add("savanna0", np.isin(start, (2, 3)))
        add("anthro0", start == 4)
        add("crop0", start == 6)
        add("water", (start == 7) | (start == 0))
        add("cleared_f", sub == 1)
        add("cleared_s", sub >= 2)
        add("crop_new", has_k)
        add(
            "crop_new_cl",
            has_k
            & np.isin(
                ev["orig"],
                (ORIG["forest cleared"], ORIG["savanna cleared"], ORIG["wetland cleared"]),
            ),
        )
        add("regrew", g > 0)
        m = sub > 0
        hist_l += (
            np.bincount(cid[m] * NY + (lhi[m] + 2000 - 2002).clip(0, NY - 1), minlength=n * NY)
            .reshape(n, NY)
            .astype(np.int32)
        )
        hist_k += (
            np.bincount(
                cid[has_k] * NY + (khi[has_k].astype(np.int64) - 2).clip(0, NY - 1),
                minlength=n * NY,
            )
            .reshape(n, NY)
            .astype(np.int32)
        )
        mg = g > 0
        hist_g += (
            np.bincount(cid[mg] * NY + (g[mg] - 2).clip(0, NY - 1), minlength=n * NY)
            .reshape(n, NY)
            .astype(np.int32)
        )
        mf = sub == 1
        hist_path += (
            np.bincount(cid[mf] * len(PATHWAYS) + ev["path"][mf], minlength=n * len(PATHWAYS))
            .reshape(n, -1)
            .astype(np.int32)
        )
        mo = ev["orig"] > 0
        hist_orig += (
            np.bincount(cid[mo] * 7 + ev["orig"][mo], minlength=n * 7)
            .reshape(n, 7)
            .astype(np.int32)
        )
        st = sid_to_state[np.asarray(prov[r0:r1]).ravel()[sel]]
        state_votes += np.bincount(cid * 10 + st, minlength=n * 10).reshape(n, 10).astype(np.int32)
        biome_votes += np.bincount(cid * 5 + b, minlength=n * 5).reshape(n, 5).astype(np.int32)
        pv = np.asarray(protect[r0:r1]).ravel()[sel]
        prot_votes += (
            np.bincount(cid * 8 + (pv & 7), minlength=n * 8).reshape(n, 8).astype(np.int32)
        )
        if scale == 1:
            mu = np.asarray(muni[r0:r1]).ravel()[sel].astype(np.int64)
            key = cid * 1024 + mu
            uniq, counts = np.unique(key, return_counts=True)
            for k_, v_ in zip(uniq.tolist(), counts.tolist(), strict=True):
                muni_votes[k_] = muni_votes.get(k_, 0) + v_
        pc = np.asarray(prodes[:, r0:r1, :]).reshape(len(cats), -1)[:, sel].astype(np.float32)
        tot = pc.sum(0)
        ok = tot >= 30
        w = np.where(ok, 1.0 / np.maximum(tot, 1), 0.0)
        yrs = pc[ci["d2008"] : ci["d2025"] + 1]
        cl = yrs.sum(0)
        pr["valid"] += np.bincount(cid, weights=ok.astype(float), minlength=n)
        pr["forest08"] += np.bincount(
            cid, weights=(pc[ci["forest"]] + cl + pc[ci["residual"]]) * w, minlength=n
        )
        pr["d2007"] += np.bincount(cid, weights=pc[ci["d2007"]] * w, minlength=n)
        pr["cleared"] += np.bincount(cid, weights=cl * w, minlength=n)
        pr["nonforest"] += np.bincount(cid, weights=pc[ci["nonforest"]] * w, minlength=n)
        pr["hydro"] += np.bincount(cid, weights=pc[ci["hydro"]] * w, minlength=n)
        for j in range(18):
            hist_p[:, j] += np.bincount(cid, weights=yrs[j] * w, minlength=n)
        if (r0 // 256) % 10 == 0:
            log.info("scale %d rows %d/%d", scale, r1, rows)

    tot = np.maximum(cnt["la"], 1)
    share = {k: cnt[k] / tot for k in cnt}
    l25, l50, l75 = quartiles(hist_l)
    k25, k50, k75 = quartiles(hist_k)
    (g50,) = quartiles(hist_g, (0.5,))
    path_dom = np.where(
        hist_path[:, 1:].sum(1) > 0, 1 + np.argmax(hist_path[:, 1:], axis=1), 0
    ).astype(np.uint8)
    orig_dom = np.where(
        hist_orig[:, 1:].sum(1) > 0, 1 + np.argmax(hist_orig[:, 1:], axis=1), 0
    ).astype(np.uint8)
    la_share = np.clip(np.rint(255 * cnt["la"] / np.maximum(cnt["la"].max(), 1)), 0, 255).astype(
        np.uint8
    )
    state_dom = np.argmax(state_votes, axis=1).astype(np.uint8)
    biome_dom = np.argmax(biome_votes, axis=1).astype(np.uint8)
    prot_dom = np.argmax(prot_votes, axis=1).astype(np.uint8)
    pvalid = np.maximum(pr["valid"], 1)
    pq = quartiles(np.rint(hist_p * 16).astype(np.int64))
    pq = [np.where(q > 0, q + 6, 0).astype(np.uint8) for q in pq]  # 2008-based -> year-2000 code

    files = {
        "T0": [nib(share["forest0"], share["savanna0"]), nib(share["anthro0"], share["crop0"]),
               nib(share["water"], share["cleared_f"]), nib(share["cleared_s"], share["crop_new"])],
        "T1": [nib(share["crop_new_cl"], share["regrew"]), l25, l50, l75],
        "T2": [k25, k50, k75, g50],
        "T3": [(path_dom << 4) | orig_dom, la_share, (state_dom << 4) | biome_dom, prot_dom],
        "P0": [nib(pr["forest08"] / pvalid, pr["d2007"] / pvalid), nib(pr["cleared"] / pvalid, pr["nonforest"] / pvalid),
               pq[0], pq[1]],
        "P1": [pq[2], np.clip(np.rint(255 * pr["hydro"] / pvalid), 0, 255).astype(np.uint8),
               np.zeros(n, np.uint8), np.zeros(n, np.uint8)],
    }  # fmt: skip
    if scale == 1:
        best = {}
        for key, v in muni_votes.items():
            cid_, mu = divmod(key, 1024)
            if mu and v > best.get(cid_, (0, 0))[1]:
                best[cid_] = (mu, v)
        muni_dom = np.zeros(n, np.uint16)
        for cid_, (mu, _) in best.items():
            muni_dom[cid_] = mu
        files["M"] = [(muni_dom & 255).astype(np.uint8), (muni_dom >> 8).astype(np.uint8)]
    out = {}
    for name, planes_ in files.items():
        raw = b"".join(np.ascontiguousarray(p).tobytes() for p in planes_)
        path = ASSETS / "cells" / f"{name}_{1250 * scale}.bin"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(raw, 9))
        out[name] = {
            "file": f"cells/{path.name}",
            "planes": len(planes_),
            "bytes": path.stat().st_size,
        }
        log.info("%s %.2f MB", path.name, path.stat().st_size / 1e6)
    return {"width": W, "height": H, "cell_m": 1250 * scale, "files": out}


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    disp = read_json(WORK / "display.json")
    meta = {"x0": disp["x0"], "y0": disp["y0"], "proj4": disp["crs_proj4"], "levels": {}}
    for scale in (2, 1):
        meta["levels"][str(1250 * scale)] = build(scale, disp)
    write_json(WORK / "cells_meta.json", meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
