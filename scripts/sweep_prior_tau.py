#!/usr/bin/env python3
"""Offline, non-destructive sweep of ``--prior-tau`` on existing probability cubes.

Reweights each run's Bayesian probability tiles by exact full-resolution MapBiomas
state class shares (``postprocess.benchmark_state_prior``), preserves footprint
exclusions already applied to ``*_class_*.tif``, and reports map-stratified
accuracy (``data/labels/mapstrat_<run>.csv``) alongside area ratios vs. CONAB
and MapBiomas.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import transform as warp_transform

from agro_predictor import config, geo, postprocess, runs

DEFAULT_RUNS = (
    "ms-2025-2026-v6",
    "rs-2025-2026-v6",
    "ba-2025-2026-v6",
    "am-2025-2026-v6",
)
DEFAULT_TAUS = (0.0, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25)
_CONAB_MAP = {"Soybean": "soy", "Sugarcane": "sugarcane", "Coffee": "coffee", "Rice": "rice"}
_KEY_CLASSES = ("Soybean", "Sugarcane", "Coffee", "Rice", "Pasture", "Forest")


def _infer_uf(run_name: str) -> str:
    return run_name.split("-", 1)[0].upper()


def evaluate_run(
    run_name: str,
    taus: Sequence[float],
    *,
    root: Path = config.PROJECT_ROOT,
    mapbiomas_year: int = 2024,
    conab_year: str = "2026",
) -> list[dict]:
    """Sweep ``taus`` on one completed audit run without modifying files on disk."""
    uf = _infer_uf(run_name)
    run_dir = root / "output" / run_name
    labels_meta = json.loads((run_dir / "run_labels.json").read_text(encoding="utf-8"))
    legend = runs.legend_entries(labels_meta["labels"])
    names = [entry.name for entry in legend]
    name_to_idx = {entry.name: i for i, entry in enumerate(legend)}
    k_classes = len(legend)

    mb_path = root / "benchmarks" / "mapbiomas_state_series.json"
    conab_path = root / "benchmarks" / "conab_state_series.json"
    mb_series = json.loads(mb_path.read_text(encoding="utf-8"))["series"]
    conab_series = json.loads(conab_path.read_text(encoding="utf-8"))["series"]

    extra = ("Other_Crop",) if "Other_Crop" in name_to_idx else ()
    raw_prior = postprocess.benchmark_state_prior(
        uf, mapbiomas_year, benchmark_path=mb_path, extra_classes=extra
    )
    prior = {name: max(raw_prior.get(name, 1e-4), 1e-4) for name in names}

    boundary = gpd.read_file(root / "data" / "roi" / f"{uf.lower()}_boundary.geojson")
    pts_df = pd.read_csv(root / "data" / "labels" / f"mapstrat_{run_name}.csv")
    lons = pts_df["longitude"].to_numpy(dtype=float)
    lats = pts_df["latitude"].to_numpy(dtype=float)
    true_labels = pts_df["label"].astype(str).tolist()

    class_tiles = sorted(
        path
        for path in run_dir.glob("TERRA_MODIS_*_class_*.tif")
        if not path.stem.endswith("_clipped") and "mosaic" not in path.name
    )

    pt_probs = np.full((len(pts_df), k_classes), np.nan, dtype=np.float64)
    pt_orig_cls = np.full(len(pts_df), -1, dtype=np.int32)
    pt_rejected_cls = np.full(len(pts_df), -1, dtype=np.int32)
    counts_by_tau = {tau: np.zeros(k_classes, dtype=np.int64) for tau in taus}
    pixel_area = 0.0

    for cls_path in class_tiles:
        bayes_path = cls_path.with_name(cls_path.name.replace("_class_", "_bayes_"))
        if not bayes_path.exists():
            continue
        with rasterio.open(cls_path) as cs, rasterio.open(bayes_path) as bs:
            if pixel_area == 0.0:
                pixel_area = geo.pixel_area_km2(cs.transform)
            cls_arr = cs.read(1)
            probs = bs.read().astype(np.float64)
            bnd_proj = boundary.to_crs(cs.crs).union_all()
            inside = geometry_mask(
                [bnd_proj], out_shape=cls_arr.shape, transform=cs.transform, invert=True
            )
            valid = inside & np.all(np.isfinite(probs), axis=0)
            if cs.nodata is not None:
                valid &= cls_arr != cs.nodata
            if bs.nodata is not None:
                valid &= ~np.any(probs == bs.nodata, axis=0)

            xs, ys = warp_transform("EPSG:4326", cs.crs, lons.tolist(), lats.tolist())
            inv_t = ~cs.transform
            for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
                if not np.isnan(pt_probs[i, 0]):
                    continue
                col_f, row_f = inv_t * (x, y)
                r, c = int(np.floor(row_f)), int(np.floor(col_f))
                if 0 <= r < cls_arr.shape[0] and 0 <= c < cls_arr.shape[1]:
                    p_vec = probs[:, r, c]
                    if np.all(np.isfinite(p_vec)) and (
                        cs.nodata is None or cls_arr[r, c] != cs.nodata
                    ):
                        pt_probs[i] = p_vec
                        orig = int(cls_arr[r, c]) - 1
                        pt_orig_cls[i] = orig
                        raw_top = int(np.argmax(p_vec))
                        if raw_top != orig:
                            pt_rejected_cls[i] = raw_top

            p_flat = probs[:, valid]
            if p_flat.shape[1] == 0:
                continue
            orig_flat = cls_arr[valid].astype(np.int32) - 1
            raw_top_flat = np.argmax(p_flat, axis=0)
            fp_rejected = raw_top_flat != orig_flat

            for tau in taus:
                if tau == 0.0:
                    pred = orig_flat
                else:
                    weights = np.array(
                        [(k_classes * prior[name]) ** tau for name in names], dtype=np.float64
                    )
                    scored = p_flat * weights[:, None]
                    if np.any(fp_rejected):
                        rej_idx = np.nonzero(fp_rejected)[0]
                        scored[raw_top_flat[rej_idx], rej_idx] = -np.inf
                    pred = np.argmax(scored, axis=0)
                counts_by_tau[tau] += np.bincount(pred, minlength=k_classes)

    valid_pt = np.all(np.isfinite(pt_probs), axis=1)
    true_idx = np.array([name_to_idx.get(lbl, -1) for lbl in true_labels], dtype=np.int32)
    eval_mask = valid_pt & (true_idx >= 0)
    key_classes = [cls for cls in _KEY_CLASSES if cls in name_to_idx]

    results = []
    for tau in taus:
        counts = counts_by_tau[tau]
        areas_km2 = {names[i]: float(counts[i] * pixel_area) for i in range(k_classes)}
        total_km2 = sum(areas_km2.values()) or 1.0

        if tau == 0.0:
            pred_pts = pt_orig_cls[eval_mask]
        else:
            weights = np.array(
                [(k_classes * prior[name]) ** tau for name in names], dtype=np.float64
            )
            scored_pts = pt_probs[eval_mask] * weights[None, :]
            for j, rej_cls in enumerate(pt_rejected_cls[eval_mask]):
                if rej_cls >= 0:
                    scored_pts[j, rej_cls] = -np.inf
            pred_pts = np.argmax(scored_pts, axis=1)

        t_pts = true_idx[eval_mask]
        sample_oa = float(np.mean(pred_pts == t_pts))
        aw_oa = 0.0
        for c_idx in range(k_classes):
            in_stratum = pred_pts == c_idx
            if int(np.sum(in_stratum)) > 0:
                aw_oa += (areas_km2[names[c_idx]] / total_km2) * float(
                    np.mean(t_pts[in_stratum] == c_idx)
                )

        cm = np.zeros((k_classes, k_classes), dtype=np.int64)
        for ti, pi in zip(t_pts, pred_pts, strict=True):
            cm[ti, pi] += 1
        n_tot = cm.sum()
        pe = float(np.sum(cm.sum(axis=0) * cm.sum(axis=1))) / (n_tot * n_tot) if n_tot else 0.0
        kappa = (sample_oa - pe) / (1.0 - pe) if pe < 1.0 else 0.0

        class_summary = {}
        rel_errs = []
        for cls in key_classes:
            ci = name_to_idx[cls]
            pred_c = cm[:, ci].sum()
            ua = float(cm[ci, ci] / pred_c) if pred_c > 0 else None
            mb_keys = postprocess._BENCHMARK_CLASS_GROUPS.get(cls, (cls,))
            mb_ref = sum(
                float(mb_series.get(k, {}).get(uf, {}).get(str(mapbiomas_year), 0.0))
                for k in mb_keys
            )
            c_key = _CONAB_MAP.get(cls)
            c_ref = (
                float(conab_series.get(c_key, {}).get(uf, {}).get(conab_year, 0.0))
                if c_key
                else 0.0
            )
            ref = c_ref if c_ref > 0 else mb_ref
            if ref > 500.0:
                rel_errs.append(abs(areas_km2[cls] - ref) / ref)
            class_summary[cls] = {
                "km2": round(areas_km2[cls], 1),
                "ua": None if ua is None else round(ua, 3),
                "ref_km2": round(ref, 1),
                "ratio": None if ref <= 0 else round(areas_km2[cls] / ref, 2),
            }

        results.append(
            {
                "run": run_name,
                "uf": uf,
                "tau": tau,
                "sample_oa": round(sample_oa, 3),
                "area_weighted_oa": round(aw_oa, 3),
                "kappa": round(kappa, 3),
                "mape": round(float(np.mean(rel_errs)), 3) if rel_errs else None,
                "classes": class_summary,
            }
        )
    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default=",".join(DEFAULT_RUNS))
    parser.add_argument("--taus", default=",".join(str(t) for t in DEFAULT_TAUS))
    parser.add_argument("--out", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    run_names = [r.strip() for r in args.runs.split(",") if r.strip()]
    taus = [float(t.strip()) for t in args.taus.split(",") if t.strip()]

    all_rows = []
    for run_name in run_names:
        print(f"\n=== {run_name} ===")
        rows = evaluate_run(run_name, taus)
        all_rows.extend(rows)
        for row in rows:
            bits = "  ".join(
                f"{cls[:4]}={v['km2'] / 1000:.1f}k({v['ratio']}x,UA={v['ua']})"
                for cls, v in row["classes"].items()
            )
            print(
                f"  tau={row['tau']:.2f} | awOA={row['area_weighted_oa']:.3f} "
                f"sOA={row['sample_oa']:.3f} k={row['kappa']:.3f} MAPE={row['mape']:.3f} | {bits}"
            )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(all_rows, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
