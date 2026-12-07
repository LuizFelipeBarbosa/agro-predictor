#!/usr/bin/env python3
"""Materialize prior-reweighted (recipe v4) classified runs from existing bayes cubes.

Reads each state's existing 2025/26 Bayesian probability tiles without copying
multi-GB probability rasters, applies ``postprocess.benchmark_state_prior`` at
``tau`` (default ``0.12``), preserves footprint exclusions already applied in the
source ``*_class_*.tif`` tiles, writes lightweight uint8 classified tiles into a
new ``output/<uf>-<start>-<end>-v<N>`` directory, and runs ``areas.compute_areas``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio

from agro_predictor import areas, config, postprocess, runs

AUDIT_PREFERRED_SOURCES = {
    "AM": "am-2025-2026-v6",
    "BA": "ba-2025-2026-v6",
    "MS": "ms-2025-2026-v6",
    "RS": "rs-2025-2026-v6",
}


def resolve_source_run(root: Path, uf: str, end_year: int) -> Path:
    """Choose the best existing run with complete Bayesian probability tiles."""
    uf_u = uf.upper()
    if end_year == 2026 and uf_u in AUDIT_PREFERRED_SOURCES:
        candidate = root / "output" / AUDIT_PREFERRED_SOURCES[uf_u]
        if candidate.is_dir():
            return candidate

    legend_path = (
        root / "output" / "year-sweep" / str(end_year) / f"national_legend_{end_year}.json"
    )
    if legend_path.is_file():
        sources = json.loads(legend_path.read_text(encoding="utf-8")).get("sources", {})
        if uf_u in sources:
            run_name = Path(sources[uf_u]).parts[0]
            candidate = root / "output" / run_name
            if candidate.is_dir():
                return candidate

    raise FileNotFoundError(f"No source run with bayes cubes found for {uf_u} ({end_year})")


def reclassify_state(
    uf: str,
    *,
    root: Path = config.PROJECT_ROOT,
    end_year: int = 2026,
    target_version: int = 8,
    tau: float = 0.12,
    recipe_name: str = "v4",
    mapbiomas_year: int = 2024,
) -> dict:
    """Create ``output/<uf>-<y-1>-<y>-v<target_version>`` by applying prior ``tau``."""
    uf_u = uf.upper()
    src_dir = resolve_source_run(root, uf_u, end_year)
    dst_name = f"{uf_u.lower()}-{end_year - 1}-{end_year}-v{target_version}"
    dst_dir = root / "output" / dst_name
    dst_dir.mkdir(parents=True, exist_ok=True)

    src_manifest = json.loads((src_dir / "run_labels.json").read_text(encoding="utf-8"))
    legend = runs.legend_entries(src_manifest["labels"])
    names = [entry.name for entry in legend]
    k_classes = len(legend)
    names_by_code = {entry.code: entry.name for entry in legend}

    extra = ("Other_Crop",) if "Other_Crop" in names else ()
    raw_prior = postprocess.benchmark_state_prior(
        uf_u,
        mapbiomas_year,
        benchmark_path=root / "benchmarks" / "mapbiomas_state_series.json",
        extra_classes=extra,
    )
    floor = 1e-4
    effective_prior = {name: max(float(raw_prior.get(name, floor)), floor) for name in names}
    weights = np.array(
        [(k_classes * effective_prior[name]) ** tau for name in names],
        dtype=np.float64,
    )

    class_tiles = sorted(
        path
        for path in src_dir.glob("TERRA_MODIS_*_class_*.tif")
        if not path.stem.endswith("_clipped") and "mosaic" not in path.name
    )
    if not class_tiles:
        raise FileNotFoundError(f"No classified tiles found in {src_dir}")

    stats: dict = {
        "source_run": src_dir.name,
        "target_run": dst_name,
        "uf": uf_u,
        "tau": tau,
        "prior_year": mapbiomas_year,
        "prior": effective_prior,
        "pixels_changed": 0,
        "changes": {},
    }

    for cls_path in class_tiles:
        bayes_path = cls_path.with_name(cls_path.name.replace("_class_", "_bayes_"))
        if not bayes_path.is_file():
            raise FileNotFoundError(f"Missing bayes tile {bayes_path}")

        with rasterio.open(cls_path) as cs, rasterio.open(bayes_path) as bs:
            classes = cs.read(1)
            profile = cs.profile.copy()
            cls_nodata = cs.nodata
            probs = bs.read().astype(np.float64)
            prob_nodata = bs.nodata

        invalid = ~np.isfinite(probs)
        if prob_nodata is not None:
            if np.isnan(prob_nodata):
                invalid |= np.isnan(probs)
            else:
                invalid |= probs == prob_nodata

        raw_comparable = np.where(invalid, -np.inf, probs)
        raw_top = np.argmax(raw_comparable, axis=0) + 1  # 1-based

        valid_px = np.any(~invalid, axis=0)
        if cls_nodata is not None:
            valid_px &= classes != cls_nodata

        # Preserve footprint exclusions already applied in the source class raster.
        fp_rejected = valid_px & (raw_top != classes)

        weighted = np.where(invalid, -np.inf, probs * weights[:, np.newaxis, np.newaxis])
        if np.any(fp_rejected):
            ry, rx = np.nonzero(fp_rejected)
            weighted[raw_top[ry, rx] - 1, ry, rx] = -np.inf

        new_codes = np.argmax(weighted, axis=0) + 1
        out_arr = classes.copy()
        changed = valid_px & (new_codes != classes)
        changed_n = int(np.count_nonzero(changed))
        if changed_n > 0:
            old_c = classes[changed]
            new_c = new_codes[changed]
            out_arr[changed] = new_c.astype(classes.dtype, copy=False)
            pairs, counts = np.unique(np.column_stack((old_c, new_c)), axis=0, return_counts=True)
            for (o_code, n_code), cnt in zip(pairs, counts, strict=True):
                key = f"{names_by_code.get(int(o_code), o_code)}->{names_by_code.get(int(n_code), n_code)}"
                stats["changes"][key] = stats["changes"].get(key, 0) + int(cnt)
            stats["pixels_changed"] += changed_n

        dst_tile = dst_dir / cls_path.name
        with rasterio.open(dst_tile, "w", **profile) as dst:
            dst.write(out_arr, 1)

    dst_manifest = dict(src_manifest)
    dst_manifest["recipe"] = recipe_name
    dst_manifest["prior_tau"] = tau
    dst_manifest["prior_source_run"] = src_dir.name
    (dst_dir / "run_labels.json").write_text(
        json.dumps(dst_manifest, indent=2) + "\n", encoding="utf-8"
    )
    (dst_dir / "prior_constraint.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )

    areas.compute_run_areas(dst_dir, state=uf_u, clip=True)
    return stats


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", default=",".join(config.ALL_UFS))
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--target-version", type=int, default=8)
    parser.add_argument("--tau", type=float, default=0.12)
    parser.add_argument("--recipe", default="v4")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    ufs = [u.strip().upper() for u in args.states.split(",") if u.strip()]
    for uf in ufs:
        st = reclassify_state(
            uf,
            end_year=args.year,
            target_version=args.target_version,
            tau=args.tau,
            recipe_name=args.recipe,
        )
        print(
            f"{uf}: {st['source_run']} -> {st['target_run']} (changed {st['pixels_changed']:,} px)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
