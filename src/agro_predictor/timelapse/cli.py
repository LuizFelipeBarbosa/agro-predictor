"""Argparse registration and dispatch for timelapse commands."""

import argparse
import importlib
import json
from datetime import date
from pathlib import Path

from agro_predictor import config
from agro_predictor.timelapse import manifest, months

COLLECTION_START_MONTH = "2000-02"
DEFAULT_ANNOTATIONS = "stamp,counter,boundaries"


def __getattr__(name: str):
    if name not in {"backfill", "composite", "counter", "fetch", "grid", "render", "video"}:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(f"agro_predictor.timelapse.{name}")
    globals()[name] = module
    return module


def _add_range_arguments(parser: argparse.ArgumentParser, *, required: bool) -> None:
    parser.add_argument("--from", dest="from_month", required=required)
    parser.add_argument("--to", dest="to_month", required=required)


def register(subparsers) -> None:
    """Register the ``timelapse`` command group on a top-level parser."""
    timelapse_parser = subparsers.add_parser(
        "timelapse",
        help="build and inspect monthly MODIS EVI timelapses",
    )
    commands = timelapse_parser.add_subparsers(
        dest="timelapse_command",
        required=True,
    )

    commands.add_parser("baseline", help="build calendar-month EVI baselines")

    backfill_parser = commands.add_parser(
        "backfill",
        help="fetch, composite, verify, and render a month range",
    )
    _add_range_arguments(backfill_parser, required=True)
    backfill_parser.add_argument("--ufs")
    backfill_parser.add_argument("--no-render", action="store_true")
    backfill_parser.add_argument("--keep-tiles", action="store_true")
    backfill_parser.add_argument("--style", default="natural")
    backfill_parser.add_argument("--force", action="store_true")
    backfill_parser.add_argument("--workers", type=int, default=2)

    fetch_parser = commands.add_parser("fetch", help="fetch one raw source month")
    fetch_parser.add_argument("--month", required=True)

    composite_parser = commands.add_parser(
        "composite",
        help="fetch and build one verified monthly composite",
    )
    composite_parser.add_argument("--month", required=True)
    composite_parser.add_argument("--force", action="store_true")

    counter_parser = commands.add_parser(
        "counter",
        help="build the cumulative vegetation-loss counter",
    )
    _add_range_arguments(counter_parser, required=False)
    counter_parser.add_argument("--window", metavar="UF")
    counter_parser.add_argument("--no-mask", action="store_true")
    counter_parser.add_argument("--strip-rows", type=int, default=1024)
    counter_parser.add_argument("--no-resume", action="store_true")
    counter_parser.add_argument("--detector", choices=("v1", "v2"), default="v1")
    counter_parser.add_argument("--params", default=None)

    render_parser = commands.add_parser("render", help="render frames for a month range")
    _add_range_arguments(render_parser, required=True)
    render_parser.add_argument(
        "--target",
        choices=("national", "uf", "all"),
        default="national",
    )
    render_parser.add_argument("--ufs")
    render_parser.add_argument("--style", default="natural")
    render_parser.add_argument("--annotations", default=DEFAULT_ANNOTATIONS)
    render_parser.add_argument("--force", action="store_true")

    video_parser = commands.add_parser("video", help="assemble rendered frames into video")
    video_parser.add_argument("--target", required=True)
    _add_range_arguments(video_parser, required=False)
    video_parser.add_argument("--fps", type=int, default=12)
    video_parser.add_argument("--nb", action="store_true")
    video_parser.add_argument("--style", default="natural")
    video_parser.add_argument("--max-width", type=int, default=3840)

    status_parser = commands.add_parser("status", help="show monthly manifest status")
    _add_range_arguments(status_parser, required=False)

    verify_parser = commands.add_parser("verify", help="verify and reset bad composites")
    _add_range_arguments(verify_parser, required=True)
    verify_parser.add_argument("--deep", action="store_true")


def _validate_month(month: str) -> None:
    try:
        parsed = date.fromisoformat(f"{month}-01")
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid month {month!r}; expected YYYY-MM") from error
    if parsed.strftime("%Y-%m") != month:
        raise ValueError(f"Invalid month {month!r}; expected YYYY-MM")


def _month_range(from_month: str, to_month: str) -> list[str]:
    _validate_month(from_month)
    _validate_month(to_month)
    if from_month > to_month:
        raise ValueError(f"--from {from_month} must not be after --to {to_month}")
    return months.month_range(from_month, to_month)


def _requested_months(args: argparse.Namespace) -> list[str]:
    if args.from_month is None and args.to_month is None:
        current_month = date.today().strftime("%Y-%m")  # noqa: DTZ011
        return _month_range(COLLECTION_START_MONTH, current_month)
    if args.from_month is None or args.to_month is None:
        raise ValueError("--from and --to must be provided together")
    return _month_range(args.from_month, args.to_month)


def _parse_ufs(value: str | None) -> tuple[str, ...]:
    if value is None:
        return ()
    if value.strip().lower() == "all":
        return config.ALL_UFS

    requested = tuple(part.strip().upper() for part in value.split(",") if part.strip())
    invalid = sorted(set(requested) - set(config.ALL_UFS))
    if invalid:
        raise ValueError(f"Invalid UF code(s): {', '.join(invalid)}")
    return requested


def _load_existing_manifest(month: str):
    path = manifest.manifest_path(month)
    with path.open(encoding="utf-8") as source:
        grid_id = json.load(source)["grid_id"]
    return manifest.load_manifest(month, grid_id)


def _status(requested_months: list[str]) -> None:
    rows = []
    state_counts = {"done": 0, "partial": 0, "open": 0, "-": 0}
    total_size: int | float = 0
    for month in requested_months:
        if not manifest.manifest_path(month).exists():
            rows.append((month, "-", "-", "-", "-", "-"))
            state_counts["-"] += 1
            continue

        month_manifest = _load_existing_manifest(month)
        stages = month_manifest.data.get("stages", {})
        fetch_stage = stages.get("fetch", {})
        composite_stage = stages.get("composite", {})
        composite_state = composite_stage.get("state", "-")
        state_counts[composite_state if composite_state in state_counts else "-"] += 1

        valid_fraction = composite_stage.get("valid_px_frac")
        size = composite_stage.get("size")
        missing_items = fetch_stage.get(
            "missing_items",
            month_manifest.data.get("missing_items", []),
        )
        if isinstance(size, (int, float)):
            total_size += size
        rows.append(
            (
                month,
                fetch_stage.get("state", "-"),
                composite_state,
                "-" if valid_fraction is None else f"{valid_fraction:.3f}",
                "-" if size is None else f"{size / 1024**2:.1f}",
                str(len(missing_items)),
            )
        )

    print("month | fetch(state) | composite(state) | valid_px_frac | size_mb | missing")
    for row in rows:
        print(" | ".join(row))
    print(
        "composite states: "
        f"done={state_counts['done']} partial={state_counts['partial']} "
        f"open={state_counts['open']} -={state_counts['-']}"
    )
    print(f"total composite size: {total_size / 1024**3:.3f} GB")


def _verify(requested_months: list[str], *, deep: bool) -> None:
    import rasterio

    from agro_predictor.timelapse import composite, grid

    national_grid = grid.load_grid()
    verified = 0
    reset = 0
    for month in requested_months:
        if not manifest.manifest_path(month).exists():
            continue
        month_manifest = manifest.load_manifest(month, national_grid.grid_id)
        stages = month_manifest.data.get("stages", {})
        composite_stage = stages.get("composite", {})
        path_value = composite_stage.get("path")
        if not path_value:
            continue

        path = Path(path_value)
        failure_reason = None
        try:
            if not composite.verify_composite(path, national_grid):
                failure_reason = "composite verification returned false"
            elif deep:
                with rasterio.open(path) as dataset:
                    dataset.read(1)
        except Exception as error:  # noqa: BLE001 -- any raster or filesystem error is invalid
            failure_reason = str(error) or type(error).__name__

        if failure_reason is None:
            verified += 1
            continue

        print(f"{month}: verification failed for {path}: {failure_reason}")
        stages.pop("composite", None)
        stages.pop("render", None)
        manifest.save_manifest(month_manifest)
        reset += 1

    print(f"verify summary: ok={verified} reset={reset}")


def handle(args: argparse.Namespace) -> int:
    """Dispatch one parsed timelapse command and return its exit code."""
    try:
        if args.timelapse_command == "baseline":
            from agro_predictor.timelapse import counter, grid

            counter.build_baseline(grid.load_grid())
            return 0

        elif args.timelapse_command == "backfill":
            from agro_predictor.timelapse import backfill

            if args.workers < 1:
                raise ValueError("--workers must be at least 1")
            backfill.run_backfill(
                _month_range(args.from_month, args.to_month),
                ufs=_parse_ufs(args.ufs),
                render=not args.no_render,
                keep_tiles=args.keep_tiles,
                style=args.style,
                force=args.force,
                workers=args.workers,
            )
            return 0

        elif args.timelapse_command == "fetch":
            from agro_predictor.timelapse import fetch

            _validate_month(args.month)
            result = fetch.fetch_month(args.month, config.TIMELAPSE_CACHE_DIR)
            print(
                f"{args.month}: tiles={len(result.tiles)} downloaded={result.downloaded} "
                f"missing={len(result.missing_items)}"
            )
            return 0

        elif args.timelapse_command == "composite":
            from agro_predictor.timelapse import backfill, grid

            _validate_month(args.month)
            # The orchestration path supplies the prerequisite fetch and skips rendering.
            backfill.process_month(args.month, grid.load_grid(), force=args.force)
            return 0

        elif args.timelapse_command == "counter":
            from agro_predictor.timelapse import counter, grid

            user_params = json.loads(args.params) if args.params else {}
            # A version supplied in --params intentionally overrides --detector.
            detector = counter.DetectorParams.from_json(
                json.dumps({"version": args.detector, **user_params})
            )
            national_grid = grid.load_grid()
            replay_window = None
            land_mask = None
            output_dir = None
            if args.window is not None:
                uf = args.window.upper()
                replay_window = grid.state_window(national_grid, uf)
                land_mask = grid.state_mask(national_grid, uf)
                output_dir = config.TIMELAPSE_ROOT / "windows" / uf.lower()

            outputs = counter.compute_counter(
                _requested_months(args),
                national_grid,
                strip_rows=args.strip_rows,
                land_mask=land_mask,
                mask_to_brazil=not args.no_mask,
                window=replay_window,
                output_dir=output_dir,
                resume=not args.no_resume,
                detector=detector,
            )
            print(outputs.counter_json)
            print(outputs.attribution_json)
            return 0

        elif args.timelapse_command == "render":
            from agro_predictor.timelapse import render

            requested_months = _month_range(args.from_month, args.to_month)
            requested_ufs = _parse_ufs(args.ufs)
            if args.target == "uf" and not requested_ufs:
                raise ValueError("--target uf requires --ufs")
            if args.target == "all" and not requested_ufs:
                requested_ufs = config.ALL_UFS

            targets = {
                "national": {"national"},
                "uf": {"uf"},
                "all": {"national", "uf"},
            }[args.target]
            annotations = {value.strip() for value in args.annotations.split(",") if value.strip()}
            render.render_range(
                requested_months,
                targets=targets,
                ufs=requested_ufs,
                style_name=args.style,
                annotations=annotations,
                force=args.force,
            )
            return 0

        elif args.timelapse_command == "video":
            from agro_predictor.timelapse import video

            requested_months = _requested_months(args)
            if args.target.lower() == "national":
                target = "national"
            else:
                target = args.target.upper()
                if target not in config.ALL_UFS:
                    raise ValueError(
                        f"Invalid video target {args.target!r}; expected national or a UF"
                    )
            output_path = video.assemble(
                target=target,
                months=requested_months,
                style=args.style,
                fps=args.fps,
                max_width=args.max_width,
                nb=args.nb,
            )
            print(output_path)
            return 0

        elif args.timelapse_command == "status":
            _status(_requested_months(args))
            return 0

        elif args.timelapse_command == "verify":
            _verify(_month_range(args.from_month, args.to_month), deep=args.deep)
            return 0

        raise AssertionError(f"unhandled timelapse command: {args.timelapse_command}")
    except (ValueError, RuntimeError) as error:
        print(str(error))
        return 1
