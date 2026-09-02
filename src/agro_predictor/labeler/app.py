"""FastAPI application factory and local-only labeler server."""

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

from fastapi import APIRouter, FastAPI, HTTPException, Request, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select

from agro_predictor import config
from agro_predictor.labeler import annotations, db, exports_api, runs_api, tiles
from agro_predictor.labeler.imagery import (
    BDCSentinelProvider,
    ImageryNotFoundError,
    ImageryProvider,
)
from agro_predictor.labeler.models import Candidate
from agro_predictor.labeler.models import Run as DatabaseRun
from agro_predictor.labeler.schemas import (
    ImageryDateResponse,
    ImageryDatesResponse,
    TileJSONResponse,
)

log = logging.getLogger(__name__)

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
_ITEM_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.:-]+$")
_IMAGERY_CACHE_HEADERS = {"Cache-Control": "public, max-age=86400"}

imagery_router = APIRouter()


def _imagery_provider(request: Request, provider_name: str) -> ImageryProvider:
    provider = request.app.state.imagery_providers.get(provider_name)
    if provider is None:
        raise HTTPException(status_code=404, detail="Unknown imagery provider")
    return provider


def _validate_item_id(item_id: str) -> None:
    if _ITEM_ID_PATTERN.fullmatch(item_id) is None:
        raise HTTPException(status_code=422, detail="Invalid imagery item id")


@imagery_router.get(
    "/candidates/{candidate_id}/imagery-dates",
    response_model=ImageryDatesResponse,
)
def get_imagery_dates(
    candidate_id: int,
    request: Request,
    provider: str = "bdc-s2",
) -> ImageryDatesResponse:
    """Return temporal imagery dates covering a candidate and its run window."""
    with request.app.state.session_factory() as session:
        candidate = session.get(Candidate, candidate_id)
        if candidate is None:
            raise HTTPException(status_code=404, detail="Candidate not found")
        run_name = session.scalar(
            select(DatabaseRun.name).where(DatabaseRun.id == candidate.run_id)
        )
        if run_name is None:  # pragma: no cover - protected by the database foreign key
            raise HTTPException(status_code=404, detail="Run not found")
        longitude = candidate.longitude
        latitude = candidate.latitude

    imagery_provider = _imagery_provider(request, provider)
    manifest = runs_api.resolve_run(run_name, request)
    if manifest.start_date is None or manifest.end_date is None:
        return ImageryDatesResponse(
            provider=imagery_provider.name,
            dates=[],
            warning="run window unknown",
        )

    result = imagery_provider.dates(
        longitude,
        latitude,
        manifest.start_date,
        manifest.end_date,
    )
    return ImageryDatesResponse(
        provider=imagery_provider.name,
        dates=[
            ImageryDateResponse(
                item_id=entry.item_id,
                date=entry.date,
                cloud_cover=entry.cloud_cover,
            )
            for entry in result.dates
        ],
        warning=result.warning,
    )


@imagery_router.get(
    "/imagery/{provider}/{item_id}/tilejson",
    response_model=TileJSONResponse,
)
def imagery_tilejson(provider: str, item_id: str, request: Request) -> TileJSONResponse:
    """Describe the local XYZ endpoint for one imagery item."""
    _validate_item_id(item_id)
    imagery_provider = _imagery_provider(request, provider)
    bounds = imagery_provider.item_bounds(item_id)
    if bounds is None:
        raise HTTPException(status_code=404, detail="Imagery item not found")
    return TileJSONResponse(
        tilejson="2.2.0",
        tiles=[f"/api/imagery/{provider}/{item_id}/tiles/{{z}}/{{x}}/{{y}}.png"],
        bounds=list(bounds),
        minzoom=8,
        maxzoom=14,
    )


@imagery_router.get("/imagery/{provider}/{item_id}/tiles/{z}/{x}/{y}.png")
def imagery_tile(provider: str, item_id: str, z: int, x: int, y: int, request: Request) -> Response:
    """Render one true-color imagery tile without exposing asset URLs."""
    _validate_item_id(item_id)
    imagery_provider = _imagery_provider(request, provider)
    try:
        content = imagery_provider.tile(item_id, z, x, y)
    except (ImageryNotFoundError, KeyError, OSError, ValueError) as error:
        raise HTTPException(status_code=404, detail="Imagery tile not found") from error
    return Response(
        content=content,
        media_type="image/png",
        headers=_IMAGERY_CACHE_HEADERS,
    )


def create_app(
    *,
    db_path: Path = db.DEFAULT_DB_PATH,
    output_root: Path = config.OUTPUT_ROOT,
    labels_dir: Path = config.LABELS_DIR,
    imagery_providers: dict[str, ImageryProvider] | None = None,
) -> FastAPI:
    """Create the labeler API with its own database and output-root state."""
    db_path = Path(db_path)
    engine = db.get_engine(db_path)
    db.init_db(engine)

    application = FastAPI(title="agro-predictor labeler")
    application.state.engine = engine
    application.state.session_factory = db.session_factory(engine)
    application.state.db_path = db_path
    application.state.output_root = Path(output_root)
    application.state.labels_dir = Path(labels_dir)
    application.state.build_executor = ThreadPoolExecutor(max_workers=1)
    application.state.build_jobs = {}
    application.state.build_jobs_lock = Lock()
    application.state.imagery_providers = (
        {"bdc-s2": BDCSentinelProvider()} if imagery_providers is None else imagery_providers
    )
    application.include_router(runs_api.router, prefix="/api")
    application.include_router(annotations.router, prefix="/api")
    application.include_router(exports_api.router, prefix="/api")
    application.include_router(tiles.router, prefix="/api")
    application.include_router(imagery_router, prefix="/api")
    frontend_dir = config.PROJECT_ROOT / "web" / "dist"
    if frontend_dir.is_dir():
        application.mount(
            "/",
            StaticFiles(directory=frontend_dir, html=True),
            name="frontend",
        )
    return application


def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    db_path: Path = db.DEFAULT_DB_PATH,
    output_root: Path = config.OUTPUT_ROOT,
) -> None:
    """Run the labeler API on an explicitly local interface."""
    if host not in _LOCAL_HOSTS:
        raise SystemExit(
            "Refusing to expose the labeler on a non-local host: authentication is not "
            "implemented yet and will arrive in a later phase."
        )

    import uvicorn

    frontend_dir = config.PROJECT_ROOT / "web" / "dist"
    log.info(f"Serving on http://{host}:{port}")
    if frontend_dir.is_dir():
        log.info("frontend: web/dist")
    else:
        log.info("frontend not built — run: cd web && npm install && npm run build")
    uvicorn.run(
        create_app(db_path=Path(db_path), output_root=Path(output_root)),
        host=host,
        port=port,
    )
