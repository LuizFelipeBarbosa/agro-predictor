"""Run discovery, manifests, progress, and candidate-build API routes."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import func, select

from agro_predictor import class_catalog, runs
from agro_predictor.labeler import candidates
from agro_predictor.labeler.models import Annotation, Candidate
from agro_predictor.labeler.models import Run as DatabaseRun
from agro_predictor.labeler.schemas import (
    BuildCandidatesRequest,
    BuildCandidatesResponse,
    CandidateStatusCounts,
    CatalogEntryResponse,
    LegendEntryResponse,
    PredictedClassProgress,
    RunManifestResponse,
    RunProgressResponse,
    RunSummaryResponse,
)
from agro_predictor.labels import load_labels

router = APIRouter()

_RUN_NAME_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
_CANDIDATE_STATUSES = ("available", "claimed", "reviewed", "skipped")
_REVIEW_DECISIONS = ("confirm", "correct", "unsure", "mixed", "bad_imagery")


def resolve_run(run: str, request: Request) -> runs.RunManifest:
    """Resolve a run name to an immediate, non-escaping output-root child."""
    if _RUN_NAME_PATTERN.fullmatch(run) is None:
        raise HTTPException(status_code=404, detail="Run not found")

    try:
        output_root = Path(request.app.state.output_root).resolve(strict=True)
        run_path = (output_root / run).resolve(strict=True)
    except OSError as error:
        raise HTTPException(status_code=404, detail="Run not found") from error
    if run_path.parent != output_root or not run_path.is_dir():
        raise HTTPException(status_code=404, detail="Run not found")

    try:
        return runs.load_manifest(run_path)
    except RuntimeError as error:
        raise HTTPException(status_code=404, detail="Run not found") from error


@router.get("/classes", response_model=list[CatalogEntryResponse])
def list_classes() -> list[CatalogEntryResponse]:
    """Return the complete shared class catalog."""
    return [
        CatalogEntryResponse(
            name=entry.name,
            display=entry.display,
            color=entry.color,
            group=entry.group,
            description=entry.description,
            requires_temporal_evidence=entry.requires_temporal_evidence,
            human_selectable=entry.human_selectable,
            aliases=list(entry.aliases),
        )
        for entry in class_catalog.load_catalog()
    ]


@router.get("/runs", response_model=list[RunSummaryResponse])
def list_runs(request: Request) -> list[RunSummaryResponse]:
    """Return completed runs and their persisted candidate status counts."""
    manifests = runs.discover_runs(request.app.state.output_root)
    counts_by_run: dict[str, dict[str, int]] = {}
    with request.app.state.session_factory() as session:
        rows = session.execute(
            select(DatabaseRun.name, Candidate.status, func.count(Candidate.id))
            .join(Candidate, Candidate.run_id == DatabaseRun.id)
            .group_by(DatabaseRun.name, Candidate.status)
        )
        for run_name, status, count in rows:
            counts_by_run.setdefault(run_name, {})[status] = count

    return [
        RunSummaryResponse(
            name=manifest.name,
            start_date=manifest.start_date,
            end_date=manifest.end_date,
            version=manifest.version,
            class_count=len(manifest.legend),
            raster_kinds=sorted(manifest.rasters),
            has_mosaic=manifest.mosaic is not None,
            candidate_counts_by_status=counts_by_run.get(manifest.name, {}),
        )
        for manifest in manifests
    ]


@router.get("/runs/{run}/manifest", response_model=RunManifestResponse)
def get_manifest(
    manifest: Annotated[runs.RunManifest, Depends(resolve_run)],
) -> RunManifestResponse:
    """Return public metadata for one completed run without filesystem paths."""
    return RunManifestResponse(
        legend=[
            LegendEntryResponse(
                code=entry.code,
                name=entry.name,
                display=entry.display,
                color=entry.color,
            )
            for entry in manifest.legend
        ],
        start_date=manifest.start_date,
        end_date=manifest.end_date,
        bands=None if manifest.bands is None else list(manifest.bands),
        version=manifest.version,
        manifest_hash=manifest.manifest_hash,
        rasters={
            kind: [result.tile for result in results]
            for kind, results in sorted(manifest.rasters.items())
        },
    )


@router.get("/runs/{run}/progress", response_model=RunProgressResponse)
def get_progress(
    request: Request,
    manifest: Annotated[runs.RunManifest, Depends(resolve_run)],
) -> RunProgressResponse:
    """Summarize queue and active-annotation progress for one run."""
    status_counts: Counter[str] = Counter()
    per_class: dict[str, Counter[str]] = {}
    decision_counts: dict[str, int] = {}

    with request.app.state.session_factory() as session:
        run_row = session.scalar(select(DatabaseRun).where(DatabaseRun.name == manifest.name))
        if run_row is not None:
            for predicted_label, status in session.execute(
                select(Candidate.predicted_label, Candidate.status).where(
                    Candidate.run_id == run_row.id
                )
            ):
                status_counts[status] += 1
                class_counts = per_class.setdefault(predicted_label, Counter())
                if status in {"available", "claimed"}:
                    class_counts["queued"] += 1
                elif status in {"reviewed", "skipped"}:
                    class_counts[status] += 1

            decision_counts = dict(
                session.execute(
                    select(Annotation.decision, func.count(Annotation.id))
                    .join(Candidate, Candidate.id == Annotation.candidate_id)
                    .where(
                        Candidate.run_id == run_row.id,
                        Annotation.superseded_at.is_(None),
                        Annotation.decision.in_(_REVIEW_DECISIONS),
                    )
                    .group_by(Annotation.decision)
                    .order_by(Annotation.decision)
                ).all()
            )

    return RunProgressResponse(
        candidate_counts_by_status=CandidateStatusCounts(
            **{status: status_counts[status] for status in _CANDIDATE_STATUSES}
        ),
        per_predicted_class={
            name: PredictedClassProgress(
                queued=counts["queued"],
                reviewed=counts["reviewed"],
                skipped=counts["skipped"],
            )
            for name, counts in sorted(per_class.items())
        },
        decision_counts=decision_counts,
    )


@router.post("/runs/{run}/candidates/build", response_model=BuildCandidatesResponse)
def build_run_candidates(
    body: BuildCandidatesRequest,
    request: Request,
    manifest: Annotated[runs.RunManifest, Depends(resolve_run)],
) -> BuildCandidatesResponse:
    """Build and persist a bounded candidate queue for one run."""
    try:
        result = candidates.build_candidates(
            manifest.path,
            strategy=body.strategy,
            count=body.count,
            min_distance_m=body.min_distance_m,
            classes=None if body.classes is None else tuple(body.classes),
            exclude_points=load_labels(request.app.state.labels_dir / "labels.csv"),
            seed=body.seed,
            db_path=request.app.state.db_path,
        )
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return BuildCandidatesResponse(
        run_name=result.run_name,
        inserted=result.inserted,
        skipped_existing=result.skipped_existing,
        per_class=result.per_class,
        per_strategy=result.per_strategy,
    )
