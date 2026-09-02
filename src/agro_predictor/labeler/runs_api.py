"""Run discovery, manifests, progress, and candidate-build API routes."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import func, select

from agro_predictor import class_catalog, runs
from agro_predictor.labeler import candidates
from agro_predictor.labeler.models import Annotation, Candidate
from agro_predictor.labeler.models import Run as DatabaseRun
from agro_predictor.labeler.schemas import (
    BuildCandidatesRequest,
    BuildCandidatesResponse,
    BuildJobAcceptedResponse,
    BuildJobResponse,
    BuildJobState,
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


@dataclass
class BuildJob:
    job_id: str
    run_name: str
    state: BuildJobState
    submitted_at: datetime
    finished_at: datetime | None = None
    result: BuildCandidatesResponse | None = None
    error: str | None = None


def _build_job_response(job: BuildJob) -> BuildJobResponse:
    return BuildJobResponse(
        job_id=job.job_id,
        run_name=job.run_name,
        state=job.state,
        result=job.result,
        error=job.error,
    )


def _run_candidate_build(
    app_state, job_id: str, run_path: Path, body: BuildCandidatesRequest
) -> None:
    with app_state.build_jobs_lock:
        job = app_state.build_jobs[job_id]
        job.state = "running"

    try:
        result = candidates.build_candidates(
            run_path,
            strategy=body.strategy,
            count=body.count,
            min_distance_m=body.min_distance_m,
            classes=None if body.classes is None else tuple(body.classes),
            exclude_points=load_labels(app_state.labels_dir / "labels.csv"),
            seed=body.seed,
            db_path=app_state.db_path,
        )
    except (RuntimeError, ValueError) as error:
        with app_state.build_jobs_lock:
            job.state = "error"
            job.error = str(error)
            job.finished_at = datetime.now(UTC)
        return

    response = BuildCandidatesResponse(
        run_name=result.run_name,
        inserted=result.inserted,
        skipped_existing=result.skipped_existing,
        per_class=result.per_class,
        per_strategy=result.per_strategy,
    )
    with app_state.build_jobs_lock:
        job.state = "done"
        job.result = response
        job.finished_at = datetime.now(UTC)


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
            for predicted_label, status, count in session.execute(
                select(Candidate.predicted_label, Candidate.status, func.count())
                .where(Candidate.run_id == run_row.id)
                .group_by(Candidate.predicted_label, Candidate.status)
            ):
                status_counts[status] += count
                class_counts = per_class.setdefault(predicted_label, Counter())
                if status in {"available", "claimed"}:
                    class_counts["queued"] += count
                elif status in {"reviewed", "skipped"}:
                    class_counts[status] += count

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


@router.post(
    "/runs/{run}/candidates/build",
    response_model=BuildJobAcceptedResponse,
    status_code=202,
)
def build_run_candidates(
    body: BuildCandidatesRequest,
    request: Request,
    manifest: Annotated[runs.RunManifest, Depends(resolve_run)],
) -> BuildJobAcceptedResponse:
    """Queue a candidate build for one run."""
    app_state = request.app.state
    with app_state.build_jobs_lock:
        if any(
            job.run_name == manifest.name and job.state in {"queued", "running"}
            for job in app_state.build_jobs.values()
        ):
            raise HTTPException(
                status_code=409,
                detail="A candidate build is already in progress for this run",
            )

        job_id = uuid4().hex
        app_state.build_jobs[job_id] = BuildJob(
            job_id=job_id,
            run_name=manifest.name,
            state="queued",
            submitted_at=datetime.now(UTC),
        )
        app_state.build_executor.submit(
            _run_candidate_build,
            app_state,
            job_id,
            manifest.path,
            body,
        )

    return BuildJobAcceptedResponse(
        job_id=job_id,
        run_name=manifest.name,
        state="queued",
    )


@router.get(
    "/runs/{run}/candidates/build/{job_id}",
    response_model=BuildJobResponse,
)
def get_candidate_build(
    job_id: str,
    request: Request,
    manifest: Annotated[runs.RunManifest, Depends(resolve_run)],
) -> BuildJobResponse:
    """Return one candidate-build job for a run."""
    with request.app.state.build_jobs_lock:
        job = request.app.state.build_jobs.get(job_id)
        if job is None or job.run_name != manifest.name:
            raise HTTPException(status_code=404, detail="Candidate build job not found")
        return _build_job_response(job)


@router.get(
    "/runs/{run}/candidates/build",
    response_model=BuildJobResponse,
)
def get_latest_candidate_build(
    request: Request,
    manifest: Annotated[runs.RunManifest, Depends(resolve_run)],
) -> BuildJobResponse:
    """Return the most recently submitted candidate-build job for a run."""
    with request.app.state.build_jobs_lock:
        jobs = [
            job for job in request.app.state.build_jobs.values() if job.run_name == manifest.name
        ]
        if not jobs:
            raise HTTPException(status_code=404, detail="Candidate build job not found")
        return _build_job_response(max(jobs, key=lambda job: job.submitted_at))
