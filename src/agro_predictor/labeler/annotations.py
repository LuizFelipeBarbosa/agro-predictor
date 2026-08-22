"""Atomic candidate leasing and audit-safe annotation API routes."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import and_, func, or_, select, text
from sqlalchemy.orm import Session

from agro_predictor import class_catalog, runs
from agro_predictor.labeler.models import Annotation, Candidate
from agro_predictor.labeler.models import Run as DatabaseRun
from agro_predictor.labeler.runs_api import resolve_run
from agro_predictor.labeler.schemas import (
    AnnotationRequest,
    AnnotationResponse,
    CandidateResponse,
    UndoRequest,
)

router = APIRouter()

_LEASE_DURATION = timedelta(minutes=15)


def utc_now() -> datetime:
    """Return the current UTC time; tests may replace this lease clock."""
    return datetime.now(UTC)


@contextmanager
def _immediate_session(session_factory):
    session = session_factory()
    try:
        session.execute(text("BEGIN IMMEDIATE"))
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _utc_datetime(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _candidate_response(session: Session, candidate: Candidate) -> CandidateResponse:
    run_name = session.scalar(select(DatabaseRun.name).where(DatabaseRun.id == candidate.run_id))
    if run_name is None:  # pragma: no cover - protected by the database foreign key
        raise HTTPException(status_code=404, detail="Candidate not found")
    return CandidateResponse(
        id=candidate.id,
        run=run_name,
        longitude=candidate.longitude,
        latitude=candidate.latitude,
        footprint=json.loads(candidate.footprint_geojson),
        predicted_label=candidate.predicted_label,
        probabilities=json.loads(candidate.probabilities_json),
        confidence=candidate.confidence,
        margin=candidate.margin,
        entropy=candidate.entropy,
        source_tile=candidate.source_tile,
        row_idx=candidate.row_idx,
        col_idx=candidate.col_idx,
        strategy=candidate.strategy,
        priority=candidate.priority,
        status=candidate.status,
        claimed_by=candidate.claimed_by,
        claim_expires_at=_utc_datetime(candidate.claim_expires_at),
    )


def _active_claim(candidate: Candidate, now: datetime) -> bool:
    expires_at = _utc_datetime(candidate.claim_expires_at)
    return candidate.status == "claimed" and (expires_at is None or expires_at >= now)


@router.get("/queue/next", response_model=CandidateResponse)
def claim_next_candidate(
    request: Request,
    manifest: Annotated[runs.RunManifest, Depends(resolve_run)],
    reviewer: Annotated[str, Query(min_length=1)],
    strategy: str | None = None,
    classes: str | None = None,
) -> CandidateResponse:
    """Atomically lease the highest-priority matching candidate for review."""
    now = utc_now()
    filters = [
        DatabaseRun.name == manifest.name,
        or_(
            Candidate.status == "available",
            and_(Candidate.status == "claimed", Candidate.claim_expires_at < now),
        ),
    ]
    if strategy is not None:
        filters.append(Candidate.strategy == strategy)
    if classes is not None:
        class_names = tuple(name.strip() for name in classes.split(",") if name.strip())
        if class_names:
            filters.append(Candidate.predicted_label.in_(class_names))

    with _immediate_session(request.app.state.session_factory) as session:
        candidate = session.scalar(
            select(Candidate)
            .join(DatabaseRun, DatabaseRun.id == Candidate.run_id)
            .where(*filters)
            .order_by(Candidate.priority, Candidate.id)
            .limit(1)
        )
        if candidate is None:
            raise HTTPException(status_code=404, detail="No matching candidate available")

        candidate.status = "claimed"
        candidate.claimed_by = reviewer
        candidate.claim_expires_at = now + _LEASE_DURATION
        session.flush()
        return _candidate_response(session, candidate)


@router.post("/candidates/{candidate_id}/claim", response_model=CandidateResponse)
def claim_candidate(
    candidate_id: int,
    reviewer: Annotated[str, Query(min_length=1)],
    request: Request,
) -> CandidateResponse:
    """Claim an available candidate, reclaim an expired lease, or renew one's own lease."""
    now = utc_now()
    with _immediate_session(request.app.state.session_factory) as session:
        candidate = session.get(Candidate, candidate_id)
        if candidate is None:
            raise HTTPException(status_code=404, detail="Candidate not found")

        if _active_claim(candidate, now) and candidate.claimed_by != reviewer:
            raise HTTPException(status_code=409, detail="Candidate is claimed by another reviewer")
        if candidate.status not in {"available", "claimed"}:
            raise HTTPException(status_code=409, detail="Candidate is not available for claiming")

        candidate.status = "claimed"
        candidate.claimed_by = reviewer
        candidate.claim_expires_at = now + _LEASE_DURATION
        session.flush()
        return _candidate_response(session, candidate)


@router.get("/candidates/{candidate_id}", response_model=CandidateResponse)
def get_candidate(candidate_id: int, request: Request) -> CandidateResponse:
    """Return one persisted candidate."""
    with request.app.state.session_factory() as session:
        candidate = session.get(Candidate, candidate_id)
        if candidate is None:
            raise HTTPException(status_code=404, detail="Candidate not found")
        return _candidate_response(session, candidate)


def _selected_label(body: AnnotationRequest) -> str | None:
    selectable = tuple(entry.name for entry in class_catalog.load_catalog() if entry.human_selectable)
    valid_names = ", ".join(selectable)
    if body.decision != "correct":
        if body.selected_label is not None:
            raise HTTPException(
                status_code=422,
                detail="selected_label is only valid when decision is 'correct'",
            )
        return None
    if body.selected_label is None:
        raise HTTPException(
            status_code=422,
            detail=f"decision 'correct' requires selected_label. Valid names: {valid_names}",
        )
    try:
        entry = class_catalog.catalog_entry(body.selected_label)
    except KeyError as error:
        raise HTTPException(
            status_code=422,
            detail=f"selected_label must be human-selectable. Valid names: {valid_names}",
        ) from error
    if not entry.human_selectable:
        raise HTTPException(
            status_code=422,
            detail=f"selected_label must be human-selectable. Valid names: {valid_names}",
        )
    return entry.name


def _annotation_response(annotation: Annotation) -> AnnotationResponse:
    return AnnotationResponse(
        id=annotation.id,
        candidate_id=annotation.candidate_id,
        revision=annotation.revision,
        reviewer=annotation.reviewer,
        decision=annotation.decision,
        selected_label=annotation.selected_label,
        note=annotation.note,
        created_at=_utc_datetime(annotation.created_at),
        blind_review=annotation.blind_review,
        imagery_provider=annotation.imagery_provider,
        imagery_item_id=annotation.item_id,
        imagery_date=annotation.date,
    )


@router.post("/candidates/{candidate_id}/annotations", response_model=AnnotationResponse)
def create_annotation(
    candidate_id: int,
    body: AnnotationRequest,
    request: Request,
) -> AnnotationResponse:
    """Persist a revision while retaining and superseding all prior review history."""
    selected_label = _selected_label(body)
    now = utc_now()
    with _immediate_session(request.app.state.session_factory) as session:
        candidate = session.get(Candidate, candidate_id)
        if candidate is None:
            raise HTTPException(status_code=404, detail="Candidate not found")
        if not _active_claim(candidate, now) or candidate.claimed_by != body.reviewer:
            raise HTTPException(
                status_code=409,
                detail="Candidate is not actively claimed by this reviewer",
            )

        revision = 1 + (
            session.scalar(
                select(func.max(Annotation.revision)).where(
                    Annotation.candidate_id == candidate.id
                )
            )
            or 0
        )
        active_annotations = session.scalars(
            select(Annotation).where(
                Annotation.candidate_id == candidate.id,
                Annotation.superseded_at.is_(None),
            )
        )
        for prior_annotation in active_annotations:
            prior_annotation.superseded_at = now

        annotation = Annotation(
            candidate_id=candidate.id,
            reviewer=body.reviewer,
            decision=body.decision,
            selected_label=selected_label,
            note=body.note,
            model_label_at_review=candidate.predicted_label,
            model_probabilities_at_review=candidate.probabilities_json,
            imagery_provider=body.imagery_provider,
            item_id=body.imagery_item_id,
            date=body.imagery_date,
            blind_review=body.blind_review,
            created_at=now,
            revision=revision,
        )
        session.add(annotation)
        candidate.status = "skipped" if body.decision == "skip" else "reviewed"
        candidate.claimed_by = None
        candidate.claim_expires_at = None
        session.flush()
        return _annotation_response(annotation)


@router.post("/annotations/{annotation_id}/undo", response_model=CandidateResponse)
def undo_annotation(
    annotation_id: int,
    body: UndoRequest,
    request: Request,
) -> CandidateResponse:
    """Supersede an active annotation and return its candidate to a fresh lease."""
    now = utc_now()
    with _immediate_session(request.app.state.session_factory) as session:
        annotation = session.get(Annotation, annotation_id)
        if annotation is None:
            raise HTTPException(status_code=404, detail="Annotation not found")
        if annotation.superseded_at is not None:
            raise HTTPException(status_code=409, detail="Annotation is already superseded")

        annotation.superseded_at = now
        candidate = session.get(Candidate, annotation.candidate_id)
        if candidate is None:  # pragma: no cover - protected by the database foreign key
            raise HTTPException(status_code=404, detail="Candidate not found")
        candidate.status = "claimed"
        candidate.claimed_by = body.reviewer
        candidate.claim_expires_at = now + _LEASE_DURATION
        session.flush()
        return _candidate_response(session, candidate)
