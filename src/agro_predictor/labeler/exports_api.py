"""API routes for annotation exports and their audit records."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select

from agro_predictor import runs
from agro_predictor.labeler import exports
from agro_predictor.labeler.models import Export
from agro_predictor.labeler.models import Run as DatabaseRun
from agro_predictor.labeler.runs_api import resolve_run
from agro_predictor.labeler.schemas import (
    ExportRecordResponse,
    ExportRequest,
    ExportResultResponse,
)

router = APIRouter()


@router.post("/runs/{run}/exports", response_model=ExportResultResponse)
def create_export(
    body: ExportRequest,
    request: Request,
    manifest: Annotated[runs.RunManifest, Depends(resolve_run)],
) -> ExportResultResponse:
    """Export the latest eligible annotations for one completed run."""
    try:
        result = exports.export_run(
            manifest.name,
            body.created_by,
            session_factory=request.app.state.session_factory,
            output_root=request.app.state.output_root,
            labels_dir=request.app.state.labels_dir,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return ExportResultResponse(
        export_id=result.export_id,
        training_path=str(result.training_path),
        holdout_path=str(result.holdout_path),
        train_count=result.train_count,
        holdout_count=result.holdout_count,
        skipped_not_eligible=result.skipped_not_eligible,
        per_class=result.per_class,
    )


@router.get("/exports/{export_id}", response_model=ExportRecordResponse)
def get_export(export_id: int, request: Request) -> ExportRecordResponse:
    """Return one stored export audit record."""
    with request.app.state.session_factory() as session:
        row = session.execute(
            select(Export, DatabaseRun.name)
            .join(DatabaseRun, DatabaseRun.id == Export.run_id)
            .where(Export.id == export_id)
        ).first()
        if row is None:
            raise HTTPException(status_code=404, detail="Export not found")
        export, run_name = row
        return ExportRecordResponse(
            id=export.id,
            run=run_name,
            annotation_hash=export.annotation_hash,
            training_path=export.training_path,
            holdout_path=export.holdout_path,
            created_at=export.created_at,
            created_by=export.created_by,
        )
