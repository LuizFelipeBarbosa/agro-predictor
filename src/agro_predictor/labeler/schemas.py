"""Typed request and response payloads for the web labeler API."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CatalogEntryResponse(BaseModel):
    name: str
    display: str
    color: str
    group: str
    description: str
    requires_temporal_evidence: bool
    human_selectable: bool
    aliases: list[str]


class RunSummaryResponse(BaseModel):
    name: str
    start_date: str | None
    end_date: str | None
    version: str
    class_count: int
    raster_kinds: list[str]
    has_mosaic: bool
    candidate_counts_by_status: dict[str, int]


class LegendEntryResponse(BaseModel):
    code: int
    name: str
    display: str
    color: str


class RunManifestResponse(BaseModel):
    legend: list[LegendEntryResponse]
    start_date: str | None
    end_date: str | None
    bands: list[str] | None
    version: str
    manifest_hash: str
    rasters: dict[str, list[str]]


class CandidateStatusCounts(BaseModel):
    available: int = 0
    claimed: int = 0
    reviewed: int = 0
    skipped: int = 0


class PredictedClassProgress(BaseModel):
    queued: int = 0
    reviewed: int = 0
    skipped: int = 0


class RunProgressResponse(BaseModel):
    candidate_counts_by_status: CandidateStatusCounts
    per_predicted_class: dict[str, PredictedClassProgress]
    decision_counts: dict[str, int]


class BuildCandidatesRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: Literal["uncertainty", "stratified", "high_confidence", "mixed"] = "mixed"
    count: int = Field(default=2000, ge=0)
    min_distance_m: float = Field(default=3000.0, ge=0)
    classes: list[str] | None = None
    seed: int = 42


class BuildCandidatesResponse(BaseModel):
    run_name: str
    inserted: int
    skipped_existing: int
    per_class: dict[str, int]
    per_strategy: dict[str, int]


BuildJobState = Literal["queued", "running", "done", "error"]


class BuildJobAcceptedResponse(BaseModel):
    job_id: str
    run_name: str
    state: BuildJobState


class BuildJobResponse(BaseModel):
    job_id: str
    run_name: str
    state: BuildJobState
    result: BuildCandidatesResponse | None
    error: str | None


class ExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    created_by: str = Field(min_length=1)


class ExportResultResponse(BaseModel):
    export_id: int
    training_path: str
    holdout_path: str
    train_count: int
    holdout_count: int
    skipped_not_eligible: int
    per_class: dict[str, int]


class ExportRecordResponse(BaseModel):
    id: int
    run: str
    annotation_hash: str
    training_path: str
    holdout_path: str
    created_at: datetime
    created_by: str


class CandidateResponse(BaseModel):
    id: int
    run: str
    longitude: float
    latitude: float
    footprint: dict
    predicted_label: str
    probabilities: dict[str, float]
    confidence: float
    margin: float
    entropy: float
    source_tile: str
    row_idx: int
    col_idx: int
    strategy: str
    priority: float
    status: str
    claimed_by: str | None
    claim_expires_at: datetime | None


Decision = Literal["confirm", "correct", "unsure", "mixed", "bad_imagery", "skip"]


class AnnotationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer: str = Field(min_length=1)
    decision: Decision
    selected_label: str | None = None
    note: str | None = None
    blind_review: bool = False
    imagery_provider: str | None = None
    imagery_item_id: str | None = None
    imagery_date: str | None = None


class AnnotationResponse(BaseModel):
    id: int
    candidate_id: int
    revision: int
    reviewer: str
    decision: Decision
    selected_label: str | None
    note: str | None
    created_at: datetime
    blind_review: bool
    imagery_provider: str | None
    imagery_item_id: str | None
    imagery_date: str | None


class UndoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer: str = Field(min_length=1)


class PointResponse(BaseModel):
    predicted_label: str
    class_code: int
    probabilities: dict[str, float]
    confidence: float


class ImageryDateResponse(BaseModel):
    item_id: str
    date: str
    cloud_cover: float | None


class ImageryDatesResponse(BaseModel):
    provider: str
    dates: list[ImageryDateResponse]
    warning: str | None


class TileJSONResponse(BaseModel):
    tilejson: str
    tiles: list[str]
    bounds: list[float]
    minzoom: int
    maxzoom: int
