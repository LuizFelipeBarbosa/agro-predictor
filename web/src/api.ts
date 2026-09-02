export type Decision =
  | "confirm"
  | "correct"
  | "unsure"
  | "mixed"
  | "bad_imagery"
  | "skip";

export interface CatalogEntryResponse {
  name: string;
  display: string;
  color: string;
  group: string;
  description: string;
  requires_temporal_evidence: boolean;
  human_selectable: boolean;
  aliases: string[];
}

export interface RunSummaryResponse {
  name: string;
  start_date: string | null;
  end_date: string | null;
  version: string;
  class_count: number;
  raster_kinds: string[];
  has_mosaic: boolean;
  candidate_counts_by_status: Partial<Record<CandidateStatus, number>>;
}

export interface LegendEntryResponse {
  code: number;
  name: string;
  display: string;
  color: string;
}

export interface RunManifestResponse {
  legend: LegendEntryResponse[];
  start_date: string | null;
  end_date: string | null;
  bands: string[] | null;
  version: string;
  manifest_hash: string;
  rasters: Record<string, string[]>;
}

export type CandidateStatus = "available" | "claimed" | "reviewed" | "skipped";

export interface CandidateStatusCounts {
  available: number;
  claimed: number;
  reviewed: number;
  skipped: number;
}

export interface PredictedClassProgress {
  queued: number;
  reviewed: number;
  skipped: number;
}

export interface RunProgressResponse {
  candidate_counts_by_status: CandidateStatusCounts;
  per_predicted_class: Record<string, PredictedClassProgress>;
  decision_counts: Record<string, number>;
}

export interface BuildCandidatesRequest {
  strategy: "uncertainty" | "stratified" | "high_confidence" | "mixed";
  count: number;
  min_distance_m: number;
  classes: string[] | null;
  seed: number;
}

export interface BuildCandidatesResponse {
  run_name: string;
  inserted: number;
  skipped_existing: number;
  per_class: Record<string, number>;
  per_strategy: Record<string, number>;
}

export interface BuildJobResponse {
  job_id: string;
  run_name: string;
  state: "queued" | "running" | "done" | "error";
  result: BuildCandidatesResponse | null;
  error: string | null;
}

export type Position = [number, number, ...number[]];

export type FootprintGeometry =
  | { type: "Polygon"; coordinates: Position[][] }
  | { type: "MultiPolygon"; coordinates: Position[][][] };

export interface CandidateResponse {
  id: number;
  run: string;
  longitude: number;
  latitude: number;
  footprint: FootprintGeometry;
  predicted_label: string;
  probabilities: Record<string, number>;
  confidence: number;
  margin: number;
  entropy: number;
  source_tile: string;
  row_idx: number;
  col_idx: number;
  strategy: string;
  priority: number;
  status: string;
  claimed_by: string | null;
  claim_expires_at: string | null;
}

export interface AnnotationRequest {
  reviewer: string;
  decision: Decision;
  selected_label?: string;
  note?: string;
  blind_review: boolean;
  imagery_provider?: string | null;
  imagery_item_id?: string | null;
  imagery_date?: string | null;
}

export interface AnnotationResponse {
  id: number;
  candidate_id: number;
  revision: number;
  reviewer: string;
  decision: Decision;
  selected_label: string | null;
  note: string | null;
  created_at: string;
  blind_review: boolean;
  imagery_provider: string | null;
  imagery_item_id: string | null;
  imagery_date: string | null;
}

export interface PointResponse {
  predicted_label: string;
  class_code: number;
  probabilities: Record<string, number>;
  confidence: number;
}

export interface ImageryDateEntry {
  item_id: string;
  date: string;
  cloud_cover: number | null;
}

export interface ImageryDatesResponse {
  provider: string;
  dates: ImageryDateEntry[];
  warning: string | null;
}

export interface TileJSONResponse {
  tilejson: string;
  tiles: string[];
  bounds: number[];
  minzoom: number;
  maxzoom: number;
}

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch (error) {
    const detail = error instanceof Error ? error.message : "Network request failed";
    throw new ApiError(0, detail);
  }

  const text = await response.text();
  let body: unknown;
  try {
    body = text ? JSON.parse(text) : undefined;
  } catch {
    body = text;
  }

  if (!response.ok) {
    const detail =
      typeof body === "object" && body !== null && "detail" in body
        ? String(body.detail)
        : `Request failed with status ${response.status}`;
    throw new ApiError(response.status, detail);
  }
  return body as T;
}

function jsonRequest<T>(path: string, method: "POST", body: unknown): Promise<T> {
  return request<T>(path, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export function isApiError(error: unknown): error is ApiError {
  return (
    error instanceof ApiError ||
    (typeof error === "object" &&
      error !== null &&
      typeof (error as { status?: unknown }).status === "number" &&
      typeof (error as { detail?: unknown }).detail === "string")
  );
}

export const getClasses = () => request<CatalogEntryResponse[]>("/api/classes");
export const getRuns = () => request<RunSummaryResponse[]>("/api/runs");
export const getRunManifest = (run: string) =>
  request<RunManifestResponse>(`/api/runs/${encodeURIComponent(run)}/manifest`);
export const getRunProgress = (run: string) =>
  request<RunProgressResponse>(`/api/runs/${encodeURIComponent(run)}/progress`);
export const startCandidateBuild = (run: string, body: BuildCandidatesRequest) =>
  jsonRequest<BuildJobResponse>(
    `/api/runs/${encodeURIComponent(run)}/candidates/build`,
    "POST",
    body,
  );
export const getCandidateBuild = (run: string, jobId: string) =>
  request<BuildJobResponse>(
    `/api/runs/${encodeURIComponent(run)}/candidates/build/${encodeURIComponent(jobId)}`,
  );

export interface NextCandidateOptions {
  run: string;
  reviewer: string;
  strategy?: string;
  classes?: string[];
}

export function getNextCandidate(options: NextCandidateOptions) {
  const query = new URLSearchParams({ run: options.run, reviewer: options.reviewer });
  if (options.strategy) query.set("strategy", options.strategy);
  if (options.classes) query.set("classes", options.classes.join(","));
  return request<CandidateResponse>(`/api/queue/next?${query}`);
}

export const getCandidate = (id: number) =>
  request<CandidateResponse>(`/api/candidates/${id}`);
export const claimCandidate = (id: number, reviewer: string) =>
  jsonRequest<CandidateResponse>(
    `/api/candidates/${id}/claim?${new URLSearchParams({ reviewer })}`,
    "POST",
    undefined,
  );
export const createAnnotation = (id: number, body: AnnotationRequest) =>
  jsonRequest<AnnotationResponse>(`/api/candidates/${id}/annotations`, "POST", body);
export const undoAnnotation = (id: number, reviewer: string) =>
  jsonRequest<CandidateResponse>(`/api/annotations/${id}/undo`, "POST", { reviewer });
export const getPoint = (run: string, longitude: number, latitude: number) => {
  const query = new URLSearchParams({ lon: String(longitude), lat: String(latitude) });
  return request<PointResponse>(`/api/runs/${encodeURIComponent(run)}/point?${query}`);
};

export function getImageryDates(candidateId: number, provider?: string) {
  const query = provider
    ? `?${new URLSearchParams({ provider }).toString()}`
    : "";
  return request<ImageryDatesResponse>(
    `/api/candidates/${candidateId}/imagery-dates${query}`,
  );
}

export const getImageryTilejson = (provider: string, itemId: string) =>
  request<TileJSONResponse>(
    `/api/imagery/${encodeURIComponent(provider)}/${encodeURIComponent(itemId)}/tilejson`,
  );
