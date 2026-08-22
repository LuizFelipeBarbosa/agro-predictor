import type {
  AnnotationResponse,
  CandidateResponse,
  CatalogEntryResponse,
  ImageryDateEntry,
  RunManifestResponse,
  RunProgressResponse,
  RunSummaryResponse,
} from "../api";

export const imageryDates: ImageryDateEntry[] = [
  { item_id: "s2-september", date: "2025-09-14", cloud_cover: 12 },
  { item_id: "s2-january", date: "2026-01-05", cloud_cover: 4.2 },
  { item_id: "s2-august", date: "2026-08-10", cloud_cover: null },
];

export const classes: CatalogEntryResponse[] = [
  {
    name: "Soybean",
    display: "Soybean",
    color: "#fe9929",
    group: "crop_rotation",
    description: "A soybean-dominant crop rotation.",
    requires_temporal_evidence: true,
    human_selectable: true,
    aliases: [],
  },
  {
    name: "Sugarcane",
    display: "Sugarcane",
    color: "#dd3497",
    group: "crop_rotation",
    description: "Managed sugarcane fields.",
    requires_temporal_evidence: true,
    human_selectable: true,
    aliases: [],
  },
  {
    name: "Forest",
    display: "Forest",
    color: "#00441b",
    group: "natural_cover",
    description: "Closed-canopy natural forest.",
    requires_temporal_evidence: false,
    human_selectable: true,
    aliases: [],
  },
  {
    name: "Water",
    display: "Water",
    color: "#225ea8",
    group: "water",
    description: "Persistent water bodies.",
    requires_temporal_evidence: false,
    human_selectable: true,
    aliases: [],
  },
];

export function candidate(overrides: Partial<CandidateResponse> = {}): CandidateResponse {
  return {
    id: 41,
    run: "test-run",
    longitude: -47.8823,
    latitude: -15.7942,
    footprint: {
      type: "Polygon",
      coordinates: [
        [
          [-47.89, -15.8],
          [-47.87, -15.8],
          [-47.87, -15.78],
          [-47.89, -15.78],
          [-47.89, -15.8],
        ],
      ],
    },
    predicted_label: "Forest",
    probabilities: { Forest: 0.82, Soybean: 0.12, Water: 0.06 },
    confidence: 0.82,
    margin: 0.7,
    entropy: 0.49,
    source_tile: "013010",
    row_idx: 2,
    col_idx: 3,
    strategy: "uncertainty",
    priority: 0.1,
    status: "claimed",
    claimed_by: "alice",
    claim_expires_at: "2026-08-22T12:15:00Z",
    ...overrides,
  };
}

export function annotation(
  overrides: Partial<AnnotationResponse> = {},
): AnnotationResponse {
  return {
    id: 901,
    candidate_id: 41,
    revision: 1,
    reviewer: "alice",
    decision: "confirm",
    selected_label: null,
    note: null,
    created_at: "2026-08-22T12:00:00Z",
    blind_review: false,
    imagery_provider: null,
    imagery_item_id: null,
    imagery_date: null,
    ...overrides,
  };
}

export const manifest: RunManifestResponse = {
  legend: classes.map((entry, index) => ({
    code: index + 1,
    name: entry.name,
    display: entry.display,
    color: entry.color,
  })),
  start_date: "2025-09-14",
  end_date: "2026-08-10",
  bands: ["NDVI"],
  version: "v1",
  manifest_hash: "test-hash",
  rasters: { class: ["013010"], bayes: ["013010"] },
};

export const progress: RunProgressResponse = {
  candidate_counts_by_status: { available: 3, claimed: 1, reviewed: 5, skipped: 1 },
  per_predicted_class: {
    Soybean: { queued: 2, reviewed: 2, skipped: 0 },
    Sugarcane: { queued: 1, reviewed: 1, skipped: 1 },
    Forest: { queued: 1, reviewed: 2, skipped: 0 },
    Water: { queued: 0, reviewed: 0, skipped: 0 },
  },
  decision_counts: { confirm: 4, correct: 1 },
};

export const runs: RunSummaryResponse[] = [
  {
    name: "test-run",
    start_date: manifest.start_date,
    end_date: manifest.end_date,
    version: "v1",
    class_count: classes.length,
    raster_kinds: ["bayes", "class"],
    has_mosaic: true,
    candidate_counts_by_status: progress.candidate_counts_by_status,
  },
];
