import type {
  CandidateResponse,
  CatalogEntryResponse,
  RunManifestResponse,
} from "../api";
import { useAppState } from "../state";

interface EvidencePanelProps {
  candidate: CandidateResponse;
  classes: CatalogEntryResponse[];
  manifest: RunManifestResponse | null;
}

function percentage(value: number): string {
  return `${Math.round(value * 100)}%`;
}

export default function EvidencePanel({
  candidate,
  classes,
  manifest,
}: EvidencePanelProps) {
  const { state, dispatch } = useAppState();
  const modelVisible = !state.blindMode || state.revealedCandidateId === candidate.id;
  const catalogByName = new Map(classes.map((entry) => [entry.name, entry]));
  const predicted = catalogByName.get(candidate.predicted_label);
  const imageryDate = state.imageryDates.find(
    (entry) => entry.item_id === state.imagerySelectedItemId,
  )?.date;
  const topProbabilities = Object.entries(candidate.probabilities)
    .sort(([, left], [, right]) => right - left)
    .slice(0, 3);

  return (
    <section className="panel evidence-panel" aria-label="Candidate evidence">
      <div className="panel-heading">
        <div>
          <span className="eyebrow">Candidate</span>
          <h2>#{candidate.id}</h2>
        </div>
        <span className="status-pill">Lease active</span>
      </div>

      <dl className="metadata-grid">
        <div>
          <dt>Run</dt>
          <dd>{candidate.run}</dd>
        </div>
        <div>
          <dt>Strategy</dt>
          <dd>{candidate.strategy.replaceAll("_", " ")}</dd>
        </div>
        <div>
          <dt>Window</dt>
          <dd>
            {manifest?.start_date ?? "—"} – {manifest?.end_date ?? "—"}
          </dd>
        </div>
        <div>
          <dt>Coordinates</dt>
          <dd>
            {candidate.longitude.toFixed(4)}, {candidate.latitude.toFixed(4)}
          </dd>
        </div>
        {state.imagerySelectedItemId ? (
          <div className="imagery-provenance">
            <dt>Imagery</dt>
            <dd>
              {state.imageryProvider === "bdc-s2"
                ? "Sentinel-2 (BDC)"
                : state.imageryProvider}{" "}
              · {imageryDate ?? "unknown date"} · item {state.imagerySelectedItemId}
            </dd>
          </div>
        ) : null}
      </dl>

      {modelVisible ? (
        <div className="model-evidence">
          <div className="prediction-summary">
            <span
              className="color-chip"
              style={{ backgroundColor: predicted?.color ?? "#6b7280" }}
              aria-hidden="true"
            />
            <div>
              <span className="eyebrow">Model prediction</span>
              <h3>{predicted?.display ?? candidate.predicted_label}</h3>
            </div>
            <strong className="confidence-value">{percentage(candidate.confidence)}</strong>
          </div>

          <div className="probabilities" aria-label="Top three probabilities">
            {topProbabilities.map(([name, probability]) => {
              const entry = catalogByName.get(name);
              return (
                <div className="probability-row" key={name}>
                  <div className="probability-label">
                    <span>{entry?.display ?? name}</span>
                    <strong>{percentage(probability)}</strong>
                  </div>
                  <div className="probability-track">
                    <div
                      className="probability-fill"
                      style={{
                        width: `${Math.max(0, Math.min(100, probability * 100))}%`,
                        backgroundColor: entry?.color ?? "#7d8590",
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          <dl className="metric-row">
            <div>
              <dt>Margin</dt>
              <dd>{candidate.margin.toFixed(3)}</dd>
            </div>
            <div>
              <dt>Entropy</dt>
              <dd>{candidate.entropy.toFixed(3)}</dd>
            </div>
            <div>
              <dt>Confidence</dt>
              <dd>{percentage(candidate.confidence)}</dd>
            </div>
          </dl>
        </div>
      ) : (
        <div className="blind-placeholder">
          <span className="eyebrow">Blind review</span>
          <p>Model evidence is hidden for this candidate.</p>
          <button
            type="button"
            className="secondary-button"
            onClick={() => dispatch({ type: "reveal-model", candidateId: candidate.id })}
          >
            Reveal model
          </button>
        </div>
      )}
    </section>
  );
}
