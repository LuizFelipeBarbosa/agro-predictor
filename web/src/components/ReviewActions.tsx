import { useCallback, useEffect, useMemo, useState } from "react";

import {
  createAnnotation,
  isApiError,
  undoAnnotation,
  type CatalogEntryResponse,
  type Decision,
} from "../api";
import { useAppState } from "../state";

interface ReviewActionsProps {
  classes: CatalogEntryResponse[];
  onAdvance: () => Promise<void>;
  onProgressChanged: () => Promise<void>;
}

const DECISIONS: Array<{ decision: Exclude<Decision, "correct">; key: string; label: string }> = [
  { decision: "confirm", key: "A", label: "Confirm" },
  { decision: "unsure", key: "U", label: "Unsure" },
  { decision: "mixed", key: "M", label: "Mixed" },
  { decision: "bad_imagery", key: "B", label: "Bad image" },
  { decision: "skip", key: "S", label: "Skip" },
];

function editableTarget(target: EventTarget | null): boolean {
  return (
    target instanceof HTMLElement &&
    (target.matches("input, textarea, select") || target.isContentEditable)
  );
}

function errorMessage(error: unknown): string {
  if (isApiError(error)) return error.detail;
  return error instanceof Error ? error.message : "The review could not be saved";
}

export default function ReviewActions({
  classes,
  onAdvance,
  onProgressChanged,
}: ReviewActionsProps) {
  const { state, dispatch } = useAppState();
  const [pendingDecision, setPendingDecision] = useState<Decision | null>(null);
  const [selectedLabel, setSelectedLabel] = useState("");
  const [note, setNote] = useState("");
  const candidate = state.currentCandidate;
  const selectableClasses = useMemo(
    () => classes.filter((entry) => entry.human_selectable),
    [classes],
  );

  useEffect(() => {
    setPendingDecision(null);
    setSelectedLabel("");
    setNote("");
  }, [candidate?.id]);

  const submitDecision = useCallback(
    async (decision: Decision) => {
      if (!candidate || state.reviewInFlight) return;
      setPendingDecision(decision);
      if (decision === "correct" && !selectedLabel) return;

      dispatch({ type: "set-review-status", inFlight: true, error: null });
      try {
        const imageryDate = state.imageryDates.find(
          (entry) => entry.item_id === state.imagerySelectedItemId,
        )?.date;
        const annotation = await createAnnotation(candidate.id, {
          reviewer: state.reviewer,
          decision,
          ...(decision === "correct" ? { selected_label: selectedLabel } : {}),
          ...(note.trim() ? { note: note.trim() } : {}),
          blind_review:
            state.blindMode && state.revealedCandidateId !== candidate.id,
          imagery_provider: state.imagerySelectedItemId ? state.imageryProvider : null,
          imagery_item_id: state.imagerySelectedItemId,
          imagery_date: imageryDate ?? null,
        });
        dispatch({
          type: "set-last-submission",
          submission: { annotation, candidate },
        });
        setPendingDecision(null);
        setSelectedLabel("");
        setNote("");
        await Promise.all([onAdvance(), onProgressChanged()]);
        dispatch({ type: "set-review-status", inFlight: false, error: null });
      } catch (error) {
        if (isApiError(error) && error.status === 409) {
          setPendingDecision(null);
          setSelectedLabel("");
          setNote("");
          await onAdvance();
          dispatch({ type: "set-review-status", inFlight: false, error: null });
          return;
        }
        dispatch({
          type: "set-review-status",
          inFlight: false,
          error: errorMessage(error),
        });
      }
    }, [
      candidate,
      dispatch,
      note,
      onAdvance,
      onProgressChanged,
      selectedLabel,
      state.blindMode,
      state.imageryDates,
      state.imageryProvider,
      state.imagerySelectedItemId,
      state.revealedCandidateId,
      state.reviewInFlight,
      state.reviewer,
    ],
  );

  const undo = useCallback(async () => {
    if (!state.lastSubmission || state.reviewInFlight) return;
    dispatch({ type: "set-review-status", inFlight: true, error: null });
    try {
      const restored = await undoAnnotation(state.lastSubmission.annotation.id, state.reviewer);
      dispatch({ type: "set-candidate", candidate: restored });
      dispatch({ type: "set-last-submission", submission: null });
      await onProgressChanged();
      dispatch({ type: "set-review-status", inFlight: false, error: null });
    } catch (error) {
      dispatch({
        type: "set-review-status",
        inFlight: false,
        error: errorMessage(error),
      });
    }
  }, [dispatch, onProgressChanged, state.lastSubmission, state.reviewInFlight, state.reviewer]);

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.repeat || editableTarget(event.target) || state.reviewInFlight) return;
      const key = event.key.toLowerCase();
      const decision = DECISIONS.find((item) => item.key.toLowerCase() === key)?.decision;
      if (decision) {
        event.preventDefault();
        void submitDecision(decision);
      } else if (key === "c") {
        event.preventDefault();
        setPendingDecision("correct");
      } else if (key === "z" && state.lastSubmission) {
        event.preventDefault();
        void undo();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [state.lastSubmission, state.reviewInFlight, submitDecision, undo]);

  if (!candidate) return null;
  const disabled = state.reviewInFlight;

  return (
    <section className="panel review-actions" aria-label="Review actions">
      <label className="note-field">
        <span>Review note</span>
        <textarea
          rows={3}
          value={note}
          placeholder="Optional context for this decision"
          onChange={(event) => setNote(event.target.value)}
          disabled={disabled}
        />
      </label>

      <div className="decision-grid">
        <button
          type="button"
          className={pendingDecision === "correct" ? "selected" : ""}
          disabled={disabled}
          onClick={() => setPendingDecision("correct")}
        >
          <kbd>C</kbd> Correct
        </button>
        {DECISIONS.map((item) => (
          <button
            type="button"
            className={pendingDecision === item.decision ? "selected" : ""}
            disabled={disabled}
            key={item.decision}
            onClick={() => void submitDecision(item.decision)}
          >
            <kbd>{item.key}</kbd> {item.label}
          </button>
        ))}
      </div>

      {pendingDecision === "correct" ? (
        <div className="correction-picker">
          <span className="picker-label">Correct class</span>
          <div className="correction-options">
            {[...new Set(selectableClasses.map((entry) => entry.group))].map((group) => (
              <fieldset key={group}>
                <legend>{group.replaceAll("_", " ")}</legend>
                {selectableClasses
                  .filter((entry) => entry.group === group)
                  .map((entry) => (
                    <label key={entry.name}>
                      <input
                        type="radio"
                        name="corrected-class"
                        value={entry.name}
                        checked={selectedLabel === entry.name}
                        disabled={disabled}
                        onChange={(event) => setSelectedLabel(event.target.value)}
                      />
                      <span
                        className="color-chip"
                        style={{ backgroundColor: entry.color }}
                        aria-hidden="true"
                      />
                      <span>{entry.display}</span>
                      <small>{entry.name}</small>
                    </label>
                  ))}
              </fieldset>
            ))}
          </div>
          <button
            type="button"
            className="primary-button"
            disabled={disabled || !selectedLabel}
            onClick={() => void submitDecision("correct")}
          >
            Submit correction
          </button>
        </div>
      ) : null}

      {state.reviewError ? (
        <div className="inline-error" role="alert">
          <span>{state.reviewError}</span>
          {pendingDecision ? (
            <button
              type="button"
              disabled={disabled || (pendingDecision === "correct" && !selectedLabel)}
              onClick={() => void submitDecision(pendingDecision)}
            >
              Retry
            </button>
          ) : null}
        </div>
      ) : null}

      <button
        type="button"
        className="undo-button"
        disabled={disabled || !state.lastSubmission}
        onClick={() => void undo()}
      >
        <kbd>Z</kbd> Undo last decision
      </button>
    </section>
  );
}
