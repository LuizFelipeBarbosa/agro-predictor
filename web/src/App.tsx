import { useCallback, useEffect, useMemo, useState } from "react";

import {
  getClasses,
  getImageryDates,
  getImageryTilejson,
  getNextCandidate,
  getRunManifest,
  getRunProgress,
  getRuns,
  isApiError,
  type CatalogEntryResponse,
  type RunManifestResponse,
  type RunProgressResponse,
  type RunSummaryResponse,
} from "./api";
import ClassKeyDrawer from "./components/ClassKeyDrawer";
import EvidencePanel from "./components/EvidencePanel";
import Progress from "./components/Progress";
import ReviewActions from "./components/ReviewActions";
import Timeline from "./components/Timeline";
import LabelMap from "./map/LabelMap";
import { queueSelection, type QueueMode, useAppState } from "./state";

const QUEUE_MODES: Array<{ value: QueueMode; label: string }> = [
  { value: "uncertainty", label: "Uncertain" },
  { value: "stratified", label: "Stratified audit" },
  { value: "high_confidence", label: "High-confidence audit" },
  { value: "mixed", label: "Mixed" },
  { value: "specific-class", label: "Specific class" },
];

function messageFrom(error: unknown): string {
  if (isApiError(error)) return error.detail;
  return error instanceof Error ? error.message : "Request failed";
}

function QueueDrained({
  progress,
  classes,
}: {
  progress: RunProgressResponse | null;
  classes: CatalogEntryResponse[];
}) {
  return (
    <section className="panel queue-drained">
      <span className="eyebrow">Current filter</span>
      <h2>Queue drained</h2>
      <p>No available candidate matches this run and filter.</p>
      <div className="drained-summary">
        {classes.map((entry) => {
          const counts = progress?.per_predicted_class[entry.name];
          return (
            <div key={entry.name}>
              <span
                className="color-chip"
                style={{ backgroundColor: entry.color }}
                aria-hidden="true"
              />
              <span>{entry.display}</span>
              <strong>
                {counts?.reviewed ?? 0} reviewed · {counts?.skipped ?? 0} skipped ·{" "}
                {counts?.queued ?? 0} queued
              </strong>
            </div>
          );
        })}
      </div>
    </section>
  );
}

export default function App() {
  const { state, dispatch } = useAppState();
  const [runs, setRuns] = useState<RunSummaryResponse[]>([]);
  const [classes, setClasses] = useState<CatalogEntryResponse[]>([]);
  const [manifest, setManifest] = useState<RunManifestResponse | null>(null);
  const [progress, setProgress] = useState<RunProgressResponse | null>(null);
  const [initialLoading, setInitialLoading] = useState(true);
  const [queueLoading, setQueueLoading] = useState(false);
  const [queueDrained, setQueueDrained] = useState(false);
  const [pageError, setPageError] = useState<string | null>(null);
  const [queueError, setQueueError] = useState<string | null>(null);
  const [reviewerDraft, setReviewerDraft] = useState(state.reviewer);
  const [imageryTilesUrl, setImageryTilesUrl] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    void Promise.all([getRuns(), getClasses()])
      .then(([loadedRuns, loadedClasses]) => {
        if (!active) return;
        setRuns(loadedRuns);
        setClasses(loadedClasses);
        dispatch({
          type: "set-visible-classes",
          classNames: loadedClasses.map((entry) => entry.name),
        });
        const selectable = loadedClasses.find((entry) => entry.human_selectable);
        if (selectable && !state.selectedClassFilter) {
          dispatch({ type: "set-class-filter", className: selectable.name });
        }
        if (loadedRuns.length > 0) {
          const selectedRun = loadedRuns.some((run) => run.name === state.currentRun)
            ? state.currentRun
            : loadedRuns[0].name;
          if (selectedRun !== state.currentRun) dispatch({ type: "set-run", run: selectedRun });
        }
      })
      .catch((error) => {
        if (active) setPageError(messageFrom(error));
      })
      .finally(() => {
        if (active) setInitialLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const refreshProgress = useCallback(async () => {
    if (!state.currentRun) return;
    try {
      setProgress(await getRunProgress(state.currentRun));
    } catch (error) {
      setQueueError(messageFrom(error));
    }
  }, [state.currentRun]);

  useEffect(() => {
    if (!state.currentRun) return;
    let active = true;
    setManifest(null);
    void Promise.all([getRunManifest(state.currentRun), getRunProgress(state.currentRun)])
      .then(([loadedManifest, loadedProgress]) => {
        if (!active) return;
        setManifest(loadedManifest);
        setProgress(loadedProgress);
      })
      .catch((error) => {
        if (active) setQueueError(messageFrom(error));
      });
    return () => {
      active = false;
    };
  }, [state.currentRun]);

  const selection = queueSelection(state);
  const selectionKey = `${selection.strategy ?? ""}|${selection.classes?.join(",") ?? ""}`;
  const loadNextCandidate = useCallback(async () => {
    if (!state.currentRun || !state.reviewer.trim()) return;
    if (selection.classes && selection.classes.length === 0) {
      dispatch({ type: "set-candidate", candidate: null });
      setQueueDrained(true);
      setQueueError(null);
      return;
    }
    setQueueLoading(true);
    setQueueDrained(false);
    setQueueError(null);
    try {
      const candidate = await getNextCandidate({
        run: state.currentRun,
        reviewer: state.reviewer.trim(),
        ...selection,
      });
      dispatch({ type: "set-candidate", candidate });
    } catch (error) {
      dispatch({ type: "set-candidate", candidate: null });
      if (isApiError(error) && error.status === 404) {
        setQueueDrained(true);
      } else {
        setQueueError(messageFrom(error));
      }
    } finally {
      setQueueLoading(false);
    }
  }, [dispatch, selectionKey, state.currentRun, state.reviewer]);

  useEffect(() => {
    void loadNextCandidate();
  }, [loadNextCandidate]);

  useEffect(() => {
    const candidate = state.currentCandidate;
    if (!candidate) return;
    let active = true;
    dispatch({ type: "set-imagery-loading", loading: true });
    void getImageryDates(candidate.id)
      .then((result) => {
        if (!active) return;
        dispatch({
          type: "set-imagery-dates",
          provider: result.provider,
          dates: result.dates,
          warning: result.warning,
        });
      })
      .catch((error) => {
        if (!active) return;
        dispatch({
          type: "set-imagery-dates",
          provider: "bdc-s2",
          dates: [],
          warning: messageFrom(error),
        });
      })
      .finally(() => {
        if (active) dispatch({ type: "set-imagery-loading", loading: false });
      });
    return () => {
      active = false;
    };
  }, [state.currentCandidate?.id]);

  useEffect(() => {
    const itemId = state.imagerySelectedItemId;
    setImageryTilesUrl(null);
    if (!itemId) return;
    let active = true;
    void getImageryTilejson(state.imageryProvider, itemId)
      .then((tilejson) => {
        if (active) setImageryTilesUrl(tilejson.tiles[0] ?? null);
      })
      .catch(() => {
        if (active) setImageryTilesUrl(null);
      });
    return () => {
      active = false;
    };
  }, [state.imageryProvider, state.imagerySelectedItemId]);

  const visibleClassNames = useMemo(
    () => state.visibleClassNames ?? classes.map((entry) => entry.name),
    [classes, state.visibleClassNames],
  );
  const selectableClasses = classes.filter((entry) => entry.human_selectable);

  const commitReviewer = () => {
    const reviewer = reviewerDraft.trim() || "reviewer";
    setReviewerDraft(reviewer);
    if (reviewer !== state.reviewer) dispatch({ type: "set-reviewer", reviewer });
  };

  if (initialLoading) {
    return <main className="centered-state">Loading review workspace…</main>;
  }

  if (pageError) {
    return (
      <main className="centered-state error-state">
        <h1>Could not load the labeler</h1>
        <p>{pageError}</p>
      </main>
    );
  }

  if (runs.length === 0) {
    return (
      <main className="centered-state">
        <h1>No runs found</h1>
        <p>
          Build a run&apos;s candidate queue first with{" "}
          <code>agro-predictor labeler build-candidates</code>.
        </p>
      </main>
    );
  }

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="product-mark">
          <span className="product-dot" />
          <div>
            <strong>Agro Predictor</strong>
            <span>Candidate review</span>
          </div>
        </div>

        <label className="top-control run-control">
          <span>Run</span>
          <select
            value={state.currentRun}
            onChange={(event) => dispatch({ type: "set-run", run: event.target.value })}
          >
            {runs.map((run) => (
              <option value={run.name} key={run.name}>
                {run.name}
              </option>
            ))}
          </select>
        </label>

        <label className="top-control queue-control">
          <span>Queue</span>
          <select
            value={state.queueMode}
            onChange={(event) =>
              dispatch({ type: "set-queue-mode", mode: event.target.value as QueueMode })
            }
          >
            {QUEUE_MODES.map((mode) => (
              <option value={mode.value} key={mode.value}>
                {mode.label}
              </option>
            ))}
          </select>
        </label>

        {state.queueMode === "specific-class" ? (
          <label className="top-control class-filter-control">
            <span>Class</span>
            <select
              value={state.selectedClassFilter}
              onChange={(event) =>
                dispatch({ type: "set-class-filter", className: event.target.value })
              }
            >
              {selectableClasses.map((entry) => (
                <option value={entry.name} key={entry.name}>
                  {entry.display}
                </option>
              ))}
            </select>
          </label>
        ) : null}

        <label className="top-control reviewer-control">
          <span>Reviewer</span>
          <input
            value={reviewerDraft}
            onChange={(event) => setReviewerDraft(event.target.value)}
            onBlur={commitReviewer}
            onKeyDown={(event) => {
              if (event.key === "Enter") event.currentTarget.blur();
            }}
          />
        </label>

        <label className="blind-toggle">
          <input
            type="checkbox"
            checked={state.blindMode}
            onChange={(event) =>
              dispatch({ type: "set-blind-mode", enabled: event.target.checked })
            }
          />
          Blind review
        </label>
        <Progress progress={progress} />
      </header>

      <main className="workspace">
        <section className="map-stage">
          <LabelMap
            run={state.currentRun}
            candidate={state.currentCandidate}
            classes={classes}
            visibleClassNames={visibleClassNames}
            classLayerVisible={state.classLayerVisible}
            confidenceLayerVisible={state.confidenceLayerVisible}
            opacity={state.overlayOpacity}
            imageryTilesUrl={imageryTilesUrl}
          />
          <Timeline />
          <ClassKeyDrawer classes={classes} progress={progress} />
        </section>

        <aside className="review-sidebar">
          {state.currentCandidate ? (
            <>
              <EvidencePanel candidate={state.currentCandidate} classes={classes} manifest={manifest} />
              <ReviewActions
                classes={classes}
                onAdvance={loadNextCandidate}
                onProgressChanged={refreshProgress}
              />
            </>
          ) : queueLoading ? (
            <section className="panel sidebar-state">Claiming next candidate…</section>
          ) : queueDrained ? (
            <QueueDrained progress={progress} classes={classes} />
          ) : queueError ? (
            <section className="panel sidebar-state error-state" role="alert">
              <h2>Could not load a candidate</h2>
              <p>{queueError}</p>
              <button type="button" onClick={() => void loadNextCandidate()}>
                Try again
              </button>
            </section>
          ) : (
            <section className="panel sidebar-state">Select a run to begin.</section>
          )}
        </aside>
      </main>

      <footer className="shortcut-footer">
        A accept · C correct · U unsure · M mixed · B bad image · S skip · Z undo
      </footer>
    </div>
  );
}
