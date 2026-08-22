import { useMemo } from "react";

import { useAppState } from "../state";

const DATE_FORMATTER = new Intl.DateTimeFormat("en-US", {
  month: "short",
  day: "numeric",
  timeZone: "UTC",
});

export default function Timeline() {
  const { state, dispatch } = useAppState();
  const dates = useMemo(
    () => [...state.imageryDates].sort((left, right) => left.date.localeCompare(right.date)),
    [state.imageryDates],
  );
  const selectedIndex = dates.findIndex(
    (entry) => entry.item_id === state.imagerySelectedItemId,
  );

  if (state.imageryLoading) {
    return (
      <div className="imagery-timeline timeline-status" role="status">
        Loading high-res imagery…
      </div>
    );
  }

  if (dates.length === 0) {
    return (
      <div className="imagery-timeline timeline-status">
        <span>No high-res imagery available — using base map</span>
        {state.imageryWarning ? <small>{state.imageryWarning}</small> : null}
      </div>
    );
  }

  const selectOffset = (offset: number) => {
    const target = dates[selectedIndex + offset];
    if (target) dispatch({ type: "select-imagery-date", itemId: target.item_id });
  };

  return (
    <div className="imagery-timeline" aria-label="Sentinel-2 imagery timeline">
      <button
        type="button"
        className="timeline-step"
        aria-label="Previous imagery date"
        disabled={dates.length <= 1 || selectedIndex <= 0}
        onClick={() => selectOffset(-1)}
      >
        ◀
      </button>
      <div className="timeline-dates">
        {dates.map((entry) => {
          const selected = entry.item_id === state.imagerySelectedItemId;
          return (
            <button
              type="button"
              className={`timeline-date${selected ? " selected" : ""}`}
              aria-pressed={selected}
              key={entry.item_id}
              onClick={() =>
                dispatch({ type: "select-imagery-date", itemId: entry.item_id })
              }
            >
              <strong>{DATE_FORMATTER.format(new Date(`${entry.date}T00:00:00Z`))}</strong>
              {entry.cloud_cover === null ? null : (
                <small>{Math.round(entry.cloud_cover)}% cloud</small>
              )}
            </button>
          );
        })}
      </div>
      <button
        type="button"
        className="timeline-step"
        aria-label="Next imagery date"
        disabled={dates.length <= 1 || selectedIndex < 0 || selectedIndex >= dates.length - 1}
        onClick={() => selectOffset(1)}
      >
        ▶
      </button>
    </div>
  );
}
