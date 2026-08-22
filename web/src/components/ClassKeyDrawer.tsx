import { useState } from "react";

import type { CatalogEntryResponse, RunProgressResponse } from "../api";
import { useAppState } from "../state";

interface ClassKeyDrawerProps {
  classes: CatalogEntryResponse[];
  progress: RunProgressResponse | null;
}

const GROUPS = [
  ["Crops", "crop_rotation"],
  ["Managed vegetation", "managed_vegetation"],
  ["Natural cover", "natural_cover"],
  ["Water", "water"],
  ["Other", "other"],
] as const;

export default function ClassKeyDrawer({ classes, progress }: ClassKeyDrawerProps) {
  const [open, setOpen] = useState(false);
  const { state, dispatch } = useAppState();
  const visibleNames = state.visibleClassNames ?? classes.map((entry) => entry.name);
  const visibleSet = new Set(visibleNames);

  const setGroupVisibility = (group: string, visible: boolean) => {
    const namesInGroup = new Set(
      classes.filter((entry) => entry.group === group).map((entry) => entry.name),
    );
    dispatch({
      type: "set-visible-classes",
      classNames: classes
        .map((entry) => entry.name)
        .filter((name) => (namesInGroup.has(name) ? visible : visibleSet.has(name))),
    });
  };

  const toggleClass = (name: string) => {
    dispatch({
      type: "set-visible-classes",
      classNames: visibleSet.has(name)
        ? visibleNames.filter((visibleName) => visibleName !== name)
        : classes
            .map((entry) => entry.name)
            .filter((className) => visibleSet.has(className) || className === name),
    });
  };

  return (
    <>
      <button
        type="button"
        className="drawer-trigger"
        aria-expanded={open}
        onClick={() => setOpen((current) => !current)}
      >
        Key &amp; layers
      </button>
      <aside className={`class-drawer ${open ? "open" : ""}`} aria-label="Key and layers">
        <div className="drawer-heading">
          <div>
            <span className="eyebrow">Map controls</span>
            <h2>Key &amp; layers</h2>
          </div>
          <button type="button" className="icon-button" onClick={() => setOpen(false)}>
            Close
          </button>
        </div>

        <label className="slider-control">
          <span>
            Overlay opacity <strong>{Math.round(state.overlayOpacity * 100)}%</strong>
          </span>
          <input
            type="range"
            min="0"
            max="1"
            step="0.05"
            value={state.overlayOpacity}
            onChange={(event) =>
              dispatch({ type: "set-overlay-opacity", opacity: Number(event.target.value) })
            }
          />
        </label>

        <div className="layer-toggles">
          <label>
            <input
              type="checkbox"
              checked={state.classLayerVisible}
              onChange={(event) =>
                dispatch({ type: "set-class-layer-visible", visible: event.target.checked })
              }
            />
            Class overlay
          </label>
          <label>
            <input
              type="checkbox"
              checked={state.confidenceLayerVisible}
              onChange={(event) =>
                dispatch({ type: "set-confidence-visible", visible: event.target.checked })
              }
            />
            Confidence overlay
          </label>
        </div>

        <div className="visibility-heading">
          <span>Class visibility</span>
          <div className="mini-actions">
            <button
              type="button"
              onClick={() =>
                dispatch({
                  type: "set-visible-classes",
                  classNames: classes.map((entry) => entry.name),
                })
              }
            >
              All
            </button>
            <button
              type="button"
              onClick={() => dispatch({ type: "set-visible-classes", classNames: [] })}
            >
              None
            </button>
          </div>
        </div>

        <div className="class-groups">
          {GROUPS.map(([label, group]) => {
            const groupClasses = classes.filter((entry) => entry.group === group);
            if (groupClasses.length === 0) return null;
            return (
              <section className="class-group" aria-label={label} key={group}>
                <div className="class-group-heading">
                  <h3>{label}</h3>
                  <div className="mini-actions">
                    <button type="button" onClick={() => setGroupVisibility(group, true)}>
                      All
                    </button>
                    <button type="button" onClick={() => setGroupVisibility(group, false)}>
                      None
                    </button>
                  </div>
                </div>
                {groupClasses.map((entry) => {
                  const classProgress = progress?.per_predicted_class[entry.name];
                  const visible = visibleSet.has(entry.name);
                  return (
                    <div className={`class-key-row ${visible ? "visible" : "hidden"}`} key={entry.name}>
                      <label className="class-key-main">
                        <input
                          type="checkbox"
                          aria-label={`${entry.display} visibility`}
                          checked={visible}
                          onChange={() => toggleClass(entry.name)}
                        />
                        <span
                          className="color-chip"
                          style={{ backgroundColor: entry.color }}
                          aria-hidden="true"
                        />
                        <span className="class-key-name">
                          <strong>{entry.display}</strong>
                          <small>{entry.name}</small>
                        </span>
                        <span className="visibility-state">{visible ? "Visible" : "Hidden"}</span>
                        <span className="class-progress">
                          {classProgress?.reviewed ?? 0} / {classProgress?.queued ?? 0}
                        </span>
                      </label>
                      <details>
                        <summary>Description</summary>
                        <p>{entry.description}</p>
                      </details>
                    </div>
                  );
                })}
              </section>
            );
          })}
        </div>

        <label className="queue-filter-toggle">
          <input
            type="checkbox"
            aria-label="Use visible classes as queue filter"
            checked={state.useVisibleClassesFilter}
            onChange={(event) =>
              dispatch({ type: "set-use-visible-filter", enabled: event.target.checked })
            }
          />
          <span>
            <strong>Use visible classes as queue filter</strong>
            <small>Applies to the next candidate claimed.</small>
          </span>
        </label>
      </aside>
    </>
  );
}
