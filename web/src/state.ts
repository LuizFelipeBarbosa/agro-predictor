import {
  createContext,
  createElement,
  type Dispatch,
  type PropsWithChildren,
  useContext,
  useEffect,
  useMemo,
  useReducer,
} from "react";

import type { AnnotationResponse, CandidateResponse, ImageryDateEntry } from "./api";

export type QueueMode =
  | "uncertainty"
  | "stratified"
  | "high_confidence"
  | "mixed"
  | "specific-class";

export interface LastSubmission {
  annotation: AnnotationResponse;
  candidate: CandidateResponse;
}

export interface AppState {
  currentRun: string;
  reviewer: string;
  queueMode: QueueMode;
  selectedClassFilter: string;
  blindMode: boolean;
  revealedCandidateId: number | null;
  currentCandidate: CandidateResponse | null;
  lastSubmission: LastSubmission | null;
  reviewInFlight: boolean;
  reviewError: string | null;
  overlayOpacity: number;
  classLayerVisible: boolean;
  confidenceLayerVisible: boolean;
  visibleClassNames: string[] | null;
  useVisibleClassesFilter: boolean;
  imageryProvider: string;
  imageryDates: ImageryDateEntry[];
  imagerySelectedItemId: string | null;
  imageryLoading: boolean;
  imageryWarning: string | null;
}

export type AppAction =
  | { type: "set-run"; run: string }
  | { type: "set-reviewer"; reviewer: string }
  | { type: "set-queue-mode"; mode: QueueMode }
  | { type: "set-class-filter"; className: string }
  | { type: "set-blind-mode"; enabled: boolean }
  | { type: "reveal-model"; candidateId: number }
  | { type: "set-candidate"; candidate: CandidateResponse | null }
  | { type: "set-last-submission"; submission: LastSubmission | null }
  | { type: "set-review-status"; inFlight: boolean; error?: string | null }
  | { type: "set-overlay-opacity"; opacity: number }
  | { type: "set-class-layer-visible"; visible: boolean }
  | { type: "set-confidence-visible"; visible: boolean }
  | { type: "set-visible-classes"; classNames: string[] }
  | { type: "set-use-visible-filter"; enabled: boolean }
  | { type: "set-imagery-loading"; loading: boolean }
  | {
      type: "set-imagery-dates";
      provider: string;
      dates: ImageryDateEntry[];
      warning: string | null;
    }
  | { type: "select-imagery-date"; itemId: string | null };

const REVIEWER_STORAGE_KEY = "agro-labeler.reviewer";
const DEFAULT_IMAGERY_PROVIDER = "bdc-s2";

function defaultImageryItemId(dates: ImageryDateEntry[]): string | null {
  if (dates.length === 0) return null;
  const first = Date.parse(`${dates[0].date}T00:00:00Z`);
  const last = Date.parse(`${dates[dates.length - 1].date}T00:00:00Z`);
  const midpoint = (first + last) / 2;
  return dates.reduce((closest, entry) => {
    const closestDistance = Math.abs(
      Date.parse(`${closest.date}T00:00:00Z`) - midpoint,
    );
    const entryDistance = Math.abs(Date.parse(`${entry.date}T00:00:00Z`) - midpoint);
    return entryDistance < closestDistance ? entry : closest;
  }).item_id;
}

function storedReviewer(): string {
  try {
    return localStorage.getItem(REVIEWER_STORAGE_KEY)?.trim() || "reviewer";
  } catch {
    return "reviewer";
  }
}

export function createInitialState(overrides: Partial<AppState> = {}): AppState {
  return {
    currentRun: "",
    reviewer: storedReviewer(),
    queueMode: "mixed",
    selectedClassFilter: "",
    blindMode: false,
    revealedCandidateId: null,
    currentCandidate: null,
    lastSubmission: null,
    reviewInFlight: false,
    reviewError: null,
    overlayOpacity: 0.6,
    classLayerVisible: true,
    confidenceLayerVisible: false,
    visibleClassNames: null,
    useVisibleClassesFilter: false,
    imageryProvider: DEFAULT_IMAGERY_PROVIDER,
    imageryDates: [],
    imagerySelectedItemId: null,
    imageryLoading: false,
    imageryWarning: null,
    ...overrides,
  };
}

export function appReducer(state: AppState, action: AppAction): AppState {
  switch (action.type) {
    case "set-run":
      return {
        ...state,
        currentRun: action.run,
        currentCandidate: null,
        revealedCandidateId: null,
        lastSubmission: null,
        reviewError: null,
        imageryProvider: DEFAULT_IMAGERY_PROVIDER,
        imageryDates: [],
        imagerySelectedItemId: null,
        imageryLoading: false,
        imageryWarning: null,
      };
    case "set-reviewer":
      return { ...state, reviewer: action.reviewer };
    case "set-queue-mode":
      return { ...state, queueMode: action.mode };
    case "set-class-filter":
      return { ...state, selectedClassFilter: action.className };
    case "set-blind-mode":
      return { ...state, blindMode: action.enabled };
    case "reveal-model":
      return { ...state, revealedCandidateId: action.candidateId };
    case "set-candidate":
      return {
        ...state,
        currentCandidate: action.candidate,
        revealedCandidateId: null,
        reviewError: null,
        imageryProvider: DEFAULT_IMAGERY_PROVIDER,
        imageryDates: [],
        imagerySelectedItemId: null,
        imageryLoading: false,
        imageryWarning: null,
      };
    case "set-last-submission":
      return { ...state, lastSubmission: action.submission };
    case "set-review-status":
      return {
        ...state,
        reviewInFlight: action.inFlight,
        reviewError: action.error === undefined ? state.reviewError : action.error,
      };
    case "set-overlay-opacity":
      return { ...state, overlayOpacity: action.opacity };
    case "set-class-layer-visible":
      return { ...state, classLayerVisible: action.visible };
    case "set-confidence-visible":
      return { ...state, confidenceLayerVisible: action.visible };
    case "set-visible-classes":
      return { ...state, visibleClassNames: action.classNames };
    case "set-use-visible-filter":
      return { ...state, useVisibleClassesFilter: action.enabled };
    case "set-imagery-loading":
      return { ...state, imageryLoading: action.loading };
    case "set-imagery-dates":
      return {
        ...state,
        imageryProvider: action.provider,
        imageryDates: action.dates,
        imagerySelectedItemId: defaultImageryItemId(action.dates),
        imageryWarning: action.warning,
      };
    case "select-imagery-date":
      return { ...state, imagerySelectedItemId: action.itemId };
  }
}

interface AppContextValue {
  state: AppState;
  dispatch: Dispatch<AppAction>;
}

const AppContext = createContext<AppContextValue | null>(null);

interface StateProviderProps extends PropsWithChildren {
  initialState?: Partial<AppState>;
}

export function StateProvider({ children, initialState }: StateProviderProps) {
  const [state, dispatch] = useReducer(appReducer, initialState, createInitialState);

  useEffect(() => {
    try {
      localStorage.setItem(REVIEWER_STORAGE_KEY, state.reviewer);
    } catch {
      // Storage may be unavailable in private or locked-down browser sessions.
    }
  }, [state.reviewer]);

  const value = useMemo(() => ({ state, dispatch }), [state]);
  return createElement(AppContext.Provider, { value }, children);
}

export function useAppState(): AppContextValue {
  const context = useContext(AppContext);
  if (!context) throw new Error("useAppState must be used inside StateProvider");
  return context;
}

export interface QueueSelection {
  strategy?: string;
  classes?: string[];
}

export function queueSelection(state: AppState): QueueSelection {
  // Drawer visibility takes precedence over the top-bar specific-class filter.
  if (state.useVisibleClassesFilter && state.visibleClassNames !== null) {
    return { classes: state.visibleClassNames };
  }
  if (state.queueMode === "specific-class") {
    return state.selectedClassFilter ? { classes: [state.selectedClassFilter] } : {};
  }
  if (state.queueMode === "mixed") return {};
  return { strategy: state.queueMode };
}
