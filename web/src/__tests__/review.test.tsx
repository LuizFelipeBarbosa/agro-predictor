import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("../api", async () => {
  const actual = await vi.importActual<typeof import("../api")>("../api");
  return { ...actual, createAnnotation: vi.fn(), undoAnnotation: vi.fn() };
});

import {
  ApiError,
  createAnnotation,
  undoAnnotation,
  type CandidateResponse,
  type Decision,
} from "../api";
import EvidencePanel from "../components/EvidencePanel";
import ReviewActions from "../components/ReviewActions";
import { StateProvider, useAppState, type AppState } from "../state";
import { annotation, candidate, classes, imageryDates, manifest } from "./fixtures";

const mockedCreateAnnotation = vi.mocked(createAnnotation);
const mockedUndoAnnotation = vi.mocked(undoAnnotation);

afterEach(() => vi.resetAllMocks());

function renderReview(overrides: Partial<AppState> = {}, includeEvidence = false) {
  const currentCandidate = overrides.currentCandidate ?? candidate();
  const onAdvance = vi.fn().mockResolvedValue(undefined);
  const onProgressChanged = vi.fn().mockResolvedValue(undefined);
  const rendered = render(
    <StateProvider
      initialState={{
        currentRun: "test-run",
        reviewer: "alice",
        currentCandidate,
        visibleClassNames: classes.map((entry) => entry.name),
        ...overrides,
      }}
    >
      {includeEvidence && currentCandidate ? (
        <EvidencePanel candidate={currentCandidate} classes={classes} manifest={manifest} />
      ) : null}
      <ReviewActions
        classes={classes}
        onAdvance={onAdvance}
        onProgressChanged={onProgressChanged}
      />
    </StateProvider>,
  );
  return { onAdvance, onProgressChanged, unmount: rendered.unmount };
}

describe("review keyboard actions", () => {
  it.each<[string, Decision]>([
    ["a", "confirm"],
    ["u", "unsure"],
    ["m", "mixed"],
    ["b", "bad_imagery"],
    ["s", "skip"],
  ])("maps %s to %s", async (key, decision) => {
    mockedCreateAnnotation.mockResolvedValue(annotation({ decision }));
    renderReview();

    await userEvent.keyboard(key);

    await waitFor(() => expect(mockedCreateAnnotation).toHaveBeenCalledTimes(1));
    expect(mockedCreateAnnotation.mock.calls[0][1].decision).toBe(decision);
    expect(mockedCreateAnnotation.mock.calls[0][1]).toMatchObject({
      imagery_provider: null,
      imagery_item_id: null,
      imagery_date: null,
    });
  });

  it("opens Correct with C and submits only after a class is selected", async () => {
    mockedCreateAnnotation.mockResolvedValue(
      annotation({ decision: "correct", selected_label: "Forest" }),
    );
    renderReview();

    await userEvent.keyboard("c");
    const submit = screen.getByRole("button", { name: "Submit correction" });
    expect((submit as HTMLButtonElement).disabled).toBe(true);
    expect(mockedCreateAnnotation).not.toHaveBeenCalled();

    await userEvent.click(screen.getByRole("radio", { name: /Forest/ }));
    expect((submit as HTMLButtonElement).disabled).toBe(false);
    await userEvent.click(submit);

    await waitFor(() => expect(mockedCreateAnnotation).toHaveBeenCalledTimes(1));
    expect(mockedCreateAnnotation.mock.calls[0][1]).toMatchObject({
      decision: "correct",
      selected_label: "Forest",
    });
  });

  it("maps Z to undo and restores the submitted candidate", async () => {
    const submittedCandidate = candidate({ id: 41 });
    const currentlyShown = candidate({ id: 42, predicted_label: "Soybean" });
    mockedUndoAnnotation.mockResolvedValue({ ...submittedCandidate, claimed_by: "alice" });

    function CandidateId() {
      const { state } = useAppState();
      return <output>candidate {state.currentCandidate?.id}</output>;
    }

    const onProgressChanged = vi.fn().mockResolvedValue(undefined);
    render(
      <StateProvider
        initialState={{
          reviewer: "alice",
          currentCandidate: currentlyShown,
          lastSubmission: {
            annotation: annotation({ id: 901 }),
            candidate: submittedCandidate,
          },
        }}
      >
        <CandidateId />
        <ReviewActions
          classes={classes}
          onAdvance={vi.fn().mockResolvedValue(undefined)}
          onProgressChanged={onProgressChanged}
        />
      </StateProvider>,
    );

    await userEvent.keyboard("z");

    await waitFor(() => expect(mockedUndoAnnotation).toHaveBeenCalledWith(901, "alice"));
    await waitFor(() => expect(screen.getByText("candidate 41").textContent).toBe("candidate 41"));
  });

  it("does not fire shortcuts while typing in the note field", async () => {
    renderReview();
    const note = screen.getByLabelText("Review note");

    await userEvent.click(note);
    await userEvent.keyboard("acumbsZ");

    expect(mockedCreateAnnotation).not.toHaveBeenCalled();
    expect(mockedUndoAnnotation).not.toHaveBeenCalled();
  });
});

it("tracks whether blind evidence was revealed before submission", async () => {
  mockedCreateAnnotation.mockResolvedValue(annotation());
  const first = renderReview({ blindMode: true }, true);

  expect(screen.queryByText("Model prediction")).toBeNull();
  expect(screen.queryByText("82%")).toBeNull();
  await userEvent.click(screen.getByRole("button", { name: "Reveal model" }));
  expect(screen.getByText("Model prediction").textContent).toBe("Model prediction");
  await userEvent.click(screen.getByRole("button", { name: /Confirm/ }));

  await waitFor(() => expect(mockedCreateAnnotation).toHaveBeenCalledTimes(1));
  expect(mockedCreateAnnotation.mock.calls[0][1].blind_review).toBe(false);
  first.unmount();
  mockedCreateAnnotation.mockClear();
  mockedCreateAnnotation.mockResolvedValue(annotation({ candidate_id: 42, blind_review: true }));
  renderReview(
    {
      blindMode: true,
      currentCandidate: candidate({ id: 42, predicted_label: "Soybean" }),
    },
    true,
  );
  await userEvent.click(screen.getByRole("button", { name: /Confirm/ }));

  await waitFor(() => expect(mockedCreateAnnotation).toHaveBeenCalledTimes(1));
  expect(mockedCreateAnnotation.mock.calls[0][1].blind_review).toBe(true);
});

it("shows and submits selected imagery provenance even in blind mode", async () => {
  mockedCreateAnnotation.mockResolvedValue(
    annotation({
      blind_review: true,
      imagery_provider: "bdc-s2",
      imagery_item_id: "s2-january",
      imagery_date: "2026-01-05",
    }),
  );
  renderReview(
    {
      blindMode: true,
      imageryProvider: "bdc-s2",
      imageryDates,
      imagerySelectedItemId: "s2-january",
    },
    true,
  );

  expect(
    screen.getByText("Sentinel-2 (BDC) · 2026-01-05 · item s2-january"),
  ).toBeTruthy();
  await userEvent.click(screen.getByRole("button", { name: /Confirm/ }));

  await waitFor(() => expect(mockedCreateAnnotation).toHaveBeenCalledTimes(1));
  expect(mockedCreateAnnotation.mock.calls[0][1]).toMatchObject({
    blind_review: true,
    imagery_provider: "bdc-s2",
    imagery_item_id: "s2-january",
    imagery_date: "2026-01-05",
  });
});

it("retains a failed correction and allows retry", async () => {
  mockedCreateAnnotation
    .mockRejectedValueOnce(new ApiError(422, "Lease is still valid; try again"))
    .mockResolvedValueOnce(annotation({ decision: "correct", selected_label: "Forest" }));
  const original: CandidateResponse = candidate();
  const { onAdvance } = renderReview({ currentCandidate: original }, true);

  await userEvent.click(screen.getByRole("button", { name: /Correct/ }));
  const forest = screen.getByRole("radio", { name: /Forest/ }) as HTMLInputElement;
  await userEvent.click(forest);
  await userEvent.type(screen.getByLabelText("Review note"), "cloud-free");
  await userEvent.click(screen.getByRole("button", { name: "Submit correction" }));

  await screen.findByText("Lease is still valid; try again");
  expect(screen.getByText("#41").textContent).toBe("#41");
  expect(forest.checked).toBe(true);
  expect((screen.getByLabelText("Review note") as HTMLTextAreaElement).value).toBe("cloud-free");
  expect(onAdvance).not.toHaveBeenCalled();

  await userEvent.click(screen.getByRole("button", { name: "Retry" }));
  await waitFor(() => expect(mockedCreateAnnotation).toHaveBeenCalledTimes(2));
  expect(mockedCreateAnnotation.mock.calls[1][1]).toMatchObject({
    decision: "correct",
    selected_label: "Forest",
    note: "cloud-free",
  });
  await waitFor(() => expect(onAdvance).toHaveBeenCalledTimes(1));
});
