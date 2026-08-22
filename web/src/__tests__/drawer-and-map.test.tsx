import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";

vi.mock("../api", async () => {
  const actual = await vi.importActual<typeof import("../api")>("../api");
  return {
    ...actual,
    getClasses: vi.fn(),
    getImageryDates: vi.fn(),
    getImageryTilejson: vi.fn(),
    getRuns: vi.fn(),
    getRunManifest: vi.fn(),
    getRunProgress: vi.fn(),
    getNextCandidate: vi.fn(),
  };
});

import {
  getClasses,
  getImageryDates,
  getImageryTilejson,
  getNextCandidate,
  getRunManifest,
  getRunProgress,
  getRuns,
} from "../api";
import App from "../App";
import ClassKeyDrawer from "../components/ClassKeyDrawer";
import { classTileUrl, footprintCentroid } from "../map/layers";
import { StateProvider } from "../state";
import { candidate, classes, imageryDates, manifest, progress, runs } from "./fixtures";

afterEach(() => vi.resetAllMocks());

it("changes only the selected drawer group's class visibility with All and None", async () => {
  render(
    <StateProvider initialState={{ visibleClassNames: classes.map((entry) => entry.name) }}>
      <ClassKeyDrawer classes={classes} progress={progress} />
    </StateProvider>,
  );
  await userEvent.click(screen.getByRole("button", { name: "Key & layers" }));
  const crops = screen.getByRole("region", { name: "Crops" });

  await userEvent.click(within(crops).getByRole("button", { name: "None" }));

  expect((screen.getByRole("checkbox", { name: "Soybean visibility" }) as HTMLInputElement).checked).toBe(false);
  expect((screen.getByRole("checkbox", { name: "Sugarcane visibility" }) as HTMLInputElement).checked).toBe(false);
  expect((screen.getByRole("checkbox", { name: "Forest visibility" }) as HTMLInputElement).checked).toBe(true);
  expect((screen.getByRole("checkbox", { name: "Water visibility" }) as HTMLInputElement).checked).toBe(true);

  await userEvent.click(within(crops).getByRole("button", { name: "All" }));
  expect((screen.getByRole("checkbox", { name: "Soybean visibility" }) as HTMLInputElement).checked).toBe(true);
  expect((screen.getByRole("checkbox", { name: "Sugarcane visibility" }) as HTMLInputElement).checked).toBe(true);
});

it("uses visible classes for queue claims and restores the top-bar fallback", async () => {
  vi.mocked(getClasses).mockResolvedValue(classes);
  vi.mocked(getRuns).mockResolvedValue(runs);
  vi.mocked(getRunManifest).mockResolvedValue(manifest);
  vi.mocked(getRunProgress).mockResolvedValue(progress);
  vi.mocked(getNextCandidate).mockResolvedValue(candidate());
  vi.mocked(getImageryDates).mockResolvedValue({
    provider: "bdc-s2",
    dates: imageryDates,
    warning: null,
  });
  vi.mocked(getImageryTilejson).mockResolvedValue({
    tilejson: "2.2.0",
    tiles: ["/api/imagery/bdc-s2/s2-january/tiles/{z}/{x}/{y}.png"],
    bounds: [-48, -16, -47, -15],
    minzoom: 8,
    maxzoom: 14,
  });
  render(
    <StateProvider initialState={{ reviewer: "alice" }}>
      <App />
    </StateProvider>,
  );

  await waitFor(() => expect(getNextCandidate).toHaveBeenCalled());
  await userEvent.click(screen.getByRole("button", { name: "Key & layers" }));
  await userEvent.click(screen.getByRole("checkbox", { name: "Soybean visibility" }));
  await userEvent.click(
    screen.getByRole("checkbox", { name: "Use visible classes as queue filter" }),
  );

  await waitFor(() =>
    expect(
      vi.mocked(getNextCandidate).mock.calls.some(
        ([options]) =>
          options.classes?.join(",") === "Sugarcane,Forest,Water" && !options.strategy,
      ),
    ).toBe(true),
  );

  const callCount = vi.mocked(getNextCandidate).mock.calls.length;
  await userEvent.click(
    screen.getByRole("checkbox", { name: "Use visible classes as queue filter" }),
  );
  await waitFor(() => expect(vi.mocked(getNextCandidate).mock.calls.length).toBeGreaterThan(callCount));
  const lastOptions = vi.mocked(getNextCandidate).mock.calls.at(-1)?.[0];
  expect(lastOptions?.classes).toBeUndefined();
  expect(lastOptions?.strategy).toBeUndefined();
});

it("adds visible classes to filtered class tile URLs", () => {
  const allNames = classes.map((entry) => entry.name);
  const filtered = classTileUrl("test-run", allNames.slice(1), allNames);

  expect(filtered).toContain("?classes=Sugarcane,Forest,Water");
  expect(classTileUrl("test-run", allNames, allNames)).not.toContain("?classes=");
});

it("computes a footprint center without double-counting its closing coordinate", () => {
  const center = footprintCentroid(candidate().footprint);
  expect(center?.[0]).toBeCloseTo(-47.88);
  expect(center?.[1]).toBeCloseTo(-15.79);
});
