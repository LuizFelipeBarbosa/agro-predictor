import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";

import Timeline from "../components/Timeline";
import { appReducer, createInitialState, StateProvider } from "../state";
import { imageryDates } from "./fixtures";

it("selects the date closest to the crop-window midpoint", () => {
  const state = appReducer(createInitialState(), {
    type: "set-imagery-dates",
    provider: "bdc-s2",
    dates: imageryDates,
    warning: null,
  });

  expect(state.imagerySelectedItemId).toBe("s2-january");
});

it("sorts dates, shows clouds across years, and steps the selection", async () => {
  render(
    <StateProvider
      initialState={{
        imageryDates: [imageryDates[2], imageryDates[0], imageryDates[1]],
        imagerySelectedItemId: "s2-january",
      }}
    >
      <Timeline />
    </StateProvider>,
  );

  const dateButtons = screen.getAllByRole("button").filter((button) =>
    button.classList.contains("timeline-date"),
  );
  expect(
    dateButtons.map((button) => button.querySelector("strong")?.textContent),
  ).toEqual(["Sep 14", "Jan 5", "Aug 10"]);
  expect(screen.getByText("12% cloud")).toBeTruthy();
  expect(screen.getByText("4% cloud")).toBeTruthy();
  expect(
    screen.getByRole("button", { name: /Jan 5/ }).classList.contains("selected"),
  ).toBe(true);

  await userEvent.click(screen.getByRole("button", { name: "Next imagery date" }));
  expect(
    screen.getByRole("button", { name: /Aug 10/ }).classList.contains("selected"),
  ).toBe(true);
  expect((screen.getByRole("button", { name: "Next imagery date" }) as HTMLButtonElement).disabled).toBe(true);

  await userEvent.click(screen.getByRole("button", { name: /Sep 14/ }));
  expect(
    screen.getByRole("button", { name: /Sep 14/ }).classList.contains("selected"),
  ).toBe(true);
  expect((screen.getByRole("button", { name: "Previous imagery date" }) as HTMLButtonElement).disabled).toBe(true);
});

it("renders loading and warning fallback states", () => {
  const loading = render(
    <StateProvider initialState={{ imageryLoading: true }}>
      <Timeline />
    </StateProvider>,
  );
  expect(screen.getByRole("status").textContent).toContain("Loading high-res imagery");
  loading.unmount();

  render(
    <StateProvider initialState={{ imageryWarning: "run window unknown" }}>
      <Timeline />
    </StateProvider>,
  );
  expect(screen.getByText("No high-res imagery available — using base map")).toBeTruthy();
  expect(screen.getByText("run window unknown")).toBeTruthy();
});
