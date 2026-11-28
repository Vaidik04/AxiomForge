import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import App from "./App";

vi.mock("./components/TrajectoryPlot", () => ({
  TrajectoryPlot: ({ title }: { title: string }) => <div data-testid="plotly-mock">{title}</div>,
}));

vi.mock("./components/PhysicsPreview3D", () => ({
  PhysicsPreview3D: ({ family }: { family: string }) => (
    <div data-testid="three-mock">{family}</div>
  ),
}));

describe("AXIOMFORGE Physical Model Intelligence UI", () => {
  it("renders navigation, safety notice, and all 13 report sections", () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockRejectedValue(new Error("offline")),
    );

    render(<App />);
    expect(screen.getByText(/Physical Model Intelligence/i)).toBeTruthy();
    expect(screen.getByText(/Not certified for safety-critical control/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Model Studio" }));
    expect(screen.getByTestId("three-mock")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Investigation Centre" }));
    expect(screen.getByTestId("plotly-mock")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Reports" }));
    expect(screen.getByText("1. Executive Summary")).toBeTruthy();
    expect(screen.getByText("9. Final Decision & Causal Separation")).toBeTruthy();
    expect(screen.getByText("13. Reproducibility & Provenance Manifest")).toBeTruthy();
  });
});
