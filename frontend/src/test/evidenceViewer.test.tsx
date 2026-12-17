import { fireEvent, render } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { EvidenceViewer } from "../components/EvidenceViewer";
import { incident } from "./helpers";

describe("EvidenceViewer", () => {
  it("draws the box only once its own image has loaded, and reloads when the evidence is replaced", () => {
    const first = incident({ evidence_version: "v1", evidence_bbox: { x1: 10, y1: 10, x2: 50, y2: 40 } });
    const { container, getByAltText, rerender } = render(<EvidenceViewer incident={first} />);
    const img1 = getByAltText("Evidence for incident 7");
    expect(img1).toHaveAttribute("src", "/api/incidents/7/evidence?v=v1");
    expect(container.querySelector("svg.evidence-overlay")).toBeNull();
    fireEvent.load(img1);
    expect(container.querySelector("svg.evidence-overlay rect")).toHaveAttribute("x", "10");

    // A better frame replaced the evidence: new URL, and the new box waits for the new image.
    rerender(<EvidenceViewer incident={{ ...first, evidence_version: "v2", evidence_bbox: { x1: 300, y1: 20, x2: 340, y2: 90 } }} />);
    const img2 = getByAltText("Evidence for incident 7");
    expect(img2).toHaveAttribute("src", "/api/incidents/7/evidence?v=v2");
    expect(container.querySelector("svg.evidence-overlay")).toBeNull();
    fireEvent.load(img2);
    expect(container.querySelector("svg.evidence-overlay rect")).toHaveAttribute("x", "300");
  });
});
