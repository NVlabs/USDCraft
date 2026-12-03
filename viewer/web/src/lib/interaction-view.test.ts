// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import {
  buildInteractionOverlaySpec,
  DEFAULT_INTERACTION_VIEW_STATE,
  describeExtent,
  describeTarget,
  formatJointValue,
  formatMillimeters,
  initialInteractionViewState,
  interactionJointValue,
  interactionLinkName,
  jointUnit,
} from "@/lib/interaction-view";
import type { InteractionAnnotationDocument, InteractionRecord } from "@/lib/types";

const document: InteractionAnnotationDocument = {
  schema: "usdcraft.training_interactions",
  schema_version: 6,
  asset: {
    links: [
      { body: "carcass", center_of_mass_in_body_m: [0, 0, 0.1], lifted_center_of_mass_in_body_m: [0, 0, 0.1] },
      { body: "drawer_body", center_of_mass_in_body_m: [0, 0, 0.05], lifted_center_of_mass_in_body_m: null },
    ],
  },
  interactions: [
    {
      name: "open",
      kind: "pull",
      part: "drawer body",
      body: "drawer_body",
      pose: { position_m: [0, -0.145, 0.07], approach_axis: [0, 1, 0] },
      joint: {
        name: "slide",
        type: "prismatic",
        axis_in_body: [0, -1, 0],
        origin_in_body_m: [0, 0, 0],
        limits: [0, 0.15],
        start: 0,
        target: 0.15,
      },
    },
    {
      name: "flip",
      kind: "toggle",
      part: "carcass",
      body: "carcass",
      pose: { position_m: [0, 0, 0.1], approach_axis: [0, 0, -1] },
      issues: [],
    },
  ],
  symmetry: { order: 4 },
};

describe("interaction view", () => {
  it("opens on the first interaction", () => {
    expect(initialInteractionViewState(document)).toEqual({ showInViewport: true, interaction: "open" });
    expect(initialInteractionViewState(null)).toBe(DEFAULT_INTERACTION_VIEW_STATE);
  });

  it("maps an interaction to its URDF link through the body or the authored part", () => {
    const links = new Set(["carcass", "drawer body"]);
    const [pull, toggle] = document.interactions;
    expect(interactionLinkName(document, toggle, links)).toBe("carcass");
    expect(interactionLinkName(document, pull, links)).toBe("drawer body");
    expect(interactionLinkName(document, { body: "missing", part: null }, links)).toBeNull();
  });

  it("still maps a body through the part names of format versions 1 to 5", () => {
    const legacy: InteractionAnnotationDocument = {
      ...document,
      schema_version: 5,
      asset: { links: [{ body: "drawer_body", part_name: "drawer body" }] },
    };
    const links = new Set(["drawer body"]);
    expect(interactionLinkName(legacy, { body: "drawer_body", part: null }, links)).toBe("drawer body");
  });

  it("draws only the selected interaction on its link", () => {
    const links = new Set(["carcass", "drawer body"]);
    const spec = buildInteractionOverlaySpec(document, initialInteractionViewState(document), links);
    expect(spec?.linkName).toBe("drawer body");
    expect(spec?.interaction.name).toBe("open");
    expect(
      buildInteractionOverlaySpec(document, { showInViewport: false, interaction: "open" }, links),
    ).toBeNull();
  });

  it("previews the joint start and target in the joint's unit", () => {
    const [pull, toggle] = document.interactions;
    expect(interactionJointValue(pull, "start")).toEqual({ name: "slide", value: 0 });
    expect(interactionJointValue(pull, "target")).toEqual({ name: "slide", value: 0.15 });
    expect(interactionJointValue(toggle, "target")).toBeNull();
    expect(jointUnit({ type: "prismatic" })).toBe("m");
    expect(jointUnit({ type: "revolute" })).toBe("rad");
    expect(formatJointValue(0.15, "m")).toBe("150 mm");
    expect(formatJointValue(Math.PI / 2, "rad")).toBe("90.0°");
    expect(formatJointValue(null, "rad")).toBe("-");
  });

  it("summarizes disk and rectangle extents", () => {
    const [, toggle] = document.interactions;
    expect(describeExtent({ ...toggle, extent: { radius_m: 0.01 } })).toBe("disk ⌀ 20 mm");
    expect(describeExtent({ ...toggle, extent: { size_m: [0.12, 0.05] } })).toBe("rect 120 mm × 50 mm");
    expect(describeExtent(toggle)).toBeNull();
    // A segment extent from an earlier format carries neither field and is not summarized.
    const segment = { ...toggle, extent: { shape: "segment", length_m: 0.1 } } as unknown as InteractionRecord;
    expect(describeExtent(segment)).toBeNull();
  });

  it("names where a feature lies", () => {
    expect(describeTarget({ body: "pan", target: { type: "rigid", body: "pan" } })).toBe("pan");
    expect(
      describeTarget({
        body: null,
        target: { type: "cable", bodies: ["cord_segment_000", "cord_segment_001"], aabb_body: "plug" },
      }),
    ).toBe("cable (2 segments)");
    expect(
      describeTarget({ body: null, target: { type: "surface", prim_path: "/Asset/Links/cloth", vertices: [16, 50, 49] } }),
    ).toBe("surface cloth (3 vertices)");
    expect(
      describeTarget({ body: null, target: { type: "volume", prim_path: "/Asset/Links/plush/Visual", vertices: [1] } }),
    ).toBe("volume Visual (1 vertices)");
    expect(describeTarget({ body: "drawer_body" })).toBe("drawer_body");
  });

  it("formats widths in millimetres", () => {
    expect(formatMillimeters(0.0455)).toBe("46 mm");
    expect(formatMillimeters(0.004)).toBe("4.0 mm");
  });
});
