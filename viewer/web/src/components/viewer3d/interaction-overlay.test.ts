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

import * as THREE from "three";
import { describe, expect, it } from "vitest";

import {
  attachInteractionOverlay,
  buildInteractionMarker,
  extentOutline,
} from "@/components/viewer3d/interaction-overlay";
import { disposeOverlayObjects } from "@/components/viewer3d/joint-overlay";
import type { InteractionRecord } from "@/lib/types";

const press: InteractionRecord = {
  name: "press_power",
  kind: "press",
  part: "cap",
  body: "cap",
  pose: { position_m: [0, 0, 0.043], approach_axis: [0, 0, -1] },
  joint: {
    name: "power",
    type: "prismatic",
    axis_in_body: [0, 0, -1],
    origin_in_body_m: [0, 0, 0.03],
    limits: [0, 0.012],
    start: 0,
    target: 0.012,
  },
};

describe("interaction overlay", () => {
  it("attaches a point, approach arrow and joint axis to the named link", () => {
    const robot = new THREE.Group();
    const link = new THREE.Group();
    link.name = "link:cap";
    robot.add(link);

    const attached = attachInteractionOverlay(robot, { interaction: press, linkName: "cap" });

    expect(attached).toHaveLength(1);
    expect(attached[0].parent).toBe(link);
    const lines = attached[0].getObjectsByProperty("type", "Line") as THREE.Line[];
    const axis = (lines.at(-1) as THREE.Line).geometry.getAttribute("position");
    // The joint axis runs through its origin along -Z.
    expect(axis.getZ(0)).toBeCloseTo(0.07);
    expect(axis.getZ(1)).toBeCloseTo(-0.01);
    expect(axis.getX(0)).toBeCloseTo(0);
    disposeOverlayObjects(attached);
    expect(link.children).toHaveLength(0);
    expect(attachInteractionOverlay(robot, { interaction: press, linkName: "missing" })).toEqual([]);
  });

  it("outlines a region across the approach at any in-plane orientation", () => {
    const center = new THREE.Vector3(0, 0, 0.1);
    const down = new THREE.Vector3(0, 0, -1);
    const rect = extentOutline(center, down, { size_m: [0.08, 0.04] });
    expect(rect).toHaveLength(5);
    expect(rect[0].distanceTo(rect[1])).toBeCloseTo(0.08);
    expect(rect[1].distanceTo(rect[2])).toBeCloseTo(0.04);
    expect(rect.every((point) => Math.abs(point.z - 0.1) < 1e-9)).toBe(true);
    const disk = extentOutline(center, down, { radius_m: 0.03 });
    expect(disk.every((point) => Math.abs(point.distanceTo(center) - 0.03) < 1e-9)).toBe(true);

    const marker = buildInteractionMarker({ ...press, kind: "support", joint: undefined, extent: { radius_m: 0.05 } });
    const outline = (marker.getObjectsByProperty("type", "Line") as THREE.Line[]).at(-1) as THREE.Line;
    expect(outline.geometry.getAttribute("position").count).toBe(49);
  });

  it("rings an insertion without an extent", () => {
    const marker = buildInteractionMarker({ ...press, kind: "insert", joint: undefined });
    const rings = marker.children.filter(
      (child) => child instanceof THREE.Mesh && child.geometry.type === "TorusGeometry",
    );
    expect(rings).toHaveLength(1);
  });
});
