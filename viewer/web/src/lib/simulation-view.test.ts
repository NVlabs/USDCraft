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

import type { UrdfSpec } from "@/components/viewer3d/urdf-parser";
import {
  describeSimulationState,
  formatBytes,
  formatPlaybackTime,
  formatSeconds,
  liftTargets,
  scenarioAvailable,
} from "./simulation-view";

const spec = {
  name: "kettle",
  links: [
    { name: "body", visuals: [{}], collisions: [] },
    { name: "lid-1", visuals: [{}], collisions: [] },
    { name: "frame", visuals: [], collisions: [] },
  ],
  joints: [{ name: "hinge", type: "revolute", parent: "body", child: "lid-1" }],
} as unknown as UrdfSpec;

describe("simulation view helpers", () => {
  it("offers the joint sweep only to assets with a movable joint", () => {
    expect(scenarioAvailable("drop", null)).toBe(true);
    expect(scenarioAvailable("joint_sweep", spec)).toBe(true);
    expect(scenarioAvailable("joint_sweep", { ...spec, joints: [] })).toBe(false);
  });

  it("lists lift targets by USD path, auto first, parts with visuals only", () => {
    expect(liftTargets(spec).map((option) => option.value)).toEqual([
      "auto",
      "Links/body",
      "Links/lid_1",
    ]);
  });

  it("formats states, durations and sizes", () => {
    expect(describeSimulationState("starting_engine")).toBe("starting engine");
    expect(formatSeconds(4.25)).toBe("4.3 s");
    expect(formatSeconds(75)).toBe("1 min 15 s");
    expect(formatBytes(2_500_000)).toBe("2.4 MB");
    expect(formatPlaybackTime(65.25)).toBe("1:05.3");
  });
});
