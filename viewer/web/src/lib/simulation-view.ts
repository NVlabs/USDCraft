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

import type { UrdfSpec } from "@/components/viewer3d/urdf-parser";
import { usdIdentifier } from "@/lib/simulation-playback";
import type { SimulationState } from "@/lib/types";

const STATE_LABELS: Record<SimulationState, string> = {
  queued: "queued",
  starting_engine: "starting engine",
  simulating: "simulating",
  converting: "converting",
  done: "done",
  failed: "failed",
  cancelled: "cancelled",
};

export function describeSimulationState(state: SimulationState): string {
  return STATE_LABELS[state] ?? state;
}

export function formatSeconds(seconds: number): string {
  if (!Number.isFinite(seconds)) return "–";
  if (seconds < 60) return `${seconds.toFixed(seconds < 10 ? 1 : 0)} s`;
  const minutes = Math.floor(seconds / 60);
  return `${minutes} min ${Math.round(seconds - minutes * 60)} s`;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/** Playback time as `m:ss.s`. */
export function formatPlaybackTime(seconds: number): string {
  const safe = Math.max(0, seconds);
  const minutes = Math.floor(safe / 60);
  const rest = safe - minutes * 60;
  return `${minutes}:${rest.toFixed(1).padStart(4, "0")}`;
}

const MOVABLE = new Set(["revolute", "continuous", "prismatic"]);

/** joint_sweep needs a joint to sweep; the other probes apply to every asset. */
export function scenarioAvailable(scenario: string, spec: UrdfSpec | null): boolean {
  if (scenario !== "joint_sweep") return true;
  return Boolean(spec?.joints.some((joint) => MOVABLE.has(joint.type) && !joint.mimic));
}

/** The pick target choices: the eval's automatic pick, then every part by its USD path. */
export function liftTargets(spec: UrdfSpec | null): Array<{ value: string; label: string }> {
  const options = [{ value: "auto", label: "Auto (the part a hand carries it by)" }];
  for (const link of spec?.links ?? []) {
    if (link.visuals.length === 0) continue;
    options.push({ value: `Links/${usdIdentifier(link.name)}`, label: `By ${link.name}` });
  }
  return options;
}
