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

import type { InteractionOverlaySpec } from "@/components/viewer3d/interaction-overlay";
import type { InteractionAnnotationDocument, InteractionRecord, InteractionTarget } from "@/lib/types";

export type InteractionViewState = Readonly<{
  showInViewport: boolean;
  interaction: string | null;
}>;

export const DEFAULT_INTERACTION_VIEW_STATE: InteractionViewState = {
  showInViewport: true,
  interaction: null,
};

/** A record opens on its first declared interaction. */
export function initialInteractionViewState(
  document: InteractionAnnotationDocument | null,
): InteractionViewState {
  const first = document?.interactions[0];
  return first ? { ...DEFAULT_INTERACTION_VIEW_STATE, interaction: first.name } : DEFAULT_INTERACTION_VIEW_STATE;
}

export function selectedInteraction(
  document: InteractionAnnotationDocument,
  state: InteractionViewState,
): InteractionRecord | null {
  return document.interactions.find((item) => item.name === state.interaction) ?? null;
}

/**
 * The URDF link carrying an annotated interaction. Annotations name the USD rigid-body prim; the
 * Viewer builds link groups from the URDF, whose names are the authored part names.
 */
export function interactionLinkName(
  document: InteractionAnnotationDocument,
  interaction: Pick<InteractionRecord, "body" | "part">,
  urdfLinkNames: ReadonlySet<string>,
): string | null {
  const body = interaction.body;
  const candidates = [
    body,
    // Format versions 1 to 5 map each body to its part in the link table.
    body ? document.asset?.links?.find((link) => link.body === body)?.part_name : null,
    interaction.part,
  ];
  return candidates.find((name): name is string => !!name && urdfLinkNames.has(name)) ?? null;
}

export function buildInteractionOverlaySpec(
  document: InteractionAnnotationDocument | null,
  state: InteractionViewState,
  urdfLinkNames: ReadonlySet<string>,
): InteractionOverlaySpec | null {
  if (!document || !state.showInViewport) return null;
  const interaction = selectedInteraction(document, state);
  if (!interaction) return null;
  const linkName = interactionLinkName(document, interaction, urdfLinkNames);
  return linkName ? { interaction, linkName } : null;
}

/** Whether a joint value is a length (prismatic) or an angle. */
export function jointUnit(joint: { type: string | null }): "m" | "rad" {
  return joint.type === "prismatic" ? "m" : "rad";
}

/** Joint values that show the interaction's start or end state; null without a joint. */
export function interactionJointValue(
  interaction: InteractionRecord,
  which: "start" | "target",
): { name: string; value: number } | null {
  const joint = interaction.joint;
  const value = which === "start" ? joint?.start : joint?.target;
  if (!joint || value === null || value === undefined) return null;
  return { name: joint.name, value };
}

/** Where a feature lies: its rigid body, the segments of a cable or vertices of a deformable. */
export function describeTarget(item: { body: string | null; target?: InteractionTarget | null }): string {
  const target = item.target;
  if (!target) return item.body ?? "no body";
  switch (target.type) {
    case "rigid":
      return target.body;
    case "cable":
      return target.bodies
        ? `cable (${target.bodies.length} segments)`
        : `cable (${target.body ?? item.body ?? "no body"})`;
    case "surface":
    case "volume":
      return `${target.type} ${target.prim_path.split("/").pop() ?? target.prim_path} (${target.vertices.length} vertices)`;
  }
}

export function formatMillimeters(meters: number): string {
  return `${(meters * 1000).toFixed(Math.abs(meters) < 0.01 ? 1 : 0)} mm`;
}

export function formatJointValue(value: number | null | undefined, unit: "m" | "rad"): string {
  if (value === null || value === undefined) return "-";
  return unit === "m" ? formatMillimeters(value) : `${((value * 180) / Math.PI).toFixed(1)}°`;
}

/** A disk or rectangle region; null without an extent or with only a field this Viewer ignores. */
export function describeExtent(interaction: InteractionRecord): string | null {
  const extent = interaction.extent;
  if (!extent) return null;
  if ("radius_m" in extent) return `disk ⌀ ${formatMillimeters(2 * extent.radius_m)}`;
  if ("size_m" in extent) {
    return `rect ${formatMillimeters(extent.size_m[0])} × ${formatMillimeters(extent.size_m[1])}`;
  }
  return null;
}
