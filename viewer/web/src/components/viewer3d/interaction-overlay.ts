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

import type { InteractionExtent, InteractionRecord, Vec3 } from "@/lib/types";

/** The selected interaction and the URDF link that carries it. */
export type InteractionOverlaySpec = Readonly<{
  interaction: InteractionRecord;
  linkName: string;
}>;

const POSE_COLOR = 0x2563eb;
const JOINT_COLOR = 0xdb2777;
const APPROACH_LENGTH_M = 0.06;
const JOINT_AXIS_HALF_LENGTH_M = 0.04;
const INSERT_RING_RADIUS_M = 0.02;

function material(color: number): THREE.MeshBasicMaterial {
  return new THREE.MeshBasicMaterial({ color, depthTest: false, transparent: true, opacity: 0.95 });
}

function polyline(points: THREE.Vector3[], color: number): THREE.Line {
  const line = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(points),
    new THREE.LineBasicMaterial({ color, depthTest: false, transparent: true, opacity: 0.95 }),
  );
  line.renderOrder = 37;
  return line;
}

function dot(position: THREE.Vector3, radius: number, color: number): THREE.Mesh {
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(radius, 16, 12), material(color));
  mesh.position.copy(position);
  mesh.renderOrder = 38;
  return mesh;
}

/** An arrow ending at `tip`, pointing along `direction`. */
function arrow(tip: THREE.Vector3, direction: THREE.Vector3, length: number, color: number): THREE.Group {
  const group = new THREE.Group();
  const unit = direction.clone().normalize();
  const head = length * 0.22;
  const tail = tip.clone().addScaledVector(unit, -length);
  group.add(polyline([tail, tip.clone().addScaledVector(unit, -head)], color));
  const cone = new THREE.Mesh(new THREE.ConeGeometry(head * 0.35, head, 16), material(color));
  cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), unit);
  cone.position.copy(tip.clone().addScaledVector(unit, -head / 2));
  cone.renderOrder = 38;
  group.add(cone);
  return group;
}

function vector(value: Vec3): THREE.Vector3 {
  return new THREE.Vector3(...value);
}

/**
 * The outline of a feature's region around `center`, in the plane across `approach`. A rectangle
 * carries no in-plane orientation, so its first side follows any direction across the approach.
 */
export function extentOutline(
  center: THREE.Vector3,
  approach: THREE.Vector3,
  extent: InteractionExtent,
): THREE.Vector3[] {
  const normal = approach.clone().normalize();
  const helper = Math.abs(normal.z) < 0.9 ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(1, 0, 0);
  const u = new THREE.Vector3().crossVectors(normal, helper).normalize();
  const v = new THREE.Vector3().crossVectors(normal, u);
  const at = (a: number, b: number): THREE.Vector3 =>
    center.clone().addScaledVector(u, a).addScaledVector(v, b);
  if ("size_m" in extent) {
    const [along, across] = extent.size_m.map((size) => size / 2);
    return [at(along, across), at(-along, across), at(-along, -across), at(along, -across), at(along, across)];
  }
  if (!("radius_m" in extent)) return [];
  const steps = 48;
  return Array.from({ length: steps + 1 }, (_, index) => {
    const angle = (2 * Math.PI * index) / steps;
    return at(extent.radius_m * Math.cos(angle), extent.radius_m * Math.sin(angle));
  });
}

/**
 * A gripper-agnostic marker: the acting point with an approach arrow ending at it, the outline of
 * its region (or a ring for an insertion without one) and the axis of the joint it drives.
 */
export function buildInteractionMarker(interaction: InteractionRecord): THREE.Group {
  const group = new THREE.Group();
  group.name = `interaction-overlay:${interaction.name}`;
  group.userData.usdcraftOverlay = true;
  const point = vector(interaction.pose.position_m);
  const approach = vector(interaction.pose.approach_axis);
  group.add(dot(point, 0.003, POSE_COLOR));
  group.add(arrow(point, approach, APPROACH_LENGTH_M, POSE_COLOR));
  const outline = interaction.extent ? extentOutline(point, approach, interaction.extent) : [];
  if (outline.length > 1) {
    group.add(polyline(outline, POSE_COLOR));
  } else if (interaction.kind === "insert") {
    const ring = new THREE.Mesh(
      new THREE.TorusGeometry(INSERT_RING_RADIUS_M, 0.0012, 8, 48),
      material(POSE_COLOR),
    );
    ring.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), approach.clone().normalize());
    ring.position.copy(point);
    ring.renderOrder = 38;
    group.add(ring);
  }
  const axis = interaction.joint?.axis_in_body;
  if (axis) {
    const unit = vector(axis).normalize();
    const origin = interaction.joint?.origin_in_body_m ? vector(interaction.joint.origin_in_body_m) : point;
    group.add(
      polyline(
        [
          origin.clone().addScaledVector(unit, -JOINT_AXIS_HALF_LENGTH_M),
          origin.clone().addScaledVector(unit, JOINT_AXIS_HALF_LENGTH_M),
        ],
        JOINT_COLOR,
      ),
    );
  }
  return group;
}

/** Attach the selected interaction's marker to its link group; returns it for disposal. */
export function attachInteractionOverlay(
  robot: THREE.Object3D,
  spec: InteractionOverlaySpec,
): THREE.Object3D[] {
  const link = robot.getObjectByName(`link:${spec.linkName}`);
  if (!link) return [];
  const marker = buildInteractionMarker(spec.interaction);
  link.add(marker);
  return [marker];
}
