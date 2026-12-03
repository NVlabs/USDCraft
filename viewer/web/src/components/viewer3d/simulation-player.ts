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

import {
  bodyPoseAt,
  linkForPath,
  matchVerticesToPoints,
  meshPointsAt,
  sampleAt,
  trackFrame,
  trackPositionsAt,
  type DecodedPlayback,
  usdIdentifier,
  type FrameSample,
  type PlaybackFixture,
} from "@/lib/simulation-playback";
import type { PhysicsLiquid } from "@/lib/types";
import {
  createLiquidMaterial,
  isosurfaceGeometry,
  smoothSurface,
  splatParticleField,
} from "./liquid-surface";
import type { UrdfSpec } from "./urdf-parser";

/** Vertices further than this from every playback rest point keep their rest place. */
const MATCH_TOLERANCE_M = 0.001;
const FALLBACK_TOLERANCE_M = 0.01;
/** Liquid bodies meshed per frame are cached; a run has at most a few hundred frames. */
const LIQUID_CACHE_FRAMES = 600;
/** Liquids are meshed on a grid of one particle spacing (the rest picture uses half). */
const LIQUID_CELL_SPACINGS = 1;
const GRIP_RADIUS_M = 0.008;

type LinkState = {
  node: THREE.Object3D;
  body: DecodedPlayback["bodies"][number];
  depth: number;
  position: THREE.Vector3;
  quaternion: THREE.Quaternion;
};

type MeshState = {
  mesh: THREE.Mesh;
  /** For each position-attribute vertex, its point in the part's concatenated render points. */
  vertexPoint: Int32Array;
  restPositions: Float32Array;
  restNormals: Float32Array | null;
  frustumCulled: boolean;
};

type PartState = {
  part: DecodedPlayback["deformables"][number];
  nodes: Float32Array;
  restNodes: Float32Array;
  /** Concatenated render points of the part's meshes (asset frame). */
  points: Float32Array;
  meshOffsets: number[];
  meshes: MeshState[];
  normalSums: Float32Array;
};

type LiquidState = {
  liquid: DecodedPlayback["liquids"][number];
  mesh: THREE.Mesh;
  positions: Float32Array;
  cache: Map<number, THREE.BufferGeometry | null>;
  frame: number;
};

export type PlaybackBinding = {
  /** Pose everything at `time` seconds from the start. */
  apply: (time: number) => void;
  /** World-space box the model sweeps over the whole run (rest model widened by the motion). */
  motionBounds: THREE.Box3;
  /** Vertices of deformable meshes that matched no playback point (diagnostics). */
  unmatchedVertices: number;
  /** Restore the rest pose and remove the playback's own objects. */
  dispose: () => void;
};

function linkDepth(spec: UrdfSpec, linkName: string): number {
  const parent = new Map(spec.joints.map((joint) => [joint.child, joint.parent]));
  let depth = 0;
  let current = linkName;
  const seen = new Set<string>();
  while (parent.has(current) && !seen.has(current)) {
    seen.add(current);
    current = parent.get(current) as string;
    depth += 1;
  }
  return depth;
}

/** The link group's own visual meshes, not those of child links below it. */
function ownVisualMeshes(linkNode: THREE.Object3D): THREE.Mesh[] {
  const out: THREE.Mesh[] = [];
  const stack = [...linkNode.children];
  while (stack.length > 0) {
    const object = stack.pop() as THREE.Object3D;
    if (object.name.startsWith("link:")) continue;
    if (object instanceof THREE.Mesh && object.userData.usdcraftVisual === true) out.push(object);
    stack.push(...object.children);
  }
  return out;
}

/** `object`'s transform relative to `root` (both world matrices current). */
function relativeMatrix(object: THREE.Object3D, rootInverse: THREE.Matrix4, out: THREE.Matrix4) {
  object.updateWorldMatrix(true, false);
  return out.multiplyMatrices(rootInverse, object.matrixWorld);
}

/**
 * Bind a decoded playback to the loaded model: rigid links take their recorded poses,
 * deformable render meshes their recorded vertex positions, liquids are re-meshed from their
 * particles, and the table and grip point are drawn. `root` is the model's asset-frame group
 * (the robot group's child); the model must be at its rest pose when the binding is made.
 */
export function createPlaybackBinding(
  root: THREE.Object3D,
  spec: UrdfSpec,
  playback: DecodedPlayback,
  liquidLooks: readonly PhysicsLiquid[] | null,
): PlaybackBinding {
  const linkNames = spec.links.map((link) => link.name);
  root.updateWorldMatrix(true, true);
  const rootInverse = new THREE.Matrix4().copy(root.matrixWorld).invert();
  const scratch = new THREE.Matrix4();
  const scratch2 = new THREE.Matrix4();

  const motionBounds = playbackEnvelope(root, rootInverse, playback);

  // liquid_carry_pour's resting copy: the rest model again, at its pose. It shares the model's
  // geometry and materials, so it is detached on dispose, never disposed.
  let restCopy: THREE.Object3D | null = null;
  const restPose = playback.document.rest_copy;
  if (restPose) {
    const copy = root.clone(true);
    copy.name = "simulation:rest-copy";
    copy.traverse((object) => {
      if (object !== copy && object.name) object.name = `rest-copy:${object.name}`;
      // Its liquid is drawn from the recorded particles, as the held copy's is.
      if (object.userData.usdcraftLiquid === true) object.visible = false;
    });
    copy.position.set(...restPose.translation_m);
    copy.quaternion.set(...restPose.orientation_xyzw);
    copy.scale.set(1, 1, 1);
    restCopy = copy;
  }

  const links: LinkState[] = [];
  for (const body of playback.bodies) {
    const linkName = linkForPath(body.path, linkNames);
    const node = linkName ? root.getObjectByName(`link:${linkName}`) : null;
    if (!linkName || !node) continue;
    links.push({
      node,
      body,
      depth: linkDepth(spec, linkName),
      position: node.position.clone(),
      quaternion: node.quaternion.clone(),
    });
  }
  links.sort((a, b) => a.depth - b.depth);

  let unmatchedVertices = 0;
  const parts: PartState[] = [];
  // Edge and highlight lines are built once from the rest geometry; on a deforming mesh they
  // would stay behind, so they are hidden while it plays.
  const hiddenLines: THREE.Object3D[] = [];
  for (const part of playback.deformables) {
    const linkName = linkForPath(part.path, linkNames);
    const node = linkName ? root.getObjectByName(`link:${linkName}`) : null;
    if (!node) continue;
    const total = part.meshes.reduce((sum, mesh) => sum + mesh.pointCount, 0);
    const points = new Float32Array(total * 3);
    const meshOffsets: number[] = [];
    let offset = 0;
    for (const mesh of part.meshes) {
      meshOffsets.push(offset);
      points.set(mesh.rest, offset * 3);
      offset += mesh.pointCount;
    }
    const meshes: MeshState[] = [];
    for (const mesh of ownVisualMeshes(node)) {
      const position = mesh.geometry.getAttribute("position") as THREE.BufferAttribute | undefined;
      if (!position) continue;
      relativeMatrix(mesh, rootInverse, scratch);
      const vertices = new Float32Array(position.count * 3);
      const vector = new THREE.Vector3();
      for (let v = 0; v < position.count; v += 1) {
        vector.fromBufferAttribute(position, v).applyMatrix4(scratch);
        vertices[v * 3] = vector.x;
        vertices[v * 3 + 1] = vector.y;
        vertices[v * 3 + 2] = vector.z;
      }
      const vertexPoint = matchVerticesToPoints(vertices, points, MATCH_TOLERANCE_M);
      const missing: number[] = [];
      vertexPoint.forEach((point, v) => {
        if (point < 0) missing.push(v);
      });
      if (missing.length > 0) {
        const subset = new Float32Array(missing.length * 3);
        missing.forEach((v, i) => subset.set(vertices.subarray(v * 3, v * 3 + 3), i * 3));
        const second = matchVerticesToPoints(subset, points, FALLBACK_TOLERANCE_M);
        missing.forEach((v, i) => {
          vertexPoint[v] = second[i];
        });
      }
      const matched = vertexPoint.reduce((count, point) => count + (point >= 0 ? 1 : 0), 0);
      unmatchedVertices += vertexPoint.length - matched;
      if (matched === 0) continue;
      const normal = mesh.geometry.getAttribute("normal") as THREE.BufferAttribute | undefined;
      meshes.push({
        mesh,
        vertexPoint,
        restPositions: (position.array as Float32Array).slice(),
        restNormals: normal ? (normal.array as Float32Array).slice() : null,
        frustumCulled: mesh.frustumCulled,
      });
      mesh.frustumCulled = false;
      for (const child of mesh.children) {
        if (child instanceof THREE.LineSegments && child.visible) {
          child.visible = false;
          hiddenLines.push(child);
        }
      }
    }
    const restNodes = new Float32Array(part.nodes.stride);
    trackFrame(part.nodes, 0, restNodes);
    parts.push({
      part,
      nodes: new Float32Array(part.nodes.stride),
      restNodes,
      points,
      meshOffsets,
      meshes,
      normalSums: new Float32Array(total * 3),
    });
  }

  // Objects the playback adds, in the asset frame.
  const added: THREE.Object3D[] = [];
  const table = playback.document.table;
  if (table) {
    const geometry = new THREE.BoxGeometry(table.size_m, table.size_m, 0.02);
    const material = new THREE.MeshStandardMaterial({
      color: 0xc9cdd2,
      roughness: 0.85,
      metalness: 0.15,
      transparent: true,
      opacity: 0.55,
      depthWrite: false,
    });
    const slab = new THREE.Mesh(geometry, material);
    slab.name = "simulation:table";
    slab.position.set(table.center_m[0], table.center_m[1], table.center_m[2] - 0.01);
    slab.quaternion.setFromUnitVectors(
      new THREE.Vector3(0, 0, 1),
      new THREE.Vector3(...table.normal).normalize(),
    );
    slab.receiveShadow = true;
    slab.renderOrder = -1;
    root.add(slab);
    added.push(slab);
  }
  let grip: THREE.Mesh | null = null;
  if (playback.grip) {
    grip = new THREE.Mesh(
      new THREE.SphereGeometry(GRIP_RADIUS_M, 16, 12),
      new THREE.MeshStandardMaterial({ color: 0xd13415, roughness: 0.4 }),
    );
    grip.name = "simulation:grip";
    root.add(grip);
    added.push(grip);
  }

  // The test's fixtures (sphere, bar, plate, block, plates, tray, second hand), in the asset frame.
  const fixtures: Array<{ mesh: THREE.Mesh; track: Float32Array | null }> = [];
  for (const { fixture, track } of playback.fixtures) {
    const geometry = fixtureGeometry(fixture);
    if (!geometry) continue;
    const transparent = fixture.opacity < 1;
    const mesh = new THREE.Mesh(
      geometry,
      new THREE.MeshStandardMaterial({
        color: new THREE.Color(...fixture.color),
        roughness: 0.6,
        metalness: 0.05,
        transparent,
        opacity: fixture.opacity,
        depthWrite: !transparent,
      }),
    );
    mesh.name = `simulation:fixture:${fixture.name}`;
    mesh.quaternion.set(...fixture.orientation_xyzw);
    if (fixture.position_m) mesh.position.set(...fixture.position_m);
    mesh.castShadow = !transparent;
    mesh.receiveShadow = true;
    if (transparent) mesh.renderOrder = 3;
    root.add(mesh);
    added.push(mesh);
    fixtures.push({ mesh, track });
  }
  if (restCopy) root.add(restCopy);

  // Liquids with recorded particles are re-meshed; the rest picture hung on the container is
  // hidden meanwhile. Liquids without particles keep following their container link.
  const hiddenRest: THREE.Object3D[] = [];
  const liquids: LiquidState[] = [];
  for (const liquid of playback.liquids) {
    const particleName = liquid.path.split("/").pop();
    const look =
      (liquidLooks ?? []).find((entry) => usdIdentifier(entry.name) === particleName) ??
      (liquidLooks ?? [])[0];
    const spacing = liquid.spacing ?? look?.particle_spacing_m ?? null;
    if (!spacing || liquid.particles.count === 0) continue;
    const material = look
      ? createLiquidMaterial(look)
      : new THREE.MeshPhysicalMaterial({ color: 0x4d8ce6, transparent: true, opacity: 0.7 });
    const mesh = new THREE.Mesh(new THREE.BufferGeometry(), material);
    mesh.name = `simulation:liquid:${liquid.path}`;
    mesh.renderOrder = 2;
    mesh.frustumCulled = false;
    root.add(mesh);
    added.push(mesh);
    liquids.push({
      liquid: { ...liquid, spacing },
      mesh,
      positions: new Float32Array(liquid.particles.stride),
      cache: new Map(),
      frame: -1,
    });
  }
  if (liquids.length > 0) {
    root.traverse((object) => {
      if (object.userData.usdcraftLiquid === true && object.visible) {
        hiddenRest.push(object);
      }
    });
    for (const object of hiddenRest) object.visible = false;
  }

  const position = [0, 0, 0];
  const quaternion = [0, 0, 0, 1];
  const target = new THREE.Matrix4();
  const parentRelative = new THREE.Matrix4();
  const vector = new THREE.Vector3();
  const quat = new THREE.Quaternion();
  const scale = new THREE.Vector3(1, 1, 1);

  const applyLinks = (sample: FrameSample) => {
    for (const link of links) {
      bodyPoseAt(link.body, sample, position, quaternion);
      quat.set(quaternion[0], quaternion[1], quaternion[2], quaternion[3]);
      vector.set(position[0], position[1], position[2]);
      target.compose(vector, quat, scale.copy(link.node.scale));
      const parent = link.node.parent;
      if (parent) {
        relativeMatrix(parent, rootInverse, parentRelative);
        target.premultiply(parentRelative.invert());
      }
      target.decompose(link.node.position, link.node.quaternion, scale);
      link.node.updateMatrix();
      link.node.updateMatrixWorld(true);
    }
  };

  const applyParts = (sample: FrameSample) => {
    for (const state of parts) {
      trackPositionsAt(state.part.nodes, sample, state.nodes);
      state.part.meshes.forEach((mesh, index) => {
        const offset = state.meshOffsets[index] * 3;
        meshPointsAt(
          mesh,
          state.nodes,
          state.restNodes,
          state.points.subarray(offset, offset + mesh.pointCount * 3),
        );
      });
      for (const meshState of state.meshes) {
        writeMesh(meshState, state.points, state.normalSums, rootInverse, scratch, scratch2);
      }
    }
  };

  const applyLiquids = (sample: FrameSample) => {
    const frame = sample.alpha < 0.5 ? sample.index : sample.next;
    for (const state of liquids) {
      if (state.frame === frame) continue;
      state.frame = frame;
      let geometry = state.cache.get(frame);
      if (geometry === undefined) {
        trackFrame(state.liquid.particles, frame, state.positions);
        geometry = liquidGeometry(state.positions, state.liquid.spacing as number);
        if (state.cache.size >= LIQUID_CACHE_FRAMES) {
          const [oldest, old] = state.cache.entries().next().value as [
            number,
            THREE.BufferGeometry | null,
          ];
          old?.dispose();
          state.cache.delete(oldest);
        }
        state.cache.set(frame, geometry);
      }
      state.mesh.geometry = geometry ?? new THREE.BufferGeometry();
    }
  };

  const apply = (time: number) => {
    const sample = sampleAt(playback.times, time);
    applyLinks(sample);
    applyParts(sample);
    applyLiquids(sample);
    for (const { mesh, track } of fixtures) {
      if (!track) continue;
      const { index, next, alpha } = sample;
      mesh.position.set(
        ...([0, 1, 2].map((axis) => {
          const a = track[index * 3 + axis];
          const b = track[next * 3 + axis];
          return a + (b - a) * alpha;
        }) as [number, number, number]),
      );
    }
    if (grip && playback.grip) {
      const { index, next, alpha } = sample;
      grip.position.set(
        ...([0, 1, 2].map((axis) => {
          const a = playback.grip![index * 3 + axis];
          const b = playback.grip![next * 3 + axis];
          return a + (b - a) * alpha;
        }) as [number, number, number]),
      );
    }
  };

  const dispose = () => {
    for (const link of links) {
      link.node.position.copy(link.position);
      link.node.quaternion.copy(link.quaternion);
      link.node.updateMatrix();
      link.node.updateMatrixWorld(true);
    }
    for (const state of parts) {
      for (const meshState of state.meshes) {
        const geometry = meshState.mesh.geometry;
        const positionAttribute = geometry.getAttribute("position") as THREE.BufferAttribute;
        (positionAttribute.array as Float32Array).set(meshState.restPositions);
        positionAttribute.needsUpdate = true;
        const normal = geometry.getAttribute("normal") as THREE.BufferAttribute | undefined;
        if (normal && meshState.restNormals) {
          (normal.array as Float32Array).set(meshState.restNormals);
          normal.needsUpdate = true;
        }
        geometry.computeBoundingBox();
        geometry.computeBoundingSphere();
        meshState.mesh.frustumCulled = meshState.frustumCulled;
      }
    }
    for (const object of hiddenRest) object.visible = true;
    for (const line of hiddenLines) line.visible = true;
    for (const state of liquids) {
      for (const geometry of state.cache.values()) geometry?.dispose();
      state.cache.clear();
    }
    restCopy?.removeFromParent();
    for (const object of added) {
      object.removeFromParent();
      object.traverse((child) => {
        if (child instanceof THREE.Mesh) {
          child.geometry.dispose();
          const material = child.material as THREE.Material | THREE.Material[];
          (Array.isArray(material) ? material : [material]).forEach((entry) => entry.dispose());
        }
      });
    }
  };

  apply(0);
  return { apply, dispose, unmatchedVertices, motionBounds };
}

/**
 * The world box the run sweeps: the rest model's box (asset frame) shifted by the extremes of
 * the rigid bodies' displacement, joined with the deformable and grip tracks' boxes.
 */
export function playbackEnvelope(
  root: THREE.Object3D,
  rootInverse: THREE.Matrix4,
  playback: DecodedPlayback,
): THREE.Box3 {
  const rest = new THREE.Box3().setFromObject(root).applyMatrix4(rootInverse);
  const envelope = new THREE.Box3();
  if (!rest.isEmpty()) {
    const low = new THREE.Vector3();
    const high = new THREE.Vector3();
    for (const body of playback.bodies) {
      for (let f = 0; f < playback.frameCount; f += 1) {
        for (let axis = 0; axis < 3; axis += 1) {
          const shift = body.position[f * 3 + axis] - body.position[axis];
          low.setComponent(axis, Math.min(low.getComponent(axis), shift));
          high.setComponent(axis, Math.max(high.getComponent(axis), shift));
        }
      }
    }
    envelope.union(new THREE.Box3(rest.min.clone().add(low), rest.max.clone().add(high)));
  }
  // Liquids ride in their container (a few escaped particles would only zoom the view out).
  for (const track of playback.deformables.map((part) => part.nodes)) {
    if (track.count === 0) continue;
    const origin = new THREE.Vector3(...track.origin);
    envelope.union(
      new THREE.Box3(origin, origin.clone().add(new THREE.Vector3(...track.scale).multiplyScalar(65534))),
    );
  }
  if (playback.grip) {
    for (let f = 0; f < playback.frameCount; f += 1) {
      envelope.expandByPoint(
        new THREE.Vector3(playback.grip[f * 3], playback.grip[f * 3 + 1], playback.grip[f * 3 + 2]),
      );
    }
  }
  // Fixtures and the resting copy are part of the scene the run plays in.
  for (const { fixture, track } of playback.fixtures) {
    const reach = fixture.radius_m ?? Math.max(...(fixture.size_m ?? [0, 0, 0])) / 2;
    const size = new THREE.Vector3(reach, reach, reach).multiplyScalar(2);
    const frames = track ? [0, playback.frameCount - 1] : [];
    const centers = frames.map(
      (f) => new THREE.Vector3(track![f * 3], track![f * 3 + 1], track![f * 3 + 2]),
    );
    if (fixture.position_m) centers.push(new THREE.Vector3(...fixture.position_m));
    for (const center of centers) {
      envelope.union(new THREE.Box3().setFromCenterAndSize(center, size));
    }
  }
  const restPose = playback.document.rest_copy;
  if (restPose && !rest.isEmpty()) {
    const shift = new THREE.Vector3(...restPose.translation_m);
    envelope.union(new THREE.Box3(rest.min.clone().add(shift), rest.max.clone().add(shift)));
  }
  return envelope.applyMatrix4(root.matrixWorld);
}

/** A fixture's geometry in its own frame; a cylinder runs along local Z. */
function fixtureGeometry(fixture: PlaybackFixture): THREE.BufferGeometry | null {
  if (fixture.shape === "box" && fixture.size_m) {
    return new THREE.BoxGeometry(...fixture.size_m);
  }
  if (fixture.shape === "sphere" && fixture.radius_m) {
    return new THREE.SphereGeometry(fixture.radius_m, 32, 16);
  }
  if (fixture.shape === "cylinder" && fixture.radius_m && fixture.height_m) {
    const radius = fixture.radius_m;
    return new THREE.CylinderGeometry(radius, radius, fixture.height_m, 32).rotateX(Math.PI / 2);
  }
  return null;
}

/** Write a mesh's vertices from the part's render points, with smooth normals per point. */
function writeMesh(
  state: MeshState,
  points: Float32Array,
  normalSums: Float32Array,
  rootInverse: THREE.Matrix4,
  meshToRoot: THREE.Matrix4,
  rootToMesh: THREE.Matrix4,
): void {
  const geometry = state.mesh.geometry;
  const positionAttribute = geometry.getAttribute("position") as THREE.BufferAttribute;
  const out = positionAttribute.array as Float32Array;
  relativeMatrix(state.mesh, rootInverse, meshToRoot);
  rootToMesh.copy(meshToRoot).invert();
  const e = rootToMesh.elements;
  const map = state.vertexPoint;
  for (let v = 0; v < map.length; v += 1) {
    const p = map[v];
    if (p < 0) continue;
    const x = points[p * 3];
    const y = points[p * 3 + 1];
    const z = points[p * 3 + 2];
    out[v * 3] = e[0] * x + e[4] * y + e[8] * z + e[12];
    out[v * 3 + 1] = e[1] * x + e[5] * y + e[9] * z + e[13];
    out[v * 3 + 2] = e[2] * x + e[6] * y + e[10] * z + e[14];
  }
  positionAttribute.needsUpdate = true;

  const normalAttribute = geometry.getAttribute("normal") as THREE.BufferAttribute | undefined;
  if (!normalAttribute) return;
  // Area-weighted face normals summed per render point, so seams and the non-indexed triangle
  // soup the USD loader builds still shade smoothly.
  normalSums.fill(0);
  const index = geometry.index;
  const triangles = index ? index.count / 3 : positionAttribute.count / 3;
  const corner = (t: number, c: number) => (index ? index.getX(t * 3 + c) : t * 3 + c);
  for (let t = 0; t < triangles; t += 1) {
    const a = corner(t, 0);
    const b = corner(t, 1);
    const c = corner(t, 2);
    const ax = out[a * 3];
    const ay = out[a * 3 + 1];
    const az = out[a * 3 + 2];
    const ux = out[b * 3] - ax;
    const uy = out[b * 3 + 1] - ay;
    const uz = out[b * 3 + 2] - az;
    const vx = out[c * 3] - ax;
    const vy = out[c * 3 + 1] - ay;
    const vz = out[c * 3 + 2] - az;
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    for (const vertex of [a, b, c]) {
      const p = map[vertex];
      if (p < 0) continue;
      normalSums[p * 3] += nx;
      normalSums[p * 3 + 1] += ny;
      normalSums[p * 3 + 2] += nz;
    }
  }
  const normals = normalAttribute.array as Float32Array;
  for (let v = 0; v < map.length; v += 1) {
    const p = map[v];
    if (p < 0) continue;
    const x = normalSums[p * 3];
    const y = normalSums[p * 3 + 1];
    const z = normalSums[p * 3 + 2];
    const length = Math.hypot(x, y, z) || 1;
    normals[v * 3] = x / length;
    normals[v * 3 + 1] = y / length;
    normals[v * 3 + 2] = z / length;
  }
  normalAttribute.needsUpdate = true;
}

function liquidGeometry(positions: Float32Array, spacing: number): THREE.BufferGeometry | null {
  const grid = splatParticleField(positions, spacing, { cell: spacing * LIQUID_CELL_SPACINGS });
  if (!grid) return null;
  const geometry = isosurfaceGeometry(grid);
  if (!geometry.index || geometry.index.count === 0) return null;
  smoothSurface(geometry, 2);
  return geometry;
}
