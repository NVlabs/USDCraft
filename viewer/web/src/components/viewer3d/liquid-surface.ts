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
import { edgeTable, triTable } from "three/addons/objects/MarchingCubes.js";

import type { PhysicsLiquid } from "@/lib/types";
import { originToMatrix4, type UrdfSpec } from "./urdf-parser";

/** Kernel radius in particle spacings; wide enough that a particle lattice reads as one body. */
const KERNEL_RADIUS_SPACINGS = 2;
/** Default grid cell in particle spacings. */
const CELL_SPACINGS = 0.5;
/** Grid nodes above which the cell grows, keeping a large liquid cheap to mesh. */
const MAX_GRID_NODES = 2_500_000;
/** Liquids at or above this authored opacity still read as liquid, not paint. */
const MAX_DISPLAY_OPACITY = 0.82;
const DEFAULT_LIQUID_COLOR: [number, number, number] = [0.3, 0.55, 0.9];

/** The three.js addon declares these as arrays of arrays; at runtime they are flat tables. */
const EDGE_TABLE = edgeTable as unknown as Int32Array;
const TRI_TABLE = triTable as unknown as Int32Array;

export type ScalarGrid = {
  origin: [number, number, number];
  cell: number;
  dims: [number, number, number];
  /** Index `x + nx * (y + ny * z)`. */
  values: Float32Array;
};

/**
 * A density field of the particles, normalized so a filled particle lattice reads ~1 inside.
 *
 * Each particle adds the kernel `(1 - r²/R²)²` within `R`. For a lattice of spacing `s` the
 * interior sum is ~`(4π R³ / s³) · 8/105`, so dividing by it puts the 0.5 level about half a
 * spacing beyond the outer particle centres: the boundary of the particles' own volume, which is
 * where a flat free surface lies at the declared surface height. `ceiling` cuts the field off
 * above that height so an uneven top layer still meshes flat.
 */
export function splatParticleField(
  positions: ArrayLike<number>,
  spacing: number,
  options: { cell?: number; maxNodes?: number; ceiling?: number | null } = {},
): ScalarGrid | null {
  const count = Math.floor(positions.length / 3);
  if (count === 0 || !(spacing > 0)) {
    return null;
  }
  const radius = spacing * KERNEL_RADIUS_SPACINGS;
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let index = 0; index < count; index += 1) {
    for (let axis = 0; axis < 3; axis += 1) {
      const value = positions[index * 3 + axis];
      min[axis] = Math.min(min[axis], value);
      max[axis] = Math.max(max[axis], value);
    }
  }
  const pad = radius * 1.1;
  const extent = [0, 1, 2].map((axis) => max[axis] - min[axis] + 2 * pad);
  let cell = options.cell ?? spacing * CELL_SPACINGS;
  const maxNodes = options.maxNodes ?? MAX_GRID_NODES;
  const nodesFor = (size: number) =>
    extent.reduce((total, length) => total * (Math.ceil(length / size) + 1), 1);
  while (nodesFor(cell) > maxNodes) {
    cell *= 1.25;
  }
  const dims = extent.map((length) => Math.ceil(length / cell) + 1) as [number, number, number];
  const origin = [min[0] - pad, min[1] - pad, min[2] - pad] as [number, number, number];
  const [nx, ny, nz] = dims;
  const values = new Float32Array(nx * ny * nz);
  const radius2 = radius * radius;
  const reach = Math.ceil(radius / cell);
  for (let index = 0; index < count; index += 1) {
    const px = positions[index * 3];
    const py = positions[index * 3 + 1];
    const pz = positions[index * 3 + 2];
    const cx = Math.round((px - origin[0]) / cell);
    const cy = Math.round((py - origin[1]) / cell);
    const cz = Math.round((pz - origin[2]) / cell);
    for (let z = Math.max(0, cz - reach); z <= Math.min(nz - 1, cz + reach); z += 1) {
      const dz = origin[2] + z * cell - pz;
      for (let y = Math.max(0, cy - reach); y <= Math.min(ny - 1, cy + reach); y += 1) {
        const dy = origin[1] + y * cell - py;
        const row = nx * (y + ny * z);
        for (let x = Math.max(0, cx - reach); x <= Math.min(nx - 1, cx + reach); x += 1) {
          const dx = origin[0] + x * cell - px;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < radius2) {
            const falloff = 1 - d2 / radius2;
            values[row + x] += falloff * falloff;
          }
        }
      }
    }
  }
  const interior = ((4 * Math.PI * radius ** 3) / spacing ** 3) * (8 / 105);
  const ceiling = options.ceiling;
  for (let z = 0; z < nz; z += 1) {
    // Above the declared surface the field fades to nothing within one cell.
    const height = origin[2] + z * cell;
    const cap = ceiling == null ? 1 : THREE.MathUtils.clamp((ceiling - height) / cell + 0.5, 0, 1);
    const scale = cap / interior;
    for (let offset = z * nx * ny, end = offset + nx * ny; offset < end; offset += 1) {
      values[offset] *= scale;
    }
  }
  return { origin, cell, dims, values };
}

// Each cube edge as (corner offset, axis), in the classic marching-cubes edge order.
const EDGE_CORNERS: ReadonlyArray<readonly [number, number, number, number]> = [
  [0, 0, 0, 0], [1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 0, 1],
  [0, 0, 1, 0], [1, 0, 1, 1], [0, 1, 1, 0], [0, 0, 1, 1],
  [0, 0, 0, 2], [1, 0, 0, 2], [1, 1, 0, 2], [0, 1, 0, 2],
];
const CUBE_CORNERS: ReadonlyArray<readonly [number, number, number]> = [
  [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
];

/**
 * The closed isosurface `field = iso` as an indexed geometry with outward normals (the field
 * is larger inside). Vertices on shared cube edges are shared.
 */
export function isosurfaceGeometry(grid: ScalarGrid, iso = 0.5): THREE.BufferGeometry {
  const { origin, cell, dims, values } = grid;
  const [nx, ny, nz] = dims;
  const at = (x: number, y: number, z: number) => values[x + nx * (y + ny * z)];
  const gradient = (x: number, y: number, z: number, axis: number) => {
    const step = [0, 0, 0];
    step[axis] = 1;
    const coords = [x, y, z];
    const lo = Math.max(0, coords[axis] - 1);
    const hi = Math.min(dims[axis] - 1, coords[axis] + 1);
    const low = [x, y, z];
    const high = [x, y, z];
    low[axis] = lo;
    high[axis] = hi;
    return (at(high[0], high[1], high[2]) - at(low[0], low[1], low[2])) / Math.max(1, hi - lo);
  };
  const positions: number[] = [];
  const normals: number[] = [];
  const indices: number[] = [];
  const edgeVertices = new Map<number, number>();
  const corner = new Float32Array(8);
  const cubeEdges = new Int32Array(12);

  const edgeVertex = (x: number, y: number, z: number, axis: number): number => {
    const key = (x + nx * (y + ny * z)) * 3 + axis;
    const known = edgeVertices.get(key);
    if (known !== undefined) {
      return known;
    }
    const x2 = axis === 0 ? x + 1 : x;
    const y2 = axis === 1 ? y + 1 : y;
    const z2 = axis === 2 ? z + 1 : z;
    const a = at(x, y, z);
    const b = at(x2, y2, z2);
    const t = a === b ? 0.5 : THREE.MathUtils.clamp((iso - a) / (b - a), 0, 1);
    positions.push(
      origin[0] + (x + (x2 - x) * t) * cell,
      origin[1] + (y + (y2 - y) * t) * cell,
      origin[2] + (z + (z2 - z) * t) * cell,
    );
    const normal = new THREE.Vector3();
    for (let axisIndex = 0; axisIndex < 3; axisIndex += 1) {
      const g =
        gradient(x, y, z, axisIndex) * (1 - t) + gradient(x2, y2, z2, axisIndex) * t;
      normal.setComponent(axisIndex, -g);
    }
    if (normal.lengthSq() === 0) {
      normal.set(0, 0, 1);
    }
    normal.normalize();
    normals.push(normal.x, normal.y, normal.z);
    const index = positions.length / 3 - 1;
    edgeVertices.set(key, index);
    return index;
  };

  for (let z = 0; z < nz - 1; z += 1) {
    for (let y = 0; y < ny - 1; y += 1) {
      for (let x = 0; x < nx - 1; x += 1) {
        let cubeIndex = 0;
        for (let c = 0; c < 8; c += 1) {
          const [ox, oy, oz] = CUBE_CORNERS[c];
          corner[c] = at(x + ox, y + oy, z + oz);
          if (corner[c] < iso) {
            cubeIndex |= 1 << c;
          }
        }
        const edges = EDGE_TABLE[cubeIndex];
        if (edges === 0) {
          continue;
        }
        for (let e = 0; e < 12; e += 1) {
          if (edges & (1 << e)) {
            const [ox, oy, oz, axis] = EDGE_CORNERS[e];
            cubeEdges[e] = edgeVertex(x + ox, y + oy, z + oz, axis);
          }
        }
        const base = cubeIndex << 4;
        for (let t = 0; TRI_TABLE[base + t] !== -1 && t < 16; t += 3) {
          // With corners below iso flagged, the table's winding faces away from the inside.
          indices.push(
            cubeEdges[TRI_TABLE[base + t]],
            cubeEdges[TRI_TABLE[base + t + 1]],
            cubeEdges[TRI_TABLE[base + t + 2]],
          );
        }
      }
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
  geometry.setIndex(indices);
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  return geometry;
}

/**
 * Taubin smoothing (alternating shrink and inflate passes, so the volume holds): it rounds off
 * the lattice steps a cubic particle packing leaves on a curved wall, then recomputes normals.
 */
export function smoothSurface(geometry: THREE.BufferGeometry, iterations = 4): void {
  const index = geometry.index;
  const position = geometry.getAttribute("position") as THREE.BufferAttribute;
  if (!index || iterations <= 0) {
    return;
  }
  const count = position.count;
  const neighbours: Array<Set<number>> = Array.from({ length: count }, () => new Set<number>());
  for (let i = 0; i < index.count; i += 3) {
    const a = index.getX(i);
    const b = index.getX(i + 1);
    const c = index.getX(i + 2);
    neighbours[a].add(b).add(c);
    neighbours[b].add(a).add(c);
    neighbours[c].add(a).add(b);
  }
  const values = position.array as Float32Array;
  const next = new Float32Array(values.length);
  const pass = (factor: number) => {
    for (let v = 0; v < count; v += 1) {
      const around = neighbours[v];
      for (let axis = 0; axis < 3; axis += 1) {
        const own = values[v * 3 + axis];
        if (around.size === 0) {
          next[v * 3 + axis] = own;
          continue;
        }
        let sum = 0;
        for (const n of around) {
          sum += values[n * 3 + axis];
        }
        next[v * 3 + axis] = own + factor * (sum / around.size - own);
      }
    }
    values.set(next);
  };
  for (let iteration = 0; iteration < iterations; iteration += 1) {
    pass(0.5);
    pass(-0.53);
  }
  position.needsUpdate = true;
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
}

/** The liquid body in the asset frame, or null without particles. */
export function liquidBodyGeometry(liquid: PhysicsLiquid): THREE.BufferGeometry | null {
  const spacing = liquid.render_spacing_m ?? liquid.particle_spacing_m;
  if (!spacing || liquid.positions.length < 3) {
    return null;
  }
  const grid = splatParticleField(liquid.positions, spacing, {
    ceiling: liquid.surface_height_m,
  });
  if (!grid) {
    return null;
  }
  const geometry = isosurfaceGeometry(grid);
  if (!geometry.index || geometry.index.count === 0) {
    return null;
  }
  smoothSurface(geometry);
  return geometry;
}

/** Authored liquid opacity, capped so even an opaque-authored liquid reads as liquid. */
export function liquidDisplayOpacity(opacity: number | null): number {
  const authored = opacity == null || !Number.isFinite(opacity) ? 1 : opacity;
  return THREE.MathUtils.clamp(authored, 0.25, MAX_DISPLAY_OPACITY);
}

export function createLiquidMaterial(liquid: PhysicsLiquid): THREE.MeshPhysicalMaterial {
  const [r, g, b] = liquid.color ?? DEFAULT_LIQUID_COLOR;
  return new THREE.MeshPhysicalMaterial({
    name: `liquid:${liquid.liquid ?? liquid.name}`,
    color: new THREE.Color(r, g, b),
    roughness: THREE.MathUtils.clamp(liquid.roughness ?? 0.05, 0.02, 1),
    metalness: 0,
    ior: THREE.MathUtils.clamp(liquid.ior ?? 1.33, 1, 2.333),
    clearcoat: 0.6,
    clearcoatRoughness: 0.08,
    transparent: true,
    opacity: liquidDisplayOpacity(liquid.opacity),
    depthWrite: true,
  });
}

/**
 * A link's world matrix at the rest pose (every joint at zero), relative to the asset root:
 * the product of the joint origins from the root link down to `linkName`.
 */
export function restLinkMatrix(spec: UrdfSpec, linkName: string): THREE.Matrix4 {
  const parentJoint = new Map(spec.joints.map((joint) => [joint.child, joint]));
  const chain: THREE.Matrix4[] = [];
  const visited = new Set<string>();
  let current = linkName;
  while (!visited.has(current)) {
    visited.add(current);
    const joint = parentJoint.get(current);
    if (!joint) {
      break;
    }
    chain.push(originToMatrix4(joint.origin));
    current = joint.parent;
  }
  const matrix = new THREE.Matrix4();
  for (let index = chain.length - 1; index >= 0; index -= 1) {
    matrix.multiply(chain[index]);
  }
  return matrix;
}

/** The URDF link that holds a liquid: its declared container, else the container prim's name. */
export function liquidContainerLink(liquid: PhysicsLiquid, spec: UrdfSpec): string | null {
  const names = new Set(spec.links.map((link) => link.name));
  if (liquid.container && names.has(liquid.container)) {
    return liquid.container;
  }
  const primName = liquid.container_prim?.split("/").filter(Boolean).pop();
  if (!primName) {
    return null;
  }
  const byIdentifier = spec.links.filter(
    (link) => link.name.replace(/[^A-Za-z0-9_]/g, "_") === primName,
  );
  return byIdentifier.length === 1 ? byIdentifier[0].name : null;
}

/**
 * Mesh each liquid and hang it on its container's link group, expressed in that link's rest
 * frame so it follows the container through joint motion. Returns the attached meshes.
 */
export function attachLiquidBodies(
  robot: THREE.Object3D,
  spec: UrdfSpec,
  liquids: readonly PhysicsLiquid[],
): THREE.Mesh[] {
  const attached: THREE.Mesh[] = [];
  for (const liquid of liquids) {
    const linkName = liquidContainerLink(liquid, spec);
    const linkGroup = linkName ? robot.getObjectByName(`link:${linkName}`) : null;
    if (!linkName || !linkGroup) {
      continue;
    }
    const geometry = liquidBodyGeometry(liquid);
    if (!geometry) {
      continue;
    }
    geometry.applyMatrix4(restLinkMatrix(spec, linkName).invert());
    const mesh = new THREE.Mesh(geometry, createLiquidMaterial(liquid));
    mesh.name = `liquid:${liquid.name}`;
    mesh.userData.usdcraftLiquid = true;
    mesh.userData.usdcraftLinkName = linkName;
    // Drawn after the opaque container so its walls occlude the liquid correctly.
    mesh.renderOrder = 2;
    linkGroup.add(mesh);
    attached.push(mesh);
  }
  return attached;
}
