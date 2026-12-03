// Liquid isosurface, transpiled from viewer/web/src/components/viewer3d/liquid-surface.ts (USDCraft Viewer):
// particles -> density field -> marching cubes -> smoothed surface.
import * as THREE from "three";
import { edgeTable, triTable } from "three/addons/objects/MarchingCubes.js";
const KERNEL_RADIUS_SPACINGS = 2;
const CELL_SPACINGS = 0.5;
const MAX_GRID_NODES = 25e5;
const MAX_DISPLAY_OPACITY = 0.82;
const DEFAULT_LIQUID_COLOR = [0.3, 0.55, 0.9];
const EDGE_TABLE = edgeTable;
const TRI_TABLE = triTable;
function splatParticleField(positions, spacing, options = {}) {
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
  const nodesFor = (size) => extent.reduce((total, length) => total * (Math.ceil(length / size) + 1), 1);
  while (nodesFor(cell) > maxNodes) {
    cell *= 1.25;
  }
  const dims = extent.map((length) => Math.ceil(length / cell) + 1);
  const origin = [min[0] - pad, min[1] - pad, min[2] - pad];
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
  const interior = 4 * Math.PI * radius ** 3 / spacing ** 3 * (8 / 105);
  const ceiling = options.ceiling;
  for (let z = 0; z < nz; z += 1) {
    const height = origin[2] + z * cell;
    const cap = ceiling == null ? 1 : THREE.MathUtils.clamp((ceiling - height) / cell + 0.5, 0, 1);
    const scale = cap / interior;
    for (let offset = z * nx * ny, end = offset + nx * ny; offset < end; offset += 1) {
      values[offset] *= scale;
    }
  }
  return { origin, cell, dims, values };
}
const EDGE_CORNERS = [
  [0, 0, 0, 0],
  [1, 0, 0, 1],
  [0, 1, 0, 0],
  [0, 0, 0, 1],
  [0, 0, 1, 0],
  [1, 0, 1, 1],
  [0, 1, 1, 0],
  [0, 0, 1, 1],
  [0, 0, 0, 2],
  [1, 0, 0, 2],
  [1, 1, 0, 2],
  [0, 1, 0, 2]
];
const CUBE_CORNERS = [
  [0, 0, 0],
  [1, 0, 0],
  [1, 1, 0],
  [0, 1, 0],
  [0, 0, 1],
  [1, 0, 1],
  [1, 1, 1],
  [0, 1, 1]
];
function isosurfaceGeometry(grid, iso = 0.5) {
  const { origin, cell, dims, values } = grid;
  const [nx, ny, nz] = dims;
  const at = (x, y, z) => values[x + nx * (y + ny * z)];
  const gradient = (x, y, z, axis) => {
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
  const positions = [];
  const normals = [];
  const indices = [];
  const edgeVertices = /* @__PURE__ */ new Map();
  const corner = new Float32Array(8);
  const cubeEdges = new Int32Array(12);
  const edgeVertex = (x, y, z, axis) => {
    const key = (x + nx * (y + ny * z)) * 3 + axis;
    const known = edgeVertices.get(key);
    if (known !== void 0) {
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
      origin[2] + (z + (z2 - z) * t) * cell
    );
    const normal = new THREE.Vector3();
    for (let axisIndex = 0; axisIndex < 3; axisIndex += 1) {
      const g = gradient(x, y, z, axisIndex) * (1 - t) + gradient(x2, y2, z2, axisIndex) * t;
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
          if (edges & 1 << e) {
            const [ox, oy, oz, axis] = EDGE_CORNERS[e];
            cubeEdges[e] = edgeVertex(x + ox, y + oy, z + oz, axis);
          }
        }
        const base = cubeIndex << 4;
        for (let t = 0; TRI_TABLE[base + t] !== -1 && t < 16; t += 3) {
          indices.push(
            cubeEdges[TRI_TABLE[base + t]],
            cubeEdges[TRI_TABLE[base + t + 1]],
            cubeEdges[TRI_TABLE[base + t + 2]]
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
function smoothSurface(geometry, iterations = 4) {
  const index = geometry.index;
  const position = geometry.getAttribute("position");
  if (!index || iterations <= 0) {
    return;
  }
  const count = position.count;
  const neighbours = Array.from({ length: count }, () => /* @__PURE__ */ new Set());
  for (let i = 0; i < index.count; i += 3) {
    const a = index.getX(i);
    const b = index.getX(i + 1);
    const c = index.getX(i + 2);
    neighbours[a].add(b).add(c);
    neighbours[b].add(a).add(c);
    neighbours[c].add(a).add(b);
  }
  const values = position.array;
  const next = new Float32Array(values.length);
  const pass = (factor) => {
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
export {
  isosurfaceGeometry,
  smoothSurface,
  splatParticleField
};
