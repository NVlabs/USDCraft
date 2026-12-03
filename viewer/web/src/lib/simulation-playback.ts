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

/**
 * The Viewer's simulation playback format (`usdcraft/simulation/playback.py`): decoding
 * `playback.json` + `playback.bin` into typed tracks, sampling them at a time, and the playback
 * clock. Pure (no three.js scene access) so it is unit-tested; the viewport binding lives in
 * `components/viewer3d/simulation-player.ts`.
 */

export const PLAYBACK_FORMAT = "usdcraft.sim_playback.v1";

export type PlaybackBlock = {
  offset: number;
  dtype: "float32" | "int16" | "uint32";
  shape: number[];
};

export type QuantizedBlock = PlaybackBlock & {
  origin: [number, number, number];
  scale: [number, number, number];
};

export type PlaybackDocument = {
  format: string;
  sim_id?: string;
  scenario: string | null;
  probe?: Record<string, unknown> | null;
  status: string | null;
  failure: unknown;
  versions: Record<string, string>;
  grip_target: string | null;
  observations: Record<string, number | string | boolean | null>;
  table: { center_m: [number, number, number]; normal: [number, number, number]; size_m: number };
  frame_count: number;
  duration_s: number;
  fps: number;
  frames: PlaybackBlock;
  bodies: Array<{
    path: string;
    name: string;
    position: PlaybackBlock;
    quaternion_xyzw: PlaybackBlock;
  }>;
  deformables: Array<{
    path: string;
    name: string;
    kind: string;
    node_count: number;
    nodes: QuantizedBlock;
    meshes: Array<{
      path: string;
      point_count: number;
      follow: "barycentric" | "offset";
      rest_points: PlaybackBlock;
      indices: PlaybackBlock;
      weights: PlaybackBlock;
    }>;
  }>;
  liquids: Array<{
    path: string;
    container: string | null;
    particle_count: number;
    spacing_m: number | null;
    particles: QuantizedBlock;
  }>;
  grip: { position: PlaybackBlock } | null;
  /** What the test puts beside the asset; absent in playbacks written before fixtures. */
  fixtures?: PlaybackFixture[];
  /** liquid_carry_pour's resting copy of the asset, as a pose of the model. */
  rest_copy?: {
    translation_m: [number, number, number];
    orientation_xyzw: [number, number, number, number];
  } | null;
  bin_bytes: number;
};

/** A test fixture: a box (`size_m`), sphere (`radius_m`) or cylinder along its local Z. */
export type PlaybackFixture = {
  name: string;
  shape: "box" | "sphere" | "cylinder";
  color: [number, number, number];
  opacity: number;
  orientation_xyzw: [number, number, number, number];
  size_m?: [number, number, number];
  radius_m?: number;
  height_m?: number;
  /** A fixed place, or `position`, a track (F, 3), for one that moves. */
  position_m?: [number, number, number];
  position?: PlaybackBlock;
};

export type QuantizedTrack = {
  data: Int16Array;
  /** Values per frame (`count * 3`). */
  stride: number;
  count: number;
  origin: [number, number, number];
  scale: [number, number, number];
};

export type PlaybackMesh = {
  path: string;
  pointCount: number;
  follow: "barycentric" | "offset";
  rest: Float32Array;
  indices: Uint32Array;
  weights: Float32Array;
  /** Nodes per point. */
  k: number;
};

export type DecodedPlayback = {
  document: PlaybackDocument;
  times: Float32Array;
  frameCount: number;
  duration: number;
  bodies: Array<{ path: string; name: string; position: Float32Array; quaternion: Float32Array }>;
  deformables: Array<{
    path: string;
    name: string;
    kind: string;
    nodes: QuantizedTrack;
    meshes: PlaybackMesh[];
  }>;
  liquids: Array<{
    path: string;
    container: string | null;
    spacing: number | null;
    particles: QuantizedTrack;
  }>;
  grip: Float32Array | null;
  fixtures: Array<{ fixture: PlaybackFixture; track: Float32Array | null }>;
};

function blockView(buffer: ArrayBuffer, block: PlaybackBlock): Float32Array | Int16Array | Uint32Array {
  const count = block.shape.reduce((total, size) => total * size, 1);
  const bytes = block.dtype === "int16" ? 2 : 4;
  if (block.offset < 0 || block.offset % bytes !== 0 || block.offset + count * bytes > buffer.byteLength) {
    throw new Error(`playback block out of range (offset ${block.offset}, ${count} × ${block.dtype})`);
  }
  if (block.dtype === "float32") return new Float32Array(buffer, block.offset, count);
  if (block.dtype === "int16") return new Int16Array(buffer, block.offset, count);
  return new Uint32Array(buffer, block.offset, count);
}

function float32(buffer: ArrayBuffer, block: PlaybackBlock): Float32Array {
  if (block.dtype !== "float32") throw new Error(`expected float32, got ${block.dtype}`);
  return blockView(buffer, block) as Float32Array;
}

function quantized(buffer: ArrayBuffer, block: QuantizedBlock): QuantizedTrack {
  if (block.dtype !== "int16") throw new Error(`expected int16, got ${block.dtype}`);
  const count = block.shape[1] ?? 0;
  return {
    data: blockView(buffer, block) as Int16Array,
    stride: count * 3,
    count,
    origin: block.origin,
    scale: block.scale,
  };
}

/** Typed views over one playback; throws on a foreign format or an out-of-range block. */
export function decodePlayback(document: PlaybackDocument, buffer: ArrayBuffer): DecodedPlayback {
  if (document.format !== PLAYBACK_FORMAT) {
    throw new Error(`unsupported playback format ${String(document.format)}`);
  }
  const times = float32(buffer, document.frames);
  if (times.length === 0) throw new Error("playback has no frames");
  return {
    document,
    times,
    frameCount: times.length,
    duration: times[times.length - 1] - times[0],
    bodies: document.bodies.map((body) => ({
      path: body.path,
      name: body.name,
      position: float32(buffer, body.position),
      quaternion: float32(buffer, body.quaternion_xyzw),
    })),
    deformables: document.deformables.map((part) => ({
      path: part.path,
      name: part.name,
      kind: part.kind,
      nodes: quantized(buffer, part.nodes),
      meshes: part.meshes.map((mesh) => {
        const indices = blockView(buffer, mesh.indices) as Uint32Array;
        return {
          path: mesh.path,
          pointCount: mesh.point_count,
          follow: mesh.follow,
          rest: float32(buffer, mesh.rest_points),
          indices,
          weights: float32(buffer, mesh.weights),
          k: mesh.indices.shape[1] ?? 1,
        };
      }),
    })),
    liquids: document.liquids.map((liquid) => ({
      path: liquid.path,
      container: liquid.container,
      spacing: liquid.spacing_m,
      particles: quantized(buffer, liquid.particles),
    })),
    grip: document.grip ? float32(buffer, document.grip.position) : null,
    fixtures: (document.fixtures ?? []).map((fixture) => ({
      fixture,
      track: fixture.position ? float32(buffer, fixture.position) : null,
    })),
  };
}

export type FrameSample = {
  /** The frame at or before the time. */
  index: number;
  /** The frame after it (equal at the ends). */
  next: number;
  /** Interpolation weight of `next`, 0..1. */
  alpha: number;
};

/** Where `time` (seconds from the first frame) falls between frames; clamped to the run. */
export function sampleAt(times: Float32Array, time: number): FrameSample {
  const last = times.length - 1;
  const t = times[0] + time;
  if (last <= 0 || t <= times[0]) return { index: 0, next: 0, alpha: 0 };
  if (t >= times[last]) return { index: last, next: last, alpha: 0 };
  let low = 0;
  let high = last;
  while (high - low > 1) {
    const middle = (low + high) >> 1;
    if (times[middle] <= t) low = middle;
    else high = middle;
  }
  const span = times[high] - times[low];
  return { index: low, next: high, alpha: span > 0 ? (t - times[low]) / span : 0 };
}

/** A body's interpolated position and (normalized, shortest-path) quaternion x y z w. */
export function bodyPoseAt(
  body: { position: Float32Array; quaternion: Float32Array },
  sample: FrameSample,
  position: Float64Array | number[],
  quaternion: Float64Array | number[],
): void {
  const { index, next, alpha } = sample;
  for (let axis = 0; axis < 3; axis += 1) {
    const a = body.position[index * 3 + axis];
    const b = body.position[next * 3 + axis];
    position[axis] = a + (b - a) * alpha;
  }
  let dot = 0;
  for (let axis = 0; axis < 4; axis += 1) {
    dot += body.quaternion[index * 4 + axis] * body.quaternion[next * 4 + axis];
  }
  const sign = dot < 0 ? -1 : 1;
  let norm = 0;
  for (let axis = 0; axis < 4; axis += 1) {
    const a = body.quaternion[index * 4 + axis];
    const b = sign * body.quaternion[next * 4 + axis];
    quaternion[axis] = a + (b - a) * alpha;
    norm += quaternion[axis] * quaternion[axis];
  }
  norm = Math.sqrt(norm) || 1;
  for (let axis = 0; axis < 4; axis += 1) quaternion[axis] /= norm;
}

/** Dequantized, interpolated positions of a quantized track (`count * 3` floats) into `out`. */
export function trackPositionsAt(track: QuantizedTrack, sample: FrameSample, out: Float32Array): void {
  const { data, stride, origin, scale } = track;
  const a = sample.index * stride;
  const b = sample.next * stride;
  const alpha = sample.alpha;
  for (let i = 0; i < stride; i += 1) {
    const axis = i % 3;
    const qa = data[a + i] + 32767;
    const qb = data[b + i] + 32767;
    out[i] = origin[axis] + (qa + (qb - qa) * alpha) * scale[axis];
  }
}

/** A track's positions at one frame (no interpolation). */
export function trackFrame(track: QuantizedTrack, frame: number, out: Float32Array): void {
  trackPositionsAt(track, { index: frame, next: frame, alpha: 0 }, out);
}

/**
 * A render mesh's points (`pointCount * 3`, asset frame) from the current and rest node
 * positions: `barycentric` is the weighted sum of nodes, `offset` the rest point plus the
 * weighted node displacement.
 */
export function meshPointsAt(
  mesh: PlaybackMesh,
  nodes: Float32Array,
  restNodes: Float32Array,
  out: Float32Array,
): void {
  const { k, indices, weights, rest } = mesh;
  for (let p = 0; p < mesh.pointCount; p += 1) {
    let x = 0;
    let y = 0;
    let z = 0;
    for (let j = 0; j < k; j += 1) {
      const node = indices[p * k + j] * 3;
      const w = weights[p * k + j];
      if (mesh.follow === "barycentric") {
        x += w * nodes[node];
        y += w * nodes[node + 1];
        z += w * nodes[node + 2];
      } else {
        x += w * (nodes[node] - restNodes[node]);
        y += w * (nodes[node + 1] - restNodes[node + 1]);
        z += w * (nodes[node + 2] - restNodes[node + 2]);
      }
    }
    if (mesh.follow === "offset") {
      x += rest[p * 3];
      y += rest[p * 3 + 1];
      z += rest[p * 3 + 2];
    }
    out[p * 3] = x;
    out[p * 3 + 1] = y;
    out[p * 3 + 2] = z;
  }
}

/**
 * For each of `vertices` (xyz triples), the index of the nearest of `points` within
 * `tolerance`, else -1. Uses a uniform hash grid of cell `tolerance`, searching the 27 cells
 * around each vertex.
 */
export function matchVerticesToPoints(
  vertices: ArrayLike<number>,
  points: ArrayLike<number>,
  tolerance = 0.002,
): Int32Array {
  const cell = tolerance;
  // A numeric spatial hash; colliding cells share a bucket, which the distance test sorts out.
  const grid = new Map<number, number[]>();
  const key = (x: number, y: number, z: number) =>
    (Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791)) | 0;
  const pointCount = Math.floor(points.length / 3);
  for (let p = 0; p < pointCount; p += 1) {
    const k = key(
      Math.floor(points[p * 3] / cell),
      Math.floor(points[p * 3 + 1] / cell),
      Math.floor(points[p * 3 + 2] / cell),
    );
    const bucket = grid.get(k);
    if (bucket) bucket.push(p);
    else grid.set(k, [p]);
  }
  const vertexCount = Math.floor(vertices.length / 3);
  const out = new Int32Array(vertexCount).fill(-1);
  const limit = tolerance * tolerance;
  for (let v = 0; v < vertexCount; v += 1) {
    const x = vertices[v * 3];
    const y = vertices[v * 3 + 1];
    const z = vertices[v * 3 + 2];
    const cx = Math.floor(x / cell);
    const cy = Math.floor(y / cell);
    const cz = Math.floor(z / cell);
    let best = -1;
    let bestDistance = limit;
    for (let dx = -1; dx <= 1; dx += 1) {
      for (let dy = -1; dy <= 1; dy += 1) {
        for (let dz = -1; dz <= 1; dz += 1) {
          const bucket = grid.get(key(cx + dx, cy + dy, cz + dz));
          if (!bucket) continue;
          for (const p of bucket) {
            const ex = points[p * 3] - x;
            const ey = points[p * 3 + 1] - y;
            const ez = points[p * 3 + 2] - z;
            const distance = ex * ex + ey * ey + ez * ez;
            if (distance <= bestDistance) {
              bestDistance = distance;
              best = p;
            }
          }
        }
      }
    }
    out[v] = best;
  }
  return out;
}

/** The USD prim name the exporter gives a part name (`makeUsdIdentifier` in the loader). */
export function usdIdentifier(value: string): string {
  const replaced = value.replace(/[^A-Za-z0-9_]/g, "_");
  if (!replaced) return "Part";
  return /^[A-Za-z_]/.test(replaced) ? replaced : `_${replaced}`;
}

/** The URDF link a playback path (`Links/<identifier>`) names, or null. */
export function linkForPath(path: string, linkNames: readonly string[]): string | null {
  const [scope, identifier, ...rest] = path.split("/");
  if (scope !== "Links" || !identifier || rest.length > 0) return null;
  const matches = linkNames.filter((name) => usdIdentifier(name) === identifier);
  return matches.length === 1 ? matches[0] : null;
}

export const PLAYBACK_SPEEDS = [0.25, 0.5, 1, 2] as const;

type ClockListener = (time: number) => void;

/** Playback time and transport state; the viewport subscribes, the timeline drives it. */
export class PlaybackClock {
  time = 0;
  playing = false;
  speed = 1;
  loop = true;
  readonly duration: number;
  private readonly listeners = new Set<ClockListener>();

  constructor(duration: number) {
    this.duration = Math.max(0, duration);
  }

  subscribe(listener: ClockListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  setTime(time: number): void {
    this.time = Math.min(Math.max(time, 0), this.duration);
    for (const listener of this.listeners) listener(this.time);
  }

  /** Advance by `seconds` of wall time at the current speed; stops (or wraps) at the end. */
  advance(seconds: number): void {
    if (!this.playing) return;
    let next = this.time + seconds * this.speed;
    if (next >= this.duration) {
      if (this.loop && this.duration > 0) {
        next %= this.duration;
      } else {
        next = this.duration;
        this.playing = false;
      }
    }
    this.setTime(next);
  }
}
