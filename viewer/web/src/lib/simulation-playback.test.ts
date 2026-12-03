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
  PlaybackClock,
  bodyPoseAt,
  decodePlayback,
  linkForPath,
  matchVerticesToPoints,
  meshPointsAt,
  sampleAt,
  trackPositionsAt,
  usdIdentifier,
  type PlaybackBlock,
  type PlaybackDocument,
  type PlaybackMesh,
  type QuantizedBlock,
} from "./simulation-playback";

/** Builds a playback.bin the way the Python converter does: 4-byte aligned little-endian blocks. */
class BinBuilder {
  private parts: Uint8Array[] = [];
  private size = 0;

  add(values: number[], dtype: PlaybackBlock["dtype"], shape: number[]): PlaybackBlock {
    const typed =
      dtype === "float32"
        ? new Float32Array(values)
        : dtype === "int16"
          ? new Int16Array(values)
          : new Uint32Array(values);
    const offset = this.size;
    const bytes = new Uint8Array(typed.buffer.slice(0));
    this.parts.push(bytes);
    this.size += bytes.length;
    const pad = (4 - (this.size % 4)) % 4;
    if (pad) {
      this.parts.push(new Uint8Array(pad));
      this.size += pad;
    }
    return { offset, dtype, shape };
  }

  quantized(frames: number[][][]): QuantizedBlock {
    const flat = frames.flat(2);
    const origin: [number, number, number] = [0, 0, 0];
    const scale: [number, number, number] = [0, 0, 0];
    for (let axis = 0; axis < 3; axis += 1) {
      const values = flat.filter((_, i) => i % 3 === axis);
      origin[axis] = Math.min(...values);
      const extent = Math.max(...values) - origin[axis];
      scale[axis] = extent > 0 ? extent / 65534 : 1e-9;
    }
    const q = flat.map((value, i) => Math.round((value - origin[i % 3]) / scale[i % 3]) - 32767);
    return {
      ...this.add(q, "int16", [frames.length, frames[0].length, 3]),
      origin,
      scale,
    };
  }

  buffer(): ArrayBuffer {
    const out = new Uint8Array(this.size);
    let offset = 0;
    for (const part of this.parts) {
      out.set(part, offset);
      offset += part.length;
    }
    return out.buffer;
  }
}

function syntheticPlayback(): { document: PlaybackDocument; buffer: ArrayBuffer } {
  const bin = new BinBuilder();
  const frames = bin.add([0, 0.5, 1], "float32", [3]);
  const position = bin.add([0, 0, 0, 0, 0, 0.1, 0, 0, 0.2], "float32", [3, 3]);
  const s = Math.SQRT1_2;
  const quaternion = bin.add([0, 0, 0, 1, 0, 0, s, s, 0, 0, 1, 0], "float32", [3, 4]);
  const nodes = bin.quantized([
    [
      [0, 0, 0],
      [1, 0, 0],
    ],
    [
      [0, 0, 1],
      [1, 0, 1],
    ],
    [
      [0, 0, 2],
      [1, 0, 2],
    ],
  ]);
  const rest = bin.add([0.5, 0, 0], "float32", [1, 3]);
  const indices = bin.add([0, 1], "uint32", [1, 2]);
  const weights = bin.add([0.5, 0.5], "float32", [1, 2]);
  const grip = bin.add([0, 0, 0, 0, 0, 1, 0, 0, 2], "float32", [3, 3]);
  const document: PlaybackDocument = {
    format: "usdcraft.sim_playback.v1",
    scenario: "pick",
    status: "completed",
    failure: null,
    versions: {},
    grip_target: null,
    observations: {},
    table: { center_m: [0, 0, -0.1], normal: [0, 0, 1], size_m: 2 },
    frame_count: 3,
    duration_s: 1,
    fps: 2,
    frames,
    bodies: [{ path: "Links/box", name: "box", position, quaternion_xyzw: quaternion }],
    deformables: [
      {
        path: "Links/cloth",
        name: "cloth",
        kind: "surface",
        node_count: 2,
        nodes,
        meshes: [
          {
            path: "",
            point_count: 1,
            follow: "barycentric",
            rest_points: rest,
            indices,
            weights,
          },
        ],
      },
    ],
    liquids: [],
    grip: { position: grip },
    bin_bytes: 0,
  };
  return { document, buffer: bin.buffer() };
}

describe("decodePlayback", () => {
  it("exposes typed views of every track", () => {
    const { document, buffer } = syntheticPlayback();
    const playback = decodePlayback(document, buffer);
    expect(playback.frameCount).toBe(3);
    expect(playback.duration).toBe(1);
    expect(Array.from(playback.bodies[0].position.subarray(6))).toEqual([0, 0, expect.closeTo(0.2, 6)]);
    expect(playback.deformables[0].nodes.count).toBe(2);
    expect(playback.deformables[0].meshes[0].k).toBe(2);
    expect(playback.grip?.length).toBe(9);
  });

  it("rejects a foreign format and blocks past the end of the file", () => {
    const { document, buffer } = syntheticPlayback();
    expect(() => decodePlayback({ ...document, format: "other" }, buffer)).toThrow(/format/);
    expect(() =>
      decodePlayback({ ...document, frames: { offset: buffer.byteLength, dtype: "float32", shape: [3] } }, buffer),
    ).toThrow(/out of range/);
  });
});

describe("sampling", () => {
  const times = new Float32Array([0, 0.5, 1]);

  it("finds the frames around a time and clamps at the ends", () => {
    expect(sampleAt(times, -1)).toEqual({ index: 0, next: 0, alpha: 0 });
    expect(sampleAt(times, 0.75)).toEqual({ index: 1, next: 2, alpha: 0.5 });
    expect(sampleAt(times, 5)).toEqual({ index: 2, next: 2, alpha: 0 });
  });

  it("interpolates body poses with normalized quaternions", () => {
    const { document, buffer } = syntheticPlayback();
    const body = decodePlayback(document, buffer).bodies[0];
    const position = [0, 0, 0];
    const quaternion = [0, 0, 0, 1];
    bodyPoseAt(body, sampleAt(times, 0.25), position, quaternion);
    expect(position[2]).toBeCloseTo(0.05, 6);
    expect(Math.hypot(...quaternion)).toBeCloseTo(1, 6);
    // Halfway between identity and 90 degrees about z: 45 degrees.
    expect(quaternion[2]).toBeCloseTo(Math.sin(Math.PI / 8), 2);
    // The last two samples are q and -q-equivalent neighbours: the shorter path is taken.
    bodyPoseAt(body, sampleAt(times, 0.75), position, quaternion);
    expect(Math.hypot(...quaternion)).toBeCloseTo(1, 6);
  });

  it("dequantizes node tracks and places render points", () => {
    const { document, buffer } = syntheticPlayback();
    const part = decodePlayback(document, buffer).deformables[0];
    const nodes = new Float32Array(6);
    trackPositionsAt(part.nodes, sampleAt(times, 0.75), nodes);
    expect(nodes[2]).toBeCloseTo(1.5, 4);
    expect(nodes[3]).toBeCloseTo(1, 4);
    const out = new Float32Array(3);
    meshPointsAt(part.meshes[0], nodes, new Float32Array(6), out);
    expect(Array.from(out)).toEqual([expect.closeTo(0.5, 4), 0, expect.closeTo(1.5, 4)]);

    const offset: PlaybackMesh = { ...part.meshes[0], follow: "offset", rest: new Float32Array([2, 2, 2]) };
    const rest = new Float32Array([0, 0, 0, 1, 0, 0]);
    meshPointsAt(offset, nodes, rest, out);
    expect(Array.from(out)).toEqual([2, 2, expect.closeTo(3.5, 4)]);
  });
});

describe("matching and naming", () => {
  it("matches loaded vertices to playback points by position", () => {
    const points = [0, 0, 0, 0.01, 0, 0, 0.02, 0, 0];
    const vertices = [0.0100001, 0, 0, 0, 0, 0, 0.5, 0.5, 0.5, 0.02, 0, 0];
    expect(Array.from(matchVerticesToPoints(vertices, points, 0.001))).toEqual([1, 0, -1, 2]);
  });

  it("maps playback paths to URDF links through USD identifiers", () => {
    expect(usdIdentifier("lid-2")).toBe("lid_2");
    expect(usdIdentifier("2nd")).toBe("_2nd");
    expect(linkForPath("Links/lid_2", ["base", "lid-2"])).toBe("lid-2");
    expect(linkForPath("Links/lid_2", ["lid-2", "lid_2"])).toBeNull();
    expect(linkForPath("Liquids/Particles/water", ["water"])).toBeNull();
  });
});

describe("PlaybackClock", () => {
  it("advances at its speed, loops, and stops at the end without loop", () => {
    const clock = new PlaybackClock(2);
    const seen: number[] = [];
    const unsubscribe = clock.subscribe((time) => seen.push(time));
    clock.advance(1);
    expect(clock.time).toBe(0);
    clock.playing = true;
    clock.speed = 2;
    clock.advance(0.5);
    expect(clock.time).toBe(1);
    clock.advance(0.75);
    expect(clock.time).toBeCloseTo(0.5, 9);
    clock.loop = false;
    clock.advance(10);
    expect(clock.time).toBe(2);
    expect(clock.playing).toBe(false);
    clock.setTime(-3);
    expect(clock.time).toBe(0);
    unsubscribe();
    clock.setTime(1);
    expect(seen).toEqual([1, 0.5, 2, 0]);
  });
});
