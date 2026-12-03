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
import * as THREE from "three";

import type { DecodedPlayback } from "@/lib/simulation-playback";
import { createPlaybackBinding } from "./simulation-player";
import type { UrdfSpec } from "./urdf-parser";

function spec(): UrdfSpec {
  return {
    name: "asset",
    links: [
      { name: "box", visuals: [{ geometry: { type: "mesh" } }], collisions: [] },
      { name: "cloth", visuals: [{ geometry: { type: "mesh" } }], collisions: [] },
    ],
    joints: [],
  } as unknown as UrdfSpec;
}

function visualMesh(positions: number[]): THREE.Mesh {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
  geometry.computeVertexNormals();
  const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial());
  mesh.userData.usdcraftVisual = true;
  return mesh;
}

function scene(): { root: THREE.Group; box: THREE.Group; cloth: THREE.Group; sheet: THREE.Mesh } {
  const root = new THREE.Group();
  root.name = "robot:asset";
  const box = new THREE.Group();
  box.name = "link:box";
  box.position.set(0, 0, 0.1);
  box.add(visualMesh([0, 0, 0, 0.1, 0, 0, 0, 0.1, 0]));
  const cloth = new THREE.Group();
  cloth.name = "link:cloth";
  // The cloth's mesh sits 1 m along x inside its link; the playback is in the asset frame.
  const sheet = visualMesh([1, 0, 0, 1.1, 0, 0, 1, 0.1, 0]);
  sheet.position.set(-1, 0, 0);
  cloth.add(sheet);
  root.add(box, cloth);
  return { root, box, cloth, sheet };
}

function q(values: number[]): DecodedPlayback["deformables"][number]["nodes"] {
  // Nodes stored without quantization loss: origin 0, scale 1e-4 m.
  return {
    data: new Int16Array(values.map((v) => Math.round(v / 1e-4) - 32767)),
    stride: 9,
    count: 3,
    origin: [0, 0, 0],
    scale: [1e-4, 1e-4, 1e-4],
  };
}

function playback(): DecodedPlayback {
  const rest = [0, 0, 0, 0.1, 0, 0, 0, 0.1, 0];
  const lifted = rest.map((v, i) => (i % 3 === 2 ? v + 0.05 : v));
  return {
    document: {
      table: { center_m: [0, 0, -0.01], normal: [0, 0, 1], size_m: 2 },
    } as DecodedPlayback["document"],
    times: new Float32Array([0, 1]),
    frameCount: 2,
    duration: 1,
    bodies: [
      {
        path: "Links/box",
        name: "box",
        position: new Float32Array([0, 0, 0.1, 0, 0, 0.3]),
        quaternion: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1]),
      },
    ],
    deformables: [
      {
        path: "Links/cloth",
        name: "cloth",
        kind: "surface",
        nodes: q([...rest, ...lifted]),
        meshes: [
          {
            path: "",
            pointCount: 3,
            follow: "barycentric",
            rest: new Float32Array(rest),
            indices: new Uint32Array([0, 1, 2]),
            weights: new Float32Array([1, 1, 1]),
            k: 1,
          },
        ],
      },
    ],
    liquids: [],
    grip: new Float32Array([0, 0, 0.2, 0, 0, 0.4]),
    fixtures: [],
  };
}

describe("createPlaybackBinding", () => {
  it("poses links and deformable vertices, then restores the rest pose", () => {
    const { root, box, sheet } = scene();
    const binding = createPlaybackBinding(root, spec(), playback(), null);
    expect(binding.unmatchedVertices).toBe(0);

    binding.apply(1);
    expect(box.position.z).toBeCloseTo(0.3, 6);
    const positions = sheet.geometry.getAttribute("position").array as Float32Array;
    // Asset-frame z + 0.05, written back in the mesh's own frame (x offset by +1).
    expect(positions[2]).toBeCloseTo(0.05, 4);
    expect(positions[3]).toBeCloseTo(1.1, 4);
    expect(root.getObjectByName("simulation:grip")?.position.z).toBeCloseTo(0.4, 6);
    expect(root.getObjectByName("simulation:table")).toBeTruthy();

    binding.apply(0.5);
    expect(box.position.z).toBeCloseTo(0.2, 6);

    binding.dispose();
    expect(box.position.z).toBeCloseTo(0.1, 6);
    expect(positions[2]).toBe(0);
    expect(root.getObjectByName("simulation:table")).toBeUndefined();
    expect(root.getObjectByName("simulation:grip")).toBeUndefined();
  });

  it("draws the test's fixtures and a resting copy, and removes them on dispose", () => {
    const { root, box } = scene();
    const data = playback();
    data.document = {
      ...data.document,
      rest_copy: { translation_m: [0.5, 0, 0], orientation_xyzw: [0, 0, 0, 1] },
    };
    data.fixtures = [
      {
        fixture: {
          name: "bar",
          shape: "cylinder",
          color: [0.3, 0.3, 0.3],
          opacity: 1,
          orientation_xyzw: [0, 0, 0, 1],
          radius_m: 0.01,
          height_m: 0.4,
          position_m: [0, 0, 0.5],
        },
        track: null,
      },
      {
        fixture: {
          name: "plate",
          shape: "box",
          color: [0.8, 0.7, 0.3],
          opacity: 0.3,
          orientation_xyzw: [0, 0, 0, 1],
          size_m: [0.1, 0.1, 0.01],
        },
        track: new Float32Array([0, 0, 0.3, 0, 0, 0.2]),
      },
    ];
    const binding = createPlaybackBinding(root, spec(), data, null);
    binding.apply(1);
    expect(root.getObjectByName("simulation:fixture:bar")?.position.z).toBeCloseTo(0.5, 6);
    const plate = root.getObjectByName("simulation:fixture:plate") as THREE.Mesh;
    expect(plate.position.z).toBeCloseTo(0.2, 6);
    expect((plate.material as THREE.Material).transparent).toBe(true);
    const copy = root.getObjectByName("simulation:rest-copy");
    expect(copy?.position.x).toBeCloseTo(0.5, 6);
    // The copy stays at rest while the played model moves.
    expect(copy?.getObjectByName("rest-copy:link:box")?.position.z).toBeCloseTo(0.1, 6);
    expect(box.position.z).toBeCloseTo(0.3, 6);

    binding.dispose();
    expect(root.getObjectByName("simulation:fixture:bar")).toBeUndefined();
    expect(root.getObjectByName("simulation:rest-copy")).toBeUndefined();
    // The shared geometry survives the copy's removal.
    expect(box.children.every((child) => !(child instanceof THREE.Mesh) || child.geometry.attributes.position)).toBe(true);
  });

  it("poses a child link relative to its moved parent", () => {
    const { root, box } = scene();
    const child = new THREE.Group();
    child.name = "link:lid";
    child.position.set(0, 0, 0.05);
    box.add(child);
    const urdf = spec();
    urdf.links.push({ name: "lid", visuals: [], collisions: [] } as unknown as UrdfSpec["links"][number]);
    urdf.joints.push({ name: "hinge", type: "revolute", parent: "box", child: "lid" } as UrdfSpec["joints"][number]);
    const data = playback();
    data.bodies.push({
      path: "Links/lid",
      name: "lid",
      position: new Float32Array([0, 0, 0.15, 0, 0, 0.5]),
      quaternion: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1]),
    });
    const binding = createPlaybackBinding(root, urdf, data, null);
    binding.apply(1);
    root.updateMatrixWorld(true);
    const world = new THREE.Vector3().setFromMatrixPosition(child.matrixWorld);
    expect(world.z).toBeCloseTo(0.5, 6);
    expect(child.position.z).toBeCloseTo(0.2, 6);
    binding.dispose();
    expect(child.position.z).toBeCloseTo(0.05, 6);
  });
});
