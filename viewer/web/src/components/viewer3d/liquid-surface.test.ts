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

import type { PhysicsLiquid } from "@/lib/types";
import {
  attachLiquidBodies,
  isosurfaceGeometry,
  liquidBodyGeometry,
  liquidContainerLink,
  liquidDisplayOpacity,
  restLinkMatrix,
  smoothSurface,
  splatParticleField,
} from "./liquid-surface";
import type { UrdfSpec } from "./urdf-parser";

function lattice(spacing: number, counts: [number, number, number]): number[] {
  const points: number[] = [];
  for (let z = 0; z < counts[2]; z += 1) {
    for (let y = 0; y < counts[1]; y += 1) {
      for (let x = 0; x < counts[0]; x += 1) {
        points.push((x + 0.5) * spacing, (y + 0.5) * spacing, (z + 0.5) * spacing);
      }
    }
  }
  return points;
}

function liquid(overrides: Partial<PhysicsLiquid> = {}): PhysicsLiquid {
  return {
    name: "water",
    liquid: "water",
    container: "bucket",
    container_prim: "/Asset/Links/bucket",
    fill: 0.5,
    volume_m3: 0.001,
    mass_kg: 1,
    particle_count: 0,
    particle_spacing_m: 0.01,
    render_spacing_m: 0.01,
    surface_height_m: null,
    cavity_bottom_m: null,
    cavity_top_m: null,
    color: [0.3, 0.55, 0.9],
    opacity: 1,
    ior: 1.33,
    roughness: 0.05,
    positions: lattice(0.01, [6, 6, 4]),
    downsampled: false,
    issue: null,
    ...overrides,
  };
}

const spec: UrdfSpec = {
  name: "bucket",
  links: [
    { name: "base", visuals: [], collisions: [] },
    { name: "bucket", visuals: [], collisions: [] },
  ],
  joints: [
    {
      name: "bail",
      type: "revolute",
      parent: "base",
      child: "bucket",
      origin: { xyz: [0.1, 0, 0.2], rpy: [0, 0, Math.PI / 2] },
    },
  ],
} as UrdfSpec;

describe("liquid isosurface", () => {
  it("normalizes a filled lattice to about one inside", () => {
    const grid = splatParticleField(lattice(0.01, [8, 8, 8]), 0.01, { cell: 0.01 });
    expect(grid).not.toBeNull();
    const { dims, values, origin, cell } = grid!;
    const index = (x: number, y: number, z: number) => x + dims[0] * (y + dims[1] * z);
    // The grid node nearest the lattice centre.
    const c = Math.round((0.04 - origin[0]) / cell);
    expect(values[index(c, c, c)]).toBeGreaterThan(0.85);
    expect(values[index(c, c, c)]).toBeLessThan(1.15);
  });

  it("puts the surface about half a spacing beyond the outer particles", () => {
    const geometry = liquidBodyGeometry(liquid());
    expect(geometry).not.toBeNull();
    const box = geometry!.boundingBox!;
    // Particles span 0.005..0.055 in x and 0.005..0.035 in z: the body spans ~0..0.06, 0..0.04.
    expect(box.min.x).toBeCloseTo(0, 2);
    expect(box.max.x).toBeCloseTo(0.06, 2);
    expect(box.max.z).toBeCloseTo(0.04, 2);
  });

  it("keeps the top at the declared surface height", () => {
    const geometry = liquidBodyGeometry(liquid({ surface_height_m: 0.03 }));
    expect(geometry!.boundingBox!.max.z).toBeLessThan(0.034);
  });

  it("winds triangles outward, matching the gradient normals", () => {
    const geometry = isosurfaceGeometry(
      splatParticleField(lattice(0.01, [6, 6, 6]), 0.01)!,
    );
    const position = geometry.getAttribute("position");
    const normal = geometry.getAttribute("normal");
    const index = geometry.index!;
    const centre = new THREE.Vector3(0.03, 0.03, 0.03);
    let outward = 0;
    const triangles = index.count / 3;
    for (let t = 0; t < triangles; t += 1) {
      const [a, b, c] = [0, 1, 2].map((k) =>
        new THREE.Vector3().fromBufferAttribute(position, index.getX(t * 3 + k)),
      );
      const face = new THREE.Vector3().subVectors(b, a).cross(new THREE.Vector3().subVectors(c, a));
      const centroid = a.clone().add(b).add(c).divideScalar(3);
      if (face.dot(centroid.sub(centre)) > 0) outward += 1;
    }
    expect(outward / triangles).toBeGreaterThan(0.99);
    const first = new THREE.Vector3().fromBufferAttribute(position, 0).sub(centre);
    expect(new THREE.Vector3().fromBufferAttribute(normal, 0).dot(first)).toBeGreaterThan(0);
  });

  it("rounds a jagged lattice wall while keeping the body's size", () => {
    // A cylinder of particles on a cubic lattice: its wall steps with the lattice.
    const points: number[] = [];
    for (let z = 0; z < 4; z += 1) {
      for (let y = -6; y <= 6; y += 1) {
        for (let x = -6; x <= 6; x += 1) {
          if (x * x + y * y <= 36) points.push(x * 0.01, y * 0.01, (z + 0.5) * 0.01);
        }
      }
    }
    const geometry = isosurfaceGeometry(splatParticleField(points, 0.01)!);
    const spread = () => {
      const position = geometry.getAttribute("position");
      const radii: number[] = [];
      for (let i = 0; i < position.count; i += 1) {
        const z = position.getZ(i);
        if (z > 0.015 && z < 0.025) radii.push(Math.hypot(position.getX(i), position.getY(i)));
      }
      const mean = radii.reduce((total, r) => total + r, 0) / radii.length;
      return { mean, deviation: Math.max(...radii.map((r) => Math.abs(r - mean))) };
    };
    const before = spread();
    smoothSurface(geometry);
    const after = spread();
    expect(after.deviation).toBeLessThan(before.deviation);
    expect(after.mean).toBeCloseTo(before.mean, 2);
  });

  it("returns nothing without particles or spacing", () => {
    expect(liquidBodyGeometry(liquid({ positions: [] }))).toBeNull();
    expect(
      liquidBodyGeometry(liquid({ render_spacing_m: null, particle_spacing_m: null })),
    ).toBeNull();
  });
});

describe("liquid placement", () => {
  it("composes joint origins into the container's rest matrix", () => {
    const matrix = restLinkMatrix(spec, "bucket");
    const point = new THREE.Vector3(1, 0, 0).applyMatrix4(matrix);
    expect(point.x).toBeCloseTo(0.1);
    expect(point.y).toBeCloseTo(1);
    expect(point.z).toBeCloseTo(0.2);
    expect(restLinkMatrix(spec, "base").equals(new THREE.Matrix4())).toBe(true);
  });

  it("finds the container link by name or by prim identifier", () => {
    expect(liquidContainerLink(liquid(), spec)).toBe("bucket");
    expect(liquidContainerLink(liquid({ container: "pail" }), spec)).toBe("bucket");
    expect(
      liquidContainerLink(liquid({ container: null, container_prim: "/Asset/Links/x" }), spec),
    ).toBeNull();
  });

  it("hangs the liquid on its link in the link's rest frame", () => {
    const robot = new THREE.Group();
    const base = new THREE.Group();
    base.name = "link:base";
    const bucket = new THREE.Group();
    bucket.name = "link:bucket";
    bucket.applyMatrix4(restLinkMatrix(spec, "bucket"));
    base.add(bucket);
    robot.add(base);

    const [mesh] = attachLiquidBodies(robot, spec, [liquid()]);
    expect(mesh.parent).toBe(bucket);
    expect(mesh.userData.usdcraftLiquid).toBe(true);
    robot.updateMatrixWorld(true);
    // At rest the liquid sits where the particles were authored in the asset frame.
    const box = new THREE.Box3().setFromObject(mesh);
    expect(box.min.x).toBeCloseTo(0, 2);
    expect(box.max.z).toBeCloseTo(0.04, 2);
  });

  it("caps opaque-authored liquids so they still read as liquid", () => {
    expect(liquidDisplayOpacity(1)).toBeCloseTo(0.82);
    expect(liquidDisplayOpacity(null)).toBeCloseTo(0.82);
    expect(liquidDisplayOpacity(0.5)).toBeCloseTo(0.5);
    expect(liquidDisplayOpacity(0.05)).toBeCloseTo(0.25);
  });
});
