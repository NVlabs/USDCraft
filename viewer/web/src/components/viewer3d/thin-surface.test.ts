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

import {
  applyThinSurfaceTransparency,
  markThinTransparentSurface,
  thinSurfaceOpacity,
} from "./thin-surface";

function sheet(opacity: number): THREE.Mesh {
  return new THREE.Mesh(
    new THREE.PlaneGeometry(1, 1),
    new THREE.MeshStandardMaterial({ opacity, transparent: opacity < 1 }),
  );
}

describe("thin transparent surfaces", () => {
  it("floors the opacity for readability unless the authored value is asked for", () => {
    expect(thinSurfaceOpacity(0.18, false)).toBeCloseTo(0.45);
    expect(thinSurfaceOpacity(0.18, true)).toBeCloseTo(0.18);
    expect(thinSurfaceOpacity(0.6, false)).toBeCloseTo(0.6);
  });

  it("flags only sheer meshes and draws them double-sided without depth writes", () => {
    const group = new THREE.Group();
    const film = sheet(0.18);
    const cloth = sheet(1);
    group.add(film, cloth);

    expect(markThinTransparentSurface(group)).toBe(1);
    applyThinSurfaceTransparency(group, false);
    const material = film.material as THREE.MeshStandardMaterial;
    expect(material.opacity).toBeCloseTo(0.45);
    expect(material.side).toBe(THREE.DoubleSide);
    expect(material.depthWrite).toBe(false);
    expect((cloth.material as THREE.MeshStandardMaterial).depthWrite).toBe(true);

    applyThinSurfaceTransparency(group, true);
    expect(material.opacity).toBeCloseTo(0.18);
  });
});
