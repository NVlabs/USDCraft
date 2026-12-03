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

/** A dynamic surface authored below this opacity is a sheer film or net. */
export const THIN_SURFACE_OPACITY_THRESHOLD = 0.4;
/** The readability floor such a surface is drawn at unless the exact authored value is asked for. */
export const THIN_SURFACE_OPACITY_FLOOR = 0.45;
const AUTHORED_OPACITY_KEY = "usdcraftAuthoredOpacity";

/** The opacity a thin transparent surface is drawn with. */
export function thinSurfaceOpacity(authored: number, exact: boolean): number {
  return exact ? authored : Math.max(authored, THIN_SURFACE_OPACITY_FLOOR);
}

function meshMaterials(mesh: THREE.Mesh): THREE.Material[] {
  return (Array.isArray(mesh.material) ? mesh.material : [mesh.material]).filter(
    (material): material is THREE.Material => Boolean(material),
  );
}

/**
 * Remember the authored opacity of every sheer material under `root` (a dynamic surface's
 * render meshes) and flag its meshes; returns how many meshes were flagged.
 */
export function markThinTransparentSurface(root: THREE.Object3D): number {
  let flagged = 0;
  root.traverse((object) => {
    if (!(object instanceof THREE.Mesh)) {
      return;
    }
    let sheer = false;
    for (const material of meshMaterials(object)) {
      if (material.opacity < THIN_SURFACE_OPACITY_THRESHOLD) {
        material.userData[AUTHORED_OPACITY_KEY] = material.opacity;
        sheer = true;
      }
    }
    if (sheer) {
      object.userData.usdcraftThinSurface = true;
      flagged += 1;
    }
  });
  return flagged;
}

/**
 * Draw every flagged sheer surface under `root` from both sides, without depth writes, at its
 * authored opacity (`exact`) or at the readability floor.
 */
export function applyThinSurfaceTransparency(root: THREE.Object3D, exact: boolean): void {
  root.traverse((object) => {
    if (!(object instanceof THREE.Mesh) || object.userData.usdcraftThinSurface !== true) {
      return;
    }
    for (const material of meshMaterials(object)) {
      const authored = material.userData[AUTHORED_OPACITY_KEY];
      if (typeof authored !== "number") {
        continue;
      }
      material.opacity = thinSurfaceOpacity(authored, exact);
      material.transparent = true;
      material.depthWrite = false;
      material.side = THREE.DoubleSide;
      material.needsUpdate = true;
    }
  });
}
