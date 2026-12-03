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

import type { AxialGeometry } from "@/lib/types";

export type Point3 = [number, number, number];

export type ExcessBox3 = { center: Point3; size: Point3; label: string };

export function excessBoxes(geometry: AxialGeometry): ExcessBox3[] {
  return geometry.excess_slices.map((slice) => {
    const lo = slice.bounds_min_xyz_m;
    const hi = slice.bounds_max_xyz_m;
    return {
      center: [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2],
      size: [
        Math.max(hi[0] - lo[0], 0.002),
        Math.max(hi[1] - lo[1], 0.002),
        Math.max(hi[2] - lo[2], 0.002),
      ],
      label: `slice ${slice.stack_slice} · ${slice.side} · ${slice.excess_cells} cells`,
    };
  });
}
