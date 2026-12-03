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
  formatFraction,
  formatLength,
  formatMass,
  formatPascals,
  formatVolume,
  hasPhysicsContent,
  liquidParameters,
  softPartKindLabel,
  softPartParameters,
} from "@/lib/physics-format";
import type { PhysicsLiquid, PhysicsSoftPart, PhysicsSummary } from "@/lib/types";

function part(overrides: Partial<PhysicsSoftPart>): PhysicsSoftPart {
  return {
    name: "part",
    kind: "volume",
    representation: null,
    prim: null,
    provenance: null,
    thickness_m: null,
    area_density_kg_m2: null,
    density_kg_m3: null,
    youngs_modulus_pa: null,
    poissons_ratio: null,
    mass_kg: null,
    inflation_fill: null,
    gauge_pressure_pa: null,
    radius_m: null,
    length_m: null,
    segment_count: null,
    linear_density_kg_m: null,
    bending_stiffness_n_m2: null,
    closed: null,
    start_part: null,
    end_part: null,
    ...overrides,
  };
}

describe("physics units", () => {
  it("formats lengths, pressures, masses, volumes and fractions", () => {
    expect(formatLength(0.00035)).toBe("0.35 mm");
    expect(formatLength(1.1996)).toBe("1.2 m");
    expect(formatPascals(18000)).toBe("18 kPa");
    expect(formatPascals(1_000_000)).toBe("1 MPa");
    expect(formatPascals(1500)).toBe("1.5 kPa");
    expect(formatPascals(250)).toBe("250 Pa");
    expect(formatMass(0.120326)).toBe("120 g");
    expect(formatMass(3)).toBe("3 kg");
    expect(formatVolume(0.000175591)).toBe("176 mL");
    expect(formatVolume(0.003)).toBe("3 L");
    expect(formatFraction(0.4048)).toBe("40%");
    expect(formatLength(null)).toBeNull();
    expect(formatPascals(Number.NaN)).toBeNull();
  });

  it("labels each kind of soft part", () => {
    expect(softPartKindLabel("rod")).toBe("Rod");
    expect(softPartKindLabel("surface")).toBe("Cloth");
    expect(softPartKindLabel("volume")).toBe("Soft solid");
    expect(softPartKindLabel("inflated")).toBe("Inflated");
  });
});

describe("physics parameters", () => {
  it("lists an inflated body's modulus, ratio, mass and gauge with its fill", () => {
    const ring = part({
      kind: "inflated",
      youngs_modulus_pa: 18000,
      poissons_ratio: 0.45,
      mass_kg: 0.13644,
      gauge_pressure_pa: 1500,
      inflation_fill: "air",
    });
    expect(softPartParameters(ring)).toEqual([
      { label: "E", value: "18 kPa" },
      { label: "ν", value: "0.45" },
      { label: "mass", value: "136 g" },
      { label: "gauge", value: "1.5 kPa air" },
    ]);
  });

  it("lists a cloth's thickness and areal density, and a rod's length, diameter and ends", () => {
    expect(softPartParameters(part({ kind: "surface", thickness_m: 0.00015, area_density_kg_m2: 0.025 })))
      .toEqual([
        { label: "thickness", value: "0.15 mm" },
        { label: "areal density", value: "25 g/m²" },
      ]);
    const cord = part({
      kind: "rod",
      length_m: 1.2,
      radius_m: 0.002,
      segment_count: 34,
      linear_density_kg_m: 0.022,
      start_part: "base",
      end_part: "usb_plug",
    });
    expect(softPartParameters(cord)).toEqual([
      { label: "length", value: "1.2 m" },
      { label: "diameter", value: "4 mm" },
      { label: "segments", value: "34" },
      { label: "mass", value: "26.4 g" },
      { label: "ends", value: "base → usb_plug" },
    ]);
  });

  it("lists a liquid's volume, fill, mass and particle count", () => {
    const juice = {
      volume_m3: 0.000175591,
      fill: 0.5,
      mass_kg: 0.183492,
      particle_count: 558,
    } as PhysicsLiquid;
    expect(liquidParameters(juice)).toEqual([
      { label: "volume", value: "176 mL" },
      { label: "fill", value: "50%" },
      { label: "mass", value: "183 g" },
      { label: "particles", value: "558" },
    ]);
  });

  it("hides an empty summary", () => {
    const empty: PhysicsSummary = {
      available: true,
      issue: null,
      backend: "physx",
      soft_parts: [],
      liquids: [],
      mounts: [],
      attachments: [],
    };
    expect(hasPhysicsContent(empty)).toBe(false);
    expect(hasPhysicsContent(null)).toBe(false);
    expect(hasPhysicsContent({ ...empty, mounts: [{ part: "hoop", part_prim: null, reason: null }] }))
      .toBe(true);
  });
});
