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

import type { PhysicsLiquid, PhysicsSoftPart, PhysicsSummary } from "@/lib/types";

export type SoftPartKindLabel = "Rod" | "Cloth" | "Soft solid" | "Inflated";

const KIND_LABELS: Record<PhysicsSoftPart["kind"], SoftPartKindLabel> = {
  rod: "Rod",
  surface: "Cloth",
  volume: "Soft solid",
  inflated: "Inflated",
};

export function softPartKindLabel(kind: PhysicsSoftPart["kind"]): SoftPartKindLabel {
  return KIND_LABELS[kind];
}

function finite(value: number | null | undefined): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

/** Up to three significant digits without trailing zeros: 0.35, 18, 1.2, 120. */
function compact(value: number): string {
  const abs = Math.abs(value);
  const digits = abs >= 100 ? 0 : abs >= 10 ? 1 : abs >= 1 ? 2 : 3;
  return Number(value.toFixed(digits)).toString();
}

/** A length in mm below 1 m, else in m. */
export function formatLength(metres: number | null | undefined): string | null {
  if (!finite(metres)) return null;
  return metres >= 1 ? `${compact(metres)} m` : `${compact(metres * 1000)} mm`;
}

/** A modulus or pressure in Pa, kPa, MPa or GPa. */
export function formatPascals(pascals: number | null | undefined): string | null {
  if (!finite(pascals)) return null;
  const abs = Math.abs(pascals);
  if (abs >= 1e9) return `${compact(pascals / 1e9)} GPa`;
  if (abs >= 1e6) return `${compact(pascals / 1e6)} MPa`;
  if (abs >= 1e3) return `${compact(pascals / 1e3)} kPa`;
  return `${compact(pascals)} Pa`;
}

/** A mass in g below 1 kg, else in kg. */
export function formatMass(kilograms: number | null | undefined): string | null {
  if (!finite(kilograms)) return null;
  return kilograms >= 1 ? `${compact(kilograms)} kg` : `${compact(kilograms * 1000)} g`;
}

/** A volume in mL below 1 L, else in L. */
export function formatVolume(cubicMetres: number | null | undefined): string | null {
  if (!finite(cubicMetres)) return null;
  const litres = cubicMetres * 1000;
  return litres >= 1 ? `${compact(litres)} L` : `${compact(litres * 1000)} mL`;
}

/** A 0..1 fraction as a whole percentage. */
export function formatFraction(fraction: number | null | undefined): string | null {
  if (!finite(fraction)) return null;
  return `${Math.round(fraction * 100)}%`;
}

export type PhysicsParameter = { label: string; value: string };

function parameters(entries: Array<[string, string | null]>): PhysicsParameter[] {
  return entries
    .filter((entry): entry is [string, string] => entry[1] !== null)
    .map(([label, value]) => ({ label, value }));
}

/** The key parameters of one soft part, in readable units, in display order. */
export function softPartParameters(part: PhysicsSoftPart): PhysicsParameter[] {
  if (part.kind === "rod") {
    const mass =
      finite(part.linear_density_kg_m) && finite(part.length_m)
        ? part.linear_density_kg_m * part.length_m
        : null;
    return parameters([
      ["length", formatLength(part.length_m)],
      ["diameter", formatLength(finite(part.radius_m) ? part.radius_m * 2 : null)],
      ["segments", finite(part.segment_count) ? String(part.segment_count) : null],
      ["mass", formatMass(mass)],
      ["ends", part.start_part || part.end_part
        ? `${part.start_part ?? "free"} → ${part.closed ? "closed" : part.end_part ?? "free"}`
        : null],
    ]);
  }
  if (part.kind === "surface") {
    return parameters([
      ["thickness", formatLength(part.thickness_m)],
      ["areal density", finite(part.area_density_kg_m2)
        ? `${compact(part.area_density_kg_m2 * 1000)} g/m²`
        : null],
      ["mass", formatMass(part.mass_kg)],
    ]);
  }
  return parameters([
    ["E", formatPascals(part.youngs_modulus_pa)],
    ["ν", finite(part.poissons_ratio) ? compact(part.poissons_ratio) : null],
    ["mass", formatMass(part.mass_kg)],
    ["gauge", part.kind === "inflated" && finite(part.gauge_pressure_pa)
      ? `${formatPascals(part.gauge_pressure_pa)}${part.inflation_fill ? ` ${part.inflation_fill}` : ""}`
      : null],
  ]);
}

/** The key parameters of one liquid, in readable units. */
export function liquidParameters(liquid: PhysicsLiquid): PhysicsParameter[] {
  return parameters([
    ["volume", formatVolume(liquid.volume_m3)],
    ["fill", formatFraction(liquid.fill)],
    ["mass", formatMass(liquid.mass_kg)],
    ["particles", liquid.particle_count > 0 ? liquid.particle_count.toLocaleString("en-US") : null],
  ]);
}

/** Whether the summary declares anything the Physics section shows. */
export function hasPhysicsContent(summary: PhysicsSummary | null | undefined): boolean {
  return Boolean(
    summary
      && (summary.soft_parts.length > 0
        || summary.liquids.length > 0
        || summary.mounts.length > 0
        || summary.attachments.length > 0),
  );
}
