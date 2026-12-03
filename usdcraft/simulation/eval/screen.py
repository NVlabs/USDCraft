# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""Simulation-free stability screen of any flattened physics USD, ours or a baseline's.

    uv run python -m usdcraft.simulation.eval screen /absolute/model.usdc [...] [--json]

Two groups of criteria, each read from applied schemas and standard PhysX/OpenUSD attributes only
(no USDCraft customData), so an SDK asset and a converted baseline asset are screened alike:

- **Validation criteria** (A-F): the compile-time warnings of the SDK (surface, volume, rod,
  compliant contact, collider budget, attachment pins, rest support), re-derived from the USD.
  Thresholds are the SDK's as of the test-set freeze. Criteria that need the authoring
  program (rest wrinkles, rod rest deviation, spring preload, armature, gravity hold) or the
  Newton layer are left out.
- **General criteria** (G): what PhysX needs to set a stage up (G1) and an initial state the
  joints agree with (G2). SDK export already guarantees them for its own assets; they matter for
  assets from elsewhere. Thresholds come from the development set only (205 assets):
  the unsimulated share is the largest dev value that does not fire at the F1-best cut, and the
  joint gap is a fixed 1 mm tolerance. Mass ratio, interpenetration and self-weight sag were
  measured on the dev set and left out, as no cut there reached precision 0.5 with two hits.

A finding is a prediction that the asset fails in simulation (load failure, blow-up, collapse or
a rest pose out of balance), not an observation; the eval probes measure what actually happens.
"""

# mypy: disable-error-code="import-not-found,import-untyped"
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from .inventory import Inventory, applied_schemas, classify

DT = 1 / 120
G = 9.81
# Surface (sdk/_core/_surface_diagnostics.py, deformable.py).
SELF_SUPPORTING = 0.3
SHELL_REST_OFFSET_TO_EDGE = 0.2
CLOTH_REST_OFFSET_TO_EDGE = 0.3
SHELL_MIN_ITERATIONS = 64
FREE_STANDING_RATIO = 10.0
FREE_STANDING_MIN_HEIGHT = 0.1
PHYSX_DEFAULT_ITERATIONS = 16
# Volume (sdk/_core/volume.py).
VOLUME_DENSITY = (5.0, 3000.0)
VOLUME_DEFAULT_RESOLUTION = 10
MAX_GRID_VOLUME_RATIO = 2.5
# Rod (sdk/_core/rod.py). The SDK later widened its modulus range to 2.5e11 for steel coil
# springs; the screen keeps the frozen range so Table 3 reproduces.
OMEGA_DT_MAX = 0.5
ROD_MODULUS = (1e5, 5e10)
ROD_DENSITY = (150.0, 9000.0)
ROD_MAX_SEGMENTS = 64
# Compliant contact (sdk/_core/articulated_object.py).
COMPLIANT_STIFFNESS = (100.0, 10000.0)
COMPLIANT_DAMPING_FACTOR = 5.0
COMPLIANT_BODY_MIN_EXTENT = 0.03
# Colliders (sdk/_core/_usd_export.py).
COLLIDER_BUDGET = 64
# General criteria, development set only.
UNSIMULATED_SHARE = 0.8697
JOINT_GAP_M = 0.001

CRITERIA = {
    "A1_surface_free_standing": "surface stands >10 bending lengths tall with nothing holding it",
    "A3_surface_rest_offset": "self-collision rest offset below 0.2/0.3 x median edge",
    "A5_shell_iterations": "self-supporting shell with < 64 solver iterations",
    "B1_volume_density": "volume bulk density outside 5-3000 kg/m^3",
    "B2_volume_thin": "auto volume thinner than one grid cell",
    "B3_volume_cavity": "auto volume grid fills > 2.5 x the body volume",
    "C1_bending_omega_dt": "bending joint of a chain with omega*dt > 0.5 at 120 Hz",
    "D1_rod_modulus": "rod modulus outside 1e5-5e10 Pa",
    "D3_rod_density": "rod bulk density outside 150-9000 kg/m^3",
    "D4_rod_segments": "rod with more than 64 segments",
    "E2_compliant_thick": "compliant-contact rigid body thicker than 30 mm",
    "E3_compliant_stiffness": "compliant contact stiffness outside 100-10000 N/m",
    "E4_compliant_damping": "compliant damping outside sqrt(k m) x [1/5, 5]",
    "F2_collider_budget": "rigid body with more than 64 collider prims",
    "F3_attachment_pins_nothing": "attachment pins no deformable vertex",
    "F5_rest_tips_over": "rest pose centre of mass outside the support",
    "G1_load_no_collider": "rigid body with no collider",
    "G1_load_bad_mass": "negative or non-finite mass or inertia",
    "G1_load_joint_ref": "joint body target missing or not a physics body",
    "G1_load_mesh": "mesh without face topology or with non-finite points",
    "G1_load_no_sim_mesh": "deformable without a simulation / rest mesh",
    "G1_load_unsimulated": "large visible geometry outside every physics body",
    "G2_initial_joint_gap": "joint frames of the two bodies apart at rest",
}


def _get(prim: Usd.Prim | None, name: str) -> Any:
    attr = prim.GetAttribute(name) if prim else None
    return attr.Get() if attr and attr.HasAuthoredValue() else None


def _bound_material(prim: Usd.Prim) -> Usd.Prim | None:
    for p in Usd.PrimRange(prim):
        material, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial("physics")
        if material:
            return material.GetPrim()
    return None


def _world(prim: Usd.Prim, cache: UsdGeom.XformCache, points: np.ndarray) -> np.ndarray:
    matrix = np.asarray(cache.GetLocalToWorldTransform(prim), float)
    return points @ matrix[:3, :3] + matrix[3, :3]


def _sim_mesh(body: Usd.Prim) -> Usd.Prim | None:
    for p in Usd.PrimRange(body):
        if p.IsA(UsdGeom.Mesh) and any("SurfaceDeformableSimAPI" in s for s in applied_schemas(p)):
            return p
    return body if body.IsA(UsdGeom.Mesh) else None


def _edges(faces: np.ndarray) -> np.ndarray:
    pairs = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    return np.unique(np.sort(pairs, axis=1), axis=0)


def _triangles(mesh: Usd.Prim, rest: bool) -> tuple[np.ndarray, np.ndarray]:
    points = _get(mesh, "omniphysics:restShapePoints") if rest else None
    if points is None:
        points = UsdGeom.Mesh(mesh).GetPointsAttr().Get()
    authored = _get(mesh, "omniphysics:restTriVtxIndices")
    if authored is not None:
        return np.asarray(points, float), np.asarray(authored, int).reshape(-1, 3)
    counts = np.asarray(UsdGeom.Mesh(mesh).GetFaceVertexCountsAttr().Get(), int)
    indices = np.asarray(UsdGeom.Mesh(mesh).GetFaceVertexIndicesAttr().Get(), int)
    faces: list[list[int]] = []
    start = 0
    for count in counts:
        faces += [
            [indices[start], indices[start + j], indices[start + j + 1]]
            for j in range(1, count - 1)
        ]
        start += count
    return np.asarray(points, float), np.asarray(faces, int).reshape(-1, 3)


class _Screen:
    def __init__(self, path: Path) -> None:
        self.stage = Usd.Stage.Open(str(path))
        self.mpu = float(UsdGeom.GetStageMetersPerUnit(self.stage))
        self.inv: Inventory = classify(path)
        self.cache = UsdGeom.XformCache()
        self.findings: list[dict[str, Any]] = []
        self.evaluated: set[str] = set()
        self.measures: dict[str, float] = {}
        self.attached = {e for pair in self.inv.attachment_pairs for e in pair}
        self.draping: set[str] = set()
        self.body_mass: dict[str, float | None] = {}
        self.deformables = {d.path: d for d in self.inv.deformables}

    def hit(self, code: str, prim: str, value: float | int | None, limit: str) -> None:
        self.findings.append({"criterion": code, "prim": prim, "value": value, "limit": limit})

    def prim(self, path: str) -> Usd.Prim:
        return self.stage.GetPrimAtPath(path)

    def run(self) -> None:
        self.deformable_criteria()
        self.rigid_criteria()
        self.rod_criteria()
        self.attachment_criteria()
        self.rest_support()
        self.load_criteria()
        self.initial_state_criteria()

    # A: surfaces, B: volumes.
    def deformable_criteria(self) -> None:
        for d in self.inv.deformables:
            body = self.prim(d.path)
            material = _bound_material(body)
            mass = _get(body, "omniphysics:mass")
            if d.kind == "surface":
                self.surface(d.path, body, material)
            else:
                self.volume(d, body, material, mass)

    def surface(self, path: str, body: Usd.Prim, material: Usd.Prim | None) -> None:
        mesh = _sim_mesh(body)
        if mesh is None:
            return
        self.evaluated |= {"A1_surface_free_standing", "A3_surface_rest_offset"}
        self.evaluated.add("A5_shell_iterations")
        rest, faces = _triangles(mesh, rest=True)
        rest = rest * self.mpu
        points = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get(), float)
        world = _world(mesh, self.cache, points) * self.mpu
        density = float(_get(material, "omniphysics:density") or 0) if material else 0.0
        thickness = (
            float(_get(material, "omniphysics:surfaceThickness") or 0) * self.mpu
            if material
            else 0.0
        )
        bend = float(_get(material, "omniphysics:surfaceBendStiffness") or 0) if material else 0.0
        bending_length = (
            (bend * thickness**3 / (density * thickness * G)) ** (1 / 3)
            if density > 0 and thickness > 0
            else 0.0
        )
        self_supporting = bending_length >= SELF_SUPPORTING * float(np.ptp(rest, axis=0).max())
        if not self_supporting:
            self.draping.add(path)
        height = float(np.ptp(world[:, 2]))
        if (
            path not in self.attached
            and not self_supporting
            and height >= FREE_STANDING_MIN_HEIGHT
            and height > FREE_STANDING_RATIO * bending_length
        ):
            ratio = round(height / max(bending_length, 1e-9), 1)
            self.hit("A1_surface_free_standing", path, ratio, "> 10")
        edges = _edges(faces)
        lengths = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
        rest_offset = _get(mesh, "physxCollision:restOffset")
        rest_offset = float(rest_offset) * self.mpu if rest_offset is not None else 0.0
        least = SHELL_REST_OFFSET_TO_EDGE if self_supporting else CLOTH_REST_OFFSET_TO_EDGE
        ratio = rest_offset / float(np.median(lengths)) if len(lengths) else 0.0
        if ratio < least * (1 - 1e-6):
            self.hit("A3_surface_rest_offset", path, round(ratio, 3), f">= {least}")
        iterations = _get(body, "physxDeformableBody:solverPositionIterationCount")
        iterations = int(iterations) if iterations is not None else PHYSX_DEFAULT_ITERATIONS
        if self_supporting and iterations < SHELL_MIN_ITERATIONS:
            self.hit("A5_shell_iterations", path, iterations, ">= 64")

    def volume(self, d: Any, body: Usd.Prim, material: Usd.Prim | None, mass: Any) -> None:
        import trimesh

        self.evaluated.add("B1_volume_density")
        source = None
        relationship = body.GetRelationship("physxDeformableBody:cookingSourceMesh")
        if relationship and relationship.GetTargets():
            source = self.stage.GetPrimAtPath(relationship.GetTargets()[0])
        if source is None:
            source = self.prim(d.rest_points_source)
        volume = None
        if source and source.GetTypeName() == "TetMesh":
            points = np.asarray(source.GetAttribute("points").Get(), float) * self.mpu
            tets = np.asarray(source.GetAttribute("tetVertexIndices").Get(), int).reshape(-1, 4)
            a, b, c, e = (points[tets[:, i]] for i in range(4))
            volume = float(np.abs(np.einsum("ij,ij->i", b - a, np.cross(c - a, e - a))).sum() / 6)
        elif source and source.IsA(UsdGeom.Mesh):
            points, faces = _triangles(source, rest=False)
            hull = trimesh.Trimesh(_world(source, self.cache, points) * self.mpu, faces)
            if hull.is_watertight and hull.volume > 0:
                volume = float(hull.volume)
                if d.auto_cooked:
                    self.cavity(d.path, body, hull, volume)
        if mass is None and material is not None and volume:
            density = _get(material, "omniphysics:density")
            mass = density * volume if density else None
        if mass is not None and volume:
            density = float(mass) / volume
            if not VOLUME_DENSITY[0] <= density <= VOLUME_DENSITY[1]:
                self.hit("B1_volume_density", d.path, round(density, 1), "5-3000")

    def cavity(self, path: str, body: Usd.Prim, hull: Any, volume: float) -> None:
        self.evaluated |= {"B2_volume_thin", "B3_volume_cavity"}
        resolution = _get(body, "physxDeformableBody:resolution") or VOLUME_DEFAULT_RESOLUTION
        extent = hull.bounds[1] - hull.bounds[0]
        cell = float(extent.max() / int(resolution))
        if extent.min() < cell:
            self.hit("B2_volume_thin", path, round(float(extent.min() / cell), 2), ">= 1 cell")
        grid = hull.voxelized(cell).fill().points.shape[0] * cell**3
        if grid / volume > MAX_GRID_VOLUME_RATIO:
            self.hit("B3_volume_cavity", path, round(grid / volume, 2), "<= 2.5")

    # E: compliant contact, F2: collider budget.
    def rigid_criteria(self) -> None:
        for b in self.inv.rigid_bodies:
            prim = self.prim(b)
            mass = (
                UsdPhysics.MassAPI(prim).GetMassAttr().Get()
                if prim.HasAPI(UsdPhysics.MassAPI)
                else None
            )
            self.body_mass[b] = float(mass) if mass else None
            colliders = [
                p
                for p in Usd.PrimRange(prim)
                if p.HasAPI(UsdPhysics.CollisionAPI)
                and p.IsA(UsdGeom.Gprim)
                and (p == prim or not p.HasAPI(UsdPhysics.RigidBodyAPI))
            ]
            self.evaluated.add("F2_collider_budget")
            if len(colliders) > COLLIDER_BUDGET:
                self.hit("F2_collider_budget", b, len(colliders), "<= 64")
            for collider in colliders:
                material, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial("physics")
                stiffness = (
                    _get(material.GetPrim(), "physxMaterial:compliantContactStiffness")
                    if material
                    else None
                )
                if not stiffness or stiffness <= 0:
                    continue
                self.compliant(b, prim, material, stiffness)
                break

    def compliant(self, b: str, prim: Usd.Prim, material: Any, stiffness: float) -> None:
        self.evaluated |= {"E2_compliant_thick", "E3_compliant_stiffness"}
        self.evaluated.add("E4_compliant_damping")
        damping = _get(material.GetPrim(), "physxMaterial:compliantContactDamping")
        if not COMPLIANT_STIFFNESS[0] <= stiffness <= COMPLIANT_STIFFNESS[1]:
            self.hit(
                "E3_compliant_stiffness", str(material.GetPath()), float(stiffness), "100-10000"
            )
        mass = self.body_mass[b]
        if damping is not None and mass:
            ratio = damping / math.sqrt(stiffness * mass)
            if not 1 / COMPLIANT_DAMPING_FACTOR <= ratio <= COMPLIANT_DAMPING_FACTOR:
                self.hit("E4_compliant_damping", b, round(ratio, 3), "0.2-5")
        bound = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeLocalBound(
            prim
        )
        size = np.asarray(bound.ComputeAlignedRange().GetSize(), float) * self.mpu
        if size.min() > COMPLIANT_BODY_MIN_EXTENT:
            self.hit("E2_compliant_thick", b, round(float(size.min()), 3), "<= 0.03 m")

    def capsules(self, bodies: list[str]) -> list[Usd.Prim]:
        return [
            c
            for b in bodies
            for c in Usd.PrimRange(self.prim(b))
            if c.GetTypeName() in ("Capsule", "Cylinder")
        ]

    # C, D: bending chains (rods).
    def rod_criteria(self) -> None:
        for chain in self.inv.rod_chains:
            self.evaluated |= {"C1_bending_omega_dt", "D1_rod_modulus"}
            self.evaluated |= {"D3_rod_density", "D4_rod_segments"}
            links = set(chain)
            worst = 0.0
            stiffnesses: list[float] = []
            pitches: list[float] = []
            for j in self.inv.joints:
                if not (j.bending and j.body0 in links and j.body1 in links):
                    continue
                prim = self.prim(j.path)
                stiffness = None
                for axis in ("rotY", "rotZ", "angular"):
                    value = _get(prim, f"drive:{axis}:physics:stiffness")
                    if value is not None:
                        stiffness = max(stiffness or 0.0, float(value) * 180 / math.pi)
                armature = _get(prim, "physxJoint:armature") or 0.0
                for name in ("physxJointAxis:rotY:armature", "physxJointAxis:angular:armature"):
                    armature = max(armature, _get(prim, name) or 0.0)
                mass = self.body_mass.get(j.body1 or "") or 0.0
                # Pitch: the child's capsule height, else the joint-to-joint distance.
                pitch = float(np.linalg.norm(np.asarray(j.local_pos0) - np.asarray(j.local_pos1)))
                capsules = self.capsules([j.body1 or ""])
                if capsules:
                    pitch = float(_get(capsules[0], "height") or 0) * self.mpu or pitch
                if not stiffness or not mass or not pitch:
                    continue
                stiffnesses.append(stiffness)
                pitches.append(pitch)
                worst = max(
                    worst, math.sqrt(stiffness / (mass * pitch * pitch / 3 + armature)) * DT
                )
            if worst > OMEGA_DT_MAX * 1.01:
                self.hit("C1_bending_omega_dt", chain[0], round(worst, 3), "<= 0.5")
            capsules = self.capsules(chain)
            if capsules and stiffnesses:
                self.rod_material(chain, capsules[0], stiffnesses, pitches)

    def rod_material(
        self, chain: list[str], capsule: Usd.Prim, stiffnesses: list[float], pitches: list[float]
    ) -> None:
        radius = float(_get(capsule, "radius") or 0) * self.mpu
        pitch = float(np.median(pitches))
        ei = float(np.median(stiffnesses)) * pitch
        linear_density = (
            float(np.median([self.body_mass.get(b) or 0 for b in chain])) / pitch if pitch else 0
        )
        if radius > 0 and linear_density > 0:
            # The segment count sdk/_core/rod.py would resolve for this rod.
            length = float(sum(pitches))
            gravity_length = (ei / (linear_density * G)) ** (1 / 3)
            coarse = min(gravity_length / 2, 25 * radius, length / 6)
            target = min(max(coarse, 4 * radius), length / 2)
            needed = max(2, math.ceil(length / target))
            if needed > ROD_MAX_SEGMENTS:
                self.hit("D4_rod_segments", chain[0], needed, "<= 64")
        if radius > 0:
            modulus = ei / (math.pi * radius**4 / 4)
            if not ROD_MODULUS[0] <= modulus <= ROD_MODULUS[1]:
                self.hit("D1_rod_modulus", chain[0], float(f"{modulus:.3g}"), "1e5-5e10")
            density = linear_density / (math.pi * radius * radius)
            if not ROD_DENSITY[0] <= density <= ROD_DENSITY[1]:
                self.hit("D3_rod_density", chain[0], round(density, 1), "150-9000")

    def rest_mesh(self, path: str) -> Usd.Prim | None:
        d = self.deformables[path]
        if d.kind == "surface":
            return _sim_mesh(self.prim(path))
        return self.prim(d.rest_points_source)

    def colliders(self, body: str) -> list[Usd.Prim]:
        return [
            p
            for p in Usd.PrimRange(self.prim(body))
            if p.HasAPI(UsdPhysics.CollisionAPI) and p.IsA(UsdGeom.Gprim)
        ]

    # F3: attachments that pin nothing.
    def attachment_criteria(self) -> None:
        from sdk._core._usd_attachment import pinned_vertices

        for attachment, pair in zip(self.inv.attachments, self.inv.attachment_pairs):
            self.evaluated.add("F3_attachment_pins_nothing")
            overlap = _get(
                self.prim(attachment),
                "physxAutoDeformableAttachment:deformableVertexOverlapOffset",
            )
            overlap = float(overlap) * self.mpu if overlap is not None else 0.0
            deformable = next((e for e in pair if e in self.deformables), None)
            other = next((e for e in pair if e != deformable), None)
            if deformable is None or other is None:
                continue
            mesh = self.rest_mesh(deformable)
            if mesh is None or not mesh.IsA(UsdGeom.PointBased):
                continue
            if other in self.deformables:
                partner = self.rest_mesh(other)
                geometry = [partner.GetPath()] if partner and partner.IsA(UsdGeom.Mesh) else []
            else:
                geometry = [p.GetPath() for p in self.colliders(other)]
            if not geometry or not mesh.IsA(UsdGeom.Mesh):
                continue
            try:
                pinned = pinned_vertices(
                    self.stage, mesh.GetPath(), geometry, overlap=overlap / self.mpu
                )
            except Exception:  # noqa: BLE001  (a mesh the SDK helper cannot read pins nothing known)
                continue
            if not pinned.any():
                self.hit("F3_attachment_pins_nothing", attachment, 0, ">= 1")

    # F5: sdk/_core/_rest_support.py with the shapes found by schema instead of USDCraft naming: a
    # rigid body by its collider gprims, a surface by its simulation mesh, a volume by its rest
    # mesh. Skipped with a rod, as the SDK does.
    def rest_support(self) -> None:
        from sdk._core._rest_support import (
            SUPPORT_TOLERANCE,
            SURFACE_MASS_SHARE,
            TIP_MARGIN,
            _distance_outside,
            _mesh_points,
        )

        if self.inv.rod_chains:
            return

        def points_of(prim: Usd.Prim) -> np.ndarray:
            if prim.IsA(UsdGeom.PointBased) and not prim.IsA(UsdGeom.Mesh):
                raw = np.asarray(prim.GetAttribute("points").Get() or [], float).reshape(-1, 3)
                return _world(prim, self.cache, raw) if len(raw) else raw
            return _mesh_points(prim, self.cache)

        bodies: list[tuple[str, float | None, list[np.ndarray]]] = []
        surface_mass = 0.0
        for b in self.inv.rigid_bodies:
            bodies.append((b, self.body_mass.get(b), [points_of(p) for p in self.colliders(b)]))
        for d in self.inv.deformables:
            mass = _get(self.prim(d.path), "omniphysics:mass")
            shape = self.rest_mesh(d.path)
            shapes = [shape] if shape else []
            bodies.append((d.path, float(mass) if mass else None, [points_of(p) for p in shapes]))
            if d.kind == "surface" and d.path in self.draping:
                surface_mass += float(mass or 0)
        weighed: list[tuple[float, list[np.ndarray]]] = []
        for _, mass, clouds in bodies:
            clouds = [c for c in clouds if len(c) and np.isfinite(c).all()]
            if clouds:
                # A body with no authored mass weighs as water by its hull volume (PhysX default).
                weighed.append((mass or 1000.0 * sum(_centroid(c)[0] for c in clouds), clouds))
        total = sum(mass for mass, _ in weighed)
        if not weighed or total <= 0 or surface_mass > SURFACE_MASS_SHARE * total:
            return
        self.evaluated.add("F5_rest_tips_over")
        floor = min(c[:, 2].min() for _, clouds in weighed for c in clouds)
        com = np.zeros(3)
        support = []
        for mass, clouds in weighed:
            parts = [_centroid(c) for c in clouds]
            com += mass * (sum(v * c for v, c in parts) / sum(v for v, _ in parts))
            for c in clouds:
                low = c[c[:, 2] <= floor + SUPPORT_TOLERANCE]
                if len(low):
                    support.append(low[:, :2])
        outside = _distance_outside(com[:2] / total, np.vstack(support))
        if outside > TIP_MARGIN:
            self.hit(
                "F5_rest_tips_over", self.inv.default_prim, round(float(outside), 4), "<= 0.002 m"
            )

    # G1: what PhysX needs to set the stage up.
    def load_criteria(self) -> None:
        self.evaluated |= {"G1_load_no_collider", "G1_load_bad_mass", "G1_load_joint_ref"}
        self.evaluated |= {"G1_load_mesh", "G1_load_no_sim_mesh", "G1_load_unsimulated"}
        physics = set(self.inv.rigid_bodies) | set(self.deformables)
        for b in self.inv.rigid_bodies:
            prim = self.prim(b)
            if not self.colliders(b):
                self.hit("G1_load_no_collider", b, 0, ">= 1 collider")
            if prim.HasAPI(UsdPhysics.MassAPI):
                api = UsdPhysics.MassAPI(prim)
                mass, inertia = api.GetMassAttr().Get(), api.GetDiagonalInertiaAttr().Get()
                values = ([mass] if mass is not None else []) + (
                    list(inertia) if inertia is not None else []
                )
                if any(not math.isfinite(v) or v < 0 for v in values):
                    self.hit("G1_load_bad_mass", b, None, "finite, >= 0")
        for j in self.inv.joints:
            for target in (j.body0, j.body1):
                if target and target not in physics:
                    self.hit("G1_load_joint_ref", j.path, None, "rigid body or deformable")
        root = self.prim(self.inv.default_prim) or self.stage.GetPseudoRoot()
        visible = [
            p
            for p in Usd.PrimRange(root)
            if p.IsA(UsdGeom.Gprim)
            and UsdGeom.Imageable(p).ComputePurpose() in ("default", "render")
        ]
        for p in visible:
            if p.IsA(UsdGeom.Mesh) and not _mesh_readable(UsdGeom.Mesh(p)):
                self.hit("G1_load_mesh", str(p.GetPath()), None, "topology and finite points")
        for d in self.inv.deformables:
            mesh = self.rest_mesh(d.path)
            if mesh is None or not mesh.IsValid():
                self.hit("G1_load_no_sim_mesh", d.path, None, "simulation / rest mesh")
        loose = [p for p in visible if _owner(p, physics) is None]
        if not loose:
            return
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])

        def diagonal(prim: Usd.Prim) -> float:
            size = bounds.ComputeWorldBound(prim).ComputeAlignedRange().GetSize()
            return float(np.linalg.norm(np.asarray(size, float)))

        size = diagonal(root)
        share = max(diagonal(p) for p in loose) / size if size > 0 else 0.0
        self.measures["G1_load_unsimulated"] = share
        if share > UNSIMULATED_SHARE:
            self.hit(
                "G1_load_unsimulated",
                self.inv.default_prim,
                round(share, 3),
                f"<= {UNSIMULATED_SHARE}",
            )

    # G2: joint frames of the two bodies agree at rest.
    def initial_state_criteria(self) -> None:
        worst = None
        for j in self.inv.joints:
            if not (j.body0 and j.body1):
                continue
            prim = self.prim(j.path)
            ends = []
            for k, body in ((0, j.body0), (1, j.body1)):
                local = _get(prim, f"physics:localPos{k}") or Gf.Vec3f(0, 0, 0)
                matrix = self.cache.GetLocalToWorldTransform(self.prim(body))
                ends.append(np.asarray(matrix.Transform(Gf.Vec3d(*local)), float) * self.mpu)
            gap = float(np.linalg.norm(ends[0] - ends[1]))
            worst = gap if worst is None else max(worst, gap)
        if worst is None:
            return
        self.evaluated.add("G2_initial_joint_gap")
        self.measures["G2_initial_joint_gap"] = worst
        if worst > JOINT_GAP_M:
            self.hit(
                "G2_initial_joint_gap", self.inv.default_prim, round(worst, 4), f"<= {JOINT_GAP_M}"
            )


def _centroid(points: np.ndarray) -> tuple[float, np.ndarray]:
    """Volume and centroid of a point cloud's hull, its bounding box when the hull is flat."""
    import trimesh

    if len(points) >= 4:
        try:
            hull = trimesh.Trimesh(points).convex_hull
            if hull.volume > 0:
                return float(hull.volume), np.asarray(hull.center_mass, float)
        except Exception:  # noqa: BLE001  (degenerate hull)
            pass
    low, high = points.min(axis=0), points.max(axis=0)
    return float(np.prod(np.maximum(high - low, 1e-9))), (low + high) / 2


def _mesh_readable(mesh: UsdGeom.Mesh) -> bool:
    points = mesh.GetPointsAttr().Get()
    counts = mesh.GetFaceVertexCountsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    if points is None or counts is None or indices is None or sum(counts) != len(indices):
        return False
    if len(indices) and (
        max(indices) >= len(points) or not np.isfinite(np.asarray(points, float)).all()
    ):
        return False
    return True


def _owner(prim: Usd.Prim, physics: set[str]) -> str | None:
    """The physics body a prim belongs to, the prim itself or its nearest such ancestor."""
    while prim and prim.GetPath() != Sdf.Path.absoluteRootPath:
        if str(prim.GetPath()) in physics:
            return str(prim.GetPath())
        prim = prim.GetParent()
    return None


def screen(path: str | Path) -> dict[str, Any]:
    """Every criterion that applies to the asset (``evaluated``) and those that fire."""
    run = _Screen(Path(path))
    run.run()
    return {
        "path": str(path),
        "types": run.inv.types,
        "evaluated": sorted(run.evaluated),
        "findings": run.findings,
        "measures": run.measures,
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m usdcraft.simulation.eval screen", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument("usd", type=Path, nargs="+", help="Flattened physics USD")
    parser.add_argument("--json", action="store_true", help="Print the full result as JSON")
    args = parser.parse_args(argv)
    results = [screen(path.resolve()) for path in args.usd]
    if args.json:
        print(json.dumps(results, indent=1))
        return 0
    for result in results:
        print(f"{result['path']}: {len(result['findings'])} finding(s)")
        for f in result["findings"]:
            print(
                f"  {f['criterion']} at {f['prim']}: {f['value']} (limit {f['limit']}) - "
                f"{CRITERIA[f['criterion']]}"
            )
    return 0
