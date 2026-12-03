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

"""Whether a rigid asset stands on its own support in its authored rest pose.

A Generation asset is a floating root: the consuming scene drops it on a floor in the pose the
model authors. If the colliders touching the floor do not surround the centre of mass, it tips
over when the simulation starts and every joint is shaken by the fall (a cabinet whose sides end
above its front posts rocked back and threw a drawer 26 mm open). This module measures that from
the exported colliders; it is advisory and changes nothing.
"""

# mypy: disable-error-code="import-untyped"
from __future__ import annotations

from typing import Any

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

from ._usd_attachment import _implicit_range

# Collider points this close to the lowest one touch the floor.
SUPPORT_TOLERANCE = 0.002
# A centre of mass farther than this outside the support tips the asset over.
TIP_MARGIN = 0.002


def _mesh_points(prim: Usd.Prim, cache: UsdGeom.XformCache) -> np.ndarray:
    matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float)
    if prim.IsA(UsdGeom.Mesh):
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get() or [], dtype=float)
    else:
        low, high = _implicit_range(prim)
        points = np.array(
            [
                [x, y, z]
                for x in (low[0], high[0])
                for y in (low[1], high[1])
                for z in (low[2], high[2])
            ]
        )
    if len(points) == 0:
        return points.reshape(0, 3)
    return points @ matrix[:3, :3] + matrix[3, :3]


def _volume_centroid(points: np.ndarray, prim: Usd.Prim) -> tuple[float, np.ndarray]:
    """Volume and centroid of a collider, as PhysX derives mass from collider volume."""

    import trimesh

    if prim.IsA(UsdGeom.Mesh) and len(points) >= 4:
        try:
            hull = trimesh.Trimesh(points).convex_hull
            if hull.volume > 0:
                return float(hull.volume), np.asarray(hull.center_mass, dtype=float)
        except Exception:
            pass
    low, high = points.min(axis=0), points.max(axis=0)
    return float(np.prod(np.maximum(high - low, 1e-9))), (low + high) / 2


def _distance_outside(point: np.ndarray, support: np.ndarray) -> float:
    """How far a floor point lies outside the convex hull of the support points (0 inside)."""

    from scipy.spatial import ConvexHull, QhullError

    unique = np.unique(np.round(support, 6), axis=0)
    if len(unique) >= 3:
        try:
            hull = ConvexHull(unique)
        except QhullError:
            hull = None
        if hull is not None:
            # Facet equations: normal . x + offset <= 0 inside.
            outside = hull.equations[:, :2] @ point + hull.equations[:, 2]
            if np.all(outside <= 0):
                return 0.0
            vertices = unique[hull.vertices]
            return float(
                min(
                    _segment_distance(point, vertices[i], vertices[(i + 1) % len(vertices)])
                    for i in range(len(vertices))
                )
            )
    # A line or a point of contact: a cylinder on its side, a ball.
    if len(unique) == 1:
        return float(np.linalg.norm(point - unique[0]))
    centre = unique.mean(axis=0)
    direction = np.linalg.svd(unique - centre)[2][0]
    along = (unique - centre) @ direction
    return _segment_distance(
        point, centre + along.min() * direction, centre + along.max() * direction
    )


def _segment_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    span = b - a
    length = float(span @ span)
    t = 0.0 if length == 0 else float(np.clip((point - a) @ span / length, 0.0, 1.0))
    return float(np.linalg.norm(point - (a + t * span)))


# Limp cloth carrying more than this share of the mass settles by draping, not tipping.
SURFACE_MASS_SHARE = 0.2


def _applied(prim: Usd.Prim) -> list[str]:
    schemas = prim.GetMetadata("apiSchemas")
    return [str(item) for item in schemas.GetAppliedItems()] if schemas else []


def rest_support(
    stage: Usd.Stage, part_paths: dict[str, Any], *, draping: frozenset[str] = frozenset()
) -> dict[str, Any] | None:
    """Support contacts and centre of mass of an asset at its rest pose.

    Rigid bodies count with their colliders, dynamic volumes with their body surface and dynamic
    surfaces (a cap's crown, a ribbon) with their mesh. ``draping`` names the surfaces too limp
    to hold their shape; returns ``None`` when those carry much of the mass, since such cloth
    settles by draping, or when no Part carries colliders and mass.
    """

    cache = UsdGeom.XformCache()
    bodies = []
    surface_mass = 0.0
    for name, path in part_paths.items():
        prim = stage.GetPrimAtPath(path)
        schemas = _applied(prim)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            mass_attr = UsdPhysics.MassAPI(prim).GetMassAttr()
            mass = float(mass_attr.Get()) if mass_attr and mass_attr.HasAuthoredValue() else 0.0
            shapes = [
                descendant
                for descendant in Usd.PrimRange(prim)
                if descendant.HasAPI(UsdPhysics.CollisionAPI) and descendant.IsA(UsdGeom.Gprim)
            ]
        elif "OmniPhysicsDeformableBodyAPI" in schemas:
            mass_attr = prim.GetAttribute("omniphysics:mass")
            mass = float(mass_attr.Get()) if mass_attr and mass_attr.HasAuthoredValue() else 0.0
            surfaces = [
                descendant
                for descendant in Usd.PrimRange(prim)
                if "OmniPhysicsSurfaceDeformableSimAPI" in _applied(descendant)
                and descendant.IsA(UsdGeom.Mesh)
            ]
            if surfaces:
                # A surface collides through its simulation mesh.
                if name in draping:
                    surface_mass += mass
                shapes = surfaces
            else:
                # A volume renders and collides through its closed body surface.
                visual = stage.GetPrimAtPath(prim.GetPath().AppendChild("Visual"))
                shapes = [visual] if visual and visual.IsA(UsdGeom.Mesh) else []
        else:
            continue
        colliders = [(shape, _mesh_points(shape, cache)) for shape in shapes]
        colliders = [
            (c, points) for c, points in colliders if len(points) and np.isfinite(points).all()
        ]
        if colliders:
            bodies.append((name, mass, colliders))
    total_mass = sum(mass for _, mass, _ in bodies)
    if not bodies or total_mass <= 0 or surface_mass > SURFACE_MASS_SHARE * total_mass:
        return None

    floor = min(points[:, 2].min() for _, _, colliders in bodies for _, points in colliders)
    weighted = np.zeros(3)
    total = 0.0
    support = []
    touching = []
    for name, mass, colliders in bodies:
        volumes = [_volume_centroid(points, prim) for prim, points in colliders]
        volume = sum(v for v, _ in volumes)
        centroid = sum(v * c for v, c in volumes) / volume
        weighted += mass * centroid
        total += mass
        for prim, points in colliders:
            low = points[points[:, 2] <= floor + SUPPORT_TOLERANCE]
            if len(low):
                support.append(low[:, :2])
                label = prim.GetPath().pathString.split("/Collisions/")
                touching.append(f"{name}/{label[1].split('/')[0]}" if len(label) == 2 else name)
    com = weighted / total
    points = np.vstack(support)
    outside = _distance_outside(com[:2], points)
    return {
        "center_of_mass_m": com.tolist(),
        "support_colliders": sorted(set(touching)),
        "support_points": int(len(points)),
        "com_outside_support_m": outside,
        "tips_over": outside > TIP_MARGIN,
    }


def rest_support_warning(diagnostics: dict[str, Any]) -> str | None:
    if not diagnostics["tips_over"]:
        return None
    colliders = diagnostics["support_colliders"]
    shown = ", ".join(colliders[:6]) + (
        f" and {len(colliders) - 6} more" if len(colliders) > 6 else ""
    )
    return (
        f"At rest the asset stands only on {shown}, and its centre of mass lies "
        f"{diagnostics['com_outside_support_m'] * 1000:.0f} mm outside that support: it tips "
        "over as soon as the simulation starts, so the authored pose is not where it rests and "
        "its joints are shaken by the fall. Bring the supports that "
        "should carry it (legs, sides, a base) down to the same floor level, or move mass over "
        "the support."
    )
