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

"""Resolve declared features into the annotation's ``features`` table.

The Author declares each functional piece of a part (``object_model.feature``): a handle, a
spout, a rim. The exporter records the declarations on the USD root as ``usdcraft:features``,
with the mesh prims they cover and, for a feature selected by regions on a fused mesh, a face
``GeomSubset`` of family ``usdcraft_feature`` on each mesh. This module reports, per feature, its
function, its prims and subsets, and the face count and bounds of its visual faces. Bounds are in
the body frame of a rigid feature, the rest frame of a dynamic surface or volume, and, for a
cable, the frame of the rigid fitting the cable leaves (``target.aabb_body``) at rest. A feature
of a dynamic surface or volume also reports the mesh vertices its faces use (a surface's
simulation nodes, a volume's render mesh); a cable feature reports the segment bodies it covers.
It describes the object only; which hold a robot uses is the consumer's decision.
"""

from __future__ import annotations

import json
from typing import Any, cast

import numpy as np
from pxr import Usd, UsdGeom

from usdcraft.training.geometry import AssetGeometry, Surface

FEATURE_FAMILY = "usdcraft_feature"


def read_declared_features(stage: Usd.Stage) -> list[dict[str, Any]]:
    root = stage.GetDefaultPrim()
    payload = root.GetCustomDataByKey("usdcraft:features") if root else None
    if not payload:
        return []
    return [entry for entry in json.loads(str(payload)) if isinstance(entry, dict)]


def _round(values: Any, digits: int = 6) -> list[float]:
    return [round(float(value), digits) + 0.0 for value in values]


def _visual_points(
    stage: Usd.Stage, cache: UsdGeom.XformCache, path: str, subset: str | None, body: Usd.Prim
) -> tuple[np.ndarray, int, np.ndarray]:
    """Body-frame vertices of the mesh faces a feature covers, the face count and the vertex
    indices."""

    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsA(UsdGeom.Mesh):
        return np.zeros((0, 3)), 0, np.zeros(0, dtype=int)
    mesh = UsdGeom.Mesh(prim)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=int)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=int)
    points = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=float)
    faces = np.arange(len(counts))
    if subset is not None:
        match = next(
            (
                item
                for item in UsdGeom.Subset.GetGeomSubsets(mesh, UsdGeom.Tokens.face, FEATURE_FAMILY)
                if item.GetPrim().GetName() == subset
            ),
            None,
        )
        if match is None:
            return np.zeros((0, 3)), 0, np.zeros(0, dtype=int)
        faces = np.asarray(match.GetIndicesAttr().Get() or [], dtype=int)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]]) if len(counts) else np.zeros(0, int)
    used = np.unique(
        np.concatenate(
            [indices[starts[face] : starts[face] + counts[face]] for face in faces]
            or [np.zeros(0, dtype=int)]
        )
    )
    matrix = np.array(cache.ComputeRelativeTransform(prim, body)[0], dtype=float).T
    selected = points[used] if len(used) else np.zeros((0, 3))
    return selected @ matrix[:3, :3].T + matrix[:3, 3], int(len(faces)), used


def resolve_features(
    stage: Usd.Stage,
    geometry: AssetGeometry,
    declarations: list[dict[str, Any]],
    interaction_names: set[str],
) -> list[dict[str, Any]]:
    cache = UsdGeom.XformCache()
    scale = geometry.meters_per_unit
    documents = []
    for entry in declarations:
        issues: list[str] = []
        link = next(
            (item for item in geometry.links if item.prim_path == entry.get("part_prim")), None
        )
        surface = next(
            (item for item in geometry.surfaces if item.part_prim == entry.get("part_prim")), None
        )
        prims = [item for item in entry.get("prims") or [] if isinstance(item, dict)]
        face_count = 0
        bounds = None
        target: dict[str, Any] | None = None
        if entry.get("member"):
            bodies = {link.prim_path: link.name for link in geometry.links}
            member = next(
                (
                    item
                    for item in geometry.flexibles
                    if item.get("type") == "cable" and item.get("name") == entry.get("member")
                ),
                {},
            )
            start = stage.GetPrimAtPath(str(member.get("start_prim") or ""))
            covered: list[str] = []
            chunks = []
            for item in prims:
                body_name = bodies.get(str(item.get("part_prim")))
                if body_name is None:
                    continue
                if body_name not in covered:
                    covered.append(body_name)
                if item.get("role") == "visual":
                    # The segments at rest, in the frame of the fitting the cable leaves.
                    frame = start or stage.GetPrimAtPath(str(item.get("part_prim")))
                    points, faces, _ = _visual_points(
                        stage, cache, str(item.get("path")), item.get("subset"), frame
                    )
                    face_count += faces
                    if len(points):
                        chunks.append(points * scale)
            if chunks:
                stacked = np.concatenate(chunks)
                bounds = [_round(stacked.min(axis=0)), _round(stacked.max(axis=0))]
            target = {
                "type": "cable",
                "bodies": covered,
                "aabb_body": bodies.get(str(start.GetPath())) if start else None,
            }
        elif link is not None or surface is not None:
            if link is not None:
                owner = link.prim_path
            elif cast(Surface, surface).representation == "volume_deformable":
                owner = cast(Surface, surface).part_prim
            else:
                owner = cast(Surface, surface).prim_path
            body = stage.GetPrimAtPath(owner)
            chunks = []
            nodes: list[np.ndarray] = []
            for item in prims:
                if item.get("role") != "visual":
                    continue
                points, faces, used = _visual_points(
                    stage, cache, str(item.get("path")), item.get("subset"), body
                )
                face_count += faces
                nodes.append(used)
                if len(points):
                    chunks.append(points * scale)
            if chunks:
                stacked = np.concatenate(chunks)
                bounds = [_round(stacked.min(axis=0)), _round(stacked.max(axis=0))]
            if link is not None:
                target = {"type": "rigid", "body": link.name}
            else:
                assert surface is not None
                vertices = np.unique(np.concatenate(nodes)) if nodes else np.zeros(0, dtype=int)
                # The vertices index the mesh they were read from: the render mesh, or a volume
                # decoration that deforms with it (a topping on a bun).
                meshes = {str(item.get("path")) for item in prims if item.get("role") == "visual"}
                target = {
                    "type": "volume"
                    if surface.representation == "volume_deformable"
                    else "surface",
                    "prim_path": meshes.pop() if len(meshes) == 1 else surface.prim_path,
                    "vertices": [int(vertex) for vertex in vertices],
                }
        else:
            issues.append(
                f"part {entry.get('part')!r} has neither a rigid body nor a dynamic surface or "
                "volume in the USD"
            )
        if face_count == 0:
            issues.append("covers no visual faces")
        serves = [str(item) for item in entry.get("serves") or []]
        issues.extend(
            f"serves {name!r}, which is not declared"
            for name in serves
            if name not in interaction_names
        )
        documents.append(
            {
                "name": entry.get("name"),
                "function": entry.get("function"),
                "description": entry.get("description") or "",
                "body": link.name if link is not None else None,
                "target": target,
                "prims": [
                    {
                        "role": item.get("role"),
                        "path": item.get("path"),
                        "subset": item.get("subset"),
                    }
                    for item in prims
                ],
                "face_count": face_count,
                "aabb_in_body_m": bounds,
                "serves": serves,
                "issues": issues,
            }
        )
    return documents
