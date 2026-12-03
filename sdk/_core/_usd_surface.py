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

"""Surface topology and USD schema authoring shared by the two backend exports."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from ._iterations import SurfaceInput
from ._pile import _pile_depth
from ._usd_common import _apply_api_schema_token
from .deformable import (
    DEFAULT_SURFACE_SOLVER_ITERATIONS,
    SurfaceDeformableProperties,
    SurfaceShell,
    surface_air_damping,
    surface_collision_pair_updates,
    surface_extent,
)
from .errors import ValidationError


def weld_surface_nodes(
    vertices: np.ndarray, faces: np.ndarray, uv: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, str]:
    """Merge coincident vertices into one simulation node, keeping first-occurrence order.

    Mesh loaders split a vertex at every UV seam. When that happened, the UVs become
    face-varying primvar values so the seam survives without duplicate simulation nodes.
    """
    _, first, inverse = np.unique(vertices, axis=0, return_index=True, return_inverse=True)
    if len(first) == len(vertices):
        return vertices, faces, uv, UsdGeom.Tokens.vertex
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    welded_faces = rank[inverse.reshape(-1)][faces]
    corner_uv = None if uv is None else np.asarray(uv)[faces].reshape(-1, 2)
    return vertices[first[order]], welded_faces, corner_uv, UsdGeom.Tokens.faceVarying


def set_uv_primvar(prim: Usd.Prim, uv: np.ndarray, interpolation: str) -> UsdGeom.Primvar:
    """Author ``primvars:st``; face-varying UVs become an indexed primvar of the distinct values.

    Indexed face-varying UVs are what three.js's USD loader reads on a mesh with GeomSubsets
    (feature subsets): it drops unindexed face-varying UVs there, and the texture of a welded
    surface rendered as one flat colour.
    """
    st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, interpolation
    )
    values = np.asarray(uv, dtype=np.float32).reshape(-1, 2)
    if interpolation == UsdGeom.Tokens.faceVarying:
        values, indices = np.unique(values, axis=0, return_inverse=True)
        st.SetIndices(Vt.IntArray.FromNumpy(indices.reshape(-1).astype(np.int32)))
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(values, dtype=np.float32)))
    return st


# A triangle this far from equilateral (4*sqrt(3)*area / sum of squared edges) is a sliver of
# three nearly collinear nodes. A sewn work shirt with 12 of them (quality 2.5e-5 to 8.6e-5, area
# about 1e-9 m2, from a Delaunay neckline) went non-finite in the first PhysX step; without them it
# rested at 3 m/s peak (Isaac Sim 6.0.1). Its next-worst triangle was 0.048. Of 1442
# deformable records 9 have such triangles; 6 of the 7 evaluated ran, so it is a hazard, not a
# certainty.
SLIVER_QUALITY = 1e-3


def surface_area(points: object, indices: object) -> float:
    """Validate one connected, consistently wound triangle surface, allowing boundary edges."""
    vertices = np.asarray(points, dtype=float)
    faces = np.asarray(indices)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValidationError("Surface points must be finite xyz coordinates")
    if not 3 <= len(vertices) <= 65536 or not 1 <= faces.size // 3 <= 131072:
        raise ValidationError("Surface budget: 3..65536 nodes and 1..131072 triangles")
    if faces.size % 3 or not np.issubdtype(faces.dtype, np.integer):
        raise ValidationError("Surface indices must be integer triangles")
    faces = faces.reshape(-1, 3)
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValidationError("Surface triangle index outside points")
    if len(np.unique(vertices, axis=0)) != len(vertices):
        raise ValidationError("Surface has duplicate simulation nodes")
    if len(np.unique(np.sort(faces, axis=1), axis=0)) != len(faces):
        raise ValidationError("Surface has duplicate triangles")
    areas = (
        np.linalg.norm(
            np.cross(
                vertices[faces[:, 1]] - vertices[faces[:, 0]],
                vertices[faces[:, 2]] - vertices[faces[:, 0]],
            ),
            axis=1,
        )
        * 0.5
    )
    if not np.isfinite(areas).all() or np.any(areas <= 1e-14):
        raise ValidationError("Surface has zero-area or non-finite triangles")
    corners = vertices[faces]
    squared_edges = (np.diff(corners[:, [0, 1, 2, 0]], axis=1) ** 2).sum(axis=(1, 2))
    quality = 4.0 * np.sqrt(3.0) * areas / squared_edges
    slivers = np.flatnonzero(quality < SLIVER_QUALITY)
    if len(slivers):
        centers = corners[slivers].mean(axis=1)
        raise ValidationError(
            f"Surface has {len(slivers)} sliver triangles (three nearly collinear corners, "
            f"quality under {SLIVER_QUALITY}; 1 is equilateral), e.g. near "
            f"{np.round(centers[:3], 4).tolist()}: PhysX can go non-finite on the first step. "
            "A Delaunay triangulation of a concave outline keeps them when it tests only the "
            "centroid; drop triangles with an edge midpoint outside the outline or with "
            "near-zero area relative to their longest edge."
        )
    edges: dict[tuple[int, int], list[tuple[int, int]]] = {}
    parent = list(range(len(vertices)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for face in faces:
        for a, b in zip(face, np.roll(face, -1)):
            a, b = int(a), int(b)
            edges.setdefault((min(a, b), max(a, b)), []).append((a, b))
            parent[root(a)] = root(b)
    if any(len(edge) > 2 or (len(edge) == 2 and edge[0] == edge[1]) for edge in edges.values()):
        raise ValidationError("Surface edges must be manifold with consistent winding")
    if len({root(i) for i in range(len(vertices))}) != 1:
        raise ValidationError("Surface must be connected with no unused nodes")
    return float(areas.sum())


def surface_vertex_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted unit vertex normals of a triangle surface (+Z where they cancel)."""
    points = np.asarray(points, dtype=float)
    faces = np.asarray(faces, dtype=int).reshape(-1, 3)
    face_normals = np.cross(
        points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]]
    )
    normals = np.zeros_like(points)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.where(length > 1e-12, normals / np.maximum(length, 1e-12), (0.0, 0.0, 1.0))


@dataclass(frozen=True)
class SurfaceSkin:
    """A display shell embedded in a simulation surface.

    Shell point ``k`` sits at barycentric ``barycentrics[k]`` of simulation triangle
    ``triangles[k]`` (outside it for the rounded rim) and ``offsets[k]`` along the surface normal
    interpolated there. ``face_parents`` and ``corner_barycentrics`` place each shell face corner
    in a simulation triangle for its UV.
    """

    triangles: np.ndarray
    barycentrics: np.ndarray
    offsets: np.ndarray
    faces: np.ndarray
    face_parents: np.ndarray
    corner_barycentrics: np.ndarray


# Shells above this many triangles are refused; a 60 x 50 cm towel at 2 mm is about 300k.
_MAX_SHELL_TRIANGLES = 2_000_000


def skin_points(
    points: np.ndarray,
    faces: np.ndarray,
    triangles: np.ndarray,
    barycentrics: np.ndarray,
    offsets: np.ndarray,
) -> np.ndarray:
    """Shell points that follow the simulation surface ``points`` (see :class:`SurfaceSkin`)."""
    points = np.asarray(points, dtype=float)
    faces = np.asarray(faces, dtype=int).reshape(-1, 3)
    corners = faces[np.asarray(triangles, dtype=int)]
    weights = np.asarray(barycentrics, dtype=float)
    position = np.einsum("ki,kij->kj", weights, points[corners])
    # The normal is interpolated inside the triangle, also for rim points beyond its edge.
    inside = np.clip(weights, 0.0, None)
    inside /= inside.sum(axis=1, keepdims=True)
    normal = np.einsum("ki,kij->kj", inside, surface_vertex_normals(points, faces)[corners])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    return position + np.asarray(offsets, dtype=float)[:, None] * normal


def surface_skin(
    rest_points: np.ndarray,
    faces: np.ndarray,
    *,
    thickness: float,
    edge: float,
    pile: float = 0.0,
    seed: int = 0,
) -> SurfaceSkin:
    """Build the closed display shell of a surface of ``thickness`` in its rest shape.

    Each simulation triangle is split into equal triangles of about ``edge``; the top and
    bottom faces sit half the thickness off the surface, and a rounded rim closes the boundary.
    ``pile`` sinks the shell up to that depth between random tufts.
    """
    rest = np.asarray(rest_points, dtype=float)
    faces = np.asarray(faces, dtype=int).reshape(-1, 3)
    half = 0.5 * thickness
    lengths = np.linalg.norm(rest[faces] - rest[np.roll(faces, -1, axis=1)], axis=2)
    splits = max(1, math.ceil(float(np.median(lengths)) / edge - 1e-9))
    # An even ring count puts a rim point at the widest place, half the thickness out.
    rim_rings = 2 * max(1, math.ceil(math.pi * half / (2 * edge)))
    shell_triangles = len(faces) * splits * splits * 2 + 3 * len(faces) * splits * rim_rings
    if shell_triangles > _MAX_SHELL_TRIANGLES:
        raise ValidationError(
            f"display shell would have about {shell_triangles} triangles; raise its edge length"
        )

    # Lattice (i, j) of each triangle: weights (splits - i - j, i, j) on its corners.
    lattice = [(i, j) for i in range(splits + 1) for j in range(splits + 1 - i)]
    lattice_index = {ij: k for k, ij in enumerate(lattice)}
    lattice_weights = np.array([(splits - i - j, i, j) for i, j in lattice])
    local: list[tuple[int, int, int]] = []
    for i, j in lattice:
        if i + j < splits:
            local.append((lattice_index[i, j], lattice_index[i + 1, j], lattice_index[i, j + 1]))
        if i + j < splits - 1:
            local.append(
                (lattice_index[i + 1, j], lattice_index[i + 1, j + 1], lattice_index[i, j + 1])
            )
    local_faces = np.array(local)

    # Lattice points on shared edges and corners become one shell point.
    ids: dict[tuple[tuple[int, int], ...], int] = {}
    base_triangle: list[int] = []
    base_weights: list[np.ndarray] = []
    lattice_ids = np.empty((len(faces), len(lattice)), dtype=int)
    for t, face in enumerate(faces):
        for k, weights in enumerate(lattice_weights):
            key = tuple(sorted((int(face[c]), int(weights[c])) for c in range(3) if weights[c]))
            index = ids.get(key)
            if index is None:
                index = ids[key] = len(base_triangle)
                base_triangle.append(t)
                base_weights.append(weights / splits)
            lattice_ids[t, k] = index
    count = len(base_triangle)
    triangle = np.array(base_triangle)
    weight = np.array(base_weights)
    middle = skin_points(rest, faces, triangle, weight, np.zeros(count))
    normal = skin_points(rest, faces, triangle, weight, np.ones(count)) - middle

    top = middle + half * normal
    bottom = middle - half * normal
    triangles = [triangle, triangle]
    barycentrics = [weight, weight]
    offsets = [
        half - _pile_depth(top, pile, edge, seed),
        -(half - _pile_depth(bottom, pile, edge, seed + 2)),
    ]
    sub_faces = lattice_ids[:, local_faces].reshape(-1, 3)
    shell_faces = [sub_faces, sub_faces[:, ::-1] + count]
    parents = [np.repeat(np.arange(len(faces)), len(local_faces))] * 2
    sub_corners = np.tile(lattice_weights[local_faces] / splits, (len(faces), 1, 1))
    corner_weights = [sub_corners, sub_corners[:, ::-1]]

    # Boundary edges, directed as in their one triangle, each split into lattice segments.
    owner: dict[tuple[int, int], tuple[int, int] | None] = {}
    for t, face in enumerate(faces):
        for c in range(3):
            a, b = int(face[c]), int(face[(c + 1) % 3])
            edge_key = (min(a, b), max(a, b))
            owner[edge_key] = None if edge_key in owner else (t, c)
    segments: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
    outward = np.zeros((count, 3))
    rim_triangle = np.full(count, -1)
    for found in owner.values():
        if found is None:
            continue
        t, c = found
        steps = []
        for step in range(splits + 1):
            weights = np.zeros(3, dtype=int)
            weights[c], weights[(c + 1) % 3] = splits - step, step
            i, j = int(weights[1]), int(weights[2])
            steps.append((lattice_ids[t, lattice_index[i, j]], weights / splits))
        for (a, wa), (b, wb) in zip(steps, steps[1:]):
            segments.append((t, a, b, wa, wb))
            direction = np.cross(middle[b] - middle[a], normal[a] + normal[b])
            outward[[a, b]] += direction
            rim_triangle[[a, b]] = t

    # Rounded rim: rings of points around each boundary point, half the thickness out.
    rim = np.flatnonzero(rim_triangle >= 0)
    rings = {int(u): [int(u)] for u in rim}
    angles = np.pi * np.arange(1, rim_rings) / rim_rings
    if len(rim):
        out = outward[rim] / np.maximum(np.linalg.norm(outward[rim], axis=1, keepdims=True), 1e-12)
        t_rim = rim_triangle[rim]
        corners = rest[faces[t_rim]]
        edges = np.stack([corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]], axis=2)
        next_index = 2 * count
        for angle in angles:
            outer = middle[rim] + half * (np.cos(angle) * normal[rim] + np.sin(angle) * out)
            radius = half - _pile_depth(outer, pile, edge, seed + 4)
            target = middle[rim] + (radius * np.sin(angle))[:, None] * out - corners[:, 0]
            # Barycentrics of the in-plane rim point, extending its boundary triangle.
            uv = np.linalg.solve(
                np.einsum("kij,kil->kjl", edges, edges),
                np.einsum("kij,ki->kj", edges, target)[:, :, None],
            )[:, :, 0]
            triangles.append(t_rim)
            barycentrics.append(np.column_stack([1 - uv.sum(axis=1), uv]))
            offsets.append(radius * np.cos(angle))
            for k, u in enumerate(rim):
                rings[int(u)].append(next_index + k)
            next_index += len(rim)
        for u in rim:
            rings[int(u)].append(int(u) + count)
        rim_faces, rim_corners = [], []
        for t, a, b, wa, wb in segments:
            for k in range(rim_rings):
                a0, a1, b0, b1 = rings[a][k], rings[a][k + 1], rings[b][k], rings[b][k + 1]
                rim_faces += [(a0, a1, b1), (a0, b1, b0)]
                rim_corners += [(wa, wa, wb), (wa, wb, wb)]
        shell_faces.append(np.array(rim_faces))
        parents.append(np.repeat([s[0] for s in segments], 2 * rim_rings))
        corner_weights.append(np.array(rim_corners))
    return SurfaceSkin(
        triangles=np.concatenate(triangles),
        barycentrics=np.vstack(barycentrics),
        offsets=np.concatenate(offsets),
        faces=np.vstack(shell_faces),
        face_parents=np.concatenate(parents),
        corner_barycentrics=np.concatenate(corner_weights),
    )


def author_surface_shell(
    stage: Usd.Stage,
    sim_prim: Usd.Prim,
    shell_path: Sdf.Path,
    *,
    thickness: float,
    shell: SurfaceShell,
    rest_points: np.ndarray,
    material: UsdShade.Material | None,
) -> Usd.Prim:
    """Author the closed display shell PhysX skins onto the simulation surface.

    Both meshes bind in the flat rest shape, so each shell point follows the surface triangle it
    was placed on; the shell starts at the simulation surface's initial points. The embedding is
    also authored (``usdcraft:skin:*``) for consumers that move the shell themselves.
    """
    sim = UsdGeom.Mesh(sim_prim)
    points = np.asarray(sim.GetPointsAttr().Get(), dtype=float)
    faces = np.asarray(sim.GetFaceVertexIndicesAttr().Get(), dtype=int).reshape(-1, 3)
    skin = surface_skin(
        rest_points, faces, thickness=thickness, edge=shell.edge, pile=shell.pile, seed=shell.seed
    )
    embedding = (skin.triangles, skin.barycentrics, skin.offsets)
    parent = stage.GetPrimAtPath(shell_path.GetParentPath())
    if not parent or not parent.GetTypeName():
        UsdGeom.Xform.Define(stage, shell_path.GetParentPath())
    mesh = UsdGeom.Mesh.Define(stage, shell_path)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    initial = skin_points(points, faces, *embedding)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(initial.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(skin.faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(skin.faces.reshape(-1).astype(np.int32)))
    low, high = initial.min(axis=0), initial.max(axis=0)
    mesh.CreateExtentAttr([Gf.Vec3f(*map(float, low)), Gf.Vec3f(*map(float, high))])
    st = UsdGeom.PrimvarsAPI(sim_prim).GetPrimvar("st")
    if st and st.HasValue():
        values = np.asarray(st.ComputeFlattened(), dtype=float)
        vertex = st.GetInterpolation() == UsdGeom.Tokens.vertex
        face_uv = values[faces] if vertex else values.reshape(-1, 3, 2)
        corner_uv = np.einsum("kci,kij->kcj", skin.corner_barycentrics, face_uv[skin.face_parents])
        if vertex:
            # A seamless surface keeps one UV per shell point.
            uv = np.zeros((len(initial), 2))
            uv[skin.faces.reshape(-1)] = corner_uv.reshape(-1, 2)
            interpolation, data = UsdGeom.Tokens.vertex, uv
        else:
            interpolation, data = UsdGeom.Tokens.faceVarying, corner_uv.reshape(-1, 2)
        set_uv_primvar(mesh.GetPrim(), data, interpolation)
    if material is not None:
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    prim = mesh.GetPrim()
    _author_skin(prim, embedding)
    author_bind_pose(sim_prim, rest_points)
    author_bind_pose(prim, skin_points(rest_points, faces, *embedding))
    # The simulation surface stays in the asset for physics but is hidden from rendering.
    sim.GetPurposeAttr().Set(UsdGeom.Tokens.guide)
    return prim


def _author_skin(prim: Usd.Prim, embedding: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
    triangles, barycentrics, offsets = embedding
    prim.CreateAttribute("usdcraft:skin:triangles", Sdf.ValueTypeNames.IntArray).Set(
        Vt.IntArray.FromNumpy(np.asarray(triangles).astype(np.int32))
    )
    prim.CreateAttribute("usdcraft:skin:barycentrics", Sdf.ValueTypeNames.Float3Array).Set(
        Vt.Vec3fArray.FromNumpy(np.asarray(barycentrics).astype(np.float32))
    )
    prim.CreateAttribute("usdcraft:skin:offsets", Sdf.ValueTypeNames.FloatArray).Set(
        Vt.FloatArray.FromNumpy(np.asarray(offsets).astype(np.float32))
    )


def author_bind_pose(prim: Usd.Prim, points: np.ndarray) -> None:
    """The bind pose PhysX embeds a mesh under a deformable body in (``OmniPhysicsDeformablePoseAPI``)."""
    _apply_api_schema_token(prim, "OmniPhysicsDeformablePoseAPI:default")
    prim.CreateAttribute(
        "deformablePose:default:omniphysics:purposes",
        Sdf.ValueTypeNames.TokenArray,
        custom=False,
    ).Set(["bindPose"])
    prim.CreateAttribute(
        "deformablePose:default:omniphysics:points",
        Sdf.ValueTypeNames.Point3fArray,
        custom=False,
    ).Set(Vt.Vec3fArray.FromNumpy(np.asarray(points, dtype=np.float32)))


def surface_embedding(
    surface_points: np.ndarray, faces: np.ndarray, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Embed ``points`` in the nearest triangle of a surface, as :func:`skin_points` reads them.

    Each point keeps the barycentric weights of its projection onto that triangle's plane (outside
    the triangle for a point beyond the surface's edge) and its height along the interpolated
    surface normal there.
    """
    import trimesh

    surface_points = np.asarray(surface_points, dtype=float)
    faces = np.asarray(faces, dtype=int).reshape(-1, 3)
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    shape = trimesh.Trimesh(surface_points, faces, process=False)
    _, _, triangles = trimesh.proximity.closest_point(shape, points)
    corners = surface_points[faces[triangles]]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    height = np.einsum("ij,ij->i", points - corners[:, 0], normal)
    projected = points - height[:, None] * normal
    barycentrics = trimesh.triangles.points_to_barycentric(corners, projected)
    zero = np.zeros(len(points))
    base = skin_points(surface_points, faces, triangles, barycentrics, zero)
    direction = skin_points(surface_points, faces, triangles, barycentrics, zero + 1.0) - base
    offsets = np.einsum("ij,ij->i", points - base, direction)
    return np.asarray(triangles, dtype=int), barycentrics, offsets


# A decoration triangle longer than the sheet's edges is split, at most to this many triangles per
# decoration mesh, so it bends with the sheet instead of cutting through it as a flat facet.
_MAX_DECORATION_TRIANGLES = 50_000


def _decoration_mesh(
    prim: Usd.Prim,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None] | None:
    """Points, triangles and per-point UVs of a decoration Mesh; None if it cannot be split
    without losing data (polygons, subsets or face-varying primvars)."""
    mesh = UsdGeom.Mesh(prim)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
    if not len(counts) or np.any(counts != 3) or UsdGeom.Subset.GetAllGeomSubsets(mesh):
        return None
    uv = None
    for primvar in UsdGeom.PrimvarsAPI(prim).GetPrimvars():
        if primvar.GetInterpolation() in (UsdGeom.Tokens.faceVarying, UsdGeom.Tokens.uniform):
            return None
        if primvar.GetPrimvarName() == "st" and primvar.HasValue():
            if primvar.GetInterpolation() != UsdGeom.Tokens.vertex:
                return None
            uv = np.asarray(primvar.ComputeFlattened(), dtype=float)
        elif primvar.GetInterpolation() != UsdGeom.Tokens.constant:
            return None
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int).reshape(-1, 3)
    return points, faces, uv


def author_surface_decoration(
    prim: Usd.Prim,
    *,
    authored_points: np.ndarray,
    rest_points: np.ndarray,
    points: np.ndarray,
    faces: np.ndarray,
) -> None:
    """Make one decoration Mesh (its points authored beside the sheet) follow a dynamic surface.

    The decoration is embedded in the sheet as authored, binds in the rest shape so PhysX skins it
    onto the simulation, starts on the simulation's initial points, and carries its embedding
    (``usdcraft:skin:*``) for consumers that move it themselves. Triangles longer than the sheet's
    median edge are split first, the new points keeping the height of the corners they come from:
    a flat facet of a coarse decal wrapped on a curved wall otherwise cuts through the wall.
    """
    from trimesh import remesh

    faces = np.asarray(faces, dtype=int).reshape(-1, 3)
    authored_points = np.asarray(authored_points, dtype=float)
    mesh = UsdGeom.Mesh(prim)
    decoration = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    embedding = surface_embedding(authored_points, faces, decoration)
    lengths = np.linalg.norm(
        authored_points[faces] - authored_points[np.roll(faces, -1, axis=1)], axis=2
    )
    target = float(np.median(lengths))
    loaded = _decoration_mesh(prim)
    if loaded is not None:
        vertices, triangles, uv = loaded
        heights = embedding[2]
        split = False
        while len(triangles) * 4 <= _MAX_DECORATION_TRIANGLES:
            edges = vertices[triangles] - vertices[np.roll(triangles, -1, axis=1)]
            if np.linalg.norm(edges, axis=2).max() <= target:
                break
            attributes = {"height": heights[:, None]}
            if uv is not None:
                attributes["uv"] = uv
            vertices, triangles, attributes = remesh.subdivide(
                vertices, triangles, vertex_attributes=attributes
            )
            heights = attributes["height"][:, 0]
            uv = attributes.get("uv")
            split = True
        if split:
            triangles_of, barycentrics, _ = surface_embedding(authored_points, faces, vertices)
            embedding = (triangles_of, barycentrics, heights)
            mesh.GetFaceVertexCountsAttr().Set(
                Vt.IntArray.FromNumpy(np.full(len(triangles), 3, np.int32))
            )
            mesh.GetFaceVertexIndicesAttr().Set(
                Vt.IntArray.FromNumpy(triangles.reshape(-1).astype(np.int32))
            )
            if uv is not None:
                set_uv_primvar(prim, uv, UsdGeom.Tokens.vertex)
    initial = skin_points(points, faces, *embedding)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(initial.astype(np.float32)))
    low, high = initial.min(axis=0), initial.max(axis=0)
    mesh.GetExtentAttr().Set([Gf.Vec3f(*map(float, low)), Gf.Vec3f(*map(float, high))])
    _author_skin(prim, embedding)
    author_bind_pose(prim, skin_points(rest_points, faces, *embedding))


def read_surface_skin(prim: Usd.Prim) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The ``usdcraft:skin:*`` embedding of a display shell or decoration mesh, or None."""
    triangles = prim.GetAttribute("usdcraft:skin:triangles")
    if not prim.IsA(UsdGeom.Mesh) or not triangles or not triangles.HasValue():
        return None
    return (
        np.asarray(triangles.Get(), dtype=int),
        np.asarray(prim.GetAttribute("usdcraft:skin:barycentrics").Get(), dtype=float),
        np.asarray(prim.GetAttribute("usdcraft:skin:offsets").Get(), dtype=float),
    )


def _attr(prim: Usd.Prim, name: str, value: float) -> None:
    prim.CreateAttribute(name, Sdf.ValueTypeNames.Float, custom=False).Set(float(value))


def _material_path(body: Usd.Prim) -> Sdf.Path:
    scope = Sdf.Path("/Asset/PhysicsMaterials/DynamicSurfaces")
    suffix = 2
    while (existing := body.GetStage().GetPrimAtPath(scope)) and not existing.IsA(UsdGeom.Scope):
        scope = Sdf.Path(f"/Asset/PhysicsMaterials/DynamicSurfaces_{suffix}")
        suffix += 1
    return scope.AppendChild(body.GetName())


def author_surface(
    body: Usd.Prim, mesh_prim: Usd.Prim, props: SurfaceDeformableProperties
) -> float:
    mesh = UsdGeom.Mesh(mesh_prim)
    if not mesh or any(n != 3 for n in mesh.GetFaceVertexCountsAttr().Get()):
        raise ValidationError("Dynamic surface requires a single triangle Mesh")
    points = mesh.GetPointsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    area = surface_area(points, indices)
    mass = area * props.area_density
    if not np.isfinite(mass) or mass <= 0:
        raise ValidationError("Surface mass must be finite and positive")
    _apply_api_schema_token(body, "OmniPhysicsDeformableBodyAPI")
    _attr(body, "omniphysics:mass", mass)
    body.SetCustomDataByKey("usdcraft:surfaceParameterProvenance", props.provenance)
    body.SetCustomDataByKey("usdcraft:surfaceAreaM2", area)
    _apply_api_schema_token(mesh_prim, "OmniPhysicsSurfaceDeformableSimAPI")
    mesh_prim.CreateAttribute(
        "omniphysics:restShapePoints", Sdf.ValueTypeNames.Point3fArray, custom=False
    ).Set(points)
    mesh_prim.CreateAttribute(
        "omniphysics:restTriVtxIndices", Sdf.ValueTypeNames.Int3Array, custom=False
    ).Set([Gf.Vec3i(*map(int, face)) for face in np.asarray(indices).reshape(-1, 3)])
    # PhysX bends toward flat ("flatDefault") unless told to keep the rest shape's angles;
    # Newton takes its rest angles from the rest shape already.
    mesh_prim.CreateAttribute(
        "omniphysics:restBendAnglesDefault",
        Sdf.ValueTypeNames.Token,
        custom=False,
        variability=Sdf.VariabilityUniform,
    ).Set("restShapeDefault")
    UsdPhysics.CollisionAPI.Apply(mesh_prim).CreateCollisionEnabledAttr(True)
    mesh.CreateDoubleSidedAttr(True)
    UsdGeom.Scope.Define(body.GetStage(), _material_path(body).GetParentPath())
    mat = UsdShade.Material.Define(body.GetStage(), _material_path(body))
    UsdShade.MaterialBindingAPI.Apply(body).Bind(mat, materialPurpose="physics")
    UsdShade.MaterialBindingAPI.Apply(mesh_prim).Bind(mat, materialPurpose="physics")
    return mass


def _world_height(mesh_prim: Usd.Prim, points: Any) -> float:
    """Height (+Z) of mesh-local ``points`` placed by the mesh's transform."""
    matrix = UsdGeom.Xformable(mesh_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    rotation = np.array([[matrix[i][j] for j in range(3)] for i in range(3)], dtype=float)
    local = np.asarray(points, dtype=float).reshape(-1, 3)
    heights = local @ rotation[:, 2]
    return float(heights.max() - heights.min()) if len(heights) else 0.0


def surface_iteration_input(
    stage: Usd.Stage, mesh_path: Sdf.Path, props: SurfaceDeformableProperties
) -> SurfaceInput:
    """What a dynamic surface's PhysX solver iterations depend on, judged on its rest shape as
    the compile report does (a folded start state is smaller)."""
    mesh_prim = stage.GetPrimAtPath(mesh_path)
    rest = mesh_prim.GetAttribute("omniphysics:restShapePoints").Get()
    return SurfaceInput(props, surface_extent(rest), _world_height(mesh_prim, rest))


def author_surface_backend(
    stage: Usd.Stage,
    body_path: Sdf.Path,
    mesh_path: Sdf.Path,
    props: SurfaceDeformableProperties,
    backend: Literal["physx", "newton"],
    iterations: int,
) -> None:
    """Backend schemas of one dynamic surface; ``iterations`` are its PhysX solver position
    iterations (``_iterations.plan_iterations``)."""
    body = stage.OverridePrim(body_path)
    material = stage.OverridePrim(_material_path(body))
    if backend == "physx":
        _apply_api_schema_token(body, "PhysxSurfaceDeformableBodyAPI")
        body.CreateAttribute(
            "physxDeformableBody:selfCollision", Sdf.ValueTypeNames.Bool, custom=False
        ).Set(True)
        # Air drag stand-in for light sheets (PhysX simulates no air): a per-node velocity
        # damping, see deformable.surface_air_damping. Heavier ones keep PhysX's default 0.
        if damping := surface_air_damping(props):
            _attr(body, "physxDeformableBody:linearDamping", damping)
        # Fresh self-collision pairs within a step, see deformable.surface_collision_pair_updates.
        pair_updates = surface_collision_pair_updates(props, iterations)
        if pair_updates > iterations:
            raise ValidationError(
                f"surface_deformable.collision_pair_updates ({pair_updates}) "
                f"must not exceed its PhysX solver iterations ({iterations})"
            )
        body.CreateAttribute(
            "physxDeformableBody:collisionPairUpdateFrequency", Sdf.ValueTypeNames.Int, custom=False
        ).Set(pair_updates)
        if iterations != DEFAULT_SURFACE_SOLVER_ITERATIONS:
            # PhysX's own default otherwise; a loader on Isaac Sim 6.0.1 re-authors this value on
            # the open stage (usdcraft.simulation.attachments.apply_deformable_solver_iterations).
            body.CreateAttribute(
                "physxDeformableBody:solverPositionIterationCount",
                Sdf.ValueTypeNames.Int,
                custom=False,
            ).Set(iterations)
        _apply_api_schema_token(material, "OmniPhysicsBaseMaterialAPI")
        _apply_api_schema_token(material, "OmniPhysicsDeformableMaterialAPI")
        _apply_api_schema_token(material, "OmniPhysicsSurfaceDeformableMaterialAPI")
        _apply_api_schema_token(material, "PhysxDeformableMaterialAPI")
        _apply_api_schema_token(material, "PhysxSurfaceDeformableMaterialAPI")
        p = props.physx
        for name, value in {
            "omniphysics:density": props.density,
            "omniphysics:surfaceThickness": props.thickness,
            "omniphysics:youngsModulus": props.youngs_modulus,
            "omniphysics:poissonsRatio": props.poissons_ratio,
            "omniphysics:staticFriction": p.static_friction,
            "omniphysics:dynamicFriction": p.dynamic_friction,
            "omniphysics:surfaceBendStiffness": p.bend_stiffness,
            "physxDeformableMaterial:elasticityDamping": p.elasticity_damping,
            "physxDeformableMaterial:bendDamping": p.bend_damping,
        }.items():
            _attr(material, name, value)
        mesh = stage.OverridePrim(mesh_path)
        _apply_api_schema_token(mesh, "PhysxCollisionAPI")
        _attr(mesh, "physxCollision:restOffset", p.rest_offset)
        _attr(mesh, "physxCollision:contactOffset", p.contact_offset)
    else:
        n = props.newton
        for name, value in {
            "density": props.area_density,
            "particleRadius": n.particle_radius,
            "triKe": n.tri_ke,
            "triKa": n.tri_ka,
            "triKd": n.tri_kd,
            "edgeKe": n.edge_ke,
            "edgeKd": n.edge_kd,
            "contactKe": n.contact_ke,
            "contactKd": n.contact_kd,
            "friction": n.friction,
        }.items():
            _attr(material, f"newton:{name}", value)
        body.SetCustomDataByKey("usdcraft:surfaceLoader", "usdcraft.newton_surface.v1")
        author_surface_newton_native(stage, body, stage.OverridePrim(mesh_path), material, props)


# Newton's ModelBuilder.add_usd (1.8) imports a dynamic surface from the canonical deformable
# schemas of the OpenUSD physics proposal, which the shared layer writes under Isaac Sim's
# OmniPhysics names. Its cloth importer sets the membrane stiffness tri_ke from
# physics:surfaceStretchStiffness and the dihedral bending coefficient edge_ke from
# physics:surfaceBendStiffness as given, and the particle radius from half the thickness.
NEWTON_SURFACE_NATIVE = "newton.add_usd.surface.v1"


def author_surface_newton_native(
    stage: Usd.Stage,
    body: Usd.Prim,
    mesh: Usd.Prim,
    material: Usd.Prim,
    props: SurfaceDeformableProperties,
) -> None:
    """Canonical ``Physics*`` surface schemas on the Newton entry, carrying the explicit Newton
    coefficients so that ``add_usd`` builds the same cloth as ``usdcraft.newton_surface.v1``.

    Membrane and bend damping, the area term and the soft contact coefficients have no
    canonical attribute (Newton takes them from builder or model defaults); they stay as the
    ``newton:*`` material fields for the consumer to apply.
    """
    n = props.newton
    _apply_api_schema_token(body, "PhysicsDeformableBodyAPI")
    _apply_api_schema_token(mesh, "PhysicsSurfaceDeformableSimAPI")
    _apply_api_schema_token(mesh, "PhysicsCollisionAPI")
    _apply_api_schema_token(material, "PhysicsBaseMaterialAPI")
    _apply_api_schema_token(material, "PhysicsDeformableMaterialAPI")
    _apply_api_schema_token(material, "PhysicsSurfaceDeformableMaterialAPI")
    source = stage.GetPrimAtPath(mesh.GetPath())
    for name in ("restShapePoints", "restTriVtxIndices"):
        value = source.GetAttribute(f"omniphysics:{name}").Get()
        if value is None:
            continue
        canonical = "restTriVertexIndices" if name == "restTriVtxIndices" else name
        type_name = source.GetAttribute(f"omniphysics:{name}").GetTypeName()
        mesh.CreateAttribute(f"physics:{canonical}", type_name, custom=False).Set(value)
    rest_bend = source.GetAttribute("omniphysics:restBendAnglesDefault").Get()
    mesh.CreateAttribute(
        "physics:restBendAnglesDefault", Sdf.ValueTypeNames.Token, custom=False
    ).Set("restShape" if rest_bend == "restShapeDefault" else "flat")
    # The particle radius is half the thickness, so the thickness carries the radius and the
    # density the areal mass (Newton masses each triangle as density x area x thickness).
    thickness = 2.0 * n.particle_radius
    mesh.CreateAttribute("physics:thicknesses", Sdf.ValueTypeNames.FloatArray, custom=False).Set(
        Vt.FloatArray([thickness])
    )
    mesh.CreateAttribute(
        "physics:thicknesses:elementType", Sdf.ValueTypeNames.Token, custom=False
    ).Set("constant")
    for name, value in {
        "physics:density": props.area_density / thickness,
        "physics:youngsModulus": props.youngs_modulus,
        "physics:poissonsRatio": props.poissons_ratio,
        "physics:surfaceStretchStiffness": n.tri_ke,
        "physics:surfaceBendStiffness": n.edge_ke,
        "physics:dynamicFriction": n.friction,
        "physics:staticFriction": n.friction,
    }.items():
        _attr(material, name, value)
    body.SetCustomDataByKey("usdcraft:newtonLoader", NEWTON_SURFACE_NATIVE)


def validate_surfaces(stage: Usd.Stage, backend: str) -> bool:
    """Check exported dynamic declarations actually bind simulation, collision and material."""
    found = False
    for body in stage.Traverse():
        if body.GetCustomDataByKey("usdcraft:bodyRealization") != "dynamic_deformable":
            continue
        if body.GetCustomDataByKey("usdcraft:volumeDeformable"):
            continue  # a dynamic volume: checked by _usd_volume.validate_volumes
        found = True

        def require(condition: object, message: str) -> None:
            if not condition:
                raise ValidationError(f"Dynamic surface {body.GetPath()}: {message}")

        def has_schema(prim: Usd.Prim, name: str) -> bool:
            schemas = prim.GetMetadata("apiSchemas")
            return bool(schemas and name in schemas.GetAppliedItems())

        require(has_schema(body, "OmniPhysicsDeformableBodyAPI"), "missing deformable body API")
        require(not body.HasAPI(UsdPhysics.RigidBodyAPI), "cannot be a rigid body")
        meshes = [
            p
            for p in Usd.PrimRange(body)
            if p.IsA(UsdGeom.Mesh) and has_schema(p, "OmniPhysicsSurfaceDeformableSimAPI")
        ]
        require(len(meshes) == 1, "requires one simulation mesh")
        for skin in Usd.PrimRange(body):
            if skin.IsA(UsdGeom.Mesh) and skin != meshes[0]:
                require(
                    has_schema(skin, "OmniPhysicsDeformablePoseAPI:default"),
                    f"display mesh {skin.GetPath()} has no bind pose",
                )
        mesh = UsdGeom.Mesh(meshes[0])
        require(
            meshes[0] == body or meshes[0].GetParent() == body,
            "simulation mesh must be the body or an immediate child",
        )
        require(has_schema(meshes[0], "OmniPhysicsSurfaceDeformableSimAPI"), "missing sim API")
        require(meshes[0].HasAPI(UsdPhysics.CollisionAPI), "missing simulation collision API")
        require(
            UsdPhysics.CollisionAPI(meshes[0]).GetCollisionEnabledAttr().Get(), "collision disabled"
        )
        rest = meshes[0].GetAttribute("omniphysics:restShapePoints").Get()
        tris = meshes[0].GetAttribute("omniphysics:restTriVtxIndices").Get()
        require(rest is not None and tris is not None, "missing rest shape")
        require(len(rest) == len(mesh.GetPointsAttr().Get()), "rest points differ in count")
        require(
            np.array_equal(np.asarray(tris).reshape(-1), mesh.GetFaceVertexIndicesAttr().Get()),
            "rest topology differs",
        )
        material, _ = UsdShade.MaterialBindingAPI(body).ComputeBoundMaterial("physics")
        require(material, "missing body physics material binding")
        mesh_material, _ = UsdShade.MaterialBindingAPI(meshes[0]).ComputeBoundMaterial("physics")
        require(
            mesh_material and material.GetPath() == mesh_material.GetPath(),
            "simulation material differs from body binding",
        )
        prim = material.GetPrim()

        def number(prim: Usd.Prim, name: str, *, positive: bool = False) -> float:
            attr = prim.GetAttribute(name)
            value = attr.Get() if attr else None
            if value is None or not np.isfinite(value):
                raise ValidationError(f"Dynamic surface {body.GetPath()}: missing/invalid {name}")
            require(value > 0 if positive else value >= 0, f"invalid {name}")
            return float(value)

        mass = number(body, "omniphysics:mass", positive=True)
        area = body.GetCustomDataByKey("usdcraft:surfaceAreaM2")
        require(area is not None and area > 0, "missing surface area")
        if backend == "physx":
            for schema in (
                "OmniPhysicsBaseMaterialAPI",
                "OmniPhysicsDeformableMaterialAPI",
                "PhysxDeformableMaterialAPI",
            ):
                require(has_schema(prim, schema), f"missing material API {schema}")
            require(has_schema(body, "PhysxSurfaceDeformableBodyAPI"), "missing PhysX body API")
            require(
                has_schema(prim, "OmniPhysicsSurfaceDeformableMaterialAPI"),
                "missing surface material API",
            )
            require(
                has_schema(prim, "PhysxSurfaceDeformableMaterialAPI"), "missing PhysX material API"
            )
            density = number(prim, "omniphysics:density", positive=True)
            thickness = number(prim, "omniphysics:surfaceThickness", positive=True)
            require(
                np.isclose(mass, area * density * thickness, rtol=1e-5),
                "mass differs from density/thickness",
            )
            number(prim, "omniphysics:youngsModulus", positive=True)
            require(number(prim, "omniphysics:poissonsRatio") < 0.5, "invalid Poisson ratio")
            for name in (
                "omniphysics:staticFriction",
                "omniphysics:dynamicFriction",
                "omniphysics:surfaceBendStiffness",
                "physxDeformableMaterial:elasticityDamping",
                "physxDeformableMaterial:bendDamping",
            ):
                number(prim, name)
            require(has_schema(meshes[0], "PhysxCollisionAPI"), "missing PhysX collision API")
            rest_offset = number(meshes[0], "physxCollision:restOffset")
            require(
                number(meshes[0], "physxCollision:contactOffset") > rest_offset,
                "invalid contact offsets",
            )
        elif backend == "newton":
            density = number(prim, "newton:density", positive=True)
            require(np.isclose(mass, area * density, rtol=1e-5), "mass differs from area density")
            for name in (
                "particleRadius",
                "triKe",
                "triKa",
                "triKd",
                "edgeKe",
                "edgeKd",
                "contactKe",
                "contactKd",
                "friction",
            ):
                number(
                    prim,
                    f"newton:{name}",
                    positive=name in {"particleRadius", "triKe", "contactKe"},
                )
            require(
                body.GetCustomDataByKey("usdcraft:surfaceLoader") == "usdcraft.newton_surface.v1",
                "missing Newton loader contract",
            )
    return found
