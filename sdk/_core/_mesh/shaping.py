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

"""Modelling operations on finished meshes: mirror, arrays, solidify and local pushes.

They mirror the everyday modifiers of a mesh modeller: build half of a symmetric object and mirror
it, repeat a stud or eyelet in a row or around an axis, give an open surface a wall thickness, or
push a region of a surface out or in with a smooth falloff. Every operation returns a new
MeshGeometry and keeps the input untouched.
"""

from __future__ import annotations

from math import cos, pi, sin
from typing import Literal, Sequence, Tuple

import numpy as np

from .common import _clear_manifold_provenance, _clear_primitive_provenance
from .primitives import MeshGeometry
from .smoothing import _vertex_normals

Vec3 = Tuple[float, float, float]
Axis = Literal["x", "y", "z"]
_AXES = {"x": 0, "y": 1, "z": 2}


def _axis_index(axis: str) -> int:
    if axis not in _AXES:
        raise ValueError("axis must be 'x', 'y' or 'z'")
    return _AXES[axis]


def _from_arrays(vertices: np.ndarray, faces: np.ndarray) -> MeshGeometry:
    return MeshGeometry(
        vertices=[(float(x), float(y), float(z)) for x, y, z in vertices],
        faces=[(int(a), int(b), int(c)) for a, b, c in faces],
    )


def _arrays(geometry: MeshGeometry) -> tuple[np.ndarray, np.ndarray]:
    vertices = np.asarray(geometry.vertices, dtype=float).reshape(-1, 3)
    faces = np.asarray(geometry.faces, dtype=np.int64).reshape(-1, 3)
    return vertices, faces


def _copies(geometry: MeshGeometry, placed: Sequence[np.ndarray], faces: Sequence[np.ndarray]):
    """One mesh of several placed copies of ``geometry``; its UVs repeat on every copy."""
    vertices, joined, offset = [], [], 0
    for v, f in zip(placed, faces):
        vertices.append(v)
        joined.append(f + offset)
        offset += len(v)
    out = _from_arrays(np.vstack(vertices), np.vstack(joined))
    if geometry.uvs is not None:
        out.uvs = [(float(u), float(v)) for u, v in geometry.uvs] * len(placed)
    out.normal_crease_deg = geometry.normal_crease_deg
    return out


def mirror_geometry(
    geometry: MeshGeometry, *, axis: Axis = "x", keep_original: bool = True
) -> MeshGeometry:
    """Reflect ``geometry`` across the plane where ``axis`` is 0.

    With ``keep_original`` the result holds both halves, so model one side of a symmetric object
    (a shoe's eyelets, a face, a bag's handle mount) and mirror it. Faces are rewound so the
    mirrored half still faces outward. Halves that meet on the plane stay separate shells; join
    them with ``boolean_union(..., merge_planar_faces=False)`` when they must be one solid.
    """

    index = _axis_index(axis)
    vertices, faces = _arrays(geometry)
    mirrored = vertices.copy()
    mirrored[:, index] *= -1.0
    flipped = faces[:, [0, 2, 1]]
    if not keep_original:
        return _copies(geometry, [mirrored], [flipped])
    return _copies(geometry, [vertices, mirrored], [faces, flipped])


def array_geometry(geometry: MeshGeometry, count: int, *, step: Vec3) -> MeshGeometry:
    """``count`` copies of ``geometry``, each moved ``step`` metres further than the last."""

    count = int(count)
    if count < 1:
        raise ValueError("count must be >= 1")
    vertices, faces = _arrays(geometry)
    shift = np.asarray(step, dtype=float).reshape(3)
    return _copies(geometry, [vertices + k * shift for k in range(count)], [faces] * count)


def radial_array_geometry(
    geometry: MeshGeometry,
    count: int,
    *,
    axis: Axis = "z",
    center: Vec3 = (0.0, 0.0, 0.0),
    angle: float = 2 * pi,
) -> MeshGeometry:
    """``count`` copies of ``geometry`` turned about an axis through ``center``.

    The copies span ``angle`` radians: a full turn spaces them evenly (spokes, petals, the
    eyelets around a cap), a partial one places the first and last at its ends.
    """

    count = int(count)
    if count < 1:
        raise ValueError("count must be >= 1")
    index = _axis_index(axis)
    vertices, faces = _arrays(geometry)
    origin = np.asarray(center, dtype=float).reshape(3)
    full = abs(abs(float(angle)) - 2 * pi) < 1e-9
    step = float(angle) / (count if full or count == 1 else count - 1)
    a, b = [i for i in range(3) if i != index]
    placed = []
    for k in range(count):
        c, s = cos(k * step), sin(k * step)
        local = vertices - origin
        turned = local.copy()
        turned[:, a] = c * local[:, a] - s * local[:, b]
        turned[:, b] = s * local[:, a] + c * local[:, b]
        placed.append(turned + origin)
    return _copies(geometry, placed, [faces] * count)


def solidify_geometry(
    surface: MeshGeometry, thickness: float, *, offset: float = 0.0
) -> MeshGeometry:
    """Give an open (or closed) surface a wall: a closed shell ``thickness`` metres thick.

    The surface's face winding sets its outside. ``offset`` places the wall: 1 grows it entirely
    outward, -1 inward, 0 centres it on the surface. Open boundary edges are closed with a rim, so
    a cap crown, a bag panel or a cloth piece modelled as a sheet becomes a solid. Keep the
    thickness well below the surface's tightest curvature radius. The result has no UVs; add them
    with ``project_uvs``.
    """

    thickness = float(thickness)
    offset = float(offset)
    if thickness <= 0:
        raise ValueError("thickness must be > 0")
    if not -1.0 <= offset <= 1.0:
        raise ValueError("offset must be between -1 and 1")
    vertices, faces = _arrays(surface)
    if len(faces) == 0:
        raise ValueError("surface has no faces")
    normals = _vertex_normals(vertices, faces)
    outer = vertices + normals * thickness * (1.0 + offset) / 2.0
    inner = vertices - normals * thickness * (1.0 - offset) / 2.0
    n = len(vertices)
    shell = [faces, faces[:, [0, 2, 1]] + n]
    # Boundary edges are used by exactly one face, in that face's winding order.
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    undirected = np.sort(directed, axis=1)
    _, inverse, counts = np.unique(undirected, axis=0, return_inverse=True, return_counts=True)
    boundary = directed[counts[inverse.reshape(-1)] == 1]
    if len(boundary):
        a, b = boundary[:, 0], boundary[:, 1]
        shell.append(np.column_stack([b, a, a + n]))
        shell.append(np.column_stack([b, a + n, b + n]))
    return _from_arrays(np.vstack([outer, inner]), np.vstack(shell))


def push_geometry(
    geometry: MeshGeometry,
    *,
    center: Vec3,
    radius: float,
    offset: Vec3,
) -> MeshGeometry:
    """Move the vertices within ``radius`` of ``center`` by up to ``offset`` with a smooth falloff.

    A vertex at the centre moves the full ``offset``; the move fades to zero at ``radius``
    (weight ``(1 - (d / radius)**2)**2``). Push a toe box up, dent a cushion, raise a knuckle or
    pinch a waist without rebuilding the form. Keep the push smaller than ``radius`` so the
    surface does not fold over itself.
    """

    radius = float(radius)
    if radius <= 0:
        raise ValueError("radius must be > 0")
    out = geometry.copy()
    vertices = np.asarray(out.vertices, dtype=float).reshape(-1, 3)
    distance = np.linalg.norm(vertices - np.asarray(center, dtype=float), axis=1)
    weight = np.clip(1.0 - (distance / radius) ** 2, 0.0, None) ** 2
    moved = vertices + weight[:, None] * np.asarray(offset, dtype=float).reshape(1, 3)
    out.vertices = [(float(x), float(y), float(z)) for x, y, z in moved]
    # The pushed mesh is no longer the solid or primitive it was copied from.
    _clear_manifold_provenance(out)
    _clear_primitive_provenance(out)
    return out


# A plush body carries this many pile triangles at most (about a 30 cm toy at 2 mm).
_MAX_PILE_TRIANGLES = 400_000


def pile_geometry(
    geometry: MeshGeometry,
    *,
    pile: float = 0.0015,
    edge: float = 0.002,
    seed: int = 0,
) -> MeshGeometry:
    """A plush body's surface with towel-like pile: tufts about 3 mm across, sunk between.

    The closed mesh is refined to triangles about ``edge`` metres across, then every point sinks
    inward by up to ``pile`` metres between random tufts, the same pattern a terry towel's display
    shell uses. Pair it with ``project_uvs`` and ``fabric_textures(weave="terry")`` so the pile
    is shaded like towel cloth. Model the body first (SDF, lathe or loft) and pile it last; the
    result stays one closed mesh that can keep colliding.
    """

    from .._pile import _pile_depth
    from .booleans import _manifold_from_geometry
    from .smoothing import _geometry_from_manifold_mesh

    pile, edge = float(pile), float(edge)
    if not pile > 0 or not edge >= 0.0005:
        raise ValueError("pile must be > 0 and edge at least 0.0005 m")
    manifold = _manifold_from_geometry(geometry, name="geometry")
    estimate = 4.0 * manifold.surface_area() / (edge * edge * 3**0.5)
    if estimate > _MAX_PILE_TRIANGLES:
        raise ValueError(
            f"pile at edge {edge} m would need about {estimate:.0f} triangles; raise edge"
        )
    refined = _geometry_from_manifold_mesh(
        manifold.refine_to_length(edge), normal_crease_deg=geometry.normal_crease_deg
    )
    vertices, faces = _arrays(refined)
    normals = _vertex_normals(vertices, faces)
    sunk = vertices - normals * _pile_depth(vertices, pile, edge, seed)[:, None]
    return _from_arrays(sunk, faces)
