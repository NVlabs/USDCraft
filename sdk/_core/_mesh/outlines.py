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

"""Soft-goods shaping helpers: rounded outline slabs, whole-mesh warps and projected UVs.

A sole, a cap brim, a strap or a bag panel is a 2D outline given a thickness and rounded edges; a
toe spring or a curved brim is that slab warped. These helpers return ordinary MeshGeometry so
they combine with lofts, booleans and smoothing.
"""

from __future__ import annotations

from math import cos, pi, sin
from typing import Callable, Iterable, List, Literal, Tuple

import numpy as np

from .common import (
    _clear_manifold_provenance,
    _clear_primitive_provenance,
    _triangulate_polygon,
    sample_catmull_rom_spline_2d,
)
from .health import _signed_triangle_volume
from .primitives import MeshGeometry

Vec2 = Tuple[float, float]
Vec3 = Tuple[float, float, float]


def _resample_closed(points: np.ndarray, count: int) -> np.ndarray:
    """``count`` points evenly spaced by arc length around a closed polyline."""

    closed = np.vstack([points, points[:1]])
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(lengths)])
    targets = np.linspace(0.0, arc[-1], count, endpoint=False)
    return np.column_stack([np.interp(targets, arc, closed[:, i]) for i in range(2)])


def _signed_area(points: np.ndarray) -> float:
    x, y = points[:, 0], points[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def rounded_slab_geometry(
    outline: Iterable[Vec2],
    thickness: float,
    *,
    edge_radius: float,
    samples: int = 96,
    edge_steps: int = 6,
    smooth: bool = True,
) -> MeshGeometry:
    """A closed 2D ``outline`` in XY extruded to ``thickness`` along Z with rounded rim edges.

    The slab is centred on Z = 0. ``edge_radius`` (0 to half the thickness) rounds the top and
    bottom rims; it must stay below the outline's tightest corner radius. ``smooth`` passes the
    outline through a closed Catmull-Rom spline, so a few traced points give a smooth curve.
    """

    pts = np.asarray([(float(x), float(y)) for x, y in outline], dtype=float)
    if pts.ndim != 2 or len(pts) < 3 or not np.isfinite(pts).all():
        raise ValueError("outline needs at least three finite (x, y) points")
    thickness = float(thickness)
    radius = float(edge_radius)
    if thickness <= 0:
        raise ValueError("thickness must be > 0")
    if not 0 <= radius <= thickness / 2:
        raise ValueError("edge_radius must be between 0 and half the thickness")
    if smooth:
        pts = np.asarray(sample_catmull_rom_spline_2d(pts.tolist(), closed=True), dtype=float)
    pts = _resample_closed(pts, max(12, int(samples)))
    if _signed_area(pts) < 0:
        pts = pts[::-1]
    # Inward normals of a counter-clockwise loop.
    tangent = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    inward = np.column_stack([-tangent[:, 1], tangent[:, 0]])

    half = thickness / 2
    if radius > 0:
        steps = max(1, int(edge_steps))
        bottom = [pi / 2 * (1 - k / steps) for k in range(steps + 1)]
        profile = [(radius * (1 - cos(a)), -half + radius - radius * sin(a)) for a in bottom]
        top = [(radius * (1 - cos(a)), half - radius + radius * sin(a)) for a in bottom[::-1]]
        if half - radius <= 1e-12:
            top = top[1:]
        profile += top
    else:
        profile = [(0.0, -half), (0.0, half)]

    count = len(pts)
    vertices: List[Vec3] = []
    for inset, z in profile:
        ring = pts + inset * inward
        if _signed_area(ring) <= 0:
            raise ValueError("edge_radius is larger than the outline's tightest corner allows")
        vertices.extend((float(x), float(y), float(z)) for x, y in ring)
    faces: List[Tuple[int, int, int]] = []
    for row in range(len(profile) - 1):
        a, b = row * count, (row + 1) * count
        for i in range(count):
            j = (i + 1) % count
            faces.append((a + i, a + j, b + j))
            faces.append((a + i, b + j, b + i))
    cap = _triangulate_polygon([(float(x), float(y)) for x, y in pts + profile[0][0] * inward])
    top_row = (len(profile) - 1) * count
    faces.extend((c, b, a) for a, b, c in cap)
    faces.extend((top_row + a, top_row + b, top_row + c) for a, b, c in cap)

    return MeshGeometry(vertices=vertices, faces=faces)


def warp_geometry(
    geometry: MeshGeometry, fn: Callable[[float, float, float], Vec3]
) -> MeshGeometry:
    """A copy of ``geometry`` with every vertex moved to ``fn(x, y, z)``; UVs are kept.

    Use it to bend a slab or shell: a toe spring lifts the front of a sole, a cap brim curves down
    at its sides; or to move a flat slab into another plane. A warp that mirrors the mesh (swapping
    two axes, for example) would turn it inside out, so the face winding is reversed to keep a
    closed mesh facing outward. Keep the warp smooth so neighbouring vertices move together.
    """

    out = geometry.copy()
    moved = [tuple(float(c) for c in fn(float(x), float(y), float(z))) for x, y, z in out.vertices]
    if any(len(p) != 3 or not np.isfinite(p).all() for p in moved):
        raise ValueError("warp function must return finite (x, y, z) for every vertex")
    faces = np.asarray(out.faces, dtype=np.int64).reshape(-1, 3)
    before = _signed_triangle_volume(np.asarray(out.vertices, dtype=float)[faces])
    out.vertices = [(p[0], p[1], p[2]) for p in moved]
    after = _signed_triangle_volume(np.asarray(out.vertices, dtype=float)[faces])
    if before * after < 0:
        out.faces = [(a, c, b) for a, b, c in out.faces]
    # The moved mesh is no longer the solid or primitive it was copied from.
    _clear_manifold_provenance(out)
    _clear_primitive_provenance(out)
    return out


def project_uvs(
    geometry: MeshGeometry,
    *,
    mode: Literal["planar", "box"] = "box",
    axis: Literal["x", "y", "z"] = "z",
) -> MeshGeometry:
    """A copy of ``geometry`` with per-vertex UVs projected from its bounding box.

    ``planar`` projects along ``axis``; ``box`` projects each vertex along the axis its normal
    points most along, so a fabric texture keeps its scale on every side (UVs stretch where the
    projection changes). UVs span the longest bounding-box side, so ``fabric_textures(size=...)``
    takes that side as both width and length.
    """

    out = geometry.copy()
    vertices = np.asarray(out.vertices, dtype=float)
    if len(vertices) == 0:
        return out
    low = vertices.min(axis=0)
    span = float(np.max(vertices.max(axis=0) - low)) or 1.0
    local = (vertices - low) / span
    pairs = {0: (1, 2), 1: (0, 2), 2: (0, 1)}
    if mode == "planar":
        u, v = pairs["xyz".index(axis)]
        uvs = local[:, [u, v]]
    elif mode == "box":
        faces = np.asarray(out.faces, dtype=np.int64)
        normals = np.zeros_like(vertices)
        if len(faces):
            tri = vertices[faces]
            face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            for k in range(3):
                np.add.at(normals, faces[:, k], face_normals)
        dominant = np.argmax(np.abs(normals), axis=1)
        uvs = np.stack([local[i, list(pairs[int(d)])] for i, d in enumerate(dominant)])
    else:
        raise ValueError("mode must be 'planar' or 'box'")
    out.uvs = [(float(a), float(b)) for a, b in uvs]
    return out
