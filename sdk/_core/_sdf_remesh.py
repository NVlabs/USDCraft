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

"""Isotropic remeshing of coarse PhysX SDF collision meshes.

When two dynamic SDF meshes touch, PhysX tests each mesh's triangles against the other's SDF with
at most one contact per triangle and does not subdivide dynamic triangles. Long or sliver
triangles give a nested cup a few contacts that jump between triangles, so the pair sinks, spins
and tips. A collider whose surface is mostly such triangles is rebuilt with near-equilateral
triangles of a target edge length (split long edges, collapse short ones, flip edges toward
valence 6, relax vertices along the surface and project them back onto it; Botsch and Kobbelt,
"A Remeshing Approach to Multiresolution Modeling", 2004). Creases sharper than 30 degrees and
open boundaries stay fixed.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import math
import os
import tempfile
from dataclasses import dataclass, replace
from itertools import chain
from pathlib import Path
from types import ModuleType

import numpy as np
import trimesh
from scipy.spatial import cKDTree

# from a robot-workcell probe (Isaac Sim 6, nested photo cups, robot
# parked, 30 s): colliders remeshed to 2 mm and 4 mm stayed within 0.42 and 0.24 mm, 8 mm tipped
# one of four pairs, and the 25-40 mm sliver originals tipped 3 of 20. 4 mm costs a quarter of the
# triangles of 2 mm with the same residual creep.
SDF_TARGET_EDGE_M = 0.004
# A collider is remeshed when more than 5 % of its area lies in triangles longer than 1.5 x the
# target or thinner than aspect 4 (1 is equilateral).
SDF_COARSE_EDGE_M = 0.006
SDF_SLIVER_ASPECT = 4.0
SDF_COARSE_AREA_FRACTION = 0.05
# Per-step SDF contact cost grows with the triangle count; a larger collider gets a longer target.
SDF_MAX_TRIANGLES = 100_000
# A remesh that strays further than this from the source is discarded and the source kept.
SDF_MAX_DEVIATION_M = 0.002

_FEATURE_ANGLE_DEG = 30.0
# Curved regions get shorter edges so that a chord strays at most 0.25 mm, or 5 % of the radius
# of curvature, from the surface: a 1 mm wire key ring keeps a round cross-section. Where the
# result still strays further (a mug handle, a rounded rim), the local target shrinks again. No
# edge targets less than 0.25 mm.
_TOLERANCE_M = 0.00025
_RELATIVE_TOLERANCE = 0.05
_MIN_EDGE_M = 0.00025
_SIZING_ITERATIONS = 6
_MAX_SPLIT_ROUNDS = 32
# Later iterations collapse what a pass leaves behind.
_MAX_COLLAPSE_PASSES = 3
_ITERATIONS = 10
_DEVIATION_SAMPLES = 20_000
_EQUILATERAL_AREA = math.sqrt(3.0) / 4.0

# A remesh takes seconds to minutes, and one authoring loop compiles the same model several times
# (the Author's compiles and the Host gate), each in a fresh worker process. As with the parametric
# CadQuery mesh memo (``_mesh/cadquery_helpers.py``), finished remeshes are kept in a process dict
# and in .npz files under ``~/.cache/usdcraft/sdf-remesh``. The key covers the input mesh bytes,
# the parameters, the source of this module and of its kernels, and the versions of the libraries
# whose arithmetic the result depends on, so no change to any of them can reuse a stale result.
_REMESH_MEMO: dict[str, RemeshedCollider] = {}
_CODE_STAMP: list[str] = []
_REMESH_LIBRARIES = ("numpy", "scipy", "trimesh", "numba")


@dataclass(frozen=True)
class Tessellation:
    """Triangle size and shape of a mesh, from each triangle's longest edge and aspect ratio."""

    triangles: int
    edge_p50_m: float
    edge_p95_m: float
    edge_max_m: float
    sliver_area_fraction: float
    coarse_area_fraction: float

    @property
    def coarse(self) -> bool:
        return self.coarse_area_fraction > SDF_COARSE_AREA_FRACTION


@dataclass(frozen=True)
class RemeshedCollider:
    points: np.ndarray
    triangles: np.ndarray
    source_triangles: np.ndarray
    """Index of the nearest source triangle for each triangle."""
    target_edge_m: float
    deviation_m: float
    """Largest two-way distance between sampled points of the two surfaces."""


def fan_triangles(counts: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fan-triangulate USD polygon faces; returns the triangles and each one's face index."""

    counts = np.asarray(counts, dtype=np.int64)
    indices = np.asarray(indices, dtype=np.int64)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int64)
    faces = np.repeat(np.arange(len(counts)), np.maximum(counts - 2, 0))
    corner = np.arange(len(faces)) - np.repeat(
        np.concatenate(([0], np.cumsum(np.maximum(counts - 2, 0))[:-1])), np.maximum(counts - 2, 0)
    )
    first = starts[faces]
    triangles = np.stack(
        [indices[first], indices[first + corner + 1], indices[first + corner + 2]], axis=1
    )
    return triangles.reshape(-1, 3), faces


def tessellation(points: np.ndarray, triangles: np.ndarray) -> Tessellation:
    corners = np.asarray(points, dtype=np.float64)[np.asarray(triangles, dtype=np.int64)]
    if not len(corners):
        return Tessellation(0, 0.0, 0.0, 0.0, 0.0, 0.0)
    edges = np.linalg.norm(corners - np.roll(corners, -1, axis=1), axis=2)
    longest = edges.max(axis=1)
    area = 0.5 * np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
    )
    # Longest edge over the height of the equilateral triangle with the same inradius.
    inradius = area / np.maximum(edges.sum(axis=1) / 2.0, 1e-300)
    aspect = longest / np.maximum(2.0 * math.sqrt(3.0) * inradius, 1e-300)
    total = float(area.sum()) or 1.0
    sliver = aspect > SDF_SLIVER_ASPECT
    coarse = sliver | (longest > SDF_COARSE_EDGE_M)
    return Tessellation(
        triangles=len(corners),
        edge_p50_m=float(np.median(longest)),
        edge_p95_m=float(np.percentile(longest, 95)),
        edge_max_m=float(longest.max()),
        sliver_area_fraction=float(area[sliver].sum()) / total,
        coarse_area_fraction=float(area[coarse].sum()) / total,
    )


def remesh_collider(
    points: np.ndarray,
    triangles: np.ndarray,
    *,
    target_edge_m: float = SDF_TARGET_EDGE_M,
    max_triangles: int = SDF_MAX_TRIANGLES,
) -> RemeshedCollider | None:
    """Remesh a triangle mesh given in meters; ``None`` when it is not edge-manifold or has
    fewer than four faces. A remesh of the same input by the same code is reused."""

    points = np.asarray(points, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    # The memo is keyed on the mesh in a canonical order: a mesh built by a multithreaded boolean
    # comes back with the same points and triangles in another order on every compile, which
    # missed the memo every time (a sewing machine's casting spent 174 s of 202 s remeshing).
    canonical, triangle_order = _canonical_mesh(points, triangles)
    key = _remesh_key(*canonical, target_edge_m, max_triangles)
    cached = _remesh_memo_load(key)
    if cached is not None:
        # Stored with source triangles in canonical order; read them as this mesh's.
        return replace(cached, source_triangles=triangle_order[cached.source_triangles])
    remeshed = _remesh(points, triangles, target_edge_m, max_triangles)
    if remeshed is not None:
        rank = np.empty_like(triangle_order)
        rank[triangle_order] = np.arange(len(triangle_order))
        _remesh_memo_store(key, replace(remeshed, source_triangles=rank[remeshed.source_triangles]))
    return remeshed


def _canonical_mesh(
    points: np.ndarray, triangles: np.ndarray
) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray]:
    """The mesh with its points sorted by coordinate and its triangles, each started at its
    smallest index (keeping its winding), sorted; and, for each canonical triangle, the index of
    the input triangle it is."""
    point_order = np.lexsort((points[:, 2], points[:, 1], points[:, 0]))
    new_index = np.empty_like(point_order)
    new_index[point_order] = np.arange(len(point_order))
    remapped = new_index[triangles] if len(triangles) else triangles
    if len(remapped):
        shift = np.argmin(remapped, axis=1)
        rows = np.arange(len(remapped))[:, None]
        remapped = remapped[rows, (shift[:, None] + np.arange(3)) % 3]
    triangle_order = (
        np.lexsort((remapped[:, 2], remapped[:, 1], remapped[:, 0]))
        if len(remapped)
        else np.zeros(0, dtype=np.int64)
    )
    canonical = (points[point_order], np.ascontiguousarray(remapped[triangle_order]))
    return canonical, triangle_order.astype(np.int64)


def _remesh_cache_dir() -> Path:
    return Path.home() / ".cache" / "usdcraft" / "sdf-remesh"


def _code_stamp() -> str:
    if not _CODE_STAMP:
        digest = hashlib.sha256()
        for module in (Path(__file__), Path(__file__).with_name("_sdf_remesh_kernels.py")):
            digest.update(module.read_bytes())
        for library in _REMESH_LIBRARIES:
            digest.update(f"{library}={importlib.metadata.version(library)};".encode())
        _CODE_STAMP.append(digest.hexdigest())
    return _CODE_STAMP[0]


def _remesh_key(
    points: np.ndarray, triangles: np.ndarray, target_edge_m: float, max_triangles: int
) -> str:
    digest = hashlib.sha256()
    for array in (points, triangles):
        digest.update(f"{array.dtype.str}{array.shape};".encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    digest.update(f"{target_edge_m!r};{max_triangles!r};{_code_stamp()}".encode())
    return digest.hexdigest()


def _remesh_memo_load(key: str) -> RemeshedCollider | None:
    cached = _REMESH_MEMO.get(key)
    if cached is not None:
        return cached
    try:
        with np.load(_remesh_cache_dir() / f"{key}.npz") as payload:
            cached = RemeshedCollider(
                points=np.asarray(payload["points"], dtype=np.float64),
                triangles=np.asarray(payload["triangles"], dtype=np.int64),
                source_triangles=np.asarray(payload["source_triangles"], dtype=np.int64),
                target_edge_m=float(payload["target_edge_m"]),
                deviation_m=float(payload["deviation_m"]),
            )
    except Exception:
        return None
    _REMESH_MEMO[key] = cached
    return cached


def _remesh_memo_store(key: str, remeshed: RemeshedCollider) -> None:
    _REMESH_MEMO[key] = remeshed
    cache_dir = _remesh_cache_dir()
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".npz.tmp", delete=False) as handle:
            np.savez(
                handle,
                points=remeshed.points,
                triangles=remeshed.triangles,
                source_triangles=remeshed.source_triangles,
                target_edge_m=np.float64(remeshed.target_edge_m),
                deviation_m=np.float64(remeshed.deviation_m),
            )
            staged = Path(handle.name)
        os.replace(staged, cache_dir / f"{key}.npz")
    except Exception:
        return


def _remesh(
    points: np.ndarray, triangles: np.ndarray, target_edge_m: float, max_triangles: int
) -> RemeshedCollider | None:
    welded = trimesh.Trimesh(points, triangles, process=True)
    if len(welded.faces) < 4:
        return None
    area = float(welded.area)
    target = max(target_edge_m, math.sqrt(area / (_EQUILATERAL_AREA * max_triangles)))
    mesh = _Remesher.from_mesh(welded, target, max_triangles)
    if mesh is None:
        return None
    soup, soup_source = _split_soup(points[triangles], target / 2.0)
    source = _Surface(soup)
    # Fixed points on the source surface that the remeshed surface must stay near.
    stride = max(1, len(soup) // _DEVIATION_SAMPLES)
    checks = soup[::stride].mean(axis=1)
    for iteration in range(_ITERATIONS):
        mesh.split_long_edges()
        mesh.collapse_short_edges()
        mesh.equalize_valences()
        mesh.relax(source)
        if iteration < _SIZING_ITERATIONS and mesh.face_count() < max_triangles:
            mesh.refine_sizes(source, checks, _MIN_EDGE_M)
    out_points, out_triangles = mesh.compact()
    result = _Surface(out_points[out_triangles])
    _, _, nearest = source.closest(out_points[out_triangles].mean(axis=1))
    remeshed = trimesh.Trimesh(out_points, out_triangles, process=False)
    original = trimesh.Trimesh(points, triangles, process=False)
    deviation = max(
        float(source.closest(_sample(remeshed))[1].max()),
        float(result.closest(_sample(original))[1].max()),
    )
    return RemeshedCollider(
        points=out_points,
        triangles=out_triangles,
        source_triangles=soup_source[nearest],
        target_edge_m=target,
        deviation_m=deviation,
    )


def _curvature_sizes(mesh: trimesh.Trimesh, target: float, max_triangles: int) -> np.ndarray:
    """Target edge length at each vertex from the tightest bend across its edges.

    Two faces that meet at ``angle`` across an edge, with heights ``h1`` and ``h2`` over it,
    bend with radius ``(h1 + h2) / 2 / angle`` across the edge (heights, unlike the distance
    between face centers, stay right for slivers). A chord of length ``L`` on radius ``r``
    strays ``L**2 / (8 r)`` from the arc. Creases keep their authored edges. The sizes grow
    together when they would exceed ``max_triangles``.
    """

    angles = mesh.face_adjacency_angles
    bending = (angles > 1e-6) & (angles <= math.radians(_FEATURE_ANGLE_DEG))
    edges = mesh.face_adjacency_edges[bending]
    pairs = mesh.face_adjacency[bending]
    length = np.linalg.norm(mesh.vertices[edges[:, 0]] - mesh.vertices[edges[:, 1]], axis=1)
    heights = mesh.area_faces[pairs].sum(axis=1) / np.maximum(length, 1e-12)
    radius = heights / angles[bending]
    tolerance = np.minimum(_TOLERANCE_M, _RELATIVE_TOLERANCE * radius)
    edge_sizes = np.clip(np.sqrt(8.0 * radius * tolerance), _MIN_EDGE_M, target)
    # The tightest bend at a vertex sets its size: around a wire, not along it.
    sizes = np.full(len(mesh.vertices), target)
    for column in range(2):
        np.minimum.at(sizes, edges[:, column], edge_sizes)
    face_sizes = sizes[mesh.faces].mean(axis=1)
    estimate = float((mesh.area_faces / (_EQUILATERAL_AREA * face_sizes**2)).sum())
    if estimate > max_triangles:
        sizes = np.minimum(sizes * math.sqrt(estimate / max_triangles), target)
    return sizes


def _split_soup(corners: np.ndarray, max_edge: float) -> tuple[np.ndarray, np.ndarray]:
    """Bisect triangles (n x 3 x 3) at their longest edge until no edge exceeds ``max_edge``.

    The halves need not share vertices with their neighbors; the result only stands in for the
    same surface in closest-point queries. Returns the triangles and each one's input index.
    """

    source = np.arange(len(corners))
    while True:
        lengths = np.linalg.norm(corners - np.roll(corners, -1, axis=1), axis=2)
        longest = np.argmax(lengths, axis=1)
        split = lengths[np.arange(len(corners)), longest] > max_edge
        if not split.any():
            return corners, source
        rows = np.flatnonzero(split)
        k = longest[rows]
        a = corners[rows, k]
        b = corners[rows, (k + 1) % 3]
        c = corners[rows, (k + 2) % 3]
        middle = (a + b) / 2.0
        corners = np.concatenate(
            [corners[~split], np.stack([a, middle, c], 1), np.stack([middle, b, c], 1)]
        )
        source = np.concatenate([source[~split], source[rows], source[rows]])


class _Surface:
    """Closest points on a triangle soup whose triangles are all short.

    Each query tests the triangles with the nearest centroids, which on a surface of short
    triangles include the closest one.
    """

    _CANDIDATES = 8

    def __init__(self, triangles: np.ndarray):
        self.triangles = np.asarray(triangles, dtype=np.float64)
        self.tree = cKDTree(self.triangles.mean(axis=1))
        normals = np.cross(
            self.triangles[:, 1] - self.triangles[:, 0], self.triangles[:, 2] - self.triangles[:, 0]
        )
        self.normals = normals / np.maximum(np.linalg.norm(normals, axis=1), 1e-300)[:, None]

    def closest(
        self, points: np.ndarray, normals: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Closest points, distances and triangle indices. With ``normals``, a triangle that
        faces more than 60 degrees away is skipped when another candidate is left, so a vertex
        beside a crease stays on its own side."""

        points = np.asarray(points, dtype=np.float64)
        count = min(self._CANDIDATES, len(self.triangles))
        _, candidates = self.tree.query(points, k=count)
        candidates = np.asarray(candidates).reshape(len(points), count)
        # trimesh's closest-point tolerances are absolute; in meters a millimeter triangle
        # would read as degenerate, so query in millimeters.
        closest = (
            trimesh.triangles.closest_point(
                1000.0 * self.triangles[candidates.ravel()],
                1000.0 * np.repeat(points, count, axis=0),
            ).reshape(len(points), count, 3)
            / 1000.0
        )
        distances = np.linalg.norm(closest - points[:, None, :], axis=2)
        if normals is not None:
            facing = np.einsum("ijk,ik->ij", self.normals[candidates], normals) > 0.5
            facing[~facing.any(axis=1)] = True
            distances = np.where(facing, distances, np.inf)
        best = np.argmin(distances, axis=1)
        rows = np.arange(len(points))
        return closest[rows, best], distances[rows, best], candidates[rows, best]


def _sample(mesh: trimesh.Trimesh) -> np.ndarray:
    samples, _ = trimesh.sample.sample_surface(mesh, _DEVIATION_SAMPLES, seed=0)
    return np.vstack([samples, mesh.vertices])


class _Remesher:
    """A closed or bounded edge-manifold triangle mesh with local split, collapse and flip.

    Every pass visits the edges in a fixed order (shortest first, ties by vertex index) and
    applies one local operation at a time, so the result depends on that order and on exact
    floating-point arithmetic. Two implementations perform the same operations: the compiled
    kernels of ``_sdf_remesh_kernels`` on arrays (``_ArrayRemesher``), and plain Python lists
    and sets (``_SetRemesher``) for a mesh with a face that repeats a vertex, which the kernels
    do not represent. Both produce the same mesh.
    """

    @staticmethod
    def from_mesh(mesh: trimesh.Trimesh, target: float, max_triangles: int) -> _Remesher | None:
        edges = mesh.edges_sorted
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        if (counts > 2).any():
            return None
        features: list[set[int]] = [set() for _ in range(len(mesh.vertices))]
        for a, b in unique[counts == 1]:
            features[a].add(b)
            features[b].add(a)
        sharp = mesh.face_adjacency_angles > math.radians(_FEATURE_ANGLE_DEG)
        for a, b in mesh.face_adjacency_edges[sharp]:
            features[a].add(b)
            features[b].add(a)
        sizes = _curvature_sizes(mesh, target, max_triangles)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        repeats = (
            (faces[:, 0] == faces[:, 1])
            | (faces[:, 1] == faces[:, 2])
            | (faces[:, 2] == faces[:, 0])
        )
        if repeats.any():
            return _SetRemesher(mesh.vertices, faces.tolist(), features, sizes)
        return _ArrayRemesher(mesh.vertices, faces, features, sizes)

    # The state, read by the passes below.
    def _point_array(self) -> np.ndarray:
        """Every vertex, including removed ones (n x 3)."""
        raise NotImplementedError

    def _face_array(self) -> np.ndarray:
        """The faces that remain, in index order (m x 3)."""
        raise NotImplementedError

    def _size_array(self) -> np.ndarray:
        raise NotImplementedError

    def _free_vertices(self) -> np.ndarray:
        """Vertices that remain and have no feature neighbor."""
        raise NotImplementedError

    def _move(self, vertices: np.ndarray, points: np.ndarray) -> None:
        raise NotImplementedError

    def _shrink(self, vertices: np.ndarray, minimum: float) -> None:
        raise NotImplementedError

    # The local operations, applied edge by edge in the given order.
    def _split_edges(self, first: np.ndarray, second: np.ndarray) -> None:
        raise NotImplementedError

    def _collapse_edges(self, first: np.ndarray, second: np.ndarray) -> int:
        """Collapse the short ones among these edges; returns how many collapsed."""
        raise NotImplementedError

    def _flip_edges(self, first: np.ndarray, second: np.ndarray) -> None:
        raise NotImplementedError

    def face_count(self) -> int:
        return len(self._face_array())

    def _edges(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every edge as lengths and ends ``a < b``, shortest first (ties by ``a``, then ``b``)."""

        faces = self._face_array()
        ends, following = faces.ravel(), faces[:, [1, 2, 0]].ravel()
        points = self._point_array()
        count = len(points)
        keys = np.sort(np.minimum(ends, following) * count + np.maximum(ends, following))
        keys = keys[np.concatenate(([True], keys[1:] != keys[:-1]))]
        first, second = keys // count, keys % count
        lengths = np.linalg.norm(points[first] - points[second], axis=1)
        # The keys are sorted by (a, b), so a stable sort by length breaks ties by a, then b.
        order = _stable_argsort(lengths)
        return lengths[order], first[order], second[order]

    def _edge_sizes(self, first: np.ndarray, second: np.ndarray) -> np.ndarray:
        sizes = self._size_array()
        return (sizes[first] + sizes[second]) / 2.0

    def split_long_edges(self) -> None:
        # Each round halves every long edge, longest first, so the rounds are bounded by log2 of
        # the longest edge over the smallest target.
        for _ in range(_MAX_SPLIT_ROUNDS):
            lengths, first, second = self._edges()
            long = lengths > 4.0 / 3.0 * self._edge_sizes(first, second)
            if not long.any():
                return
            self._split_edges(
                np.ascontiguousarray(first[long][::-1]), np.ascontiguousarray(second[long][::-1])
            )

    def collapse_short_edges(self) -> None:
        for _ in range(_MAX_COLLAPSE_PASSES):
            # A collapse moves no point and changes no size, so the edges that can be short are
            # known up front. numpy's norm may differ from math.dist in the last bit; the margin
            # keeps every candidate and math.dist decides.
            lengths, first, second = self._edges()
            near = lengths < 4.0 / 5.0 * self._edge_sizes(first, second) * (1.0 + 1e-9)
            if not self._collapse_edges(first[near], second[near]):
                return

    def equalize_valences(self) -> None:
        _, first, second = self._edges()
        self._flip_edges(first, second)

    def relax(self, source: _Surface) -> None:
        """Move each free vertex toward its neighbors' centroid in its tangent plane, then onto
        the source surface."""

        points = self._point_array()
        faces = self._face_array()
        directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        sums = np.zeros_like(points)
        np.add.at(sums, directed[:, 0], points[directed[:, 1]])
        counts = np.bincount(directed[:, 0], minlength=len(points)).astype(np.float64)
        normals = np.zeros_like(points)
        face_normals = np.cross(
            points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]]
        )
        for k in range(3):
            np.add.at(normals, faces[:, k], face_normals)
        lengths = np.linalg.norm(normals, axis=1)
        free = self._free_vertices() & (lengths > 0.0)
        if not free.any():
            return
        normal = normals[free] / lengths[free, None]
        centroid = sums[free] / counts[free, None]
        offset = points[free] - centroid
        moved = centroid + normal * np.einsum("ij,ij->i", offset, normal)[:, None]
        projected, _, _ = source.closest(moved, normal)
        self._move(np.flatnonzero(free), projected)

    def refine_sizes(self, source: _Surface, checks: np.ndarray, minimum: float) -> None:
        """Shrink the target at the corners of faces that stray beyond the tolerance from the
        source, measured both from face centroids to the source and from source points to the
        nearest face."""

        faces = self._face_array()
        corners = self._point_array()[faces]
        error = source.closest(corners.mean(axis=1))[1]
        _, distances, nearest = _Surface(corners).closest(checks)
        np.maximum.at(error, nearest, distances)
        self._shrink(np.unique(faces[error > _TOLERANCE_M]), minimum)

    def compact(self) -> tuple[np.ndarray, np.ndarray]:
        faces = self._face_array()
        used, inverse = np.unique(faces, return_inverse=True)
        return self._point_array()[used], inverse.reshape(-1, 3)


class _ArrayRemesher(_Remesher):
    """The remesher on arrays, with the compiled kernels of ``_sdf_remesh_kernels`` (see there
    for the layout)."""

    def __init__(
        self, points: np.ndarray, faces: np.ndarray, features: list[set[int]], sizes: np.ndarray
    ):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        count = len(points)
        self._counts = np.array([count, len(faces)], dtype=np.int64)
        self._points = points.copy()
        self._sizes = np.asarray(sizes, dtype=np.float64).copy()
        width = max(2, max((len(neighbors) for neighbors in features), default=0))
        self._features = np.full((count, width), -1, dtype=np.int64)
        self._feature_count = np.zeros(count, dtype=np.int64)
        for vertex, neighbors in enumerate(features):
            if neighbors:
                self._features[vertex, : len(neighbors)] = sorted(neighbors)
                self._feature_count[vertex] = len(neighbors)
        self._mark = np.zeros(count, dtype=np.int64)
        self._token = np.zeros(1, dtype=np.int64)
        # Link each corner into the list of its vertex.
        self._faces = faces.copy()
        vertex_of = faces.ravel()
        order = np.argsort(vertex_of, kind="stable")
        ordered = vertex_of[order]
        same_next = np.concatenate([ordered[1:] == ordered[:-1], [False]])
        same_previous = np.concatenate([[False], ordered[1:] == ordered[:-1]])
        self._next = np.full(len(vertex_of), -1, dtype=np.int64)
        self._previous = np.full(len(vertex_of), -1, dtype=np.int64)
        self._next[order[:-1][same_next[:-1]]] = order[1:][same_next[:-1]]
        self._previous[order[1:][same_previous[1:]]] = order[:-1][same_previous[1:]]
        self._head = np.full(count, -1, dtype=np.int64)
        self._head[ordered[~same_previous]] = order[~same_previous]
        self._valence = np.bincount(vertex_of, minlength=count).astype(np.int64)

    def _reserve(self, points: int, faces: int) -> None:
        """Grow the arrays to hold at least this many points and faces."""

        if points > len(self._points):
            size = max(points, 2 * len(self._points))
            self._points = _grown(self._points, size, 0.0)
            self._sizes = _grown(self._sizes, size, 0.0)
            self._features = _grown(self._features, size, -1)
            self._feature_count = _grown(self._feature_count, size, 0)
            self._mark = _grown(self._mark, size, 0)
            self._head = _grown(self._head, size, -1)
            self._valence = _grown(self._valence, size, 0)
        if faces > len(self._faces):
            size = max(faces, 2 * len(self._faces))
            self._faces = _grown(self._faces, size, -1)
            self._next = _grown(self._next, 3 * size, -1)
            self._previous = _grown(self._previous, 3 * size, -1)

    def _point_array(self) -> np.ndarray:
        return self._points[: self._counts[0]]

    def _face_array(self) -> np.ndarray:
        faces = self._faces[: self._counts[1]]
        return faces[faces[:, 0] >= 0]

    def _size_array(self) -> np.ndarray:
        return self._sizes[: self._counts[0]]

    def _free_vertices(self) -> np.ndarray:
        count = self._counts[0]
        return (self._valence[:count] > 0) & (self._feature_count[:count] == 0)

    def _move(self, vertices: np.ndarray, points: np.ndarray) -> None:
        self._points[vertices] = points

    def _shrink(self, vertices: np.ndarray, minimum: float) -> None:
        self._sizes[vertices] = np.maximum(self._sizes[vertices] * 0.7, minimum)

    def _split_edges(self, first: np.ndarray, second: np.ndarray) -> None:
        kernels = _kernels()
        start = 0
        while start < len(first):
            # Each split adds a point and, on an edge-manifold mesh, at most two faces.
            remaining = len(first) - start
            self._reserve(self._counts[0] + remaining, self._counts[1] + 2 * remaining)
            stopped = kernels.split_edges(
                self._points,
                self._sizes,
                self._faces,
                self._head,
                self._next,
                self._previous,
                self._valence,
                self._features,
                self._feature_count,
                self._counts,
                first,
                second,
                start,
            )
            if stopped == start:
                self._reserve(2 * len(self._points), 2 * len(self._faces))
            start = stopped

    def _collapse_edges(self, first: np.ndarray, second: np.ndarray) -> int:
        return int(
            _kernels().collapse_edges(
                self._points,
                self._sizes,
                self._faces,
                self._head,
                self._next,
                self._previous,
                self._valence,
                self._features,
                self._feature_count,
                self._mark,
                self._token,
                np.ascontiguousarray(first),
                np.ascontiguousarray(second),
            )
        )

    def _flip_edges(self, first: np.ndarray, second: np.ndarray) -> None:
        _kernels().flip_edges(
            self._points,
            self._faces,
            self._head,
            self._next,
            self._previous,
            self._valence,
            self._features,
            self._mark,
            self._token,
            np.ascontiguousarray(first),
            np.ascontiguousarray(second),
        )


def _stable_argsort(values: np.ndarray) -> np.ndarray:
    """``np.argsort(values, kind="stable")``, faster: an unstable sort, then equal values put
    back in index order."""

    order = np.argsort(values)
    ordered = values[order]
    if not len(values) or np.isnan(ordered[-1]):
        return np.argsort(values, kind="stable")
    tie = np.concatenate(([0], np.cumsum(ordered[1:] != ordered[:-1])))
    return np.sort(tie * len(values) + order) % len(values)


def _grown(array: np.ndarray, size: int, fill: float) -> np.ndarray:
    grown = np.full((size, *array.shape[1:]), fill, dtype=array.dtype)
    grown[: len(array)] = array
    return grown


def _kernels() -> ModuleType:
    # Imported on first use: compiling (or loading the cached kernels) costs a moment that a
    # compile without a coarse SDF collider should not pay.
    from . import _sdf_remesh_kernels

    return _sdf_remesh_kernels


# Scalar vector arithmetic: numpy's per-call overhead dominates on single 3-vectors.
_Vector = tuple[float, float, float]


def _normal(a: _Vector, b: _Vector, c: _Vector) -> _Vector:
    """Unnormalized normal ``(b - a) x (c - a)`` of a triangle."""

    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    return (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)


def _dot(a: _Vector, b: _Vector) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _oriented(face: list[int], a: int, b: int) -> tuple[int, int, int]:
    """The face rotated so that its first two corners are the edge ``a``-``b``."""

    f0, f1, f2 = face
    if (f0 == a and f1 == b) or (f0 == b and f1 == a):
        return f0, f1, f2
    if (f1 == a and f2 == b) or (f1 == b and f2 == a):
        return f1, f2, f0
    if (f2 == a and f0 == b) or (f2 == b and f0 == a):
        return f2, f0, f1
    raise ValueError("face does not contain the edge")


class _SetRemesher(_Remesher):
    """The remesher on Python lists of points and faces (``None`` once removed) and sets of the
    faces and feature neighbors at each vertex."""

    def __init__(
        self,
        points: np.ndarray,
        faces: list[list[int]],
        features: list[set[int]],
        sizes: np.ndarray,
    ):
        self.points: list[_Vector] = [
            (float(x), float(y), float(z)) for x, y, z in np.asarray(points, dtype=np.float64)
        ]
        self.faces: list[list[int] | None] = list(faces)
        self.vertex_faces: list[set[int]] = [set() for _ in self.points]
        for index, face in enumerate(faces):
            for vertex in face:
                self.vertex_faces[vertex].add(index)
        # Feature neighbors: crease and boundary edges, which are never flipped or collapsed
        # across, and whose vertices never move.
        self.feature_neighbors = features
        # Target edge length at each vertex; an edge aims at the mean of its two ends.
        self.sizes: list[float] = np.asarray(sizes, dtype=np.float64).tolist()

    def _point_array(self) -> np.ndarray:
        count = len(self.points)
        return np.fromiter(chain.from_iterable(self.points), np.float64, 3 * count).reshape(-1, 3)

    def _face_array(self) -> np.ndarray:
        corners = np.fromiter(chain.from_iterable(filter(None, self.faces)), np.int64)
        return corners.reshape(-1, 3)

    def _size_array(self) -> np.ndarray:
        return np.asarray(self.sizes, dtype=np.float64)

    def _free_vertices(self) -> np.ndarray:
        count = len(self.points)
        live = np.fromiter(map(len, self.vertex_faces), dtype=np.int64, count=count) > 0
        fixed = np.fromiter(map(len, self.feature_neighbors), dtype=np.int64, count=count) > 0
        return live & ~fixed

    def _move(self, vertices: np.ndarray, points: np.ndarray) -> None:
        for vertex, (x, y, z) in zip(vertices.tolist(), points.tolist(), strict=True):
            self.points[vertex] = (x, y, z)

    def _shrink(self, vertices: np.ndarray, minimum: float) -> None:
        for vertex in vertices.tolist():
            self.sizes[vertex] = max(self.sizes[vertex] * 0.7, minimum)

    def _neighbors(self, vertex: int) -> set[int]:
        faces = self.faces
        neighbors = set(chain.from_iterable([faces[face] for face in self.vertex_faces[vertex]]))  # type: ignore[misc]
        neighbors.discard(vertex)
        return neighbors

    def _split_edges(self, first: np.ndarray, second: np.ndarray) -> None:
        for a, b in zip(first.tolist(), second.tolist(), strict=True):
            self._split(a, b)

    def _split(self, a: int, b: int) -> None:
        points, faces, vertex_faces, sizes = self.points, self.faces, self.vertex_faces, self.sizes
        middle = len(points)
        pa, pb = points[a], points[b]
        points.append(((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2, (pa[2] + pb[2]) / 2))
        sizes.append((sizes[a] + sizes[b]) / 2.0)
        middle_faces: set[int] = set()
        vertex_faces.append(middle_faces)
        for index in sorted(vertex_faces[a] & vertex_faces[b]):
            x, y, z = _oriented(faces[index], a, b)  # type: ignore[arg-type]
            faces[index] = [x, middle, z]
            vertex_faces[y].discard(index)
            middle_faces.add(index)
            added = len(faces)
            faces.append([middle, y, z])
            middle_faces.add(added)
            vertex_faces[y].add(added)
            vertex_faces[z].add(added)
        features = self.feature_neighbors
        if b in features[a]:
            features[a].discard(b)
            features[b].discard(a)
            features[a].add(middle)
            features[b].add(middle)
            features.append({a, b})
        else:
            features.append(set())

    def _collapse_edges(self, first: np.ndarray, second: np.ndarray) -> int:
        points, vertex_faces, sizes = self.points, self.vertex_faces, self.sizes
        collapsed = 0
        for a, b in zip(first.tolist(), second.tolist(), strict=True):
            if not vertex_faces[a] or not vertex_faces[b]:
                continue
            if math.dist(points[a], points[b]) >= 4.0 / 5.0 * ((sizes[a] + sizes[b]) / 2.0):
                continue
            if self._collapse(a, b):
                collapsed += 1
        return collapsed

    def _collapse(self, a: int, b: int) -> bool:
        """Collapse ``a`` into ``b``, or else ``b`` into ``a``, when either keeps the mesh valid."""

        features = self.feature_neighbors
        into_b = _may_remove(features[a], b)
        into_a = _may_remove(features[b], a)
        if not (into_b or into_a):
            return False
        vertex_faces = self.vertex_faces
        shared = vertex_faces[a] & vertex_faces[b]
        if len(shared) != 2:
            return False
        around_a = self._neighbors(a)
        around_b = self._neighbors(b)
        common = around_a & around_b
        if len(common) != 2 or any(len(vertex_faces[vertex]) <= 3 for vertex in common):
            return False
        if into_b and self._collapse_keeps_shape(a, b, around_a, shared):
            self._apply_collapse(a, b, shared)
            return True
        if into_a and self._collapse_keeps_shape(b, a, around_b, shared):
            self._apply_collapse(b, a, shared)
            return True
        return False

    def _collapse_keeps_shape(
        self, removed: int, kept: int, neighbors: set[int], shared: set[int]
    ) -> bool:
        """No edge at ``kept`` grows long and no remaining face around ``removed`` flips or
        degenerates."""

        points, sizes, faces = self.points, self.sizes, self.faces
        target = points[kept]
        for vertex in neighbors:
            if vertex != kept and math.dist(target, points[vertex]) > 4.0 / 3.0 * (
                (sizes[kept] + sizes[vertex]) / 2.0
            ):
                return False
        for index in self.vertex_faces[removed]:
            if index in shared:
                continue
            f0, f1, f2 = faces[index]  # type: ignore[misc]
            p0, p1, p2 = points[f0], points[f1], points[f2]
            before = _normal(p0, p1, p2)
            after = _normal(
                target if f0 == removed else p0,
                target if f1 == removed else p1,
                target if f2 == removed else p2,
            )
            if _dot(before, after) <= 0.0 or _dot(after, after) < 1e-36:
                return False
        return True

    def _apply_collapse(self, removed: int, kept: int, shared: set[int]) -> None:
        faces, vertex_faces = self.faces, self.vertex_faces
        for index in shared:
            for vertex in faces[index]:  # type: ignore[union-attr]
                vertex_faces[vertex].discard(index)
            faces[index] = None
        kept_faces = vertex_faces[kept]
        for index in vertex_faces[removed]:
            faces[index] = [
                kept if vertex == removed else vertex
                for vertex in faces[index]  # type: ignore[union-attr]
            ]
            kept_faces.add(index)
        vertex_faces[removed] = set()
        features = self.feature_neighbors
        for vertex in features[removed]:
            features[vertex].discard(removed)
            if vertex != kept:
                features[vertex].add(kept)
                features[kept].add(vertex)
        features[removed] = set()

    def _flip_edges(self, first: np.ndarray, second: np.ndarray) -> None:
        for a, b in zip(first.tolist(), second.tolist(), strict=True):
            self._flip(a, b)

    def _flip(self, a: int, b: int) -> bool:
        if b in self.feature_neighbors[a]:
            return False
        faces, vertex_faces = self.faces, self.vertex_faces
        shared = vertex_faces[a] & vertex_faces[b]
        if len(shared) != 2:
            return False
        one, two = sorted(shared)
        x, y, c = _oriented(faces[one], a, b)  # type: ignore[arg-type]
        second_x, second_y, d = _oriented(faces[two], a, b)  # type: ignore[arg-type]
        if second_x != y or second_y != x or c == d:
            return False
        # A vertex's face count is its valence around a closed fan.
        vx, vy = len(vertex_faces[x]), len(vertex_faces[y])
        if vx <= 3 or vy <= 3:
            return False
        vc, vd = len(vertex_faces[c]), len(vertex_faces[d])
        before = abs(vx - 6) + abs(vy - 6) + abs(vc - 6) + abs(vd - 6)
        after = abs(vx - 7) + abs(vy - 7) + abs(vc - 5) + abs(vd - 5)
        if after >= before or d in self._neighbors(c):
            return False
        points = self.points
        px, py, pc, pd = points[x], points[y], points[c], points[d]
        first, second = _normal(px, py, pc), _normal(py, px, pd)
        reference = (first[0] + second[0], first[1] + second[1], first[2] + second[2])
        for normal in (_normal(px, pd, pc), _normal(py, pc, pd)):
            if _dot(normal, reference) <= 0.0 or _dot(normal, normal) < 1e-36:
                return False
        faces[one] = [x, d, c]
        faces[two] = [y, c, d]
        vertex_faces[y].discard(one)
        vertex_faces[d].add(one)
        vertex_faces[x].discard(two)
        vertex_faces[c].add(two)
        return True


def _may_remove(features: set[int], kept: int) -> bool:
    """A vertex may merge into a neighbor unless it lies on a feature line that does not run
    through that neighbor."""

    return not features or (len(features) == 2 and kept in features)
