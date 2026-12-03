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

"""Sew separately modelled cloth panels into the one connected mesh of a dynamic surface.

A PhysX surface deformable is one body with one material, and PhysX holds nothing between two
surface bodies, so cloth sewn along a seam must be one connected triangle surface. ``sew_panels``
welds the open edges of separately modelled panels where they meet, and ``flat_garment`` builds a
two-layer garment or bag laid flat from one outline, sewn along it except at its openings.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.spatial import Delaunay, cKDTree

from ._mesh.primitives import MeshGeometry
from .errors import ValidationError

# The exported dynamic surface budget (``surface_area`` in ``_usd_surface.py``).
_MAX_NODES = 65536
_MAX_TRIANGLES = 131072
_MAX_OUTLINE_POINTS = 2000


class SewnSurface(MeshGeometry):
    """One connected cloth surface sewn from named panels, with its seam report.

    ``seams`` maps each sewn pair of panel names (in the order the panels were given; a panel
    sewn to itself appears as ``(name, name)``) to the number of nodes welded along their seam.
    ``flipped`` names the panels whose triangle winding was reversed to match the first panel.
    ``inserted`` counts, per panel, the nodes added on its seam edges so that both sides of a
    seam share every node. ``boundary_loops`` lists the lengths in metres of the open edges left
    (a hem, a neckline, a bag mouth), longest first.
    """

    def __init__(
        self,
        *,
        vertices: Any,
        faces: Any,
        uvs: Any,
        panels: Sequence[str],
        seams: Mapping[tuple[str, str], int],
        flipped: Sequence[str],
        inserted: Mapping[str, int],
        boundary_loops: Sequence[float],
    ) -> None:
        super().__init__(vertices=vertices, faces=faces, uvs=uvs)
        self.panels = tuple(panels)
        self.seams = dict(seams)
        self.flipped = tuple(flipped)
        self.inserted = dict(inserted)
        self.boundary_loops = tuple(float(length) for length in boundary_loops)


class _Panel:
    """A mutable panel: its vertices, triangles and UVs, with nodes at unique positions."""

    def __init__(self, name: str, geometry: MeshGeometry) -> None:
        if not isinstance(geometry, MeshGeometry):
            raise ValidationError(f"Panel {name!r} must be a MeshGeometry")
        geometry.validate()
        self.name = name
        self.points = np.asarray(geometry.vertices, dtype=float).reshape(-1, 3)
        self.faces = np.asarray(geometry.faces, dtype=np.int64).reshape(-1, 3)
        self.uvs = None if geometry.uvs is None else np.asarray(geometry.uvs, dtype=float)
        self.inserted = 0
        if len(self.faces) == 0:
            raise ValidationError(f"Panel {name!r} has no triangles")
        self.index()
        self.check()

    def index(self) -> None:
        """Nodes are the unique vertex positions; a UV seam inside the panel shares its node."""
        self.nodes, self.node_of = np.unique(self.points, axis=0, return_inverse=True)
        self.node_of = self.node_of.reshape(-1)
        self.face_nodes = self.node_of[self.faces]

    def check(self) -> None:
        nodes = self.face_nodes
        if (
            np.any(nodes[:, 0] == nodes[:, 1])
            or np.any(nodes[:, 1] == nodes[:, 2])
            or np.any(nodes[:, 2] == nodes[:, 0])
        ):
            raise ValidationError(f"Panel {self.name!r} has a degenerate triangle")
        directed = np.concatenate([nodes[:, [0, 1]], nodes[:, [1, 2]], nodes[:, [2, 0]]])
        if len(np.unique(directed, axis=0)) != len(directed):
            raise ValidationError(
                f"Panel {self.name!r} is not a consistently wound manifold surface"
            )
        undirected, counts = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
        if np.any(counts > 2):
            raise ValidationError(f"Panel {self.name!r} has an edge shared by three triangles")
        if not np.any(counts == 1):
            raise ValidationError(f"Panel {self.name!r} is closed and has no open edge to sew")
        if _component_count(len(self.nodes), undirected) != 1:
            raise ValidationError(
                f"Panel {self.name!r} has separate pieces; pass each piece as its own panel"
            )

    def boundary(self) -> tuple[np.ndarray, np.ndarray]:
        """Directed boundary edges as (node_a, node_b) in face order, and their faces."""
        nodes = self.face_nodes
        directed = np.concatenate([nodes[:, [0, 1]], nodes[:, [1, 2]], nodes[:, [2, 0]]])
        face_ids = np.tile(np.arange(len(nodes)), 3)
        _, inverse, counts = np.unique(
            np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True
        )
        once = counts[inverse.reshape(-1)] == 1
        return directed[once], face_ids[once]

    def split(self, face: int, node_a: int, t: float) -> None:
        """Insert a vertex at parameter ``t`` along the boundary edge leaving ``node_a``."""
        corners = self.faces[face]
        r = int(np.flatnonzero(self.node_of[corners] == node_a)[0])
        a, b, c = corners[r], corners[(r + 1) % 3], corners[(r + 2) % 3]
        point = self.points[a] + t * (self.points[b] - self.points[a])
        new = len(self.points)
        self.points = np.vstack([self.points, point])
        if self.uvs is not None:
            self.uvs = np.vstack([self.uvs, self.uvs[a] + t * (self.uvs[b] - self.uvs[a])])
        self.faces[face] = (a, new, c)
        self.faces = np.vstack([self.faces, (new, b, c)])
        self.inserted += 1


def _component_count(node_count: int, edges: np.ndarray) -> int:
    parent = np.arange(node_count)

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for a, b in edges:
        parent[root(int(a))] = root(int(b))
    return len({root(i) for i in range(node_count)})


def _segment_projection(
    point: np.ndarray, start: np.ndarray, end: np.ndarray
) -> tuple[float, float]:
    direction = end - start
    t = float(np.clip((point - start) @ direction / max(direction @ direction, 1e-300), 0, 1))
    return t, float(np.linalg.norm(start + t * direction - point))


def _match_seam_resolution(panels: list[_Panel], tolerance: float) -> None:
    """Split boundary edges until every boundary node near an edge has a node across from it.

    A boundary node of any panel that lies within ``tolerance`` of another boundary edge, but
    farther than ``tolerance`` from both its ends, splits that edge at its projection. Panels of
    different resolution then share every seam node, so the seam closes without gaps.
    """
    budget = sum(len(panel.points) for panel in panels) + 1
    while True:
        points, owners = [], []
        for p, panel in enumerate(panels):
            edges, _ = panel.boundary()
            for node in np.unique(edges):
                points.append(panel.nodes[node])
                owners.append((p, int(node)))
        tree = cKDTree(np.asarray(points))
        split_any = False
        for p, panel in enumerate(panels):
            edges, faces = panel.boundary()
            touched: set[int] = set()
            for (node_a, node_b), face in zip(edges, faces):
                if int(face) in touched:
                    continue
                start, end = panel.nodes[node_a], panel.nodes[node_b]
                length = float(np.linalg.norm(end - start))
                if length <= 2 * tolerance:
                    continue
                corners = set(panel.face_nodes[face].tolist())
                best: tuple[float, float] | None = None
                for k in tree.query_ball_point(0.5 * (start + end), 0.5 * length + tolerance):
                    owner, node = owners[k]
                    if owner == p and node in corners:
                        continue
                    point = points[k]
                    if min(np.linalg.norm(point - start), np.linalg.norm(point - end)) <= tolerance:
                        continue
                    t, distance = _segment_projection(point, start, end)
                    if distance <= tolerance and (best is None or t < best[0]):
                        best = (t, distance)
                if best is not None:
                    panel.split(int(face), int(node_a), best[0])
                    touched.add(int(face))
                    split_any = True
            if touched:
                panel.index()
        budget -= 1
        if not split_any:
            return
        if budget < 0:
            raise ValidationError("sew_panels could not match the seam nodes of the panels")


def _boundary_loops(points: np.ndarray, faces: np.ndarray) -> list[float]:
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    undirected, counts = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
    edges = undirected[counts == 1]
    if len(edges) == 0:
        return []
    lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    parent = {int(n): int(n) for n in np.unique(edges)}

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in edges:
        parent[root(int(a))] = root(int(b))
    totals: dict[int, float] = {}
    for (a, _), length in zip(edges, lengths):
        key = root(int(a))
        totals[key] = totals.get(key, 0.0) + float(length)
    return sorted(totals.values(), reverse=True)


def sew_panels(
    panels: Mapping[str, MeshGeometry] | Sequence[MeshGeometry],
    *,
    tolerance: float = 0.001,
) -> SewnSurface:
    """Sew open triangle panels into one connected surface along the edges where they meet.

    ``panels`` maps a name to each panel (a sequence is named ``panel_0``, ``panel_1``, ...).
    Boundary nodes of different panels (or of one panel's own distant edges) within
    ``tolerance`` metres become one node at their mean position. A boundary node lying on the
    middle of another panel's seam edge first splits that edge, so panels of different
    resolution share every seam node. Panels are flipped where needed so the winding matches
    the first panel. Returns a :class:`SewnSurface` with the seam report.
    """
    if isinstance(panels, Mapping):
        named = [(str(name), geometry) for name, geometry in panels.items()]
    else:
        named = [(f"panel_{i}", geometry) for i, geometry in enumerate(panels)]
    if not named:
        raise ValidationError("sew_panels needs at least one panel")
    tolerance = float(tolerance)
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValidationError("sew_panels tolerance must be finite and positive")
    if sum(len(geometry.vertices) for _, geometry in named) > 4 * _MAX_NODES:
        raise ValidationError(f"sew_panels accepts at most {4 * _MAX_NODES} panel vertices")
    parts = [_Panel(name, geometry) for name, geometry in named]
    names = [panel.name for panel in parts]
    _match_seam_resolution(parts, tolerance)

    # Global nodes: every panel's own nodes, then boundary nodes within tolerance unite.
    offsets = np.cumsum([0] + [len(panel.nodes) for panel in parts])
    positions = np.vstack([panel.nodes for panel in parts])
    owner = np.concatenate([np.full(len(panel.nodes), p) for p, panel in enumerate(parts)])
    boundary = np.concatenate(
        [np.unique(panel.boundary()[0]) + offsets[p] for p, panel in enumerate(parts)]
    )
    parent = np.arange(len(positions))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for i, j in cKDTree(positions[boundary]).query_pairs(tolerance):
        parent[root(int(boundary[i]))] = root(int(boundary[j]))
    roots = np.array([root(i) for i in range(len(positions))])
    for p, panel in enumerate(parts):
        nodes = panel.face_nodes + offsets[p]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            if np.any(roots[nodes[:, a]] == roots[nodes[:, b]]):
                raise ValidationError(
                    f"sew_panels tolerance {tolerance:g} m joins neighbouring nodes of panel "
                    f"{panel.name!r}; use a tolerance below half its shortest seam edge"
                )
    clusters, compact = np.unique(roots, return_inverse=True)
    merged = np.zeros((len(clusters), 3))
    np.add.at(merged, compact, positions)
    size = np.bincount(compact, minlength=len(clusters))
    merged /= size[:, None]
    spread = np.linalg.norm(positions - merged[compact], axis=1)
    if np.any(spread > tolerance * (1 + 1e-9)):
        worst = int(np.argmax(spread))
        members = sorted({names[int(owner[k])] for k in np.flatnonzero(compact == compact[worst])})
        raise ValidationError(
            f"sew_panels joined a chain of nodes wider than the tolerance between panels "
            f"{', '.join(map(repr, members))}; lower the tolerance"
        )

    # Seam statistics: welded nodes per panel pair, and panels that join nothing.
    seams: dict[tuple[str, str], int] = {}
    joined = [False] * len(parts)
    for cluster in np.flatnonzero(size > 1):
        members = owner[compact == cluster]
        present = sorted(set(members.tolist()))
        for x, p in enumerate(present):
            if np.count_nonzero(members == p) > 1:
                seams[(names[p], names[p])] = seams.get((names[p], names[p]), 0) + 1
                joined[p] = True
            for q in present[x + 1 :]:
                seams[(names[p], names[q])] = seams.get((names[p], names[q]), 0) + 1
                joined[p] = joined[q] = True
    for p, panel in enumerate(parts):
        if not joined[p]:
            raise ValidationError(
                f"Panel {panel.name!r} joins nothing: none of its open-edge nodes lies within "
                f"{tolerance:g} m of another panel's open edge"
            )

    # Winding: an edge shared across a seam must run in opposite directions in its two faces.
    face_nodes = [compact[panel.face_nodes + offsets[p]] for p, panel in enumerate(parts)]
    edge_uses: dict[tuple[int, int], list[tuple[int, bool]]] = {}
    for p, nodes in enumerate(face_nodes):
        for a, b in np.concatenate([nodes[:, [0, 1]], nodes[:, [1, 2]], nodes[:, [2, 0]]]):
            a, b = int(a), int(b)
            edge_uses.setdefault((min(a, b), max(a, b)), []).append((p, a < b))
    links: dict[int, list[tuple[int, bool]]] = {p: [] for p in range(len(parts))}
    for uses in edge_uses.values():
        if len(uses) > 2:
            involved = sorted({names[p] for p, _ in uses})
            raise ValidationError(
                f"A seam edge is shared by {len(uses)} triangles (panels "
                f"{', '.join(map(repr, involved))}); a seam joins exactly two panel edges"
            )
        if len(uses) == 2:
            (p, forward_p), (q, forward_q) = uses
            same_direction = forward_p == forward_q
            if p == q:
                if same_direction:
                    raise ValidationError(
                        f"Panel {names[p]!r} is sewn to itself with a twist; its surface "
                        "cannot be wound consistently"
                    )
                continue
            links[p].append((q, same_direction))
            links[q].append((p, same_direction))
    flip: dict[int, bool] = {0: False}
    queue = [0]
    while queue:
        p = queue.pop()
        for q, same_direction in links[p]:
            wanted = flip[p] ^ same_direction
            if q not in flip:
                flip[q] = wanted
                queue.append(q)
            elif flip[q] != wanted:
                raise ValidationError(
                    f"Panels {names[p]!r} and {names[q]!r} cannot be wound consistently: the "
                    "sewn surface is one-sided (like a Moebius strip)"
                )
    unreached = [names[p] for p in range(len(parts)) if p not in flip]
    if unreached:
        raise ValidationError(
            f"Panel(s) {', '.join(map(repr, unreached))} share no seam edge with "
            f"{names[0]!r} and the panels sewn to it; a seam needs at least one shared edge, "
            "not only touching corners"
        )

    # Output: nodes at merged positions; a node keeps one vertex per distinct UV, at the same
    # position, which export welds into one simulation node with face-varying UVs.
    with_uv = all(panel.uvs is not None for panel in parts)
    vertices: list[np.ndarray] = []
    uvs: list[tuple[float, float]] = []
    slot: dict[tuple[int, float, float] | int, int] = {}
    faces: list[np.ndarray] = []
    for p, panel in enumerate(parts):
        nodes = face_nodes[p]
        corner_uv = None if not with_uv else np.asarray(panel.uvs)[panel.faces]
        out = np.empty_like(nodes)
        for f in range(len(nodes)):
            for c in range(3):
                node = int(nodes[f, c])
                key: tuple[int, float, float] | int = node
                if corner_uv is not None:
                    key = (node, float(corner_uv[f, c, 0]), float(corner_uv[f, c, 1]))
                if key not in slot:
                    slot[key] = len(vertices)
                    vertices.append(merged[node])
                    if corner_uv is not None:
                        uvs.append((float(corner_uv[f, c, 0]), float(corner_uv[f, c, 1])))
                out[f, c] = slot[key]
        faces.append(out[:, ::-1] if flip[p] else out)
    all_faces = np.vstack(faces)
    node_faces = np.vstack([n[:, ::-1] if flip[p] else n for p, n in enumerate(face_nodes)])
    if len(np.unique(np.sort(node_faces, axis=1), axis=0)) != len(node_faces):
        raise ValidationError("Sewn panels overlap: the same triangle appears twice")
    corners = merged[node_faces]
    areas = 0.5 * np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
    )
    if np.any(areas <= 1e-14):
        raise ValidationError("Sewing collapsed a triangle to zero area; lower the tolerance")
    if len(merged) > _MAX_NODES or len(all_faces) > _MAX_TRIANGLES:
        raise ValidationError(
            f"Sewn surface has {len(merged)} nodes and {len(all_faces)} triangles; a dynamic "
            f"surface allows at most {_MAX_NODES} and {_MAX_TRIANGLES}"
        )
    return SewnSurface(
        vertices=[tuple(map(float, v)) for v in vertices],
        faces=[tuple(map(int, f)) for f in all_faces],
        uvs=uvs if with_uv else None,
        panels=names,
        seams=seams,
        flipped=[names[p] for p in range(len(parts)) if flip[p]],
        inserted={panel.name: panel.inserted for panel in parts if panel.inserted},
        boundary_loops=_boundary_loops(merged, node_faces),
    )


def _chunked(function: Any, points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Apply a per-point polygon test in bounded chunks of points."""
    step = max(1, 2_000_000 // max(len(polygon), 1))
    parts = [function(points[i : i + step], polygon) for i in range(0, len(points), step)]
    return np.concatenate(parts) if parts else np.zeros(0)


def _inside(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Even-odd point-in-polygon test of 2D ``points``."""
    return _chunked(_inside_chunk, points, polygon).astype(bool)


def _inside_chunk(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    x, y = points[:, 0:1], points[:, 1:2]
    x0, y0 = polygon[:, 0], polygon[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    crosses = (y0 > y) != (y1 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        at = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
    return np.asarray(np.count_nonzero(crosses & (x < at), axis=1) % 2 == 1)


def _distance_to_outline(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    return _chunked(_distance_chunk, points, polygon)


def _distance_chunk(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    start, end = polygon, np.roll(polygon, -1, axis=0)
    direction = end - start
    rel = points[:, None, :] - start[None]
    t = np.clip(np.einsum("nkd,kd->nk", rel, direction) / np.sum(direction**2, axis=1), 0, 1)
    nearest = start[None] + t[..., None] * direction[None]
    return np.asarray(np.linalg.norm(points[:, None, :] - nearest, axis=2).min(axis=1))


def _segments_cross(polygon: np.ndarray) -> bool:
    n = len(polygon)
    for i in range(n):
        a, b = polygon[i], polygon[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i or j == (i + 1) % n:
                continue
            c, d = polygon[j], polygon[(j + 1) % n]

            def side(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
                return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

            if side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0:
                return True
    return False


def _triangulate_outline(
    outline: np.ndarray, open_segment: np.ndarray, edge: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Triangulate the outline's interior with edges near ``edge``.

    Returns 2D points, counter-clockwise triangles and, per point, whether it is a sewn
    boundary point (on at least one boundary edge that is not part of an opening).
    """
    boundary: list[np.ndarray] = []
    boundary_open: list[bool] = []
    n = len(outline)
    for k in range(n):
        start, end = outline[k], outline[(k + 1) % n]
        # An opening keeps at least one unsewn point, so its two layers stay apart.
        pieces = max(
            2 if open_segment[k] else 1,
            math.ceil(float(np.linalg.norm(end - start)) / edge - 1e-9),
        )
        for s in range(pieces):
            boundary.append(start + (end - start) * (s / pieces))
            boundary_open.append(bool(open_segment[k]))
    lo, hi = outline.min(axis=0), outline.max(axis=0)
    row = edge * math.sqrt(3) / 2
    lattice = [
        (lo[0] + (i + 0.5 * (j % 2)) * edge, lo[1] + j * row)
        for j in range(int((hi[1] - lo[1]) / row) + 2)
        for i in range(int((hi[0] - lo[0]) / edge) + 2)
    ]
    interior = np.asarray(lattice, dtype=float)
    interior = interior[_inside(interior, outline)]
    if len(interior):
        interior = interior[_distance_to_outline(interior, outline) >= 0.55 * edge]
    ring = np.asarray(boundary)
    ring_open = list(boundary_open)
    middle, reach = 0.5 * (lo + hi), float(np.max(hi - lo)) + edge
    frame = middle + 2 * reach * np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    for _ in range(12):
        m = len(ring)
        points = np.vstack([ring, interior]) if len(interior) else ring
        # A frame of far points keeps the collinear outline points off the convex hull, where
        # Qhull would drop them as coplanar.
        triangles = Delaunay(np.vstack([points, frame])).simplices
        triangles = triangles[np.all(triangles < len(points), axis=1)]
        centroids = points[triangles].mean(axis=1)
        triangles = triangles[_inside(centroids, outline)]
        a, b, c = (points[triangles[:, i]] for i in range(3))
        cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
            c[:, 0] - a[:, 0]
        )
        triangles = np.where((cross < 0)[:, None], triangles[:, [0, 2, 1]], triangles)
        directed = np.concatenate(
            [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
        )
        undirected, counts = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
        mesh_boundary = {tuple(e) for e in undirected[counts == 1].tolist()}
        wanted = {tuple(sorted((s, (s + 1) % m))) for s in range(m)}
        missing = [s for s in range(m) if tuple(sorted((s, (s + 1) % m))) not in mesh_boundary]
        if not missing and mesh_boundary == wanted:
            break
        if not missing:
            raise ValidationError("flat_garment could not triangulate the outline; refine it")
        # Recover each missing boundary edge by inserting its midpoint.
        new_ring, new_open = [], []
        for s in range(m):
            new_ring.append(ring[s])
            new_open.append(ring_open[s])
            if s in missing:
                new_ring.append(0.5 * (ring[s] + ring[(s + 1) % m]))
                new_open.append(ring_open[s])
        ring, ring_open = np.asarray(new_ring), new_open
    else:
        raise ValidationError("flat_garment could not triangulate the outline; refine it")
    sewn = np.zeros(len(points), dtype=bool)
    for s in range(m):
        if not ring_open[s]:
            sewn[s] = sewn[(s + 1) % m] = True

    # An interior edge between two sewn points would join the two layers twice: split it.
    tris = [tuple(t) for t in triangles.tolist()]
    pts = [tuple(p) for p in points.tolist()]
    sewn_list = sewn.tolist()
    while True:
        uses: dict[tuple[int, int], list[int]] = {}
        for f, (a, b, c) in enumerate(tris):
            for u, v in ((a, b), (b, c), (c, a)):
                uses.setdefault((min(u, v), max(u, v)), []).append(f)
        chord = next(
            (e for e, fs in uses.items() if len(fs) == 2 and sewn_list[e[0]] and sewn_list[e[1]]),
            None,
        )
        if chord is None:
            break
        u, v = chord
        mid = len(pts)
        pts.append(tuple((np.asarray(pts[u]) + np.asarray(pts[v])) / 2))
        sewn_list.append(False)
        for f in uses[chord]:
            a, b, c = tris[f]
            ring3 = [a, b, c]
            r = next(i for i in range(3) if {ring3[i], ring3[(i + 1) % 3]} == {u, v})
            p, q, w = ring3[r], ring3[(r + 1) % 3], ring3[(r + 2) % 3]
            tris[f] = (p, mid, w)
            tris.append((mid, q, w))
    return np.asarray(pts), np.asarray(tris, dtype=np.int64), np.asarray(sewn_list)


def flat_garment(
    outline: Sequence[tuple[float, float]],
    *,
    layer_gap: float,
    openings: Sequence[tuple[int, int]] = (),
    edge: float = 0.01,
) -> SewnSurface:
    """A two-layer garment or bag laid flat: front and back cut from one outline, sewn round it.

    ``outline`` is a simple closed polygon of (x, y) points in metres, without repeating the
    first point. Each opening ``(i, j)`` leaves the outline from point ``i`` forward to point
    ``j`` (wrapping past the last point) unsewn: a hem, neckline, armhole or bag mouth. The
    front layer lies ``layer_gap / 2`` above z = 0 facing +Z, the back layer as far below
    facing -Z, and the sewn edge on z = 0. ``edge`` is the target triangle edge length. UVs
    span the outline's bounding box on both layers.
    """
    points = np.asarray(outline, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValidationError("flat_garment outline must be finite (x, y) points")
    if len(points) > 1 and np.allclose(points[0], points[-1]):
        points = points[:-1]
    if not 3 <= len(points) <= _MAX_OUTLINE_POINTS:
        raise ValidationError(f"flat_garment outline needs 3 to {_MAX_OUTLINE_POINTS} points")
    layer_gap, edge = float(layer_gap), float(edge)
    if not (math.isfinite(edge) and edge > 0):
        raise ValidationError("flat_garment edge must be finite and positive")
    if not (math.isfinite(layer_gap) and 0 < layer_gap <= edge):
        raise ValidationError("flat_garment layer_gap must be positive and at most the edge length")
    segments = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    if np.any(segments < 1e-6):
        raise ValidationError("flat_garment outline has repeated points")
    if _segments_cross(points):
        raise ValidationError("flat_garment outline crosses itself")
    x, y = points[:, 0], points[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    estimate = 2 * area / (edge * edge * math.sqrt(3) / 4)
    if estimate > _MAX_TRIANGLES * 0.8:
        raise ValidationError(
            f"flat_garment would make about {int(estimate)} triangles; raise edge"
        )
    n = len(points)
    open_segment = np.zeros(n, dtype=bool)
    for opening in openings:
        try:
            i, j = (int(v) for v in opening)
        except (TypeError, ValueError) as exc:
            raise ValidationError("flat_garment openings are (start, end) index pairs") from exc
        if not (0 <= i < n and 0 <= j < n) or i == j:
            raise ValidationError(
                f"flat_garment opening {opening!r} must name two different outline points"
            )
        k = i
        while k != j:
            open_segment[k] = True
            k = (k + 1) % n
    if open_segment.all():
        raise ValidationError("flat_garment openings leave no edge to sew")
    flat, triangles, sewn = _triangulate_outline(points, open_segment, edge)
    lo, size = points.min(axis=0), np.ptp(points, axis=0)
    uv = (flat - lo) / size
    half = 0.5 * layer_gap
    z = np.where(sewn, 0.0, half)
    front = MeshGeometry(
        vertices=np.column_stack([flat, z]).tolist(),
        faces=triangles.tolist(),
        uvs=uv.tolist(),
    )
    back = MeshGeometry(
        vertices=np.column_stack([flat, -z]).tolist(),
        faces=triangles[:, ::-1].tolist(),
        uvs=uv.tolist(),
    )
    return sew_panels({"front": front, "back": back}, tolerance=0.25 * min(layer_gap, edge))
