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

"""Compiled local operations of the SDF collider remesh (``_sdf_remesh``).

They perform exactly the operations of ``_sdf_remesh._SetRemesher`` on arrays, in the same order
and with the same floating-point arithmetic (no fast-math), so both produce the same mesh:

- ``points`` (n x 3) and ``sizes`` (n) hold the vertices; ``faces`` (m x 3) the triangles in
  index order, a removed face being a row of -1.
- Each face corner ``3 * face + k`` is linked into a doubly linked list of the corners of its
  vertex (``head``, ``next_corner``, ``previous_corner``); ``valence`` counts them, which is the
  number of faces at the vertex because no face repeats a vertex.
- ``features`` (n x width) holds each vertex's feature neighbors, -1 marking a free slot, with
  ``feature_count`` of them.
- ``mark`` and ``token`` collect a vertex ring without duplicates.

Distances are compared against thresholds the way ``math.dist`` would: where the plain sum of
squares is too close to the threshold to decide, ``math.dist`` itself is called.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, objmode

# The plain distance is within a few ulps of math.dist; outside this relative margin the two
# compare the same against any threshold.
_MARGIN = 1e-9


@njit(cache=True)
def _python_dist(ax: float, ay: float, az: float, bx: float, by: float, bz: float) -> float:
    with objmode(distance="float64"):
        distance = math.dist((ax, ay, az), (bx, by, bz))
    return distance


@njit(cache=True)
def _dist(points: np.ndarray, a: int, b: int, threshold: float) -> float:
    """``math.dist(points[a], points[b])``, or a value that compares to ``threshold`` as it."""

    ax, ay, az = points[a, 0], points[a, 1], points[a, 2]
    bx, by, bz = points[b, 0], points[b, 1], points[b, 2]
    dx, dy, dz = ax - bx, ay - by, az - bz
    distance = math.sqrt(dx * dx + dy * dy + dz * dz)
    if distance > threshold * (1.0 + _MARGIN) or distance < threshold * (1.0 - _MARGIN):
        return distance
    return _python_dist(ax, ay, az, bx, by, bz)


@njit(cache=True)
def _point(points: np.ndarray, vertex: int) -> tuple[float, float, float]:
    return (points[vertex, 0], points[vertex, 1], points[vertex, 2])


@njit(cache=True)
def _normal(
    a: tuple[float, float, float], b: tuple[float, float, float], c: tuple[float, float, float]
) -> tuple[float, float, float]:
    """Unnormalized normal ``(b - a) x (c - a)`` of a triangle."""

    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    return (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)


@njit(cache=True)
def _dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True)
def _link(head, next_corner, previous_corner, valence, corner, vertex):
    first = head[vertex]
    next_corner[corner] = first
    previous_corner[corner] = -1
    if first >= 0:
        previous_corner[first] = corner
    head[vertex] = corner
    valence[vertex] += 1


@njit(cache=True)
def _unlink(head, next_corner, previous_corner, valence, corner, vertex):
    before = previous_corner[corner]
    after = next_corner[corner]
    if before >= 0:
        next_corner[before] = after
    else:
        head[vertex] = after
    if after >= 0:
        previous_corner[after] = before
    valence[vertex] -= 1


@njit(cache=True)
def _set_corner(faces, head, next_corner, previous_corner, valence, face, k, vertex):
    old = faces[face, k]
    if old == vertex:
        return
    corner = 3 * face + k
    if old >= 0:
        _unlink(head, next_corner, previous_corner, valence, corner, old)
    faces[face, k] = vertex
    _link(head, next_corner, previous_corner, valence, corner, vertex)


@njit(cache=True)
def _set_face(faces, head, next_corner, previous_corner, valence, face, x, y, z):
    _set_corner(faces, head, next_corner, previous_corner, valence, face, 0, x)
    _set_corner(faces, head, next_corner, previous_corner, valence, face, 1, y)
    _set_corner(faces, head, next_corner, previous_corner, valence, face, 2, z)


@njit(cache=True)
def _contains(faces, face, vertex) -> bool:
    return faces[face, 0] == vertex or faces[face, 1] == vertex or faces[face, 2] == vertex


@njit(cache=True)
def _shared_faces(faces, head, next_corner, valence, a, b) -> np.ndarray:
    """The faces at both ``a`` and ``b``, ascending."""

    if valence[b] < valence[a]:
        a, b = b, a
    found = np.empty(valence[a], dtype=np.int64)
    count = 0
    corner = head[a]
    while corner >= 0:
        face = corner // 3
        if _contains(faces, face, b):
            # Insertion sort; there are rarely more than two.
            slot = count
            while slot > 0 and found[slot - 1] > face:
                found[slot] = found[slot - 1]
                slot -= 1
            found[slot] = face
            count += 1
        corner = next_corner[corner]
    return found[:count]


@njit(cache=True)
def _ring(faces, head, next_corner, valence, mark, token, vertex) -> np.ndarray:
    """The distinct other vertices of the faces at ``vertex``; marks them with a new token."""

    token[0] += 1
    stamp = token[0]
    ring = np.empty(2 * valence[vertex], dtype=np.int64)
    count = 0
    corner = head[vertex]
    while corner >= 0:
        face = corner // 3
        for k in range(3):
            other = faces[face, k]
            if other != vertex and mark[other] != stamp:
                mark[other] = stamp
                ring[count] = other
                count += 1
        corner = next_corner[corner]
    return ring[:count]


@njit(cache=True)
def _oriented(faces, face, a, b) -> tuple[int, int, int]:
    f0, f1, f2 = faces[face, 0], faces[face, 1], faces[face, 2]
    if (f0 == a and f1 == b) or (f0 == b and f1 == a):
        return f0, f1, f2
    if (f1 == a and f2 == b) or (f1 == b and f2 == a):
        return f1, f2, f0
    if (f2 == a and f0 == b) or (f2 == b and f0 == a):
        return f2, f0, f1
    raise ValueError("face does not contain the edge")


@njit(cache=True)
def _has_feature(features, vertex, other) -> bool:
    for slot in range(features.shape[1]):
        if features[vertex, slot] == other:
            return True
    return False


@njit(cache=True)
def _add_feature(features, feature_count, vertex, other):
    free = -1
    for slot in range(features.shape[1]):
        value = features[vertex, slot]
        if value == other:
            return
        if value < 0 and free < 0:
            free = slot
    if free < 0:
        raise ValueError("feature neighbor table is full")
    features[vertex, free] = other
    feature_count[vertex] += 1


@njit(cache=True)
def _discard_feature(features, feature_count, vertex, other):
    for slot in range(features.shape[1]):
        if features[vertex, slot] == other:
            features[vertex, slot] = -1
            feature_count[vertex] -= 1
            return


@njit(cache=True)
def split_edges(
    points,
    sizes,
    faces,
    head,
    next_corner,
    previous_corner,
    valence,
    features,
    feature_count,
    counts,
    first,
    second,
    start,
) -> int:
    """Split the edges ``first[i]``-``second[i]`` from ``start`` on at their midpoints; returns
    the index of the first edge left unsplit for lack of capacity (``len(first)`` when done).
    ``counts`` holds the numbers of points and faces and is updated."""

    for i in range(start, len(first)):
        a, b = first[i], second[i]
        shared = _shared_faces(faces, head, next_corner, valence, a, b)
        middle, added = counts[0], counts[1]
        if middle >= len(points) or added + len(shared) > len(faces):
            return i
        for k in range(3):
            points[middle, k] = (points[a, k] + points[b, k]) / 2
        sizes[middle] = (sizes[a] + sizes[b]) / 2.0
        head[middle] = -1
        valence[middle] = 0
        features[middle, :] = -1
        feature_count[middle] = 0
        counts[0] = middle + 1
        for face in shared:
            x, y, z = _oriented(faces, face, a, b)
            _set_face(faces, head, next_corner, previous_corner, valence, face, x, middle, z)
            faces[added, :] = -1
            _set_face(faces, head, next_corner, previous_corner, valence, added, middle, y, z)
            added += 1
        counts[1] = added
        if _has_feature(features, a, b):
            _discard_feature(features, feature_count, a, b)
            _discard_feature(features, feature_count, b, a)
            _add_feature(features, feature_count, a, middle)
            _add_feature(features, feature_count, b, middle)
            _add_feature(features, feature_count, middle, a)
            _add_feature(features, feature_count, middle, b)
    return len(first)


@njit(cache=True)
def _may_remove(features, feature_count, removed, kept) -> bool:
    count = feature_count[removed]
    return count == 0 or (count == 2 and _has_feature(features, removed, kept))


@njit(cache=True)
def _collapse_keeps_shape(
    points, sizes, faces, head, next_corner, removed, kept, ring, shared
) -> bool:
    for vertex in ring:
        if vertex != kept:
            limit = 4.0 / 3.0 * ((sizes[kept] + sizes[vertex]) / 2.0)
            if _dist(points, kept, vertex, limit) > limit:
                return False
    target = _point(points, kept)
    corner = head[removed]
    while corner >= 0:
        face = corner // 3
        corner = next_corner[corner]
        if face == shared[0] or face == shared[1]:
            continue
        f0, f1, f2 = faces[face, 0], faces[face, 1], faces[face, 2]
        p0, p1, p2 = _point(points, f0), _point(points, f1), _point(points, f2)
        before = _normal(p0, p1, p2)
        after = _normal(
            target if f0 == removed else p0,
            target if f1 == removed else p1,
            target if f2 == removed else p2,
        )
        if _dot(before, after) <= 0.0 or _dot(after, after) < 1e-36:
            return False
    return True


@njit(cache=True)
def _apply_collapse(
    faces,
    head,
    next_corner,
    previous_corner,
    valence,
    features,
    feature_count,
    removed,
    kept,
    shared,
):
    for face in shared:
        for k in range(3):
            _unlink(head, next_corner, previous_corner, valence, 3 * face + k, faces[face, k])
            faces[face, k] = -1
    corner = head[removed]
    while corner >= 0:
        following = next_corner[corner]
        _unlink(head, next_corner, previous_corner, valence, corner, removed)
        faces[corner // 3, corner % 3] = kept
        _link(head, next_corner, previous_corner, valence, corner, kept)
        corner = following
    # Every discard before any add, so that no table row overflows on the way.
    for slot in range(features.shape[1]):
        vertex = features[removed, slot]
        if vertex >= 0:
            _discard_feature(features, feature_count, vertex, removed)
    for slot in range(features.shape[1]):
        vertex = features[removed, slot]
        if vertex >= 0 and vertex != kept:
            _add_feature(features, feature_count, vertex, kept)
            _add_feature(features, feature_count, kept, vertex)
    features[removed, :] = -1
    feature_count[removed] = 0


@njit(cache=True)
def _collapse_edge(
    points,
    sizes,
    faces,
    head,
    next_corner,
    previous_corner,
    valence,
    features,
    feature_count,
    mark,
    token,
    a,
    b,
) -> bool:
    into_b = _may_remove(features, feature_count, a, b)
    into_a = _may_remove(features, feature_count, b, a)
    if not (into_b or into_a):
        return False
    shared = _shared_faces(faces, head, next_corner, valence, a, b)
    if len(shared) != 2:
        return False
    around_b = _ring(faces, head, next_corner, valence, mark, token, b)
    around_a = _ring(faces, head, next_corner, valence, mark, token, a)
    stamp = token[0]
    common = 0
    for vertex in around_b:
        if mark[vertex] == stamp:
            common += 1
    if common != 2:
        return False
    for vertex in around_b:
        if mark[vertex] == stamp and valence[vertex] <= 3:
            return False
    if into_b and _collapse_keeps_shape(
        points, sizes, faces, head, next_corner, a, b, around_a, shared
    ):
        _apply_collapse(
            faces,
            head,
            next_corner,
            previous_corner,
            valence,
            features,
            feature_count,
            a,
            b,
            shared,
        )
        return True
    if into_a and _collapse_keeps_shape(
        points, sizes, faces, head, next_corner, b, a, around_b, shared
    ):
        _apply_collapse(
            faces,
            head,
            next_corner,
            previous_corner,
            valence,
            features,
            feature_count,
            b,
            a,
            shared,
        )
        return True
    return False


@njit(cache=True)
def collapse_edges(
    points,
    sizes,
    faces,
    head,
    next_corner,
    previous_corner,
    valence,
    features,
    feature_count,
    mark,
    token,
    first,
    second,
) -> int:
    """One collapse pass over the candidate edges in order; returns the number collapsed."""

    collapsed = 0
    for i in range(len(first)):
        a, b = first[i], second[i]
        if valence[a] == 0 or valence[b] == 0:
            continue
        limit = 4.0 / 5.0 * ((sizes[a] + sizes[b]) / 2.0)
        if _dist(points, a, b, limit) >= limit:
            continue
        if _collapse_edge(
            points,
            sizes,
            faces,
            head,
            next_corner,
            previous_corner,
            valence,
            features,
            feature_count,
            mark,
            token,
            a,
            b,
        ):
            collapsed += 1
    return collapsed


@njit(cache=True)
def _flip(
    points, faces, head, next_corner, previous_corner, valence, features, mark, token, a, b
) -> bool:
    if _has_feature(features, a, b):
        return False
    shared = _shared_faces(faces, head, next_corner, valence, a, b)
    if len(shared) != 2:
        return False
    one, two = shared[0], shared[1]
    x, y, c = _oriented(faces, one, a, b)
    second_x, second_y, d = _oriented(faces, two, a, b)
    if second_x != y or second_y != x or c == d:
        return False
    # A vertex's face count is its valence around a closed fan.
    vx, vy, vc, vd = valence[x], valence[y], valence[c], valence[d]
    if vx <= 3 or vy <= 3:
        return False
    before = abs(vx - 6) + abs(vy - 6) + abs(vc - 6) + abs(vd - 6)
    after = abs(vx - 7) + abs(vy - 7) + abs(vc - 5) + abs(vd - 5)
    if after >= before:
        return False
    _ring(faces, head, next_corner, valence, mark, token, c)
    if mark[d] == token[0]:
        return False
    px, py, pc, pd = _point(points, x), _point(points, y), _point(points, c), _point(points, d)
    first, second = _normal(px, py, pc), _normal(py, px, pd)
    reference = (first[0] + second[0], first[1] + second[1], first[2] + second[2])
    for normal in (_normal(px, pd, pc), _normal(py, pc, pd)):
        if _dot(normal, reference) <= 0.0 or _dot(normal, normal) < 1e-36:
            return False
    _set_face(faces, head, next_corner, previous_corner, valence, one, x, d, c)
    _set_face(faces, head, next_corner, previous_corner, valence, two, y, c, d)
    return True


@njit(cache=True)
def flip_edges(
    points, faces, head, next_corner, previous_corner, valence, features, mark, token, first, second
) -> None:
    """Flip each edge in order where that brings its four vertices closer to valence 6."""

    for i in range(len(first)):
        _flip(
            points,
            faces,
            head,
            next_corner,
            previous_corner,
            valence,
            features,
            mark,
            token,
            first[i],
            second[i],
        )
