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

from __future__ import annotations

import pytest

from sdk._extensions.cadquery.cadquery import (
    _drop_degenerate_triangles,
    _tessellate_cadquery_shape,
)


class _Shape:
    def __init__(self, vertices, triangles):
        self._vertices = vertices
        self._triangles = triangles

    def tessellate(self, tolerance, angular_tolerance=None):
        return self._vertices, self._triangles


def test_tessellation_drops_degenerate_triangles_and_keeps_real_ones() -> None:
    vertices = [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),  # coincides with vertex 1 under a different index
        (2.0, 0.0, 0.0),  # collinear with 0 and 1
    ]
    triangles = [
        (0, 1, 2),  # real
        (0, 1, 1),  # repeated index
        (0, 1, 3),  # distinct indices, coincident coordinates
        (0, 1, 4),  # collinear, zero area
    ]
    kept_vertices, kept = _tessellate_cadquery_shape(_Shape(vertices, triangles))
    assert kept == [(0, 1, 2)]
    assert len(kept_vertices) == 5


def test_tessellation_with_only_degenerate_faces_is_an_error() -> None:
    with pytest.raises(ValueError, match="only degenerate faces"):
        _tessellate_cadquery_shape(_Shape([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], [(0, 1, 1)]))


def test_drop_degenerate_triangles_matches_scalar_reference() -> None:
    vertices = [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0),  # coincides with 0
        (1.0, 0.0, 0.0),  # coincides with 1
        (2.0, 0.0, 0.0),  # collinear with 0 and 1
        (0.5, 1e-8, 0.0),  # sliver thinner than 1e-7 of edge length
        (0.5, 1e-6, 0.0),  # thin but above threshold
        (1e-4, 2e-4, 3e-4),
    ]
    triangles = [
        (0, 1, 2),
        (0, 0, 2),  # repeated index
        (0, 3, 2),  # pa == pb
        (0, 1, 4),  # pb == pc
        (0, 2, 3),  # pa == pc
        (0, 1, 5),  # collinear
        (0, 1, 6),  # below sliver threshold
        (0, 1, 7),  # above sliver threshold
        (0, 1, 8),  # small non-degenerate 3D triangle
    ]

    expected: list[tuple[int, int, int]] = []
    for a, b, c in triangles:
        if len({a, b, c}) != 3:
            continue
        pa, pb, pc = vertices[a], vertices[b], vertices[c]
        if pa == pb or pb == pc or pa == pc:
            continue
        ux, uy, uz = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
        vx, vy, vz = (pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2])
        cross = (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)
        area2 = cross[0] ** 2 + cross[1] ** 2 + cross[2] ** 2
        edge2 = max(ux * ux + uy * uy + uz * uz, vx * vx + vy * vy + vz * vz, 1e-300)
        if area2 <= (1e-14) * edge2 * edge2:
            continue
        expected.append((a, b, c))

    assert _drop_degenerate_triangles(vertices, triangles) == expected
    assert _drop_degenerate_triangles(vertices, []) == []
