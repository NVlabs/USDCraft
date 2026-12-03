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

"""Conforming voxel tetrahedra of a closed surface, for engines that take an explicit TetMesh.

PhysX cooks a volume deformable's hexahedral simulation grid at load from the render mesh
(``physxDeformableBody:resolution`` cells along the longest side). Newton imports a volume only
as an authored TetMesh, so the exporter builds the same grid: it voxelizes the surface at that
resolution, splits every voxel into six tetrahedra that share grid nodes (a Kuhn split, so the
mesh is conforming), and moves the boundary nodes onto the surface. The bare grid sticks out of
the surface by up to a cell (1.5 to 1.9 times the asset's volume on the protocol dev set) and its
lowest nodes would start below a resting asset's support.
"""

# mypy: disable-error-code="import-untyped"
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .errors import ValidationError

# Kuhn split of a unit cube (corner index = x + 2 y + 4 z) into six tetrahedra on its diagonal.
_KUHN = np.array(
    [[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]]
)
_CORNERS = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)])
# Smallest volume a tetrahedron keeps after snapping, as a fraction of its voxel volume.
SNAP_MIN_VOLUME_RATIO = 0.05
# Cells along the longest side are capped so a fine PhysX grid stays a bounded TetMesh.
MAX_CELLS = 2_000_000


@dataclass(frozen=True)
class VoxelTets:
    vertices: np.ndarray  # (N, 3), the surface's frame
    tetrahedra: np.ndarray  # (M, 4), positive orientation
    pitch: float
    info: dict[str, Any] = field(default_factory=dict)


def signed_volumes(vertices: np.ndarray, tetrahedra: np.ndarray) -> np.ndarray:
    a, b, c, d = (vertices[tetrahedra[:, i]] for i in range(4))
    return np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6.0


def boundary_faces(tetrahedra: np.ndarray) -> np.ndarray:
    """Outward triangles of the tetrahedra's boundary (faces used by one tetrahedron)."""
    # Faces opposite each corner, ordered so their normals point away from that corner for a
    # positively oriented tetrahedron.
    faces = np.concatenate(
        [
            tetrahedra[:, [1, 2, 3]],
            tetrahedra[:, [0, 3, 2]],
            tetrahedra[:, [0, 1, 3]],
            tetrahedra[:, [0, 2, 1]],
        ]
    )
    key = np.sort(faces, axis=1)
    _, inverse, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return faces[count[inverse.reshape(-1)] == 1]


def _snap_boundary(
    vertices: np.ndarray, tetrahedra: np.ndarray, surface: Any
) -> tuple[np.ndarray, dict[str, Any]]:
    """Move each boundary node to its closest surface point, backing a node off while a
    tetrahedron it moves would keep under ``SNAP_MIN_VOLUME_RATIO`` of its voxel volume."""
    import trimesh

    boundary = np.unique(boundary_faces(tetrahedra))
    target, distance, _ = trimesh.proximity.closest_point(surface, vertices[boundary])
    rest = signed_volumes(vertices, tetrahedra)
    factor = np.ones(len(vertices))
    move = np.zeros_like(vertices)
    move[boundary] = target - vertices[boundary]
    for _ in range(200):
        snapped = vertices + factor[:, None] * move
        bad = signed_volumes(snapped, tetrahedra) < SNAP_MIN_VOLUME_RATIO * rest
        if not bad.any():
            break
        reach = factor[tetrahedra[bad]] * np.linalg.norm(move[tetrahedra[bad]], axis=2)
        culprits = np.unique(tetrahedra[bad][np.arange(len(reach)), reach.argmax(1)])
        factor[culprits] *= 0.8
        factor[factor < 0.05] = 0.0
    else:
        raise ValidationError("Volume tetrahedra: boundary snapping left inverted tetrahedra")
    return snapped, {
        "boundary_nodes": int(len(boundary)),
        "surface_distance_median_m": float(np.median(distance)),
        "surface_distance_max_m": float(distance.max()),
        "fully_snapped_nodes": int(np.sum(factor[boundary] == 1.0)),
    }


def voxel_tetrahedra(points: np.ndarray, triangles: np.ndarray, resolution: int) -> VoxelTets:
    """Conforming tetrahedra filling the closed surface ``(points, triangles)`` with
    ``resolution`` voxels along its longest side."""
    import trimesh

    surface = trimesh.Trimesh(
        np.asarray(points, dtype=float), np.asarray(triangles, dtype=np.int64), process=False
    )
    pitch = float(surface.extents.max()) / max(int(resolution), 1)
    if np.prod(np.ceil(surface.extents / pitch) + 1) > MAX_CELLS:
        raise ValidationError(f"Volume tetrahedra: resolution {resolution} exceeds the cell cap")
    grid = surface.voxelized(pitch).fill()
    cells = np.asarray(grid.sparse_indices, dtype=np.int64)
    if not len(cells):
        raise ValidationError("Volume tetrahedra: the surface encloses no voxel")
    corners = (cells[:, None, :] + _CORNERS[None, :, :]).reshape(-1, 3)
    lattice, inverse = np.unique(corners, axis=0, return_inverse=True)
    ids = inverse.reshape(-1).reshape(len(cells), 8)
    tetrahedra = ids[:, _KUHN].reshape(-1, 4)
    # Grid corner (i, j, k) sits half a pitch below voxel centre (i, j, k).
    vertices = np.asarray(grid.indices_to_points(lattice.astype(float)), dtype=float) - pitch / 2
    negative = signed_volumes(vertices, tetrahedra) < 0
    tetrahedra[negative] = tetrahedra[negative][:, [0, 2, 1, 3]]
    voxel_volume = float(signed_volumes(vertices, tetrahedra).sum())
    vertices, snap = _snap_boundary(vertices, tetrahedra, surface)
    return VoxelTets(
        vertices,
        tetrahedra,
        pitch,
        {
            "resolution": int(resolution),
            "pitch_m": pitch,
            "nodes": int(len(vertices)),
            "tetrahedra": int(len(tetrahedra)),
            "voxel_volume_m3": voxel_volume,
            "tet_volume_m3": float(signed_volumes(vertices, tetrahedra).sum()),
            "snap": snap,
        },
    )
