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

"""How a deformable's render mesh follows its simulation nodes, shared by the RTX replay video
(``_replay_video.py``) and the Viewer's playback converter (``usdcraft.simulation.playback``).

A render mesh that differs from the simulation nodes (a voxel or hexahedral volume's ``Visual``,
a decoration, a cloth's display shell) is embedded once at rest: in the rest tetrahedra when the
deformable has them (barycentric weights, so a point is the weighted sum of four nodes), else in
its nearest rest nodes (inverse-distance weights, so a point moves by their weighted
displacement). Pure numpy/scipy; no engine imports.
"""

from __future__ import annotations

import numpy as np


def tetrahedral_embedding(
    points: np.ndarray, rest_nodes: np.ndarray, tetrahedra: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Each point's containing (or nearest) rest tetrahedron as its four node indices (P, 4),
    and its barycentric weights (P, 4) in them."""
    from scipy.spatial import cKDTree

    points = np.asarray(points, dtype=float).reshape(-1, 3)
    rest = np.asarray(rest_nodes, dtype=float)
    tets = np.asarray(tetrahedra, dtype=int)
    corners = rest[tets]  # (M, 4, 3)
    inverse = np.linalg.inv(np.transpose(corners[:, 1:] - corners[:, :1], (0, 2, 1)))
    _, near = cKDTree(corners.mean(1)).query(points, k=min(16, len(tets)))
    near = near.reshape(len(points), -1)  # k = 1 returns one index per point
    best_tet = np.empty(len(points), dtype=int)
    best_w = np.empty((len(points), 4))
    for i, p in enumerate(points):
        local = np.einsum("mij,mj->mi", inverse[near[i]], p - corners[near[i], 0])
        w = np.column_stack([1.0 - local.sum(1), local])
        j = int(np.argmax(w.min(1)))
        best_tet[i], best_w[i] = near[i, j], w[j]
    return tets[best_tet], best_w


def nearest_node_embedding(
    points: np.ndarray, rest_nodes: np.ndarray, k: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """Each point's ``k`` nearest rest nodes (P, k) and inverse-distance weights (P, k) summing
    to one; the point moves by their weighted displacement."""
    from scipy.spatial import cKDTree

    points = np.asarray(points, dtype=float).reshape(-1, 3)
    rest = np.asarray(rest_nodes, dtype=float)
    k = max(1, min(k, len(rest)))
    distance, near = cKDTree(rest).query(points, k=k)
    near = near.reshape(len(points), -1)
    weights = 1.0 / np.maximum(distance.reshape(len(points), -1), 1e-6)
    return near, weights / weights.sum(1, keepdims=True)
