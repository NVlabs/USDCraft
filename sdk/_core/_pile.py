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

"""Towel-like pile: the tuft pattern shared by a cloth's display shell and a plush body's surface.

A terry towel or plush fabric reads as fluffy because its surface sinks between tufts a few
millimetres across. Both the dynamic-surface display shell and ``pile_geometry`` use this one
pattern, so a plush toy and a towel share the same pile.
"""

from __future__ import annotations

import numpy as np


def _value_noise(points: np.ndarray, cell: float, seed: int) -> np.ndarray:
    """Smooth 3D value noise in 0-1 with features about ``cell`` across."""
    table = np.random.default_rng(seed).random(1 << 16)
    grid = points / cell
    base = np.floor(grid).astype(np.int64)
    fraction = grid - base
    weight = fraction * fraction * (3 - 2 * fraction)
    total = np.zeros(len(points))
    for offset in np.ndindex(2, 2, 2):
        corner = base + offset
        key = (corner[:, 0] * 73856093) ^ (corner[:, 1] * 19349663) ^ (corner[:, 2] * 83492791)
        value = table[key & 0xFFFF]
        total += value * np.prod(np.where(offset, weight, 1 - weight), axis=1)
    return total


def _pile_depth(points: np.ndarray, pile: float, edge: float, seed: int) -> np.ndarray:
    """How far below the cloth's outer surface each shell point sits: 0 on a tuft, ``pile``
    between tufts."""
    if pile == 0:
        return np.zeros(len(points))
    # Tufts about 3 mm across, never finer than the shell can carry.
    cell = max(0.003, 1.5 * edge)
    tufts = 0.65 * _value_noise(points, cell, seed) + 0.35 * _value_noise(
        points, cell / 2, seed + 1
    )
    return pile * (1 - np.clip((tufts - 0.5) * 1.8 + 0.5, 0.0, 1.0))
