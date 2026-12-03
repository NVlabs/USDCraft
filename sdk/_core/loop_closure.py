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

"""Close a mechanism's loops (``model.close_loop``) when posing its Part tree.

A loop joint joins two Parts the tree already joins, so a pose of the tree is a pose of the
mechanism only when every loop is closed: the loop joint's frame, carried by its parent Part,
meets the same frame carried by its child Part (on the joint axis for a REVOLUTE joint, along it
for a PRISMATIC one, at its centre for a SPHERICAL one). Posing solves the scalar tree joints of
each loop that the caller left unposed, so posing the joint a user operates moves the linkage.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .types import ArticulationType, Origin

# A loop is closed when its two frames meet within this distance [m] (and axis misalignment).
LOOP_CLOSURE_TOL = 1e-5
_SCALAR = {ArticulationType.REVOLUTE, ArticulationType.CONTINUOUS, ArticulationType.PRISMATIC}


def _origin(origin: Origin) -> np.ndarray:
    from .geometry_qc import _origin_to_mat4

    return np.asarray(_origin_to_mat4(origin), dtype=float)


def _motion(joint: Any, value: Any) -> np.ndarray:
    from .geometry_qc import _axis_angle_matrix, _normalize

    out = np.eye(4)
    kind = joint.articulation_type
    if kind in (ArticulationType.REVOLUTE, ArticulationType.CONTINUOUS):
        out[:3, :3] = np.asarray(_axis_angle_matrix(_normalize(joint.axis), float(value)))
    elif kind == ArticulationType.PRISMATIC:
        out[:3, 3] = np.asarray(_normalize(joint.axis)) * float(value)
    elif kind == ArticulationType.FLOATING and isinstance(value, Origin):
        out = _origin(value)
    return out


def _tree(model: Any) -> dict[str, Any]:
    """Each child Part's articulation."""

    return {joint.child: joint for joint in model.articulations}


def _chain(tree: dict[str, Any], part: str) -> list[Any]:
    """The articulations from the root down to ``part``."""

    chain = []
    while part in tree:
        chain.append(tree[part])
        part = tree[part].parent
    return chain[::-1]


def loop_cycles(model: Any) -> list[tuple[Any, list[Any]]]:
    """Each loop joint and the tree articulations on its loop (parent side, then child side)."""

    tree = _tree(model)
    cycles = []
    for loop in getattr(model, "loop_joints", ()) or ():
        a, b = _chain(tree, loop.parent), _chain(tree, loop.child)
        shared = 0
        while shared < min(len(a), len(b)) and a[shared] is b[shared]:
            shared += 1
        cycles.append((loop, a[shared:] + b[shared:]))
    return cycles


def loop_dependent_joints(model: Any) -> set[str]:
    """Scalar tree joints a loop moves once its driver is posed: every scalar joint on a loop
    except the first (in authoring order) of each loop that has none chosen yet."""

    order = {joint.name: i for i, joint in enumerate(model.articulations)}
    drivers: set[str] = set()
    dependent: set[str] = set()
    for _, path in loop_cycles(model):
        scalar = sorted(
            (j.name for j in path if j.articulation_type in _SCALAR and j.mimic is None),
            key=order.__getitem__,
        )
        free = [name for name in scalar if name not in dependent]
        if free and not any(name in drivers for name in free):
            drivers.add(free[0])
        dependent.update(name for name in free if name not in drivers)
    return dependent


def _frames(model: Any, cycles: list[tuple[Any, list[Any]]], positions: Mapping[str, Any]):
    """World frames of each loop joint carried by its parent and by its child Part."""

    tree = _tree(model)
    cache: dict[str, np.ndarray] = {}

    def world(part: str, rest: bool) -> np.ndarray:
        key = f"{rest}:{part}"
        if key not in cache:
            out = np.eye(4)
            for joint in _chain(tree, part):
                value = 0.0 if rest else positions.get(joint.name, 0.0)
                if joint.articulation_type == ArticulationType.FLOATING and rest:
                    value = Origin()
                out = out @ _origin(joint.origin) @ _motion(joint, value)
            cache[key] = out
        return cache[key]

    for loop, _ in cycles:
        frame = _origin(loop.origin)
        local = np.linalg.inv(world(loop.child, True)) @ world(loop.parent, True) @ frame
        yield loop, world(loop.parent, False) @ frame, world(loop.child, False) @ local


def _residual(loop: Any, f0: np.ndarray, f1: np.ndarray) -> np.ndarray:
    from .geometry_qc import _normalize

    gap = f1[:3, 3] - f0[:3, 3]
    if loop.articulation_type == ArticulationType.SPHERICAL:
        return gap
    axis = np.asarray(_normalize(loop.axis))
    a0, a1 = f0[:3, :3] @ axis, f1[:3, :3] @ axis
    if loop.articulation_type == ArticulationType.PRISMATIC:
        across = gap - np.dot(gap, a0) * a0
        # The slide keeps its orientation: compare two frame directions, not only the axis.
        return np.concatenate([across, f1[:3, :3][:, 0] - f0[:3, :3][:, 0], a1 - a0])
    return np.concatenate([gap, a1 - a0])


def loop_gaps(model: Any, positions: Mapping[str, Any]) -> dict[str, float]:
    """How far each loop is from closed at ``positions`` (resolved joint values), in metres."""

    cycles = loop_cycles(model)
    return {
        loop.name: float(np.linalg.norm(_residual(loop, f0, f1)))
        for loop, f0, f1 in _frames(model, cycles, positions)
    }


def close_loops(
    model: Any, posed: Mapping[str, Any], positions: dict[str, Any], resolve: Any
) -> dict[str, Any]:
    """``positions`` with the unposed scalar joints of each loop solved to close it.

    ``posed`` are the caller's joint values, which stay; ``resolve`` maps joint values to resolved
    positions (mimic followers derive from their sources). Unreachable poses are left at the
    closest the joint limits allow.
    """

    cycles = loop_cycles(model)
    if not cycles:
        return positions
    variables = list(
        dict.fromkeys(
            joint
            for _, path in cycles
            for joint in path
            if joint.articulation_type in _SCALAR
            and joint.mimic is None
            and joint.name not in posed
        )
    )
    if not variables or max(loop_gaps(model, positions).values()) <= LOOP_CLOSURE_TOL:
        return positions
    from scipy.optimize import least_squares

    def bounds(joint: Any) -> tuple[float, float]:
        limits = joint.motion_limits
        if joint.articulation_type == ArticulationType.CONTINUOUS or limits is None:
            return -np.inf, np.inf
        low = -np.inf if limits.lower is None else float(limits.lower)
        high = np.inf if limits.upper is None else float(limits.upper)
        return low, high

    lows, highs = zip(*(bounds(joint) for joint in variables))
    x0 = np.clip([float(positions.get(j.name, 0.0)) for j in variables], lows, highs)

    def solved(x: np.ndarray) -> dict[str, Any]:
        return resolve({**posed, **{j.name: float(v) for j, v in zip(variables, x)}})

    def residual(x: np.ndarray) -> np.ndarray:
        current = solved(x)
        return np.concatenate(
            [_residual(loop, f0, f1) for loop, f0, f1 in _frames(model, cycles, current)]
        )

    result = least_squares(residual, x0, bounds=(lows, highs), xtol=1e-12, ftol=1e-12)
    return solved(result.x)
