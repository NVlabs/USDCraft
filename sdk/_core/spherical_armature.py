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

"""Automatic PhysX armature floor of authored SPHERICAL joints.

A light rigid charm swinging on a spherical eye has no joint-space inertia of its own in a PhysX
articulation. Isaac Sim 6.0.1 PhysX (keychain): a 4.3 g key, a 1.5 g coin and a
1.2 g star hang on spherical eyes of a 1.5 g ring. The key's largest principal moment about its
eye is 2.0e-6 kg*m^2. Without armature, and with 1e-8 or 1e-7 kg*m^2 on every eye (0.005 and
0.05 of the key's), the charms crept to non-finite in the lift hold; with 1e-6 (0.5 of the
key's, 6 to 8 times the coin's and the star's) rest passed 2/2 and lift 3/3. A floor of
``SPHERICAL_ARMATURE_INERTIA_FACTOR`` times the child subtree's inertia about the pivot sits
twice above the smallest value that held for the key and applies the same ratio to every charm.

The floor stops at ``MAX_SPHERICAL_ARMATURE`` (5 times the key's swing inertia). Heavy subtrees
were stable without it and a full floor distorts their swing: a 3.1 kg punching bag on a
spherical swivel (0.79 kg*m^2 about it) rested in its lift hold at 0.47 mm/s without armature and
kept moving at 22 mm/s with 0.79 kg*m^2; a steam iron's cord swivel (0.015 kg*m^2) passed both
probes without. Above the cap the floor is at most 0.07 % of those inertias.

Rod joints are SPHERICAL too but take their armature from ``usdcraft:rodJoint`` and are skipped.
An explicit ``physx_armature`` set by the Author replaces the floor.

Passive hinge chains get the same kind of floor. Isaac Sim 6.0.1 PhysX (bamboo
slat placemat): 29 identical 1.6 g slats joined by passive REVOLUTE hinges ran away in all three
lift holds. Each slat is light against the run of slats it carries (the first hinge swings
4.8e-3 kg*m^2 of slats); neighbouring links are equal, so the link-pair inertia-ratio screen does
not see it. With 1e-5 kg*m^2 on every hinge, or with ``min(subtree inertia about the axis,
1e-5)``, lift held 3/3 (rest 0.05 m/s, lift 0.15 m/s peak). A passive REVOLUTE or CONTINUOUS joint
without drive and without explicit ``physx_armature`` whose rigid child subtree holds at least
``MIN_HINGE_CHAIN_JOINTS`` further hinges gets ``HINGE_CHAIN_ARMATURE_INERTIA_FACTOR`` times that
subtree's inertia about the joint axis, at most ``MAX_HINGE_CHAIN_ARMATURE``. A door, lid or
latch carries at most one further hinge and keeps its zero default; of 862 canonical records only
the slat placemat and a sushi rolling mat have such chains.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .geometry_qc import compute_part_world_transforms
from .rod import _matrix
from .types import ArticulationType

SPHERICAL_ARMATURE_INERTIA_FACTOR = 1.0
MAX_SPHERICAL_ARMATURE = 1e-5  # kg*m^2
HINGE_CHAIN_ARMATURE_INERTIA_FACTOR = 1.0
MAX_HINGE_CHAIN_ARMATURE = 1e-5  # kg*m^2
MIN_HINGE_CHAIN_JOINTS = 2
_HINGE_TYPES = frozenset({ArticulationType.REVOLUTE, ArticulationType.CONTINUOUS})


def _inertia_about(part: Any, frame: np.ndarray, point: np.ndarray) -> np.ndarray:
    """``part``'s inertia tensor in world axes about ``point`` (parallel axis theorem)."""
    inertial = part.inertial
    i = inertial.inertia
    local = np.array(
        [[i.ixx, i.ixy, i.ixz], [i.ixy, i.iyy, i.iyz], [i.ixz, i.iyz, i.izz]], dtype=float
    )
    com = frame @ _matrix(inertial.origin)
    rotation, offset = com[:3, :3], com[:3, 3] - point
    mass = float(inertial.mass)
    return rotation @ local @ rotation.T + mass * (
        float(offset @ offset) * np.eye(3) - np.outer(offset, offset)
    )


def _is_hinge(joint: Any) -> bool:
    return joint.articulation_type in _HINGE_TYPES and "usdcraft:rodJoint" not in joint.meta


def _rigid_subtree(
    joint: Any,
    parts: dict[str, Any],
    world: dict[str, Any],
    children: dict[str, list[Any]],
    point: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Inertia tensor about ``point`` of ``joint``'s rigid child subtree, and the number of
    hinges inside it. The walk follows the Part tree from the child through rigid Parts only."""
    tensor = np.zeros((3, 3))
    hinges = 0
    seen, pending = {joint.parent, joint.child}, [joint.child]
    while pending:
        name = pending.pop()
        part = parts.get(name)
        if part is None or not part.rigid_in_simulation:
            continue
        if part.inertial is not None:
            tensor += _inertia_about(part, np.asarray(world[name], dtype=float), point)
        for child_joint in children.get(name, []):
            hinges += _is_hinge(child_joint)
            if child_joint.child not in seen:
                seen.add(child_joint.child)
                pending.append(child_joint.child)
    return tensor, hinges


def spherical_child_inertias(model: Any) -> dict[str, float]:
    """Per authored SPHERICAL joint, the largest principal moment [kg*m^2] of its child subtree
    about the pivot.

    The subtree follows the Part tree from the child through rigid Parts only; a dynamic surface
    or volume and anything beyond it is left out. Joints without rigid mass beyond them are
    omitted.
    """
    joints = [
        joint
        for joint in model.articulations
        if joint.articulation_type == ArticulationType.SPHERICAL
        and "usdcraft:rodJoint" not in joint.meta
    ]
    if not joints:
        return {}
    parts = {part.name: part for part in model.parts}
    world = compute_part_world_transforms(model, {})
    children: dict[str, list[Any]] = {}
    for joint in model.articulations:
        children.setdefault(joint.parent, []).append(joint)

    inertias: dict[str, float] = {}
    for joint in joints:
        point = (np.asarray(world[joint.parent], dtype=float) @ _matrix(joint.origin))[:3, 3]
        tensor, _ = _rigid_subtree(joint, parts, world, children, point)
        largest = float(np.linalg.eigvalsh(tensor)[-1])
        if largest > 0.0:
            inertias[joint.name] = largest
    return inertias


def spherical_armature_floors(model: Any) -> dict[str, float]:
    """Per authored SPHERICAL joint without an explicit ``physx_armature``, the armature
    [kg*m^2] the PhysX layer gives it: ``SPHERICAL_ARMATURE_INERTIA_FACTOR`` times its child
    subtree's inertia about the pivot, at most ``MAX_SPHERICAL_ARMATURE``."""
    explicit = {joint.name for joint in model.articulations if joint.physx_armature is not None}
    return {
        name: min(SPHERICAL_ARMATURE_INERTIA_FACTOR * inertia, MAX_SPHERICAL_ARMATURE)
        for name, inertia in spherical_child_inertias(model).items()
        if name not in explicit
    }


def hinge_chain_child_inertias(model: Any) -> dict[str, float]:
    """Per passive REVOLUTE or CONTINUOUS joint (no drive) whose rigid child subtree holds at least
    ``MIN_HINGE_CHAIN_JOINTS`` further hinges, that subtree's moment of inertia [kg*m^2] about the
    joint axis at q=0."""
    joints = [joint for joint in model.articulations if _is_hinge(joint) and joint.drive is None]
    if not joints:
        return {}
    parts = {part.name: part for part in model.parts}
    world = compute_part_world_transforms(model, {})
    children: dict[str, list[Any]] = {}
    for joint in model.articulations:
        children.setdefault(joint.parent, []).append(joint)

    inertias: dict[str, float] = {}
    for joint in joints:
        frame = np.asarray(world[joint.parent], dtype=float) @ _matrix(joint.origin)
        axis = frame[:3, :3] @ np.asarray(joint.axis, dtype=float)
        tensor, hinges = _rigid_subtree(joint, parts, world, children, frame[:3, 3])
        if hinges < MIN_HINGE_CHAIN_JOINTS:
            continue
        inertia = float(axis @ tensor @ axis / (axis @ axis))
        if inertia > 0.0:
            inertias[joint.name] = inertia
    return inertias


def hinge_chain_armature_floors(model: Any) -> dict[str, float]:
    """Per passive hinge-chain joint without an explicit ``physx_armature``, the armature
    [kg*m^2] the PhysX layer gives it: ``HINGE_CHAIN_ARMATURE_INERTIA_FACTOR`` times its child
    subtree's inertia about the axis, at most ``MAX_HINGE_CHAIN_ARMATURE``."""
    explicit = {joint.name for joint in model.articulations if joint.physx_armature is not None}
    return {
        name: min(HINGE_CHAIN_ARMATURE_INERTIA_FACTOR * inertia, MAX_HINGE_CHAIN_ARMATURE)
        for name, inertia in hinge_chain_child_inertias(model).items()
        if name not in explicit
    }
