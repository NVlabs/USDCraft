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

"""Resolve declared interactions into the annotation's ``interactions`` table.

The Author declares each normal-use operation in ``model.py`` (``object_model.interaction``) with
its pose in the part frame, and the exporter records it on the USD root as
``usdcraft:interactions``. This module reports, for every operation on a rigid body, where it
acts (``pose.position_m``) and from which direction (``pose.approach_axis``) in that body's frame,
the declared extent of a region (an opening's radius or size) and, for an operation that moves a
joint, the joint with its limits and start/target values.

Holds are the consuming pipeline's own: it generates grasps on the declared features, so the
table carries no grasp poses. Operations on cables, cloths and dynamic volumes are addressed
through their features instead. Nothing here models a gripper.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
from pxr import Usd

from sdk._core.interactions import Bond, CarriedLoad, carried_load
from usdcraft.training.geometry import AssetGeometry, Joint, Link

# The operations a consuming pipeline executes; other declared kinds (holds, tool faces, pushes of
# a free object) are not annotated.
ANNOTATED_KINDS = frozenset(
    {
        "receive",
        "support",
        "insert",
        "hang",
        "pour",
        "pull",
        "push",
        "rotate",
        "turn",
        "toggle",
        "press",
    }
)


def read_declared_interactions(usd_path: str) -> list[dict[str, Any]]:
    stage = Usd.Stage.Open(usd_path)
    root = stage.GetDefaultPrim() if stage is not None else None
    payload = root.GetCustomDataByKey("usdcraft:interactions") if root else None
    if not payload:
        return []
    entries = json.loads(str(payload))
    return [entry for entry in entries if isinstance(entry, dict)]


def _round(values: Any, digits: int = 6) -> list[float]:
    return [round(float(value), digits) + 0.0 for value in values]


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-12 else vector


def _joint_scale(joint: Joint) -> float:
    """USD revolute limits are degrees; the SDK and the annotations use radians."""

    return math.pi / 180.0 if joint.unit == "degree" else 1.0


def _joint_block(joint: Joint, entry: dict[str, Any]) -> dict[str, Any]:
    scale = _joint_scale(joint)
    return {
        # The authored joint name, which is also the URDF joint name.
        "name": entry.get("joint") or joint.name,
        "type": joint.kind,
        "axis_in_body": _round(joint.axis_in_child),
        "origin_in_body_m": _round(joint.origin_in_child),
        "limits": [
            None if joint.lower is None else round(joint.lower * scale, 6),
            None if joint.upper is None else round(joint.upper * scale, 6),
        ],
        "start": entry.get("start"),
        "target": entry.get("target"),
    }


def _extent_block(extent: dict[str, Any]) -> dict[str, Any] | None:
    if extent.get("radius") is not None:
        return {"radius_m": round(float(extent["radius"]), 6)}
    if extent.get("size") is not None:
        return {"size_m": _round(extent["size"])}
    return None


def _bonds(geometry: AssetGeometry) -> list[Bond]:
    """The joints as carried-load bonds; a cable's bending joints carry their anchor point."""

    bending = geometry.bending_joints
    links = {link.name: link for link in geometry.links}
    bonds: list[Bond] = []
    for joint in geometry.joints:
        anchor = None
        child = links.get(joint.child or "")
        if joint.prim_path in bending and child is not None:
            transform = child.root_from_link
            anchor = transform[:3, :3] @ np.array(joint.origin_in_child) + transform[:3, 3]
        bonds.append((joint.parent, joint.child, anchor))
    return bonds


def lifted_mass(geometry: AssetGeometry, link: Link) -> CarriedLoad | None:
    """What a hold on ``link`` lifts: everything jointed to it, center in the root frame.

    A cable jointed to the lifted bodies hangs from them, so its weight acts where it leaves
    them. None when a lifted body has no authored mass or no collider to place its center of mass.
    """

    bodies: dict[str, tuple[float, Any] | None] = {}
    for member in geometry.links:
        center = member.center_of_mass()
        bodies[member.name] = (
            None
            if member.mass is None or center is None
            else (
                member.mass,
                member.root_from_link[:3, :3] @ center + member.root_from_link[:3, 3],
            )
        )
    return carried_load(link.name, _bonds(geometry), bodies)


def cable_length(geometry: AssetGeometry, member: str) -> float | None:
    for flexible in geometry.flexibles:
        if flexible.get("type") == "cable" and flexible.get("name") == member:
            return float(sum(flexible.get("segment_lengths_m") or ()))
    return None


def resolve_interaction(entry: dict[str, Any], geometry: AssetGeometry) -> dict[str, Any] | None:
    """One declared operation on a rigid body, or None when it is not annotated."""

    kind = str(entry.get("kind"))
    link = next((item for item in geometry.links if item.prim_path == entry.get("part_prim")), None)
    if kind not in ANNOTATED_KINDS or link is None or entry.get("member"):
        return None
    issues: list[str] = []
    document: dict[str, Any] = {
        "name": str(entry.get("name")),
        "kind": kind,
        "part": entry.get("part"),
        "body": link.name,
        "pose": {
            "position_m": _round(entry.get("point") or (0.0, 0.0, 0.0)),
            "approach_axis": _round(
                _unit(np.array(entry.get("approach") or (0.0, 0.0, -1.0), dtype=float))
            ),
        },
    }
    if isinstance(entry.get("extent"), dict):
        extent = _extent_block(entry["extent"])
        if extent is not None:
            document["extent"] = extent
    if entry.get("joint_prim") or entry.get("joint"):
        joint = next(
            (item for item in geometry.joints if item.prim_path == entry.get("joint_prim")), None
        )
        if joint is None:
            issues.append(f"joint {entry.get('joint')!r} is not in the USD")
        else:
            document["joint"] = _joint_block(joint, entry)
    document["issues"] = issues
    return document


def resolve_interactions(
    geometry: AssetGeometry, declarations: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[str]]:
    """The annotated operations and warnings about declarations on no part of the asset."""

    documents: list[dict[str, Any]] = []
    warnings: list[str] = []
    known = {link.prim_path for link in geometry.links} | {
        surface.part_prim for surface in geometry.surfaces
    }
    for entry in declarations:
        document = resolve_interaction(entry, geometry)
        if document is not None:
            documents.append(document)
        elif entry.get("part_prim") not in known and not entry.get("member"):
            warnings.append(
                f"interaction {entry.get('name')!r}: part {entry.get('part')!r} is not in the USD"
            )
    return documents, warnings
