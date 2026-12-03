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

# mypy: disable-error-code="import-not-found,import-untyped"
"""Load-time PhysX deformable attachments of exported USDCraft assets.

An asset declares each FIXED edge between a dynamic surface or volume and another body as a
Scope with ``PhysxAutoDeformableAttachmentAPI`` under ``/Asset/Attachments``. PhysX cooks the
deformable simulation mesh at load, and Isaac Lab does not compute the pinned nodes on its own:
without this call the bodies fall apart. Call ``setup_deformable_attachments`` after spawning the
asset and before ``sim.reset()``.

PhysX generates one element collision filter per collider of a rigid partner, naming that
collider as the filter's source. omni.physx 110.1 (Isaac Sim 6.0.1) cannot resolve a
convex-decomposition collider to an actor: it logs "Physics Element Collision Filter ... has an
invalid actor" each time it parses the filter and drops it. PhysX filters a rigid actor as a
whole, so the setup names the collider's rigid body instead, which omni.physx accepts.
"""

from __future__ import annotations

from typing import Any

ATTACHMENT_API = "PhysxAutoDeformableAttachmentAPI"


def setup_deformable_attachments(stage: Any, root_path: str = "/") -> list[str]:
    """Create and fill the attachment and filter prims of every auto attachment under a root."""

    from omni.physx.scripts.ifaces import get_physx_attachment_private_interface
    from pxr import Usd

    interface = get_physx_attachment_private_interface()
    paths = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
        schemas = prim.GetMetadata("apiSchemas")
        if not schemas or ATTACHMENT_API not in schemas.GetAppliedItems():
            continue
        path = prim.GetPath().pathString
        if not interface.setup_auto_deformable_attachment(path):
            raise RuntimeError(f"PhysX could not set up deformable attachment {path}")
        if not interface.update_auto_deformable_attachment(path):
            raise RuntimeError(f"PhysX could not compute deformable attachment {path}")
        filter_rigid_bodies(stage, path)
        drop_deep_extrapolation(stage, path)
        paths.append(path)
    return paths


VTX_TET = "OmniPhysicsVtxTetAttachment"
# A surface node PhysX pins outside its tetrahedron (within the overlap offset) carries a negative
# barycentric coordinate, and the pin extrapolates the tet's motion to it: the deeper outside, the
# more a small tet wobble is amplified. Pins below -0.1 threw a felt fruit's peels at rest (13.6 m/s,
# 0.6 with them dropped) and a sandal's strap (130-2100 m/s, 6); the rice ball still held. Clamping
# them to -0.1 instead of dropping them left a face shield at 26 m/s (1.3 dropped).
MIN_TET_COORD = -0.1


def drop_deep_extrapolation(
    stage: Any, attachment_path: str, min_coord: float | None = None
) -> int:
    """Drop the vertex-tet pins whose smallest barycentric coordinate is below ``min_coord``;
    returns how many were dropped."""

    import numpy as np

    limit = MIN_TET_COORD if min_coord is None else min_coord
    dropped = 0
    for child in stage.GetPrimAtPath(attachment_path).GetChildren():
        if child.GetTypeName() != VTX_TET:
            continue
        coords_attr = child.GetAttribute("omniphysics:tetCoordsSrc1")
        coords = np.asarray(coords_attr.Get() or [], dtype=float).reshape(-1, 3)
        if not len(coords):
            continue
        lowest = np.minimum(coords.min(axis=1), 1.0 - coords.sum(axis=1))
        keep = lowest >= limit
        if keep.all():
            continue
        for name in ("omniphysics:vtxIndicesSrc0", "omniphysics:tetIndicesSrc1"):
            attr = child.GetAttribute(name)
            values = attr.Get()
            attr.Set(type(values)([v for v, k in zip(values, keep, strict=True) if k]))
        values = coords_attr.Get()
        coords_attr.Set(type(values)([v for v, k in zip(values, keep, strict=True) if k]))
        dropped += int((~keep).sum())
    return dropped


ELEMENT_FILTER = "OmniPhysicsElementCollisionFilter"
DEFORMABLE_BODY_API = "OmniPhysicsDeformableBodyAPI"


def filter_rigid_bodies(stage: Any, attachment_path: str) -> list[str]:
    """Point each element collision filter of an attachment at the rigid body that owns a collider
    source, not at the collider; returns the retargeted filter paths."""

    from pxr import UsdPhysics

    changed = []
    for child in stage.GetPrimAtPath(attachment_path).GetChildren():
        if child.GetTypeName() != ELEMENT_FILTER:
            continue
        for name in ("omniphysics:src0", "omniphysics:src1"):
            relationship = child.GetRelationship(name)
            targets = relationship.GetTargets() if relationship else []
            source = stage.GetPrimAtPath(targets[0]) if len(targets) == 1 else None
            if source is None or source.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            body = source
            while not body.IsPseudoRoot() and not body.HasAPI(UsdPhysics.RigidBodyAPI):
                if DEFORMABLE_BODY_API in body.GetAppliedSchemas():
                    break
                body = body.GetParent()
            if body.HasAPI(UsdPhysics.RigidBodyAPI):
                relationship.SetTargets([body.GetPath()])
                changed.append(child.GetPath().pathString)
    return changed


ITERATIONS_ATTR = "physxDeformableBody:solverPositionIterationCount"
PAIR_UPDATES_ATTR = "physxDeformableBody:collisionPairUpdateFrequency"


def apply_deformable_solver_iterations(stage: Any, root_path: str = "/") -> dict[str, int]:
    """Re-author each deformable's solver settings on the open stage.

    Isaac Sim 6.0.1 (omni.physx 110.1.13) ignores the iteration count and the self-collision pair
    update frequency authored in a loaded asset file: OmniPVD shows every PxDeformableVolume at the
    default 16 iterations, and a towel authored with 4 pair updates per step crossed its layers at
    64 iterations as with the default 1, while the same values set on the stage after spawning
    reach PhysX. Call after spawning the asset and before ``sim.reset()``; it keeps the authored
    values and returns the iteration count per prim.
    """

    from pxr import Usd

    applied = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
        for name in (ITERATIONS_ATTR, PAIR_UPDATES_ATTR):
            attr = prim.GetAttribute(name)
            if attr and attr.HasAuthoredValue():
                value = int(attr.Get())
                attr.Set(value)
                if name == ITERATIONS_ATTR:
                    applied[prim.GetPath().pathString] = value
    return applied
