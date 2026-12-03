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

"""PhysX attachments for FIXED edges that join a dynamic surface or volume to another body.

No native joint can hold a deformable, so the shared layer keeps such an edge as
``usdcraft:attachment`` customData. The PhysX layer adds one Scope per edge with
``PhysxAutoDeformableAttachmentAPI``: PhysX pins the deformable's simulation nodes that lie
inside, or within the overlap offset of, the other body (``ATTACHMENT_OVERLAP`` for a rigid
partner or between two surfaces, ``VOLUME_PAIR_OVERLAP`` between two dynamic volumes,
``SURFACE_ON_VOLUME_HOLDING_DISTANCE`` for a dynamic surface on a dynamic volume) and filters
contact between the two.
PhysX cooks the simulation meshes at load, so the asset carries no node indices: the consumer
computes the pins after opening the stage (``usdcraft.simulation.attachments``). Newton and URDF
receive no attachment.
"""

# mypy: disable-error-code="import-untyped"
from __future__ import annotations

from typing import Any

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdPhysics

from ._usd_common import _apply_api_schema_token

# 4 mm pinned 27 simulation nodes around an 8 mm stem sunk into a 9 cm silicone figure; the
# PhysX default (no offset) pinned 2 and let the figure stretch 17 mm when hung.
ATTACHMENT_OVERLAP = 0.004
# Two dynamic volumes are pinned where their simulation meshes overlap, PhysX's default. A positive
# offset also pins nodes outside the partner to its elements by extrapolation: a 5 mm firm scrub
# pad bonded 1 mm into a sponge was torn apart at load (39 m/s) with 4 mm and 2 mm, and a second
# such sponge on a coarser grid jumped off the table at load with 4 mm and 1 mm; both lifted
# cleanly with 0, as did a layered cushion and a 12 mm scrub sponge, whose glue lines held alike
# at 0 to 4 mm (Isaac Sim PhysX). A volume and a surface do the same: a 0.8 mm silk
# band sewn under a 7 g padded bow at 4 mm drove the whole bow tie across the table from the first
# step (40 m/s by 5 s, non-finite when lifted by its hook), with or without a body-level contact
# filter; at 0 it rested (0.35 m/s peak), and lifting the bow carried the band (Isaac Sim 6.0.1).
VOLUME_PAIR_OVERLAP = 0.0
# A surface node FIXED to a dynamic volume holds under load when it lies inside the volume or at
# most this far from its visual surface; ``attachment_holding_findings`` fails an attachment
# that holds none. Isaac Sim 6.0.1 evaluation: mattress covers drawn 2.0 mm
# and 3.0 mm at their closest off their foam cores were held nowhere and fell through
# the foam, while 18 covers, skins and pads drawn 0.1-1.0 mm off their volumes, with no node
# inside, rested and lifted held.
SURFACE_ON_VOLUME_HOLDING_DISTANCE = 0.0015
# PhysX is given that same distance as a surface-on-volume attachment's overlap offset, so the
# nodes the exporter counts as holding are the nodes PhysX pins. At 0 PhysX pinned only the nodes
# inside the volume: a nori strip drawn 0.22 mm outside a 16-cell rice ball slid off it at rest and
# stretched 20 % when lifted by the strip (37.6 mm from the rice by 5 s), while at 1.5 mm and 4 mm
# it held as a whole (4.0 mm, the rest gap) in lift (Isaac Sim 6.2.0).


def attachment_overlap(*, volume_pair: bool, surface_on_volume: bool = False) -> float:
    """The PhysX vertex overlap offset of an attachment: a dynamic surface on a dynamic volume
    takes ``SURFACE_ON_VOLUME_HOLDING_DISTANCE``, a dynamic volume joined to another volume
    ``VOLUME_PAIR_OVERLAP``, every other pair ``ATTACHMENT_OVERLAP``."""

    if surface_on_volume:
        return SURFACE_ON_VOLUME_HOLDING_DISTANCE
    return VOLUME_PAIR_OVERLAP if volume_pair else ATTACHMENT_OVERLAP


ATTACHMENTS_SCOPE = "Attachments"
ATTACHMENT_API = "PhysxAutoDeformableAttachmentAPI"


def author_attachment_physx(
    stage: Usd.Stage,
    path: Sdf.Path,
    deformable_path: Sdf.Path,
    other_path: Sdf.Path,
    *,
    other_is_rigid: bool,
    volume_pair: bool = False,
    surface_on_volume: bool = False,
) -> None:
    """One auto attachment between a deformable body and a rigid or deformable body."""

    if other_is_rigid:
        # A ring left colliding with the volume it is pinned to inverted elements in every 25 cm
        # drop while omni.physx dropped the attachment's element filter for its convex-decomposition
        # collider (an invalid actor; usdcraft.simulation.attachments now names the rigid body
        # instead); a body-level filter stopped it.
        UsdPhysics.FilteredPairsAPI.Apply(
            stage.OverridePrim(other_path)
        ).CreateFilteredPairsRel().AddTarget(deformable_path)

    UsdGeom.Scope.Define(stage, path.GetParentPath())
    prim = UsdGeom.Scope.Define(stage, path).GetPrim()
    _apply_api_schema_token(prim, ATTACHMENT_API)
    for name, target in (("attachable0", deformable_path), ("attachable1", other_path)):
        prim.CreateRelationship(f"physxAutoDeformableAttachment:{name}", custom=False).SetTargets(
            [target]
        )
    for name, value in (
        ("enableDeformableVertexAttachments", True),
        ("enableRigidSurfaceAttachments", False),
        ("enableCollisionFiltering", True),
    ):
        prim.CreateAttribute(
            f"physxAutoDeformableAttachment:{name}", Sdf.ValueTypeNames.Bool, custom=False
        ).Set(value)
    prim.CreateAttribute(
        "physxAutoDeformableAttachment:deformableVertexOverlapOffset",
        Sdf.ValueTypeNames.Float,
        custom=False,
    ).Set(attachment_overlap(volume_pair=volume_pair, surface_on_volume=surface_on_volume))


def _collision_nodes(stage: Usd.Stage, body: Sdf.Path) -> tuple[np.ndarray, float]:
    """A deformable body's collision-mesh nodes in the world and its PhysX rest offset."""

    cache = UsdGeom.XformCache()
    for prim in Usd.PrimRange(stage.GetPrimAtPath(body)):
        points = prim.GetAttribute("points").Get() if prim.HasAPI(UsdPhysics.CollisionAPI) else None
        if points is not None and len(points):
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float)
            nodes = np.asarray(points, dtype=float) @ matrix[:3, :3] + matrix[3, :3]
            offset = prim.GetAttribute("physxCollision:restOffset").Get()
            return nodes, float(offset or 0.0)
    # A dynamic volume's collision TetMesh is cooked at load and has no points at export; its
    # cooking source mesh stands for its surface. Without it, 18 grapes pinned to one rigid
    # rachis 1.1-4.8 mm apart (rest offsets 2 x 2.5 mm) were never filtered: the bottom berries
    # crushed to 75 % volume with 300-500 inverted tetrahedra on the table (grape bunch, Isaac
    # Sim 6.0.1).
    source, offset = _volume_surface(stage, body)
    if source is not None:
        return _world_points(source, cache), offset
    return np.zeros((0, 3)), 0.0


def filter_linked_deformables(
    stage: Usd.Stage, attachments: list[tuple[Sdf.Path, Sdf.Path, bool]]
) -> list[tuple[str, str]]:
    """Filter contact between two deformables of one assembly (joined through any chain of
    attachments and FIXED joints, such as two fastened to the same rigid fitting) when their rest
    meshes already lie within their summed rest offsets; a pair attached to each other is left to
    its attachment. ``attachments`` lists (deformable, other,
    other_is_rigid). Such a pair is pushed apart by contact while the fitting pulls it together,
    and PhysX turns that fight into net momentum: a belt 4 mm above the coat its buckle is sewn
    to (rest offsets 2 x 4.2 mm) flew the whole trench coat off the table at 85 m/s, and kilt
    straps 2.3 mm above the wool (2 x 3 mm) reached 4e7 m/s when lifted; with a body-level filter
    both rested and lifted below 7 m/s (Isaac Sim 6.0.1). Returns the filtered pairs."""

    from scipy.spatial import cKDTree

    # A fitting may itself be deformable: six tulle layers sewn into one elastic volume waistband,
    # stacked 2-7 mm apart at 2 x 4 mm rest offsets, threw tulle nodes through the 4 cm table
    # plate at 112 m/s from the first step (tutu, Isaac Sim 6.0.1).
    # The fitting may also be reached through other parts of the assembly: five tulip leaves,
    # each pinned to its own soft stem, lay 0.3-1.3 mm against the neighbouring stems and leaves
    # (rest offsets 1.4 + 2.5 mm), the stems tied to one rigid binding; nothing filtered them and
    # the bunch crept across the table at 57 mm/s (Isaac Sim 6.0.1). So every
    # deformable joined to another through any chain of attachments and FIXED joints is grouped.
    deformables = {deformable for deformable, _, _ in attachments}
    deformables |= {other for _, other, rigid in attachments if not rigid}
    parent: dict[Sdf.Path, Sdf.Path] = {}

    def find(path: Sdf.Path) -> Sdf.Path:
        parent.setdefault(path, path)
        while parent[path] != path:
            parent[path] = parent[parent[path]]
            path = parent[path]
        return path

    for deformable, other, _ in attachments:
        parent[find(deformable)] = find(other)
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.FixedJoint):
            joint = UsdPhysics.FixedJoint(prim)
            ends = [*joint.GetBody0Rel().GetTargets(), *joint.GetBody1Rel().GetTargets()]
            if len(ends) == 2:
                parent[find(ends[0])] = find(ends[1])
    by_assembly: dict[Sdf.Path, list[Sdf.Path]] = {}
    for deformable in deformables:
        by_assembly.setdefault(find(deformable), []).append(deformable)
    attached = {(a, b) for a, b, _ in attachments} | {(b, a) for a, b, _ in attachments}
    filtered = []
    for members in by_assembly.values():
        members = sorted(set(members))
        for i, first in enumerate(members):
            for second in members[i + 1 :]:
                if (first, second) in attached or _filtered(stage, first, second):
                    continue
                nodes_a, offset_a = _collision_nodes(stage, first)
                nodes_b, offset_b = _collision_nodes(stage, second)
                if not len(nodes_a) or not len(nodes_b):
                    continue
                distance, _ = cKDTree(nodes_b).query(
                    nodes_a, distance_upper_bound=offset_a + offset_b
                )
                if np.isfinite(distance).any():
                    UsdPhysics.FilteredPairsAPI.Apply(
                        stage.OverridePrim(first)
                    ).CreateFilteredPairsRel().AddTarget(second)
                    filtered.append((str(first), str(second)))
    return filtered


# Pinned nodes closer than this share of the deformable's rest offset to another body are sunk
# into it. A page or cover resting on its text block lies 1.3-1.5 mm from it at a 2.2 mm rest
# offset and must keep that contact; rose leaves sunk into the next stem segment lie at 0 mm.
_SUNK_SHARE = 0.25
# A body welded to the fitting is filtered when pinned nodes lie within this share of the rest
# offset: closer than the contact equilibrium, short of a sheet resting exactly at it.
_WELDED_SHARE = 0.9
# A sheet with more than this share of its nodes, away from its fitting, within
# ``_LYING_CONTACT_OFFSETS`` contact offsets of a body lies on it: filtered for its sunk sewn edge,
# the whole sheet would fall through it.
LYING_SHARE = 0.05
_LYING_CONTACT_OFFSETS = 2.0


def _lies_on(
    stage: Usd.Stage,
    cache: UsdGeom.XformCache,
    mesh: Usd.Prim,
    points: np.ndarray,
    free: np.ndarray,
    geometry: list[Sdf.Path],
) -> bool:
    """Whether more than ``LYING_SHARE`` of a sheet's ``points`` are ``free`` (away from its
    fitting) and lie within ``_LYING_CONTACT_OFFSETS`` of its contact offsets (at least its rest
    offset) of the body ``geometry``."""

    contact = float(mesh.GetAttribute("physxCollision:contactOffset").Get() or 0.0)
    rest = float(mesh.GetAttribute("physxCollision:restOffset").Get() or 0.0)
    reach = max(_LYING_CONTACT_OFFSETS * contact, rest)
    if reach <= 0.0 or not free.any():
        return False
    near = _distance_to_geometry(stage, cache, geometry, points[free], reach) <= reach
    return float(near.sum()) / len(points) > LYING_SHARE


def _lying_finding(deformable: Sdf.Path, body: Sdf.Path) -> str:
    return (
        f"{deformable.name}'s fastened edge is sunk into {body.name}, which it lies on, so their "
        f"contact is kept and the edge starts inside {body.name}: draw the seam clear of "
        f"{body.name} by the sheet's rest offset, or fasten the sheet to {body.name} itself"
    )


def filter_pinned_contacts(
    stage: Usd.Stage,
    attachments: list[tuple[Sdf.Path, Sdf.Path, bool]],
    findings: list[str] | None = None,
) -> list[tuple[str, str]]:
    """Filter contact between a deformable and every rigid body, other than the one it is fastened
    to, that its pinned nodes are sunk into at rest. ``attachments`` lists (deformable, other,
    other_is_rigid). The nodes within ``ATTACHMENT_OVERLAP`` of the fitting cannot move out of a
    neighbouring body of the same assembly, so contact pushes them against the pins forever and
    PhysX turns that fight into net momentum: rose leaves pinned to one stem segment and sunk into
    the next spun the whole rose about its bloom (2 m/s) and rested with this filter (Isaac Sim
    6.0.1). Sunk means closer than ``_SUNK_SHARE`` of the deformable's rest offset to
    the body's collision source geometry, whatever its approximation. A sheet merely resting on a
    body (a book page on its text block, which has a convex hull) keeps the contact. Returns the
    filtered (rigid body, deformable) pairs.

    A rigid body welded to the fitting of a dynamic volume (a FIXED joint chain, such as the
    FLEXIBLE_1D bridle on a punching bag's carrier) cannot move away from the pins either, so it
    is filtered as soon as the pinned nodes lie closer to it than ``_WELDED_SHARE`` of the
    volume's rest offset: a 40 kg stuffed bag pinned to its carrier, with the welded bridle straps
    0.8 mm off its side (rest offset 2.5 mm), ran away at 115 m/s and went non-finite when
    lifted; filtered, it rested at 0.5 m/s and lifted at 0.5 m/s (Isaac Sim 6.0.1).
    A sheet keeps the stricter sunk rule against welded bodies, since a page lies on its text
    block, welded to the spine it is pinned to, closer than its rest offset.
    A dynamic volume has no collision Mesh at export; its cooking source mesh stands for its
    surface nodes.

    A dynamic volume pinned to a rigid fitting is also filtered against every other rigid body
    with a collider point inside its closed rest surface, however far from the pins: the volume
    pushes the body out while the pins hold it. The tail of a door stopper's spring runs through
    its 17 mm rubber cap, pinned to the wire's crimp; the last five rod segments inverted 1.7 %
    of the cap's tetrahedra at rest and failed the lift's mesh check, filtered none (Isaac Sim
    6.0.1).

    A sheet (not a volume) is not filtered against a body it lies on (``_lies_on``), only sunk
    into at its sewn edge: a photo album's sleeve, pinned at its edge to the cover margin and
    touching the case spine there, filtered against the whole case and fell through it in every
    test; with the case kept and the margin filtered its drop passed (Isaac Sim 6.0.1). Such pairs
    are reported in ``findings``."""

    cache = UsdGeom.XformCache()
    bodies = [prim.GetPath() for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    geometry = {body: collision_geometry(stage, body) for body in bodies}
    welded = _weld_groups(stage, bodies)
    filtered = []
    for deformable, fitting, fitting_is_rigid in attachments:
        if not fitting_is_rigid or fitting not in geometry:
            continue
        mesh = next(
            (
                prim
                for prim in Usd.PrimRange(stage.GetPrimAtPath(deformable))
                if prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsA(UsdGeom.Mesh)
            ),
            None,
        )
        volume = mesh is None
        if mesh is None:
            mesh, rest_offset = _volume_surface(stage, deformable)
        else:
            rest_offset = float(mesh.GetAttribute("physxCollision:restOffset").Get() or 0.0)
        if mesh is None:
            continue
        points = _world_points(mesh, cache)
        reach = _SUNK_SHARE * rest_offset
        near = _distance_to_geometry(stage, cache, geometry[fitting], points, ATTACHMENT_OVERLAP)
        free = near > ATTACHMENT_OVERLAP
        pinned = points[~free]
        if not len(pinned):
            continue
        for body in bodies:
            if body == fitting or _filtered(stage, body, deformable):
                continue
            welded_to_fitting = welded.get(body) == welded.get(fitting)
            limit = _WELDED_SHARE * rest_offset if volume and welded_to_fitting else reach
            if (_distance_to_geometry(stage, cache, geometry[body], pinned, limit) < limit).any():
                if not volume and _lies_on(stage, cache, mesh, points, free, geometry[body]):
                    if findings is not None:
                        findings.append(_lying_finding(deformable, body))
                    continue
                UsdPhysics.FilteredPairsAPI.Apply(
                    stage.OverridePrim(body)
                ).CreateFilteredPairsRel().AddTarget(deformable)
                filtered.append((str(body), str(deformable)))
        if volume:
            others = [body for body in bodies if body != fitting]
            filtered += _filter_volume_penetrations(stage, cache, deformable, others)
    return filtered


def _volume_surface(stage: Usd.Stage, deformable: Sdf.Path) -> tuple[Usd.Prim | None, float]:
    """A dynamic volume's cooking source mesh and the rest offset of its collision mesh."""

    body = stage.GetPrimAtPath(deformable)
    relationship = body.GetRelationship("physxDeformableBody:cookingSourceMesh")
    sources = relationship.GetTargets() if relationship else []
    source = stage.GetPrimAtPath(sources[0]) if sources else None
    if source is None or not source.IsA(UsdGeom.Mesh):
        return None, 0.0
    offset = next(
        (
            float(prim.GetAttribute("physxCollision:restOffset").Get() or 0.0)
            for prim in Usd.PrimRange(body)
            if prim.HasAPI(UsdPhysics.CollisionAPI)
            and prim.GetAttribute("physxCollision:restOffset").HasAuthoredValue()
        ),
        0.0,
    )
    return source, offset


def _weld_groups(stage: Usd.Stage, bodies: list[Sdf.Path]) -> dict[Sdf.Path, Sdf.Path]:
    """Each rigid body's representative among the bodies joined to it by FIXED joints."""

    parent = {body: body for body in bodies}

    def find(body: Sdf.Path) -> Sdf.Path:
        while parent[body] != body:
            parent[body] = parent[parent[body]]
            body = parent[body]
        return body

    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.FixedJoint):
            continue
        joint = UsdPhysics.FixedJoint(prim)
        ends = [*joint.GetBody0Rel().GetTargets(), *joint.GetBody1Rel().GetTargets()]
        if len(ends) == 2 and all(end in parent for end in ends):
            parent[find(ends[0])] = find(ends[1])
    return {body: find(body) for body in bodies}


def filter_assembly_sunk_contacts(
    stage: Usd.Stage, attachments: list[tuple[Sdf.Path, Sdf.Path, bool]]
) -> list[tuple[str, str]]:
    """Filter contact between a deformable fastened to another deformable and every rigid body
    fastened to that same deformable whose collision geometry the first one's rest nodes are sunk
    into. ``attachments`` lists (deformable, other, other_is_rigid). filter_pinned_contacts only
    sees deformables pinned to a rigid fitting; a leather shell bonded to foam padding, with the
    padding's rigid wrist insert (and its strap-anchor box) running through the shell, is held by
    the padding while the insert pushes it out, and PhysX turns that fight into net momentum: the
    left boxing glove walked 1.1 m and off the table (27 m/s); with wrist-shell filtered it rested
    at 0.94 m/s peak (Isaac Sim 6.0.1).

    A rigid body buried whole in a hub that is a dynamic volume is filtered as well, however far
    its drawn mesh lies from the deformable: the deformable bonded onto the volume can only reach
    it through the volume, but PhysX collides with the body's convex hulls, which bridge a curved
    core and stand out through the padding. A padded hanger's arched wooden core, 3.4 mm inside
    its satin cover (rest offset 1.5 mm) and buried in its foam, launched the hanger at 9 m/s on
    the table and went non-finite when lifted by its hook; with core-cover filtered it rested at
    2 m/s peak and lifted (Isaac Sim 6.0.1).

    When the first deformable is a dynamic volume, a rigid body fastened to the deformable bonded
    onto it is filtered against the volume as soon as any of its collider points lies inside the
    volume's closed rest surface: the attachment holds the body in place while the volume pushes
    it out. A tablet stand's rigid ledge sewn to the cover and sunk 10 mm into the foam went
    non-finite 1 s into the lift (37 m/s on the table), and an eye mask's cable anchor sewn to the
    cover inside its batting went non-finite 3 s after it was dropped on the table; with ledge-foam and
    anchor-batting filtered they peaked at 0.6 and 1.6 m/s (Isaac Sim 6.0.1). Returns
    the filtered (rigid body, deformable) pairs."""

    cache = UsdGeom.XformCache()
    rigid_on: dict[Sdf.Path, set[Sdf.Path]] = {}
    for deformable, other, other_is_rigid in attachments:
        if other_is_rigid:
            rigid_on.setdefault(deformable, set()).add(other)
    filtered = []
    for first, second, second_is_rigid in attachments:
        if second_is_rigid:
            continue
        for deformable, hub in ((first, second), (second, first)):
            bodies = sorted(rigid_on.get(hub, set()) - rigid_on.get(deformable, set()))
            mesh = next(
                (
                    prim
                    for prim in Usd.PrimRange(stage.GetPrimAtPath(deformable))
                    if prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsA(UsdGeom.Mesh)
                ),
                None,
            )
            if not bodies:
                continue
            if mesh is None:
                filtered += _filter_volume_penetrations(stage, cache, deformable, bodies)
                continue
            points = _world_points(mesh, cache)
            reach = _SUNK_SHARE * float(mesh.GetAttribute("physxCollision:restOffset").Get() or 0.0)
            hub_surface = _volume_surface(stage, hub)[0] if stage.GetPrimAtPath(hub) else None
            hub_shape = None if hub_surface is None else _world_trimesh(hub_surface, cache)
            for body in bodies:
                if _filtered(stage, body, deformable):
                    continue
                geometry = collision_geometry(stage, body)
                sunk = (_distance_to_geometry(stage, cache, geometry, points, reach) <= reach).any()
                if sunk or _buried(stage, cache, geometry, hub_shape):
                    UsdPhysics.FilteredPairsAPI.Apply(
                        stage.OverridePrim(body)
                    ).CreateFilteredPairsRel().AddTarget(deformable)
                    filtered.append((str(body), str(deformable)))
    return filtered


# A dynamic surface node nearer a rigid body than its rest offset starts inside the contact zone:
# PhysX pushes it out from the first step, and pressed (a drop, a squeeze, a drape) it passes into
# the body. A sheet authored exactly at its rest offset (a notebook leaf on its text block) is in
# contact and stays out; the 1 % margin keeps it so through float rounding.
SURFACE_RIGID_GAP_SHARE = 0.99
# The share of a surface's nodes one rigid body may hold in that zone: the eval fails a run (R2)
# when more than 1 % of a surface's nodes are pushed at least 1 mm into a rigid collider for 0.1 s.
# Over 574 compiled assets with dynamic surfaces evaluated, this
# flagged 8 of the 65 that failed R2 against a rigid part (notebook leaves under covers drawn 0.85
# and 0.75 mm off at 0.9 and 1.05 mm rest offsets, a basket liner 1 mm inside its hamper at
# 3.5 mm, presentation-folder leaves, a picture book's page, flags wrapped round a rope) and 2 of
# the 458 that passed (a curtain lying on its rod, a key tab against its split ring).
SURFACE_RIGID_WARN_SHARE = 0.01


def _assemblies(stage: Usd.Stage, attachments: list[tuple[Sdf.Path, Sdf.Path, bool]]) -> Any:
    """A representative per body: bodies joined by any joint or attachment share one (a FLOATING
    edge authors neither, so a loose piece is its own assembly)."""

    parent: dict[Sdf.Path, Sdf.Path] = {}

    def find(path: Sdf.Path) -> Sdf.Path:
        parent.setdefault(path, path)
        while parent[path] != path:
            parent[path] = parent[parent[path]]
            path = parent[path]
        return path

    for first, second, _ in attachments:
        parent[find(first)] = find(second)
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            ends = [*joint.GetBody0Rel().GetTargets(), *joint.GetBody1Rel().GetTargets()]
            if len(ends) == 2:
                parent[find(ends[0])] = find(ends[1])
    return find


# The least PhysX contact offset of a dynamic surface lying on a rigid body. PhysX meets a sheet
# and a rigid body only once the sheet is within the contact offset, checked once per step: a
# paper leaf dropped with its book lands at about 2.2 m/s, 18 mm per 120 Hz step, and at its
# authored 1.65 mm it passed through its thin text block (reporter notebook, sketchbook,
# engineering pad; Isaac Sim 6.0.1). At 20 mm they stayed on it.
SURFACE_IMPACT_CONTACT_OFFSET_M = 0.02
# A surface gets that floor when this share of its nodes lies within it of one rigid body. Book
# leaves, covers and album sleeves lie wholly on their block or case (share 1.0); garments, bags
# and cloths with rigid fittings lie at most 0.23 within 20 mm of any one of them. Applied to every
# surface, the floor raised step time up to fivefold on garments (more self-contact pairs) and
# changed their fold and pick results.
SURFACE_IMPACT_SHARE = 0.5


def raise_impact_contact_offsets(
    stage: Usd.Stage,
    surfaces: dict[str, tuple[Sdf.Path, Sdf.Path]],
    bodies: dict[str, Sdf.Path],
) -> list[str]:
    """Raise to ``SURFACE_IMPACT_CONTACT_OFFSET_M`` the PhysX contact offset of each dynamic
    surface with at least ``SURFACE_IMPACT_SHARE`` of its nodes within that distance of one
    rigid body it is not filtered against, keeping its rest offset. ``surfaces`` maps a surface
    Part to its Part path and simulation mesh, ``bodies`` a rigid Part to its path. Returns the
    raised surfaces."""

    cache = UsdGeom.XformCache()
    reach = SURFACE_IMPACT_CONTACT_OFFSET_M
    raised = []
    for name, (part_path, mesh_path) in surfaces.items():
        mesh = stage.GetPrimAtPath(mesh_path)
        attribute = mesh.GetAttribute("physxCollision:contactOffset")
        if not attribute or float(attribute.Get() or 0.0) >= reach:
            continue
        points = _world_points(mesh, cache)
        if not len(points):
            continue
        low, high = points.min(0) - reach, points.max(0) + reach
        for body_path in bodies.values():
            geometry = collision_geometry(stage, body_path)
            if not geometry or _filtered(stage, body_path, part_path):
                continue
            corners = _collider_points(stage, cache, geometry)
            body_low, body_high = corners.min(0) - reach, corners.max(0) + reach
            if np.any(body_low > high) or np.any(body_high < low):
                continue
            inside = np.all((points >= body_low) & (points <= body_high), axis=1)
            if inside.mean() < SURFACE_IMPACT_SHARE:
                continue
            distance = _distance_to_geometry(stage, cache, geometry, points[inside], reach)
            if (distance <= reach).sum() >= SURFACE_IMPACT_SHARE * len(points):
                attribute.Set(reach)
                raised.append(name)
                break
    return raised


def surface_rigid_gaps(
    stage: Usd.Stage,
    surfaces: dict[str, tuple[Sdf.Path, Sdf.Path]],
    bodies: dict[str, Sdf.Path],
    attachments: list[tuple[Sdf.Path, Sdf.Path, bool]],
) -> list[dict[str, Any]]:
    """Per dynamic surface: its nodes nearer than ``SURFACE_RIGID_GAP_SHARE`` of its rest offset
    to a rigid body of its own assembly that contact is not filtered against, by body.
    ``surfaces`` maps a surface Part to its Part path and simulation mesh, ``bodies`` a rigid Part
    to its path; ``attachments`` lists (deformable, other, other_is_rigid) Part paths. The nodes
    an attachment pins to a body (within ``ATTACHMENT_OVERLAP``) are left out for that body. A
    loose piece on a FLOATING edge (the contents of a bag) is pushed off by contact and moves away,
    so only bodies the surface is joined to through joints and attachments count: a notebook's
    hinged cover drawn 0.75 mm above its 1.05 mm rest-offset leaf pressed it 3.4 % into the text
    block in a drop."""

    cache = UsdGeom.XformCache()
    assembly = _assemblies(stage, attachments)
    attached = {(a, b) for a, b, rigid in attachments if rigid}
    found = []
    for name, (part_path, mesh_path) in surfaces.items():
        mesh = stage.GetPrimAtPath(mesh_path)
        rest_offset = float(mesh.GetAttribute("physxCollision:restOffset").Get() or 0.0)
        if rest_offset <= 0:
            continue
        points = _world_points(mesh, cache)
        reach = SURFACE_RIGID_GAP_SHARE * rest_offset
        low, high = points.min(0) - reach, points.max(0) + reach
        close = np.zeros(len(points), dtype=bool)
        near_bodies: list[dict[str, Any]] = []
        for body, body_path in bodies.items():
            if assembly(body_path) != assembly(part_path) or _filtered(stage, body_path, part_path):
                continue
            geometry = collision_geometry(stage, body_path)
            if not geometry:
                continue
            corners = _collider_points(stage, cache, geometry)
            body_low, body_high = corners.min(0) - reach, corners.max(0) + reach
            if np.any(body_low > high) or np.any(body_high < low):
                continue
            candidates = np.flatnonzero(
                np.all((points >= body_low) & (points <= body_high), axis=1)
            )
            if not len(candidates):
                continue
            pinned = (part_path, body_path) in attached
            bound = max(reach, ATTACHMENT_OVERLAP) if pinned else reach
            distance = _distance_to_geometry(stage, cache, geometry, points[candidates], bound)
            if pinned:
                distance[distance <= ATTACHMENT_OVERLAP] = np.inf
            hit = distance < reach
            if hit.any():
                close[candidates[hit]] = True
                near_bodies.append(
                    {
                        "part": body,
                        "nodes": int(hit.sum()),
                        "min_gap_m": float(distance[hit].min()),
                    }
                )
        found.append(
            {
                "surface": name,
                "rest_offset_m": rest_offset,
                "nodes": int(len(points)),
                "close_nodes": int(close.sum()),
                "close_share": float(close.mean()) if len(points) else 0.0,
                "bodies": sorted(near_bodies, key=lambda item: -item["nodes"]),
            }
        )
    return found


def linked_deformable_findings(stage: Usd.Stage, pairs: list[tuple[str, str]]) -> list[str]:
    """The deformables ``filter_linked_deformables`` filtered: drawn within their summed rest
    offsets, they lose contact with each other and pass through each other when the asset is
    handled (crepe-paper petals 1.32 mm apart at 2 x 0.85 mm, a playard's wall panels
    meeting at its corners, spinach leaves 0.4-0.7 mm apart). Of 53 earlier assets with such a
    pair, 43 % failed cloth-through-cloth, against 17-19 % of the others."""

    from scipy.spatial import cKDTree

    findings = []
    for first, second in pairs:
        nodes_a, offset_a = _collision_nodes(stage, Sdf.Path(first))
        nodes_b, offset_b = _collision_nodes(stage, Sdf.Path(second))
        if not len(nodes_a) or not len(nodes_b):
            continue
        gap = float(cKDTree(nodes_b).query(nodes_a)[0].min())
        least = offset_a + offset_b
        findings.append(
            f"Dynamic parts {Sdf.Path(first).name!r} and {Sdf.Path(second).name!r} start "
            f"{gap * 1000:.2f} mm apart, inside their summed rest offsets ({least * 1000:.2f} mm); "
            "their contact is filtered so they do not push the assembly apart, and they pass "
            "through each other when it is handled. Draw them at least "
            f"{(least + 0.001) * 1000:.1f} mm apart, or make them one surface."
        )
    return findings


def surface_rigid_gap_findings(measured: list[dict[str, Any]]) -> list[str]:
    """A surface with at least ``SURFACE_RIGID_WARN_SHARE`` of its nodes inside the contact zone
    of one rigid body (``surface_rigid_gaps``)."""

    findings = []
    for item in measured:
        nodes = max(item["nodes"], 1)
        bodies = [b for b in item["bodies"] if b["nodes"] / nodes >= SURFACE_RIGID_WARN_SHARE]
        if not bodies:
            continue
        offset = item["rest_offset_m"] * 1000
        shown = ", ".join(
            f"{body['part']!r} ({body['nodes'] / nodes:.1%} of its nodes, "
            f"{body['min_gap_m'] * 1000:.2f} mm at the closest)"
            for body in bodies[:3]
        ) + (f" and {len(bodies) - 3} more" if len(bodies) > 3 else "")
        findings.append(
            f"Surface {item['surface']!r} starts closer than its rest_offset ({offset:.2f} mm) "
            f"to rigid parts it is joined to: {shown}. "
            "PhysX pushes those nodes out from the first step, and when the asset is dropped, "
            "squeezed or draped they pass into the part. Draw the sheet at least rest_offset "
            "off each rigid part it only rests against (a page on its block and under its "
            "cover, a lining inside its frame, a garment under its buttons), lower rest_offset "
            "below the gap, or attach the sheet to the part where the two are really joined."
        )
    return findings


def _filter_volume_penetrations(
    stage: Usd.Stage, cache: UsdGeom.XformCache, volume: Sdf.Path, bodies: list[Sdf.Path]
) -> list[tuple[str, str]]:
    """Filter contact between the dynamic volume ``volume`` and each of ``bodies`` with a
    collider point inside the volume's closed rest surface."""

    surface = _volume_surface(stage, volume)[0] if stage.GetPrimAtPath(volume) else None
    shape = None if surface is None else _world_trimesh(surface, cache)
    if shape is None or not shape.is_watertight:
        return []
    filtered = []
    for body in bodies:
        geometry = collision_geometry(stage, body)
        if _filtered(stage, body, volume) or not geometry:
            continue
        if _contains(shape, _collider_points(stage, cache, geometry)).any():
            UsdPhysics.FilteredPairsAPI.Apply(
                stage.OverridePrim(body)
            ).CreateFilteredPairsRel().AddTarget(volume)
            filtered.append((str(body), str(volume)))
    return filtered


def _buried(
    stage: Usd.Stage, cache: UsdGeom.XformCache, paths: list[Sdf.Path], shape: Any | None
) -> bool:
    """Whether every point of the colliders ``paths`` (an implicit one's bounding corners) lies
    inside the closed mesh ``shape``."""

    if shape is None or not shape.is_watertight or not paths:
        return False
    return bool(_contains(shape, _collider_points(stage, cache, paths)).all())


def _collider_points(
    stage: Usd.Stage, cache: UsdGeom.XformCache, paths: list[Sdf.Path]
) -> np.ndarray:
    """World points of the colliders ``paths``: a mesh's vertices, an implicit one's bounding
    corners."""

    chunks = []
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        if prim.IsA(UsdGeom.Mesh):
            chunks.append(_world_points(prim, cache))
            continue
        low, high = _implicit_range(prim)
        corners = np.array(np.meshgrid(*zip(low, high), indexing="ij")).reshape(3, -1).T
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float)
        chunks.append(corners @ matrix[:3, :3] + matrix[3, :3])
    return np.concatenate(chunks)


def _filtered(stage: Usd.Stage, first: Sdf.Path, second: Sdf.Path) -> bool:
    for a, b in ((first, second), (second, first)):
        relationship = stage.GetPrimAtPath(a).GetRelationship("physics:filteredPairs")
        if relationship and b in relationship.GetTargets():
            return True
    return False


def _distance_to_geometry(
    stage: Usd.Stage,
    cache: UsdGeom.XformCache,
    paths: list[Sdf.Path],
    points: np.ndarray,
    bound: float,
) -> np.ndarray:
    """Distance to the nearest of ``paths``; exact up to ``bound``, above it elsewhere."""
    distance = np.full(len(points), np.inf)
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        measure = _distance_to_mesh if prim.IsA(UsdGeom.Mesh) else _distance_to_implicit
        distance = np.minimum(distance, measure(prim, cache, points, bound))
    return distance


def _world_points(prim: Usd.Prim, cache: UsdGeom.XformCache) -> np.ndarray:
    points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
    matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float)
    return points @ matrix[:3, :3] + matrix[3, :3]


def _distance_to_mesh(
    prim: Usd.Prim, cache: UsdGeom.XformCache, points: np.ndarray, bound: float
) -> np.ndarray:
    """Unsigned distance to a Mesh, zero inside a closed one; exact up to ``bound``."""

    return _distance_to_shape(_world_trimesh(prim, cache), points, bound)


def _distance_to_shape(shape: Any, points: np.ndarray, bound: float) -> np.ndarray:
    """Unsigned distance from each point to ``shape``, zero inside a closed one.

    Every caller only compares the distance with a threshold of at most ``bound``, so it is exact
    wherever it is at most ``bound`` and only known to exceed ``bound`` elsewhere. trimesh's
    ``closest_point`` searches each point's faces in a box reaching its nearest mesh vertex, and
    its ``contains`` casts diagonal rays whose boxes span the mesh: points far from a coarse or
    large partner then test most of its faces, which took 45-123 s per attachment (pacifier,
    plush cactus, shade sail). Here the face box is capped at ``bound`` and the
    inside test casts near-vertical rays, so the work grows with the faces near each point.
    """

    distance = _closest_distance_within(shape, points, bound)
    if shape.is_watertight:
        distance[_contains(shape, points)] = 0.0
    return distance


def _closest_distance_within(shape: Any, points: np.ndarray, bound: float) -> np.ndarray:
    """trimesh.proximity.closest_point's distance with its candidate box capped at ``bound``
    (plus a margin): bit-identical where the distance is at most ``bound``, above ``bound`` or
    infinite elsewhere."""

    from scipy.spatial import cKDTree
    from trimesh.constants import tol

    points = np.asanyarray(points, dtype=np.float64)
    distance = np.full(len(points), np.inf)
    if not len(points) or not len(shape.faces):
        return distance
    reach_cap = float(bound) + _BOUND_MARGIN
    low, high = shape.bounds
    near = np.flatnonzero(
        np.all((points >= low - reach_cap) & (points <= high + reach_cap), axis=1)
    )
    if not len(near):
        return distance
    query = points[near]
    vertices = cKDTree(shape.vertices[shape.referenced_vertices])
    reach = np.minimum(vertices.query(query)[0] + tol.merge, reach_cap)[:, None]
    candidates, counts = shape.triangles_tree.intersection_v(query - reach, query + reach)
    candidates = np.asarray(candidates, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.int64)
    if not counts.any():
        return distance
    triangles = shape.triangles.view(np.ndarray)
    ends = np.cumsum(counts)
    starts = ends - counts
    # Points in blocks of at most _PAIR_BUDGET point-face pairs keep the temporaries bounded.
    block_start = 0
    while block_start < len(query):
        block_end = int(np.searchsorted(ends, starts[block_start] + _PAIR_BUDGET, side="right"))
        block = np.arange(block_start, max(block_end, block_start + 1))
        block = block[counts[block] > 0]
        if len(block):
            ids = candidates[starts[block[0]] : ends[block[-1]]]
            distance[near[block]] = _closest_distance(
                shape, triangles, query[block], ids, counts[block]
            )
        block_start = max(block_end, block_start + 1)
    return distance


# Point-face pairs per block in _closest_distance_within (about 0.3 GB of temporaries).
_PAIR_BUDGET = 1_000_000


def _closest_distance(
    shape: Any, triangles: np.ndarray, query: np.ndarray, candidates: np.ndarray, counts: np.ndarray
) -> np.ndarray:
    """trimesh.proximity.closest_point (trimesh 4.12) after its candidate search, for points
    that each have at least one candidate face: equal candidate sets give equal distances."""

    from trimesh import util
    from trimesh.constants import tol
    from trimesh.triangles import closest_point as closest_on_triangles

    query_point = query[np.repeat(np.arange(len(query)), counts)]
    query_close = closest_on_triangles(triangles[candidates], query_point)
    group = np.cumsum(counts)[:-1]
    vector = query_point - query_close
    squared = util.diagonal_dot(vector, vector)
    best = np.asarray(
        [d.argsort()[:2] if len(d) > 1 else [0, 0] for d in np.array_split(squared, group)],
        dtype=np.int32,
    )
    best[1:] += group.reshape(-1, 1)
    two = squared[best]
    result = two[:, 0]
    tie = (np.ptp(two, axis=1) < tol.merge) & np.all(np.abs(two) > tol.merge, axis=1)
    normals = shape.face_normals[candidates[best][tie]]
    vectors = vector[best[tie]] / two[tie].reshape(-1, 2, 1) ** 0.5
    result[tie] = two[tie, (normals * vectors).sum(axis=2).argmax(axis=1)]
    return result**0.5


# Any face within the bound of a point, or tied with that face within trimesh's merge tolerance,
# is among its candidates.
_BOUND_MARGIN = 1e-6
# Near +Z but not along a grid axis, so a ray's box is a thin column through the mesh and does
# not run along the grid-aligned edges of an SDF mesh.
_RAY_DIRECTION = np.array([0.0123456789, 0.0234567891, 1.0]) / np.linalg.norm(
    [0.0123456789, 0.0234567891, 1.0]
)


def _contains(shape: Any, points: np.ndarray) -> np.ndarray:
    """trimesh's ray-parity inside test with near-vertical rays; points whose forward and
    backward rays disagree are decided by trimesh's own ``contains``."""

    from trimesh import bounds as trimesh_bounds

    points = np.asanyarray(points, dtype=np.float64)
    inside = np.zeros(len(points), dtype=bool)
    in_box = trimesh_bounds.contains(shape.bounds, points)
    if not in_box.any():
        return inside
    query = points[in_box]
    directions = np.tile(_RAY_DIRECTION, (len(query), 1))
    _, ray, _ = shape.ray.intersects_location(
        np.vstack((query, query)), np.vstack((directions, -directions)), multiple_hits=True
    )
    odd = np.bincount(ray, minlength=2 * len(query)).reshape(2, -1) % 2 == 1
    agree = odd[0] == odd[1]
    result = odd[0] & agree
    if not agree.all():
        result[~agree] = shape.contains(query[~agree])
    inside[in_box] = result
    return inside


# Points per inside test. trimesh's own ``contains`` casts a diagonal ray whose bounding box
# covers most of a mesh, and keeps every candidate triangle of every ray until it returns: an air
# spring's rubber bellows (37,248 faces, 864,139 grid samples) had 31,259 candidates per ray and
# took a compile past 40 GB in ``volume_grid_nodes_pinned``. ``_contains`` casts near-vertical rays
# (a thin column of candidates) and is run over chunks, so memory stays bounded.
CONTAINS_CHUNK = 50_000


def _contains_in_chunks(shape: Any, points: np.ndarray) -> np.ndarray:
    """``_contains`` over ``points`` in chunks of ``CONTAINS_CHUNK``."""

    points = np.asanyarray(points, dtype=np.float64)
    out = np.zeros(len(points), dtype=bool)
    for start in range(0, len(points), CONTAINS_CHUNK):
        out[start : start + CONTAINS_CHUNK] = _contains(
            shape, points[start : start + CONTAINS_CHUNK]
        )
    return out


def _world_trimesh(prim: Usd.Prim, cache: UsdGeom.XformCache) -> Any:
    import trimesh

    mesh = UsdGeom.Mesh(prim)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
    faces: list[list[int]] = []
    offset = 0
    for count in counts:  # fan-triangulate polygons
        faces.extend(
            [indices[offset], indices[offset + i], indices[offset + i + 1]]
            for i in range(1, count - 1)
        )
        offset += count
    return trimesh.Trimesh(_world_points(prim, cache), np.asarray(faces), process=False)


def _implicit_range(prim: Usd.Prim) -> tuple[np.ndarray, np.ndarray]:
    """Local bounds of an implicit collider from its own attributes (no authored extent)."""

    if prim.IsA(UsdGeom.Cube):
        half = np.full(3, UsdGeom.Cube(prim).GetSizeAttr().Get() / 2)
        return -half, half
    if prim.IsA(UsdGeom.Sphere):
        half = np.full(3, UsdGeom.Sphere(prim).GetRadiusAttr().Get())
        return -half, half
    shape = UsdGeom.Capsule(prim) if prim.IsA(UsdGeom.Capsule) else UsdGeom.Cylinder(prim)
    radius = float(shape.GetRadiusAttr().Get())
    length = float(shape.GetHeightAttr().Get()) / 2 + (radius if prim.IsA(UsdGeom.Capsule) else 0)
    half = np.full(3, radius)
    half["XYZ".index(shape.GetAxisAttr().Get())] = length
    return -half, half


def _distance_to_implicit(
    prim: Usd.Prim, cache: UsdGeom.XformCache, points: np.ndarray, bound: float
) -> np.ndarray:
    """Distance to the oriented box of an implicit collider (exact for a Cube)."""

    matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float)
    inverse = np.linalg.inv(matrix)
    local = points @ inverse[:3, :3] + inverse[3, :3]
    low, high = _implicit_range(prim)
    nearest = np.clip(local, low, high) @ matrix[:3, :3] + matrix[3, :3]
    return np.linalg.norm(points - nearest, axis=1)


def pinned_vertices(
    stage: Usd.Stage,
    deformable_mesh: Sdf.Path,
    other_geometry: list[Sdf.Path],
    overlap: float = ATTACHMENT_OVERLAP,
) -> np.ndarray:
    """Which deformable mesh vertices lie within the attachment overlap of the other body."""

    cache = UsdGeom.XformCache()
    points = _world_points(stage.GetPrimAtPath(deformable_mesh), cache)
    return np.asarray(
        _distance_to_geometry(stage, cache, other_geometry, points, overlap) <= overlap
    )


def volume_grid_nodes_pinned(
    stage: Usd.Stage,
    volume_mesh: Sdf.Path,
    other_geometry: list[Sdf.Path],
    cell_size: float,
    overlap: float = ATTACHMENT_OVERLAP,
) -> float:
    """About how many of a dynamic volume's simulation-grid nodes a rigid body pins: the volume
    of the body's ``overlap`` shell that lies inside the volume, over one grid cell. The visual
    vertices ``pinned_vertices`` counts lie on the volume's surface only and say nothing of what
    a tab sunk into it holds."""

    cache = UsdGeom.XformCache()
    corners = []
    for path in other_geometry:
        prim = stage.GetPrimAtPath(path)
        if prim.IsA(UsdGeom.Mesh):
            points = _world_points(prim, cache)
            if len(points):
                corners += [points.min(axis=0), points.max(axis=0)]
            continue
        bound = (
            UsdGeom.BBoxCache(
                Usd.TimeCode.Default(),
                [
                    UsdGeom.Tokens.default_,
                    UsdGeom.Tokens.guide,
                    UsdGeom.Tokens.proxy,
                    UsdGeom.Tokens.render,
                ],
            )
            .ComputeWorldBound(prim)
            .ComputeAlignedRange()
        )
        if not bound.IsEmpty():
            corners += [np.array(bound.GetMin()), np.array(bound.GetMax())]
    if not corners:
        return 0.0
    step = cell_size / 4.0
    low = np.min(corners, axis=0) - overlap
    high = np.max(corners, axis=0) + overlap
    if np.prod((high - low) / step) > 2_000_000:
        return float("nan")
    axes = [np.arange(low[i] + step / 2, high[i], step) for i in range(3)]
    samples = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    samples = samples[
        _distance_to_geometry(stage, cache, other_geometry, samples, overlap) <= overlap
    ]
    if not len(samples):
        return 0.0
    body = _world_trimesh(stage.GetPrimAtPath(volume_mesh), cache)
    inside = int(np.count_nonzero(_contains_in_chunks(body, samples)))
    return round(inside * (step / cell_size) ** 3, 2)


# A deformable joined to two or more rigid Parts with at least this share of its nodes pinned has
# too short a free span to bend between them: a 20 x 25 mm lanyard tab with 42 of its 55 nodes
# pinned to a buckle and a ring drove the whole lanyard into a runaway in PhysX, while a shoe upper
# with 30% pinned to its sole and heel counter stays stable.
PINNED_BRIDGE_SHARE = 0.5


def over_pinned_bridges(
    pinned: dict[str, list[tuple[str, np.ndarray]]],
) -> list[dict[str, Any]]:
    """Deformables pinned to two or more rigid Parts over most of their nodes. ``pinned`` maps a
    deformable to (rigid Part, pinned-vertex mask) per attachment."""

    found = []
    for deformable, entries in pinned.items():
        partners = sorted({other for other, _ in entries})
        if len(partners) < 2:
            continue
        union = np.logical_or.reduce([mask for _, mask in entries])
        share = float(np.count_nonzero(union)) / max(len(union), 1)
        if share >= PINNED_BRIDGE_SHARE:
            found.append(
                {
                    "deformable": deformable,
                    "rigid_parts": partners,
                    "pinned_vertices": int(np.count_nonzero(union)),
                    "deformable_vertices": int(len(union)),
                }
            )
    return found


# A deformable attachment between two deformables that holds fewer nodes than this is a point or
# a line, not a bond: a strawberry hung from its calyx by the one node inside the flesh stretched
# the calyx 33-fold (Isaac Sim 6.0.1). A rigid fitting on one or two nodes is not
# reported: of 420 such fittings (rivets, snaps, buttons, zipper pulls) in the evaluation assets,
# 388 were in assets that rested and lifted, light ones with the PhysX inertia
# of ``pin_inertia_floor``.
MIN_HOLDING_VERTICES = 3
# A rigid fitting this many times heavier than the deformable nodes it pins, on fewer than
# MIN_HOLDING_VERTICES of them, tears them out: a shower curtain's 16 g hem ballast pinning one
# 0.09 g node of its PEVA film pulled it 30 mm away in a lift. Light fittings on
# one node hold (a zipper's 55 mg teeth on 48 mg nodes).
HEAVY_FITTING_NODE_MASS_RATIO = 10.0


def attachment_holding_findings(
    attachments: list[dict[str, Any]],
) -> tuple[list[str], list[str]]:
    """(errors, warnings) for ``attachment_metrics`` entries that hold no node, and for
    attachments between two deformables that hold fewer than ``MIN_HOLDING_VERTICES``. An
    attachment holding nothing leaves its deformable free while it still switches off their
    contact (``SURFACE_ON_VOLUME_HOLDING_DISTANCE``)."""

    errors, warnings = [], []
    for item in attachments:
        holding = int(item["holding_vertices"])
        offset = float(item["holding_offset_m"])
        where = "inside" if offset <= 0 else f"within {offset * 1000:g} mm of"
        counted = item["counted_part"]
        other = item["deformable"] if counted == item["other"] else item["other"]
        head = (
            f"Deformable attachment {item['articulation']!r} joining {item['deformable']!r} "
            f"and {item['other']!r}"
        )
        if holding == 0:
            errors.append(
                f"{head} pins nothing: no vertex of {counted!r} lies {where} {other!r}, so "
                "nothing holds them together while the attachment switches off their contact, "
                "and one falls through or off the other. Sink the joined region into the other "
                "body where the real parts are joined (a cover or skin on or into the volume it "
                "wraps, a fitting's stem or tab into the deformable), or "
                "drop the attachment if the parts are not joined."
            )
        elif (
            holding < MIN_HOLDING_VERTICES
            and item["rigid_partner"]
            and item.get("pinned_mass_kg")
            and item.get("fitting_mass_kg", 0.0)
            > HEAVY_FITTING_NODE_MASS_RATIO * item["pinned_mass_kg"]
        ):
            warnings.append(
                f"{head} holds only {holding} vertex(es) of {counted!r}, weighing "
                f"{item['pinned_mass_kg'] * 1000:.2g} g, under the {item['fitting_mass_kg'] * 1000:.2g} g "
                f"{other!r}: the fitting hangs from that point and tears it out when the asset "
                f"moves. Sink the fitting into {counted!r} so it pins at least "
                f"{MIN_HOLDING_VERTICES} vertices (overlap more of the sheet, or refine the mesh "
                "there), or draw a sewn-in weight or trim as texture instead of a rigid Part."
            )
        elif holding < MIN_HOLDING_VERTICES and not item["rigid_partner"]:
            warnings.append(
                f"{head} holds only {holding} vertex(es) of {counted!r} {where} {other!r}: a "
                "joint at a point or a line, not a bond. Whatever hangs from it is carried by "
                "that point alone and tears the mesh around it. Sink the joined region one or "
                f"more volume cells into the volume so it holds at least {MIN_HOLDING_VERTICES} "
                "vertices."
            )
    return errors, warnings


# A rigid Part pinned to a deformable turns about the nodes it pins. PhysX solves each pin
# against the rigid's effective mass at that node, 1 / (1/m + r^2/I), and a fitting whose
# rotational share I / r^2 is far below the node's mass is thrown about it: 55 mg zipper teeth
# (I / r^2 of 2-10 mg) each pinning one 48 mg node of a 12 mm-edge pouch went non-finite on the
# first steps, as did 25 mg watermelon seeds in 0.39 g pulp cells. Raising only their PhysX
# inertia to PIN_INERTIA_RATIO x node mass x r^2 let both rest; raising only the teeth's mass
# ten-fold (inertia kept) did not (Isaac Sim 6.0.1).
PIN_INERTIA_RATIO = 1.0
# A rigid Part that is also jointed to other rigid Parts carries the deformable's load into
# them, and PhysX needs it heavier than the nodes it pins: a 9 mg stem socket (rod end) holding
# a 7 g cherry by 3.4 mg pulp cells went non-finite on the second step and rested at 27 mg; its
# inertia alone did not help (Isaac Sim 6.0.1). Ten times was not enough for a 40 mg
# knot at the end of a wool yarn rod pinning 4 mg nodes of a knitted swatch, the yarn's other end
# tied into a 125 g wound ball: non-finite before the first step at 10 times, rested at 100 times.
# Provisional: two assets bracket it.
CARRIER_NODE_MASS_RATIO = 100.0
# A rigid Part that pins many volume cells must not be far lighter than them all: PhysX pushes it
# with every pin at once. A 0.55 g bamboo skewer through four 7.6 g dough dumplings, pinning 9.5 g
# of their 1.6 mm cells, was thrown off at 64, 128 and 255 solver iterations (it rested at 16,
# where the dough sagged); at 64 it rested at 1.1 g and above, while a raised inertia or rigid-body
# damping did not help. The rigid fittings of 36 other compiled assets pinned at most 5.3 times
# their own mass in cells (a grape stalk, which rested at 64-255), most under one (Isaac Sim 6.0.1).
# The PhysX mass is raised to the pinned cells' mass over this ratio.
PINNED_GRID_MASS_RATIO = 5.0
# A rigid Part that pins volume cells and is jointed to another carries their weight into it, and
# its PhysX mass is raised to at least the pinned cells' mass. A grape bunch's 15 rod-end sockets,
# each pinning 0.81 g of a 4.4 g grape's cells, went non-finite in rest and lift at 0.385 g (100 x one
# cell); they came to rest at 0.77 g and passed rest and lift at their cells' 0.81 g and above, while 16
# iterations, a rest offset of 0.5 mm, a tenfold rachis or hundredfold rod segments did not help.
# Of 62 compiled assets with pinned volumes or carriers, 4 others compiled differently (berry
# sockets raised up to twofold), all still at rest in the rest and lift runs (Isaac Sim 6.0.1).
# Provisional: one asset fails below it.
CARRIER_PINNED_GRID_MASS_RATIO = 1.0


def pin_inertia_floor(node_mass: float, offsets: np.ndarray, inertia: np.ndarray) -> float | None:
    """The isotropic inertia (kg m^2) a rigid Part pinned to a deformable needs at PhysX
    runtime, or None when its own is enough.

    ``node_mass`` is the heaviest node it pins, ``offsets`` the pinned nodes' world offsets from
    its center of mass and ``inertia`` its world inertia tensor. Each pin sees the rotational
    inverse mass [r]^T I^-1 [r]; along a pinned line the long axis's small moment does not count.
    """

    skew = np.zeros((len(offsets), 3, 3))
    skew[:, 0, 1], skew[:, 0, 2], skew[:, 1, 2] = -offsets[:, 2], offsets[:, 1], -offsets[:, 0]
    skew -= skew.transpose(0, 2, 1)
    rotational = np.einsum("nji,jk,nkl->nil", skew, np.linalg.inv(inertia), skew)
    if PIN_INERTIA_RATIO * node_mass * float(np.linalg.eigvalsh(rotational).max()) <= 1.0:
        return None
    lever = float(np.linalg.norm(offsets, axis=1).max())
    # Isotropic, so no principal frame is needed; never below the Part's own largest moment.
    return max(PIN_INERTIA_RATIO * node_mass * lever**2, float(np.linalg.eigvalsh(inertia).max()))


def collider_box(
    stage: Usd.Stage, part_path: Sdf.Path, mass: float
) -> tuple[np.ndarray, np.ndarray]:
    """World center and world inertia tensor of a uniform box over a rigid Part's colliders,
    bounded in the Part's frame: PhysX derives a Part's center of mass and inertia from its
    colliders, not from the Author's inertial proxy."""

    cache = UsdGeom.XformCache()
    body = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(part_path)), dtype=float)
    to_body = np.linalg.inv(body)
    chunks = []
    for path in collision_geometry(stage, part_path):
        prim = stage.GetPrimAtPath(path)
        if prim.IsA(UsdGeom.Mesh):
            points = _world_points(prim, cache)
        else:
            low, high = _implicit_range(prim)
            corners = np.array(np.meshgrid(*zip(low, high), indexing="ij")).reshape(3, -1).T
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float)
            points = corners @ matrix[:3, :3] + matrix[3, :3]
        chunks.append(points @ to_body[:3, :3] + to_body[3, :3])
    local = np.concatenate(chunks)
    low, high = local.min(axis=0), local.max(axis=0)
    size = high - low
    tensor = np.diag(mass / 12.0 * (size[[1, 0, 0]] ** 2 + size[[2, 2, 1]] ** 2))
    rotation = body[:3, :3].T / np.cbrt(np.linalg.det(body[:3, :3]))
    center = (low + high) / 2 @ body[:3, :3] + body[3, :3]
    return center, rotation @ tensor @ rotation.T


def deformable_node_masses(
    stage: Usd.Stage, mesh_path: Sdf.Path, *, area_density: float | None, cell_mass: float | None
) -> np.ndarray:
    """Mass carried by each vertex of a deformable's mesh: a third of each adjacent triangle's
    mass on a surface; one simulation cell's mass on a volume (PhysX pins its voxel nodes)."""

    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(mesh_path))
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    if area_density is None:
        return np.full(len(points), float(cell_mass or 0.0))
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int).reshape(-1, 3)
    corners = points[faces]
    area = 0.5 * np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
    )
    masses = np.zeros(len(points))
    for corner in range(3):
        np.add.at(masses, faces[:, corner], area * area_density / 3.0)
    return masses


def collision_geometry(stage: Usd.Stage, part_path: Sdf.Path) -> list[Sdf.Path]:
    """The collider gprims a rigid Part's attachment pins against."""

    return [
        prim.GetPath()
        for prim in Usd.PrimRange(stage.GetPrimAtPath(part_path))
        if prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsA(UsdGeom.Gprim)
    ]


# A visual-only visual of another Part counts as lying on a deformable when most of its points are
# this close to the deformable's surface and closer to it than to their own Part's colliders.
DECORATION_DISTANCE = 0.003
DECORATION_SHARE = 0.5
_DECORATION_SAMPLES = 2000


def _mesh_points(stage: Usd.Stage, root: Sdf.Path, cache: UsdGeom.XformCache) -> np.ndarray:
    chunks = [
        _world_points(prim, cache)
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root))
        if prim.IsA(UsdGeom.Mesh) and UsdGeom.Mesh(prim).GetPointsAttr().HasValue()
    ]
    return np.concatenate(chunks) if chunks else np.zeros((0, 3))


def decorations_on_deformables(
    stage: Usd.Stage,
    deformables: dict[str, tuple[Sdf.Path, str]],
    decorations: list[tuple[str, str, Sdf.Path, list[Sdf.Path]]],
) -> list[dict[str, Any]]:
    """Visual-only visuals of other Parts that lie on a dynamic surface or volume.

    ``deformables`` maps a Part to its surface mesh and kind; each decoration is (Part, visual
    label, visual path, the Part's collider gprims). Such a visual moves with its own Part, so it
    stays put while the deformable under it bends. A point within reach of its own Part's
    colliders is that Part's surface, which a deformable may rest on (the drawn top page under a
    book's dynamic leaf), so it does not count.
    """

    cache = UsdGeom.XformCache()
    # Each deformable is built once and skipped where a decoration's box cannot reach it: wired
    # earbuds made 404 full distance queries here and spent 65 s.
    shapes = {
        name: _world_trimesh(stage.GetPrimAtPath(mesh_path), cache)
        for name, (mesh_path, _) in deformables.items()
    }
    found = []
    for part, label, path, colliders in decorations:
        points = _mesh_points(stage, path, cache)
        if not len(points):
            continue
        if len(points) > _DECORATION_SAMPLES:
            points = points[np.linspace(0, len(points) - 1, _DECORATION_SAMPLES).astype(int)]
        own = None
        for name, (_, kind) in deformables.items():
            if name == part:
                continue
            shape = shapes[name]
            low, high = shape.bounds
            # Points outside the deformable's box grown by the distance cannot lie on it.
            near = np.flatnonzero(
                np.all(
                    (points >= low - DECORATION_DISTANCE) & (points <= high + DECORATION_DISTANCE),
                    axis=1,
                )
            )
            if len(near) < DECORATION_SHARE * len(points):
                continue
            if own is None:
                own = np.full(len(points), np.inf)
                for collider in colliders:
                    prim = stage.GetPrimAtPath(collider)
                    measure = _distance_to_mesh if prim.IsA(UsdGeom.Mesh) else _distance_to_implicit
                    own = np.minimum(own, measure(prim, cache, points, DECORATION_DISTANCE))
            distance = _distance_to_shape(shape, points[near], DECORATION_DISTANCE)
            on = (distance <= DECORATION_DISTANCE) & (own[near] > DECORATION_DISTANCE)
            share = float(np.count_nonzero(on)) / len(points)
            if share >= DECORATION_SHARE:
                found.append(
                    {
                        "part": part,
                        "visual": label,
                        "deformable": name,
                        "deformable_kind": kind,
                        "share_on_deformable": share,
                        "distance_m": DECORATION_DISTANCE,
                    }
                )
    return found


# Newton (1.8) imports a FIXED deformable attachment from an explicit ``PhysicsAttachment`` of the
# OpenUSD physics proposal: simulation points of the deformable (``type0 = "point"``) held to
# anchors in a rigid body's frame (``type1 = "xform"``, ``coords1``). The exporter picks the same
# nodes PhysX's auto attachment pins at load: those inside, or within the overlap offset of, the
# partner. Newton has no point-to-point lowering yet; a deformable pair is authored with
# ``type1 = "point"`` (``indices1`` the partner node nearest each pinned node) for the consumer.
NEWTON_ATTACHMENTS_SCOPE = "NewtonAttachments"
# Each pinned node is held by a stiff spring [N/m] instead of a hard constraint (unauthored or
# infinite stiffness). Newton 1.8 VBD solves hard particle-body attachments as augmented
# Lagrangian rows that diverged with light rigid parts on fine cloth: a bag shell with 16 g
# buckles and 7 g zipper pulls pinned at 6-33 nodes each went non-finite within 0.3 s at rest
# with hard pins and rested at 1e2-1e4 N/m (Newton 1.8, 5 x 1/600 s substeps). At 1e4 N/m a
# 16 g buckle on 30 nodes sags about half a micrometre.
NEWTON_ATTACHMENT_STIFFNESS = 1.0e4


def newton_simulation_points(stage: Usd.Stage, sim_path: Sdf.Path) -> np.ndarray:
    """World positions of a Newton simulation mesh's points (a surface Mesh or a TetMesh)."""

    prim = stage.GetPrimAtPath(sim_path)
    points = np.asarray(UsdGeom.PointBased(prim).GetPointsAttr().Get(), dtype=float)
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim), dtype=float)
    return points @ matrix[:3, :3] + matrix[3, :3]


def author_attachment_newton(
    stage: Usd.Stage,
    path: Sdf.Path,
    deformable_sim: Sdf.Path,
    other_path: Sdf.Path,
    *,
    other_is_rigid: bool,
    other_sim: Sdf.Path | None = None,
    volume_pair: bool = False,
) -> dict[str, Any]:
    """One explicit ``PhysicsAttachment`` for Newton; returns the pinned node count."""

    cache = UsdGeom.XformCache()
    points = newton_simulation_points(stage, deformable_sim)
    overlap = attachment_overlap(volume_pair=volume_pair)
    prim = stage.DefinePrim(path, "PhysicsAttachment")
    prim.CreateRelationship("physics:src0", custom=False).SetTargets([deformable_sim])
    prim.CreateAttribute("physics:type0", Sdf.ValueTypeNames.Token, custom=False).Set("point")
    prim.CreateAttribute("physics:stiffness", Sdf.ValueTypeNames.Float, custom=False).Set(
        NEWTON_ATTACHMENT_STIFFNESS
    )
    prim.CreateAttribute("physics:damping", Sdf.ValueTypeNames.Float, custom=False).Set(0.0)
    prim.CreateAttribute("physics:attachmentEnabled", Sdf.ValueTypeNames.Bool, custom=False).Set(
        True
    )
    if other_is_rigid:
        geometry = collision_geometry(stage, other_path)
        near = _distance_to_geometry(stage, cache, geometry, points, overlap) <= overlap
        pinned = np.flatnonzero(near)
        to_body = np.asarray(
            cache.GetLocalToWorldTransform(stage.GetPrimAtPath(other_path)).GetInverse(),
            dtype=float,
        )
        anchors = points[pinned] @ to_body[:3, :3] + to_body[3, :3]
        prim.CreateRelationship("physics:src1", custom=False).SetTargets([other_path])
        prim.CreateAttribute("physics:type1", Sdf.ValueTypeNames.Token, custom=False).Set("xform")
        prim.CreateAttribute("physics:coords1", Sdf.ValueTypeNames.Point3fArray, custom=False).Set(
            anchors.astype(np.float32).tolist()
        )
    else:
        assert other_sim is not None
        partner = newton_simulation_points(stage, other_sim)
        inside = _inside_partner(stage, other_sim, points)
        distance, nearest = _nearest_points(partner, points)
        pinned = np.flatnonzero(inside | (distance <= max(overlap, 1e-9)))
        prim.CreateRelationship("physics:src1", custom=False).SetTargets([other_sim])
        prim.CreateAttribute("physics:type1", Sdf.ValueTypeNames.Token, custom=False).Set("point")
        prim.CreateAttribute("physics:indices1", Sdf.ValueTypeNames.IntArray, custom=False).Set(
            nearest[pinned].astype(np.int32).tolist()
        )
    prim.CreateAttribute("physics:indices0", Sdf.ValueTypeNames.IntArray, custom=False).Set(
        pinned.astype(np.int32).tolist()
    )
    return {"attachment": str(path), "pinned_nodes": int(len(pinned))}


def _nearest_points(partner: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from scipy.spatial import cKDTree

    distance, index = cKDTree(partner).query(points)
    return np.asarray(distance), np.asarray(index)


def _inside_partner(stage: Usd.Stage, sim_path: Sdf.Path, points: np.ndarray) -> np.ndarray:
    """Points inside a partner volume's tetrahedra (a partner surface encloses none)."""

    prim = stage.GetPrimAtPath(sim_path)
    if not prim.IsA(UsdGeom.TetMesh):
        return np.zeros(len(points), dtype=bool)
    import trimesh

    from ._volume_tets import boundary_faces

    tets = np.asarray(UsdGeom.TetMesh(prim).GetTetVertexIndicesAttr().Get(), dtype=np.int64)
    shell = trimesh.Trimesh(
        newton_simulation_points(stage, sim_path),
        boundary_faces(tets.reshape(-1, 4)),
        process=False,
    )
    return np.asarray(shell.contains(points), dtype=bool)
