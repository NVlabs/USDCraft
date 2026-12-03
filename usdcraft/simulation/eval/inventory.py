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

"""Classify any flattened physics USD by its schemas, so every method's asset is read alike.

Only applied schemas, prim types and standard attributes are read; USDCraft metadata is not.
Both the PhysX/Omni spellings that Isaac Sim 6 loads and the OpenUSD standard deformable
spellings are recognized. Plain usd-core does not register the PhysX/Omni schemas, so applied
schemas come from the raw ``apiSchemas`` list-op rather than ``GetAppliedSchemas``.
"""

# mypy: disable-error-code="import-not-found,import-untyped"
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import protocol

# Deformable body roots and their simulation-type markers, PhysX/Omni and standard spellings.
_DEFORMABLE_BODY = ("OmniPhysicsDeformableBodyAPI", "PhysicsDeformableBodyAPI")
_SURFACE_SIM = ("OmniPhysicsSurfaceDeformableSimAPI", "PhysicsSurfaceDeformableSimAPI")
_VOLUME_SIM = ("OmniPhysicsVolumeDeformableSimAPI", "PhysicsVolumeDeformableSimAPI")
_PHYSX_SURFACE = "PhysxSurfaceDeformableBodyAPI"
_PHYSX_VOLUME = ("PhysxAutoDeformableBodyAPI", "PhysxBaseDeformableBodyAPI")
_ATTACHMENT_API = ("PhysxAutoDeformableAttachmentAPI",)


def _attachment_type(type_name: str) -> bool:
    """OpenUSD ``PhysicsAttachment`` or any Omni attachment type (``OmniPhysicsAttachment``,
    ``OmniPhysicsVtxXformAttachment``, ``OmniPhysicsTriTriAttachment``, ...)."""
    return type_name == "PhysicsAttachment" or (
        type_name.startswith("OmniPhysics") and type_name.endswith("Attachment")
    )


_SDF_API = "PhysxSDFMeshCollisionAPI"
# Liquid particle sets: a PhysX particle set, or Newton's MPM points (which also carry the
# canonical PhysicsDeformableBodyAPI, so they are kept out of the deformables).
_PARTICLE_SET = ("PhysxParticleSetAPI", "NewtonPointsDeformableSimAPI")
# Rod heuristic: at least four bodies (three joints) chained in a path by bending joints, that is spherical
# joints, or generic (D6) or revolute joints with an angular spring drive. Capsule or mesh links
# both count. The path shape and length keep a box with sprung flaps, or a slot housing with two
# sprung clips, out.
ROD_MIN_SEGMENTS = 4
# Sample bounds per body: enough for penetration and lowest-point checks, small enough to save
# with every trajectory.
MAX_POINTS_PER_BODY = 2000


def applied_schemas(prim: Any) -> list[str]:
    listop = prim.GetMetadata("apiSchemas")
    return [str(s) for s in listop.GetAddedOrExplicitItems()] if listop else []


@dataclass
class Joint:
    path: str
    type: str
    body0: str | None
    body1: str | None
    local_pos0: list[float]
    local_pos1: list[float]
    excluded_from_articulation: bool
    bending: bool
    # {"leader": joint path or name, "multiplier": float, "offset": float, "source": str} when
    # the joint follows another (standard PhysX or Newton mimic schema, or USDCraft metadata).
    mimic: dict[str, Any] | None = None
    # USDCraft's joint metadata: whether add_rod made it a rod's bending joint; None when the
    # joint carries no USDCraft metadata (a converted asset).
    rod_marked: bool | None = None
    # The Author's pose-hold intent (``meta["gravity_hold"]``): True when the joint must stay
    # where it is released, False when gravity may move it; None when undeclared.
    gravity_hold: bool | None = None


@dataclass
class Deformable:
    path: str
    kind: str  # protocol.SURFACE or protocol.VOLUME
    rest_points_source: str
    tetrahedra_authored: int
    auto_cooked: bool


@dataclass
class Inventory:
    """Schema-derived description of one asset; JSON-serializable through ``to_json``."""

    path: str
    default_prim: str
    meters_per_unit: float
    rigid_bodies: list[str] = field(default_factory=list)
    articulation_roots: list[str] = field(default_factory=list)
    free_bodies: list[str] = field(default_factory=list)
    joints: list[Joint] = field(default_factory=list)
    deformables: list[Deformable] = field(default_factory=list)
    attachments: list[str] = field(default_factory=list)
    # (attachable0, attachable1) of each attachment, as the asset names them.
    attachment_pairs: list[list[str]] = field(default_factory=list)
    rod_chains: list[list[str]] = field(default_factory=list)
    # Per rod chain: (root end, tip end); the root is the end nearest the articulation root.
    rod_ends: list[list[str]] = field(default_factory=list)
    compliant_materials: list[str] = field(default_factory=list)
    sdf_colliders: list[str] = field(default_factory=list)
    collider_count: int = 0
    lowest_point_z_m: float | None = None
    types: list[str] = field(default_factory=list)
    # Bodies and deformables that no joint or attachment connects, as separate pieces (a pair of
    # socks); empty for an asset of one piece.
    components: list[list[str]] = field(default_factory=list)
    # Rigid bodies a scene fixes in place so the asset hangs as authored (a curtain rod), from
    # the asset's ``usdcraft:mounts`` or the runner's --mount.
    mounts: list[str] = field(default_factory=list)
    # Liquids: each particle set ({"particles", "container", "spacing_m", "count"}), see _liquids.
    liquids: list[dict[str, Any]] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _body_of(prim: Any, bodies: set[str]) -> str | None:
    while prim and prim.GetPath().pathString != "/":
        if prim.GetPath().pathString in bodies:
            return str(prim.GetPath())
        prim = prim.GetParent()
    return None


def _target(prim: Any, name: str) -> str | None:
    rel = prim.GetRelationship(name)
    targets = rel.GetTargets() if rel else []
    return str(targets[0]) if targets else None


def _vec(prim: Any, name: str, scale: float = 1.0) -> list[float]:
    attr = prim.GetAttribute(name)
    value = attr.Get() if attr else None
    return [float(v) * scale for v in value] if value is not None else [0.0, 0.0, 0.0]


def _implicit_points(prim: Any, n: int = 64) -> np.ndarray:
    """Surface samples of an implicit collider in its own frame (axis-aligned bounds corners
    plus a ring), enough for lowest-point and penetration estimates."""
    from pxr import UsdGeom

    t = prim.GetTypeName()
    if t == "Cube":
        s = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
        g = np.array([[x, y, z] for x in (-s, s) for y in (-s, s) for z in (-s, s)])
        return g
    if t == "Sphere":
        r = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get())
        rng = np.random.default_rng(0)
        d = rng.normal(size=(n, 3))
        return r * d / np.linalg.norm(d, axis=1, keepdims=True)
    if t in ("Capsule", "Cylinder"):
        schema = UsdGeom.Capsule(prim) if t == "Capsule" else UsdGeom.Cylinder(prim)
        r = float(schema.GetRadiusAttr().Get())
        h = float(schema.GetHeightAttr().Get()) / 2
        axis = str(schema.GetAxisAttr().Get() or "Z")
        a = np.linspace(0, 2 * np.pi, n // 4, endpoint=False)
        ring = np.stack([r * np.cos(a), r * np.sin(a)], 1)
        caps = [h + r, -h - r] if t == "Capsule" else [h, -h]
        pts = [np.column_stack([ring, np.full(len(ring), z)]) for z in (h, -h)]
        pts.append(np.array([[0.0, 0.0, caps[0]], [0.0, 0.0, caps[1]]]))
        local = np.concatenate(pts)
        order = {"X": [2, 0, 1], "Y": [1, 2, 0], "Z": [0, 1, 2]}[axis]
        return local[:, order]
    return np.zeros((0, 3))


def _prim_points(prim: Any) -> np.ndarray:
    from pxr import UsdGeom

    if prim.IsA(UsdGeom.PointBased):
        pts = UsdGeom.PointBased(prim).GetPointsAttr().Get()
        return np.asarray(pts, dtype=float) if pts is not None else np.zeros((0, 3))
    return _implicit_points(prim)


def _transform(points: np.ndarray, matrix: Any) -> np.ndarray:
    if not len(points):
        return points
    m = np.asarray(matrix, dtype=float)  # USD row-vector convention: p' = p @ M
    return points @ m[:3, :3] + m[3, :3]


def _subsample(points: np.ndarray, limit: int) -> np.ndarray:
    if len(points) <= limit:
        return points
    index = np.linspace(0, len(points) - 1, limit).round().astype(int)
    return points[index]


def body_frame(cache: Any, prim: Any) -> Any:
    """A body's world frame in stage units as the engine simulates it: rotation and
    translation only. Scale on the body or its ancestors belongs to its collider geometry."""
    matrix = cache.GetLocalToWorldTransform(prim)
    return matrix.RemoveScaleShear()


def body_points(stage: Any, inventory: Inventory) -> dict[str, np.ndarray]:
    """Collider sample points of each rigid body, in that body's frame (meters).

    Bodies without colliders get no entry. Points are shared by every backend so geometric
    observations (lowest point, ground penetration) use the same samples.
    """
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    bodies = set(inventory.rigid_bodies)
    scale = inventory.meters_per_unit
    collected: dict[str, list[np.ndarray]] = {}
    for prim in stage.Traverse():
        if "PhysicsCollisionAPI" not in applied_schemas(prim):
            continue
        body = _body_of(prim, bodies)
        if body is None:
            continue
        world = _transform(_prim_points(prim), cache.GetLocalToWorldTransform(prim))
        frame = body_frame(cache, stage.GetPrimAtPath(body))
        collected.setdefault(body, []).append(_transform(world, frame.GetInverse()) * scale)
    return {
        body: _subsample(np.concatenate(chunks), MAX_POINTS_PER_BODY)
        for body, chunks in collected.items()
        if sum(len(c) for c in chunks)
    }


def visual_triangles(stage: Any, inventory: Inventory) -> np.ndarray:
    """Every rendered (non-collider, non-guide) mesh triangle of the asset, world frame (meters),
    shape (N, 3, 3): the shape a person sees, for geometric fits."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    triangles = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or "PhysicsCollisionAPI" in applied_schemas(prim):
            continue
        if UsdGeom.Imageable(prim).ComputePurpose() == UsdGeom.Tokens.guide:
            continue
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        if points is None or counts is None or indices is None:
            continue
        world = _transform(np.asarray(points, dtype=float), cache.GetLocalToWorldTransform(prim))
        world = world * inventory.meters_per_unit
        start = 0
        for count in counts:
            face = indices[start : start + count]
            for k in range(1, count - 1):
                triangles.append(world[[face[0], face[k], face[k + 1]]])
            start += count
    return np.asarray(triangles) if triangles else np.zeros((0, 3, 3))


def deformable_rest_points(
    stage: Any, deformable: Deformable, meters_per_unit: float
) -> np.ndarray:
    """World-frame rest points of a deformable's render/simulation mesh (meters)."""
    from pxr import Usd, UsdGeom

    prim = stage.GetPrimAtPath(deformable.rest_points_source)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    return _transform(_prim_points(prim), cache.GetLocalToWorldTransform(prim)) * meters_per_unit


def _bends(joint: Joint, marked: bool, usdcraft: bool) -> bool:
    """Whether a joint bends a rod. add_rod marks its joints, so in an asset with marked joints
    only those count; a USDCraft asset without them has no add_rod rod, and its hinges with an
    angular spring are a mechanism (a desk lamp's sprung arm), not a rod."""
    if marked:
        return bool(joint.rod_marked)
    if usdcraft and joint.type == "PhysicsRevoluteJoint":
        return False
    return joint.bending


def _rod_chains(inventory: Inventory) -> list[list[str]]:
    edges: dict[str, set[str]] = {}
    marked = any(j.rod_marked for j in inventory.joints)
    usdcraft = any(j.rod_marked is not None for j in inventory.joints)
    for joint in inventory.joints:
        # A loop-closing joint (outside the articulation) leaves a closed rod a path from its
        # start part round to its last segment.
        # A joint that follows another (mimic) belongs to a mechanism, such as a folding fan's
        # ribs chained rib to rib, not to a rod bending under load.
        if (
            _bends(joint, marked, usdcraft)
            and joint.mimic is None
            and joint.body0
            and joint.body1
            and not joint.excluded_from_articulation
        ):
            edges.setdefault(joint.body0, set()).add(joint.body1)
            edges.setdefault(joint.body1, set()).add(joint.body0)
    chains, seen = [], set()
    for start in sorted(edges):
        if start in seen:
            continue
        component, stack = [], [start]
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            component.append(node)
            stack.extend(edges[node] - seen)
        # An open path: no branch, two ends (a ring of bending joints has no root or tip).
        path_like = all(len(edges[node]) <= 2 for node in component) and (
            sum(len(edges[node]) == 1 for node in component) == 2
        )
        if len(component) >= ROD_MIN_SEGMENTS and path_like:
            chains.append(sorted(component))
    return chains


def _rod_ends(inventory: Inventory) -> list[list[str]]:
    """The two path ends of each rod chain, root first: the end the articulation root reaches
    in fewer joints (a cable's first fitting)."""
    edges: dict[str, set[str]] = {}
    for j in inventory.joints:
        if j.body0 and j.body1 and not j.excluded_from_articulation:
            edges.setdefault(j.body0, set()).add(j.body1)
            edges.setdefault(j.body1, set()).add(j.body0)

    def hops(starts: list[str]) -> dict[str, int]:
        seen, frontier = {start: 0 for start in starts}, list(starts)
        while frontier:
            node = frontier.pop(0)
            for nxt in edges.get(node, ()):
                if nxt not in seen:
                    seen[nxt] = seen[node] + 1
                    frontier.append(nxt)
        return seen

    roots = _root_bodies(inventory)
    distance = hops(roots[:1]) if roots else {}
    out = []
    for chain in inventory.rod_chains:
        members = set(chain)
        ends = [b for b in chain if len(edges.get(b, set()) & members) <= 1]
        if len(ends) != 2:
            continue
        ends.sort(key=lambda b: distance.get(b, 10**9))
        out.append(ends)
    return out


def _descendants(prim: Any) -> list[Any]:
    from pxr import Usd

    return list(Usd.PrimRange(prim))


def _root_bodies(inventory: Inventory) -> list[str]:
    """The bodies each articulation starts from: the root itself when it is a body, otherwise
    (``ArticulationRootAPI`` on an ancestor Xform, as UsdPhysics allows) the bodies below it."""
    starts = []
    for root in inventory.articulation_roots:
        if root in inventory.rigid_bodies:
            starts.append(root)
        else:
            starts += [b for b in inventory.rigid_bodies if b.startswith(root.rstrip("/") + "/")]
    return starts


def held_root_links(inventory: dict[str, Any]) -> list[str]:
    """The body to hold for each articulation root whose API sits on an ancestor Xform.

    Isaac Lab's ``fix_root_link`` only holds a root that is itself a rigid body. Below an
    ancestor root the base is the body with the most articulation joints, then one that is never
    a joint's body1, then the first by path. ``inventory`` is ``Inventory.to_json()``."""
    bodies = inventory["rigid_bodies"]
    degree: dict[str, int] = {}
    children: set[str] = set()
    for j in inventory["joints"]:
        if j["excluded_from_articulation"] or not j["body0"] or not j["body1"]:
            continue
        for body in (j["body0"], j["body1"]):
            degree[body] = degree.get(body, 0) + 1
        children.add(j["body1"])
    held = []
    for root in inventory["articulation_roots"]:
        if root in bodies:
            continue
        below = [b for b in bodies if b.startswith(root.rstrip("/") + "/")]
        if below:
            held.append(min(below, key=lambda b: (-degree.get(b, 0), b in children, b)))
    return held


def _articulated_bodies(inventory: Inventory) -> set[str]:
    """Bodies reachable from an articulation root through joints that join the articulation."""
    edges: dict[str, set[str]] = {}
    for j in inventory.joints:
        if j.excluded_from_articulation or not j.body0 or not j.body1:
            continue
        edges.setdefault(j.body0, set()).add(j.body1)
        edges.setdefault(j.body1, set()).add(j.body0)
    reached: set[str] = set()
    stack = _root_bodies(inventory)
    while stack:
        node = stack.pop()
        if node in reached:
            continue
        reached.add(node)
        stack.extend(edges.get(node, set()) - reached)
    return reached


def classify(path: Path) -> Inventory:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise ValueError(f"Cannot open USD {path}")
    default = stage.GetDefaultPrim()
    inventory = Inventory(
        path=str(path),
        default_prim=str(default.GetPath()) if default else "",
        meters_per_unit=float(UsdGeom.GetStageMetersPerUnit(stage)),
    )
    bodies: set[str] = set()
    pending_pairs: list[list[str]] = []
    particle_sets: list[Any] = []
    for prim in stage.Traverse():
        schemas = applied_schemas(prim)
        p = str(prim.GetPath())
        type_name = prim.GetTypeName()
        if "PhysicsRigidBodyAPI" in schemas:
            enabled = prim.GetAttribute("physics:rigidBodyEnabled")
            if not enabled or enabled.Get() is not False:
                bodies.add(p)
        if "PhysicsArticulationRootAPI" in schemas:
            inventory.articulation_roots.append(p)
        if "PhysicsCollisionAPI" in schemas:
            inventory.collider_count += 1
        if _SDF_API in schemas:
            inventory.sdf_colliders.append(p)
        if any(s in schemas for s in _ATTACHMENT_API) or _attachment_type(type_name):
            inventory.attachments.append(p)
            pair = [
                _target(prim, f"physxAutoDeformableAttachment:attachable{i}")
                or _target(prim, f"omniphysics:src{i}")
                or _target(prim, f"physics:body{i}")
                for i in (0, 1)
            ]
            if all(pair):
                pending_pairs.append([str(x) for x in pair])
        if "PhysxMaterialAPI" in schemas:
            stiffness = prim.GetAttribute("physxMaterial:compliantContactStiffness")
            if stiffness and (stiffness.Get() or 0) > 0:
                inventory.compliant_materials.append(p)
        if type_name.startswith("Physics") and type_name.endswith("Joint"):
            excluded = prim.GetAttribute("physics:excludeFromArticulation")
            meta = prim.GetCustomDataByKey("usdcraft")
            inventory.joints.append(
                Joint(
                    path=p,
                    type=type_name,
                    body0=_target(prim, "physics:body0"),
                    body1=_target(prim, "physics:body1"),
                    local_pos0=_vec(prim, "physics:localPos0", inventory.meters_per_unit),
                    local_pos1=_vec(prim, "physics:localPos1", inventory.meters_per_unit),
                    excluded_from_articulation=bool(excluded and excluded.Get()),
                    bending=type_name == "PhysicsSphericalJoint"
                    or (
                        type_name == "PhysicsJoint"
                        and any(x.startswith("PhysicsDriveAPI:rot") for x in schemas)
                    )
                    or (
                        type_name == "PhysicsRevoluteJoint" and "PhysicsDriveAPI:angular" in schemas
                    ),
                    mimic=_mimic(prim, schemas),
                    rod_marked="rodJoint" in meta if isinstance(meta, dict) else None,
                    gravity_hold=meta.get("gravityHold")
                    if isinstance(meta, dict) and isinstance(meta.get("gravityHold"), bool)
                    else None,
                )
            )
        if any(s in schemas for s in _PARTICLE_SET):
            particle_sets.append(prim)
        elif any(s in schemas for s in _DEFORMABLE_BODY):
            inventory.deformables.append(_deformable(prim, schemas))
    inventory.rigid_bodies = sorted(bodies)
    inventory.liquids = _liquids(stage, default, particle_sets, inventory)
    owners = set(bodies) | {d.path for d in inventory.deformables}
    for named in pending_pairs:
        # An end may name a collider or mesh below its body or deformable.
        ends: list[str] = []
        for end in named:
            owner = _body_of(stage.GetPrimAtPath(end), owners)
            ends.append(owner if owner is not None else end)
        inventory.attachment_pairs.append(ends)
    articulated = _articulated_bodies(inventory)
    inventory.free_bodies = [b for b in inventory.rigid_bodies if b not in articulated]
    inventory.rod_chains = _rod_chains(inventory)
    inventory.rod_ends = _rod_ends(inventory)
    inventory.lowest_point_z_m = _lowest_point(stage, inventory)
    inventory.types = sorted(_types(inventory))
    declared = (default.GetCustomDataByKey("usdcraft") or {}).get("mounts") if default else None
    declared = json.loads(declared) if isinstance(declared, str) else declared or []
    for mount in declared:
        owner = _body_of(stage.GetPrimAtPath(str(mount.get("part_prim") or "")), bodies)
        if owner is not None and owner not in inventory.mounts:
            inventory.mounts.append(owner)
    pieces = _components(inventory)
    inventory.components = pieces if len(pieces) > 1 else []
    return inventory


def declared_liquids(default: Any) -> list[dict[str, Any]]:
    """The liquids USDCraft declares on the default prim (``customData["usdcraft"]["liquids"]``,
    or the older top-level ``usdcraft:liquids``), as JSON records; [] when there are none."""
    if not default:
        return []
    data = (default.GetCustomDataByKey("usdcraft") or {}).get("liquids")
    data = data or default.GetCustomDataByKey("usdcraft:liquids")
    data = json.loads(data) if isinstance(data, str) else data
    return [dict(item) for item in data or []]


def _liquids(
    stage: Any, default: Any, particle_sets: list[Any], inventory: Inventory
) -> list[dict[str, Any]]:
    """Each particle set: its path, the rigid body that holds it, its particle spacing (the
    authored ``widths``, which USDCraft sets to the spacing) and count. The container is the one
    the asset declares for it, else the body whose collider bounds hold most of its particles (a
    converted asset)."""
    from pxr import Usd, UsdGeom

    declared = {d.get("particles_prim"): d for d in declared_liquids(default)}
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    boxes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if any(str(p.GetPath()) not in declared for p in particle_sets):
        bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"])
        bodies = set(inventory.rigid_bodies)
        for prim in stage.Traverse():
            if "PhysicsCollisionAPI" not in applied_schemas(prim):
                continue
            body = _body_of(prim, bodies)
            bound = bbox.ComputeWorldBound(prim).ComputeAlignedRange()
            if body is None or bound.IsEmpty():
                continue
            lo, hi = np.array(bound.GetMin()), np.array(bound.GetMax())
            old = boxes.get(body, (lo, hi))
            boxes[body] = (np.minimum(old[0], lo), np.maximum(old[1], hi))
    out = []
    for prim in particle_sets:
        path = str(prim.GetPath())
        points = UsdGeom.Points(prim)
        local = np.asarray(points.GetPointsAttr().Get() or [], dtype=float).reshape(-1, 3)
        world = _transform(local, cache.GetLocalToWorldTransform(prim))
        widths = points.GetWidthsAttr().Get()
        record = declared.get(path, {})
        spacing = float(widths[0]) if widths is not None and len(widths) else None
        spacing = spacing or record.get("particle_spacing_m")
        container = record.get("container_prim")
        if container is None and len(world) and boxes:

            def held(body: str) -> int:
                lo, hi = boxes[body]
                return int(np.all((world >= lo) & (world <= hi), axis=1).sum())

            container = max(sorted(boxes), key=held)
        out.append(
            {
                "particles": path,
                "container": container,
                "spacing_m": None if spacing is None else spacing * inventory.meters_per_unit,
                "count": len(world),
            }
        )
    return out


def _components(inventory: Inventory) -> list[list[str]]:
    """The asset's bodies and deformables grouped into pieces that joints or attachments hold
    together; FLOATING placement edges author neither, so a pair of socks is two pieces."""
    members = list(inventory.rigid_bodies) + [d.path for d in inventory.deformables]
    parent = {m: m for m in members}

    def root(m: str) -> str:
        while parent[m] != m:
            parent[m] = parent[parent[m]]
            m = parent[m]
        return m

    links = [(j.body0, j.body1) for j in inventory.joints] + [
        (a, b) for a, b in inventory.attachment_pairs
    ]
    for a, b in links:
        if a in parent and b in parent:
            parent[root(a)] = root(b)
    groups: dict[str, list[str]] = {}
    for m in members:
        groups.setdefault(root(m), []).append(m)
    return sorted(sorted(g) for g in groups.values())


def _mimic(prim: Any, schemas: list[str]) -> dict[str, Any] | None:
    """How a joint follows another, from whichever spelling the asset uses."""
    for schema in schemas:
        if schema.startswith("PhysxMimicJointAPI:"):
            axis = schema.split(":", 1)[1]
            ns = f"physxMimicJoint:{axis}:"
            leader = _target(prim, ns + "referenceJoint")
            gearing = prim.GetAttribute(ns + "gearing")
            offset = prim.GetAttribute(ns + "offset")
            return {
                "leader": leader,
                # PhysX couples q + gearing * q_ref + offset = 0.
                "multiplier": -float(gearing.Get() or 0.0) if gearing else 0.0,
                "offset": -float(offset.Get() or 0.0) if offset else 0.0,
                "source": "PhysxMimicJointAPI",
            }
    if "NewtonMimicAPI" in schemas:
        return {"leader": _target(prim, "newton:mimicJoint"), "source": "NewtonMimicAPI"}
    data = prim.GetCustomDataByKey("usdcraft:mimic")
    if data:
        return {
            "leader": str(data.get("joint")),
            "multiplier": float(data.get("multiplier", 1.0)),
            "offset": float(data.get("offset", 0.0)),
            "source": "usdcraft:mimic customData (no engine coupling)",
        }
    return None


def _deformable(prim: Any, schemas: list[str]) -> Deformable:
    from pxr import UsdGeom

    kind, sim_prim = None, prim
    for candidate in _descendants(prim):
        s = applied_schemas(candidate)
        if any(x in s for x in _SURFACE_SIM):
            kind, sim_prim = protocol.SURFACE, candidate
            break
        if any(x in s for x in _VOLUME_SIM):
            kind, sim_prim = protocol.VOLUME, candidate
            break
    if kind is None:
        kind = protocol.SURFACE if _PHYSX_SURFACE in schemas else protocol.VOLUME
    tets = 0
    if sim_prim.GetTypeName() == "TetMesh":
        indices = sim_prim.GetAttribute("tetVertexIndices").Get()
        tets = len(indices) if indices is not None else 0
    # A PhysX auto deformable cooks its simulation mesh at load; its rest shape is the render mesh.
    auto = any(s in schemas for s in _PHYSX_VOLUME) and tets == 0
    source = sim_prim
    if not sim_prim.IsA(UsdGeom.PointBased) or (auto and tets == 0):
        meshes = [p for p in _descendants(prim) if p.IsA(UsdGeom.Mesh)]
        source = prim if prim.IsA(UsdGeom.Mesh) else (meshes[0] if meshes else prim)
    return Deformable(
        path=str(prim.GetPath()),
        kind=kind,
        rest_points_source=str(source.GetPath()),
        tetrahedra_authored=tets,
        auto_cooked=auto,
    )


def rest_points_world(stage: Any, inventory: Inventory) -> np.ndarray:
    """Collider samples of every rigid body and rest points of every deformable, in the
    asset's own world frame (meters)."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    chunks = [
        _transform(points / inventory.meters_per_unit, body_frame(cache, stage.GetPrimAtPath(body)))
        * inventory.meters_per_unit
        for body, points in body_points(stage, inventory).items()
    ]
    chunks += [
        deformable_rest_points(stage, d, inventory.meters_per_unit) for d in inventory.deformables
    ]
    chunks = [c for c in chunks if len(c)]
    return np.concatenate(chunks) if chunks else np.zeros((0, 3))


def _rest_offset(stage: Any, deformable: Deformable) -> float:
    """The largest ``physxCollision:restOffset`` on a deformable or its collision prims, in
    stage units (0 when none is authored)."""
    prim = stage.GetPrimAtPath(deformable.path)
    offsets = [
        float(value)
        for p in [prim, *_descendants(prim)]
        if (attr := p.GetAttribute("physxCollision:restOffset"))
        and (value := attr.Get()) is not None
        and np.isfinite(value)
    ]
    return max([0.0, *offsets])


def _lowest_point(stage: Any, inventory: Inventory) -> float | None:
    """Lowest point of the asset's collision surface: rigid collider samples, and each
    deformable's rest nodes less its rest offset. A deformable collides at its rest offset from
    its nodes, so a 12 mm padded belt modelled as a surface at 6 mm with a 6 mm rest offset has
    its underside at 0; set down by its nodes it starts 6 mm into the table, less the clearance."""
    points = rest_points_world(stage, inventory)
    if not len(points):
        return None
    lowest = float(points[:, 2].min())
    for d in inventory.deformables:
        rest = deformable_rest_points(stage, d, inventory.meters_per_unit)
        if len(rest):
            offset = _rest_offset(stage, d) * inventory.meters_per_unit
            lowest = min(lowest, float(rest[:, 2].min()) - offset)
    return lowest


def _types(inventory: Inventory) -> set[str]:
    types = set()
    in_rods = {b for chain in inventory.rod_chains for b in chain}
    articulated_scalar = [
        j
        for j in inventory.joints
        if j.type in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint")
        # A rod's bending joints are not mechanism joints.
        and not (j.bending and j.body0 in in_rods and j.body1 in in_rods)
    ]
    if inventory.articulation_roots and articulated_scalar:
        types.add(protocol.ARTICULATED)
    if inventory.rod_chains:
        types.add(protocol.ROD)
    if inventory.rigid_bodies and not types:
        # Free bodies, or an articulation whose joints are all fixed: a rigid assembly.
        types.add(protocol.RIGID)
    for d in inventory.deformables:
        types.add(d.kind)
    if inventory.attachments:
        types.add(protocol.ATTACHMENT)
    if inventory.compliant_materials:
        types.add(protocol.COMPLIANT)
    if any(liquid["container"] for liquid in inventory.liquids):
        types.add(protocol.LIQUID)
    return types
