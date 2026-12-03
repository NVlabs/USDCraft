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

"""The pick grip in PhysX: free while the asset settles, then a stiff scripted hold and lift.

GPU PhysX cannot move kinematic bodies through tensor views, so the grip is a fixed-base
articulation: three slides and three hinges in series, all driven. During the settle the drives
have no stiffness, the links have no weight and almost no mass, so the grip follows the part
without holding it. At the end of the settle the drives turn stiff at the current pose and the
vertical slide carries the scripted lift. A rigid part hangs on a fixed joint at its frame; a
deformable region on a sphere joined with a PhysX auto attachment, as the exported assets join
parts. A red marker shows the grip in videos.
"""

# mypy: disable-error-code="import-not-found,import-untyped"
from __future__ import annotations

from typing import Any

import numpy as np

from . import protocol
from ._worker_common import grip_offset_z, path_offset

ASSET_ROOT = "/World/Asset"
# Slides X, Y, Z then hinges X, Y, Z; the last link is the one that holds the part.
_CHAIN = (
    ("GripX", "PhysicsPrismaticJoint", "X"),
    ("GripY", "PhysicsPrismaticJoint", "Y"),
    ("GripZ", "PhysicsPrismaticJoint", "Z"),
    ("GripRX", "PhysicsRevoluteJoint", "X"),
    ("GripRY", "PhysicsRevoluteJoint", "Y"),
    ("Grip", "PhysicsRevoluteJoint", "Z"),
)
# The grip's deformable attachment matches the exported FIXED attachments.
GRIP_OVERLAP_M = 0.004
# Once engaged the slides sag this much under the asset's weight; the hinges resist a 0.1 m lever.
GRIP_SAG_M, GRIP_MIN_LOAD_KG, HINGE_LEVER_M = 1e-4, 0.5, 0.1
# A daily action's grip pushes at most this many times the asset's weight (at least the floor),
# plus what its own damping needs at the path's top speed: carried into a bar or the table it
# stalls, as a hand would, instead of driving through it.
GRIP_FORCE_WEIGHTS, GRIP_MIN_FORCE_N, GRIP_TOP_SPEED_M_S = 5.0, 20.0, 0.3
# Whatever the asset is made of, the grip never pushes harder than lifting this many times the
# object's GT mass takes (never under the floor), so an asset authored far heavier than the object
# stays on the table (one cap for rigid and deformable assets alike).
GRIP_CAPACITY_REFERENCES = protocol.RESPONSE["mass_max_share"]
# Before engaging, every grip link is this light, so it barely loads the settling asset.
FREE_LINK_KG, FREE_LINK_INERTIA = 1e-3, 1e-7
MARKER_RADIUS_M = 0.008


def _red(stage: Any) -> Any:
    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, "/World/GripLook")
    shader = UsdShade.Shader.Define(stage, "/World/GripLook/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.85, 0.08, 0.08))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.35, 0.0, 0.0))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


class PhysxGrip:
    def __init__(self, stage: Any, spec: dict[str, Any], name: str = "Grip") -> None:
        """Author the grip before ``sim.reset()``. ``name`` prefixes its prims: stretch drives a
        second one ("Anchor") at the other end, each held by one hand."""
        from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        self.spec, self.probe, self.stage = spec, spec["probe"], stage
        self.base, self.grip_path = f"/World/{name}Base", f"/World/{name}"
        self.attachment, self.hold = f"/World/{name}Attachment", f"/World/{name}Hold"
        self.held_off: list[str] = []
        # A daily action (actions.py) moves the grip along a path and lets go at release_s.
        self.action = spec.get("action") or {}
        grip = spec["grip"]
        prefix = spec["inventory"]["default_prim"]
        self.target = ASSET_ROOT + grip["part"].removeprefix(prefix)
        if grip["kind"] == "body":
            world = UsdGeom.Xformable(
                stage.GetPrimAtPath(self.target)
            ).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            transform = Gf.Transform(world)
            rotation = transform.GetRotation().GetQuat()
            self.offset = np.asarray(grip.get("local_offset_m", (0.0, 0.0, 0.0)), dtype=float)
            # The grip point: the part's bounds centre (launcher), moved into the world.
            position = np.array(world.Transform(Gf.Vec3d(*self.offset)), dtype=float)
        else:
            position = np.array(grip["center_m"], dtype=float)
            rotation = Gf.Quatd(1.0)
        self.start = position
        self.quat_xyzw = np.array([*rotation.GetImaginary(), rotation.GetReal()], dtype=float)

        def body(path: str, orient: Any | None = None) -> Any:
            xform = UsdGeom.Xform.Define(stage, path)
            xform.AddTranslateOp().Set(Gf.Vec3d(*position))
            if orient is not None:
                xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(orient)
            prim = xform.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(prim)
            mass = UsdPhysics.MassAPI.Apply(prim)
            mass.CreateMassAttr(FREE_LINK_KG)
            mass.CreateDiagonalInertiaAttr(
                Gf.Vec3f(FREE_LINK_INERTIA, FREE_LINK_INERTIA, FREE_LINK_INERTIA)
            )
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)
            return prim

        base = body(self.base)
        UsdPhysics.ArticulationRootAPI.Apply(base)
        anchor = UsdPhysics.FixedJoint.Define(stage, self.base + "/WorldAnchor")
        anchor.CreateBody1Rel().SetTargets([self.base])
        # With no body0 the first frame is the world: anchor the base where it stands.
        anchor.CreateLocalPos0Attr(Gf.Vec3f(*position))
        parent = self.base
        for link, joint_type, axis in _CHAIN:
            link = name + link.removeprefix("Grip")
            path = f"/World/{link}"
            last = link == name
            body(path, rotation if last else None)
            joint_cls = (
                UsdPhysics.PrismaticJoint
                if joint_type == "PhysicsPrismaticJoint"
                else UsdPhysics.RevoluteJoint
            )
            joint = joint_cls.Define(stage, f"/World/{link}Joint")
            joint.CreateAxisAttr(axis)
            joint.CreateBody0Rel().SetTargets([parent])
            joint.CreateBody1Rel().SetTargets([path])
            if last:
                # Keep the hinge axes in the world frame whatever the held part's rotation.
                joint.CreateLocalRot1Attr(Gf.Quatf(rotation.GetInverse()))
            drive = UsdPhysics.DriveAPI.Apply(
                joint.GetPrim(), "linear" if joint_type == "PhysicsPrismaticJoint" else "angular"
            )
            drive.CreateStiffnessAttr(0.0)
            drive.CreateDampingAttr(0.0)
            drive.CreateTargetPositionAttr(0.0)
            parent = path
        red = _red(stage)
        if grip["kind"] == "body":
            marker = UsdGeom.Sphere.Define(stage, self.grip_path + "/Marker")
            marker.CreateRadiusAttr(MARKER_RADIUS_M)
            UsdShade.MaterialBindingAPI.Apply(marker.GetPrim()).Bind(red)
            joint = UsdPhysics.FixedJoint.Define(stage, self.hold)
            joint.CreateBody0Rel().SetTargets([self.grip_path])
            joint.CreateBody1Rel().SetTargets([self.target])
            joint.CreateLocalPos1Attr(Gf.Vec3f(*self.offset))
            joint.CreateJointEnabledAttr(True)
            # A loop joint: inside the articulation it would merge the grip with the asset's own
            # articulation and change its degrees of freedom.
            joint.CreateExcludeFromArticulationAttr(True)
            self.mechanism = "fixed joint to the part"
            return
        if grip.get("line_axis"):
            # A line grip (a cloth's middle line over a bar): a capsule along the line.
            sphere = UsdGeom.Capsule.Define(stage, self.grip_path + "/Marker")
            sphere.CreateAxisAttr(str(grip["line_axis"]))
            sphere.CreateHeightAttr(2 * float(grip["half_length_m"]))
        else:
            sphere = UsdGeom.Sphere.Define(stage, self.grip_path + "/Marker")
        sphere.CreateRadiusAttr(float(grip["radius_m"]))
        UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(red)
        # The sphere only marks the attached region: it must not touch anything.
        UsdPhysics.CollisionAPI.Apply(sphere.GetPrim()).CreateCollisionEnabledAttr(False)
        scope = UsdGeom.Scope.Define(stage, self.attachment).GetPrim()
        scope.AddAppliedSchema("PhysxAutoDeformableAttachmentAPI")
        ns = "physxAutoDeformableAttachment:"
        scope.CreateRelationship(ns + "attachable0").SetTargets([self.target])
        scope.CreateRelationship(ns + "attachable1").SetTargets([self.grip_path])
        scope.CreateAttribute(ns + "deformableVertexOverlapOffset", Sdf.ValueTypeNames.Float).Set(
            GRIP_OVERLAP_M
        )
        for key, value in (
            ("enableDeformableVertexAttachments", True),
            ("enableRigidSurfaceAttachments", False),
            ("enableCollisionFiltering", True),
        ):
            scope.CreateAttribute(ns + key, Sdf.ValueTypeNames.Bool).Set(value)
        self.mechanism = f"sphere joined by a PhysX auto attachment (overlap {GRIP_OVERLAP_M} m)"

    def _attachments(self, enabled: bool) -> list[str]:
        """Switch the grip's generated deformable attachments on or off; their paths."""
        from pxr import Usd

        changed = []
        for prim in Usd.PrimRange(self.stage.GetPrimAtPath(self.attachment)):
            attribute = prim.GetAttribute("omniphysics:attachmentEnabled")
            if attribute:
                attribute.Set(enabled)
                changed.append(str(prim.GetPath()))
        return changed

    def hold_off(self) -> None:
        """After the attachment is set up and before ``sim.reset()``: a deformable region is not
        attached while the asset settles (a cloth pinned to the free 1 g chain diverged)."""
        if self.spec["grip"]["kind"] != "body":
            self.held_off = self._attachments(False)

    def attach(
        self,
        sim_view: Any,
        body_names: list[str],
        body_mass: np.ndarray,
        deformable_kg: float = 0.0,
    ) -> None:
        """Create the view after ``sim.reset()`` and size the engaged drives to the asset: its
        rigid bodies and ``deformable_kg``, the deformables' authored mass."""
        import warp as wp

        self.wp = wp
        self.view = sim_view.create_articulation_view(self.base)
        self.index = wp.array([0], dtype=wp.int32, device="cuda:0")
        links = list(self.view.link_paths[0])
        if self.grip_path not in links:
            raise RuntimeError(f"Grip articulation links are {links}, without {self.grip_path}")
        self.link = links.index(self.grip_path)
        held = self.spec["grip"]["part"]
        self.asset_kg = float(np.sum(body_mass)) + deformable_kg
        self.load = max(self.asset_kg, GRIP_MIN_LOAD_KG)
        self.held_kg = float(body_mass[body_names.index(held)]) if held in body_names else 0.01
        self.k = self.load * 9.81 / GRIP_SAG_M
        self.d = 2 * float(np.sqrt(self.k * (self.load + self.held_kg)))
        self.settle = float(self.probe["params"].get("settle_s", 0.0))
        # An action that starts in the hand (hang, rod_root_hold) holds from hold_from_s.
        self.hold_from = float(self.action.get("hold_from_s", self.settle))
        self.engaged_q: np.ndarray | None = None
        self.path: list[list[float]] = list(self.action.get("path") or [])
        # A deformable grip: how far the held region has moved since the start (set by the
        # worker), so the grip meets it where the settle left it.
        self.region_shift: Any = None
        # The asset's lowest point now (set by the worker), for a drape's descent.
        self.asset_lowest: Any = None
        # The asset's 99th-percentile node or body speed now (set by the worker), for a release
        # once it is still; when the grip let go.
        self.asset_speed: Any = None
        self.released_at: float | None = None
        self.drape = dict(self.action.get("drape") or {})
        self.released = False
        self.disabled: list[str] = []
        self.engaged_attachments: list[str] = []

    def _set(self, setter: Any, getter: Any, values: np.ndarray) -> None:
        device = str(getter().device)
        setter(
            self.wp.array(values.astype(np.float32), dtype=self.wp.float32, device=device),
            self.wp.array([0], dtype=self.wp.int32, device=device),
        )

    def _engage(self) -> None:
        """Hold the part where the settle left it: stiff drives aimed at the current pose, and
        the grip links take the part's mass so the loop joint between them stays stiff."""
        q = self.view.get_dof_positions().numpy().reshape(1, -1).astype(float)
        if self.spec["grip"]["kind"] != "body":
            # Move the grip to the settled region, then attach it there.
            q[0] = 0.0
            if self.region_shift is not None:
                q[0, :3] = self.region_shift()
            self._set(self.view.set_dof_positions, self.view.get_dof_positions, q)
            self._set(self.view.set_dof_velocities, self.view.get_dof_velocities, 0 * q)
            self._set(self.view.set_dof_position_targets, self.view.get_dof_positions, q)
            self.engaged_attachments = self._attachments(True)
        self.engaged_q = q[0].copy()
        if self.action.get("path") and self.action.get("path_frame") == "world":
            # Waypoints after the first are where the grip goes in the world (offsets from where
            # the launcher placed it at rest): the slides read world offsets from there, so a part
            # that moved during the settle still reaches the bar or the plate.
            path = [list(w) for w in self.action["path"]]
            for w in path[1:]:
                w[1:] = (np.asarray(w[1:]) - self.engaged_q[:3]).tolist()
            self.path = path
        rot_k, rot_d = self.k * HINGE_LEVER_M**2, self.d * HINGE_LEVER_M**2
        if self.action.get("free_rotation"):
            # A handle that turns with its door: the grip carries it along the arc and lets it turn.
            rot_k = rot_d = 0.0
        if self.action:
            force = self.max_force()
            self._set(
                self.view.set_dof_max_forces,
                self.view.get_dof_max_forces,
                np.array([[force] * 3 + [force * HINGE_LEVER_M] * 3]),
            )
        self._set(
            self.view.set_dof_stiffnesses,
            self.view.get_dof_stiffnesses,
            np.array([[self.k] * 3 + [rot_k] * 3]),
        )
        self._set(
            self.view.set_dof_dampings,
            self.view.get_dof_stiffnesses,
            np.array([[self.d] * 3 + [rot_d] * 3]),
        )
        # Every moving grip link takes the held part's mass and a matching inertia: a near-zero
        # link between stiff drives diverged (mug).
        masses = self.view.get_masses().numpy().reshape(1, -1).copy()
        moving = np.arange(masses.shape[1]) != 0
        masses[0, moving] = self.held_kg
        self._set(self.view.set_masses, self.view.get_masses, masses)
        inertia = self.view.get_inertias().numpy().reshape(1, masses.shape[1], 9).copy()
        inertia[0, moving] = np.diag([self.held_kg * 0.05**2] * 3).ravel()
        self._set(self.view.set_inertias, self.view.get_inertias, inertia)

    def max_force(self) -> float:
        weight = max(GRIP_FORCE_WEIGHTS * self.load * 9.81, GRIP_MIN_FORCE_N)
        force = weight + self.d * GRIP_TOP_SPEED_M_S
        reference = (self.action.get("gt") or {}).get("reference_mass_kg")
        if reference:
            force = min(force, max(GRIP_CAPACITY_REFERENCES * reference * 9.81, GRIP_MIN_FORCE_N))
        return force

    def _release(self) -> None:
        """Let go. A rigid part: its hold joint is switched off and the grip stays where it is. A
        deformable region: its attachment to the grip is disabled (a cloth that kept dragging the
        free grip chain diverged), and the drives go slack and the links light again."""
        if self.spec["grip"]["kind"] == "body":
            self.stage.GetPrimAtPath(self.hold).GetAttribute("physics:jointEnabled").Set(False)
            self.released = True
            return
        self.disabled = self._attachments(False)
        zero = np.zeros((1, 6))
        self._set(self.view.set_dof_stiffnesses, self.view.get_dof_stiffnesses, zero)
        self._set(self.view.set_dof_dampings, self.view.get_dof_stiffnesses, zero)
        masses = self.view.get_masses().numpy().reshape(1, -1).copy()
        moving = np.arange(masses.shape[1]) != 0
        masses[0, moving] = FREE_LINK_KG
        self._set(self.view.set_masses, self.view.get_masses, masses)
        inertia = self.view.get_inertias().numpy().reshape(1, masses.shape[1], 9).copy()
        inertia[0, moving] = np.diag([FREE_LINK_INERTIA] * 3).ravel()
        self._set(self.view.set_inertias, self.view.get_inertias, inertia)
        self.released = True

    def before_step(self, t: float) -> None:
        """Called before each physics step that ends at time ``t``."""
        if self.engaged_q is None and t > self.hold_from:
            self._engage()
        if self.engaged_q is None or self.released:
            return
        still = self.action.get("release_when_still")
        if still and t > float(still["min_s"]) and self.asset_speed is not None:
            # Let go once the asset hangs still (hang), at release_s at the latest.
            if self.asset_speed() < float(still["speed_m_s"]):
                self.released_at = t
                self._release()
                return
        release = self.action.get("release_s")
        if release is not None and t > float(release):
            self.released_at = t
            self._release()
            return
        if self.drape and "hanging_m" not in self.drape:
            self._measure_drape(t)
        targets = self.engaged_q.copy()
        if self.action.get("path"):
            targets[:3] += path_offset(self.path, t)
        else:
            targets[2] += grip_offset_z(self.probe, t)
        if self.action.get("turn_deg"):
            # A turn about one world axis (rod_root_hold): the hinges X, Y, Z carry it, each
            # about its world axis while the others stay at zero.
            targets[3:6] += np.radians(path_offset(self.action["turn_deg"], t))
        # On the views' own device: a liquid run reads back to USD and keeps them on the host.
        self._set(
            self.view.set_dof_position_targets, self.view.get_dof_position_targets, targets[None]
        )

    def _measure_drape(self, t: float) -> None:
        """When the grip reaches the bar's side, measure what hangs from it and lower the far-side
        waypoints by that share of it, no lower than ``lowest_grip_m`` above the table."""
        drape, path = self.drape, self.path
        if self.asset_lowest is None or self.engaged_q is None or t < path[drape["measure_at"]][0]:
            return
        here = self.position()
        # Not more than the asset reaches from the grip: a scarf's end may lie on the floor.
        hanging = min(float(here[2] - self.asset_lowest()), float(drape["hanging_max_m"]))
        before = path[drape["lower"][0] - 1][3]
        # A waypoint's world height: where the grip started plus the engaged slide plus offset.
        floor = float(drape["lowest_grip_m"]) - self.start[2] - self.engaged_q[2]
        lowered = max(before - float(drape["share"]) * hanging, floor)
        for i in drape["lower"]:
            path[i][3] = lowered
        drape["hanging_m"] = hanging

    def position(self) -> np.ndarray:
        links = self.view.get_link_transforms().numpy().reshape(1, -1, 7)[0]
        return links[self.link, :3].astype(float)

    def report(self) -> dict[str, Any]:
        return {
            **self.spec["grip"],
            "start_m": self.start.tolist(),
            "settle_s": self.settle,
            "held_kg": self.held_kg,
            "asset_kg": self.asset_kg,
            "release_s": self.action.get("release_s"),
            "released_at_s": self.released_at,
            "max_force_n": self.max_force() if self.action else None,
            "free_rotation": bool(self.action.get("free_rotation")),
            "drive_stiffness_n_m": self.k,
            "drive_damping_n_s_m": self.d,
            "mechanism": "6-axis driven chain, free (no stiffness, no weight) during the settle, "
            f"then stiff at the settled pose (sag {GRIP_SAG_M:g} m under the asset's weight); "
            + self.mechanism,
        }
