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

"""squeeze in PhysX: flat plates press one part of the settled asset and lift off.

Each plate rides a stiff position drive on its own fixed-base articulation (GPU PhysX cannot move
kinematic bodies through views). Its push is read as the drive's spring force along the press
direction, k * (command - plate), positive when pressing.

squeeze plans at the end of the settle from where the asset actually lies: the plate first closes to a
small gap over whatever the part's footprint holds highest (a cap, a handle), then presses by the
probe's share of the part's settled size, with the drive's force capped as a hand stops at a firm
press. A tall part (a bottle, a carton) is pinched from both sides across its thinner horizontal
axis instead, over the middle half of its height, so a cap or collar on top is never pushed.
"""

# mypy: disable-error-code="import-not-found,import-untyped"
from __future__ import annotations

import math
from typing import Any

import numpy as np

PRESS_BASE = "/World/PressBase"
PLATE = "/World/Plate"
PLATE_THICKNESS_M = 0.01
PLATE_KG = 1.0
STIFFNESS_N_M, DAMPING_N_S_M = 1e5, 2e3
# (time s, share of the press depth): settle, press, hold, release, rest.
SCHEDULE = ((0.0, 0.0), (1.0, 0.0), (2.5, 1.0), (3.5, 1.0), (4.5, 0.0), (5.0, 0.0))
# squeeze: after the settle the plates close from where they were authored to the settled asset.
APPROACH_S = 0.25
AXES = {"x": 0, "y": 1, "z": 2}


def yaw_turn(yaw_deg: float) -> np.ndarray:
    """The turn about the vertical by ``yaw_deg``: world row points ``@ yaw_turn`` are in the
    turned frame, frame points ``@ yaw_turn.T`` in the world."""
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _share(t: float) -> float:
    return float(np.interp(t, [s[0] for s in SCHEDULE], [s[1] for s in SCHEDULE]))


class Press:
    def __init__(self, stage: Any, spec: dict[str, Any]) -> None:
        """Author the plates before ``sim.reset()``; ``spec["press"]`` comes from the launcher."""
        press = spec["press"]
        self.spec = press
        self.runtime = bool(press.get("plan_at_settle"))
        self.axis = str(press.get("axis", "z"))
        self.gap = float(press["gap_m"])
        # squeeze caps the push: a hand stops squeezing a rigid cookie at a firm press.
        self.cap = press.get("force_cap_n")
        self.yaw = 0.0
        if self.axis == "z":
            x, y = press["center_xy_m"]
            bottom = float(press["start_bottom_m"])
            sx, sy = press["size_xy_m"]
            # (plate centre, box size, inward sign along the slide axis)
            self.plates = [
                ((x, y, bottom + PLATE_THICKNESS_M / 2), (sx, sy, PLATE_THICKNESS_M), -1)
            ]
        else:
            # A side pinch is planned in its own frame, turned with a perturbed asset.
            self.yaw = float(press.get("frame_yaw_deg", 0.0))
            k = AXES[self.axis]
            low, high = float(press["part_low_m"]), float(press["part_high_m"])
            center = list(press["center_m"])
            size = list(press["size_m"])
            size[k] = PLATE_THICKNESS_M
            first, second = list(center), list(center)
            first[k] = low - self.gap - PLATE_THICKNESS_M / 2
            second[k] = high + self.gap + PLATE_THICKNESS_M / 2
            self.plates = [(tuple(first), tuple(size), 1), (tuple(second), tuple(size), -1)]
        # How far each plate travels inward: the depth (plus the gap) from the rest plan; squeeze
        # replaces both at the end of the settle.
        self.depth = float(press["depth_m"]) + self.gap
        self.approach = np.zeros(len(self.plates))
        self.planned: dict[str, Any] | None = None
        # squeeze's plates may travel far to reach an asset that moved during the settle.
        lower, upper = (-1.0, 1.0) if self.runtime else (-self.depth - 0.05, 0.05)
        self.paths = [
            self._author(stage, "" if i == 0 else str(i), center, size, lower, upper)
            for i, (center, size, _) in enumerate(self.plates)
        ]

    def _author(
        self,
        stage: Any,
        suffix: str,
        center: tuple[float, float, float],
        size: tuple[float, float, float],
        lower: float,
        upper: float,
    ) -> tuple[str, str]:
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

        base_path, plate_path = PRESS_BASE + suffix, PLATE + suffix
        # Base and plate share the pinch frame's turn, so the slide axis turns with them.
        center = tuple(np.asarray(center) @ yaw_turn(self.yaw).T)
        base = UsdGeom.Xform.Define(stage, base_path)
        base.AddTranslateOp().Set(Gf.Vec3d(*center))
        UsdPhysics.RigidBodyAPI.Apply(base.GetPrim())
        UsdPhysics.MassAPI.Apply(base.GetPrim()).CreateMassAttr(1.0)
        UsdPhysics.ArticulationRootAPI.Apply(base.GetPrim())
        anchor = UsdPhysics.FixedJoint.Define(stage, base_path + "/WorldAnchor")
        anchor.CreateBody1Rel().SetTargets([base_path])
        anchor.CreateLocalPos0Attr(Gf.Vec3f(*center))
        plate = UsdGeom.Xform.Define(stage, plate_path)
        plate.AddTranslateOp().Set(Gf.Vec3d(*center))
        if self.yaw:
            turn = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), self.yaw).GetQuat()
            anchor.CreateLocalRot0Attr(Gf.Quatf(turn.GetReal(), Gf.Vec3f(turn.GetImaginary())))
            base.AddRotateZOp().Set(self.yaw)
            plate.AddRotateZOp().Set(self.yaw)
        UsdPhysics.RigidBodyAPI.Apply(plate.GetPrim())
        UsdPhysics.MassAPI.Apply(plate.GetPrim()).CreateMassAttr(PLATE_KG)
        PhysxSchema.PhysxRigidBodyAPI.Apply(plate.GetPrim()).CreateDisableGravityAttr(True)
        box = UsdGeom.Cube.Define(stage, plate_path + "/Box")
        box.CreateSizeAttr(1.0)
        box.AddScaleOp().Set(Gf.Vec3f(*size))
        box.CreateDisplayColorAttr([(0.75, 0.55, 0.2)])
        box.CreateDisplayOpacityAttr([0.6])
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())
        slide = UsdPhysics.PrismaticJoint.Define(stage, f"/World/PressSlide{suffix}")
        slide.CreateAxisAttr(self.axis.upper())
        slide.CreateBody0Rel().SetTargets([base_path])
        slide.CreateBody1Rel().SetTargets([plate_path])
        slide.CreateLowerLimitAttr(lower)
        slide.CreateUpperLimitAttr(upper)
        drive = UsdPhysics.DriveAPI.Apply(slide.GetPrim(), "linear")
        drive.CreateStiffnessAttr(STIFFNESS_N_M)
        drive.CreateDampingAttr(DAMPING_N_S_M)
        drive.CreateTargetPositionAttr(0.0)
        if self.cap:
            drive.CreateMaxForceAttr(float(self.cap))
        return base_path, plate_path

    def attach(self, sim_view: Any) -> None:
        import warp as wp

        self.wp = wp
        self.index = wp.array([0], dtype=wp.int32, device="cuda:0")
        self.views, self.links = [], []
        for base, plate in self.paths:
            view = sim_view.create_articulation_view(base)
            self.views.append(view)
            self.links.append(list(view.link_paths[0]).index(plate))
        self.targets = np.zeros(len(self.views))

    def needs_plan(self, t: float) -> bool:
        return self.runtime and self.planned is None and t > SCHEDULE[1][0]

    def plan(self, part: np.ndarray, asset: np.ndarray) -> None:
        """squeeze at the end of the settle: close each plate to ``gap_m`` from the settled asset and
        press by the probe's share of the part's settled size (world points, (N, 3))."""
        compression = float(self.spec["compression"])
        if self.axis == "z":
            (x, y, z), (sx, sy, _), _ = self.plates[0]
            inside = (np.abs(asset[:, 0] - x) <= sx / 2) & (np.abs(asset[:, 1] - y) <= sy / 2)
            top = None
            if len(part) and inside.any():
                top = float(asset[inside, 2].max())
                self.approach[0] = (z - PLATE_THICKNESS_M / 2) - (top + self.gap)
                self.depth = compression * float(part[:, 2].max() - part[:, 2].min())
            self.planned = {"top_under_plate_m": top}
        else:
            k = AXES[self.axis]
            part = part @ yaw_turn(self.yaw)
            low_band, high_band = self.spec["band_z_m"]
            band = part[(part[:, 2] >= low_band) & (part[:, 2] <= high_band)]
            if len(band):
                low, high = float(band[:, k].min()), float(band[:, k].max())
                self.approach[0] = low - float(self.spec["part_low_m"])
                self.approach[1] = float(self.spec["part_high_m"]) - high
                self.depth = compression * (high - low) / 2
            self.planned = {"band_points": int(len(band))}
        self.planned |= {"approach_m": self.approach.tolist(), "depth_m": self.depth}

    def _inward(self, t: float) -> np.ndarray:
        """Each plate's inward travel from where it was authored at time ``t``."""
        if not self.runtime:
            return np.full(len(self.plates), _share(t) * self.depth)
        settle = SCHEDULE[1][0]
        ramp = float(np.clip((t - settle) / APPROACH_S, 0.0, 1.0))
        return self.approach * ramp + _share(t) * self.depth

    def before_step(self, t: float, dt: float = 0.0) -> None:
        travel = self._inward(t)
        signs = np.array([inward for _, _, inward in self.plates], dtype=float)
        self.targets = signs * travel
        # squeeze also commands the velocity: with a zero velocity target the damping alone would eat
        # the force cap while the plate moves.
        speeds = signs * (self._inward(t + dt) - travel) / dt if self.runtime and dt else None
        for i, view in enumerate(self.views):
            view.set_dof_position_targets(
                self.wp.array([[self.targets[i]]], dtype=self.wp.float32, device="cuda:0"),
                self.index,
            )
            if speeds is not None:
                view.set_dof_velocity_targets(
                    self.wp.array([[speeds[i]]], dtype=self.wp.float32, device="cuda:0"),
                    self.index,
                )

    def position(self) -> np.ndarray:
        view, link = self.views[0], self.links[0]
        links = view.get_link_transforms().numpy().reshape(1, -1, 7)[0]
        return links[link, :3].astype(float)

    def force(self) -> float:
        pushes = []
        for (_, _, inward), view, target in zip(self.plates, self.views, self.targets, strict=True):
            q = float(view.get_dof_positions().numpy().reshape(-1)[0])
            push = STIFFNESS_N_M * (target - q) * inward
            pushes.append(min(push, float(self.cap)) if self.cap else push)
        return float(np.mean(pushes))

    def report(self) -> dict[str, Any]:
        return {
            **self.spec,
            "plate_kg": PLATE_KG,
            "plates": len(self.plates),
            "drive_stiffness_n_m": STIFFNESS_N_M,
            "schedule_s_share": SCHEDULE,
            "force_cap_n": self.cap,
            "mechanism": "plates on position drives; force = k * (command - plate) along the press",
        }
