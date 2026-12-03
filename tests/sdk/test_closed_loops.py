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

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom

import sdk._core._usd_validate as usd_validate
from sdk import (
    ArticulatedObject,
    ArticulationType,
    BaseMode,
    Box,
    Inertial,
    Mimic,
    MotionLimits,
    Origin,
    TestContext,
    ValidationError,
)
from sdk._core._usd_export import export_object_to_usd
from sdk._core.geometry_qc import compute_part_world_transforms, generate_pose_samples
from sdk._core.loop_closure import loop_dependent_joints

LIMITS = MotionLimits(effort=10.0, velocity=1.0, lower=-1.0, upper=1.0)


def _link(model: ArticulatedObject, name: str):
    part = model.part(name, inertial=Inertial.from_geometry(Box((0.02, 0.02, 0.02)), mass=0.1))
    part.visual(Box((0.02, 0.02, 0.02)))
    return part


def _four_bar() -> ArticulatedObject:
    """A crank-rocker in the x-z plane: ground pivots A and D, crank AB, coupler BC, rocker DC."""

    model = ArticulatedObject("four_bar", base_mode=BaseMode.FLOATING)
    base, crank, coupler, rocker = (_link(model, n) for n in ("base", "crank", "coupler", "rocker"))
    a, b, c, d = (0.0, 0, 0.1), (0.0, 0, 0.18), (0.16, 0, 0.21), (0.2, 0, 0.1)
    y = (0.0, 1.0, 0.0)
    model.articulation(
        "crank", "revolute", base, crank, origin=Origin(xyz=a), axis=y, motion_limits=LIMITS
    )
    model.articulation(
        "coupler",
        "revolute",
        crank,
        coupler,
        origin=Origin(xyz=tuple(np.subtract(b, a))),
        axis=y,
        motion_limits=LIMITS,
    )
    model.articulation(
        "rocker", "revolute", base, rocker, origin=Origin(xyz=d), axis=y, motion_limits=LIMITS
    )
    model.close_loop(
        "closure", "revolute", coupler, rocker, origin=Origin(xyz=tuple(np.subtract(c, b))), axis=y
    )
    return model


def _world(stage: Usd.Stage, body: str, pos: Gf.Vec3f, rot: Gf.Quatf) -> np.ndarray:
    xf = UsdGeom.Xformable(stage.GetPrimAtPath(body)).ComputeLocalToWorldTransform(0)
    frame = Gf.Matrix4d().SetRotate(Gf.Quatd(rot)) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(pos))
    return np.array(frame * xf)


def test_a_loop_joint_closes_the_linkage_outside_the_articulation(tmp_path: Path) -> None:
    result = export_object_to_usd(_four_bar(), tmp_path)
    stage = Usd.Stage.Open(result.usdc_path.as_posix())
    joint = stage.GetPrimAtPath("/Asset/Joints/closure")
    assert joint.GetTypeName() == "PhysicsRevoluteJoint"
    assert joint.GetAttribute("physics:excludeFromArticulation").Get() is True
    assert joint.GetAttribute("physics:collisionEnabled").Get() is False
    assert joint.GetCustomDataByKey("usdcraft:loopClosure") is True
    ends = [
        _world(
            stage,
            str(joint.GetRelationship(f"physics:body{i}").GetTargets()[0]),
            joint.GetAttribute(f"physics:localPos{i}").Get(),
            joint.GetAttribute(f"physics:localRot{i}").Get(),
        )
        for i in (0, 1)
    ]
    # Both sides are the same frame at rest: the pivot C with its axis along y.
    np.testing.assert_allclose(ends[0], ends[1], atol=1e-6)
    np.testing.assert_allclose(ends[0][3, :3], (0.16, 0, 0.21), atol=1e-6)
    np.testing.assert_allclose(ends[0][0, :3], (0, 1, 0), atol=1e-6)
    # Still one articulation, rooted once.
    assert len(usd_validate._resolve_native_articulation_root_bindings(stage)) == 1
    assert any("Loop joints" in note for note in result.notes)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda m: m.close_loop("x", "fixed", "coupler", "rocker"), "REVOLUTE, PRISMATIC"),
        (lambda m: m.close_loop("x", "revolute", "crank", "coupler"), "already joins"),
        (lambda m: m.close_loop("crank", "revolute", "coupler", "base"), "reuses"),
        (lambda m: m.close_loop("x", "revolute", "coupler", "loose"), "not joined through"),
    ],
)
def test_a_loop_joint_must_close_a_loop(change, message) -> None:
    model = _four_bar()
    loose = _link(model, "loose")
    model.articulation("place", ArticulationType.FLOATING, "base", loose)
    change(model)
    with pytest.raises(ValidationError, match=message):
        model.validate(strict=True)


def _coupled(leader_type: str, follower_type: str, multiplier: float, offset: float = 0.0):
    model = ArticulatedObject("coupled", base_mode=BaseMode.FLOATING)
    base, lead, follow = (_link(model, n) for n in ("base", "lead", "follow"))
    bounded = MotionLimits(effort=10.0, velocity=1.0, lower=-30.0, upper=30.0)
    unbounded = MotionLimits(effort=10.0, velocity=1.0)
    for name, kind, child in (("lead", leader_type, lead), ("follow", follower_type, follow)):
        model.articulation(
            name,
            kind,
            base,
            child,
            axis=(0.0, 0.0, 1.0),
            motion_limits=unbounded if kind == "continuous" else bounded,
            mimic=Mimic("lead", multiplier=multiplier, offset=offset) if name == "follow" else None,
        )
    return model


def test_physx_couples_bounded_joints_in_usd_units(tmp_path: Path) -> None:
    # Two gears, the second turning half as fast the other way, 0.1 rad out of phase.
    result = export_object_to_usd(_coupled("revolute", "revolute", -0.5, 0.1), tmp_path / "gear")
    stage = Usd.Stage.Open(result.usdc_path.as_posix())
    follower = stage.GetPrimAtPath("/Asset/Joints/follow")
    assert "PhysxMimicJointAPI:rotX" in usd_validate._authored_schema_tokens(follower)
    assert follower.GetAttribute("physxMimicJoint:rotX:gearing").Get() == pytest.approx(0.5)
    assert follower.GetAttribute("physxMimicJoint:rotX:offset").Get() == pytest.approx(
        -math.degrees(0.1)
    )
    assert [
        str(t) for t in follower.GetRelationship("physxMimicJoint:rotX:referenceJoint").GetTargets()
    ] == ["/Asset/Joints/lead"]

    # A lead screw of 2 mm per turn: the nut's metres per screw degree, in both entries.
    result = export_object_to_usd(
        _coupled("revolute", "prismatic", 0.002 / (2 * math.pi)), tmp_path / "screw"
    )
    stage = Usd.Stage.Open(result.usdc_path.as_posix())
    nut = stage.GetPrimAtPath("/Asset/Joints/follow")
    assert nut.GetAttribute("physxMimicJoint:rotX:gearing").Get() == pytest.approx(-0.002 / 360)
    assert result.newton_usdc_path is not None
    newton = Usd.Stage.Open(result.newton_usdc_path.as_posix())
    coef = newton.GetPrimAtPath("/Asset/Joints/follow").GetAttribute("newton:mimicCoef1").Get()
    assert coef == pytest.approx(0.002 / 360)


def test_a_continuous_mimic_stays_metadata_in_physx(tmp_path: Path) -> None:
    result = export_object_to_usd(_coupled("continuous", "continuous", -0.5), tmp_path)
    stage = Usd.Stage.Open(result.usdc_path.as_posix())
    follower = stage.GetPrimAtPath("/Asset/Joints/follow")
    assert not any(
        t.startswith("PhysxMimicJointAPI") for t in usd_validate._authored_schema_tokens(follower)
    )
    assert follower.GetCustomDataByKey("usdcraft:mimic")["multiplier"] == -0.5


def test_posing_the_driver_moves_the_linkage_closed() -> None:
    model = _four_bar()
    assert loop_dependent_joints(model) == {"coupler", "rocker"}
    ctx = TestContext(model)
    with ctx.pose({"crank": 0.3}):
        crank_tip = ctx.part_world_position("coupler")
        world = compute_part_world_transforms(model, {"crank": 0.3})
    # The crank turned B about A, and the coupler's far pin still meets the rocker's.
    assert crank_tip == pytest.approx((0.08 * math.sin(0.3), 0.0, 0.1 + 0.08 * math.cos(0.3)))
    c_on_coupler = np.asarray(world["coupler"]) @ (0.16, 0, 0.03, 1)
    c_on_rocker = np.asarray(world["rocker"]) @ (-0.04, 0, 0.11, 1)
    np.testing.assert_allclose(c_on_coupler, c_on_rocker, atol=1e-6)
    # The overlap sampler poses the driver only, at values the linkage reaches.
    poses = generate_pose_samples(model, max_samples=16)
    assert all(set(pose) <= {"crank"} for pose in poses)
