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

import json

import numpy as np
import pytest
from pxr import Usd, UsdPhysics

from sdk import (
    ArticulatedObject,
    ArticulationType,
    BaseMode,
    BodyModel,
    Box,
    CableProperties,
    Inertial,
    Origin,
    RigidBodyProperties,
    ValidationError,
    add_cable,
)
from sdk._core._usd_export import _origin_matrix, export_object_to_usd

CENTERLINE = [(0, 0, 0), (0.03, 0, 0.08), (-0.03, 0, 0.16), (0.02, 0, 0.24), (0, 0, 0.30)]


def properties(**overrides: object) -> CableProperties:
    values: dict[str, object] = dict(
        radius=0.002,
        linear_density=0.03,
        bending_stiffness=6e-4,
        bending_damping_time=0.05,
        segment_count=16,
        joint_armature=1e-6,
        provenance="assumed",
    )
    values.update(overrides)
    return CableProperties(**values)  # type: ignore[arg-type]


def plug(model: ArticulatedObject, name: str):
    shell = Box(size=(0.012, 0.0065, 0.028))
    part = model.part(
        name,
        inertial=Inertial.from_geometry(shell, mass=0.003, origin=Origin(xyz=(0, 0, -0.014))),
        rigid_body=RigidBodyProperties(enabled=True, kinematic=False),
    )
    part.visual(shell, origin=Origin(xyz=(0, 0, -0.014)), name=f"{name}_shell")
    return part


def cable_model(props: CableProperties | None = None, centerline=CENTERLINE):
    model = ArticulatedObject("cable", base_mode=BaseMode.FLOATING)
    cable = add_cable(
        model, "cable", plug(model, "plug_a"), centerline=centerline, props=props or properties()
    )
    model.articulation(
        "plug_b_mount",
        ArticulationType.FIXED,
        parent=cable.tail,
        child=plug(model, "plug_b"),
        origin=Origin(xyz=cable.tail_attachment_origin.xyz, rpy=(np.pi, 0.0, 0.0)),
    )
    return model, cable


def test_properties_reject_invalid_values() -> None:
    with pytest.raises(ValidationError):
        properties(radius=0)
    with pytest.raises(ValidationError):
        properties(segment_count=1)
    with pytest.raises(ValidationError):
        properties(max_bend=2.0)
    with pytest.raises(ValidationError):
        properties(bending_damping_time=float("nan"))


def test_rest_shape_follows_centerline_with_alternating_bend_axes() -> None:
    model, cable = cable_model()
    assert len(cable.parts) == 16 and len(cable.joints) == 16
    assert all(part.body_model == BodyModel.RIGID for part in cable.parts)
    axes = [tuple(joint.axis) for joint in cable.joints]
    assert axes[0::2] == [(1.0, 0.0, 0.0)] * 8 and axes[1::2] == [(0.0, 1.0, 0.0)] * 8
    # Chain the joint origins at q=0: every segment start and the far end lie on the curve.
    pose = np.eye(4)
    starts = []
    for joint in cable.joints:
        pose = pose @ _origin_matrix(joint.origin)
        starts.append(pose[:3, 3].copy())
    end = (pose @ _origin_matrix(cable.tail_attachment_origin))[:3, 3]
    assert np.allclose(starts[0], CENTERLINE[0], atol=1e-9)
    assert np.allclose(end, CENTERLINE[-1], atol=1e-6)
    steps = np.linalg.norm(np.diff(np.vstack([starts, end]), axis=0), axis=1)
    # Each segment's cylinder spans exactly its chord, so neighbours meet at the shared node.
    lengths = [part.visuals[0].geometry.length for part in cable.parts]
    assert np.allclose(steps, lengths, atol=1e-9)
    assert np.allclose(lengths, cable.segment_length, rtol=0.05)


def test_springs_use_flexural_rigidity_over_two_pitches() -> None:
    _, cable = cable_model()
    props, pitch = cable.props, cable.segment_length
    spring = cable.joints[3].passive_spring
    assert spring is not None
    assert spring.stiffness == pytest.approx(props.bending_stiffness / (2 * pitch))
    assert cable.joints[3].motion_properties.damping == pytest.approx(0.05 * spring.stiffness)
    assert cable.joints[3].physx_armature == pytest.approx(1e-6)
    mass = sum(part.inertial.mass for part in cable.parts)
    lengths = sum(part.visuals[0].geometry.length for part in cable.parts)
    assert mass == pytest.approx(props.linear_density * lengths)


def test_start_must_be_rigid_and_rest_shape_must_respect_max_bend() -> None:
    model = ArticulatedObject("cable", base_mode=BaseMode.FLOATING)
    hose = model.part("hose", body_model=BodyModel.FLEXIBLE_1D)
    with pytest.raises(ValidationError, match="RIGID"):
        add_cable(model, "cable", hose, centerline=CENTERLINE, props=properties())
    zigzag = [(0, 0, 0), (0.05, 0, 0.02), (0, 0, 0.04), (0.05, 0, 0.06)]
    with pytest.raises(ValidationError, match="max_bend"):
        cable_model(properties(segment_count=6, max_bend=0.3), centerline=zigzag)
    with pytest.raises(ValidationError, match="2.5 radii"):
        cable_model(properties(segment_count=64, radius=0.004))


@pytest.mark.slow
def test_usd_exports_one_articulation_with_degree_unit_spring_drives(tmp_path) -> None:
    model, cable = cable_model()
    result = export_object_to_usd(model, tmp_path / "build")
    stage = Usd.Stage.Open(str(result.usdc_path))
    roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    assert [str(p.GetName()) for p in roots] == ["plug_a"]
    revolute = [p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
    assert len(revolute) == 16
    drive = UsdPhysics.DriveAPI(revolute[0], "angular")
    stiffness = cable.joints[0].passive_spring.stiffness
    assert drive.GetStiffnessAttr().Get() == pytest.approx(stiffness * np.pi / 180, rel=1e-6)
    assert drive.GetTargetPositionAttr().Get() == 0.0
    info = result.metrics["cables"][0]
    assert info["segment_count"] == 16 and info["runtime_verified"] is False
    assert info["cable_mass_kg"] == pytest.approx(0.03 * info["length_m"])
    assert info["tip_joint_omega_dt"] > 0 and info["joint_armature_to_tip_inertia"] > 0


def test_diagnostics_are_absent_without_cables(tmp_path) -> None:
    model = ArticulatedObject("block", base_mode=BaseMode.FLOATING)
    plug(model, "block")
    assert "cables" not in export_object_to_usd(model, tmp_path / "build").metrics


def test_passive_bend_joints_need_no_operating_interaction() -> None:
    from sdk._core.interactions import interaction_diagnostics

    model, _ = cable_model()
    model.interaction(
        "pinch_plug",
        "pick",
        "plug_a",
        point=(0, 0, -0.014),
        approach=(1, 0, 0),
        closing=(0, 1, 0),
        width=0.0065,
    )
    assert not [m for m in interaction_diagnostics(model) if "cable_bend_" in m]


def test_stiff_light_joints_get_a_compile_warning() -> None:
    from sdk._core.cable import cable_diagnostics, cable_warnings

    steady, _ = cable_model(properties(joint_armature=1e-5))
    assert cable_warnings(steady) == []
    assert cable_diagnostics(steady)[0]["tip_joint_omega_dt_with_armature"] <= 0.5
    lively, _ = cable_model(properties(joint_armature=0.0))
    (message,) = cable_warnings(lively)
    assert "joint_armature" in message


def test_hold_along_cable_lands_on_its_segment_across_the_cable() -> None:
    model, cable = cable_model()
    hold = model.interaction("pinch_cord", "pick", cable, at=0.15, approach=(0, -1, 0))
    segment = next(part for part in cable.parts if part.name == hold.part)
    assert hold.member == "cable" and hold.at == pytest.approx(0.15)
    # The point lies on the segment axis, inside the segment, at the requested arc length.
    assert hold.point[:2] == (0.0, 0.0) and 0.0 <= hold.point[2] <= 0.03
    assert hold.width == pytest.approx(0.004)
    assert abs(hold.closing[2]) < 1e-9 and abs(hold.approach[2]) < 1e-9
    assert segment.meta["usdcraft:segmentIndex"] == cable.parts.index(segment)
    assert hold.to_payload()["member"] == "cable"


def test_cable_declarations_reject_misplaced_arguments() -> None:
    model, cable = cable_model()
    with pytest.raises(ValidationError, match="at="):
        model.interaction("no_at", "pick", cable, point=(0, 0, 0), approach=(0, -1, 0))
    with pytest.raises(ValidationError, match=r"\[0, "):
        model.interaction("past_end", "pick", "cable", at=1.0, approach=(0, -1, 0))
    with pytest.raises(ValidationError, match="from its side"):
        model.interaction("along", "pick", cable, at=0.0, approach=(0, 0, 1))
    with pytest.raises(ValidationError, match="belongs to a rod"):
        model.interaction("rigid_at", "pick", "plug_a", at=0.1, approach=(1, 0, 0))
    with pytest.raises(ValidationError, match="beyond cable"):
        model.feature("cord", "grip", cable, span=(0.0, 1.0))
    with pytest.raises(ValidationError, match="span="):
        model.feature("cord", "grip", cable, visuals="cable_segment_000_body")


def test_cable_span_feature_marks_overlapping_segments(tmp_path) -> None:
    model, cable = cable_model()
    model.interaction("pinch_cord", "pick", cable, at=0.15, approach=(0, -1, 0))
    model.feature("cord", "grip", cable, span=(0.1, 0.2), serves="pinch_cord")
    result = export_object_to_usd(model, tmp_path / "build")
    stage = Usd.Stage.Open(str(result.usdc_path))
    root = stage.GetDefaultPrim()
    (feature,) = json.loads(root.GetCustomDataByKey("usdcraft:features"))
    segments = {item["part_prim"] for item in feature["prims"]}
    assert 3 <= len(segments) <= 6 and feature["span"] == [0.1, 0.2]
    (member,) = json.loads(root.GetCustomDataByKey("usdcraft:flexibles"))
    assert member["type"] == "cable" and member["start_prim"].endswith("/plug_a")
    assert len(member["segment_prims"]) == len(member["joint_prims"]) == 16
    assert segments <= set(member["segment_prims"])
