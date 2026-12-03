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

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from pxr import Usd, UsdPhysics

from sdk import (
    ArticulatedObject,
    ArticulationType,
    BodyModel,
    Box,
    Inertial,
    MotionLimits,
    RigidBodyProperties,
    ValidationError,
)
from sdk._core._urdf_export import compile_object_to_urdf_xml
from sdk._core._usd_export import export_object_to_usd
from sdk._core.exact_collisions import compile_object_model_with_exact_collisions


def test_part_body_model_defaults_and_string_coercion() -> None:
    model = ArticulatedObject("body_models")

    assert model.part("rigid").body_model == BodyModel.RIGID
    flexible = model.link("hose", body_model="flexible_1d")
    assert flexible.body_model == BodyModel.FLEXIBLE_1D
    assert flexible.body_realization == "static_rest_pose"

    with pytest.raises(ValidationError, match="Unknown body model"):
        model.part("unknown", body_model="clothish")


def test_validation_rejects_nonrigid_physics_and_movable_articulations() -> None:
    model = ArticulatedObject("nonrigid_joint")
    base = model.part("base")
    hose = model.part("hose", body_model=BodyModel.FLEXIBLE_1D)
    model.articulation(
        "move_hose",
        ArticulationType.REVOLUTE,
        parent=base,
        child=hose,
        motion_limits=MotionLimits(lower=-0.2, upper=0.2),
    )

    with pytest.raises(ValidationError, match="must be fixed.*non-rigid"):
        model.validate(strict=True)


def test_static_nonrigid_parts_accept_rigid_body_physics() -> None:
    model = ArticulatedObject("welded_physics")
    model.part(
        "foam",
        body_model=BodyModel.VOLUME_DEFORMABLE,
        inertial=Inertial.from_geometry(Box((0.2, 0.2, 0.05)), mass=0.02),
        rigid_body=RigidBodyProperties(),
    )

    model.validate(strict=True)
    assert model.parts[0].rigid_in_simulation


def test_bounded_motion_limits_must_include_authored_zero_pose() -> None:
    model = ArticulatedObject("invalid_zero_pose")
    base = model.part("base")
    slider = model.part("slider")
    model.articulation(
        "slide",
        ArticulationType.PRISMATIC,
        parent=base,
        child=slider,
        motion_limits=MotionLimits(lower=0.1, upper=0.5),
    )

    with pytest.raises(ValidationError, match="must include q=0"):
        model.validate(strict=True)


def test_exact_collision_copy_retains_nonrigid_type_for_host_qc() -> None:
    model = ArticulatedObject("host_qc")
    hose = model.part("hose", body_model=BodyModel.FLEXIBLE_1D)
    hose.visual(Box((0.5, 0.02, 0.02)), name="hose_rest_shape")

    compiled = compile_object_model_with_exact_collisions(model)

    assert compiled.parts[0].body_model == BodyModel.FLEXIBLE_1D
    assert len(compiled.parts[0].collisions) == 1
    assert compiled.parts[0].collisions[0].name == "hose_rest_shape"


@pytest.mark.parametrize(
    "body_model",
    [
        BodyModel.FLEXIBLE_1D,
        BodyModel.SURFACE_DEFORMABLE,
        BodyModel.VOLUME_DEFORMABLE,
    ],
)
def test_urdf_welds_static_nonrigid_rest_shape_as_rigid_link(body_model: BodyModel) -> None:
    model = ArticulatedObject("typed_urdf")
    hose = model.part(
        "hose",
        body_model=body_model,
        inertial=Inertial.from_geometry(Box((0.5, 0.02, 0.02)), mass=0.1),
    )
    hose.visual(Box((0.5, 0.02, 0.02)), name="hose_rest_shape")

    root = ET.fromstring(compile_object_to_urdf_xml(model))
    link = root.find("link")

    assert link is not None
    assert link.attrib["usdcraft_body_model"] == body_model.value
    assert link.attrib["usdcraft_body_realization"] == "static_rest_pose"
    assert link.find("visual") is not None
    assert link.find("inertial/mass").attrib == {"value": "0.1"}
    assert link.find("usdcraft_collision") is None
    collision = link.find("collision")
    assert collision is not None
    assert collision.find("geometry/box").attrib == {"size": "0.5 0.02 0.02"}


def test_urdf_keeps_rigid_collisions_standard_only() -> None:
    model = ArticulatedObject("rigid_urdf")
    body = model.part("body")
    body.visual(Box((0.4, 0.3, 0.2)), name="body_shape")

    root = ET.fromstring(compile_object_to_urdf_xml(model))
    link = root.find("link")

    assert link is not None
    assert link.find("collision") is not None
    assert link.find("usdcraft_collision") is None


def test_urdf_visual_only_export_omits_deformable_rest_shape_collision() -> None:
    model = ArticulatedObject("visual_only_urdf")
    hose = model.part("hose", body_model=BodyModel.FLEXIBLE_1D)
    hose.visual(Box((0.5, 0.02, 0.02)), name="hose_rest_shape")

    root = ET.fromstring(compile_object_to_urdf_xml(model, include_physical_collisions=False))
    link = root.find("link")

    assert link is not None
    assert link.find("visual") is not None
    assert link.find("collision") is None
    assert link.find("usdcraft_collision") is None


@pytest.mark.parametrize(
    "body_model",
    [
        BodyModel.FLEXIBLE_1D,
        BodyModel.SURFACE_DEFORMABLE,
        BodyModel.VOLUME_DEFORMABLE,
    ],
)
def test_usd_welds_static_nonrigid_part_to_its_parent(
    tmp_path: Path,
    body_model: BodyModel,
) -> None:
    model = ArticulatedObject("typed_usd")
    body = model.part("body", inertial=Inertial.from_geometry(Box((0.2, 0.2, 0.4)), mass=1.0))
    body.visual(Box((0.2, 0.2, 0.4)), name="shell")
    hose = model.part(
        "hose",
        body_model=body_model,
        inertial=Inertial.from_geometry(Box((0.5, 0.02, 0.02)), mass=0.1),
    )
    hose.visual(Box((0.5, 0.02, 0.02)), name="hose_rest_shape")
    model.articulation(
        "body_to_hose",
        ArticulationType.FIXED,
        parent=body,
        child=hose,
    )

    result = export_object_to_usd(model, tmp_path)
    stage = Usd.Stage.Open(result.usdc_path.as_posix())
    assert stage
    hose_prim = stage.GetPrimAtPath("/Asset/Links/hose")

    assert hose_prim.GetCustomDataByKey("usdcraft:bodyModel") == body_model.value
    assert hose_prim.GetCustomDataByKey("usdcraft:bodyRealization") == "static_rest_pose"
    assert hose_prim.GetCustomDataByKey("usdcraft:attachment") is None
    assert hose_prim.HasAPI(UsdPhysics.RigidBodyAPI)
    assert UsdPhysics.MassAPI(hose_prim).GetMassAttr().Get() == pytest.approx(0.1)
    assert all("Deformable" not in schema for schema in hose_prim.GetAppliedSchemas())
    hose_collision = stage.GetPrimAtPath("/Asset/Links/hose/Collisions/hose_rest_shape")
    hose_collider = stage.GetPrimAtPath("/Asset/Links/hose/Collisions/hose_rest_shape/Geom")
    assert hose_collision.GetCustomDataByKey("usdcraft:collisionRole") is None
    assert hose_collider.HasAPI(UsdPhysics.CollisionAPI)
    filtered = UsdPhysics.FilteredPairsAPI(hose_prim).GetFilteredPairsRel().GetTargets()
    assert [str(path) for path in filtered] == ["/Asset/Links/body"]
    joint = UsdPhysics.FixedJoint(stage.GetPrimAtPath("/Asset/Joints/body_to_hose"))
    assert joint
    assert [str(path) for path in joint.GetBody0Rel().GetTargets()] == ["/Asset/Links/body"]
    assert [str(path) for path in joint.GetBody1Rel().GetTargets()] == ["/Asset/Links/hose"]
    assert result.metrics["collision_shape_counts"] == {
        "rigid_runtime": 2,
        "deformable_rest_shape": 0,
        "deformable_live": 0,
    }
    assert not result.warnings
    assert any(
        "welded to their FIXED parent" in note and f"hose ({body_model.value})" in note
        for note in result.notes
    )
    assert not any("no native physics joint is authored" in note for note in result.notes)


def test_welded_part_filters_only_its_jointed_component(tmp_path: Path) -> None:
    model = ArticulatedObject("ring_set")
    base = model.part("base", inertial=Inertial.from_geometry(Box((0.2, 0.2, 0.02)), mass=0.5))
    base.visual(Box((0.2, 0.2, 0.02)))
    ring = model.part("ring", inertial=Inertial.from_geometry(Box((0.1, 0.1, 0.01)), mass=0.05))
    ring.visual(Box((0.1, 0.1, 0.01)))
    rope = model.part(
        "rope",
        body_model=BodyModel.FLEXIBLE_1D,
        inertial=Inertial.from_geometry(Box((0.1, 0.01, 0.01)), mass=0.01),
    )
    rope.visual(Box((0.1, 0.01, 0.01)))
    model.articulation("place_ring", ArticulationType.FLOATING, parent=base, child=ring)
    model.articulation("wrap", ArticulationType.FIXED, parent=ring, child=rope)

    stage = Usd.Stage.Open(export_object_to_usd(model, tmp_path).usdc_path.as_posix())

    # The ring is a separate free object: the rope still collides with the base.
    rope_prim = stage.GetPrimAtPath("/Asset/Links/rope")
    targets = UsdPhysics.FilteredPairsAPI(rope_prim).GetFilteredPairsRel().GetTargets()
    assert [str(path) for path in targets] == ["/Asset/Links/ring"]


def test_welded_convex_decomposition_is_capped() -> None:
    from pxr import Sdf

    from sdk._core._usd_backend_layers import (
        WELDED_MAX_CONVEX_HULLS,
        author_physx_convex_decompositions,
    )

    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/Hose", "Mesh")
    author_physx_convex_decompositions(
        stage, [Sdf.Path("/Hose")], max_convex_hulls=WELDED_MAX_CONVEX_HULLS
    )
    hulls = stage.GetPrimAtPath("/Hose").GetAttribute(
        "physxConvexDecompositionCollision:maxConvexHulls"
    )
    assert hulls.Get() == WELDED_MAX_CONVEX_HULLS == 8
