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
import math
from pathlib import Path

import pytest
from pxr import Usd

from sdk import (
    ArticulatedObject,
    ArticulationType,
    AssetCategory,
    BaseMode,
    BodyModel,
    Box,
    Extent,
    FeatureRegion,
    GraspFreedom,
    Inertial,
    InteractionKind,
    MotionLimits,
    Origin,
    ValidationError,
)
from sdk._core._usd_export import export_object_to_usd
from sdk._core.interactions import feature_diagnostics, interaction_diagnostics
from usdcraft.compile import check_model


def _button() -> ArticulatedObject:
    model = ArticulatedObject("button_module", base_mode=BaseMode.FLOATING)
    base = model.part("base", inertial=Inertial.from_geometry(Box((0.09, 0.09, 0.025)), mass=0.3))
    base.visual(Box((0.09, 0.09, 0.025)), origin=Origin(xyz=(0, 0, 0.0125)), name="housing")
    cap = model.part("cap", inertial=Inertial.from_geometry(Box((0.04, 0.04, 0.008)), mass=0.02))
    cap.visual(Box((0.04, 0.04, 0.008)), origin=Origin(xyz=(0, 0, 0.039)), name="cap_top")
    model.articulation(
        "press_travel",
        ArticulationType.PRISMATIC,
        base,
        cap,
        axis=(0.0, 0.0, -1.0),
        motion_limits=MotionLimits(lower=0.0, upper=0.012, effort=10.0, velocity=0.2),
    )
    return model


def test_interaction_arguments_are_checked_when_declared() -> None:
    model = _button()
    press = model.interaction(
        "press",
        InteractionKind.PRESS,
        "cap",
        point=(0, 0, 0.043),
        approach=(0, 0, -2),
        joint="press_travel",
        target=0.012,
    )
    assert press.start == 0.0 and press.approach == (0.0, 0.0, -1.0) and press.closing is None

    pick = model.interaction(
        "carry",
        "pick",
        "base",
        point=(0, 0, 0.0125),
        approach=(0, 0, -1),
        closing=(0.05, 1, 0.01),  # a slightly tilted closing axis is made exactly perpendicular
        width=0.09,
    )
    assert pick.closing is not None
    assert sum(a * b for a, b in zip(pick.closing, pick.approach)) == pytest.approx(0.0, abs=1e-12)
    assert math.isclose(sum(c * c for c in pick.closing), 1.0)
    bare = model.interaction(
        "carry_bare", "pick", "base", point=(0, 0, 0.0125), approach=(0, 0, -1)
    )
    assert bare.closing is None and bare.width is None

    base = {"point": (0, 0, 0), "approach": (0, 0, -1)}
    with pytest.raises(ValidationError, match="Unknown interaction kind") as unknown:
        model.interaction("x", "squeeze", "cap", **base)
    # The message offers only the documented kinds and says where other operations go.
    message = str(unknown.value)
    assert "pick," in message and "push_object" not in message and "is a feature" in message
    with pytest.raises(ValidationError, match="perpendicular"):
        model.interaction("x", "pick", "base", **base, closing=(0, 0, 1), width=0.02)
    with pytest.raises(ValidationError, match="takes no closing"):
        model.interaction("x", "press", "cap", **base, closing=(1, 0, 0), width=0.02)
    with pytest.raises(ValidationError, match="requires joint"):
        model.interaction("x", "press", "cap", **base, target=0.01)
    with pytest.raises(ValidationError, match="start and target are equal"):
        model.interaction("x", "push", "cap", **base, joint="press_travel", start=0.01, target=0.01)
    with pytest.raises(ValidationError, match="takes no joint"):
        model.interaction("x", "receive", "base", **base, joint="press_travel")
    with pytest.raises(ValidationError, match="nonzero direction"):
        model.interaction("x", "receive", "base", point=(0, 0, 0), approach=(0, 0, 0))
    with pytest.raises(ValidationError, match="Duplicate interaction"):
        model.interaction("press", "receive", "base", **base)


def test_feature_kinds_require_their_region_and_own_their_fields() -> None:
    model = _button()
    top = {"point": (0, 0, 0.025), "approach": (0, 0, -1)}
    pour = model.interaction(
        "pour_out",
        "pour",
        "base",
        point=(0.045, 0, 0.02),
        approach=(1, 0, 0),
        extent=Extent.disk(0.006),
        tilt_axis=(0, 2, 0),
        tilt_angle=1.2,
    )
    assert pour.tilt_axis == (0.0, 1.0, 0.0) and pour.extent == Extent.disk(0.006)
    support = model.interaction(
        "place_on_top",
        "support",
        "base",
        **top,
        extent=Extent.rect((0.09, 0.08), axis=(1, 0, 0.05)),  # made exactly perpendicular
    )
    assert support.extent is not None and support.extent.axis == (1.0, 0.0, 0.0)
    receive = model.interaction(
        "fill", "receive", "base", **top, extent=Extent.disk(0.03), depth=0.02
    )
    assert receive.depth == 0.02
    grip = model.interaction(
        "carry",
        "pick",
        "base",
        point=(0, 0, 0.0125),
        approach=(0, 0, -1),
        closing=(0, 1, 0),
        width=0.09,
        serves=[pour, "fill", "pour_out"],
    )
    assert grip.serves == ("pour_out", "fill")
    assert grip.to_payload()["serves"] == ["pour_out", "fill"]

    for kind in ("pour", "support", "insert", "work_surface"):
        with pytest.raises(ValidationError, match="pass extent="):
            model.interaction("x", kind, "base", **top)
    with pytest.raises(ValidationError, match="extent axis must be perpendicular"):
        model.interaction(
            "x", "support", "base", **top, extent=Extent.segment(0.05, axis=(0, 0, 1))
        )
    with pytest.raises(ValidationError, match="takes no depth"):
        model.interaction("x", "support", "base", **top, extent=Extent.disk(0.01), depth=0.01)
    with pytest.raises(ValidationError, match="belong to pour"):
        model.interaction("x", "receive", "base", **top, tilt_angle=1.0)
    with pytest.raises(ValidationError, match="action must be one of"):
        model.interaction(
            "x", "work_surface", "base", **top, extent=Extent.disk(0.01), action="smash"
        )
    with pytest.raises(ValidationError, match="cannot serve itself"):
        model.interaction("x", "hang", "base", **top, serves="x")
    with pytest.raises(ValidationError, match="must be positive"):
        Extent.disk(0.0)


def test_grasp_freedom_is_checked_and_belongs_to_two_contact_holds() -> None:
    model = _button()
    hold = {"point": (0, 0, 0.0125), "approach": (0, 0, -1), "closing": (0, 1, 0), "width": 0.09}
    pick = model.interaction(
        "carry",
        "pick",
        "base",
        **hold,
        freedom=GraspFreedom(
            slide_axis=(2, 0, 0), slide=(-0.01, 0.02), swing_axis=(0, 1, 0), swing=(0, 0.5)
        ),
    )
    assert pick.freedom is not None and pick.freedom.slide_axis == (1.0, 0.0, 0.0)
    assert pick.to_payload()["freedom"] == {
        "slide": {"axis": [1.0, 0.0, 0.0], "range": [-0.01, 0.02]},
        "swing": {"axis": [0.0, 1.0, 0.0], "range": [0.0, 0.5], "origin": None},
    }

    with pytest.raises(ValidationError, match="lower <= 0 <= upper"):
        GraspFreedom(roll=(0.1, 0.4))
    with pytest.raises(ValidationError, match="needs both slide_axis= and slide="):
        GraspFreedom(slide=(-0.01, 0.01))
    with pytest.raises(ValidationError, match="within \\[-pi, pi\\]"):
        GraspFreedom(roll=(-4.0, 0.0))
    with pytest.raises(ValidationError, match="at least one"):
        GraspFreedom()
    with pytest.raises(ValidationError, match="takes no freedom"):
        model.interaction(
            "x",
            "receive",
            "base",
            point=(0, 0, 0.025),
            approach=(0, 0, -1),
            freedom=GraspFreedom(roll=(-0.1, 0.1)),
        )


def test_features_are_checked_when_declared_and_reported_when_unresolved() -> None:
    model = _button()
    handle = model.feature(
        "grip",
        "grip",
        "base",
        visuals="housing",
        regions=FeatureRegion.box((0, 0, 0.0125), (0.09, 0.02, 0.025)),
    )
    assert handle.graspable and handle.visuals == ("housing",) and len(handle.regions) == 1
    cap = model.feature(
        "cap", "button", "cap", visuals=["cap_top"], graspable=False, avoid_reason="pressed only"
    )
    assert cap.to_payload()["avoid_reason"] == "pressed only"

    with pytest.raises(ValidationError, match="Unknown feature function"):
        model.feature("x", "spoon", "base", visuals="housing")
    with pytest.raises(ValidationError, match="needs visuals= .* or regions="):
        model.feature("x", "body", "base")
    with pytest.raises(ValidationError, match="give avoid_reason="):
        model.feature("x", "spout", "base", visuals="housing", graspable=False)
    with pytest.raises(ValidationError, match="avoid_reason belongs"):
        model.feature("x", "body", "base", visuals="housing", avoid_reason="hot")
    with pytest.raises(ValidationError, match="'other' needs a description"):
        model.feature("x", "other", "base", visuals="housing")
    with pytest.raises(ValidationError, match="must be positive"):
        FeatureRegion.sphere((0, 0, 0), 0.0)
    with pytest.raises(ValidationError, match="Duplicate feature"):
        model.feature("grip", "grip", "base", visuals="housing")

    model.feature("ghost", "handle", "lid", visuals="bar")
    model.feature("wrong_visual", "rim", "base", visuals="rim_ring", serves="pour")
    joined = "\n".join(feature_diagnostics(model))
    assert "part 'lid', which does not exist" in joined
    assert "visual 'rim_ring', which part 'base' does not have" in joined
    assert "serves 'pour', which is not a declared interaction" in joined


def test_asset_symmetry_and_categories_are_declared_and_exported(tmp_path: Path) -> None:
    model = _button()
    assert model.rotational_symmetry(4, center=(0.01, 0.0)).order == 4
    assert model.categorize("support", AssetCategory.STACKABLE, "support") == [
        AssetCategory.SUPPORT,
        AssetCategory.STACKABLE,
    ]
    with pytest.raises(ValidationError, match="positive integer or 'continuous'"):
        model.rotational_symmetry(0)
    with pytest.raises(ValidationError, match="Unknown asset category"):
        model.categorize("furniture")

    stage = Usd.Stage.Open(str(export_object_to_usd(model, tmp_path).usdc_path))
    root = stage.GetPrimAtPath("/Asset")
    assert json.loads(root.GetCustomDataByKey("usdcraft:symmetry")) == {
        "axis": [0.0, 0.0, 1.0],
        "center": [0.01, 0.0],
        "order": 4,
    }
    assert json.loads(root.GetCustomDataByKey("usdcraft:categories")) == ["support", "stackable"]


def test_diagnostics_report_unresolved_and_mismatched_declarations() -> None:
    model = _button()
    assert interaction_diagnostics(model) == []  # the product task decides whether to declare

    top = {"point": (0, 0, 0.043), "approach": (0, 0, -1)}
    model.interaction("put", "receive", "base", **top)
    assert any("Joint 'press_travel'" in message for message in interaction_diagnostics(model))
    assert any("No pick interaction" in message for message in interaction_diagnostics(model))

    model.interaction(
        "bad_turn",
        "turn",
        "base",
        **top,
        closing=(1, 0, 0),
        width=0.02,
        joint="press_travel",
        target=2,
    )
    model.interaction("ghost", "receive", "lid", **top)
    model.interaction(
        "carry",
        "pick",
        "base",
        **top,
        closing=(1, 0, 0),
        width=0.09,
        serves=("put", "pour_out"),
    )
    joined = "\n".join(interaction_diagnostics(model))
    assert "serves 'pour_out', which is not a declared interaction" in joined
    assert "serves 'put'" not in joined
    assert "part 'lid', which does not exist" in joined
    assert "needs a continuous or revolute joint" in joined
    assert "moves part 'cap'" in joined
    assert "outside joint 'press_travel' limits" in joined
    assert "Joint 'press_travel'" not in joined  # now declared (even if wrongly)
    assert "No pick interaction" not in joined


def test_export_reports_a_pick_off_its_part_or_on_an_overloaded_surface(tmp_path: Path) -> None:
    model = _button()
    model.interaction("on_top", "pick", "base", point=(0, 0, 0.025), approach=(0, 0, -1))
    model.interaction("in_air", "pick", "base", point=(0, 0, 0.2), approach=(0, 0, -1))
    warnings = "\n".join(export_object_to_usd(model, tmp_path / "usd").warnings)
    assert "Pick 'in_air' point is" in warnings and "Pick 'on_top'" not in warnings


def test_export_reports_a_hang_point_off_its_part(tmp_path: Path) -> None:
    model = _button()
    model.interaction("on_top", "hang", "base", point=(0, 0, 0.06), approach=(0, 0, -1))
    model.interaction("in_air", "hang", "base", point=(0, 0, 0.4), approach=(0, 0, -1))
    warnings = "\n".join(export_object_to_usd(model, tmp_path / "usd").warnings)
    assert "Hang 'in_air' point is" in warnings and "Hang 'on_top'" not in warnings


def test_interactions_are_exported_on_the_usd_root(tmp_path: Path) -> None:
    plain = export_object_to_usd(_button(), tmp_path / "plain")
    plain_stage = Usd.Stage.Open(str(plain.usdc_path))
    assert plain_stage.GetPrimAtPath("/Asset").GetCustomDataByKey("usdcraft:interactions") is None

    model = _button()
    model.interaction(
        "press",
        "press",
        "cap",
        point=(0, 0, 0.043),
        approach=(0, 0, -1),
        joint="press_travel",
        target=0.012,
    )
    result = export_object_to_usd(model, tmp_path / "declared")

    for path in (result.usdc_path, result.newton_usdc_path):
        stage = Usd.Stage.Open(str(path))
        (entry,) = json.loads(
            stage.GetPrimAtPath("/Asset").GetCustomDataByKey("usdcraft:interactions")
        )
        assert entry["kind"] == "press" and entry["target"] == pytest.approx(0.012)
        assert entry["point"] == [0.0, 0.0, 0.043] and entry["approach"] == [0.0, 0.0, -1.0]
        assert entry["part_prim"] == "/Asset/Links/cap"
        assert entry["joint_prim"] == "/Asset/Joints/press_travel"


def test_check_reports_interaction_problems_as_authoring_warnings(tmp_path: Path) -> None:
    model_path = tmp_path / "model.py"
    model_path.write_text(
        """from sdk import ArticulatedObject, Box, TestContext, TestReport

object_model = ArticulatedObject("block")
body = object_model.part("body")
body.visual(Box((0.04, 0.04, 0.04)), name="solid")
object_model.interaction(
    "pick", "pick", "handle", point=(0, 0, 0), approach=(0, 0, -1), closing=(0, 1, 0),
    width=0.04,
)


def run_tests() -> TestReport:
    return TestContext(object_model).report()
""",
        encoding="utf-8",
    )

    result = check_model(model_path)

    assert any("part 'handle', which does not exist" in warning for warning in result.warnings)


def _kettle(*, lid_spring: bool = True) -> ArticulatedObject:
    from sdk import PassiveJointSpring

    model = ArticulatedObject("kettle", base_mode=BaseMode.FLOATING)
    body = model.part("body", inertial=Inertial.from_geometry(Box((0.15, 0.15, 0.2)), mass=0.8))
    body.visual(Box((0.15, 0.15, 0.2)), origin=Origin(xyz=(0, 0, 0.1)), name="shell")
    lid = model.part("lid", inertial=Inertial.from_geometry(Box((0.1, 0.1, 0.01)), mass=0.05))
    lid.visual(Box((0.1, 0.1, 0.01)), origin=Origin(xyz=(0, 0.05, 0.005)), name="lid_plate")
    button = model.part("button", inertial=Inertial.from_geometry(Box((0.02,) * 3), mass=0.01))
    button.visual(Box((0.02,) * 3), origin=Origin(xyz=(0, 0, 0.01)), name="release_cap")
    model.articulation(
        "lid_hinge",
        ArticulationType.REVOLUTE,
        body,
        lid,
        origin=Origin(xyz=(0, -0.05, 0.2)),
        axis=(-1.0, 0.0, 0.0),
        motion_limits=MotionLimits(lower=0.0, upper=1.4),
        passive_spring=PassiveJointSpring(stiffness=0.2, reference=1.4) if lid_spring else None,
    )
    model.articulation(
        "release_travel",
        ArticulationType.PRISMATIC,
        body,
        button,
        origin=Origin(xyz=(0, -0.07, 0.21)),
        axis=(0.0, 0.0, -1.0),
        motion_limits=MotionLimits(lower=0.0, upper=0.003),
    )
    return model


def test_latch_arguments_are_checked_when_declared() -> None:
    model = _kettle()
    latch = model.latch(
        "lid_catch", "lid_hinge", hold=0.0, release_joint="release_travel", release_at=0.002
    )
    assert latch.hold == 0.0 and latch.release_at == 0.002

    with pytest.raises(ValidationError, match="cannot be released by the joint it holds"):
        model.latch("x", "lid_hinge", hold=0.0, release_joint="lid_hinge", release_at=0.1)
    with pytest.raises(ValidationError, match="release_at must differ"):
        model.latch("x", "lid_hinge", hold=0.0, release_joint="release_travel", release_at=0.0)
    with pytest.raises(ValidationError, match="Duplicate latch"):
        model.latch(
            "lid_catch", "lid_hinge", hold=0.0, release_joint="release_travel", release_at=0.002
        )


def test_latches_are_exported_on_the_usd_root(tmp_path: Path) -> None:
    model = _kettle()
    model.latch(
        "lid_catch", "lid_hinge", hold=0.0, release_joint="release_travel", release_at=0.002
    )

    result = export_object_to_usd(model, tmp_path)

    stage = Usd.Stage.Open(str(result.usdc_path))
    (entry,) = json.loads(stage.GetPrimAtPath("/Asset").GetCustomDataByKey("usdcraft:latches"))
    assert entry["joint"] == "lid_hinge" and entry["release_at"] == pytest.approx(0.002)
    assert entry["joint_prim"] == "/Asset/Joints/lid_hinge"
    assert entry["release_joint_prim"] == "/Asset/Joints/release_travel"


def test_models_declaring_holds_categories_and_latches_rebuild_without_feedback(
    tmp_path: Path,
) -> None:
    """Existing models that declare picks, hold widths, grasp freedom, non-graspable features,
    categories, latches, push_object and work_surface still build, export and draw no feedback."""

    model = _kettle(lid_spring=False)
    model.interaction(
        "lift_by_handle",
        "pick",
        "body",
        point=(0.09, 0.0, 0.1),
        approach=(0, 1, 0),
        closing=(1, 0, 0),
        width=0.01,
        freedom=GraspFreedom(slide_axis=(0, 0, 1), slide=(-0.02, 0.02)),
        serves="fill",
    )
    model.interaction(
        "fill",
        "receive",
        "body",
        point=(0, 0, 0.2),
        approach=(0, 0, -1),
        extent=Extent.disk(0.05),
        depth=0.18,
    )
    model.interaction(
        "open_lid",
        "rotate",
        "lid",
        point=(0, 0.09, 0.01),
        approach=(0, 0, -1),
        closing=(0, 1, 0),
        width=0.01,
        joint="lid_hinge",
        target=1.4,
    )
    model.interaction(
        "press_release",
        "press",
        "button",
        point=(0, 0, 0.02),
        approach=(0, 0, -1),
        joint="release_travel",
        target=0.0015,
    )
    model.interaction(
        "slide", "push_object", "body", point=(-0.075, 0, 0.1), approach=(1, 0, 0), distance=0.1
    )
    model.interaction(
        "wipe",
        "work_surface",
        "body",
        point=(0, 0, 0),
        approach=(0, 0, -1),
        extent=Extent.disk(0.05),
        normal=(0, 0, -1),
        action="stroke",
    )
    model.feature(
        "lid_plate", "lid", "lid", visuals="lid_plate", graspable=False, avoid_reason="hot steam"
    )
    model.categorize("container", "vessel")
    model.latch(
        "lid_catch", "lid_hinge", hold=0.0, release_joint="release_travel", release_at=0.002
    )

    assert interaction_diagnostics(model) == []
    assert feature_diagnostics(model) == []
    stage = Usd.Stage.Open(str(export_object_to_usd(model, tmp_path).usdc_path))
    root = stage.GetPrimAtPath("/Asset")
    kinds = [
        entry["kind"] for entry in json.loads(root.GetCustomDataByKey("usdcraft:interactions"))
    ]
    assert kinds == ["pick", "receive", "rotate", "press", "push_object", "work_surface"]
    assert json.loads(root.GetCustomDataByKey("usdcraft:categories")) == ["container", "vessel"]
    assert root.GetCustomDataByKey("usdcraft:latches") is not None


def test_joint_holds_need_no_closing_or_width() -> None:
    model = _kettle()
    turn = model.interaction(
        "open_lid",
        "rotate",
        "lid",
        point=(0, 0.09, 0.01),
        approach=(0, 0, -1),
        joint="lid_hinge",
        target=1.4,
    )
    assert turn.closing is None and turn.width is None
    with pytest.raises(ValidationError, match="perpendicular"):
        model.interaction(
            "x",
            "rotate",
            "lid",
            **{"point": (0, 0, 0), "approach": (0, 0, -1)},
            closing=(0, 0, 1),
            joint="lid_hinge",
            target=1.0,
        )


def test_a_pull_without_a_joint_says_whether_the_body_follows() -> None:
    model = _button()
    top = {"point": (0, 0, 0.043), "approach": (0, 0, -1)}
    # With a joint, a pull opens a slide as before and takes no drags_body.
    slide = model.interaction("open", "pull", "cap", **top, joint="press_travel", target=0.01)
    assert slide.drags_body is None and "drags_body" not in slide.to_payload()
    with pytest.raises(ValidationError, match="takes no drags_body"):
        model.interaction(
            "x", "pull", "cap", **top, joint="press_travel", target=0.01, drags_body=True
        )
    # Without one it draws the part away freely and may say what the rest of the asset does
    # (optional since the free pull left the action tests).
    assert model.interaction("loose", "pull", "cap", **top).drags_body is None
    with pytest.raises(ValidationError, match="drags_body must be True, False"):
        model.interaction("x", "pull", "cap", **top, drags_body="yes")
    with pytest.raises(ValidationError, match="requires joint"):
        model.interaction("x", "pull", "cap", **top, target=0.01)
    towed = model.interaction("tow", "pull", "base", **top, drags_body=True)
    reel = model.interaction("draw_out", "pull", "cap", **top, drags_body=False)
    assert towed.joint is None and towed.target is None and towed.drags_body is True
    assert reel.to_payload()["drags_body"] is False
    with pytest.raises(ValidationError, match="takes no drags_body"):
        model.interaction("x", "hang", "base", **top, drags_body=True)
    # A free pull operates no joint and draws no feedback of its own.
    model.interaction("carry", "pick", "base", **top)
    joined = "\n".join(interaction_diagnostics(model))
    assert "'tow'" not in joined and "'draw_out'" not in joined


def _book() -> ArticulatedObject:
    model = ArticulatedObject("book", base_mode=BaseMode.FLOATING)
    block = model.part("block", inertial=Inertial.from_geometry(Box((0.3, 0.2, 0.01)), mass=0.2))
    block.visual(Box((0.3, 0.2, 0.01)), name="pages")
    model.part("leaf", body_model=BodyModel.SURFACE_DEFORMABLE)
    model.part("band", body_model=BodyModel.SURFACE_DEFORMABLE)
    model.interaction("carry", "pick", "block", point=(0, 0, 0.005), approach=(0, 0, -1))
    return model


def test_stretch_and_turn_page_name_a_part_that_can_do_them() -> None:
    model = _book()
    top = {"point": (0, 0, 0.01), "approach": (0, 0, -1)}
    band = model.interaction("stretch_band", "stretch", "band", **top)
    assert band.retracts is True and band.to_payload()["retracts"] is True
    beads = model.interaction("stretch_beads", "stretch", "band", **top, retracts=False)
    assert beads.to_payload()["retracts"] is False
    with pytest.raises(ValidationError, match="retracts belongs to stretch"):
        model.interaction("x", "turn_page", "leaf", **top, retracts=True)
    with pytest.raises(ValidationError, match="takes no joint"):
        model.interaction("x", "stretch", "band", **top, target=0.1)
    model.interaction("turn", "turn_page", "leaf", **top)
    model.interaction("stretch_block", "stretch", "block", **top)
    model.interaction("turn_block", "turn_page", "block", **top)
    joined = "\n".join(interaction_diagnostics(model))
    assert "'stretch_block' (stretch) acts on part 'block', which is rigid" in joined
    assert "'turn_block' (turn_page) acts on part 'block', which is rigid" in joined
    # The leaf is not yet bound to anything it could turn over.
    assert "leaf 'leaf', which is fastened to no rigid part" in joined
    assert "stretch_band" not in joined
    model.articulation("glued", ArticulationType.FIXED, "block", "leaf")
    assert "fastened to no rigid part" not in "\n".join(interaction_diagnostics(model))
