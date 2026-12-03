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
from pathlib import Path

import pytest
from pxr import Usd

from sdk import (
    ArticulatedObject,
    ArticulationType,
    BaseMode,
    BodyModel,
    Box,
    Extent,
    Inertial,
    MotionLimits,
    NewtonSurfaceProperties,
    Origin,
    PhysxSurfaceProperties,
    SurfaceDeformableProperties,
    ValidationError,
    VolumeDeformableProperties,
    mesh_from_geometry,
    surface_grid,
)
from sdk._core._usd_export import export_object_to_usd
from sdk._core.action_tests import ACTION_TESTS, action_test_errors, action_test_warnings
from usdcraft.simulation.eval import protocol


def _cloth() -> SurfaceDeformableProperties:
    return SurfaceDeformableProperties(
        thickness=0.0005,
        density=300,
        youngs_modulus=1e6,
        poissons_ratio=0.3,
        provenance="assumed",
        physx=PhysxSurfaceProperties(
            bend_stiffness=0.0,
            elasticity_damping=0.005,
            bend_damping=0,
            static_friction=0.4,
            dynamic_friction=0.4,
            rest_offset=0.002,
            contact_offset=0.003,
        ),
        newton=NewtonSurfaceProperties(
            tri_ke=80.0,
            tri_ka=60.0,
            tri_kd=0.005,
            edge_ke=0,
            edge_kd=0,
            particle_radius=0.002,
            contact_ke=1000,
            contact_kd=0.1,
            friction=0.4,
        ),
    )


def _chest() -> ArticulatedObject:
    model = ArticulatedObject("chest", base_mode=BaseMode.FLOATING)
    body = model.part("body", inertial=Inertial.from_geometry(Box((0.3, 0.2, 0.2)), mass=2.0))
    body.visual(Box((0.3, 0.2, 0.2)), origin=Origin(xyz=(0, 0, 0.1)), name="shell")
    lid = model.part("lid", inertial=Inertial.from_geometry(Box((0.3, 0.2, 0.01)), mass=0.2))
    lid.visual(Box((0.3, 0.2, 0.01)), origin=Origin(xyz=(0, 0.1, 0.005)), name="panel")
    model.articulation(
        "hinge",
        ArticulationType.REVOLUTE,
        body,
        lid,
        origin=Origin(xyz=(0, -0.1, 0.2)),
        axis=(1.0, 0.0, 0.0),
        motion_limits=MotionLimits(lower=0.0, upper=1.5, effort=2.0, velocity=1.0),
    )
    model.interaction("lift", "pick", "body", point=(0, 0, 0.2), approach=(0, 0, -1))
    return model


def _towel(tmp_path: Path) -> ArticulatedObject:
    model = ArticulatedObject("towel", base_mode=BaseMode.FLOATING, assets=tmp_path)
    towel = model.part(
        "towel", body_model=BodyModel.SURFACE_DEFORMABLE, surface_deformable=_cloth()
    )
    grid = surface_grid(0.5, 0.3, rows=6, columns=10)
    towel.visual(mesh_from_geometry(grid, tmp_path / "towel.obj"))
    model.interaction("corner", "pick", "towel", point=(0.25, 0.15, 0.0), approach=(0, 0, -1))
    return model


def test_the_sdk_catalog_is_the_eval_catalog() -> None:
    assert tuple(ACTION_TESTS) == protocol.CATALOG
    assert len(protocol.CATALOG) == 14
    assert "pull" in protocol.CONTROL_PROBES  # pull without a joint is retired
    assert not set(protocol.CONTROL_PROBES) & set(ACTION_TESTS)


def test_the_plan_takes_catalog_names_once() -> None:
    model = _chest()
    with pytest.raises(ValidationError, match="Unknown action test 'swing'") as unknown:
        model.action_tests("joint_sweep", "swing")
    # The message lists every name an Author may use.
    assert all(name in str(unknown.value) for name in ACTION_TESTS)
    assert model.action_test_plan is None
    assert model.action_tests("joint_sweep", "drop", "joint_sweep") == ("joint_sweep", "drop")
    with pytest.raises(ValidationError, match="declared once"):
        model.action_tests("gravity_hold")
    model.validate()


@pytest.mark.parametrize(
    ("test", "missing"),
    [
        ("hang", "a hang interaction"),
        ("open_close", "a joint operation"),
        ("place_in", "a receive interaction"),
        ("stretch", "a stretch interaction"),
        ("turn_page", "a turn_page interaction"),
        ("liquid_carry_pour", "a liquid"),
        ("squeeze", "a dynamic volume or dynamic surface"),
        ("fold", "a dynamic surface"),
        ("cloth_drape", "a dynamic surface"),
        ("rod_root_hold", "a rod from add_rod"),
    ],
)
def test_a_listed_test_needs_what_it_acts_on(test: str, missing: str) -> None:
    model = _chest()
    model.action_tests("gravity_hold", test)
    with pytest.raises(ValidationError, match=f"action test '{test}' needs {missing}"):
        model.validate()


def test_a_joint_test_needs_a_movable_joint_and_an_operation_its_joint() -> None:
    model = ArticulatedObject("block", base_mode=BaseMode.FLOATING)
    model.part("body").visual(Box((0.1, 0.1, 0.1)))
    model.action_tests("joint_sweep")
    assert action_test_errors(model) == [
        "action test 'joint_sweep' needs a movable joint (revolute, continuous or prismatic), "
        "and the asset has none; add it or take 'joint_sweep' out of model.action_tests(...)"
    ]
    chest = _chest()
    chest.interaction("open", "rotate", "lid", point=(0, 0.2, 0.01), approach=(0, 0, -1),
                      joint="hinge", target=1.2)  # fmt: skip
    chest.action_tests("open_close", "joint_sweep")
    assert action_test_errors(chest) == []


def test_the_plan_is_exported_only_when_declared(tmp_path: Path) -> None:
    plain = Usd.Stage.Open(str(export_object_to_usd(_chest(), tmp_path / "plain").usdc_path))
    assert plain.GetPrimAtPath("/Asset").GetCustomDataByKey("usdcraft:actionTests") is None
    model = _chest()
    model.action_tests("joint_sweep", "gravity_hold")
    result = export_object_to_usd(model, tmp_path / "declared")
    for path in (result.usdc_path, result.newton_usdc_path):
        stage = Usd.Stage.Open(str(path))
        plan = json.loads(stage.GetPrimAtPath("/Asset").GetCustomDataByKey("usdcraft:actionTests"))
        assert plan == ["joint_sweep", "gravity_hold"]


def test_the_usual_tests_left_out_are_reported(tmp_path: Path) -> None:
    chest = _chest()
    chest.interaction("hook", "hang", "body", point=(0, 0, 0.2), approach=(0, 0, -1))
    (joint, hang) = action_test_warnings(chest)
    assert "declares no action test plan" in joint
    assert "gravity_hold or joint_sweep" in joint and "movable joint 'hinge'" in joint
    assert "does not list hang" in hang and "interaction 'hook'" in hang
    assert "state why in the asset description" in hang
    chest.action_tests("joint_sweep")
    (hang,) = action_test_warnings(chest)
    assert hang.startswith("The action test plan (model.action_tests) does not list hang")

    towel = _towel(tmp_path)
    (fold,) = action_test_warnings(towel, asset_root=tmp_path)
    assert "fold or cloth_drape" in fold and "flat dynamic surface 'towel'" in fold
    towel.action_tests("cloth_drape")
    assert action_test_warnings(towel, asset_root=tmp_path) == []
    towel.validate()


def test_a_soft_volume_and_a_liquid_ask_for_their_tests() -> None:
    model = ArticulatedObject("toy", base_mode=BaseMode.FLOATING)
    model.part(
        "body",
        body_model=BodyModel.VOLUME_DEFORMABLE,
        volume_deformable=VolumeDeformableProperties.preset("stuffed", mass=0.2),
    ).visual(Box((0.1, 0.1, 0.1)))
    model.action_tests()
    (squeeze,) = action_test_warnings(model)
    assert "does not list squeeze" in squeeze and "soft dynamic volume 'body'" in squeeze
    firm = ArticulatedObject("ball", base_mode=BaseMode.FLOATING)
    firm.part(
        "body",
        body_model=BodyModel.VOLUME_DEFORMABLE,
        volume_deformable=VolumeDeformableProperties.preset("rubber", mass=0.2),
    ).visual(Box((0.1, 0.1, 0.1)))
    firm.action_tests()
    assert action_test_warnings(firm) == []

    glass = ArticulatedObject("glass", base_mode=BaseMode.FLOATING)
    glass.part("glass").visual(Box((0.07, 0.07, 0.1)))
    glass.add_liquid("water", "glass", fill=0.5)
    glass.action_tests()
    (pour,) = action_test_warnings(glass)
    assert "does not list liquid_carry_pour" in pour and "liquid 'water'" in pour


def test_the_stretch_pull_is_the_stiffness_across_the_middle_cut() -> None:
    import trimesh

    from sdk._core.action_tests import STRETCH_TEST_SHARE, stretch_pull

    # A 200 x 40 mm strip, longest along x: its middle cut is 40 mm long.
    strip = surface_grid(0.2, 0.04, rows=4, columns=20)
    pulled = stretch_pull(strip.vertices, strip.faces, areal_stiffness=1000.0)
    assert pulled["length_m"] == pytest.approx(0.2)
    assert pulled["cut_length_m"] == pytest.approx(0.04)
    assert pulled["pull_n"] == pytest.approx(1000.0 * 0.04 * STRETCH_TEST_SHARE)
    # A closed 40 x 10 mm bar: its section is 400 mm^2; a ring's cut crosses it twice.
    bar = trimesh.creation.box((0.2, 0.04, 0.01))
    solid = stretch_pull(bar.vertices, bar.faces, youngs_modulus=1e6)
    assert solid["cut_area_m2"] == pytest.approx(0.0004)
    assert solid["pull_n"] == pytest.approx(1e6 * 0.0004 * STRETCH_TEST_SHARE)
    ring = trimesh.creation.annulus(r_min=0.02, r_max=0.03, height=0.01)
    assert stretch_pull(ring.vertices, ring.faces, youngs_modulus=1.0)["cut_area_m2"] == (
        pytest.approx(2 * 0.01 * 0.01)
    )


@pytest.mark.parametrize(("width", "warned"), [(0.03, False), (0.6, True)])
def test_a_stretch_no_hand_can_pull_is_warned(tmp_path: Path, width: float, warned: bool) -> None:
    from dataclasses import replace

    model = ArticulatedObject("band", base_mode=BaseMode.FLOATING, assets=tmp_path)
    # 2.5 kN/m, a stretch knit: a 30 mm band pulls 30 % longer at about 23 N, a 60 cm wide
    # garment at about 450 N.
    props = replace(_cloth(), youngs_modulus=2500 / 0.0005)
    part = model.part("band", body_model=BodyModel.SURFACE_DEFORMABLE, surface_deformable=props)
    grid = surface_grid(0.9, width, rows=4, columns=30)
    part.visual(mesh_from_geometry(grid, tmp_path / "band.obj"))
    model.interaction("pull_long", "stretch", "band", point=(0.45, 0.0, 0.0), approach=(0, 0, -1))
    model.interaction("lift", "pick", "band", point=(0.0, 0.0, 0.0), approach=(0, 0, -1))
    result = export_object_to_usd(model, tmp_path / "build")
    (measured,) = result.metrics["stretch_parts"]
    assert measured["pull_n"] == pytest.approx(2500 * width * 0.3, rel=1e-6)
    found = [w for w in result.warnings if "Stretch 'pull_long'" in w]
    assert bool(found) == warned
    if warned:
        assert "450 N" in found[0] and "not on a whole garment" in found[0]


def test_a_fold_listed_for_a_standing_sheet_is_reported(tmp_path: Path) -> None:
    towel = _towel(tmp_path)
    towel.action_tests("fold")
    assert not [m for m in action_test_warnings(towel, asset_root=tmp_path) if "shell" in m]
    # The same sheet standing 0.3 m tall over its 0.5 m, like a tote's side, is no open sheet.
    model = ArticulatedObject("tote", base_mode=BaseMode.FLOATING, assets=tmp_path)
    side = model.part("side", body_model=BodyModel.SURFACE_DEFORMABLE, surface_deformable=_cloth())
    grid = surface_grid(0.5, 0.3, rows=6, columns=10)
    grid.vertices = [(x, 0.0, y + 0.15) for x, y, _ in grid.vertices]
    side.visual(mesh_from_geometry(grid, tmp_path / "side.obj"))
    model.interaction("corner", "pick", "side", point=(0.25, 0.0, 0.3), approach=(0, 1, 0))
    model.action_tests("fold")
    (found,) = [m for m in action_test_warnings(model, asset_root=tmp_path) if "shell" in m]
    assert "stands 300 mm tall over 500 mm" in found


def test_place_in_constants_match_the_eval() -> None:
    from sdk._core import action_tests
    from usdcraft.simulation.eval import declared, protocol

    assert protocol.PROBES["place_in"].params["block_m"] == action_tests.PLACE_IN_BLOCK_M
    assert declared.RECEIVE_MAX_TILT_DEG == action_tests.RECEIVE_MAX_TILT_DEG
    assert declared.RECEIVE_MARGIN_M == action_tests.RECEIVE_MARGIN_M


@pytest.mark.parametrize(
    ("extent", "approach", "fits"),
    [
        (Extent.disk(0.028), (0, 0, -1), False),  # an egg carton's cell, 56 mm across
        (Extent.disk(0.04), (0, 0, -1), True),
        (Extent.rect((0.26, 0.16), axis=(1, 0, 0)), (0, 0, -1), True),
        (Extent.rect((0.26, 0.06), axis=(1, 0, 0)), (0, 0, -1), False),  # a slot
        (Extent.disk(0.06), (1, 0, 0), False),  # a side opening
    ],
)
def test_place_in_needs_a_receive_its_block_fits(
    extent: Extent, approach: tuple[float, float, float], fits: bool
) -> None:
    model = _chest()
    model.interaction("fill", "receive", "body", point=(0, 0, 0.2), approach=approach,
                      extent=extent)  # fmt: skip
    model.action_tests("place_in")
    errors = action_test_errors(model)
    assert (errors == []) is fits
    if not fits:
        assert "action test 'place_in' drops a 40 mm block" in errors[0]
        assert "at least 77 mm across" in errors[0] and "fill (" in errors[0]
        assert "take 'place_in' out" in errors[0] and "never enlarge" in errors[0]
