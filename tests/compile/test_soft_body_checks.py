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

"""The simulation-free ``check_generation_*`` checks for soft bodies and sibling links."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from sdk import (
    ArticulatedObject,
    ArticulationType,
    BaseMode,
    BodyModel,
    Box,
    Cylinder,
    ExtrudeGeometry,
    Inertial,
    MeshGeometry,
    MotionLimits,
    MotionProperties,
    NewtonSurfaceProperties,
    Origin,
    PhysxJointFriction,
    PhysxSurfaceProperties,
    RigidBodyProperties,
    SurfaceDeformableProperties,
    SurfaceFold,
    TestContext,
    mesh_from_geometry,
    surface_grid,
)
from sdk._core._deformable_checks import (
    jointed_accessory_findings,
    loose_contents_findings,
    stacked_layer_findings,
)
from sdk._core.deformable import fold_surface_points
from usdcraft.compile.physics_checks import (
    GENERATION_INSIDE_OUT_SURFACE_CHECK,
    GENERATION_JOINTED_ACCESSORY_PINS_CHECK,
    GENERATION_REPEATED_VISUAL_CHECK,
    GENERATION_SIBLING_LINK_CONTACT_CHECK,
    GENERATION_SOFT_BAG_LOOSE_CONTENTS_CHECK,
    GENERATION_SURFACE_STACKED_LAYERS_CHECK,
    _check_generation_deformable_bodies,
    _check_generation_inside_out_surface,
    _check_generation_repeated_visual,
    _check_generation_sibling_link_contact,
    deformable_check_measurements,
    measure_sibling_link_contacts,
)


def cloth(
    *, rest_offset: float = 0.001, bend_stiffness: float = 0.0
) -> SurfaceDeformableProperties:
    return SurfaceDeformableProperties(
        thickness=0.002,
        density=250,
        youngs_modulus=100000,
        poissons_ratio=0.3,
        provenance="assumed",
        physx=PhysxSurfaceProperties(
            bend_stiffness=bend_stiffness,
            elasticity_damping=0.005,
            bend_damping=0,
            static_friction=0.25,
            dynamic_friction=0.25,
            rest_offset=rest_offset,
            contact_offset=2 * rest_offset,
        ),
        newton=NewtonSurfaceProperties(
            tri_ke=76.923,
            tri_ka=65.934,
            tri_kd=0,
            edge_ke=0,
            edge_kd=0,
            particle_radius=0.0015,
            contact_ke=1000,
            contact_kd=0.1,
            friction=0.25,
        ),
    )


def rigid_box(model: ArticulatedObject, name: str, size: float, xyz: tuple[float, ...]):
    part = model.part(
        name,
        inertial=Inertial.from_geometry(Box((size, size, size)), mass=0.004),
        rigid_body=RigidBodyProperties(),
    )
    part.visual(Box((size, size, size)), origin=Origin(xyz=xyz))
    return part


def hinge(model: ArticulatedObject, name: str, parent: str, child: str, xyz=(0.0, 0.0, 0.0)):
    model.articulation(
        name,
        ArticulationType.REVOLUTE,
        parent,
        child,
        origin=Origin(xyz=xyz),
        axis=(0.0, 1.0, 0.0),
        motion_limits=MotionLimits(effort=1.0, velocity=1.0, lower=-1.0, upper=1.0),
        motion_properties=MotionProperties(damping=0.01, friction=0.0),
        physx_joint_resistance=PhysxJointFriction(
            static_friction_effort=0.01,
            dynamic_friction_effort=0.005,
            viscous_friction_coefficient=0.0,
        ),
    )


def open_bag(tmp_path: Path, *, contents: tuple[float, float, float] | None) -> ArticulatedObject:
    """A 20 cm limp cloth tube standing open on the ground, with a ball resting inside when
    ``contents`` gives its centre."""

    rings, around, radius, height = 11, 24, 0.06, 0.2
    vertices = [
        (
            radius * math.cos(2 * math.pi * j / around),
            radius * math.sin(2 * math.pi * j / around),
            height * i / (rings - 1),
        )
        for i in range(rings)
        for j in range(around)
    ]
    faces = []
    for i in range(rings - 1):
        for j in range(around):
            a, b = i * around + j, i * around + (j + 1) % around
            faces += [(a, b, b + around), (a, b + around, a + around)]
    model = ArticulatedObject("bag", base_mode=BaseMode.FLOATING, assets=tmp_path)
    bag = model.part("bag", body_model=BodyModel.SURFACE_DEFORMABLE, surface_deformable=cloth())
    bag.visual(
        mesh_from_geometry(MeshGeometry(vertices=vertices, faces=faces), tmp_path / "bag.obj")
    )
    if contents is not None:
        potato = rigid_box(model, "potato", 0.04, (0.0, 0.0, 0.0))
        model.articulation(
            "potato_loose", ArticulationType.FLOATING, "bag", potato, origin=Origin(xyz=contents)
        )
    return model


def test_loose_contents_in_a_free_standing_bag_warn(tmp_path: Path) -> None:
    def measured(contents):
        (item,) = deformable_check_measurements(
            open_bag(tmp_path, contents=contents), asset_root=tmp_path
        )["loose_contents"]
        return item

    inside = measured((0.0, 0.0, 0.03))
    assert inside["free_standing"] and inside["contents"] == ["potato"]
    (finding,) = loose_contents_findings([inside])
    assert "'potato'" in finding and "spills" in finding
    # A ball beside the bag is not its contents, and an empty bag only stands.
    assert measured((0.2, 0.0, 0.03))["contents"] == []
    assert not loose_contents_findings([measured(None)])
    # A bag that holds its own shape does not slump.
    assert not loose_contents_findings([{**inside, "free_standing": False}])

    model = open_bag(tmp_path, contents=(0.0, 0.0, 0.03))
    ctx = TestContext(model)
    _check_generation_deformable_bodies(ctx, model, asset_root=tmp_path)
    assert [
        w for w in ctx.report().warnings if w.startswith(GENERATION_SOFT_BAG_LOOSE_CONTENTS_CHECK)
    ]


def test_the_free_standing_warning_starts_at_eight_bending_lengths() -> None:
    from sdk._core._surface_diagnostics import surface_free_standing

    def diagnostics(height: float) -> dict:
        return {
            "rest_height_m": height,
            "physx_solver": {"gravity_bending_length_m": 0.0366, "self_supporting": False},
        }

    # The 333 mm briefcase on a 36.6 mm bending length (9.1 times) rocked over in PhysX.
    assert surface_free_standing(diagnostics(0.333))
    assert not surface_free_standing(diagnostics(0.28))
    assert not surface_free_standing(diagnostics(0.333), held_by_m=0.2)


def folded_sheet(tmp_path: Path, *, rest_offset: float, gap: float) -> ArticulatedObject:
    """A 16 cm sheet on a 1 cm grid drawn folded twice into four layers ``2 * gap`` apart."""

    grid = surface_grid(0.16, 0.16, rows=16, columns=16)
    folds = (
        SurfaceFold(crease=(0.0, 0.0), toward=(1.0, 0.0), radius=gap),
        SurfaceFold(crease=(0.0, 0.0), toward=(0.0, 1.0), radius=gap),
    )
    points = fold_surface_points(np.asarray(grid.vertices, dtype=float), folds)
    model = ArticulatedObject("blanket", base_mode=BaseMode.FLOATING, assets=tmp_path)
    sheet = model.part(
        "film",
        body_model=BodyModel.SURFACE_DEFORMABLE,
        surface_deformable=cloth(rest_offset=rest_offset),
    )
    folded = MeshGeometry(vertices=points.tolist(), faces=[tuple(f) for f in grid.faces])
    sheet.visual(mesh_from_geometry(folded, tmp_path / f"film_{rest_offset}.obj"))
    return model


def test_stacked_layers_at_a_tiny_rest_offset_fail(tmp_path: Path) -> None:
    def report(model: ArticulatedObject):
        ctx = TestContext(model)
        _check_generation_deformable_bodies(ctx, model, asset_root=tmp_path)
        return ctx.report()

    stacked = folded_sheet(tmp_path, rest_offset=0.0002, gap=0.0001)
    (item,) = deformable_check_measurements(stacked, asset_root=tmp_path)["stacked_layers"]
    assert item["rest_offset_to_edge"] < 0.1 and item["stacked_share"] > 0.5
    result = report(stacked)
    assert GENERATION_SURFACE_STACKED_LAYERS_CHECK in result.checks and not result.passed
    assert "overflows its contact buffer" in str(result.failures)
    # The same four layers at rest_offset 0.3x the edge, and a flat sheet at the tiny offset, pass.
    assert report(folded_sheet(tmp_path, rest_offset=0.003, gap=0.003)).passed
    flat = folded_sheet(tmp_path, rest_offset=0.0002, gap=0.0001)
    flat.parts[0].visuals[0].geometry = mesh_from_geometry(
        surface_grid(0.16, 0.16, rows=16, columns=16), tmp_path / "flat.obj"
    )
    assert report(flat).passed


def test_stacked_layer_findings_need_both_a_tiny_offset_and_many_stacked_nodes() -> None:
    base = {
        "surface": "film",
        "nodes": 1000,
        "median_edge_m": 0.0088,
        "rest_offset_to_edge": 0.0068,
        "stacked_pairs": 900,
        "stacked_nodes": 980,
        "stacked_share": 0.98,
    }
    assert stacked_layer_findings([base])
    assert not stacked_layer_findings([{**base, "rest_offset_to_edge": 0.12}])
    assert not stacked_layer_findings([{**base, "stacked_nodes": 10, "stacked_share": 0.01}])


def cloth_with_pull(tmp_path: Path, *, size: float, tab: bool) -> ArticulatedObject:
    """A flat cloth with a rigid pull of ``size`` sunk at its centre, carrying a tab on a hinge."""

    model = ArticulatedObject("pouch", base_mode=BaseMode.FLOATING, assets=tmp_path)
    sheet = model.part(
        "leather", body_model=BodyModel.SURFACE_DEFORMABLE, surface_deformable=cloth()
    )
    sheet.visual(
        mesh_from_geometry(surface_grid(0.2, 0.2, rows=20, columns=20), tmp_path / "leather.obj")
    )
    rigid_box(model, "pull", size, (0.0, 0.0, 0.0))
    model.articulation("pull_sewn", ArticulationType.FIXED, "leather", "pull")
    if tab:
        rigid_box(model, "tab", 0.004, (0.0, 0.0, 0.004))
        hinge(model, "tab_swing", "pull", "tab", xyz=(0.0, 0.0, 0.004))
    return model


def test_a_jointed_accessory_on_a_few_nodes_warns(tmp_path: Path) -> None:
    def warnings(model: ArticulatedObject) -> list[str]:
        ctx = TestContext(model)
        _check_generation_deformable_bodies(ctx, model, asset_root=tmp_path)
        return [
            w
            for w in ctx.report().warnings
            if w.startswith(GENERATION_JOINTED_ACCESSORY_PINS_CHECK)
        ]

    small = cloth_with_pull(tmp_path, size=0.002, tab=True)
    (item,) = deformable_check_measurements(small, asset_root=tmp_path)["jointed_accessories"]
    assert 0 < item["pinned_vertices"] <= 3 and item["jointed_children"][0]["child"] == "tab"
    (warning,) = warnings(small)
    assert "'pull'" in warning and "'tab'" in warning
    # Without the hinged tab, or pinning a wide patch of nodes, the fitting is a fitting.
    assert not warnings(cloth_with_pull(tmp_path, size=0.002, tab=False))
    assert not warnings(cloth_with_pull(tmp_path, size=0.04, tab=True))


def test_jointed_accessory_findings_skip_rod_children() -> None:
    item = {
        "part": "knot",
        "deformables": ["swatch"],
        "pinned_vertices": 2,
        "jointed_children": [{"child": "yarn_segment_000", "joint": "yarn_bend", "rod": True}],
    }
    assert not jointed_accessory_findings([item])
    rigid = {"child": "tab", "joint": "swing", "rod": False}
    assert jointed_accessory_findings([{**item, "jointed_children": [rigid]}])


def headband(tmp_path: Path, *, gap: float, welded: bool = False) -> ArticulatedObject:
    """A crown with two bands on hinges whose inner end faces lie ``2 * gap`` apart."""

    model = ArticulatedObject("earmuffs", base_mode=BaseMode.FLOATING, assets=tmp_path)
    rigid_box(model, "crown", 0.01, (0.0, 0.0, 0.02))
    for side, sign in (("left", -1.0), ("right", 1.0)):
        band = model.part(
            f"{side}_band",
            inertial=Inertial.from_geometry(Box((0.04, 0.01, 0.004)), mass=0.02),
            rigid_body=RigidBodyProperties(),
        )
        band.visual(Box((0.04, 0.01, 0.004)), origin=Origin(xyz=(sign * (gap + 0.02), 0, 0)))
        if welded:
            model.articulation(f"{side}_weld", ArticulationType.FIXED, "crown", band.name)
        else:
            hinge(model, f"{side}_spread", "crown", band.name)
    return model


def test_touching_sibling_links_warn(tmp_path: Path) -> None:
    touching = headband(tmp_path, gap=0.0)
    ctx = TestContext(touching)
    (item,) = measure_sibling_link_contacts(ctx, touching)
    assert item["links"] == ["left_band", "right_band"]
    _check_generation_sibling_link_contact(ctx, touching)
    assert [w for w in ctx.report().warnings if w.startswith(GENERATION_SIBLING_LINK_CONTACT_CHECK)]
    # 2 mm apart they do not touch; the crown each band hangs from is its parent.
    apart = headband(tmp_path, gap=0.001)
    assert measure_sibling_link_contacts(TestContext(apart), apart) == []
    # Welded siblings cannot push each other.
    welded = headband(tmp_path, gap=0.0, welded=True)
    assert measure_sibling_link_contacts(TestContext(welded), welded) == []


def test_a_hinged_link_resting_on_a_welded_sibling_is_not_reported(tmp_path: Path) -> None:
    """A book cover hinged to the text block touches the gutter strip welded to that block: only
    the cover moves, so the two rest against each other rather than push."""

    model = ArticulatedObject("book", base_mode=BaseMode.FLOATING, assets=tmp_path)
    rigid_box(model, "block", 0.02, (0.0, 0.0, -0.02))
    rigid_box(model, "gutter", 0.004, (0.0, 0.0, 0.0))
    model.articulation("gutter_glued", ArticulationType.FIXED, "block", "gutter")
    cover = model.part(
        "cover",
        inertial=Inertial.from_geometry(Box((0.04, 0.01, 0.002)), mass=0.01),
        rigid_body=RigidBodyProperties(),
    )
    cover.visual(Box((0.04, 0.01, 0.002)), origin=Origin(xyz=(0.022, 0.0, 0.0)))
    hinge(model, "cover_open", "block", "cover")
    assert measure_sibling_link_contacts(TestContext(model), model) == []


def test_a_pin_drawn_on_both_hinged_parts_warns(tmp_path: Path) -> None:
    """A folding ruler drew each hinge rivet on both segments it joins."""

    def ruler(child_pin_x: float) -> ArticulatedObject:
        model = ArticulatedObject("ruler", base_mode=BaseMode.FLOATING, assets=tmp_path)
        rigid_box(model, "first", 0.01, (0.0, 0.0, 0.0)).visual(
            Cylinder(0.002, 0.001), origin=Origin(xyz=(0.01, 0.0, 0.006)), name="rivet_top"
        )
        rigid_box(model, "second", 0.01, (0.02, 0.0, 0.0)).visual(
            Cylinder(0.002, 0.001), origin=Origin(xyz=(child_pin_x, 0.0, 0.006)), name="rivet"
        )
        hinge(model, "fold", "first", "second", xyz=(0.0, 0.0, 0.0))
        return model

    def warnings(model: ArticulatedObject) -> list[str]:
        ctx = TestContext(model)
        _check_generation_repeated_visual(ctx, model)
        return [w for w in ctx.report().warnings if w.startswith(GENERATION_REPEATED_VISUAL_CHECK)]

    (warning,) = warnings(ruler(0.01))
    assert "'first/rivet_top'" in warning and "'second/rivet'" in warning
    assert warnings(ruler(0.011)) == []


def test_a_visual_seen_from_behind_warns(tmp_path: Path) -> None:
    """A sledgehammer shaft built by hand was wound inward, and a hand truck's toe pan was
    extruded from a profile that crossed itself; both rendered inside out."""

    def asset(geometry: MeshGeometry, name: str) -> ArticulatedObject:
        model = ArticulatedObject("hammer", assets=tmp_path)
        model.part("handle").visual(mesh_from_geometry(geometry, f"{name}.obj"), name=name)
        return model

    def warnings(model: ArticulatedObject) -> list[str]:
        ctx = TestContext(model)
        _check_generation_inside_out_surface(ctx, model, asset_root=tmp_path)
        return [
            w for w in ctx.report().warnings if w.startswith(GENERATION_INSIDE_OUT_SURFACE_CHECK)
        ]

    corners = [(0.0, 0.0, 0.0), (0.02, 0.0, 0.0), (0.0, 0.02, 0.0), (0.0, 0.0, 0.02)]
    faces = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
    (warning,) = warnings(asset(MeshGeometry(corners, [(a, c, b) for a, b, c in faces]), "shaft"))
    assert "of what a camera sees of visual 'handle/shaft'" in warning
    assert warnings(asset(MeshGeometry(corners, faces), "shaft_out")) == []
    # A figure-eight profile: the smaller lobe winds the other way and comes out inside out.
    crossing = [(0.0, 0.0), (0.06, 0.03), (0.06, 0.0), (0.0, 0.01)]
    assert warnings(asset(ExtrudeGeometry(crossing, 0.01), "toe_pan")) != []
    assert (
        warnings(asset(ExtrudeGeometry([(0.0, 0.0), (0.06, 0.0), (0.06, 0.03)], 0.01), "pan")) == []
    )


def _standing_warning(warnings: list[str]) -> bool:
    return any("with nothing holding it" in w for w in warnings)


@pytest.mark.slow
def test_a_cover_bonded_onto_a_foam_volume_parent_is_held(tmp_path: Path) -> None:
    from sdk import VolumeDeformableProperties
    from sdk._core._usd_export import export_object_to_usd

    def model(bonded: bool) -> ArticulatedObject:
        bag = open_bag(tmp_path, contents=None)
        foam = bag.part(
            "foam",
            body_model=BodyModel.VOLUME_DEFORMABLE,
            volume_deformable=VolumeDeformableProperties.preset("soft_foam", mass=0.1),
        )
        import trimesh

        box = trimesh.creation.box((0.1, 0.1, 0.19))
        box.apply_translation((0.0, 0.0, 0.095))
        geometry = MeshGeometry(vertices=box.vertices.tolist(), faces=box.faces.tolist())
        foam.visual(mesh_from_geometry(geometry, tmp_path / "foam.obj"))
        # The foam is the parent, as an Author writes "the cover is bonded to the padding".
        kind = ArticulationType.FIXED if bonded else ArticulationType.FLOATING
        bag.articulation("bonded", kind, "foam", "bag")
        return bag

    assert not _standing_warning(export_object_to_usd(model(True), tmp_path / "held").warnings)
    assert _standing_warning(export_object_to_usd(model(False), tmp_path / "loose").warnings)


def test_a_sheet_hung_over_a_mounted_rod_is_held(tmp_path: Path) -> None:
    from sdk._core._usd_export import export_object_to_usd

    def model(mounted: bool) -> ArticulatedObject:
        bag = open_bag(tmp_path, contents=None)
        rod = rigid_box(bag, "rod", 0.01, (0.0, 0.0, 0.0))
        rod.visuals.clear()
        rod.visual(Box((0.3, 0.01, 0.01)), origin=Origin(xyz=(0.0, 0.0, 0.205)))
        bag.articulation("hung", ArticulationType.FLOATING, "bag", rod)
        if mounted:
            bag.mount("rod", reason="wall brackets hold the rod")
        return bag

    assert not _standing_warning(export_object_to_usd(model(True), tmp_path / "hung").warnings)
    assert _standing_warning(export_object_to_usd(model(False), tmp_path / "loose").warnings)


def _surface_on_volume(surface, volume, holding, vertices, *, rigid=False):
    return {
        "articulation": f"{surface}_to_{volume}",
        "deformable": volume,
        "other": surface,
        "counted_part": surface,
        "holding_vertices": holding,
        "holding_offset_m": 0.0015,
        "deformable_vertices": vertices,
        "rigid_partner": rigid,
    }


def test_a_strap_hanging_off_a_volume_by_its_ends_is_reported() -> None:
    from sdk._core._deformable_checks import measure_straps_on_volumes, strap_on_volume_findings

    measured = measure_straps_on_volumes(
        [
            _surface_on_volume("carry_strap", "pillow", 12, 120),
            _surface_on_volume("cover", "pillow", 900, 1000),
        ]
    )
    findings = strap_on_volume_findings(measured)
    assert len(findings) == 1 and "'carry_strap'" in findings[0] and "RIGID" in findings[0]


def test_a_strap_with_a_rigid_fitting_is_not_reported() -> None:
    from sdk._core._deformable_checks import measure_straps_on_volumes, strap_on_volume_findings

    rigid = {
        "articulation": "buckle",
        "deformable": "carry_strap",
        "other": "buckle",
        "counted_part": "carry_strap",
        "holding_vertices": 8,
        "holding_offset_m": 0.004,
        "deformable_vertices": 120,
        "rigid_partner": True,
    }
    measured = measure_straps_on_volumes(
        [_surface_on_volume("carry_strap", "pillow", 12, 120), rigid]
    )
    assert strap_on_volume_findings(measured) == []


def test_a_handle_whose_tabs_fill_less_than_a_grid_cell_is_reported() -> None:
    from sdk._core._deformable_checks import handle_anchor_findings

    measured = [
        {"part": "carry_loop", "volumes": ["pouf"], "grid_nodes": 0.3, "cell_m": 0.045},
        {"part": "handle", "volumes": ["sandbag"], "grid_nodes": 4.8, "cell_m": 0.025},
    ]
    findings = handle_anchor_findings(measured)
    assert len(findings) == 1 and "'carry_loop'" in findings[0] and "45 mm" in findings[0]


def test_a_rigid_fitting_under_one_grid_cell_is_reported() -> None:
    from sdk._core._deformable_checks import fitting_anchor_findings

    measured = [
        {"part": "eye", "volumes": ["dino"], "grid_nodes": 0.06, "cell_m": 0.02},
        {"part": "buckle", "volumes": ["bag"], "grid_nodes": 2.0, "cell_m": 0.02},
    ]
    findings = fitting_anchor_findings(measured)
    assert len(findings) == 1 and "'eye'" in findings[0] and "20 mm" in findings[0]


def test_light_links_and_heavy_mimic_followers_are_reported() -> None:
    from types import SimpleNamespace

    from sdk._core.types import Inertia, Inertial
    from usdcraft.compile.physics_checks import light_link_findings

    def part(name: str, mass: float, i: float) -> SimpleNamespace:
        return SimpleNamespace(
            name=name, inertial=Inertial(mass=mass, inertia=Inertia(i, 0, 0, i, 0, i))
        )

    def joint(name: str, kind: str, child: str, mimic: object = None) -> SimpleNamespace:
        return SimpleNamespace(
            name=name, articulation_type=kind, child=child, axis=(0, 0, 1), mimic=mimic, meta={}
        )

    model = SimpleNamespace(
        parts=[part("pin", 7e-6, 1e-12), part("jaw", 0.05, 1e-5), part("screw", 0.02, 1e-4)],
        articulations=[
            joint("pin_slide", "prismatic", "pin"),
            joint("jaw_travel", "prismatic", "jaw"),
            joint(
                "screw_turn",
                "revolute",
                "screw",
                SimpleNamespace(joint="jaw_travel", multiplier=1257.0),
            ),
        ],
    )
    findings = light_link_findings(model)
    assert any("'pin_slide'" in f and "0.007 g" in f for f in findings)
    assert any("'screw_turn'" in f and "'jaw_travel'" in f for f in findings)
