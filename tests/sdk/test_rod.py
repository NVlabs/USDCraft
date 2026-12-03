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

import numpy as np
import pytest
import trimesh

from sdk import (
    ArticulatedObject,
    ArticulationType,
    BaseMode,
    Box,
    Inertial,
    Origin,
    RigidBodyProperties,
    RodEnd,
    RodLinks,
    RodProperties,
    ValidationError,
    add_rod,
)
from sdk._core.geometry_qc import compute_part_world_transforms
from sdk._core.rod import REFERENCE_DT, TARGET_OMEGA_DT, rod_resolution

CENTERLINE = [(0, 0, 0), (0.03, 0, 0.08), (-0.03, 0, 0.16), (0.02, 0, 0.24), (0, 0, 0.30)]


def properties(**changes: float) -> RodProperties:
    values = dict(
        radius=0.002,
        linear_density=0.03,
        bending_stiffness=20e6 * math.pi * 0.002**4 / 4,
        provenance="assumed",
    )
    values.update(changes)
    return RodProperties(**values)  # type: ignore[arg-type]


def plug(model: ArticulatedObject, name: str):
    shell = Box((0.012, 0.0065, 0.028))
    part = model.part(
        name,
        inertial=Inertial.from_geometry(shell, mass=0.003, origin=Origin(xyz=(0, 0, -0.014))),
        rigid_body=RigidBodyProperties(),
    )
    part.visual(shell, origin=Origin(xyz=(0, 0, -0.014)))
    return part


def usb_cable(links: RodLinks | None = None, **changes: float):
    model = ArticulatedObject("usb_cable", base_mode=BaseMode.FLOATING)
    plug(model, "plug_a")
    plug(model, "plug_b")
    rod = add_rod(
        model,
        "cable",
        centerline=CENTERLINE,
        props=properties(**changes),
        start=RodEnd("plug_a"),
        end=RodEnd("plug_b"),
        links=links,
    )
    return model, rod


def test_resolution_follows_the_gravity_bending_length() -> None:
    props = properties()
    count, gravity_length = rod_resolution(props, 0.3)
    expected = (props.bending_stiffness / (props.linear_density * 9.81)) ** (1 / 3)
    assert gravity_length == pytest.approx(expected)
    assert count == math.ceil(0.3 / (expected / 2))
    # A stiff rod still bends through six segments of at most 25 radii; a floppy one is capped
    # at 64; a short one keeps segments of at least four radii.
    assert rod_resolution(properties(bending_stiffness=10.0), 0.3)[0] == 6
    assert rod_resolution(properties(bending_stiffness=10.0), 1.0)[0] == 20
    assert rod_resolution(properties(bending_stiffness=10.0), 0.03)[0] == 4
    assert rod_resolution(properties(bending_stiffness=1e-9, radius=1e-4), 5.0)[0] == 64


def test_usb_cable_places_the_end_plug_and_clamps_the_start() -> None:
    model, rod = usb_cable()
    model.validate(strict=True)
    assert len(rod.joints) == len(rod.parts) + 1
    assert all(j.articulation_type == ArticulationType.SPHERICAL for j in rod.joints)
    transforms = compute_part_world_transforms(model, {})
    first = np.asarray(transforms[rod.parts[0].name])
    np.testing.assert_allclose(first[:3, 2], (0, 0, 1), atol=0.02)  # leaves plug_a along +Z
    last = np.asarray(transforms[rod.parts[-1].name])
    tip = last[:3, 3] + last[:3, 2] * rod.parts[-1].meta["usdcraft:segmentLength"]
    plug_b = np.asarray(transforms["plug_b"])
    np.testing.assert_allclose(plug_b[:3, 3], tip, atol=1e-6)
    np.testing.assert_allclose(plug_b[:3, 2], -last[:3, 2], atol=1e-6)  # faces back along the rod


def test_end_joints_are_twice_as_stiff_and_armature_meets_the_step() -> None:
    _, rod = usb_cable()
    springs = [j.meta["usdcraft:rodJoint"] for j in rod.joints]
    interior = props_bend = properties().bending_stiffness / rod.segment_length
    assert springs[0]["bend_stiffness_n_m_rad"] == pytest.approx(2 * props_bend)
    assert springs[-1]["bend_stiffness_n_m_rad"] == pytest.approx(2 * props_bend)
    assert springs[1]["bend_stiffness_n_m_rad"] == pytest.approx(interior)
    assert springs[0]["end_joint"] and not springs[1]["end_joint"]
    for spring in springs:
        omega = math.sqrt(spring["bend_stiffness_n_m_rad"] / spring["armature_kg_m2"])
        assert omega * REFERENCE_DT == pytest.approx(TARGET_OMEGA_DT)


def test_rod_keeps_the_cable_layout_for_holds() -> None:
    model, rod = usb_cable()
    hold = model.interaction("pinch_cord", "pick", "cable", at=0.17, approach=(1, 0, 0))
    assert hold.part in {part.name for part in rod.parts}
    assert sum(p.inertial.mass for p in rod.parts) == pytest.approx(0.03 * rod.length)


def test_rod_rejects_bad_ends_and_centerlines() -> None:
    model = ArticulatedObject("bad", base_mode=BaseMode.FLOATING)
    plug(model, "plug_a")
    plug(model, "plug_b")
    with pytest.raises(ValidationError, match="begin at start.exit"):
        add_rod(
            model,
            "c",
            centerline=[(0.05, 0, 0), (0.05, 0, 0.2)],
            props=properties(),
            start=RodEnd("plug_a"),
        )
    with pytest.raises(ValidationError, match="end.exit must be the end Part's own frame"):
        add_rod(
            model,
            "c",
            centerline=CENTERLINE,
            props=properties(),
            start=RodEnd("plug_a"),
            end=RodEnd("plug_b", exit=Origin(xyz=(0, 0, 0.01))),
        )
    with pytest.raises(ValidationError, match="doubles back"):
        add_rod(
            model,
            "c",
            centerline=[(0, 0, 0), (0, 0, 0.1), (0.002, 0, 0.0)],
            props=properties(bending_stiffness=10.0),
            start=RodEnd("plug_a"),
        )
    with pytest.raises(ValidationError, match="finite and positive"):
        properties(bending_stiffness=-1.0)


def test_rod_review_regressions() -> None:
    # Authored points close to the fitting cannot bend the first segment off its exit axis.
    model = ArticulatedObject("clamp", base_mode=BaseMode.FLOATING)
    plug(model, "plug_a")
    rod = add_rod(
        model,
        "c",
        centerline=[(0, 0, 0), (0.01, 0, 0.002), (0.3, 0, 0.2)],
        props=properties(),
        start=RodEnd("plug_a"),
    )
    first = np.asarray(compute_part_world_transforms(model, {})[rod.parts[0].name])
    assert first[2, 2] > math.cos(0.35)
    # Ending in the start Part closes a loop, which must return to end.exit.
    with pytest.raises(ValidationError, match="must end at end.exit"):
        add_rod(
            model,
            "d",
            centerline=CENTERLINE,
            props=properties(),
            start=RodEnd("plug_a"),
            end=RodEnd("plug_a"),
        )
    with pytest.raises(ValidationError, match="must be a RodEnd"):
        add_rod(model, "e", centerline=[(0, 0, 0), (0.3, 0, 0)], props=properties(), start=None)  # type: ignore[arg-type]
    _, cable = usb_cable()
    springs = [j.meta["usdcraft:rodJoint"] for j in cable.joints]
    assert springs[0]["twist_stiffness_n_m_rad"] == pytest.approx(
        2 * springs[1]["twist_stiffness_n_m_rad"]
    )


def test_rod_keeps_a_tight_bend_next_to_the_fitting() -> None:
    from sdk._core.rod import rod_diagnostics, rod_warnings

    # A hub cable that turns about 90 degrees within 60 mm of its strain relief.
    bend = [(0, 0, 0), (0, 0, 0.012), (0.004, 0, 0.026), (0.012, 0, 0.040), (0.024, 0, 0.052)]
    bend += [(0.038, 0, 0.060), (0.054, 0, 0.065), (0.15, 0, 0.067), (0.25, 0, 0.067)]
    model = ArticulatedObject("hub_lead", base_mode=BaseMode.FLOATING)
    plug(model, "hub")
    props = properties(radius=0.0021, linear_density=0.018)
    rod = add_rod(model, "cable", centerline=bend, props=props, start=RodEnd("hub"))
    assert len(rod.parts) > rod_resolution(props, rod.length)[0]
    transforms = compute_part_world_transforms(model, {})
    nodes = [np.asarray(transforms[part.name])[:3, 3] for part in rod.parts]
    tip = np.asarray(transforms[rod.parts[-1].name])
    nodes.append(tip[:3, 3] + tip[:3, 2] * rod.parts[-1].meta["usdcraft:segmentLength"])
    chain = np.asarray(nodes)
    for point in np.asarray(bend, dtype=float)[2:]:
        pieces = [
            np.linalg.norm(
                point - (a + np.clip((point - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1) * (b - a))
            )
            for a, b in zip(chain[:-1], chain[1:])
        ]
        assert min(pieces) < props.radius
    assert np.asarray(transforms[rod.parts[0].name])[2, 2] > math.cos(0.05)
    (info,) = rod_diagnostics(model)
    assert info["rest_deviation_m"] < props.radius
    assert rod_warnings(model) == []


@pytest.mark.slow
def test_usd_exports_capsules_and_d6_spring_joints(tmp_path) -> None:
    import json

    from pxr import Usd, UsdGeom, UsdPhysics, UsdSkel

    from sdk._core._usd_export import export_object_to_usd

    model, rod = usb_cable()
    result = export_object_to_usd(model, tmp_path / "build")
    stage = Usd.Stage.Open(str(result.usdc_path))
    assert not result.warnings
    capsules = [p for p in stage.Traverse() if p.IsA(UsdGeom.Capsule)]
    assert len(capsules) == len(rod.parts)
    assert not any(p.IsA(UsdGeom.Cylinder) for p in stage.Traverse())
    roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    assert [str(p.GetPath()) for p in roots] == ["/Asset/Links/plug_a"]
    assert roots[0].GetAttribute("physxArticulation:enabledSelfCollisions").Get() is False
    joints = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)]
    assert len(joints) == len(rod.joints) and all(p.GetTypeName() == "PhysicsJoint" for p in joints)
    end = stage.GetPrimAtPath("/Asset/Joints/" + rod.joints[-1].name)
    spring = rod.joints[-1].meta["usdcraft:rodJoint"]
    assert end.GetAttribute("drive:rotY:physics:stiffness").Get() == pytest.approx(
        spring["bend_stiffness_n_m_rad"] * math.pi / 180
    )
    assert end.GetAttribute("physxJoint:armature").Get() == pytest.approx(spring["armature_kg_m2"])
    assert (
        end.GetAttribute("limit:transX:physics:low").Get()
        > end.GetAttribute("limit:transX:physics:high").Get()
    )
    (flexible,) = json.loads(stage.GetDefaultPrim().GetCustomDataByKey("usdcraft:flexibles"))
    assert flexible["representation"] == "rod_capsule_segments"
    assert flexible["end_prim"] == "/Asset/Links/plug_b"
    assert len(flexible["joint_prims"]) == len(rod.joints)
    # The smooth tube is skinned to plug_a, the segments and plug_b and hidden until a runtime
    # drives it; at rest it coincides with the segments' tube pieces.
    skin = stage.GetPrimAtPath(flexible["skin_prim"])
    assert UsdGeom.Imageable(skin).ComputeVisibility() == UsdGeom.Tokens.invisible
    bodies = [str(t) for t in skin.GetRelationship("usdcraft:skinBodies").GetTargets()]
    assert bodies == ["/Asset/Links/plug_a"] + flexible["segment_prims"] + ["/Asset/Links/plug_b"]
    tube = UsdSkel.BindingAPI(stage.GetPrimAtPath(skin.GetPath().AppendChild("Tube")))
    weights = np.asarray(tube.GetJointWeightsPrimvar().Get()).reshape(-1, 2)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    skin_points = np.asarray(UsdGeom.Mesh(tube.GetPrim()).GetPointsAttr().Get())
    cache = UsdGeom.XformCache()
    piece_points = []
    for path in flexible["segment_prims"]:
        name = path.split("/")[-1]
        piece = UsdGeom.Mesh(stage.GetPrimAtPath(f"{path}/Visuals/{name}_body/Geom/mesh"))
        world = np.asarray(cache.GetLocalToWorldTransform(piece.GetPrim()))
        local = np.asarray(piece.GetPointsAttr().Get())
        piece_points.append(local @ world[:3, :3] + world[3, :3])
    pieces = np.concatenate(piece_points)
    gaps = np.linalg.norm(skin_points[:, None] - pieces[None], axis=2)
    # Same surface both ways: every skin point lies on a piece and every piece point on the skin.
    assert gaps.min(axis=1).max() < 1e-5 and gaps.min(axis=0).max() < 1e-5


def test_rod_diagnostics_flag_unit_mistakes_and_light_segments() -> None:
    from sdk._core.rod import rod_diagnostics, rod_warnings

    model, _ = usb_cable()
    (info,) = rod_diagnostics(model)
    assert info["effective_modulus_pa"] == pytest.approx(20e6)
    assert not rod_warnings(model)
    # EI given in N*mm^2 instead of N*m^2, and grams instead of kilograms per metre.
    model, _ = usb_cable(bending_stiffness=2.5e2, linear_density=3e-5)
    messages = " ".join(rod_warnings(model))
    assert "effective modulus" in messages and "bulk density" in messages
    assert rod_diagnostics(model)[0]["light_segments"]
    # Steel spring wire (200 GPa) is a real material, not a unit mistake.
    model, _ = usb_cable(bending_stiffness=200e9 * math.pi * 0.002**4 / 4, linear_density=0.1)
    assert not any("effective modulus" in m for m in rod_warnings(model))


@pytest.mark.slow
def test_only_a_physics_resolution_over_the_cap_warns() -> None:
    from sdk._core.rod import MAX_SEGMENTS, rod_diagnostics, rod_warnings

    # A coiled cord's tight rest bends add segments up to the cap; its physics needs far fewer.
    turns = np.linspace(0.0, 16 * math.pi, 400)
    coil = [(0.012 * math.sin(t), 0.012 * (1 - math.cos(t)), 0.004 * t) for t in turns]
    model = ArticulatedObject("coil", base_mode=BaseMode.FLOATING)
    plug(model, "plug_a")
    rod = add_rod(
        model,
        "cord",
        centerline=[(0.0, 0.0, 0.0), *coil[1:]],
        props=properties(radius=0.0015),
        start=RodEnd("plug_a"),
    )
    assert len(rod.parts) == MAX_SEGMENTS
    (info,) = rod_diagnostics(model)
    assert not info["resolution_capped"]
    assert not any("more than" in message for message in rod_warnings(model))
    # A long, floppy rod needs more segments than the cap allows.
    model, rod = usb_cable(bending_stiffness=1e-9, radius=1e-4)
    assert rod_diagnostics(model)[0]["resolution_capped"]


def test_rod_warns_about_a_cable_softer_than_string() -> None:
    from sdk._core.rod import rod_warnings

    model, _ = usb_cable(bending_stiffness=2e5 * math.pi * 0.002**4 / 4)
    assert "softer than a textile cord" in " ".join(rod_warnings(model))
    model, _ = usb_cable(bending_stiffness=1e6 * math.pi * 0.002**4 / 4)
    assert not any("softer than" in message for message in rod_warnings(model))
    # A chain drawn with links pivots freely, so its 1 MPa is not a mistake.
    model, _ = usb_cable(
        links=RodLinks(pitch=0.008, wire_radius=0.0004),
        bending_stiffness=1e6 * math.pi * 0.002**4 / 4,
    )
    assert not rod_warnings(model)


def jump_rope(modulus: float, radius: float = 0.0006) -> ArticulatedObject:
    """A 2.7 m rope carrying 18 g/m of beads between two 24 g handles."""
    model = ArticulatedObject("jump_rope", base_mode=BaseMode.FLOATING)
    for name in ("handle_a", "handle_b"):
        grip = Box((0.025, 0.025, 0.12))
        part = model.part(
            name,
            inertial=Inertial.from_geometry(grip, mass=0.024, origin=Origin(xyz=(0, 0, -0.06))),
            rigid_body=RigidBodyProperties(),
        )
        part.visual(grip, origin=Origin(xyz=(0, 0, -0.06)))
    add_rod(
        model,
        "rope",
        centerline=[(0, 0, 0), (0, 0, 1.35), (0, 0, 2.7)],
        props=properties(
            radius=radius,
            linear_density=0.018,
            bending_stiffness=modulus * math.pi * radius**4 / 4,
        ),
        start=RodEnd("handle_a"),
        end=RodEnd("handle_b"),
    )
    return model


def test_a_rod_too_limp_for_the_mass_it_swings_is_rejected() -> None:
    from sdk._core.rod import (
        MIN_ARMATURE_INERTIA_RATIO,
        rod_armature_errors,
        rod_armature_ratios,
    )

    model, _ = usb_cable()
    (info,) = rod_armature_ratios(model)
    assert info["ratio"] > 1e-3 and not rod_armature_errors(model)
    # A soft 0.6 mm core carrying heavy beads: the armature its EI gives is about 1e-8 of what
    # its middle joint swings, half the rope and a handle (centre 6 cm inside it) on either side.
    limp = jump_rope(1e6)
    (info,) = rod_armature_ratios(limp)
    half = 0.018 * 1.35**3 / 3 + 0.024 * 1.41**2
    assert info["inertia_kg_m2"] == pytest.approx(half, rel=0.05)
    assert info["ratio"] < MIN_ARMATURE_INERTIA_RATIO / 50
    (message,) = rod_armature_errors(limp)
    assert "'rope'" in message and "bending_stiffness" in message
    # Strung beads bend as a bead string of their 2.5 mm radius at 10 MPa.
    assert not rod_armature_errors(jump_rope(1e7, radius=0.0025))


def test_links_draw_a_chain_instead_of_the_tube() -> None:
    with pytest.raises(ValidationError, match="four wire radii"):
        RodLinks(pitch=0.002, wire_radius=0.001)
    _, rod = usb_cable(links=RodLinks(pitch=0.006, wire_radius=0.0005))
    names = [visual.name for part in rod.parts for visual in part.visuals]
    assert not [n for n in names if n.endswith(("_body", "_node"))]
    linked = [part for part in rod.parts if part.visuals]
    assert len(linked) >= len(rod.parts) - 1  # every segment but a short one carries links
    assert all(part.meta["usdcraft:rodLinks"] for part in rod.parts)
    # 0.3 m of rod at a 6 mm pitch: 52 links of 20 x 8 wire vertices each.
    vertices = sum(
        len(trimesh.load(v.geometry.materialized_path, process=False).vertices)
        for p in linked
        for v in p.visuals
    )
    assert vertices == round(rod.length / 0.006) * 160


@pytest.mark.slow
def test_a_linked_rod_exports_no_skinned_tube(tmp_path) -> None:
    import json

    from pxr import Usd

    from sdk._core._usd_export import export_object_to_usd

    model, _ = usb_cable(links=RodLinks(pitch=0.006, wire_radius=0.0005))
    result = export_object_to_usd(model, tmp_path / "build")
    stage = Usd.Stage.Open(str(result.usdc_path))
    assert not stage.GetPrimAtPath("/Asset/Skins").IsValid()
    (flexible,) = json.loads(stage.GetDefaultPrim().GetCustomDataByKey("usdcraft:flexibles"))
    assert "skin_prim" not in flexible


def closed_cord(**changes: float):
    """A 30 cm cord loop in the XZ plane leaving the top of a bead and returning into its bottom."""
    model = ArticulatedObject("cord_loop", base_mode=BaseMode.FLOATING)
    bead = plug(model, "bead")
    radius, half = 0.3 / (2 * math.pi), 0.005 / (0.3 / (2 * math.pi))

    def on_loop(theta: float) -> tuple[float, float, float]:
        return (radius * (1 - math.cos(theta)), 0.0, radius * math.sin(theta))

    points = [on_loop(half + (2 * math.pi - 2 * half) * i / 64) for i in range(65)]
    end_pitch = changes.pop("end_pitch", math.pi - half)
    rod = add_rod(
        model,
        "cord",
        centerline=points,
        props=properties(**changes),
        start=RodEnd(bead, exit=Origin(xyz=points[0], rpy=(0, half, 0))),
        end=RodEnd(bead, exit=Origin(xyz=points[-1], rpy=(0, end_pitch, 0))),
    )
    return model, rod


def test_a_rod_ending_in_its_start_part_closes_a_loop() -> None:
    from scipy.spatial.transform import Rotation

    from sdk._core.rod import rod_diagnostics

    model, rod = closed_cord()
    assert rod.closed
    # The Part tree stays a tree: no joint returns into the bead.
    assert [j.child for j in rod.joints].count("bead") == 0
    assert len(rod.joints) == len(rod.parts)
    closure = rod.parts[-1].meta["usdcraft:rodClosure"]
    assert closure["part"] == "bead" and closure["joint"] == "cord_close"
    assert closure["spring"] == rod.joints[0].meta["usdcraft:rodJoint"]
    # At rest the closing joint's two frames coincide.
    transforms = compute_part_world_transforms(model, {})

    def frame(xyz, rpy) -> np.ndarray:
        result = np.eye(4)
        result[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
        result[:3, 3] = xyz
        return result

    on_segment = transforms[rod.parts[-1].name] @ frame(
        closure["segment_xyz"], closure["segment_rpy"]
    )
    on_bead = transforms["bead"] @ frame(closure["part_xyz"], closure["part_rpy"])
    np.testing.assert_allclose(on_segment, on_bead, atol=1e-9)
    (info,) = rod_diagnostics(model)
    assert info["closed"] is True


def test_a_closed_rod_needs_five_times_the_armature_margin() -> None:
    from sdk._core.rod import (
        MIN_ARMATURE_INERTIA_RATIO,
        MIN_CLOSED_ROD_ARMATURE_INERTIA_RATIO,
        rod_armature_errors,
        rod_armature_ratios,
    )

    def loop(modulus: float):
        model, _ = closed_cord(
            radius=0.0003,
            linear_density=0.04,
            bending_stiffness=modulus * math.pi * 0.0003**4 / 4,
        )
        return model

    # A heavy 0.6 mm cord loop at 0.3 MPa clears the open-rod threshold but not the closed one,
    # like a pearl necklace that diverged at 2.6e-6.
    limp = loop(3e5)
    (info,) = rod_armature_ratios(limp)
    assert info["closed"] is True
    assert MIN_ARMATURE_INERTIA_RATIO < info["ratio"] < MIN_CLOSED_ROD_ARMATURE_INERTIA_RATIO
    (message,) = rod_armature_errors(limp)
    assert message.startswith("Closed rod 'cord'") and "5e-06 needed" in message
    assert not rod_armature_errors(loop(2e6))
    # An open rod keeps 1e-6.
    model, _ = usb_cable()
    assert rod_armature_ratios(model)[0]["closed"] is False


def test_a_closed_rod_must_return_into_its_start_part() -> None:
    with pytest.raises(ValidationError, match="must end at end.exit"):
        model = ArticulatedObject("loop", base_mode=BaseMode.FLOATING)
        plug(model, "bead")
        add_rod(
            model,
            "cord",
            centerline=CENTERLINE,
            props=properties(),
            start=RodEnd("bead"),
            end=RodEnd("bead", exit=Origin(xyz=(0.0, 0.0, -0.01))),
        )
    with pytest.raises(ValidationError, match="enters 'bead'"):
        closed_cord(end_pitch=0.0)


def two_strings():
    """A 30 cm weight held under a bar by two parallel strings 5 cm apart: the first places the
    weight, the second is anchored on it (a marionette's second string)."""
    model = ArticulatedObject("two_strings", base_mode=BaseMode.FLOATING)
    plug(model, "bar")
    plug(model, "weight")
    first = add_rod(
        model,
        "left",
        centerline=[(0, 0, 0), (0, 0, 0.3)],
        props=properties(),
        start=RodEnd("bar"),
        end=RodEnd("weight"),
    )
    # The second string's lower end in the weight's frame (on the first string's tip, +Z back
    # down that string, as the second string arrives).
    weight = np.asarray(compute_part_world_transforms(model, {})["weight"])
    entry = np.linalg.inv(weight) @ np.array([0.05, 0.0, weight[2, 3], 1.0])
    second = add_rod(
        model,
        "right",
        centerline=[(0.05, 0, 0), (0.05, 0, weight[2, 3])],
        props=properties(),
        start=RodEnd("bar", exit=Origin(xyz=(0.05, 0, 0))),
        end=RodEnd("weight", exit=Origin(xyz=tuple(float(v) for v in entry[:3]))),
    )
    return model, first, second


def test_a_rod_ending_in_a_part_of_the_tree_is_anchored_there() -> None:
    from scipy.spatial.transform import Rotation

    model, first, second = two_strings()
    model.validate(strict=True)
    assert not second.closed
    # The weight keeps its one parent, the first string; the second closes onto it.
    assert [j.parent for j in model.articulations if j.child == "weight"] == [first.parts[-1].name]
    closure = second.parts[-1].meta["usdcraft:rodClosure"]
    assert closure["part"] == "weight" and closure["joint"] == "right_close"
    transforms = compute_part_world_transforms(model, {})

    def frame(xyz, rpy) -> np.ndarray:
        result = np.eye(4)
        result[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
        result[:3, 3] = xyz
        return result

    on_segment = transforms[second.parts[-1].name] @ frame(
        closure["segment_xyz"], closure["segment_rpy"]
    )
    on_weight = transforms["weight"] @ frame(closure["part_xyz"], closure["part_rpy"])
    np.testing.assert_allclose(on_segment, on_weight, atol=1e-9)
    # The anchored end must meet its exit, given in the end Part's frame.
    with pytest.raises(ValidationError, match="must end at end.exit"):
        add_rod(
            model,
            "short",
            centerline=[(-0.05, 0, 0), (-0.05, 0, 0.2)],
            props=properties(),
            start=RodEnd("bar", exit=Origin(xyz=(-0.05, 0, 0))),
            end=RodEnd("weight", exit=Origin(xyz=(-0.05, 0, 0.1))),
        )


@pytest.mark.slow
def test_an_anchored_rod_exports_its_closing_joint_into_the_end_part(tmp_path) -> None:
    import json

    from pxr import Usd, UsdPhysics

    from sdk._core._usd_export import export_object_to_usd

    model, _, _ = two_strings()
    result = export_object_to_usd(model, tmp_path / "build")
    stage = Usd.Stage.Open(str(result.usdc_path))
    joint = UsdPhysics.Joint(stage.GetPrimAtPath("/Asset/Joints/right_close"))
    assert joint.GetExcludeFromArticulationAttr().Get() is True
    assert [str(t) for t in joint.GetBody1Rel().GetTargets()] == ["/Asset/Links/weight"]
    flexibles = {
        f["name"]: f
        for f in json.loads(stage.GetDefaultPrim().GetCustomDataByKey("usdcraft:flexibles"))
    }
    assert flexibles["right"]["end_prim"] == "/Asset/Links/weight"
    assert "closed" not in flexibles["right"]
    assert flexibles["left"]["end_prim"] == "/Asset/Links/weight"


@pytest.mark.slow
def test_a_closed_rod_exports_a_loop_joint_outside_the_articulation(tmp_path) -> None:
    import json

    from pxr import Usd, UsdPhysics

    from sdk._core._usd_export import export_object_to_usd

    model, rod = closed_cord()
    result = export_object_to_usd(model, tmp_path / "build")
    stage = Usd.Stage.Open(str(result.usdc_path))
    assert not result.warnings
    roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    assert [str(p.GetPath()) for p in roots] == ["/Asset/Links/bead"]
    loop = stage.GetPrimAtPath("/Asset/Joints/cord_close")
    joint = UsdPhysics.Joint(loop)
    assert joint.GetExcludeFromArticulationAttr().Get() is True
    assert joint.GetCollisionEnabledAttr().Get() is False
    assert [str(t) for t in joint.GetBody1Rel().GetTargets()] == ["/Asset/Links/bead"]
    spring = rod.parts[-1].meta["usdcraft:rodClosure"]["spring"]
    assert loop.GetAttribute("drive:rotY:physics:stiffness").Get() == pytest.approx(
        spring["bend_stiffness_n_m_rad"] * math.pi / 180
    )
    (flexible,) = json.loads(stage.GetDefaultPrim().GetCustomDataByKey("usdcraft:flexibles"))
    assert flexible["closed"] is True
    assert flexible["end_prim"] == "/Asset/Links/bead"
    assert flexible["joint_prims"][-1] == "/Asset/Joints/cord_close"


def test_an_end_fitting_with_its_own_parts_is_placed_at_the_rod_tip() -> None:
    # A keychain clasp that carries its gate is a fresh end fitting, not a Part of the tree.
    model = ArticulatedObject("clasp_chain", base_mode=BaseMode.FLOATING)
    plug(model, "figure")
    plug(model, "clasp")
    plug(model, "gate")
    model.articulation("gate_mount", "fixed", "clasp", "gate")
    rod = add_rod(
        model,
        "chain",
        centerline=CENTERLINE,
        props=properties(),
        start=RodEnd("figure"),
        end=RodEnd("clasp"),
    )
    assert "usdcraft:rodClosure" not in rod.parts[-1].meta
    assert [j.parent for j in model.articulations if j.child == "clasp"] == [rod.parts[-1].name]
    model.validate(strict=True)


@pytest.mark.slow
def test_a_rod_with_self_contact_collides_with_itself_beyond_its_near_neighbours(
    tmp_path,
) -> None:
    from pxr import Usd, UsdPhysics

    from sdk._core._usd_export import ROD_SELF_CONTACT_OFFSET_M, export_object_to_usd

    def physx_stage(**changes: object):
        model, rod = usb_cable(**changes)  # type: ignore[arg-type]
        result = export_object_to_usd(model, tmp_path / str(len(changes)))
        return Usd.Stage.Open(str(result.usdc_path)), rod, result

    stage, rod, _ = physx_stage()
    root = next(p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI))
    assert root.GetAttribute("physxArticulation:enabledSelfCollisions").Get() is False
    stage, rod, result = physx_stage(self_contact=True)
    root = next(p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI))
    assert root.GetAttribute("physxArticulation:enabledSelfCollisions").Get() is True
    names = ["plug_a", *(p.name for p in rod.parts), "plug_b"]

    def filtered(name: str) -> set[str]:
        rel = UsdPhysics.FilteredPairsAPI(stage.GetPrimAtPath(f"/Asset/Links/{name}"))
        return {str(t).rsplit("/", 1)[-1] for t in rel.GetFilteredPairsRel().GetTargets()}

    # Each body is filtered against the next two along the rod, fittings included.
    for i, name in enumerate(names[:-1]):
        assert set(names[i + 1 : i + 3]) <= filtered(name)
        assert not set(names[i + 3 :]) & filtered(name)
    capsules = [
        p
        for p in Usd.PrimRange(stage.GetPrimAtPath(f"/Asset/Links/{rod.parts[3].name}"))
        if p.HasAPI(UsdPhysics.CollisionAPI)
    ]
    assert capsules
    assert capsules[0].GetAttribute("physxCollision:contactOffset").Get() == pytest.approx(
        ROD_SELF_CONTACT_OFFSET_M
    )
    assert capsules[0].GetAttribute("physxCollision:restOffset").Get() == 0.0
    assert not [w for w in result.warnings if "self_contact" in w]


def test_rod_self_contact_must_be_a_flag() -> None:
    with pytest.raises(ValidationError, match="self_contact"):
        properties(self_contact="yes")  # type: ignore[arg-type]


def test_neighbouring_segments_of_a_thick_bent_rod_do_not_count_as_overlap() -> None:
    from sdk import TestContext

    # A 6 mm chain hanging in a tight U under its ring: neighbouring capsules overlap at bends.
    model = ArticulatedObject("thick_u", base_mode=BaseMode.FLOATING)
    plug(model, "ring")
    u = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.05), (0.03, 0.0, 0.09), (0.07, 0.0, 0.09), (0.1, 0.0, 0.05)]
    add_rod(model, "chain", centerline=u, props=properties(radius=0.006), start=RodEnd("ring"))
    ctx = TestContext(model)
    ctx.fail_if_parts_overlap_in_current_pose()
    report = ctx.report()
    assert report.passed, report.failures
    assert not [w for w in report.warnings if "allowed by justification" in w]


def test_a_soft_cord_bearing_a_heavy_end_gets_more_damping_and_armature(tmp_path) -> None:
    from pxr import Usd

    from sdk._core._usd_export import export_object_to_usd
    from sdk._core.rod import (
        HEAVY_LOAD_DAMPING_FACTOR,
        HEAVY_LOAD_FACTOR,
        HEAVY_LOAD_RATIO,
        LOAD_BEARING_FACTOR,
        LOAD_BEARING_MAX_JOINT_VELOCITY_DEG_S,
        rod_load_ratios,
    )

    # The 20 MPa USB cable with 3 g plugs bears its plugs on its own stiffness: unchanged.
    model, _ = usb_cable()
    (info,) = rod_load_ratios(model)
    assert info["ratio"] < 1 and info["factor"] == 1.0
    # A 1 MPa cord of the same size carrying a 75 g weight bends under it at every joint.
    model, rod = usb_cable(bending_stiffness=1e6 * math.pi * 0.002**4 / 4)
    model.get_part("plug_b").inertial = Inertial.from_geometry(Box((0.04, 0.04, 0.04)), mass=0.075)
    (info,) = rod_load_ratios(model)
    assert 1 < info["ratio"] < HEAVY_LOAD_RATIO and info["tier"] == 1
    assert info["factor"] == info["damping_factor"] == LOAD_BEARING_FACTOR
    assert info["assembly_kg"]["plug_b"] == pytest.approx(0.075)
    result = export_object_to_usd(model, tmp_path / "build")
    stage = Usd.Stage.Open(str(result.usdc_path))
    for joint in (rod.joints[0], rod.joints[len(rod.joints) // 2]):
        spring = joint.meta["usdcraft:rodJoint"]
        assert "load_factor" not in spring  # the author's model is left as written
        prim = stage.GetPrimAtPath("/Asset/Joints/" + joint.name)
        per_degree = math.pi / 180
        assert prim.GetAttribute("drive:rotY:physics:stiffness").Get() == pytest.approx(
            spring["bend_stiffness_n_m_rad"] * per_degree
        )
        assert prim.GetAttribute("drive:rotY:physics:damping").Get() == pytest.approx(
            LOAD_BEARING_FACTOR * spring["bend_damping_n_m_s_rad"] * per_degree
        )
        assert prim.GetAttribute("drive:rotX:physics:damping").Get() == pytest.approx(
            LOAD_BEARING_FACTOR * spring["twist_damping_n_m_s_rad"] * per_degree
        )
        assert prim.GetAttribute("physxJoint:armature").Get() == pytest.approx(
            LOAD_BEARING_FACTOR * spring["armature_kg_m2"]
        )
        assert prim.GetAttribute("physxJoint:maxJointVelocity").Get() == pytest.approx(
            LOAD_BEARING_MAX_JOINT_VELOCITY_DEG_S
        )
    # A weight far past the cord's spring gets twenty times the armature, a hundred times the
    # damping and no cap.
    heavy = 0.075 * 2 * HEAVY_LOAD_RATIO / info["ratio"]
    model.get_part("plug_b").inertial = Inertial.from_geometry(Box((0.04, 0.04, 0.04)), mass=heavy)
    (info,) = rod_load_ratios(model)
    assert info["tier"] == 2 and info["factor"] == HEAVY_LOAD_FACTOR
    assert info["damping_factor"] == HEAVY_LOAD_DAMPING_FACTOR
    result = export_object_to_usd(model, tmp_path / "heavy")
    stage = Usd.Stage.Open(str(result.usdc_path))
    joint = rod.joints[len(rod.joints) // 2]
    spring = joint.meta["usdcraft:rodJoint"]
    prim = stage.GetPrimAtPath("/Asset/Joints/" + joint.name)
    assert prim.GetAttribute("physxJoint:armature").Get() == pytest.approx(
        HEAVY_LOAD_FACTOR * spring["armature_kg_m2"]
    )
    assert prim.GetAttribute("drive:rotY:physics:damping").Get() == pytest.approx(
        HEAVY_LOAD_DAMPING_FACTOR * spring["bend_damping_n_m_s_rad"] * math.pi / 180
    )
    assert not prim.GetAttribute("physxJoint:maxJointVelocity").HasAuthoredValue()
    # The same cord with a free end hangs only its own weight from the 75 g part: unchanged.
    free = ArticulatedObject("tassel", base_mode=BaseMode.FLOATING)
    free.part(
        "weight",
        inertial=Inertial.from_geometry(Box((0.04, 0.04, 0.04)), mass=0.075),
        rigid_body=RigidBodyProperties(),
    ).visual(Box((0.04, 0.04, 0.04)))
    add_rod(
        free,
        "cord",
        centerline=CENTERLINE,
        props=properties(bending_stiffness=1e6 * math.pi * 0.002**4 / 4),
        start=RodEnd("weight"),
    )
    (info,) = rod_load_ratios(free)
    assert info["ratio"] > 1 and info["held_places"] == 1 and info["factor"] == 1.0


def test_a_rod_end_assembly_stops_at_other_rods() -> None:
    from sdk._core.rod import rod_load_ratios

    # A stiff cable whose end plug carries a second, soft rod to a 5 kg weight: the cable's end
    # assembly is the 3 g plug, not the tail and weight beyond it (a fishing line's reel is not
    # weighed with the rod blank and handle behind it).
    model, _ = usb_cable()
    model.part(
        "weight",
        inertial=Inertial.from_geometry(Box((0.04, 0.04, 0.04)), mass=5.0),
        rigid_body=RigidBodyProperties(),
    ).visual(Box((0.04, 0.04, 0.04)))
    add_rod(
        model,
        "tail",
        centerline=[(0, 0, 0), (0, 0, 0.15)],
        props=properties(bending_stiffness=1e6 * math.pi * 0.002**4 / 4),
        start=RodEnd("plug_b"),
        end=RodEnd("weight"),
    )
    rows = {row["rod"]: row for row in rod_load_ratios(model)}
    assert max(rows["cable"]["assembly_kg"].values()) < 0.01
    assert rows["cable"]["tier"] == 0
    assert rows["tail"]["assembly_kg"]["weight"] == pytest.approx(5.0)


def test_dynamic_bodies_hung_on_a_soft_cord_count_as_its_load(tmp_path) -> None:
    from sdk import BodyModel, Sphere, VolumeDeformableProperties
    from sdk._core.rod import HEAVY_LOAD_FACTOR, HEAVY_LOAD_RATIO, rod_load_ratios
    from tests.sdk.test_surface_deformable import cloth_model

    soft = properties(bending_stiffness=1e6 * math.pi * 0.002**4 / 4)
    # A felt-ball garland: a soft cord from a 3 g end with a free tail, volume balls fixed along
    # it. The cord alone carries only its own weight from that end.
    model = ArticulatedObject("garland", base_mode=BaseMode.FLOATING, assets=tmp_path)
    plug(model, "knot")
    rod = add_rod(model, "cord", centerline=CENTERLINE, props=soft, start=RodEnd("knot"))
    (info,) = rod_load_ratios(model)
    assert info["held_places"] == 1 and info["factor"] == 1.0
    for index, segment in enumerate((rod.parts[2], rod.parts[-2])):
        ball = model.part(
            f"ball_{index}",
            body_model=BodyModel.VOLUME_DEFORMABLE,
            volume_deformable=VolumeDeformableProperties.preset("firm_foam", mass=0.02),
        )
        ball.visual(Sphere(0.0125))
        model.articulation(f"thread_{index}", ArticulationType.FIXED, segment, ball)
    (info,) = rod_load_ratios(model)
    assert info["held_places"] == 3 and info["carried_along"] == 2
    assert info["assembly_kg"]["ball_0"] == pytest.approx(0.02)
    pitch = model.get_part(rod.parts[0]).meta["usdcraft:cable"]["segment_length_m"]
    assert info["ratio"] == pytest.approx(9.81 * 0.02 * pitch**2 / soft.bending_stiffness)
    # A load carried along the cord takes twenty times the damping and armature without the
    # velocity cap, which made a felt-ball garland diverge, well below HEAVY_LOAD_RATIO.
    assert 1 < info["ratio"] < HEAVY_LOAD_RATIO
    # Its damping is not raised further: that made an eyeglass chain non-finite.
    assert info["tier"] == 2 and info["factor"] == info["damping_factor"] == HEAVY_LOAD_FACTOR
    assert info["max_joint_velocity_deg_s"] is None

    # A dynamic surface fixed to a cord's end plug weighs on the cord with the plug.
    model = cloth_model(tmp_path)
    plug(model, "plug_a")
    plug(model, "plug_b")
    add_rod(
        model,
        "cord",
        centerline=CENTERLINE,
        props=soft,
        start=RodEnd("plug_a"),
        end=RodEnd("plug_b"),
    )
    model.articulation("sewn", ArticulationType.FIXED, "plug_b", "cloth")
    (info,) = rod_load_ratios(model)
    assert info["assembly_kg"]["plug_b"] == pytest.approx(0.003 + 0.042)
    assert info["carried_along"] == 0 and info["tier"] == 1


@pytest.mark.parametrize("keyed", [True, False])
def test_a_rod_on_a_body_with_an_operated_joint_is_its_own_articulation(
    tmp_path, keyed: bool
) -> None:
    from pxr import Usd, UsdPhysics

    from sdk import MotionLimits
    from sdk._core._usd_export import export_object_to_usd

    # A phone base with a sliding key and a 20 cm cord: in the base's tree the cord's links held
    # the key at q = 0, so the cord starts outside it.
    model = ArticulatedObject("phone", base_mode=BaseMode.FLOATING)
    base = plug(model, "base")
    if keyed:
        key = plug(model, "key")
        model.articulation(
            "press",
            ArticulationType.PRISMATIC,
            base,
            key,
            origin=Origin(xyz=(0.0, 0.0, 0.01)),
            axis=(0.0, 0.0, -1.0),
            motion_limits=MotionLimits(lower=0.0, upper=0.002, effort=5.0, velocity=0.1),
        )
    add_rod(model, "cord", centerline=[(0, 0, 0), (0.2, 0, 0)], props=properties(),
            start=RodEnd(base, exit=Origin(rpy=(0, math.pi / 2, 0))))  # fmt: skip
    stage = Usd.Stage.Open(str(export_object_to_usd(model, tmp_path / "build").usdc_path))
    first = UsdPhysics.Joint(stage.GetPrimAtPath("/Asset/Joints/cord_bend_000"))
    assert [str(t) for t in first.GetBody0Rel().GetTargets()] == ["/Asset/Links/base"]
    assert bool(first.GetExcludeFromArticulationAttr().Get()) is keyed
    roots = sorted(str(p.GetPath()) for p in stage.Traverse()
                   if p.HasAPI(UsdPhysics.ArticulationRootAPI))  # fmt: skip
    assert roots == (
        ["/Asset/Links/base", "/Asset/Links/cord_segment_000"] if keyed else ["/Asset/Links/base"]
    )
