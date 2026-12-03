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

import numpy as np
import pytest
import trimesh

from sdk import (
    ArticulatedObject,
    ArticulationType,
    BaseMode,
    BodyModel,
    Box,
    CollisionApproximation,
    Cylinder,
    Inertial,
    LatheGeometry,
    MeshGeometry,
    Origin,
    RigidBodyProperties,
    ValidationError,
    VolumeDeformableProperties,
    mesh_from_geometry,
    mesh_from_sdf,
    sdf_sphere,
)
from sdk._core.liquid import (
    FLUID_REST_OFFSET,
    LIQUID_MARKER,
    LIQUID_SCENE_MAX_DEFORMABLE_ITERATIONS,
    build_liquid,
    grid_spacing,
    sample_cavity,
)
from tests.sdk.test_surface_deformable import properties as surface_properties

# An 80 mm tapered cup, 100 mm tall, with 2 mm walls and floor.
HEIGHT, TOP, BOTTOM, WALL = 0.100, 0.040, 0.030, 0.002


def cup_profile() -> list[tuple[float, float]]:
    inner_top, inner_bottom = TOP - WALL, BOTTOM - WALL
    return [
        (0, 0),
        (BOTTOM, 0),
        (TOP, HEIGHT),
        (inner_top, HEIGHT),
        (inner_bottom, WALL),
        (0, WALL),
    ]


def cup_mesh() -> trimesh.Trimesh:
    geometry = LatheGeometry(cup_profile(), segments=64, closed=True)
    return trimesh.Trimesh(np.asarray(geometry.vertices, float), np.asarray(geometry.faces))


def cup_model(*, fill: float = 0.7, handle: bool = False, **rigid: object) -> ArticulatedObject:
    model = ArticulatedObject("cup_of_water", base_mode=BaseMode.FLOATING)
    cup = model.part(
        "cup",
        inertial=Inertial.from_geometry(
            Cylinder(TOP, HEIGHT), mass=0.04, origin=Origin(xyz=(0, 0, HEIGHT / 2))
        ),
        rigid_body=RigidBodyProperties(**rigid),  # type: ignore[arg-type]
    )
    geometry = LatheGeometry(cup_profile(), segments=64, closed=True)
    cup.visual(mesh_from_geometry(geometry, "shell"), name="shell")
    if handle:
        ring = trimesh.creation.torus(major_radius=0.025, minor_radius=0.005)
        ring.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, (1, 0, 0)))
        ring.apply_translation((TOP + 0.018, 0.0, HEIGHT / 2))
        cup.visual(
            mesh_from_geometry(
                MeshGeometry(vertices=ring.vertices.tolist(), faces=ring.faces.tolist()), "handle"
            ),
            name="handle",
        )
    model.interaction(
        "fill_cup", "receive", "cup", point=(0, 0, HEIGHT), approach=(0, 0, -1), depth=0.09
    )
    model.add_liquid("water", "cup", fill=fill)
    return model


def test_a_pour_outlet_too_narrow_for_the_particles_is_reported() -> None:
    from sdk import Extent
    from sdk._core.interactions import POUR_OUTLET_MIN_WIDTH_M, interaction_diagnostics
    from sdk._core.liquid import PARTICLE_CONTACT_OFFSET

    assert POUR_OUTLET_MIN_WIDTH_M == pytest.approx(4 * PARTICLE_CONTACT_OFFSET)
    for radius, reported in ((0.0062, True), (0.012, False)):
        model = cup_model()
        model.interaction(
            "pour_from_spout", "pour", "cup", point=(TOP, 0, HEIGHT), approach=(1, 0, -0.4),
            extent=Extent.disk(radius),
        )  # fmt: skip
        found = [m for m in interaction_diagnostics(model) if "jam" in m]
        assert bool(found) is reported
    # Without a liquid the outlet is not reported.
    model = cup_model()
    model.liquids.clear()
    model.interaction(
        "pour_from_spout", "pour", "cup", point=(TOP, 0, HEIGHT), approach=(1, 0, -0.4),
        extent=Extent.disk(0.0062),
    )  # fmt: skip
    assert not [m for m in interaction_diagnostics(model) if "jam" in m]


def test_liquid_declaration_is_checked() -> None:
    assert build_liquid("water", "cup", 0.5, "water").fill == 0.5
    for fill in (0.0, 0.96, math.nan):
        with pytest.raises(ValidationError, match="fill"):
            build_liquid("water", "cup", fill, "water")
    with pytest.raises(ValidationError, match="unknown liquid"):
        build_liquid("juice", "cup", 0.5, "honey")

    model = cup_model()
    model.add_liquid("water", "cup", fill=0.3)
    with pytest.raises(ValidationError, match="reuses a liquid name"):
        model.validate(strict=True)
    model = cup_model()
    model.liquids[0] = build_liquid("water", "saucer", 0.5, "water")
    with pytest.raises(ValidationError, match="missing container"):
        model.validate(strict=True)
    with pytest.raises(ValidationError, match="convexDecomposition"):
        cup_model(collision_approximation=CollisionApproximation.CONVEX_HULL).validate(strict=True)


def test_a_container_holds_one_liquid() -> None:
    # A second liquid is sampled into the same cavity and would start inside the first.
    model = cup_model()
    model.add_liquid("milk", "cup", fill=0.3)
    with pytest.raises(ValidationError, match="already holds liquid 'water'"):
        model.validate(strict=True)


def test_liquid_names_are_distinct_prim_names() -> None:
    model = cup_model()
    model.liquids.clear()
    model.add_liquid("a b", "cup", fill=0.5)
    model.liquids.append(build_liquid("a_b", "saucer", 0.5, "water"))
    with pytest.raises(ValidationError, match="particle set 'a_b'"):
        model.validate(strict=True)


def test_a_liquid_container_is_rigid() -> None:
    model = ArticulatedObject("bag", base_mode=BaseMode.FLOATING)
    bag = model.part(
        "bag",
        body_model=BodyModel.SURFACE_DEFORMABLE,
        surface_deformable=surface_properties(),
    )
    bag.visual(mesh_from_geometry(LatheGeometry(cup_profile(), segments=16), "bag"), name="bag")
    model.add_liquid("water", "bag", fill=0.5)
    with pytest.raises(ValidationError, match="RIGID"):
        model.validate(strict=True)


def test_the_cavity_fills_to_the_level_inside_the_walls() -> None:
    mesh = cup_mesh()
    points, info = sample_cavity(mesh.vertices, mesh.faces, build_liquid("w", "cup", 0.5, "water"))
    radius = np.hypot(points[:, 0], points[:, 1])
    inner = TOP - WALL - (TOP - BOTTOM) * (HEIGHT - points[:, 2]) / HEIGHT
    assert (radius < inner - FLUID_REST_OFFSET).all()
    assert points[:, 2].min() > WALL + FLUID_REST_OFFSET
    assert points[:, 2].max() < info["surface_height_m"]
    assert info["cavity_top_m"] == pytest.approx(HEIGHT, abs=grid_spacing())
    assert info["surface_height_m"] == pytest.approx(
        info["cavity_bottom_m"] + 0.5 * (info["cavity_top_m"] - info["cavity_bottom_m"]), abs=1e-6
    )
    assert info["particle_count"] == len(points)
    assert info["mass_kg"] == pytest.approx(info["volume_m3"] * 1000.0, rel=1e-4)
    # Half the depth of the tapered cup holds about 170 ml.
    assert 0.12e-3 < info["volume_m3"] < 0.22e-3


def test_the_mesh_queries_run_in_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    # Querying a stock pot whole took over 30 GB; chunks give the same particles.
    from sdk._core import liquid

    mesh = cup_mesh()
    whole, _ = sample_cavity(mesh.vertices, mesh.faces, build_liquid("w", "cup", 0.5, "water"))
    monkeypatch.setattr(liquid, "QUERY_CHUNK", 7)
    chunked, _ = sample_cavity(mesh.vertices, mesh.faces, build_liquid("w", "cup", 0.5, "water"))
    assert len(whole) > 7 and np.array_equal(whole, chunked)


def test_a_volume_fills_the_cavity_from_the_bottom() -> None:
    mesh = cup_mesh()
    points, info = sample_cavity(
        mesh.vertices, mesh.faces, build_liquid("w", "cup", None, "coffee", volume=150e-6)
    )
    assert info["volume_m3"] == pytest.approx(150e-6, rel=0.01)
    assert info["liquid"] == "coffee"
    assert points[:, 2].max() < info["surface_height_m"]
    assert 0.3 < info["fill"] < 0.7
    with pytest.raises(ValidationError, match="exceeds"):
        sample_cavity(
            mesh.vertices, mesh.faces, build_liquid("w", "cup", None, "water", volume=0.002)
        )
    with pytest.raises(ValidationError, match="exactly one of fill"):
        build_liquid("w", "cup", 0.5, "water", volume=1e-4)
    with pytest.raises(ValidationError, match="exactly one of fill"):
        build_liquid("w", "cup", None, "water")
    with pytest.raises(ValidationError, match="cubic metres"):
        build_liquid("w", "cup", None, "water", volume=250.0)


def test_a_solid_body_has_no_cavity() -> None:
    solid = trimesh.creation.cylinder(radius=0.04, height=0.1)
    with pytest.raises(ValidationError, match="encloses no cavity"):
        sample_cavity(solid.vertices, solid.faces, build_liquid("w", "can", 0.5, "water"))


@pytest.mark.slow
def test_usd_exports_the_liquid_as_physx_particles(tmp_path: Path) -> None:
    from pxr import Usd, UsdGeom, UsdShade

    from sdk._core._usd_export import export_object_to_usd

    result = export_object_to_usd(cup_model(handle=True), tmp_path / "build")
    stage = Usd.Stage.Open(str(result.usdc_path))
    (liquid,) = result.metrics["liquids"]
    assert liquid["container_prim"] == "/Asset/Links/cup"
    root = json.loads(stage.GetDefaultPrim().GetCustomDataByKey("usdcraft:liquids"))
    assert root[0]["particles_prim"] == liquid["particles_prim"] == "/Asset/Liquids/Particles/water"

    particles = stage.GetPrimAtPath(liquid["particles_prim"])
    assert particles.GetCustomDataByKey(LIQUID_MARKER) == "water"
    assert "PhysxParticleSetAPI" in particles.GetMetadata("apiSchemas").GetAddedOrExplicitItems()
    assert (
        particles.GetRelationship("physxParticle:particleSystem").GetTargets()[0].pathString
        == (liquid["particle_system_prim"])
    )
    points = np.asarray(UsdGeom.Points(particles).GetPointsAttr().Get())
    assert len(points) == liquid["particle_count"] > 500
    # The space between the cup and its handle is open at the sides and stays dry.
    assert (np.hypot(points[:, 0], points[:, 1]) < TOP - WALL).all()

    system = stage.GetPrimAtPath(liquid["particle_system_prim"])
    assert system.GetTypeName() == "PhysxParticleSystem"
    assert system.GetAttribute("xformOpOrder").Get() == ["!resetXformStack!"]
    assert system.GetAttribute("physxParticleIsosurface:isosurfaceEnabled").Get()

    # The receiving cup keeps convex pieces instead of the SDF that lets particles through.
    collider = next(
        prim
        for prim in Usd.PrimRange(stage.GetPrimAtPath("/Asset/Links/cup"))
        if prim.HasAttribute("physics:approximation")
    )
    assert collider.GetAttribute("physics:approximation").Get() == "convexDecomposition"
    # The Newton entry carries the same particles as MPM points bound to an MPM water material.
    assert liquid["newton_loader"].startswith("Newton implicit MPM")
    newton = Usd.Stage.Open(str(result.newton_usdc_path))
    mpm = newton.GetPrimAtPath(liquid["particles_prim"])
    schemas = mpm.GetMetadata("apiSchemas").GetAddedOrExplicitItems()
    assert {"PhysicsDeformableBodyAPI", "NewtonPointsDeformableSimAPI"} <= set(schemas)
    assert "PhysxParticleSetAPI" not in schemas
    assert np.allclose(np.asarray(UsdGeom.Points(mpm).GetPointsAttr().Get()), points)
    assert math.isclose(mpm.GetAttribute("physics:mass").Get(), liquid["mass_kg"], rel_tol=1e-6)
    material, _ = UsdShade.MaterialBindingAPI(mpm).ComputeBoundMaterial("physics")
    water = material.GetPrim()
    assert "NewtonMPMMaterialAPI" in water.GetMetadata("apiSchemas").GetAddedOrExplicitItems()
    assert water.GetAttribute("newton:mpm:internalFriction").Get() == 0.0
    assert water.GetAttribute("newton:mpm:tensileYieldRatio").Get() == 1.0
    assert water.GetAttribute("newton:mpm:viscosity").Get() > 0.0


@pytest.mark.slow
def test_a_liquid_named_like_a_material_keeps_the_material(tmp_path: Path) -> None:
    from pxr import Usd, UsdShade

    from sdk._core._usd_export import export_object_to_usd

    model = cup_model()
    model.liquids.clear()
    model.add_liquid("water_look", "cup", fill=0.5)
    result = export_object_to_usd(model, tmp_path / "build")
    stage = Usd.Stage.Open(str(result.usdc_path))
    assert stage.GetPrimAtPath("/Asset/Liquids/water_look").IsA(UsdShade.Material)
    particles = stage.GetPrimAtPath("/Asset/Liquids/Particles/water_look")
    assert particles.GetTypeName() == "Points"
    look, _ = UsdShade.MaterialBindingAPI(particles).ComputeBoundMaterial()
    assert look.GetPath().pathString == "/Asset/Liquids/water_look"


@pytest.mark.slow
def test_a_tray_of_box_walls_holds_a_liquid(tmp_path: Path) -> None:
    from pxr import Usd, UsdGeom

    from sdk._core._usd_export import export_object_to_usd

    # A 100 mm square tray, 50 mm tall, of a 4 mm box floor and four 4 mm box walls.
    model = ArticulatedObject("tray_of_water", base_mode=BaseMode.FLOATING)
    tray = model.part(
        "tray",
        inertial=Inertial.from_geometry(
            Box((0.1, 0.1, 0.05)), mass=0.1, origin=Origin(xyz=(0, 0, 0.025))
        ),
    )
    tray.visual(Box((0.1, 0.1, 0.004)), origin=Origin(xyz=(0, 0, 0.002)), name="floor")
    for index, (x, y, sx, sy) in enumerate(
        (
            (0.048, 0, 0.004, 0.1),
            (-0.048, 0, 0.004, 0.1),
            (0, 0.048, 0.1, 0.004),
            (0, -0.048, 0.1, 0.004),
        )
    ):
        tray.visual(Box((sx, sy, 0.05)), origin=Origin(xyz=(x, y, 0.025)), name=f"wall_{index}")
    model.add_liquid("water", "tray", fill=0.5)
    model.validate(strict=True)

    result = export_object_to_usd(model, tmp_path / "build")
    (liquid,) = result.metrics["liquids"]
    stage = Usd.Stage.Open(str(result.usdc_path))
    points = np.asarray(
        UsdGeom.Points(stage.GetPrimAtPath(liquid["particles_prim"])).GetPointsAttr().Get()
    )
    assert len(points) > 300
    # Inside the walls and above the floor, each a fluid rest offset away.
    assert (np.abs(points[:, :2]) < 0.046 - FLUID_REST_OFFSET).all()
    assert points[:, 2].min() > 0.004 + FLUID_REST_OFFSET
    assert liquid["surface_height_m"] == pytest.approx(0.027, abs=grid_spacing())


@pytest.mark.slow
def test_one_liquid_fills_every_well_of_a_tray(tmp_path: Path) -> None:
    from pxr import Usd, UsdGeom

    from sdk._core._usd_export import export_object_to_usd

    # The 100 mm box-wall tray split into four wells by two 4 mm dividers, like an ice cube tray.
    model = ArticulatedObject("ice_tray", base_mode=BaseMode.FLOATING)
    tray = model.part(
        "tray",
        inertial=Inertial.from_geometry(
            Box((0.1, 0.1, 0.05)), mass=0.1, origin=Origin(xyz=(0, 0, 0.025))
        ),
    )
    tray.visual(Box((0.1, 0.1, 0.004)), origin=Origin(xyz=(0, 0, 0.002)), name="floor")
    for index, (x, y, sx, sy) in enumerate(
        (
            (0.048, 0, 0.004, 0.1),
            (-0.048, 0, 0.004, 0.1),
            (0, 0.048, 0.1, 0.004),
            (0, -0.048, 0.1, 0.004),
            (0, 0, 0.004, 0.1),
            (0, 0, 0.1, 0.004),
        )
    ):
        tray.visual(Box((sx, sy, 0.05)), origin=Origin(xyz=(x, y, 0.025)), name=f"wall_{index}")
    model.add_liquid("water", "tray", fill=0.5)
    model.validate(strict=True)

    result = export_object_to_usd(model, tmp_path / "build")
    (liquid,) = result.metrics["liquids"]
    stage = Usd.Stage.Open(str(result.usdc_path))
    points = np.asarray(
        UsdGeom.Points(stage.GetPrimAtPath(liquid["particles_prim"])).GetPointsAttr().Get()
    )
    # Every well holds water to the same level, and none sits on a divider.
    clear = 0.002 + FLUID_REST_OFFSET
    assert (np.abs(points[:, :2]) > clear).all()
    quadrant = (points[:, 0] > 0) * 2 + (points[:, 1] > 0)
    counts = np.bincount(quadrant, minlength=4)
    assert counts.min() > 50 and counts.max() - counts.min() <= 0.1 * counts.max()
    for well in range(4):
        top = points[quadrant == well, 2].max()
        assert top == pytest.approx(points[:, 2].max(), abs=grid_spacing())


@pytest.mark.slow
def test_training_annotations_list_the_liquid(tmp_path: Path) -> None:
    from sdk._core._usd_export import export_object_to_usd
    from usdcraft.training.annotate import build_annotations

    result = export_object_to_usd(cup_model(fill=0.4), tmp_path / "build")
    document, _ = build_annotations(result.usdc_path)
    (liquid,) = document["asset"]["liquids"]
    assert liquid["container"] == "cup" and liquid["fill"] == 0.4
    assert liquid["particle_count"] == result.metrics["liquids"][0]["particle_count"]


@pytest.mark.parametrize(
    ("liquid", "authored", "expected"),
    [
        (True, None, LIQUID_SCENE_MAX_DEFORMABLE_ITERATIONS),
        (False, None, 128),
        (True, 64, 64),
    ],
)
def test_a_liquid_caps_the_default_iterations_of_a_fine_volume(
    tmp_path: Path, liquid: bool, authored: int | None, expected: int
) -> None:
    # GPU PhysX solves the water at the scene's largest iteration count; a 128-iteration silicone
    # band on a cup made it erupt, so the SDK's default stops at the cap. An explicit value stays.
    from pxr import Usd

    from sdk._core._usd_export import export_object_to_usd

    model = cup_model()
    if not liquid:
        model.liquids.clear()
    ball = model.part(
        "ball",
        body_model=BodyModel.VOLUME_DEFORMABLE,
        volume_deformable=VolumeDeformableProperties.preset(
            "rubber", mass=0.004, resolution=30, solver_iterations=authored
        ),
    )
    geometry = mesh_from_sdf(sdf_sphere(0.014), edge_length=0.002)
    ball.visual(mesh_from_geometry(geometry, "ball"), name="ball")
    model.articulation(
        "loose_ball", ArticulationType.FLOATING, "cup", ball, origin=Origin(xyz=(0.1, 0, 0.02))
    )
    result = export_object_to_usd(model, tmp_path / "build")

    stage = Usd.Stage.Open(result.usdc_path.as_posix())
    body = stage.GetPrimAtPath("/Asset/Links/ball")
    iterations = body.GetAttribute("physxDeformableBody:solverPositionIterationCount").Get()
    assert iterations == expected


def test_the_liquid_ignores_a_volume_bonded_outside_its_container(tmp_path: Path) -> None:
    # Particles within contact offset of a boot behind the cup wall walked a tumbler across the
    # table; a soft stopper bonded inside the cavity still holds the water back.
    from pxr import Usd

    from sdk._core._usd_export import export_object_to_usd

    model = cup_model()
    boot = model.part(
        "boot",
        body_model=BodyModel.VOLUME_DEFORMABLE,
        volume_deformable=VolumeDeformableProperties.preset("rubber", mass=0.01, resolution=16),
    )
    sleeve = [(0.031, 0.0), (0.036, 0.0), (0.036, 0.02), (0.033, 0.02)]
    boot.visual(mesh_from_geometry(LatheGeometry(sleeve, segments=48, closed=True), "boot"))
    model.articulation("bonded_boot", ArticulationType.FIXED, "cup", boot)
    plug = model.part(
        "plug",
        body_model=BodyModel.VOLUME_DEFORMABLE,
        volume_deformable=VolumeDeformableProperties.preset("rubber", mass=0.004, resolution=16),
    )
    geometry = mesh_from_sdf(sdf_sphere(0.012), edge_length=0.002)
    plug.visual(mesh_from_geometry(geometry, "plug"), name="plug")
    model.articulation(
        "bonded_plug", ArticulationType.FIXED, "cup", plug, origin=Origin(xyz=(0, 0, 0.05))
    )
    result = export_object_to_usd(model, tmp_path / "build")

    stage = Usd.Stage.Open(result.usdc_path.as_posix())
    (liquid,) = json.loads(stage.GetPrimAtPath("/Asset").GetCustomDataByKey("usdcraft:liquids"))
    assert liquid["dry_deformable_prims"] == ["/Asset/Links/boot"]
    system = stage.GetPrimAtPath(liquid["particle_system_prim"])
    targets = system.GetRelationship("physics:filteredPairs").GetTargets()
    assert [str(path) for path in targets] == ["/Asset/Links/boot"]
