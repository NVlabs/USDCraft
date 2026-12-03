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

import numpy as np
import pytest
import trimesh

from sdk import (
    ArticulatedObject,
    ArticulationType,
    BaseMode,
    BodyModel,
    Box,
    Inertial,
    MeshGeometry,
    Origin,
    RigidBodyProperties,
    ValidationError,
    VolumeDeformableProperties,
    mesh_from_geometry,
    mesh_from_sdf,
    sdf_sphere,
)
from sdk._core.volume import (
    DEFAULT_RESOLUTION,
    INFLATION_MIN_MODULUS,
    MIN_CELL_SIZE,
    PHYSX_MAX_RESOLUTION,
    PINNED_MAX_CELL_M,
    PINNED_MAX_RESOLUTION,
    PRESETS,
    cooked_resolution,
    solver_iterations,
    volume_diagnostics,
    volume_warnings,
)


def ball_model(**changes: object) -> ArticulatedObject:
    model = ArticulatedObject("stress_ball", base_mode=BaseMode.FLOATING)
    body = model.part(
        "body",
        body_model=BodyModel.VOLUME_DEFORMABLE,
        volume_deformable=VolumeDeformableProperties.preset("firm_foam", mass=0.054, **changes),
    )
    geometry = mesh_from_sdf(sdf_sphere(0.035), edge_length=0.004)
    body.visual(mesh_from_geometry(geometry, "ball"), name="ball")
    return model


def plunger_cup() -> trimesh.Trimesh:
    """A 15 cm rubber plunger cup: a bell with 6 to 9 mm walls around a cavity open below."""

    import math

    from sdk import LatheGeometry

    inner = [(0.066 * math.sin(t), 0.051 * math.cos(t)) for t in np.linspace(0, math.pi / 2, 25)]
    outer = [
        (0.075 * math.cos(t), 0.060 * math.sin(t)) for t in np.linspace(0, math.pi / 2, 25)[1:]
    ]
    profile = [*inner, (0.075, 0.0), *outer[:-1], (0.0, 0.060)]
    geometry = LatheGeometry(profile, segments=64, closed=True)
    return trimesh.Trimesh(np.asarray(geometry.vertices, float), np.asarray(geometry.faces))


def ball_with_tag(sunk: float = 0.005, mass: float = 0.001, **changes: object) -> ArticulatedObject:
    """The ball (``changes`` to its properties) with a rigid 10 mm tag of ``mass`` [kg] whose
    centre sits ``sunk`` below the ball's top."""

    model = ball_model(**changes)
    tag = model.part(
        "tag",
        inertial=Inertial.from_geometry(Box((0.01, 0.01, 0.01)), mass=mass),
        rigid_body=RigidBodyProperties(),
    )
    tag.visual(Box((0.01, 0.01, 0.01)), origin=Origin(xyz=(0.0, 0.0, 0.035 - sunk)))
    model.articulation("tag_mount", ArticulationType.FIXED, "body", tag)
    return model


def ball_with_print() -> ArticulatedObject:
    """The ball with a printed band lying on its surface, a decoration that deforms with it."""

    model = ball_model()
    band = trimesh.creation.annulus(r_min=0.02, r_max=0.026, height=0.001, sections=32)
    band.apply_translation((0.0, 0.0, 0.035 * 0.62))
    model.parts[0].visual(
        mesh_from_geometry(
            MeshGeometry(vertices=band.vertices.tolist(), faces=band.faces.tolist()), "band"
        ),
        name="print",
        collidable=False,
    )
    model.feature("printed_band", "other", "body", visuals="print", description="the band")
    return model


def test_decorations_are_collidable_false_mesh_visuals() -> None:
    ball_with_print().validate(strict=True)
    model = ball_model()
    model.parts[0].visual(
        mesh_from_geometry(mesh_from_sdf(sdf_sphere(0.01), edge_length=0.004), "lump"), name="lump"
    )
    with pytest.raises(ValidationError, match="exactly one collidable Mesh visual"):
        model.validate(strict=True)
    model = ball_model()
    model.parts[0].visual(Box((0.01, 0.01, 0.01)), name="patch", collidable=False)
    with pytest.raises(ValidationError, match="decoration 'patch' must be a Mesh"):
        model.validate(strict=True)


def test_presets_and_validation() -> None:
    props = VolumeDeformableProperties.preset("stuffed", mass=0.2)
    assert (props.youngs_modulus, props.poissons_ratio, props.friction) == PRESETS["stuffed"][:3]
    assert VolumeDeformableProperties.preset("stuffed", mass=0.2, friction=3.0).friction == 3.0
    # An existing record names the preset by its former name.
    assert VolumeDeformableProperties.preset("plush", mass=0.2) == props
    with pytest.raises(ValidationError, match="Unknown volume preset"):
        VolumeDeformableProperties.preset("jelly", mass=0.2)
    with pytest.raises(ValidationError, match="poissons_ratio"):
        VolumeDeformableProperties.preset("stuffed", mass=0.2, poissons_ratio=0.5)
    with pytest.raises(ValidationError, match="must be positive"):
        VolumeDeformableProperties.preset("stuffed", mass=0.0)
    with pytest.raises(ValidationError, match="resolution"):
        VolumeDeformableProperties.preset("stuffed", mass=0.2, resolution=1)
    with pytest.raises(ValidationError, match="solver_iterations"):
        VolumeDeformableProperties.preset("stuffed", mass=0.2, solver_iterations=256)


def test_inflated_bodies_take_their_material_from_the_fill() -> None:
    ball = VolumeDeformableProperties.inflated(mass=0.6, gauge_pressure=55e3)
    assert ball.youngs_modulus == pytest.approx(12 * 55e3)
    assert (ball.poissons_ratio, solver_iterations(ball), ball.friction) == (0.45, 128, 2.0)
    assert ball.inflation is not None and ball.inflation.describe() == {
        "fill": "air",
        "gauge_pressure_pa": 55e3,
    }
    bag = VolumeDeformableProperties.inflated(
        mass=1.2, gauge_pressure=0, fill="liquid", resolution=20, friction=1.0
    )
    assert (bag.youngs_modulus, bag.poissons_ratio) == (INFLATION_MIN_MODULUS, 0.49)
    assert (bag.resolution, bag.friction) == (20, 1.0)
    # A liquid fill is a third as stiff per pascal as air (calibrated plate squeezes).
    water = VolumeDeformableProperties.inflated(mass=0.5, gauge_pressure=5e3, fill="liquid")
    assert water.youngs_modulus == pytest.approx(4 * 5e3)
    assert VolumeDeformableProperties.inflated(mass=0.1, gauge_pressure=500).youngs_modulus == (
        INFLATION_MIN_MODULUS
    )
    assert VolumeDeformableProperties.preset("rubber", mass=0.6).inflation is None
    with pytest.raises(ValidationError, match="gauge_pressure"):
        VolumeDeformableProperties.inflated(mass=0.6, gauge_pressure=-1.0)
    with pytest.raises(ValidationError, match="fill"):
        VolumeDeformableProperties.inflated(mass=0.6, gauge_pressure=1e3, fill="gas")  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="inflation"):
        VolumeDeformableProperties(
            mass=0.6,
            youngs_modulus=1e5,
            poissons_ratio=0.45,
            provenance="assumed",
            inflation="air",  # type: ignore[arg-type]
        )


def test_an_air_filled_body_may_weigh_little_more_than_its_wall() -> None:
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.14)
    balloon = VolumeDeformableProperties.inflated(mass=0.02, gauge_pressure=3e3)
    info = volume_diagnostics(sphere.vertices, sphere.faces, balloon)
    assert info["inflation"] == {"fill": "air", "gauge_pressure_pa": 3e3}
    assert not volume_warnings("balloon", info)
    solid = volume_diagnostics(
        sphere.vertices, sphere.faces, VolumeDeformableProperties.preset("rubber", mass=0.02)
    )
    assert "inflation" not in solid
    assert "bulk density" in " ".join(volume_warnings("balloon", solid))


def test_a_tall_filled_bag_is_given_a_modulus_that_holds_its_weight(tmp_path: Path) -> None:
    from pxr import Usd, UsdShade

    from sdk._core._usd_export import export_object_to_usd
    from sdk._core.volume import (
        INFLATION_HANG_MAX_STRAIN,
        NEWTON_MODULUS_SCALE,
        simulated_properties,
    )

    # A 30 cm water carrier: its own weight would stretch it far at the slack-fill floor.
    box = trimesh.creation.box((0.15, 0.10, 0.30))
    carrier = VolumeDeformableProperties.inflated(mass=4.5, gauge_pressure=0, fill="liquid")
    assert carrier.youngs_modulus == INFLATION_MIN_MODULUS
    info = volume_diagnostics(box.vertices, box.faces, carrier)
    floor = 1000.0 * 9.81 * 0.30 / INFLATION_HANG_MAX_STRAIN
    assert info["youngs_modulus_pa"] == pytest.approx(floor)
    assert simulated_properties(carrier, info).youngs_modulus == pytest.approx(floor)
    # A 4 cm bag keeps the floor; a body that is not inflated is given its own modulus.
    small = trimesh.creation.box((0.04, 0.03, 0.02))
    bag = VolumeDeformableProperties.inflated(mass=0.024, gauge_pressure=0, fill="liquid")
    info = volume_diagnostics(small.vertices, small.faces, bag)
    assert simulated_properties(bag, info) is bag
    rubber = VolumeDeformableProperties.preset("rubber", mass=4.5)
    assert "youngs_modulus_pa" not in volume_diagnostics(box.vertices, box.faces, rubber)
    # Both engines are given it; the Author's properties keep the authored modulus.
    model = ArticulatedObject("water_carrier", base_mode=BaseMode.FLOATING)
    part = model.part("bag", body_model=BodyModel.VOLUME_DEFORMABLE, volume_deformable=carrier)
    part.visual(mesh_from_geometry(MeshGeometry(box.vertices.tolist(), box.faces.tolist()), "bag"))
    result = export_object_to_usd(model, tmp_path / "build")
    (volume,) = result.metrics["volume_deformables"]
    assert volume["diagnostics"]["youngs_modulus_pa"] == pytest.approx(floor, rel=1e-3)
    physx = Usd.Stage.Open(result.usdc_path.as_posix())
    body = physx.GetPrimAtPath("/Asset/Links/bag")
    material, _ = UsdShade.MaterialBindingAPI(body).ComputeBoundMaterial("physics")
    modulus = material.GetPrim().GetAttribute("omniphysics:youngsModulus").Get()
    assert modulus == pytest.approx(floor, rel=1e-3)
    (flexible,) = json.loads(physx.GetDefaultPrim().GetCustomDataByKey("usdcraft:flexibles"))
    assert flexible["properties"]["youngs_modulus_pa"] == INFLATION_MIN_MODULUS
    assert result.newton_usdc_path is not None
    newton = Usd.Stage.Open(result.newton_usdc_path.as_posix())
    material, _ = UsdShade.MaterialBindingAPI(
        newton.GetPrimAtPath("/Asset/Links/bag")
    ).ComputeBoundMaterial("physics")
    modulus = material.GetPrim().GetAttribute("physics:youngsModulus").Get()
    assert modulus == pytest.approx(floor * NEWTON_MODULUS_SCALE, rel=1e-3)


def test_solver_iterations_follow_the_grid() -> None:
    rubber = VolumeDeformableProperties.preset("rubber", mass=0.25)
    assert solver_iterations(rubber) == 16
    assert (
        solver_iterations(VolumeDeformableProperties.preset("rubber", mass=0.25, resolution=20))
        == 16
    )
    fine = VolumeDeformableProperties.preset("rubber", mass=0.25, resolution=48)
    assert solver_iterations(fine) == 128
    chosen = VolumeDeformableProperties.preset(
        "rubber", mass=0.25, resolution=48, solver_iterations=64
    )
    assert solver_iterations(chosen) == 64
    # A volume a rigid Part pins takes PINNED_SOLVER_ITERATIONS whatever its grid.
    from sdk._core.volume import PINNED_SOLVER_ITERATIONS

    assert solver_iterations(rubber, pinned=True) == PINNED_SOLVER_ITERATIONS
    assert solver_iterations(fine, pinned=True) == PINNED_SOLVER_ITERATIONS
    assert solver_iterations(chosen, pinned=True) == 64


@pytest.mark.slow
def test_a_coarse_grid_that_fills_a_cavity_warns() -> None:
    cup = plunger_cup()
    for resolution, fills in ((10, True), (48, False)):
        props = VolumeDeformableProperties.preset("rubber", mass=0.25, resolution=resolution)
        info = volume_diagnostics(cup.vertices, cup.faces, props)
        assert (info["grid_volume_ratio"] > 2.5) is fills
        assert any("fills" in message for message in volume_warnings("cup", info)) is fills
    ball = mesh_from_sdf(sdf_sphere(0.035), edge_length=0.004)
    props = VolumeDeformableProperties.preset("firm_foam", mass=0.054)
    info = volume_diagnostics(np.asarray(ball.vertices), np.asarray(ball.faces), props)
    assert 1.0 < info["grid_volume_ratio"] < 2.5


def test_diagnostics_describe_the_cooked_grid() -> None:
    box = trimesh.creation.box((0.10, 0.07, 0.03))
    props = VolumeDeformableProperties.preset("soft_foam", mass=0.006)
    info = volume_diagnostics(box.vertices, box.faces, props)
    assert info["resolution"] == DEFAULT_RESOLUTION
    assert info["cell_size_m"] == pytest.approx(0.10 / DEFAULT_RESOLUTION)
    assert info["surface_volume_m3"] == pytest.approx(0.10 * 0.07 * 0.03)


def test_a_grid_of_millimetre_cells_is_lowered_to_one_physx_can_cook() -> None:
    # A 28 mm bulb at resolution 52 would get 0.54 mm cells, which PhysX does not simulate soundly.
    bulb = mesh_from_sdf(sdf_sphere(0.014), edge_length=0.002)
    vertices, faces = np.asarray(bulb.vertices), np.asarray(bulb.faces)
    longest = float(np.ptp(vertices, axis=0).max())
    props = VolumeDeformableProperties.preset("rubber", mass=0.004, resolution=52)
    info = volume_diagnostics(vertices, faces, props)
    assert info["requested_resolution"] == 52
    assert info["resolution"] == int(longest // MIN_CELL_SIZE) < 52
    assert MIN_CELL_SIZE <= info["cell_size_m"] < 1.1 * MIN_CELL_SIZE
    # The iterations still follow the requested fine grid.
    assert info["solver_iterations"] == solver_iterations(props) == 128
    assert any("is simulated at resolution" in message for message in volume_warnings("bulb", info))
    coarse = VolumeDeformableProperties.preset("rubber", mass=0.004, resolution=16)
    info = volume_diagnostics(vertices, faces, coarse)
    assert info["resolution"] == info["requested_resolution"] == 16
    assert not any(
        "is simulated at resolution" in message for message in volume_warnings("bulb", info)
    )


def test_physx_gets_at_most_the_capped_grid() -> None:
    # A fine grid at the scene's iteration count simulates far softer than its modulus: a rubber
    # bellows at 64 cells was crushed flat at rest and held at 32. Newton keeps the request.
    assert cooked_resolution(0.19, 64, physx=True) == PHYSX_MAX_RESOLUTION == 32
    assert cooked_resolution(0.19, 64) == 64
    assert cooked_resolution(0.19, 24, physx=True) == 24
    bellows = trimesh.creation.cylinder(radius=0.06, height=0.19)
    props = VolumeDeformableProperties.preset("rubber", mass=0.3, resolution=64)
    info = volume_diagnostics(bellows.vertices, bellows.faces, props)
    assert info["requested_resolution"] == 64
    assert info["resolution"] == PHYSX_MAX_RESOLUTION
    assert info["cell_size_m"] == pytest.approx(0.19 / PHYSX_MAX_RESOLUTION)
    # The cap is the engine's policy, not a fault of the Author's request.
    assert not any("is simulated at resolution" in m for m in volume_warnings("bellows", info))
    # A pinned volume runs at 64 iterations, where only a coarser grid converges.
    assert cooked_resolution(0.19, 64, physx=True, pinned=True) == PINNED_MAX_RESOLUTION == 16
    pinned = volume_diagnostics(bellows.vertices, bellows.faces, props, pinned=True)
    assert pinned["resolution"] == pinned["max_resolution"] == PINNED_MAX_RESOLUTION
    assert not any("is simulated at resolution" in m for m in volume_warnings("bellows", pinned))
    # A long pinned volume keeps its cells at most PINNED_MAX_CELL_M, up to the PhysX cap: a
    # 1.9 m mattress on 16 cells let its side handle pull out of 12 cm cells.
    assert PINNED_MAX_CELL_M == 0.05
    assert cooked_resolution(1.2, 32, physx=True, pinned=True) == 24
    assert cooked_resolution(1.9, 32, physx=True, pinned=True) == PHYSX_MAX_RESOLUTION
    assert cooked_resolution(1.9, 20, physx=True, pinned=True) == 20
    assert cooked_resolution(0.8, 32, physx=True, pinned=True) == PINNED_MAX_RESOLUTION
    mattress = trimesh.creation.box((1.9, 0.9, 0.15))
    foam = VolumeDeformableProperties.preset("soft_foam", mass=9.0, resolution=32)
    long = volume_diagnostics(mattress.vertices, mattress.faces, foam, pinned=True)
    assert long["resolution"] == long["max_resolution"] == PHYSX_MAX_RESOLUTION


def test_usd_exports_the_lowered_resolution(tmp_path: Path) -> None:
    from pxr import Usd

    from sdk._core._usd_export import export_object_to_usd

    model = ArticulatedObject("bulb", base_mode=BaseMode.FLOATING)
    body = model.part(
        "body",
        body_model=BodyModel.VOLUME_DEFORMABLE,
        volume_deformable=VolumeDeformableProperties.preset("rubber", mass=0.004, resolution=52),
    )
    geometry = mesh_from_sdf(sdf_sphere(0.014), edge_length=0.002)
    body.visual(mesh_from_geometry(geometry, "bulb"), name="bulb")
    result = export_object_to_usd(model, tmp_path / "build")
    assert any("is simulated at resolution" in message for message in result.warnings)
    (volume,) = result.metrics["volume_deformables"]
    stage = Usd.Stage.Open(result.usdc_path.as_posix())
    body = stage.GetPrimAtPath("/Asset/Links/body")
    resolution = body.GetAttribute("physxDeformableBody:resolution").Get()
    assert resolution == volume["diagnostics"]["resolution"] < 52
    assert body.GetAttribute("physxDeformableBody:solverPositionIterationCount").Get() == 128


def test_open_mesh_and_model_rules_are_rejected() -> None:
    box = trimesh.creation.box((0.1, 0.1, 0.1))
    props = VolumeDeformableProperties.preset("soft_foam", mass=0.006)
    with pytest.raises(ValidationError, match="closed, outward-facing"):
        volume_diagnostics(box.vertices, box.faces[:-2], props)
    # Closed and still of positive volume, but one face points inward.
    flipped = box.faces.copy()
    flipped[0] = flipped[0][::-1]
    with pytest.raises(ValidationError, match="face winding is inconsistent"):
        volume_diagnostics(box.vertices, flipped, props)
    model = ball_with_tag()
    model.articulations[0].articulation_type = ArticulationType.REVOLUTE
    with pytest.raises(ValidationError, match="must be fixed because it involves non-rigid"):
        model.validate(strict=True)
    model = ball_model()
    model.parts[0].body_model = BodyModel.RIGID
    with pytest.raises(ValidationError, match="requires VOLUME_DEFORMABLE"):
        model.validate(strict=True)
    model = ball_model()
    model.parts[0].inertial = Inertial.from_geometry(Box((0.07, 0.07, 0.07)), mass=0.054)
    with pytest.raises(ValidationError, match="Dynamic volume 'body' cannot define inertial"):
        model.validate(strict=True)


@pytest.mark.slow
def test_usd_exports_a_physx_auto_volume_cooked_from_the_visual(tmp_path: Path) -> None:
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    from sdk._core._usd_export import export_object_to_usd

    result = export_object_to_usd(ball_model(), tmp_path / "build")
    assert not result.warnings
    physx = Usd.Stage.Open(result.usdc_path.as_posix())
    body = physx.GetPrimAtPath("/Asset/Links/body")
    schemas = body.GetMetadata("apiSchemas").GetAppliedItems()
    for schema in ("OmniPhysicsDeformableBodyAPI", "PhysxAutoDeformableBodyAPI"):
        assert schema in schemas
    assert not body.HasAPI(UsdPhysics.RigidBodyAPI)
    assert body.GetAttribute("omniphysics:mass").Get() == pytest.approx(0.054)
    assert body.GetAttribute("physxDeformableBody:resolution").Get() == DEFAULT_RESOLUTION
    assert body.GetAttribute("physxDeformableBody:solverPositionIterationCount").Get() == 16
    source = body.GetRelationship("physxDeformableBody:cookingSourceMesh").GetTargets()
    assert [str(path) for path in source] == ["/Asset/Links/body/Visual"]
    visual = physx.GetPrimAtPath(source[0])
    bind = np.asarray(visual.GetAttribute("deformablePose:default:omniphysics:points").Get())
    np.testing.assert_allclose(bind, np.asarray(UsdGeom.Mesh(visual).GetPointsAttr().Get()))
    simulation = physx.GetPrimAtPath("/Asset/Links/body/Simulation")
    collision = physx.GetPrimAtPath("/Asset/Links/body/Collision")
    assert simulation.IsA(UsdGeom.TetMesh) and collision.HasAPI(UsdPhysics.CollisionAPI)
    assert collision.GetAttribute("physxCollision:contactOffset").Get() == pytest.approx(0.01)
    material, _ = UsdShade.MaterialBindingAPI(body).ComputeBoundMaterial("physics")
    assert material.GetPrim().GetAttribute("omniphysics:youngsModulus").Get() == pytest.approx(
        PRESETS["firm_foam"][0]
    )
    (flexible,) = json.loads(physx.GetDefaultPrim().GetCustomDataByKey("usdcraft:flexibles"))
    assert flexible["type"] == "volume" and flexible["render_prim"] == str(source[0])
    assert "inflation" not in flexible["properties"]
    (volume,) = result.metrics["volume_deformables"]
    assert volume["diagnostics"]["cell_size_m"] == pytest.approx(0.007, abs=0.001)
    # Newton and the shared layer keep the render mesh only.
    assert result.newton_usdc_path is not None
    newton = Usd.Stage.Open(result.newton_usdc_path.as_posix())
    assert not newton.GetPrimAtPath("/Asset/Links/body/Simulation").IsValid()
    assert newton.GetPrimAtPath("/Asset/Links/body/Visual").IsA(UsdGeom.Mesh)


@pytest.mark.slow
def test_usd_exports_an_inflated_ball_with_its_fill(tmp_path: Path) -> None:
    from pxr import Usd, UsdShade

    from sdk._core._usd_export import export_object_to_usd

    model = ArticulatedObject("beach_ball", base_mode=BaseMode.FLOATING)
    ball = model.part(
        "ball",
        body_model=BodyModel.VOLUME_DEFORMABLE,
        volume_deformable=VolumeDeformableProperties.inflated(mass=0.17, gauge_pressure=1.5e3),
    )
    ball.visual(mesh_from_geometry(mesh_from_sdf(sdf_sphere(0.2), edge_length=0.02), "ball"))
    result = export_object_to_usd(model, tmp_path / "build")
    assert not result.warnings
    physx = Usd.Stage.Open(result.usdc_path.as_posix())
    body = physx.GetPrimAtPath("/Asset/Links/ball")
    assert body.GetAttribute("physxDeformableBody:solverPositionIterationCount").Get() == 128
    material, _ = UsdShade.MaterialBindingAPI(body).ComputeBoundMaterial("physics")
    assert material.GetPrim().GetAttribute("omniphysics:youngsModulus").Get() == pytest.approx(
        12 * 1.5e3
    )
    (flexible,) = json.loads(physx.GetDefaultPrim().GetCustomDataByKey("usdcraft:flexibles"))
    assert flexible["properties"]["inflation"] == {"fill": "air", "gauge_pressure_pa": 1500.0}
    (volume,) = result.metrics["volume_deformables"]
    assert volume["diagnostics"]["inflation"]["fill"] == "air"


@pytest.mark.slow
def test_usd_exports_decorations_that_physx_skins_onto_the_volume(tmp_path: Path) -> None:
    from pxr import Usd, UsdGeom

    from sdk._core._usd_export import export_object_to_usd

    result = export_object_to_usd(ball_with_print(), tmp_path / "build")
    physx = Usd.Stage.Open(result.usdc_path.as_posix())
    body = physx.GetPrimAtPath("/Asset/Links/body")
    # The body surface alone is cooked into the simulation and collision meshes.
    source = body.GetRelationship("physxDeformableBody:cookingSourceMesh").GetTargets()
    assert [str(path) for path in source] == ["/Asset/Links/body/Visual"]
    (band,) = [
        prim
        for prim in Usd.PrimRange(physx.GetPrimAtPath("/Asset/Links/body/Decorations"))
        if prim.IsA(UsdGeom.Mesh)
    ]
    points = np.asarray(UsdGeom.Mesh(band).GetPointsAttr().Get())
    assert points[:, 2].min() == pytest.approx(0.035 * 0.62 - 0.0005, abs=1e-4)
    assert (
        "OmniPhysicsDeformablePoseAPI:default" in band.GetMetadata("apiSchemas").GetAppliedItems()
    )
    bind = np.asarray(band.GetAttribute("deformablePose:default:omniphysics:points").Get())
    np.testing.assert_allclose(bind, points)
    # Its normals are left to the renderer, which follows the deforming points.
    assert not UsdGeom.Mesh(band).GetNormalsAttr().HasAuthoredValue()
    features = json.loads(physx.GetDefaultPrim().GetCustomDataByKey("usdcraft:features"))
    (printed,) = [item for item in features if item["name"] == "printed_band"]
    assert [item["path"] for item in printed["prims"]] == [str(band.GetPath())]


def test_volume_warnings_flag_bad_density_and_thin_bodies() -> None:
    info = {
        "surface_volume_m3": 1e-4,
        "cell_size_m": 0.01,
        "grid_volume_ratio": 1.5,
        "extents_m": [0.1, 0.1, 0.005],
        "mass_kg": 50.0,
    }
    messages = " ".join(volume_warnings("bear", info))
    assert "bulk density" in messages and "thinner than one simulation cell" in messages


@pytest.mark.slow
def test_usd_exports_a_physx_attachment_for_a_rigid_fitting(tmp_path: Path) -> None:
    from pxr import Usd, UsdPhysics

    from sdk._core._usd_attachment import ATTACHMENT_OVERLAP
    from sdk._core._usd_export import export_object_to_usd

    result = export_object_to_usd(ball_with_tag(), tmp_path / "build")
    (attachment,) = result.metrics["deformable_attachments"]
    assert (attachment["deformable"], attachment["other"]) == ("body", "tag")
    assert attachment["overlapping_vertices"] > 0
    assert not [w for w in result.warnings if "pins nothing" in w]
    physx = Usd.Stage.Open(result.usdc_path.as_posix())
    scope = physx.GetPrimAtPath("/Asset/Attachments/tag_mount")
    assert "PhysxAutoDeformableAttachmentAPI" in scope.GetMetadata("apiSchemas").GetAppliedItems()
    targets = [
        [
            str(path)
            for path in scope.GetRelationship(f"physxAutoDeformableAttachment:{n}").GetTargets()
        ]
        for n in ("attachable0", "attachable1")
    ]
    assert targets == [["/Asset/Links/body"], ["/Asset/Links/tag"]]
    offset = scope.GetAttribute("physxAutoDeformableAttachment:deformableVertexOverlapOffset")
    assert offset.Get() == pytest.approx(ATTACHMENT_OVERLAP)
    tag = physx.GetPrimAtPath("/Asset/Links/tag")
    assert tag.HasAPI(UsdPhysics.RigidBodyAPI)
    pairs = UsdPhysics.FilteredPairsAPI(tag).GetFilteredPairsRel().GetTargets()
    assert [str(path) for path in pairs] == ["/Asset/Links/body"]
    assert tag.GetCustomDataByKey("usdcraft:attachment")["realization"] == "deformable_attachment"
    assert not [p for p in physx.Traverse() if p.IsA(UsdPhysics.Joint)]
    # Newton gets an explicit PhysicsAttachment: the pinned tetrahedral nodes and their anchors
    # in the tag's frame.
    assert result.newton_usdc_path is not None
    newton = Usd.Stage.Open(result.newton_usdc_path.as_posix())
    assert not newton.GetPrimAtPath("/Asset/Attachments").IsValid()
    pin = newton.GetPrimAtPath("/Asset/NewtonAttachments/tag_mount")
    assert pin.GetTypeName() == "PhysicsAttachment"
    assert [str(t) for t in pin.GetRelationship("physics:src0").GetTargets()] == [
        "/Asset/Links/body/NewtonSimulation"
    ]
    assert [str(t) for t in pin.GetRelationship("physics:src1").GetTargets()] == [
        "/Asset/Links/tag"
    ]
    assert pin.GetAttribute("physics:type1").Get() == "xform"
    indices = list(pin.GetAttribute("physics:indices0").Get())
    anchors = np.asarray(pin.GetAttribute("physics:coords1").Get())
    assert len(indices) == len(anchors) > 0
    # The anchors lie within the overlap of the 10 mm tag (centred 5 mm below the ball's top).
    assert np.abs(anchors - (0.0, 0.0, 0.030)).max() <= 0.005 + ATTACHMENT_OVERLAP + 1e-6
    from sdk._core._usd_attachment import NEWTON_ATTACHMENT_STIFFNESS

    assert pin.GetAttribute("physics:stiffness").Get() == NEWTON_ATTACHMENT_STIFFNESS
    (newton_pin,) = result.metrics["newton_attachments"]
    assert newton_pin["pinned_nodes"] == len(indices)


def test_a_light_rigid_part_pinning_volume_cells_gets_a_physx_mass_floor(tmp_path: Path) -> None:
    from pxr import Usd, UsdPhysics

    from sdk._core._usd_attachment import PINNED_GRID_MASS_RATIO
    from sdk._core._usd_export import export_object_to_usd
    from sdk._core.volume import PINNED_SOLVER_ITERATIONS

    result = export_object_to_usd(ball_with_tag(sunk=0.01, mass=1e-5), tmp_path / "build")
    (floor,) = result.metrics["physx_pin_inertia"]
    assert (floor["part"], floor["mass_kg"]) == ("tag", 1e-5)
    (attachment,) = result.metrics["deformable_attachments"]
    (volume,) = result.metrics["volume_deformables"]
    diagnostics = volume["diagnostics"]
    cell_mass = (
        diagnostics["mass_kg"] / diagnostics["surface_volume_m3"] * diagnostics["cell_size_m"] ** 3
    )
    cells = attachment["volume_grid_nodes"] * cell_mass
    assert floor["pinned_cells_mass_kg"] == pytest.approx(cells)
    assert floor["physx_mass_kg"] == pytest.approx(cells / PINNED_GRID_MASS_RATIO)
    assert floor["physx_mass_kg"] > 1e-5
    assert diagnostics["solver_iterations"] == PINNED_SOLVER_ITERATIONS
    physx = Usd.Stage.Open(result.usdc_path.as_posix())
    tag = UsdPhysics.MassAPI(physx.GetPrimAtPath("/Asset/Links/tag"))
    assert tag.GetMassAttr().Get() == pytest.approx(floor["physx_mass_kg"], rel=1e-6)
    body = physx.GetPrimAtPath("/Asset/Links/body")
    iterations = body.GetAttribute("physxDeformableBody:solverPositionIterationCount").Get()
    assert iterations == PINNED_SOLVER_ITERATIONS
    # Newton keeps the authored mass.
    assert result.newton_usdc_path is not None
    newton = Usd.Stage.Open(result.newton_usdc_path.as_posix())
    authored = UsdPhysics.MassAPI(newton.GetPrimAtPath("/Asset/Links/tag")).GetMassAttr().Get()
    assert authored == pytest.approx(1e-5)
    # A tag heavier than a fifth of the cells it pins keeps its mass.
    heavy = export_object_to_usd(ball_with_tag(), tmp_path / "heavy")
    assert "physx_pin_inertia" not in heavy.metrics


def test_a_pinned_volume_gets_the_pinned_grid(tmp_path: Path) -> None:
    from pxr import Usd

    from sdk._core._usd_export import export_object_to_usd

    result = export_object_to_usd(ball_with_tag(resolution=24), tmp_path / "build")
    assert result.metrics["physx_deformable_iterations"]["body"]["rule"] == "pinned"
    (volume,) = result.metrics["volume_deformables"]
    diagnostics = volume["diagnostics"]
    assert diagnostics["requested_resolution"] == 24
    assert diagnostics["resolution"] == PINNED_MAX_RESOLUTION
    assert diagnostics["cell_size_m"] == pytest.approx(0.07 / PINNED_MAX_RESOLUTION, rel=0.05)
    assert not [w for w in result.warnings if "is simulated at resolution" in w]
    physx = Usd.Stage.Open(result.usdc_path.as_posix())
    body = physx.GetPrimAtPath("/Asset/Links/body")
    assert body.GetAttribute("physxDeformableBody:resolution").Get() == PINNED_MAX_RESOLUTION
    # Unpinned, the same ball keeps its 24 cells at 128 iterations.
    free = export_object_to_usd(ball_model(resolution=24), tmp_path / "free")
    (volume,) = free.metrics["volume_deformables"]
    assert volume["diagnostics"]["resolution"] == 24


def test_a_carrier_of_a_pinned_volume_counts_the_cells_of_its_own_grid(tmp_path: Path) -> None:
    from sdk._core._usd_attachment import CARRIER_NODE_MASS_RATIO, CARRIER_PINNED_GRID_MASS_RATIO
    from sdk._core._usd_export import export_object_to_usd

    def tagged(resolution: int) -> ArticulatedObject:
        model = ball_with_tag(mass=1e-6, resolution=resolution)
        charm = Box((0.01, 0.01, 0.01))
        hanging = model.part(
            "charm",
            inertial=Inertial.from_geometry(charm, mass=0.005),
            rigid_body=RigidBodyProperties(),
        )
        hanging.visual(charm, origin=Origin(xyz=(0.0, 0.0, 0.045)))
        model.articulation("charm_mount", ArticulationType.FIXED, "tag", hanging)
        return model

    result = export_object_to_usd(tagged(24), tmp_path / "build")
    (volume,) = result.metrics["volume_deformables"]
    assert volume["diagnostics"]["resolution"] == PINNED_MAX_RESOLUTION
    own = export_object_to_usd(ball_model(resolution=24), tmp_path / "own")
    (diagnostics,) = [v["diagnostics"] for v in own.metrics["volume_deformables"]]
    cell = (
        diagnostics["mass_kg"] / diagnostics["surface_volume_m3"] * diagnostics["cell_size_m"] ** 3
    )
    (floor,) = result.metrics["physx_pin_inertia"]
    assert floor["part"] == "tag"
    # One cell of the 24-cell grid, not of the coarser grid PhysX is given.
    assert floor["pinned_node_mass_kg"] == pytest.approx(cell)
    # A carrier weighs at least all the cells it pins, not a fifth of them.
    cells = floor["pinned_cells_mass_kg"]
    expected = max(CARRIER_NODE_MASS_RATIO * cell, cells / CARRIER_PINNED_GRID_MASS_RATIO)
    assert floor["physx_mass_kg"] == pytest.approx(expected)
    assert floor["physx_mass_kg"] >= cells


@pytest.mark.slow
def test_an_attachment_that_overlaps_nothing_warns(tmp_path: Path) -> None:
    from sdk._core._usd_export import export_object_to_usd

    result = export_object_to_usd(ball_with_tag(sunk=-0.02), tmp_path / "build")
    assert result.metrics["deformable_attachments"][0]["overlapping_vertices"] == 0
    assert [w for w in result.warnings if "'tag_mount' joining 'body' and 'tag' pins nothing" in w]


@pytest.mark.slow
def test_two_volumes_glued_together_export_one_attachment(tmp_path: Path) -> None:
    from pxr import Usd

    from sdk._core._usd_export import export_object_to_usd

    namespace: dict[str, object] = {}
    source = Path("sdk/_examples/base/layered_foam_cushion.md").read_text()
    exec(source.split("```python\n", 1)[1].split("```", 1)[0], namespace)
    result = export_object_to_usd(namespace["object_model"], tmp_path / "build")
    (attachment,) = result.metrics["deformable_attachments"]
    assert (attachment["deformable"], attachment["other"]) == ("base_foam", "memory_foam")
    assert attachment["overlapping_vertices"] > 0
    physx = Usd.Stage.Open(result.usdc_path.as_posix())
    scope = physx.GetPrimAtPath("/Asset/Attachments/glue_line")
    assert [
        str(path)
        for n in ("attachable0", "attachable1")
        for path in scope.GetRelationship(f"physxAutoDeformableAttachment:{n}").GetTargets()
    ] == ["/Asset/Links/base_foam", "/Asset/Links/memory_foam"]
    # Two deformables pin only the nodes inside each other; 1-4 mm tore thin bonded layers apart.
    from sdk._core._usd_attachment import VOLUME_PAIR_OVERLAP

    offset = scope.GetAttribute("physxAutoDeformableAttachment:deformableVertexOverlapOffset")
    assert offset.Get() == pytest.approx(VOLUME_PAIR_OVERLAP)
    assert attachment["overlap_m"] == VOLUME_PAIR_OVERLAP
    # Newton has no deformable-pair lowering: the pinned nodes name their partner nodes.
    newton = Usd.Stage.Open(result.newton_usdc_path.as_posix())
    pin = newton.GetPrimAtPath("/Asset/NewtonAttachments/glue_line")
    assert pin.GetAttribute("physics:type1").Get() == "point"
    assert (
        len(pin.GetAttribute("physics:indices0").Get())
        == len(pin.GetAttribute("physics:indices1").Get())
        > 0
    )


def test_deformables_on_one_fitting_within_contact_reach_do_not_collide(tmp_path: Path) -> None:
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    from sdk._core._usd_attachment import filter_linked_deformables

    stage = Usd.Stage.CreateNew(str(tmp_path / "a.usda"))

    def cloth(name: str, z: float) -> str:
        mesh = UsdGeom.Mesh.Define(stage, f"/Asset/Links/{name}")
        mesh.GetPointsAttr().Set([(0, 0, z), (0.1, 0, z), (0, 0.1, z)])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        mesh.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(
            0.004
        )
        return mesh.GetPath()

    coat, belt, far = cloth("coat", 0.0), cloth("belt", 0.004), cloth("far", 0.05)
    buckle = Sdf.Path("/Asset/Links/buckle")
    # A belt 4 mm above the coat (within 2 x 4 mm), both sewn to the buckle: filtered.
    pairs = filter_linked_deformables(
        stage, [(coat, buckle, True), (belt, buckle, True), (far, buckle, True)]
    )
    assert pairs == [("/Asset/Links/belt", "/Asset/Links/coat")]
    rel = UsdPhysics.FilteredPairsAPI(stage.GetPrimAtPath(belt)).GetFilteredPairsRel()
    assert [str(t) for t in rel.GetTargets()] == ["/Asset/Links/coat"]
    # Joined only to each other, not through a rigid fitting: left alone.
    assert filter_linked_deformables(stage, [(coat, belt, False)]) == []
    # The filtered pair is reported: it now passes through itself when handled.
    from sdk._core._usd_attachment import linked_deformable_findings

    (found,) = linked_deformable_findings(stage, pairs)
    assert "'belt' and 'coat' start 4.00 mm apart" in found and "9.0 mm apart" in found


def test_deformables_joined_through_other_parts_within_contact_reach_do_not_collide(
    tmp_path: Path,
) -> None:
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    from sdk._core._usd_attachment import filter_linked_deformables

    stage = Usd.Stage.CreateNew(str(tmp_path / "a.usda"))

    def sheet(name: str, z: float) -> Sdf.Path:
        mesh = UsdGeom.Mesh.Define(stage, f"/Asset/Links/{name}")
        mesh.GetPointsAttr().Set([(0, 0, z), (0.1, 0, z), (0, 0.1, z)])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        mesh.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(
            0.002
        )
        return mesh.GetPath()

    # A leaf pinned to its own stem lies 1 mm on the next stem (within 2 x 2 mm); both stems are
    # tied to one rigid binding, so the leaf and that stem share no fitting.
    stem_a, stem_b, leaf = sheet("stem_a", 0.0), sheet("stem_b", 0.02), sheet("leaf", 0.021)
    sheet("loose", 0.022)  # as close, but of no assembly
    binding = Sdf.Path("/Asset/Links/binding")
    attachments = [(stem_a, binding, True), (stem_b, binding, True), (leaf, stem_a, False)]
    # The leaf and its own stem are left to their attachment, the loose sheet to its contact.
    assert filter_linked_deformables(stage, attachments) == [
        ("/Asset/Links/leaf", "/Asset/Links/stem_b")
    ]


def pair_of_balls() -> ArticulatedObject:
    """Two separate stress balls 10 cm apart, and a loose rigid tag beside them."""
    model = ball_model()
    second = model.part(
        "second",
        body_model=BodyModel.VOLUME_DEFORMABLE,
        volume_deformable=VolumeDeformableProperties.preset("firm_foam", mass=0.054),
    )
    second.visual(mesh_from_geometry(mesh_from_sdf(sdf_sphere(0.035), edge_length=0.004), "b2"))
    model.articulation(
        "pair", ArticulationType.FLOATING, "body", second, origin=Origin(xyz=(0.1, 0, 0))
    )
    tag = model.part(
        "tag",
        inertial=Inertial.from_geometry(Box((0.01, 0.01, 0.01)), mass=0.001),
        rigid_body=RigidBodyProperties(),
    )
    tag.visual(Box((0.01, 0.01, 0.01)))
    model.articulation(
        "loose_tag", ArticulationType.FLOATING, "body", tag, origin=Origin(xyz=(0, 0.1, 0))
    )
    return model


def test_separate_volumes_and_a_loose_rigid_piece_take_floating_edges() -> None:
    pair_of_balls().validate(strict=True)


@pytest.mark.slow
def test_separate_volumes_export_independent_bodies(tmp_path: Path) -> None:
    from pxr import Usd, UsdPhysics

    from sdk._core._usd_export import export_object_to_usd

    result = export_object_to_usd(pair_of_balls(), tmp_path / "build")
    assert result.metrics["floating_placement_count"] == 2
    assert not result.metrics.get("deformable_attachments")
    physx = Usd.Stage.Open(result.usdc_path.as_posix())
    assert not [p for p in physx.Traverse() if p.IsA(UsdPhysics.Joint)]
    assert not physx.GetPrimAtPath("/Asset/Attachments").IsValid()
    tag = physx.GetPrimAtPath("/Asset/Links/tag")
    assert tag.HasAPI(UsdPhysics.RigidBodyAPI) and not tag.HasAPI(UsdPhysics.FilteredPairsAPI)


def ball_with_patch(tmp_path: Path, height: float) -> ArticulatedObject:
    """The ball with a 2 cm cloth patch FIXED to it, its centre ``height`` above the ball's
    centre (the ball's top is at 0.035)."""

    from sdk import (
        NewtonSurfaceProperties,
        PhysxSurfaceProperties,
        SurfaceDeformableProperties,
        surface_grid,
    )

    model = ball_model()
    patch = model.part(
        "patch",
        body_model=BodyModel.SURFACE_DEFORMABLE,
        surface_deformable=SurfaceDeformableProperties(
            thickness=0.002,
            density=250,
            youngs_modulus=100000,
            poissons_ratio=0.3,
            provenance="assumed",
            physx=PhysxSurfaceProperties(
                bend_stiffness=0.0,
                elasticity_damping=0.005,
                bend_damping=0,
                static_friction=0.25,
                dynamic_friction=0.25,
                rest_offset=0.001,
                contact_offset=0.002,
            ),
            newton=NewtonSurfaceProperties(
                tri_ke=76.923,
                tri_ka=65.934,
                tri_kd=0.005,
                edge_ke=0,
                edge_kd=0,
                particle_radius=0.002,
                contact_ke=1000,
                contact_kd=0.1,
                friction=0.25,
            ),  # fmt: skip
        ),
    )
    patch.visual(
        mesh_from_geometry(surface_grid(0.02, 0.02, rows=4, columns=4), tmp_path / "patch.obj"),
        origin=Origin(xyz=(0.0, 0.0, height)),
    )
    model.articulation("sewn", ArticulationType.FIXED, "body", "patch")
    return model


def test_a_pinned_volume_beside_a_cloth_does_not_raise_its_iterations(tmp_path: Path) -> None:
    from dataclasses import replace

    from pxr import Usd

    from sdk._core._usd_export import export_object_to_usd
    from sdk._core.volume import (
        DEFAULT_SOLVER_ITERATIONS,
        PINNED_SOLVER_ITERATIONS,
    )

    iterations = []
    for resolution in (None, 48):
        model = ball_with_patch(tmp_path, 0.036)
        body = model.parts[0]
        body.volume_deformable = replace(body.volume_deformable, resolution=resolution)
        tag = model.part(
            "tag",
            inertial=Inertial.from_geometry(Box((0.01, 0.01, 0.01)), mass=0.001),
            rigid_body=RigidBodyProperties(),
        )
        tag.visual(Box((0.01, 0.01, 0.01)), origin=Origin(xyz=(0.0, 0.0, -0.030)))
        model.articulation("tag_mount", ArticulationType.FIXED, "body", tag)
        result = export_object_to_usd(model, tmp_path / f"build_{resolution}")
        physx = Usd.Stage.Open(result.usdc_path.as_posix())
        prim = physx.GetPrimAtPath("/Asset/Links/body")
        iterations.append(
            prim.GetAttribute("physxDeformableBody:solverPositionIterationCount").Get()
        )
    # GPU PhysX runs the cloth at the volume's count: the pin may lower a fine grid's, not raise.
    assert iterations == [DEFAULT_SOLVER_ITERATIONS, PINNED_SOLVER_ITERATIONS]


@pytest.mark.slow
def test_a_cloth_sewn_onto_a_volume_holds_only_the_nodes_on_or_in_it(tmp_path: Path) -> None:
    from pxr import Usd

    from sdk._core._usd_attachment import SURFACE_ON_VOLUME_HOLDING_DISTANCE
    from sdk._core._usd_export import export_object_to_usd

    # 2.5 mm above the ball's top: inside the simulation grid, which reaches up to one cell
    # beyond the visual surface, but no node within 1.5 mm of the ball, so it is held nowhere.
    result = export_object_to_usd(ball_with_patch(tmp_path, 0.0375), tmp_path / "above")
    (attachment,) = result.metrics["deformable_attachments"]
    assert attachment["overlap_m"] == SURFACE_ON_VOLUME_HOLDING_DISTANCE
    assert attachment["overlapping_vertices"] > 0
    assert attachment["holding_vertices"] == 0 and attachment["counted_part"] == "patch"
    # PhysX is given the holding distance as the offset, so it pins the nodes counted as holding.
    physx = Usd.Stage.Open(result.usdc_path.as_posix())
    scope = physx.GetPrimAtPath("/Asset/Attachments/sewn")
    offset = scope.GetAttribute("physxAutoDeformableAttachment:deformableVertexOverlapOffset")
    assert offset.Get() == pytest.approx(SURFACE_ON_VOLUME_HOLDING_DISTANCE)
    assert attachment["holding_offset_m"] == SURFACE_ON_VOLUME_HOLDING_DISTANCE
    assert [w for w in result.warnings if "'sewn' joining 'body' and 'patch' pins nothing" in w]
    # 1 mm above the top: its middle nodes lie within 1.5 mm and hold.
    result = export_object_to_usd(ball_with_patch(tmp_path, 0.036), tmp_path / "near")
    (attachment,) = result.metrics["deformable_attachments"]
    assert attachment["holding_vertices"] > 0
    assert not [w for w in result.warnings if "pins nothing" in w]
    # Sunk 2 mm, all but its corners lie inside the ball.
    result = export_object_to_usd(ball_with_patch(tmp_path, 0.033), tmp_path / "sunk")
    (attachment,) = result.metrics["deformable_attachments"]
    assert attachment["holding_vertices"] >= 9
    assert not [w for w in result.warnings if "'sewn'" in w]


@pytest.mark.slow
def test_check_fails_a_deformable_attachment_that_holds_nothing(tmp_path: Path) -> None:
    from sdk import TestContext
    from usdcraft.compile.physics_checks import (
        GENERATION_DEFORMABLE_ATTACHMENT_HOLDING_CHECK,
        _check_generation_deformable_bodies,
    )

    def report(model: ArticulatedObject):
        ctx = TestContext(model)
        _check_generation_deformable_bodies(ctx, model, asset_root=None)
        return ctx.report()

    for model, passes in (
        (ball_with_tag(), True),
        (ball_with_tag(sunk=-0.02), False),
        (ball_with_patch(tmp_path, 0.033), True),
        (ball_with_patch(tmp_path, 0.0375), False),
    ):
        result = report(model)
        assert GENERATION_DEFORMABLE_ATTACHMENT_HOLDING_CHECK in result.checks
        assert result.passed is passes
        assert ("pins nothing" in str(result.failures)) is not passes
    # A model without a deformable attachment does not record the check.
    assert GENERATION_DEFORMABLE_ATTACHMENT_HOLDING_CHECK not in report(ball_model()).checks


def test_an_attachment_holding_one_or_two_nodes_warns() -> None:
    from sdk._core._usd_attachment import attachment_holding_findings

    def entry(holding: int, *, rigid: bool) -> dict[str, object]:
        return {
            "articulation": "bond",
            "deformable": "fruit",
            "other": "calyx",
            "counted_part": "fruit" if rigid else "calyx",
            "overlap_m": 0.004 if rigid else 0.0,
            "holding_offset_m": 0.004 if rigid else 0.0015,
            "overlapping_vertices": 500,
            "holding_vertices": holding,
            "rigid_partner": rigid,
        }

    errors, warnings = attachment_holding_findings(
        [entry(0, rigid=False), entry(1, rigid=False), entry(2, rigid=True), entry(3, rigid=True)]
    )
    assert len(errors) == 1 and "no vertex of 'calyx' lies within 1.5 mm of 'fruit'" in errors[0]
    # A rigid fitting on one or two nodes (a rivet, a snap) is not reported.
    (warning,) = warnings
    assert "holds only 1 vertex(es) of 'calyx' within 1.5 mm of 'fruit'" in warning
    errors, _ = attachment_holding_findings([entry(0, rigid=True)])
    assert "no vertex of 'fruit' lies within 4 mm of 'calyx'" in errors[0]


def test_a_heavy_rigid_fitting_on_one_node_warns() -> None:
    # A shower curtain's 16 g hem weight pinned one 0.1 g node of its film and tore it out;
    # a light fitting on one node (a rivet, a snap) still is not reported.
    from sdk._core._usd_attachment import attachment_holding_findings

    def fitting(holding: int, fitting_g: float) -> dict[str, object]:
        return {
            "articulation": "sealed_2",
            "deformable": "film",
            "other": "ballast",
            "counted_part": "film",
            "overlap_m": 0.004,
            "holding_offset_m": 0.004,
            "overlapping_vertices": holding,
            "holding_vertices": holding,
            "rigid_partner": True,
            "fitting_mass_kg": fitting_g / 1000,
            "pinned_mass_kg": holding * 0.0001,
        }

    _, warnings = attachment_holding_findings([fitting(1, 16.0), fitting(1, 0.5), fitting(3, 16.0)])
    (warning,) = warnings
    assert "holds only 1 vertex(es) of 'film'" in warning and "16 g 'ballast'" in warning


def test_a_dynamic_volume_under_15_mm_warns() -> None:
    cap = trimesh.creation.icosphere(subdivisions=3, radius=0.004)
    info = volume_diagnostics(
        cap.vertices, cap.faces, VolumeDeformableProperties.preset("soft_foam", mass=1e-4)
    )
    assert any("Make a soft part this small" in m for m in volume_warnings("cap", info))
    ball = trimesh.creation.icosphere(subdivisions=3, radius=0.03)
    info = volume_diagnostics(
        ball.vertices, ball.faces, VolumeDeformableProperties.preset("soft_foam", mass=0.02)
    )
    assert not any("Make a soft part this small" in m for m in volume_warnings("ball", info))


def test_pinned_nodes_resting_in_a_neighbouring_body_do_not_collide_with_it(tmp_path: Path) -> None:
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    from sdk._core._usd_attachment import filter_pinned_contacts

    stage = Usd.Stage.CreateNew(str(tmp_path / "a.usda"))

    def body(name: str, x: float) -> Sdf.Path:
        prim = UsdGeom.Xform.Define(stage, f"/Asset/Links/{name}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        cube = UsdGeom.Cube.Define(stage, f"/Asset/Links/{name}/collision")
        cube.GetSizeAttr().Set(0.02)
        cube.AddTranslateOp().Set((x, 0.0, 0.0))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        return prim.GetPath()

    # A leaf whose base is sewn to one stem segment and reaches into the next one.
    segment, neighbour, far = body("segment", 0.0), body("neighbour", 0.02), body("far", 0.5)
    leaf = UsdGeom.Mesh.Define(stage, "/Asset/Links/leaf")
    leaf.GetPointsAttr().Set([(0.0, 0.0, 0.0), (0.0105, 0.0, 0.0), (0.0, 0.03, 0.0)])
    UsdPhysics.CollisionAPI.Apply(leaf.GetPrim())
    leaf.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.002)
    pairs = filter_pinned_contacts(stage, [(leaf.GetPath(), segment, True)])
    assert pairs == [(str(neighbour), "/Asset/Links/leaf")]
    assert str(far) not in {a for a, _ in pairs}
    # A page glued at its edge and resting 1.5 mm from the text block (rest offset 2 mm) keeps
    # its contact with the block.
    page = UsdGeom.Mesh.Define(stage, "/Asset/Links/page")
    page.GetPointsAttr().Set([(0.0, 0.0, 0.0), (0.0085, 0.0, 0.0), (0.0, 0.03, 0.0)])
    UsdPhysics.CollisionAPI.Apply(page.GetPrim())
    page.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.002)
    assert filter_pinned_contacts(stage, [(page.GetPath(), segment, True)]) == []
    # Attached only to another deformable: no rigid fitting, nothing to filter.
    assert filter_pinned_contacts(stage, [(leaf.GetPath(), segment, False)]) == []


def test_a_sheet_pinned_at_its_edge_keeps_contact_with_a_body_it_lies_on(tmp_path: Path) -> None:
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    from sdk._core._usd_attachment import filter_pinned_contacts

    stage = Usd.Stage.CreateNew(str(tmp_path / "a.usda"))

    def body(
        name: str, size: tuple[float, float, float], at: tuple[float, float, float]
    ) -> Sdf.Path:
        prim = UsdGeom.Xform.Define(stage, f"/Asset/Links/{name}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        cube = UsdGeom.Cube.Define(stage, f"/Asset/Links/{name}/collision")
        cube.GetSizeAttr().Set(1.0)
        cube.AddTranslateOp().Set(at)
        cube.AddScaleOp().Set(size)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        return prim.GetPath()

    # An album sleeve sewn at its edge to the cover margin, the edge also sunk into the case, and
    # the rest of the sleeve lying 1.5 mm over the case (rest offset 2 mm).
    body("case", (0.2, 0.2, 0.01), (0.1, 0.0, -0.005))
    margin = body("margin", (0.01, 0.2, 0.01), (-0.005, 0.0, 0.0))
    sleeve = UsdGeom.Mesh.Define(stage, "/Asset/Links/sleeve")
    sleeve.GetPointsAttr().Set(
        [(i * 0.02, j * 0.02, 0.0015 if i else 0.0) for i in range(10) for j in range(-4, 5)]
    )
    UsdPhysics.CollisionAPI.Apply(sleeve.GetPrim())
    prim = sleeve.GetPrim()
    prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.002)
    prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.002)
    findings: list[str] = []
    assert filter_pinned_contacts(stage, [(sleeve.GetPath(), margin, True)], findings) == []
    assert len(findings) == 1 and "lies on" in findings[0] and "case" in findings[0]


def test_a_sheet_lying_on_a_rigid_body_gets_the_impact_contact_offset(tmp_path: Path) -> None:
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    from sdk._core._usd_attachment import (
        SURFACE_IMPACT_CONTACT_OFFSET_M,
        raise_impact_contact_offsets,
    )

    stage = Usd.Stage.CreateNew(str(tmp_path / "a.usda"))
    block = UsdGeom.Xform.Define(stage, "/Asset/Links/block").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(block)
    cube = UsdGeom.Cube.Define(stage, "/Asset/Links/block/c")
    cube.GetSizeAttr().Set(0.1)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

    def sheet(name: str, x: float) -> Sdf.Path:
        mesh = UsdGeom.Mesh.Define(stage, f"/Asset/Links/{name}")
        grid = [(x + i * 0.02, j * 0.02, 0.052) for i in range(5) for j in range(-2, 3)]
        mesh.GetPointsAttr().Set(grid)
        mesh.GetPrim().CreateAttribute(
            "physxCollision:contactOffset", Sdf.ValueTypeNames.Float
        ).Set(0.002)
        return mesh.GetPath()

    # A leaf lying on its block and a cloth that only reaches over the block's edge.
    leaf, cloth = sheet("leaf", -0.04), sheet("cloth", 0.04)
    raised = raise_impact_contact_offsets(
        stage, {"leaf": (leaf, leaf), "cloth": (cloth, cloth)}, {"block": block.GetPath()}
    )
    assert raised == ["leaf"]
    offset = stage.GetPrimAtPath(leaf).GetAttribute("physxCollision:contactOffset").Get()
    assert offset == pytest.approx(SURFACE_IMPACT_CONTACT_OFFSET_M)
    assert stage.GetPrimAtPath(cloth).GetAttribute("physxCollision:contactOffset").Get() == (
        pytest.approx(0.002)
    )


@pytest.mark.slow
def test_a_part_welded_to_a_volume_fitting_just_off_its_surface_does_not_collide_with_it(
    tmp_path: Path,
) -> None:
    from pxr import Usd, UsdPhysics

    from sdk._core._usd_export import export_object_to_usd

    # A strap welded to the ball's tag, 0.8 mm above the ball beside it (rest offset 2.5 mm): the
    # pinned nodes cannot move away from it, so contact would push against the pins.
    model = ball_with_tag()
    strap_shape = Box((0.01, 0.01, 0.002))
    strap = model.part(
        "strap",
        inertial=Inertial.from_geometry(strap_shape, mass=0.001),
        rigid_body=RigidBodyProperties(),
    )
    top = float(np.sqrt(0.035**2 - 0.012**2))
    strap.visual(strap_shape, origin=Origin(xyz=(0.012, 0.0, top + 0.0008 + 0.001)))
    model.articulation("strap_weld", ArticulationType.FIXED, "tag", strap)
    result = export_object_to_usd(model, tmp_path / "build")
    physx = Usd.Stage.Open(result.usdc_path.as_posix())
    rel = UsdPhysics.FilteredPairsAPI(
        physx.GetPrimAtPath("/Asset/Links/strap")
    ).GetFilteredPairsRel()
    assert "/Asset/Links/body" in [str(t) for t in rel.GetTargets()]


def test_layers_sewn_to_one_soft_part_within_contact_reach_do_not_collide(tmp_path: Path) -> None:
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    from sdk._core._usd_attachment import filter_linked_deformables

    # Two tulle layers 4 mm apart (rest offsets 2 x 4 mm), both sewn into a soft waistband.
    stage = Usd.Stage.CreateNew(str(tmp_path / "tutu.usda"))

    def layer(name: str, z: float) -> Sdf.Path:
        mesh = UsdGeom.Mesh.Define(stage, f"/Asset/Links/{name}")
        mesh.GetPointsAttr().Set([(0, 0, z), (0.1, 0, z), (0, 0.1, z)])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        mesh.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(
            0.004
        )
        return mesh.GetPath()

    inner, outer = layer("tulle_0", 0.0), layer("tulle_1", 0.004)
    waistband = Sdf.Path("/Asset/Links/waistband")
    pairs = filter_linked_deformables(stage, [(inner, waistband, False), (outer, waistband, False)])
    assert pairs == [("/Asset/Links/tulle_0", "/Asset/Links/tulle_1")]


def test_a_shell_buried_in_a_rigid_insert_of_its_padding_does_not_collide_with_it(
    tmp_path: Path,
) -> None:
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    from sdk._core._usd_attachment import filter_assembly_sunk_contacts

    # A glove's leather shell bonded to its foam padding, which holds a rigid wrist insert that
    # the shell passes through.
    stage = Usd.Stage.CreateNew(str(tmp_path / "glove.usda"))
    insert = UsdGeom.Xform.Define(stage, "/Asset/Links/insert").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(insert)
    box = UsdGeom.Cube.Define(stage, "/Asset/Links/insert/collision")
    box.GetSizeAttr().Set(0.02)
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    shell = UsdGeom.Mesh.Define(stage, "/Asset/Links/shell")
    shell.GetPointsAttr().Set([(0, 0, 0), (0.1, 0, 0), (0, 0.1, 0)])
    UsdPhysics.CollisionAPI.Apply(shell.GetPrim())
    shell.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(
        0.002
    )
    padding = Sdf.Path("/Asset/Links/padding")
    pairs = filter_assembly_sunk_contacts(
        stage, [(shell.GetPath(), padding, False), (padding, insert.GetPath(), True)]
    )
    assert pairs == [("/Asset/Links/insert", "/Asset/Links/shell")]


def test_a_cover_on_padding_does_not_collide_with_a_rigid_core_buried_in_the_padding(
    tmp_path: Path,
) -> None:
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    from sdk._core._usd_attachment import filter_assembly_sunk_contacts

    # A padded hanger: a satin cover bonded onto foam padding, which holds a rigid core 5 mm
    # inside the cover (rest offset 1.5 mm). Its drawn mesh is out of reach, but PhysX collides
    # with the core's convex hulls, which can stand out through the padding.
    stage = Usd.Stage.CreateNew(str(tmp_path / "hanger.usda"))
    core = UsdGeom.Xform.Define(stage, "/Asset/Links/core").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(core)
    box = UsdGeom.Cube.Define(stage, "/Asset/Links/core/collision")
    box.GetSizeAttr().Set(0.02)
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    padding = UsdGeom.Xform.Define(stage, "/Asset/Links/padding").GetPrim()
    source = UsdGeom.Mesh.Define(stage, "/Asset/Links/padding/Visual")
    half = 0.015
    corners = [(x, y, z) for x in (-half, half) for y in (-half, half) for z in (-half, half)]
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    source.GetPointsAttr().Set(corners)
    source.GetFaceVertexCountsAttr().Set([4] * 6)
    source.GetFaceVertexIndicesAttr().Set([i for quad in quads for i in quad])
    padding.CreateRelationship("physxDeformableBody:cookingSourceMesh").SetTargets(
        [source.GetPath()]
    )
    cover = UsdGeom.Mesh.Define(stage, "/Asset/Links/cover")
    z = half + 0.0004
    cover.GetPointsAttr().Set([(-half, -half, z), (half, -half, z), (-half, half, z)])
    UsdPhysics.CollisionAPI.Apply(cover.GetPrim())
    cover.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(
        0.0015
    )
    links = [(cover.GetPath(), padding.GetPath(), False), (padding.GetPath(), core.GetPath(), True)]
    assert filter_assembly_sunk_contacts(stage, links) == [
        ("/Asset/Links/core", "/Asset/Links/cover")
    ]
    # A core reaching out through the padding is not buried, and stays out of reach.
    box.GetSizeAttr().Set(0.04)
    UsdPhysics.FilteredPairsAPI(core).GetFilteredPairsRel().ClearTargets(True)
    cover.GetPointsAttr().Set([(-0.05, -0.05, 0.03), (-0.04, -0.05, 0.03), (-0.05, -0.04, 0.03)])
    assert filter_assembly_sunk_contacts(stage, links) == []


def test_a_rigid_sewn_to_a_cover_does_not_collide_with_the_volume_it_sits_in(
    tmp_path: Path,
) -> None:
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    from sdk._core._usd_attachment import filter_assembly_sunk_contacts

    # A tablet stand: a cover bonded onto a foam volume, with a rigid ledge sewn to the cover and
    # sunk into the foam; a tag sewn to the cover outside the foam keeps its contact.
    stage = Usd.Stage.CreateNew(str(tmp_path / "stand.usda"))

    def body(name: str, x: float) -> Sdf.Path:
        prim = UsdGeom.Xform.Define(stage, f"/Asset/Links/{name}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        cube = UsdGeom.Cube.Define(stage, f"/Asset/Links/{name}/collision")
        cube.GetSizeAttr().Set(0.01)
        cube.AddTranslateOp().Set((x, 0.0, 0.0))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        return prim.GetPath()

    ledge, tag = body("ledge", 0.017), body("tag", 0.03)
    foam = UsdGeom.Xform.Define(stage, "/Asset/Links/foam").GetPrim()
    source = UsdGeom.Mesh.Define(stage, "/Asset/Links/foam/Visual")
    half = 0.015
    corners = [(x, y, z) for x in (-half, half) for y in (-half, half) for z in (-half, half)]
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    source.GetPointsAttr().Set(corners)
    source.GetFaceVertexCountsAttr().Set([4] * 6)
    source.GetFaceVertexIndicesAttr().Set([i for quad in quads for i in quad])
    foam.CreateRelationship("physxDeformableBody:cookingSourceMesh").SetTargets([source.GetPath()])
    cover = Sdf.Path("/Asset/Links/cover")
    links = [(cover, foam.GetPath(), False), (cover, ledge, True), (cover, tag, True)]
    assert filter_assembly_sunk_contacts(stage, links) == [
        ("/Asset/Links/ledge", "/Asset/Links/foam")
    ]
    # Fastened to the foam itself, the ledge is left to filter_pinned_contacts.
    UsdPhysics.FilteredPairsAPI(stage.GetPrimAtPath(ledge)).GetFilteredPairsRel().ClearTargets(True)
    links.append((foam.GetPath(), ledge, True))
    assert filter_assembly_sunk_contacts(stage, links) == []


def test_a_rigid_running_through_a_pinned_volume_does_not_collide_with_it(
    tmp_path: Path,
) -> None:
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    from sdk._core._usd_attachment import filter_pinned_contacts

    # A door stopper: a rubber cap pinned to the wire's crimp, with the wire's last segment
    # running through the cap far from the pins; a segment outside the cap keeps its contact.
    stage = Usd.Stage.CreateNew(str(tmp_path / "stopper.usda"))

    def body(name: str, at: tuple[float, float, float]) -> Sdf.Path:
        prim = UsdGeom.Xform.Define(stage, f"/Asset/Links/{name}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        cube = UsdGeom.Cube.Define(stage, f"/Asset/Links/{name}/collision")
        cube.GetSizeAttr().Set(0.01)
        cube.AddTranslateOp().Set(at)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        return prim.GetPath()

    crimp = body("crimp", (0.012, 0.012, 0.012))
    body("segment_inside", (-0.008, 0.0, 0.0))
    body("segment_outside", (-0.05, 0.0, 0.0))
    cap = UsdGeom.Xform.Define(stage, "/Asset/Links/cap").GetPrim()
    source = UsdGeom.Mesh.Define(stage, "/Asset/Links/cap/Visual")
    half = 0.015
    corners = [(x, y, z) for x in (-half, half) for y in (-half, half) for z in (-half, half)]
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    source.GetPointsAttr().Set(corners)
    source.GetFaceVertexCountsAttr().Set([4] * 6)
    source.GetFaceVertexIndicesAttr().Set([i for quad in quads for i in quad])
    cap.CreateRelationship("physxDeformableBody:cookingSourceMesh").SetTargets([source.GetPath()])
    assert filter_pinned_contacts(stage, [(cap.GetPath(), crimp, True)]) == [
        ("/Asset/Links/segment_inside", "/Asset/Links/cap")
    ]


@pytest.mark.slow
def test_volumes_on_one_rigid_fitting_within_contact_reach_do_not_collide(tmp_path: Path) -> None:
    from pxr import Usd, UsdPhysics

    from sdk._core._usd_export import export_object_to_usd

    # Two grapes 2 mm apart on one stem (rest offsets 2 x 2.5 mm), each pinned to it.
    model = ball_with_tag()
    second = model.part(
        "second",
        body_model=BodyModel.VOLUME_DEFORMABLE,
        volume_deformable=VolumeDeformableProperties.preset("firm_foam", mass=0.054),
    )
    second.visual(
        mesh_from_geometry(mesh_from_sdf(sdf_sphere(0.035), edge_length=0.004), "grape2"),
        origin=Origin(xyz=(0.072, 0.0, 0.0)),
    )
    stem_shape = Box((0.08, 0.01, 0.01))
    model.parts[1].visuals.clear()
    model.parts[1].visual(stem_shape, origin=Origin(xyz=(0.036, 0.0, 0.031)))
    model.articulation("grape2_on_stem", ArticulationType.FIXED, "tag", second)
    result = export_object_to_usd(model, tmp_path / "build")
    physx = Usd.Stage.Open(result.usdc_path.as_posix())
    pairs = {
        (str(p.GetPath()), str(t))
        for p in physx.Traverse()
        if p.HasAPI(UsdPhysics.FilteredPairsAPI)
        for t in UsdPhysics.FilteredPairsAPI(p).GetFilteredPairsRel().GetTargets()
    }
    assert {
        ("/Asset/Links/body", "/Asset/Links/second"),
        ("/Asset/Links/second", "/Asset/Links/body"),
    } & pairs


def test_voxel_tetrahedra_fill_a_closed_surface_conformingly() -> None:
    from sdk._core._volume_tets import boundary_faces, signed_volumes, voxel_tetrahedra

    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.05)
    tets = voxel_tetrahedra(sphere.vertices, sphere.faces, 10)
    assert (signed_volumes(tets.vertices, tets.tetrahedra) > 0).all()
    shell = trimesh.Trimesh(tets.vertices, boundary_faces(tets.tetrahedra), process=False)
    # One closed, outward boundary: the tetrahedra share their grid nodes.
    assert shell.is_watertight
    assert shell.volume == pytest.approx(tets.info["tet_volume_m3"])
    # Snapped onto the surface, the grid keeps the sphere's volume within a few percent.
    assert tets.info["tet_volume_m3"] == pytest.approx(sphere.volume, rel=0.05)
    assert tets.info["voxel_volume_m3"] > 1.3 * sphere.volume


def test_newton_entry_carries_the_volume_as_a_canonical_tetmesh(tmp_path: Path) -> None:
    from pxr import Usd, UsdGeom, UsdShade

    from sdk._core._usd_export import export_object_to_usd

    result = export_object_to_usd(ball_model(), tmp_path / "build")
    stage = Usd.Stage.Open(str(result.newton_usdc_path))
    body = stage.GetPrimAtPath("/Asset/Links/body")
    tetmesh = UsdGeom.TetMesh(body.GetChild("NewtonSimulation"))
    applied = lambda prim: prim.GetMetadata("apiSchemas").GetAppliedItems()  # noqa: E731
    assert body.GetCustomDataByKey("usdcraft:newtonLoader") == "newton.add_usd.volume.v1"
    assert "PhysicsDeformableBodyAPI" in applied(body)
    assert "PhysicsVolumeDeformableSimAPI" in applied(tetmesh.GetPrim())
    points = np.asarray(tetmesh.GetPointsAttr().Get())
    indices = np.asarray(tetmesh.GetTetVertexIndicesAttr().Get()).reshape(-1, 4)
    assert len(indices) > 1000
    material, _ = UsdShade.MaterialBindingAPI(body).ComputeBoundMaterial("physics")
    density = material.GetPrim().GetAttribute("physics:density").Get()
    from sdk._core._volume_tets import signed_volumes

    assert density * signed_volumes(points, indices).sum() == pytest.approx(0.054, rel=1e-4)
    # Young's modulus is the PhysX one scaled to the stiffness PhysX reaches.
    from sdk._core.volume import NEWTON_MODULUS_SCALE, PRESETS

    modulus = material.GetPrim().GetAttribute("physics:youngsModulus").Get()
    assert modulus == pytest.approx(PRESETS["firm_foam"][0] * NEWTON_MODULUS_SCALE, rel=1e-6)
    metrics = result.metrics["newton_volume_tetrahedra"]["body"]
    assert metrics["tetrahedra"] == len(indices)
    # The PhysX entry keeps PhysX's auto volume only.
    physx = Usd.Stage.Open(str(result.usdc_path))
    assert not physx.GetPrimAtPath("/Asset/Links/body/NewtonSimulation")


def test_inside_test_in_chunks_matches_trimesh(monkeypatch) -> None:
    import trimesh

    from sdk._core import _usd_attachment

    # A ribbed bellows-like solid: a torus, whose diagonal-ray candidates cover most of its faces.
    shape = trimesh.creation.torus(major_radius=0.06, minor_radius=0.02)
    axes = [np.linspace(-0.09, 0.09, 23)] * 2 + [np.linspace(-0.03, 0.03, 9)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    monkeypatch.setattr(_usd_attachment, "CONTAINS_CHUNK", 700)
    inside = _usd_attachment._contains_in_chunks(shape, points)
    assert np.array_equal(inside, shape.contains(points))
    assert 0 < inside.sum() < len(points)
