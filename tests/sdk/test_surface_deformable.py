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
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from sdk import (
    ArticulatedObject,
    BaseMode,
    BodyModel,
    NewtonSurfaceProperties,
    PhysxSurfaceProperties,
    SurfaceDeformableProperties,
    SurfaceFold,
    SurfaceShell,
    SurfaceWrinkles,
    ValidationError,
    mesh_from_geometry,
    surface_grid,
)
from sdk._core._urdf_export import compile_object_to_urdf_xml
from sdk._core._usd_export import export_object_to_usd
from sdk._core._usd_surface import surface_area
from sdk._core._usd_validate import _validate_usd_asset
from sdk._core.deformable import fold_surface_points, wrinkle_surface_points
from sdk._core.exact_collisions import compile_object_model_with_exact_collisions


def properties() -> SurfaceDeformableProperties:
    return SurfaceDeformableProperties(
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
            particle_radius=0.0015,
            contact_ke=1000,
            contact_kd=0.1,
            friction=0.25,
        ),
    )


def cloth_model(tmp_path: Path) -> ArticulatedObject:
    model = ArticulatedObject("cloth", base_mode=BaseMode.FLOATING, assets=tmp_path)
    part = model.part(
        "cloth", body_model=BodyModel.SURFACE_DEFORMABLE, surface_deformable=properties()
    )
    part.visual(
        mesh_from_geometry(surface_grid(0.3, 0.28, rows=8, columns=8), tmp_path / "surface.obj")
    )
    return model


def test_two_backend_surface_and_mass(tmp_path: Path) -> None:
    model = cloth_model(tmp_path)
    result = export_object_to_usd(model, tmp_path / "build")
    assert result.metrics["collision_shape_counts"]["deformable_live"] == 1
    for path, backend in ((result.usdc_path, "physx"), (result.newton_usdc_path, "newton")):
        stage = Usd.Stage.Open(str(path))
        body = stage.GetPrimAtPath("/Asset/Links/cloth")
        meshes = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
        assert len(meshes) == 1
        mesh = UsdGeom.Mesh(meshes[0])
        assert meshes[0].HasAPI(UsdPhysics.CollisionAPI)
        assert not body.HasAPI(UsdPhysics.RigidBodyAPI)
        assert body.GetAttribute("omniphysics:mass").Get() == pytest.approx(0.042)
        assert len(mesh.GetPointsAttr().Get()) == 81
        assert len(mesh.GetPrim().GetAttribute("omniphysics:restTriVtxIndices").Get()) == 128
        assert UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").HasValue()
        material, _ = UsdShade.MaterialBindingAPI(body).ComputeBoundMaterial("physics")
        assert material
        if backend == "physx":
            schemas = material.GetPrim().GetMetadata("apiSchemas").GetAppliedItems()
            assert "OmniPhysicsBaseMaterialAPI" in schemas
            assert "OmniPhysicsDeformableMaterialAPI" in schemas
            assert "PhysxDeformableMaterialAPI" in schemas
            assert material.GetPrim().GetAttribute("omniphysics:density").Get() == 250
            assert meshes[0].GetAttribute("physxCollision:restOffset").Get() == pytest.approx(0.001)
            # A folded cloth must keep its layers apart.
            assert body.GetAttribute("physxDeformableBody:selfCollision").Get() is True
            # Its layers stay apart however many solver iterations the scene runs.
            assert body.GetAttribute("physxDeformableBody:collisionPairUpdateFrequency").Get() == 16
        else:
            assert material.GetPrim().GetAttribute("newton:density").Get() == 0.5
            assert not meshes[0].GetAttribute("physxCollision:restOffset")


def test_newton_entry_carries_canonical_surface_schemas(tmp_path: Path) -> None:
    result = export_object_to_usd(cloth_model(tmp_path), tmp_path / "build")
    stage = Usd.Stage.Open(str(result.newton_usdc_path))
    body = stage.GetPrimAtPath("/Asset/Links/cloth")
    mesh = next(p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh))
    material, _ = UsdShade.MaterialBindingAPI(body).ComputeBoundMaterial("physics")
    applied = lambda prim: prim.GetMetadata("apiSchemas").GetAppliedItems()  # noqa: E731
    assert body.GetCustomDataByKey("usdcraft:newtonLoader") == "newton.add_usd.surface.v1"
    assert "PhysicsDeformableBodyAPI" in applied(body)
    assert "PhysicsSurfaceDeformableSimAPI" in applied(mesh)
    assert "PhysicsSurfaceDeformableMaterialAPI" in applied(material.GetPrim())
    assert len(mesh.GetAttribute("physics:restShapePoints").Get()) == 81
    assert mesh.GetAttribute("physics:restBendAnglesDefault").Get() == "restShape"
    # The thickness carries the particle radius and the density the areal mass of 0.5 kg/m².
    assert list(mesh.GetAttribute("physics:thicknesses").Get()) == pytest.approx([0.003])
    m = material.GetPrim()
    assert m.GetAttribute("physics:density").Get() * 0.003 == pytest.approx(0.5)
    assert m.GetAttribute("physics:surfaceStretchStiffness").Get() == pytest.approx(76.923)
    assert m.GetAttribute("physics:surfaceBendStiffness").Get() == 0
    # The PhysX entry keeps the Isaac Sim names only.
    physx = Usd.Stage.Open(str(result.usdc_path))
    assert "PhysicsDeformableBodyAPI" not in applied(physx.GetPrimAtPath("/Asset/Links/cloth"))


def test_surface_configuration_changes_invalidate_exact_collision_cache(tmp_path: Path) -> None:
    model = cloth_model(tmp_path)
    first = compile_object_model_with_exact_collisions(model)
    model.parts[0].surface_deformable = replace(properties(), density=500)
    second = compile_object_model_with_exact_collisions(model)
    assert first is not second
    assert second.parts[0].surface_deformable.density == 500


@pytest.mark.parametrize(
    "change", [{"thickness": 0}, {"density": float("nan")}, {"poissons_ratio": 0.5}]
)
def test_surface_invalid_material(change: dict) -> None:
    with pytest.raises(ValidationError):
        replace(properties(), **change)


def test_surface_topology_failures() -> None:
    mesh = surface_grid(0.3, 0.28, rows=1, columns=1)
    assert surface_area(mesh.vertices, mesh.faces) == pytest.approx(0.084)
    with pytest.raises(ValidationError, match="duplicate triangles"):
        surface_area(mesh.vertices, mesh.faces * 2)
    with pytest.raises(ValidationError, match="winding"):
        surface_area(mesh.vertices, [mesh.faces[0], tuple(reversed(mesh.faces[1]))])
    with pytest.raises(ValidationError, match="zero-area"):
        surface_area(mesh.vertices, [[0, 0, 1]])
    # Three nearly collinear corners: positive area, but PhysX can go non-finite on it.
    with pytest.raises(ValidationError, match="sliver"):
        surface_area([[0, 0, 0], [1, 0, 0], [0.5, 1e-5, 0]], [[0, 1, 2]])
    with pytest.raises(ValidationError, match="outside"):
        surface_area(mesh.vertices, [[0, 1, 100]])
    assert np.isfinite(surface_area(mesh.vertices, mesh.faces))


def test_surface_material_scope_preserves_existing_rigid_material(tmp_path: Path) -> None:
    model = cloth_model(tmp_path)
    model.physics_material("DynamicSurfaces", static_friction=0.8, dynamic_friction=0.7)
    result = export_object_to_usd(model, tmp_path / "build")
    stage = Usd.Stage.Open(str(result.usdc_path))
    existing = stage.GetPrimAtPath("/Asset/PhysicsMaterials/DynamicSurfaces")
    assert existing.IsA(UsdShade.Material)
    assert UsdPhysics.MaterialAPI(existing).GetDynamicFrictionAttr().Get() == pytest.approx(0.7)
    surface = stage.GetPrimAtPath("/Asset/PhysicsMaterials/DynamicSurfaces_2/cloth")
    assert surface.GetAttribute("omniphysics:density").Get() == 250


def test_dynamic_surface_joins_other_parts_only_by_fixed_attachment(tmp_path: Path) -> None:
    from sdk import ArticulationType, Box

    model = cloth_model(tmp_path)
    model.parts[0].body_model = BodyModel.RIGID
    with pytest.raises(ValidationError, match="requires SURFACE_DEFORMABLE"):
        model.validate(strict=True)
    model.parts[0].body_model = BodyModel.SURFACE_DEFORMABLE
    support = model.part("support")
    support.visual(Box((0.1, 0.1, 0.1)))
    with pytest.raises(ValidationError, match="exactly one root part"):
        model.validate(strict=True)
    model.articulation("slide", ArticulationType.PRISMATIC, support, model.parts[0])
    with pytest.raises(ValidationError, match="must be fixed because it involves non-rigid"):
        model.validate(strict=True)
    model.articulations[0].articulation_type = ArticulationType.FIXED
    model.validate(strict=True)


def test_two_dynamic_surfaces_cannot_be_attached(tmp_path: Path) -> None:
    from sdk import ArticulationType

    model = cloth_model(tmp_path)
    strap = model.part(
        "strap", body_model=BodyModel.SURFACE_DEFORMABLE, surface_deformable=properties()
    )
    strap.visual(
        mesh_from_geometry(surface_grid(0.1, 0.02, rows=2, columns=8), tmp_path / "strap.obj")
    )
    model.articulation("seam", ArticulationType.FIXED, model.parts[0], strap)
    with pytest.raises(ValidationError, match="joins two dynamic surfaces"):
        model.validate(strict=True)


def pair_of_cloths(tmp_path: Path) -> ArticulatedObject:
    """Two separate cloths side by side: the second sock of a pair."""
    from sdk import ArticulationType, Origin

    model = cloth_model(tmp_path)
    second = model.part(
        "second", body_model=BodyModel.SURFACE_DEFORMABLE, surface_deformable=properties()
    )
    second.visual(
        mesh_from_geometry(surface_grid(0.3, 0.28, rows=8, columns=8), tmp_path / "second.obj")
    )
    model.articulation(
        "pair", ArticulationType.FLOATING, model.parts[0], second, origin=Origin(xyz=(0.4, 0, 0))
    )
    return model


def test_separate_cloths_take_a_floating_edge(tmp_path: Path) -> None:
    from sdk import ArticulationType

    model = pair_of_cloths(tmp_path)
    model.validate(strict=True)
    # Sewn together they would need an attachment PhysX cannot make between two surfaces.
    model.articulations[0].articulation_type = ArticulationType.FIXED
    with pytest.raises(ValidationError, match="separate pieces take a FLOATING edge"):
        model.validate(strict=True)
    # A static rest-shape part is welded to its parent and cannot float free.
    model.articulations[0].articulation_type = ArticulationType.FLOATING
    model.parts[1].surface_deformable = None
    with pytest.raises(ValidationError, match="is FLOATING but 'second' is a static"):
        model.validate(strict=True)


@pytest.mark.slow
def test_separate_cloths_export_two_bodies_and_no_joint(tmp_path: Path) -> None:
    result = export_object_to_usd(pair_of_cloths(tmp_path), tmp_path / "build")
    assert result.metrics["collision_shape_counts"]["deformable_live"] == 2
    assert result.metrics["floating_placement_count"] == 1
    stage = Usd.Stage.Open(str(result.usdc_path))
    assert not [p for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)]
    assert not stage.GetPrimAtPath("/Asset/Attachments").IsValid()
    for name, x in (("cloth", 0.0), ("second", 0.4)):
        prim = stage.GetPrimAtPath(f"/Asset/Links/{name}")
        assert prim.GetAttribute("omniphysics:mass").Get() == pytest.approx(0.042)
        assert not prim.HasAPI(UsdPhysics.FilteredPairsAPI)
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
        world = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
        center = points.mean(0) @ world[:3, :3] + world[3, :3]
        assert center[0] == pytest.approx(x, abs=1e-6)


def test_dynamic_surface_rejects_rigid_body_physics(tmp_path: Path) -> None:
    from sdk import Box, Inertial, RigidBodyProperties

    model = cloth_model(tmp_path)
    model.parts[0].inertial = Inertial.from_geometry(Box((0.3, 0.28, 0.002)), mass=0.05)
    with pytest.raises(ValidationError, match="Dynamic surface 'cloth' cannot define inertial"):
        model.validate(strict=True)
    model.parts[0].inertial = None
    model.parts[0].rigid_body = RigidBodyProperties()
    with pytest.raises(ValidationError, match="Dynamic surface 'cloth' cannot define rigid_body"):
        model.validate(strict=True)


def test_surface_uv_seams_weld_into_face_varying_uvs(tmp_path: Path) -> None:
    from sdk import Mesh

    # The OBJ loader splits vertex 1 and 3 at the UV seam between the two triangles.
    source = tmp_path / "seam.obj"
    source.write_text(
        "v 0 0 0\nv 0.2 0 0\nv 0.2 0.2 0\nv 0 0.2 0\n"
        "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvt 0.5 0.5\nvt 0.5 0\n"
        "f 1/1 2/2 3/3\nf 1/5 3/6 4/4\n"
    )
    model = cloth_model(tmp_path)
    model.parts[0].visuals[0].geometry = Mesh(filename=str(source))
    result = export_object_to_usd(model, tmp_path / "build")
    stage = Usd.Stage.Open(str(result.usdc_path))
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Asset/Links/cloth"))
    assert len(mesh.GetPointsAttr().Get()) == 4
    assert list(mesh.GetFaceVertexIndicesAttr().Get()) == [0, 1, 2, 0, 2, 3]
    st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
    assert st.GetInterpolation() == UsdGeom.Tokens.faceVarying
    assert [tuple(uv) for uv in st.ComputeFlattened()][3:5] == [(0.5, 0.5), (0.5, 1.0)]
    # Indexed, so three.js keeps the UVs of a mesh that carries feature GeomSubsets.
    assert st.IsIndexed() and len(st.Get()) == 6
    assert not mesh.GetNormalsAttr().HasAuthoredValue()
    assert result.metrics["surface_deformables"][0]["mass_kg"] == pytest.approx(0.04 * 0.5)


def test_dynamic_surface_urdf_is_explicitly_static(tmp_path: Path) -> None:
    import xml.etree.ElementTree as ET

    root = ET.fromstring(compile_object_to_urdf_xml(cloth_model(tmp_path)))
    assert root.find("link").attrib["usdcraft_body_realization"] == "static_rest_pose"
    assert root.find("link/inertial") is None


def test_surface_material_binding_tamper_and_relocation(tmp_path: Path) -> None:
    import shutil

    result = export_object_to_usd(cloth_model(tmp_path), tmp_path / "build")
    relocated = tmp_path / "relocated"
    shutil.copytree(tmp_path / "build", relocated)
    for entry in ("model.usdc", "model_newton.usdc"):
        backend = "newton" if "newton" in entry else "physx"
        _validate_usd_asset(relocated / "isaac" / entry, backend=backend)
    stage = Usd.Stage.Open(str(result.newton_usdc_path))
    material = stage.GetPrimAtPath("/Asset/PhysicsMaterials/DynamicSurfaces/cloth")
    # A kg/m³ value incorrectly used as kg/m² must fail before downstream registration.
    material.GetAttribute("newton:density").Set(250)
    stage.GetRootLayer().Save()
    with pytest.raises(ValidationError, match="mass differs from area density"):
        _validate_usd_asset(result.newton_usdc_path, backend="newton")


def test_fold_lays_the_lifted_half_on_the_other_half() -> None:
    grid = surface_grid(0.3, 0.2, rows=4, columns=30)
    rest = np.asarray(grid.vertices, dtype=float)
    fold = SurfaceFold(crease=(0, 0), toward=(2, 0), radius=0.004)
    assert fold.toward == (1.0, 0.0)
    folded = fold_surface_points(rest, (fold,))
    still = rest[:, 0] <= 0
    assert np.array_equal(folded[still], rest[still])
    # The far edge lands mirrored over the crease, shortened by the crease arc, 2 * radius up.
    edge = rest[:, 0] == pytest.approx(0.15)
    assert folded[edge, 0] == pytest.approx(-(0.15 - np.pi * 0.004))
    assert folded[edge, 2] == pytest.approx(0.008)
    assert np.array_equal(folded[:, 1], rest[:, 1])
    # A second fold wraps the two-layer stack: its layers stay 2 * radius apart.
    twice = fold_surface_points(folded, (SurfaceFold((0, 0), (0, 1), 0.004),))
    assert twice[:, 2].max() == pytest.approx(2 * (0.004 + 0.008))


@pytest.mark.parametrize(
    "change", [{"radius": 0}, {"toward": (0, 0)}, {"crease": (0, float("nan"))}]
)
def test_fold_rejects_degenerate_input(change: dict) -> None:
    with pytest.raises(ValidationError):
        SurfaceFold(**{"crease": (0, 0), "toward": (1, 0), "radius": 0.004, **change})


def test_rest_wrinkles_keep_the_flat_area_and_plane() -> None:
    grid = surface_grid(0.3, 0.28, rows=24, columns=24)
    flat = np.asarray(grid.vertices, dtype=float)
    faces = np.asarray(grid.faces, dtype=int)
    wrinkles = SurfaceWrinkles(height=0.006, wavelength=0.06, seed=4)
    wrinkled = wrinkle_surface_points(flat, faces, wrinkles)
    assert surface_area(wrinkled, faces.reshape(-1)) == pytest.approx(
        surface_area(flat, faces.reshape(-1)), rel=1e-6
    )
    assert wrinkled[:, 2].min() == pytest.approx(0.0)
    assert np.ptp(wrinkled[:, 2]) > wrinkles.height
    assert np.ptp(wrinkled[:, 0]) < 0.3
    assert np.array_equal(wrinkled, wrinkle_surface_points(flat, faces, wrinkles))
    with pytest.raises(ValidationError, match="flat surface"):
        wrinkle_surface_points(wrinkled, faces, wrinkles)
    with pytest.raises(ValidationError, match="median edge"):
        wrinkle_surface_points(flat, faces, SurfaceWrinkles(height=0.004, wavelength=0.03))
    with pytest.raises(ValidationError, match="third of the wavelength"):
        SurfaceWrinkles(height=0.03, wavelength=0.06)


def test_long_rest_wrinkles_warn_that_they_sag_flat() -> None:
    from sdk._core._surface_diagnostics import surface_diagnostics, surface_warnings

    grid = surface_grid(0.4, 0.4, rows=96, columns=96)
    base = properties()
    # D = 2e-5 N*m at 0.5 kg/m2: gravity-bending length about 16 mm.
    base = replace(base, physx=replace(base.physx, bend_stiffness=2e-5 / base.thickness**3))
    ratios = {}
    for wavelength in (0.035, 0.065):
        props = replace(base, rest_wrinkles=SurfaceWrinkles(height=0.006, wavelength=wavelength))
        diagnostics = surface_diagnostics(grid.vertices, np.asarray(grid.faces).ravel(), props)
        ratios[wavelength] = diagnostics["rest_wrinkles"]["wavelength_to_bending_length"]
        warned = any("sag nearly flat" in m for m in surface_warnings("towel", diagnostics))
        assert warned == (wavelength == 0.065)
    assert ratios[0.035] == pytest.approx(2.19, abs=0.01)


def test_wrinkled_rest_shape_bends_toward_itself_and_keeps_features(tmp_path: Path) -> None:
    from sdk import FeatureRegion

    model = cloth_model(tmp_path)
    wrinkles = SurfaceWrinkles(height=0.01, wavelength=0.16, seed=1)
    model.parts[0].surface_deformable = replace(properties(), rest_wrinkles=wrinkles)
    model.feature(
        "hem",
        "edge",
        "cloth",
        regions=FeatureRegion.box((0, -0.13, 0), (0.3, 0.02, 0.01)),
    )
    result = export_object_to_usd(model, tmp_path / "build")
    for path in (result.usdc_path, result.newton_usdc_path):
        _validate_usd_asset(path, backend="physx" if path == result.usdc_path else "newton")
        stage = Usd.Stage.Open(str(path))
        mesh_prim = stage.GetPrimAtPath("/Asset/Links/cloth")
        assert mesh_prim.GetAttribute("omniphysics:restBendAnglesDefault").Get() == (
            "restShapeDefault"
        )
        rest = np.asarray(mesh_prim.GetAttribute("omniphysics:restShapePoints").Get())
        points = np.asarray(UsdGeom.Mesh(mesh_prim).GetPointsAttr().Get())
        assert np.allclose(rest, points)
        assert np.ptp(rest[:, 2]) > 0.01
        # Feature regions still address the authored flat surface.
        subset = UsdGeom.Subset(mesh_prim.GetChild("hem"))
        assert len(subset.GetIndicesAttr().Get()) == 8


def test_surface_skin_is_a_closed_shell_with_a_rounded_rim() -> None:
    import trimesh

    from sdk._core._usd_surface import skin_points, surface_skin

    grid = surface_grid(0.1, 0.06, rows=6, columns=10)
    points, faces = np.asarray(grid.vertices, float), np.asarray(grid.faces, int)
    for pile in (0.0, 0.0012):
        skin = surface_skin(points, faces, thickness=0.004, edge=0.0025, pile=pile)
        shell = skin_points(points, faces, skin.triangles, skin.barycentrics, skin.offsets)
        mesh = trimesh.Trimesh(shell, skin.faces, process=False)
        assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
        # 10 mm triangles split 4 x 4; the rim reaches half the thickness past the boundary.
        assert len(skin.faces) > 2 * len(faces) * 16
        assert shell[:, 0].max() == pytest.approx(0.052, abs=1e-6 if pile == 0 else 0.0012)
        assert np.abs(shell[:, 2]).max() <= 0.002 + 1e-9
    smooth = surface_skin(points, faces, thickness=0.004, edge=0.0025)
    smooth_volume = trimesh.Trimesh(
        skin_points(points, faces, smooth.triangles, smooth.barycentrics, smooth.offsets),
        smooth.faces,
    ).volume
    # The plate plus a half-round rim around its 0.32 m perimeter.
    assert smooth_volume == pytest.approx(
        0.1 * 0.06 * 0.004 + 0.32 * np.pi * 0.002**2 / 2, rel=0.02
    )
    assert mesh.volume < 0.9 * smooth_volume
    # The embedding follows the surface as it moves.
    moved = points + (0, 0, 0.05)
    assert np.allclose(
        skin_points(moved, faces, skin.triangles, skin.barycentrics, skin.offsets),
        shell + (0, 0, 0.05),
    )


def test_surface_shell_options_are_validated() -> None:
    assert replace(properties(), display_shell=True).display_shell == SurfaceShell()
    assert replace(properties(), display_shell=False).display_shell is None
    with pytest.raises(ValidationError, match="half the thickness"):
        replace(properties(), display_shell=SurfaceShell(pile=0.001))
    with pytest.raises(ValidationError, match="edge"):
        SurfaceShell(edge=0.0001)
    with pytest.raises(ValidationError, match="SurfaceShell"):
        replace(properties(), display_shell="shell")


def test_clip_on_the_cloth_edge_is_a_physx_attachment(tmp_path: Path) -> None:
    from sdk import ArticulationType, Box, Inertial, Origin, RigidBodyProperties

    model = cloth_model(tmp_path)
    jaw = Box((0.1, 0.01, 0.006))
    clip = model.part(
        "clip", inertial=Inertial.from_geometry(jaw, mass=0.01), rigid_body=RigidBodyProperties()
    )
    # The jaw closes around the cloth's +Y edge row.
    clip.visual(jaw, origin=Origin(xyz=(0.0, 0.138, 0.0)))
    model.articulation("clip_mount", ArticulationType.FIXED, "cloth", clip)
    result = export_object_to_usd(model, tmp_path / "build")
    (attachment,) = result.metrics["deformable_attachments"]
    assert (attachment["deformable"], attachment["other"]) == ("cloth", "clip")
    # Three 37.5 mm grid columns lie inside the 10 cm jaw.
    assert attachment["overlapping_vertices"] == 3
    stage = Usd.Stage.Open(str(result.usdc_path))
    scope = stage.GetPrimAtPath("/Asset/Attachments/clip_mount")
    assert [
        str(p)
        for p in scope.GetRelationship("physxAutoDeformableAttachment:attachable0").GetTargets()
    ] == ["/Asset/Links/cloth"]
    assert stage.GetPrimAtPath("/Asset/Links/clip").HasAPI(UsdPhysics.RigidBodyAPI)
    # A 10 g jaw over three nodes needs no extra inertia.
    assert "physx_pin_inertia" not in result.metrics


def test_a_light_bead_pinned_to_one_cloth_node_gets_physx_inertia_only(tmp_path: Path) -> None:
    from sdk import ArticulationType, Box, Inertial, Origin, RigidBodyProperties
    from sdk._core._usd_attachment import PIN_INERTIA_RATIO

    model = cloth_model(tmp_path)
    bead = Box((0.002, 0.002, 0.002))
    part = model.part(
        "bead", inertial=Inertial.from_geometry(bead, mass=5e-5), rigid_body=RigidBodyProperties()
    )
    # A 2 mm bead on the cloth's +Y edge pins the one node within the 4 mm overlap.
    part.visual(bead, origin=Origin(xyz=(0.0, 0.138, 0.0)))
    model.articulation("bead_sewn", ArticulationType.FIXED, "cloth", part)
    result = export_object_to_usd(model, tmp_path / "build")
    (attachment,) = result.metrics["deformable_attachments"]
    assert attachment["overlapping_vertices"] == 1
    (floor,) = result.metrics["physx_pin_inertia"]
    assert floor["part"] == "bead"
    assert floor["physx_inertia_kg_m2"] == pytest.approx(
        PIN_INERTIA_RATIO * floor["pinned_node_mass_kg"] * floor["lever_m"] ** 2
    )
    assert floor["physx_inertia_kg_m2"] > floor["inertia_min_kg_m2"]
    # A free bead carries no load into other rigid Parts: its mass stays.
    assert floor["physx_mass_kg"] == floor["mass_kg"]
    stage = Usd.Stage.Open(str(result.usdc_path))
    mass = UsdPhysics.MassAPI(stage.GetPrimAtPath("/Asset/Links/bead"))
    assert mass.GetMassAttr().Get() == pytest.approx(5e-5)
    assert tuple(mass.GetDiagonalInertiaAttr().Get()) == pytest.approx(
        (floor["physx_inertia_kg_m2"],) * 3, rel=1e-6
    )
    # Newton keeps the Author's mass properties.
    newton = Usd.Stage.Open(str(result.newton_usdc_path))
    bead_newton = UsdPhysics.MassAPI(newton.GetPrimAtPath("/Asset/Links/bead"))
    assert not bead_newton.GetDiagonalInertiaAttr().HasAuthoredValue()


def test_a_light_socket_carrying_a_rigid_part_gets_physx_mass(tmp_path: Path) -> None:
    from sdk import (
        ArticulationType,
        Box,
        Inertial,
        MotionLimits,
        MotionProperties,
        Origin,
        RigidBodyProperties,
    )
    from sdk._core._usd_attachment import CARRIER_NODE_MASS_RATIO

    model = cloth_model(tmp_path)
    socket = Box((0.002, 0.002, 0.002))
    part = model.part(
        "socket",
        inertial=Inertial.from_geometry(socket, mass=5e-5),
        rigid_body=RigidBodyProperties(),
    )
    part.visual(socket, origin=Origin(xyz=(0.0, 0.138, 0.0)))
    model.articulation("socket_sewn", ArticulationType.FIXED, "cloth", part)
    charm = Box((0.01, 0.01, 0.01))
    hanging = model.part(
        "charm",
        inertial=Inertial.from_geometry(charm, mass=0.005),
        rigid_body=RigidBodyProperties(),
    )
    hanging.visual(charm, origin=Origin(xyz=(0.0, 0.145, -0.008)))
    model.articulation(
        "charm_hinge",
        ArticulationType.REVOLUTE,
        "socket",
        "charm",
        axis=(1.0, 0.0, 0.0),
        motion_limits=MotionLimits(effort=1.0, velocity=2.0, lower=-0.5, upper=0.5),
        motion_properties=MotionProperties(damping=0.001, friction=0.001),
    )
    result = export_object_to_usd(model, tmp_path / "build")
    (floor,) = result.metrics["physx_pin_inertia"]
    assert floor["part"] == "socket"
    # The socket carries the charm, so PhysX gets it heavier than the node it pins.
    physx_mass = CARRIER_NODE_MASS_RATIO * floor["pinned_node_mass_kg"]
    assert floor["physx_mass_kg"] == pytest.approx(physx_mass)
    assert physx_mass > floor["mass_kg"]
    stage = Usd.Stage.Open(str(result.usdc_path))
    mass = UsdPhysics.MassAPI(stage.GetPrimAtPath("/Asset/Links/socket"))
    assert mass.GetMassAttr().Get() == pytest.approx(physx_mass, rel=1e-6)
    # The authored inertia grows with the mass, as PhysX's derived one would.
    scale = physx_mass / floor["mass_kg"]
    assert tuple(mass.GetDiagonalInertiaAttr().Get()) == pytest.approx(
        (floor["physx_inertia_kg_m2"] * scale,) * 3, rel=1e-6
    )
    newton = Usd.Stage.Open(str(result.newton_usdc_path))
    socket_newton = UsdPhysics.MassAPI(newton.GetPrimAtPath("/Asset/Links/socket"))
    assert socket_newton.GetMassAttr().Get() == pytest.approx(5e-5)
    # A separate piece on a FLOATING edge is not carried: the socket keeps its own mass.
    model.articulations[-1] = replace(
        model.articulations[-1],
        articulation_type=ArticulationType.FLOATING,
        motion_limits=None,
        motion_properties=None,
    )
    result = export_object_to_usd(model, tmp_path / "floating")
    (floor,) = result.metrics["physx_pin_inertia"]
    assert floor["physx_mass_kg"] == floor["mass_kg"]


def shell_properties(**changes) -> SurfaceDeformableProperties:
    """A 0.8 mm LDPE wall bending as a plate: gravity-bending length about 0.12 m."""
    base = properties()
    youngs, nu, wall = 2.5e8, 0.42, 0.0008
    physx = replace(base.physx, bend_stiffness=youngs / (12 * (1 - nu**2)))
    values = dict(thickness=wall, density=920.0, youngs_modulus=youngs, poissons_ratio=nu)
    return replace(base, physx=physx, **values, **changes)


def test_a_self_supporting_shell_gets_shell_solver_iterations() -> None:
    from sdk._core.deformable import surface_solver_iterations

    # A towel drapes at PhysX's default; a bottle wall of the same extent holds its shape.
    towel = replace(properties(), physx=replace(properties().physx, bend_stiffness=2e-5 / 0.002**3))
    assert towel.gravity_bending_length == pytest.approx(0.0159, abs=1e-3)
    assert surface_solver_iterations(towel, 0.4) == 32
    wall = shell_properties()
    assert wall.gravity_bending_length == pytest.approx(0.122, abs=2e-3)
    assert surface_solver_iterations(wall, 0.17) == 128
    # The same wall spread over a 1 m sheet sags: 0.12 m is under 0.3 of it.
    assert surface_solver_iterations(wall, 1.0) == 32
    assert surface_solver_iterations(shell_properties(solver_iterations=40), 0.17) == 40
    # Standing by its curved shape (a cap crown, a boot shaft) over 2 bending lengths and 0.2 of
    # its extent, a wall too soft to carry itself flat gets them too; lying flat, it does not.
    cap = replace(properties(), physx=replace(properties().physx, bend_stiffness=1e-4 / 0.002**3))
    assert cap.gravity_bending_length < 0.3 * 0.2
    assert surface_solver_iterations(cap, 0.2) == 32
    assert surface_solver_iterations(cap, 0.2, rest_height=0.1) == 128
    assert surface_solver_iterations(cap, 0.2, rest_height=0.03) == 32
    assert surface_solver_iterations(towel, 0.4, rest_height=0.01) == 32
    assert surface_solver_iterations(properties(), 0.7, rest_height=0.0) == 32
    for bad in (0, 256, 1.5):
        with pytest.raises(ValidationError, match="solver_iterations"):
            shell_properties(solver_iterations=bad)


def test_collision_pair_updates_are_authored_and_bounded_by_the_iterations(
    tmp_path: Path,
) -> None:
    model = cloth_model(tmp_path)
    # By default the pairs are rebuilt at every solver iteration, up to 16.
    stage = Usd.Stage.Open(str(export_object_to_usd(model, tmp_path / "default").usdc_path))
    body = stage.GetPrimAtPath("/Asset/Links/cloth")
    assert body.GetAttribute("physxDeformableBody:collisionPairUpdateFrequency").Get() == 16
    from sdk._core.deformable import surface_collision_pair_updates

    assert surface_collision_pair_updates(properties(), 128) == 16
    assert surface_collision_pair_updates(properties(), 8) == 8
    model.parts[0].surface_deformable = replace(properties(), collision_pair_updates=0)
    stage = Usd.Stage.Open(str(export_object_to_usd(model, tmp_path / "adaptive").usdc_path))
    body = stage.GetPrimAtPath("/Asset/Links/cloth")
    assert body.GetAttribute("physxDeformableBody:collisionPairUpdateFrequency").Get() == 0
    for bad in (-1, 256, 1.5):
        with pytest.raises(ValidationError, match="collision_pair_updates"):
            replace(properties(), collision_pair_updates=bad)
    # PhysX accepts at most one rebuild per solver iteration.
    model.parts[0].surface_deformable = replace(properties(), collision_pair_updates=33)
    with pytest.raises(ValidationError, match="collision_pair_updates"):
        export_object_to_usd(model, tmp_path / "too_many")


def test_a_shell_exports_its_iterations_and_cloth_exports_32(tmp_path: Path) -> None:
    from sdk._core._surface_diagnostics import surface_diagnostics, surface_warnings

    counts = {}
    for name, props in (("cloth", properties()), ("wall", shell_properties())):
        model = ArticulatedObject(name, base_mode=BaseMode.FLOATING, assets=tmp_path)
        part = model.part(name, body_model=BodyModel.SURFACE_DEFORMABLE, surface_deformable=props)
        part.visual(
            mesh_from_geometry(
                surface_grid(0.17, 0.12, rows=8, columns=8), tmp_path / f"{name}.obj"
            )
        )
        stage = Usd.Stage.Open(str(export_object_to_usd(model, tmp_path / name).usdc_path))
        attribute = stage.GetPrimAtPath(f"/Asset/Links/{name}").GetAttribute(
            "physxDeformableBody:solverPositionIterationCount"
        )
        counts[name] = attribute.Get() if attribute and attribute.HasAuthoredValue() else None
    assert counts == {"cloth": 32, "wall": 128}
    grid = surface_grid(0.17, 0.12, rows=8, columns=8)
    indices = np.asarray(grid.faces).ravel()
    solver = surface_diagnostics(grid.vertices, indices, shell_properties())["physx_solver"]
    assert solver["self_supporting"] and solver["solver_iterations"] == 128
    low = surface_diagnostics(grid.vertices, indices, shell_properties(solver_iterations=16))
    assert any("holds its own shape" in m for m in surface_warnings("wall", low))
    assert low["boundary_edges"] == 32


def test_surface_air_damping_falls_with_areal_density(tmp_path: Path) -> None:
    from sdk._core.deformable import MAX_AIR_DAMPING, surface_air_damping

    # A 0.23 kg/m^2 film gets the full 1 /s, a 0.3 kg/m^2 fleece two thirds of it, and 0.5 kg/m^2
    # cloth and a 0.74 kg/m^2 bottle wall none.
    film = replace(properties(), thickness=0.00025, density=920.0)
    fleece = replace(properties(), density=150.0)
    assert surface_air_damping(film) == MAX_AIR_DAMPING == 1.0
    assert surface_air_damping(fleece) == pytest.approx(2 / 3)
    assert surface_air_damping(properties()) == surface_air_damping(shell_properties()) == 0
    for name, props, expected in (("cloth", properties(), None), ("film", film, 1.0)):
        model = ArticulatedObject(name, base_mode=BaseMode.FLOATING, assets=tmp_path)
        part = model.part(name, body_model=BodyModel.SURFACE_DEFORMABLE, surface_deformable=props)
        part.visual(
            mesh_from_geometry(surface_grid(0.2, 0.2, rows=4, columns=4), tmp_path / f"{name}.obj")
        )
        stage = Usd.Stage.Open(str(export_object_to_usd(model, tmp_path / name).usdc_path))
        damping = stage.GetPrimAtPath(f"/Asset/Links/{name}").GetAttribute(
            "physxDeformableBody:linearDamping"
        )
        assert (damping.Get() if damping and damping.HasAuthoredValue() else None) == expected


def test_attachment_distance_is_trimesh_exact_within_its_bound() -> None:
    import trimesh

    import sdk._core._usd_attachment as attachment

    rng = np.random.default_rng(0)
    # A fine sphere, a box of a few large triangles (nearest vertices far from most points, as
    # with a CadQuery collider) and a closed ring with a hole.
    ring = trimesh.creation.annulus(0.02, 0.05, height=0.03)
    for shape in (
        trimesh.creation.icosphere(subdivisions=3, radius=0.05),
        trimesh.creation.box(extents=(0.2, 0.2, 0.01)),
        trimesh.Trimesh(ring.vertices, ring.faces),
    ):
        points = rng.uniform(-0.12, 0.12, size=(3000, 3))
        _, exact, _ = trimesh.proximity.closest_point(shape, points)
        exact[shape.contains(points)] = 0.0
        for bound in (0.0, 0.004, 0.02):
            bounded = attachment._distance_to_shape(shape, points, bound)
            within = exact <= bound
            assert np.array_equal(bounded <= bound, within)
            assert np.array_equal(bounded[within], exact[within])


def test_a_rigid_parts_print_lying_on_a_surface_is_flagged(tmp_path: Path, monkeypatch) -> None:
    import sdk._core._usd_attachment as attachment
    from sdk import ArticulationType, Box, BoxGeometry, Inertial, Origin, RigidBodyProperties

    queried = []
    real = attachment._distance_to_shape
    monkeypatch.setattr(
        attachment,
        "_distance_to_shape",
        lambda s, p, b: queried.append(len(p)) or real(s, p, b),
    )

    model = cloth_model(tmp_path)
    jaw = Box((0.1, 0.01, 0.006))
    clip = model.part(
        "clip", inertial=Inertial.from_geometry(jaw, mass=0.01), rigid_body=RigidBodyProperties()
    )
    clip.visual(jaw, origin=Origin(xyz=(0.0, 0.138, 0.0)))
    # A grip texture on the jaw itself stays on its own Part.
    ridges = mesh_from_geometry(BoxGeometry((0.09, 0.009, 0.0004)), tmp_path / "ridges.obj")
    clip.visual(ridges, origin=Origin(xyz=(0.0, 0.138, 0.0032)), collidable=False, name="ridges")
    # A printed patch carried by the clip but lying in the middle of the cloth does not bend.
    patch = mesh_from_geometry(BoxGeometry((0.08, 0.04, 0.0002)), tmp_path / "patch.obj")
    clip.visual(patch, origin=Origin(xyz=(0.0, 0.0, 0.0008)), collidable=False, name="print")
    model.articulation("clip_mount", ArticulationType.FIXED, "cloth", clip)
    result = export_object_to_usd(model, tmp_path / "build")
    (item,) = result.metrics["decorations_on_deformables"]
    assert (item["part"], item["visual"], item["deformable"]) == ("clip", "print", "cloth")
    assert item["share_on_deformable"] == 1.0
    assert any(
        "Visual 'print' of 'clip' lies on the dynamic surface 'cloth'" in w for w in result.warnings
    )
    # The ridges sit outside the cloth's box, so only the print is measured against the cloth.
    assert len(queried) == 1


def test_a_drawn_page_under_a_resting_surface_stays_on_its_own_part(tmp_path: Path) -> None:
    from sdk import ArticulationType, Box, BoxGeometry, Inertial, Origin, RigidBodyProperties

    model = cloth_model(tmp_path)
    # A rigid block under the cloth, as a book's text block lies under its dynamic leaf.
    slab = Box((0.3, 0.28, 0.01))
    block = model.part(
        "block", inertial=Inertial.from_geometry(slab, mass=0.2), rigid_body=RigidBodyProperties()
    )
    block.visual(slab, origin=Origin(xyz=(0.0, 0.0, -0.0071)))
    # The block's drawn top page, 1.4 mm over its collider and nearer the cloth above it.
    page = mesh_from_geometry(BoxGeometry((0.28, 0.26, 0.0002)), tmp_path / "page.obj")
    block.visual(page, origin=Origin(xyz=(0.0, 0.0, -0.0007)), collidable=False, name="page")
    model.articulation("bound", ArticulationType.FIXED, block, "cloth")
    result = export_object_to_usd(model, tmp_path / "build")
    assert "decorations_on_deformables" not in result.metrics
    assert not any("lies on the dynamic surface" in w for w in result.warnings)


def test_a_static_member_on_a_dynamic_surface_is_warned(tmp_path: Path) -> None:
    from sdk import ArticulationType, Box, Inertial, RigidBodyProperties

    model = cloth_model(tmp_path)
    band = Box((0.3, 0.02, 0.004))
    trim = model.part(
        "trim",
        body_model=BodyModel.FLEXIBLE_1D,
        inertial=Inertial.from_geometry(band, mass=0.005),
        rigid_body=RigidBodyProperties(),
    )
    trim.visual(band)
    model.articulation("trim_mount", ArticulationType.FIXED, "cloth", trim)
    result = export_object_to_usd(model, tmp_path / "build")
    (warning,) = [w for w in result.warnings if "is a static FLEXIBLE_1D Part" in w]
    assert "'trim_mount' pins" in warning and "dynamic 'cloth'" in warning


def test_a_standing_sheet_is_warned_unless_an_attached_part_can_hold_it(tmp_path: Path) -> None:
    from sdk import ArticulationType, Box, Inertial, Origin, RigidBodyProperties

    def standing_sheet(
        name: str, holder: tuple[float, float, float], *, mounted: bool = False, z: float = 0.3
    ) -> list[str]:
        model = ArticulatedObject(name, base_mode=BaseMode.FLOATING, assets=tmp_path)
        sheet = model.part(
            "sheet", body_model=BodyModel.SURFACE_DEFORMABLE, surface_deformable=properties()
        )
        # A 0.3 m cloth stood on its edge: far taller than its gravity-bending length.
        sheet.visual(
            mesh_from_geometry(surface_grid(0.3, 0.3, rows=8, columns=8), tmp_path / f"{name}.obj"),
            origin=Origin(xyz=(0.0, 0.0, 0.15), rpy=(np.pi / 2, 0.0, 0.0)),
        )
        block = Box(holder)
        fitting = model.part(
            "fitting",
            inertial=Inertial.from_geometry(block, mass=0.01),
            rigid_body=RigidBodyProperties(),
        )
        # Across the sheet's top edge.
        fitting.visual(block, origin=Origin(xyz=(0.0, 0.0, z)))
        model.articulation("sewn", ArticulationType.FIXED, "sheet", fitting)
        if mounted:
            model.mount("fitting", reason="curtain rod on wall brackets")
        return export_object_to_usd(model, tmp_path / name).warnings

    # A 30 mm zipper pull leaves the sheet free; a 0.25 m bar at its top holds it like a curtain
    # rod only when a scene fixes the bar (a mount), and a frame standing on the ground holds it.
    assert any("mm tall" in w for w in standing_sheet("pull", (0.03, 0.01, 0.006)))
    assert any("model.mount" in w for w in standing_sheet("bar", (0.25, 0.01, 0.006)))
    assert not any("mm tall" in w for w in standing_sheet("rod", (0.25, 0.01, 0.006), mounted=True))
    assert not any("mm tall" in w for w in standing_sheet("frame", (0.25, 0.01, 0.3), z=0.15))


def test_a_mount_is_a_named_rigid_part(tmp_path: Path) -> None:
    model = pair_of_cloths(tmp_path)
    model.mount("second", reason="hangs from a hook")
    with pytest.raises(ValidationError, match="must be a RIGID Part"):
        model.validate(strict=True)
    model.mounts = {"hook": "on the door"}
    with pytest.raises(ValidationError, match="missing part 'hook'"):
        model.validate(strict=True)
    with pytest.raises(ValidationError, match="non-empty reason"):
        model.mount("cloth", reason=" ")


def test_a_sheet_pinned_between_two_rigid_parts_over_most_of_it_warns(tmp_path: Path) -> None:
    from sdk import ArticulationType, Box, Inertial, Origin, RigidBodyProperties

    def clamped(name: str, depth: float) -> list[str]:
        model = cloth_model(tmp_path / name)
        # One jaw over each half of the 0.28 m sheet, reaching ``depth`` in from its edge.
        for side in (1, -1):
            jaw = Box((0.32, depth, 0.006))
            clip = model.part(
                f"clip_{'ab'[side < 0]}",
                inertial=Inertial.from_geometry(jaw, mass=0.01),
                rigid_body=RigidBodyProperties(),
            )
            clip.visual(jaw, origin=Origin(xyz=(0.0, side * (0.14 - depth / 2), 0.0)))
            model.articulation(f"mount_{'ab'[side < 0]}", ArticulationType.FIXED, "cloth", clip)
        return export_object_to_usd(model, tmp_path / name / "build").warnings

    # Jaws over the whole sheet leave nothing to bend between them; jaws on the edge rows do.
    (warning,) = [w for w in clamped("tab", 0.14) if "pinned by its attachments" in w]
    assert "81 nodes" in warning and "'clip_a', 'clip_b'" in warning
    assert not [w for w in clamped("strap", 0.01) if "pinned by its attachments" in w]


@pytest.mark.slow
def test_a_mount_is_recorded_on_the_asset_root(tmp_path: Path) -> None:
    from sdk import ArticulationType, Box, Inertial, Origin, RigidBodyProperties

    model = cloth_model(tmp_path)
    rod = model.part(
        "rod", inertial=Inertial.from_geometry(Box((0.32, 0.01, 0.01)), mass=0.05),
        rigid_body=RigidBodyProperties(),
    )  # fmt: skip
    rod.visual(Box((0.32, 0.01, 0.01)), origin=Origin(xyz=(0.0, 0.14, 0.0)))
    model.articulation("header", ArticulationType.FIXED, "cloth", rod)
    model.mount(rod, reason="rod on two wall brackets")
    result = export_object_to_usd(model, tmp_path / "build")
    stage = Usd.Stage.Open(str(result.usdc_path))
    assert json.loads(stage.GetDefaultPrim().GetCustomDataByKey("usdcraft:mounts")) == [
        {"part": "rod", "part_prim": "/Asset/Links/rod", "reason": "rod on two wall brackets"}
    ]


def stool(tmp_path: Path) -> ArticulatedObject:
    """A folding stool: two crossed rigid frames on one hinge and a cloth seat sewn to both."""
    from sdk import (
        ArticulationType,
        Box,
        Inertial,
        MotionLimits,
        MotionProperties,
        Origin,
        RigidBodyProperties,
    )

    model = cloth_model(tmp_path)  # the seat, 0.3 x 0.28 m at z = 0, is the root
    for name, y in (("frame_a", -0.13), ("frame_b", 0.13)):
        bar = Box((0.32, 0.012, 0.012))
        frame = model.part(
            name,
            inertial=Inertial.from_geometry(bar, mass=0.2),
            rigid_body=RigidBodyProperties(),
        )
        frame.visual(bar, origin=Origin(xyz=(0.0, y, 0.0)))
    model.articulation("sewn_a", ArticulationType.FIXED, "cloth", "frame_a")
    model.articulation(
        "hinge",
        ArticulationType.REVOLUTE,
        "frame_a",
        "frame_b",
        axis=(1.0, 0.0, 0.0),
        motion_limits=MotionLimits(effort=5.0, velocity=2.0, lower=-0.5, upper=0.5),
        motion_properties=MotionProperties(damping=0.01, friction=0.01),
    )
    model.attach("sewn_b", "cloth", "frame_b")
    return model


def test_a_cloth_fastened_to_two_jointed_parts_uses_an_extra_attachment(tmp_path: Path) -> None:
    model = stool(tmp_path)
    model.validate(strict=True)
    # Not to a rigid Part's own articulation partner twice, and never surface to surface.
    model.attach("again", "cloth", "frame_a")
    with pytest.raises(ValidationError, match="repeats the FIXED articulation"):
        model.validate(strict=True)
    model.attachments[-1:] = []
    model.attach("frame", "frame_a", "frame_b")
    with pytest.raises(ValidationError, match="not a dynamic surface or volume"):
        model.validate(strict=True)


@pytest.mark.slow
def test_an_extra_attachment_exports_an_auto_attachment_and_no_joint(tmp_path: Path) -> None:
    result = export_object_to_usd(stool(tmp_path), tmp_path / "build")
    names = sorted(a["articulation"] for a in result.metrics["deformable_attachments"])
    assert names == ["sewn_a", "sewn_b"]
    stage = Usd.Stage.Open(str(result.usdc_path))
    scope = stage.GetPrimAtPath("/Asset/Attachments/sewn_b")
    assert [
        str(t)
        for t in scope.GetRelationship("physxAutoDeformableAttachment:attachable1").GetTargets()
    ] == ["/Asset/Links/frame_b"]
    assert [p.GetName() for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)] == ["hinge"]
    extra = stage.GetPrimAtPath("/Asset/Links/cloth").GetCustomDataByKey(
        "usdcraft:extraAttachments"
    )
    assert json.loads(extra) == [{"name": "sewn_b", "other": "frame_b"}]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("gap", "joint", "warned"),
    [(0.0006, "revolute", True), (0.0012, "revolute", False), (0.0006, "floating", False)],
)
def test_a_sheet_inside_its_rest_offset_of_a_part_it_is_joined_to_is_warned(
    tmp_path: Path, gap: float, joint: str, warned: bool
) -> None:
    from sdk import ArticulationType, Box, Inertial, MotionLimits, Origin, RigidBodyProperties

    model = cloth_model(tmp_path)
    jaw = Box((0.1, 0.01, 0.006))
    clip = model.part(
        "clip", inertial=Inertial.from_geometry(jaw, mass=0.01), rigid_body=RigidBodyProperties()
    )
    clip.visual(jaw, origin=Origin(xyz=(0.0, 0.138, 0.0)))
    model.articulation("clip_mount", ArticulationType.FIXED, "cloth", clip)
    # A lid over the cloth (rest offset 1 mm), clear of the clip: hinged on the clip, as a
    # notebook's cover on its block, or a loose piece lying on the cloth.
    plate = Box((0.3, 0.24, 0.002))
    lid = model.part(
        "lid", inertial=Inertial.from_geometry(plate, mass=0.05), rigid_body=RigidBodyProperties()
    )
    lid.visual(plate, origin=Origin(xyz=(0.0, -0.02, gap + 0.001)))
    if joint == "revolute":
        model.articulation(
            "hinge",
            ArticulationType.REVOLUTE,
            clip,
            lid,
            axis=(1.0, 0.0, 0.0),
            motion_limits=MotionLimits(lower=0.0, upper=1.0, effort=1.0, velocity=1.0),
        )
    else:
        model.articulation("loose", ArticulationType.FLOATING, clip, lid)
    result = export_object_to_usd(model, tmp_path / "build")
    found = [w for w in result.warnings if "closer than its rest_offset" in w]
    if not warned:
        assert not found
        return
    (warning,) = found
    assert "Surface 'cloth'" in warning and "'lid'" in warning and "0.60 mm" in warning
    (gaps,) = result.metrics["surface_rigid_gaps"]
    assert gaps["surface"] == "cloth" and gaps["bodies"][0]["part"] == "lid"
    assert gaps["bodies"][0]["min_gap_m"] == pytest.approx(gap, abs=1e-6)
    # The clip pins the edge row it closes on; those nodes are not counted against it.
    assert all(body["part"] != "clip" for body in gaps["bodies"])
