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

from pathlib import Path

import numpy as np
import pytest
import trimesh
from pxr import Usd, UsdGeom, UsdPhysics

from sdk import (
    ArticulatedObject,
    ArticulationType,
    BaseMode,
    Box,
    CollisionApproximation,
    Cylinder,
    Extent,
    Inertial,
    Mesh,
    Origin,
    RigidBodyProperties,
    RodEnd,
    RodProperties,
    add_rod,
    project_uvs,
)
from sdk._core import _sdf_remesh
from sdk._core._sdf_remesh import remesh_collider, tessellation
from sdk._core._usd_backend_layers import rigid_part_convex_hull_budgets
from sdk._core._usd_export import export_object_to_usd
from sdk._core.mesh import BoxGeometry, mesh_from_geometry

COLLIDER = "/Asset/Links/body/Collisions/housing/Geom/mesh"


@pytest.fixture(autouse=True)
def isolated_remesh_memo(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Every test remeshes from scratch and leaves the user's remesh cache alone."""

    monkeypatch.setattr(_sdf_remesh, "_REMESH_MEMO", {})
    monkeypatch.setattr(_sdf_remesh, "_remesh_cache_dir", lambda: tmp_path / "sdf-remesh")


def _socket(
    tmp_path: Path,
    *,
    kind: str | None,
    approximation: CollisionApproximation | None = None,
    textured: bool = False,
) -> ArticulatedObject:
    model = ArticulatedObject("socket", assets=tmp_path)
    rigid_body = (
        RigidBodyProperties()
        if approximation is None
        else RigidBodyProperties(collision_approximation=approximation)
    )
    body = model.part(
        "body",
        inertial=Inertial.from_geometry(Box((0.02, 0.01, 0.01)), mass=0.01),
        rigid_body=rigid_body,
    )
    geometry = BoxGeometry((0.02, 0.01, 0.01))
    if textured:
        geometry = project_uvs(geometry, mode="box")
    mesh = mesh_from_geometry(geometry, tmp_path / "assets" / "meshes" / "housing.obj")
    body.visual(mesh, name="housing")
    if kind == "hang":
        model.interaction("fit", kind, "body", point=(0, 0, 0.005), approach=(0, 1, 0))
    elif kind is not None:
        model.interaction(
            "fit",
            kind,
            "body",
            point=(0, 0, 0.005),
            approach=(0, 0, -1),
            depth=0.004,
            extent=None if kind == "receive" else Extent.rect((0.01, 0.005), axis=(1, 0, 0)),
        )
    return model


def _approximation(path: Path) -> object:
    stage = Usd.Stage.Open(path.as_posix())
    return UsdPhysics.MeshCollisionAPI(stage.GetPrimAtPath(COLLIDER)).GetApproximationAttr().Get()


@pytest.mark.parametrize("kind", ["receive", "insert"])
def test_receiving_and_inserted_parts_collide_through_a_physx_sdf(
    tmp_path: Path, kind: str
) -> None:
    result = export_object_to_usd(
        _socket(tmp_path, kind=kind), tmp_path / "out", asset_root=tmp_path
    )

    physx = Usd.Stage.Open(result.usdc_path.as_posix())
    collider = physx.GetPrimAtPath(COLLIDER)
    assert UsdPhysics.MeshCollisionAPI(collider).GetApproximationAttr().Get() == "sdf"
    # usd-core has no PhysxSchema plugin, so read the authored token list directly.
    assert (
        "PhysxSDFMeshCollisionAPI" in collider.GetMetadata("apiSchemas").GetAddedOrExplicitItems()
    )
    assert collider.GetAttribute("physxSDFMeshCollision:sdfResolution").Get() == 256

    assert _approximation(result.asset_structure_paths["physics"]) == "convexDecomposition"
    assert result.newton_usdc_path is not None
    assert _approximation(result.newton_usdc_path) == "convexDecomposition"


def test_a_hung_part_keeps_convex_decomposition(tmp_path: Path) -> None:
    # convex pieces keep a hung ring's hole, and an SDF on an
    # articulation link hung on a hook gained energy.
    result = export_object_to_usd(
        _socket(tmp_path, kind="hang"), tmp_path / "out", asset_root=tmp_path
    )
    assert _approximation(result.usdc_path) == "convexDecomposition"


def _clamped_cord(tmp_path: Path, knot_mass: float = 0.002) -> ArticulatedObject:
    """A cord standing up from a knot: one clip grips it, one stands clear, a plug ends it."""

    model = ArticulatedObject("clamped_cord", base_mode=BaseMode.FLOATING)
    knot = model.part(
        "knot",
        inertial=Inertial.from_geometry(Box((0.01, 0.01, 0.01)), mass=knot_mass),
        rigid_body=RigidBodyProperties(),
    )
    knot.visual(Box((0.01, 0.01, 0.01)), origin=Origin(xyz=(0, 0, -0.005)))
    jaw = mesh_from_geometry(BoxGeometry((0.004, 0.01, 0.02)), tmp_path / "assets" / "jaw.obj")
    for name, x in (("clip", 0.004), ("clear_clip", 0.05), ("plug", 0.0)):
        part = model.part(
            name,
            inertial=Inertial.from_geometry(Box((0.004, 0.01, 0.02)), mass=0.002),
            rigid_body=RigidBodyProperties(),
        )
        # The plug's body extends from the rod's tip away from the rod; a clip jaw's face lies
        # on the cord's surface (radius 2 mm) or 48 mm clear of it.
        part.visual(jaw, origin=Origin(xyz=(0, 0, -0.01)) if name == "plug" else Origin())
        model.interaction(f"{name}_fit", "receive", name, point=(0, 0, 0), approach=(-1, 0, 0))
        if name != "plug":
            model.articulation(
                f"place_{name}",
                ArticulationType.FLOATING,
                "knot",
                name,
                origin=Origin(xyz=(x, 0, 0.15)),
            )
    add_rod(
        model,
        "cord",
        centerline=[(0, 0, 0), (0, 0, 0.3)],
        props=RodProperties(
            radius=0.002, linear_density=0.01, bending_stiffness=1e-5, provenance="assumed"
        ),
        start=RodEnd("knot"),
        end=RodEnd("plug"),
    )
    return model


def test_a_part_that_clamps_a_rod_keeps_convex_decomposition(tmp_path: Path) -> None:
    # An SDF gripping a rod's articulation links gained energy until a photo string's five clips
    # diverged; the rod's own end fitting and a part clear of the rod keep the SDF.
    result = export_object_to_usd(_clamped_cord(tmp_path), tmp_path / "out")

    physx = Usd.Stage.Open(result.usdc_path.as_posix())

    def approximation(part: str) -> object:
        (mesh,) = (
            prim
            for prim in Usd.PrimRange(physx.GetPrimAtPath(f"/Asset/Links/{part}/Collisions"))
            if prim.IsA(UsdGeom.Mesh)
        )
        return UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr().Get()

    assert approximation("clip") == "convexDecomposition"
    assert approximation("clear_clip") == "sdf"
    assert approximation("plug") == "sdf"


def test_rigid_bodies_get_speculative_ccd_and_sdf_bodies_and_rod_segments_do_not(
    tmp_path: Path,
) -> None:
    def ccd(knot_mass: float) -> dict[str, object]:
        model = _clamped_cord(tmp_path / str(knot_mass), knot_mass)
        result = export_object_to_usd(model, tmp_path / str(knot_mass) / "out")
        physx = Usd.Stage.Open(result.usdc_path.as_posix())
        return {
            prim.GetName(): prim.GetAttribute("physxRigidBody:enableSpeculativeCCD").Get()
            for prim in physx.Traverse()
            if prim.HasAPI(UsdPhysics.RigidBodyAPI)
        }

    heavy = ccd(0.5)
    assert heavy["clip"] is True
    # A pestle (SDF) in an SDF mortar crashed PhysX with speculative CCD.
    assert heavy["plug"] is None and heavy["clear_clip"] is None
    assert any(on is None for on in heavy.values())  # the rod's segments
    # At 11 g in all the cord is too light for it: a 21 g squeegee stuck on the bench's ramp.
    assert set(ccd(0.002).values()) == {None}


def _edges(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    return np.linalg.norm(points[triangles] - points[np.roll(triangles, -1, axis=1)], axis=2)


def test_coarse_sdf_collider_is_remeshed_in_physx_only(tmp_path: Path) -> None:
    result = export_object_to_usd(
        _socket(tmp_path, kind="receive"), tmp_path / "out", asset_root=tmp_path
    )

    physx = Usd.Stage.Open(result.usdc_path.as_posix())
    collider = UsdGeom.Mesh(physx.GetPrimAtPath(COLLIDER))
    points = np.array(collider.GetPointsAttr().Get(), dtype=np.float64)
    triangles = np.array(collider.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    assert set(collider.GetFaceVertexCountsAttr().Get()) == {3}
    assert _edges(points, triangles).max() < 0.006
    remeshed = trimesh.Trimesh(points, triangles, process=True)
    assert remeshed.is_watertight and remeshed.is_winding_consistent
    # The box's creases stay, so the remesh keeps its volume and bounds.
    assert remeshed.volume == pytest.approx(0.02 * 0.01 * 0.01)
    assert np.allclose(remeshed.bounds, [[-0.01, -0.005, -0.005], [0.01, 0.005, 0.005]])
    record = collider.GetPrim().GetCustomDataByKey("usdcraft:sdfRemesh")
    assert record["remeshed"] and record["sourceTriangles"] == 12
    # SimReady VG.027 asks every mesh for normals: the remesh carries its own vertex normals.
    normals = np.array(collider.GetNormalsAttr().Get(), dtype=np.float64)
    assert collider.GetNormalsInterpolation() == UsdGeom.Tokens.vertex
    assert normals.shape == points.shape
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-5)
    # Outward on the box: each normal points away from the centre.
    assert (np.einsum("ij,ij->i", normals, points) > 0).all()
    assert record["deviationM"] < 1e-5

    shared = Usd.Stage.Open(result.asset_structure_paths["physics"].as_posix())
    assert len(UsdGeom.Mesh(shared.GetPrimAtPath(COLLIDER)).GetFaceVertexCountsAttr().Get()) == 12


def test_a_remeshed_collider_drops_uvs_that_no_longer_match_its_points(tmp_path: Path) -> None:
    result = export_object_to_usd(
        _socket(tmp_path, kind="receive", textured=True), tmp_path / "out", asset_root=tmp_path
    )
    shared = Usd.Stage.Open(result.asset_structure_paths["physics"].as_posix())
    assert UsdGeom.PrimvarsAPI(shared.GetPrimAtPath(COLLIDER)).GetPrimvar("st").HasValue()
    physx = Usd.Stage.Open(result.usdc_path.as_posix())
    assert not UsdGeom.PrimvarsAPI(physx.GetPrimAtPath(COLLIDER)).GetPrimvar("st").HasValue()
    assert not any("WeldChecker" in warning for warning in result.warnings)


def test_fine_sdf_collider_is_kept() -> None:
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.02)

    assert not tessellation(sphere.vertices, sphere.faces).coarse


@pytest.mark.slow
def test_sliver_cup_wall_is_remeshed_to_near_equilateral_triangles() -> None:
    # A lathed cone frustum whose side is 128 slivers of about 2 x 100 mm, like a cup wall.
    cup = trimesh.creation.revolve([[0.0, 0.0], [0.03, 0.0], [0.04, 0.1], [0.0, 0.1]], sections=128)

    remeshed = remesh_collider(cup.vertices, cup.faces)

    assert remeshed is not None
    shape = tessellation(remeshed.points, remeshed.triangles)
    assert tessellation(cup.vertices, cup.faces).coarse and not shape.coarse
    assert shape.edge_p95_m < 0.0055 and shape.sliver_area_fraction < 0.01
    mesh = trimesh.Trimesh(remeshed.points, remeshed.triangles, process=True)
    assert mesh.is_watertight
    assert mesh.volume == pytest.approx(cup.volume, rel=0.01)
    assert remeshed.deviation_m < 0.0005
    assert remeshed.source_triangles.max() < len(cup.faces)


@pytest.mark.slow
def test_thin_wire_ring_keeps_its_cross_section() -> None:
    ring = trimesh.creation.torus(major_radius=0.008, minor_radius=0.0005)

    remeshed = remesh_collider(ring.vertices, ring.faces)

    assert remeshed is not None
    mesh = trimesh.Trimesh(remeshed.points, remeshed.triangles, process=True)
    assert mesh.is_watertight
    assert mesh.volume == pytest.approx(ring.volume, rel=0.08)
    assert remeshed.deviation_m < 0.0003


@pytest.mark.slow
def test_large_collider_target_grows_to_the_triangle_cap() -> None:
    plate = trimesh.creation.box((1.0, 1.0, 0.02))

    remeshed = remesh_collider(plate.vertices, plate.faces, max_triangles=5_000)

    assert remeshed is not None and remeshed.target_edge_m > 0.004
    assert len(remeshed.triangles) < 2 * 5_000


def test_other_parts_keep_their_mesh_approximation(tmp_path: Path) -> None:
    plain = export_object_to_usd(
        _socket(tmp_path, kind=None), tmp_path / "plain", asset_root=tmp_path
    )
    assert _approximation(plain.usdc_path) == "convexDecomposition"

    authored = export_object_to_usd(
        _socket(tmp_path, kind="receive", approximation=CollisionApproximation.CONVEX_HULL),
        tmp_path / "authored",
        asset_root=tmp_path,
    )
    assert _approximation(authored.usdc_path) == "convexHull"


def test_physx_convex_decomposition_has_explicit_parameters(tmp_path: Path) -> None:
    result = export_object_to_usd(
        _socket(tmp_path, kind=None), tmp_path / "out", asset_root=tmp_path
    )

    physx = Usd.Stage.Open(result.usdc_path.as_posix())
    collider = physx.GetPrimAtPath(COLLIDER)
    assert (
        "PhysxConvexDecompositionCollisionAPI"
        in collider.GetMetadata("apiSchemas").GetAddedOrExplicitItems()
    )
    parameters = {
        name: collider.GetAttribute(f"physxConvexDecompositionCollision:{name}").Get()
        for name in (
            "maxConvexHulls",
            "hullVertexLimit",
            "errorPercentage",
            "minThickness",
            "shrinkWrap",
        )
    }
    assert parameters == {
        "maxConvexHulls": 256,
        "hullVertexLimit": 64,
        "errorPercentage": 1.0,
        "minThickness": pytest.approx(0.001),
        "shrinkWrap": False,
    }
    assert result.newton_usdc_path is not None
    newton = Usd.Stage.Open(result.newton_usdc_path.as_posix())
    assert (
        not newton.GetPrimAtPath(COLLIDER)
        .GetAttribute("physxConvexDecompositionCollision:maxConvexHulls")
        .IsValid()
    )


def test_physx_cylinder_collider_is_a_convex_hull_mesh(tmp_path: Path) -> None:
    model = ArticulatedObject("peg")
    body = model.part(
        "body",
        inertial=Inertial.from_geometry(Cylinder(radius=0.01, length=0.1), mass=0.05),
        rigid_body=RigidBodyProperties(physics_material="steel"),
    )
    model.physics_material("steel", static_friction=0.6, dynamic_friction=0.5)
    body.visual(Cylinder(radius=0.01, length=0.1), name="peg")
    result = export_object_to_usd(model, tmp_path / "out")
    collisions = "/Asset/Links/body/Collisions/peg"

    physx = Usd.Stage.Open(result.usdc_path.as_posix())
    assert not physx.GetPrimAtPath(f"{collisions}/Geom").IsActive()
    hull = physx.GetPrimAtPath(f"{collisions}/GeomHull")
    assert hull.IsA(UsdGeom.Mesh) and hull.HasAPI(UsdPhysics.CollisionAPI)
    assert UsdPhysics.MeshCollisionAPI(hull).GetApproximationAttr().Get() == "convexHull"
    points = UsdGeom.Mesh(hull).GetPointsAttr().Get()
    assert len(points) == 64
    assert max(abs(p[2]) for p in points) == pytest.approx(0.05)
    assert max((p[0] ** 2 + p[1] ** 2) ** 0.5 for p in points) == pytest.approx(0.01)
    material = UsdPhysics.CollisionAPI(hull).GetPrim().GetRelationship("material:binding:physics")
    assert [str(t) for t in material.GetTargets()] == [
        str(t)
        for t in physx.GetPrimAtPath(f"{collisions}/Geom")
        .GetRelationship("material:binding:physics")
        .GetTargets()
    ]
    assert UsdGeom.Imageable(hull).GetPurposeAttr().Get() == UsdGeom.Tokens.guide

    assert result.newton_usdc_path is not None
    newton = Usd.Stage.Open(result.newton_usdc_path.as_posix())
    assert newton.GetPrimAtPath(f"{collisions}/Geom").IsA(UsdGeom.Cylinder)
    assert not newton.GetPrimAtPath(f"{collisions}/GeomHull").IsValid()


def test_physx_compliant_contact_material(tmp_path: Path) -> None:
    model = ArticulatedObject("plush")
    model.physics_material(
        "plush",
        static_friction=0.9,
        dynamic_friction=0.8,
        compliant_contact_stiffness=300.0,
        compliant_contact_damping=8.0,
    )
    model.physics_material("hard", static_friction=0.5, dynamic_friction=0.4)
    body = model.part(
        "body",
        inertial=Inertial.from_geometry(Cylinder(radius=0.05, length=0.1), mass=0.2),
        rigid_body=RigidBodyProperties(physics_material="plush"),
    )
    body.visual(Cylinder(radius=0.05, length=0.1), name="body")
    result = export_object_to_usd(model, tmp_path / "out")

    physx = Usd.Stage.Open(result.usdc_path.as_posix())
    plush = physx.GetPrimAtPath("/Asset/PhysicsMaterials/plush")
    assert plush.GetAttribute("physxMaterial:compliantContactStiffness").Get() == 300.0
    assert plush.GetAttribute("physxMaterial:compliantContactDamping").Get() == 8.0
    assert plush.GetAttribute("physxMaterial:compliantContactAccelerationSpring").Get() is False
    hard = physx.GetPrimAtPath("/Asset/PhysicsMaterials/hard")
    assert not hard.GetAttribute("physxMaterial:compliantContactStiffness").IsValid()

    assert result.newton_usdc_path is not None
    newton = Usd.Stage.Open(result.newton_usdc_path.as_posix())
    plush = newton.GetPrimAtPath("/Asset/PhysicsMaterials/plush")
    assert not plush.GetAttribute("physxMaterial:compliantContactStiffness").IsValid()


def _sliver_cup(sections: int = 48) -> trimesh.Trimesh:
    return trimesh.creation.revolve(
        [[0.0, 0.0], [0.03, 0.0], [0.04, 0.1], [0.0, 0.1]], sections=sections
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "mesh",
    [
        _sliver_cup(),
        # Open: the rim is a boundary, whose vertices stay fixed.
        trimesh.creation.revolve([[0.03, 0.0], [0.04, 0.06]], sections=40),
        trimesh.creation.torus(major_radius=0.008, minor_radius=0.001),
    ],
    ids=["sliver_cup", "open_tube", "wire_ring"],
)
def test_compiled_remesh_matches_the_set_implementation(
    monkeypatch: pytest.MonkeyPatch, mesh: trimesh.Trimesh
) -> None:
    compiled = _sdf_remesh._remesh(mesh.vertices, mesh.faces, 0.004, 100_000)
    monkeypatch.setattr(
        _sdf_remesh,
        "_ArrayRemesher",
        lambda points, faces, features, sizes: _sdf_remesh._SetRemesher(
            points, faces.tolist(), features, sizes
        ),
    )
    reference = _sdf_remesh._remesh(mesh.vertices, mesh.faces, 0.004, 100_000)

    assert compiled is not None and reference is not None
    for name in ("points", "triangles", "source_triangles"):
        assert getattr(compiled, name).tobytes() == getattr(reference, name).tobytes()
    assert (compiled.target_edge_m, compiled.deviation_m) == (
        reference.target_edge_m,
        reference.deviation_m,
    )


@pytest.mark.slow
def test_a_remesh_is_reused_from_the_process_and_the_disk_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cup = _sliver_cup(sections=24)
    first = remesh_collider(cup.vertices, cup.faces)
    assert first is not None
    assert len(list((tmp_path / "sdf-remesh").glob("*.npz"))) == 1

    def fail(*args: object) -> None:
        raise AssertionError("remeshed again")

    monkeypatch.setattr(_sdf_remesh, "_remesh", fail)
    again = remesh_collider(cup.vertices, cup.faces)
    assert again is not None
    for name in ("points", "triangles", "source_triangles"):
        assert getattr(again, name).tobytes() == getattr(first, name).tobytes()
    monkeypatch.setattr(_sdf_remesh, "_REMESH_MEMO", {})
    loaded = remesh_collider(cup.vertices, cup.faces)
    assert loaded is not None and loaded is not first
    for name in ("points", "triangles", "source_triangles"):
        assert getattr(loaded, name).tobytes() == getattr(first, name).tobytes()
    assert (loaded.target_edge_m, loaded.deviation_m) == (first.target_edge_m, first.deviation_m)
    # Another input or parameter is remeshed.
    with pytest.raises(AssertionError, match="remeshed again"):
        remesh_collider(cup.vertices, cup.faces, target_edge_m=0.005)
    with pytest.raises(AssertionError, match="remeshed again"):
        remesh_collider(cup.vertices + 1e-9, cup.faces)


def test_a_remesh_is_reused_for_the_same_mesh_in_another_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cup = _sliver_cup(sections=24)
    points, faces = np.asarray(cup.vertices), np.asarray(cup.faces, dtype=np.int64)
    first = remesh_collider(points, faces)
    assert first is not None

    def fail(*args: object) -> None:
        raise AssertionError("remeshed again")

    monkeypatch.setattr(_sdf_remesh, "_remesh", fail)
    # The same surface with its points and triangles in another order (and each triangle
    # started at another corner), as a multithreaded boolean returns it.
    rng = np.random.default_rng(1)
    point_order = rng.permutation(len(points))
    new_index = np.empty_like(point_order)
    new_index[point_order] = np.arange(len(point_order))
    triangle_order = rng.permutation(len(faces))
    shuffled = np.roll(new_index[faces][triangle_order], 1, axis=1)
    reused = remesh_collider(points[point_order], shuffled)
    assert reused is not None
    assert reused.points.tobytes() == first.points.tobytes()
    # Each source triangle is the input's own: the shuffled triangle that was the first one.
    assert (triangle_order[reused.source_triangles] == first.source_triangles).all()


def test_remesh_cache_key_follows_the_remesh_code(monkeypatch: pytest.MonkeyPatch) -> None:
    cup = _sliver_cup(sections=8)
    points, faces = np.asarray(cup.vertices), np.asarray(cup.faces, dtype=np.int64)
    key = _sdf_remesh._remesh_key(points, faces, 0.004, 100_000)
    monkeypatch.setattr(_sdf_remesh, "_CODE_STAMP", ["another version"])
    assert _sdf_remesh._remesh_key(points, faces, 0.004, 100_000) != key


def test_stable_argsort_matches_numpy() -> None:
    rng = np.random.default_rng(0)
    values = np.round(rng.random(5000), 2)
    assert (_sdf_remesh._stable_argsort(values) == np.argsort(values, kind="stable")).all()
    values[::7] = np.nan
    assert (_sdf_remesh._stable_argsort(values) == np.argsort(values, kind="stable")).all()


def test_kernel_distance_defers_to_math_dist_at_a_threshold() -> None:
    import math

    from sdk._core import _sdf_remesh_kernels

    points = np.array([[0.1, 0.2, 0.3], [0.4, -0.5, 0.6]])
    exact = math.dist(points[0], points[1])
    assert _sdf_remesh_kernels._dist(points, 0, 1, exact) == exact
    assert _sdf_remesh_kernels._dist(points, 0, 1, 2 * exact) < 2 * exact


@pytest.mark.slow
def test_rigid_part_shares_its_convex_hull_budget_by_area(tmp_path: Path) -> None:
    model = ArticulatedObject("hanger", assets=tmp_path)
    meshes = tmp_path / "assets" / "meshes"
    plate = model.part(
        "plate",
        inertial=Inertial.from_geometry(Box((0.2, 0.2, 0.01)), mass=0.2),
        rigid_body=RigidBodyProperties(),
    )
    plate.visual(
        mesh_from_geometry(BoxGeometry((0.2, 0.2, 0.01)), meshes / "plate.obj"), name="plate"
    )
    # Three separate links in one mesh: each connected component is its own collider.
    links = trimesh.util.concatenate(
        [
            trimesh.creation.torus(0.01, 0.002).apply_translation((0.03 * index, 0.0, 0.02))
            for index in range(3)
        ]
    )
    links.export(meshes / "links.obj")
    plate.visual(Mesh(filename=meshes / "links.obj"), name="links")
    single = model.part(
        "single",
        inertial=Inertial.from_geometry(Box((0.02, 0.02, 0.02)), mass=0.01),
        rigid_body=RigidBodyProperties(),
    )
    single.visual(mesh_from_geometry(BoxGeometry((0.02, 0.02, 0.02)), meshes / "single.obj"))
    model.articulation("place", ArticulationType.FLOATING, parent=plate, child=single)

    result = export_object_to_usd(model, tmp_path / "out", asset_root=tmp_path)

    physx = Usd.Stage.Open(result.usdc_path.as_posix())
    hulls = {
        str(prim.GetPath()).split("/Links/")[1]: prim.GetAttribute(
            "physxConvexDecompositionCollision:maxConvexHulls"
        ).Get()
        for prim in physx.Traverse()
        if prim.HasAttribute("physxConvexDecompositionCollision:maxConvexHulls")
    }
    plate_hulls = {path: value for path, value in hulls.items() if path.startswith("plate/")}
    link_hulls = [value for path, value in plate_hulls.items() if "/links/" in path]
    # The plate's 256 split by area and the single Part's 256 then share the asset's 256.
    assert len(plate_hulls) == 4 and len(set(link_hulls)) == 1 and 4 <= link_hulls[0] <= 5
    assert 100 < plate_hulls["plate/Collisions/plate/Geom/mesh"] < 128
    assert sum(plate_hulls.values()) <= 128
    single_hulls = [value for path, value in hulls.items() if path.startswith("single/")]
    assert single_hulls == [128]
    assert sum(hulls.values()) <= 256


def test_many_meshes_of_a_rigid_part_stay_within_its_hull_budget() -> None:
    from pxr import Sdf

    from sdk._core._usd_backend_layers import (
        RIGID_PART_MAX_CONVEX_HULLS,
        rigid_part_convex_hull_budgets,
    )

    stage = Usd.Stage.CreateInMemory()
    paths = []
    for index in range(50):
        mesh = UsdGeom.Mesh.Define(stage, f"/Link_{index}")
        size = 0.1 if index == 0 else 0.01
        mesh.CreatePointsAttr([(0, 0, 0), (size, 0, 0), (0, size, 0)])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        paths.append(Sdf.Path(f"/Link_{index}"))

    budgets = rigid_part_convex_hull_budgets(stage, paths)

    assert sum(budgets.values()) <= RIGID_PART_MAX_CONVEX_HULLS
    assert min(budgets.values()) == RIGID_PART_MAX_CONVEX_HULLS // 50
    assert budgets[paths[0]] > budgets[paths[1]]
    assert rigid_part_convex_hull_budgets(stage, paths[:1]) == {paths[0]: 256}


def test_an_asset_over_its_hull_budget_scales_every_mesh_down() -> None:
    from pxr import Sdf

    from sdk._core._usd_backend_layers import ASSET_MAX_CONVEX_HULLS, asset_convex_hull_budgets

    within = {Sdf.Path("/A"): 200, Sdf.Path("/B"): 56}
    assert asset_convex_hull_budgets(within) == within
    over = {Sdf.Path(f"/Part_{index}"): 256 for index in range(12)} | {Sdf.Path("/Tiny"): 2}
    budgets = asset_convex_hull_budgets(over)
    assert sum(budgets.values()) <= ASSET_MAX_CONVEX_HULLS
    assert budgets[Sdf.Path("/Part_0")] == 256 * ASSET_MAX_CONVEX_HULLS // (12 * 256 + 2)
    assert budgets[Sdf.Path("/Tiny")] == 1


def _thin_part(tmp_path: Path, size: tuple[float, float, float], *, disc: bool = False) -> object:
    model = ArticulatedObject("panel", assets=tmp_path)
    meshes = tmp_path / "assets" / "meshes"
    body = model.part(
        "body",
        inertial=Inertial.from_geometry(Box(size), mass=0.18),
        rigid_body=RigidBodyProperties(),
    )
    meshes.mkdir(parents=True, exist_ok=True)
    if disc:
        trimesh.creation.cylinder(radius=size[0] / 2, height=size[2], sections=48).export(
            meshes / "housing.obj"
        )
        body.visual(Mesh(filename=meshes / "housing.obj"), name="housing")
    else:
        body.visual(mesh_from_geometry(BoxGeometry(size), meshes / "housing.obj"), name="housing")
    # A second, compact collider shares the Part's convex hull budget with the panel.
    body.visual(
        mesh_from_geometry(BoxGeometry((0.04, 0.04, 0.04)), meshes / "knob.obj"),
        origin=Origin(xyz=(0, 0, 0.03)),
        name="knob",
    )
    return export_object_to_usd(model, tmp_path / "out", asset_root=tmp_path)


@pytest.mark.parametrize(
    ("size", "disc", "approximation"),
    [
        ((0.70, 0.30, 0.007), False, "boundingCube"),
        ((0.70, 0.30, 0.008), False, "convexDecomposition"),
        ((0.40, 0.40, 0.003), True, "sdf"),
    ],
)
def test_a_hull_too_oblong_for_physx_gpu_collides_as_its_box_or_an_sdf(
    tmp_path: Path, size: tuple[float, float, float], disc: bool, approximation: str
) -> None:
    # A 0.70 x 0.30 m panel 7 mm thick has a hull ratio of 100 (half extent / inradius): PhysX
    # cooks no GPU hull for it and the panel fell through the table. It fills its bounding box,
    # so it collides as that box; a thin disc fills 79 % of its box and collides through an SDF.
    # At 8 mm (87.5) the panel keeps its convex pieces.
    result = _thin_part(tmp_path, size, disc=disc)

    def collider(stage: Usd.Stage, name: str) -> Usd.Prim:
        root = stage.GetPrimAtPath(f"/Asset/Links/body/Collisions/{name}")
        return next(prim for prim in Usd.PrimRange(root) if prim.IsA(UsdGeom.Mesh))

    def approximation_of(stage: Usd.Stage) -> object:
        mesh = collider(stage, "housing")
        return UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr().Get()

    physx = Usd.Stage.Open(result.usdc_path.as_posix())
    shared = Usd.Stage.Open(result.asset_structure_paths["physics"].as_posix())
    assert approximation_of(physx) == approximation
    assert approximation_of(shared) == "convexDecomposition"
    knob = collider(physx, "knob")
    panel = collider(physx, "housing")
    # The knob keeps the budget it has beside a panel that is still decomposed.
    budgets = rigid_part_convex_hull_budgets(shared, [panel.GetPath(), knob.GetPath()])
    assert (
        knob.GetAttribute("physxConvexDecompositionCollision:maxConvexHulls").Get()
        == budgets[knob.GetPath()]
    )
    assert panel.HasAttribute("physxConvexDecompositionCollision:maxConvexHulls") == (
        approximation == "convexDecomposition"
    )
