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

"""USD authoring and checks for dynamic volume deformables (PhysX auto volume deformables).

The shared physics layer keeps the Part as its rendered Mesh and marks it; the PhysX layer adds
the hierarchy of ``deformableUtils.create_auto_volume_deformable_hierarchy``: the body APIs with
the visual as cooking source, an empty simulation and collision TetMesh that PhysX cooks at load
(a hexahedral simulation grid and a surface-conforming collision mesh), bind poses and the FEM
material. Decorations (the Part's collidable=False visuals) are further Meshes under the body that
PhysX skins onto the simulation through their own bind pose, like the visual. The Newton layer
receives the same grid as an explicit TetMesh with the canonical deformable schemas
(``author_volume_newton``), which Newton's own ``add_usd`` imports.
"""

# mypy: disable-error-code="import-untyped"
from __future__ import annotations

from typing import Any

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from ._usd_common import _apply_api_schema_token
from .errors import ValidationError
from .volume import (
    CONTACT_OFFSET,
    DEFAULT_RESOLUTION,
    NEWTON_MODULUS_SCALE,
    REST_OFFSET,
    VolumeDeformableProperties,
    cooked_resolution,
    volume_diagnostics,
)

SIMULATION_MESH = "Simulation"
COLLISION_MESH = "Collision"
VOLUME_MARKER = "usdcraft:volumeDeformable"


def _attr(prim: Usd.Prim, name: str, value: float) -> None:
    prim.CreateAttribute(name, Sdf.ValueTypeNames.Float, custom=False).Set(float(value))


def _bind_pose(prim: Usd.Prim, points: Any = None) -> None:
    _apply_api_schema_token(prim, "OmniPhysicsDeformablePoseAPI:default")
    prim.CreateAttribute(
        "deformablePose:default:omniphysics:purposes", Sdf.ValueTypeNames.TokenArray, custom=False
    ).Set(["bindPose"])
    if points is not None:
        prim.CreateAttribute(
            "deformablePose:default:omniphysics:points",
            Sdf.ValueTypeNames.Point3fArray,
            custom=False,
        ).Set(points)


def _longest_side(visual: Usd.Prim) -> float:
    points = np.asarray(UsdGeom.Mesh(visual).GetPointsAttr().Get(), dtype=float)
    return float(np.ptp(points, axis=0).max())


def material_path(body_path: Sdf.Path) -> Sdf.Path:
    return Sdf.Path("/Asset/PhysicsMaterials/DynamicVolumes").AppendChild(body_path.name)


def author_volume(
    body: Usd.Prim, visual: Usd.Prim, props: VolumeDeformableProperties
) -> dict[str, Any]:
    """Check the closed visual Mesh and mark ``body`` as a dynamic volume; returns diagnostics."""

    diagnostics = visual_volume_diagnostics(visual, props)
    body.SetCustomDataByKey(VOLUME_MARKER, True)
    body.SetCustomDataByKey("usdcraft:volumeParameterProvenance", props.provenance)
    return diagnostics


def visual_volume_diagnostics(
    visual: Usd.Prim, props: VolumeDeformableProperties, *, pinned: bool = False
) -> dict[str, Any]:
    """``volume_diagnostics`` of a dynamic volume's visual Mesh."""

    mesh = UsdGeom.Mesh(visual)
    return volume_diagnostics(
        np.asarray(mesh.GetPointsAttr().Get(), dtype=float),
        np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64).reshape(-1, 3),
        props,
        pinned=pinned,
    )


def author_volume_physx(
    stage: Usd.Stage,
    body_path: Sdf.Path,
    visual_path: Sdf.Path,
    props: VolumeDeformableProperties,
    surface_volume: float,
    decoration_paths: tuple[Sdf.Path, ...] = (),
    *,
    iterations: int,
    resolution: int,
) -> None:
    """The PhysX auto volume deformable of one dynamic volume, cooked from its visual at load;
    ``iterations`` are its PhysX solver position iterations (``_iterations.plan_iterations``) and
    ``resolution`` its grid (``volume_diagnostics``)."""

    body = stage.OverridePrim(body_path)
    for schema in (
        "OmniPhysicsDeformableBodyAPI",
        "PhysxBaseDeformableBodyAPI",
        "PhysxAutoDeformableBodyAPI",
        "PhysxAutoDeformableHexahedralMeshAPI",
        "PhysxAutoDeformableMeshSimplificationAPI",
    ):
        _apply_api_schema_token(body, schema)
    _attr(body, "omniphysics:mass", props.mass)
    body.CreateRelationship("physxDeformableBody:cookingSourceMesh", custom=False).SetTargets(
        [visual_path]
    )
    body.CreateAttribute(
        "physxDeformableBody:resolution", Sdf.ValueTypeNames.UInt, custom=False
    ).Set(resolution)
    body.CreateAttribute(
        "physxDeformableBody:selfCollision", Sdf.ValueTypeNames.Bool, custom=False
    ).Set(False)
    body.CreateAttribute(
        "physxDeformableBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int, custom=False
    ).Set(iterations)

    simulation = UsdGeom.TetMesh.Define(stage, body_path.AppendChild(SIMULATION_MESH)).GetPrim()
    _apply_api_schema_token(simulation, "OmniPhysicsVolumeDeformableSimAPI")
    collision = UsdGeom.TetMesh.Define(stage, body_path.AppendChild(COLLISION_MESH)).GetPrim()
    UsdPhysics.CollisionAPI.Apply(collision).CreateCollisionEnabledAttr(True)
    _apply_api_schema_token(collision, "PhysxCollisionAPI")
    _attr(collision, "physxCollision:restOffset", REST_OFFSET)
    _attr(collision, "physxCollision:contactOffset", CONTACT_OFFSET)
    for prim in (simulation, collision):
        _bind_pose(prim)
        # The cooked meshes stay in the asset for physics but are hidden from rendering.
        UsdGeom.Imageable(prim).GetPurposeAttr().Set(UsdGeom.Tokens.guide)
    visual = stage.OverridePrim(visual_path)
    _bind_pose(visual, UsdGeom.Mesh(visual).GetPointsAttr().Get())
    for path in decoration_paths:
        decoration = stage.OverridePrim(path)
        _bind_pose(decoration, UsdGeom.Mesh(decoration).GetPointsAttr().Get())

    UsdGeom.Scope.Define(stage, material_path(body_path).GetParentPath())
    material = UsdShade.Material.Define(stage, material_path(body_path))
    for schema in (
        "OmniPhysicsBaseMaterialAPI",
        "OmniPhysicsDeformableMaterialAPI",
        "PhysxDeformableMaterialAPI",
    ):
        _apply_api_schema_token(material.GetPrim(), schema)
    for name, value in {
        "omniphysics:density": props.mass / surface_volume,
        "omniphysics:youngsModulus": props.youngs_modulus,
        "omniphysics:poissonsRatio": props.poissons_ratio,
        "omniphysics:staticFriction": props.friction,
        "omniphysics:dynamicFriction": props.friction,
        "physxDeformableMaterial:elasticityDamping": props.elasticity_damping,
    }.items():
        _attr(material.GetPrim(), name, value)
    for prim in (body, simulation, collision):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")


def is_volume_body(body: Usd.Prim) -> bool:
    return bool(body.GetCustomDataByKey(VOLUME_MARKER))


def validate_volumes(stage: Usd.Stage, backend: str) -> bool:
    """Check exported dynamic volumes carry a closed render mesh and, for PhysX, the cooking
    source, cooked mesh prims, bind poses and FEM material."""

    found = False
    for body in stage.Traverse():
        if not is_volume_body(body):
            continue
        found = True

        def require(condition: object, message: str) -> None:
            if not condition:
                raise ValidationError(f"Dynamic volume {body.GetPath()}: {message}")

        def has_schema(prim: Usd.Prim, name: str) -> bool:
            schemas = prim.GetMetadata("apiSchemas")
            return bool(schemas and name in schemas.GetAppliedItems())

        require(not body.HasAPI(UsdPhysics.RigidBodyAPI), "cannot be a rigid body")
        if backend != "physx":
            continue
        for schema in (
            "OmniPhysicsDeformableBodyAPI",
            "PhysxBaseDeformableBodyAPI",
            "PhysxAutoDeformableBodyAPI",
            "PhysxAutoDeformableHexahedralMeshAPI",
        ):
            require(has_schema(body, schema), f"missing {schema}")
        sources = body.GetRelationship("physxDeformableBody:cookingSourceMesh").GetTargets()
        require(len(sources) == 1, "needs one cooking source mesh")
        source = body.GetStage().GetPrimAtPath(sources[0])
        require(source and source.IsA(UsdGeom.Mesh), "cooking source is not a Mesh")
        require(
            has_schema(source, "OmniPhysicsDeformablePoseAPI:default"), "visual has no bind pose"
        )
        for prim in Usd.PrimRange(body):
            if prim.IsA(UsdGeom.Mesh):
                require(
                    has_schema(prim, "OmniPhysicsDeformablePoseAPI:default"),
                    f"{prim.GetPath()} has no bind pose, so it would not deform with the body",
                )
        simulation = body.GetChild(SIMULATION_MESH)
        collision = body.GetChild(COLLISION_MESH)
        require(simulation and simulation.IsA(UsdGeom.TetMesh), "missing simulation TetMesh")
        require(has_schema(simulation, "OmniPhysicsVolumeDeformableSimAPI"), "missing sim API")
        require(collision and collision.HasAPI(UsdPhysics.CollisionAPI), "missing collision mesh")
        mass = body.GetAttribute("omniphysics:mass").Get()
        require(mass is not None and np.isfinite(mass) and mass > 0, "invalid mass")
        material, _ = UsdShade.MaterialBindingAPI(body).ComputeBoundMaterial("physics")
        require(material, "missing body physics material binding")
        youngs = material.GetPrim().GetAttribute("omniphysics:youngsModulus").Get()
        require(youngs is not None and youngs > 0, "missing Young's modulus")
    return found


NEWTON_SIMULATION_MESH = "NewtonSimulation"
NEWTON_VOLUME_NATIVE = "newton.add_usd.volume.v1"


def newton_material_path(body_path: Sdf.Path) -> Sdf.Path:
    return Sdf.Path("/Asset/PhysicsMaterials/NewtonVolumes").AppendChild(body_path.name)


def author_volume_newton(
    stage: Usd.Stage,
    body_path: Sdf.Path,
    visual_path: Sdf.Path,
    props: VolumeDeformableProperties,
) -> dict[str, Any]:
    """The Newton entry's dynamic volume: an explicit conforming TetMesh with the canonical
    deformable schemas, which Newton's ``add_usd`` (1.8) imports as a soft body.

    The tetrahedra are the PhysX grid built ahead of time (``_volume_tets``): the render mesh
    voxelized at the PhysX resolution, Kuhn-split and snapped to the surface. The density keeps
    the authored mass on the tetrahedra's volume. Young's modulus is the PhysX one scaled to the
    stiffness PhysX reaches (``NEWTON_MODULUS_SCALE``). The render mesh and decorations stay graphics
    geometry, which the importer binds to the tetrahedra. Returns the mesh diagnostics.
    """
    from ._volume_tets import boundary_faces, voxel_tetrahedra

    body = stage.OverridePrim(body_path)
    visual = stage.GetPrimAtPath(visual_path)
    cache = UsdGeom.XformCache()
    to_body = (
        cache.GetLocalToWorldTransform(visual)
        * cache.GetLocalToWorldTransform(stage.GetPrimAtPath(body_path)).GetInverse()
    )
    matrix = np.asarray(to_body, dtype=float)
    mesh = UsdGeom.Mesh(visual)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float) @ matrix[:3, :3] + matrix[3, :3]
    triangles = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64).reshape(-1, 3)
    resolution = cooked_resolution(_longest_side(visual), props.resolution or DEFAULT_RESOLUTION)
    tets = voxel_tetrahedra(points, triangles, resolution)

    _apply_api_schema_token(body, "PhysicsDeformableBodyAPI")
    tetmesh = UsdGeom.TetMesh.Define(stage, body_path.AppendChild(NEWTON_SIMULATION_MESH))
    tetmesh.CreatePointsAttr().Set(tets.vertices.astype(np.float32).tolist())
    tetmesh.CreateTetVertexIndicesAttr().Set(tets.tetrahedra.astype(np.int32).tolist())
    tetmesh.CreateSurfaceFaceVertexIndicesAttr().Set(
        boundary_faces(tets.tetrahedra).astype(np.int32).tolist()
    )
    prim = tetmesh.GetPrim()
    _apply_api_schema_token(prim, "PhysicsVolumeDeformableSimAPI")
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    UsdGeom.Imageable(prim).GetPurposeAttr().Set(UsdGeom.Tokens.guide)

    UsdGeom.Scope.Define(stage, newton_material_path(body_path).GetParentPath())
    material = UsdShade.Material.Define(stage, newton_material_path(body_path))
    for schema in (
        "PhysicsBaseMaterialAPI",
        "PhysicsDeformableMaterialAPI",
        "PhysicsVolumeDeformableMaterialAPI",
    ):
        _apply_api_schema_token(material.GetPrim(), schema)
    for name, value in {
        "physics:density": props.mass / tets.info["tet_volume_m3"],
        # The PhysX modulus scaled to PhysX's effective stiffness (NEWTON_MODULUS_SCALE).
        "physics:youngsModulus": props.youngs_modulus * NEWTON_MODULUS_SCALE,
        "physics:poissonsRatio": props.poissons_ratio,
        "physics:staticFriction": props.friction,
        "physics:dynamicFriction": props.friction,
        # No canonical attribute: the particle radius (PhysX rest offset) for the consumer.
        "newton:particleRadius": REST_OFFSET,
    }.items():
        _attr(material.GetPrim(), name, value)
    for target in (body, prim):
        UsdShade.MaterialBindingAPI.Apply(target).Bind(material, materialPurpose="physics")
    body.SetCustomDataByKey("usdcraft:newtonLoader", NEWTON_VOLUME_NATIVE)
    return tets.info
