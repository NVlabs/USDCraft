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

"""Read link collision geometry and joints from one compiled USDCraft asset stage.

The loader reads the physics colliders exactly as a simulator sees them: every prim with
``PhysicsCollisionAPI`` under a rigid-body link, expressed in that link's frame. A dynamic surface
(cloth) is no rigid body: it is read as one ``Surface``, its simulation mesh at rest. The asset's
``usdcraft:flexibles`` declaration names the bending joints of each cable. Mesh colliders
follow their authored ``physics:approximation`` (convex hull, bounding box/sphere); approximations
that cannot be reproduced offline (convex decomposition, SDF, simplification) use the authored
triangle mesh, which the decomposition approximates.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from pxr import Gf, Usd, UsdGeom, UsdPhysics

_CYLINDER_SECTIONS = 48
_SPHERE_SUBDIVISIONS = 3


@dataclass(frozen=True)
class Collider:
    """One collision shape of a link, triangulated in the link frame (meters)."""

    prim_path: str
    element: str
    shape: str
    mesh: trimesh.Trimesh


@dataclass(frozen=True)
class Link:
    """One rigid body: its prim, rest pose in the asset root frame and colliders."""

    name: str
    part_name: str
    prim_path: str
    root_from_link: np.ndarray
    mass: float | None
    colliders: tuple[Collider, ...]

    def collision_mesh(self) -> trimesh.Trimesh | None:
        meshes = [collider.mesh for collider in self.colliders]
        return trimesh.util.concatenate(meshes) if meshes else None

    def center_of_mass(self) -> np.ndarray | None:
        """Center of mass in the link frame for uniform density over the colliders.

        The exporter authors mass but no center of mass, so a USD runtime derives it from the
        collision shapes the same way. A collider without a closed volume counts by its
        triangle-surface centroid with its bounding-box volume.
        """

        weights: list[float] = []
        centers: list[np.ndarray] = []
        for collider in self.colliders:
            mesh = collider.mesh
            if mesh.is_volume and mesh.volume > 0.0:
                weights.append(float(mesh.volume))
                centers.append(np.asarray(mesh.center_mass, dtype=float))
            else:
                weights.append(float(np.prod(mesh.extents)))
                centers.append(np.asarray(mesh.centroid, dtype=float))
        total = float(sum(weights))
        if not centers or total <= 0.0:
            return None
        return np.sum([w * c for w, c in zip(weights, centers)], axis=0) / total


@dataclass(frozen=True)
class Joint:
    """One scalar joint between two links with its axis in the child (body1) link frame."""

    name: str
    prim_path: str
    kind: str
    parent: str | None
    child: str | None
    axis_in_child: tuple[float, float, float]
    origin_in_child: tuple[float, float, float]
    lower: float | None
    upper: float | None
    unit: str


@dataclass(frozen=True)
class Surface:
    """One dynamic deformable addressed by a mesh at rest, in the frame of its prim (meters).

    A dynamic surface (``surface_deformable``) is addressed by its simulation mesh, whose vertex
    indices are its simulation nodes; ``part_prim`` is the mesh itself, or its parent when the
    surface renders through a display shell. A dynamic volume (``volume_deformable``) is addressed
    by its render mesh, which deforms with the body PhysX cooks from it at load; ``part_prim`` is
    the volume Part's prim.
    """

    name: str
    prim_path: str
    root_from_prim: np.ndarray
    points: np.ndarray
    triangles: np.ndarray
    mass: float | None
    part_prim: str = ""
    representation: str = "surface_deformable"

    def __post_init__(self) -> None:
        object.__setattr__(self, "part_prim", self.part_prim or self.prim_path)

    def mesh(self) -> trimesh.Trimesh:
        return trimesh.Trimesh(self.points, self.triangles, process=False)


@dataclass(frozen=True)
class AssetGeometry:
    usd_path: str
    default_prim: str
    meters_per_unit: float
    up_axis: str
    links: tuple[Link, ...]
    joints: tuple[Joint, ...]
    articulation_root: str | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)
    surfaces: tuple[Surface, ...] = ()
    flexibles: tuple[dict[str, Any], ...] = ()

    @property
    def bending_joints(self) -> frozenset[str]:
        """Prim paths of the bending joints of every declared cable."""

        return frozenset(
            str(path)
            for member in self.flexibles
            if member.get("type") == "cable"
            for path in member.get("joint_prims") or ()
        )

    def link(self, name: str) -> Link:
        for link in self.links:
            if link.name == name:
                return link
        raise KeyError(name)


def _matrix(value: Gf.Matrix4d) -> np.ndarray:
    # USD stores row-vector matrices; transpose to the column-vector convention used here.
    return np.array(value, dtype=float).T


def _axis_rotation(axis: str) -> np.ndarray:
    """Rotation taking a +Z-aligned primitive onto the authored USD axis token."""

    if axis == "X":
        return trimesh.transformations.rotation_matrix(np.pi / 2.0, (0.0, 1.0, 0.0))
    if axis == "Y":
        return trimesh.transformations.rotation_matrix(-np.pi / 2.0, (1.0, 0.0, 0.0))
    return np.eye(4)


def _mesh_prim_triangles(prim: Usd.Prim) -> trimesh.Trimesh | None:
    mesh = UsdGeom.Mesh(prim)
    points = mesh.GetPointsAttr().Get()
    counts = mesh.GetFaceVertexCountsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    if not points or not counts or not indices:
        return None
    counts_array = np.asarray(counts, dtype=int)
    index_array = np.asarray(indices, dtype=int)
    if np.all(counts_array == 3):
        faces = index_array.reshape(-1, 3)
    else:
        fan: list[tuple[int, int, int]] = []
        cursor = 0
        for count in counts_array.tolist():
            loop = index_array[cursor : cursor + count]
            cursor += count
            fan.extend((loop[0], loop[k], loop[k + 1]) for k in range(1, count - 1))
        faces = np.array(fan, dtype=int).reshape(-1, 3)
    return trimesh.Trimesh(np.asarray(points, dtype=float), faces, process=True)


def _shape_mesh(prim: Usd.Prim) -> tuple[str, trimesh.Trimesh | None]:
    type_name = prim.GetTypeName()
    if prim.IsA(UsdGeom.Cube):
        size = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0)
        return "box", trimesh.creation.box(extents=(size, size, size))
    if prim.IsA(UsdGeom.Sphere):
        radius = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get() or 1.0)
        return "sphere", trimesh.creation.icosphere(_SPHERE_SUBDIVISIONS, radius=radius)
    if prim.IsA(UsdGeom.Cylinder):
        cylinder = UsdGeom.Cylinder(prim)
        radius = float(cylinder.GetRadiusAttr().Get() or 1.0)
        height = float(cylinder.GetHeightAttr().Get() or 2.0)
        mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=_CYLINDER_SECTIONS)
        mesh.apply_transform(_axis_rotation(str(cylinder.GetAxisAttr().Get() or "Z")))
        return "cylinder", mesh
    if prim.IsA(UsdGeom.Capsule):
        capsule = UsdGeom.Capsule(prim)
        radius = float(capsule.GetRadiusAttr().Get() or 0.5)
        height = float(capsule.GetHeightAttr().Get() or 1.0)
        mesh = trimesh.creation.capsule(height=height, radius=radius, count=(24, 24))
        mesh.apply_transform(_axis_rotation(str(capsule.GetAxisAttr().Get() or "Z")))
        return "capsule", mesh
    if prim.IsA(UsdGeom.Mesh):
        mesh = _mesh_prim_triangles(prim)
        if mesh is None:
            return "mesh", None
        approximation = "none"
        if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            approximation = str(
                UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() or "none"
            )
        if approximation == "convexHull":
            return "convex_hull", mesh.convex_hull
        if approximation == "boundingCube":
            return "box", trimesh.creation.box(bounds=mesh.bounds)
        if approximation == "boundingSphere":
            center = mesh.bounds.mean(axis=0)
            radius = float(np.linalg.norm(mesh.vertices - center, axis=1).max())
            sphere = trimesh.creation.icosphere(_SPHERE_SUBDIVISIONS, radius=radius)
            sphere.apply_translation(center)
            return "sphere", sphere
        return f"mesh:{approximation}", mesh
    return type_name or "unknown", None


def _element_name(prim_path: str, link_path: str) -> str:
    relative = prim_path[len(link_path) :].strip("/").split("/")
    if len(relative) >= 2 and relative[0] == "Collisions":
        return relative[1]
    return relative[-1] if relative else ""


def _float_attr(prim: Usd.Prim, name: str) -> float | None:
    attribute = prim.GetAttribute(name)
    if not attribute or not attribute.HasAuthoredValue():
        return None
    value = attribute.Get()
    return float(value) if value is not None and np.isfinite(value) else None


def _read_joint(prim: Usd.Prim, link_names: dict[str, str]) -> Joint | None:
    if prim.IsA(UsdPhysics.RevoluteJoint):
        kind, unit = "revolute", "degree"
    elif prim.IsA(UsdPhysics.PrismaticJoint):
        kind, unit = "prismatic", "meter"
    elif prim.IsA(UsdPhysics.FixedJoint):
        kind, unit = "fixed", ""
    elif prim.IsA(UsdPhysics.Joint):
        kind, unit = prim.GetTypeName() or "joint", ""
    else:
        return None
    joint = UsdPhysics.Joint(prim)
    body0 = joint.GetBody0Rel().GetTargets()
    body1 = joint.GetBody1Rel().GetTargets()
    parent = link_names.get(str(body0[0])) if body0 else None
    child = link_names.get(str(body1[0])) if body1 else None
    axis_token = str(prim.GetAttribute("physics:axis").Get() or "X")
    local_axis = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}.get(
        axis_token, (1.0, 0.0, 0.0)
    )
    rotation = joint.GetLocalRot1Attr().Get() or Gf.Quatf(1.0)
    position = joint.GetLocalPos1Attr().Get() or Gf.Vec3f(0.0)
    axis = Gf.Rotation(Gf.Quatd(rotation)).TransformDir(Gf.Vec3d(*local_axis))
    return Joint(
        name=prim.GetName(),
        prim_path=str(prim.GetPath()),
        kind=kind,
        parent=parent,
        child=child,
        axis_in_child=(float(axis[0]), float(axis[1]), float(axis[2])),
        origin_in_child=(float(position[0]), float(position[1]), float(position[2])),
        lower=_float_attr(prim, "physics:lowerLimit"),
        upper=_float_attr(prim, "physics:upperLimit"),
        unit=unit,
    )


def _body_model(prim: Usd.Prim) -> str | None:
    data = prim.GetCustomDataByKey("usdcraft")
    return str(data.get("bodyModel")) if isinstance(data, dict) and data.get("bodyModel") else None


def _surface_body_model(prim: Usd.Prim) -> bool:
    return _body_model(prim) == "surface_deformable"


def _read_volume(
    prim: Usd.Prim, render: Usd.Prim, root_from_render: np.ndarray, scale: float
) -> Surface | None:
    """A dynamic volume addressed by its render mesh at rest."""

    surface = _read_surface(render, root_from_render, scale)
    if surface is None:
        return None
    mass = _float_attr(prim, "omniphysics:mass")
    data = prim.GetCustomDataByKey("usdcraft") or {}
    return Surface(
        name=str(data.get("partName") or prim.GetName()),
        prim_path=surface.prim_path,
        root_from_prim=root_from_render,
        points=surface.points,
        triangles=surface.triangles,
        mass=mass if mass is not None and mass > 0.0 else None,
        part_prim=str(prim.GetPath()),
        representation="volume_deformable",
    )


def _read_surface(prim: Usd.Prim, root_from_prim: np.ndarray, scale: float) -> Surface | None:
    mesh = UsdGeom.Mesh(prim)
    # Annotations address the rest shape; a folded start state only moves the nodes.
    rest = prim.GetAttribute("omniphysics:restShapePoints")
    points = (
        np.asarray((rest.Get() if rest else None) or mesh.GetPointsAttr().Get() or [], dtype=float)
        * scale
    )
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=int)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=int)
    if not len(points) or not len(counts):
        return None
    triangles: list[tuple[int, int, int]] = []
    cursor = 0
    for count in counts.tolist():
        loop = indices[cursor : cursor + count]
        cursor += count
        triangles.extend((loop[0], loop[k], loop[k + 1]) for k in range(1, count - 1))
    # With a display shell the body (and its mass) is the parent of the simulation mesh.
    parent = prim.GetParent()
    body = parent if _surface_body_model(parent) else prim
    mass = _float_attr(body, "omniphysics:mass")
    return Surface(
        part_prim=str(body.GetPath()),
        name=str((prim.GetCustomDataByKey("usdcraft") or {}).get("partName") or prim.GetName()),
        prim_path=str(prim.GetPath()),
        root_from_prim=root_from_prim,
        points=points,
        triangles=np.asarray(triangles, dtype=int).reshape(-1, 3),
        mass=mass if mass is not None and mass > 0.0 else None,
    )


def load_asset_geometry(usd_path: Path) -> AssetGeometry:
    """Load rigid links, their colliders and joints, and dynamic surfaces from an asset stage."""

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise ValueError(f"cannot open USD stage: {usd_path}")
    default_prim = stage.GetDefaultPrim()
    if not default_prim:
        raise ValueError(f"USD stage has no default prim: {usd_path}")
    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
    warnings: list[str] = []
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    root_world = _matrix(cache.GetLocalToWorldTransform(default_prim))
    world_root = np.linalg.inv(root_world)

    body_prims = [
        prim for prim in Usd.PrimRange(default_prim) if prim.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    link_names = {str(prim.GetPath()): prim.GetName() for prim in body_prims}
    body_paths = sorted(link_names, key=len, reverse=True)
    colliders: dict[str, list[Collider]] = {path: [] for path in link_names}
    articulation_root: str | None = None
    joints: list[Joint] = []
    surfaces: list[Surface] = []
    declared = default_prim.GetCustomDataByKey("usdcraft:flexibles")
    flexibles = tuple(
        item for item in (json.loads(str(declared)) if declared else []) if isinstance(item, dict)
    )
    render_prims = {
        str(item.get("prim")): str(item.get("render_prim"))
        for item in flexibles
        if item.get("type") == "volume" and item.get("render_prim")
    }
    prims = iter(Usd.PrimRange(default_prim))
    for prim in prims:
        if _body_model(prim) == "volume_deformable" and not prim.IsA(UsdGeom.Mesh):
            # Its render, simulation and collision meshes belong to the volume, not to a link.
            prims.PruneChildren()
            render = stage.GetPrimAtPath(
                render_prims.get(str(prim.GetPath())) or str(prim.GetPath().AppendChild("Visual"))
            )
            if render and render.IsA(UsdGeom.Mesh):
                root_from_render = world_root @ _matrix(cache.GetLocalToWorldTransform(render))
                root_from_render[:3, 3] *= meters_per_unit
                volume = _read_volume(prim, render, root_from_render, meters_per_unit)
                if volume is not None:
                    surfaces.append(volume)
            continue
        if prim.IsA(UsdGeom.Mesh) and _surface_body_model(prim):
            root_from_prim = world_root @ _matrix(cache.GetLocalToWorldTransform(prim))
            root_from_prim[:3, 3] *= meters_per_unit
            surface = _read_surface(prim, root_from_prim, meters_per_unit)
            if surface is not None:
                surfaces.append(surface)
            continue
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI) and articulation_root is None:
            articulation_root = str(prim.GetPath())
        joint = _read_joint(prim, link_names)
        if joint is not None:
            joints.append(joint)
            continue
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        path = str(prim.GetPath())
        owner = next((body for body in body_paths if path.startswith(body + "/")), None)
        if owner is None:
            warnings.append(f"collider outside any rigid body ignored: {path}")
            continue
        shape, mesh = _shape_mesh(prim)
        if mesh is None or len(mesh.faces) == 0:
            warnings.append(f"collider without usable geometry ignored: {path} ({shape})")
            continue
        owner_prim = stage.GetPrimAtPath(owner)
        link_from_shape, _ = cache.ComputeRelativeTransform(prim, owner_prim)
        mesh = mesh.copy()
        mesh.apply_transform(_matrix(link_from_shape))
        mesh.apply_scale(meters_per_unit)
        colliders[owner].append(
            Collider(prim_path=path, element=_element_name(path, owner), shape=shape, mesh=mesh)
        )

    links: list[Link] = []
    for prim in body_prims:
        path = str(prim.GetPath())
        root_from_link = world_root @ _matrix(cache.GetLocalToWorldTransform(prim))
        root_from_link[:3, 3] *= meters_per_unit
        mass_attr = prim.GetAttribute("physics:mass")
        mass = float(mass_attr.Get()) if mass_attr and mass_attr.HasAuthoredValue() else None
        links.append(
            Link(
                name=prim.GetName(),
                # The authored SDK part name, which is also the URDF link name.
                part_name=str(prim.GetCustomDataByKey("usdcraft:partName") or prim.GetName()),
                prim_path=path,
                root_from_link=root_from_link,
                mass=mass,
                colliders=tuple(colliders[path]),
            )
        )
    return AssetGeometry(
        usd_path=str(usd_path),
        default_prim=str(default_prim.GetPath()),
        meters_per_unit=meters_per_unit,
        up_axis=str(UsdGeom.GetStageUpAxis(stage)),
        links=tuple(links),
        joints=tuple(joints),
        articulation_root=articulation_root,
        warnings=tuple(warnings),
        surfaces=tuple(surfaces),
        flexibles=flexibles,
    )
