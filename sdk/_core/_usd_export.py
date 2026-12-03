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

import contextlib
import copy
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import trimesh
from pxr import (
    Gf,
    Kind,
    Sdf,
    Tf,
    Usd,
    UsdGeom,
    UsdPhysics,
    UsdSemantics,
    UsdShade,
    UsdSkel,
    UsdUtils,
    Vt,
)
from scipy.spatial.transform import Rotation

from ._iterations import plan_iterations
from ._mesh.normals import (
    DEFAULT_NORMAL_CREASE_DEGREES,
)
from ._mesh.normals import (
    crease_aware_face_varying_normals as _crease_aware_face_varying_normals,
)
from ._rest_support import rest_support, rest_support_warning
from ._simulation_fidelity import (
    SIMULATION_FIDELITY_KEY,
    SIMULATION_LIMITATIONS_KEY,
    USD_SIMULATION_FIDELITY_KEY,
    USD_SIMULATION_LIMITATIONS_KEY,
    simulation_fidelity_declaration,
)
from ._surface_diagnostics import surface_diagnostics, surface_warnings
from ._usd_attachment import (
    ATTACHMENTS_SCOPE,
    CARRIER_NODE_MASS_RATIO,
    CARRIER_PINNED_GRID_MASS_RATIO,
    NEWTON_ATTACHMENTS_SCOPE,
    PINNED_GRID_MASS_RATIO,
    SURFACE_ON_VOLUME_HOLDING_DISTANCE,
    attachment_holding_findings,
    attachment_overlap,
    author_attachment_newton,
    author_attachment_physx,
    collider_box,
    collision_geometry,
    decorations_on_deformables,
    deformable_node_masses,
    filter_assembly_sunk_contacts,
    filter_linked_deformables,
    filter_pinned_contacts,
    linked_deformable_findings,
    over_pinned_bridges,
    pin_inertia_floor,
    pinned_vertices,
    raise_impact_contact_offsets,
    surface_rigid_gap_findings,
    surface_rigid_gaps,
    volume_grid_nodes_pinned,
)
from ._usd_backend_layers import (
    WELDED_MAX_CONVEX_HULLS,
    _author_asset_interface,
    _author_newton_mjc_layer,
    _author_physx_layer,
    _BackendMappingNotes,
    asset_convex_hull_budgets,
    author_newton_armatures,
    author_physx_bounding_cubes,
    author_physx_compliant_contacts,
    author_physx_convex_decompositions,
    author_physx_cylinder_hulls,
    author_physx_sdf_colliders,
    author_physx_speculative_ccd,
    oblong_hull_fallback,
    rigid_part_convex_hull_budgets,
)
from ._usd_common import (
    _ASSET_INTERFACE_NAME,
    _NEWTON_ENTRY_NAME,
    _NEWTON_MJC_LAYER_NAME,
    _PHYSICS_LAYER_NAME,
    _PHYSX_ENTRY_NAME,
    _PHYSX_LAYER_NAME,
    _apply_api_schema_token,
    _joint_type,
)
from ._usd_surface import (
    author_bind_pose,
    author_surface,
    author_surface_backend,
    author_surface_decoration,
    author_surface_shell,
    set_uv_primvar,
    surface_iteration_input,
    weld_surface_nodes,
)
from ._usd_validate import (
    _resolve_native_articulation_root_bindings,
    _validate_asset_interface_variants,
    _validate_usd_asset,
)
from ._usd_volume import (
    NEWTON_SIMULATION_MESH,
    author_volume,
    author_volume_newton,
    author_volume_physx,
    visual_volume_diagnostics,
)
from .action_tests import USD_ACTION_TESTS_KEY, stretch_pull, stretch_pull_findings
from .articulated_object import ArticulatedObject
from .assets import require_mesh_filename, resolve_asset_root, resolve_mesh_path
from .cable import cable_diagnostics
from .deformable import (
    SurfaceDeformableProperties,
    SurfaceShell,
    fold_surface_points,
    wrinkle_surface_points,
)
from .errors import ValidationError
from .exact_collisions import compile_object_model_with_exact_collisions
from .geometry_qc import (
    _aabb_gap,
    _collision_pair_metrics,
    _compiled_part_collision_entries,
)
from .interactions import DEPTH_KINDS
from .liquid import (
    author_liquids_newton,
    author_liquids_physx,
    outside_cavity,
    particles_path,
    sample_cavity,
    system_path,
)
from .rod import (
    TUBE_SIDES,
    apply_rod_load_damping,
    ring_points,
    rod_diagnostics,
    rod_self_contact,
    rod_tube_rings,
    tube_faces,
)
from .types import (
    Articulation,
    ArticulationType,
    BaseMode,
    BodyModel,
    Box,
    Collision,
    CollisionApproximation,
    Cylinder,
    Geometry,
    Material,
    Mesh,
    Origin,
    Part,
    PhysxJointFriction,
    PhysxJointFrictionCoefficient,
    Sphere,
    TextureInput,
    Visual,
)
from .volume import VolumeDeformableProperties, simulated_properties, volume_warnings

_NORMAL_CREASE_ANGLE_DEGREES = DEFAULT_NORMAL_CREASE_DEGREES


def _author_mesh_extent(usd_mesh: UsdGeom.Mesh, vertices: np.ndarray) -> None:
    """Author the Boundable extent (local AABB of the points) that UsdGeom requires on meshes."""

    if len(vertices) == 0:
        return
    lower = vertices.min(axis=0)
    upper = vertices.max(axis=0)
    usd_mesh.CreateExtentAttr(
        [Gf.Vec3f(*(float(v) for v in lower)), Gf.Vec3f(*(float(v) for v in upper))]
    )


def _srgb_channel_to_linear(value: float) -> float:
    """Decode one display-referred sRGB channel for a USD shader input."""

    value = float(value)
    if value <= 0.04045:
        return value / 12.92
    return ((value + 0.055) / 1.055) ** 2.4


def _linear_channel_to_srgb(value: float) -> float:
    """Encode one linear channel into the public Material sRGB contract."""

    value = float(value)
    if value <= 0.0031308:
        return value * 12.92
    return 1.055 * (value ** (1.0 / 2.4)) - 0.055


@dataclass(slots=True, frozen=True)
class UsdExportResult:
    usdc_path: Path
    usdz_path: Path
    warnings: tuple[str, ...] = ()
    metrics: dict[str, object] = field(default_factory=dict)
    # Declared after the required fields so they stay optional in positional
    # construction. Exported results always populate both fields.
    newton_usdc_path: Path | None = None
    asset_structure_paths: dict[str, Path] = field(default_factory=dict)
    # Informational backend-mapping notes: facts about the PhysX/Newton layers that hold for every
    # joint of the given kind (see `_BackendMappingNotes`). They are recorded, never acted on.
    notes: tuple[str, ...] = ()


class _NameScope:
    def __init__(self) -> None:
        self._used: set[str] = set()

    def make(self, value: object, *, fallback: str) -> str:
        raw = str(value or fallback).strip()
        valid = Tf.MakeValidIdentifier(raw) or fallback
        candidate = valid
        suffix = 2
        while candidate in self._used:
            candidate = f"{valid}_{suffix}"
            suffix += 1
        self._used.add(candidate)
        return candidate


def _visual_content_key(prim: Usd.Prim) -> bytes:
    """Digest of a visual's placement and authored mesh points, faces and normals."""

    digest = hashlib.blake2b(digest_size=20)
    for item in Usd.PrimRange(prim):
        if item.IsA(UsdGeom.Xformable):
            matrix = UsdGeom.Xformable(item).GetLocalTransformation()
            digest.update(np.asarray(matrix, dtype=np.float64).tobytes())
        if item.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(item)
            for attr in (
                mesh.GetPointsAttr(),
                mesh.GetFaceVertexIndicesAttr(),
                mesh.GetNormalsAttr(),
            ):
                digest.update(np.asarray(attr.Get()).tobytes())
    return digest.digest()


def _visual_primitive(factory: Any, sizes: dict[str, Any], **kwargs: Any) -> trimesh.Trimesh:
    """A primitive's visual mesh. trimesh's tolerances drop every face of one under about a
    millimetre (a mesh without topology fails SimReady VG.014), so such a one is built a
    thousand times larger and scaled back."""

    mesh = factory(**sizes, **kwargs)
    if not len(mesh.faces):
        mesh = factory(**{key: np.asarray(value) * 1e3 for key, value in sizes.items()}, **kwargs)
        mesh.apply_scale(1e-3)
    return mesh


def _wound_outward(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """``mesh`` with its faces turned outward when it is a closed solid wound inward. Renderers
    cull back faces, so an inward solid shows its inside (SimReady culling_xz failed five
    hand-built meshes)."""

    probe = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True)
    if probe.is_watertight and probe.is_winding_consistent and probe.volume < 0.0:
        mesh.invert()
    return mesh


def _mesh_content_key(vertices: np.ndarray, faces: np.ndarray, crease: float) -> bytes:
    """Digest of a mesh's exact vertex and face arrays and crease angle."""

    digest = hashlib.blake2b(digest_size=20)
    for array in (np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)):
        digest.update(repr(array.shape).encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    digest.update(repr(float(crease)).encode())
    return digest.digest()


class _UsdObjectExporter:
    def __init__(
        self,
        object_model: ArticulatedObject,
        *,
        stage: Usd.Stage,
        output_dir: Path,
        asset_root: Path,
    ) -> None:
        self.model = object_model
        self.stage = stage
        self.output_dir = output_dir
        self.asset_root = asset_root
        self.warnings: list[str] = []
        self.backend_notes = _BackendMappingNotes()
        self.root_path = Sdf.Path("/Asset")
        self.links_path = self.root_path.AppendChild("Links")
        self.joints_path = self.root_path.AppendChild("Joints")
        self.looks_path = self.root_path.AppendChild("Looks")
        self.physics_materials_path = self.root_path.AppendChild("PhysicsMaterials")
        self._part_paths: dict[str, Sdf.Path] = {}
        self._parts_by_name = {part.name: part for part in self.model.parts}
        self._visual_materials: dict[str, UsdShade.Material] = {}
        self._physics_materials: dict[str, UsdShade.Material] = {}
        self._joint_paths: dict[str, Sdf.Path] = {}
        # Loop-closing joint of each closed rod, by rod name.
        self._rod_closure_paths: dict[str, Sdf.Path] = {}
        # (part, authored visual or collision name) -> authored element paths
        self._visual_paths: dict[tuple[str, str], list[Sdf.Path]] = {}
        self._collision_paths: dict[tuple[str, str], list[Sdf.Path]] = {}
        self._texture_names: set[str] = set()
        self._embedded_material_index = 0
        self._rigid_runtime_collision_shape_count = 0
        self._deformable_rest_shape_collision_count = 0
        self._surface_paths: dict[str, Sdf.Path] = {}
        # Authored points of a surface whose rest shape is wrinkled: feature regions address them.
        self._surface_authored_points: dict[str, np.ndarray] = {}
        # Dynamic volumes: Part name -> (render mesh, diagnostics).
        self._volumes: dict[str, tuple[Sdf.Path, dict[str, Any]]] = {}
        self._calibration_volumes: dict[str, dict[str, Any]] = {}
        self._volume_decorations: dict[str, list[Sdf.Path]] = {}
        # Visual-only (collidable=False) visuals of other Parts: (part, visual label, path).
        self._rigid_decoration_paths: list[tuple[str, str, Sdf.Path]] = []
        # FIXED edges joining a dynamic surface or volume to another body.
        self._deformable_attachments: list[Articulation] = []
        # Mesh colliders of receiving and inserted parts; the PhysX layer makes them SDFs.
        self._sdf_collider_paths: list[Sdf.Path] = []
        # Receiving and inserted parts a rod rests in or passes through at rest, computed once.
        self._rod_contact_parts: frozenset[str] | None = None
        # The other convexDecomposition mesh colliders, by rigid Part, and the cylinder colliders,
        # which the PhysX layer gives explicit decomposition parameters and convex hull meshes.
        self._decomposition_collider_paths: dict[str, list[Sdf.Path]] = {}
        # convexDecomposition colliders of non-rigid Parts welded in their rest shape.
        self._welded_decomposition_collider_paths: list[Sdf.Path] = []
        self._cylinder_collider_paths: list[Sdf.Path] = []
        # Corner normals by mesh content: a Part repeated many times (60 lane-rope floats of 4
        # shell visuals each, plus their colliders) shares one mesh, whose normals took 77 s
        # when recomputed for every copy.
        self._normals_by_content: dict[bytes, Vt.Vec3fArray] = {}
        self._default_visual_material: UsdShade.Material | None = None

    def export(self) -> dict[str, object]:
        self._define_stage_root()
        self._define_visual_materials()
        self._define_physics_materials()
        world_transforms = self._part_world_transforms()
        self._world_transforms = world_transforms
        self._define_parts(world_transforms)
        self._define_joints()
        self._filter_welded_self_contact()
        self._define_fixed_base_joint_if_needed()
        self._define_interactions()
        self._define_features()
        self._define_mounts()
        self._define_flexibles()
        self._define_semantic_labels()
        self._plan_iterations()
        native_joint_count = sum(1 for prim in self.stage.Traverse() if prim.IsA(UsdPhysics.Joint))
        # Resolve from the graph that was actually authored. FLOATING placement
        # edges and non-rigid static attachments do not become native joints, so
        # they may split the authoring tree into independent USD components.
        for binding in _resolve_native_articulation_root_bindings(self.stage):
            UsdPhysics.ArticulationRootAPI.Apply(self.stage.GetPrimAtPath(binding.api_path))
        floating_placement_count = sum(
            1
            for joint in self.model.articulations
            if _joint_type(joint) == ArticulationType.FLOATING
        )
        return {
            "part_count": len(self.model.parts),
            "joint_count": native_joint_count,
            "authoring_relation_count": len(self.model.articulations),
            "floating_placement_count": floating_placement_count,
            "body_model_counts": {
                body_model.value: sum(
                    1 for part in self.model.parts if _body_model(part) == body_model
                )
                for body_model in BodyModel
            },
            "collision_shape_counts": {
                "rigid_runtime": self._rigid_runtime_collision_shape_count,
                "deformable_rest_shape": self._deformable_rest_shape_collision_count,
                "deformable_live": len(self._surface_paths) + len(self._volumes),
            },
            "visual_material_count": len(self._visual_materials),
            "physics_material_count": len(self._physics_materials)
            + len(self._surface_paths)
            + len(self._volumes),
            "prim_count": sum(1 for _ in self.stage.Traverse()),
        }

    def _define_stage_root(self) -> None:
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        UsdPhysics.SetStageKilogramsPerUnit(self.stage, 1.0)
        root = UsdGeom.Xform.Define(self.stage, self.root_path)
        self.stage.SetDefaultPrim(root.GetPrim())
        Usd.ModelAPI(root.GetPrim()).SetKind(Kind.Tokens.component)
        root.GetPrim().SetCustomDataByKey("usdcraft:objectName", self.model.name)
        root.GetPrim().SetCustomDataByKey(
            "usdcraft:baseMode", _base_mode(self.model.base_mode).value
        )
        # Only a declared fidelity is written, so a model that declares none exports unchanged.
        declaration, _warnings = simulation_fidelity_declaration(self.model)
        if declaration is not None:
            root.GetPrim().SetCustomDataByKey(
                USD_SIMULATION_FIDELITY_KEY, declaration[SIMULATION_FIDELITY_KEY]
            )
            root.GetPrim().SetCustomDataByKey(
                USD_SIMULATION_LIMITATIONS_KEY,
                Vt.StringArray(declaration[SIMULATION_LIMITATIONS_KEY]),
            )
        # Only a declared action test plan is written, so a model without one exports unchanged.
        plan = getattr(self.model, "action_test_plan", None)
        if plan is not None:
            root.GetPrim().SetCustomDataByKey(USD_ACTION_TESTS_KEY, json.dumps(list(plan)))
        UsdGeom.Scope.Define(self.stage, self.links_path)
        UsdGeom.Scope.Define(self.stage, self.joints_path)
        UsdGeom.Scope.Define(self.stage, self.looks_path)
        UsdGeom.Scope.Define(self.stage, self.physics_materials_path)

    def _define_semantic_labels(self) -> None:
        """Label the asset for perception ground truth (SimReady SL.001 and SL.MAT.001).

        The root and every Link carry a ``class`` label from the object and Part names, which
        every renderable mesh inherits. Every Material carries a ``material`` label: a visual
        material its own name, an exporter-named one (from a mesh file) the physics materials
        of the Parts drawing with it, and a physics material its name without ``_contact``.
        """

        _semantic_label(self.stage.GetPrimAtPath(self.root_path), "class", [self.model.name])
        for part_name, part_path in self._part_paths.items():
            _semantic_label(self.stage.GetPrimAtPath(part_path), "class", [part_name])
        drawn_with: dict[Sdf.Path, set[str]] = {}
        for part in self.model.parts:
            physics = part.rigid_body.physics_material if part.rigid_body is not None else None
            if not physics or part.name not in self._part_paths:
                continue
            for prim in Usd.PrimRange(self.stage.GetPrimAtPath(self._part_paths[part.name])):
                if not prim.IsA(UsdGeom.Gprim):
                    continue
                bound = UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterialPath()
                if not bound.isEmpty:
                    drawn_with.setdefault(bound, set()).add(physics)
        for prim in self.stage.Traverse():
            if not prim.IsA(UsdShade.Material):
                continue
            name = prim.GetName()
            if _EXPORTER_MATERIAL_NAME.fullmatch(name) and drawn_with.get(prim.GetPath()):
                names = sorted(drawn_with[prim.GetPath()])
            else:
                names = [name]
            _semantic_label(prim, "material", [re.sub(r"_contact$", "", value) for value in names])

    def _define_visual_materials(self) -> None:
        names = _NameScope()
        for material in self.model.materials:
            prim_name = names.make(material.name, fallback="Material")
            authored = self._author_preview_material(
                material,
                self.looks_path.AppendChild(prim_name),
            )
            self._visual_materials[material.name] = authored

    def _define_physics_materials(self) -> None:
        names = _NameScope()
        for material in self.model.physics_materials:
            prim_name = names.make(material.name, fallback="PhysicsMaterial")
            usd_material = UsdShade.Material.Define(
                self.stage, self.physics_materials_path.AppendChild(prim_name)
            )
            api = UsdPhysics.MaterialAPI.Apply(usd_material.GetPrim())
            api.CreateStaticFrictionAttr(float(material.static_friction))
            api.CreateDynamicFrictionAttr(float(material.dynamic_friction))
            api.CreateRestitutionAttr(float(material.restitution))
            if material.density is not None:
                api.CreateDensityAttr(float(material.density))
            self._physics_materials[material.name] = usd_material

    def _author_preview_material(
        self,
        material: Material,
        path: Sdf.Path,
        *,
        texture_asset: str | None = None,
        texture_alpha_mode: str | None = None,
        texture_alpha_cutoff: float | None = None,
    ) -> UsdShade.Material:
        usd_material = UsdShade.Material.Define(self.stage, path)
        shader = UsdShade.Shader.Define(self.stage, path.AppendChild("PreviewSurface"))
        shader.CreateIdAttr("UsdPreviewSurface")
        rgba = material.rgba or (0.7, 0.7, 0.7, 1.0)
        diffuse = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        # SDK/URDF colors are display-referred sRGB; UsdPreviewSurface scalar
        # color inputs are scene-linear.  Textures carry their own
        # sourceColorSpace metadata and are intentionally not converted here.
        diffuse.Set(Gf.Vec3f(*(_srgb_channel_to_linear(value) for value in rgba[:3])))
        opacity_value = float(rgba[3])
        if material.transmission is not None:
            opacity_value *= 1.0 - float(material.transmission)
            self.backend_notes.add("transmission_opacity", material.name)
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity_value)
        if material.metallic is not None:
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(material.metallic))
        if material.roughness is not None:
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(material.roughness))
        if material.emissive is not None:
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(*(float(value) for value in material.emissive))
            )
        if material.ior is not None:
            shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(float(material.ior))
        if material.clearcoat is not None:
            shader.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(material.clearcoat))
        if material.clearcoat_roughness is not None:
            shader.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(
                float(material.clearcoat_roughness)
            )

        resolved_texture = texture_asset
        base_texture = material.base_color_texture
        if resolved_texture is None and base_texture is not None:
            resolved_texture = self._copy_texture(Path(base_texture.file), material.name)
        if resolved_texture is not None:
            tex = self._author_texture_node(
                path,
                "BaseColorTexture",
                base_texture or TextureInput(resolved_texture, source_color_space="sRGB"),
                resolved_texture,
            )
            diffuse.ConnectToSource(tex.ConnectableAPI(), "rgb")
            # An RGBA image is not necessarily transparent. Connecting an
            # all-opaque alpha channel still sends renderers down their
            # transparency path and can cause sorting/flicker on dense repeated
            # materials. Honor imported glTF alpha semantics, but only author
            # texture opacity when at least one pixel is genuinely transparent.
            has_transparent_pixels = self._texture_has_transparent_pixels(resolved_texture)
            if has_transparent_pixels and texture_alpha_mode != "OPAQUE":
                # Alpha is data: a second reader of the same file declares it raw (SimReady
                # VM.TEX.003), because the colour reader's sRGB decode is a colour-only rule.
                alpha = self._author_texture_node(
                    path,
                    "BaseColorAlphaTexture",
                    replace(
                        base_texture or TextureInput(resolved_texture), source_color_space="raw"
                    ),
                    resolved_texture,
                )
                shader.GetInput("opacity").ConnectToSource(alpha.ConnectableAPI(), "a")
                if texture_alpha_mode == "MASK":
                    shader.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(
                        0.5 if texture_alpha_cutoff is None else texture_alpha_cutoff
                    )

        texture_connections = (
            ("metallic", Sdf.ValueTypeNames.Float, material.metallic_texture, "MetallicTexture"),
            ("roughness", Sdf.ValueTypeNames.Float, material.roughness_texture, "RoughnessTexture"),
            ("occlusion", Sdf.ValueTypeNames.Float, material.occlusion_texture, "OcclusionTexture"),
            (
                "emissiveColor",
                Sdf.ValueTypeNames.Color3f,
                material.emissive_texture,
                "EmissiveTexture",
            ),
            ("opacity", Sdf.ValueTypeNames.Float, material.opacity_texture, "OpacityTexture"),
        )
        for input_name, value_type, texture_input, node_name in texture_connections:
            if texture_input is None:
                continue
            asset = self._copy_texture(Path(texture_input.file), f"{material.name}:{input_name}")
            if asset is None:
                continue
            texture = self._author_texture_node(
                path, node_name, texture_input, asset, data=input_name != "emissiveColor"
            )
            shader.CreateInput(input_name, value_type).ConnectToSource(
                texture.ConnectableAPI(), texture_input.channel
            )
        if material.normal_texture is not None:
            normal_input = material.normal_texture
            asset = self._copy_texture(Path(normal_input.file), f"{material.name}:normal")
            if asset is not None:
                texture = self._author_texture_node(
                    path,
                    "NormalTexture",
                    normal_input,
                    asset,
                    normal_map=True,
                    data=True,
                )
                shader.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(
                    texture.ConnectableAPI(), "rgb"
                )

        usd_material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return usd_material

    def _author_texture_node(
        self,
        material_path: Sdf.Path,
        node_name: str,
        texture_input: TextureInput,
        asset_path: str,
        *,
        normal_map: bool = False,
        data: bool = False,
    ) -> UsdShade.Shader:
        """One UsdUVTexture reader. A ``data`` texture (anything but a colour) left at ``auto``
        is declared ``raw``: ``auto`` decodes an 8-bit image as sRGB."""
        texture = UsdShade.Shader.Define(self.stage, material_path.AppendChild(node_name))
        texture.CreateIdAttr("UsdUVTexture")
        # UsdUVTexture declares ``rgb`` as float3. Declare it before any connection, which would
        # otherwise create it with the connecting input's type (color3f/normal3f).
        texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(asset_path))
        color_space = texture_input.source_color_space
        if data and color_space == "auto":
            color_space = "raw"
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(color_space)
        texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set(texture_input.wrap_s)
        texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set(texture_input.wrap_t)
        if normal_map:
            texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
                Gf.Vec4f(2.0, 2.0, 2.0, 1.0)
            )
            texture.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(
                Gf.Vec4f(-1.0, -1.0, -1.0, 0.0)
            )
        reader_name = Tf.MakeValidIdentifier(f"PrimvarReader_{texture_input.uv_set}")
        reader_path = material_path.AppendChild(reader_name)
        reader = UsdShade.Shader.Get(self.stage, reader_path)
        if not reader:
            reader = UsdShade.Shader.Define(self.stage, reader_path)
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            # The Sdr definition for UsdPrimvarReader_float2 declares varname
            # as a string.  Authoring it as a token opens in many viewers, but
            # fails OpenUSD's ShaderSdrCompliance validator (and therefore is
            # not acceptable for packaged USDZ assets).
            reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set(texture_input.uv_set)
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.ConnectableAPI(), "result"
        )
        return texture

    def _copy_texture(self, source: Path, label: str) -> str | None:
        if not source.is_absolute():
            source = (self.asset_root / source).resolve()
        if not source.is_file():
            self.warnings.append(f"Material {label!r} texture was not found: {source}")
            return None
        textures_dir = self.output_dir / "isaac" / "textures"
        textures_dir.mkdir(parents=True, exist_ok=True)
        name = _unique_filename(source.name, self._texture_names)
        shutil.copy2(source, textures_dir / name)
        return f"./textures/{name}"

    def _texture_has_transparent_pixels(self, relative_asset: str) -> bool:
        """Return True when the packaged texture contains non-opaque pixels.

        ``relative_asset`` is the usdc-relative path returned by ``_copy_texture``
        / ``_save_embedded_texture`` (e.g. ``"./textures/foo.png"``); the on-disk
        file lives under ``<output_dir>/isaac/``.
        """
        try:
            from PIL import Image

            with Image.open(self.output_dir / "isaac" / relative_asset) as image:
                if "A" not in image.getbands() and "transparency" not in image.info:
                    return False
                alpha = image.convert("RGBA").getchannel("A")
                minimum_alpha, _ = alpha.getextrema()
                return int(cast(int, minimum_alpha)) < 255
        except Exception as exc:
            self.warnings.append(
                f"Could not inspect texture transparency for {relative_asset!r}; "
                f"kept scalar opacity: {exc}"
            )
            return False

    def _save_embedded_texture(self, image: Any, label: str) -> str | None:
        if image is None or not hasattr(image, "save"):
            return None
        textures_dir = self.output_dir / "isaac" / "textures"
        textures_dir.mkdir(parents=True, exist_ok=True)
        base = re.sub(r"[^a-zA-Z0-9_.-]+", "_", label).strip("_") or "texture"
        name = _unique_filename(f"{base}.png", self._texture_names)
        try:
            image.save(textures_dir / name, format="PNG")
        except Exception as exc:
            self.warnings.append(f"Failed to extract embedded texture {label!r}: {exc}")
            return None
        return f"./textures/{name}"

    def _part_world_transforms(self) -> dict[str, np.ndarray]:
        children: dict[str, list[Articulation]] = {}
        child_names: set[str] = set()
        for joint in self.model.articulations:
            children.setdefault(joint.parent, []).append(joint)
            child_names.add(joint.child)
        transforms: dict[str, np.ndarray] = {}

        def visit(name: str, parent_tf: np.ndarray) -> None:
            if name in transforms:
                return
            transforms[name] = parent_tf
            for joint in children.get(name, []):
                visit(joint.child, parent_tf @ _origin_matrix(joint.origin))

        for part in self.model.parts:
            if part.name not in child_names:
                visit(part.name, np.eye(4, dtype=float))
        for part in self.model.parts:
            transforms.setdefault(part.name, np.eye(4, dtype=float))
        return transforms

    def _define_parts(self, transforms: dict[str, np.ndarray]) -> None:
        names = _NameScope()
        rigid_articulations = [
            joint for joint in self.model.articulations if not self._involves_dynamic_surface(joint)
        ]
        dynamic_names = {joint.parent for joint in rigid_articulations} | {
            joint.child for joint in rigid_articulations
        }
        root_names = {part.name for part in self.model.root_parts()}
        for part in self.model.parts:
            prim_name = names.make(part.name, fallback="Part")
            part_path = self.links_path.AppendChild(prim_name)
            self._part_paths[part.name] = part_path
            xform = UsdGeom.Xform.Define(self.stage, part_path)
            _set_world_transform(xform, transforms[part.name])
            xform.GetPrim().SetCustomDataByKey("usdcraft:partName", part.name)
            body_model = _body_model(part)
            xform.GetPrim().SetCustomDataByKey("usdcraft:bodyModel", body_model.value)
            xform.GetPrim().SetCustomDataByKey("usdcraft:bodyRealization", part.body_realization)
            if part.volume_deformable is not None:
                visual = next(item for item in part.visuals if item.collidable)
                prims = self._author_mesh_geometry(
                    cast(Mesh, visual.geometry),
                    part_path.AppendChild("Visual"),
                    material=self._resolve_visual_material(visual.material),
                    single_mesh=True,
                )
                # The visual's local offset belongs in the mesh points, as for a surface.
                mesh = UsdGeom.Mesh(prims[0])
                points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
                origin = _origin_matrix(visual.origin)
                points = points @ origin[:3, :3].T + origin[:3, 3]
                mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
                _author_mesh_extent(mesh, points)
                diagnostics = author_volume(xform.GetPrim(), prims[0], part.volume_deformable)
                self._volumes[part.name] = (prims[0].GetPath(), diagnostics)
                self._volume_decorations[part.name] = self._author_decorations(part, part_path)
                continue
            if part.surface_deformable is not None:
                visual = next(item for item in part.visuals if item.collidable)
                shell = part.surface_deformable.display_shell
                # __post_init__ turns True into SurfaceShell() and False into None.
                assert shell is None or isinstance(shell, SurfaceShell)
                display_material = self._resolve_visual_material(visual.material)
                # With a display shell or decorations the simulation surface is a child of the
                # Part (hidden behind a shell), so PhysX skins the other meshes under the Part.
                nested = shell is not None or any(not item.collidable for item in part.visuals)
                prims = self._author_mesh_geometry(
                    cast(Mesh, visual.geometry),
                    part_path.AppendChild("simulation") if nested else part_path,
                    material=display_material,
                    single_mesh=True,
                    author_visual_materials=not shell,
                )
                # Preserve the Part frame used by interactions: the visual's local offset
                # belongs in this shared mesh's points, not on the Part root transform.
                mesh = UsdGeom.Mesh(prims[0])
                points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
                origin = _origin_matrix(visual.origin)
                points = points @ origin[:3, :3].T + origin[:3, 3]
                wrinkles = part.surface_deformable.rest_wrinkles
                if wrinkles is not None:
                    self._surface_authored_points[part.name] = points
                    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
                    points = wrinkle_surface_points(points, faces, wrinkles)
                mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
                _author_mesh_extent(mesh, points)
                author_surface(xform.GetPrim(), prims[0], part.surface_deformable)
                if part.surface_deformable.initial_folds:
                    # The rest shape stays flat; the simulation starts from the folded points.
                    rest_points = points
                    points = fold_surface_points(points, part.surface_deformable.initial_folds)
                    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
                    _author_mesh_extent(mesh, points)
                else:
                    rest_points = points
                if nested:
                    for key in ("usdcraft:partName", "usdcraft:bodyModel"):
                        prims[0].SetCustomDataByKey(key, xform.GetPrim().GetCustomDataByKey(key))
                if shell:
                    author_surface_shell(
                        self.stage,
                        prims[0],
                        part_path.AppendChild("Visuals").AppendChild(
                            Tf.MakeValidIdentifier(visual.name or "shell")
                        ),
                        thickness=part.surface_deformable.thickness,
                        shell=shell,
                        rest_points=rest_points,
                        material=display_material,
                    )
                if nested and shell is None:
                    author_bind_pose(prims[0], rest_points)
                faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
                for path in self._author_decorations(part, part_path):
                    author_surface_decoration(
                        self.stage.GetPrimAtPath(path),
                        authored_points=self._surface_authored_points.get(part.name, rest_points),
                        rest_points=rest_points,
                        points=points,
                        faces=faces,
                    )
                self._surface_paths[part.name] = prims[0].GetPath()
                continue
            if body_model != BodyModel.RIGID:
                self.backend_notes.add("non_rigid_body", part.name, body_model.value)
            rigid = part.rigid_body
            should_be_rigid = part.rigid_in_simulation and (
                part.name in dynamic_names or part.inertial is not None or rigid is not None
            )
            if should_be_rigid and (rigid is None or rigid.enabled):
                rigid_api = UsdPhysics.RigidBodyAPI.Apply(xform.GetPrim())
                is_kinematic_root = (
                    part.name in root_names
                    and _base_mode(self.model.base_mode) == BaseMode.KINEMATIC
                )
                rigid_api.CreateKinematicEnabledAttr(
                    bool(is_kinematic_root or (rigid is not None and rigid.kinematic))
                )
                if part.inertial is not None:
                    self._author_mass(xform.GetPrim(), part)

            visuals_scope = UsdGeom.Scope.Define(self.stage, part_path.AppendChild("Visuals"))
            collisions_scope = UsdGeom.Scope.Define(self.stage, part_path.AppendChild("Collisions"))
            visual_names = _NameScope()
            authored_visuals: dict[bytes, Sdf.Path] = {}
            for index, visual in enumerate(part.visuals):
                visual_path = visuals_scope.GetPath().AppendChild(
                    visual_names.make(visual.name, fallback=f"visual_{index:03d}")
                )
                self._author_visual(visual, visual_path)
                kept = authored_visuals.setdefault(
                    _visual_content_key(self.stage.GetPrimAtPath(visual_path)), visual_path
                )
                if kept != visual_path:
                    # The same geometry at the same place as an earlier visual of the Part only
                    # z-fights (SimReady VG.008): its name resolves to the earlier one.
                    self.stage.RemovePrim(visual_path)
                if visual.name:
                    named = self._visual_paths.setdefault((part.name, visual.name), [])
                    if kept not in named:
                        named.append(kept)
                if not visual.collidable and kept == visual_path:
                    self._rigid_decoration_paths.append(
                        (part.name, visual.name or visual_path.name, visual_path)
                    )
            collision_names = _NameScope()
            relief = (
                self._surface_relief(part)
                if part.rigid_in_simulation and not self._needs_sdf(part.name)
                else {}
            )
            part_shape_count = 0
            for index, collision in enumerate(part.collisions):
                runtime_collision = part.rigid_in_simulation
                dropped = relief.get(index, frozenset())
                if None in dropped:
                    continue
                collision_path = collisions_scope.GetPath().AppendChild(
                    collision_names.make(collision.name, fallback=f"collision_{index:03d}")
                )
                authored_shape_count = self._author_collision(
                    collision,
                    part,
                    collision_path,
                    runtime_collision=runtime_collision,
                    drop_components=cast(frozenset[tuple[int, int]], dropped),
                )
                part_shape_count += authored_shape_count
                if collision.name:
                    self._collision_paths.setdefault((part.name, collision.name), []).append(
                        collision_path
                    )
                if runtime_collision:
                    self._rigid_runtime_collision_shape_count += authored_shape_count
                else:
                    self._deformable_rest_shape_collision_count += authored_shape_count
            relief_count = sum(len(keys) for keys in relief.values())
            if relief_count:
                self.warnings.append(
                    f"Part {part.name!r}: {relief_count} surface-relief component(s) of at most "
                    f"{_RELIEF_MAX_EXTENT_M * 1000:g} mm resting on a larger collider of the Part "
                    "are exported visual-only; author such relief with collidable=False."
                )
            if part.rigid_in_simulation and part_shape_count > _PART_COLLIDER_BUDGET:
                self.warnings.append(
                    f"Part {part.name!r} exports {part_shape_count} colliders (budget "
                    f"{_PART_COLLIDER_BUDGET}); simulator scene setup slows with each one. Merge "
                    "small physical features into the body mesh or mark appearance-only "
                    "geometry collidable=False."
                )

    def _surface_relief(self, part: Part) -> dict[int, frozenset[tuple[int, int] | None]]:
        """Collision components of ``part`` that are only surface relief, by collision index.

        A key ``None`` drops a whole primitive collision; ``(node, component)`` drops one
        connected component of a mesh collision, in the order ``_author_mesh_geometry`` splits it.
        """

        pieces: list[tuple[tuple[int, tuple[int, int] | None], trimesh.Trimesh]] = []
        for index, collision in enumerate(part.collisions):
            origin = _origin_matrix(collision.origin)
            geometry = collision.geometry
            if isinstance(geometry, Mesh):
                scale = np.diag([*(geometry.scale or (1.0, 1.0, 1.0)), 1.0])
                for node, (_name, tri) in enumerate(self._mesh_nodes(geometry)[1]):
                    for component_index, component in enumerate(
                        _split_collision_components(tri, label="", warnings=[])
                    ):
                        piece = component.copy()
                        piece.apply_transform(origin @ scale)
                        pieces.append(((index, (node, component_index)), piece))
            elif isinstance(geometry, Box):
                pieces.append(
                    ((index, None), trimesh.creation.box(extents=geometry.size, transform=origin))
                )
            elif isinstance(geometry, Cylinder):
                pieces.append(
                    (
                        (index, None),
                        trimesh.creation.cylinder(
                            radius=geometry.radius, height=geometry.length, transform=origin
                        ),
                    )
                )
            elif isinstance(geometry, Sphere):
                sphere = trimesh.creation.icosphere(subdivisions=1, radius=geometry.radius)
                pieces.append(((index, None), sphere.apply_transform(origin)))
        relief: dict[int, set[tuple[int, int] | None]] = {}
        for index, key in _surface_relief_keys(pieces):
            relief.setdefault(index, set()).add(key)
        return {index: frozenset(keys) for index, keys in relief.items()}

    def _define_interactions(self) -> None:
        """Record declared interactions, latches, symmetry and categories on the asset root."""

        root = self.stage.GetPrimAtPath(self.root_path)
        symmetry = getattr(self.model, "symmetry", None)
        if symmetry is not None:
            root.SetCustomDataByKey(
                "usdcraft:symmetry", json.dumps(symmetry.to_payload(), sort_keys=True)
            )
        categories = list(getattr(self.model, "categories", ()) or ())
        if categories:
            root.SetCustomDataByKey(
                "usdcraft:categories", json.dumps([category.value for category in categories])
            )
        latches = list(getattr(self.model, "latches", ()) or ())
        if latches:
            latch_payload = []
            for latch in latches:
                entry = latch.to_payload()
                for key, joint_name in (
                    ("joint_prim", latch.joint),
                    ("release_joint_prim", latch.release_joint),
                ):
                    path = self._joint_paths.get(joint_name)
                    entry[key] = path.pathString if path is not None else None
                latch_payload.append(entry)
            self.stage.GetPrimAtPath(self.root_path).SetCustomDataByKey(
                "usdcraft:latches", json.dumps(latch_payload, sort_keys=True)
            )
        interactions = list(getattr(self.model, "interactions", ()) or ())
        if not interactions:
            return
        payload = []
        for interaction in interactions:
            entry = interaction.to_payload()
            part_path = self._part_paths.get(interaction.part)
            entry["part_prim"] = part_path.pathString if part_path is not None else None
            joint_path = self._joint_paths.get(interaction.joint) if interaction.joint else None
            entry["joint_prim"] = joint_path.pathString if joint_path is not None else None
            payload.append(entry)
        self.stage.GetPrimAtPath(self.root_path).SetCustomDataByKey(
            "usdcraft:interactions", json.dumps(payload, sort_keys=True)
        )
        self.warnings.extend(self._pick_warnings(interactions))

    def _pick_warnings(self, interactions: list[Any]) -> list[str]:
        """Where a declared ``pick`` would not lift the asset as declared: its point lies off its
        part (a simulation test grips the part there), or it takes a dynamic surface that carries
        far more than its own mass; and where a ``hang`` point lies off its part (the test hangs
        the asset on a bar there)."""

        picks = [item for item in interactions if item.kind.value == "pick"]
        hangs = [item for item in interactions if item.kind.value == "hang"]
        if not picks and not hangs:
            return []
        cache = UsdGeom.XformCache()
        masses = {
            prim.GetPath(): float(value)
            for prim in Usd.PrimRange(self.stage.GetPrimAtPath(self.root_path))
            for name in ("physics:mass", "omniphysics:mass")
            if prim.HasAttribute(name) and (value := prim.GetAttribute(name).Get())
        }
        total = sum(masses.values())
        warnings = []
        for pick in picks:
            part_path = self._part_paths.get(pick.part)
            if part_path is None:
                continue
            gap = _part_surface_gap(self.stage.GetPrimAtPath(part_path), cache, pick.point)
            if gap is not None and gap > PICK_SURFACE_GAP_M:
                warnings.append(
                    f"Pick {pick.name!r} point is {1000 * gap:.0f} mm from the surface of part "
                    f"{pick.part!r}; put it on the surface a hand takes (a handle bar's axis, "
                    "a wall, a corner), in the part frame."
                )
            own = sum(m for path, m in masses.items() if path.HasPrefix(part_path))
            if pick.part in self._surface_paths and own > 0 and total / own > PICK_SURFACE_LOAD:
                warnings.append(
                    f"Pick {pick.name!r} lifts the {total:.3g} kg asset by dynamic surface "
                    f"{pick.part!r} of {own:.3g} kg ({total / own:.0f} times its mass), which "
                    "tears or stretches under it; pick it by a rigid Part or by the heavy body."
                )
        for hang in hangs:
            part_path = self._part_paths.get(hang.part)
            if part_path is None:
                continue
            gap = _part_surface_gap(self.stage.GetPrimAtPath(part_path), cache, hang.point)
            if gap is not None and gap > HANG_SURFACE_GAP_M:
                warnings.append(
                    f"Hang {hang.name!r} point is {1000 * gap:.0f} mm from the surface of part "
                    f"{hang.part!r}; put it where the part rests on a hook or rail (a hook's "
                    "inside, a loop, a garment's collar), in the part frame."
                )
        return warnings

    def _define_features(self) -> None:
        """Mark each declared feature on its meshes and record the features on the asset root.

        A feature of whole visuals names their visual and derived collision prims. A feature with
        regions adds a face GeomSubset (family ``usdcraft_feature``) to every mesh under them that
        has faces whose centers lie inside a region, and names a primitive collider whose center
        does. Collisions derived from a visual share its name and follow it. On a dynamic surface
        the one mesh is visual, collider and simulation mesh at once. A cable feature names the
        visuals and colliders of every segment its span overlaps, each with its segment prim.
        """

        features = list(getattr(self.model, "features", ()) or ())
        if not features:
            return
        cache = UsdGeom.XformCache()
        payload = []
        for feature in features:
            entry = feature.to_payload()
            part_path = self._part_paths.get(feature.part)
            entry["part_prim"] = part_path.pathString if part_path is not None else None
            prims: list[dict[str, object]] = []
            if feature.member is not None:
                prims = self._cable_feature_prims(feature, cache)
            elif (feature.part in self._volumes or feature.part in self._surface_paths) and any(
                (feature.part, name) in self._visual_paths for name in feature.visuals
            ):
                # A feature of a deformable's decorations marks those deforming meshes.
                part_prim = self.stage.GetPrimAtPath(part_path)
                subset_name = Tf.MakeValidIdentifier(feature.name) or "feature"
                for name in feature.visuals:
                    for element_path in self._visual_paths.get((feature.part, name), []):
                        for prim in Usd.PrimRange(self.stage.GetPrimAtPath(element_path)):
                            record = _feature_prim(
                                prim, part_prim, cache, feature.regions, subset_name
                            )
                            if record is not None:
                                prims.append({"role": "visual", **record})
            elif feature.part in self._surface_paths or feature.part in self._volumes:
                surface = self.stage.GetPrimAtPath(
                    self._surface_paths[feature.part]
                    if feature.part in self._surface_paths
                    else self._volumes[feature.part][0]
                )
                record = _feature_prim(
                    surface,
                    self.stage.GetPrimAtPath(part_path),
                    cache,
                    feature.regions,
                    Tf.MakeValidIdentifier(feature.name) or "feature",
                    authored_points=self._surface_authored_points.get(feature.part),
                )
                if record is not None:
                    prims.append({"role": "visual", **record})
            elif part_path is not None:
                part_prim = self.stage.GetPrimAtPath(part_path)
                names = list(feature.visuals) or [
                    name for (part, name) in self._visual_paths if part == feature.part
                ]
                subset_name = Tf.MakeValidIdentifier(feature.name) or "feature"
                for role, table in (
                    ("visual", self._visual_paths),
                    ("collision", self._collision_paths),
                ):
                    for name in names:
                        for element_path in table.get((feature.part, name), []):
                            element = self.stage.GetPrimAtPath(element_path)
                            for prim in Usd.PrimRange(element):
                                record = _feature_prim(
                                    prim, part_prim, cache, feature.regions, subset_name
                                )
                                if record is not None:
                                    prims.append({"role": role, **record})
            if (part_path is not None or feature.member is not None) and not any(
                item["role"] == "visual" for item in prims
            ):
                self.warnings.append(
                    f"Feature {feature.name!r} selects no visual faces of part "
                    f"{feature.part!r}; check its visuals and regions."
                )
            entry["prims"] = prims
            payload.append(entry)
        self.stage.GetPrimAtPath(self.root_path).SetCustomDataByKey(
            "usdcraft:features", json.dumps(payload, sort_keys=True)
        )

    def _define_mounts(self) -> None:
        """Record the declared mounts on the asset root: the rigid parts a scene fixes in place
        so the object hangs as authored."""

        mounts = dict(getattr(self.model, "mounts", {}) or {})
        if not mounts:
            return
        payload = [
            {"part": name, "part_prim": self._part_paths[name].pathString, "reason": reason}
            for name, reason in sorted(mounts.items())
        ]
        self.stage.GetPrimAtPath(self.root_path).SetCustomDataByKey(
            "usdcraft:mounts", json.dumps(payload, sort_keys=True)
        )

    def liquid_samples(self) -> list[tuple[Any, np.ndarray, dict[str, Any]]]:
        """Sample each declared liquid into its container's cavity and record the liquids on the
        asset root as ``usdcraft:liquids`` (the particle prims are PhysX-only)."""

        sampled = []
        for liquid in getattr(self.model, "liquids", ()) or ():
            part_path = self._part_paths[liquid.container]
            vertices: list[np.ndarray] = []
            faces: list[np.ndarray] = []
            offset = 0
            for prim in Usd.PrimRange(self.stage.GetPrimAtPath(part_path)):
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                triangulated = _collider_triangles(prim)
                if triangulated is None:
                    continue
                points, triangles = triangulated
                vertices.append(points)
                faces.append(triangles + offset)
                offset += len(points)
            container_vertices = np.concatenate(vertices) if vertices else np.zeros((0, 3))
            container_faces = np.concatenate(faces) if faces else np.zeros((0, 3), np.int64)
            positions, info = sample_cavity(container_vertices, container_faces, liquid)
            dry = []
            for joint in self._deformable_attachments:
                deformable, other = self._attachment_ends(joint)
                if other != liquid.container or deformable not in self._volumes:
                    continue
                mesh = self.stage.GetPrimAtPath(self._volumes[deformable][0])
                if outside_cavity(container_vertices, container_faces, _world_points(mesh)):
                    dry.append(self._part_paths[deformable].pathString)
            if dry:
                info["dry_deformable_prims"] = sorted(set(dry))
            info["container_prim"] = part_path.pathString
            info["particles_prim"] = particles_path(self.root_path, liquid.name).pathString
            info["particle_system_prim"] = system_path(self.root_path, liquid.liquid).pathString
            sampled.append((liquid, positions, info))
        if sampled:
            self.stage.GetPrimAtPath(self.root_path).SetCustomDataByKey(
                "usdcraft:liquids", json.dumps([info for _, _, info in sampled], sort_keys=True)
            )
        return sampled

    def _cable_feature_prims(
        self, feature: Any, cache: UsdGeom.XformCache
    ) -> list[dict[str, object]]:
        from .cable import cable_segments

        start, end = feature.span
        prims: list[dict[str, object]] = []
        for part, lower, upper in cable_segments(self.model, feature.member):
            if upper <= start or lower >= end:
                continue
            part_path = self._part_paths[part.name]
            part_prim = self.stage.GetPrimAtPath(part_path)
            for role, table in (
                ("visual", self._visual_paths),
                ("collision", self._collision_paths),
            ):
                for visual in part.visuals:
                    if visual.name is None:
                        continue
                    for element_path in table.get((part.name, visual.name), []):
                        for prim in Usd.PrimRange(self.stage.GetPrimAtPath(element_path)):
                            record = _feature_prim(prim, part_prim, cache, (), "feature")
                            if record is not None:
                                prims.append(
                                    {"role": role, **record, "part_prim": part_path.pathString}
                                )
        return prims

    def _define_flexibles(self) -> None:
        """Record each dynamic flexible member on the asset root as ``usdcraft:flexibles``.

        A cable lists its start Part, its segment bodies and bending joints in order with their
        lengths and its physical properties; a dynamic surface lists its simulation mesh. Training
        annotations address holds and features on them through this declaration.
        """

        from .cable import cable_segments

        payload: list[dict[str, object]] = []
        members = sorted(
            {
                str(part.meta["usdcraft:flexibleMember"])
                for part in self.model.parts
                if isinstance(part.meta.get("usdcraft:cable"), dict)
            }
        )
        for name in members:
            segments = cable_segments(self.model, name)
            segment_names = [part.name for part, _, _ in segments]
            joints = {joint.child: joint for joint in self.model.articulations}
            first = joints.get(segment_names[0])
            start = self._part_paths.get(first.parent) if first is not None else None
            # A rod's last joint carries its end fitting.
            end_joint = next(
                (
                    joint
                    for joint in self.model.articulations
                    if joint.parent == segment_names[-1]
                    and joint.meta.get("usdcraft:flexibleMember") == name
                ),
                None,
            )
            representation = str(
                segments[0][0].meta.get(
                    "usdcraft:simulationRepresentation", "articulated_rigid_segments"
                )
            )
            rod_fields: dict[str, object] = {}
            if end_joint is not None:
                rod_fields["end_prim"] = self._part_paths[end_joint.child].pathString
            closure_path = self._rod_closure_paths.get(name)
            if closure_path is not None:
                # A closed rod returns into its start Part, an anchored one enters a Part of the
                # tree, through the loop-closing joint.
                closure = cast(dict[str, Any], segments[-1][0].meta["usdcraft:rodClosure"])
                end_path = self._part_paths[str(closure["part"])]
                rod_fields["end_prim"] = end_path.pathString
                if start is not None and end_path == start:
                    rod_fields["closed"] = True
            if segments[0][0].meta.get("usdcraft:rod") and not segments[0][0].meta.get(
                "usdcraft:rodLinks"
            ):
                # Chain links are rigid and follow their segments; only a tube needs a skin.
                fittings = (
                    first.parent if first is not None else None,
                    end_joint.child if end_joint is not None else None,
                )
                rod_fields["skin_prim"] = self._define_rod_skin(
                    name, segments, fittings, closed=closure_path is not None
                )
            payload.append(
                {
                    "name": name,
                    "type": "cable",
                    "representation": representation,
                    "start_prim": start.pathString if start is not None else None,
                    **rod_fields,
                    "segment_prims": [self._part_paths[n].pathString for n in segment_names],
                    "joint_prims": [
                        self._joint_paths[joints[n].name].pathString
                        for n in segment_names
                        if n in joints and joints[n].name in self._joint_paths
                    ]
                    + (
                        [self._joint_paths[end_joint.name].pathString]
                        if end_joint is not None and end_joint.name in self._joint_paths
                        else []
                    )
                    + ([closure_path.pathString] if closure_path is not None else []),
                    "segment_lengths_m": [upper - lower for _, lower, upper in segments],
                    "properties": dict(cast(dict[str, Any], segments[0][0].meta["usdcraft:cable"])),
                }
            )
        for part in self.model.parts:
            props = part.surface_deformable
            if props is None or part.name not in self._surface_paths:
                continue
            payload.append(
                {
                    "name": part.name,
                    "type": "surface",
                    "representation": "surface_deformable",
                    "prim": self._surface_paths[part.name].pathString,
                    "properties": {
                        "thickness_m": props.thickness,
                        "density_kg_m3": props.density,
                        "area_density_kg_m2": props.area_density,
                        "provenance": props.provenance,
                    },
                }
            )
        for part in self.model.parts:
            volume = part.volume_deformable
            if volume is None or part.name not in self._volumes:
                continue
            render_path, _ = self._volumes[part.name]
            payload.append(
                {
                    "name": part.name,
                    "type": "volume",
                    "representation": "volume_deformable",
                    "prim": self._part_paths[part.name].pathString,
                    "render_prim": render_path.pathString,
                    "simulation": "PhysX auto volume deformable cooked from render_prim at load",
                    "properties": {
                        "mass_kg": volume.mass,
                        "youngs_modulus_pa": volume.youngs_modulus,
                        "poissons_ratio": volume.poissons_ratio,
                        "provenance": volume.provenance,
                        **(
                            {"inflation": volume.inflation.describe()}
                            if volume.inflation is not None
                            else {}
                        ),
                    },
                }
            )
        if payload:
            self.stage.GetPrimAtPath(self.root_path).SetCustomDataByKey(
                "usdcraft:flexibles", json.dumps(payload, sort_keys=True)
            )

    def _define_rod_skin(
        self,
        name: str,
        segments: list[tuple[Part, float, float]],
        fittings: tuple[str | None, str | None],
        *,
        closed: bool = False,
    ) -> str:
        """Author the rod's smooth tube as a mesh skinned to its fittings and segments.

        ``/Asset/Skins/<rod>`` is a UsdSkel root whose skeleton has one joint per body, in order
        start fitting, segments, end fitting; ``usdcraft:skinBodies`` targets those bodies. Its
        animation holds the rest pose. It is invisible: a runtime that writes the body poses to
        the animation each frame shows it and hides the
        segment visuals that ``usdcraft:skinReplaces`` targets, which otherwise render the rod.
        """
        start, end = fittings
        bodies = ([start] if start else []) + [part.name for part, _, _ in segments]
        bodies += [end] if end else []
        offset = 1 if start else 0
        transforms = [self._world_transforms[body] for body in bodies]
        seg_tf = transforms[offset : offset + len(segments)]
        nodes = [tf[:3, 3] for tf in seg_tf]
        nodes.append(seg_tf[-1][:3, 3] + seg_tf[-1][:3, 2] * (segments[-1][2] - segments[-1][1]))
        directions = np.stack([tf[:3, 2] for tf in seg_tf])
        info = cast(dict[str, Any], segments[0][0].meta["usdcraft:cable"])
        radius = float(info["radius_m"])
        points: list[np.ndarray] = []
        normals: list[np.ndarray] = []
        indices: list[int] = []
        weights: list[float] = []
        tube = rod_tube_rings(np.stack(nodes), directions)
        for index, rings in enumerate(tube):
            # Each segment's last ring is the next segment's first.
            for s, centre, tangent, normal in rings if index == len(tube) - 1 else rings[:-1]:
                own = offset + index
                # Blend linearly into the neighbouring body towards each joint, half at the joint.
                other = own - 1 if s < 0.5 else own + 1
                share = abs(0.5 - s) if 0 <= other < len(bodies) else 0.0
                ring = ring_points(centre, tangent, normal, radius)
                points.extend(ring)
                normals.extend((ring - centre) / radius)
                indices.extend([own, other if share else own] * TUBE_SIDES)
                weights.extend([1.0 - share, share] * TUBE_SIDES)
        faces: list[tuple[int, ...]] = list(tube_faces(len(points) // TUBE_SIDES))
        # Caps like the segment pieces': at the start, and at a free end; each on its own rim.
        caps = [(tube[0][0], -1.0, offset)]
        # A closed rod's tip ends inside its start Part, like a rod entering an end fitting.
        if not end and not closed:
            caps.append((tube[-1][-1], 1.0, offset + len(segments) - 1))
        for (_, centre, tangent, normal), sign, own in caps:
            apex = len(points)
            points.append(centre)
            points.extend(ring_points(centre, tangent, normal, radius))
            normals.extend([sign * tangent] * (TUBE_SIDES + 1))
            indices.extend([own, own] * (TUBE_SIDES + 1))
            weights.extend([1.0, 0.0] * (TUBE_SIDES + 1))
            for side in range(TUBE_SIDES):
                a, b = apex + 1 + side, apex + 1 + (side + 1) % TUBE_SIDES
                faces.append((apex, b, a) if sign < 0 else (apex, a, b))
        skins = UsdGeom.Scope.Define(self.stage, self.root_path.AppendChild("Skins")).GetPath()
        prim_name = Tf.MakeValidIdentifier(name) or "Rod"
        if self.stage.GetPrimAtPath(skins.AppendChild(prim_name)):
            raise ValidationError(f"Rods {name!r} and another rod share the skin prim {prim_name}")
        root = UsdSkel.Root.Define(self.stage, skins.AppendChild(prim_name))
        root.MakeInvisible()
        root.GetPrim().SetCustomDataByKey("usdcraft:rodSkin", name)
        root.GetPrim().CreateRelationship("usdcraft:skinBodies", custom=True).SetTargets(
            [self._part_paths[body] for body in bodies]
        )
        root.GetPrim().CreateRelationship("usdcraft:skinReplaces", custom=True).SetTargets(
            [self._part_paths[part.name].AppendChild("Visuals") for part, _, _ in segments]
        )
        joint_tokens = [self._part_paths[body].name for body in bodies]
        rest = Vt.Matrix4dArray([Gf.Matrix4d(*tf.T.reshape(-1).tolist()) for tf in transforms])
        skeleton = UsdSkel.Skeleton.Define(self.stage, root.GetPath().AppendChild("Skeleton"))
        skeleton.CreateJointsAttr(joint_tokens)
        skeleton.CreateBindTransformsAttr(rest)
        skeleton.CreateRestTransformsAttr(rest)
        animation = UsdSkel.Animation.Define(self.stage, root.GetPath().AppendChild("Animation"))
        animation.CreateJointsAttr(joint_tokens)
        animation.CreateTranslationsAttr(
            Vt.Vec3fArray([Gf.Vec3f(*(float(v) for v in tf[:3, 3])) for tf in transforms])
        )
        animation.CreateRotationsAttr(
            Vt.QuatfArray([Gf.Quatf(matrix.ExtractRotationQuat()) for matrix in rest])
        )
        animation.CreateScalesAttr(Vt.Vec3hArray([Gf.Vec3h(1.0, 1.0, 1.0)] * len(bodies)))
        UsdSkel.BindingAPI.Apply(skeleton.GetPrim()).CreateAnimationSourceRel().SetTargets(
            [animation.GetPath()]
        )
        mesh = UsdGeom.Mesh.Define(self.stage, root.GetPath().AppendChild("Tube"))
        vertices = np.asarray(points, dtype=float)
        mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*(float(v) for v in p)) for p in vertices]))
        mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
        mesh.CreateFaceVertexIndicesAttr([int(v) for face in faces for v in face])
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*(float(v) for v in n)) for n in normals]))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        _author_mesh_extent(mesh, vertices)
        binding = UsdSkel.BindingAPI.Apply(mesh.GetPrim())
        binding.CreateSkeletonRel().SetTargets([skeleton.GetPath()])
        binding.CreateJointIndicesPrimvar(False, 2).Set(Vt.IntArray(indices))
        binding.CreateJointWeightsPrimvar(False, 2).Set(Vt.FloatArray(weights))
        binding.CreateGeomBindTransformAttr(Gf.Matrix4d(1.0))
        body = next(
            (v for v in segments[0][0].visuals if v.name == f"{segments[0][0].name}_body"), None
        )
        material = self._resolve_visual_material(body.material) if body is not None else None
        if material is not None:
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        return root.GetPath().pathString

    def _author_mass(self, prim: Usd.Prim, part: Part) -> None:
        inertial = part.inertial
        if inertial is None:
            return
        tensor = np.array(
            [
                [inertial.inertia.ixx, inertial.inertia.ixy, inertial.inertia.ixz],
                [inertial.inertia.ixy, inertial.inertia.iyy, inertial.inertia.iyz],
                [inertial.inertia.ixz, inertial.inertia.iyz, inertial.inertia.izz],
            ],
            dtype=float,
        )
        eigenvalues = np.linalg.eigvalsh(tensor)
        if not np.all(np.isfinite(eigenvalues)) or np.min(eigenvalues) <= 0.0:
            raise ValidationError(f"Part {part.name!r} inertia tensor must be positive definite")
        api = UsdPhysics.MassAPI.Apply(prim)
        # Keep the SDK/URDF inertia proxy, but let USD runtimes derive the center of mass and
        # principal inertia frame from the final authored collision shapes. Coarse generation
        # proxies are sufficient for mass estimation but can destabilize PhysX when forced into
        # the runtime mass frame.
        api.CreateMassAttr(float(inertial.mass))

    def _author_decorations(self, part: Part, part_path: Sdf.Path) -> list[Sdf.Path]:
        """Author a dynamic surface's or volume's collidable=False visuals as Meshes PhysX skins
        onto its body.

        Each lies under ``Decorations`` with its visual offset baked into its points and no static
        normals, because its points follow the simulation once PhysX binds it in its rest pose.
        """

        decorations = [visual for visual in part.visuals if not visual.collidable]
        if not decorations:
            return []
        scope = UsdGeom.Scope.Define(self.stage, part_path.AppendChild("Decorations")).GetPath()
        names = _NameScope()
        paths: list[Sdf.Path] = []
        for index, visual in enumerate(decorations):
            path = scope.AppendChild(names.make(visual.name, fallback=f"decoration_{index:03d}"))
            prims = self._author_mesh_geometry(
                cast(Mesh, visual.geometry),
                path,
                material=self._resolve_visual_material(visual.material),
                deforming=True,
            )
            origin = _origin_matrix(visual.origin)
            for prim in prims:
                mesh = UsdGeom.Mesh(prim)
                points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
                points = points @ origin[:3, :3].T + origin[:3, 3]
                mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
                _author_mesh_extent(mesh, points)
                paths.append(prim.GetPath())
            if visual.name:
                self._visual_paths.setdefault((part.name, visual.name), []).append(path)
        return paths

    def _author_visual(self, visual: Visual, path: Sdf.Path) -> None:
        element = UsdGeom.Xform.Define(self.stage, path)
        _set_origin(element, visual.origin)
        material = self._resolve_visual_material(visual.material)
        prims = self._author_geometry(
            visual.geometry,
            path.AppendChild("Geom"),
            material=material,
            collision=False,
        )
        # A mesh file without materials still needs a binding (SimReady VM.MAT.001).
        for prim in prims:
            if not UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterial():
                if self._default_visual_material is None:
                    self._default_visual_material = self._resolve_visual_material(
                        Material(name="DefaultMaterial")
                    )
                _bind_material(prim, self._default_visual_material)

    def _author_collision(
        self,
        collision: Collision,
        part: Part,
        path: Sdf.Path,
        *,
        runtime_collision: bool,
        drop_components: frozenset[tuple[int, int]] = frozenset(),
    ) -> int:
        element = UsdGeom.Xform.Define(self.stage, path)
        _set_origin(element, collision.origin)
        element.MakeInvisible()
        body_model = _body_model(part)
        if not runtime_collision:
            element.GetPrim().SetCustomDataByKey("usdcraft:collisionRole", "deformable_contact")
            element.GetPrim().SetCustomDataByKey("usdcraft:collisionRealization", "rest_shape")
            element.GetPrim().SetCustomDataByKey("usdcraft:bodyModel", body_model.value)
            element.GetPrim().SetCustomDataByKey("usdcraft:runtimeCollisionEnabled", False)
        approximation = (
            collision.physics.approximation
            if collision.physics is not None
            else part.rigid_body.collision_approximation
            if part.rigid_body is not None
            else CollisionApproximation.CONVEX_DECOMPOSITION
        )
        material_name = (
            collision.physics.physics_material
            if collision.physics is not None and collision.physics.physics_material
            else part.rigid_body.physics_material
            if part.rigid_body is not None
            else None
        )
        material = self._physics_materials.get(material_name or "")
        if material_name and material is None:
            raise ValidationError(
                f"Part {part.name!r} references unknown physics material {material_name!r}"
            )
        resolved_approximation = CollisionApproximation(
            str(cast(CollisionApproximation, approximation).value)
        )
        prims = self._author_geometry(
            collision.geometry,
            path.AppendChild("Geom"),
            material=material,
            collision=True,
            author_physics_collision=runtime_collision,
            approximation=resolved_approximation,
            capsule=bool(part.meta.get("usdcraft:rod")),
            drop_components=drop_components,
        )
        if runtime_collision and resolved_approximation == CollisionApproximation.CONVEX_HULL:
            oblong = [prim for prim in prims if prim.IsA(UsdGeom.Mesh) and _oblong_hull(prim)]
            for prim in oblong:
                UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Set(
                    CollisionApproximation.CONVEX_DECOMPOSITION.value
                )
                self.warnings.append(
                    f"Part {part.name!r} collider {prim.GetPath().name!r} is too thin for a "
                    f"convexHull (thinnest over longest side under {OBLONG_HULL_MIN_SHARE}): "
                    "PhysX cannot build its GPU hull and the part would fall through the "
                    "table, so it is exported as convexDecomposition"
                )
            if oblong and not self._needs_sdf(part.name) and _body_model(part) == BodyModel.RIGID:
                self._decomposition_collider_paths.setdefault(part.name, []).extend(
                    prim.GetPath() for prim in oblong
                )
        if runtime_collision:
            meshes = [prim.GetPath() for prim in prims if prim.IsA(UsdGeom.Mesh)]
            self._cylinder_collider_paths.extend(
                prim.GetPath() for prim in prims if prim.IsA(UsdGeom.Cylinder)
            )
            if resolved_approximation == CollisionApproximation.CONVEX_DECOMPOSITION:
                # Convex pieces fill a cavity or slot and stop a nested cup or a plug at the
                # rim; PhysX follows the full triangle mesh through an SDF.
                if self._needs_sdf(part.name):
                    self._sdf_collider_paths.extend(meshes)
                elif _body_model(part) != BodyModel.RIGID:
                    self._welded_decomposition_collider_paths.extend(meshes)
                elif meshes:
                    self._decomposition_collider_paths.setdefault(part.name, []).extend(meshes)
        return len(prims)

    def _needs_sdf(self, part_name: str) -> bool:
        # Only receiving and inserted parts: a hung ring keeps its hole as convex pieces, and an
        # SDF on an articulation link in sustained contact gains energy. A liquid
        # container keeps convex pieces too: PhysX fluid particles pass through an SDF collider.
        if any(liquid.container == part_name for liquid in getattr(self.model, "liquids", ())):
            return False
        if not any(
            interaction.part == part_name and interaction.kind in DEPTH_KINDS
            for interaction in getattr(self.model, "interactions", ()) or ()
        ):
            return False
        # A rigid fitting FIXED to a dynamic volume keeps convex pieces: PhysX's auto attachment
        # to an SDF collider let go under load. A 15 kg sandbag's rigid handle, whose finger
        # passage made it a receiving part, pulled out of the volume and the bag stayed down
        # (0.004 of the hand's rise); with convex pieces the same handle lifted it 0.63
        # (Isaac Sim 6.0.1).
        if part_name in self._volume_fittings():
            return False
        # A clip or clamp holding a rod is in sustained contact with the rod's articulation
        # links, and an SDF there gains energy until the simulation diverges (a photo string
        # whose five clips grip a jute rod); such a part keeps convex pieces.
        if self._rod_contact_parts is None:
            self._rod_contact_parts = self._find_rod_contact_parts()
        return part_name not in self._rod_contact_parts

    def _volume_fittings(self) -> frozenset[str]:
        """Parts joined to a dynamic volume by a FIXED articulation or ``model.attach``."""
        parts = self._parts_by_name
        volumes = {
            name for name, part in parts.items() if _body_model(part) == BodyModel.VOLUME_DEFORMABLE
        }
        joints = [
            *(
                joint
                for joint in self.model.articulations
                if _joint_type(joint) == ArticulationType.FIXED.value
            ),
            *(getattr(self.model, "attachments", ()) or ()),
        ]
        return frozenset(
            other
            for joint in joints
            for end, other in ((joint.parent, joint.child), (joint.child, joint.parent))
            if end in volumes and other not in volumes
        )

    def _find_rod_contact_parts(self) -> frozenset[str]:
        """Receiving or inserted rigid parts whose rest colliders touch a rod they do not end.

        A rod's own fittings (the parts its segments are jointed to) are excluded: a plug at the
        end of a cable keeps its SDF for the socket it enters.
        """
        parts = self._parts_by_name
        rod_of = {
            name: str(part.meta.get("usdcraft:flexibleMember"))
            for name, part in parts.items()
            if part.meta.get("usdcraft:rod")
        }
        if not rod_of:
            return frozenset()
        fittings: dict[str, set[str]] = {}
        for joint in self.model.articulations:
            if _joint_type(joint) == ArticulationType.FLOATING:
                continue
            for segment, other in ((joint.parent, joint.child), (joint.child, joint.parent)):
                if segment in rod_of and rod_of.get(other) != rod_of[segment]:
                    fittings.setdefault(rod_of[segment], set()).add(other)
        for name, rod in rod_of.items():
            closure = parts[name].meta.get("usdcraft:rodClosure")
            if isinstance(closure, dict):
                fittings.setdefault(rod, set()).add(str(closure["part"]))
        candidates = {
            interaction.part
            for interaction in getattr(self.model, "interactions", ()) or ()
            if interaction.kind in DEPTH_KINDS
            and interaction.part in parts
            and interaction.part not in rod_of
            and parts[interaction.part].rigid_in_simulation
        }
        if not candidates:
            return frozenset()
        mesh_cache: dict[Any, object] = {}

        def entries(name: str) -> list[Any]:
            transform = tuple(tuple(float(v) for v in row) for row in self._world_transforms[name])
            try:
                return _compiled_part_collision_entries(
                    parts[name],
                    asset_root=self.asset_root,
                    mesh_cache=mesh_cache,
                    part_tf=cast(Any, transform),
                )
            except ValidationError:
                # A collider the contact query cannot read leaves the part as it was.
                return []

        segment_entries = {name: entries(name) for name in rod_of}
        touching: set[str] = set()
        for name in sorted(candidates):
            own = entries(name)
            if any(
                _aabb_gap(a.aabb, b.aabb) <= _ROD_REST_CONTACT_M
                and _collision_pair_metrics(a.collision_obj, b.collision_obj)[1]
                <= _ROD_REST_CONTACT_M
                for segment, rod in rod_of.items()
                if name not in fittings.get(rod, ())
                for b in segment_entries[segment]
                for a in own
            ):
                touching.add(name)
        return frozenset(touching)

    def _author_geometry(
        self,
        geometry: Geometry,
        path: Sdf.Path,
        *,
        material: UsdShade.Material | None,
        collision: bool,
        author_physics_collision: bool = False,
        approximation: CollisionApproximation = CollisionApproximation.CONVEX_DECOMPOSITION,
        capsule: bool = False,
        drop_components: frozenset[tuple[int, int]] = frozenset(),
    ) -> list[Usd.Prim]:
        prims: list[Usd.Prim]
        if isinstance(geometry, Box):
            if collision:
                shape = UsdGeom.Cube.Define(self.stage, path)
                shape.CreateSizeAttr(1.0)
                shape.AddScaleOp().Set(Gf.Vec3f(*(float(v) for v in geometry.size)))
                prims = [shape.GetPrim()]
            else:
                prims = [
                    self._author_trimesh(
                        _visual_primitive(trimesh.creation.box, {"extents": geometry.size}), path
                    ).GetPrim()
                ]
        elif isinstance(geometry, Cylinder):
            if collision and capsule:
                # A rod segment: sphere centres on its joints, so neighbours overlap only where
                # their joint already filters contact and a bend leaves no gap.
                rod_shape = UsdGeom.Capsule.Define(self.stage, path)
                rod_shape.CreateRadiusAttr(float(geometry.radius))
                rod_shape.CreateHeightAttr(float(geometry.length))
                rod_shape.CreateAxisAttr(UsdGeom.Tokens.z)
                prims = [rod_shape.GetPrim()]
            elif collision:
                shape = UsdGeom.Cylinder.Define(self.stage, path)
                shape.CreateRadiusAttr(float(geometry.radius))
                shape.CreateHeightAttr(float(geometry.length))
                shape.CreateAxisAttr(UsdGeom.Tokens.z)
                prims = [shape.GetPrim()]
            else:
                prims = [
                    self._author_trimesh(
                        _visual_primitive(
                            trimesh.creation.cylinder,
                            {"radius": geometry.radius, "height": geometry.length},
                            sections=64,
                        ),
                        path,
                    ).GetPrim()
                ]
        elif isinstance(geometry, Sphere):
            if collision:
                shape = UsdGeom.Sphere.Define(self.stage, path)
                shape.CreateRadiusAttr(float(geometry.radius))
                prims = [shape.GetPrim()]
            else:
                prims = [
                    self._author_trimesh(
                        _visual_primitive(
                            trimesh.creation.icosphere, {"radius": geometry.radius}, subdivisions=3
                        ),
                        path,
                    ).GetPrim()
                ]
        elif isinstance(geometry, Mesh):
            prims = self._author_mesh_geometry(
                geometry,
                path,
                material=material,
                split_connected_components=collision,
                author_visual_materials=not collision,
                drop_components=drop_components,
            )
        else:
            raise ValidationError(f"Unsupported USD geometry type: {type(geometry).__name__}")

        for prim in prims:
            if collision:
                if author_physics_collision:
                    UsdPhysics.CollisionAPI.Apply(prim)
                    if prim.IsA(UsdGeom.Mesh):
                        mesh_api = UsdPhysics.MeshCollisionAPI.Apply(prim)
                        mesh_api.CreateApproximationAttr(approximation.value)
                UsdGeom.Imageable(prim).CreatePurposeAttr(UsdGeom.Tokens.guide)
                UsdGeom.Imageable(prim).MakeInvisible()
                if material is not None:
                    _bind_material(prim, material, purpose="physics")
            elif material is not None:
                _bind_material(prim, material)
        return prims

    def _author_trimesh(self, mesh: trimesh.Trimesh, path: Sdf.Path) -> UsdGeom.Mesh:
        vertices = np.asarray(mesh.vertices, dtype=float)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        usd_mesh = UsdGeom.Mesh.Define(self.stage, path)
        usd_mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        usd_mesh.CreatePointsAttr(
            [Gf.Vec3f(*(float(value) for value in vertex)) for vertex in vertices]
        )
        usd_mesh.CreateFaceVertexCountsAttr([int(len(face)) for face in faces])
        usd_mesh.CreateFaceVertexIndicesAttr([int(value) for value in faces.reshape(-1)])
        _author_mesh_extent(usd_mesh, vertices)
        self._author_mesh_normals(usd_mesh, vertices, faces, label=path.name)
        return usd_mesh

    def _author_mesh_normals(
        self,
        usd_mesh: UsdGeom.Mesh,
        vertices: np.ndarray,
        faces: np.ndarray,
        *,
        label: str,
        normal_crease_deg: float | None = None,
    ) -> None:
        try:
            crease = (
                _NORMAL_CREASE_ANGLE_DEGREES
                if normal_crease_deg is None
                else float(normal_crease_deg)
            )
            key = _mesh_content_key(vertices, faces, crease)
            normals = self._normals_by_content.get(key)
            if normals is None:
                normals = Vt.Vec3fArray(
                    [
                        Gf.Vec3f(*(float(value) for value in normal))
                        for normal in _crease_aware_face_varying_normals(
                            vertices,
                            faces,
                            crease_angle_degrees=crease,
                        )
                    ]
                )
                self._normals_by_content[key] = normals
            usd_mesh.CreateNormalsAttr(normals)
            usd_mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        except Exception as exc:
            self.warnings.append(
                f"Mesh {label!r} shipped without corner normals (normal computation failed: {exc})"
            )

    def _author_mesh_geometry(
        self,
        geometry: Mesh,
        path: Sdf.Path,
        *,
        material: UsdShade.Material | None,
        split_connected_components: bool = False,
        author_visual_materials: bool = True,
        single_mesh: bool = False,
        drop_components: frozenset[tuple[int, int]] = frozenset(),
        deforming: bool = False,
    ) -> list[Usd.Prim]:
        source, nodes = self._mesh_nodes(geometry)
        if single_mesh and len(nodes) != 1:
            raise ValidationError("Dynamic surface requires exactly one mesh primitive")
        if not single_mesh:
            UsdGeom.Xform.Define(self.stage, path)
        prims: list[Usd.Prim] = []
        names = _NameScope()
        scale = np.array(geometry.scale or (1.0, 1.0, 1.0), dtype=float)
        for index, (geometry_name, tri) in enumerate(nodes):
            # MeshCollisionAPI applies its approximation per authored Mesh prim.
            # Keep topologically disconnected islands separate so an explicit
            # convexHull can never bridge the usable gaps between components.
            components = (
                _split_collision_components(
                    tri, label=cast(str, geometry_name), warnings=self.warnings
                )
                if split_connected_components
                else [tri]
            )
            if not components:
                raise ValidationError(
                    f"Mesh contains no connected geometry for USD export: {source}"
                )
            for component_index, component in enumerate(components):
                if (index, component_index) in drop_components:
                    continue
                vertices = np.asarray(component.vertices, dtype=float) * scale
                faces = np.asarray(component.faces, dtype=np.int64)
                uv = getattr(component.visual, "uv", None)
                if uv is not None and len(uv) != len(vertices):
                    uv = None
                uv_interpolation = UsdGeom.Tokens.vertex
                if single_mesh:
                    vertices, faces, uv, uv_interpolation = weld_surface_nodes(vertices, faces, uv)
                component_name = (
                    geometry_name
                    if len(components) == 1
                    else f"{geometry_name}_component_{component_index:03d}"
                )
                mesh_path = (
                    path
                    if single_mesh
                    else path.AppendChild(
                        names.make(
                            component_name,
                            fallback=f"mesh_{index:03d}_component_{component_index:03d}",
                        )
                    )
                )
                usd_mesh = UsdGeom.Mesh.Define(self.stage, mesh_path)
                usd_mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
                usd_mesh.CreatePointsAttr(
                    [Gf.Vec3f(*(float(value) for value in vertex)) for vertex in vertices]
                )
                usd_mesh.CreateFaceVertexCountsAttr([int(len(face)) for face in faces])
                usd_mesh.CreateFaceVertexIndicesAttr([int(value) for value in faces.reshape(-1)])
                _author_mesh_extent(usd_mesh, vertices)
                # A deforming mesh leaves normals to the renderer: static corner normals
                # would stay tied to the rest pose while its simulation points move.
                if not single_mesh and not deforming:
                    self._author_mesh_normals(
                        usd_mesh,
                        vertices,
                        faces,
                        label=mesh_path.name,
                        normal_crease_deg=geometry.normal_crease_deg,
                    )
                if uv is not None and uv_interpolation == UsdGeom.Tokens.faceVarying:
                    # USD uses a lower-left UV convention; glTF images use upper-left.
                    flipped = np.column_stack([uv[:, 0], 1.0 - uv[:, 1]])
                    set_uv_primvar(usd_mesh.GetPrim(), flipped, uv_interpolation)
                elif uv is not None:
                    primvars = UsdGeom.PrimvarsAPI(usd_mesh.GetPrim())
                    st = primvars.CreatePrimvar(
                        "st", Sdf.ValueTypeNames.TexCoord2fArray, uv_interpolation
                    )
                    st.Set([Gf.Vec2f(float(item[0]), 1.0 - float(item[1])) for item in uv])
                if author_visual_materials:
                    bound_material = material or self._material_from_trimesh(component, source.stem)
                    if bound_material is not None:
                        _bind_material(usd_mesh.GetPrim(), bound_material)
                prims.append(usd_mesh.GetPrim())
        return prims

    def _mesh_nodes(self, geometry: Mesh) -> tuple[Path, list[tuple[str, trimesh.Trimesh]]]:
        """The mesh file's geometry nodes, each in the file's frame and named for authoring."""

        source = resolve_mesh_path(require_mesh_filename(geometry), assets=self.asset_root)
        if not source.is_file():
            raise ValidationError(f"Mesh file not found for USD export: {source}")
        loaded = trimesh.load(source, force="scene", process=False)
        scene = loaded if isinstance(loaded, trimesh.Scene) else trimesh.Scene(loaded)
        nodes: list[tuple[str, trimesh.Trimesh]] = []
        for node_name in scene.graph.nodes_geometry:
            transform, geometry_name = scene.graph.get(node_name)
            tri = scene.geometry[geometry_name].copy()
            tri.apply_transform(transform)
            nodes.append((cast(str, geometry_name), _wound_outward(tri)))
        if not nodes:
            raise ValidationError(f"Mesh contains no geometry for USD export: {source}")
        return source, nodes

    def _material_from_trimesh(self, mesh: trimesh.Trimesh, label: str) -> UsdShade.Material | None:
        source_material = getattr(mesh.visual, "material", None)
        if source_material is None:
            return None
        image = getattr(source_material, "baseColorTexture", None)
        if image is None:
            image = getattr(source_material, "image", None)
        texture_asset = self._save_embedded_texture(image, label)
        color = getattr(source_material, "baseColorFactor", None)
        color_is_linear = color is not None
        if color is None:
            color = getattr(source_material, "main_color", None)
        rgba = None
        if color is not None and len(color) >= 3:
            values = [float(value) for value in color[:4]]
            if any(value > 1.0 for value in values):
                values = [value / 255.0 for value in values]
            if len(values) == 3:
                values.append(1.0)
            # glTF/PBR baseColorFactor is linear, whereas Material.rgba has an
            # sRGB public contract.  Encode it before passing through the
            # shared material authoring path so USD receives the original
            # linear factor rather than a second gamma decode.  Legacy
            # main_color values are display colors and already match Material.
            if color_is_linear:
                values[:3] = [_linear_channel_to_srgb(value) for value in values[:3]]
            rgba = tuple(values)
        metallic = _coerce_unit_scalar(getattr(source_material, "metallicFactor", None))
        roughness = _coerce_unit_scalar(getattr(source_material, "roughnessFactor", None))
        emissive_factor = getattr(source_material, "emissiveFactor", None)
        emissive: tuple[float, float, float] | None = None
        if emissive_factor is not None and len(emissive_factor) >= 3:
            emissive_values = [float(value) for value in emissive_factor[:3]]
            if any(value > 1.0 for value in emissive_values):
                emissive_values = [value / 255.0 for value in emissive_values]
            if any(value > 0.0 for value in emissive_values):
                emissive = cast(tuple[float, float, float], tuple(emissive_values))
        if texture_asset is None and rgba is None and metallic is None and roughness is None:
            return None
        self._embedded_material_index += 1
        name = f"EmbeddedMaterial_{self._embedded_material_index:03d}"
        alpha_mode_value = getattr(source_material, "alphaMode", None)
        alpha_mode = None if alpha_mode_value is None else str(alpha_mode_value).strip().upper()
        if alpha_mode not in {"OPAQUE", "MASK", "BLEND"}:
            alpha_mode = None
        alpha_cutoff = _coerce_unit_scalar(getattr(source_material, "alphaCutoff", None))
        material = Material(
            name=name,
            rgba=rgba or (1.0, 1.0, 1.0, 1.0),
            metallic=metallic,
            roughness=roughness,
            emissive=emissive,
        )
        authored = self._author_preview_material(
            material,
            self.looks_path.AppendChild(name),
            texture_asset=texture_asset,
            texture_alpha_mode=alpha_mode,
            texture_alpha_cutoff=alpha_cutoff,
        )
        return authored

    def _resolve_visual_material(
        self, reference: Material | str | None
    ) -> UsdShade.Material | None:
        if reference is None:
            return None
        if isinstance(reference, str):
            material = self._visual_materials.get(reference)
            if material is None:
                raise ValidationError(f"Unknown visual material for USD export: {reference!r}")
            return material
        registered_names = {material.name for material in self.model.materials}
        existing = self._visual_materials.get(reference.name)
        if existing is not None and reference.name in registered_names:
            return existing
        prim_name = Tf.MakeValidIdentifier(reference.name) or "InlineMaterial"
        path = self.looks_path.AppendChild(prim_name)
        if self.stage.GetPrimAtPath(path):
            suffix = 2
            while self.stage.GetPrimAtPath(self.looks_path.AppendChild(f"{prim_name}_{suffix}")):
                suffix += 1
            path = self.looks_path.AppendChild(f"{prim_name}_{suffix}")
        authored = self._author_preview_material(reference, path)
        return authored

    def _define_joints(self) -> None:
        names = _NameScope()
        parts = {part.name: part for part in self.model.parts}
        # Bodies that carry an operated joint (a key, a dial, a lid): a rod hung on one of them
        # is its own articulation, joined to it by a joint outside the tree. Two coiled cords
        # (88 links) in a phone base's tree held all 12 of its sliding keys at q = 0; without
        # them the keys pressed their full 1.5 mm.
        operated = {
            joint.parent
            for joint in self.model.articulations
            if _joint_type(joint)
            in {ArticulationType.REVOLUTE, ArticulationType.CONTINUOUS, ArticulationType.PRISMATIC}
        }
        for joint in self.model.articulations:
            joint_type = _joint_type(joint)
            if joint_type == ArticulationType.FLOATING:
                # FLOATING is an authoring-tree placement edge. Its absence from the USD joint
                # graph is intentional: the bodies, rigid or a dynamic surface or volume, remain
                # independently simulated and meet only by contact.
                continue
            if self._involves_dynamic_surface(joint):
                if joint_type != ArticulationType.FIXED:
                    raise ValidationError(
                        f"Articulation {joint.name!r} must be fixed when it involves a "
                        "non-rigid part"
                    )
                self._preserve_deformable_attachment(joint)
                continue
            path = self.joints_path.AppendChild(names.make(joint.name, fallback="Joint"))
            self._joint_paths[joint.name] = path
            if joint_type == ArticulationType.FIXED:
                usd_joint: Any = UsdPhysics.FixedJoint.Define(self.stage, path)
                axis_rotation = Rotation.identity()
            elif joint_type in {ArticulationType.REVOLUTE, ArticulationType.CONTINUOUS}:
                usd_joint = UsdPhysics.RevoluteJoint.Define(self.stage, path)
                usd_joint.CreateAxisAttr(UsdPhysics.Tokens.x)
                axis_rotation = _rotation_x_to_axis(joint.axis)
                if joint_type == ArticulationType.REVOLUTE and joint.motion_limits is not None:
                    if joint.motion_limits.lower is not None:
                        usd_joint.CreateLowerLimitAttr(math.degrees(joint.motion_limits.lower))
                    if joint.motion_limits.upper is not None:
                        usd_joint.CreateUpperLimitAttr(math.degrees(joint.motion_limits.upper))
            elif joint_type == ArticulationType.PRISMATIC:
                usd_joint = UsdPhysics.PrismaticJoint.Define(self.stage, path)
                usd_joint.CreateAxisAttr(UsdPhysics.Tokens.x)
                axis_rotation = _rotation_x_to_axis(joint.axis)
                if joint.motion_limits is not None:
                    if joint.motion_limits.lower is not None:
                        usd_joint.CreateLowerLimitAttr(float(joint.motion_limits.lower))
                    if joint.motion_limits.upper is not None:
                        usd_joint.CreateUpperLimitAttr(float(joint.motion_limits.upper))
            elif joint_type == ArticulationType.SPHERICAL:
                if joint.cone_deg is None:
                    raise ValidationError(
                        f"Spherical articulation {joint.name!r} must set cone_deg"
                    )
                if "usdcraft:rodJoint" in joint.meta:
                    usd_joint = UsdPhysics.Joint.Define(self.stage, path)
                    _author_rod_joint(
                        usd_joint.GetPrim(),
                        cast(dict[str, Any], joint.meta["usdcraft:rodJoint"]),
                        float(joint.cone_deg),
                    )
                    parent = parts.get(joint.parent)
                    if (
                        joint.parent in operated
                        and parent is not None
                        and "usdcraft:flexibleMember" not in parent.meta
                    ):
                        usd_joint.CreateExcludeFromArticulationAttr(True)
                else:
                    usd_joint = UsdPhysics.SphericalJoint.Define(self.stage, path)
                    usd_joint.CreateAxisAttr(UsdPhysics.Tokens.x)
                    usd_joint.CreateConeAngle0LimitAttr(float(joint.cone_deg))
                    usd_joint.CreateConeAngle1LimitAttr(float(joint.cone_deg))
                axis_rotation = _rotation_x_to_axis(joint.axis)
            else:
                raise ValidationError(f"Unsupported articulation type for USD: {joint_type}")

            parent_path = self._part_paths[joint.parent]
            child_path = self._part_paths[joint.child]
            # Joint-connected bodies share an attachment frame. Keep their collision
            # disabled explicitly instead of relying on the schema fallback, which
            # avoids adjacent-link contact churn in segmented chains.
            usd_joint.CreateCollisionEnabledAttr(False)
            usd_joint.CreateBody0Rel().SetTargets([parent_path])
            usd_joint.CreateBody1Rel().SetTargets([child_path])
            origin_rotation = Rotation.from_euler("xyz", joint.origin.rpy)
            usd_joint.CreateLocalPos0Attr(Gf.Vec3f(*(float(value) for value in joint.origin.xyz)))
            usd_joint.CreateLocalRot0Attr(_gf_quatf(origin_rotation * axis_rotation))
            usd_joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
            usd_joint.CreateLocalRot1Attr(_gf_quatf(axis_rotation))
            usd_joint.GetPrim().SetCustomDataByKey("usdcraft:jointName", joint.name)
            usd_joint.GetPrim().SetCustomDataByKey("usdcraft:parentPart", joint.parent)
            usd_joint.GetPrim().SetCustomDataByKey("usdcraft:childPart", joint.child)
            if joint_type == ArticulationType.SPHERICAL:
                normalized_axis = np.asarray(joint.axis, dtype=float)
                normalized_axis /= np.linalg.norm(normalized_axis)
                usd_joint.GetPrim().SetCustomDataByKey(
                    "usdcraft:articulationType", ArticulationType.SPHERICAL.value
                )
                usd_joint.GetPrim().SetCustomDataByKey(
                    "usdcraft:axis",
                    tuple(float(value) for value in normalized_axis),
                )
                usd_joint.GetPrim().SetCustomDataByKey(
                    "usdcraft:coneDeg", float(cast(float, joint.cone_deg))
                )
            if joint.motion_limits is not None:
                usd_joint.GetPrim().SetCustomDataByKey(
                    "usdcraft:effortLimit", float(joint.motion_limits.effort)
                )
                usd_joint.GetPrim().SetCustomDataByKey(
                    "usdcraft:velocityLimit", float(joint.motion_limits.velocity)
                )
            if joint.motion_properties is not None:
                motion_properties = {
                    key: float(value)
                    for key, value in {
                        "damping": joint.motion_properties.damping,
                        "friction": joint.motion_properties.friction,
                    }.items()
                    if value is not None
                }
                usd_joint.GetPrim().SetCustomDataByKey(
                    "usdcraft:motionProperties",
                    motion_properties,
                )
            resistance = joint.physx_joint_resistance
            if isinstance(resistance, PhysxJointFriction):
                usd_joint.GetPrim().SetCustomDataByKey(
                    "usdcraft:physxJointResistance",
                    {
                        "model": "effort",
                        "staticFrictionEffort": float(resistance.static_friction_effort),
                        "dynamicFrictionEffort": float(resistance.dynamic_friction_effort),
                        "viscousFrictionCoefficient": float(
                            resistance.viscous_friction_coefficient
                        ),
                    },
                )
            elif isinstance(resistance, PhysxJointFrictionCoefficient):
                usd_joint.GetPrim().SetCustomDataByKey(
                    "usdcraft:physxJointResistance",
                    {
                        "model": "load_proportional",
                        "coefficient": float(resistance.coefficient),
                    },
                )
            if joint.drive is not None:
                usd_joint.GetPrim().SetCustomDataByKey(
                    "usdcraft:jointDrive",
                    {
                        "mode": joint.drive.mode,
                        "stiffness": float(joint.drive.stiffness),
                        "damping": float(joint.drive.damping),
                    },
                )
            if joint.newton_joint_solver_tuning is not None:
                tuning = joint.newton_joint_solver_tuning
                usd_joint.GetPrim().SetCustomDataByKey(
                    "usdcraft:newtonJointSolverTuning",
                    {
                        key: Vt.DoubleArray([float(component) for component in value])
                        for key, value in {
                            "solrefFriction": tuning.solref_friction,
                            "solimpFriction": tuning.solimp_friction,
                        }.items()
                        if value is not None
                    },
                )
            if joint.passive_spring is not None:
                usd_joint.GetPrim().SetCustomDataByKey(
                    "usdcraft:passiveSpring",
                    {
                        "stiffness": float(joint.passive_spring.stiffness),
                        "reference": float(joint.passive_spring.reference),
                    },
                )
            if joint.mimic is not None:
                usd_joint.GetPrim().SetCustomDataByKey(
                    "usdcraft:mimic",
                    {
                        "joint": joint.mimic.joint,
                        "multiplier": joint.mimic.multiplier,
                        "offset": joint.mimic.offset,
                    },
                )
                self.backend_notes.add("mimic", joint.name)
            gravity_hold = joint.meta.get("gravity_hold")
            if isinstance(gravity_hold, bool):
                # The Author's pose-hold intent, which the eval's gravity_hold judges (R20).
                usd_joint.GetPrim().SetCustomDataByKey("usdcraft:gravityHold", gravity_hold)
            self._author_drive(usd_joint.GetPrim(), joint, joint_type)
        for part in self.model.parts:
            closure = part.meta.get("usdcraft:rodClosure")
            if isinstance(closure, dict):
                self._define_rod_closure(part, cast(dict[str, Any], closure), names)
        for loop in self.model.loop_joints:
            self._define_loop_joint(loop, names)
        for attachment in getattr(self.model, "attachments", ()) or ():
            # A FIXED deformable attachment outside the Part tree: no joint, an auto attachment.
            prim = self.stage.GetPrimAtPath(self._part_paths[attachment.child])
            extra = json.loads(prim.GetCustomDataByKey("usdcraft:extraAttachments") or "[]")
            extra.append({"name": attachment.name, "other": attachment.parent})
            prim.SetCustomDataByKey("usdcraft:extraAttachments", json.dumps(extra))
            self._deformable_attachments.append(attachment)
            self.backend_notes.add("non_rigid_attachment", attachment.name)

    def _define_rod_closure(
        self, segment: Part, closure: dict[str, Any], names: _NameScope
    ) -> None:
        """Close a looped rod: its last segment back into the start Part, outside the tree.

        The joint carries the rod's end-joint springs and is excluded from the articulation, so
        PhysX solves it as a loop constraint while the segments stay one articulation tree.
        """

        path = self.joints_path.AppendChild(names.make(str(closure["joint"]), fallback="Joint"))
        usd_joint = UsdPhysics.Joint.Define(self.stage, path)
        self._rod_closure_paths[str(segment.meta["usdcraft:flexibleMember"])] = path
        prim = usd_joint.GetPrim()
        _author_rod_joint(prim, cast(dict[str, Any], closure["spring"]), float(closure["cone_deg"]))
        axis_rotation = _rotation_x_to_axis((0.0, 0.0, 1.0))
        usd_joint.CreateExcludeFromArticulationAttr(True)
        usd_joint.CreateCollisionEnabledAttr(False)
        usd_joint.CreateBody0Rel().SetTargets([self._part_paths[segment.name]])
        usd_joint.CreateBody1Rel().SetTargets([self._part_paths[str(closure["part"])]])
        usd_joint.CreateLocalPos0Attr(Gf.Vec3f(*(float(v) for v in closure["segment_xyz"])))
        usd_joint.CreateLocalRot0Attr(
            _gf_quatf(Rotation.from_euler("xyz", closure["segment_rpy"]) * axis_rotation)
        )
        usd_joint.CreateLocalPos1Attr(Gf.Vec3f(*(float(v) for v in closure["part_xyz"])))
        usd_joint.CreateLocalRot1Attr(
            _gf_quatf(Rotation.from_euler("xyz", closure["part_rpy"]) * axis_rotation)
        )
        prim.SetCustomDataByKey("usdcraft:jointName", str(closure["joint"]))
        prim.SetCustomDataByKey("usdcraft:parentPart", segment.name)
        prim.SetCustomDataByKey("usdcraft:childPart", str(closure["part"]))
        prim.SetCustomDataByKey("usdcraft:loopClosure", True)

    def _define_loop_joint(self, joint: Articulation, names: _NameScope) -> None:
        """Close a mechanism's loop (``model.close_loop``) with a joint outside the tree.

        The parent side is the joint's origin, as for an articulation; the child side is the same
        frame seen from the child at rest, so the loop starts closed. Excluded from the
        articulation, PhysX solves it as a loop constraint.
        """

        path = self.joints_path.AppendChild(names.make(joint.name, fallback="Joint"))
        self._joint_paths[joint.name] = path
        joint_type = _joint_type(joint)
        if joint_type == ArticulationType.PRISMATIC:
            usd_joint: Any = UsdPhysics.PrismaticJoint.Define(self.stage, path)
            usd_joint.CreateAxisAttr(UsdPhysics.Tokens.x)
        elif joint_type == ArticulationType.SPHERICAL:
            usd_joint = UsdPhysics.SphericalJoint.Define(self.stage, path)
            usd_joint.CreateAxisAttr(UsdPhysics.Tokens.x)
        else:
            usd_joint = UsdPhysics.RevoluteJoint.Define(self.stage, path)
            usd_joint.CreateAxisAttr(UsdPhysics.Tokens.x)
        axis_rotation = _rotation_x_to_axis(joint.axis)
        frame = self._world_transforms[joint.parent] @ _origin_matrix(joint.origin)
        in_child = np.linalg.inv(self._world_transforms[joint.child]) @ frame
        usd_joint.CreateExcludeFromArticulationAttr(True)
        usd_joint.CreateCollisionEnabledAttr(False)
        usd_joint.CreateBody0Rel().SetTargets([self._part_paths[joint.parent]])
        usd_joint.CreateBody1Rel().SetTargets([self._part_paths[joint.child]])
        usd_joint.CreateLocalPos0Attr(Gf.Vec3f(*(float(v) for v in joint.origin.xyz)))
        usd_joint.CreateLocalRot0Attr(
            _gf_quatf(Rotation.from_euler("xyz", joint.origin.rpy) * axis_rotation)
        )
        usd_joint.CreateLocalPos1Attr(Gf.Vec3f(*(float(v) for v in in_child[:3, 3])))
        usd_joint.CreateLocalRot1Attr(
            _gf_quatf(Rotation.from_matrix(in_child[:3, :3]) * axis_rotation)
        )
        prim = usd_joint.GetPrim()
        prim.SetCustomDataByKey("usdcraft:jointName", joint.name)
        prim.SetCustomDataByKey("usdcraft:parentPart", joint.parent)
        prim.SetCustomDataByKey("usdcraft:childPart", joint.child)
        prim.SetCustomDataByKey("usdcraft:loopClosure", True)
        self.backend_notes.add("loop_joint", joint.name)

    def _filter_welded_self_contact(self) -> None:
        """Keep a welded rest shape from colliding with the bodies jointed to it.

        A non-rigid Part welded in its rest shape cannot yield, so its contact with the other
        bodies of its own jointed component (a doll's dress against its legs) only fights their
        joints. It still collides with everything else.
        """

        component = {part.name: part.name for part in self.model.parts}

        def root(name: str) -> str:
            while component[name] != name:
                name = component[name]
            return name

        for joint in self.model.articulations:
            if _joint_type(joint) != ArticulationType.FLOATING and not (
                self._involves_dynamic_surface(joint)
            ):
                component[root(joint.child)] = root(joint.parent)
        for part in self.model.parts:
            if _body_model(part) == BodyModel.RIGID or not part.rigid_in_simulation:
                continue
            prim = self.stage.GetPrimAtPath(self._part_paths[part.name])
            if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            others = [
                self._part_paths[other.name]
                for other in self.model.parts
                if other.name != part.name
                and root(other.name) == root(part.name)
                and self.stage.GetPrimAtPath(self._part_paths[other.name]).HasAPI(
                    UsdPhysics.RigidBodyAPI
                )
            ]
            if others:
                UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().SetTargets(others)

    def _involves_dynamic_surface(self, joint: Articulation) -> bool:
        return any(
            not self._parts_by_name[part_name].rigid_in_simulation
            for part_name in (joint.parent, joint.child)
        )

    def _preserve_deformable_attachment(self, joint: Articulation) -> None:
        # No native joint holds a deformable: the PhysX layer adds an auto attachment.
        child_prim = self.stage.GetPrimAtPath(self._part_paths[joint.child])
        child_prim.SetCustomDataByKey(
            "usdcraft:attachment",
            {
                "articulation": joint.name,
                "parent": joint.parent,
                "child": joint.child,
                "type": ArticulationType.FIXED.value,
                "realization": "deformable_attachment",
            },
        )
        self._deformable_attachments.append(joint)
        self.backend_notes.add("non_rigid_attachment", joint.name)

    def _attachment_ends(self, joint: Articulation) -> tuple[str, str]:
        """The deformable end first: PhysX pins its nodes against the other end."""

        parent, child = joint.parent, joint.child
        return (
            (child, parent) if self._parts_by_name[parent].rigid_in_simulation else (parent, child)
        )

    def _deformable_mesh(self, part_name: str) -> Sdf.Path:
        if part_name in self._surface_paths:
            return self._surface_paths[part_name]
        return self._volumes[part_name][0]

    def stranded_decorations(self) -> list[dict[str, Any]]:
        """Visual-only visuals of other Parts that lie on a dynamic surface or volume."""
        deformables = {
            **{name: (path, "surface") for name, path in self._surface_paths.items()},
            **{name: (path, "volume") for name, (path, _) in self._volumes.items()},
        }
        if not deformables or not self._rigid_decoration_paths:
            return []
        return decorations_on_deformables(
            self.stage,
            deformables,
            [
                (part, label, path, collision_geometry(self.stage, self._part_paths[part]))
                for part, label, path in self._rigid_decoration_paths
            ],
        )

    def _newton_simulation_path(self, part_name: str) -> Sdf.Path:
        """The simulation mesh Newton imports for a deformable Part."""
        if part_name in self._surface_paths:
            return self._surface_paths[part_name]
        return self._part_paths[part_name].AppendChild(NEWTON_SIMULATION_MESH)

    def _volume_pair(self, deformable: str, other: str) -> bool:
        """A dynamic volume joined to another deformable (volume or surface)."""
        both = {deformable, other}
        deformables = set(self._volumes) | set(self._surface_paths)
        return both <= deformables and bool(both & set(self._volumes))

    def _surface_on_volume(self, deformable: str, other: str) -> bool:
        """A dynamic surface joined to a dynamic volume."""
        both = {deformable, other}
        return bool(both & set(self._volumes)) and bool(both & set(self._surface_paths))

    def _pins_volume_cells(self, part: str) -> bool:
        """A rigid Part that is not a rod segment: the pinned-volume rules apply to what it pins.
        A rod carrying volumes (felt balls on a garland cord) keeps its own load rules: at 64
        iterations a garland's balls swung its free cord end in every lift and made it non-finite
        in one of five (Isaac Sim 6.0.1)."""
        holder = self._parts_by_name[part]
        return holder.rigid_in_simulation and "usdcraft:cable" not in holder.meta

    def _plan_iterations(self) -> None:
        """Choose every deformable's PhysX solver iterations together into
        ``self.iteration_plan``: GPU PhysX solves every deformable, and a liquid, at the scene's
        largest count (``_iterations.py``). A pinned volume's grid follows its count, so its
        diagnostics, and the cell masses ``attachment_metrics`` counts, are taken on that grid;
        its own grid's are kept in ``self._calibration_volumes`` for the carrier floor (see
        ``_note_pin_inertia``)."""

        self.iteration_plan = plan_iterations(
            {
                part.name: surface_iteration_input(
                    self.stage,
                    self._surface_paths[part.name],
                    cast(SurfaceDeformableProperties, part.surface_deformable),
                )
                for part in self.model.parts
                if part.surface_deformable is not None
            },
            {
                part.name: cast(VolumeDeformableProperties, part.volume_deformable)
                for part in self.model.parts
                if part.volume_deformable is not None
            },
            self.pinned_volumes() if self._volumes else set(),
            liquid=bool(self.model.liquids),
        )
        for part in self.model.parts:
            if part.volume_deformable is not None and self.iteration_plan[part.name].pinned:
                render_path, own = self._volumes[part.name]
                self._calibration_volumes[part.name] = own
                self._volumes[part.name] = (
                    render_path,
                    visual_volume_diagnostics(
                        self.stage.GetPrimAtPath(render_path), part.volume_deformable, pinned=True
                    ),
                )

    def pinned_volumes(self) -> set[str]:
        """The dynamic volumes a rigid Part other than a rod segment pins."""
        pinned = set()
        for joint in self._deformable_attachments:
            deformable, other = self._attachment_ends(joint)
            if deformable in self._volumes and self._pins_volume_cells(other):
                pinned.add(deformable)
        return pinned

    def attachment_metrics(self) -> list[dict[str, Any]]:
        """Per attachment, the deformable vertices it pins; also keeps each rigid Part's pinned
        mask in ``self.pinned_by_rigid`` for ``over_pinned_bridges`` and the PhysX inertia each
        rigid Part needs about its pins in ``self.pin_inertia``."""
        metrics = []
        self.pinned_by_rigid: dict[str, list[tuple[str, np.ndarray]]] = {}
        self.pin_inertia: dict[str, dict[str, Any]] = {}
        pinned_cells: dict[str, float] = {}
        for joint in self._deformable_attachments:
            deformable, other = self._attachment_ends(joint)
            rigid = self._parts_by_name[other].rigid_in_simulation
            geometry = (
                collision_geometry(self.stage, self._part_paths[other])
                if rigid
                else [self._deformable_mesh(other)]
            )
            surface_on_volume = self._surface_on_volume(deformable, other)
            overlap = attachment_overlap(
                volume_pair=self._volume_pair(deformable, other),
                surface_on_volume=surface_on_volume,
            )
            holding = None
            counted = deformable
            if surface_on_volume:
                # PhysX pins the surface's nodes inside the volume's simulation grid, which
                # reaches up to one cell beyond the volume's visual surface: count those.
                volume = deformable if deformable in self._volumes else other
                surface = counted = other if volume == deformable else deformable
                pinned = pinned_vertices(
                    self.stage,
                    self._deformable_mesh(surface),
                    [self._deformable_mesh(volume)],
                    float(self._volumes[volume][1]["cell_size_m"]),
                )
                # Only the nodes inside the volume or within SURFACE_ON_VOLUME_HOLDING_DISTANCE of
                # its surface hold under load (see there).
                holding = pinned_vertices(
                    self.stage,
                    self._deformable_mesh(surface),
                    [self._deformable_mesh(volume)],
                    SURFACE_ON_VOLUME_HOLDING_DISTANCE,
                )
            else:
                pinned = pinned_vertices(
                    self.stage, self._deformable_mesh(deformable), geometry, overlap
                )
            grid_nodes = None
            if rigid:
                self.pinned_by_rigid.setdefault(deformable, []).append((other, pinned))
                self._note_pin_inertia(deformable, other, pinned)
                if deformable in self._volumes:
                    grid_nodes = volume_grid_nodes_pinned(
                        self.stage,
                        self._deformable_mesh(deformable),
                        geometry,
                        float(self._volumes[deformable][1]["cell_size_m"]),
                        overlap,
                    )
                    if self._pins_volume_cells(other):
                        pinned_cells[other] = pinned_cells.get(other, 0.0) + grid_nodes * (
                            self._volume_cell_mass(deformable)
                        )
            metrics.append(
                {
                    "articulation": joint.name,
                    "deformable": deformable,
                    "other": other,
                    "physx_loader": "Isaac Sim auto deformable attachment",
                    "newton_loader": None,
                    "runtime_verified": False,
                    "overlap_m": overlap,
                    "overlapping_vertices": int(np.count_nonzero(pinned)),
                    # The nodes that hold under load: inside the volume for a surface on a
                    # volume, every overlapping node otherwise.
                    "holding_vertices": int(
                        np.count_nonzero(pinned if holding is None else holding)
                    ),
                    "holding_offset_m": (
                        overlap if holding is None else SURFACE_ON_VOLUME_HOLDING_DISTANCE
                    ),
                    "counted_part": counted,
                    "deformable_vertices": int(len(pinned)),
                    "rigid_partner": bool(rigid),
                    **self._fitting_masses(deformable, other, pinned, rigid),
                    **(
                        {}
                        if grid_nodes is None
                        else {
                            "volume_grid_nodes": grid_nodes,
                            "volume_cell_m": float(self._volumes[deformable][1]["cell_size_m"]),
                        }
                    ),
                }
            )
        for holder, cells in pinned_cells.items():
            self._note_pinned_cells(holder, cells)
        return metrics

    def _fitting_masses(
        self, deformable: str, other: str, pinned: np.ndarray, rigid: bool
    ) -> dict[str, float]:
        """A rigid fitting's mass and the mass of the deformable's nodes it pins, for the check
        that a heavy fitting does not hang from one or two nodes; empty for anything else."""
        part = self._parts_by_name.get(other)
        if not rigid or part is None or part.inertial is None or not pinned.any():
            return {}
        return {
            "fitting_mass_kg": float(part.inertial.mass),
            "pinned_mass_kg": float(self._node_masses(deformable)[pinned].sum()),
        }

    def _volume_cell_mass(self, volume: str, *, calibration: bool = False) -> float:
        """The mass of one simulation cell of a dynamic volume [kg]; ``calibration``: on the
        volume's own grid, before a pinned grid replaced it (``_plan_iterations``)."""
        diagnostics = self._volumes[volume][1]
        if calibration:
            diagnostics = self._calibration_volumes.get(volume, diagnostics)
        return (
            float(diagnostics["mass_kg"])
            / float(diagnostics["surface_volume_m3"])
            * float(diagnostics["cell_size_m"]) ** 3
        )

    def _carrier(self, rigid: str) -> bool:
        """Whether ``rigid`` is jointed to another rigid Part and so carries a deformable's load
        into it. A FLOATING edge authors no joint, so a separate piece placed beside it is not
        carried."""

        return any(
            self._parts_by_name[end].rigid_in_simulation
            for joint in self.model.articulations
            if rigid in (joint.parent, joint.child)
            and _joint_type(joint) != ArticulationType.FLOATING
            for end in (joint.parent, joint.child)
            if end != rigid
        )

    def _note_pinned_cells(self, rigid: str, cells_mass: float) -> None:
        """Raise ``rigid``'s PhysX mass to ``cells_mass`` over ``PINNED_GRID_MASS_RATIO``, or
        over ``CARRIER_PINNED_GRID_MASS_RATIO`` when it carries the volume's load into another
        rigid Part, when its own is lower."""

        part = self._parts_by_name[rigid]
        if part.inertial is None:
            return
        mass = float(part.inertial.mass)
        ratio = CARRIER_PINNED_GRID_MASS_RATIO if self._carrier(rigid) else PINNED_GRID_MASS_RATIO
        floor = cells_mass / ratio
        previous = self.pin_inertia.get(rigid)
        if floor <= max(mass, (previous or {}).get("physx_mass_kg", 0.0)):
            return
        if previous is None:
            self.pin_inertia[rigid] = {
                "deformable": None,
                "mass_kg": mass,
                "physx_mass_kg": floor,
                "inertia_min_kg_m2": None,
                "physx_inertia_kg_m2": None,
                "pinned_node_mass_kg": None,
                "lever_m": None,
            }
        else:
            previous["physx_mass_kg"] = floor
        self.pin_inertia[rigid]["pinned_cells_mass_kg"] = cells_mass

    def _node_masses(self, deformable: str) -> np.ndarray:
        """The mass of each simulation node of ``deformable`` [kg]."""
        source = self._parts_by_name[deformable]
        if source.surface_deformable is not None:
            return deformable_node_masses(
                self.stage,
                self._deformable_mesh(deformable),
                area_density=float(source.surface_deformable.area_density),
                cell_mass=None,
            )
        return deformable_node_masses(
            self.stage,
            self._deformable_mesh(deformable),
            area_density=None,
            cell_mass=self._volume_cell_mass(deformable, calibration=True),
        )

    def _note_pin_inertia(self, deformable: str, rigid: str, pinned: np.ndarray) -> None:
        """Keep the PhysX mass and isotropic inertia ``rigid`` needs about the nodes of
        ``deformable`` it pins, when its own are too small: the inertia of
        ``pin_inertia_floor``, and ``CARRIER_NODE_MASS_RATIO`` x the heaviest pinned node's mass
        when it is jointed to another rigid Part.

        A volume's node is one cell of its own grid, not of the coarser pinned grid PhysX is
        given (``volume.PINNED_MAX_RESOLUTION``): the floors were found on grids of up to 32
        cells. On a mobile's felt figures at 16 cells, 100 times their 63 mg cells raised its
        1 g wooden buttons to 3.8-6.3 g and made its cotton threads non-finite in every lift;
        on their own 24-cell grid (1.1-1.9 g) it rested, as did 30 assets with pinned volumes
        (Isaac Sim 6.0.1). A single lower ratio for volumes does not hold: a vine
        tomato's 0.17 g calyx pinning 27 mg cells went non-finite at 10 and 30 times."""

        part = self._parts_by_name[rigid]
        if part.inertial is None or not pinned.any():
            return
        masses = self._node_masses(deformable)
        cache = UsdGeom.XformCache()
        mesh = self.stage.GetPrimAtPath(self._deformable_mesh(deformable))
        points = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get(), dtype=float)[pinned]
        matrix = np.asarray(cache.GetLocalToWorldTransform(mesh), dtype=float)
        points = points @ matrix[:3, :3] + matrix[3, :3]
        mass = float(part.inertial.mass)
        center, tensor = collider_box(self.stage, self._part_paths[rigid], mass)
        node_mass = float(masses[pinned].max())
        offsets = points - center
        floor = pin_inertia_floor(node_mass, offsets, tensor)
        carrier = self._carrier(rigid)
        physx_mass = max(mass, CARRIER_NODE_MASS_RATIO * node_mass) if carrier else mass
        if floor is None and physx_mass == mass:
            return
        previous = self.pin_inertia.get(rigid, {})
        self.pin_inertia[rigid] = {
            "deformable": deformable,
            "mass_kg": mass,
            "physx_mass_kg": max(physx_mass, previous.get("physx_mass_kg", 0.0)),
            "inertia_min_kg_m2": float(np.linalg.eigvalsh(tensor).min()),
            "physx_inertia_kg_m2": max(floor or 0.0, previous.get("physx_inertia_kg_m2") or 0.0)
            or None,
            "pinned_node_mass_kg": max(node_mass, previous.get("pinned_node_mass_kg", 0.0)),
            "lever_m": float(np.linalg.norm(offsets, axis=1).max()),
        }

    def _author_drive(
        self,
        prim: Usd.Prim,
        joint: Articulation,
        joint_type: ArticulationType,
    ) -> None:
        drive = joint.drive
        passive_damping = (
            joint.motion_properties.damping if joint.motion_properties is not None else None
        )
        effort_limit = joint.motion_limits.effort if joint.motion_limits is not None else None
        passive_spring = joint.passive_spring
        if (
            drive is None
            and passive_damping is None
            and effort_limit is None
            and passive_spring is None
        ):
            return
        if joint_type not in {
            ArticulationType.REVOLUTE,
            ArticulationType.CONTINUOUS,
            ArticulationType.PRISMATIC,
        }:
            raise ValidationError(f"Joint drive requires a scalar articulation: {joint.name!r}")
        angular = joint_type in {ArticulationType.REVOLUTE, ArticulationType.CONTINUOUS}
        api = UsdPhysics.DriveAPI.Apply(
            prim, UsdPhysics.Tokens.angular if angular else UsdPhysics.Tokens.linear
        )
        api.CreateTypeAttr(drive.mode if drive is not None else "force")
        stiffness = float(
            drive.stiffness
            if drive is not None
            else passive_spring.stiffness
            if passive_spring is not None
            else 0.0
        )
        damping = float(drive.damping if drive is not None else passive_damping or 0.0)
        if angular:
            # SDK angular gains are torque/radian and torque/(radian/second).
            # UsdPhysics angular drive errors are expressed in degrees, so the
            # coefficients must shrink by pi/180 to preserve the same torque.
            stiffness *= math.pi / 180.0
            damping *= math.pi / 180.0
        api.CreateStiffnessAttr(stiffness)
        api.CreateDampingAttr(damping)
        max_force = drive.max_force if drive is not None else None
        if max_force is None:
            max_force = effort_limit
        if max_force is not None:
            api.CreateMaxForceAttr(float(max_force))
        if drive is None:
            if passive_spring is not None:
                value = (
                    math.degrees(passive_spring.reference) if angular else passive_spring.reference
                )
                api.CreateTargetPositionAttr(float(value))
            return
        if drive.target_position is not None:
            value = math.degrees(drive.target_position) if angular else drive.target_position
            api.CreateTargetPositionAttr(float(value))
        if drive.target_velocity is not None:
            value = math.degrees(drive.target_velocity) if angular else drive.target_velocity
            api.CreateTargetVelocityAttr(float(value))

    def _define_fixed_base_joint_if_needed(self) -> None:
        if _base_mode(self.model.base_mode) != BaseMode.FIXED:
            return
        roots = self.model.root_parts()
        if len(roots) != 1:
            raise ValidationError("Fixed-base USD export requires exactly one root part")
        root_part = roots[0]
        if not root_part.rigid_in_simulation:
            root_prim = self.stage.GetPrimAtPath(self._part_paths[root_part.name])
            root_prim.SetCustomDataByKey(
                "usdcraft:attachment",
                {
                    "parent": "world",
                    "child": root_part.name,
                    "type": ArticulationType.FIXED.value,
                    "realization": "static_rest_pose",
                },
            )
            self.warnings.append(
                f"Fixed base for non-rigid root part {root_part.name!r} was preserved as "
                "usdcraft attachment customData; no native physics joint was authored"
            )
            return
        path = self.joints_path.AppendChild("__root_fixed")
        joint = UsdPhysics.FixedJoint.Define(self.stage, path)
        joint.CreateCollisionEnabledAttr(False)
        joint.CreateBody1Rel().SetTargets([self._part_paths[root_part.name]])
        joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.CreateLocalRot0Attr(Gf.Quatf(1.0))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.CreateLocalRot1Attr(Gf.Quatf(1.0))
        joint.GetPrim().SetCustomDataByKey("usdcraft:jointName", "__root_fixed")
        joint.GetPrim().SetCustomDataByKey("usdcraft:parentPart", "world")
        joint.GetPrim().SetCustomDataByKey("usdcraft:childPart", root_part.name)


def stretch_parts(exporter: _UsdObjectExporter) -> list[dict[str, Any]]:
    """Per ``stretch`` interaction on a dynamic surface or volume: the pull the stretch test needs
    to lengthen that part (``action_tests.stretch_pull``), from its rest simulation mesh. A
    stretch on a rod member is a spring's or cord's and is not measured."""

    found = []
    for interaction in exporter.model.interactions:
        kind = str(getattr(interaction.kind, "value", interaction.kind))
        if kind != "stretch" or interaction.member is not None:
            continue
        part = exporter._parts_by_name.get(interaction.part)
        if part is None:
            continue
        if part.surface_deformable is not None and interaction.part in exporter._surface_paths:
            prim = exporter.stage.GetPrimAtPath(exporter._surface_paths[interaction.part])
            props = part.surface_deformable
            stiffness = {"areal_stiffness": props.youngs_modulus * props.thickness}
        elif part.volume_deformable is not None and interaction.part in exporter._volumes:
            prim = exporter.stage.GetPrimAtPath(exporter._volumes[interaction.part][0])
            stiffness = {"youngs_modulus": part.volume_deformable.youngs_modulus}
        else:
            continue
        indices = np.asarray(UsdGeom.Mesh(prim).GetFaceVertexIndicesAttr().Get(), dtype=int)
        counts = np.asarray(UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get(), dtype=int)
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        # A fan over each polygon keeps its winding.
        faces = [
            (indices[start], indices[start + i], indices[start + i + 1])
            for start, count in zip(starts, counts)
            for i in range(1, count - 1)
        ]
        if not faces:
            continue
        found.append(
            {
                "interaction": interaction.name,
                "part": interaction.part,
                **stretch_pull(_world_points(prim), np.asarray(faces), **stiffness),
            }
        )
    return found


def _world_points(prim: Usd.Prim) -> np.ndarray:
    """A mesh's authored points in the stage frame."""

    points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
    matrix = np.asarray(
        UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float
    )
    return points @ matrix[:3, :3] + matrix[3, :3]


def _collider_triangles(prim: Usd.Prim) -> tuple[np.ndarray, np.ndarray] | None:
    """A collider's triangles in the stage frame: a mesh, or a box, cylinder, capsule or sphere
    primitive (a tray built of box walls holds a liquid too); None for any other prim."""

    if prim.IsA(UsdGeom.Mesh):
        mesh = UsdGeom.Mesh(prim)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        starts = np.concatenate(([0], np.cumsum(counts)[:-1])) if len(counts) else counts
        # Fan triangles (first, k, k + 1) of every face with more than k + 1 corners.
        corners = []
        for k in range(1, int(counts.max(initial=2)) - 1):
            first = starts[counts > k + 1]
            corners.append(
                np.stack([indices[first], indices[first + k], indices[first + k + 1]], 1)
            )
        triangles = np.concatenate(corners) if corners else np.zeros((0, 3), np.int64)
        return _world_points(prim), triangles
    shape: trimesh.Trimesh
    if prim.IsA(UsdGeom.Cube):
        size = float(UsdGeom.Cube(prim).GetSizeAttr().Get())
        shape = trimesh.creation.box(extents=(size, size, size))
    elif prim.IsA(UsdGeom.Cylinder):
        cylinder = UsdGeom.Cylinder(prim)
        shape = trimesh.creation.cylinder(
            radius=float(cylinder.GetRadiusAttr().Get()),
            height=float(cylinder.GetHeightAttr().Get()),
            sections=64,
        )
        _align_z(shape, str(cylinder.GetAxisAttr().Get()))
    elif prim.IsA(UsdGeom.Capsule):
        capsule = UsdGeom.Capsule(prim)
        shape = trimesh.creation.capsule(
            height=float(capsule.GetHeightAttr().Get()),
            radius=float(capsule.GetRadiusAttr().Get()),
        )
        _align_z(shape, str(capsule.GetAxisAttr().Get()))
    elif prim.IsA(UsdGeom.Sphere):
        shape = trimesh.creation.icosphere(
            subdivisions=3, radius=float(UsdGeom.Sphere(prim).GetRadiusAttr().Get())
        )
    else:
        return None
    matrix = np.asarray(
        UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float
    )
    points = np.asarray(shape.vertices, float) @ matrix[:3, :3] + matrix[3, :3]
    return points, np.asarray(shape.faces, np.int64)


def _align_z(shape: trimesh.Trimesh, axis: str) -> None:
    """Turn a trimesh primitive built along +Z onto USD ``axis``."""

    if axis == "X":
        shape.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, (0, 1, 0)))
    elif axis == "Y":
        shape.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, (1, 0, 0)))


def _aabb_union(aabbs: list[tuple[Any, Any]]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    lows = np.array([low for low, _ in aabbs], dtype=float)
    highs = np.array([high for _, high in aabbs], dtype=float)
    return tuple(lows.min(axis=0)), tuple(highs.max(axis=0))


def _export_model(
    object_model: ArticulatedObject,
    asset_root: str | os.PathLike[str] | Path | None,
    include_physical_collisions: bool,
) -> tuple[ArticulatedObject, Path]:
    """The model the exporter authors (exact collisions, static welds) and its asset root."""

    resolved_root = resolve_asset_root(asset_root, object_model)
    if resolved_root is None:
        resolved_root = Path(".").resolve()
    compiled_model = (
        compile_object_model_with_exact_collisions(
            object_model,
            asset_root=resolved_root,
            validate=False,
        )
        if include_physical_collisions
        else object_model
    )
    if compiled_model is object_model:
        compiled_model = copy.copy(object_model)
        compiled_model.articulations = [copy.copy(joint) for joint in object_model.articulations]
        compiled_model.parts = [copy.copy(part) for part in object_model.parts]
    apply_rod_load_damping(compiled_model)
    return compiled_model, Path(resolved_root)


@contextlib.contextmanager
def physics_stage_exporter(
    object_model: ArticulatedObject,
    *,
    asset_root: str | os.PathLike[str] | Path | None = None,
) -> Iterator[_UsdObjectExporter]:
    """The exporter of the physics layer alone, authored in a temporary directory that lives
    while the context is open; for authoring checks that measure the exported bodies."""

    compiled_model, resolved_root = _export_model(object_model, asset_root, True)
    with tempfile.TemporaryDirectory(prefix="usdcraft_attach_") as scratch:
        destination = Path(scratch)
        (destination / "isaac").mkdir()
        stage = Usd.Stage.CreateNew((destination / "isaac" / _PHYSICS_LAYER_NAME).as_posix())
        exporter = _UsdObjectExporter(
            compiled_model, stage=stage, output_dir=destination, asset_root=resolved_root
        )
        exporter.export()
        yield exporter


def export_object_to_usd(
    object_model: ArticulatedObject,
    output_dir: str | os.PathLike[str] | Path,
    *,
    asset_root: str | os.PathLike[str] | Path | None = None,
    include_physical_collisions: bool = True,
    validate: bool = True,
) -> UsdExportResult:
    """Export reusable PhysX and Newton assets from one Asset Structure 3.0 stack.

    ``isaac/model.usdc`` remains the backward-compatible, flattened PhysX
    entrypoint. ``isaac/model_newton.usdc`` is an independently openable
    Newton/MuJoCo entrypoint. Their authoring sources are the engine-neutral
    ``physics.usdc`` layer plus thin ``physx.usda`` and ``mujoco.usda``
    overlays. ``asset.usda`` exposes the same choices through a Physics
    variant set for inspection and future tuning.
    """

    if validate:
        object_model.validate(strict=True)
    compiled_model, resolved_root = _export_model(
        object_model, asset_root, include_physical_collisions
    )
    destination = Path(output_dir).resolve()
    isaac_dir = destination / "isaac"
    isaac_dir.mkdir(parents=True, exist_ok=True)
    physics_path = isaac_dir / _PHYSICS_LAYER_NAME
    physx_layer_path = isaac_dir / _PHYSX_LAYER_NAME
    newton_mjc_layer_path = isaac_dir / _NEWTON_MJC_LAYER_NAME
    interface_path = isaac_dir / _ASSET_INTERFACE_NAME
    usdc_path = isaac_dir / _PHYSX_ENTRY_NAME
    newton_usdc_path = isaac_dir / _NEWTON_ENTRY_NAME
    usdz_path = destination / "model.usdz"
    for stale in (
        physics_path,
        physx_layer_path,
        newton_mjc_layer_path,
        interface_path,
        usdc_path,
        newton_usdc_path,
        usdz_path,
    ):
        if stale.exists():
            stale.unlink()

    stage = Usd.Stage.CreateNew(physics_path.as_posix())
    exporter = _UsdObjectExporter(
        compiled_model,
        stage=stage,
        output_dir=destination,
        asset_root=Path(resolved_root),
    )
    metrics = exporter.export()
    iteration_plan = exporter.iteration_plan
    liquids = exporter.liquid_samples()
    if liquids:
        metrics["liquids"] = [
            {
                **info,
                "physx_loader": "PhysX PBD fluid particles",
                "newton_loader": "Newton implicit MPM points (consumer adds them)",
            }
            for _, _, info in liquids
        ]
    if exporter._surface_paths:
        surfaces = [
            {
                "part": name,
                "simulation_mesh": str(mesh_path),
                "mass_kg": stage.GetPrimAtPath(exporter._part_paths[name])
                .GetAttribute("omniphysics:mass")
                .Get(),
                "physx_loader": "Isaac Sim surface deformable",
                "newton_loader": "newton.ModelBuilder.add_usd (Newton 1.8, canonical Physics* surface schemas); usdcraft.newton_surface.v1",
                "urdf_realization": "static_rest_pose",
                "runtime_verified": False,
                "backend_runtime": {"physx": "not_run", "newton": "not_run"},
                "diagnostics": surface_diagnostics(
                    stage.GetPrimAtPath(mesh_path)
                    .GetAttribute("omniphysics:restShapePoints")
                    .Get(),
                    UsdGeom.Mesh(stage.GetPrimAtPath(mesh_path)).GetFaceVertexIndicesAttr().Get(),
                    cast(
                        SurfaceDeformableProperties,
                        next(p.surface_deformable for p in compiled_model.parts if p.name == name),
                    ),
                    world_points=_world_points(stage.GetPrimAtPath(mesh_path)),
                ),
            }
            for name, mesh_path in exporter._surface_paths.items()
        ]
        metrics["surface_deformables"] = surfaces
        held_by = surface_holders(exporter)
        for surface in surfaces:
            exporter.warnings.extend(
                surface_warnings(
                    str(surface["part"]),
                    cast(dict[str, Any], surface["diagnostics"]),
                    held_by_m=held_by.get(str(surface["part"]), 0.0),
                )
            )
    if exporter._deformable_attachments:
        attachments = exporter.attachment_metrics()
        metrics["deformable_attachments"] = attachments
        # `usdcraft check` fails the attachments that pin nothing; compile only reports them.
        empty, few = attachment_holding_findings(attachments)
        exporter.warnings.extend([*empty, *few])
        if exporter.pin_inertia:
            metrics["physx_pin_inertia"] = [
                {"part": name, **item} for name, item in sorted(exporter.pin_inertia.items())
            ]
        # A non-rigid Part without dynamic properties is welded as a rigid body, so on a dynamic
        # body it pins what it touches like a rigid fitting (a ribbon tied round a plush toy's
        # neck held 1106 of its nodes as a rigid collar).
        exporter.warnings.extend(
            f"{item['other']!r} is a static "
            f"{_body_model(exporter._parts_by_name[item['other']]).value.upper()} Part (no "
            f"dynamic properties), welded as a rigid body, and its attachment "
            f"{item['articulation']!r} pins {item['overlapping_vertices']} nodes of the dynamic "
            f"{item['deformable']!r} like a rigid fitting: neither bends there. A ribbon, bow, "
            f"label or strap on a soft body is a dynamic surface FIXED to it or is drawn in "
            f"{item['deformable']!r}'s texture; make rigid only what is hard."
            for item in attachments
            if item["overlapping_vertices"] > 0
            and _body_model(exporter._parts_by_name[item["other"]]) != BodyModel.RIGID
            and exporter._parts_by_name[item["other"]].rigid_in_simulation
        )
        bridges = over_pinned_bridges(exporter.pinned_by_rigid)
        if bridges:
            metrics["over_pinned_deformables"] = bridges
        exporter.warnings.extend(
            f"{item['deformable']!r} has {item['pinned_vertices']} of its "
            f"{item['deformable_vertices']} nodes pinned by its attachments to "
            f"{', '.join(repr(p) for p in item['rigid_parts'])}: too little of it is free to bend "
            "between them, so PhysX drives it as a stiff over-constrained link and the whole "
            "asset gains speed until it blows up. If it is a short strap, tab or loop joining "
            "those Parts, join the rigid Parts directly with a FIXED articulation and make the "
            "strip a visual of one of them; otherwise leave a free span several mesh edges long "
            "between the joined regions, refining the mesh if needed."
            for item in bridges
        )
    stranded = exporter.stranded_decorations()
    if stranded:
        metrics["decorations_on_deformables"] = stranded
        exporter.warnings.extend(
            f"Visual {item['visual']!r} of {item['part']!r} lies on the dynamic "
            f"{item['deformable_kind']} {item['deformable']!r} "
            f"({item['share_on_deformable']:.0%} of its points within "
            f"{item['distance_m'] * 1000:.0f} mm) but moves rigidly with {item['part']!r}: it "
            f"does not follow {item['deformable']!r} when that bends or is squeezed and pokes "
            "through what presses it. Make it a collidable=False Mesh visual (a decal or "
            f"print) of {item['deformable']!r}, which deforms with it."
            for item in stranded
        )
    stretched = stretch_parts(exporter)
    if stretched:
        metrics["stretch_parts"] = stretched
        for item in stretched:
            exporter.warnings.extend(stretch_pull_findings(item["part"], item["interaction"], item))
    if exporter._volumes:
        metrics["volume_deformables"] = [
            {
                "part": name,
                "cooking_source_mesh": str(render_path),
                "physx_loader": "Isaac Sim auto volume deformable",
                "newton_loader": None,
                "urdf_realization": "static_rest_pose",
                "runtime_verified": False,
                "backend_runtime": {"physx": "not_run"},
                "diagnostics": diagnostics,
            }
            for name, (render_path, diagnostics) in exporter._volumes.items()
        ]
        for name, (_, diagnostics) in exporter._volumes.items():
            exporter.warnings.extend(volume_warnings(name, diagnostics))
    cables = cable_diagnostics(compiled_model)
    if cables:
        metrics["cables"] = [
            {**cable, "runtime_verified": False, "backend_runtime": {"physx": "not_run"}}
            for cable in cables
        ]
    rods = rod_diagnostics(compiled_model)
    if rods:
        metrics["rods"] = rods
    # A cord or rod drapes onto the floor when the simulation starts; that settling is its
    # rest, not a fall, so only assets without one are measured.
    measure_support = not (cables or rods)
    metrics["collision_geometry_derivation_enabled"] = bool(include_physical_collisions)
    stage.GetRootLayer().Save()
    _validate_usd_asset(physics_path, backend="generic")

    physx_warnings = _author_physx_layer(
        compiled_model,
        physx_layer_path,
        physics_path,
        exporter._joint_paths,
    )
    if any(rod_self_contact(part) for part in compiled_model.parts):
        physx_stage = Usd.Stage.Open(physx_layer_path.as_posix())
        _author_rod_self_contact(physx_stage, compiled_model, exporter._part_paths)
        physx_stage.GetRootLayer().Save()
    compliant_materials = {
        exporter._physics_materials[material.name].GetPath(): material
        for material in compiled_model.physics_materials
        if material.compliant_contact_stiffness is not None
    }
    if (
        compliant_materials
        or exporter._sdf_collider_paths
        or exporter._decomposition_collider_paths
        or exporter._welded_decomposition_collider_paths
        or exporter._cylinder_collider_paths
    ):
        physx_stage = Usd.Stage.Open(physx_layer_path.as_posix())
        # A hull too oblong for the PhysX GPU pipeline loses its contacts: such a mesh collides as
        # its box or through an SDF. The other meshes of its Part keep the hull budgets they had.
        fallbacks = {
            path: fallback
            for part_paths in exporter._decomposition_collider_paths.values()
            for path in part_paths
            if (fallback := oblong_hull_fallback(physx_stage, path)) is not None
        }
        # Budgets from the authored meshes, before an SDF remesh replaces any of them.
        budgets = {
            name: rigid_part_convex_hull_budgets(physx_stage, part_paths)
            for name, part_paths in exporter._decomposition_collider_paths.items()
        }
        author_physx_sdf_colliders(
            physx_stage,
            [
                *exporter._sdf_collider_paths,
                *sorted(path for path, fallback in fallbacks.items() if fallback == "sdf"),
            ],
        )
        author_physx_bounding_cubes(
            physx_stage,
            sorted(path for path, fallback in fallbacks.items() if fallback == "boundingCube"),
        )
        hull_budgets = asset_convex_hull_budgets(
            {
                **{
                    path: budget
                    for part_budgets in budgets.values()
                    for path, budget in part_budgets.items()
                    if path not in fallbacks
                },
                **dict.fromkeys(
                    exporter._welded_decomposition_collider_paths, WELDED_MAX_CONVEX_HULLS
                ),
            }
        )
        for part_paths in exporter._decomposition_collider_paths.values():
            kept = [path for path in part_paths if path not in fallbacks]
            if kept:
                author_physx_convex_decompositions(physx_stage, kept, max_convex_hulls=hull_budgets)
        author_physx_convex_decompositions(
            physx_stage,
            exporter._welded_decomposition_collider_paths,
            max_convex_hulls=hull_budgets,
        )
        author_physx_cylinder_hulls(physx_stage, exporter._cylinder_collider_paths)
        author_physx_compliant_contacts(physx_stage, compliant_materials)
        physx_stage.GetRootLayer().Save()
    # After the colliders: a body with an SDF collider goes without speculative CCD.
    physx_stage = Usd.Stage.Open(physx_layer_path.as_posix())
    author_physx_speculative_ccd(
        physx_stage,
        [
            exporter._part_paths[part.name]
            for part in compiled_model.parts
            if "usdcraft:flexibleMember" not in part.meta
            and part.name in exporter._part_paths
            and physx_stage.GetPrimAtPath(exporter._part_paths[part.name]).HasAPI(
                UsdPhysics.RigidBodyAPI
            )
        ],
    )
    physx_stage.GetRootLayer().Save()
    newton_warnings = _author_newton_mjc_layer(
        compiled_model,
        newton_mjc_layer_path,
        physics_path,
        exporter._joint_paths,
        notes=exporter.backend_notes,
    )
    metrics["newton_armature_joints"] = author_newton_armatures(
        physx_layer_path, newton_mjc_layer_path
    )
    if iteration_plan:
        metrics["physx_deformable_iterations"] = {
            name: {"iterations": item.iterations, "rule": item.rule}
            for name, item in sorted(iteration_plan.items())
        }
    if exporter._surface_paths:
        for backend, layer_path in (("physx", physx_layer_path), ("newton", newton_mjc_layer_path)):
            backend_stage = Usd.Stage.Open(layer_path.as_posix())
            for part in compiled_model.parts:
                if part.surface_deformable is not None:
                    author_surface_backend(
                        backend_stage,
                        exporter._part_paths[part.name],
                        exporter._surface_paths[part.name],
                        part.surface_deformable,
                        cast(Literal["physx", "newton"], backend),
                        iterations=iteration_plan[part.name].iterations,
                    )
            backend_stage.GetRootLayer().Save()
    if exporter._volumes:
        physx_stage = Usd.Stage.Open(physx_layer_path.as_posix())
        for part in compiled_model.parts:
            if part.volume_deformable is not None:
                render_path, diagnostics = exporter._volumes[part.name]
                diagnostics["solver_iterations"] = iteration_plan[part.name].iterations
                author_volume_physx(
                    physx_stage,
                    exporter._part_paths[part.name],
                    render_path,
                    simulated_properties(
                        cast(VolumeDeformableProperties, part.volume_deformable), diagnostics
                    ),
                    float(diagnostics["surface_volume_m3"]),
                    tuple(exporter._volume_decorations.get(part.name, ())),
                    iterations=iteration_plan[part.name].iterations,
                    resolution=int(diagnostics["resolution"]),
                )
        physx_stage.GetRootLayer().Save()
        newton_stage = Usd.Stage.Open(newton_mjc_layer_path.as_posix())
        newton_tets = {}
        for part in compiled_model.parts:
            if part.volume_deformable is not None:
                newton_tets[part.name] = author_volume_newton(
                    newton_stage,
                    exporter._part_paths[part.name],
                    exporter._volumes[part.name][0],
                    simulated_properties(
                        cast(VolumeDeformableProperties, part.volume_deformable),
                        exporter._volumes[part.name][1],
                    ),
                )
        newton_stage.GetRootLayer().Save()
        metrics["newton_volume_tetrahedra"] = newton_tets
    if exporter._deformable_attachments:
        physx_stage = Usd.Stage.Open(physx_layer_path.as_posix())
        scope = exporter.root_path.AppendChild(ATTACHMENTS_SCOPE)
        linked = []
        for joint in exporter._deformable_attachments:
            deformable, other = exporter._attachment_ends(joint)
            linked.append(
                (
                    exporter._part_paths[deformable],
                    exporter._part_paths[other],
                    exporter._parts_by_name[other].rigid_in_simulation,
                )
            )
            author_attachment_physx(
                physx_stage,
                scope.AppendChild(Tf.MakeValidIdentifier(joint.name)),
                exporter._part_paths[deformable],
                exporter._part_paths[other],
                other_is_rigid=exporter._parts_by_name[other].rigid_in_simulation,
                volume_pair=exporter._volume_pair(deformable, other),
                surface_on_volume=exporter._surface_on_volume(deformable, other),
            )
        newton_stage = Usd.Stage.Open(newton_mjc_layer_path.as_posix())
        newton_scope = exporter.root_path.AppendChild(NEWTON_ATTACHMENTS_SCOPE)
        UsdGeom.Scope.Define(newton_stage, newton_scope)
        newton_attachments = []
        for joint in exporter._deformable_attachments:
            deformable, other = exporter._attachment_ends(joint)
            other_is_rigid = exporter._parts_by_name[other].rigid_in_simulation
            newton_attachments.append(
                author_attachment_newton(
                    newton_stage,
                    newton_scope.AppendChild(Tf.MakeValidIdentifier(joint.name)),
                    exporter._newton_simulation_path(deformable),
                    exporter._part_paths[other],
                    other_is_rigid=other_is_rigid,
                    other_sim=None if other_is_rigid else exporter._newton_simulation_path(other),
                    volume_pair=exporter._volume_pair(deformable, other),
                )
            )
        newton_stage.GetRootLayer().Save()
        metrics["newton_attachments"] = newton_attachments
        exporter.warnings.extend(
            linked_deformable_findings(physx_stage, filter_linked_deformables(physx_stage, linked))
        )
        filter_pinned_contacts(physx_stage, linked, exporter.warnings)
        filter_assembly_sunk_contacts(physx_stage, linked)
        # PhysX only: Newton and URDF keep the authored mass and inertia.
        for name, item in exporter.pin_inertia.items():
            api = UsdPhysics.MassAPI.Apply(physx_stage.GetPrimAtPath(exporter._part_paths[name]))
            scale = item["physx_mass_kg"] / item["mass_kg"]
            if scale > 1.0:
                api.CreateMassAttr(item["physx_mass_kg"])
            if item["physx_inertia_kg_m2"] is not None:
                # PhysX scales a derived inertia with the mass, an authored one it does not.
                inertia = item["physx_inertia_kg_m2"] * scale
                api.CreateDiagonalInertiaAttr(Gf.Vec3f(inertia, inertia, inertia))
        physx_stage.GetRootLayer().Save()
    if exporter._surface_paths:
        # On the PhysX layer, after the contact filters: a filtered pair has no contact to fight.
        physx_stage = Usd.Stage.Open(physx_layer_path.as_posix())
        surface_layers = {
            name: (exporter._part_paths[name], path)
            for name, path in exporter._surface_paths.items()
        }
        rigid_bodies = {
            part.name: exporter._part_paths[part.name]
            for part in compiled_model.parts
            if part.name in exporter._part_paths
            and physx_stage.GetPrimAtPath(exporter._part_paths[part.name]).HasAPI(
                UsdPhysics.RigidBodyAPI
            )
        }
        if raised := raise_impact_contact_offsets(physx_stage, surface_layers, rigid_bodies):
            metrics["surface_impact_contact_offsets"] = raised
            physx_stage.GetRootLayer().Save()
        gaps = surface_rigid_gaps(
            physx_stage,
            surface_layers,
            rigid_bodies,
            [
                (
                    exporter._part_paths[deformable],
                    exporter._part_paths[other],
                    exporter._parts_by_name[other].rigid_in_simulation,
                )
                for deformable, other in map(
                    exporter._attachment_ends, exporter._deformable_attachments
                )
            ],
        )
        if any(item["close_nodes"] for item in gaps):
            metrics["surface_rigid_gaps"] = [item for item in gaps if item["close_nodes"]]
        exporter.warnings.extend(surface_rigid_gap_findings(gaps))
    if liquids:
        physx_stage = Usd.Stage.Open(physx_layer_path.as_posix())
        author_liquids_physx(
            physx_stage,
            exporter.root_path,
            [(liquid, points, info["mass_kg"]) for liquid, points, info in liquids],
            dry={
                liquid.name: [Sdf.Path(path) for path in info.get("dry_deformable_prims", ())]
                for liquid, _, info in liquids
            },
        )
        physx_stage.GetRootLayer().Save()
        newton_stage = Usd.Stage.Open(newton_mjc_layer_path.as_posix())
        author_liquids_newton(
            newton_stage,
            exporter.root_path,
            [(liquid, points, info["mass_kg"]) for liquid, points, info in liquids],
        )
        newton_stage.GetRootLayer().Save()
    _author_asset_interface(
        interface_path,
        physics_path=physics_path,
        physx_path=physx_layer_path,
        newton_mjc_path=newton_mjc_layer_path,
    )

    # Distribution entrypoints are deliberately flattened. This keeps the
    # direct-file contract for PhysX and prevents a copied Newton entry from
    # becoming invalid when its sidecars are omitted. The modular source layers
    # remain alongside them for Asset Structure 3.0 inspection and tuning.
    _flatten_layer_stack(physx_layer_path, usdc_path)
    _flatten_layer_stack(newton_mjc_layer_path, newton_usdc_path)
    physx_checks = _validate_usd_asset(usdc_path, backend="physx")
    if measure_support:
        # The flattened entry composes the geometry a volume's body surface lives in.
        draping = frozenset(
            str(surface["part"])
            for surface in cast(list[dict[str, Any]], metrics.get("surface_deformables", []))
            if not surface["diagnostics"]["physx_solver"]["self_supporting"]
        )
        support = rest_support(
            Usd.Stage.Open(usdc_path.as_posix()), exporter._part_paths, draping=draping
        )
        if support is not None:
            metrics["rest_support"] = support
            warning = rest_support_warning(support)
            if warning is not None:
                exporter.warnings.append(warning)
    newton_checks = _validate_usd_asset(newton_usdc_path, backend="newton")
    _validate_usd_asset(interface_path, backend="physx")
    _validate_asset_interface_variants(interface_path)

    with _filtered_native_stderr(_USDZ_PACKAGING_NOISE):
        packaged = UsdUtils.CreateNewUsdzPackage(
            Sdf.AssetPath(usdc_path.as_posix()), usdz_path.as_posix()
        )
    if not packaged:
        raise RuntimeError(f"Failed to create USDZ package: {usdz_path}")
    _validate_usd_asset(usdz_path, backend="physx")

    metrics["asset_structure"] = {
        "version": "3.0",
        "profile": "minimal_shared_physics",
        "entrypoints_flattened": True,
        "interface_usd": "isaac/asset.usda",
        "layers": {
            "physics": "isaac/physics.usdc",
            "physx": "isaac/physx.usda",
            "newton_mjc": "isaac/mujoco.usda",
        },
    }
    metrics["backend_validation"] = {
        "physx": {
            "status": "success",
            "checks": list(physx_checks),
            "runtime_status": "not_run",
        },
        "newton": {
            "status": "success",
            "checks": list(newton_checks),
            "runtime_status": "not_run",
        },
    }
    return UsdExportResult(
        usdc_path=usdc_path,
        usdz_path=usdz_path,
        warnings=tuple(exporter.warnings + physx_warnings + newton_warnings),
        metrics=metrics,
        newton_usdc_path=newton_usdc_path,
        notes=tuple(exporter.backend_notes.render()),
        asset_structure_paths={
            "interface": interface_path,
            "physics": physics_path,
            "physx": physx_layer_path,
            "newton_mjc": newton_mjc_layer_path,
        },
    )


# ``UsdUtils.CreateNewUsdzPackage`` relocates texture dependencies into numbered package
# directories (``0/decal_x.png``) and, while rewriting the references, OpenUSD prints one
# ``_EnqueueDependency ... Failed to resolve reference @0/...@`` warning per texture to the
# process stderr. The package is complete and validated afterwards, so that native noise is
# filtered out of stderr; every other native line is re-emitted unchanged.
_USDZ_PACKAGING_NOISE = re.compile(r"_EnqueueDependency|Failed to resolve reference @\d+/")


@contextlib.contextmanager
def _filtered_native_stderr(noise: re.Pattern[str]):
    """Capture fd 2 for the block and re-emit only lines that do not match ``noise``."""

    try:
        sys.stderr.flush()
        saved_fd = os.dup(2)
    except (OSError, ValueError):
        yield
        return
    with tempfile.TemporaryFile(mode="w+b") as capture:
        os.dup2(capture.fileno(), 2)
        try:
            yield
        finally:
            try:
                sys.stderr.flush()
            except (OSError, ValueError):
                pass
            os.dup2(saved_fd, 2)
            os.close(saved_fd)
            capture.seek(0)
            text = capture.read().decode("utf-8", errors="replace")
            kept = [line for line in text.splitlines() if line and not noise.search(line)]
            if kept:
                os.write(2, ("\n".join(kept) + "\n").encode("utf-8"))


# CAD tessellation (cadquery/OCC fillets and chamfers) leaves zero-area sliver triangles that are
# not stitched to their neighbours. Splitting a collision mesh into connected components turns
# each sliver into its own single-triangle collider, which the Newton backend rejects as planar.
# Slivers carry no collision volume, so they are dropped before authoring; anything larger stays
# and is reported by the backend validators.
_COLLIDER_SLIVER_MAX_EXTENT_M = 0.005
_COLLIDER_SLIVER_MAX_AREA_M2 = 1e-5
_COLLIDER_PLANAR_RANK_TOL = 1e-9


def _is_collider_sliver(component: trimesh.Trimesh) -> bool:
    """True for a component too small and flat to bound any collision volume."""

    vertices = np.asarray(component.vertices, dtype=float)
    if len(vertices) == 0:
        return True
    extent = float(np.max(np.ptp(vertices, axis=0))) if len(vertices) > 1 else 0.0
    area = float(component.area) if len(component.faces) else 0.0
    if len(vertices) < 4:
        return extent <= _COLLIDER_SLIVER_MAX_EXTENT_M or area <= _COLLIDER_SLIVER_MAX_AREA_M2
    centered = vertices - vertices.mean(axis=0)
    planar = np.linalg.matrix_rank(centered, tol=_COLLIDER_PLANAR_RANK_TOL) < 3
    return planar and (
        extent <= _COLLIDER_SLIVER_MAX_EXTENT_M or area <= _COLLIDER_SLIVER_MAX_AREA_M2
    )


# Surface relief (crumbs, sprinkles, rivet heads, grit) is often authored as thousands of separate
# small islands resting on a body. Each island would become its own collider and simulator scene
# setup stalls (a crumb-coated bun exported 3989 colliders), while the body's own
# collider already carries the contact. Such islands export visual-only, but only as a coating:
# more of them than the collider budget. A few small islands are more likely features that work
# (a clip's retaining hook, a clasp gate's lever) and stay. Parts that receive or insert keep
# every island: a small pin or key can be what guides an insertion.
_RELIEF_MAX_EXTENT_M = 0.004
_RELIEF_CONTACT_TOLERANCE_M = 0.0005
# A rod within this distance of a receiving part's rest colliders rests in or passes through it.
_ROD_REST_CONTACT_M = 0.001
_PART_COLLIDER_BUDGET = 64


def _surface_relief_keys(
    pieces: list[tuple[Any, trimesh.Trimesh]], *, min_count: int = _PART_COLLIDER_BUDGET + 1
) -> list[Any]:
    """Keys of the pieces that coat a larger piece of the same Part as surface relief.

    A piece is relief when it spans at most ``_RELIEF_MAX_EXTENT_M`` and its centroid lies within
    half its extent plus ``_RELIEF_CONTACT_TOLERANCE_M`` of the surface of the Part's larger pieces.
    Fewer than ``min_count`` relief pieces are not a coating and none is returned. A Part made only
    of small pieces has no body to rest on and keeps them all.
    """

    extents = [
        float(np.max(np.ptp(np.asarray(piece.vertices, dtype=float), axis=0)))
        if len(piece.vertices)
        else 0.0
        for _key, piece in pieces
    ]
    bodies = [
        piece for (_key, piece), extent in zip(pieces, extents) if extent > _RELIEF_MAX_EXTENT_M
    ]
    small = [
        (key, piece, extent)
        for (key, piece), extent in zip(pieces, extents)
        if extent <= _RELIEF_MAX_EXTENT_M and len(piece.vertices)
    ]
    if not bodies or not small:
        return []
    body = trimesh.util.concatenate(bodies)
    centroids = np.array(
        [np.asarray(piece.vertices, dtype=float).mean(axis=0) for _, piece, _ in small]
    )
    _closest, distances, _triangles = trimesh.proximity.closest_point(body, centroids)
    relief = [
        key
        for (key, _piece, extent), distance in zip(small, distances)
        if float(distance) <= extent / 2 + _RELIEF_CONTACT_TOLERANCE_M
    ]
    return relief if len(relief) >= min_count else []


# PhysX cooks no GPU convex hull for an oblong shape and falls back to CPU collision, which the
# GPU pipeline does not collide: a 2 mm, 25 cm tortilla with a convexHull collider fell through
# the table. Measured with Kit 6.2: a 25 cm disc cooked at 2.5 mm thick
# and failed at 2 mm, a 25 cm square cooked at 3 mm and failed at 2.5 mm (thinnest over longest
# principal extent about 0.8 %); this keeps a margin.
OBLONG_HULL_MIN_SHARE = 0.012


def _oblong_hull(prim: Usd.Prim) -> bool:
    """Whether a mesh's thinnest principal extent is under OBLONG_HULL_MIN_SHARE of its longest."""
    points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get() or [], dtype=float)
    if len(points) < 4:
        return False
    centred = points - points.mean(0)
    _, _, axes = np.linalg.svd(centred, full_matrices=False)
    extents = np.ptp(centred @ axes.T, axis=0)
    return bool(extents.max() > 0 and extents.min() < OBLONG_HULL_MIN_SHARE * extents.max())


def _split_collision_components(
    tri: trimesh.Trimesh, *, label: str, warnings: list[str]
) -> list[trimesh.Trimesh]:
    """Split a collision mesh into connected components after stitching shared vertices,
    dropping tessellation slivers that cannot bound volume."""

    stitched = tri.copy()
    stitched.merge_vertices()
    components = list(stitched.split(only_watertight=False))
    if not components:
        return []
    kept = [component for component in components if not _is_collider_sliver(component)]
    dropped = len(components) - len(kept)
    if dropped and kept:
        warnings.append(
            f"Collision mesh {label!r}: dropped {dropped} zero-volume sliver component(s) left "
            "by tessellation; they carry no collision volume."
        )
        return kept
    return components


def _flatten_layer_stack(source: Path, destination: Path) -> None:
    stage = Usd.Stage.Open(source.as_posix())
    if stage is None:
        raise ValidationError(f"USD layer stack cannot be opened: {source}")
    # All Asset Structure layers intentionally live beside isaac/textures.
    # Preserve their authored relative paths instead of allowing flattening to
    # rewrite them to machine-local absolute paths.
    flattened = UsdUtils.FlattenLayerStack(stage, lambda _layer, asset_path: asset_path)
    if not flattened.Export(destination.as_posix()):
        raise RuntimeError(f"Failed to flatten USD layer stack to {destination}")


# Material prim names the exporter makes up rather than takes from the model.
_EXPORTER_MATERIAL_NAME = re.compile(r"(EmbeddedMaterial|InlineMaterial|Material)(_\d+)?")


def _semantic_label(prim: Usd.Prim, taxonomy: str, names: list[str]) -> None:
    """Apply ``SemanticsLabelsAPI:<taxonomy>`` with the snake_case names as spaced words."""

    words = [" ".join(part for part in str(name).split("_") if part) for name in names]
    labels = list(dict.fromkeys(word.strip() for word in words if word.strip()))
    if labels:
        UsdSemantics.LabelsAPI.Apply(prim, taxonomy).CreateLabelsAttr(Vt.TokenArray(labels))


def _bind_material(
    prim: Usd.Prim,
    material: UsdShade.Material,
    *,
    purpose: str | None = None,
) -> None:
    binding = UsdShade.MaterialBindingAPI.Apply(prim)
    if purpose is None:
        binding.Bind(material)
    else:
        binding.Bind(material, UsdShade.Tokens.weakerThanDescendants, purpose)


def _set_origin(xform: UsdGeom.Xform, origin: Origin) -> None:
    if any(abs(float(value)) > 1e-15 for value in origin.xyz):
        xform.AddTranslateOp().Set(Gf.Vec3d(*(float(value) for value in origin.xyz)))
    if any(abs(float(value)) > 1e-15 for value in origin.rpy):
        xform.AddOrientOp().Set(_gf_quatf(Rotation.from_euler("xyz", origin.rpy)))


def _set_world_transform(xform: UsdGeom.Xform, matrix: np.ndarray) -> None:
    translation = matrix[:3, 3]
    rotation = Rotation.from_matrix(matrix[:3, :3])
    if np.linalg.norm(translation) > 1e-15:
        xform.AddTranslateOp().Set(Gf.Vec3d(*(float(value) for value in translation)))
    if rotation.magnitude() > 1e-15:
        xform.AddOrientOp().Set(_gf_quatf(rotation))


def _coerce_unit_scalar(value: Any) -> float | None:
    """Best-effort convert a glTF PBR factor to a clamped [0, 1] float.

    Returns ``None`` when the value is absent or not a finite number so that an
    unusual source material never aborts the whole export.
    """
    if value is None:
        return None
    try:
        scalar = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(scalar):
        return None
    return float(min(1.0, max(0.0, scalar)))


_FEATURE_FAMILY = "usdcraft_feature"


def _region_contains(region: Any, points: np.ndarray) -> np.ndarray:
    offset = points - np.asarray(region.center, dtype=float)
    shape = getattr(region.shape, "value", region.shape)
    if shape == "box":
        return np.all(np.abs(offset) <= 0.5 * np.asarray(region.size, dtype=float) + 1e-12, axis=1)
    if shape == "sphere":
        return np.linalg.norm(offset, axis=1) <= region.radius + 1e-12
    axis = np.asarray(region.axis, dtype=float)
    along = offset @ axis
    radial = np.linalg.norm(offset - np.outer(along, axis), axis=1)
    return (np.abs(along) <= 0.5 * region.length + 1e-12) & (radial <= region.radius + 1e-12)


# A pick point farther than this from its part's surface is not on it (a handle bar's axis lies
# within its radius of the surface).
PICK_SURFACE_GAP_M = 0.02
# A hang point farther than this from its part's surface is not on it (a ring's hang point lies
# inside it, up to its inner radius from the metal; a dress declared hanging 40 cm above its
# shoulders).
HANG_SURFACE_GAP_M = 0.05
# A dynamic surface a pick takes carries at most this many times its own mass: a 0.04 g calyx
# lifting a 15 g strawberry tore at any modulus, while across 318 compiled assets every other
# gripped surface carried under 190 times its mass and held.
PICK_SURFACE_LOAD = 100.0


def _part_surface_gap(part_prim: Usd.Prim, cache: UsdGeom.XformCache, point: Any) -> float | None:
    """The distance from ``point`` (part frame) to the nearest surface of the part's meshes, or
    to the bounds of its other gprims; None when the part has no geometry."""

    target = np.asarray(point, dtype=float)
    best: float | None = None
    for prim in Usd.PrimRange(part_prim):
        if not prim.IsA(UsdGeom.Gprim) or not prim.IsActive():
            continue
        part_from_prim, _ = cache.ComputeRelativeTransform(prim, part_prim)
        matrix = np.array(part_from_prim, dtype=float).T
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            points = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=float)
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=int)
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=int)
            if not len(points) or not len(counts):
                continue
            world = points @ matrix[:3, :3].T + matrix[:3, 3]
            starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
            # Fan-triangulate every face: corner 0 with each later pair of corners.
            first = np.repeat(starts, np.maximum(counts - 2, 0))
            step = np.arange(len(first)) - np.repeat(
                np.cumsum(np.maximum(counts - 2, 0)) - np.maximum(counts - 2, 0),
                np.maximum(counts - 2, 0),
            )
            if not len(first):
                continue
            fans = np.stack(
                [indices[first], indices[first + step + 1], indices[first + step + 2]], axis=1
            )
            triangles = world[fans]
            # Only triangles that can hold the nearest point: a corner within the nearest corner's
            # distance plus the longest edge.
            corner = np.linalg.norm(triangles - target, axis=2).min(1)
            edge = float(np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2).max())
            triangles = triangles[corner <= corner.min() + edge]
            closest = trimesh.triangles.closest_point(
                triangles, np.tile(target, (len(triangles), 1))
            )
            gap = float(np.linalg.norm(closest - target, axis=1).min())
        else:
            extent = UsdGeom.Boundable(prim).ComputeExtent(Usd.TimeCode.Default())
            if not extent:
                continue
            low, high = np.asarray(extent[0], dtype=float), np.asarray(extent[1], dtype=float)
            corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
            box = np.where(corners, high, low) @ matrix[:3, :3].T + matrix[:3, 3]
            gap = float(np.linalg.norm(np.clip(target, box.min(0), box.max(0)) - target))
        best = gap if best is None else min(best, gap)
    return best


def _feature_prim(
    prim: Usd.Prim,
    part_prim: Usd.Prim,
    cache: UsdGeom.XformCache,
    regions: tuple[Any, ...],
    subset_name: str,
    *,
    authored_points: np.ndarray | None = None,
) -> dict[str, object] | None:
    """The feature's share of one authored gprim, adding a face subset to a mesh when needed.

    ``authored_points`` replace the mesh's points for a surface whose rest shape was wrinkled.
    """

    if not prim.IsA(UsdGeom.Gprim):
        return None
    part_from_prim, _ = cache.ComputeRelativeTransform(prim, part_prim)
    matrix = np.array(part_from_prim, dtype=float).T  # Gf matrices are row-vector
    path = prim.GetPath().pathString
    if not prim.IsA(UsdGeom.Mesh):
        if regions:
            center = matrix[:3, 3][None, :]
            if not any(bool(_region_contains(region, center)[0]) for region in regions):
                return None
        return {"path": path, "subset": None, "face_count": None}
    mesh = UsdGeom.Mesh(prim)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], dtype=int)
    if not regions:
        return {"path": path, "subset": None, "face_count": int(len(counts))}
    # Regions on a dynamic surface address its rest shape, not its folded start state.
    rest = prim.GetAttribute("omniphysics:restShapePoints")
    points = (
        authored_points
        if authored_points is not None
        else np.asarray(
            (rest.Get() if rest else None) or mesh.GetPointsAttr().Get() or [], dtype=float
        )
    )
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=int)
    if not len(counts) or not len(points):
        return None
    world = points @ matrix[:3, :3].T + matrix[:3, 3]
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    centers = np.add.reduceat(world[indices], starts) / counts[:, None]
    inside = np.zeros(len(counts), dtype=bool)
    for region in regions:
        inside |= _region_contains(region, centers)
    selected = np.flatnonzero(inside)
    if not len(selected):
        return None
    UsdGeom.Subset.CreateGeomSubset(
        mesh,
        subset_name,
        UsdGeom.Tokens.face,
        Vt.IntArray([int(item) for item in selected]),
        _FEATURE_FAMILY,
        UsdGeom.Tokens.unrestricted,
    )
    return {"path": path, "subset": subset_name, "face_count": int(len(selected))}


def _origin_matrix(origin: Origin) -> np.ndarray:
    result = np.eye(4, dtype=float)
    result[:3, :3] = Rotation.from_euler("xyz", origin.rpy).as_matrix()
    result[:3, 3] = np.asarray(origin.xyz, dtype=float)
    return result


def _author_rod_joint(prim: Usd.Prim, spring: dict[str, Any], cone_deg: float) -> None:
    """A rod joint as a D6: translations locked, bending (rotY, rotZ) and twisting (rotX) springs.

    The joint X axis runs along the rod, which PhysX articulations treat as the twist axis.
    Angular drive stiffness and damping are per degree.
    """

    for axis in ("transX", "transY", "transZ"):
        limit = UsdPhysics.LimitAPI.Apply(prim, axis)
        limit.CreateLowAttr(1.0)
        limit.CreateHighAttr(-1.0)  # low > high locks the axis
    per_degree = math.pi / 180.0
    for axis, stiffness, damping in (
        ("rotX", spring["twist_stiffness_n_m_rad"], spring["twist_damping_n_m_s_rad"]),
        ("rotY", spring["bend_stiffness_n_m_rad"], spring["bend_damping_n_m_s_rad"]),
        ("rotZ", spring["bend_stiffness_n_m_rad"], spring["bend_damping_n_m_s_rad"]),
    ):
        if axis != "rotX":
            limit = UsdPhysics.LimitAPI.Apply(prim, axis)
            limit.CreateLowAttr(-cone_deg)
            limit.CreateHighAttr(cone_deg)
        drive = UsdPhysics.DriveAPI.Apply(prim, axis)
        drive.CreateTypeAttr(UsdPhysics.Tokens.force)
        drive.CreateTargetPositionAttr(0.0)
        drive.CreateStiffnessAttr(float(stiffness) * per_degree)
        drive.CreateDampingAttr(float(damping) * per_degree)
    prim.SetCustomDataByKey("usdcraft:rodJoint", dict(spring))


def _rotation_x_to_axis(axis: tuple[float, float, float]) -> Rotation:
    target = np.asarray(axis, dtype=float)
    magnitude = float(np.linalg.norm(target))
    if magnitude <= 1e-12:
        raise ValidationError("Articulation axis must be non-zero")
    target /= magnitude
    source = np.array([1.0, 0.0, 0.0], dtype=float)
    dot = float(np.clip(np.dot(source, target), -1.0, 1.0))
    if dot > 1.0 - 1e-12:
        return Rotation.identity()
    if dot < -1.0 + 1e-12:
        return Rotation.from_rotvec(np.array([0.0, 0.0, math.pi]))
    cross = np.cross(source, target)
    cross /= np.linalg.norm(cross)
    return Rotation.from_rotvec(cross * math.acos(dot))


def _gf_quatf(rotation: Rotation) -> Gf.Quatf:
    x, y, z, w = rotation.as_quat()
    return Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z)))


def _base_mode(value: BaseMode | str) -> BaseMode:
    return value if isinstance(value, BaseMode) else BaseMode(str(value))


def _body_model(part: Part) -> BodyModel:
    value = part.body_model
    return value if isinstance(value, BodyModel) else BodyModel(str(value))


def _unique_filename(name: str, used: set[str]) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", Path(name).name) or "texture.png"
    stem = Path(safe).stem
    suffix = Path(safe).suffix
    candidate = safe
    index = 2
    while candidate in used:
        candidate = f"{stem}_{index}{suffix}"
        index += 1
    used.add(candidate)
    return candidate


__all__ = ["UsdExportResult", "export_object_to_usd"]


# A holder whose lowest point is this close to a sheet's lowest point stands on the ground with it
# (a structured bag's frame), so it holds the sheet up without a scene fixing it.
_HOLDER_GROUND_TOLERANCE_M = 0.02
# How close a hanging sheet's nodes come to a mounted rod's bounds to hang from it [m].
_HANGING_CONTACT_M = 0.01


def surface_holders(exporter: _UsdObjectExporter) -> dict[str, float]:
    """The extent of the largest rigid Part attached to each dynamic surface that can hold it up
    (a frame, rib, brim or hanger can hold a sheet up; a zipper pull cannot). A holder that does
    not stand on the ground with the sheet holds it only when a scene fixes it: a declared mount
    or a part rigidly joined to one (a curtain rod); a floating rod falls with its curtain."""

    stage = exporter.stage
    bounds = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy]
    )
    mounted = _mounted_parts(exporter.model)
    lowest = {
        name: float(_world_points(stage.GetPrimAtPath(path))[:, 2].min())
        for name, path in exporter._surface_paths.items()
    }
    held_by: dict[str, float] = {}
    for joint in exporter._deformable_attachments:
        # Either end may be the surface: a cover bonded onto a foam volume is held by the volume
        # whichever of the two the Author made the parent.
        for deformable, other in ((joint.parent, joint.child), (joint.child, joint.parent)):
            if deformable not in lowest:
                continue
            if other in exporter._surface_paths or other not in exporter._part_paths:
                continue
            box = bounds.ComputeWorldBound(stage.GetPrimAtPath(exporter._part_paths[other]))
            extent = box.ComputeAlignedRange()
            standing = extent.GetMin()[2] <= lowest[deformable] + _HOLDER_GROUND_TOLERANCE_M
            if not standing and other not in mounted:
                continue
            held_by[deformable] = max(held_by.get(deformable, 0.0), max(extent.GetSize()))
    # A sheet hung over a mounted rod or hook it touches (a rod-pocket curtain) hangs from it
    # without an attachment.
    for other in sorted(mounted):
        if other in exporter._surface_paths or other not in exporter._part_paths:
            continue
        box = bounds.ComputeWorldBound(stage.GetPrimAtPath(exporter._part_paths[other]))
        extent = box.ComputeAlignedRange()
        low = np.asarray(extent.GetMin(), dtype=float) - _HANGING_CONTACT_M
        high = np.asarray(extent.GetMax(), dtype=float) + _HANGING_CONTACT_M
        for surface, path in exporter._surface_paths.items():
            points = _world_points(stage.GetPrimAtPath(path))
            if np.any(np.all((points >= low) & (points <= high), axis=1)):
                held_by[surface] = max(held_by.get(surface, 0.0), max(extent.GetSize()))
    return held_by


def _mounted_parts(model: Any) -> set[str]:
    """The declared mounts and every Part a non-FLOATING joint between rigid Parts ties to one:
    what stays where it was authored once a scene fixes the mounts."""

    mounts = set(getattr(model, "mounts", {}) or {})
    if not mounts:
        return set()
    rigid = {part.name for part in model.parts if part.rigid_in_simulation}
    neighbours: dict[str, set[str]] = {}
    for joint in model.articulations:
        if _joint_type(joint) == ArticulationType.FLOATING:
            continue
        if joint.parent in rigid and joint.child in rigid:
            neighbours.setdefault(joint.parent, set()).add(joint.child)
            neighbours.setdefault(joint.child, set()).add(joint.parent)
    seen, stack = set(mounts), list(mounts)
    while stack:
        for other in neighbours.get(stack.pop(), ()):
            if other not in seen:
                seen.add(other)
                stack.append(other)
    return seen


# Isaac Sim 6.0.1: with segment self-contact, a 1 m bicycle chain piled, dropped,
# lifted and pulled out of its pile with no segments passing through each other once segments
# two apart and a fitting and its first two segments were filtered and the capsules took a 5 mm
# contact offset; 44 runs of chains, noodles and an earbud lead showed no runaway and no energy
# rise, at about twice the step time.
ROD_SELF_CONTACT_OFFSET_M = 0.005
ROD_SELF_CONTACT_NEIGHBOURS = 2


def _author_rod_self_contact(stage: Usd.Stage, model: Any, part_paths: dict[str, Sdf.Path]) -> None:
    """For each rod with ``self_contact``: filter contact between segments up to
    ROD_SELF_CONTACT_NEIGHBOURS apart and between each fitting and its nearest segments, and give
    the segment capsules a contact offset of at least ROD_SELF_CONTACT_OFFSET_M and no rest
    offset."""

    from .cable import cable_segments

    members = sorted(
        {
            str(part.meta["usdcraft:flexibleMember"])
            for part in model.parts
            if rod_self_contact(part)
        }
    )
    parents = {joint.child: joint.parent for joint in model.articulations}
    for name in members:
        segments = [part for part, _, _ in cable_segments(model, name)]
        chain: list[str | None] = [parents.get(segments[0].name)]
        chain += [part.name for part in segments]
        end = next(
            (
                joint.child
                for joint in model.articulations
                if joint.parent == segments[-1].name
                and joint.meta.get("usdcraft:flexibleMember") == name
            ),
            None,
        )
        closure = segments[-1].meta.get("usdcraft:rodClosure")
        if end is None and isinstance(closure, dict):
            end = str(closure["part"])
        chain.append(end)
        for i, first in enumerate(chain):
            if first is None:
                continue
            for second in chain[i + 1 : i + 1 + ROD_SELF_CONTACT_NEIGHBOURS]:
                if second is None or second == first:
                    continue
                UsdPhysics.FilteredPairsAPI.Apply(
                    stage.OverridePrim(part_paths[first])
                ).CreateFilteredPairsRel().AddTarget(part_paths[second])
        radius = float(cast(dict[str, Any], segments[0].meta["usdcraft:cable"])["radius_m"])
        for part in segments:
            for prim in Usd.PrimRange(stage.GetPrimAtPath(part_paths[part.name])):
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                collider = stage.OverridePrim(prim.GetPath())
                _apply_api_schema_token(collider, "PhysxCollisionAPI")
                collider.CreateAttribute(
                    "physxCollision:contactOffset", Sdf.ValueTypeNames.Float, custom=False
                ).Set(max(radius, ROD_SELF_CONTACT_OFFSET_M))
                collider.CreateAttribute(
                    "physxCollision:restOffset", Sdf.ValueTypeNames.Float, custom=False
                ).Set(0.0)
