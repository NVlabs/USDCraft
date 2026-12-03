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

"""Write training-ready interaction annotations for one compiled asset.

Output directory layout::

    interaction_annotations.json   # declared operations and features a simulation pipeline reads
    interaction_preview.usda       # optional overlay: the asset plus guide-purpose pose markers

The annotations are derived data. They never modify the asset's USD, a canonical record or its
materialization, model no particular robot or gripper, and do not claim simulator success. They
carry only what a consuming simulation/training pipeline reads (schema v6).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, Vt

from usdcraft.training import ANNOTATIONS_FILE, SCHEMA, SCHEMA_VERSION
from usdcraft.training.features import read_declared_features, resolve_features
from usdcraft.training.geometry import AssetGeometry, load_asset_geometry
from usdcraft.training.interactions import (
    cable_length,
    lifted_mass,
    read_declared_interactions,
    resolve_interactions,
)

PREVIEW_FILE = "interaction_preview.usda"
_PREVIEW_APPROACH_M = 0.05


@dataclass(frozen=True)
class AnnotationResult:
    output_dir: Path
    annotations_path: Path
    preview_path: Path | None
    interaction_count: int
    warnings: tuple[str, ...]


def _round(values: Any, digits: int = 6) -> list[float]:
    return [round(float(value), digits) for value in values]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _root_declaration(stage: Usd.Stage, key: str) -> Any:
    root = stage.GetDefaultPrim()
    payload = root.GetCustomDataByKey(key) if root else None
    return json.loads(str(payload)) if payload else None


def _symmetry(stage: Usd.Stage) -> dict[str, Any] | None:
    """The declared order of rotational symmetry about the root +Z axis, or None."""

    declared = _root_declaration(stage, "usdcraft:symmetry")
    if not isinstance(declared, dict):
        return None
    return {"order": declared.get("order")}


def _liquids(stage: Usd.Stage) -> list[dict[str, Any]]:
    """The liquids held in containers: PhysX fluid particle sets in the asset frame."""

    declared = _root_declaration(stage, "usdcraft:liquids")
    keys = (
        "name",
        "liquid",
        "container",
        "container_prim",
        "particles_prim",
        "particle_system_prim",
        "particle_count",
        "particle_spacing_m",
        "volume_m3",
        "mass_kg",
        "fill",
        "surface_height_m",
    )
    return [
        {key: item.get(key) for key in keys} for item in declared or () if isinstance(item, dict)
    ]


def _flexibles(geometry: AssetGeometry) -> list[dict[str, Any]]:
    """The asset's dynamic flexible members: cables of rigid segments, surfaces and volumes."""

    bodies = {link.prim_path: link.name for link in geometry.links}
    documents: list[dict[str, Any]] = []
    for member in geometry.flexibles:
        if member.get("type") != "cable":
            continue
        segments = [bodies.get(str(path)) for path in member.get("segment_prims") or ()]
        name = str(member.get("name"))
        length = cable_length(geometry, name)
        masses = [
            link.mass for link in geometry.links if link.name in segments and link.mass is not None
        ]
        documents.append(
            {
                "name": name,
                "type": "cable",
                "representation": member.get("representation"),
                "prim_path": None,
                "mass_kg": round(float(sum(masses)), 6) if len(masses) == len(segments) else None,
                "segments": segments,
                "joints": [
                    str(path).rsplit("/", 1)[-1] for path in member.get("joint_prims") or ()
                ],
                "length_m": None if length is None else round(length, 6),
            }
        )
    for surface in geometry.surfaces:
        volume = surface.representation == "volume_deformable"
        documents.append(
            {
                "name": surface.name,
                "type": "volume" if volume else "surface",
                "representation": surface.representation,
                "prim_path": surface.prim_path,
                "mass_kg": None if surface.mass is None else round(surface.mass, 6),
            }
        )
    return documents


def build_annotations(
    usd_path: Path, *, record_id: str | None = None
) -> tuple[dict[str, Any], AssetGeometry]:
    """The annotation document and the geometry it was read from."""

    geometry = load_asset_geometry(usd_path)
    stage = Usd.Stage.Open(str(usd_path))
    declarations = read_declared_interactions(str(usd_path))
    interactions, interaction_warnings = resolve_interactions(geometry, declarations)
    links = []
    for link in geometry.links:
        center = link.center_of_mass()
        lifted = lifted_mass(geometry, link)
        body_from_root = np.linalg.inv(link.root_from_link)
        links.append(
            {
                "body": link.name,
                "center_of_mass_in_body_m": None if center is None else _round(center),
                "lifted_center_of_mass_in_body_m": None
                if lifted is None
                else _round(
                    body_from_root[:3, :3] @ np.array(lifted.center) + body_from_root[:3, 3]
                ),
            }
        )

    warnings = list(geometry.warnings) + interaction_warnings
    if not declarations:
        warnings.append(
            "The asset declares no interactions; declare them in model.py with "
            "object_model.interaction(...)."
        )
    for interaction in interactions:
        warnings.extend(
            f"interaction {interaction['name']!r}: {issue}" for issue in interaction["issues"]
        )
    features = resolve_features(
        stage,
        geometry,
        read_declared_features(stage),
        {str(entry.get("name")) for entry in declarations},
    )
    for feature in features:
        warnings.extend(f"feature {feature['name']!r}: {issue}" for issue in feature["issues"])

    document: dict[str, Any] = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "source": {
            "record_id": record_id,
            "usd_file": usd_path.name,
            "usd_sha256": _sha256(usd_path),
        },
        "conventions": {
            "units": "meter, radian",
            "up_axis": geometry.up_axis,
            "meters_per_unit": geometry.meters_per_unit,
            "pose_frame": (
                "interactions: the frame of the body each names (`body`); feature bounds: the "
                "body frame of a rigid feature, the rest frame of a surface or volume mesh, and "
                "the frame of `target.aabb_body` for a cable"
            ),
            "pose": (
                "position_m is where the operation acts; approach_axis the direction an end "
                "effector or object travels at contact"
            ),
            "end_effector": "none assumed; consumers decide which poses their hardware executes",
        },
        # ``liquids`` appears only for an asset that holds one, so other documents are unchanged.
        "asset": {
            "links": links,
            "flexibles": _flexibles(geometry),
            **({"liquids": liquids} if (liquids := _liquids(stage)) else {}),
        },
        "interactions": interactions,
        "features": features,
        "symmetry": _symmetry(stage),
        "warnings": warnings,
    }
    return document, geometry


def extent_outline(
    point: np.ndarray, approach: np.ndarray, extent: dict[str, Any] | None
) -> list[np.ndarray]:
    """The closed outline of an annotated extent in the body frame, in the plane across
    ``approach`` (a rectangle's in-plane orientation is not annotated)."""

    if not extent:
        return []
    normal = approach / max(float(np.linalg.norm(approach)), 1e-12)
    helper = np.array([0.0, 0.0, 1.0]) if abs(normal[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(normal, helper)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    if extent.get("radius_m"):
        radius = float(extent["radius_m"])
        angles = np.linspace(0.0, 2.0 * math.pi, 33)
        return [point + radius * (math.cos(a) * u + math.sin(a) * v) for a in angles]
    if extent.get("size_m"):
        half_u, half_v = 0.5 * float(extent["size_m"][0]), 0.5 * float(extent["size_m"][1])
        corners = [(1, 1), (-1, 1), (-1, -1), (1, -1), (1, 1)]
        return [point + a * half_u * u + b * half_v * v for a, b in corners]
    return []


def write_preview_layer(
    path: Path, usd_path: Path, geometry: AssetGeometry, interactions: list[dict[str, Any]]
) -> None:
    """An overlay that sublayers the asset and adds a guide-purpose marker per interaction:
    an approach line ending at the pose point and, for a declared extent, its outline."""

    layer = Sdf.Layer.CreateNew(str(path))
    layer.subLayerPaths.append(Path(os.path.relpath(usd_path, path.parent)).as_posix())
    stage = Usd.Stage.Open(layer)
    links = {link.name: link for link in geometry.links}
    scale = 1.0 / geometry.meters_per_unit
    for index, interaction in enumerate(interactions):
        link = links.get(interaction.get("body") or "")
        if link is None:
            continue
        scope_path = Sdf.Path(link.prim_path).AppendChild("TrainingInteractions")
        UsdGeom.Scope.Define(stage, scope_path)
        curves = UsdGeom.BasisCurves.Define(stage, scope_path.AppendChild(f"i{index:03d}"))
        pose = interaction["pose"]
        point = np.array(pose["position_m"])
        approach = np.array(pose["approach_axis"])
        segments = [point - _PREVIEW_APPROACH_M * approach, point]
        counts = [2]
        outline = extent_outline(point, approach, interaction.get("extent"))
        if outline:
            segments.extend(outline)
            counts.append(len(outline))
        curves.CreatePointsAttr([Gf.Vec3f(*(value * scale)) for value in segments])
        curves.CreateCurveVertexCountsAttr(counts)
        curves.CreateTypeAttr(UsdGeom.Tokens.linear)
        curves.CreateWidthsAttr(Vt.FloatArray([0.0015 * scale]))
        curves.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        curves.CreateDisplayColorAttr([Gf.Vec3f(0.15, 0.39, 0.92)])
        curves.CreatePurposeAttr(UsdGeom.Tokens.guide)
    layer.Save()


def annotate_asset(
    usd_path: Path,
    output_dir: Path,
    *,
    record_id: str | None = None,
    preview: bool = True,
) -> AnnotationResult:
    output_dir.mkdir(parents=True, exist_ok=True)
    document, geometry = build_annotations(usd_path, record_id=record_id)
    annotations_path = output_dir / ANNOTATIONS_FILE
    annotations_path.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    preview_path = None
    if preview:
        preview_path = output_dir / PREVIEW_FILE
        if preview_path.exists():
            preview_path.unlink()
        write_preview_layer(preview_path, usd_path, geometry, document["interactions"])
    return AnnotationResult(
        output_dir=output_dir,
        annotations_path=annotations_path,
        preview_path=preview_path,
        interaction_count=len(document["interactions"]),
        warnings=tuple(document["warnings"]),
    )
