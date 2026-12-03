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

"""Read-only projection of a record's soft parts, liquids, mounts and attachments.

The summary is read from the record's current materialized ``model.usdz``: the asset root's
``usdcraft`` customData (``flexibles``, ``liquids``, ``mounts``), the liquid particle ``Points``
and look shaders, and the PhysX ``Attachments`` scopes. The Viewer only reads that file: it never
compiles, hydrates or rematerializes, and the summary is presentation, not simulator evidence.
"""

# mypy: disable-error-code="import-untyped"
from __future__ import annotations

import json
import math
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from typing import Any, Literal

import numpy as np

from storage.identifiers import validate_record_id
from storage.repo import StorageRepo
from viewer.api.schemas import (
    PhysicsAttachmentResponse,
    PhysicsLiquidResponse,
    PhysicsMountResponse,
    PhysicsSoftPartResponse,
    PhysicsSummaryResponse,
)
from viewer.api.training_annotations import _record_pipeline

MODEL_USDZ = "model.usdz"
# Particles beyond this count are thinned on a coarser grid before they are served.
MAX_LIQUID_PARTICLES = 50_000
# Positions are served at 10 µm, far below any particle spacing, to keep the payload small.
POSITION_DECIMALS = 5
_CACHE_ENTRIES = 32

FileSignature = tuple[int, int, int]
"""``(size, mtime_ns, ctime_ns)`` of ``model.usdz``; no file content reads."""


class PhysicsSummaryCache:
    """Process-lifetime LRU of summaries keyed on the record and its ``model.usdz`` stat."""

    def __init__(self, max_entries: int = _CACHE_ENTRIES) -> None:
        self._lock = Lock()
        self._max_entries = max_entries
        self._entries: OrderedDict[str, tuple[FileSignature, PhysicsSummaryResponse]] = (
            OrderedDict()
        )

    def get(self, key: str, signature: FileSignature) -> PhysicsSummaryResponse | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry[0] != signature:
                return None
            self._entries.move_to_end(key)
            return entry[1]

    def put(self, key: str, signature: FileSignature, summary: PhysicsSummaryResponse) -> None:
        with self._lock:
            self._entries[key] = (signature, summary)
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)


_DEFAULT_CACHE = PhysicsSummaryCache()


def _file_signature(path: Path) -> FileSignature | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def read_physics_summary(
    repo: StorageRepo,
    record_id: str,
    *,
    pipeline: Literal["generation", "reconstruction"],
    cache: PhysicsSummaryCache | None = None,
) -> PhysicsSummaryResponse | None:
    """``None`` when the record does not exist in this pipeline; otherwise a projection."""

    try:
        validate_record_id(record_id)
    except ValueError:
        return None
    if _record_pipeline(repo, record_id) != pipeline:
        return None
    path = repo.layout.record_materialization_dir(record_id) / MODEL_USDZ
    signature = _file_signature(path)
    if signature is None:
        return PhysicsSummaryResponse(available=False, issue=f"{MODEL_USDZ} is not materialized")
    store = _DEFAULT_CACHE if cache is None else cache
    key = f"{pipeline}:{record_id}"
    cached = store.get(key, signature)
    if cached is not None:
        return cached
    summary = summarize_usd_physics(path)
    store.put(key, signature, summary)
    return summary


def summarize_usd_physics(path: Path) -> PhysicsSummaryResponse:
    """The physics summary of one USD file; an unreadable file answers ``available=False``."""

    from pxr import Usd

    try:
        stage = Usd.Stage.Open(str(path))
    except Exception as exc:  # pxr raises Tf errors as plain exceptions
        return PhysicsSummaryResponse(available=False, issue=f"unreadable {path.name}: {exc}")
    if stage is None:
        return PhysicsSummaryResponse(available=False, issue=f"unreadable {path.name}")
    root = stage.GetDefaultPrim()
    if not root or not root.IsValid():
        return PhysicsSummaryResponse(available=True, issue="the stage has no default prim")
    declared = root.GetCustomData().get("usdcraft")
    declared = declared if isinstance(declared, dict) else {}
    flexibles = _entries(declared.get("flexibles"))
    liquids = _entries(declared.get("liquids"))
    mounts = _entries(declared.get("mounts"))

    names = _part_names(flexibles, liquids, mounts)
    backend = declared.get("physicsBackend")
    return PhysicsSummaryResponse(
        available=True,
        backend=backend if isinstance(backend, str) else None,
        soft_parts=[part for entry in flexibles if (part := _soft_part(entry, names)) is not None],
        liquids=[liquid for entry in liquids if (liquid := _liquid(stage, entry)) is not None],
        mounts=[
            PhysicsMountResponse(
                part=str(entry.get("part") or _name_of(entry.get("part_prim"), names)),
                part_prim=_text(entry.get("part_prim")),
                reason=_text(entry.get("reason")),
            )
            for entry in mounts
            if entry.get("part") or entry.get("part_prim")
        ],
        attachments=_attachments(stage, root, names),
    )


def _entries(value: Any) -> list[dict[str, Any]]:
    """A customData list stored either as a JSON string or as a USD dictionary list."""

    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    return [dict(item) for item in value if isinstance(item, dict)]


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _count(value: Any) -> int | None:
    number = _number(value)
    return int(number) if number is not None else None


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _part_names(*groups: list[dict[str, Any]]) -> dict[str, str]:
    """Prim path to declared part name, from every declaration that names both."""

    names: dict[str, str] = {}
    pairs = (("prim", "name"), ("part_prim", "part"), ("container_prim", "container"))
    for group in groups:
        for entry in group:
            for prim_key, name_key in pairs:
                prim, name = entry.get(prim_key), entry.get(name_key)
                if isinstance(prim, str) and isinstance(name, str) and name:
                    names.setdefault(prim, name)
    return names


def _name_of(prim: Any, names: dict[str, str]) -> str:
    if not isinstance(prim, str) or not prim:
        return ""
    return names.get(prim) or prim.rstrip("/").rsplit("/", 1)[-1]


def _soft_part(entry: dict[str, Any], names: dict[str, str]) -> PhysicsSoftPartResponse | None:
    name = _text(entry.get("name"))
    if name is None:
        return None
    kind_type = str(entry.get("type") or "")
    representation = _text(entry.get("representation"))
    raw = entry.get("properties")
    properties: dict[str, Any] = raw if isinstance(raw, dict) else {}
    kind: Literal["rod", "surface", "volume", "inflated"]
    if kind_type == "cable" or (representation or "").startswith("rod"):
        kind = "rod"
    elif kind_type == "surface" or representation == "surface_deformable":
        kind = "surface"
    elif kind_type == "volume" or representation == "volume_deformable":
        kind = "inflated" if isinstance(properties.get("inflation"), dict) else "volume"
    else:
        return None
    inflation = properties.get("inflation")
    inflation = inflation if isinstance(inflation, dict) else {}
    lengths = entry.get("segment_lengths_m")
    segment_lengths = (
        [length for value in lengths if (length := _number(value)) is not None]
        if isinstance(lengths, list)
        else []
    )
    start_prim, end_prim = entry.get("start_prim"), entry.get("end_prim")
    return PhysicsSoftPartResponse(
        name=name,
        kind=kind,
        representation=representation,
        prim=_text(entry.get("prim")),
        provenance=_text(properties.get("provenance")),
        thickness_m=_number(properties.get("thickness_m")),
        area_density_kg_m2=_number(properties.get("area_density_kg_m2")),
        density_kg_m3=_number(properties.get("density_kg_m3")),
        youngs_modulus_pa=_number(properties.get("youngs_modulus_pa")),
        poissons_ratio=_number(properties.get("poissons_ratio")),
        mass_kg=_number(properties.get("mass_kg")),
        inflation_fill=_text(inflation.get("fill")),
        gauge_pressure_pa=_number(inflation.get("gauge_pressure_pa")),
        radius_m=_number(properties.get("radius_m")),
        length_m=sum(segment_lengths) if segment_lengths else None,
        segment_count=_count(properties.get("segment_count"))
        or (len(segment_lengths) if segment_lengths else None),
        linear_density_kg_m=_number(properties.get("linear_density_kg_m")),
        bending_stiffness_n_m2=_number(properties.get("bending_stiffness_n_m2")),
        closed=True if entry.get("closed") is True else None,
        start_part=_name_of(start_prim, names) or None,
        end_part=_name_of(end_prim, names) or None,
    )


def _look_inputs(stage: Any, points_prim: Any, liquid: str | None) -> dict[str, Any]:
    """The liquid's look shader inputs, through the particles' material binding."""

    from pxr import UsdShade

    candidates: list[Any] = []
    binding = UsdShade.MaterialBindingAPI(points_prim).GetDirectBindingRel()
    candidates.extend(binding.GetTargets() if binding else [])
    root = stage.GetDefaultPrim().GetPath()
    if liquid:
        candidates.append(root.AppendPath(f"Liquids/{liquid}_look"))
    for material_path in candidates:
        material = stage.GetPrimAtPath(material_path)
        if not material or not material.IsValid():
            continue
        for shader in material.GetChildren():
            if shader.GetTypeName() != "Shader":
                continue
            values = {
                attribute.GetName().removeprefix("inputs:"): attribute.Get()
                for attribute in shader.GetAttributes()
                if attribute.GetName().startswith("inputs:") and attribute.HasAuthoredValue()
            }
            if "diffuseColor" in values or "opacity" in values:
                return values
    return {}


def _color(value: Any) -> list[float] | None:
    if value is None:
        return None
    try:
        channels = [float(channel) for channel in value]
    except (TypeError, ValueError):
        return None
    if len(channels) != 3 or not all(math.isfinite(channel) for channel in channels):
        return None
    return [min(max(channel, 0.0), 1.0) for channel in channels]


def thin_particles(positions: np.ndarray, spacing: float, limit: int) -> tuple[np.ndarray, float]:
    """At most ``limit`` particles kept one per cell of a coarser grid, and that grid's spacing.

    A uniform grid keeps the thinned set evenly spread, so a renderer can treat it as a lattice
    at the returned spacing.
    """

    count = len(positions)
    if count <= limit or spacing <= 0:
        return positions, spacing
    factor = max(2, math.ceil((count / limit) ** (1.0 / 3.0)))
    while True:
        cell = spacing * factor
        keys = np.floor((positions - positions.min(axis=0)) / cell).astype(np.int64)
        _, first = np.unique(keys, axis=0, return_index=True)
        if len(first) <= limit:
            return positions[np.sort(first)], cell
        factor += 1


def _liquid(stage: Any, entry: dict[str, Any]) -> PhysicsLiquidResponse | None:
    from pxr import UsdGeom

    name = _text(entry.get("name"))
    if name is None:
        return None
    liquid = _text(entry.get("liquid"))
    spacing = _number(entry.get("particle_spacing_m"))
    positions = np.zeros((0, 3))
    look: dict[str, Any] = {}
    issue: str | None = None
    particles_prim = _text(entry.get("particles_prim"))
    prim = stage.GetPrimAtPath(particles_prim) if particles_prim else None
    if prim and prim.IsValid() and prim.IsA(UsdGeom.Points):
        points = UsdGeom.Points(prim)
        raw = points.GetPointsAttr().Get()
        positions = np.asarray(raw, dtype=np.float64).reshape(-1, 3) if raw else positions
        if len(positions):
            # Particles are authored in the asset frame; fold in any authored transform.
            matrix = np.asarray(points.ComputeLocalToWorldTransform(0.0), dtype=np.float64)
            if not np.allclose(matrix, np.eye(4)):
                positions = positions @ matrix[:3, :3] + matrix[3, :3]
            positions = positions[np.isfinite(positions).all(axis=1)]
        if spacing is None:
            widths = points.GetWidthsAttr().Get()
            spacing = _number(float(widths[0])) if widths else None
        look = _look_inputs(stage, prim, liquid)
    else:
        issue = "the particle prim is not in this file"
    count = len(positions)
    served, render_spacing = thin_particles(positions, spacing or 0.0, MAX_LIQUID_PARTICLES)
    display_color = prim.GetAttribute("primvars:displayColor").Get() if prim else None
    display_opacity = prim.GetAttribute("primvars:displayOpacity").Get() if prim else None
    color = _color(look.get("diffuseColor")) or (
        _color(display_color[0]) if display_color else None
    )
    opacity = _number(look.get("opacity"))
    if opacity is None and display_opacity:
        opacity = _number(float(display_opacity[0]))
    return PhysicsLiquidResponse(
        name=name,
        liquid=liquid,
        container=_text(entry.get("container")),
        container_prim=_text(entry.get("container_prim")),
        fill=_number(entry.get("fill")),
        volume_m3=_number(entry.get("volume_m3")),
        mass_kg=_number(entry.get("mass_kg")),
        particle_count=_count(entry.get("particle_count")) or count,
        particle_spacing_m=spacing,
        render_spacing_m=render_spacing if spacing else None,
        surface_height_m=_number(entry.get("surface_height_m")),
        cavity_bottom_m=_number(entry.get("cavity_bottom_m")),
        cavity_top_m=_number(entry.get("cavity_top_m")),
        color=color,
        opacity=opacity,
        ior=_number(look.get("ior")),
        roughness=_number(look.get("roughness")),
        positions=np.round(served, POSITION_DECIMALS).reshape(-1).tolist(),
        downsampled=len(served) < count,
        issue=issue,
    )


def _attachments(stage: Any, root: Any, names: dict[str, str]) -> list[PhysicsAttachmentResponse]:
    """Deformable attachments: the PhysX ``Attachments`` scopes, else the per-part customData."""

    found: list[PhysicsAttachmentResponse] = []
    seen: set[frozenset[str]] = set()

    def add(name: str, prim_a: str, prim_b: str, part_a: str, part_b: str) -> None:
        pair = frozenset((part_a, part_b))
        if not part_a or not part_b or pair in seen:
            return
        seen.add(pair)
        found.append(
            PhysicsAttachmentResponse(
                name=name,
                part_a=part_a,
                part_b=part_b,
                prim_a=prim_a or None,
                prim_b=prim_b or None,
            )
        )

    scope = stage.GetPrimAtPath(root.GetPath().AppendChild("Attachments"))
    if scope and scope.IsValid():
        for prim in scope.GetChildren():
            targets: list[str] = []
            for index in (0, 1):
                relationship = prim.GetRelationship(
                    f"physxAutoDeformableAttachment:attachable{index}"
                )
                paths = relationship.GetTargets() if relationship else []
                targets.append(str(paths[0]) if paths else "")
            add(
                prim.GetName(),
                targets[0],
                targets[1],
                _name_of(targets[0], names),
                _name_of(targets[1], names),
            )
    links = stage.GetPrimAtPath(root.GetPath().AppendChild("Links"))
    if links and links.IsValid():
        for prim in links.GetChildren():
            data = prim.GetCustomDataByKey("usdcraft:attachment")
            if not isinstance(data, dict) or data.get("realization") != "deformable_attachment":
                continue
            parent, child = str(data.get("parent") or ""), str(data.get("child") or "")
            add(
                str(data.get("articulation") or prim.GetName()),
                "",
                str(prim.GetPath()),
                parent,
                child,
            )
    return found
