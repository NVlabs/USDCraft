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
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdUtils

from storage.repo import StorageRepo
from tests.viewer.test_api import _asgi_json_request, _write_generation_record
from viewer.api import physics_summary
from viewer.api.app import create_app
from viewer.api.physics_summary import (
    PhysicsSummaryCache,
    read_physics_summary,
    summarize_usd_physics,
    thin_particles,
)

RECORD_ID = "rec_generation_001"


def _lattice(spacing: float, n: int) -> np.ndarray:
    axis = np.arange(n) * spacing
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    return grid + spacing / 2


def _write_physics_usdz(target: Path) -> None:
    """A tiny asset: a volume, a surface, a rod, a liquid, a mount and an attachment."""

    source = target.with_suffix(".usda")
    stage = Usd.Stage.CreateNew(str(source))
    root = UsdGeom.Xform.Define(stage, "/Asset").GetPrim()
    stage.SetDefaultPrim(root)
    for link in ("cup", "sleeve", "sheet", "handle"):
        UsdGeom.Xform.Define(stage, f"/Asset/Links/{link}")
    flexibles = [
        {
            "name": "sleeve",
            "prim": "/Asset/Links/sleeve",
            "type": "volume",
            "representation": "volume_deformable",
            "properties": {
                "mass_kg": 0.02,
                "youngs_modulus_pa": 100000.0,
                "poissons_ratio": 0.45,
                "inflation": {"fill": "air", "gauge_pressure_pa": 1500.0},
                "provenance": "assumed",
            },
        },
        {
            "name": "sheet",
            "prim": "/Asset/Links/sheet",
            "type": "surface",
            "representation": "surface_deformable",
            "properties": {"thickness_m": 0.0003, "area_density_kg_m2": 0.3},
        },
        {
            "name": "cord",
            "type": "cable",
            "representation": "rod_capsule_segments",
            "start_prim": "/Asset/Links/cup",
            "end_prim": "/Asset/Links/handle",
            "segment_lengths_m": [0.1, 0.1, 0.05],
            "properties": {"radius_m": 0.002, "linear_density_kg_m": 0.02},
        },
        {"name": "mystery", "type": "unknown"},
    ]
    points = _lattice(0.01, 4)
    liquids = [
        {
            "name": "tea",
            "liquid": "tea",
            "container": "cup",
            "container_prim": "/Asset/Links/cup",
            "fill": 0.5,
            "volume_m3": 6.4e-5,
            "mass_kg": 0.064,
            "particle_count": len(points),
            "particle_spacing_m": 0.01,
            "particles_prim": "/Asset/Liquids/Particles/tea",
            "surface_height_m": 0.04,
        }
    ]
    root.SetCustomDataByKey("usdcraft:flexibles", json.dumps(flexibles))
    root.SetCustomDataByKey("usdcraft:liquids", json.dumps(liquids))
    root.SetCustomDataByKey(
        "usdcraft:mounts",
        json.dumps([{"part": "cup", "part_prim": "/Asset/Links/cup", "reason": "hangs"}]),
    )
    root.SetCustomDataByKey("usdcraft:physicsBackend", "physx")

    particles = UsdGeom.Points.Define(stage, "/Asset/Liquids/Particles/tea")
    particles.CreatePointsAttr([Gf.Vec3f(*point) for point in points])
    particles.CreateWidthsAttr([0.01] * len(points))
    look = UsdShade.Material.Define(stage, "/Asset/Liquids/tea_look")
    shader = UsdShade.Shader.Define(stage, "/Asset/Liquids/tea_look/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.6, 0.3, 0.1))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.8)
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.33)
    look.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(particles.GetPrim()).Bind(look)

    weld = UsdGeom.Scope.Define(stage, "/Asset/Attachments/sheet_weld").GetPrim()
    weld.CreateRelationship("physxAutoDeformableAttachment:attachable0").SetTargets(
        ["/Asset/Links/sheet"]
    )
    weld.CreateRelationship("physxAutoDeformableAttachment:attachable1").SetTargets(
        ["/Asset/Links/handle"]
    )
    # The same edge recorded on the part is not listed twice; a different one is.
    stage.GetPrimAtPath("/Asset/Links/sheet").SetCustomDataByKey(
        "usdcraft:attachment",
        {
            "articulation": "sheet_weld",
            "parent": "handle",
            "child": "sheet",
            "realization": "deformable_attachment",
        },
    )
    stage.GetPrimAtPath("/Asset/Links/sleeve").SetCustomDataByKey(
        "usdcraft:attachment",
        {
            "articulation": "sleeve_glue",
            "parent": "cup",
            "child": "sleeve",
            "realization": "deformable_attachment",
        },
    )
    stage.GetRootLayer().Save()
    target.parent.mkdir(parents=True, exist_ok=True)
    assert UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(source)), str(target))
    source.unlink()


def test_summary_reads_soft_parts_liquids_mounts_and_attachments(tmp_path: Path) -> None:
    path = tmp_path / "model.usdz"
    _write_physics_usdz(path)

    summary = summarize_usd_physics(path)

    assert summary.available is True and summary.backend == "physx"
    parts = {part.name: part for part in summary.soft_parts}
    assert set(parts) == {"sleeve", "sheet", "cord"}
    assert parts["sleeve"].kind == "inflated"
    assert parts["sleeve"].gauge_pressure_pa == 1500.0 and parts["sleeve"].inflation_fill == "air"
    assert parts["sheet"].kind == "surface" and parts["sheet"].thickness_m == 0.0003
    cord = parts["cord"]
    assert cord.kind == "rod" and cord.segment_count == 3
    assert cord.length_m == pytest.approx(0.25)
    assert (cord.start_part, cord.end_part) == ("cup", "handle")

    (liquid,) = summary.liquids
    assert liquid.container == "cup" and liquid.fill == 0.5
    assert liquid.color == pytest.approx([0.6, 0.3, 0.1])
    assert liquid.opacity == pytest.approx(0.8) and liquid.ior == pytest.approx(1.33)
    assert len(liquid.positions) == 3 * 64 and liquid.downsampled is False
    assert liquid.render_spacing_m == 0.01
    assert max(liquid.positions) == pytest.approx(0.035)

    assert [(mount.part, mount.reason) for mount in summary.mounts] == [("cup", "hangs")]
    pairs = [(item.name, item.part_a, item.part_b) for item in summary.attachments]
    assert pairs == [("sheet_weld", "sheet", "handle"), ("sleeve_glue", "cup", "sleeve")]


def test_summary_of_an_asset_without_physics_is_empty(tmp_path: Path) -> None:
    source = tmp_path / "plain.usda"
    stage = Usd.Stage.CreateNew(str(source))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Asset").GetPrim())
    stage.GetRootLayer().Save()

    summary = summarize_usd_physics(source)

    assert summary.available is True
    assert summary.soft_parts == summary.liquids == summary.mounts == summary.attachments == []


def test_large_liquids_are_thinned_on_a_uniform_coarser_grid() -> None:
    points = _lattice(0.01, 20)  # 8000 particles

    kept, spacing = thin_particles(points, 0.01, 1000)

    assert len(kept) <= 1000 and spacing == pytest.approx(0.02)
    assert thin_particles(points, 0.01, 8000)[0] is points


def test_physics_route_is_a_cached_read_only_projection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = StorageRepo(tmp_path)
    repo.ensure_layout()
    _write_generation_record(repo)
    app = create_app(repo_root=tmp_path)
    path = f"/api/records/{RECORD_ID}/physics"

    status, missing = _asgi_json_request(app, "GET", path)
    assert status == 200 and missing["available"] is False

    model = repo.layout.record_materialization_dir(RECORD_ID) / "model.usdz"
    _write_physics_usdz(model)
    status, summary = _asgi_json_request(app, "GET", path)
    assert status == 200 and summary["available"] is True
    assert [liquid["name"] for liquid in summary["liquids"]] == ["tea"]

    cache = PhysicsSummaryCache()
    calls: list[Path] = []
    original = physics_summary.summarize_usd_physics

    def counting(target: Path) -> object:
        calls.append(target)
        return original(target)

    monkeypatch.setattr(physics_summary, "summarize_usd_physics", counting)
    for _ in range(2):
        read_physics_summary(repo, RECORD_ID, pipeline="generation", cache=cache)
    assert len(calls) == 1

    # A Generation record is not served through the Reconstruction route.
    status, _ = _asgi_json_request(app, "GET", f"/api/reconstruction-records/{RECORD_ID}/physics")
    assert status == 404
    status, _ = _asgi_json_request(app, "GET", "/api/records/rec_missing/physics")
    assert status == 404
