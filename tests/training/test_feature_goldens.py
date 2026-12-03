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

"""Golden assets with declared features, shared with consumers that generate holds from them.

Each case in ``tests/golden/training/features/`` is a self-contained ``<case>.usda`` (the
flattened PhysX export, with the ``usdcraft_feature`` face subsets) and ``<case>.json`` (its
training annotation without the file-specific ``source``). The test annotates every golden USD
and compares with its JSON. ``USDCRAFT_UPDATE_GOLDENS=1`` rebuilds both from the SDK models below;
the golden diff is then the review artifact. The cloth, cable and volume cases address features on
flexible members: the nodes of a dynamic surface, the segments of a cable and the render-mesh
vertices of a dynamic volume.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Callable

import pytest
import trimesh
from pxr import Usd, UsdGeom

from sdk import (
    ArticulatedObject,
    ArticulationType,
    AssetContext,
    BaseMode,
    BodyModel,
    Box,
    CableProperties,
    Cylinder,
    Extent,
    FeatureRegion,
    Inertial,
    Mesh,
    NewtonSurfaceProperties,
    Origin,
    PhysxSurfaceProperties,
    RigidBodyProperties,
    SurfaceDeformableProperties,
    VolumeDeformableProperties,
    add_cable,
    surface_grid,
)
from sdk._core._usd_export import export_object_to_usd
from usdcraft.training.annotate import build_annotations

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "golden" / "training" / "features"
_UPDATE = os.environ.get("USDCRAFT_UPDATE_GOLDENS", "").strip() not in {"", "0", "false"}


def _write_obj(root: Path, name: str, mesh: trimesh.Trimesh) -> Mesh:
    path = root / "assets" / "meshes" / f"{name}.obj"
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(path)
    return Mesh(filename=f"assets/meshes/{name}.obj")


def _turned(mesh: trimesh.Trimesh, angle: float, axis: tuple[float, float, float]) -> None:
    mesh.apply_transform(trimesh.transformations.rotation_matrix(angle, axis))


def _kettle(root: Path) -> ArticulatedObject:
    """One fused mesh (body, rear loop handle, front spout); features are selected by regions."""

    body = trimesh.creation.cylinder(radius=0.05, height=0.1, sections=48)
    body.apply_translation((0, 0, 0.05))
    handle = trimesh.creation.torus(0.015, 0.004, major_sections=32, minor_sections=12)
    _turned(handle, math.pi / 2, (0, 1, 0))  # ring in the YZ plane
    handle.apply_translation((0, 0.065, 0.06))
    spout = trimesh.creation.cone(0.008, 0.04, sections=24)
    _turned(spout, math.pi / 2, (1, 0, 0))  # tip toward -Y
    spout.apply_translation((0, -0.045, 0.05))
    fused = trimesh.util.concatenate([body, handle, spout])

    model = ArticulatedObject("kettle", base_mode=BaseMode.FLOATING, assets=AssetContext(root))
    pot = model.part("pot", inertial=Inertial.from_geometry(Cylinder(0.05, 0.1), mass=0.6))
    pot.visual(_write_obj(root, "kettle", fused), name="shell")
    model.interaction(
        "pour_from_spout",
        "pour",
        "pot",
        point=(0, -0.085, 0.05),
        approach=(0, -1, 0),
        extent=Extent.disk(0.002),
        tilt_axis=(1, 0, 0),
        tilt_angle=1.0,
    )
    model.interaction(
        "fill", "receive", "pot", point=(0, 0, 0.1), approach=(0, 0, -1), extent=Extent.disk(0.03)
    )
    model.feature(
        "rear_handle",
        "handle",
        "pot",
        regions=FeatureRegion.box((0, 0.068, 0.06), (0.012, 0.032, 0.042)),
        serves="pour_from_spout",
    )
    model.feature(
        "spout",
        "spout",
        "pot",
        regions=FeatureRegion.cylinder((0, -0.07, 0.05), (0, 1, 0), 0.012, 0.032),
        graspable=False,
        avoid_reason="thin liquid outlet",
    )
    model.feature(
        "top_opening",
        "opening",
        "pot",
        regions=FeatureRegion.cylinder((0, 0, 0.1), (0, 0, 1), 0.051, 0.004),
        graspable=False,
        avoid_reason="the fill opening, kept clear",
    )
    model.feature(
        "body", "body", "pot", regions=FeatureRegion.cylinder((0, 0, 0.05), (0, 0, 1), 0.0505, 0.09)
    )
    model.rotational_symmetry(1)
    model.categorize("container", "vessel")
    return model


def _mug(root: Path) -> ArticulatedObject:
    """The handle is its own visual; the rim is a region on the body visual."""

    handle = trimesh.creation.torus(0.022, 0.005, major_sections=32, minor_sections=12)
    _turned(handle, math.pi / 2, (1, 0, 0))  # ring in the XZ plane
    handle.apply_translation((0.055, 0, 0.05))

    model = ArticulatedObject("mug", base_mode=BaseMode.FLOATING, assets=AssetContext(root))
    cup = model.part("cup", inertial=Inertial.from_geometry(Cylinder(0.04, 0.095), mass=0.32))
    cup.visual(Cylinder(radius=0.04, length=0.095), origin=Origin(xyz=(0, 0, 0.0475)), name="body")
    cup.visual(_write_obj(root, "mug_handle", handle), name="handle")
    model.interaction(
        "fill",
        "receive",
        "cup",
        point=(0, 0, 0.095),
        approach=(0, 0, -1),
        extent=Extent.disk(0.036),
        depth=0.088,
    )
    model.interaction(
        "pour_over_rim",
        "pour",
        "cup",
        point=(-0.04, 0, 0.095),
        approach=(-1, 0, 0),
        extent=Extent.segment(0.025, axis=(0, 1, 0)),
    )
    model.feature("handle", "handle", "cup", visuals="handle", serves="pour_over_rim")
    model.feature("body", "body", "cup", visuals="body")
    model.feature(
        "rim",
        "rim",
        "cup",
        visuals="body",
        regions=FeatureRegion.cylinder((0, 0, 0.095), (0, 0, 1), 0.041, 0.004),
        graspable=False,
        avoid_reason="drinking lip",
    )
    model.rotational_symmetry(1)
    model.categorize("container", "vessel")
    return model


def _pan(root: Path) -> ArticulatedObject:
    """A long-handled pan: the handle is a visual, the cooking surface a region on the pan."""

    model = ArticulatedObject("pan", base_mode=BaseMode.FLOATING, assets=AssetContext(root))
    pan = model.part("pan", inertial=Inertial.from_geometry(Cylinder(0.1, 0.045), mass=0.9))
    pan.visual(Cylinder(radius=0.1, length=0.045), origin=Origin(xyz=(0, 0, 0.0225)), name="pan")
    pan.visual(Box((0.18, 0.026, 0.016)), origin=Origin(xyz=(0.19, 0, 0.04)), name="handle")
    model.interaction(
        "place_food",
        "support",
        "pan",
        point=(0, 0, 0.045),
        approach=(0, 0, -1),
        extent=Extent.disk(0.09),
    )
    model.feature("long_handle", "handle", "pan", visuals="handle")
    model.feature(
        "cooking_surface",
        "body",
        "pan",
        visuals="pan",
        regions=FeatureRegion.cylinder((0, 0, 0.045), (0, 0, 1), 0.1, 0.004),
        graspable=False,
        avoid_reason="hot cooking surface",
    )
    model.feature("pan_wall", "body", "pan", visuals="pan")
    model.rotational_symmetry(1)
    model.categorize("container", "support")
    return model


def _cloth(root: Path) -> ArticulatedObject:
    """A free dynamic cloth: a pinch on its edge and a hem selected by a region."""

    model = ArticulatedObject("cloth", base_mode=BaseMode.FLOATING, assets=AssetContext(root))
    thickness, youngs, poisson = 0.002, 1.0e5, 0.3
    cloth = model.part(
        "cloth",
        body_model=BodyModel.SURFACE_DEFORMABLE,
        surface_deformable=SurfaceDeformableProperties(
            thickness=thickness,
            density=250.0,
            youngs_modulus=youngs,
            poissons_ratio=poisson,
            provenance="assumed",
            physx=PhysxSurfaceProperties(
                bend_stiffness=youngs / (12 * (1 - poisson**2)),
                elasticity_damping=0.005,
                bend_damping=0.0,
                static_friction=0.25,
                dynamic_friction=0.25,
                rest_offset=0.001,
                contact_offset=0.002,
            ),
            newton=NewtonSurfaceProperties(
                tri_ke=youngs * thickness / (2 * (1 + poisson)),
                tri_ka=youngs * thickness * poisson / (1 - poisson**2),
                tri_kd=0.0,
                edge_ke=3 * youngs * thickness**3 / (12 * (1 - poisson**2)) / (0.2 / 8),
                edge_kd=0.001,
                particle_radius=0.0015,
                contact_ke=1000.0,
                contact_kd=0.1,
                friction=0.25,
            ),
        ),
    )
    path = root / "assets" / "meshes" / "cloth_surface.obj"
    path.parent.mkdir(parents=True, exist_ok=True)
    surface_grid(0.2, 0.16, rows=8, columns=8).save_obj(str(path))
    cloth.visual(Mesh(filename="assets/meshes/cloth_surface.obj"))
    model.interaction(
        "pinch_edge",
        "pick",
        "cloth",
        point=(0.1, 0.0, 0.0),
        approach=(-1, 0, 0),
        closing=(0, 0, 1),
        width=thickness,
    )
    model.feature(
        "hem",
        "edge",
        "cloth",
        regions=FeatureRegion.box((0.0, -0.07, 0.0), (0.2, 0.02, 0.01)),
        serves="pinch_edge",
    )
    return model


def _cable(root: Path) -> ArticulatedObject:
    """A short cable between two plugs: a pinch at a place along it and a cord feature."""

    model = ArticulatedObject("cable", base_mode=BaseMode.FLOATING, assets=AssetContext(root))
    shell = Box((0.012, 0.0065, 0.028))
    center = Origin(xyz=(0.0, 0.0, -0.014))
    plugs = []
    for name in ("plug_a", "plug_b"):
        plug = model.part(
            name,
            inertial=Inertial.from_geometry(shell, mass=0.003, origin=center),
            rigid_body=RigidBodyProperties(enabled=True, kinematic=False),
        )
        plug.visual(shell, origin=center, name=f"{name}_shell")
        plugs.append(plug)
    cable = add_cable(
        model,
        "cord",
        plugs[0],
        centerline=[(0, 0, 0), (0.02, 0, 0.06), (0, 0, 0.12)],
        props=CableProperties(
            radius=0.002,
            linear_density=0.03,
            bending_stiffness=2.5e-4,
            bending_damping_time=0.05,
            segment_count=6,
            joint_armature=3e-6,
            provenance="assumed",
        ),
    )
    model.articulation(
        "plug_b_mount",
        ArticulationType.FIXED,
        parent=cable.tail,
        child=plugs[1],
        origin=Origin(xyz=cable.tail_attachment_origin.xyz, rpy=(math.pi, 0.0, 0.0)),
    )
    model.interaction(
        "pinch_plug",
        "pick",
        "plug_a",
        point=(0, 0, -0.014),
        approach=(1, 0, 0),
        closing=(0, 1, 0),
        width=0.0065,
    )
    model.interaction("pinch_cord", "pick", cable, at=0.07, approach=(0, -1, 0))
    model.feature("plug_body", "grip", "plug_a", visuals="plug_a_shell", serves="pinch_plug")
    model.feature("cord", "grip", cable, span=(0.02, 0.1), serves="pinch_cord")
    return model


def _volume(root: Path) -> ArticulatedObject:
    """A squeezable foam ball: a dynamic volume with a feature on its upper half."""

    model = ArticulatedObject("ball", base_mode=BaseMode.FLOATING, assets=AssetContext(root))
    ball = model.part(
        "ball",
        body_model=BodyModel.VOLUME_DEFORMABLE,
        volume_deformable=VolumeDeformableProperties.preset("firm_foam", mass=0.05),
    )
    surface = trimesh.creation.icosphere(subdivisions=3, radius=0.035)
    ball.visual(_write_obj(root, "ball_surface", surface), name="foam")
    model.feature(
        "top",
        "grip",
        "ball",
        regions=FeatureRegion.box((0.0, 0.0, 0.02), (0.08, 0.08, 0.04)),
        description="the upper half of the foam ball",
    )
    return model


CASES: dict[str, Callable[[Path], ArticulatedObject]] = {
    "cable_segments": _cable,
    "cloth_surface": _cloth,
    "kettle_fused_regions": _kettle,
    "mug_handle_visual": _mug,
    "pan_long_handle": _pan,
    "volume_ball": _volume,
}


def _annotation(usd_path: Path) -> dict[str, Any]:
    document, _ = build_annotations(usd_path)
    document.pop("source")
    return document


def _approx(expected: Any) -> Any:
    if isinstance(expected, list):
        return [_approx(item) for item in expected]
    if isinstance(expected, dict):
        return {key: _approx(value) for key, value in expected.items()}
    if isinstance(expected, float):
        return pytest.approx(expected, abs=1e-6)
    return expected


@pytest.mark.parametrize("case", sorted(CASES))
def test_feature_golden_annotates_to_its_json(case: str, tmp_path: Path) -> None:
    usda = GOLDEN_DIR / f"{case}.usda"
    expected = GOLDEN_DIR / f"{case}.json"
    if _UPDATE:
        exported = export_object_to_usd(CASES[case](tmp_path), tmp_path / "build").usdc_path
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        Usd.Stage.Open(str(exported)).Flatten().Export(str(usda))
        # USD ends the file with a blank line, which git diff --check rejects.
        usda.write_text(usda.read_text(encoding="utf-8").rstrip("\n") + "\n", encoding="utf-8")
        expected.write_text(
            json.dumps(_annotation(usda), indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    document = _annotation(usda)
    assert document == _approx(json.loads(expected.read_text(encoding="utf-8"))), (
        f"annotation differs from {expected.name}; if intended, rerun with "
        "USDCRAFT_UPDATE_GOLDENS=1"
    )


def _golden(case: str) -> dict[str, Any]:
    return json.loads((GOLDEN_DIR / f"{case}.json").read_text(encoding="utf-8"))


def test_feature_goldens_select_the_declared_geometry() -> None:
    kettle = {item["name"]: item for item in _golden("kettle_fused_regions")["features"]}
    handle = kettle["rear_handle"]
    assert handle["serves"] == ["pour_from_spout"] and handle["issues"] == []
    # Only the loop's faces: its bounds stay behind the body wall (y > 0.05).
    (low, high) = handle["aabb_in_body_m"]
    assert low[1] > 0.05 and high[1] == pytest.approx(0.084, abs=1e-3)
    assert {item["subset"] for item in handle["prims"]} == {"rear_handle"}
    assert set(kettle["spout"]) == {
        "name",
        "function",
        "description",
        "body",
        "target",
        "prims",
        "face_count",
        "aabb_in_body_m",
        "serves",
        "issues",
    }

    stage = Usd.Stage.Open(str(GOLDEN_DIR / "kettle_fused_regions.usda"))
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(handle["prims"][0]["path"]))
    subsets = UsdGeom.Subset.GetGeomSubsets(mesh, UsdGeom.Tokens.face, "usdcraft_feature")
    assert {subset.GetPrim().GetName() for subset in subsets} == {
        "rear_handle",
        "spout",
        "top_opening",
        "body",
    }
    assert UsdGeom.Subset.GetFamilyType(mesh, "usdcraft_feature") == UsdGeom.Tokens.unrestricted

    mug = {item["name"]: item for item in _golden("mug_handle_visual")["features"]}
    assert all(item["subset"] is None for item in mug["handle"]["prims"])
    assert {item["role"] for item in mug["handle"]["prims"]} == {"visual", "collision"}
    assert mug["rim"]["face_count"] > 0

    pan = _golden("pan_long_handle")
    (link,) = pan["asset"]["links"]
    # The handle moves the center of mass toward +X.
    assert link["center_of_mass_in_body_m"][0] > 0.0


def test_flexible_goldens_target_surface_nodes_and_cable_segments() -> None:
    cloth = _golden("cloth_surface")
    assert cloth["asset"]["links"] == [] and cloth["warnings"] == []
    (surface,) = cloth["asset"]["flexibles"]
    assert surface["type"] == "surface" and surface["representation"] == "surface_deformable"
    assert surface["mass_kg"] == pytest.approx(0.2 * 0.16 * 0.5)
    # Holds on a cloth are the consumer's: the cloth is addressed through its features.
    assert cloth["interactions"] == []
    (hem,) = cloth["features"]
    assert hem["issues"] == [] and hem["face_count"] > 0
    # The hem's nodes are the edge row at y = -0.08 and the row next to it.
    assert hem["target"]["type"] == "surface" and len(hem["target"]["vertices"]) == 18
    assert hem["aabb_in_body_m"][0][1] == pytest.approx(-0.08)

    stage = Usd.Stage.Open(str(GOLDEN_DIR / "cloth_surface.usda"))
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(surface["prim_path"]))
    subsets = UsdGeom.Subset.GetGeomSubsets(mesh, UsdGeom.Tokens.face, "usdcraft_feature")
    assert [subset.GetPrim().GetName() for subset in subsets] == ["hem"]

    cable = _golden("cable_segments")
    (cord,) = cable["asset"]["flexibles"]
    assert len(cord["segments"]) == 6 and len(cord["joints"]) == 6
    assert cord["length_m"] == pytest.approx(0.12, abs=0.01)
    assert [item["name"] for item in cable["interactions"]] == []
    features = {item["name"]: item for item in cable["features"]}
    assert features["plug_body"]["target"] == {"type": "rigid", "body": "plug_a"}
    target = features["cord"]["target"]
    assert features["cord"]["body"] is None and 0 < len(target["bodies"]) < 6
    assert set(target["bodies"]) <= set(cord["segments"])
    # The cord's bounds are at rest in the frame of the plug it leaves.
    assert target["aabb_body"] == "plug_a"
    (low, high) = features["cord"]["aabb_in_body_m"]
    assert -0.005 < low[2] < high[2] < 0.13

    ball = _golden("volume_ball")
    (volume,) = ball["asset"]["flexibles"]
    assert volume == {
        "name": "ball",
        "type": "volume",
        "representation": "volume_deformable",
        "prim_path": volume["prim_path"],
        "mass_kg": 0.05,
    }
    (top,) = ball["features"]
    assert top["target"]["type"] == "volume" and top["target"]["prim_path"] == volume["prim_path"]
    # Only the faces whose centers lie in the upper half (z > 0) belong to the feature.
    assert top["issues"] == [] and top["aabb_in_body_m"][0][2] > -0.006
    assert ball["warnings"] == [
        "The asset declares no interactions; declare them in model.py with "
        "object_model.interaction(...)."
    ]


def test_a_display_shell_cloth_annotates_like_the_bare_cloth(tmp_path: Path) -> None:
    from dataclasses import replace

    model = _cloth(tmp_path)
    part = model.parts[0]
    assert part.surface_deformable is not None
    part.surface_deformable = replace(part.surface_deformable, display_shell=True)
    document = _annotation(export_object_to_usd(model, tmp_path / "build").usdc_path)
    # The simulation mesh moves under the Part; holds, features and mass resolve as before.
    shell_text = json.dumps(document).replace("/Asset/Links/cloth/simulation", "/Asset/Links/cloth")
    assert json.loads(shell_text) == _approx(_golden("cloth_surface"))


@pytest.mark.slow
def test_a_volume_decoration_feature_addresses_the_decoration_mesh(tmp_path: Path) -> None:
    model = _volume(tmp_path)
    band = trimesh.creation.annulus(r_min=0.02, r_max=0.026, height=0.001, sections=32)
    band.apply_translation((0.0, 0.0, 0.022))
    model.parts[0].visual(_write_obj(tmp_path, "band", band), name="print", collidable=False)
    model.feature("printed_band", "other", "ball", visuals="print", description="the band")
    document = _annotation(export_object_to_usd(model, tmp_path / "build").usdc_path)
    features = {item["name"]: item for item in document["features"]}
    # The body's feature and the volume registration are those of the bare ball.
    golden = _golden("volume_ball")
    assert document["asset"]["flexibles"] == golden["asset"]["flexibles"]
    assert features["top"] == _approx(golden["features"][0])
    target = features["printed_band"]["target"]
    assert target["type"] == "volume" and "/Decorations/" in target["prim_path"]
    stage = Usd.Stage.Open((tmp_path / "build" / "isaac" / "model.usdc").as_posix())
    points = UsdGeom.Mesh(stage.GetPrimAtPath(target["prim_path"])).GetPointsAttr().Get()
    assert target["vertices"] == list(range(len(points)))
