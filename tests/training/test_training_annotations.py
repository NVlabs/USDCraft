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
from pxr import Usd, UsdGeom, UsdPhysics

from sdk import (
    ArticulatedObject,
    ArticulationType,
    BaseMode,
    BodyModel,
    Box,
    Cylinder,
    Extent,
    GraspFreedom,
    Inertial,
    MotionLimits,
    Origin,
    VolumeDeformableProperties,
    mesh_from_geometry,
    mesh_from_sdf,
    sdf_sphere,
)
from sdk._core._usd_export import export_object_to_usd
from usdcraft.cli import main
from usdcraft.training import ANNOTATIONS_FILE
from usdcraft.training.annotate import annotate_asset, build_annotations
from usdcraft.training.geometry import load_asset_geometry
from usdcraft.training.targets import resolve_target


def _export(model: ArticulatedObject, out: Path) -> Path:
    return export_object_to_usd(model, out).usdc_path


def _cube(size: float = 0.04) -> ArticulatedObject:
    model = ArticulatedObject("cube", base_mode=BaseMode.FLOATING)
    body = model.part("block", inertial=Inertial.from_geometry(Box((size,) * 3), mass=0.05))
    body.visual(Box((size,) * 3), name="solid")
    model.interaction(
        "pick",
        "pick",
        "block",
        point=(0, 0, 0),
        approach=(0, 0, -1),
        closing=(0, 1, 0),
        width=size,
    )
    return model


def _drawer() -> ArticulatedObject:
    model = ArticulatedObject("drawer_cabinet", base_mode=BaseMode.FLOATING)
    carcass = model.part("carcass", inertial=Inertial.from_geometry(Box((0.3, 0.3, 0.2)), mass=2.0))
    carcass.visual(Box((0.3, 0.3, 0.012)), origin=Origin(xyz=(0, 0, 0.006)), name="bottom")
    drawer = model.part("drawer", inertial=Inertial.from_geometry(Box((0.2, 0.2, 0.1)), mass=0.5))
    drawer.visual(Box((0.2, 0.2, 0.01)), origin=Origin(xyz=(0, 0, 0.02)), name="tray")
    drawer.visual(Box((0.22, 0.012, 0.12)), origin=Origin(xyz=(0, -0.106, 0.07)), name="fascia")
    drawer.visual(
        Cylinder(radius=0.008, length=0.12),
        origin=Origin(xyz=(0, -0.145, 0.07), rpy=(0.0, np.pi / 2, 0.0)),
        name="handle_bar",
    )
    model.articulation(
        "slide",
        ArticulationType.PRISMATIC,
        carcass,
        drawer,
        axis=(0.0, -1.0, 0.0),
        motion_limits=MotionLimits(lower=0.0, upper=0.15, effort=50.0, velocity=0.5),
    )
    model.interaction(
        "open",
        "pull",
        "drawer",
        point=(0, -0.145, 0.07),
        approach=(0, 1, 0),
        closing=(0, 0, 1),
        width=0.016,
        joint="slide",
        target=0.15,
    )
    model.interaction(
        "close",
        "push",
        "drawer",
        point=(0, -0.112, 0.03),
        approach=(0, 1, 0),
        joint="slide",
        start=0.15,
        target=0.0,
    )
    model.interaction("store", "receive", "drawer", point=(0, 0, 0.025), approach=(0, 0, -1))
    return model


def _rocker() -> ArticulatedObject:
    model = ArticulatedObject("rocker", base_mode=BaseMode.FLOATING)
    plate = model.part("plate", inertial=Inertial.from_geometry(Box((0.06, 0.04, 0.02)), mass=0.1))
    plate.visual(Box((0.06, 0.04, 0.02)), origin=Origin(xyz=(0, 0, 0.01)), name="plate")
    paddle = model.part(
        "paddle", inertial=Inertial.from_geometry(Box((0.04, 0.02, 0.008)), mass=0.01)
    )
    paddle.visual(Box((0.04, 0.02, 0.008)), origin=Origin(xyz=(0, 0, 0.004)), name="paddle")
    model.articulation(
        "rock",
        ArticulationType.REVOLUTE,
        plate,
        paddle,
        origin=Origin(xyz=(0, 0, 0.024)),
        axis=(0.0, 1.0, 0.0),
        motion_limits=MotionLimits(lower=-0.25, upper=0.25),
    )
    model.interaction(
        "on",
        "toggle",
        "paddle",
        point=(0.018, 0, 0.008),
        approach=(0, 0, -1),
        joint="rock",
        target=0.25,
    )
    model.interaction(
        "slide", "push_object", "plate", point=(-0.03, 0, 0.01), approach=(1, 0, 0), distance=0.08
    )
    return model


def _pitcher() -> ArticulatedObject:
    model = ArticulatedObject("pitcher", base_mode=BaseMode.FLOATING)
    body = model.part("body", inertial=Inertial.from_geometry(Box((0.1, 0.1, 0.16)), mass=0.4))
    body.visual(Box((0.1, 0.1, 0.16)), origin=Origin(xyz=(0, 0, 0.08)), name="shell")
    model.interaction(
        "lift_by_handle",
        "pick",
        "body",
        point=(-0.065, 0, 0.09),
        approach=(1, 0, 0),
        closing=(0, 0, 1),
        width=0.02,
        serves="pour_from_spout",
        freedom=GraspFreedom(slide_axis=(0, 0, 1), slide=(-0.02, 0.02), roll=(-0.3, 0.3)),
    )
    model.interaction(
        "pour_from_spout",
        "pour",
        "body",
        point=(0.055, 0, 0.15),
        approach=(0.8, 0, 0.6),
        extent=Extent.disk(0.008),
        tilt_axis=(0, -1, 0),
        tilt_angle=1.1,
    )
    model.interaction(
        "fill",
        "receive",
        "body",
        point=(0, 0, 0.16),
        approach=(0, 0, -1),
        extent=Extent.disk(0.04),
        depth=0.15,
    )
    model.interaction(
        "place_on_lid",
        "support",
        "body",
        point=(0, 0, 0.16),
        approach=(0, 0, -1),
        extent=Extent.rect((0.1, 0.08), axis=(0, 1, 0)),
    )
    model.interaction(
        "scrape_with_base",
        "work_surface",
        "body",
        point=(0, 0, 0),
        approach=(0, 0, -1),
        extent=Extent.rect((0.1, 0.1), axis=(1, 0, 0)),
        action="press",
    )
    model.rotational_symmetry(1)
    model.categorize("container", "vessel")
    return model


def _interactions(model: ArticulatedObject, tmp_path: Path) -> tuple[dict[str, dict], dict]:
    document, _ = build_annotations(_export(model, tmp_path))
    return {item["name"]: item for item in document["interactions"]}, document


def test_geometry_reads_link_colliders_in_meters(tmp_path: Path) -> None:
    geometry = load_asset_geometry(_export(_cube(), tmp_path))

    (link,) = geometry.links
    assert link.name == "block" and link.part_name == "block"
    assert link.mass == pytest.approx(0.05)
    bounds = link.collision_mesh().bounds
    assert bounds == pytest.approx(np.array([[-0.02] * 3, [0.02] * 3]), abs=1e-6)
    assert geometry.meters_per_unit == pytest.approx(1.0)


def test_joint_interactions_report_their_pose_extent_and_joint(tmp_path: Path) -> None:
    interactions, _ = _interactions(_drawer(), tmp_path)

    assert interactions["open"] == {
        "name": "open",
        "kind": "pull",
        "part": "drawer",
        "body": "drawer",
        "pose": {"position_m": [0.0, -0.145, 0.07], "approach_axis": [0.0, 1.0, 0.0]},
        "joint": {
            "name": "slide",
            "type": "prismatic",
            "axis_in_body": [0.0, -1.0, 0.0],
            "origin_in_body_m": [0.0, 0.0, 0.0],
            "limits": [0.0, 0.15],
            "start": 0.0,
            "target": 0.15,
        },
        "issues": [],
    }
    close = interactions["close"]
    assert close["joint"]["start"] == 0.15 and close["joint"]["target"] == 0.0
    assert set(interactions["store"]) == {"name", "kind", "part", "body", "pose", "issues"}


def test_holds_tool_faces_and_free_pushes_are_not_annotated(tmp_path: Path) -> None:
    cube, _ = _interactions(_cube(), tmp_path / "cube")
    rocker, _ = _interactions(_rocker(), tmp_path / "rocker")
    pitcher, document = _interactions(_pitcher(), tmp_path / "pitcher")

    assert cube == {} and list(rocker) == ["on"]
    assert sorted(pitcher) == ["fill", "place_on_lid", "pour_from_spout"]
    assert rocker["on"]["joint"]["limits"] == pytest.approx([-0.25, 0.25])
    # A declaration that serves an operation the table leaves out is no issue.
    assert document["warnings"] == []


def test_regions_keep_only_their_extent(tmp_path: Path) -> None:
    interactions, document = _interactions(_pitcher(), tmp_path)

    assert interactions["pour_from_spout"]["extent"] == {"radius_m": 0.008}
    assert interactions["place_on_lid"]["extent"] == {"size_m": [0.1, 0.08]}
    assert set(interactions["fill"]) == {"name", "kind", "part", "body", "pose", "extent", "issues"}
    assert document["symmetry"] == {"order": 1}


def test_the_document_carries_only_what_the_data_engine_reads(tmp_path: Path) -> None:
    _, document = _interactions(_drawer(), tmp_path)

    assert document["schema_version"] == 6
    assert set(document) == {
        "schema",
        "schema_version",
        "source",
        "conventions",
        "asset",
        "interactions",
        "features",
        "symmetry",
        "warnings",
    }
    assert set(document["asset"]) == {"links", "flexibles"}
    for link in document["asset"]["links"]:
        assert set(link) == {
            "body",
            "center_of_mass_in_body_m",
            "lifted_center_of_mass_in_body_m",
        }


def test_undeclared_assets_get_no_interactions_and_a_warning(tmp_path: Path) -> None:
    model = ArticulatedObject("plain", base_mode=BaseMode.FLOATING)
    body = model.part("block", inertial=Inertial.from_geometry(Box((0.04,) * 3), mass=0.05))
    body.visual(Box((0.04,) * 3), name="solid")

    document, _ = build_annotations(_export(model, tmp_path))

    assert document["interactions"] == []
    assert any("declares no interactions" in warning for warning in document["warnings"])
    assert document["symmetry"] is None


def test_annotate_writes_documents_and_preview_overlay(tmp_path: Path) -> None:
    usd_path = _export(_drawer(), tmp_path / "build")

    result = annotate_asset(usd_path, tmp_path / "training", record_id="rec_x")

    assert result.annotations_path.name == "interaction_annotations.json"
    document = json.loads(result.annotations_path.read_text(encoding="utf-8"))
    assert document["schema"] == "usdcraft.training_interactions"
    assert document["source"]["record_id"] == "rec_x"
    assert "usd_validation" not in document
    assert sorted(path.name for path in result.output_dir.iterdir()) == [
        "interaction_annotations.json",
        "interaction_preview.usda",
    ]
    assert [item["kind"] for item in document["interactions"]] == ["pull", "push", "receive"]

    preview = Usd.Stage.Open(str(result.preview_path))
    marker = preview.GetPrimAtPath("/Asset/Links/drawer/TrainingInteractions/i000")
    assert marker.IsA(UsdGeom.BasisCurves)
    assert UsdGeom.Imageable(marker).GetPurposeAttr().Get() == UsdGeom.Tokens.guide
    assert preview.GetPrimAtPath("/Asset/Links/drawer").HasAPI(UsdPhysics.RigidBodyAPI)
    pitcher = annotate_asset(
        _export(_pitcher(), tmp_path / "pitcher"), tmp_path / "pitcher_training"
    )
    pitcher_preview = Usd.Stage.Open(str(pitcher.preview_path))
    support = pitcher_preview.GetPrimAtPath("/Asset/Links/body/TrainingInteractions/i002")
    # The approach line and the closed outline of the support face.
    assert list(UsdGeom.BasisCurves(support).GetCurveVertexCountsAttr().Get()) == [2, 5]
    # The source asset is only referenced, never modified.
    source = Usd.Stage.Open(str(usd_path))
    assert not source.GetPrimAtPath("/Asset/Links/drawer/TrainingInteractions")


def test_a_dynamic_volume_is_a_flexible_with_addressable_features(tmp_path: Path) -> None:
    model = ArticulatedObject("ball", base_mode=BaseMode.FLOATING)
    ball = model.part(
        "ball",
        body_model=BodyModel.VOLUME_DEFORMABLE,
        volume_deformable=VolumeDeformableProperties.preset("firm_foam", mass=0.05),
    )
    surface = mesh_from_sdf(sdf_sphere(0.035), edge_length=0.004)
    ball.visual(mesh_from_geometry(surface, "ball_surface"), name="foam")
    model.feature("body", "grip", "ball", visuals="foam", description="the whole foam ball")
    model.interaction(
        "rest_on",
        "support",
        "ball",
        point=(0, 0, 0.035),
        approach=(0, 0, -1),
        extent=Extent.disk(0.01),
    )

    document, _ = build_annotations(_export(model, tmp_path))

    (volume,) = document["asset"]["flexibles"]
    assert volume["type"] == "volume" and volume["representation"] == "volume_deformable"
    assert volume["mass_kg"] == pytest.approx(0.05)
    (feature,) = document["features"]
    assert feature["target"]["type"] == "volume"
    assert feature["target"]["prim_path"] == volume["prim_path"]
    assert len(feature["target"]["vertices"]) > 100 and feature["body"] is None
    assert np.asarray(feature["aabb_in_body_m"]) == pytest.approx(
        np.array([[-0.035] * 3, [0.035] * 3]), abs=0.002
    )
    # Operations on a deformable are addressed through its features.
    assert document["interactions"] == [] and feature["issues"] == []
    assert not any("collider outside" in warning for warning in document["warnings"])


def test_a_latch_declaration_leaves_its_interactions_annotated(tmp_path: Path) -> None:
    interactions, document = _interactions(_latched_kettle(), tmp_path)

    assert sorted(interactions) == ["close_lid", "press_release"]
    assert interactions["close_lid"]["joint"]["start"] == 1.4
    assert "latches" not in document


def test_targets_resolve_records_build_dirs_and_files(tmp_path: Path) -> None:
    usd_path = _export(_cube(), tmp_path / "build")
    record_dir = tmp_path / "repo" / "data" / "cache" / "record_materialization" / "rec_demo"
    (record_dir / "isaac").mkdir(parents=True)
    (record_dir / "isaac" / "model.usdc").write_bytes(usd_path.read_bytes())

    record = resolve_target("rec_demo", repo_root=tmp_path / "repo", output=None)
    build = resolve_target(str(tmp_path / "build"), repo_root=tmp_path, output=None)
    single = resolve_target(str(usd_path), repo_root=tmp_path, output=tmp_path / "out")

    assert record.record_id == "rec_demo"
    assert (
        record.output_dir == tmp_path / "repo" / "data" / "cache" / "record_training" / "rec_demo"
    )
    assert build.output_dir == (tmp_path / "build" / "training").resolve()
    assert single.output_dir == tmp_path / "out" / "model"
    with pytest.raises(FileNotFoundError):
        resolve_target("rec_missing", repo_root=tmp_path / "repo", output=None)


@pytest.mark.slow
def test_cli_training_annotate(tmp_path: Path, capsys) -> None:
    _export(_drawer(), tmp_path / "build")

    assert main(["training-annotate", str(tmp_path / "build"), "--no-preview"]) == 0

    output = capsys.readouterr().out
    assert "interactions=3" in output
    document = json.loads((tmp_path / "build" / "training" / ANNOTATIONS_FILE).read_text())
    assert [item["name"] for item in document["interactions"]] == ["open", "close", "store"]


def test_promoted_record_is_annotated_into_the_training_cache(tmp_path: Path) -> None:
    from usdcraft.training.record import annotate_promoted_record

    usd_path = _export(_drawer(), tmp_path / "build")
    isaac = tmp_path / "data" / "cache" / "record_materialization" / "rec_new" / "isaac"
    isaac.mkdir(parents=True)
    (isaac / "model.usdc").write_bytes(usd_path.read_bytes())

    assert annotate_promoted_record(tmp_path, "rec_new") == []

    written = tmp_path / "data" / "cache" / "record_training" / "rec_new" / ANNOTATIONS_FILE
    document = json.loads(written.read_text(encoding="utf-8"))
    assert document["source"]["record_id"] == "rec_new"
    assert document["interactions"]


def test_promoted_record_annotation_failure_is_only_a_warning(tmp_path: Path) -> None:
    from usdcraft.training.record import annotate_promoted_record, annotation_activity

    warnings = annotate_promoted_record(tmp_path, "rec_without_materialization")

    assert len(warnings) == 1
    assert annotation_activity(warnings) == "training annotations failed"
    assert annotation_activity(
        ["Training annotations: interaction 'x': part 'y' has no rigid"]
    ) == ("training annotations written with warnings")
    assert annotation_activity([]) == "training annotations written"
    assert "uv run usdcraft training-annotate rec_without_materialization" in warnings[0]
    assert not (tmp_path / "data" / "cache" / "record_training").exists()


def _latched_kettle() -> ArticulatedObject:
    from sdk import PassiveJointSpring

    model = ArticulatedObject("kettle", base_mode=BaseMode.FLOATING)
    body = model.part("body", inertial=Inertial.from_geometry(Box((0.15, 0.15, 0.2)), mass=0.8))
    body.visual(Box((0.15, 0.15, 0.2)), origin=Origin(xyz=(0, 0, 0.1)), name="shell")
    lid = model.part("lid", inertial=Inertial.from_geometry(Box((0.1, 0.1, 0.01)), mass=0.05))
    lid.visual(Box((0.1, 0.1, 0.01)), origin=Origin(xyz=(0, 0.05, 0.005)), name="lid_plate")
    button = model.part("button", inertial=Inertial.from_geometry(Box((0.02,) * 3), mass=0.01))
    button.visual(Box((0.02,) * 3), origin=Origin(xyz=(0, 0, 0.01)), name="release_cap")
    model.articulation(
        "lid_hinge",
        ArticulationType.REVOLUTE,
        body,
        lid,
        origin=Origin(xyz=(0, -0.05, 0.2)),
        axis=(-1.0, 0.0, 0.0),
        motion_limits=MotionLimits(lower=0.0, upper=1.4),
        passive_spring=PassiveJointSpring(stiffness=0.2, reference=1.4),
    )
    model.articulation(
        "release_travel",
        ArticulationType.PRISMATIC,
        body,
        button,
        origin=Origin(xyz=(0, -0.07, 0.21)),
        axis=(0.0, 0.0, -1.0),
        motion_limits=MotionLimits(lower=0.0, upper=0.003),
    )
    model.latch(
        "lid_catch",
        "lid_hinge",
        hold=0.0,
        release_joint="release_travel",
        release_at=0.002,
        description="the lid stays shut until the release button is pressed",
    )
    model.interaction(
        "press_release",
        "press",
        "button",
        point=(0, 0, 0.02),
        approach=(0, 0, -1),
        joint="release_travel",
        target=0.003,
    )
    model.interaction(
        "close_lid",
        "rotate",
        "lid",
        point=(0, 0.09, 0.01),
        approach=(0, 0, -1),
        closing=(0, 1, 0),
        width=0.01,
        joint="lid_hinge",
        start=1.4,
        target=0.0,
    )
    return model
