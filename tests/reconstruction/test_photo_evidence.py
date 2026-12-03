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

import csv
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from usdcraft.reconstruction import photo_evidence as pe
from usdcraft.reconstruction.provider_batch import load_reconstruction_batch
from usdcraft.reconstruction.provider_tools import (
    PHOTO_TOOL_NAME,
    build_reconstruction_tool_schemas,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SIZE = (320, 240)
K = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]])
# A camera 0.5 m above the support plane looking straight down at the origin.
T_C_O = np.array(
    [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.5], [0.0, 0.0, 0.0, 1.0]]
)


def _box(width: float, length: float = 0.10, height: float = 0.012, *, x: float = 0.0):
    lo = np.array([x - width / 2, -length / 2, 0.0])
    hi = np.array([x + width / 2, length / 2, height])
    corners = np.array([[(lo, hi)[i >> k & 1][k] for k in range(3)] for i in range(8)])
    faces = np.array(
        [
            [0, 2, 1],
            [1, 2, 3],
            [4, 5, 6],
            [5, 7, 6],
            [0, 1, 4],
            [1, 5, 4],
            [2, 6, 3],
            [3, 6, 7],
            [0, 4, 2],
            [2, 4, 6],
            [1, 3, 5],
            [3, 7, 5],
        ]
    )
    return corners, faces


def _package(root: Path, *, mask_width: float = 0.03) -> Path:
    """A registered package whose mask is a box `mask_width` wide; returns the manifest."""
    root.mkdir(parents=True, exist_ok=True)
    camera = pe.Camera(K=K, T_C_W=T_C_O, size=SIZE)
    ids, _, _ = pe.render_part_ids(camera, [("box", *_box(mask_width))])
    Image.fromarray(((ids >= 0) * 255).astype(np.uint8)).save(root / "mask.png")
    Image.fromarray(np.zeros((SIZE[1], SIZE[0]), np.uint8)).save(root / "occluder.png")
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (SIZE[1], SIZE[0], 3), dtype=np.uint8)).save(
        root / "frame.png"
    )
    box = (40, 20, 280, 220)
    Image.open(root / "frame.png").crop(box).save(root / "crop.png")
    source = root / "source.bin"
    source.write_bytes(b"source mesh bytes")
    manifest = {
        "schema": pe.PHOTO_EVIDENCE_SCHEMA,
        "source_sha256": pe.sha256_file(source),
        "image": {"path": "frame.png", "size_px": list(SIZE), "undistorted": True},
        "semantic_crop": {
            "sha256": pe.sha256_file(root / "crop.png"),
            "box_px": list(box),
            "resize": 1.0,
        },
        "camera": {"model": "pinhole_opencv", "K": K.tolist()},
        "mask": {"path": "mask.png"},
        "occlusion": {"path": "occluder.png"},
        "registration": {"T_C_O": T_C_O.tolist(), "boundary_tolerance_px": 1},
    }
    path = root / "photo_evidence.json"
    path.write_text(json.dumps(manifest))
    return path


def _staged(tmp_path: Path, *, mask_width: float = 0.03) -> Path:
    manifest = _package(tmp_path / "package", mask_width=mask_width)
    evidence = pe.load_photo_evidence(manifest)
    staged = tmp_path / "staged"
    staged.mkdir()
    for path in evidence.files:
        shutil.copy2(path, staged / path.name)
    pe.write_staged_camera(evidence, staged / pe.STAGED_CAMERA_NAME, source_to_world=np.eye(4))
    return staged


def test_package_validates_and_binds_to_its_source_and_crop(tmp_path: Path) -> None:
    manifest = _package(tmp_path)
    evidence = pe.load_photo_evidence(manifest)
    assert [path.name for path in evidence.files] == [
        "photo_evidence.json",
        "frame.png",
        "mask.png",
        "occluder.png",
    ]
    pe.check_photo_evidence_binding(
        evidence,
        source_path=manifest.parent / "source.bin",
        semantic_image_path=manifest.parent / "crop.png",
    )
    other = manifest.parent / "other.bin"
    other.write_bytes(b"another mesh")
    with pytest.raises(pe.PhotoEvidenceError, match="source_sha256"):
        pe.check_photo_evidence_binding(
            evidence, source_path=other, semantic_image_path=manifest.parent / "crop.png"
        )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda m: m["registration"].update(T_C_O=(np.diag([2, 1, 1, 1]) @ T_C_O).tolist()),
            "rigid",
        ),
        (lambda m: m["mask"].update(path="../mask.png"), "file name"),
        (lambda m: m["image"].update(undistorted=False), "undistorted"),
        (lambda m: m["semantic_crop"].update(box_px=[0, 0, 999, 10]), "inside the photo"),
    ],
)
def test_malformed_packages_are_rejected(tmp_path: Path, change, message: str) -> None:
    manifest = _package(tmp_path)
    data = json.loads(manifest.read_text())
    change(data)
    manifest.write_text(json.dumps(data))
    with pytest.raises(pe.PhotoEvidenceError, match=message):
        pe.load_photo_evidence(manifest)


def test_compare_reports_a_too_wide_part_in_millimetres(tmp_path: Path) -> None:
    staged = pe.load_staged_photo_evidence(_staged(tmp_path, mask_width=0.03))
    parts = [("body", *_box(0.05))]  # 10 mm too wide on each side
    ids, depth, names = pe.render_part_ids(staged.camera, parts)
    result = pe.compare_silhouette(
        staged.camera,
        ids,
        depth,
        names,
        staged.mask,
        staged.occluder,
        tolerance_px=staged.tolerance_px,
        T_W_C=staged.T_W_C,
    )
    (body,) = result["parts"]
    assert body["part"] == "body"
    assert body["outward_mm_p50"] == pytest.approx(10.0, abs=1.5)
    assert {region["kind"] for region in result["regions"]} == {"candidate_only"}
    assert result["iou"] == pytest.approx(0.6, abs=0.03)

    matching = pe.compare_silhouette(
        staged.camera,
        *pe.render_part_ids(staged.camera, [("body", *_box(0.03))]),
        staged.mask,
        staged.occluder,
        tolerance_px=staged.tolerance_px,
        T_W_C=staged.T_W_C,
    )
    assert matching["tolerant_iou"] > 0.97 and not matching["regions"]


def test_baseline_and_staged_camera_follow_the_source_frame(tmp_path: Path) -> None:
    staged = _staged(tmp_path)
    shifted = np.eye(4)
    shifted[:3, 3] = (0.02, 0.0, 0.0)  # the staged frame is the source moved +20 mm in X
    evidence = pe.load_photo_evidence(staged / "photo_evidence.json")
    pe.write_staged_camera(evidence, staged / pe.STAGED_CAMERA_NAME, source_to_world=shifted)
    camera = pe.load_staged_photo_evidence(staged).camera
    ids, depth, names = pe.render_part_ids(camera, [("source", *_box(0.03, x=0.02))])
    result = pe.compare_silhouette(
        camera,
        ids,
        depth,
        names,
        pe.load_staged_photo_evidence(staged).mask,
        None,
        tolerance_px=1,
        T_W_C=np.linalg.inv(camera.T_C_W),
    )
    assert result["tolerant_iou"] > 0.97


def test_compare_photo_tool_exists_only_with_photo_evidence() -> None:
    plain = [schema["name"] for schema in build_reconstruction_tool_schemas()]
    with_photo = [
        schema["name"] for schema in build_reconstruction_tool_schemas(photo_evidence=True)
    ]
    assert PHOTO_TOOL_NAME not in plain
    assert with_photo == [*plain[:-2], PHOTO_TOOL_NAME, *plain[-2:]]


def test_author_task_adds_the_photo_section_only_with_photo_evidence(tmp_path: Path) -> None:
    from usdcraft.reconstruction.prompt import build_reconstruction_author_prompt

    def task(photo_dir: Path | None, access: str, *, outlined: bool = False) -> str:
        workspace = SimpleNamespace(
            repo_root=REPOSITORY_ROOT,
            semantic_image_path=tmp_path / "inputs" / "semantic_image.png",
            photo_evidence_dir=photo_dir,
            semantic_target_outlined=outlined,
            photo_detail_image_path=(
                photo_dir / pe.SEMANTIC_DETAIL_NAME if outlined and photo_dir else None
            ),
        )
        return build_reconstruction_author_prompt(
            workspace=workspace,  # type: ignore[arg-type]
            user_guidance=None,
            check_command="check_model",
            compile_command="compile_model",
            axial_reencode_command="check_axial",
            measure_command="usdcraft recon-measure-face inputs/axial.txt",
            reference_access=access,  # type: ignore[arg-type]
        )

    for access, tool in (("provider_tools", "compare_photo"), ("shell", "recon-compare-photo")):
        plain = task(None, access)
        photo = task(tmp_path / "inputs" / "photo_evidence", access)
        assert "REGISTERED PHOTO EVIDENCE" not in plain and tool not in plain
        assert "REGISTERED PHOTO EVIDENCE" in photo and tool in photo
        assert "Attached image 2: `inputs/photo_evidence/baseline.png`" in photo
        assert "outlined in magenta" not in photo
        framed = task(tmp_path / "inputs" / "photo_evidence", access, outlined=True)
        assert "Attached image 2: `inputs/photo_evidence/semantic_detail.png`" in framed
        assert "Attached image 3: `inputs/photo_evidence/baseline.png`" in framed
        assert framed.count("outlined in magenta") >= 2


def test_batch_csv_photo_evidence_resolves_from_the_csv_directory(tmp_path: Path) -> None:
    csv_path = tmp_path / "rows.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row_id", "source_path", "image_path", "photo_evidence"])
        writer.writerow(["a", "a.ply", "a.png", "a/photo_evidence.json"])
        writer.writerow(["b", "b.ply", "b.png", ""])
    first, second = load_reconstruction_batch(csv_path)
    assert first.photo_evidence == (tmp_path / "a" / "photo_evidence.json").resolve()
    assert second.photo_evidence is None


def _annotated(tmp_path: Path) -> Path:
    manifest = _package(tmp_path / "package")
    pe.annotate_photo_evidence(manifest)
    return manifest


def test_annotation_draws_outline_outside_the_mask_and_a_close_up(tmp_path: Path) -> None:
    manifest = _annotated(tmp_path)
    root = manifest.parent
    evidence = pe.load_photo_evidence(manifest)
    assert evidence.target_outline == pe.TargetOutline(color_rgb=(255, 0, 255), width_px=2)
    assert evidence.detail is not None and evidence.files[-1].name == pe.SEMANTIC_DETAIL_NAME
    mask = np.asarray(Image.open(root / "mask.png").convert("L")) > 127
    photo = np.asarray(Image.open(root / "frame.png").convert("RGB"))
    semantic = np.asarray(Image.open(root / pe.SEMANTIC_IMAGE_NAME).convert("RGB"))
    ring = pe.target_outline_pixels(mask, 2)
    assert not (ring & mask).any() and ring.any()
    assert (semantic[ring] == (255, 0, 255)).all()
    assert (semantic[~ring] == photo[~ring]).all()
    box = evidence.detail.box
    ys, xs = np.nonzero(mask)
    assert box[0] <= xs.min() and xs.max() < box[2] and box[1] <= ys.min() and ys.max() < box[3]
    assert min(box[2] - box[0], box[3] - box[1]) >= pe.DETAIL_MIN_PX
    with Image.open(evidence.detail.path) as detail:
        assert min(detail.size) == pe.DETAIL_SHORT_SIDE_PX or evidence.detail.resize == 1.0
        assert max(detail.size) <= pe.DETAIL_MAX_SIDE_PX or evidence.detail.resize == 1.0
    pe.check_photo_evidence_binding(
        evidence,
        source_path=root / "source.bin",
        semantic_image_path=root / pe.SEMANTIC_IMAGE_NAME,
    )
    assert pe.semantic_layout(manifest) == (True, pe.SEMANTIC_DETAIL_NAME)
    assert pe.semantic_target_outlined(manifest) and not pe.semantic_target_outlined(None)


def test_outline_skips_the_photo_border() -> None:
    mask = np.zeros((6, 6), bool)
    mask[0:2, 0:2] = True
    ring = pe.target_outline_pixels(mask, 1)
    assert ring.sum() == 4 and not ring[0:2, 0:2].any()


@pytest.mark.parametrize("target", ["semantic", "detail"])
def test_annotated_images_must_match_pixel_for_pixel(tmp_path: Path, target: str) -> None:
    manifest = _annotated(tmp_path)
    root = manifest.parent
    name = pe.SEMANTIC_IMAGE_NAME if target == "semantic" else pe.SEMANTIC_DETAIL_NAME
    image = Image.open(root / name).convert("RGB")
    # One pixel away from the outline, so a mean-difference rule would accept it.
    image.putpixel((image.width - 1, image.height - 1), (1, 2, 3))
    image.save(root / name)
    data = json.loads(manifest.read_text())
    field = data["semantic_crop"] if target == "semantic" else data["semantic_detail"]
    field["sha256"] = pe.sha256_file(root / name)
    manifest.write_text(json.dumps(data))
    with pytest.raises(pe.PhotoEvidenceError, match="differs from the one drawn"):
        pe.check_semantic_images(
            pe.load_photo_evidence(manifest), semantic_image_path=root / pe.SEMANTIC_IMAGE_NAME
        )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda m: m["semantic_crop"].update(box_px=[0, 0, 100, 100]), "whole photo"),
        (lambda m: m["semantic_crop"]["annotation"].update(kind="box"), "kind"),
        (lambda m: m["semantic_detail"].update(box_px=[0, 0, 10, 10]), "whole object mask"),
        (lambda m: m["semantic_crop"].pop("annotation"), "requires semantic_crop.annotation"),
        (lambda m: m["semantic_detail"].update(sha256="0" * 64), "semantic_detail.sha256"),
    ],
)
def test_annotated_manifest_rejects_inconsistent_fields(
    tmp_path: Path, change, message: str
) -> None:
    manifest = _annotated(tmp_path)
    data = json.loads(manifest.read_text())
    change(data)
    manifest.write_text(json.dumps(data))
    with pytest.raises(pe.PhotoEvidenceError, match=message):
        pe.load_photo_evidence(manifest)


def test_annotate_command_writes_the_pair_and_prints_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from usdcraft.cli import main

    manifest = _package(tmp_path / "package")
    assert main(["recon-annotate-photo", str(manifest)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert Path(printed["semantic_image"]).name == pe.SEMANTIC_IMAGE_NAME
    assert Path(printed["semantic_detail"]).is_file()
    assert pe.load_photo_evidence(manifest).target_outline is not None
