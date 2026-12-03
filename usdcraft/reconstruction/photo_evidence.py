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

"""Registered photo evidence: a calibrated photo, its object mask and the source's pose in it.

An optional Reconstruction input (``--photo-evidence`` / CSV ``photo_evidence``). The producer
registers the source mesh to the object's mask with a calibrated camera, so a silhouette drawn
with that camera differs from the mask only by shape. The Host checks the package mechanically,
freezes it with the other inputs, and compares the source with the mask once (the baseline). The
Author then compares each compiled candidate the same way (``compare_photo`` /
``recon-compare-photo``). Runs without the package are unchanged.

Every comparison is in frame pixels of the undistorted photo; millimetre values are pixel
distances scaled by the candidate's depth at that pixel (``mm = px * z / f``).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence, cast

import numpy as np
from PIL import Image, ImageDraw

from usdcraft.pipeline.hashing import sha256_file

PHOTO_EVIDENCE_SCHEMA = "usdcraft.photo_evidence.v1"
STAGED_CAMERA_SCHEMA = "usdcraft.photo_evidence_camera.v1"
# The Author workspace directory and the Host-derived camera file inside it.
STAGED_DIR_NAME = "photo_evidence"
STAGED_CAMERA_NAME = "camera.json"
BASELINE_JSON_NAME = "baseline.json"
BASELINE_IMAGE_NAME = "baseline.png"
MAX_IMAGE_PIXELS = 4096 * 4096
# Surface samples per square pixel of projected triangle area; enough for a hole-free silhouette.
SAMPLES_PER_PIXEL = 3.0
MAX_SAMPLES = 6_000_000
MAX_TRIANGLES = 2_000_000
MAX_REGIONS = 8
MIN_REGION_PIXELS = 12
SOURCE_PART = "source"
# The Host-drawn semantic image pair of an annotated package: the full photo with the target's
# outline, and a clean enlarged close-up of the target and its neighbours.
SEMANTIC_IMAGE_NAME = "semantic.png"
SEMANTIC_DETAIL_NAME = "semantic_detail.png"
TARGET_OUTLINE_KIND = "mask_outline"
TARGET_OUTLINE_COLOR = (255, 0, 255)
TARGET_OUTLINE_WIDTH_PX = 2
DETAIL_MARGIN = 0.5
DETAIL_MIN_PX = 96
DETAIL_SHORT_SIDE_PX = 256
DETAIL_MAX_SIDE_PX = 384


class PhotoEvidenceError(ValueError):
    """The photo evidence package is malformed or does not belong to this request."""


@dataclass(frozen=True, slots=True)
class TargetOutline:
    """How the semantic image marks the target: an outline just outside its mask."""

    color_rgb: tuple[int, int, int]
    width_px: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": TARGET_OUTLINE_KIND,
            "color_rgb": list(self.color_rgb),
            "width_px": self.width_px,
        }


@dataclass(frozen=True, slots=True)
class SemanticDetail:
    """A clean enlarged close-up of the photo around the target, beside the manifest."""

    path: Path
    sha256: str
    box: tuple[int, int, int, int]
    resize: float


@dataclass(frozen=True, slots=True)
class PhotoEvidence:
    """A mechanically valid photo evidence package (files resolved, numbers checked)."""

    manifest_path: Path
    image_path: Path
    mask_path: Path
    occluder_path: Path | None
    size: tuple[int, int]
    K: np.ndarray
    T_C_O: np.ndarray
    source_sha256: str
    semantic_crop_sha256: str
    semantic_crop_box: tuple[int, int, int, int]
    semantic_crop_resize: float
    boundary_tolerance_px: float
    registration: Mapping[str, Any]
    # Set when the semantic image is the full photo with the target outlined (not a crop).
    target_outline: TargetOutline | None = None
    detail: SemanticDetail | None = None

    @property
    def files(self) -> tuple[Path, ...]:
        """Every file of the package, manifest first."""
        files = [self.manifest_path, self.image_path, self.mask_path]
        if self.occluder_path is not None:
            files.append(self.occluder_path)
        if self.detail is not None:
            files.append(self.detail.path)
        return tuple(files)


def _finite_matrix(value: object, shape: tuple[int, int], *, label: str) -> np.ndarray:
    try:
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise PhotoEvidenceError(f"{label} must be a numeric {shape} matrix") from exc
    if matrix.shape != shape or not np.all(np.isfinite(matrix)):
        raise PhotoEvidenceError(f"{label} must be a finite {shape} matrix")
    return matrix


def _package_file(root: Path, value: object, *, label: str) -> Path:
    relative = Path(str(value or ""))
    if not str(value or "").strip() or len(relative.parts) != 1 or relative.name in {".", ".."}:
        raise PhotoEvidenceError(f"{label} must be a file name beside photo_evidence.json")
    path = (root / relative).resolve()
    if not path.is_file():
        raise PhotoEvidenceError(f"{label} is missing: {path}")
    return path


def _binary_image(path: Path, size: tuple[int, int], *, label: str) -> np.ndarray:
    with Image.open(path) as image:
        if image.size != size:
            raise PhotoEvidenceError(f"{label} is {image.size}, expected the photo size {size}")
        return np.asarray(image.convert("L")) > 127


def load_photo_evidence(path: Path) -> PhotoEvidence:
    """Read and mechanically validate one ``photo_evidence.json`` package."""

    manifest_path = Path(path).expanduser().resolve()
    if not manifest_path.is_file():
        raise PhotoEvidenceError(f"Photo evidence manifest is not a file: {manifest_path}")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PhotoEvidenceError(f"Photo evidence manifest is not JSON: {exc}") from exc
    return _parse_photo_evidence(manifest_path, data)


def _parse_photo_evidence(manifest_path: Path, data: object) -> PhotoEvidence:
    if not isinstance(data, dict) or data.get("schema") != PHOTO_EVIDENCE_SCHEMA:
        raise PhotoEvidenceError(f"Photo evidence schema must be {PHOTO_EVIDENCE_SCHEMA!r}")
    root = manifest_path.parent
    image = data.get("image") or {}
    if image.get("undistorted") is not True:
        raise PhotoEvidenceError("Photo evidence image must be undistorted")
    image_path = _package_file(root, image.get("path"), label="image.path")
    try:
        width, height = (int(v) for v in image.get("size_px") or ())
    except (TypeError, ValueError) as exc:
        raise PhotoEvidenceError("image.size_px must be [width, height]") from exc
    if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
        raise PhotoEvidenceError("image.size_px is out of range")
    size = (width, height)
    with Image.open(image_path) as photo:
        if photo.size != size:
            raise PhotoEvidenceError(f"Photo is {photo.size}, manifest says {size}")
    camera = data.get("camera") or {}
    if camera.get("model") != "pinhole_opencv":
        raise PhotoEvidenceError("camera.model must be 'pinhole_opencv'")
    K = _finite_matrix(camera.get("K"), (3, 3), label="camera.K")
    if K[0, 0] <= 0 or K[1, 1] <= 0 or abs(K[0, 1]) > 1e-9 or np.any(K[2] != (0, 0, 1)):
        raise PhotoEvidenceError("camera.K must be an upper pinhole matrix with positive focals")
    mask_path = _package_file(root, (data.get("mask") or {}).get("path"), label="mask.path")
    if not _binary_image(mask_path, size, label="mask").any():
        raise PhotoEvidenceError("The object mask is empty")
    occlusion = data.get("occlusion")
    occluder_path = None
    if occlusion:
        occluder_path = _package_file(root, occlusion.get("path"), label="occlusion.path")
        _binary_image(occluder_path, size, label="occluder")
    registration = data.get("registration") or {}
    T = _finite_matrix(registration.get("T_C_O"), (4, 4), label="registration.T_C_O")
    rotation = T[:3, :3]
    if (
        np.any(T[3] != (0, 0, 0, 1))
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
        or abs(np.linalg.det(rotation) - 1.0) > 1e-4
    ):
        raise PhotoEvidenceError("registration.T_C_O must be a rigid transform without scale")
    tolerance = float(registration.get("boundary_tolerance_px", 3))
    if not math.isfinite(tolerance) or not 0 <= tolerance <= 50:
        raise PhotoEvidenceError("registration.boundary_tolerance_px is out of range")
    crop = data.get("semantic_crop") or {}
    try:
        box = tuple(int(v) for v in crop.get("box_px") or ())
    except (TypeError, ValueError) as exc:
        raise PhotoEvidenceError("semantic_crop.box_px must be four integers") from exc
    if len(box) != 4 or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
        raise PhotoEvidenceError("semantic_crop.box_px must lie inside the photo")
    resize = float(crop.get("resize", 1.0))
    if not math.isfinite(resize) or resize <= 0:
        raise PhotoEvidenceError("semantic_crop.resize must be positive")
    hashes = {"source_sha256": data.get("source_sha256"), "crop": crop.get("sha256")}
    for label, value in hashes.items():
        if not (isinstance(value, str) and len(value) == 64):
            raise PhotoEvidenceError(f"{label} must be a sha256 hex digest")
    outline = _target_outline(crop.get("annotation"), box=box, resize=resize, size=size)
    detail = _semantic_detail(root, data.get("semantic_detail"), size=size, mask_path=mask_path)
    if detail is not None and outline is None:
        raise PhotoEvidenceError("semantic_detail requires semantic_crop.annotation")
    return PhotoEvidence(
        manifest_path=manifest_path,
        image_path=image_path,
        mask_path=mask_path,
        occluder_path=occluder_path,
        size=size,
        K=K,
        T_C_O=T,
        source_sha256=str(data["source_sha256"]),
        semantic_crop_sha256=str(crop["sha256"]),
        semantic_crop_box=(box[0], box[1], box[2], box[3]),
        semantic_crop_resize=resize,
        boundary_tolerance_px=tolerance,
        registration=dict(registration),
        target_outline=outline,
        detail=detail,
    )


def _target_outline(
    value: object, *, box: tuple[int, ...], resize: float, size: tuple[int, int]
) -> TargetOutline | None:
    if value is None:
        return None
    if not isinstance(value, dict) or value.get("kind") != TARGET_OUTLINE_KIND:
        raise PhotoEvidenceError(f"semantic_crop.annotation.kind must be {TARGET_OUTLINE_KIND!r}")
    try:
        color = tuple(int(v) for v in value.get("color_rgb") or ())
        width = int(value["width_px"])
    except (KeyError, TypeError, ValueError) as exc:
        raise PhotoEvidenceError("semantic_crop.annotation needs color_rgb and width_px") from exc
    if len(color) != 3 or not all(0 <= v <= 255 for v in color) or not 1 <= width <= 8:
        raise PhotoEvidenceError("semantic_crop.annotation color_rgb or width_px is out of range")
    if box != (0, 0, size[0], size[1]) or resize != 1.0:
        raise PhotoEvidenceError(
            "An annotated semantic image is the whole photo: box_px [0, 0, W, H], resize 1.0"
        )
    return TargetOutline(color_rgb=(color[0], color[1], color[2]), width_px=width)


def _semantic_detail(
    root: Path, value: object, *, size: tuple[int, int], mask_path: Path
) -> SemanticDetail | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise PhotoEvidenceError("semantic_detail must be an object")
    path = _package_file(root, value.get("path"), label="semantic_detail.path")
    sha = value.get("sha256")
    if not (isinstance(sha, str) and len(sha) == 64) or sha256_file(path) != sha:
        raise PhotoEvidenceError("semantic_detail.sha256 does not match semantic_detail.path")
    try:
        box = tuple(int(v) for v in value.get("box_px") or ())
        resize = float(value["resize"])
    except (KeyError, TypeError, ValueError) as exc:
        raise PhotoEvidenceError("semantic_detail needs box_px and resize") from exc
    if len(box) != 4 or not (0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1]):
        raise PhotoEvidenceError("semantic_detail.box_px must lie inside the photo")
    if not math.isfinite(resize) or not 0 < resize <= 16:
        raise PhotoEvidenceError("semantic_detail.resize is out of range")
    ys, xs = np.nonzero(_binary_image(mask_path, size, label="mask"))
    if xs.min() < box[0] or ys.min() < box[1] or xs.max() >= box[2] or ys.max() >= box[3]:
        raise PhotoEvidenceError("semantic_detail.box_px must contain the whole object mask")
    return SemanticDetail(
        path=path, sha256=sha, box=(box[0], box[1], box[2], box[3]), resize=resize
    )


# --- semantic images of an annotated package ---------------------------------------------


def target_outline_pixels(mask: np.ndarray, width_px: int) -> np.ndarray:
    """Pixels outside the mask within ``width_px`` 4-connected steps of it.

    The outline lies outside the object so it hides none of the object's own pixels. Nothing exists
    beyond the photo border, so a mask touching the border has no outline along it.
    """

    from scipy import ndimage

    grown = ndimage.binary_dilation(
        mask,
        structure=ndimage.generate_binary_structure(2, 1),
        iterations=width_px,
        border_value=0,
    )
    return grown & ~mask


def draw_target_outline(
    photo: Image.Image, mask: np.ndarray, outline: TargetOutline
) -> Image.Image:
    """The whole photo with the target's outline drawn just outside its mask."""

    pixels = np.asarray(photo.convert("RGB")).copy()
    pixels[target_outline_pixels(mask, outline.width_px)] = outline.color_rgb
    return Image.fromarray(pixels)


def semantic_detail_box(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Close-up window: the mask box grown by ``DETAIL_MARGIN`` per side, at least
    ``DETAIL_MIN_PX`` square, centred on the mask and kept inside the photo."""

    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1

    def span(low: int, high: int, limit: int) -> tuple[int, int]:
        extent = min(limit, max(math.ceil((high - low) * (1 + 2 * DETAIL_MARGIN)), DETAIL_MIN_PX))
        start = int(round((low + high - extent) / 2))
        start = min(max(start, 0), limit - extent)
        return start, start + extent

    left, right = span(x0, x1, width)
    top, bottom = span(y0, y1, height)
    return left, top, right, bottom


def semantic_detail_resize(box: tuple[int, int, int, int]) -> float:
    """Enlargement that brings the short side to ``DETAIL_SHORT_SIDE_PX`` with the long side at
    most ``DETAIL_MAX_SIDE_PX``; a window already that large keeps its photo resolution."""

    width, height = box[2] - box[0], box[3] - box[1]
    scale = min(DETAIL_SHORT_SIDE_PX / min(width, height), DETAIL_MAX_SIDE_PX / max(width, height))
    return round(max(1.0, scale), 6)


def render_semantic_detail(
    photo: Image.Image, box: tuple[int, int, int, int], resize: float
) -> Image.Image:
    size = (
        max(1, round((box[2] - box[0]) * resize)),
        max(1, round((box[3] - box[1]) * resize)),
    )
    region = photo.convert("RGB").crop(box)
    return region if region.size == size else region.resize(size, Image.Resampling.LANCZOS)


def annotate_photo_evidence(manifest_path: Path) -> Path:
    """Draw the package's semantic image pair and declare both in its manifest.

    Writes ``semantic.png`` (the whole photo with the target outlined) and ``semantic_detail.png``
    (a clean close-up) beside ``photo_evidence.json`` and rewrites its ``semantic_crop`` and
    ``semantic_detail``. Returns the semantic image path, the Reconstruction semantic image.
    """

    manifest_path = Path(manifest_path).expanduser().resolve()
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        size = [int(v) for v in data["image"]["size_px"]]
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise PhotoEvidenceError(f"Photo evidence manifest is unreadable: {exc}") from exc
    # The semantic fields are what this writes; validate everything else as it stands.
    data.pop("semantic_detail", None)
    data["semantic_crop"] = {"sha256": "0" * 64, "box_px": [0, 0, *size], "resize": 1.0}
    evidence = _parse_photo_evidence(manifest_path, data)
    root = manifest_path.parent
    mask = _binary_image(evidence.mask_path, evidence.size, label="mask")
    outline = TargetOutline(color_rgb=TARGET_OUTLINE_COLOR, width_px=TARGET_OUTLINE_WIDTH_PX)
    box = semantic_detail_box(mask)
    resize = semantic_detail_resize(box)
    semantic_path = root / SEMANTIC_IMAGE_NAME
    detail_path = root / SEMANTIC_DETAIL_NAME
    with Image.open(evidence.image_path) as photo:
        draw_target_outline(photo, mask, outline).save(semantic_path)
        render_semantic_detail(photo, box, resize).save(detail_path)
    data["semantic_crop"] = {
        "sha256": sha256_file(semantic_path),
        "box_px": [0, 0, evidence.size[0], evidence.size[1]],
        "resize": 1.0,
        "annotation": outline.to_dict(),
    }
    data["semantic_detail"] = {
        "path": SEMANTIC_DETAIL_NAME,
        "sha256": sha256_file(detail_path),
        "box_px": list(box),
        "resize": resize,
    }
    manifest_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    check_semantic_images(load_photo_evidence(manifest_path), semantic_image_path=semantic_path)
    return semantic_path


def semantic_target_outlined(manifest_path: Path | None) -> bool:
    """Whether a photo package declares its semantic image as the whole photo with the target
    outlined; a missing or malformed package answers False and is reported by its validation."""

    if manifest_path is None:
        return False
    try:
        return semantic_layout(Path(manifest_path).expanduser())[0]
    except (OSError, ValueError, AttributeError):
        return False


def semantic_layout(manifest_path: Path) -> tuple[bool, str | None]:
    """Of an already validated manifest: whether the semantic image outlines the target in the
    whole photo, and the close-up's file name."""

    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    detail = data.get("semantic_detail") or {}
    return (
        bool((data.get("semantic_crop") or {}).get("annotation")),
        str(detail["path"]) if detail.get("path") else None,
    )


def check_photo_evidence_binding(
    evidence: PhotoEvidence, *, source_path: Path, semantic_image_path: Path
) -> None:
    """The package must name this request's source file and its semantic image of the photo."""

    if sha256_file(source_path) != evidence.source_sha256:
        raise PhotoEvidenceError(
            "Photo evidence source_sha256 does not match the Reconstruction source file"
        )
    check_semantic_images(evidence, semantic_image_path=semantic_image_path)


def check_semantic_images(evidence: PhotoEvidence, *, semantic_image_path: Path) -> None:
    """The semantic image (and close-up) must be exactly what the package declares of its photo.

    An annotated package is redrawn from its photo and mask and must match pixel for pixel; a
    plain crop must match the declared region of the photo.
    """

    if sha256_file(semantic_image_path) != evidence.semantic_crop_sha256:
        raise PhotoEvidenceError(
            "Photo evidence semantic_crop.sha256 does not match the semantic image"
        )
    with Image.open(evidence.image_path) as photo, Image.open(semantic_image_path) as semantic:
        if evidence.target_outline is not None:
            mask = _binary_image(evidence.mask_path, evidence.size, label="mask")
            _require_identical(
                semantic,
                draw_target_outline(photo, mask, evidence.target_outline),
                label="Semantic image",
            )
            if evidence.detail is not None:
                with Image.open(evidence.detail.path) as detail:
                    _require_identical(
                        detail,
                        render_semantic_detail(photo, evidence.detail.box, evidence.detail.resize),
                        label="Semantic close-up",
                    )
            return
        x0, y0, x1, y1 = evidence.semantic_crop_box
        region = photo.convert("RGB").crop((x0, y0, x1, y1))
        expected = (
            max(1, round((x1 - x0) * evidence.semantic_crop_resize)),
            max(1, round((y1 - y0) * evidence.semantic_crop_resize)),
        )
        if semantic.size != expected:
            raise PhotoEvidenceError(
                f"Semantic image is {semantic.size}; the declared crop gives {expected}"
            )
        if evidence.semantic_crop_resize == 1.0:
            difference = np.abs(
                np.asarray(region, dtype=np.int16)
                - np.asarray(semantic.convert("RGB"), dtype=np.int16)
            )
            if float(difference.mean()) > 2.0:
                raise PhotoEvidenceError(
                    "Semantic image differs from the declared crop of the evidence photo"
                )


def _require_identical(actual: Image.Image, expected: Image.Image, *, label: str) -> None:
    if actual.size != expected.size:
        raise PhotoEvidenceError(f"{label} is {actual.size}; the package declares {expected.size}")
    if not np.array_equal(np.asarray(actual.convert("RGB")), np.asarray(expected)):
        raise PhotoEvidenceError(
            f"{label} differs from the one drawn from the evidence photo and mask"
        )


# --- rendering -----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Camera:
    """Pinhole camera seeing the staged world frame: pixel = K @ (R @ p + t)."""

    K: np.ndarray
    T_C_W: np.ndarray
    size: tuple[int, int]

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        camera = points @ self.T_C_W[:3, :3].T + self.T_C_W[:3, 3]
        z = camera[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.K[0, 0] * camera[:, 0] / z + self.K[0, 2]
            v = self.K[1, 1] * camera[:, 1] / z + self.K[1, 2]
        return np.stack([u, v], axis=1), z

    @property
    def focal(self) -> float:
        return float((self.K[0, 0] + self.K[1, 1]) / 2)


def render_part_ids(
    camera: Camera, parts: Sequence[tuple[str, np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Visible part index (-1 = none) and depth per pixel for triangle meshes in world metres.

    The surface is sampled densely enough that every covered pixel receives several samples, and
    the nearest sample wins; a one-pixel closing fills the remaining pinholes.
    """

    from scipy import ndimage

    width, height = camera.size
    names = [name for name, _, _ in parts]
    total = sum(len(faces) for _, _, faces in parts)
    if total > MAX_TRIANGLES:
        raise ValueError(f"Photo comparison exceeds {MAX_TRIANGLES} triangles")
    rng = np.random.default_rng(7)
    pixel_chunks, depth_chunks, id_chunks = [], [], []
    for index, (_, vertices, faces) in enumerate(parts):
        vertices = np.asarray(vertices, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int64)
        if len(faces) == 0:
            continue
        uv, z = camera.project(vertices)
        tri_uv = uv[faces]
        area = 0.5 * np.abs(
            (tri_uv[:, 1, 0] - tri_uv[:, 0, 0]) * (tri_uv[:, 2, 1] - tri_uv[:, 0, 1])
            - (tri_uv[:, 2, 0] - tri_uv[:, 0, 0]) * (tri_uv[:, 1, 1] - tri_uv[:, 0, 1])
        )
        in_front = np.all(z[faces] > 1e-6, axis=1) & np.isfinite(area)
        counts = np.where(in_front, np.ceil(area * SAMPLES_PER_PIXEL).astype(np.int64) + 1, 0)
        if counts.sum() > MAX_SAMPLES:
            counts = np.ceil(counts * (MAX_SAMPLES / counts.sum())).astype(np.int64)
        owner = np.repeat(np.arange(len(faces)), counts)
        if len(owner) == 0:
            continue
        a, b = rng.random(len(owner)), rng.random(len(owner))
        flip = a + b > 1
        a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
        tri = vertices[faces[owner]]
        points = (
            tri[:, 0] + a[:, None] * (tri[:, 1] - tri[:, 0]) + b[:, None] * (tri[:, 2] - tri[:, 0])
        )
        points = np.concatenate([points, vertices[np.unique(faces[in_front])]])
        uv, z = camera.project(points)
        px = np.floor(uv).astype(np.int64)
        ok = (
            (z > 1e-6)
            & (px[:, 0] >= 0)
            & (px[:, 0] < width)
            & (px[:, 1] >= 0)
            & (px[:, 1] < height)
        )
        pixel_chunks.append(px[ok, 1] * width + px[ok, 0])
        depth_chunks.append(z[ok])
        id_chunks.append(np.full(int(ok.sum()), index, dtype=np.int32))
    ids = np.full(height * width, -1, dtype=np.int32)
    depth = np.full(height * width, np.inf, dtype=np.float64)
    if pixel_chunks:
        pixels = np.concatenate(pixel_chunks)
        depths = np.concatenate(depth_chunks)
        owners = np.concatenate(id_chunks)
        order = np.lexsort((depths, pixels))
        pixels, depths, owners = pixels[order], depths[order], owners[order]
        first = np.ones(len(pixels), dtype=bool)
        first[1:] = pixels[1:] != pixels[:-1]
        ids[pixels[first]] = owners[first]
        depth[pixels[first]] = depths[first]
    ids_image = ids.reshape(height, width)
    depth_image = depth.reshape(height, width)
    covered = ids_image >= 0
    closed = ndimage.binary_closing(covered, iterations=1) & ~covered
    if closed.any() and covered.any():
        _, (iy, ix) = ndimage.distance_transform_edt(~covered, return_indices=True)
        ids_image[closed] = ids_image[iy[closed], ix[closed]]
        depth_image[closed] = depth_image[iy[closed], ix[closed]]
    return ids_image, depth_image, names


# --- comparison ----------------------------------------------------------------------------


def _percentile(values: np.ndarray, q: float) -> float | None:
    return round(float(np.percentile(values, q)), 2) if len(values) else None


def compare_silhouette(
    camera: Camera,
    ids: np.ndarray,
    depth: np.ndarray,
    names: Sequence[str],
    mask: np.ndarray,
    occluder: np.ndarray | None,
    *,
    tolerance_px: float,
    T_W_C: np.ndarray,
) -> dict[str, Any]:
    """IoU, per-part outline offsets and the largest disagreement regions against the mask."""

    from scipy import ndimage

    height, width = mask.shape
    ignore = np.zeros_like(mask) if occluder is None else occluder.copy()
    ignore[:2, :] = ignore[-2:, :] = True
    ignore[:, :2] = ignore[:, -2:] = True
    valid = ~ignore
    cand = ids >= 0
    both = cand & mask & valid
    union = (cand | mask) & valid
    outside = ndimage.distance_transform_edt(~mask)
    inside = ndimage.distance_transform_edt(mask)
    signed = outside - inside  # >0 outside the photographed object
    disagreement = (cand ^ mask) & valid
    within_tolerance = disagreement & (np.abs(signed) <= tolerance_px + 0.5)
    iou = float(both.sum() / max(union.sum(), 1))
    tolerant_iou = float(both.sum() / max(union.sum() - within_tolerance.sum(), 1))
    focal = camera.focal

    # Outline offsets: every candidate silhouette edge pixel, by the visible part that owns it.
    edge = cand & ~ndimage.binary_erosion(cand) & valid
    ey, ex = np.nonzero(edge)
    offsets_px = signed[ey, ex]
    offsets_mm = offsets_px * depth[ey, ex] / focal * 1000
    parts = []
    for index, name in enumerate(names):
        mine = ids[ey, ex] == index
        if not mine.any():
            continue
        px, mm = offsets_px[mine], offsets_mm[mine]
        beyond = px > tolerance_px
        short = px < -tolerance_px
        parts.append(
            {
                "part": name,
                "visible_pixels": int((ids == index).sum()),
                "outline_pixels": int(mine.sum()),
                "outline_outside_photo_share": round(float(beyond.mean()), 3),
                "outline_inside_photo_share": round(float(short.mean()), 3),
                "outward_mm_p50": _percentile(mm[beyond], 50),
                "outward_mm_p90": _percentile(mm[beyond], 90),
                "inward_mm_p50": _percentile(-mm[short], 50),
                "inward_mm_p90": _percentile(-mm[short], 90),
            }
        )
    parts.sort(key=lambda item: -cast(int, item["outline_pixels"]))

    # Regions: connected disagreement beyond the boundary tolerance.
    nearest_y, nearest_x = None, None
    if cand.any():
        _, (nearest_y, nearest_x) = ndimage.distance_transform_edt(~cand, return_indices=True)
    regions = []
    for kind, area in (
        ("candidate_only", cand & ~mask & valid & (signed > tolerance_px)),
        ("photo_only", mask & ~cand & valid & (signed < -tolerance_px)),
    ):
        area = ndimage.binary_opening(area, iterations=1)
        labels, count = ndimage.label(area)
        if count == 0:
            continue
        sizes = ndimage.sum(area, labels, range(1, count + 1))
        for label in np.argsort(-sizes)[:MAX_REGIONS] + 1:
            region = labels == label
            pixels = int(region.sum())
            if pixels < MIN_REGION_PIXELS:
                continue
            ry, rx = np.nonzero(region)
            width_px = float(2 * ndimage.distance_transform_edt(region).max())
            if kind == "candidate_only":
                owners = ids[ry, rx]
                z = float(np.median(depth[ry, rx]))
            elif nearest_y is not None and nearest_x is not None:
                owners = ids[nearest_y[ry, rx], nearest_x[ry, rx]]
                z = float(np.median(depth[nearest_y[ry, rx], nearest_x[ry, rx]]))
            else:
                owners = np.array([], dtype=np.int32)
                z = float("nan")
            owner_names = [names[i] for i in np.unique(owners) if i >= 0]
            dominant = (
                names[int(np.bincount(owners[owners >= 0]).argmax())]
                if (owners >= 0).any()
                else None
            )
            cy, cx = float(ry.mean()), float(rx.mean())
            world = None
            if math.isfinite(z):
                ray = (
                    np.array(
                        [
                            (cx + 0.5 - camera.K[0, 2]) / camera.K[0, 0],
                            (cy + 0.5 - camera.K[1, 2]) / camera.K[1, 1],
                            1.0,
                        ]
                    )
                    * z
                )
                world = (T_W_C[:3, :3] @ ray + T_W_C[:3, 3]).round(4).tolist()
            regions.append(
                {
                    "kind": kind,
                    "pixels": pixels,
                    "width_px": round(width_px, 1),
                    "width_mm": round(width_px * z / focal * 1000, 1) if math.isfinite(z) else None,
                    "centre_px": [round(cx, 1), round(cy, 1)],
                    "near_world_m": world,
                    "part": dominant,
                    "parts": owner_names,
                }
            )
    regions.sort(key=lambda item: -cast(int, item["pixels"]))
    return {
        "iou": round(iou, 4),
        "tolerant_iou": round(tolerant_iou, 4),
        "boundary_tolerance_px": tolerance_px,
        "photo_pixels": int((mask & valid).sum()),
        "candidate_pixels": int((cand & valid).sum()),
        "candidate_only_pixels": int((cand & ~mask & valid).sum()),
        "photo_only_pixels": int((mask & ~cand & valid).sum()),
        "parts": parts,
        "regions": regions[: 2 * MAX_REGIONS],
    }


def draw_comparison(
    photo_path: Path,
    ids: np.ndarray,
    mask: np.ndarray,
    occluder: np.ndarray | None,
    result: Mapping[str, Any],
    *,
    title: str,
    out_path: Path,
) -> Path:
    """Photo crop with the mask outline and both kinds of disagreement, numbered by region."""

    from scipy import ndimage

    with Image.open(photo_path) as image:
        photo = np.asarray(image.convert("RGB"), dtype=np.float32)
    cand = ids >= 0
    shown = (photo * 0.55 + 255 * 0.15).astype(np.float32)
    shown[cand & mask] = shown[cand & mask] * 0.5 + np.array([120, 120, 255]) * 0.5
    shown[cand & ~mask] = np.array([235, 40, 200])
    shown[mask & ~cand] = np.array([40, 210, 70])
    if occluder is not None:
        hatch = occluder & (
            (np.add.outer(np.arange(mask.shape[0]), np.arange(mask.shape[1])) % 6) < 2
        )
        shown[hatch] = np.array([90, 90, 90])
    outline = mask & ~ndimage.binary_erosion(mask)
    shown[outline] = np.array([255, 230, 40])
    ys, xs = np.nonzero(cand | mask)
    margin = 24
    x0, x1 = max(int(xs.min()) - margin, 0), min(int(xs.max()) + margin + 1, mask.shape[1])
    y0, y1 = max(int(ys.min()) - margin, 0), min(int(ys.max()) + margin + 1, mask.shape[0])
    crop = Image.fromarray(shown[y0:y1, x0:x1].clip(0, 255).astype(np.uint8))
    scale = max(1, min(4, 960 // max(crop.width, 1)))
    crop = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.NEAREST)
    sheet = Image.new("RGB", (max(crop.width, 760), crop.height + 74), "white")
    sheet.paste(crop, (0, 50))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 6), title, fill="black")
    draw.text(
        (8, 24),
        f"IoU {result['iou']:.3f}  tolerant IoU {result['tolerant_iou']:.3f} "
        f"(+/-{result['boundary_tolerance_px']:g} px)  registered: differences are shape, not pose",
        fill="black",
    )
    for number, region in enumerate(result["regions"], start=1):
        cx, cy = region["centre_px"]
        x, y = (cx - x0) * scale, (cy - y0) * scale + 50
        draw.text((x, y), str(number), fill="black", stroke_width=2, stroke_fill="white")
    draw.text(
        (8, crop.height + 54),
        "magenta = candidate only   green = photo only   blue = both   yellow = photo outline"
        "   grey hatch = may be hidden",
        fill="black",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


# --- staged package (Author workspace) -----------------------------------------------------


@dataclass(frozen=True, slots=True)
class StagedPhotoEvidence:
    """The Author-workspace copy: photo, mask, occluder and the Host-derived camera."""

    root: Path
    camera: Camera
    photo_path: Path
    mask: np.ndarray
    occluder: np.ndarray | None
    tolerance_px: float

    @property
    def T_W_C(self) -> np.ndarray:
        return np.linalg.inv(self.camera.T_C_W)


def write_staged_camera(
    evidence: PhotoEvidence, destination: Path, *, source_to_world: np.ndarray
) -> Path:
    """Write the camera seeing the staged (normalized) source frame.

    ``T_C_O`` maps the source file's coordinates; the staged frame is ``source_to_world`` of it,
    so the staged camera is ``T_C_O @ inv(source_to_world)``.
    """

    T_C_W = evidence.T_C_O @ np.linalg.inv(np.asarray(source_to_world, dtype=np.float64))
    payload = {
        "schema": STAGED_CAMERA_SCHEMA,
        "photo": evidence.image_path.name,
        "mask": evidence.mask_path.name,
        "occluder": evidence.occluder_path.name if evidence.occluder_path else None,
        "size_px": list(evidence.size),
        "K": evidence.K.tolist(),
        "T_C_W": T_C_W.tolist(),
        "boundary_tolerance_px": evidence.boundary_tolerance_px,
        "frame": "staged source frame (inputs/source_mesh.usdc), metres, Z-up",
        "registration": {
            key: evidence.registration.get(key)
            for key in (
                "dof",
                "scale_applied_to_source",
                "support_plane",
                "iou",
                "tolerant_iou",
                "fixed_scale_iou",
                "alternatives",
                "method",
            )
            if key in evidence.registration
        },
    }
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return destination


def load_staged_photo_evidence(root: Path) -> StagedPhotoEvidence:
    root = Path(root).resolve()
    data = json.loads((root / STAGED_CAMERA_NAME).read_text(encoding="utf-8"))
    if data.get("schema") != STAGED_CAMERA_SCHEMA:
        raise PhotoEvidenceError(f"{root / STAGED_CAMERA_NAME} is not a staged photo camera")
    size = (int(data["size_px"][0]), int(data["size_px"][1]))
    camera = Camera(
        K=_finite_matrix(data["K"], (3, 3), label="K"),
        T_C_W=_finite_matrix(data["T_C_W"], (4, 4), label="T_C_W"),
        size=size,
    )
    mask = _binary_image(root / data["mask"], size, label="mask")
    occluder = (
        _binary_image(root / data["occluder"], size, label="occluder") if data["occluder"] else None
    )
    return StagedPhotoEvidence(
        root=root,
        camera=camera,
        photo_path=root / data["photo"],
        mask=mask,
        occluder=occluder,
        tolerance_px=float(data["boundary_tolerance_px"]),
    )


def _source_parts(source_usd: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    from usdcraft.reconstruction.source import SourceInput, load_normalized_source

    scene = load_normalized_source(SourceInput(source_usd))
    vertices, faces, offset = [], [], 0
    for component in scene.components:
        if component.faces is None or len(component.faces) == 0:
            continue
        vertices.append(component.vertices)
        faces.append(np.asarray(component.faces) + offset)
        offset += len(component.vertices)
    if not faces:
        raise PhotoEvidenceError("The staged source has no triangles to compare with the photo")
    return [(SOURCE_PART, np.concatenate(vertices), np.concatenate(faces))]


def _candidate_parts(asset_dir: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    from usdcraft.render.offscreen import load_urdf_visuals

    grouped: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for batch in load_urdf_visuals(Path(asset_dir)):
        grouped.setdefault(batch.link or "unnamed", []).append((batch.vertices, batch.faces))
    parts = []
    for link, pieces in grouped.items():
        offset, vertices, faces = 0, [], []
        for piece_vertices, piece_faces in pieces:
            vertices.append(np.asarray(piece_vertices, dtype=np.float64))
            faces.append(np.asarray(piece_faces, dtype=np.int64) + offset)
            offset += len(piece_vertices)
        parts.append((link, np.concatenate(vertices), np.concatenate(faces)))
    if not parts:
        raise PhotoEvidenceError("The compiled candidate has no visual geometry")
    return parts


def _compare(
    staged: StagedPhotoEvidence,
    parts: Sequence[tuple[str, np.ndarray, np.ndarray]],
    *,
    out_dir: Path,
    title: str,
    image_name: str,
) -> dict[str, Any]:
    ids, depth, names = render_part_ids(staged.camera, parts)
    result = compare_silhouette(
        staged.camera,
        ids,
        depth,
        names,
        staged.mask,
        staged.occluder,
        tolerance_px=staged.tolerance_px,
        T_W_C=staged.T_W_C,
    )
    image = draw_comparison(
        staged.photo_path,
        ids,
        staged.mask,
        staged.occluder,
        result,
        title=title,
        out_path=out_dir / image_name,
    )
    result["images"] = [str(image.resolve())]
    return result


INTERPRETATION = (
    "Registered calibrated photo: the producer fitted the source to the mask on the support "
    "plane, so remaining differences are shape, not pose. Positive outward_mm means the silhouette "
    "extends beyond the photographed outline there; inward_mm means it falls short. Offsets "
    "within the boundary tolerance are noise. Depth along the view and hidden sides are not "
    "measured by the photo. Regions list near_world_m in the staged frame."
)


def write_baseline(staged_root: Path, source_usd: Path) -> dict[str, Any]:
    """Compare the staged source with the mask once and store it beside the staged camera."""

    staged = load_staged_photo_evidence(staged_root)
    result = _compare(
        staged,
        _source_parts(source_usd),
        out_dir=staged.root,
        title="Baseline: frozen source mesh vs photographed object (registered camera)",
        image_name=BASELINE_IMAGE_NAME,
    )
    result["images"] = [BASELINE_IMAGE_NAME]
    result["interpretation"] = INTERPRETATION
    (staged.root / BASELINE_JSON_NAME).write_text(json.dumps(result, indent=2) + "\n")
    return result


def compare_photo(staged_root: Path, asset_dir: Path, *, out_dir: Path) -> dict[str, Any]:
    """Compare the compiled candidate (q=0) with the photographed object; Author feedback."""

    staged = load_staged_photo_evidence(staged_root)
    result = _compare(
        staged,
        _candidate_parts(asset_dir),
        out_dir=out_dir,
        title="Candidate (q=0) vs photographed object (registered camera)",
        image_name="photo_comparison.png",
    )
    baseline_path = staged.root / BASELINE_JSON_NAME
    if baseline_path.is_file():
        baseline = json.loads(baseline_path.read_text())
        result["baseline"] = {
            key: baseline.get(key)
            for key in ("iou", "tolerant_iou", "candidate_only_pixels", "photo_only_pixels")
        }
    result["ok"] = True
    result["interpretation"] = INTERPRETATION
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "photo_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def photo_fit_summary(staged_root: Path, asset_dir: Path, *, out_dir: Path) -> dict[str, Any]:
    """Final-candidate comparison for the record, with the baseline beside it."""

    final = compare_photo(staged_root, asset_dir, out_dir=out_dir)
    keep = ("iou", "tolerant_iou", "candidate_only_pixels", "photo_only_pixels", "parts")
    return {
        "baseline": final.get("baseline"),
        "final": {key: final.get(key) for key in keep},
        "boundary_tolerance_px": final.get("boundary_tolerance_px"),
    }


__all__ = [
    "BASELINE_IMAGE_NAME",
    "BASELINE_JSON_NAME",
    "Camera",
    "PHOTO_EVIDENCE_SCHEMA",
    "PhotoEvidence",
    "PhotoEvidenceError",
    "STAGED_CAMERA_NAME",
    "STAGED_DIR_NAME",
    "StagedPhotoEvidence",
    "annotate_photo_evidence",
    "check_photo_evidence_binding",
    "check_semantic_images",
    "compare_photo",
    "compare_silhouette",
    "draw_comparison",
    "load_photo_evidence",
    "load_staged_photo_evidence",
    "photo_fit_summary",
    "render_part_ids",
    "semantic_layout",
    "semantic_target_outlined",
    "write_baseline",
    "write_staged_camera",
]
