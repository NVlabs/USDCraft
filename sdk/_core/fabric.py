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

"""Procedural fabric textures: base color, tangent-space normal and roughness maps.

A dynamic surface is one thin middle sheet, so the weave or pile a viewer reads as cloth comes
from these maps. They are generated from code at build time like any other asset file.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np

from .errors import ValidationError
from .texture import TextureCanvas
from .types import TextureInput

Weave = Literal["terry", "plain", "twill", "knit", "mesh", "suede", "leather"]
WEAVES = ("terry", "plain", "twill", "knit", "mesh", "suede", "leather")
# Base roughness per surface; leather is the only one with a slight sheen.
_ROUGHNESS = {"leather": 0.62, "suede": 0.95, "mesh": 0.85}

# Texel size of the generated maps; long sides are capped so a bath towel stays a few MB.
_TEXEL_M = 0.0005
_MAX_PIXELS = 2048


@dataclass(frozen=True)
class FabricTextures:
    """Texture inputs for ``model.material(base_color_texture=..., normal_texture=..., ...)``."""

    base_color: TextureInput
    normal: TextureInput
    roughness: TextureInput


def _blur(field: np.ndarray, radius: int) -> np.ndarray:
    """Separable box blur with wrap-around, repeated for a smooth Gaussian-like kernel."""
    for _ in range(3):
        for axis in (0, 1):
            shifted = [np.roll(field, shift, axis=axis) for shift in range(-radius, radius + 1)]
            field = np.mean(shifted, axis=0)
    return field


def _height(weave: Weave, shape: tuple[int, int], texel: float, rng: np.random.Generator):
    rows, columns = shape
    y, x = np.mgrid[0:rows, 0:columns] * texel
    if weave == "terry":
        # Loop pile: dense random loops about 2 mm across over faint ground-weave rows.
        loops = _blur(rng.standard_normal(shape), max(1, round(0.0006 / texel)))
        loops = (loops - loops.mean()) / (loops.std() + 1e-12)
        rows_ridge = 0.25 * np.sin(2 * math.pi * y / 0.004)
        return loops + rows_ridge
    if weave == "twill":
        # Twill (denim, cap cotton): threads in diagonal wales about 1.2 mm apart.
        wale = np.sin(2 * math.pi * (x + y) / 0.0012)
        thread = 0.35 * np.sin(2 * math.pi * (x - y) / 0.0006)
        return wale + thread + 0.2 * _blur(rng.standard_normal(shape), 1)
    if weave == "knit":
        # Jersey knit: columns of V-shaped stitches, 2.5 mm wide and 2 mm tall.
        column = np.mod(x, 0.0025) / 0.0025 - 0.5
        v_rows = np.sin(2 * math.pi * (y + 0.002 * np.abs(column)) / 0.002)
        return v_rows * (1.0 - 1.6 * column**2) + 0.15 * _blur(rng.standard_normal(shape), 1)
    if weave == "mesh":
        # Sports mesh: an open grid of round holes at a 2 mm pitch between raised strands.
        u = np.mod(x, 0.002) / 0.002 - 0.5
        v = np.mod(y + 0.001 * (np.floor(x / 0.002) % 2), 0.002) / 0.002 - 0.5
        return 1.0 - 2.5 * np.clip(0.18 - (u**2 + v**2), 0.0, None) / 0.18
    if weave == "suede":
        # Suede and felt: a short random nap with no thread pattern.
        nap = _blur(rng.standard_normal(shape), max(1, round(0.0003 / texel)))
        return 0.6 * (nap - nap.mean()) / (nap.std() + 1e-12)
    if weave == "leather":
        # Pebble-grain leather: rounded cells about 1.5 mm across, divided by fine creases.
        cells = _blur(rng.standard_normal(shape), max(1, round(0.0007 / texel)))
        cells = (cells - cells.mean()) / (cells.std() + 1e-12)
        return np.tanh(2.0 * cells) - 0.4 * np.exp(-8.0 * cells**2)
    # Plain weave: warp and weft threads crossing over and under at a 1 mm pitch.
    pitch = 0.001
    warp = np.sin(math.pi * x / pitch) ** 2 * np.sign(np.sin(math.pi * y / pitch))
    weft = np.sin(math.pi * y / pitch) ** 2 * -np.sign(np.sin(math.pi * x / pitch))
    return warp + weft + 0.2 * _blur(rng.standard_normal(shape), 1)


def fabric_textures(
    assets: Any,
    name: str,
    *,
    size: Sequence[float],
    color: Sequence[float],
    weave: Weave = "terry",
    border: float = 0.0,
    border_color: Sequence[float] | None = None,
    relief: float = 1.0,
    seed: int = 0,
    marks: TextureCanvas | None = None,
) -> FabricTextures:
    """Write ``<name>_color/_normal/_roughness.png`` under the model's mesh directory.

    ``size`` is the (width, length) in metres that the surface's 0-1 UVs span, so the weave
    keeps its real scale; ``color`` is the sRGB base color in 0-1. ``border`` (metres) adds a
    flat-woven hem band of ``border_color`` around the edge, as on towels. ``relief`` scales
    the normal-map strength (1 = typical pile or weave). ``marks`` is a ``TextureCanvas``
    spanning the same 0-1 UVs (x along U, its top edge at V = 1, as on a decal) whose opaque
    strokes are trims lying on the cloth (laces, a fabric strap, ribbon, piping, a label): they
    replace the weave's color and stand out as a raised cord in the normal map.
    """
    from PIL import Image

    from .assets import AssetContext, get_active_asset_session, resolve_asset_context

    assets = resolve_asset_context(assets)
    if assets is None:  # like mesh_from_geometry, write into the active managed asset session
        session = get_active_asset_session(create_if_missing=True)
        if session is None:
            raise ValidationError("fabric_textures could not create a managed asset session")
        assets = AssetContext(session.asset_root, mesh_subdir=session.mesh_subdir)
    width, length = (float(v) for v in size)
    rgb = np.asarray([float(v) for v in color][:3])
    edge_rgb = (
        rgb * 0.88 if border_color is None else np.asarray([float(v) for v in border_color][:3])
    )
    if not (math.isfinite(width) and math.isfinite(length) and width > 0 and length > 0):
        raise ValidationError("fabric_textures size must be positive (width, length) in metres")
    if rgb.shape != (3,) or edge_rgb.shape != (3,) or ((rgb < 0) | (rgb > 1)).any():
        raise ValidationError("fabric_textures colors are sRGB triples in 0-1")
    if weave not in WEAVES:
        raise ValidationError(f"fabric_textures weave must be one of {', '.join(WEAVES)}")
    if not (math.isfinite(border) and 0 <= border < min(width, length) / 2):
        raise ValidationError("fabric_textures border must fit inside the surface")
    if not (math.isfinite(relief) and relief >= 0):
        raise ValidationError("fabric_textures relief must be finite and nonnegative")

    texel = max(_TEXEL_M, max(width, length) / _MAX_PIXELS)
    shape = (max(8, round(length / texel)), max(8, round(width / texel)))
    rng = np.random.default_rng(seed)
    height = _height(weave, shape, texel, rng)
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]] * texel
    hem = np.minimum.reduce([x, width - x, y, length - y]) < border
    if hem.any():
        # A hem is flat woven: low relief along the band, raised where it meets the body.
        height = np.where(hem, 0.3 * _height("plain", shape, texel, rng), height)
    height = height * relief
    if marks is not None:
        if not isinstance(marks, TextureCanvas):
            raise ValidationError("fabric_textures marks must be a TextureCanvas")
        image = (
            marks.render().convert("RGBA").resize((shape[1], shape[0]), Image.Resampling.BILINEAR)
        )
        # Canvas rows run top (V = 1) to bottom; the maps' rows run from V = 0.
        paint = np.flipud(np.asarray(image, dtype=float) / 255.0)
        alpha = paint[..., 3]
        # A trim is a cord or tape a little proud of the cloth: rounded at its edges, with a
        # faint texture of its own.
        cord = 4.0 * _blur(alpha, max(1, round(0.0004 / texel)))
        height = height * (1 - 0.7 * alpha) + cord
        rgb_marks, mark_alpha = paint[..., :3], alpha
    else:
        rgb_marks, mark_alpha, cord = None, None, np.zeros_like(height)

    # Tangent-space normal from the height gradient; +V of the image is +Y of the surface.
    gy, gx = np.gradient(height)
    strength = 0.35
    normal = np.dstack((-gx * strength, gy * strength, np.ones_like(height)))
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    shade = 1.0 + 0.06 * np.tanh(height - cord)  # the weave's shading, not the trims'
    albedo = np.where(hem[..., None], edge_rgb, rgb) * shade[..., None]
    base = _ROUGHNESS.get(weave, 0.9)
    roughness = np.clip(base + 0.05 * np.tanh(height) + np.where(hem, -0.08, 0.0), 0, 1)
    if rgb_marks is not None and mark_alpha is not None:
        a = mark_alpha[..., None]
        albedo = albedo * (1 - a) + rgb_marks * shade[..., None] * a
        roughness = roughness * (1 - mark_alpha) + 0.85 * mark_alpha

    def save(suffix: str, pixels: np.ndarray, color_space: str, channel: str) -> TextureInput:
        path = assets.mesh_path(f"{name}_{suffix}.png")
        # Image rows run top to bottom; flip so V = 0 is the y = 0 edge of the surface.
        Image.fromarray(np.flipud(np.clip(pixels * 255 + 0.5, 0, 255)).astype(np.uint8)).save(path)
        return TextureInput(assets.mesh_ref(path), source_color_space=color_space, channel=channel)

    return FabricTextures(
        base_color=save("color", albedo, "sRGB", "rgb"),
        normal=save("normal", normal * 0.5 + 0.5, "raw", "rgb"),
        roughness=save("roughness", np.repeat(roughness[..., None], 3, axis=2), "raw", "g"),
    )
