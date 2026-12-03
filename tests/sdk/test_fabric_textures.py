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

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sdk import ArticulatedObject, TextureCanvas, ValidationError, fabric_textures


def test_fabric_maps_keep_the_weave_at_real_scale(tmp_path: Path) -> None:
    model = ArticulatedObject("towel", assets=tmp_path)
    maps = fabric_textures(
        model.assets, "terry", size=(0.3, 0.5), color=(0.9, 0.88, 0.8), border=0.02
    )
    assert maps.base_color.source_color_space == "sRGB"
    assert (maps.normal.source_color_space, maps.roughness.channel) == ("raw", "g")
    color = np.asarray(Image.open(tmp_path / maps.base_color.file))
    normal = np.asarray(Image.open(tmp_path / maps.normal.file)).astype(float) / 255 * 2 - 1
    # 0.5 mm texels: 600 x 1000 pixels for a 30 x 50 cm towel, rows along its length.
    assert color.shape == (1000, 600, 3)
    assert normal[..., 2].min() > 0  # tangent-space normals face out of the surface
    assert np.std(normal[..., 0]) > 0.02  # the pile gives the normal map relief
    # The hem band is darker than the body.
    assert color[:20].mean() < color[400:600, 200:400].mean()


@pytest.mark.slow
def test_large_fabric_caps_its_resolution(tmp_path: Path) -> None:
    model = ArticulatedObject("blanket", assets=tmp_path)
    maps = fabric_textures(
        model.assets, "wool", size=(1.5, 2.0), color=(0.3, 0.3, 0.5), weave="plain"
    )
    assert Image.open(tmp_path / maps.roughness.file).size == (1536, 2048)


@pytest.mark.parametrize(
    "change",
    [{"size": (0, 1)}, {"color": (2, 0, 0)}, {"weave": "satin"}, {"border": 0.2}],
)
def test_fabric_rejects_invalid_input(tmp_path: Path, change: dict) -> None:
    model = ArticulatedObject("towel", assets=tmp_path)
    arguments = {"size": (0.3, 0.3), "color": (0.5, 0.5, 0.5), **change}
    with pytest.raises(ValidationError):
        fabric_textures(model.assets, "cloth", **arguments)


@pytest.mark.parametrize("weave", ["twill", "knit", "mesh", "suede", "leather"])
def test_each_weave_has_relief_and_its_own_finish(tmp_path: Path, weave: str) -> None:
    model = ArticulatedObject("panel", assets=tmp_path)
    maps = fabric_textures(
        model.assets, weave, size=(0.05, 0.05), color=(0.5, 0.4, 0.3), weave=weave
    )
    normal = np.asarray(Image.open(tmp_path / maps.normal.file)).astype(float) / 255 * 2 - 1
    roughness = np.asarray(Image.open(tmp_path / maps.roughness.file))[..., 1] / 255
    assert normal.shape == (100, 100, 3) and normal[..., 2].min() > 0
    assert np.std(normal[..., 0]) + np.std(normal[..., 1]) > 0.02
    # Leather has a slight sheen; every other surface stays matte.
    assert bool(roughness.mean() < 0.75) == (weave == "leather")


def test_marks_draw_trims_into_the_cloth(tmp_path: Path) -> None:
    model = ArticulatedObject("upper", assets=tmp_path)
    canvas = TextureCanvas(64, 64)
    # A cream lace across the top half (canvas y runs down from V = 1).
    canvas.rect((0.0, 0.2, 1.0, 0.1), fill=(0.95, 0.9, 0.8, 1.0))
    maps = fabric_textures(
        model.assets,
        "suede",
        size=(0.1, 0.1),
        color=(0.5, 0.35, 0.3),
        weave="suede",
        marks=canvas,
    )
    color = np.asarray(Image.open(tmp_path / maps.base_color.file)).astype(float) / 255
    normal = np.asarray(Image.open(tmp_path / maps.normal.file)).astype(float) / 255 * 2 - 1
    # Image row 50 of 200 is 25 % down from the top, inside the lace; row 150 is plain suede.
    assert color[50].mean() > 0.8 and color[150].mean() < 0.5
    # The lace stands proud: its edges tilt the normal more than the suede nap does.
    edge = np.abs(normal[30:45, :, 1]).mean(axis=1).max()
    assert edge > 2 * np.abs(normal[140:160, :, 1]).mean()
    with pytest.raises(ValidationError):
        fabric_textures(model.assets, "bad", size=(0.1, 0.1), color=(0.5, 0.5, 0.5), marks="x")
