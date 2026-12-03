# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This file is derived from Articraft (https://github.com/mattzh72/articraft),
# copyright the Articraft contributors, licensed under the Apache License, Version 2.0,
# and has been modified by NVIDIA.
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

import trimesh

from sdk._core.viewer_assets import convert_obj_file_to_glb


def test_convert_obj_file_to_glb_preserves_triangle_count(tmp_path: Path) -> None:
    obj_path = tmp_path / "plate.obj"
    obj_path.write_text(
        "\n".join(
            [
                "o mesh",
                "v 0 0 0",
                "v 1 0 0",
                "v 0 1 0",
                "f 1 2 3",
                "f 3 2 1",
                "",
            ]
        ),
        encoding="utf-8",
    )

    glb_path = convert_obj_file_to_glb(obj_path)
    glb_mesh = trimesh.load_mesh(glb_path, force="mesh")

    assert len(glb_mesh.faces) == 2
