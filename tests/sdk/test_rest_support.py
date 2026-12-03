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

import pytest

from sdk import (
    ArticulatedObject,
    BaseMode,
    Box,
    Inertial,
    Origin,
    RigidBodyProperties,
)
from sdk._core._usd_export import export_object_to_usd


def _table(tmp_path: Path, *, back_legs_reach_floor: bool) -> ArticulatedObject:
    model = ArticulatedObject("side_table", base_mode=BaseMode.FLOATING, assets=tmp_path)
    table = model.part(
        "table",
        inertial=Inertial.from_geometry(
            Box((0.4, 0.4, 0.02)), mass=5.0, origin=Origin(xyz=(0.0, 0.0, 0.5))
        ),
        rigid_body=RigidBodyProperties(),
    )
    table.visual(Box((0.4, 0.4, 0.02)), origin=Origin(xyz=(0.0, 0.0, 0.5)), name="top")
    back_gap = 0.0 if back_legs_reach_floor else 0.05
    for i, (x, y) in enumerate(((-0.18, -0.18), (0.18, -0.18), (-0.18, 0.18), (0.18, 0.18))):
        gap = back_gap if y > 0 else 0.0
        height = 0.49 - gap
        table.visual(
            Box((0.02, 0.02, height)),
            origin=Origin(xyz=(x, y, gap + height / 2)),
            name=f"leg_{i}",
        )
    return model


@pytest.mark.slow
def test_an_asset_resting_on_part_of_its_legs_tips_over(tmp_path: Path) -> None:
    result = export_object_to_usd(_table(tmp_path, back_legs_reach_floor=False), tmp_path / "b")
    support = result.metrics["rest_support"]
    assert support["tips_over"] is True
    assert set(support["support_colliders"]) == {"table/leg_0", "table/leg_1"}
    assert [w for w in result.warnings if "tips over as soon as the simulation starts" in w]


@pytest.mark.slow
def test_an_asset_standing_on_all_its_legs_rests(tmp_path: Path) -> None:
    result = export_object_to_usd(_table(tmp_path, back_legs_reach_floor=True), tmp_path / "b")
    support = result.metrics["rest_support"]
    assert support["tips_over"] is False
    assert support["com_outside_support_m"] == 0.0
    assert not [w for w in result.warnings if "tips over" in w]


@pytest.mark.slow
def test_a_volume_body_counts_with_its_surface_and_mass(tmp_path: Path) -> None:
    from sdk import BodyModel, SphereGeometry, VolumeDeformableProperties, mesh_from_geometry

    model = ArticulatedObject("toy", base_mode=BaseMode.FLOATING, assets=tmp_path)
    toy = model.part(
        "toy",
        body_model=BodyModel.VOLUME_DEFORMABLE,
        volume_deformable=VolumeDeformableProperties.preset("stuffed", mass=0.1),
    )
    toy.visual(mesh_from_geometry(SphereGeometry(0.05), tmp_path / "toy.obj"))
    result = export_object_to_usd(model, tmp_path / "b")
    support = result.metrics["rest_support"]
    assert support["support_colliders"] == ["toy"]
    assert support["tips_over"] is False
