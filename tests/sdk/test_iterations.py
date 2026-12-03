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

from dataclasses import replace

from sdk import VolumeDeformableProperties
from sdk._core._iterations import Iterations, SurfaceInput, plan_iterations
from tests.sdk.test_surface_deformable import properties as cloth_properties

CLOTH = SurfaceInput(cloth_properties(), extent=0.5, rest_height=0.002)
SHELL = SurfaceInput(
    replace(cloth_properties(), physx=replace(cloth_properties().physx, bend_stiffness=1e9)),
    extent=0.1,
    rest_height=0.1,
)
COARSE = VolumeDeformableProperties.preset("rubber", mass=0.1)
FINE = VolumeDeformableProperties.preset("rubber", mass=0.1, resolution=32)


def test_each_body_takes_its_own_default_alone() -> None:
    plan = plan_iterations(
        {"cloth": CLOTH, "shell": SHELL}, {"coarse": COARSE, "fine": FINE}, set(), liquid=False
    )
    assert plan == {
        "cloth": Iterations(32, "default"),
        "shell": Iterations(128, "default"),
        "coarse": Iterations(16, "default"),
        "fine": Iterations(128, "default"),
    }


def test_a_pinned_volume_takes_64_but_beside_surfaces_only_lowers() -> None:
    alone = plan_iterations({}, {"coarse": COARSE, "fine": FINE}, {"coarse", "fine"}, liquid=False)
    assert alone["coarse"] == Iterations(64, "pinned", pinned=True)
    assert alone["fine"] == Iterations(64, "pinned", pinned=True)
    # The surfaces would run at a raised count too: a headlamp's straps threw the lamp.
    mixed = plan_iterations(
        {"strap": CLOTH}, {"coarse": COARSE, "fine": FINE}, {"coarse", "fine"}, liquid=False
    )
    assert mixed["coarse"] == Iterations(16, "default")
    assert mixed["fine"] == Iterations(64, "pinned", pinned=True)


def test_a_liquid_caps_every_default_and_keeps_an_explicit_count() -> None:
    chosen = replace(FINE, solver_iterations=100)
    plan = plan_iterations(
        {"shell": SHELL, "cloth": CLOTH},
        {"fine": FINE, "pinned": COARSE, "chosen": chosen},
        {"pinned"},
        liquid=True,
    )
    # A pinned fine volume capped by the liquid keeps its pinned grid.
    alone = plan_iterations({}, {"fine": FINE}, {"fine"}, liquid=True)
    assert alone["fine"] == Iterations(32, "liquid_cap", pinned=True)
    assert plan["shell"] == Iterations(32, "liquid_cap")
    assert plan["cloth"] == Iterations(32, "default")
    assert plan["fine"] == Iterations(32, "liquid_cap")
    assert plan["pinned"] == Iterations(16, "default")  # beside a surface, never raised
    assert plan["chosen"] == Iterations(100, "authored")
