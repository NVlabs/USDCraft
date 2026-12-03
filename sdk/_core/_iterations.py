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

"""The PhysX solver position iterations of every dynamic surface and volume in one asset.

GPU PhysX solves all deformables of a scene, and a liquid's particles, at the largest solver
position iteration count among them: a body's own count is only a floor. The SDK therefore
chooses the counts of one asset together, here, from each body's own need and the asset's mix:

1. An explicit ``solver_iterations`` is kept as authored.
2. Each body's own default: a dynamic surface 16, or 128 when it holds its shape
   (``deformable.surface_solver_iterations``); a dynamic volume 16, or 128 on a grid finer than
   20 cells (``volume.solver_iterations``).
3. A volume that a rigid Part other than a rod segment pins takes 64
   (``volume.PINNED_SOLVER_ITERATIONS``), except that in an asset with dynamic surfaces it may
   only lower its count that way, never raise it: the surfaces run at the raised count too. A
   headlamp's 2 g forehead pad at 64 took its elastic straps there, and their 0.4-3 g button,
   buckles and sliders threw the lamp off the table in lifts that left it at rest at 16, with the
   pad at 16 and the straps at 64 alike (Isaac Sim 6.0.1). A volume this rule sets
   is given PhysX at most 16 cells (``volume.PINNED_MAX_RESOLUTION``), the grid that converges
   at that count, also when rule 4 lowers its count further; a volume longer than 16 x
   ``volume.PINNED_MAX_CELL_M`` gets cells of that size, up to 32.
4. In an asset with a liquid no default exceeds 32
   (``liquid.LIQUID_SCENE_MAX_DEFORMABLE_ITERATIONS``): the particles run at it too.

The evidence for each number lives beside its constant; ``export_object_to_usd`` authors the
plan and reports it as ``metrics.physx_deformable_iterations``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .deformable import SurfaceDeformableProperties, surface_solver_iterations
from .liquid import LIQUID_SCENE_MAX_DEFORMABLE_ITERATIONS
from .volume import VolumeDeformableProperties, solver_iterations

Rule = Literal["authored", "default", "pinned", "liquid_cap"]


@dataclass(frozen=True)
class SurfaceInput:
    """What a dynamic surface's count depends on: its properties, the largest side of its rest
    shape [m] and its rest height (+Z) where it is authored [m]."""

    props: SurfaceDeformableProperties
    extent: float
    rest_height: float


@dataclass(frozen=True)
class Iterations:
    """One deformable's PhysX solver position iterations and the rule that set them; ``pinned``:
    the pinned rule set them (before any liquid cap), so a volume's grid is the pinned one."""

    iterations: int
    rule: Rule
    pinned: bool = False


def plan_iterations(
    surfaces: dict[str, SurfaceInput],
    volumes: dict[str, VolumeDeformableProperties],
    pinned_volumes: set[str],
    *,
    liquid: bool,
) -> dict[str, Iterations]:
    """The PhysX solver position iterations of each dynamic surface and volume of one asset,
    keyed by Part name (see the module docstring for the rules)."""

    plan: dict[str, Iterations] = {}
    for name, surface in surfaces.items():
        authored = surface.props.solver_iterations is not None
        count = surface_solver_iterations(surface.props, surface.extent, surface.rest_height)
        plan[name] = _capped(count, "authored" if authored else "default", authored, liquid)
    for name, props in volumes.items():
        authored = props.solver_iterations is not None
        own = solver_iterations(props)
        rule: Rule = "authored" if authored else "default"
        if name in pinned_volumes and not authored:
            pinned = solver_iterations(props, pinned=True)
            if pinned != own and (not surfaces or pinned < own):
                own, rule = pinned, "pinned"
        plan[name] = _capped(own, rule, authored, liquid)
    return plan


def _capped(count: int, rule: Rule, authored: bool, liquid: bool) -> Iterations:
    pinned = rule == "pinned"
    if liquid and not authored and count > LIQUID_SCENE_MAX_DEFORMABLE_ITERATIONS:
        return Iterations(LIQUID_SCENE_MAX_DEFORMABLE_ITERATIONS, "liquid_cap", pinned)
    return Iterations(count, rule, pinned)
