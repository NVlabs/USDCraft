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

"""The asset's declared simulation fidelity, read from ``ArticulatedObject.meta``.

An Author declares how faithfully the asset simulates the requested object with two ``meta``
entries: ``meta["simulation_fidelity"]`` (``"full"`` by default, ``"reduced_order"`` when a
simpler supported body model or a lower fidelity tier stands for a requested behaviour) and
``meta["simulation_limitations"]``, a list of short strings naming each behaviour the asset
substitutes, simplifies or leaves out. A model that declares neither exports exactly as before.
"""

from __future__ import annotations

from typing import Any

SIMULATION_FIDELITY_KEY = "simulation_fidelity"
SIMULATION_LIMITATIONS_KEY = "simulation_limitations"
DEFAULT_SIMULATION_FIDELITY = "full"
# USD customData keys on the asset's default prim (the ``usdcraft`` dictionary).
USD_SIMULATION_FIDELITY_KEY = "usdcraft:simulationFidelity"
USD_SIMULATION_LIMITATIONS_KEY = "usdcraft:simulationLimitations"


def simulation_fidelity_declaration(
    model: Any,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Return ``({"simulation_fidelity", "simulation_limitations"}, warnings)``.

    The declaration is ``None`` when ``model.meta`` holds neither key. A malformed value is
    reported as a repair warning and normalized (a non-text fidelity falls back to ``"full"``, a
    single string becomes a one-item list, empty or non-text items are dropped).
    """

    meta = getattr(model, "meta", None)
    if not isinstance(meta, dict) or not (
        SIMULATION_FIDELITY_KEY in meta or SIMULATION_LIMITATIONS_KEY in meta
    ):
        return None, []
    warnings: list[str] = []
    raw_fidelity = meta.get(SIMULATION_FIDELITY_KEY, DEFAULT_SIMULATION_FIDELITY)
    fidelity = raw_fidelity.strip() if isinstance(raw_fidelity, str) else ""
    if not fidelity:
        warnings.append(
            f'model.meta["{SIMULATION_FIDELITY_KEY}"] must be a non-empty string such as '
            f'"full" or "reduced_order"; got {raw_fidelity!r}, exported as "full".'
        )
        fidelity = DEFAULT_SIMULATION_FIDELITY
    raw_limitations = meta.get(SIMULATION_LIMITATIONS_KEY, [])
    items = [raw_limitations] if isinstance(raw_limitations, str) else raw_limitations
    limitations: list[str] = []
    if isinstance(items, (list, tuple)):
        limitations = [item.strip() for item in items if isinstance(item, str) and item.strip()]
    if not isinstance(items, (list, tuple)) or len(limitations) != len(items):
        warnings.append(
            f'model.meta["{SIMULATION_LIMITATIONS_KEY}"] must be a list of short non-empty '
            "strings, one per behaviour the asset substitutes, simplifies or leaves out; "
            f"got {raw_limitations!r}."
        )
    return (
        {SIMULATION_FIDELITY_KEY: fidelity, SIMULATION_LIMITATIONS_KEY: limitations},
        warnings,
    )


__all__ = [
    "DEFAULT_SIMULATION_FIDELITY",
    "SIMULATION_FIDELITY_KEY",
    "SIMULATION_LIMITATIONS_KEY",
    "USD_SIMULATION_FIDELITY_KEY",
    "USD_SIMULATION_LIMITATIONS_KEY",
    "simulation_fidelity_declaration",
]
