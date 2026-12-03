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

"""The declared simulation fidelity reaches the compile report and the USD default prim."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from pxr import Usd

from sdk._core._simulation_fidelity import simulation_fidelity_declaration
from storage.artifact_contract import simulation_fidelity_metadata
from usdcraft.compile.command import compile_model

_REPO = Path(__file__).resolve().parents[2]
_EXAMPLE = _REPO / "sdk/_examples/base/rustic_ceramic_mug_with_glazed_finish.md"
_FENCE = re.compile(r"```python\n(.*?)```", re.DOTALL)


def test_a_model_without_a_declaration_declares_nothing() -> None:
    assert simulation_fidelity_declaration(SimpleNamespace(meta={"mode": "static"})) == (None, [])


def test_limitations_alone_default_to_full_fidelity() -> None:
    declared, warnings = simulation_fidelity_declaration(
        SimpleNamespace(meta={"simulation_limitations": "cord does not cinch"})
    )
    assert declared == {
        "simulation_fidelity": "full",
        "simulation_limitations": ["cord does not cinch"],
    }
    assert warnings == []


def test_a_malformed_declaration_is_normalized_with_a_repair_warning() -> None:
    declared, warnings = simulation_fidelity_declaration(
        SimpleNamespace(meta={"simulation_fidelity": 2, "simulation_limitations": ["ok", "", 3]})
    )
    assert declared == {"simulation_fidelity": "full", "simulation_limitations": ["ok"]}
    assert len(warnings) == 2 and all("model.meta" in warning for warning in warnings)


def test_storage_reads_the_declaration_from_a_report_or_record() -> None:
    assert simulation_fidelity_metadata({"status": "success"}) is None
    assert simulation_fidelity_metadata(
        {"simulation_fidelity": "reduced_order", "simulation_limitations": ["a", 1]}
    ) == {"simulation_fidelity": "reduced_order", "simulation_limitations": ["a"]}


@pytest.mark.slow
def test_a_declared_fidelity_is_exported_to_the_report_and_the_default_prim(
    tmp_path: Path,
) -> None:
    source = _FENCE.search(_EXAMPLE.read_text(encoding="utf-8"))
    assert source is not None
    model_path = tmp_path / "model.py"
    model_path.write_text(
        source.group(1)
        + 'object_model.meta["simulation_fidelity"] = "reduced_order"\n'
        + 'object_model.meta["simulation_limitations"] = ["glaze crazing is not simulated"]\n',
        encoding="utf-8",
    )

    artifacts = compile_model(model_path, tmp_path / "build", render=False)

    report = json.loads(artifacts.report_path.read_text(encoding="utf-8"))
    assert report["simulation_fidelity"] == "reduced_order"
    assert report["simulation_limitations"] == ["glaze crazing is not simulated"]
    for path in (artifacts.asset_usda_path, artifacts.usdc_path, artifacts.newton_usdc_path):
        stage = Usd.Stage.Open(path.as_posix())
        custom = stage.GetDefaultPrim().GetCustomData()["usdcraft"]
        assert custom["simulationFidelity"] == "reduced_order"
        assert list(custom["simulationLimitations"]) == ["glaze crazing is not simulated"]
