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

"""Pin the public Provider tool schemas of both products.

The task text itself is pinned by the readable snapshots under ``tests/golden/prompts``.
"""

import hashlib
import json
import os
from pathlib import Path

from usdcraft.generation.provider_tools import build_generation_tool_schemas
from usdcraft.reconstruction.provider_tools import build_reconstruction_tool_schemas


def test_provider_tool_schemas_match_golden() -> None:
    schemas = {
        "tools-gen": build_generation_tool_schemas(),
        "tools-recon": build_reconstruction_tool_schemas(),
    }
    actual = {
        key: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
        for key, value in schemas.items()
    }
    golden = Path(__file__).parents[1] / "golden/prompts/pipeline_context_baseline.json"
    expected = json.loads(golden.read_text())
    if os.environ.get("USDCRAFT_UPDATE_GOLDENS") == "1":
        # A prompt-text golden update never silently accepts a public tool-schema change.
        assert set(actual.values()) <= set(expected.values())
        golden.write_text(json.dumps(actual, indent=2, sort_keys=True) + "\n")
        expected = actual
    assert actual == expected
