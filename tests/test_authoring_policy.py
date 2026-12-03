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

"""The physical-authoring policy is one text rendered into every Author task."""

from __future__ import annotations

import pytest

from usdcraft.pipeline.policy import (
    render_flexible_member_bullets,
    render_interaction_declaration_bullets,
    render_mechanical_authoring_block,
    render_mechanical_authoring_bullets,
)


def test_bullets_substitute_product_and_check_command() -> None:
    generation = render_mechanical_authoring_bullets(product="Generation")
    reconstruction = render_mechanical_authoring_bullets(product="Reconstruction")
    # Full wording is covered by the rendered Author-task golden snapshots.
    assert "Generation" in generation and "Reconstruction" in reconstruction
    assert "Generation" not in reconstruction.replace("check_generation_", "")
    assert generation.replace("Generation", "X") == reconstruction.replace("Reconstruction", "X")
    tooled = render_mechanical_authoring_bullets(
        product="Reconstruction", check_command="check_model"
    )
    assert "usdcraft check" in reconstruction
    assert tooled == reconstruction.replace("usdcraft check", "check_model")
    with pytest.raises(ValueError, match="product name"):
        render_mechanical_authoring_bullets(product=" ")


def test_block_adds_the_header_and_an_optional_product_lead() -> None:
    block = render_mechanical_authoring_block(product="Reconstruction", intro="Lead sentence.")
    bare = render_mechanical_authoring_block(product="Reconstruction")
    header, body = bare.split("\n", 1)
    assert header
    assert body == (
        render_flexible_member_bullets(product="Reconstruction")
        + "\n"
        + render_mechanical_authoring_bullets(product="Reconstruction")
        + "\n"
        + render_interaction_declaration_bullets()
        + "\n"
    )
    assert block == header + "\nLead sentence.\n" + body


def test_the_three_outcomes_are_stated_once_for_both_products() -> None:
    generation = render_flexible_member_bullets(product="Generation")
    reconstruction = render_flexible_member_bullets(product="Reconstruction")
    for text in (generation, reconstruction):
        rule = text[text.index("- Unsupported behavior:") :]
        # One rule, three ordered outcomes, and the declaration the outcomes record.
        assert text.count("- Unsupported behavior:") == 1
        assert rule.index("  1. ") < rule.index("  2. ") < rule.index("  3. ")
        assert 'model.meta["simulation_limitations"]' in rule
        assert text.count("narrow dynamic surface strip") == 1
    assert generation.replace("Generation", "X") == reconstruction.replace("Reconstruction", "X")
