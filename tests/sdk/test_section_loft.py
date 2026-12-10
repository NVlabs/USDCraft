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

import math

import pytest

import sdk
import sdk._core.section_loft as section_loft_mod


def test_section_loft_builds_simple_tapered_solid() -> None:
    geom = sdk.section_loft(
        [
            [(-0.05, -0.03, 0.0), (0.05, -0.03, 0.0), (0.05, 0.03, 0.0), (-0.05, 0.03, 0.0)],
            [(-0.03, -0.02, 0.08), (0.03, -0.02, 0.08), (0.03, 0.02, 0.08), (-0.03, 0.02, 0.08)],
        ]
    )

    assert len(geom.vertices) > 0
    assert len(geom.faces) > 0

    xs = [v[0] for v in geom.vertices]
    ys = [v[1] for v in geom.vertices]
    zs = [v[2] for v in geom.vertices]
    assert min(xs) <= -0.049
    assert max(xs) >= 0.049
    assert min(ys) <= -0.029
    assert max(ys) >= 0.029
    assert min(zs) <= 0.001
    assert max(zs) >= 0.079


def test_repair_loft_normalizes_dirty_meshgeometry() -> None:
    base = sdk.section_loft(
        [
            [(-0.04, -0.025, 0.0), (0.04, -0.025, 0.0), (0.04, 0.025, 0.0), (-0.04, 0.025, 0.0)],
            [
                (-0.02, -0.015, 0.05),
                (0.02, -0.015, 0.05),
                (0.02, 0.015, 0.05),
                (-0.02, 0.015, 0.05),
            ],
        ]
    )
    dirty = sdk.MeshGeometry(
        vertices=list(base.vertices) + [base.vertices[0]],
        faces=list(base.faces) + [base.faces[0]],
    )

    repaired = sdk.repair_loft(dirty)

    assert len(repaired.vertices) > 0
    assert len(repaired.faces) > 0
    assert all(len(face) == 3 for face in repaired.faces)
    assert all(max(face) < len(repaired.vertices) for face in repaired.faces)
    assert len(repaired.vertices) < len(dirty.vertices)
    assert repaired.faces != dirty.faces

    untouched = sdk.repair_loft(dirty, repair="off")
    assert untouched.vertices == dirty.vertices
    assert untouched.faces == dirty.faces


def test_section_loft_supports_path_and_aux_spine() -> None:
    spec = sdk.SectionLoftSpec(
        sections=(
            sdk.LoftSection(
                points=(
                    (-0.02, -0.01, 0.00),
                    (0.02, -0.01, 0.00),
                    (0.02, 0.01, 0.00),
                    (-0.02, 0.01, 0.00),
                )
            ),
            sdk.LoftSection(
                points=(
                    (-0.015, -0.008, 0.03),
                    (0.015, -0.008, 0.03),
                    (0.015, 0.008, 0.03),
                    (-0.015, 0.008, 0.03),
                )
            ),
            sdk.LoftSection(
                points=(
                    (-0.01, -0.006, 0.06),
                    (0.01, -0.006, 0.06),
                    (0.01, 0.006, 0.06),
                    (-0.01, 0.006, 0.06),
                )
            ),
        ),
        path=((0.0, 0.0, 0.0), (0.015, 0.01, 0.03), (0.03, 0.0, 0.06)),
        guide_curves={
            "aux_spine": (
                (0.0, 0.02, 0.0),
                (0.015, 0.025, 0.03),
                (0.03, 0.02, 0.06),
            )
        },
    )

    geom = sdk.section_loft(spec)

    assert len(geom.vertices) > 0
    assert len(geom.faces) > 0
    xs = [v[0] for v in geom.vertices]
    ys = [v[1] for v in geom.vertices]
    zs = [v[2] for v in geom.vertices]
    assert max(xs) > 0.019
    assert max(ys) > 0.009
    assert max(zs) >= 0.059


def test_section_loft_supports_spine_alias_and_symmetry() -> None:
    geom = sdk.section_loft(
        sdk.SectionLoftSpec(
            sections=(
                sdk.LoftSection(
                    points=(
                        (0.0, -0.02, 0.00),
                        (0.03, -0.02, 0.00),
                        (0.03, 0.02, 0.00),
                        (0.0, 0.02, 0.00),
                    )
                ),
                sdk.LoftSection(
                    points=(
                        (0.0, -0.015, 0.05),
                        (0.02, -0.015, 0.05),
                        (0.02, 0.015, 0.05),
                        (0.0, 0.015, 0.05),
                    )
                ),
            ),
            guide_curves={
                "spine": (
                    (0.0, 0.0, 0.00),
                    (0.0, 0.01, 0.025),
                    (0.0, 0.0, 0.05),
                )
            },
            symmetry="mirror_yz",
        )
    )

    xs = [v[0] for v in geom.vertices]
    assert min(xs) < -0.019
    assert max(xs) > 0.019


def test_section_loft_repair_disables_planar_face_merging(monkeypatch: pytest.MonkeyPatch) -> None:
    observed_flags: list[bool] = []
    real_from_manifold = section_loft_mod._geometry_from_manifold

    def _spy(manifold, *, merge_planar_faces: bool = True):
        observed_flags.append(merge_planar_faces)
        return real_from_manifold(manifold, merge_planar_faces=merge_planar_faces)

    monkeypatch.setattr(section_loft_mod, "_geometry_from_manifold", _spy)

    rings = []
    for z, rx, ry in [(0.0, 0.03, 0.02), (0.04, 0.04, 0.025), (0.08, 0.02, 0.015)]:
        rings.append(
            [
                (rx * math.cos(2 * math.pi * i / 16), ry * math.sin(2 * math.pi * i / 16), z)
                for i in range(16)
            ]
        )

    geom = sdk.section_loft(rings)

    assert observed_flags == [False]
    assert len(geom.vertices) > 0
    assert len(geom.faces) > 0
    zs = [v[2] for v in geom.vertices]
    assert min(zs) <= 0.001
    assert max(zs) >= 0.079
