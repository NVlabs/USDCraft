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

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
from pxr import Usd

import sdk
from sdk import MeshGeometry, SurfaceFold, ValidationError, flat_garment, sew_panels, surface_grid
from sdk._core._usd_surface import surface_area, weld_surface_nodes
from sdk._core.deformable import fold_surface_points
from usdcraft.compile.command import compile_model

_REPO = Path(__file__).resolve().parents[2]
_SHIRT = [
    (-0.25, 0.0), (0.25, 0.0), (0.25, 0.45), (0.42, 0.38), (0.50, 0.52), (0.30, 0.66),
    (0.09, 0.70), (0.0, 0.64), (-0.09, 0.70), (-0.30, 0.66), (-0.50, 0.52), (-0.42, 0.38),
    (-0.25, 0.45),
]  # fmt: skip
_SHIRT_OPENINGS = [(0, 1), (3, 4), (6, 8), (10, 11)]


def _exported(geometry: MeshGeometry) -> tuple[np.ndarray, np.ndarray, float]:
    """Weld and validate a surface as the dynamic-surface export does."""
    uv = None if geometry.uvs is None else np.asarray(geometry.uvs, dtype=float)
    points, faces, _, _ = weld_surface_nodes(
        np.asarray(geometry.vertices, dtype=float), np.asarray(geometry.faces), uv
    )
    return points, faces, surface_area(points, faces)


def _normals_z(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    corners = points[faces]
    return np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 2]


def test_seam_of_different_resolution_shares_every_node() -> None:
    coarse = surface_grid(0.2, 0.1, rows=4, columns=8)
    fine = surface_grid(0.2, 0.1, rows=7, columns=13).translate(0, 0.1, 0)
    sewn = sew_panels({"coarse": coarse, "fine": fine})

    # Nodes at multiples of 0.2/8 and 0.2/13 along the seam, the two ends shared.
    assert sewn.seams == {("coarse", "fine"): 8 + 13 + 1 - 1}
    assert sewn.inserted == {"coarse": 12, "fine": 7}
    assert sewn.flipped == ()
    points, faces, area = _exported(sewn)
    assert area == pytest.approx(0.04)
    assert sewn.boundary_loops == pytest.approx((0.8,))
    assert np.all(_normals_z(points, faces) > 0)


def test_a_panel_wound_the_other_way_is_flipped() -> None:
    left = surface_grid(0.1, 0.1, rows=4, columns=4).translate(-0.05, 0, 0)
    right = surface_grid(0.1, 0.1, rows=4, columns=4).translate(0.05, 0, 0)
    right.faces = [(a, c, b) for a, b, c in right.faces]
    sewn = sew_panels({"left": left, "right": right})

    assert sewn.flipped == ("right",)
    points, faces, _ = _exported(sewn)
    assert np.all(_normals_z(points, faces) > 0)


def test_differing_uvs_stay_on_coincident_vertices_that_export_welds() -> None:
    left = surface_grid(0.1, 0.1, rows=2, columns=2).translate(-0.05, 0, 0)
    right = surface_grid(0.1, 0.1, rows=2, columns=2).translate(0.05, 0, 0)
    sewn = sew_panels([left, right])

    assert sewn.seams == {("panel_0", "panel_1"): 3}
    assert len(sewn.vertices) == 18  # the three seam nodes keep one vertex per panel UV
    points, faces, _ = _exported(sewn)
    assert len(points) == 15
    _, _, corner_uv, interpolation = weld_surface_nodes(
        np.asarray(sewn.vertices), np.asarray(sewn.faces), np.asarray(sewn.uvs)
    )
    assert interpolation == "faceVarying" and corner_uv.shape == (3 * len(faces), 2)


def test_a_panel_can_be_sewn_to_itself_into_a_tube() -> None:
    rows, columns, radius = 3, 16, 0.05
    vertices = [
        (
            radius * math.cos(2 * math.pi * (i % columns) / columns),
            radius * math.sin(2 * math.pi * (i % columns) / columns),
            0.02 * j,
        )
        if i < columns
        # The last column lies 0.2 mm off the first, as a modelled edge would.
        else (radius + 0.0002, 0.0, 0.02 * j)
        for j in range(rows + 1)
        for i in range(columns + 1)
    ]
    faces = []
    for j in range(rows):
        for i in range(columns):
            a = j * (columns + 1) + i
            faces += [(a, a + 1, a + columns + 2), (a, a + columns + 2, a + columns + 1)]
    sewn = sew_panels({"sleeve": MeshGeometry(vertices=vertices, faces=faces)})

    assert sewn.seams == {("sleeve", "sleeve"): rows + 1}
    _exported(sewn)
    assert sewn.boundary_loops == pytest.approx((0.3121445,) * 2, rel=1e-3)


def test_a_twisted_self_seam_is_rejected() -> None:
    columns = 24
    vertices, faces = [], []
    for i in range(columns + 1):
        angle = 2 * math.pi * i / columns
        for v in (-0.02, 0.02):
            r = 0.1 + v * math.cos(angle / 2)
            vertices.append((r * math.cos(angle), r * math.sin(angle), v * math.sin(angle / 2)))
    for i in range(columns):
        a = 2 * i
        faces += [(a, a + 2, a + 3), (a, a + 3, a + 1)]
    band = MeshGeometry(vertices=vertices, faces=faces)
    with pytest.raises(ValidationError, match="sewn to itself with a twist"):
        sew_panels({"band": band})


def test_a_panel_that_joins_nothing_is_named() -> None:
    front = surface_grid(0.1, 0.1).translate(-0.05, 0, 0)
    back = surface_grid(0.1, 0.1).translate(0.05, 0, 0)
    pocket = surface_grid(0.03, 0.03).translate(0.3, 0, 0)
    with pytest.raises(ValidationError, match="Panel 'pocket' joins nothing"):
        sew_panels({"front": front, "back": back, "pocket": pocket})


def test_panels_touching_only_at_a_corner_are_rejected() -> None:
    a = surface_grid(0.1, 0.1, rows=2, columns=2)
    b = surface_grid(0.1, 0.1, rows=2, columns=2).translate(0.1, 0.1, 0)
    with pytest.raises(ValidationError, match="share no seam edge"):
        sew_panels({"a": a, "b": b})


def test_a_tolerance_wider_than_the_edges_is_rejected() -> None:
    a = surface_grid(0.02, 0.02, rows=4, columns=4).translate(-0.01, 0, 0)
    b = surface_grid(0.02, 0.02, rows=4, columns=4).translate(0.01, 0, 0)
    with pytest.raises(ValidationError, match="joins neighbouring nodes of panel"):
        sew_panels({"a": a, "b": b}, tolerance=0.006)


def test_three_panels_on_one_edge_are_rejected() -> None:
    a = surface_grid(0.1, 0.1, rows=2, columns=2).translate(-0.05, 0, 0)
    b = surface_grid(0.1, 0.1, rows=2, columns=2).translate(0.05, 0, 0)
    fin = surface_grid(0.1, 0.1, rows=2, columns=2).rotate_y(math.pi / 2).translate(0, 0, 0.05)
    with pytest.raises(ValidationError, match="shared by 3 triangles"):
        sew_panels({"a": a, "b": b, "fin": fin})


def test_flat_garment_is_two_layers_sewn_round_the_outline_except_its_openings() -> None:
    gap = 0.0072
    shirt = flat_garment(_SHIRT, layer_gap=gap, openings=_SHIRT_OPENINGS, edge=0.015)

    assert set(shirt.seams) == {("front", "back")}
    assert shirt.flipped == ()
    points, faces, area = _exported(shirt)
    x, y = np.asarray(_SHIRT).T
    outline_area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    assert area == pytest.approx(2 * outline_area, rel=0.01)
    # Front layer above facing up, back layer below facing down, sewn nodes on z = 0.
    assert set(np.round(points[:, 2], 6)) == {round(gap / 2, 6), 0.0, round(-gap / 2, 6)}
    normal_z = _normals_z(points, faces)
    centroid_z = points[faces][:, :, 2].mean(axis=1)
    assert np.all(normal_z[centroid_z > gap / 4] > 0) and np.all(
        normal_z[centroid_z < -gap / 4] < 0
    )
    # Hem round both layers, neckline, two sleeve ends.
    assert len(shirt.boundary_loops) == 4
    assert shirt.boundary_loops[0] == pytest.approx(1.0, abs=0.01)
    assert shirt.boundary_loops[1] == pytest.approx(2 * 2 * math.hypot(0.09, 0.06), abs=0.01)
    assert shirt.uvs is not None and len(shirt.uvs) == len(points)


def test_flat_garment_orientation_of_the_outline_does_not_matter() -> None:
    ccw = flat_garment(_SHIRT, layer_gap=0.006, openings=[(0, 1)], edge=0.02)
    cw = flat_garment(_SHIRT[::-1], layer_gap=0.006, openings=[(11, 12)], edge=0.02)
    assert len(ccw.boundary_loops) == len(cw.boundary_loops) == 1
    assert ccw.boundary_loops[0] == pytest.approx(cw.boundary_loops[0])
    _, faces, _ = _exported(cw)
    assert len(faces) == len(ccw.faces)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"layer_gap": 0.02, "edge": 0.01}, "layer_gap must be positive"),
        ({"layer_gap": 0.005, "openings": [(0, 0)]}, "two different outline points"),
        ({"layer_gap": 0.005, "openings": [(0, 3), (3, 0)]}, "leave no edge to sew"),
        ({"layer_gap": 0.0004, "edge": 0.0005}, "raise edge"),
    ],
)
def test_flat_garment_rejects_bad_input(kwargs: dict, message: str) -> None:
    square = [(0, 0), (0.2, 0), (0.2, 0.2), (0, 0.2)]
    with pytest.raises(ValidationError, match=message):
        flat_garment(square, **kwargs)


def test_flat_garment_rejects_a_crossing_outline() -> None:
    with pytest.raises(ValidationError, match="crosses itself"):
        flat_garment([(0, 0), (0.2, 0.2), (0.2, 0), (0, 0.2)], layer_gap=0.005)


def test_folding_a_sewn_garment_turns_its_layers_together() -> None:
    gap, radius = 0.006, 0.002
    tote = flat_garment(
        [(-0.1, 0), (0.1, 0), (0.1, 0.2), (-0.1, 0.2)], layer_gap=gap, openings=[(2, 3)], edge=0.01
    )
    rest, faces, _ = _exported(tote)
    folded = fold_surface_points(rest, (SurfaceFold(crease=(0, 0), toward=(1, 0), radius=radius),))
    # Beyond the crease arc the sewn side seam keeps its rest edge lengths: no layer shear.
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]]), axis=1), axis=0)
    far = (rest[edges[:, 0], 0] > 0.03) & (rest[edges[:, 1], 0] > 0.03)
    ratio = np.linalg.norm(folded[edges[:, 0]] - folded[edges[:, 1]], axis=1) / np.linalg.norm(
        rest[edges[:, 0]] - rest[edges[:, 1]], axis=1
    )
    assert np.allclose(ratio[far], 1.0)
    # The folded half lies on the other half, its layers in reverse order above it.
    lifted = rest[:, 0] > 0.03
    assert folded[lifted, 2].min() > rest[:, 2].max()


def _example(name: str) -> str:
    text = (_REPO / f"sdk/_examples/base/{name}.md").read_text(encoding="utf-8")
    match = re.search(r"```python\n(.*?)```", text, re.DOTALL)
    assert match is not None
    return match.group(1)


@pytest.mark.slow
@pytest.mark.parametrize(("name", "nodes"), [("flat_t_shirt", 6914), ("canvas_tote_bag", 2779)])
def test_sewn_examples_pass_their_tests_and_export_one_surface(
    tmp_path: Path, name: str, nodes: int
) -> None:
    model_path = tmp_path / f"{name}.py"
    model_path.write_text(_example(name), encoding="utf-8")
    namespace: dict = {"__file__": str(model_path)}
    exec(_example(name), namespace)
    report = namespace["run_tests"]()
    assert report.passed, report.failures
    sdk.TestContext(namespace["object_model"]).check_model_valid()

    artifacts = compile_model(model_path, tmp_path / "build", render=False)
    assert artifacts.warnings == ()
    surfaces = json.loads(artifacts.report_path.read_text())["metrics"]["surface_deformables"]
    assert len(surfaces) == 1 and surfaces[0]["diagnostics"]["nodes"] == nodes
    stage = Usd.Stage.Open(str(artifacts.usdc_path))
    meshes = [p for p in stage.Traverse() if p.GetAttribute("omniphysics:restShapePoints")]
    assert len(meshes) == 1
