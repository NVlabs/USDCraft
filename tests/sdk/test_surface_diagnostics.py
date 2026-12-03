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

import numpy as np
import pytest
from pxr import Usd, UsdShade

from sdk._core._surface_diagnostics import surface_diagnostics
from sdk._core._usd_export import export_object_to_usd
from tests.sdk.test_surface_deformable import cloth_model, properties


def test_plate_reference_and_geometry_are_advisory() -> None:
    props = properties()
    # Two right triangles forming a one-metre square: quality sqrt(3)/2, D in N*m.
    result = surface_diagnostics(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 0, 2, 3], props
    )
    assert result["surface_area_m2"] == 1
    assert result["edge_length_m"]["max"] == pytest.approx(np.sqrt(2))
    assert result["triangle_quality"]["min"] == pytest.approx(np.sqrt(3) / 2)
    assert result["thickness_to_min_edge"] == 0.002
    material = result["material"]
    reference = 100000 / (12 * (1 - 0.3**2))
    assert material["isotropic_plate_reference_bend_stiffness_pa"] == pytest.approx(reference)
    assert material["isotropic_plate_reference_D_N_m"] == pytest.approx(reference * 0.002**3)
    assert material["physx_bend_to_plate_reference_ratio"] == 0  # zero bending is legal


def test_diagnostics_do_not_repair_authored_coefficient(tmp_path) -> None:
    model = cloth_model(tmp_path)
    props = properties()
    # A likely unit mistake is exposed but never silently converted or rejected by the Host.
    model.parts[0].surface_deformable = replace(
        props, physx=replace(props.physx, bend_stiffness=2e-5)
    )
    result = export_object_to_usd(model, tmp_path / "build")
    info = result.metrics["surface_deformables"][0]
    assert info["backend_runtime"] == {"physx": "not_run", "newton": "not_run"}
    assert info["runtime_verified"] is False
    assert info["diagnostics"]["material"]["physx_bend_to_plate_reference_ratio"] < 1e-8
    stage = Usd.Stage.Open(str(result.usdc_path))
    material, _ = UsdShade.MaterialBindingAPI(
        stage.GetPrimAtPath("/Asset/Links/cloth")
    ).ComputeBoundMaterial("physics")
    assert material.GetPrim().GetAttribute(
        "omniphysics:surfaceBendStiffness"
    ).Get() == pytest.approx(2e-5)


def test_newton_per_node_numbers_scale_with_lightest_node() -> None:
    props = properties()
    result = surface_diagnostics(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [0, 1, 2, 0, 2, 3], props
    )
    per_node = result["newton_per_node"]
    dt = per_node["reference_dt_s"]
    # Corner nodes 1 and 3 each carry one third of one 0.5 m² triangle.
    light = 0.5 / 3 * props.area_density
    assert per_node["node_mass_kg"]["min"] == pytest.approx(light)
    n = props.newton
    assert per_node["contact_damping_number"] == pytest.approx(
        n.contact_kd * n.contact_ke * dt / light
    )
    assert per_node["contact_stiffness_number"] == pytest.approx(n.contact_ke * dt**2 / light)
    assert per_node["tri_kd_to_dt"] == pytest.approx(n.tri_kd / dt)
    # Refining the same square lowers node mass, so identical coefficients act more strongly.
    fine = surface_diagnostics(
        [[x / 2, y / 2, 0] for y in range(3) for x in range(3)],
        [
            i
            for j in range(2)
            for k in range(2)
            for i in (
                3 * j + k,
                3 * j + k + 1,
                3 * j + k + 4,
                3 * j + k,
                3 * j + k + 4,
                3 * j + k + 3,
            )
        ],
        props,
    )
    assert fine["newton_per_node"]["contact_damping_number"] == pytest.approx(
        4 * per_node["contact_damping_number"]
    )


def test_newton_bending_reference_and_warnings() -> None:
    from sdk._core._surface_diagnostics import surface_warnings

    props = properties()
    props = replace(
        props,
        # Offsets sized for this one-metre square so its layers could hold apart when folded.
        physx=replace(props.physx, bend_stiffness=1000.0, rest_offset=0.3, contact_offset=0.4),
        newton=replace(props.newton, tri_kd=0.0),
    )
    points = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    result = surface_diagnostics(points, [0, 1, 2, 0, 2, 3], props)
    bending = result["newton_bending"]
    rigidity = 1000.0 * props.thickness**3
    # One interior diagonal of length sqrt(2) shared by two 0.5 m^2 triangles.
    assert bending["physx_plate_rigidity_D_n_m"] == pytest.approx(rigidity)
    assert bending["reference_edge_ke"] == pytest.approx(3 * rigidity * np.sqrt(2) / 1.0)
    matched = replace(props, newton=replace(props.newton, edge_ke=bending["reference_edge_ke"]))
    assert surface_warnings("cloth", surface_diagnostics(points, [0, 1, 2, 0, 2, 3], matched)) == []
    soft = replace(props, newton=replace(props.newton, edge_ke=bending["reference_edge_ke"] / 50))
    damped = replace(soft, newton=replace(soft.newton, tri_kd=0.01))
    messages = surface_warnings("cloth", surface_diagnostics(points, [0, 1, 2, 0, 2, 3], damped))
    assert len(messages) == 2
    assert "edge_ke" in messages[0] and "tri_kd" in messages[1]
    # Median edge 1 m: a 0.1 m rest offset is too small for folded layers to stay apart.
    thin = replace(matched, physx=replace(matched.physx, rest_offset=0.1, contact_offset=0.2))
    (message,) = surface_warnings("cloth", surface_diagnostics(points, [0, 1, 2, 0, 2, 3], thin))
    assert "rest_offset is 0.1x" in message and "below 0.3x" in message
    # A draping cloth needs 0.3x: at 0.25x a hand-folded towel's layers tangle.
    quarter = replace(matched, physx=replace(matched.physx, rest_offset=0.25, contact_offset=0.35))
    (message,) = surface_warnings("cloth", surface_diagnostics(points, [0, 1, 2, 0, 2, 3], quarter))
    assert "rest_offset is 0.25x" in message


def test_a_free_surface_standing_upright_is_warned_but_not_when_flat_or_held() -> None:
    from sdk._core._surface_diagnostics import surface_warnings

    props = properties()
    upright = [[0, 0, 0], [0.5, 0, 0], [0.5, 0, 0.7], [0, 0, 0.7]]
    faces = [0, 1, 2, 0, 2, 3]
    # The rest points may lie in a rotated Part frame; the height is read in the asset frame.
    flat_local = [[x, z, 0] for x, _, z in upright]
    standing = surface_diagnostics(flat_local, faces, props, world_points=upright)
    assert standing["rest_height_m"] == pytest.approx(0.7)
    assert standing["physx_solver"]["self_supporting"] is False
    assert any("stands 700 mm tall" in m for m in surface_warnings("shirt", standing))
    # A hanger or frame at least half its height holds it up; a 30 mm zipper pull does not.
    assert not any("mm tall" in m for m in surface_warnings("shirt", standing, held_by_m=0.4))
    assert any("mm tall" in m for m in surface_warnings("shirt", standing, held_by_m=0.03))
    lying = surface_diagnostics(flat_local, faces, props)
    assert not any("mm tall" in m for m in surface_warnings("shirt", lying))


def _two_layers(gap: float) -> tuple[np.ndarray, np.ndarray]:
    """Two parallel 60 x 60 mm sheets on a 3 mm grid, ``gap`` apart and joined nowhere, so each
    node's far layer lies ``gap`` from it."""
    from sdk import surface_grid

    grid = surface_grid(0.06, 0.06, rows=20, columns=20)
    sheet = np.asarray(grid.vertices, dtype=float)
    faces = np.asarray(grid.faces, dtype=int)
    points = np.vstack([sheet, sheet + [0.0, 0.0, gap]])
    return points, np.vstack([faces, faces + len(sheet)])


@pytest.mark.parametrize(
    ("gap", "close", "tight"),
    [
        (0.0015, 1.0, 1.0),  # within 2 * rest_offset: left out of self-collision
        (0.0022, 0.0, 0.0),  # resting in contact, as folded layers settle
        (0.003, 0.0, 1.0),  # 3 * rest_offset, short of 2 * rest_offset + 1.5 mm
        (0.004, 0.0, 0.0),
    ],
)
def test_layers_closer_than_their_contact_shells_allow_are_tight(
    gap: float, close: float, tight: float
) -> None:
    from sdk._core._surface_diagnostics import surface_warnings

    points, faces = _two_layers(gap)
    props = properties()  # rest offset 1 mm
    result = surface_diagnostics(points, faces.ravel(), props)
    assert result["close_layer_share"] == pytest.approx(close)
    assert result["tight_layer_share"] == pytest.approx(tight)
    messages = [m for m in surface_warnings("cloth", result) if "layer" in m]
    if close:
        (message,) = messages
        assert "within twice rest_offset" in message and "3.5 mm apart" in message
    elif tight:
        (message,) = messages
        assert "closer than 2 * rest_offset + 1.5 mm (3.5 mm)" in message
        assert "at least 3.5 mm apart" in message
    else:
        assert not messages


def test_a_large_rest_offset_has_no_tight_band() -> None:
    # At 3 mm or more, 3 * rest_offset already leaves 1.5 mm beyond the contact shells.
    props = properties()
    props = replace(props, physx=replace(props.physx, rest_offset=0.003, contact_offset=0.004))
    for gap in (0.0072, 0.009):  # resting, and 3 * rest_offset apart
        points, faces = _two_layers(gap)
        result = surface_diagnostics(points, faces.ravel(), props)
        assert result["close_layer_share"] == result["tight_layer_share"] == 0.0
