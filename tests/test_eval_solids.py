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

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from usdcraft.simulation.eval import inventory, responses, solids
from usdcraft.simulation.eval.trajectory import DeformableTrack, Trajectory


def _block(path: Path) -> Path:
    """One rigid 0.2 m block at z = 0.3 whose collider is a triangle mesh."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Asset").GetPrim())
    body = UsdGeom.Xform.Define(stage, "/Asset/Links/block")
    body.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.3))
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/Asset/Links/block/collider")
    corners = [(x, y, z) for z in (-0.1, 0.1) for y in (-0.1, 0.1) for x in (-0.1, 0.1)]
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    mesh.CreatePointsAttr([Gf.Vec3f(*c) for c in corners])
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr([i for q in quads for i in q])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
    stage.Save()
    return path


def _bar(z: float) -> dict:
    return {
        "kind": "bar",
        "center_m": [0.0, 0.0, z],
        "radius_m": 0.006,
        "length_m": 0.5,
        "axis": "Y",
    }


def test_winding_number_and_tetrahedra_tell_inside_from_outside() -> None:
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    tets = np.array([[0, 1, 2, 3]])
    triangles = nodes[[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]]
    points = np.array([[0.1, 0.1, 0.1], [0.6, 0.6, 0.6]])
    assert solids.winding_number(points, triangles).round(3).tolist() == [1.0, 0.0]
    assert solids.inside_tetrahedra(points, nodes, tets).tolist() == [True, False]


def test_a_bar_through_the_solid_is_found_at_rest_and_in_the_run(tmp_path: Path) -> None:
    usd = _block(tmp_path / "block.usda")
    inv = inventory.classify(usd)
    stage = Usd.Stage.Open(str(usd))
    rest = {"translation_m": [0.0, 0.0, 0.0], "orientation_xyzw": None}
    # Through the block's middle, then over its top.
    assert solids.rest_bar_inside(stage, inv, _bar(0.3), rest) == ["/Asset/Links/block"]
    assert solids.rest_bar_inside(stage, inv, _bar(0.45), rest) == []
    body = solids.body_solids(stage, inv)
    traj = Trajectory(
        time_s=np.array([0.0, 0.1]),
        body_names=["/Asset/Links/block"],
        body_pos=np.array([[[0.0, 0.0, 0.3]], [[0.0, 0.0, 0.6]]]),
        body_quat_xyzw=np.array([[[0.0, 0.0, 0.0, 1.0]], [[0.0, 0.0, 0.0, 1.0]]]),
    )
    # Impaled in the first sample, lifted clear of it in the second.
    assert solids.bar_inside_share(traj, _bar(0.3), body) == 0.5


def _box_mesh(stage: Usd.Stage, path: str, low: tuple, high: tuple, hull: bool) -> None:
    mesh = UsdGeom.Mesh.Define(stage, path)
    corners = [
        (x, y, z) for z in (low[2], high[2]) for y in (low[1], high[1]) for x in (low[0], high[0])
    ]
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    mesh.CreatePointsAttr([Gf.Vec3f(*c) for c in corners])
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr([i for q in quads for i in q])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    api = UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
    if hull:
        api.CreateApproximationAttr("convexHull")


def test_a_board_hung_by_its_slot_is_on_the_bar(tmp_path: Path) -> None:
    # A cutting board 0.3 m wide and 20 mm thick, its face across the bar, with an 80 mm by
    # 30 mm hanging slot under its top edge: convex pieces left, right and below the slot, and
    # the 20 mm rail above it as a triangle mesh. The bar rests on the rail's underside.
    path = tmp_path / "board.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Asset").GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, "/Asset/Links/board").GetPrim())
    pieces = {
        "left": ((-0.15, -0.01, 0.0), (-0.04, 0.01, 0.25), True),
        "right": ((0.04, -0.01, 0.0), (0.15, 0.01, 0.25), True),
        "below": ((-0.04, -0.01, 0.0), (0.04, 0.01, 0.2), True),
        "rail": ((-0.04, -0.01, 0.23), (0.04, 0.01, 0.25), False),
    }
    for name, (low, high, hull) in pieces.items():
        _box_mesh(stage, f"/Asset/Links/board/{name}", low, high, hull)
    stage.Save()
    inv = inventory.classify(path)
    body = solids.body_solids(Usd.Stage.Open(str(path)), inv)
    bar = {**_bar(0.224), "radius_m": 0.006}
    traj = Trajectory(
        time_s=np.array([0.0]),
        body_names=["/Asset/Links/board"],
        body_pos=np.zeros((1, 1, 3)),
        body_quat_xyzw=np.array([[[0.0, 0.0, 0.0, 1.0]]]),
    )
    # The sampled collider points lie at the rail's ends, 40 mm off the bar's axis.
    points = inventory.body_points(Usd.Stage.Open(str(path)), inv)["/Asset/Links/board"]
    sampled = np.hypot(points[:, 0], points[:, 2] - 0.224).min() - 0.006
    assert sampled > 0.03
    assert abs(solids.bar_gap(traj, bar, body) - 0.0) < 1e-6
    # Lowered 6 mm, the bar clears the rail by 6 mm (and the slot's bottom by 12 mm).
    assert solids.bar_gap(traj, {**bar, "center_m": [0.0, 0.0, 0.218]}, body) == pytest.approx(
        0.006, abs=1e-6
    )
    # Through a convex piece the bar's axis lies inside: minus its radius.
    assert solids.bar_gap(traj, {**bar, "center_m": [0.1, 0.0, 0.1]}, body) == -0.006
    # The run's hang gap takes the faces' gap when it is nearer than the sampled points.
    from usdcraft.simulation.eval import run

    spec = {"usd": str(path), "action": {"props": [bar]}}
    out = run._bar_observations(spec, traj, {"hang_asset_bar_gap_final_m": float(sampled)})
    assert out["hang_asset_bar_gap_final_m"] == pytest.approx(0.0, abs=1e-6)
    assert responses.judge(
        "hang",
        {"expect": "stays_on", "gt": {}},
        {**out, "hang_asset_lowest_final_m": 0.15},
    )["checks"]["stays_on_bar"]


def test_a_volume_deformable_impaled_on_the_bar_fails_bar_clear() -> None:
    nodes = np.array([[-0.1, -0.3, 0.2], [0.3, -0.3, 0.2], [-0.1, 0.3, 0.2], [-0.1, -0.3, 0.6]])
    track = DeformableTrack(
        name="/Asset/Links/bag",
        points=np.stack([nodes, nodes]),
        tetrahedra=np.array([[0, 1, 2, 3]]),
    )
    traj = Trajectory(time_s=np.array([0.0, 0.1]), deformables=[track])
    share = solids.bar_inside_share(traj, _bar(0.3), {})
    assert share == 1.0
    action = {"expect": "stays_on", "gt": {}}
    obs = {
        "bar_inside_share": share,
        "hang_asset_bar_gap_final_m": 0.0,
        "hang_asset_lowest_final_m": 0.4,
    }
    judged = responses.judge("hang", action, obs)
    assert judged["checks"]["bar_clear"] is False and judged["matched"] is False
    # A run with no bar carries no such check.
    assert (
        "bar_clear"
        not in responses.judge("hang", action, {"hang_asset_bar_gap_final_m": 0.0})["checks"]
    )


def test_hang_is_judged_on_the_whole_asset_and_motion_is_flagged() -> None:
    from usdcraft.simulation.eval import run

    action = {"expect": "stays_on", "gt": {}}
    # A lanyard on the bar by its cable loop, its declared crimp sleeve 37 mm below: on the bar.
    hung = {"hang_asset_bar_gap_final_m": 0.002, "hang_asset_lowest_final_m": 0.4}
    hung["hang_part_bar_gap_final_m"] = 0.037
    assert responses.judge("hang", action, hung)["matched"] is True
    # Fallen off: nothing near the bar, or lying on the table.
    off = {**hung, "hang_asset_bar_gap_final_m": 0.05}
    assert responses.judge("hang", action, off)["checks"]["stays_on_bar"] is False
    down = {**hung, "hang_asset_lowest_final_m": 0.001}
    assert responses.judge("hang", action, down)["checks"]["off_table"] is False
    # Still swinging at the end: a warning, not a failure.
    swinging = {**hung, "hang_com_speed_final_m_s": 0.3}
    record = {
        "status": "completed",
        "probe": {"id": "hang"},
        "observations": swinging,
        "response": responses.judge("hang", action, swinging),
    }
    assert run.run_problem(record) is None and run.run_flag(record) == "R15 moving on bar"


def test_penetration_fails_over_one_percent_and_is_flagged_above_a_tenth() -> None:
    from usdcraft.simulation.eval import run

    def record(obs: dict) -> dict:
        return {"status": "completed", "probe": {"id": "fold"}, "observations": obs}

    strap = {"rigid_penetration_share_max": 0.018, "rigid_penetration_worst": "/Asset/Links/strap"}
    assert run.run_problem(record(strap)) == "R2 penetration: strap"
    sunk = {**strap, "rigid_penetration_share_max": 0.003}
    assert run.run_problem(record(sunk)) is None
    assert run.run_flag(record(sunk)) == "R2 penetration: strap"
    crumpled = {"self_intersection_share_max": 0.0057}
    assert run.run_flag(record(crumpled)) == "R2 penetration: cloth through cloth"
    assert run.run_flag(record({"self_intersection_share_max": 0.0005})) is None


def _sheet(z: float, offset: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """A 0.2 m square cloth of 10 x 10 cells at height z, (nodes, triangles)."""
    xs, ys = np.meshgrid(np.linspace(-0.1, 0.1, 11), np.linspace(-0.1, 0.1, 11))
    nodes = np.stack([xs.ravel() + offset, ys.ravel(), np.full(xs.size, z)], axis=1)
    cells = [(j * 11 + i, j * 11 + i + 1, (j + 1) * 11 + i) for j in range(10) for i in range(10)]
    cells += [
        (j * 11 + i + 1, (j + 1) * 11 + i + 1, (j + 1) * 11 + i)
        for j in range(10)
        for i in range(10)
    ]
    return nodes, np.array(cells)


def test_cloth_pushed_into_a_rigid_part_is_penetration(tmp_path: Path) -> None:
    usd = _block(tmp_path / "block.usda")
    body = solids.body_solids(Usd.Stage.Open(str(usd)), inventory.classify(usd))
    above, triangles = _sheet(0.45)
    inside = above.copy()
    inside[:, 2] = 0.3  # the sheet sunk into the block's middle
    track = DeformableTrack(
        "/Asset/Links/cloth", np.stack([above, above, inside]), triangles=triangles
    )
    pose = np.tile([[[0.0, 0.0, 0.3]]], (3, 1, 1))
    still = np.tile([[[0.0, 0.0, 0.0, 1.0]]], (3, 1, 1))
    traj = Trajectory(
        time_s=np.array([0.0, 0.1, 0.2]),
        body_names=["/Asset/Links/block"],
        body_pos=pose,
        body_quat_xyzw=still,
        deformables=[track],
    )
    seen = solids.rigid_penetration(traj, body)
    assert seen["rigid_penetration_share_max"] > 0.5
    assert seen["rigid_penetration_worst"] == "/Asset/Links/cloth"
    # Not into the rigid part a FIXED attachment pins it to (their contact is filtered).
    pinned = {"/Asset/Links/cloth": {"/Asset/Links/block"}}
    assert solids.rigid_penetration(traj, body, pinned)["rigid_penetration_share_max"] == 0.0
    # Nodes inside from the first sample (sewn into the part) do not count.
    track.points = np.stack([inside, inside, inside])
    assert solids.rigid_penetration(traj, body)["rigid_penetration_share_max"] == 0.0
    # Nor do nodes sewn in just short of the 1 mm depth that jitter past it (a pet cot's hem).
    shallow, deeper = above.copy(), above.copy()
    shallow[:, 2], deeper[:, 2] = 0.4 - 0.000995, 0.4 - 0.0012
    track.points = np.stack([shallow, deeper, deeper])
    assert solids.rigid_penetration(traj, body)["rigid_penetration_share_max"] == 0.0


def test_cloth_through_cloth_is_self_intersection() -> None:
    low, triangles = _sheet(0.0)
    high, _ = _sheet(0.01, offset=0.05)
    nodes = np.concatenate([low, high])
    both = np.concatenate([triangles, triangles + len(low)])
    crossing = nodes.copy()
    # The upper sheet's left half dropped through the lower sheet.
    crossing[len(low) :, 2] = np.where(high[:, 0] < 0.05, -0.01, 0.01)
    track = DeformableTrack(
        "/Asset/Links/cloth", np.stack([nodes, nodes, crossing]), triangles=both
    )
    traj = Trajectory(time_s=np.array([0.0, 0.1, 0.2]), deformables=[track])
    seen = solids.self_intersection(traj)
    assert seen["self_intersection_share_max"] > 0.05
    assert seen["self_intersection_share_final"] == seen["self_intersection_share_max"]
    still = DeformableTrack("/Asset/Links/cloth", np.stack([nodes] * 3), triangles=both)
    assert solids.self_intersection(Trajectory(time_s=traj.time_s, deformables=[still])) == {
        "self_intersection_share_max": 0.0,
        "self_intersection_share_peak": 0.0,
        "self_intersection_share_final": 0.0,
    }
    # A crossing for one sample (a cloth striking itself) peaks but is not held for 0.1 s.
    times = np.arange(6) * (1 / 30)
    flick = DeformableTrack(
        "/Asset/Links/cloth",
        np.stack([nodes, nodes, crossing, nodes, nodes, nodes]),
        triangles=both,
    )
    seen = solids.self_intersection(Trajectory(time_s=times, deformables=[flick]))
    assert seen["self_intersection_share_peak"] > 0.05
    assert seen["self_intersection_share_max"] == 0.0
