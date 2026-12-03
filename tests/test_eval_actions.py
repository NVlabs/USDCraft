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
from pathlib import Path

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from usdcraft.simulation.eval import actions, inventory, protocol, responses
from usdcraft.simulation.eval._worker_common import path_offset


def _cabinet(path: Path) -> Path:
    """A cabinet with a drawer on a 0.3 m slide along +x, and a door on a z hinge."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Asset").GetPrim())
    for name, z in (("cabinet", 0.2), ("drawer", 0.1), ("door", 0.3)):
        body = UsdGeom.Xform.Define(stage, f"/Asset/Links/{name}")
        body.AddTranslateOp().Set(Gf.Vec3d(0, 0, z))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        cube = UsdGeom.Cube.Define(stage, f"/Asset/Links/{name}/collider")
        cube.GetSizeAttr().Set(0.1)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath("/Asset/Links/cabinet"))
    slide = UsdPhysics.PrismaticJoint.Define(stage, "/Asset/Joints/slide")
    slide.CreateBody0Rel().SetTargets(["/Asset/Links/cabinet"])
    slide.CreateBody1Rel().SetTargets(["/Asset/Links/drawer"])
    slide.CreateAxisAttr("X")
    slide.CreateLowerLimitAttr(0.0)
    slide.CreateUpperLimitAttr(0.3)
    hinge = UsdPhysics.RevoluteJoint.Define(stage, "/Asset/Joints/hinge")
    hinge.CreateBody0Rel().SetTargets(["/Asset/Links/cabinet"])
    hinge.CreateBody1Rel().SetTargets(["/Asset/Links/door"])
    hinge.CreateAxisAttr("Z")
    hinge.CreateLocalPos0Attr(Gf.Vec3f(0.05, 0.05, 0.1))
    hinge.CreateLowerLimitAttr(-90.0)
    hinge.CreateUpperLimitAttr(0.0)
    stage.Save()
    return path


def test_plan_follows_the_gt_and_checks_the_part_map() -> None:
    gt = {
        "parts": [],
        "grasp": {"target": "cookie", "expect": "holds_together"},
        "actions": [
            {"action": "squeeze", "target": "cookie"},
            {"action": "place_in", "receiver": "plate"},
        ],
    }
    plan = actions.plan(gt, {"cookie": "Links/cookie"})
    assert [p.id for p, _ in plan] == ["pick", "squeeze", "place_in"]
    # An object carried onto a plate is held where the grasp holds it.
    assert plan[2][1]["grasp_target"] == "cookie"
    assert "reference_mass_kg" not in plan[0][1]
    # Every action carries the GT's connections, for its parts-joined check.
    joined = actions.plan({**gt, "connections": [{"a": "x", "b": "y"}]}, {"cookie": "Links/cookie"})
    assert all(a["connections"] == [{"a": "x", "b": "y"}] for _, a in joined)
    # press is a squeeze from above.
    assert (
        actions.plan(
            {**gt, "actions": [{"action": "press", "target": "cookie"}]}, {"cookie": "Links/cookie"}
        )[1][0].id
        == "squeeze"
    )
    weighed = actions.plan({**gt, "mass_g": 40}, {"cookie": "Links/cookie"})
    assert {a["reference_mass_kg"] for _, a in weighed} == {0.04}
    ranged = actions.plan(
        {**gt, "mass_g": 120, "mass_range_g": [23, 200]}, {"cookie": "Links/cookie"}
    )
    assert ranged[0][1]["reference_mass_kg"] == 0.2
    assert ranged[0][1]["reference_mass_range_kg"] == [0.023, 0.2]
    with pytest.raises(ValueError, match="part map"):
        actions.plan(gt, {})


def test_operate_path_follows_the_joint(tmp_path: Path) -> None:
    path = _cabinet(tmp_path / "cabinet.usda")
    inv = inventory.classify(path)
    stage = Usd.Stage.Open(str(path))
    probe = protocol.PROBES["open_close"]
    slide = actions._joint_of(stage, inv, "/Asset/Links/drawer")
    assert slide is not None and slide["kind"] == "slide"
    grip = np.array([0.0, 0.0, 0.1])
    out = actions.operate_path(probe, grip, np.zeros(3), slide, springs_back=False)
    # 80 % of the 0.3 m slide along +x, then back, then let go.
    peak = max(out["path"], key=lambda w: w[1])
    assert peak[1] == pytest.approx(0.24) and abs(peak[2]) < 1e-9
    assert out["path"][-1][1:] == pytest.approx([0, 0, 0], abs=1e-9)
    assert out["release_s"] == pytest.approx(out["path"][-1][0])
    hinge = actions._joint_of(stage, inv, "/Asset/Links/door")
    assert hinge is not None and hinge["kind"] == "rotate"
    door = actions.operate_path(probe, np.array([0.05, -0.05, 0.3]), np.zeros(3), hinge, True)
    assert door["free_rotation"]
    # A turn about the hinge keeps the grip's distance to the hinge axis.
    anchor = np.array(hinge["anchor_m"])
    radius = [
        np.linalg.norm((np.array([0.05, -0.05, 0.3]) + w[1:] - anchor)[:2]) for w in door["path"]
    ]
    assert np.ptp(radius) < 1e-6
    # A spring part is let go at full travel.
    assert door["release_s"] == pytest.approx(door["path"][-1][0])
    # Closing (tongs, a trigger) turns toward the asset's centre instead of away from it.
    handle, center = np.array([0.05, -0.05, 0.3]), np.array([0.0, -0.2, 0.3])
    free = {**hinge, "lower": None, "upper": None}
    opened = actions.operate_path(probe, handle, center, free, True)
    closed = actions.operate_path(probe, handle, center, free, True, closing=True)
    distance = [np.linalg.norm(handle + o["path"][12][1:] - center) for o in (opened, closed)]
    assert distance[1] < distance[0]
    assert np.sign(closed["commanded"]["joint_q"]) != np.sign(opened["commanded"]["joint_q"])
    assert actions.closes({"motion": "rotate", "travel": "close until the arms touch"})
    assert actions.closes({"motion": "press", "travel": "10 mm"})
    assert not actions.closes({"motion": "slide", "travel": "300 mm"})
    # A declared operation drives its joint toward its own goal, not to a limit.
    declared = actions.operate_path(probe, grip, np.zeros(3), slide, False, goal_q=0.1)
    assert declared["commanded"]["joint_q"] == pytest.approx(0.08)
    assert max(w[1] for w in declared["path"]) == pytest.approx(0.08)


def test_path_offset_interpolates_and_holds() -> None:
    path = [[1.0, 0, 0, 0], [2.0, 0.1, 0, 0], [3.0, 0.1, 0, 0.2]]
    assert path_offset(path, 0.5) == pytest.approx([0, 0, 0])
    assert path_offset(path, 1.5) == pytest.approx([0.05, 0, 0])
    assert path_offset(path, 2.5) == pytest.approx([0.1, 0, 0.1])
    assert path_offset(path, 9.0) == pytest.approx([0.1, 0, 0.2])


def test_hang_and_place_paths_clear_their_props() -> None:
    asset = np.array([[-0.05, 0.05, 0.0], [0.05, 0.15, 0.08]])
    grip = np.array([0.0, 0.1, 0.08])
    hang = actions.hang_path(protocol.PROBES["hang"], grip, asset, asset)
    bar = np.array(hang["bar_center_m"])
    highest = max(w[3] for w in hang["path"])
    assert grip[2] + highest > bar[2] + hang["asset_size_m"]  # the asset clears the bar
    assert grip[:2] + np.array(hang["path"][-1][1:3]) == pytest.approx(bar[:2])
    assert hang["path_frame"] == "world" and "drape" not in hang
    # A cloth goes in on the asset's side of the bar, crosses it, and the worker lowers it on the
    # far side by a share of what hangs from the grip.
    drape = actions.hang_path(protocol.PROBES["hang"], grip, asset, asset, "deformable", True)
    xs = [grip[0] + w[1] for w in drape["path"]]
    assert xs[3] < bar[0] < xs[4] and drape["drape"]["lower"] == [5, 6]
    assert drape["drape"]["hanging_max_m"] == pytest.approx(drape["hanging_m"])
    assert actions.hang_region(asset) == "top"
    sheet = np.array([[0.0, 0.0, 0.0], [0.6, 0.4, 0.01]])
    assert actions.hang_region(sheet) == "edge"
    plate = actions.place_path(protocol.PROBES["place_in"], grip, asset, container=False)
    assert plate["props"][0]["kind"] == "plate"
    drop = actions.place_path(protocol.PROBES["place_in"], grip, asset, container=True)
    assert drop["path"] is None and drop["props"][0]["kind"] == "block"
    assert actions.is_container({"receiver": "inside the box (drop a block in)"})


def test_pull_goes_away_from_the_centre_or_straight_up_or_down() -> None:
    probe = protocol.PROBES["pull"]
    grip, center = np.array([0.1, 0.0, 0.05]), np.zeros(3)
    away = actions.pull_path(probe, grip, center)
    assert away["direction"] == pytest.approx([1.0, 0.0, 0.0])
    up = actions.pull_path(probe, grip, center, "up")
    assert up["direction"] == pytest.approx([0.0, 0.0, 1.0])
    assert up["path"][1][1:] == pytest.approx([0.0, 0.0, probe.params["distance_m"]])
    assert actions.pull_path(probe, grip, center, "down")["direction"][2] == -1.0
    with pytest.raises(ValueError):
        actions.pull_path(probe, grip, center, "sideways")


def test_fold_grip_takes_the_middle_of_the_short_edge() -> None:
    xs, ys = np.meshgrid(np.linspace(0, 0.6, 31), np.linspace(0, 0.4, 21))
    sheet = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1)
    assert actions.fold_axis(sheet) == (0, pytest.approx(0.6))
    assert actions.fold_grip(sheet) == pytest.approx([0.0, 0.2, 0.0])
    fold = actions.fold_path(protocol.PROBES["fold"], sheet)
    path = np.array(fold["path"])
    assert path[-1, 1] == pytest.approx(0.9 * 0.6)
    # The edge swings on a half circle about the fold line, never further from it than the flap.
    flap = 0.45 * 0.6
    reach = np.hypot(path[1:-2, 1] - flap, path[1:-2, 3])
    assert reach == pytest.approx(np.full(len(reach), flap))


def test_fold_ignores_a_strap_reaching_out_of_the_sheet() -> None:
    # A 1.4 x 1.9 m cover along y with a 4 cm strap reaching 0.7 m out past x = 1.4: the fold
    # still goes across y, taken at the middle of a short edge.
    xs, ys = np.meshgrid(np.linspace(0, 1.4, 71), np.linspace(0, 1.9, 96))
    cover = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1)
    sx, sy = np.meshgrid(np.linspace(1.4, 2.1, 36), np.linspace(0.1, 0.14, 3))
    strap = np.stack([sx.ravel(), sy.ravel(), np.zeros(sx.size)], axis=1)
    sheet = np.vstack([cover, strap])
    assert actions.fold_axis(sheet) == (1, pytest.approx(1.9))
    assert actions.fold_grip(sheet)[0] == pytest.approx(0.7, abs=0.03)


def test_fold_takes_trousers_by_the_waist() -> None:
    # Two 0.6 m legs 4 cm apart below a 0.3 m waist, along x: the hems' middle is the gap.
    xs, ys = np.meshgrid(np.linspace(0, 0.9, 91), np.linspace(-0.2, 0.2, 41))
    pts = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1)
    trousers = pts[(pts[:, 0] > 0.6) | (np.abs(pts[:, 1]) > 0.02)]
    assert actions.fold_side(trousers) == -1
    assert actions.fold_grip(trousers) == pytest.approx([0.9, 0.0, 0.0], abs=0.011)
    assert actions.fold_path(protocol.PROBES["fold"], trousers)["path"][-1][1] < 0


def test_page_turn_swings_the_free_corner_over_the_bound_edge() -> None:
    # A 0.15 x 0.2 m page lying right of a spine along y at x = 0, 8 mm up.
    xs, ys = np.meshgrid(np.linspace(0.001, 0.151, 31), np.linspace(-0.1, 0.1, 41))
    page = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, 0.008)], axis=1)
    spine = np.array([[0.0, y, z] for y in np.linspace(-0.1, 0.1, 21) for z in (0.0, 0.008)])
    hinge = actions.page_hinge(page, spine)
    assert abs(hinge[1][1]) == pytest.approx(1.0)
    corner = actions.page_corner(page, hinge)
    assert corner[0] == pytest.approx(0.151) and abs(corner[1]) == pytest.approx(0.1)
    turn = actions.turn_page_path(protocol.PROBES["turn_page"], corner, hinge)
    path = np.array(turn["path"])
    # The corner rises first, peaks over the spine and lands mirrored, lay_m up.
    assert path[1, 3] > 0 and path[:, 3].max() == pytest.approx(0.151 + 0.005, abs=0.002)
    assert corner[0] + path[-1, 1] == pytest.approx(-0.149, abs=0.002)
    assert path[-1, 3] == pytest.approx(0.01, abs=1e-6)
    with pytest.raises(NotImplementedError):
        actions.page_hinge(page, spine + [0.5, 0.0, 0.0])
    page_turn = {"expect": "turns", "gt": {"action": "turn_page"}}
    assert responses.judge("turn_page", page_turn, {"page_turned_share": 0.9})["matched"] is True
    assert responses.judge("turn_page", page_turn, {"page_turned_share": 0.2})["matched"] is False


def test_a_mounted_pick_is_not_judged_on_its_lift() -> None:
    # A wind chime installed on its hook stays where the scene holds the mount, as the run's
    # "not lifted" problem already exempts it; a free asset that stays down fails.
    pick = {"expect": "holds_together", "gt": {"action": "pick"}}
    stayed = {"com_lift_to_grip_lift": 0.0, "highest_point_lift_to_grip_lift": 0.01}
    assert responses.judge("pick", pick, stayed)["checks"]["lifts_with_grip"] is False
    mounted = responses.judge("pick", pick, {**stayed, "mounts": 1})
    assert "lifts_with_grip" not in mounted["checks"] and mounted["matched"] is True


def test_response_reads_the_expectation() -> None:
    squeeze = {"expect": "deforms_recovers", "gt": {"action": "squeeze"}}
    soft = {"squeeze_compression_share": 0.3, "squeeze_recovery_share": 0.97}
    assert responses.judge("squeeze", squeeze, soft)["matched"] is True
    rigid = {"expect": "stays_rigid", "gt": {"action": "squeeze"}}
    assert responses.judge("squeeze", rigid, soft)["matched"] is False
    pull = {"expect": "follows", "gt": {"action": "pull", "body": "dragged"}}
    obs = {"pulled_follow_share": 0.95, "rest_of_asset_travel_m": 0.001}
    assert responses.judge("pull", pull, obs)["checks"]["rest_dragged"] is False
    assert responses.judge("squeeze", squeeze, {})["matched"] is None
    assert responses.judge("squeeze", None, soft) is None
    gentle = {"squeeze_compression_share": 0.07, "squeeze_recovery_share": 0.97}
    assert responses.judge("squeeze", squeeze, gentle)["matched"] is False
    # Pressed too little and otherwise sound: past the press's range, not the asset's failure.
    assert responses.judge("squeeze", squeeze, gentle)["range_insufficient"] is True
    assert "range_insufficient" not in responses.judge(
        "squeeze", squeeze, {**gentle, "ground_penetration_max_mm": 40.0}
    )
    plush = {"expect": "deforms_recovers", "gt": {"action": "squeeze", "min_compression": 0.05}}
    assert responses.judge("squeeze", plush, gentle)["matched"] is True
    flung = {**soft, "handling_over_cap": True}
    assert responses.judge("squeeze", squeeze, flung)["checks"]["no_runaway"] is False
    sunk = {**soft, "ground_penetration_max_mm": 40.0}
    assert responses.judge("squeeze", squeeze, sunk)["checks"]["no_penetration"] is False
    assert responses.judge("squeeze", squeeze, sunk)["matched"] is False
    # Opening needs a joint; attached parts that come apart fail every action.
    door = {"expect": "reaches_travel", "gt": {"action": "open_close"}}
    opened = {"operated_reach_share": 0.9, "base_travel_max_m": 0.0}
    assert (
        responses.judge("open_close", door, {**opened, "asset_movable_joints": 1})["matched"]
        is True
    )
    assert (
        responses.judge("open_close", door, {**opened, "asset_movable_joints": 0})["matched"]
        is False
    )
    grasp = {"expect": "holds_together", "gt": {"action": "pick", "reference_mass_kg": 12.0}}
    lifted = {"com_lift_to_grip_lift": 1.0}
    assert responses.judge("pick", grasp, {**lifted, "asset_mass_kg": 20.0})["matched"] is True
    heavy = responses.judge("pick", grasp, {**lifted, "asset_mass_kg": 244.0})
    assert heavy["checks"]["mass_plausible"] is False
    assert responses.judge("pick", grasp, {**lifted, "asset_mass_kg": 5.0})["matched"] is False
    # A toothpaste tube may be modelled full or used up: its GT range is accepted as a whole.
    tube = {"action": "pick", "reference_mass_kg": 0.2, "reference_mass_range_kg": [0.023, 0.2]}
    used_up = {"expect": "holds_together", "gt": tube}
    assert responses.judge("pick", used_up, {**lifted, "asset_mass_kg": 0.015})["matched"] is True
    assert responses.judge("pick", used_up, {**lifted, "asset_mass_kg": 0.39})["matched"] is True
    assert responses.judge("pick", used_up, {**lifted, "asset_mass_kg": 0.01})["matched"] is False
    sock = {"expect": "folds_and_stays", "gt": {"action": "fold"}}
    # fold is graded and only not_folded fails; an unmeasured share stays so.
    for share, grade, matched in (
        (0.5, "folded", True),
        (0.78, "partly", True),
        (0.95, "not_folded", False),
    ):
        judged = responses.judge("fold", sock, {"fold_length_share": share})
        assert judged["matched"] is matched and judged["fold_grade"] == grade
    assert responses.judge("fold", sock, {})["matched"] is None
    from usdcraft.simulation.eval.run import run_flag

    partly = {"status": "completed", "probe": {"id": "fold"}, "observations": {"rest_ok": True}}
    partly["response"] = responses.judge("fold", sock, {"fold_length_share": 0.78})
    assert run_flag(partly) == "R17 partly folded"
    loose = {"expect": "folds_and_stays", "gt": {"action": "fold", "max_fold_share": 0.8}}
    assert responses.judge("fold", loose, {"fold_length_share": 0.78})["fold_grade"] == "folded"
    locked = {"expect": "stays_locked", "gt": {"action": "open_close", "springs_back": True}}
    held = {**opened, "asset_movable_joints": 2, "operated_reach_share": 0.05}
    assert responses.judge("open_close", locked, held)["matched"] is True
    assert (
        responses.judge("open_close", locked, {**held, "operated_reach_share": 0.9})["matched"]
        is False
    )
    tangled = {**soft, "mesh_inverted_final_share_max": 0.15, "mesh_volume_change_final_max": 2.3}
    assert responses.judge("squeeze", squeeze, tangled)["checks"]["mesh_intact"] is False
    whole = {**soft, "mesh_inverted_final_share_max": 0.0, "mesh_volume_change_final_max": 0.02}
    assert responses.judge("squeeze", squeeze, whole)["matched"] is True
    split = {**soft, "attachment_separation_max_mm": 11.0}
    assert responses.judge("squeeze", squeeze, split)["checks"]["attachments_hold"] is False


def test_attachment_separation_follows_the_touching_points() -> None:
    from usdcraft.simulation.eval import metrics
    from usdcraft.simulation.eval.trajectory import DeformableTrack, Trajectory

    t = np.linspace(0, 2, 21)
    grid = np.array([[x, y, 0.0] for x in np.linspace(0, 0.05, 6) for y in np.linspace(0, 0.02, 3)])
    a = np.tile(grid, (len(t), 1, 1))
    b = a + [0.0, 0.0, 0.002]
    fallen = b.copy()
    fallen[t > 1.0] -= [0.0, 0.0, 0.03]  # the second blade drops away after the settle
    inv = {"attachment_pairs": [["/A/blade_a", "/A/blade_b"]]}

    def sep(other: np.ndarray) -> float | None:
        traj = Trajectory(
            time_s=t,
            deformables=[
                DeformableTrack("/A/blade_a", a),
                DeformableTrack("/A/blade_b", other),
            ],
        )
        return metrics.attachment_separation_m(traj, inv, metrics._index_at(t, 1.0))

    assert sep(b) == pytest.approx(0.0, abs=1e-9)
    assert sep(fallen) == pytest.approx(0.026, abs=1e-6)  # 28 mm apart, 2 mm at the start
    # A loose fold of blade_a that only lies against blade_b after the settle is not followed.
    folded = a.copy()
    folded[:, :, 2] -= 0.05
    folded[t >= 1.0, :9] = b[t >= 1.0, :9] + [0.0, 0.0, 0.003]
    folded[t > 1.5, :9] += [0.0, 0.0, 0.04]
    pinned = np.concatenate([a[:, :9], folded[:, 9:]], axis=1)
    traj = Trajectory(
        time_s=t,
        deformables=[DeformableTrack("/A/blade_a", pinned), DeformableTrack("/A/blade_b", b)],
    )
    assert metrics.attachment_separation_m(traj, inv, metrics._index_at(t, 1.0)) == pytest.approx(
        0.0, abs=1e-9
    )
    assert metrics.attachment_separation_m(Trajectory(time_s=t), {}, 0) is None


def test_gt_files_load(tmp_path: Path) -> None:
    gt = {"id": "X", "parts": [], "actions": []}
    (tmp_path / "x.json").write_text(json.dumps(gt))
    assert actions.load_gt(tmp_path / "x.json")["id"] == "X"
    (tmp_path / "y.json").write_text("{}")
    with pytest.raises(ValueError):
        actions.load_gt(tmp_path / "y.json")


def test_held_root_link_is_the_base_below_an_ancestor_articulation_root() -> None:
    def joint(body0: str, body1: str) -> dict:
        return {"body0": body0, "body1": body1, "excluded_from_articulation": False}

    cabinet = {
        "rigid_bodies": ["/Cabinet/Drawer", "/Cabinet/Frame", "/Cabinet/Shelf"],
        "articulation_roots": ["/Cabinet"],
        "joints": [
            joint("/Cabinet/Frame", "/Cabinet/Drawer"),
            joint("/Cabinet/Frame", "/Cabinet/Shelf"),
        ],
    }
    assert inventory.held_root_links(cabinet) == ["/Cabinet/Frame"]
    # A root that is itself a body is left to fix_root_link.
    assert inventory.held_root_links({**cabinet, "articulation_roots": ["/Cabinet/Frame"]}) == []


def test_squeeze_pinches_a_tall_part_from_its_sides() -> None:
    probe = protocol.PROBES["squeeze"]
    sponge = np.array([[0.0, 0.0, 0.0], [0.09, 0.06, 0.03]])
    top = actions.squeeze_spec(probe, sponge, sponge)
    assert top["axis"] == "z" and top["plan_at_settle"]
    assert top["depth_m"] == pytest.approx(0.3 * 0.03)
    # A cap above the wall: the plate would squeeze the cap first, so the squeeze cannot start.
    bottle = np.array([[0.0, 0.0, 0.0], [0.06, 0.05, 0.07]])
    cap = np.array([[0.02, 0.02, 0.07], [0.04, 0.03, 0.1]])
    with pytest.raises(actions.PreconditionNotMet, match="30 mm above the target"):
        actions.squeeze_spec(probe, bottle, np.concatenate([bottle, cap]))
    tall = np.array([[0.0, 0.0, 0.0], [0.065, 0.05, 0.19]])
    side = actions.squeeze_spec(probe, tall, tall)
    assert side["axis"] == "y"
    assert side["band_z_m"] == pytest.approx([0.0475, 0.1425])
    assert side["size_m"] == pytest.approx([0.105, 0.0, 0.095])
    # A perturbed repeat turns the carton; the pinch turns with it and plans the same plates.
    from usdcraft.simulation.eval._physx_press import yaw_turn

    corners = np.array([[x, y, z] for x in (0, 0.065) for y in (0, 0.05) for z in (0, 0.19)])
    turned = actions.squeeze_spec(probe, corners @ yaw_turn(15).T, corners @ yaw_turn(15).T, 15)
    assert turned["axis"] == "y" and turned["frame_yaw_deg"] == 15
    for key in ("center_m", "part_low_m", "part_high_m", "depth_m"):
        assert turned[key] == pytest.approx(side[key])
    # The GT can fix the choice for every method's asset of one object.
    assert actions.squeeze_spec(probe, tall, tall, squeeze_from="top")["axis"] == "z"
    assert actions.squeeze_spec(probe, sponge, sponge, squeeze_from="side")["axis"] == "y"
    # A handle sticking out beside the carton's middle meets a side plate first.
    handle = np.array([[0.07, 0.02, 0.1], [0.09, 0.03, 0.11]])
    with pytest.raises(actions.PreconditionNotMet):
        actions.squeeze_spec(probe, tall, np.concatenate([tall, handle + [-0.06, 0.04, 0.0]]))


def test_grip_and_lift_scale_with_the_asset() -> None:
    small = np.array([[0.0, 0.0, 0.0], [0.1, 0.05, 0.03]])
    large = np.array([[0.0, 0.0, 0.0], [0.7, 0.45, 0.01]])
    assert actions.grip_radius(small) == pytest.approx(actions.REGION_RADIUS_M)
    assert actions.grip_radius(large) == pytest.approx(actions.HAND_RADIUS_M)
    lift = actions.sized_lift(protocol.PROBES["pick"], large)
    assert lift.params["lift_m"] == pytest.approx(0.35)
    assert lift.duration_s == pytest.approx(2.0 + 3.5 + 3.0)
    assert actions.sized_lift(protocol.PROBES["pick"], small).params["lift_m"] == pytest.approx(0.1)


def test_a_deformable_pull_follows_by_the_material_near_the_hand() -> None:
    from usdcraft.simulation.eval import metrics
    from usdcraft.simulation.eval.trajectory import DeformableTrack, Trajectory

    # A skirt pulled 10 cm by its tie: the tie's 5 nodes follow the hand, the 100 body nodes
    # 0.5 m away stay put, so the skirt's centroid moves 5 mm.
    t = np.linspace(0.0, 6.0, 61)
    shift = np.interp(t, [0, 1.5, 3.5, 6], [0, 0, 0.1, 0.1])
    tie = np.stack([np.linspace(0, 0.04, 5), np.zeros(5), np.zeros(5)], 1)
    body = np.stack([np.full(100, -0.5), np.linspace(-0.3, 0.3, 100), np.zeros(100)], 1)
    points = np.repeat(np.vstack([tie, body])[None], len(t), 0)
    points[:, :5, 0] += shift[:, None]
    traj = Trajectory(time_s=t, grip_pos=np.stack([shift, 0 * t, 0 * t], 1))
    traj.deformables = [DeformableTrack("/Asset/Links/skirt", points)]
    action = {
        "target_part": "/Asset/Links/skirt",
        "path": [[1.5, 0, 0, 0], [3.5, 0.1, 0, 0]],
        "direction": [1.0, 0.0, 0.0],
        "release_s": 4.0,
    }
    obs = metrics.daily_observations(traj, protocol.PROBES["pull"], action)
    assert obs["pulled_part_centroid_travel_m"] == pytest.approx(0.1 * 5 / 105, abs=1e-6)
    assert obs["pulled_reach_nodes"] == 5
    assert obs["pulled_follow_share"] == pytest.approx(1.0)


def test_daily_metrics_read_the_joint_and_the_pinch() -> None:
    from usdcraft.simulation.eval import metrics
    from usdcraft.simulation.eval.trajectory import DeformableTrack, Trajectory

    t = np.linspace(0.0, 6.0, 61)
    # open_close: a hinge the action drives to -0.5 rad reaches -0.45 and comes back.
    q = np.interp(t, [0, 1, 3, 4, 6], [0, 0, -0.45, -0.45, 0])
    lid = np.array([[0.1, 0.0, 0.0], [0.2, 0.0, 0.0]])
    traj = Trajectory(
        time_s=t,
        dof_names=["/Asset/Joints/lid"],
        dof_kind=["rotation"],
        dof_limits=np.array([[-1.0, 1.0]]),
        dof_pos=q[:, None],
        dof_target=q[:, None],
    )
    traj.deformables = [DeformableTrack("/Asset/Links/lid", np.repeat(lid[None], len(t), 0))]
    action = {
        "target_part": "/Asset/Links/lid",
        "path": [[1.0, 0, 0, 0], [3.0, 0.05, 0, 0]],
        "release_s": 4.0,
        "commanded": {"kind": "rotate", "joint": "/Asset/Joints/lid", "joint_q": -0.5},
    }
    obs = metrics.daily_observations(traj, protocol.PROBES["open_close"], action)
    assert obs["operated_reach_share"] == pytest.approx(0.9)
    assert obs["operated_final_share"] == pytest.approx(0.0)
    # squeeze from the sides: the middle of the wall narrows under the plates; the share reads it.
    z = np.linspace(0.0, 0.2, 21)
    wall = np.concatenate([np.stack([np.zeros(21), y + 0 * z, z], 1) for y in (-0.025, 0.025)])
    squeezed = wall.copy()
    middle = (squeezed[:, 2] > 0.04) & (squeezed[:, 2] < 0.16)
    squeezed[middle, 1] *= 0.7
    hold = (t > 2.6) & (t < 3.5)
    points = np.where(hold[:, None, None], squeezed[None], wall[None])
    traj = Trajectory(time_s=t)
    traj.deformables = [DeformableTrack("/Asset/Links/wall", points)]
    action = {"target_part": "/Asset/Links/wall", "squeeze_axis": "y"}
    obs = metrics.daily_observations(traj, protocol.PROBES["squeeze"], action)
    assert obs["squeeze_compression_share"] == pytest.approx(0.3)
    assert obs["squeeze_recovery_share"] == pytest.approx(1.0)


def test_hung_pose_threads_the_bar_under_the_handles() -> None:
    # A tote: a box body 0.4 x 0.1 x 0.4 m and a handle arch over it in the x-z plane.
    rng = np.random.default_rng(0)
    body = rng.uniform([-0.2, -0.05, 0.0], [0.2, 0.05, 0.4], (2000, 3))
    angle = np.linspace(0.0, np.pi, 200)
    handle = np.column_stack([0.1 * np.cos(angle), np.zeros(200), 0.4 + 0.15 * np.sin(angle)])
    pose = actions.hung_pose(np.vstack([body, handle]), handle, (0.0, 0.1))
    bar = np.asarray(pose["bar"]["center_m"])
    shift = np.asarray(pose["translation_m"])
    assert pose["bar"]["axis"] == "Y"
    # Under the arch top, above the rim, and the asset lifted clear of the table.
    assert 0.4 + shift[2] < bar[2] < 0.55 + shift[2]
    assert abs(pose["rim_m"] - (0.4 + shift[2])) < 0.01
    assert (np.vstack([body, handle]) + shift)[:, 2].min() > 0.04
    assert pose["orientation_xyzw"] is None
    # A keychain: a ring at the foot of a figure is turned to the top and threaded.
    ring = np.column_stack(
        [0.02 * np.cos(4 * angle), np.zeros(200), 0.02 + 0.02 * np.sin(4 * angle)]
    )
    figure = rng.uniform([-0.02, -0.02, 0.04], [0.02, 0.02, 0.14], (2000, 3))
    pose = actions.hung_pose(np.vstack([figure, ring]), ring, (0.0, 0.1))
    turn = Rotation.from_quat(pose["orientation_xyzw"])
    turned = turn.apply(ring) + pose["translation_m"]
    assert turn.apply(figure)[:, 2].max() < turn.apply(ring)[:, 2].min()
    assert turned[:, 2].min() < pose["bar"]["center_m"][2] < turned[:, 2].max()
    # A carrier bag: each handle arches from the front wall to the back one (the y-z plane), so
    # the bar runs along x through both handles, between the rim and the handles' top.
    u, v = np.meshgrid(np.linspace(0, 1, 40), np.linspace(0, 1, 40))
    u, v = u.ravel(), v.ravel()
    walls = np.vstack(
        [np.column_stack([0.38 * u - 0.19, np.full_like(u, y), 0.38 * v]) for y in (-0.07, 0.07)]
        + [np.column_stack([np.full_like(u, x), 0.14 * u - 0.07, 0.38 * v]) for x in (-0.19, 0.19)]
    )
    handles = np.vstack(
        [
            np.column_stack(
                [x + 0.06 * u, -0.07 * np.cos(np.pi * v), 0.38 + 0.18 * np.sin(np.pi * v)]
            )
            for x in (-0.16, 0.10)
        ]
    )
    bag = np.vstack([walls, handles])
    pose = actions.hung_pose(bag, bag, (0.0, 0.1))
    shift = np.asarray(pose["translation_m"])
    assert pose["bar"]["axis"] == "X"
    assert 0.38 + shift[2] < pose["bar"]["center_m"][2] < 0.56 + shift[2]
    # A solid block's evenly spaced points have no opening.
    grid = np.stack(np.meshgrid(*[np.linspace(-0.1, 0.1, 21)] * 3), -1).reshape(-1, 3)
    with pytest.raises(NotImplementedError):
        actions.hung_pose(grid, grid, (0.0, 0.1))
    # A scarf 1.6 x 0.3 m: laid across the bar by its middle, high enough to hang clear.
    scarf = np.stack(np.meshgrid(np.linspace(0, 1.6, 81), np.linspace(0, 0.3, 16), [0.0]), -1)
    scarf = scarf.reshape(-1, 3)
    pose = actions.hung_pose(scarf, scarf, (0.0, 0.1))
    bar = np.asarray(pose["bar"]["center_m"])
    laid = scarf + pose["translation_m"]
    assert pose["bar"]["axis"] == "Y"
    assert np.allclose((laid.min(0) + laid.max(0))[:2] / 2, bar[:2])
    assert bar[2] > 0.8 and laid[:, 2].min() > bar[2] + pose["bar"]["radius_m"]

    # A bracelet lying flat (beads round a 3 cm circle): stood on its edge with the bar through
    # the hole, under its top bead, not draped over the bar like the scarf.
    loop = np.linspace(0.0, 2 * np.pi, 120, endpoint=False)
    bracelet = np.column_stack([0.03 * np.cos(loop), 0.03 * np.sin(loop), np.full(120, 0.006)])
    pose = actions.hung_pose(bracelet, bracelet, (0.0, 0.1), upright=True)
    stood = Rotation.from_quat(pose["orientation_xyzw"]).apply(bracelet) + pose["translation_m"]
    bar = np.asarray(pose["bar"]["center_m"])
    assert pose["bar"]["axis"] == "Y"
    assert stood[:, 2].max() - stood[:, 2].min() > 0.05
    assert stood[:, 2].mean() < bar[2] < stood[:, 2].max()
    assert np.linalg.norm(stood - bar, axis=1).min() > pose["bar"]["radius_m"]
    # A tall bag hangs higher so that it sags clear of the table.
    high = actions.hung_pose(bracelet, bracelet, (0.0, 0.1), lift_m=0.2, upright=True)
    raised = Rotation.from_quat(high["orientation_xyzw"]).apply(bracelet) + high["translation_m"]
    assert raised[:, 2].min() == pytest.approx(0.2)


def test_perturbed_usd_turns_the_asset_about_the_vertical(tmp_path: Path) -> None:
    from usdcraft.simulation.eval import run

    source = tmp_path / "asset.usda"
    stage = Usd.Stage.CreateNew(str(source))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Asset")
    root.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.1))
    UsdGeom.Xform.Define(stage, "/Asset/Part").AddTranslateOp().Set(Gf.Vec3d(1.0, 0.0, 0.0))
    stage.SetDefaultPrim(root.GetPrim())
    stage.GetRootLayer().Save()
    turned = Usd.Stage.Open(str(run.perturbed_usd(source, tmp_path, 90.0)))
    world = UsdGeom.Xformable(turned.GetPrimAtPath("/Asset/Part")).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()
    )
    assert np.allclose(world.ExtractTranslation(), (0.0, 1.0, 0.1), atol=1e-9)
    assert turned.GetDefaultPrim().GetPath() == Sdf.Path("/Asset")


def test_perturbed_inputs_keep_the_backend_file_apart_from_its_reference(tmp_path: Path) -> None:
    from usdcraft.simulation.eval import run

    def asset(name: str) -> Path:
        path = tmp_path / name
        stage = Usd.Stage.CreateNew(str(path))
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Asset").GetPrim())
        stage.GetRootLayer().Save()
        return path

    newton, physx = asset("newton.usda"), asset("physx.usda")
    run_dir = tmp_path / "r1"
    run_dir.mkdir()
    run_usd, run_reference = run.perturbed_inputs(newton, physx, run_dir, 15.0)
    assert run_usd != run_reference
    for path, source in ((run_usd, newton), (run_reference, physx)):
        layer = Sdf.Layer.FindOrOpen(str(path))
        assert list(layer.subLayerPaths) == [str(source)]
    same = run.perturbed_inputs(physx, physx, run_dir, 15.0)
    assert same[0] == same[1]


def test_squeeze_reads_a_part_mapped_to_many_links() -> None:
    """A rod spring is many rigid links; a pattern maps the GT part to all of them, so the
    compression is read on the whole coil rather than on one segment that never shortens."""
    from usdcraft.simulation.eval import metrics
    from usdcraft.simulation.eval.trajectory import Trajectory

    t = np.linspace(0.0, 6.0, 61)
    names = ["/Asset/Links/heel", *(f"/Asset/Links/coil_segment_{i:03d}" for i in range(3))]
    rest = np.array([0.0, 0.02, 0.04, 0.06])
    hold = (t > 2.6) & (t < 3.5)
    z = np.where(hold[:, None], rest * 0.8, rest)
    pos = np.stack([np.zeros_like(z), np.zeros_like(z), z], -1)
    quat = np.zeros((len(t), 4, 4))
    quat[..., 3] = 1.0
    traj = Trajectory(
        time_s=t,
        body_names=names,
        body_pos=pos,
        body_quat_xyzw=quat,
        body_point_local=np.tile([[0.0, 0.0, -0.005], [0.0, 0.0, 0.005]], (4, 1)),
        body_point_index=np.repeat(np.arange(4), 2),
    )
    assert metrics.matches_part("/Asset/Links/coil_segment_002", "/Asset/Links/coil_segment_*")
    assert not metrics.matches_part("/Asset/Links/heel", "/Asset/Links/coil_segment_*")
    action = {"target_part": "/Asset/Links/coil_segment_*", "squeeze_axis": "z"}
    obs = metrics.daily_observations(traj, protocol.PROBES["squeeze"], action)
    # The coil spans 15-65 mm at rest and 11-53 mm under the plate.
    assert obs["part_height_before_mm"] == pytest.approx(50.0)
    assert obs["squeeze_compression_share"] == pytest.approx(1 - 42 / 50)
    one = metrics.daily_observations(
        traj, protocol.PROBES["squeeze"], action | {"target_part": names[-1]}
    )
    assert one["squeeze_compression_share"] == pytest.approx(0.0)


def test_a_grip_on_many_links_skips_members_far_lighter_than_the_heaviest(tmp_path: Path) -> None:
    from usdcraft.simulation.eval import run

    # A bracelet: four 1.3 g beads on a ring and a thread segment of 1.6 mg at its middle.
    path = tmp_path / "bracelet.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Asset").GetPrim()
    stage.SetDefaultPrim(root)
    links = {"thread": ((0.0, 0.0, 0.01), 1.6e-6, 0.001)}
    for k, angle in enumerate(np.linspace(0.0, 2 * np.pi, 4, endpoint=False)):
        links[f"bead_{k}"] = ((0.03 * np.cos(angle), 0.03 * np.sin(angle), 0.01), 1.3e-3, 0.008)
    for name, (center, mass, size) in links.items():
        link = UsdGeom.Xform.Define(stage, f"/Asset/Links/{name}")
        link.AddTranslateOp().Set(Gf.Vec3d(*center))
        UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
        UsdPhysics.MassAPI.Apply(link.GetPrim()).CreateMassAttr(mass)
        cube = UsdGeom.Cube.Define(stage, f"/Asset/Links/{name}/collider")
        cube.CreateSizeAttr(size)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    stage.GetRootLayer().Save()
    inv = inventory.classify(path)
    chosen = run.grip_member(Usd.Stage.Open(str(path)), inv, "/Asset/Links/*", [0.0, 0.0, 0.0])
    assert chosen.rsplit("/", 1)[-1].startswith("bead_")


def test_opening_a_part_hinged_at_its_middle_takes_its_far_end(tmp_path: Path) -> None:
    from usdcraft.simulation.eval import run

    path = _cabinet(tmp_path / "cabinet.usda")
    stage = Usd.Stage.Open(str(path))
    inv = inventory.classify(path)
    door = run.grip_spec(stage, inv, "Links/door", [0.0, 0.0, 0.0])
    # A door hinged at its edge is held at its middle, half its width from the hinge.
    hinge = actions._joint_of(stage, inv, "/Asset/Links/door")
    assert run.lever_grip(stage, inv, door, hinge) == door
    # A clothespin's jaw turns about its middle: pushing there cannot turn it.
    pivot = stage.GetPrimAtPath("/Asset/Joints/hinge")
    pivot.GetAttribute("physics:localPos0").Set(Gf.Vec3f(0.0, 0.0, 0.1))
    stage.Save()
    inv = inventory.classify(path)
    held = run.lever_grip(stage, inv, door, actions._joint_of(stage, inv, "/Asset/Links/door"))
    assert np.hypot(*held["local_offset_m"][:2]) >= 0.05


def test_poke_stands_the_asset_on_the_poked_part_under_the_held_one() -> None:
    # A spatula lying along +x: handle at x > 0, head at x < 0.
    handle = np.array([[x, 0.0, 0.01] for x in np.linspace(0.05, 0.2, 8)])
    head = np.array([[x, y, 0.005] for x in np.linspace(-0.08, 0.0, 5) for y in (-0.03, 0.03)])
    asset = np.vstack([handle, head])
    pose = actions.upend_pose(asset, handle, head, (0.0, 0.1))
    turn = Rotation.from_quat(pose["orientation_xyzw"])
    stood = turn.apply(asset) + pose["translation_m"]
    on_handle, on_head = stood[: len(handle)], stood[len(handle) :]
    assert on_handle[:, 2].min() > on_head[:, 2].max()
    assert stood[:, 2].min() == pytest.approx(actions.UPEND_CLEARANCE_M)
    assert protocol.DAILY_ACTIONS["poke"] == "squeeze"


def test_stretch_holds_the_two_ends_of_the_longest_horizontal_extent() -> None:
    # A spring along +y, 0.12 m long.
    spring = np.array(
        [[0.005 * np.cos(a), y, 0.01] for y in np.linspace(0, 0.12, 25) for a in (0, 3)]
    )
    ends = actions.stretch_ends(spring)
    assert abs(ends["direction"][1]) == pytest.approx(1.0, abs=1e-6)
    assert ends["length_m"] == pytest.approx(0.12 * (1 - actions.STRETCH_END_SHARE), abs=0.01)
    band = {"expect": "stretches_retracts", "gt": {"action": "stretch"}}
    elastic = {"stretch_share": 0.25, "stretch_kept_share": 0.05}
    assert responses.judge("stretch", band, elastic)["matched"] is True
    stiff = {"stretch_share": 0.02, "stretch_kept_share": 0.0}
    assert responses.judge("stretch", band, stiff)["checks"]["stretches"] is False
    putty = {"stretch_share": 0.25, "stretch_kept_share": 0.8}
    assert responses.judge("stretch", band, putty)["checks"]["retracts"] is False
    # The parts-joined check applies to every action, not only the grasp.
    apart = {**band, "parts_apart": [["a", "b"]]}
    assert responses.judge("stretch", apart, elastic)["checks"]["parts_joined"] is False
    beads = {**band, "gt": {"action": "stretch", "retracts": False}}
    assert responses.judge("stretch", beads, putty)["matched"] is True


def test_grasp_fails_when_parts_the_gt_joins_are_separate_pieces(tmp_path: Path) -> None:
    inv = inventory.classify(_cabinet(tmp_path / "cabinet.usda"))
    part_map = {"body": "Links/cabinet", "door": "Links/door", "ring": "Links/ring"}
    hinge = {"a": "body", "b": "door", "type": "hinge"}
    assert actions.parts_apart(inv, part_map, [hinge]) == []
    # A ring that is no simulated link (a static chain) is a piece of its own.
    ring = {"a": "door", "b": "ring", "type": "fixed"}
    assert actions.parts_apart(inv, part_map, [hinge, ring]) == [["door", "ring"]]
    # A lace threaded through eyelets holds by contact: not checked.
    assert actions.parts_apart(inv, part_map, [{**ring, "type": "threaded"}]) == []
    grasp = {
        "expect": "holds_together",
        "gt": {"action": "pick"},
        "parts_apart": [["door", "ring"]],
    }
    lifted = {"com_lift_to_grip_lift": 1.0}
    assert responses.judge("pick", grasp, lifted)["checks"]["parts_joined"] is False


def _wallet(opening_deg: float = 0.0) -> np.ndarray:
    """A bifold wallet standing shut: two 0.1 m x 0.08 m leaves 10 mm apart, joined by a fold
    along z at x = 0; the card leaf (y = 0, both faces, more points) stays, the back leaf (y =
    0.01) swung open about the fold by ``opening_deg``."""
    grid = [(x, z) for x in np.linspace(0.002, 0.1, 25) for z in np.linspace(0, 0.08, 9)]
    cards = np.array([[x, 0.0, z] for x, z in grid] + [[x, 0.002, z] for x, z in grid])
    back = np.array([[x, 0.01, z] for x, z in grid]) - [0, 0.005, 0]
    back = Rotation.from_euler("z", opening_deg, degrees=True).apply(back) + [0, 0.005, 0]
    fold = [[0.0, y, z] for y in np.linspace(0.004, 0.006, 3) for z in np.linspace(0, 0.08, 9)]
    return np.concatenate([cards, back, np.array(fold)])


def test_bend_opening_holds_one_leaf_and_swings_the_other_about_the_fold() -> None:
    from usdcraft.simulation.eval import metrics

    points = _wallet()
    bend = actions.bend_leaves(points)
    assert bend is not None
    assert abs(bend["axis"][2]) == pytest.approx(1.0, abs=1e-3)  # the fold runs along z
    assert bend["pivot_m"][0] == pytest.approx(0.0, abs=1e-3)
    held, swung, _ = metrics.bend_sides(points, bend)
    leaf = points[:, 0] > 0.001  # the fold's own points may fall either side
    assert points[held & leaf, 1].max() < 0.003 and points[swung & leaf, 1].min() > 0.009
    grip = actions.bend_leaf_point(points, bend, "swung", 0.85)
    assert grip[1] == pytest.approx(0.01) and grip[0] == pytest.approx(0.085, abs=0.005)
    probe = protocol.PROBES["open_close"]
    path = actions.bend_path(probe, grip, bend, {"travel": "150°"})
    assert path["commanded"]["travel"] == pytest.approx(np.radians(150) * 0.8)
    assert path["path"][-1][2] > 0  # the swung leaf goes away from the held one
    # One flat sheet is no wallet shut in two.
    assert actions.bend_leaves(points[held]) is None
    opened = np.stack([points, _wallet(120.0)])
    opening = metrics.bend_opening_deg(opened, bend)
    assert opening[1] - opening[0] == pytest.approx(120.0, abs=5.0)
    oc = {"expect": "reaches_travel", "gt": {"action": "open_close"}, "bend": bend}
    swung_open = {"operated_reach_share": 0.95, "base_travel_max_m": 0.005}
    assert responses.judge("open_close", oc, swung_open)["matched"] is True
    assert "has_joint" not in responses.judge("open_close", oc, swung_open)["checks"]


def test_poke_fails_clearly_when_held_and_poked_parts_are_one_body() -> None:
    spatula = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]])
    with pytest.raises(ValueError, match="one part"):
        actions.upend_pose(spatula, spatula, spatula, (0.0, 0.1))


def test_swept_lowest_follows_the_operated_part_down() -> None:
    points = np.array([[0.0, 0.0, 0.02], [0.1, 0.0, 0.02]])
    slide = {"kind": "slide", "axis": [0.0, 0.0, -1.0], "anchor_m": [0.0, 0.0, 0.0]}
    assert actions.swept_lowest(points, slide, 0.05) == pytest.approx(-0.03)
    # A flap hinged at x = 0 swung down by a quarter turn reaches its length below the hinge.
    hinge = {"kind": "rotate", "axis": [0.0, 1.0, 0.0], "anchor_m": [0.0, 0.0, 0.02]}
    assert actions.swept_lowest(points, hinge, math.pi / 2) == pytest.approx(-0.08)


def test_hang_by_a_declared_point_slides_it_onto_the_bar_from_its_end() -> None:
    probe = protocol.PROBES["hang"]
    asset = np.array([[-0.05, -0.05, 0.0], [0.05, 0.05, 0.1]])
    grip, hook = np.array([0.0, 0.0, 0.1]), np.array([0.0, 0.0, 0.09])
    out = actions.hang_path(probe, grip, asset, asset, "body", False, hook)
    bar, radius = np.array(out["bar_center_m"]), probe.params["bar_radius_m"]
    ends = [grip + np.array(w[1:]) - (grip - hook) for w in out["path"][1:]]
    # The hang point passes the bar's end above its top, runs along it, then sits on its middle.
    assert ends[1][1] > bar[1] + probe.params["bar_length_m"] / 2
    assert ends[2][2] > bar[2] + radius and ends[3][1] == pytest.approx(bar[1])
    assert ends[-1][:2] == pytest.approx(bar[:2]) and ends[-1][2] == pytest.approx(
        bar[2] + radius + actions.HANG_SEAT_M
    )
    assert out["props"][0]["axis"] == "Y"


def test_hang_by_a_hook_runs_the_bar_across_its_declared_approach() -> None:
    # A hook that goes onto its rail along y hangs from a bar along x, entered from its +x end.
    assert actions.bar_axis_across([0.0, 1.0, 0.0]) == "X"
    assert actions.bar_axis_across([1.0, 0.2, 0.0]) == "Y"
    assert actions.bar_axis_across([0.0, 0.1, 1.0]) == "Y"
    assert actions.bar_axis_across(None) == "Y"
    probe = protocol.PROBES["hang"]
    asset = np.array([[-0.05, -0.05, 0.0], [0.05, 0.05, 0.1]])
    grip, hook = np.array([0.0, 0.0, 0.1]), np.array([0.0, 0.0, 0.09])
    out = actions.hang_path(probe, grip, asset, asset, "body", False, hook, "X")
    bar = np.array(out["bar_center_m"])
    ends = [grip + np.array(w[1:]) - (grip - hook) for w in out["path"][1:]]
    assert out["props"][0]["axis"] == "X"
    assert ends[1][0] > bar[0] + probe.params["bar_length_m"] / 2
    assert ends[1][1] == pytest.approx(bar[1]) and ends[-1][:2] == pytest.approx(bar[:2])


def test_a_draped_cloth_is_carried_over_the_bar_clear_by_its_held_patch() -> None:
    # The nodes within the grip's radius follow the grip: they cross the bar that far higher.
    probe = protocol.PROBES["hang"]
    cloth = np.array([[-0.3, -0.2, 0.0], [0.3, 0.2, 0.002]])
    grip = np.array([-0.3, 0.0, 0.002])
    bare = actions.hang_path(probe, grip, cloth, cloth, "deformable", True)
    held = actions.hang_path(probe, grip, cloth, cloth, "deformable", True, grip_radius_m=0.04)
    skim = [grip[2] + w[3] for w in (bare["path"][3], held["path"][3])]
    top = bare["bar_center_m"][2] + probe.params["bar_radius_m"]
    assert skim[0] == pytest.approx(top + probe.params["clearance_m"])
    assert skim[1] == pytest.approx(skim[0] + 0.04)


def test_a_flat_cloth_starts_laid_over_the_bar_2_mm_above_its_top() -> None:
    xs, ys = np.meshgrid(np.linspace(-0.3, 0.3, 61), np.linspace(-0.2, 0.2, 41))
    cloth = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1)
    pose = actions.hung_pose(cloth, cloth, (0.0, 0.1))
    bar = pose["bar"]
    assert pose["drape"] and bar["axis"] == "Y"
    assert bar["length_m"] == pytest.approx(0.4 + actions.HANG_BAR_MARGIN_M)
    lowest = cloth[:, 2].min() + pose["translation_m"][2]
    assert lowest == pytest.approx(bar["center_m"][2] + bar["radius_m"] + actions.HANG_SEAT_M)
    assert pose["translation_m"][0] == pytest.approx(0.0)
    # A row of buttons down the middle moves the held line beside them, off balance along the
    # short side, so the bar runs across the row, between two buttons, where the cloth balances.
    buttons = np.array([[0.0, y, 0.004] for y in np.linspace(-0.18, 0.18, 4)])
    moved = actions.hung_pose(cloth, cloth, (0.0, 0.1), obstacles=buttons)
    assert moved["bar"]["axis"] == "X"
    line = 0.1 - moved["translation_m"][1]
    assert np.abs(buttons[:, 1] - line).min() >= actions.DRAPE_LINE_CLEAR_M - 1e-9
    assert abs(line) < 0.01
    # A row across the whole long side too leaves only the line beside it.
    column = np.array([[0.0, y, 0.004] for y in np.linspace(-0.2, 0.2, 9)])
    beside = actions.hung_pose(cloth, cloth, (0.0, 0.1), obstacles=column)
    assert beside["bar"]["axis"] == "Y"
    assert abs(beside["translation_m"][0]) >= actions.DRAPE_LINE_CLEAR_M


def test_a_draped_cloth_is_held_along_the_line_that_halves_it() -> None:
    # A camisole: a 40 x 40 cm body with two thin 15 cm straps; its bounds' middle is 7.5 cm off.
    xs, ys = np.meshgrid(np.linspace(-0.2, 0.2, 41), np.linspace(0.0, 0.4, 41))
    body = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1)
    straps = np.array([[x, y, 0.0] for x in (-0.12, 0.12) for y in np.linspace(0.41, 0.55, 15)])
    cloth = np.vstack([body, straps])
    pose = actions.hung_pose(cloth, cloth, (0.0, 0.0))
    line = -pose["translation_m"][pose["bar"]["axis"] == "Y" and 0 or 1]
    across = 0 if pose["bar"]["axis"] == "Y" else 1
    share = float((cloth[:, across] < line).mean())
    assert 0.45 <= share <= 0.55


def test_a_garment_with_a_hood_is_draped_and_a_standing_tote_is_not() -> None:
    xs, ys = np.meshgrid(np.linspace(-0.4, 0.4, 41), np.linspace(-0.3, 0.3, 31))
    poncho = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1)
    hood = np.array([[x, 0.3, z] for x in np.linspace(-0.1, 0.1, 5) for z in (0.05, 0.1, 0.18)])
    garment = np.vstack([poncho, hood])
    assert actions.hung_pose(garment, garment, (0.0, 0.1), cloth=True).get("drape")


def test_a_flat_ring_hung_by_its_declared_point_stands_on_edge_over_a_bar_through_it() -> None:
    from scipy.spatial.transform import Rotation

    # A metal ring (2.75 cm, lying flat) at the corner of a net that spreads 0.5 m along +x.
    angle = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
    ring = np.vstack(
        [np.c_[0.0275 * np.cos(angle), 0.0275 * np.sin(angle), np.full(64, z)] for z in (0, 0.004)]
    )
    net = np.c_[np.linspace(0.03, 0.5, 50), np.zeros(50), np.full(50, 0.002)]
    asset = np.vstack([ring, net])
    point = np.array([-0.025, 0.0, 0.002])  # the ring's inside, away from the net
    pose = actions.declared_hung_pose(asset, ring, point, (0.0, 0.0), lift_m=0.05)
    turn = Rotation.from_quat(pose["orientation_xyzw"])
    placed = turn.apply(asset) + pose["translation_m"]
    hung = turn.apply(point) + pose["translation_m"]
    bar = np.array(pose["bar"]["center_m"])
    # The point is on top, the net below it, the ring's hole along the bar (y).
    assert hung[2] == pytest.approx(placed[:, 2].max(), abs=0.004)
    assert placed[:, 2].min() == pytest.approx(0.05)
    assert abs(turn.apply([0.0, 0.0, 1.0])[1]) == pytest.approx(1.0)
    assert pose["bar"]["axis"] == "Y" and pose["bar"]["radius_m"] == pytest.approx(0.01)
    assert bar[:2] == pytest.approx(hung[:2])
    assert bar[2] + pose["bar"]["radius_m"] == pytest.approx(hung[2] - actions.HANG_SEAT_M)


def test_a_declared_press_pushes_past_the_button_travel() -> None:
    probe = protocol.PROBES["open_close"]
    joint = {
        "kind": "slide",
        "lower": 0.0,
        "upper": 0.001,
        "axis": [0.0, 0.0, -1.0],
        "anchor_m": [0.0, 0.0, 0.05],
        "sign": 1.0,
        "joint": "/A/Joints/press",
        "base": "/A/Links/body",
    }
    grip = np.array([0.0, 0.0, 0.05])
    plain = actions.operate_path(probe, grip, np.zeros(3), joint, True, goal_q=0.001)
    pressed = actions.operate_path(
        probe, grip, np.zeros(3), joint, True, goal_q=0.001, overtravel_m=actions.PRESS_OVERTRAVEL_M
    )
    deepest = min(w[3] for w in pressed["path"])
    # Judged on 80 % of the declared 1 mm either way; pressed 2 mm past the full travel.
    assert pressed["commanded"]["joint_q"] == plain["commanded"]["joint_q"] == pytest.approx(8e-4)
    assert deepest == pytest.approx(-0.001 - actions.PRESS_OVERTRAVEL_M)
    assert min(w[3] for w in plain["path"]) == pytest.approx(-8e-4)


def test_a_door_swinging_below_its_hinge_sets_how_low_the_root_held_asset_reaches(
    tmp_path: Path,
) -> None:
    stage = Usd.Stage.CreateNew(str(tmp_path / "a.usda"))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Asset").GetPrim())
    for name, z in (("body", 0.05), ("door", 0.25)):
        xform = UsdGeom.Xform.Define(stage, f"/Asset/Links/{name}")
        xform.AddTranslateOp().Set(Gf.Vec3d(0, 0, z))
        UsdPhysics.RigidBodyAPI.Apply(xform.GetPrim())
        cube = UsdGeom.Cube.Define(stage, f"/Asset/Links/{name}/collider")
        cube.GetSizeAttr().Set(0.1)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath("/Asset/Links/body"))
    hinge = UsdPhysics.RevoluteJoint.Define(stage, "/Asset/Joints/hinge")
    hinge.CreateBody0Rel().SetTargets(["/Asset/Links/body"])
    hinge.CreateBody1Rel().SetTargets(["/Asset/Links/door"])
    hinge.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0.15))
    hinge.CreateLocalPos1Attr(Gf.Vec3f(0, 0, -0.05))
    hinge.CreateAxisAttr("X")
    hinge.CreateLowerLimitAttr(-180.0)
    hinge.CreateUpperLimitAttr(180.0)
    stage.Save()
    inv = inventory.classify(tmp_path / "a.usda")
    # The door (0.2-0.3 m) turns over its hinge at 0.2 m: its far corner, 11 cm out, goes under.
    low = actions.joint_swept_lowest(stage, inv)
    assert low is not None and 0.085 < low < 0.1


def test_moving_side_takes_what_the_joint_carries() -> None:
    from types import SimpleNamespace

    def joint(path: str, kind: str, a: str, b: str, excluded: bool = False) -> inventory.Joint:
        return inventory.Joint(path, kind, a, b, [0.0] * 3, [0.0] * 3, excluded, False)

    # A seat folds its leg on a hinge; the leg carries a welded foot cap, and a loop-closing
    # strut back to the seat must not pull the seat onto the moving side.
    inv = SimpleNamespace(
        rigid_bodies=["/A/seat", "/A/leg", "/A/cap", "/A/strut"],
        joints=[
            joint("/A/hinge", "PhysicsRevoluteJoint", "/A/seat", "/A/leg"),
            joint("/A/weld", "PhysicsFixedJoint", "/A/leg", "/A/cap"),
            joint("/A/pin", "PhysicsRevoluteJoint", "/A/leg", "/A/strut"),
            joint("/A/close", "PhysicsRevoluteJoint", "/A/strut", "/A/seat", excluded=True),
        ],
    )
    assert actions.moving_side(inv, "/A/leg", "/A/seat") == ["/A/cap", "/A/strut"]
    assert actions.moving_side(inv, "/A/cap", None) == ["/A/leg", "/A/seat", "/A/strut"]


def test_a_base_carried_by_the_mechanism_is_not_held() -> None:
    from types import SimpleNamespace

    from usdcraft.simulation.eval import actions

    def joint(path: str, a: str, b: str, loop: bool = False, mimic: dict | None = None):
        return SimpleNamespace(
            path=path,
            type="PhysicsRevoluteJoint",
            body0=a,
            body1=b,
            excluded_from_articulation=loop,
            mimic=mimic,
        )

    joints = [
        joint("hinge", "base", "arm"),
        joint("knee", "arm", "link"),
        joint("pin", "link", "jaw"),
        joint("close", "jaw", "arm", loop=True),
        joint("nut", "base", "carriage", mimic={"leader": "screw"}),
        joint("lid", "base", "cover"),
    ]
    inv = SimpleNamespace(
        joints=joints,
        to_json=lambda: {"joints": [vars(j) for j in joints]},
    )
    # On the closed loop (knee, pin), or against a body a mimic moves: no fixed base.
    assert actions.base_moves_with_mechanism(inv, "knee", "arm")
    assert actions.base_moves_with_mechanism(inv, "slide", "carriage")
    # A lid on the body: the other hand holds the body.
    assert not actions.base_moves_with_mechanism(inv, "lid", "base_plate")


def test_asset_tests_take_the_declared_plan_else_what_the_bodies_fit(tmp_path: Path) -> None:
    from usdcraft.simulation.eval.declared import asset_tests

    # Without a plan: drop and pick, and the type tests a jointed rigid asset fits.
    path = _cabinet(tmp_path / "cabinet.usda")
    legacy = asset_tests(path)
    assert legacy[:2] == ["drop", "pick"]
    assert {"gravity_hold", "joint_sweep"} <= set(legacy)
    assert not {"cloth_drape", "liquid_carry_pour", "rod_root_hold"} & set(legacy)
    # A declared plan is taken as it is, in catalog order, with drop and pick always.
    stage = Usd.Stage.Open(str(path))
    stage.GetDefaultPrim().SetCustomDataByKey(
        "usdcraft:actionTests", '["joint_sweep", "not_a_test"]'
    )
    stage.Save()
    assert asset_tests(path) == ["drop", "pick", "joint_sweep"]
