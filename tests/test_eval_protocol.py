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

import dataclasses
import math
import os
import time
from pathlib import Path

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from usdcraft.simulation.eval import inventory, metrics, protocol
from usdcraft.simulation.eval.trajectory import DeformableTrack, Trajectory
from usdcraft.simulation.eval.workcell import TABLE_PLATE_THICKNESS_M, TABLE_SIZE_M


def _apply_raw(prim: Usd.Prim, *names: str) -> None:
    """Author API schemas by name, as an exporter with unregistered PhysX/Omni schemas does."""
    listop = prim.GetMetadata("apiSchemas") or Sdf.TokenListOp()
    items = list(listop.prependedItems) + list(names)
    prim.SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=items))


def _body(stage: Usd.Stage, path: str, z: float, *, collider: str = "Cube") -> Usd.Prim:
    xform = UsdGeom.Xform.Define(stage, path)
    xform.AddTranslateOp().Set(Gf.Vec3d(0, 0, z))
    UsdPhysics.RigidBodyAPI.Apply(xform.GetPrim())
    if collider == "Cube":
        shape = UsdGeom.Cube.Define(stage, f"{path}/collider")
        shape.GetSizeAttr().Set(0.1)
    else:
        shape = UsdGeom.Capsule.Define(stage, f"{path}/collider")
        shape.GetRadiusAttr().Set(0.01)
        shape.GetHeightAttr().Set(0.04)
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    return xform.GetPrim()


def _write_asset(path: Path) -> None:
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Asset").GetPrim()
    stage.SetDefaultPrim(root)
    base = _body(stage, "/Asset/Links/base", 0.05)
    UsdPhysics.ArticulationRootAPI.Apply(base)
    _body(stage, "/Asset/Links/lid", 0.15)
    hinge = UsdPhysics.RevoluteJoint.Define(stage, "/Asset/Joints/hinge")
    hinge.CreateBody0Rel().SetTargets(["/Asset/Links/base"])
    hinge.CreateBody1Rel().SetTargets(["/Asset/Links/lid"])
    hinge.CreateLocalPos0Attr().Set(Gf.Vec3f(0, 0, 0.05))
    hinge.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, -0.05))
    # A four-segment rod: generic D6 joints with angular springs.
    for i in range(4):
        _body(stage, f"/Asset/Links/seg{i}", 0.3 + 0.05 * i, collider="Capsule")
    for i in range(3):
        joint = UsdPhysics.Joint.Define(stage, f"/Asset/Joints/bend{i}")
        joint.CreateBody0Rel().SetTargets([f"/Asset/Links/seg{i}"])
        joint.CreateBody1Rel().SetTargets([f"/Asset/Links/seg{i + 1}"])
        _apply_raw(joint.GetPrim(), "PhysicsDriveAPI:rotY")
    attach = UsdPhysics.FixedJoint.Define(stage, "/Asset/Joints/rod_to_base")
    attach.CreateBody0Rel().SetTargets(["/Asset/Links/base"])
    attach.CreateBody1Rel().SetTargets(["/Asset/Links/seg0"])
    # A free rigid body outside the articulation.
    _body(stage, "/Asset/Links/loose", 0.5)
    # A PhysX/Omni surface deformable spelled as the USDCraft exporter writes it.
    cloth = UsdGeom.Mesh.Define(stage, "/Asset/Links/cloth")
    cloth.GetPointsAttr().Set([(0, 0, 0.02), (0.1, 0, 0.02), (0, 0.1, 0.02)])
    cloth.GetFaceVertexCountsAttr().Set([3])
    cloth.GetFaceVertexIndicesAttr().Set([0, 1, 2])
    _apply_raw(
        cloth.GetPrim(),
        "OmniPhysicsDeformableBodyAPI",
        "OmniPhysicsSurfaceDeformableSimAPI",
        "PhysxSurfaceDeformableBodyAPI",
    )
    scope = UsdGeom.Scope.Define(stage, "/Asset/Attachments/pin")
    _apply_raw(scope.GetPrim(), "PhysxAutoDeformableAttachmentAPI")
    stage.GetRootLayer().Save()


def test_inventory_reads_unregistered_schemas_and_classifies(tmp_path: Path) -> None:
    usd = tmp_path / "asset.usda"
    _write_asset(usd)
    inv = inventory.classify(usd)
    assert inv.default_prim == "/Asset"
    assert set(inv.types) == {
        protocol.ARTICULATED,
        protocol.ROD,
        protocol.SURFACE,
        protocol.ATTACHMENT,
    }
    assert inv.free_bodies == ["/Asset/Links/loose"]
    assert inv.rod_chains == [[f"/Asset/Links/seg{i}" for i in range(4)]]
    assert inv.deformables[0].kind == protocol.SURFACE
    assert inv.deformables[0].rest_points_source == "/Asset/Links/cloth"
    assert inv.attachments == ["/Asset/Attachments/pin"]
    # The base cube (size 0.1 at z 0.05) touches the ground; the cloth sits 2 cm up.
    assert inv.lowest_point_z_m == pytest.approx(0.0)
    hinge = next(j for j in inv.joints if j.path.endswith("hinge"))
    assert hinge.local_pos0 == pytest.approx([0, 0, 0.05]) and not hinge.bending


def test_body_points_are_in_body_frame(tmp_path: Path) -> None:
    usd = tmp_path / "asset.usda"
    _write_asset(usd)
    inv = inventory.classify(usd)
    points = inventory.body_points(Usd.Stage.Open(str(usd)), inv)
    lid = points["/Asset/Links/lid"]
    assert lid.min(0) == pytest.approx([-0.05, -0.05, -0.05])
    assert lid.max(0) == pytest.approx([0.05, 0.05, 0.05])


def test_applicable_probes_follow_types() -> None:
    ids = [p.id for p in protocol.applicable_probes({protocol.RIGID})]
    assert ids == ["drop", "pick"]
    ids = [p.id for p in protocol.applicable_probes({protocol.VOLUME, protocol.ATTACHMENT})]
    assert ids == ["drop", "pick"]
    ids = [p.id for p in protocol.applicable_probes({protocol.ROD, protocol.SURFACE})]
    assert ids == ["drop", "pick", "rod_root_hold", "cloth_drape"]
    assert "rest" not in protocol.PROBES
    assert protocol.probe_id("pick") == "pick"


def test_old_probe_names_are_rejected() -> None:
    # The release takes only the catalog's names.
    for old in ("P3", "load", "rod_drop", "rod_cantilever", "cloth_drop_on_sphere"):
        with pytest.raises(ValueError, match="unknown test"):
            protocol.probe_id(old)


def test_rod_root_hold_holds_the_root_level_then_turns_it_down(tmp_path: Path) -> None:
    from scipy.spatial.transform import Rotation

    from usdcraft.simulation.eval import run

    usd = tmp_path / "asset.usda"
    _write_asset(usd)
    inv = inventory.classify(usd)
    stage = Usd.Stage.Open(str(usd))
    probe = run.rod_root_probe(stage, inv, protocol.PROBES["rod_root_hold"])
    translation, orientation = run.rod_pose(stage, inv, probe)
    root, tip = inv.rod_ends[0]
    origin = {
        p: np.array(stage.GetPrimAtPath(p).GetAttribute("xformOp:translate").Get())
        for p in (root, tip)
    }
    along = Rotation.from_quat(orientation).apply(origin[tip] - origin[root])
    assert along / np.linalg.norm(along) == pytest.approx([1.0, 0.0, 0.0], abs=1e-9)
    grip, action = run.rod_root_spec(stage, inv, probe, translation)
    # The hand takes the articulation root the rod leaves (the base), as a cord by its plug.
    assert grip["kind"] == "body" and grip["part"] == "/Asset/Links/base"
    assert action["hold_from_s"] == 0.0 and "release_s" not in action
    # The rod starts lying on the table; the hand lifts the root to its height by lift_s.
    points = Rotation.from_quat(orientation).apply(inventory.rest_points_world(stage, inv))
    assert float(points[:, 2].min()) + translation[2] == pytest.approx(
        run.ROD_ROOT_TABLE_CLEARANCE_M
    )
    root_z = Rotation.from_quat(orientation).apply(origin[root])[2] + translation[2]
    assert action["path"][-1][0] == probe.params["lift_s"]
    assert root_z + action["path"][-1][3] == pytest.approx(probe.params["root_height_m"])
    lifted = probe.params["lift_s"] + probe.params["cantilever_s"]
    level, down = (lifted, lifted + probe.params["turn_s"])
    assert action["turn_deg"] == [[level, 0.0, 0.0, 0.0], [down, 0.0, 90.0, 0.0]]
    # The hand only holds: the run has no response, so handling speed stays a flag.
    from usdcraft.simulation.eval import responses

    assert responses.judge("rod_root_hold", action, {"handling_over_cap": True}) is None
    # Turning +x by +90 degrees about +y points it straight down.
    turned = Rotation.from_rotvec(np.radians(action["turn_deg"][-1][1:])).apply([1.0, 0.0, 0.0])
    assert turned == pytest.approx([0.0, 0.0, -1.0], abs=1e-9)


def _drop_trajectory(height: float = 0.25) -> Trajectory:
    """A 1 kg cube (half size 5 cm) falls from ``height`` and stops on contact."""
    dt = protocol.DT
    t = np.arange(0, 2.0 + dt / 2, dt)
    t_hit = math.sqrt(2 * height / protocol.GRAVITY)
    falling = t < t_hit
    z = np.where(falling, 0.05 + height - 0.5 * protocol.GRAVITY * t**2, 0.05)
    vz = np.where(falling, -protocol.GRAVITY * t, 0.0)
    corners = np.array(
        [[x, y, s] for x in (-0.05, 0.05) for y in (-0.05, 0.05) for s in (-0.05, 0.05)]
    )
    return Trajectory(
        time_s=t,
        body_names=["/Asset/cube"],
        body_mass_kg=np.array([1.0]),
        body_pos=np.stack([np.zeros_like(t), np.zeros_like(t), z], -1)[:, None],
        body_quat_xyzw=np.tile([0.0, 0, 0, 1], (len(t), 1, 1)),
        body_lin_vel=np.stack([np.zeros_like(t), np.zeros_like(t), vz], -1)[:, None],
        body_point_local=corners,
        body_point_index=np.zeros(len(corners), dtype=int),
        step_time_s=t[1:],
        step_max_speed_m_s=np.abs(vz[1:]),
    )


def test_drop_observations_match_free_fall() -> None:
    obs = metrics.observe(_drop_trajectory(), protocol.PROBES["drop"])
    # The last falling sample comes just before impact: within one step of free fall.
    assert obs["max_speed_to_free_fall"] == pytest.approx(1.0, abs=0.04)
    assert obs["settle_time_s"] == pytest.approx(math.sqrt(0.5 / protocol.GRAVITY), abs=0.01)
    assert obs["ground_penetration_max_mm"] == pytest.approx(0.0, abs=1e-9)
    assert obs["last_second_com_drift_mm_s"] == pytest.approx(0.0)
    # Energy only falls (the impact removes it).
    assert obs["body_energy_rise_j"] == pytest.approx(0.0, abs=1e-9)
    assert obs["runaway"] is False


def test_runaway_speed_is_flagged_with_its_onset() -> None:
    traj = _drop_trajectory()
    late = traj.time_s >= 0.5
    traj.body_lin_vel[late, 0, 0] = 1e12
    obs = metrics.observe(traj, protocol.PROBES["drop"])
    assert obs["runaway"] is True
    assert obs["runaway_from_s"] == pytest.approx(float(traj.time_s[late][0]))


def test_handling_speed_follows_where_a_rigid_body_goes_not_its_reported_velocity() -> None:
    # A link held against a joint limit by its drive: PhysX reports 4 m/s, the link stays put.
    traj = _drop_trajectory()
    traj.body_pos[:] = traj.body_pos[-1]
    traj.body_lin_vel[:] = [4.0, 0.0, 0.0]
    obs = metrics.observe(traj, protocol.PROBES["drop"])
    assert obs["handling_speed_max_m_s"] == pytest.approx(0.0)
    assert obs["handling_over_cap"] is False


def test_handling_over_the_cap_counts_only_once_it_lasts() -> None:
    # A taut cord let go: one sample 2 cm off and straight back, 2.4 m/s twice in 1/60 s.
    traj = _drop_trajectory()
    traj.body_pos[:] = traj.body_pos[-1]
    traj.body_lin_vel[:] = 0.0
    k = int(np.searchsorted(traj.time_s, 1.5))
    traj.body_pos[k, 0, 0] = 0.02
    obs = metrics.observe(traj, protocol.PROBES["pull"])
    assert obs["handling_speed_max_m_s"] > protocol.RESPONSE["max_speed_m_s"]
    assert obs["handling_over_cap"] is False
    # A runaway: 3 m/s for 0.2 s.
    late = traj.time_s >= 1.5
    traj.body_pos[late, 0, 0] = 3.0 * np.minimum(traj.time_s[late] - 1.5, 0.2)
    obs = metrics.observe(traj, protocol.PROBES["pull"])
    assert obs["handling_over_cap"] is True
    assert obs["handling_fast_from_s"] == pytest.approx(1.5, abs=0.01)


def test_a_fall_after_the_settle_is_not_a_runaway_but_a_slide_is() -> None:
    # Held 0.5 m up until 1.2 s, then dropped: free fall reaches 3.1 m/s.
    traj = _drop_trajectory()
    t = traj.time_s
    falling = np.clip(t - 1.2, 0.0, math.sqrt(2 * 0.5 / protocol.GRAVITY))
    traj.body_pos[:, 0, 2] = 0.55 - 0.5 * protocol.GRAVITY * falling**2
    traj.body_lin_vel[:] = 0.0
    obs = metrics.observe(traj, protocol.PROBES["pull"])
    assert obs["handling_speed_max_m_s"] > 3.0
    assert obs["handling_over_cap"] is False
    # The same speed across the table, with no drop, is a runaway.
    traj.body_pos[:, 0, 2] = 0.05
    traj.body_pos[:, 0, 0] = 3.0 * np.clip(t - 1.2, 0.0, 0.3)
    assert metrics.observe(traj, protocol.PROBES["pull"])["handling_over_cap"] is True


def test_a_fold_let_go_may_spring_back_for_a_second() -> None:
    # A folded foam mat let go at 1.5 s: its upper half rises at 3 m/s for 0.3 s on the bending
    # energy the fold stored.
    traj = _drop_trajectory()
    t = traj.time_s
    traj.body_pos[:] = traj.body_pos[-1]
    traj.body_lin_vel[:] = 0.0
    action = {"release_s": 1.5, "fold_axis": 0}
    traj.body_pos[:, 0, 2] += 3.0 * np.clip(t - 1.5, 0.0, 0.3)
    obs = metrics.observe(traj, protocol.PROBES["fold"], None, action)
    assert obs["handling_speed_max_m_s"] > protocol.RESPONSE["max_speed_m_s"]
    assert obs["handling_over_cap"] is False
    # The same rise once the spring-back second is over is a runaway.
    late = {"release_s": 1.5 - metrics.FOLD_SPRING_BACK_S - 0.1, "fold_axis": 0}
    assert metrics.observe(traj, protocol.PROBES["fold"], None, late)["handling_over_cap"] is True
    # Other probes letting go keep the handling cap.
    assert metrics.observe(traj, protocol.PROBES["pull"], None, action)["handling_over_cap"] is True


def _lift_settled_at_1s() -> protocol.Probe:
    """pick with the grip engaging at 1 s, where _drop_trajectory's lifts start."""
    probe = protocol.PROBES["pick"]
    return dataclasses.replace(probe, params={**probe.params, "settle_s": 1.0})


def test_lift_is_judged_from_where_the_grip_engaged() -> None:
    # An apron fallen in a 0.15 m pile, held by a corner at its bottom (0.015 m): lifted 0.1 m,
    # it hangs from the grip with its top 0.02 m above it.
    traj = _drop_trajectory()
    t = traj.time_s
    grip = np.where(t <= 1.0, 0.3, 0.015 + 0.1 * np.clip(t - 1.0, 0.0, 1.0))
    traj.grip_pos = np.stack([np.zeros_like(t), np.zeros_like(t), grip], -1)
    top = np.where(t <= 1.0, 0.15, np.maximum(0.15 - 0.1 * (t - 1.0), grip + 0.02))
    points = np.stack([np.zeros((len(t), 3)), np.stack([0 * t, 0 * t, top], -1)], 1)
    com = points.mean(1)
    obs = metrics._lift_observations(traj, _lift_settled_at_1s(), com, 0 * t, points)
    assert obs["grip_rise_m"] == pytest.approx(0.1, abs=0.002)
    # Its top rose from the held corner as far as the grip did (from the pile's top: 0).
    assert obs["highest_point_lift_to_grip_lift"] == pytest.approx(1.2, abs=0.05)


def test_compact_mass_share_counts_rigid_bodies_and_volumes() -> None:
    # A 1 kg pouf (volume), a 0.25 kg rigid foot, a 0.25 kg cloth handle and a 0.5 kg rod.
    traj = _drop_trajectory()
    t = len(traj.time_s)
    traj.body_names = ["/Asset/Links/foot", "/Asset/Links/cord_segment_000"]
    traj.body_mass_kg = np.array([0.25, 0.5])
    traj.deformables = [
        DeformableTrack("/Asset/Links/pouf", np.zeros((t, 4, 3)), np.array([[0, 1, 2, 3]]),
                        mass_kg=1.0),
        DeformableTrack("/Asset/Links/handle", np.zeros((t, 3, 3)),
                        triangles=np.array([[0, 1, 2]]), mass_kg=0.25),
    ]  # fmt: skip
    rods = {"rod_chains": [["/Asset/Links/cord_segment_000"]]}
    assert metrics.compact_mass_share(traj, rods) == pytest.approx(1.25 / 2.0)
    assert metrics.compact_mass_share(traj) == pytest.approx(1.75 / 2.0)
    traj.deformables[1].mass_kg = math.nan
    assert metrics.compact_mass_share(traj, rods) is None


def test_a_body_framed_far_from_its_shape_spinning_in_place_is_at_rest() -> None:
    # A curtain's hem weight framed at the rail 2 m above it spins slowly about its own axis:
    # its frame origin circles 2 m round the rod, its shape stays put.
    from scipy.spatial.transform import Rotation

    traj = _drop_trajectory()
    t = traj.time_s
    spin = Rotation.from_rotvec(np.stack([0.2 * t, 0 * t, 0 * t], -1))
    hem = np.array([0.0, 0.0, 0.05])
    frame_to_hem = np.array([0.0, 0.0, -2.0])
    traj.body_pos = (hem - spin.apply(frame_to_hem))[:, None]
    traj.body_quat_xyzw = spin.as_quat()[:, None]
    traj.body_lin_vel = np.zeros_like(traj.body_pos)
    traj.body_point_local = frame_to_hem + np.array([[-0.9, 0, 0], [0.9, 0, 0]])
    traj.body_point_index = np.zeros(2, dtype=int)
    centre = metrics.center_of_mass(traj)
    assert np.allclose(centre, hem, atol=1e-9)
    assert np.ptp(traj.body_pos[:, 0, 2]) > 0.1


def test_lifting_one_of_a_pair_is_judged_by_the_piece_held() -> None:
    # Two socks of equal mass: the held one rises 0.1 m with the grip, the other stays put.
    traj = _drop_trajectory()
    traj.body_names = []
    t = traj.time_s
    rise = 0.1 * np.clip(t - 1.0, 0.0, 1.0)
    traj.grip_pos = np.stack([0 * t, 0 * t, 0.01 + rise], -1)
    flat = np.eye(4, 3) * 0.05
    held = flat[None] + np.stack([0 * t, 0 * t, rise], -1)[:, None]
    other = np.repeat(flat[None] + [0.3, 0, 0], len(t), 0)
    tris = np.array([[0, 1, 2]])
    traj.deformables = [
        DeformableTrack("/Asset/Links/left", held, triangles=tris, mass_kg=0.05),
        DeformableTrack("/Asset/Links/right", other, triangles=tris, mass_kg=0.05),
    ]
    com = metrics.center_of_mass(traj)
    points = np.concatenate([held, other], 1)
    pieces = [["/Asset/Links/left"], ["/Asset/Links/right"]]
    obs = metrics._lift_observations(traj, _lift_settled_at_1s(), com, 0 * t, points, pieces)
    assert obs["com_lift_to_grip_lift"] == pytest.approx(0.5, abs=0.02)
    assert obs["held_piece_lift_to_grip_lift"] == pytest.approx(1.0, abs=0.02)
    assert obs["pieces"] == 2


def test_sinking_counts_once_it_lasts() -> None:
    traj = _drop_trajectory()
    traj.body_pos[:] = traj.body_pos[-1]
    k = int(np.searchsorted(traj.time_s, 1.5))
    traj.body_pos[k, 0, 2] = 0.04  # one sample 10 mm into the table
    obs = metrics.observe(traj, protocol.PROBES["pull"])
    assert obs["ground_penetration_after_settle_peak_mm"] == pytest.approx(10.0)
    assert obs["ground_penetration_after_settle_mm"] == pytest.approx(0.0, abs=1e-9)
    traj.body_pos[traj.time_s >= 1.5, 0, 2] = 0.04
    assert metrics.observe(traj, protocol.PROBES["pull"])["ground_penetration_after_settle_mm"] == (
        pytest.approx(10.0)
    )


def test_a_closed_shell_reports_the_volume_it_encloses() -> None:
    # A tetrahedron's four faces, outward: crushed flat to a tenth of its height.
    tris = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    rest = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    flat = rest * [1, 1, 0.1]
    shell = DeformableTrack("/Asset/Links/balloon", np.stack([rest, flat]), triangles=tris)
    traj = _drop_trajectory()
    traj.deformables = [shell]
    (obs,) = metrics.deformable_observations(traj)
    assert obs["enclosed_volume_ratio_final"] == pytest.approx(0.1)
    # An open cloth (one triangle missing) reports none.
    traj.deformables = [DeformableTrack("/Asset/Links/bag", shell.points, triangles=tris[:3])]
    assert "enclosed_volume_ratio_final" not in metrics.deformable_observations(traj)[0]


def test_a_flat_sewn_envelope_is_not_judged_by_what_it_encloses() -> None:
    # A closed 2 x 2 m box 18 mm thick, its faces parting to 30 mm: a duvet cover lifted by a
    # corner, not a bladder blowing up.
    corners = np.array([[x, y, z] for x in (0, 2.0) for y in (0, 2.0) for z in (0, 0.018)])
    tris = np.array(
        [
            [0, 1, 3],
            [0, 3, 2],
            [4, 6, 7],
            [4, 7, 5],
            [0, 4, 5],
            [0, 5, 1],
            [2, 3, 7],
            [2, 7, 6],
            [0, 2, 6],
            [0, 6, 4],
            [1, 5, 7],
            [1, 7, 3],
        ]
    )
    parted = corners * [1, 1, 30 / 18]
    envelope = DeformableTrack("/Asset/Links/cover", np.stack([corners, parted]), triangles=tris)
    traj = _drop_trajectory()
    traj.deformables = [envelope]
    (obs,) = metrics.deformable_observations(traj)
    assert "enclosed_volume_ratio_final" not in obs
    assert obs["enclosed_volume_skipped"] == "flat envelope"
    # The same box 0.2 m thick (a pouch) is judged.
    envelope.points = np.stack([corners * [1, 1, 0.2 / 0.018], parted * [1, 1, 0.2 / 0.018]])
    (obs,) = metrics.deformable_observations(traj)
    assert obs["enclosed_volume_ratio_final"] == pytest.approx(30 / 18)


def test_a_sheet_hanging_over_the_table_edge_is_not_sinking() -> None:
    # A cloth strip from the table centre to 0.3 m past its edge, the outer part hanging 0.1 m
    # below the table plate, the inner part on the table.
    traj = _drop_trajectory()
    hang_z = -TABLE_PLATE_THICKNESS_M - 0.1
    x = np.linspace(0.0, TABLE_SIZE_M / 2 + 0.3, 50)
    # The drape hangs down along the edge from a centimetre inside it.
    z = np.where(x > TABLE_SIZE_M / 2 - 0.01, hang_z, 0.001)
    sheet = np.repeat(np.stack([x, 0.01 * (np.arange(50) % 2), z], -1)[None], len(traj.time_s), 0)
    traj.deformables = [
        DeformableTrack("/Asset/Links/sheet", sheet, triangles=np.array([[0, 1, 2]]))
    ]
    obs = metrics.observe(traj, protocol.PROBES["drop"])
    assert obs["ground_penetration_after_settle_mm"] == pytest.approx(0.0, abs=1e-6)
    # Swinging in under the table below the plate is not sinking either.
    traj.deformables[0].points[..., 0] = np.where(x > TABLE_SIZE_M / 2 - 0.01, 0.9, x)
    assert metrics.observe(traj, protocol.PROBES["drop"])["ground_penetration_after_settle_mm"] == (
        pytest.approx(0.0, abs=1e-6)
    )
    traj.deformables[0].points[..., 0] = x
    # The same strip sunk 20 mm on the table is.
    traj.deformables[0].points[..., 2] = np.where(x > TABLE_SIZE_M / 2 - 0.01, hang_z, -0.02)
    assert metrics.observe(traj, protocol.PROBES["drop"])["ground_penetration_after_settle_mm"] == (
        pytest.approx(20.0, abs=0.5)
    )


def test_a_deformable_runaway_is_judged_on_its_sampled_positions() -> None:
    # A tulle node spiking to 89 m/s within substeps while no sample moves: no runaway.
    traj = _drop_trajectory()
    traj.body_names, traj.body_point_local = [], traj.body_point_local[:0]
    traj.body_point_index = traj.body_point_index[:0]
    traj.body_pos, traj.body_quat_xyzw = traj.body_pos[:, :0], traj.body_quat_xyzw[:, :0]
    traj.body_lin_vel, traj.body_mass_kg = traj.body_lin_vel[:, :0], traj.body_mass_kg[:0]
    cloth = np.repeat(np.eye(4, 3)[None] * 0.1, len(traj.time_s), 0)
    traj.deformables = [
        DeformableTrack("/Asset/Links/tulle", cloth, triangles=np.array([[0, 1, 2]]))
    ]
    traj.step_max_speed_m_s = np.full(len(traj.time_s), 89.0)
    assert metrics.observe(traj, protocol.PROBES["drop"])["runaway"] is False
    # The cloth flying off at 100 m/s between samples is.
    traj.deformables[0].points[traj.time_s >= 1.0, :, 0] += 100.0 * (
        traj.time_s[traj.time_s >= 1.0, None] - 1.0
    )
    assert metrics.observe(traj, protocol.PROBES["drop"])["runaway"] is True


def test_hold_surface_strain_reads_surfaces_from_the_settle() -> None:
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    square = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.0]])
    pulled = square * [1.5, 1, 1]  # stretched half again along x after the settle
    cloth = DeformableTrack(
        "/Asset/Links/cloth", np.stack([square * 2, square, pulled]), triangles=tris
    )
    traj = Trajectory(time_s=np.array([0.0, 1.0, 2.0]), deformables=[cloth])
    assert metrics.hold_surface_strain(traj, 1) == pytest.approx(0.5)
    # A volume is left out.
    tets = np.array([[0, 1, 2, 3]])
    traj.deformables = [DeformableTrack("/Asset/Links/v", cloth.points, tets, tris)]
    assert metrics.hold_surface_strain(traj, 1) is None


def test_a_daily_action_judges_sinking_after_the_settle() -> None:
    # A cord end that dips into the table for one sample while the asset settles.
    traj = _drop_trajectory()
    early = traj.time_s < 0.5
    traj.body_pos[early, 0, 2] = -0.04
    obs = metrics.observe(traj, protocol.PROBES["pull"])
    assert obs["ground_penetration_max_mm"] > 5.0
    assert obs["ground_penetration_after_settle_mm"] == pytest.approx(0.0, abs=1e-6)


def test_a_part_pattern_takes_both_rigid_and_deformable_members() -> None:
    traj = _drop_trajectory()
    traj.body_names = ["/Asset/Links/sole"]
    upper = np.repeat(np.eye(4, 3)[None], len(traj.time_s), 0)
    traj.deformables = [
        DeformableTrack("/Asset/Links/upper", upper, tetrahedra=np.array([[0, 1, 2, 3]]))
    ]
    assert metrics.part_points(traj, "/Asset/Links/*").shape[1] == 8 + 4


def test_trajectory_roundtrip_and_validation(tmp_path: Path) -> None:
    traj = _drop_trajectory()
    traj.deformables = [
        DeformableTrack(
            "blob",
            np.repeat(np.eye(4, 3)[None], len(traj.time_s), 0),
            tetrahedra=np.array([[0, 1, 2, 3]]),
        )
    ]
    path = tmp_path / "traj.npz"
    traj.save(path)
    loaded = Trajectory.load(path)
    assert loaded.body_names == traj.body_names
    assert np.array_equal(loaded.deformables[0].tetrahedra, [[0, 1, 2, 3]])
    assert math.isnan(loaded.deformables[0].mass_kg)
    traj.body_lin_vel = traj.body_lin_vel[:-1]
    with pytest.raises(ValueError, match="body_lin_vel"):
        traj.save(path)


def test_deformable_tracks_are_stored_as_float32_only_when_that_is_exact(tmp_path: Path) -> None:
    traj = _drop_trajectory()
    t = len(traj.time_s)
    exact = np.random.default_rng(0).random((t, 5, 3)).astype(np.float32).astype(float)
    inexact = exact + 1e-12
    traj.deformables = [
        DeformableTrack("a", exact, triangles=np.array([[0, 1, 2]]), collision_points=exact),
        DeformableTrack("b", inexact, triangles=np.array([[0, 1, 2]])),
    ]
    path = tmp_path / "traj.npz"
    traj.save(path)
    with np.load(path) as z:
        assert z["deformable_0_points"].dtype == np.float32
        assert z["deformable_1_points"].dtype == np.float64
        # A collision track equal to the simulation nodes is not stored twice.
        assert "deformable_0_collision_points" not in z
    for pack in (False, True):
        traj.save(path, pack=pack)
        loaded = Trajectory.load(path)
        for before, after in zip(traj.deformables, loaded.deformables, strict=True):
            assert after.points.dtype == np.float64 and np.array_equal(after.points, before.points)
            assert np.array_equal(after.surface_points, before.surface_points)
    with np.load(path) as z:
        assert "deformable_0_points_packed" in z and "deformable_1_points" in z


def test_deformable_volume_inversion_and_rigid_motion() -> None:
    rest = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    angle = 0.7
    rot = np.array(
        [[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]]
    )
    moved = rest @ rot.T + [0.3, 0, 0]
    flipped = rest.copy()
    flipped[3, 2] = -1.0
    traj = Trajectory(time_s=np.array([0.0, 0.5, 1.0]))
    traj.deformables = [
        DeformableTrack(
            "rigidly_moved", np.stack([rest, rest, moved]), tetrahedra=np.array([[0, 1, 2, 3]])
        ),
        DeformableTrack(
            "inverted", np.stack([rest, rest, flipped]), tetrahedra=np.array([[0, 1, 2, 3]])
        ),
    ]
    first, second = metrics.deformable_observations(traj)
    assert first["shape_change_rms_mm"] == pytest.approx(0.0, abs=1e-9)
    assert first["volume_ratio_final"] == pytest.approx(1.0)
    assert second["inverted_final"] == 1
    assert second["volume_ratio_final"] == pytest.approx(-1.0)


def test_joint_separation_uses_body_frames() -> None:
    t = np.array([0.0, 1.0])
    quarter = [0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)]
    traj = Trajectory(
        time_s=t,
        body_names=["a", "b"],
        body_mass_kg=np.ones(2),
        body_pos=np.array([[[0, 0, 0], [0.2, 0, 0]], [[0, 0, 0], [0.0, 0.2, 0]]], dtype=float),
        body_quat_xyzw=np.array(
            [[[0, 0, 0, 1], [0, 0, 0, 1]], [[0, 0, 0, 1], quarter]], dtype=float
        ),
        body_lin_vel=np.zeros((2, 2, 3)),
        joint_names=["hinge"],
        joint_body_index=np.array([[0, 1]]),
        # Anchors at +0.1 x on a and -0.1 x on b meet at t=0. At t=1 b has moved and turned
        # 90 degrees about z, so its anchor sits at (0, 0.1, 0) while a's stays at (0.1, 0, 0).
        joint_local_pos=np.array([[[0.1, 0, 0], [-0.1, 0, 0]]]),
    )
    sep = metrics.joint_separation_m(traj)
    assert sep[0, 0] == pytest.approx(0.0, abs=1e-12)
    assert sep[1, 0] == pytest.approx(math.hypot(0.1, 0.1))


def test_part_displacement_follows_the_heaviest_body_frame() -> None:
    t = np.array([0.0, 1.0])
    half = [0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)]
    traj = Trajectory(
        time_s=t,
        body_names=["box", "rack"],
        body_mass_kg=np.array([2.0, 0.1]),
        # The box turns 90 degrees and the rack turns with it: no relative motion. Then a
        # second case drops the rack 0.1 m inside an unmoving box.
        body_pos=np.array([[[0, 0, 0], [0.1, 0, 0]], [[0, 0, 0], [0.0, 0.1, 0]]], dtype=float),
        body_quat_xyzw=np.array([[[0, 0, 0, 1], [0, 0, 0, 1]], [half, half]], dtype=float),
        body_lin_vel=np.zeros((2, 2, 3)),
    )
    moved, ref = metrics.part_displacement_m(traj)
    assert ref == 0
    assert moved[-1, 1] == pytest.approx(0.0, abs=1e-12)
    traj.body_pos[1, 1] = [0.1, 0.0, -0.1]
    traj.body_quat_xyzw[1] = [[0, 0, 0, 1], [0, 0, 0, 1]]
    obs = metrics.observe(traj, protocol.PROBES["drop"])
    assert obs["part_displacement_max_mm"] == pytest.approx(100.0)
    assert obs["part_displacement_worst"] == "rack"


def test_lift_observations_follow_the_grip() -> None:
    """A 1 kg cube hanging 5 cm below a grip that waits out the settle, rises 0.1 m in 1 s and
    then holds."""
    probe = protocol.PROBES["pick"]
    t = np.arange(0, probe.duration_s + 1e-9, 1 / 30)
    grip_z = 0.15 + np.minimum(np.maximum(t - probe.params["settle_s"], 0) * 0.1, 0.1)
    pos = np.stack([np.zeros_like(t), np.zeros_like(t), grip_z - 0.1], -1)[:, None]
    corners = np.array(
        [[x, y, z] for x in (-0.05, 0.05) for y in (-0.05, 0.05) for z in (-0.05, 0.05)]
    )
    traj = Trajectory(
        time_s=t,
        body_names=["cube"],
        body_mass_kg=np.ones(1),
        body_pos=pos,
        body_quat_xyzw=np.tile([0.0, 0, 0, 1], (len(t), 1, 1)),
        body_lin_vel=np.zeros((len(t), 1, 3)),
        body_point_local=corners,
        body_point_index=np.zeros(8, dtype=int),
        grip_pos=np.stack([np.zeros_like(t), np.zeros_like(t), grip_z], -1),
    )
    obs = metrics.observe(traj, probe)
    assert obs["com_lift_to_grip_lift"] == pytest.approx(1.0)
    assert obs["compact_mass_share"] == pytest.approx(1.0)
    assert obs["hang_below_grip_initial_mm"] == pytest.approx(150.0)
    assert obs["hang_growth_mm"] == pytest.approx(0.0, abs=1e-9)
    assert obs["hold_com_swing_mm"] == pytest.approx(0.0, abs=1e-9)


def _joint_traj() -> Trajectory:
    """Joint 0 swept 0 -> 1 -> -1 -> 0 rad (limits +-0.9), overshooting to 0.95; joint 1 a
    declared mimic follower that stays at 0."""
    t = np.linspace(0, 5, 51)
    target = np.interp(t, [0, 0.5, 1.5, 1.75, 3.75, 4.0, 5.0], [0, 0, 1, 1, -1, -1, 0])
    q0 = np.clip(target, -0.9, 0.95)
    return Trajectory(
        time_s=t,
        dof_names=["/Asset/Joints/lid", "/Asset/Joints/flap"],
        dof_kind=["rotation", "rotation"],
        dof_limits=np.array([[-0.9, 0.9], [-1.0, 1.0]]),
        dof_pos=np.stack([q0, np.zeros_like(t)], 1),
        dof_target=np.stack([target, np.zeros_like(t)], 1),
    )


def test_joint_sweep_reports_overshoot_reach_and_mimic() -> None:
    inventory = {
        "joints": [
            {
                "path": "/Asset/Joints/flap",
                "mimic": {"leader": "lid", "multiplier": 1.0, "offset": 0.0, "source": "meta"},
            }
        ]
    }
    obs = metrics.observe(_joint_traj(), protocol.PROBES["joint_sweep"], inventory)
    (item,) = obs["joint_sweep"]
    assert item["dof"] == "/Asset/Joints/lid"
    assert item["overshoot"] == pytest.approx(math.degrees(0.05))
    assert item["reach_down"] == pytest.approx(0.9)
    # The follower never moved while its leader swept about 1.85 rad.
    assert obs["mimic_error_max"] == pytest.approx(math.degrees(0.95))


def test_joint_hold_reports_drift() -> None:
    traj = _joint_traj()
    traj.dof_target = np.zeros((0, 0))
    obs = metrics.observe(traj, protocol.PROBES["gravity_hold"])
    assert obs["joint_drift_worst_rotation"] == "/Asset/Joints/lid"
    assert obs["joint_drift_max_deg"] == pytest.approx(math.degrees(0.95))


def test_inventory_reads_usdcraft_mimic_metadata(tmp_path: Path) -> None:
    usd = tmp_path / "asset.usda"
    _write_asset(usd)
    stage = Usd.Stage.Open(str(usd))
    stage.GetPrimAtPath("/Asset/Joints/hinge").SetCustomDataByKey(
        "usdcraft:mimic", {"joint": "lever", "multiplier": -2.0, "offset": 0.1}
    )
    stage.GetRootLayer().Save()
    hinge = next(j for j in inventory.classify(usd).joints if j.path.endswith("hinge"))
    assert hinge.mimic is not None
    assert hinge.mimic["leader"] == "lever" and hinge.mimic["multiplier"] == -2.0


def test_lift_observations_survive_a_run_that_ends_during_the_settle() -> None:
    traj = _drop_trajectory()
    keep = traj.time_s < 0.05
    traj.time_s = traj.time_s[keep]
    for name in ("body_pos", "body_quat_xyzw", "body_lin_vel"):
        setattr(traj, name, getattr(traj, name)[keep])
    traj.grip_pos = traj.body_pos[:, 0].copy()
    traj.step_time_s, traj.step_max_speed_m_s = np.zeros(0), np.zeros(0)
    obs = metrics.observe(traj, protocol.PROBES["pick"])
    assert obs["lift_observations"].startswith("unavailable")


def _stage(path: Path) -> Usd.Stage:
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Asset").GetPrim())
    return stage


def test_a_deformable_is_set_down_by_its_collision_surface(tmp_path: Path) -> None:
    # The cloth's nodes sit 2 cm up; with a 3 cm rest offset its underside is 1 cm below the
    # base cube, so that is the asset's lowest point (a padded belt under its steel buckle).
    usd = tmp_path / "asset.usda"
    _write_asset(usd)
    stage = Usd.Stage.Open(str(usd))
    cloth = stage.GetPrimAtPath("/Asset/Links/cloth")
    cloth.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.03)
    stage.Save()
    assert inventory.classify(usd).lowest_point_z_m == pytest.approx(-0.01)


def test_body_points_drop_the_scale_the_engine_bakes_into_colliders(tmp_path: Path) -> None:
    # A converted asset scaled to meters on its root: the 10 unit cube is 10 cm.
    stage = _stage(tmp_path / "scaled.usda")
    UsdGeom.Xform(stage.GetPrimAtPath("/Asset")).AddScaleOp().Set(Gf.Vec3f(0.01, 0.01, 0.01))
    body = UsdGeom.Xform.Define(stage, "/Asset/body")
    body.AddTranslateOp().Set(Gf.Vec3d(0, 0, 50))
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    cube = UsdGeom.Cube.Define(stage, "/Asset/body/collider")
    cube.GetSizeAttr().Set(10.0)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    stage.Save()
    inv = inventory.classify(tmp_path / "scaled.usda")
    points = inventory.body_points(Usd.Stage.Open(str(tmp_path / "scaled.usda")), inv)
    local = points["/Asset/body"]
    assert np.allclose(local.min(0), -0.05, atol=1e-6) and np.allclose(local.max(0), 0.05)
    assert inv.lowest_point_z_m == pytest.approx(0.45)


def test_articulation_root_on_an_ancestor_xform_roots_its_bodies(tmp_path: Path) -> None:
    stage = _stage(tmp_path / "root.usda")
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath("/Asset"))
    _body(stage, "/Asset/base", 0.05)
    _body(stage, "/Asset/lid", 0.15)
    hinge = UsdPhysics.RevoluteJoint.Define(stage, "/Asset/hinge")
    hinge.CreateBody0Rel().SetTargets(["/Asset/base"])
    hinge.CreateBody1Rel().SetTargets(["/Asset/lid"])
    stage.Save()
    inv = inventory.classify(tmp_path / "root.usda")
    assert inv.free_bodies == []
    assert protocol.ARTICULATED in inv.types


def test_closed_rod_is_a_path_without_its_loop_joint(tmp_path: Path) -> None:
    stage = _stage(tmp_path / "loop.usda")
    for i in range(5):
        _body(stage, f"/Asset/seg{i}", 0.05 * i, collider="Capsule")
    for i in range(5):
        joint = UsdPhysics.Joint.Define(stage, f"/Asset/bend{i}")
        joint.CreateBody0Rel().SetTargets([f"/Asset/seg{i}"])
        joint.CreateBody1Rel().SetTargets([f"/Asset/seg{(i + 1) % 5}"])
        _apply_raw(joint.GetPrim(), "PhysicsDriveAPI:rotY")
        if i == 4:  # the loop-closing joint, outside the articulation
            joint.CreateExcludeFromArticulationAttr().Set(True)
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath("/Asset/seg0"))
    stage.Save()
    inv = inventory.classify(tmp_path / "loop.usda")
    assert len(inv.rod_chains) == 1 and len(inv.rod_ends) == 1
    assert inv.rod_ends[0] == ["/Asset/seg0", "/Asset/seg4"]
    assert protocol.ARTICULATED not in inv.types


def test_omni_attachment_ends_resolve_to_their_bodies(tmp_path: Path) -> None:
    stage = _stage(tmp_path / "attach.usda")
    _body(stage, "/Asset/ring", 0.05)
    soft = UsdGeom.Mesh.Define(stage, "/Asset/plush")
    _apply_raw(soft.GetPrim(), "OmniPhysicsDeformableBodyAPI")
    attachment = stage.DefinePrim("/Asset/attach", "OmniPhysicsVtxXformAttachment")
    attachment.CreateRelationship("omniphysics:src0").SetTargets(["/Asset/plush"])
    attachment.CreateRelationship("omniphysics:src1").SetTargets(["/Asset/ring/collider"])
    stage.Save()
    inv = inventory.classify(tmp_path / "attach.usda")
    assert inv.attachment_pairs == [["/Asset/plush", "/Asset/ring"]]
    assert protocol.ATTACHMENT in inv.types


def test_physx_mimic_offset_follows_the_constraint_sign(tmp_path: Path) -> None:
    stage = _stage(tmp_path / "mimic.usda")
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/Asset/follower").GetPrim()
    _apply_raw(joint, "PhysxMimicJointAPI:rotZ")
    joint.CreateRelationship("physxMimicJoint:rotZ:referenceJoint").SetTargets(["/Asset/leader"])
    joint.CreateAttribute("physxMimicJoint:rotZ:gearing", Sdf.ValueTypeNames.Float).Set(-2.0)
    joint.CreateAttribute("physxMimicJoint:rotZ:offset", Sdf.ValueTypeNames.Float).Set(0.5)
    stage.Save()
    mimic = inventory.classify(tmp_path / "mimic.usda").joints[0].mimic
    # q + gearing * q_ref + offset = 0  ->  q = 2 * q_ref - 0.5
    assert mimic is not None
    assert (mimic["multiplier"], mimic["offset"]) == (2.0, -0.5)


def test_launcher_helpers(tmp_path: Path) -> None:
    from usdcraft.simulation.eval import run

    assert run._override_value("8") == 8 and isinstance(run._override_value("8"), int)
    assert run._override_value("[0, 0.1, 0.15]") == [0, 0.1, 0.15]
    assert run._override_value("kinematic") == "kinematic"
    assert run._asset_name(Path("/x/mug/build/isaac/model.usdc")) == "mug"
    assert run._asset_name(Path("/x/rec_1/isaac/model.usdc")) == "rec_1"
    assert protocol.finite({"a": [1.0, math.nan], "b": math.inf}) == {"a": [1.0, None], "b": None}


def test_perturbation_is_fixed_per_repeat() -> None:
    assert protocol.perturbation(0) == {"repeat": 0, "yaw_deg": 0.0, "grip_shift_m": [0.0] * 3}
    first, second = protocol.perturbation(1), protocol.perturbation(2)
    assert first == protocol.perturbation(1)
    assert (first["yaw_deg"], second["yaw_deg"]) == (15.0, -15.0)
    for p in (first, second):
        assert 0 < math.dist(p["grip_shift_m"], (0, 0, 0)) <= protocol.PERTURB_GRIP_M


def test_only_a_run_with_a_problem_keeps_its_trajectory(tmp_path: Path) -> None:
    from usdcraft.simulation.eval import run

    clean = {
        "status": "completed",
        "probe": {"id": "drop"},
        "observations": {"runaway": False, "last_second_com_drift_mm_s": 0.1},
        "response": {"matched": True},
    }
    assert run.run_problem(clean) is None and run.run_flag(clean) is None
    assert run.run_problem({**clean, "response": None}) is None
    assert run.run_problem({**clean, "status": "failed"}) == "R0 status failed"
    diverged = {**clean, "status": "failed", "failure": {"step": 42, "reason": "non-finite state"}}
    assert run.run_problem(diverged) == "R5 runaway: non-finite state"
    assert run.run_problem({**clean, "observations": None}) == "R0 no observations"
    assert run.run_problem({**clean, "observations": {"runaway": True}}) == "R5 runaway"

    # R1-R4: a run without a hand's response fails when a closed joint or an
    # attachment parts by over 5 mm, a held or swept joint passes its limit, the cloth passes
    # into the drape sphere, or a drop or drape sinks into the table.
    def no_hand(probe: str, **obs: object) -> dict:
        return {
            **clean,
            "probe": {"id": probe},
            "response": None,
            "observations": {**clean["observations"], **obs},
        }

    opened = no_hand("drop", joint_opening_max_mm=6.0, joint_opening_worst="/A/Joints/hinge")
    assert run.run_problem(opened) == "R1 parts apart: hinge"
    assert run.run_problem(no_hand("drop", joint_opening_max_mm=4.0)) is None
    assert run.run_problem(no_hand("rod_root_hold", attachment_separation_max_mm=7.0)) == (
        "R1 parts apart: attachment"
    )
    past = no_hand("joint_sweep", sweep_overshoot_max_deg=3.0)
    assert run.run_problem(past) == "R3 past joint limit: 3.0 deg"
    assert run.run_problem(no_hand("gravity_hold", hold_overshoot_max_mm=1.0)) is None
    assert run.run_problem(no_hand("drop", sweep_overshoot_max_deg=3.0)) is None
    sphere = {"fixture_penetration_share_max": 0.02, "fixture_penetration_worst": "sphere"}
    assert run.run_problem(no_hand("cloth_drape", **sphere)) == "R2 penetration: sphere"
    dipped = no_hand("cloth_drape", fixture_penetration_share_max=0.005)
    assert run.run_problem(dipped) is None and run.run_flag(dipped) == "R2 penetration: fixture"
    sunk = no_hand("cloth_drape", ground_penetration_after_settle_mm=6.0)
    assert run.run_problem(sunk) == "R4 sinking"
    # R20: a joint the Author declared to hold drifts under gravity; an undeclared or free one
    # (a wheel) may turn.
    sagged = no_hand(
        "gravity_hold", declared_hold_drift_max_deg=5.0, declared_hold_drift_worst_deg="/A/lid"
    )
    assert run.run_problem(sagged) == "R20 declared hold drifts: lid 5.0 deg"
    assert run.run_problem(no_hand("gravity_hold", declared_hold_drift_max_deg=1.0)) is None
    assert run.run_problem(no_hand("gravity_hold", joint_drift_max_deg=200.0)) is None
    # A failed response is reported under the rule of its first failed check, stability first.
    checks = {"reaches_travel": False, "connections_hold": False, "base_stays": True}
    failed = {**clean, "response": {"matched": False, "checks": checks}}
    assert run.run_problem(failed) == "R1 connections_hold"
    only_action = {**clean, "response": {"matched": False, "checks": {"reaches_travel": False}}}
    assert run.run_problem(only_action) == "R12 reaches_travel"
    # A check that could not be measured, with nothing failed, is neither a failure nor a pass.
    missing = {"matched": None, "checks": {"turned": None, "no_runaway": True}}
    unmeasured = {**clean, "response": missing}
    assert run.run_problem(unmeasured) is None and run.run_flag(unmeasured) is None
    assert run.run_unmeasured(unmeasured) == "R0 not measured: turned"
    mixed = {"matched": False, "checks": {"turned": None, "no_runaway": False}}
    assert run.run_problem({**clean, "response": mixed}) == "R8 no_runaway"
    assert run.run_unmeasured({**clean, "response": mixed}) is None
    # Tipping over is flagged for a look; failing to come to rest is a problem.
    tipped = {**clean, "observations": {**clean["observations"], "handling_over_cap": True}}
    assert run.run_problem(tipped) is None and run.run_flag(tipped) == "R8 handling speed"
    rolling = {
        **tipped,
        "observations": {**tipped["observations"], "last_second_com_drift_mm_s": 12},
    }
    assert run.run_problem(rolling) == "R6 not at rest" and run.run_flag(rolling) is None
    assert run.run_problem({**rolling, "probe": {"id": "pick"}}) is None

    def observed(probe: str, **obs: object) -> dict:
        return {**clean, "probe": {"id": probe}, "observations": {**clean["observations"], **obs}}

    # Sunk 6 mm after the settle fails a drop run; a lift is not judged on it.
    assert run.run_problem(observed("drop", ground_penetration_after_settle_mm=6.0)) == "R4 sinking"
    assert run.run_problem(observed("pick", ground_penetration_after_settle_mm=6.0)) is None
    # A surface stretched or a volume crushed by more than 20 % fails any run.
    stretched = [{"area_ratio_final": 1.25}, {"volume_ratio_final": 1.0}]
    assert run.run_problem(observed("pick", deformables=stretched)) == "R7 shape change"
    crushed = [{"volume_ratio_final": 0.75}]
    assert run.run_problem(observed("drop", deformables=crushed)) == "R7 shape change"
    assert run.run_problem(observed("pick", deformables=[{"area_ratio_final": 1.1}])) is None
    # A closed shell that keeps its area but loses over half of what it encloses has collapsed;
    # one that slumped like a bag set down is flagged.
    flat = [{"area_ratio_final": 1.0, "enclosed_volume_ratio_final": 0.4}]
    assert run.run_problem(observed("drop", deformables=flat)) == "R7 collapse"
    slumped = observed("drop", deformables=[{"enclosed_volume_ratio_final": 0.67}])
    assert run.run_problem(slumped) is None and run.run_flag(slumped) == "R7 slumped"
    # One that encloses more at its area has opened, not stretched (a shower bag hung, 1.285).
    opened = [{"area_ratio_final": 1.002, "enclosed_volume_ratio_final": 1.3}]
    assert run.run_problem(observed("hang", deformables=opened)) is None
    stretched = [{"area_ratio_final": 1.25, "enclosed_volume_ratio_final": 1.6}]
    assert run.run_problem(observed("drop", deformables=stretched)) == "R7 shape change"
    # A pouf (compact) that stays on the table while its cloth handle stretches up has not been
    # lifted; a towel held by a corner, a mounted asset or the separate piece held is not.
    pouf = {"compact_mass_share": 0.99, "com_lift_to_grip_lift": 0.014}
    assert run.run_problem(observed("pick", **pouf)) == "R10 not lifted"
    assert run.run_problem(observed("drop", **pouf)) is None
    assert run.run_problem(observed("pick", **{**pouf, "com_lift_to_grip_lift": 0.1})) is None
    assert run.run_problem(observed("pick", **{**pouf, "compact_mass_share": 0.1})) is None
    assert run.run_problem(observed("pick", **{**pouf, "mounts": 1})) is None
    held = {"held_piece_lift_to_grip_lift": 0.8}
    assert run.run_problem(observed("pick", **pouf, **held)) is None
    assert run.run_problem(observed("pick", com_lift_to_grip_lift=0.01)) is None
    # Held by a page corner, a book that stays on the table is flagged, not failed.
    page = {**observed("pick", **pouf), "grip": {"function": "grip"}}
    assert run.run_problem(page) is None and run.run_flag(page) == "R10 not lifted"
    handle = {**page, "grip": {"function": "handle"}}
    assert run.run_problem(handle) == "R10 not lifted" and run.run_flag(handle) is None
    # A strap held slack (top followed the grip, area at rest) is flagged; one drawn taut fails.
    strap = {"kind": "deformable", "part": "/Asset/Links/strap", "function": "handle"}

    def held_strap(area: float, top: float = 1.0) -> dict:
        lift = observed(
            "pick",
            **pouf,
            highest_point_lift_to_grip_lift=top,
            deformables=[{"name": "/Asset/Links/strap", "area_ratio_final": area}],
        )
        return {**lift, "grip": strap}

    assert run.run_problem(held_strap(1.005)) is None
    assert run.run_flag(held_strap(1.005)) == "R10 not lifted"
    assert run.run_problem(held_strap(1.06)) == "R10 not lifted"
    assert run.run_problem(held_strap(1.005, top=0.3)) == "R10 not lifted"
    # Held by a carry handle, a pouf that rose only part of the way is flagged; by a page corner,
    # or once it rose over 35 % of the grip's rise, it is not.
    weak = {
        **observed("pick", **{**pouf, "com_lift_to_grip_lift": 0.2}),
        "grip": {"function": "handle"},
    }
    assert run.run_problem(weak) is None and run.run_flag(weak) == "R10 weak lift"
    assert run.run_flag({**weak, "grip": {"function": "grip"}}) is None
    carried = {**weak, "observations": {**weak["observations"], "com_lift_to_grip_lift": 0.45}}
    assert run.run_flag(carried) is None
    # Something still moving in the hold is flagged.
    # The centre of mass swinging in the hold is flagged; a jittering cloth node is not.
    assert run.run_flag(observed("pick", hold_com_swing_mm=22.0)) == "R10 moving in hold"
    assert run.run_flag(observed("pick", hold_com_swing_mm=2.0, hold_max_speed_m_s=2.8)) is None
    # A squeeze past the press's range is flagged, not failed.
    weak = {**observed("squeeze"), "response": {"matched": False, "range_insufficient": True}}
    assert run.run_problem(weak) is None and run.run_flag(weak) == "R11 range insufficient"
    # A held surface pulled apart is flagged.
    assert run.run_flag(observed("pick", hold_surface_strain_p99=0.41)) == "R10 stretched in hold"
    assert run.run_flag(observed("pick", hold_surface_strain_p99=0.04)) is None

    # Set down with its lowest point off the table, any run is flagged, failed or not.
    off = {**clean, "placement": {"lowest_point_off_table": True}}
    assert run.run_problem(off) is None and run.run_flag(off) == "R9 off table"
    assert run.run_flag({**off, "status": "failed"}) == "R9 off table"
    assert run.run_flag({**tipped, "placement": {"lowest_point_off_table": False}}) == (
        "R8 handling speed"
    )

    (tmp_path / "traj.npz").write_bytes(b"x")
    record = run._drop_trajectory(tmp_path, clean)
    assert not (tmp_path / "traj.npz").exists()
    assert record["trajectory_dropped"] is True
    assert '"trajectory_dropped": true' in (tmp_path / "run.json").read_text()


def test_auto_grip_target_carries_the_asset_by_a_root_part(tmp_path: Path) -> None:
    import json

    from usdcraft.simulation.eval import run

    stage = Usd.Stage.CreateNew(str(tmp_path / "a.usda"))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    asset = UsdGeom.Xform.Define(stage, "/Asset").GetPrim()
    stage.SetDefaultPrim(asset)
    for name in ("body", "door", "tray"):
        UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, f"/Asset/Links/{name}").GetPrim())
    hinge = UsdPhysics.RevoluteJoint.Define(stage, "/Asset/Joints/hinge")
    hinge.CreateBody0Rel().SetTargets(["/Asset/Links/body"])
    hinge.CreateBody1Rel().SetTargets(["/Asset/Links/door"])

    def feature(name: str, function: str, part: str, **extra: object) -> dict:
        return {"name": name, "function": function, "graspable": True, "avoid_reason": None,
                "part_prim": f"/Asset/Links/{part}", **extra}  # fmt: skip

    features = [
        feature("door_handle", "handle", "door"),
        feature("shell", "body", "body"),
        feature("lip", "rim", "tray", avoid_reason="sharp"),
        feature("tray_handle", "handle", "tray", graspable=False),
        feature("tray_rim", "rim", "tray"),
    ]
    asset.SetCustomDataByKey("usdcraft", {"features": json.dumps(features)})
    stage.Save()
    inv = inventory.classify(tmp_path / "a.usda")
    # The door handle moves on a hinge; avoided and ungraspable features do not count.
    assert run.auto_grip_target(stage, inv) == {
        "target": "Links/tray", "feature": "tray_rim", "function": "rim"
    }  # fmt: skip
    asset.SetCustomDataByKey("usdcraft", {})
    assert run.auto_grip_target(stage, inv)["target"] == "Links/body"


def test_auto_grip_target_takes_a_deformable_at_its_feature(tmp_path: Path) -> None:
    import json

    from usdcraft.simulation.eval import run

    usd = tmp_path / "asset.usda"
    _write_asset(usd)
    stage = Usd.Stage.Open(str(usd))
    asset = stage.GetPrimAtPath("/Asset")

    def feature(name: str, function: str, part: str, center: list[float]) -> dict:
        return {"name": name, "function": function, "graspable": True, "avoid_reason": None,
                "part_prim": f"/Asset/Links/{part}", "regions": [{"center": center}]}  # fmt: skip

    # A grip on the cloth outranks the body of a rigid root; the grip takes its nearest node.
    features = [feature("shell", "body", "base", [0, 0, 0]), feature("hem", "grip", "cloth",
                [0.09, 0.01, 0.02])]  # fmt: skip
    asset.SetCustomDataByKey("usdcraft", {"features": json.dumps(features)})
    inv = inventory.classify(usd)
    auto = run.auto_grip_target(stage, inv)
    assert auto == {
        "target": "Links/cloth:point:0.0900,0.0100,0.0200", "feature": "hem", "function": "grip"
    }  # fmt: skip
    grip = run.grip_spec(stage, inv, auto["target"], [0.0, 0.0, 0.5])
    assert grip["kind"] == "deformable" and grip["center_m"] == pytest.approx([0.1, 0, 0.52])
    # A body feature on the cloth ranks with the rigid one; the rigid root comes first.
    features[1]["function"] = "body"
    asset.SetCustomDataByKey("usdcraft", {"features": json.dumps(features)})
    assert run.auto_grip_target(stage, inv)["target"] == "Links/base"
    # Unless the rigid root is hardware, small against the cloth (a zipper pull on a coat).
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run, "HARDWARE_SIZE_RATIO", 100.0)
        assert run.auto_grip_target(stage, inv)["target"].startswith("Links/cloth:point:")
    # A cloth feature without a region is taken at the cloth's top.
    features[1] |= {"function": "handle", "regions": []}
    asset.SetCustomDataByKey("usdcraft", {"features": json.dumps(features)})
    assert run.auto_grip_target(stage, inv)["target"] == "Links/cloth:top"


def test_a_declared_mount_hangs_the_asset_clear_of_the_table(tmp_path: Path) -> None:
    import json

    from usdcraft.simulation.eval import run

    usd = tmp_path / "asset.usda"
    _write_asset(usd)
    stage = Usd.Stage.Open(str(usd))
    mounts = [{"part": "base", "part_prim": "/Asset/Links/base", "reason": "wall bracket"}]
    stage.GetPrimAtPath("/Asset").SetCustomDataByKey("usdcraft:mounts", json.dumps(mounts))
    stage.Save()
    inv = inventory.classify(usd)
    assert inv.mounts == ["/Asset/Links/base"]
    lowest = inv.lowest_point_z_m or 0.0
    assert run.placement_z(inv, protocol.PROBES["pick"]) == pytest.approx(
        run.MOUNT_CLEARANCE_M - lowest
    )
    # A drop hangs it on its mounts too: an installed asset is not dropped.
    assert run.placement_z(inv, protocol.PROBES["drop"]) == pytest.approx(
        run.MOUNT_CLEARANCE_M - lowest
    )
    # The hand takes a root body the scene does not hold, and with every root a mount, the lid.
    assert run.auto_grip_target(stage, inv)["target"] == "Links/loose"
    inv.mounts.append("/Asset/Links/loose")
    assert run.auto_grip_target(stage, inv)["target"] == "Links/lid"


def test_auto_grip_takes_a_ball_or_inflated_body_at_its_top(tmp_path: Path) -> None:
    import json

    import trimesh

    from usdcraft.simulation.eval import run

    # A 40 cm ball as a dynamic volume resting on z = 0.
    path = tmp_path / "ball.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Asset").GetPrim())
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=0.2)
    ball = UsdGeom.Mesh.Define(stage, "/Asset/Links/ball")
    ball.GetPointsAttr().Set([Gf.Vec3f(*p) for p in (sphere.vertices + (0, 0, 0.2)).tolist()])
    ball.GetFaceVertexCountsAttr().Set([3] * len(sphere.faces))
    ball.GetFaceVertexIndicesAttr().Set(sphere.faces.ravel().tolist())
    _apply_raw(ball.GetPrim(), "OmniPhysicsDeformableBodyAPI", "OmniPhysicsVolumeDeformableSimAPI")
    stage.Save()
    inv = inventory.classify(path)

    def target(function: str, center: list[float], inflation: dict | None) -> str:
        feature = {"name": "f", "function": function, "graspable": True, "avoid_reason": None,
                   "part_prim": "/Asset/Links/ball", "regions": [{"center": center}]}  # fmt: skip
        props = {"inflation": inflation} if inflation else {}
        flexibles = [{"name": "ball", "prim": "/Asset/Links/ball", "properties": props}]
        stage.GetDefaultPrim().SetCustomDataByKey(
            "usdcraft", {"features": json.dumps([feature]), "flexibles": json.dumps(flexibles)}
        )
        return run.auto_grip_target(stage, inv)["target"]

    air = {"fill": "air", "gauge_pressure_pa": 1500.0}
    side = [0.0, -0.18, 0.2]
    # An inflated ball held on its side would roll about the grip: it is held on top.
    assert target("grip", side, air) == "Links/ball:top"
    assert target("body", side, air) == "Links/ball:top"
    # A grip already at its top, or a handle, is kept.
    assert target("grip", [0.0, 0.0, 0.39], air).startswith("Links/ball:point:")
    assert target("handle", side, air).startswith("Links/ball:point:")
    # A round volume that is not inflated: its body is taken on top, a declared grip is kept.
    assert target("body", side, None) == "Links/ball:top"
    assert target("grip", side, None).startswith("Links/ball:point:")


def test_auto_grip_target_of_a_soft_only_asset_is_its_largest_deformable(tmp_path: Path) -> None:
    from usdcraft.simulation.eval import run

    stage = Usd.Stage.CreateNew(str(tmp_path / "a.usda"))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Asset").GetPrim())
    for name, size in (("patch", 0.05), ("sheet", 0.4)):
        cloth = UsdGeom.Mesh.Define(stage, f"/Asset/Links/{name}")
        cloth.GetPointsAttr().Set([(0, 0, 0), (size, 0, 0), (0, size, 0)])
        cloth.GetFaceVertexCountsAttr().Set([3])
        cloth.GetFaceVertexIndicesAttr().Set([0, 1, 2])
        _apply_raw(
            cloth.GetPrim(),
            "OmniPhysicsDeformableBodyAPI",
            "OmniPhysicsSurfaceDeformableSimAPI",
            "PhysxSurfaceDeformableBodyAPI",
        )
    stage.Save()
    inv = inventory.classify(tmp_path / "a.usda")
    assert run.auto_grip_target(stage, inv)["target"] == "Links/sheet:center"
    # Nothing joins the two cloths: they are separate pieces.
    assert inv.components == [["/Asset/Links/patch"], ["/Asset/Links/sheet"]]


def test_a_rest_probe_stops_once_every_part_rests_for_the_window() -> None:
    from usdcraft.simulation.eval._worker_common import RestStop, Snapshot

    stop = RestStop(protocol.REST_STOP, np.array([1.0, 3.0]), [float("nan")])

    def snapshot(z: float) -> Snapshot:
        pose = np.zeros((2, 7))
        pose[:, 2] = z
        return Snapshot(pose=pose, vel=np.zeros((2, 6)), nodes=[np.full((4, 3), z)])

    times = np.arange(0, 5.01, 0.1)
    # Falls until 1.5 s, then rests: at rest a full second later, never before 2 s.
    heights = np.maximum(1.0 - times, -0.5)
    stopped = next(t for t, z in zip(times, heights, strict=True) if stop.at_rest(t, snapshot(z)))
    assert stopped == pytest.approx(2.5)
    # A creep of 2 mm/s never counts as rest.
    stop = RestStop(protocol.REST_STOP, np.array([1.0, 3.0]), [2.0])
    assert not any(stop.at_rest(t, snapshot(0.002 * t)) for t in times)
    # A heavy frame at rest does not hide its light mat still bouncing 3 cm.
    stop = RestStop(protocol.REST_STOP, np.array([9.0, 9.0]), [0.05])

    def bouncing(t: float) -> Snapshot:
        mat = np.full((4, 3), 0.03 * np.sin(2 * np.pi * 1.3 * t))
        return Snapshot(pose=np.zeros((2, 7)), vel=np.zeros((2, 6)), nodes=[mat])

    assert not any(stop.at_rest(t, bouncing(t)) for t in times)
    # Nor does a swing back to where it was one window earlier (period = window).
    stop = RestStop(protocol.REST_STOP, np.array([1.0, 3.0]), [1.0])
    assert not any(stop.at_rest(t, snapshot(0.05 * np.sin(2 * np.pi * t))) for t in times)


@pytest.mark.slow
def test_a_worker_stuck_before_kit_starts_is_restarted_once(tmp_path: Path) -> None:
    import sys

    from usdcraft.simulation.eval import run

    # Hangs silently on its first start, as Kit sometimes does, and starts on the second.
    script = tmp_path / "worker.py"
    script.write_text(
        "import pathlib, sys, time\n"
        "flag = pathlib.Path(sys.argv[1])\n"
        "if not flag.exists():\n"
        "    flag.touch()\n"
        "    time.sleep(60)\n"
        f"print({run.KIT_STARTED!r}, file=sys.stderr, flush=True)\n"
        "time.sleep(2.5)\n"
    )
    log = tmp_path / "engine.log"
    command = [sys.executable, str(script), str(tmp_path / "flag")]
    kwargs = {"env": dict(os.environ), "cwd": tmp_path, "timeout": 30.0, "startup_timeout": 1.0}
    assert run._run_engine_watched(command, log, **kwargs) == (0, False)
    assert (tmp_path / "engine_startup_hang.log").read_text() == ""
    assert run.KIT_STARTED in log.read_text()
    # A worker that never starts gives up after the second attempt.
    command = [sys.executable, "-c", "import time; time.sleep(60)"]
    assert run._run_engine_watched(command, log, **kwargs) == (-1, True)
    assert "did not start" in log.read_text()
    # Once started, only the process timeout applies.
    command = [sys.executable, str(script), str(tmp_path / "flag")]
    kwargs |= {"timeout": 1.5}
    assert run._run_engine_watched(command, log, **kwargs) == (-1, True)
    assert "Timed out after 1.5 s" in log.read_text()


def test_a_worker_hung_in_the_crash_reporter_is_killed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from usdcraft.simulation.eval import run

    # Kit crashes after its first input and the process hangs in the crash reporter.
    monkeypatch.setattr(run, "KIT_CRASH_GRACE_S", 1.0)
    lines = [
        f"print({run.KIT_STARTED!r}, flush=True)",
        f"print({run.RUN_DONE!r} + 'a', flush=True)",
        f"print('[Error] [carb.crashreporter-breakpad.plugin] A ' + {run.KIT_CRASHED!r}, flush=True)",
        "time.sleep(60)",
    ]
    command = [sys.executable, "-c", "import time\n" + "\n".join(lines)]
    log = tmp_path / "engine.log"
    kwargs = {"env": dict(os.environ), "cwd": tmp_path, "timeout": 30.0, "startup_timeout": 0.0}
    started = time.monotonic()
    result = run._run_engine_watched(command, log, progress=run.RUN_DONE, **kwargs)
    assert result == (-1, False) and time.monotonic() - started < 15
    assert "Kit crashed" in log.read_text()


def test_a2_sweeps_at_most_its_cap_of_joints_spread_through_the_list() -> None:
    from usdcraft.simulation.eval._physx_joints import sweepable_dofs, swept_dofs

    def joint(i: int, kind: str = "PhysicsRevoluteJoint") -> dict:
        return {"path": f"/J{i}", "type": kind, "body0": "/a", "body1": f"/b{i}"}

    joints = [joint(i) for i in range(30)] + [joint(30, "PhysicsFixedJoint")]
    names = [j["path"] for j in joints]
    spec = {"inventory": {"joints": joints}, "probe": protocol.PROBES["joint_sweep"].to_json()}
    assert protocol.PROBES["joint_sweep"].params["max_swept_joints"] == 12
    assert len(sweepable_dofs(spec, names)) == 30
    swept = swept_dofs(spec, names)
    assert len(swept) == 12 and swept[0] == 0 and swept[-1] == 29 and swept == sorted(set(swept))
    assert swept_dofs({**spec, "inventory": {"joints": joints[:5]}}, names[:5]) == [0, 1, 2, 3, 4]


@pytest.mark.slow
def test_a_shared_worker_times_out_per_finished_input(tmp_path: Path) -> None:
    import sys

    from usdcraft.simulation.eval import run

    def worker(gaps: list[float]) -> list[str]:
        lines = [f"print({run.KIT_STARTED!r}, flush=True)"]
        for gap in gaps:
            lines += [f"time.sleep({gap})", f"print({run.RUN_DONE!r} + 'x', flush=True)"]
        return [sys.executable, "-c", "import time\n" + "\n".join(lines)]

    log = tmp_path / "engine.log"
    kwargs = {
        "env": dict(os.environ),
        "cwd": tmp_path,
        "timeout": 1.5,
        "startup_timeout": 0.0,
        "progress": run.RUN_DONE,
    }
    # 4 s in all, but each input finishes within the timeout.
    assert run._run_engine_watched(worker([1.0, 1.0, 1.0, 1.0]), log, **kwargs) == (0, False)
    assert run._run_engine_watched(worker([1.0, 4.0]), log, **kwargs) == (-1, True)
    assert log.read_text().count(run.RUN_DONE) == 1


def test_a_chain_of_following_hinges_is_a_mechanism_not_a_rod(tmp_path: Path) -> None:
    # Five fan ribs chained rib to rib on driven hinges, every hinge after the first following
    # the first: a rod by its joints alone, but the mimic makes it a mechanism.
    def fan(follow: bool) -> list[str]:
        path = tmp_path / f"fan_{follow}.usda"
        stage = Usd.Stage.CreateNew(str(path))
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Asset").GetPrim())
        ribs = [_body(stage, f"/Asset/Links/rib_{i}", 0.05) for i in range(5)]
        UsdPhysics.ArticulationRootAPI.Apply(ribs[0])
        for i in range(1, 5):
            joint = UsdPhysics.RevoluteJoint.Define(stage, f"/Asset/Joints/open_{i}")
            joint.CreateBody0Rel().SetTargets([ribs[i - 1].GetPath()])
            joint.CreateBody1Rel().SetTargets([ribs[i].GetPath()])
            UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
            if follow and i > 1:
                data = {"joint": "open_1", "multiplier": float(i), "offset": 0.0}
                joint.GetPrim().SetCustomDataByKey("usdcraft:mimic", data)
        stage.Save()
        return inventory.classify(path).types

    assert "rod" in fan(follow=False)
    assert "rod" not in fan(follow=True)


def test_a_usdcraft_sprung_arm_is_a_mechanism_and_add_rod_joints_are_the_rod(
    tmp_path: Path,
) -> None:
    # A desk lamp's arm: four links on hinges with an angular spring, authored by USDCraft.
    def lamp(rod_links: int) -> list[list[str]]:
        path = tmp_path / f"lamp_{rod_links}.usda"
        stage = Usd.Stage.CreateNew(str(path))
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Asset").GetPrim())
        links = [_body(stage, f"/Asset/Links/arm_{i}", 0.05) for i in range(5)]
        UsdPhysics.ArticulationRootAPI.Apply(links[0])
        for i in range(1, 5):
            joint = UsdPhysics.RevoluteJoint.Define(stage, f"/Asset/Joints/hinge_{i}")
            joint.CreateBody0Rel().SetTargets([links[i - 1].GetPath()])
            joint.CreateBody1Rel().SetTargets([links[i].GetPath()])
            UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
            joint.GetPrim().SetCustomDataByKey("usdcraft", {"jointName": f"hinge_{i}"})
        # Its power cord, made by add_rod: spherical joints marked as the rod's.
        cord = [
            _body(stage, f"/Asset/Links/cord_{i}", 0.05, collider="Capsule")
            for i in range(rod_links)
        ]
        for i in range(1, rod_links):
            joint = UsdPhysics.SphericalJoint.Define(stage, f"/Asset/Joints/cord_bend_{i}")
            joint.CreateBody0Rel().SetTargets([cord[i - 1].GetPath()])
            joint.CreateBody1Rel().SetTargets([cord[i].GetPath()])
            joint.GetPrim().SetCustomDataByKey("usdcraft", {"jointName": "b", "rodJoint": {}})
        stage.Save()
        return inventory.classify(path).rod_chains

    assert lamp(0) == []
    assert lamp(5) == [[f"/Asset/Links/cord_{i}" for i in range(5)]]


def test_auto_grip_carries_the_heavy_end_of_a_hanging_chain(tmp_path: Path) -> None:
    import json

    from usdcraft.simulation.eval import run

    # A windsock: a heavy mast welded to its bearing, a chain of six links down to a light ring.
    path = tmp_path / "windsock.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Asset").GetPrim())
    names = ["bearing", "mast", *(f"link_{i}" for i in range(6)), "ring"]
    bodies = {n: _body(stage, f"/Asset/Links/{n}", 0.05 * i) for i, n in enumerate(names)}
    for name, prim in bodies.items():
        mass = (
            15.0
            if name == "mast"
            else 0.25
            if name == "bearing"
            else 0.4
            if name == "ring"
            else 0.01
        )
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
    UsdPhysics.ArticulationRootAPI.Apply(bodies["bearing"])
    weld = UsdPhysics.FixedJoint.Define(stage, "/Asset/Joints/weld")
    weld.CreateBody0Rel().SetTargets([bodies["bearing"].GetPath()])
    weld.CreateBody1Rel().SetTargets([bodies["mast"].GetPath()])
    chain = ["bearing", *(f"link_{i}" for i in range(6)), "ring"]
    for i, (a, b) in enumerate(zip(chain, chain[1:])):
        joint = UsdPhysics.SphericalJoint.Define(stage, f"/Asset/Joints/bend_{i}")
        # The last joint lists the ring first, as an exporter may.
        ends = (b, a) if b == "ring" else (a, b)
        joint.CreateBody0Rel().SetTargets([bodies[ends[0]].GetPath()])
        joint.CreateBody1Rel().SetTargets([bodies[ends[1]].GetPath()])
    features = [
        {
            "name": "mouth_rim",
            "function": "rim",
            "graspable": True,
            "part_prim": "/Asset/Links/ring",
        },
        {
            "name": "mast_body",
            "function": "body",
            "graspable": True,
            "part_prim": "/Asset/Links/mast",
        },
    ]
    stage.GetDefaultPrim().SetCustomDataByKey("usdcraft:features", json.dumps(features))
    stage.Save()
    inv = inventory.classify(path)
    assert run.auto_grip_target(stage, inv)["target"] == "Links/mast"


def test_auto_grip_does_not_carry_the_asset_by_a_light_toy_dangling_from_it(
    tmp_path: Path,
) -> None:
    import json

    from usdcraft.simulation.eval import run

    # A 4 kg bouncer base with a hinged toy bar and a 12 g plush toy sewn to the bar's end.
    path = tmp_path / "bouncer.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Asset").GetPrim())
    base = _body(stage, "/Asset/Links/base", 0.05)
    bar = _body(stage, "/Asset/Links/bar", 0.2)
    UsdPhysics.MassAPI.Apply(base).CreateMassAttr(4.0)
    UsdPhysics.MassAPI.Apply(bar).CreateMassAttr(0.05)
    UsdPhysics.ArticulationRootAPI.Apply(base)
    hinge = UsdPhysics.RevoluteJoint.Define(stage, "/Asset/Joints/bar_hinge")
    hinge.CreateBody0Rel().SetTargets([base.GetPath()])
    hinge.CreateBody1Rel().SetTargets([bar.GetPath()])
    toy = UsdGeom.Mesh.Define(stage, "/Asset/Links/toy")
    toy.GetPointsAttr().Set([(0, 0, 0.3), (0.03, 0, 0.3), (0, 0.03, 0.3), (0, 0, 0.33)])
    toy.GetFaceVertexCountsAttr().Set([3, 3, 3, 3])
    toy.GetFaceVertexIndicesAttr().Set([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3])
    _apply_raw(toy.GetPrim(), "OmniPhysicsDeformableBodyAPI", "OmniPhysicsVolumeDeformableSimAPI")
    toy.GetPrim().CreateAttribute("omniphysics:mass", Sdf.ValueTypeNames.Float).Set(0.012)
    sewn = UsdGeom.Scope.Define(stage, "/Asset/Attachments/toy_sewn").GetPrim()
    _apply_raw(sewn, "PhysxAutoDeformableAttachmentAPI")
    sewn.CreateRelationship("physxAutoDeformableAttachment:attachable0").SetTargets([toy.GetPath()])
    sewn.CreateRelationship("physxAutoDeformableAttachment:attachable1").SetTargets([bar.GetPath()])
    features = [
        {"name": "toy", "function": "grip", "graspable": True, "part_prim": "/Asset/Links/toy"},
        {"name": "frame", "function": "body", "graspable": True, "part_prim": "/Asset/Links/base"},
    ]
    stage.GetDefaultPrim().SetCustomDataByKey("usdcraft:features", json.dumps(features))
    stage.Save()
    inv = inventory.classify(path)
    assert [d.path for d in inv.deformables] == ["/Asset/Links/toy"]
    assert run.auto_grip_target(stage, inv)["target"] == "Links/base"


def test_lowest_point_off_table_looks_at_what_the_asset_is_set_down_on() -> None:
    from usdcraft.simulation.eval import run

    # An awning: its frame 0.9 m above the end of a pull cord that hangs 2.4 m to the side.
    frame = np.array([[x, y, 0.9] for x in (-0.5, 0.5) for y in (-0.3, 0.3)])
    cord_end = np.array([[2.4, 0.0, 0.0]])
    awning = np.concatenate([frame, cord_end])
    centred = [-0.95, 0.1, 0.0]  # centring its footprint on the table puts the cord at x 1.45
    assert run.lowest_point_off_table(awning, centred)
    # A scarf whose end hangs past the edge but which lies on the table along its length.
    scarf = np.array([[x, 0.0, 0.002] for x in np.linspace(-0.3, 1.2, 16)])
    assert not run.lowest_point_off_table(scarf, [-0.45, 0.1, 0.0])
    assert run.lowest_point_off_table(scarf, [2.0, 0.0, 0.0])
    assert not run.lowest_point_off_table(np.zeros((0, 3)), [0.0, 0.0, 0.0])


def test_a_daily_action_probe_without_its_gt_action_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from usdcraft.simulation.eval import run

    # Nothing would squeeze the asset: the run would rest and report completed.
    argv = ["--usd", str(tmp_path / "a.usda"), "--backend", "physx", "--output", str(tmp_path)]
    argv += ["--engine-python", str(tmp_path / "python")]
    with pytest.raises(SystemExit) as exit_info:
        run.main([*argv, "--probe", "drop", "--probe", "squeeze"])
    assert exit_info.value.code == 2
    assert "squeeze run an object's GT daily action: pass --gt" in capsys.readouterr().err


def test_declared_interactions_plan_the_grasp_and_daily_actions(tmp_path: Path) -> None:
    from sdk import (
        ArticulatedObject,
        ArticulationType,
        BaseMode,
        Box,
        Extent,
        Inertial,
        MotionLimits,
        Origin,
    )
    from sdk._core._usd_export import export_object_to_usd
    from usdcraft.simulation.eval import actions, declared, run

    model = ArticulatedObject("cabinet", base_mode=BaseMode.FLOATING)
    body = model.part("body", inertial=Inertial.from_geometry(Box((0.3, 0.3, 0.2)), mass=2.0))
    # An open box: a floor and four walls, so the block has room under the top opening.
    body.visual(Box((0.3, 0.3, 0.01)), origin=Origin(xyz=(0, 0, 0.005)), name="floor")
    for i, (x, y, sx, sy) in enumerate(
        [
            (0.145, 0, 0.01, 0.3),
            (-0.145, 0, 0.01, 0.3),
            (0, 0.145, 0.3, 0.01),
            (0, -0.145, 0.3, 0.01),
        ]
    ):
        body.visual(Box((sx, sy, 0.2)), origin=Origin(xyz=(x, y, 0.1)), name=f"wall_{i}")
    drawer = model.part("drawer", inertial=Inertial.from_geometry(Box((0.2, 0.2, 0.05)), mass=0.3))
    drawer.visual(Box((0.2, 0.2, 0.05)), origin=Origin(xyz=(0.2, 0, 0.05)), name="front")
    model.articulation(
        "slide",
        ArticulationType.PRISMATIC,
        body,
        drawer,
        axis=(1.0, 0.0, 0.0),
        motion_limits=MotionLimits(lower=0.0, upper=0.15, effort=20.0, velocity=0.3),
    )
    model.interaction("lift", "pick", "body", point=(0, 0.15, 0.1), approach=(0, -1, 0))
    model.interaction("close", "push", "drawer", point=(0.3, 0, 0.05), approach=(-1, 0, 0),
                      joint="slide", start=0.15, target=0.0)  # fmt: skip
    model.interaction("open", "pull", "drawer", point=(0.3, 0, 0.05), approach=(-1, 0, 0),
                      joint="slide", target=0.12)  # fmt: skip
    model.interaction("fill", "receive", "body", point=(0, 0, 0.2), approach=(0, 0, -1),
                      extent=Extent.disk(0.1))  # fmt: skip
    model.interaction("slot", "receive", "body", point=(0, 0, 0.2), approach=(0, 0, -1),
                      extent=Extent.disk(0.02))  # fmt: skip
    model.interaction("hook", "hang", "body", point=(0, 0, 0.2), approach=(0, 0, -1))
    usd = export_object_to_usd(model, tmp_path / "usd").usdc_path
    inv = inventory.classify(usd)
    stage = Usd.Stage.Open(str(usd))

    gt, part_map, not_run = declared.declared_plan(stage, inv)
    # The pick is the grasp, held at its point in the body's frame.
    assert gt["grasp"]["target"] == "lift"
    assert part_map["lift"] == "Links/body:local:0.00000,0.15000,0.10000"
    grip = run.grip_spec(stage, inv, part_map["lift"], [0.0, 0.0, 0.0])
    assert grip["kind"] == "body" and grip["local_offset_m"] == pytest.approx([0, 0.15, 0.1])
    assert run.auto_grip_target(stage, inv) == {
        "target": part_map["lift"], "feature": "lift", "function": "pick"
    }  # fmt: skip
    # One open_close for the slide, from the operation that starts at rest; the hang; the wide opening.
    kinds = [(a["action"], a.get("declared")) for a in gt["actions"]]
    assert kinds == [("open_close", "pull"), ("hang", "hang"), ("place_in", "receive")]
    assert gt["actions"][0]["goal_q"] == pytest.approx(0.12)
    assert gt["actions"][1]["hang_point_m"] == pytest.approx([0, 0, 0.2])
    assert gt["actions"][1]["approach"] == pytest.approx([0, 0, -1])
    # A rigid hook starts on the bar by its declared point.
    assert gt["actions"][1]["hung_by"] == "hook"
    # ... in the hand at the start: a rigid hook is held by its body.
    pose = {"orientation_xyzw": None, "bar": {"center_m": [0.0, 0.1, 0.3], "axis": "Y"}}
    grip = run._hang_grip(stage, inv, inv.default_prim + "/Links/body", pose, [0.0, 0.0, 0.0])
    assert grip["kind"] == "body" and grip["part"] == inv.default_prim + "/Links/body"
    assert gt["actions"][2]["opening_m"] == pytest.approx([0, 0, 0.2])
    assert not_run == []
    assert [probe.id for probe, _ in actions.plan(gt, part_map)] == [
        "pick",
        "open_close",
        "hang",
        "place_in",
    ]


def test_a_loose_pin_through_the_operated_part_is_pulled_first(tmp_path: Path) -> None:
    from sdk import (
        ArticulatedObject,
        ArticulationType,
        BaseMode,
        Box,
        Inertial,
        MotionLimits,
        Origin,
    )
    from sdk._core._usd_export import export_object_to_usd
    from usdcraft.simulation.eval import declared, run

    model = ArticulatedObject("extinguisher", base_mode=BaseMode.FLOATING)
    body = model.part("body", inertial=Inertial.from_geometry(Box((0.1, 0.1, 0.1)), mass=2.0))
    body.visual(Box((0.1, 0.1, 0.1)), origin=Origin(xyz=(0, 0, 0.05)), name="tank")
    lever = model.part("lever", inertial=Inertial.from_geometry(Box((0.1, 0.02, 0.01)), mass=0.1))
    lever.visual(Box((0.1, 0.02, 0.01)), origin=Origin(xyz=(0.05, 0, 0)), name="lever")
    model.articulation(
        "squeeze", ArticulationType.REVOLUTE, body, lever, origin=Origin(xyz=(0, 0, 0.12)),
        axis=(0, 1, 0), motion_limits=MotionLimits(lower=0, upper=0.2, effort=4, velocity=1),
    )  # fmt: skip
    # The pin runs through the lever across its width; the cap only rests on its top.
    pin = model.part("pin", inertial=Inertial.from_geometry(Box((0.004, 0.06, 0.004)), mass=0.01))
    pin.visual(Box((0.004, 0.06, 0.004)), name="shaft")
    model.articulation("loose_pin", ArticulationType.FLOATING, body, pin,
                       origin=Origin(xyz=(0.03, 0, 0.12)))  # fmt: skip
    cap = model.part("cap", inertial=Inertial.from_geometry(Box((0.02, 0.02, 0.01)), mass=0.01))
    cap.visual(Box((0.02, 0.02, 0.01)), name="cap")
    model.articulation("loose_cap", ArticulationType.FLOATING, body, cap,
                       origin=Origin(xyz=(0.07, 0, 0.13)))  # fmt: skip
    # A loose cover around the lever (a mixer's bowl around its beater) is not pulled either.
    cover = model.part("cover", inertial=Inertial.from_geometry(Box((0.2, 0.1, 0.05)), mass=0.1))
    cover.visual(Box((0.2, 0.1, 0.05)), name="shell")
    model.articulation("loose_cover", ArticulationType.FLOATING, body, cover,
                       origin=Origin(xyz=(0.05, 0, 0.12)))  # fmt: skip
    model.interaction("lift_cover", "pick", "cover", point=(0, 0, 0.025), approach=(0, 0, -1))
    model.interaction("lift", "pick", "body", point=(0, 0.05, 0.05), approach=(0, -1, 0))
    model.interaction("remove_pin", "pick", "pin", point=(0, -0.03, 0), approach=(1, 0, 0))
    model.interaction("lift_cap", "pick", "cap", point=(0, 0, 0.005), approach=(0, 0, -1))
    model.interaction("press", "toggle", "lever", point=(0.09, 0, 0.005), approach=(0, 0, -1),
                      joint="squeeze", target=0.2)  # fmt: skip
    usd = export_object_to_usd(model, tmp_path / "usd").usdc_path
    inv = inventory.classify(usd)
    gt, _, _ = declared.declared_plan(Usd.Stage.Open(str(usd)), inv)
    operate = next(a for a in gt["actions"] if a["action"] == "open_close")
    pin_path = next(b for b in inv.free_bodies if b.endswith("/pin"))
    assert operate["pulled_first"] == [pin_path]
    # The run simulates a layer without it.
    run_usd, run_reference = run.pulled_inputs(usd, usd, tmp_path, operate["pulled_first"])
    assert run_usd == run_reference
    pulled = inventory.classify(run_usd)
    assert pin_path not in pulled.rigid_bodies
    assert len(pulled.rigid_bodies) == len(inv.rigid_bodies) - 1


def _paper() -> object:
    from sdk import NewtonSurfaceProperties, PhysxSurfaceProperties, SurfaceDeformableProperties

    return SurfaceDeformableProperties(
        thickness=0.0002,
        density=500,
        youngs_modulus=1e6,
        poissons_ratio=0.3,
        provenance="assumed",
        physx=PhysxSurfaceProperties(
            bend_stiffness=0.0,
            elasticity_damping=0.005,
            bend_damping=0,
            static_friction=0.4,
            dynamic_friction=0.4,
            rest_offset=0.002,
            contact_offset=0.003,
        ),
        newton=NewtonSurfaceProperties(
            tri_ke=80.0,
            tri_ka=60.0,
            tri_kd=0.005,
            edge_ke=0,
            edge_kd=0,
            particle_radius=0.002,
            contact_ke=1000,
            contact_kd=0.1,
            friction=0.4,
        ),
    )


def test_declared_pull_stretch_and_page_turn_plan_their_daily_actions(tmp_path: Path) -> None:
    from sdk import (
        ArticulatedObject,
        ArticulationType,
        BaseMode,
        BodyModel,
        Box,
        Inertial,
        Origin,
        mesh_from_geometry,
        surface_grid,
    )
    from sdk._core._usd_export import export_object_to_usd
    from usdcraft.simulation.eval import actions, declared

    model = ArticulatedObject("book", base_mode=BaseMode.FLOATING, assets=tmp_path)
    block = model.part("block", inertial=Inertial.from_geometry(Box((0.3, 0.2, 0.01)), mass=0.3))
    block.visual(Box((0.3, 0.2, 0.01)), origin=Origin(xyz=(0, 0, 0.005)), name="pages")
    # A leaf glued along the block's +x edge, and a band fastened at its -x edge.
    for name, width, depth, x in (("leaf", 0.14, 0.2, 0.218), ("band", 0.1, 0.02, -0.198)):
        sheet = model.part(
            name, body_model=BodyModel.SURFACE_DEFORMABLE, surface_deformable=_paper()
        )
        grid = surface_grid(width, depth, rows=4, columns=10).translate(x, 0.0, 0.012)
        sheet.visual(mesh_from_geometry(grid, tmp_path / f"{name}.obj"))
        model.articulation(f"glued_{name}", ArticulationType.FIXED, block, sheet)
    model.interaction("lift", "pick", "block", point=(0, 0, 0.01), approach=(0, 0, -1))
    model.interaction("tow", "pull", "block", point=(-0.15, 0, 0.005), approach=(1, 0, 0),
                      drags_body=True)  # fmt: skip
    model.interaction("tow_again", "pull", "block", point=(0.15, 0, 0.005), approach=(-1, 0, 0),
                      drags_body=False)  # fmt: skip
    model.interaction("stretch_block", "stretch", "block", point=(0, 0, 0.01), approach=(0, 0, -1))
    model.interaction("stretch_band", "stretch", "band", point=(-0.198, 0, 0.012),
                      approach=(0, 0, -1), retracts=False)  # fmt: skip
    model.interaction("turn_block", "turn_page", "block", point=(0, 0, 0.01), approach=(0, 0, -1))
    model.interaction("turn_leaf", "turn_page", "leaf", point=(0.28, 0.09, 0.012),
                      approach=(0, 0, -1))  # fmt: skip
    usd = export_object_to_usd(model, tmp_path / "usd").usdc_path
    inv = inventory.classify(usd)
    stage = Usd.Stage.Open(str(usd))

    # pull without a joint left the catalog: an asset is no longer pulled unless
    # pull is asked for by name.
    legacy, _, _ = declared.declared_plan(stage, inv)
    assert "pull" not in {a["action"] for a in legacy["actions"]}
    gt, part_map, not_run = declared.declared_plan(stage, inv, ["pull", "stretch", "turn_page"])
    free = {a["action"]: a for a in gt["actions"]}
    # The first free pull, its body dragged along, held at its point in the block's frame.
    assert free["pull"] == {
        "action": "pull", "target": "tow", "expect": "follows", "declared": "pull", "body": "dragged"
    }  # fmt: skip
    assert part_map["tow"] == "Links/block:local:-0.15000,0.00000,0.00500"
    assert "tow_again" not in part_map
    # A lone rigid body cannot be stretched or turned; the band and the bound leaf are.
    assert free["stretch"]["target"] == "stretch_band" and free["stretch"]["retracts"] is False
    assert free["stretch"]["expect"] == "stretches_retracts"
    assert free["turn_page"]["target"] == "turn_leaf" and free["turn_page"]["expect"] == "turns"
    assert {part_map["stretch_band"], part_map["turn_leaf"]} == {"Links/band", "Links/leaf"}
    assert {(n["action"], n["name"]) for n in not_run} == {
        ("stretch", "stretch_block"),
        ("turn_page", "turn_block"),
    }
    assert [probe.id for probe, _ in actions.plan(gt, part_map)] == [
        "pick",
        "pull",
        "stretch",
        "turn_page",
    ]
    # A rod is stretched by all of its segments together.
    rod = {"member": "spring", "part_prim": "/Asset/Links/spring_segment_004"}
    assert declared.stretch_target(inv, rod) == "/Asset/Links/spring_segment_*"


def test_a_squeeze_asks_the_give_its_force_can_make_of_the_material() -> None:
    from usdcraft.simulation.eval import declared

    foam = {"youngs_modulus_pa": 100_000.0}
    # 30 N over 14 x 9 cm of 100 kPa foam: 2.4 % expected, asked at the 3 % floor.
    assert declared.squeeze_threshold([0.14, 0.09, 0.06], foam) == declared.SQUEEZE_MIN_COMPRESSION
    # 30 N over 6 x 6 cm: 8.3 % expected, half of it asked.
    assert declared.squeeze_threshold([0.06, 0.06, 0.03], foam) == pytest.approx(0.0417, abs=1e-4)
    # A soft 4 cm ball would give far more: the check's 10 % at most.
    soft = {"youngs_modulus_pa": 20_000.0}
    assert declared.squeeze_threshold([0.04, 0.04, 0.04], soft) == pytest.approx(0.10)
    # A tall body is pinched on its side: half its height by its width.
    tall = declared.squeeze_threshold([0.05, 0.03, 0.15], foam)
    assert tall == pytest.approx(0.5 * 30.0 / (0.5 * 0.15 * 0.05 * 100_000.0))
    # An inflated body is stiffened by its pressure, not its skin: the floor.
    ball = {"youngs_modulus_pa": 8_000.0, "inflation": {"pressure_pa": 3000.0}}
    assert declared.squeeze_threshold([0.2, 0.2, 0.2], ball) == declared.SQUEEZE_MIN_COMPRESSION


def test_declared_opening_under_a_closed_lid_is_not_dropped_into(tmp_path: Path) -> None:
    from sdk import (
        ArticulatedObject,
        ArticulationType,
        BaseMode,
        Box,
        Extent,
        Inertial,
        MotionLimits,
        Origin,
    )
    from sdk._core._usd_export import export_object_to_usd
    from usdcraft.simulation.eval import declared

    model = ArticulatedObject("box", base_mode=BaseMode.FLOATING)
    body = model.part("body", inertial=Inertial.from_geometry(Box((0.3, 0.3, 0.2)), mass=1.0))
    body.visual(Box((0.3, 0.3, 0.02)), origin=Origin(xyz=(0, 0, 0.01)), name="floor")
    lid = model.part("lid", inertial=Inertial.from_geometry(Box((0.3, 0.3, 0.01)), mass=0.2))
    lid.visual(Box((0.3, 0.3, 0.01)), origin=Origin(xyz=(0, 0.15, 0.005)), name="panel")
    model.articulation(
        "hinge",
        ArticulationType.REVOLUTE,
        body,
        lid,
        origin=Origin(xyz=(0, -0.15, 0.21)),
        axis=(1.0, 0.0, 0.0),
        motion_limits=MotionLimits(lower=0.0, upper=1.8, effort=2.0, velocity=1.0),
    )
    model.interaction("lift", "pick", "body", point=(0, 0, 0.02), approach=(0, 0, -1))
    model.interaction("fill", "receive", "body", point=(0, 0, 0.2), approach=(0, 0, -1),
                      extent=Extent.disk(0.12))  # fmt: skip
    usd = export_object_to_usd(model, tmp_path / "usd").usdc_path
    inv = inventory.classify(usd)
    stage = Usd.Stage.Open(str(usd))
    triangles = declared.collider_triangles(stage, inv)
    assert set(triangles) == set(inv.rigid_bodies)
    # The lid lies over the opening's middle; the floor does not reach above it.
    over = declared.highest_over(triangles["/" + inv.default_prim.strip("/") + "/Links/lid"],
                                 np.array([[0.0, 0.0], [0.5, 0.5]]))  # fmt: skip
    assert over[0] == pytest.approx(0.22, abs=1e-6) and over[1] == -np.inf

    gt, _, not_run = declared.declared_plan(stage, inv)
    assert [a["action"] for a in gt["actions"]] == []
    assert not_run == [{"action": "place_in", "name": "fill", "reason": "opening covered at rest"}]


@pytest.mark.parametrize(
    ("lid_z", "fill_z", "reason"),
    [
        # A kettle's lid 1 cm over its opening took the block on top.
        (0.2, 0.2, "opening covered at rest"),
        # A tray 2 cm deep has no room for the 4 cm block.
        (None, 0.02, "opening too shallow"),
    ],
)
def test_declared_opening_needs_room_under_it_for_the_block(
    tmp_path: Path, lid_z: float | None, fill_z: float, reason: str
) -> None:
    from sdk import ArticulatedObject, BaseMode, Box, Extent, Inertial, Origin
    from sdk._core._usd_export import export_object_to_usd
    from usdcraft.simulation.eval import declared

    model = ArticulatedObject("box", base_mode=BaseMode.FLOATING)
    body = model.part("body", inertial=Inertial.from_geometry(Box((0.3, 0.3, 0.2)), mass=1.0))
    body.visual(Box((0.3, 0.3, 0.01)), origin=Origin(xyz=(0, 0, 0.005)), name="floor")
    if lid_z is not None:
        body.visual(Box((0.2, 0.2, 0.01)), origin=Origin(xyz=(0, 0, lid_z + 0.005)), name="lid")
    model.interaction("lift", "pick", "body", point=(0, 0, 0.01), approach=(0, 0, -1))
    model.interaction("fill", "receive", "body", point=(0, 0, fill_z), approach=(0, 0, -1),
                      extent=Extent.disk(0.12))  # fmt: skip
    usd = export_object_to_usd(model, tmp_path / "usd").usdc_path
    inv = inventory.classify(usd)
    gt, _, not_run = declared.declared_plan(Usd.Stage.Open(str(usd)), inv)
    assert [a["action"] for a in gt["actions"]] == []
    assert not_run == [{"action": "place_in", "name": "fill", "reason": reason}]


def test_the_table_grows_to_hold_the_asset_and_its_props() -> None:
    from usdcraft.simulation.eval import workcell

    # A 1 m asset fits on the 2 m table; a 2.22 m tin-can telephone needs 2.22 + 2 x 0.25 m.
    assert workcell.table_size_for([[-0.5, 0.1], [0.5, 0.6]]) == workcell.TABLE_SIZE_M
    assert workcell.table_size_for([[-1.11, 0.1], [1.11, 0.1]]) == pytest.approx(2.8)


def test_a_rolled_mat_gets_room_on_the_table_to_unroll() -> None:
    from pxr import Usd, UsdGeom

    from usdcraft.simulation.eval import inventory, run

    def sheet(
        points: list[tuple[float, float, float]], rows: int
    ) -> tuple[Usd.Stage, inventory.Inventory]:
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        mesh = UsdGeom.Mesh.Define(stage, "/A/Sheet")
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([4] * (rows - 1))
        mesh.CreateFaceVertexIndicesAttr(
            [i for r in range(rows - 1) for i in (2 * r, 2 * r + 1, 2 * r + 3, 2 * r + 2)]
        )
        inv = inventory.Inventory(path="", default_prim="/A", meters_per_unit=1.0)
        inv.deformables = [inventory.Deformable("/A/Sheet", protocol.SURFACE, "/A/Sheet", 0, False)]
        return stage, inv

    # A 0.4 m wide mat rolled 4 turns, 0.15 m across, from 1.9 m of sheet may unroll 1.9 m; a
    # flat sheet, or a flat 2-layer cover, already lies within its footprint.
    angles = np.linspace(0, 8 * np.pi, 81)
    rolled = [(x, 0.075 * np.sin(a), 0.075 - 0.075 * np.cos(a)) for a in angles for x in (0.0, 0.4)]
    stage, inv = sheet(rolled, 81)
    reach = run.unrolled_reach(stage, inv)
    assert reach == pytest.approx(8 * np.pi * 0.075, rel=0.02)
    flat = [(x, y, 0.0) for y in np.linspace(0, 2.0, 21) for x in (0.0, 0.4)]
    assert run.unrolled_reach(*sheet(flat, 21)) == 0.0
    folded = [(x, y, z) for z in (0.0, 0.01) for y in np.linspace(0, 1.0, 11) for x in (0.0, 0.7)]
    assert run.unrolled_reach(*sheet(folded[:22], 11)) == 0.0


def test_a_lift_whose_settle_is_no_rest_is_not_judged() -> None:
    from usdcraft.simulation.eval import responses, run

    # A cube resting on the table through the lift's settle rests; one sliding off the table's
    # edge in it does not, and the lift after it is not judged.
    resting = _drop_trajectory(height=0.0)
    obs = metrics.observe(resting, protocol.PROBES["pick"])
    assert obs["rest_ok"] and obs["rest_failed"] == []
    falling = _drop_trajectory(height=0.0)
    falling.body_pos[:, 0, 2] = np.linspace(0.05, -0.30, len(falling.time_s))
    obs = metrics.observe(falling, protocol.PROBES["pick"])
    assert not obs["rest_ok"] and "rest_lowest_m" in obs["rest_failed"]
    action = {"expect": "holds_together", "gt": {}}
    judged = responses.judge("pick", action, obs)
    assert judged["matched"] is False and judged["checks"] == {"rest_stable": False}
    record = {"status": "completed", "observations": obs, "probe": {"id": "pick"}}
    assert run.run_problem(record).split(" ", 1)[1].startswith("rest failed")


def test_a_rest_may_jolt_while_it_settles_into_its_placement() -> None:
    # A cube shaking at 15 m/s (over the 10 m/s settle cap) for 0.2 s right after placement
    # still rests; the same shaking a second later does not.
    def shaken(start_s: float) -> Trajectory:
        traj = _drop_trajectory(height=0.0)
        t = traj.time_s
        shaking = (t >= start_s) & (t < start_s + 0.2)
        x = np.where(shaking & (np.arange(len(t)) % 2 == 1), 15.0 * protocol.DT, 0.0)
        traj.body_pos[:, 0, 0] = x
        return traj

    assert metrics.observe(shaken(0.0), protocol.PROBES["pick"])["rest_ok"]
    late = metrics.observe(shaken(1.0), protocol.PROBES["pick"])
    assert late["rest_failed"] == ["rest_over_speed_cap"]


def test_a_placement_that_starts_inside_a_prop_or_the_table_is_caught() -> None:
    from usdcraft.simulation.eval import run

    probe = protocol.PROBES["place_in"]
    cube = np.array([[x, y, z] for x in (-0.05, 0.05) for y in (-0.05, 0.05) for z in (0, 0.1)])
    plate = {"kind": "plate", "center_m": [0.2, 0.0, 0.0075], "radius_m": 0.12, "height_m": 0.015}
    assert run.placement_overlaps(cube, [plate], probe, 2.0) == []
    near = cube + [0.1, 0.0, 0.005]  # its +x bottom corners now inside the plate
    assert run.placement_overlaps(near, [plate], probe, 2.0) == [
        "the asset starts inside the plate (2 points)"
    ]
    sunk = cube - [0.0, 0.0, 0.01]
    assert run.placement_overlaps(sunk, [], probe, 2.0) == [
        "the asset starts 10.0 mm into the table"
    ]
    bar = {"kind": "bar", "center_m": [0, 0, 0.05], "radius_m": 0.01, "length_m": 0.5, "axis": "Y"}
    assert run.placement_overlaps(np.array([[0.0, 0.2, 0.05]]), [bar], probe, 2.0)
    assert not run.placement_overlaps(np.array([[0.0, 0.3, 0.05]]), [bar], probe, 2.0)


def test_a_declared_plan_without_a_pick_lifts_by_the_auto_target() -> None:
    from usdcraft.simulation.eval import actions, run

    gt: dict = {"id": "declared", "actions": [], "parts": [], "connections": []}
    part_map: dict[str, str] = {}
    not_run = [{"action": "pick", "reason": "no pick declared"}]

    run.lift_by_auto_target(gt, part_map, not_run, "Links/body")

    assert not_run == []
    assert [probe.id for probe, _ in actions.plan(gt, part_map)] == ["pick"]
    assert actions.target_spec(part_map, gt["grasp"]["target"]) == "Links/body"
    assert gt["grasp"]["declared"] == "auto"


def test_a_closed_mechanism_is_swept_through_one_joint() -> None:
    from usdcraft.simulation.eval import _physx_joints

    def joint(path: str, a: str, b: str, loop: bool = False) -> dict:
        return {
            "path": path,
            "type": "PhysicsRevoluteJoint",
            "body0": a,
            "body1": b,
            "excluded_from_articulation": loop,
        }

    # base - arm - link - jaw in the tree, the jaw pinned back to the arm by a loop joint.
    spec = {
        "inventory": {
            "joints": [
                joint("hinge", "base", "arm"),
                joint("knee", "arm", "link"),
                joint("pin", "link", "jaw"),
                joint("close", "jaw", "arm", loop=True),
            ]
        }
    }
    assert _physx_joints.loop_members(spec) == [["knee", "pin"]]
    # The free hinge and one joint of the mechanism are swept; pin follows knee.
    names = ["hinge", "knee", "pin"]
    assert _physx_joints.sweepable_dofs(spec, names) == [0, 1]


def test_a_rest_whose_fitting_comes_off_while_it_settles_fails() -> None:
    from usdcraft.simulation.eval import rules

    assert metrics.REST_START_SEPARATION_MAX_M == 0.02
    assert rules.REST_RULES["rest_attachment_separation_start_mm"] == "R1"


def test_installed_assets_hang_on_their_mounts_and_long_rods_are_held_at_most_1_m() -> None:
    from types import SimpleNamespace

    from usdcraft.simulation.eval import run

    assert set(run.MOUNTED_PROBES) == {"pick", "drop", "cloth_drape"}
    assert run.ROD_ROOT_MAX_HEIGHT_M == 1.0
    mounted = SimpleNamespace(lowest_point_z_m=0.2, mounts=["/Asset/rail"])
    free = SimpleNamespace(lowest_point_z_m=0.2, mounts=[])
    drop = protocol.PROBES["drop"]
    # A drop hangs an installed asset on its mounts 5 cm over the table; a free one falls 25 cm.
    assert run.placement_z(mounted, drop) == pytest.approx(run.MOUNT_CLEARANCE_M - 0.2)
    assert run.placement_z(free, drop) == pytest.approx(0.25 - 0.2)


def _notebook(tmp_path: Path, *tests: str) -> Path:
    """A notebook: a rigid block, one paper leaf glued to its edge, a hang and a page turn; with
    ``tests`` its declared plan."""
    from sdk import (
        ArticulatedObject,
        ArticulationType,
        BaseMode,
        BodyModel,
        Box,
        Inertial,
        Origin,
        mesh_from_geometry,
        surface_grid,
    )
    from sdk._core._usd_export import export_object_to_usd

    model = ArticulatedObject("notebook", base_mode=BaseMode.FLOATING, assets=tmp_path)
    block = model.part("block", inertial=Inertial.from_geometry(Box((0.3, 0.2, 0.01)), mass=0.3))
    block.visual(Box((0.3, 0.2, 0.01)), origin=Origin(xyz=(0, 0, 0.005)), name="pages")
    leaf = model.part("leaf", body_model=BodyModel.SURFACE_DEFORMABLE, surface_deformable=_paper())
    grid = surface_grid(0.14, 0.2, rows=4, columns=10).translate(0.218, 0.0, 0.012)
    leaf.visual(mesh_from_geometry(grid, tmp_path / "leaf.obj"))
    model.articulation("glued", ArticulationType.FIXED, block, leaf)
    model.interaction("lift", "pick", "block", point=(0, 0, 0.01), approach=(0, 0, -1))
    model.interaction("hook", "hang", "block", point=(0, 0.1, 0.005), approach=(0, -1, 0))
    model.interaction("turn_leaf", "turn_page", "leaf", point=(0.28, 0.09, 0.012),
                      approach=(0, 0, -1))  # fmt: skip
    if tests:
        model.action_tests(*tests)
    return export_object_to_usd(model, tmp_path / "usd").usdc_path


def test_a_declared_plan_runs_only_the_tests_it_lists(tmp_path: Path) -> None:
    from usdcraft.simulation.eval import declared, run

    usd = _notebook(tmp_path, "turn_page")
    inv = inventory.classify(usd)
    stage = Usd.Stage.Open(str(usd))
    listed = declared.read_test_plan(stage, inv)
    assert listed == ["turn_page"]
    selection, tests, type_tests = run.declared_selection(listed, None, every_applicable=False)
    assert selection == "declared" and tests == {"drop", "pick", "turn_page"}
    # The leaf is a dynamic surface, but no cloth_drape or fold is listed; drop always runs.
    assert type_tests == ["drop"]
    gt, _, not_run = declared.declared_plan(stage, inv, tests)
    # The hang interaction is declared but not listed: no hang.
    assert gt["grasp"]["target"] == "lift"
    assert [a["action"] for a in gt["actions"]] == ["turn_page"]
    assert not_run == []

    # A listed test with nothing declared to run it is reported as not run.
    gt, _, not_run = declared.declared_plan(stage, inv, {"drop", "pick", "pull", "fold"})
    assert [a["action"] for a in gt["actions"]] == ["fold"]
    assert not_run == [{"action": "pull", "reason": "listed, but nothing declared to run"}]
    # --probe applicable keeps the body-model rules: the leaf lies on the block, not on the
    # table, so it is not folded.
    gt, _, not_run = declared.declared_plan(stage, inv, protocol.DAILY_TESTS, any_body=False)
    assert [a["action"] for a in gt["actions"]] == ["hang", "turn_page"] and not_run == []


def test_an_asset_without_a_plan_runs_what_its_interactions_imply(tmp_path: Path) -> None:
    from usdcraft.simulation.eval import declared, run

    usd = _notebook(tmp_path)
    inv = inventory.classify(usd)
    stage = Usd.Stage.Open(str(usd))
    assert declared.read_test_plan(stage, inv) is None
    selection, tests, type_tests = run.declared_selection(None, None, every_applicable=False)
    assert (selection, tests, type_tests) == ("legacy", None, ["drop"])
    gt, _, _ = declared.declared_plan(stage, inv, tests)
    # The hang and the page turn its interactions declare, and no fold of its leaf.
    assert [a["action"] for a in gt["actions"]] == ["hang", "turn_page"]


def test_named_tests_and_the_type_based_set_override_the_plan() -> None:
    from usdcraft.simulation.eval import run

    listed = ["fold", "cloth_drape", "hang"]
    selection, tests, type_tests = run.declared_selection(listed, None, every_applicable=False)
    assert selection == "declared" and type_tests == ["drop", "cloth_drape"]
    assert tests == {"drop", "pick", "fold", "cloth_drape", "hang"}
    # --probe X forces exactly X; --probe applicable plans every daily action the asset allows
    # and main adds the type probes its schema types fit.
    assert run.declared_selection(listed, ["squeeze"], every_applicable=False) == (
        "requested",
        {"squeeze"},
        [],
    )
    selection, tests, type_tests = run.declared_selection(None, None, every_applicable=True)
    assert selection == "applicable" and tests == set(protocol.DAILY_TESTS) and type_tests == []


def test_the_catalog_is_every_probe_but_the_control_probes() -> None:
    assert set(protocol.CATALOG) | set(protocol.CONTROL_PROBES) == set(protocol.PROBES)
    assert protocol.CATALOG[:2] == protocol.ALWAYS_RUN
    assert set(protocol.DAILY_TESTS) == set(protocol.DAILY_ACTIONS.values())
