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
from pathlib import Path

import numpy as np
import pytest
from pxr import Gf, Usd, UsdGeom

from usdcraft.simulation.eval import metrics, protocol, workcell
from usdcraft.simulation.eval.trajectory import Trajectory


def test_bench_probes_step_at_their_own_rate() -> None:
    assert protocol.PROBES["slope_drop"].dt == pytest.approx(1 / 240)
    assert protocol.PROBES["slope_drop"].steps == 6 * 240
    assert protocol.PROBES["slope_drop"].to_json()["dt_s"] == pytest.approx(1 / 240)
    assert protocol.PROBES["drop"].dt == protocol.DT
    # Both run only when asked for by name.
    ids = [p.id for p in protocol.applicable_probes({protocol.ARTICULATED})]
    assert "joint_velocity_drive" not in ids and "slope_drop" not in ids


def _box(size: tuple[float, float, float], low: tuple[float, float, float]) -> np.ndarray:
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=float)
    return np.asarray(low) + corners * np.asarray(size)


def test_the_asset_drops_onto_the_ramp_near_its_high_edge() -> None:
    params = protocol.PROBES["slope_drop"].params
    rest = _box((1.0, 0.5, 0.8), (2.0, -1.0, 0.3))
    ramp = workcell.slope_ramp(rest, params)
    assert ramp["half_length_m"] == pytest.approx(8.0)
    assert ramp["edge_y_m"] == pytest.approx(8.0 * math.cos(math.radians(45)))
    assert ramp["width_m"] == workcell.SLOPE_MIN_WIDTH_M
    x, y, z = workcell.slope_placement(rest, ramp, params)
    placed = rest + np.array([x, y, z])
    low, high = placed.min(0), placed.max(0)
    assert (low[0] + high[0]) / 2 == pytest.approx(0.0)
    assert (low[1] + high[1]) / 2 == pytest.approx(-0.7 * ramp["edge_y_m"])
    # 2 x 0.8 - 0.4 above the ramp's highest point under the footprint (its high side).
    surface = ramp["center_z_m"] - low[1] * ramp["tangent"]
    assert low[2] - surface == pytest.approx(1.2)


def test_the_ramp_descends_toward_plus_y_to_just_below_the_floor(tmp_path: Path) -> None:
    ramp = workcell.slope_ramp(
        _box((0.4, 0.4, 0.4), (0, 0, 0)), protocol.PROBES["slope_drop"].params
    )
    stage = Usd.Stage.Open(str(workcell.write_slope(tmp_path / "slope.usda", ramp)))
    cube = stage.GetPrimAtPath("/Workcell/Ramp")
    world = UsdGeom.Xformable(cube).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    top_center = world.Transform(Gf.Vec3d(0, 0, 0.5))
    low_end = world.Transform(Gf.Vec3d(0, 0.5, 0.5))
    assert tuple(top_center) == pytest.approx((0.0, 0.0, ramp["center_z_m"]), abs=1e-6)
    assert tuple(low_end) == pytest.approx((0.0, ramp["edge_y_m"], -ramp["sink_m"]), abs=1e-6)


def _slope_run(gap_m: np.ndarray, y: np.ndarray) -> tuple[Trajectory, protocol.Probe]:
    """One body, sampled at one point, ``gap_m`` above the slope_drop ramp's plane at ``y``."""
    probe = protocol.PROBES["slope_drop"]
    ramp = workcell.slope_ramp(_box((0.1, 0.1, 0.1), (0, 0, 0)), probe.params)
    t = np.linspace(0, 2, len(y))
    z = ramp["center_z_m"] - y * ramp["tangent"] + gap_m * math.sqrt(2)
    traj = Trajectory(
        time_s=t,
        body_names=["/Asset/body"],
        body_mass_kg=np.array([1.0]),
        body_pos=np.stack([np.zeros_like(t), y, z], -1)[:, None],
        body_quat_xyzw=np.tile([0.0, 0, 0, 1], (len(t), 1, 1)),
        body_lin_vel=np.zeros((len(t), 1, 3)),
        body_point_local=np.zeros((1, 3)),
        body_point_index=np.zeros(1, dtype=int),
    )
    return traj, dataclasses.replace(probe, params=probe.params | {"ramp": ramp})


def test_slope_observations_tell_a_slide_from_a_launch_and_a_tunnel() -> None:
    y = np.linspace(-0.4, 0.4, 61)
    slide = metrics.slope_observations(*_slope_run(np.full(61, 0.001), y))
    assert slide["slope_contact"] and slide["slope_slid"] and not slide["slope_launch"]
    assert slide["slope_downhill_m"] == pytest.approx(0.8)
    assert slide["ramp_penetration_max_mm"] == pytest.approx(0.0)
    gap = np.full(61, 0.001)
    gap[20:35] = 0.1  # 0.5 s clear of the ramp
    launch = metrics.slope_observations(*_slope_run(gap, y))
    assert launch["slope_launch"] and launch["slope_gap_max_mm"] == pytest.approx(100.0)
    gap = np.full(61, 0.001)
    gap[30] = -0.03
    tunnel = metrics.slope_observations(*_slope_run(gap, y))
    assert tunnel["ramp_penetration_max_mm"] == pytest.approx(30.0)
    stuck = metrics.slope_observations(*_slope_run(np.full(61, 0.001), np.full(61, -0.4)))
    assert not stuck["slope_slid"]


def test_joint_drive_reports_travel_each_way_and_stuck_joints() -> None:
    t = np.linspace(0, 12, 121)
    speed = math.radians(45)
    door = np.where(t < 3, speed, np.where(t < 6, -speed, 0.0))
    knob = np.where((t >= 6) & (t < 9), speed, np.where(t >= 9, -speed, 0.0))
    # The door opens to its 1 rad limit and swings back to -0.2; the knob never turns.
    q = np.clip(np.where(t < 3, speed * t, 1.0 - speed * (t - 3)), -0.2, 1.0)
    q = np.where(t >= 6, -0.2, q)
    traj = Trajectory(
        time_s=t,
        dof_names=["/Asset/Joints/door", "/Asset/Joints/knob"],
        dof_kind=["rotation", "rotation"],
        dof_limits=np.array([[-0.2, 1.0], [-np.inf, np.inf]]),
        dof_pos=np.stack([q, np.zeros_like(t)], 1),
        dof_target=np.stack([door, knob], 1),
    )
    obs = metrics.observe(traj, protocol.PROBES["joint_velocity_drive"])
    door_item, knob_item = obs["joint_drive"]
    assert door_item["travel_up"] == pytest.approx(math.degrees(1.0))
    assert door_item["travel_down"] == pytest.approx(math.degrees(1.2))
    assert door_item["speed_max_to_commanded"] == pytest.approx(1.0)
    assert obs["joints_moved"] == 1 and obs["drive_stuck"] == ["/Asset/Joints/knob"]
    assert obs["drive_speed_ratio_min"] == pytest.approx(0.0)
