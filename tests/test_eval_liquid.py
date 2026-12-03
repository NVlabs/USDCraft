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

"""liquid_carry_pour, the liquid probe: inventory, plan, hand motion, observations and response. The Newton
run is in tests/newton."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from usdcraft.simulation.eval import inventory, liquid, metrics, protocol, responses
from usdcraft.simulation.eval.trajectory import LiquidTrack, Trajectory

SPACING = 0.006
liquid_carry_pour = protocol.PROBES["liquid_carry_pour"]


def _apply_raw(prim: Usd.Prim, *names: str) -> None:
    listop = prim.GetMetadata("apiSchemas") or Sdf.TokenListOp()
    items = list(listop.prependedItems) + list(names)
    prim.SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=items))


def _box(stage: Usd.Stage, path: str, center: tuple, size: tuple) -> None:
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def _cup(
    path: Path,
    *,
    newton: bool = True,
    declare: bool = True,
    outlet: tuple = (0, -1, 0),
    tilt_angle: float | None = None,
) -> Path:
    """An 8 cm box cup (4 mm walls) with water to 4 cm, as USDCraft exports one: the PhysX
    particle set or the Newton MPM points, the declared liquid and a pour outlet on -y."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Asset").GetPrim()
    stage.SetDefaultPrim(root)
    cup = UsdGeom.Xform.Define(stage, "/Asset/Links/cup").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(cup)
    UsdPhysics.MassAPI.Apply(cup).CreateMassAttr(0.2)
    w, side, height = 0.004, 0.08, 0.08
    _box(stage, "/Asset/Links/cup/floor", (0, 0, w / 2), (side, side, w))
    for k, (x, y, sx, sy) in enumerate(
        (
            ((side - w) / 2, 0, w, side),
            (-(side - w) / 2, 0, w, side),
            (0, (side - w) / 2, side, w),
            (0, -(side - w) / 2, side, w),
        )
    ):
        _box(stage, f"/Asset/Links/cup/wall{k}", (x, y, height / 2), (sx, sy, height))
    inner = side / 2 - w - SPACING
    axis = np.arange(-inner, inner + 1e-9, SPACING)
    heights = np.arange(w + SPACING, 0.04, SPACING)
    points = np.array([[x, y, z] for x in axis for y in axis for z in heights])
    particles = UsdGeom.Points.Define(stage, "/Asset/Liquids/Particles/water")
    particles.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    particles.CreateWidthsAttr(Vt.FloatArray([SPACING] * len(points)))
    prim = particles.GetPrim()
    if newton:
        _apply_raw(prim, "PhysicsDeformableBodyAPI", "NewtonPointsDeformableSimAPI")
        material = UsdShade.Material.Define(stage, "/Asset/Liquids/water_newton")
        material.GetPrim().CreateAttribute("newton:mpm:viscosity", Sdf.ValueTypeNames.Float).Set(
            1e-3
        )
        binding = UsdShade.MaterialBindingAPI.Apply(prim)
        binding.Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")
    else:
        _apply_raw(prim, "PhysxParticleSetAPI")
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(len(points) * SPACING**3 * 1000))
    data = {
        "interactions": json.dumps(
            [
                {
                    "kind": "pour",
                    "name": "pour",
                    "approach": list(outlet),
                    "point": [0, -0.04, 0.08],
                    "tilt_angle": tilt_angle,
                }
            ]
        )
    }
    if declare:
        data["liquids"] = json.dumps(
            [
                {
                    "name": "water",
                    "container_prim": "/Asset/Links/cup",
                    "particles_prim": "/Asset/Liquids/Particles/water",
                    "particle_spacing_m": SPACING,
                }
            ]
        )
    root.SetCustomDataByKey("usdcraft", data)
    stage.GetRootLayer().Save()
    return path


def test_inventory_finds_the_liquid_and_its_container(tmp_path: Path) -> None:
    for newton in (True, False):
        for declare in (True, False):
            inv = inventory.classify(
                _cup(tmp_path / f"cup_{newton}_{declare}.usda", newton=newton, declare=declare)
            )
            # Newton's MPM points carry PhysicsDeformableBodyAPI but are not a deformable.
            assert inv.deformables == []
            assert protocol.LIQUID in inv.types and protocol.RIGID in inv.types
            (found,) = inv.liquids
            # Declared, or else the body whose collider bounds hold the particles.
            assert found["container"] == "/Asset/Links/cup"
            assert found["spacing_m"] == pytest.approx(SPACING)
            assert found["count"] > 100
    assert "liquid_carry_pour" in [p.id for p in protocol.applicable_probes({protocol.LIQUID})]
    assert "liquid_carry_pour" not in [p.id for p in protocol.applicable_probes({protocol.RIGID})]


def test_plan_turns_the_outlet_to_the_tray_and_holds_the_cup_at_mid_height(tmp_path: Path) -> None:
    path = _cup(tmp_path / "cup.usda")
    inv = inventory.classify(path)
    plan = liquid.plan(Usd.Stage.Open(str(path)), inv, liquid_carry_pour)
    # The outlet on -y faces +x after a quarter turn.
    assert plan["yaw_deg"] == 90.0 and plan["pour_declared"]
    b, a = plan["copies"]["B"], plan["copies"]["A"]
    assert b["orientation_xyzw"] == pytest.approx(
        [0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)]
    )
    assert b["translation_m"] == pytest.approx([0.0, 0.10, 0.0005])
    assert a["translation_m"][0] == pytest.approx(-0.6)
    assert plan["hand_m"] == pytest.approx([0.0, 0.10, 0.0405])
    # The tray's near wall is 2 cm past the cup's +x side, 45 cm long, centred on B.
    assert plan["tray"]["x_m"] == pytest.approx([0.06, 0.51])
    assert plan["tray"]["y_m"] == pytest.approx([-0.15, 0.35])
    assert plan["lift_dx_m"] == pytest.approx(0.06)
    (tracked,) = plan["liquids"]
    assert np.allclose(tracked["box_m"], [[-0.04, -0.04, 0.0], [0.04, 0.04, 0.08]])
    override = protocol.Probe(
        "liquid_carry_pour",
        "",
        protocol.LIQUID,
        12.5,
        {**liquid_carry_pour.params, "yaw_deg": -30.0},
    )
    assert liquid.plan(Usd.Stage.Open(str(path)), inv, override)["yaw_deg"] == -30.0
    vertical = _cup(tmp_path / "bottle.usda", outlet=(0, 0, 1))
    assert (
        liquid.plan(Usd.Stage.Open(str(vertical)), inventory.classify(vertical), liquid_carry_pour)[
            "yaw_deg"
        ]
        == 0
    )


def test_hand_motion_follows_the_protocol_phases() -> None:
    params = {**liquid_carry_pour.params, "lift_dx_m": 0.05}
    assert np.allclose(liquid.hand_motion(params, 1.0), 0)
    # Lifted and over the tray's wall 2 s after the settle; the swirl returns there.
    assert np.allclose(liquid.hand_motion(params, 3.5), [0.05, 0, 0.12, 0])
    assert np.allclose(liquid.hand_motion(params, 5.5), [0.05, 0, 0.12, 0])
    swirl = np.array([liquid.hand_motion(params, t) for t in np.arange(3.5, 5.5, 0.01)])
    assert swirl[:, 1].max() == pytest.approx(0.03, abs=1e-4)
    assert np.allclose(liquid.hand_motion(params, 7.0)[3], math.radians(57.5))
    assert np.allclose(liquid.hand_motion(params, 12.5), [0.05, 0, 0.12, math.radians(115)])


def test_a_declared_tilt_angle_is_poured_at_and_held(tmp_path: Path) -> None:
    # A teapot declares its spout's pour at 1.1 rad: tilted 63 degrees and held, not tipped out.
    path = _cup(tmp_path / "teapot.usda", tilt_angle=1.1)
    inv = inventory.classify(path)
    plan = liquid.plan(Usd.Stage.Open(str(path)), inv, liquid_carry_pour)
    assert plan["outlet_tilt_deg"] == pytest.approx(math.degrees(1.1))
    params = liquid.motion_params({"probe": liquid_carry_pour.to_json(), "action": plan})
    end = liquid.outlet_duration_s(params)
    assert end == pytest.approx(14.0)
    assert liquid.hand_motion(params, end)[3] == pytest.approx(1.1)
    # Without one the cup is tipped 115 degrees, and a shallow declared angle is raised to 20.
    assert (
        liquid.plan(Usd.Stage.Open(str(_cup(tmp_path / "cup.usda"))), inv, liquid_carry_pour)[
            "outlet_tilt_deg"
        ]
        is None
    )
    shallow = _cup(tmp_path / "shallow.usda", tilt_angle=-0.1)
    assert liquid.plan(Usd.Stage.Open(str(shallow)), inv, liquid_carry_pour)[
        "outlet_tilt_deg"
    ] == pytest.approx(20.0)


def _liquid_trajectory(pour: float, held_out: int = 0) -> tuple[Trajectory, dict]:
    """A from rest to end, B lifted and turned over a tray at x in (0.1, 0.5): ``pour`` of B's
    particles end in the tray, ``held_out`` leave it while held."""
    times = np.round(np.arange(0, 12.51, 0.1), 2)
    n = 100
    rng = np.random.default_rng(0)
    rest = rng.uniform([-0.03, -0.03, 0.01], [0.03, 0.03, 0.05], (n, 3))
    box = np.array([[-0.04, -0.04, 0.0], [0.04, 0.04, 0.08]])
    a_pose = np.tile([-0.6, 0, 0, 0, 0, 0, 1], (len(times), 1))
    b_pose = np.tile([0.0, 0, 0, 0, 0, 0, 1], (len(times), 1))
    b_pose[times >= 3.5, 2] = 0.12
    b_points = np.repeat(rest[None], len(times), 0) + b_pose[:, None, :3]
    b_points[times >= 3.0, :held_out] = [0.0, 0.3, 0.0]
    tilted = times >= 10.0
    b_pose[tilted, 3:7] = [0, math.sin(math.radians(57.5)), 0, math.cos(math.radians(57.5))]
    landed = int(pour * n)
    b_points[tilted, held_out : held_out + landed] = [0.3, 0.0, 0.01]
    b_points[tilted, held_out + landed :] = [0.0, -0.4, 0.0]
    traj = Trajectory(
        time_s=times,
        liquid_time_s=times,
        liquids=[
            LiquidTrack(
                "/Asset/water",
                "A",
                "/Asset/cup",
                np.repeat(rest[None], len(times), 0) + [-0.6, 0, 0],
                a_pose,
                box,
            ),
            LiquidTrack("/Asset/water", "B", "/Asset/cup", b_points, b_pose, box),
        ],
    )
    action = {
        "pour_declared": True,
        "tray": {"x_m": [0.1, 0.5], "y_m": [-0.25, 0.25], "top_m": 0.05},
    }
    return traj, action


def test_leak_and_pour_shares_are_read_at_the_phase_times(tmp_path: Path) -> None:
    traj, action = _liquid_trajectory(pour=0.75, held_out=1)
    path = tmp_path / "traj.npz"
    traj.save(path, pack=True)
    loaded = Trajectory.load(path)
    assert np.array_equal(loaded.liquids[1].points, traj.liquids[1].points)
    obs = liquid.observations(loaded, liquid_carry_pour, action)
    assert obs["liquid_particles"] == {"A": 100, "B": 100}
    assert obs["settle_leak_B_rest"] == 0.0
    assert obs["held_leak"] == pytest.approx(0.01)
    assert obs["settle_leak"] == 0.0
    assert obs["pour_in_tray"] == pytest.approx(0.75)
    assert obs["pour_left_in_container"] == 0.0
    assert obs["liquid_out_trace"][-1] == [12.5, 0, 100]
    response = responses.judge("liquid_carry_pour", action, obs | {"runaway": False})
    assert response["matched"] is True
    worse = responses.judge(
        "liquid_carry_pour", action, obs | {"held_leak": 0.03, "pour_in_tray": 0.5}
    )
    assert worse["checks"]["stays_in_held"] is False and worse["checks"]["pours_into_tray"] is False
    # Poured at its declared angle it need not empty: a tenth into the tray passes.
    outlet = {**action, "outlet_tilt_deg": 63.0}
    assert responses.judge("liquid_carry_pour", outlet, obs | {"pour_in_tray": 0.2})["checks"][
        "pours_into_tray"
    ]
    assert not responses.judge("liquid_carry_pour", outlet, obs | {"pour_in_tray": 0.0})["checks"][
        "pours_into_tray"
    ]
    # Without a declared pour outlet the pour is reported, not judged.
    loose = responses.judge(
        "liquid_carry_pour", {**action, "pour_declared": False}, obs | {"pour_in_tray": 0.1}
    )
    assert "pours_into_tray" not in loose["checks"] and loose["matched"] is True


def test_a_particle_is_in_its_container_in_the_container_frame() -> None:
    box = np.array([[-0.04, -0.04, 0.0], [0.04, 0.04, 0.08]])
    turned = [0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)]
    track = LiquidTrack(
        "w", "B", "c", np.array([[[1.0, 0.05, 0.04], [1.0, 0.0, 0.04], [1.0, 0.0, 0.082]]]),
        np.array([[1.0, 0.0, 0.0, *turned]]), box,
    )  # fmt: skip
    assert liquid.inside_container(track, 0.003).tolist() == [[False, True, True]]
    assert liquid.inside_container(track, 0.0).tolist() == [[False, True, False]]


def test_lq_observations_come_with_the_generic_ones() -> None:
    traj, action = _liquid_trajectory(pour=1.0)
    obs = metrics.observe(traj, liquid_carry_pour, None, action)
    assert obs["pour_in_tray"] == 1.0 and "max_speed_m_s" in obs
