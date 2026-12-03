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
from pathlib import Path
from typing import Any

import numpy as np
from pxr import Gf, Usd, UsdGeom

from usdcraft.simulation.eval.trajectory import DeformableTrack, LiquidTrack, Trajectory
from usdcraft.simulation.playback import PLAYBACK_BIN, PLAYBACK_JSON, convert_run

# The eval placed the asset 0.1 m along +y, turned 90 degrees about +z.
TRANSLATION = np.array([0.0, 0.1, 0.02])
QUAT = np.array([0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)])  # xyzw
ROT = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def _to_world(points: np.ndarray) -> np.ndarray:
    return points @ ROT.T + TRANSLATION


def _cloth_grid() -> np.ndarray:
    axis = np.linspace(0.0, 0.2, 5)
    xx, yy = np.meshgrid(axis, axis, indexing="ij")
    return np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, 0.05)], axis=1)


TET_NODES = np.array([[0.3, 0.0, 0.0], [0.4, 0.0, 0.0], [0.3, 0.1, 0.0], [0.3, 0.0, 0.1]])


def _write_render_usd(path: Path) -> None:
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/Asset").GetPrim()
    stage.SetDefaultPrim(root)
    body = UsdGeom.Xform.Define(stage, "/Asset/Links/box")
    body.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.1))
    cloth = UsdGeom.Mesh.Define(stage, "/Asset/Links/cloth")
    cloth.CreatePointsAttr([Gf.Vec3f(*p) for p in _cloth_grid()])
    cloth.CreateFaceVertexCountsAttr([3])
    cloth.CreateFaceVertexIndicesAttr([0, 1, 5])
    decoration = UsdGeom.Mesh.Define(stage, "/Asset/Links/cloth/Decorations/label/mesh")
    decoration.CreatePointsAttr([Gf.Vec3f(0.1, 0.1, 0.051)])
    UsdGeom.Xform.Define(stage, "/Asset/Links/plush")
    visual = UsdGeom.Mesh.Define(stage, "/Asset/Links/plush/Visual")
    # One point inside the tetrahedron (its centroid) and one on a corner.
    visual.CreatePointsAttr([Gf.Vec3f(*TET_NODES.mean(0)), Gf.Vec3f(*TET_NODES[1])])
    stage.GetRootLayer().Save()


def _trajectory(frames: int, hz: float) -> Trajectory:
    t = np.arange(frames) / hz
    # The box rises 1 cm per second and turns about its z axis.
    box_asset = np.stack([np.zeros(frames), np.zeros(frames), 0.1 + 0.01 * t], axis=1)
    angle = 0.2 * t
    box_quat_asset = np.stack(
        [np.zeros(frames), np.zeros(frames), np.sin(angle / 2), np.cos(angle / 2)], axis=1
    )

    def mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        ax, ay, az, aw = a
        bx, by, bz, bw = b
        return np.array(
            [
                aw * bx + ax * bw + ay * bz - az * by,
                aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw,
                aw * bw - ax * bx - ay * by - az * bz,
            ]
        )

    body_quat = np.stack([mul(QUAT, b) for b in box_quat_asset])[:, None]
    cloth_rest = _cloth_grid()
    cloth = np.stack([cloth_rest + [0.0, 0.0, -0.01 * k / frames] for k in range(frames)])
    plush = np.stack([TET_NODES * (1.0 + 0.1 * k / frames) for k in range(frames)])
    liquid_t = t[::2]
    water = np.stack([np.array([[0.0, 0.0, 0.05 + 0.001 * k]]) for k in range(len(liquid_t))])
    return Trajectory(
        time_s=t,
        body_names=["/Asset/Links/box"],
        body_mass_kg=np.array([1.0]),
        body_pos=_to_world(box_asset)[:, None],
        body_quat_xyzw=body_quat,
        body_lin_vel=np.zeros((frames, 1, 3)),
        deformables=[
            DeformableTrack(
                "/Asset/Links/cloth",
                _to_world(cloth),
                triangles=np.array([[0, 1, 5]]),
                mass_kg=0.1,
            ),
            DeformableTrack(
                "/Asset/Links/plush",
                _to_world(plush),
                tetrahedra=np.array([[0, 1, 2, 3]]),
                mass_kg=0.1,
            ),
        ],
        grip_pos=_to_world(box_asset + [0.0, 0.0, 0.05]),
        step_time_s=t,
        step_max_speed_m_s=np.zeros(frames),
        liquid_time_s=liquid_t,
        liquids=[
            LiquidTrack(
                name="/Asset/Liquids/Particles/water",
                copy="A",
                container="/Asset/Links/box",
                points=_to_world(water),
                container_pose=np.zeros((len(liquid_t), 7)),
                container_box=np.zeros((2, 3)),
            )
        ],
    )


def _write_run(run_dir: Path, frames: int = 121, hz: float = 120.0) -> Trajectory:
    run_dir.mkdir(parents=True)
    trajectory = _trajectory(frames, hz)
    trajectory.save(run_dir / "traj.npz")
    spec = {
        "probe": {"id": "pick", "title": "lift"},
        "placement": {"translation_m": TRANSLATION.tolist(), "orientation_xyzw": QUAT.tolist()},
        "inventory": {
            "default_prim": "/Asset",
            "deformables": [
                {"path": "/Asset/Links/cloth", "kind": "surface"},
                {"path": "/Asset/Links/plush", "kind": "volume"},
            ],
            "liquids": [{"particles": "/Asset/Liquids/Particles/water", "spacing_m": 0.006}],
        },
    }
    (run_dir / "input.json").write_text(json.dumps(spec))
    record = {
        "probe": spec["probe"],
        "status": "completed",
        "failure": None,
        "versions": {"isaacsim": "6.0.1.0"},
        "observations": {"lifted_m": 0.01, "nested": {"x": 1}, "bad": float("nan")},
    }
    (run_dir / "run.json").write_text(json.dumps(record))
    return trajectory


def _block(data: bytes, block: dict[str, Any]) -> np.ndarray:
    dtype = {"float32": "<f4", "int16": "<i2", "uint32": "<u4"}[block["dtype"]]
    count = int(np.prod(block["shape"]))
    return np.frombuffer(data, dtype=dtype, count=count, offset=block["offset"]).reshape(
        block["shape"]
    )


def _positions(data: bytes, block: dict[str, Any]) -> np.ndarray:
    q = _block(data, block).astype(float)
    return np.asarray(block["origin"]) + (q + 32767.0) * np.asarray(block["scale"])


def test_playback_is_in_the_asset_frame_and_thinned_to_30_fps(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _write_run(run_dir)
    render = tmp_path / "model.usda"
    _write_render_usd(render)
    out = tmp_path / "out"
    document = convert_run(run_dir, render, out, extra={"sim_id": "pick-x"})

    stored = json.loads((out / PLAYBACK_JSON).read_text())
    assert stored == document
    data = (out / PLAYBACK_BIN).read_bytes()
    assert len(data) == document["bin_bytes"]
    assert document["format"] == "usdcraft.sim_playback.v1"
    assert document["scenario"] == "pick" and document["sim_id"] == "pick-x"
    # 120 Hz samples thinned by four: 30 fps, 1 s.
    assert document["frame_count"] == 31
    assert abs(document["fps"] - 30.0) < 1e-6
    assert abs(document["duration_s"] - 1.0) < 1e-9
    times = _block(data, document["frames"])
    assert np.allclose(times, np.arange(31) / 30.0, atol=1e-6)
    # Only scalar observations, NaN as null.
    assert document["observations"] == {"lifted_m": 0.01, "bad": None}
    # The table top (world z = 0) lies below the asset origin by the placement height.
    assert np.allclose(document["table"]["center_m"], (-TRANSLATION) @ ROT, atol=1e-9)

    (box,) = document["bodies"]
    assert box["path"] == "Links/box" and box["name"] == "box"
    position = _block(data, box["position"])
    assert np.allclose(position[0], [0.0, 0.0, 0.1], atol=1e-6)
    assert np.allclose(position[-1], [0.0, 0.0, 0.11], atol=1e-6)
    quat = _block(data, box["quaternion_xyzw"])
    assert np.allclose(quat[0], [0, 0, 0, 1], atol=1e-6)
    assert np.allclose(quat[-1], [0, 0, np.sin(0.1), np.cos(0.1)], atol=1e-6)

    cloth, plush = document["deformables"]
    nodes = _positions(data, cloth["nodes"])
    assert nodes.shape == (31, 25, 3)
    # int16 per axis: within half a step of extent / 65534.
    assert np.allclose(nodes[0], _cloth_grid(), atol=5e-6)
    assert np.allclose(nodes[-1][:, 2], 0.05 - 0.01 * 120 / 121, atol=5e-6)
    sheet, label = cloth["meshes"]
    assert sheet["path"] == "" and sheet["follow"] == "barycentric"
    assert _block(data, sheet["indices"]).shape == (25, 1)
    assert label["path"] == "Decorations/label/mesh" and label["follow"] == "offset"
    assert np.allclose(_block(data, label["rest_points"]), [[0.1, 0.1, 0.051]], atol=1e-6)

    assert plush["kind"] == "volume"
    (visual,) = plush["meshes"]
    assert visual["path"] == "Visual" and visual["follow"] == "barycentric"
    indices = _block(data, visual["indices"]).astype(int)
    weights = _block(data, visual["weights"])
    plush_nodes = _positions(data, plush["nodes"])
    placed = np.einsum("pk,pkc->pc", weights, plush_nodes[-1][indices])
    scale = 1.0 + 0.1 * 120 / 121
    assert np.allclose(placed, [TET_NODES.mean(0) * scale, TET_NODES[1] * scale], atol=2e-5)

    (water,) = document["liquids"]
    assert water["path"] == "Liquids/Particles/water" and water["container"] == "Links/box"
    assert water["spacing_m"] == 0.006
    particles = _positions(data, water["particles"])
    assert particles.shape == (31, 1, 3)
    # Liquid samples at 60 Hz, picked at or after each playback frame.
    assert np.allclose(particles[1][0], [0.0, 0.0, 0.052], atol=5e-6)
    grip = _block(data, document["grip"]["position"])
    assert np.allclose(grip[-1], [0.0, 0.0, 0.16], atol=1e-6)


def test_a_large_run_is_thinned_below_the_budget(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _write_run(run_dir, frames=301, hz=30.0)
    render = tmp_path / "model.usda"
    _write_render_usd(render)
    document = convert_run(run_dir, render, tmp_path / "out", budget_bytes=12_000)
    assert document["bin_bytes"] <= 12_000 or document["fps"] >= 10.0
    assert document["fps"] < 30.0
    assert document["duration_s"] == 10.0


def test_non_finite_samples_repeat_the_previous_frame(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    trajectory = _write_run(run_dir, frames=31, hz=30.0)
    trajectory.body_pos[10:] = np.nan
    trajectory.save(run_dir / "traj.npz")
    render = tmp_path / "model.usda"
    _write_render_usd(render)
    document = convert_run(run_dir, render, tmp_path / "out")
    data = (tmp_path / "out" / PLAYBACK_BIN).read_bytes()
    position = _block(data, document["bodies"][0]["position"])
    assert np.isfinite(position).all()
    assert np.allclose(position[-1], position[9])


def _respec(run_dir: Path, **changes: Any) -> None:
    spec = json.loads((run_dir / "input.json").read_text())
    spec.update(changes)
    (run_dir / "input.json").write_text(json.dumps(spec))


def test_fixtures_are_drawn_in_the_asset_frame(tmp_path: Path) -> None:
    render = tmp_path / "model.usda"
    _write_render_usd(render)
    # hang: a static bar along world Y, and the hand's grip point.
    hang = tmp_path / "hang"
    _write_run(hang)
    bar = {"kind": "bar", "center_m": [0.0, 0.3, 0.4], "radius_m": 0.01, "length_m": 0.5}
    _respec(hang, probe={"id": "hang"}, action={"props": [bar]})
    document = convert_run(hang, render, tmp_path / "out_hang")
    (fixture,) = document["fixtures"]
    assert fixture["shape"] == "cylinder" and fixture["height_m"] == 0.5
    expected = (np.array(bar["center_m"]) - TRANSLATION) @ ROT
    assert np.allclose(fixture["position_m"], expected, atol=1e-9)
    # Local Z turned onto world Y, then into the asset frame (turned -90 degrees about z).
    turn = np.array(fixture["orientation_xyzw"])
    x, y, z, w = turn
    local_z = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    assert np.allclose(local_z, np.array([0.0, 1.0, 0.0]) @ ROT, atol=1e-9)
    assert document["grip"] is not None and document["rest_copy"] is None

    # place_in: the grip track is the dropped block's centre, not a hand.
    place = tmp_path / "place"
    _write_run(place)
    block = {"kind": "block", "center_m": [0.0, 0.0, 0.3], "size_m": 0.03}
    _respec(place, probe={"id": "place_in"}, action={"props": [block]})
    document = convert_run(place, render, tmp_path / "out_place")
    (cube,) = document["fixtures"]
    assert cube["shape"] == "box" and cube["size_m"] == [0.03] * 3 and "position" in cube
    assert document["grip"] is None

    # liquid_carry_pour: the tray and the resting copy A.
    pour = tmp_path / "pour"
    _write_run(pour)
    copy_a = {"translation_m": [0.3, 0.1, 0.02], "orientation_xyzw": QUAT.tolist()}
    tray = {"boxes": [[[0.5, 0.0, 0.01], [0.2, 0.2, 0.02]]]}
    _respec(
        pour,
        probe={"id": "liquid_carry_pour"},
        action={"kind": "liquid", "copies": {"A": copy_a}, "tray": tray},
    )
    document = convert_run(pour, render, tmp_path / "out_pour")
    assert [f["name"] for f in document["fixtures"]] == ["tray0"]
    assert np.allclose(document["rest_copy"]["translation_m"], [0.0, -0.3, 0.0], atol=1e-9)
    assert np.allclose(document["rest_copy"]["orientation_xyzw"], [0, 0, 0, 1], atol=1e-9)
    assert document["grip"] is None
