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

import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from usdcraft.simulation.eval import run, screen

CORNERS = [(x, y, z) for z in (-0.1, 0.1) for y in (-0.1, 0.1) for x in (-0.1, 0.1)]
QUADS = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]


def _box(stage: Usd.Stage, path: str, collider: bool = True) -> None:
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*c) for c in CORNERS])
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr([i for q in QUADS for i in q])
    if collider:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())


def _asset(
    path: Path, *, collider: bool = True, loose: bool = False, gap: float | None = None
) -> Path:
    """One or two 0.2 m blocks resting on z = 0; ``gap`` joins two with a joint off by that."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Asset").GetPrim())
    for name, x in (("a", 0.0), ("b", 0.2)) if gap is not None else (("a", 0.0),):
        body = UsdGeom.Xform.Define(stage, f"/Asset/Links/{name}")
        body.AddTranslateOp().Set(Gf.Vec3d(x, 0, 0.1))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(1.0)
        _box(stage, f"/Asset/Links/{name}/collider", collider)
    if loose:
        cover = UsdGeom.Xform.Define(stage, "/Asset/Visuals")
        cover.AddScaleOp().Set(Gf.Vec3f(1.2, 1.2, 1.2))
        _box(stage, "/Asset/Visuals/cover", collider=False)
    if gap is not None:
        joint = UsdPhysics.FixedJoint.Define(stage, "/Asset/Joints/weld")
        joint.CreateBody0Rel().SetTargets(["/Asset/Links/a"])
        joint.CreateBody1Rel().SetTargets(["/Asset/Links/b"])
        joint.CreateLocalPos0Attr(Gf.Vec3f(0.1, 0, 0))
        joint.CreateLocalPos1Attr(Gf.Vec3f(-0.1 + gap, 0, 0))
    stage.Save()
    return path


def _fired(path: Path) -> set[str]:
    return {f["criterion"] for f in screen.screen(path)["findings"]}


def test_a_sound_block_raises_nothing(tmp_path: Path) -> None:
    result = screen.screen(_asset(tmp_path / "block.usda"))
    assert result["findings"] == []
    assert {"F2_collider_budget", "F5_rest_tips_over", "G1_load_no_collider"} <= set(
        result["evaluated"]
    )


def test_load_criteria_find_a_body_without_collider_and_loose_geometry(tmp_path: Path) -> None:
    assert "G1_load_no_collider" in _fired(_asset(tmp_path / "bare.usda", collider=False))
    loose = screen.screen(_asset(tmp_path / "loose.usda", loose=True))
    assert [f["criterion"] for f in loose["findings"]] == ["G1_load_unsimulated"]
    assert loose["measures"]["G1_load_unsimulated"] > screen.UNSIMULATED_SHARE


@pytest.mark.parametrize(("gap", "fires"), [(0.0, False), (0.02, True)])
def test_joint_frames_apart_at_rest_fire_past_one_millimetre(
    tmp_path: Path, gap: float, fires: bool
) -> None:
    result = screen.screen(_asset(tmp_path / "pair.usda", gap=gap))
    assert result["measures"]["G2_initial_joint_gap"] == pytest.approx(gap, abs=1e-6)
    assert ("G2_initial_joint_gap" in {f["criterion"] for f in result["findings"]}) is fires


def test_the_eval_launcher_runs_the_screen(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run.main(["screen", str(_asset(tmp_path / "bare.usda", collider=False))]) == 0
    assert "G1_load_no_collider" in capsys.readouterr().out
