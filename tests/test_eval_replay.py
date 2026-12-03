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

from pxr import Usd, UsdGeom, UsdPhysics


def test_replay_copy_drops_physics_and_joints(tmp_path: Path) -> None:
    from usdcraft.simulation.eval import _replay_video as replay

    source = tmp_path / "asset.usda"
    stage = Usd.Stage.CreateNew(str(source))
    body = UsdGeom.Xform.Define(stage, "/Asset/body").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    shape = UsdGeom.Cube.Define(stage, "/Asset/body/shape").GetPrim()
    UsdPhysics.CollisionAPI.Apply(shape)
    UsdPhysics.RevoluteJoint.Define(stage, "/Asset/hinge")
    stage.GetRootLayer().Save()

    target = tmp_path / "visual.usda"
    replay.visual_copy(str(source), target)
    copy = Usd.Stage.Open(str(target))
    assert not copy.GetPrimAtPath("/Asset/hinge")
    assert copy.GetPrimAtPath("/Asset/body/shape").IsA(UsdGeom.Cube)
    for prim in copy.Traverse():
        assert not any("Physics" in s for s in prim.GetAppliedSchemas())


def test_replay_embedding_follows_the_tetrahedra() -> None:
    import numpy as np

    from usdcraft.simulation.eval import _replay_video as replay
    from usdcraft.simulation.eval.trajectory import DeformableTrack

    rest = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
    moved = rest * 2.0 + [0.0, 0.0, 1.0]
    track = DeformableTrack("v", np.stack([rest, moved]), tetrahedra=np.array([[0, 1, 2, 3]]))
    points = np.array([[0.1, 0.2, 0.3], [0.25, 0.25, 0.25]])
    tet, weights = replay.embedding(points, track)
    assert np.allclose(weights.sum(1), 1.0)
    placed = np.einsum("ij,ijk->ik", weights, moved[tet])
    assert np.allclose(placed, points * 2.0 + [0.0, 0.0, 1.0])
