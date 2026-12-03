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
from pxr import Usd, UsdGeom, UsdPhysics

from sdk import ArticulatedObject, Cylinder, Inertial, RigidBodyProperties
from sdk._core._usd_backend_layers import cylinder_hull_pieces
from sdk._core._usd_export import export_object_to_usd


@pytest.mark.parametrize(
    ("radius", "height", "pieces"),
    [
        # Cooked in Isaac Sim 6.0.1: a 6 mm hull 1.12 m long has extent/radius ratio 100.2 and
        # does not collide with cloth; 1.00 m stays one piece.
        (0.006, 1.12, 2),
        (0.006, 1.0, 1),
        (0.01, 0.1, 1),
        # A thin rail cooks to a near-triangular section (ratio 101.1 at 0.18 m).
        (0.00075, 0.18, 3),
        # A thin disc is not oblong along its axis.
        (0.0185, 0.0005, 1),
    ],
)
def test_cylinder_hull_pieces(radius: float, height: float, pieces: int) -> None:
    assert cylinder_hull_pieces(radius, height) == pieces


def _rod(tmp_path: Path, length: float) -> Usd.Stage:
    model = ArticulatedObject("rod")
    shape = Cylinder(radius=0.006, length=length)
    body = model.part(
        "body",
        inertial=Inertial.from_geometry(shape, mass=0.3),
        rigid_body=RigidBodyProperties(physics_material="aluminum"),
    )
    model.physics_material("aluminum", static_friction=0.25, dynamic_friction=0.18)
    body.visual(shape, name="stock")
    result = export_object_to_usd(model, tmp_path / "out")
    return Usd.Stage.Open(result.usdc_path.as_posix())


def test_slender_cylinder_collider_is_split_into_abutting_hulls(tmp_path: Path) -> None:
    physx = _rod(tmp_path, 1.12)
    collisions = "/Asset/Links/body/Collisions/stock"
    assert not physx.GetPrimAtPath(f"{collisions}/Geom").IsActive()
    material = (
        physx.GetPrimAtPath(f"{collisions}/Geom")
        .GetRelationship("material:binding:physics")
        .GetTargets()
    )
    spans = []
    for name in ("GeomHull", "GeomHull1"):
        hull = physx.GetPrimAtPath(f"{collisions}/{name}")
        assert hull.IsA(UsdGeom.Mesh) and hull.HasAPI(UsdPhysics.CollisionAPI)
        assert UsdPhysics.MeshCollisionAPI(hull).GetApproximationAttr().Get() == "convexHull"
        assert hull.GetRelationship("material:binding:physics").GetTargets() == material
        points = UsdGeom.Mesh(hull).GetPointsAttr().Get()
        assert len(points) == 64
        assert max((p[0] ** 2 + p[1] ** 2) ** 0.5 for p in points) == pytest.approx(0.006)
        spans.append((min(p[2] for p in points), max(p[2] for p in points)))
    assert not physx.GetPrimAtPath(f"{collisions}/GeomHull2").IsValid()
    assert spans == [
        (pytest.approx(-0.56), pytest.approx(0.0, abs=1e-7)),
        (pytest.approx(0.0, abs=1e-7), pytest.approx(0.56)),
    ]
