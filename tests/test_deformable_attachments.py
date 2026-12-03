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

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from usdcraft.simulation.attachments import (
    ELEMENT_FILTER,
    VTX_TET,
    apply_deformable_solver_iterations,
    drop_deep_extrapolation,
    filter_rigid_bodies,
)

ITERATIONS = "physxDeformableBody:solverPositionIterationCount"
PAIR_UPDATES = "physxDeformableBody:collisionPairUpdateFrequency"


def test_element_filters_name_the_rigid_body_of_a_collider_source() -> None:
    # The layout PhysX's auto attachment leaves under an exported punching bag: one filter per
    # collider of the rigid carrier, sourced from the bag's collision mesh and that collider.
    stage = Usd.Stage.CreateInMemory()
    carrier = UsdGeom.Xform.Define(stage, "/Asset/Links/carrier").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(carrier)
    hook = UsdGeom.Mesh.Define(stage, "/Asset/Links/carrier/Collisions/hook/Geom/mesh").GetPrim()
    UsdPhysics.CollisionAPI.Apply(hook)
    bag = UsdGeom.Xform.Define(stage, "/Asset/Links/bag").GetPrim()
    bag.AddAppliedSchema("OmniPhysicsDeformableBodyAPI")
    UsdGeom.Mesh.Define(stage, "/Asset/Links/bag/Collision")
    stage.DefinePrim("/Asset/Attachments/sewn", "Scope")
    sources = {
        "element_filter_0": hook.GetPath(),
        "element_filter_1": carrier.GetPath(),
    }
    for name, other in sources.items():
        prim = stage.DefinePrim(f"/Asset/Attachments/sewn/{name}", ELEMENT_FILTER)
        prim.CreateRelationship("omniphysics:src0").SetTargets(["/Asset/Links/bag/Collision"])
        prim.CreateRelationship("omniphysics:src1").SetTargets([other])

    changed = filter_rigid_bodies(stage, "/Asset/Attachments/sewn")

    assert changed == ["/Asset/Attachments/sewn/element_filter_0"]
    for name in sources:
        prim = stage.GetPrimAtPath(f"/Asset/Attachments/sewn/{name}")
        assert [str(p) for p in prim.GetRelationship("omniphysics:src0").GetTargets()] == [
            "/Asset/Links/bag/Collision"
        ]
        assert [str(p) for p in prim.GetRelationship("omniphysics:src1").GetTargets()] == [
            "/Asset/Links/carrier"
        ]


def test_solver_settings_are_re_authored_on_the_open_stage() -> None:
    # Isaac Sim 6.0.1 reads neither value from the loaded asset file, only from the open stage.
    asset = Sdf.Layer.CreateAnonymous()
    asset_stage = Usd.Stage.Open(asset)
    towel = UsdGeom.Xform.Define(asset_stage, "/Asset/Links/towel").GetPrim()
    towel.CreateAttribute(PAIR_UPDATES, Sdf.ValueTypeNames.Int).Set(4)
    wall = UsdGeom.Xform.Define(asset_stage, "/Asset/Links/wall").GetPrim()
    wall.CreateAttribute(ITERATIONS, Sdf.ValueTypeNames.Int).Set(128)
    stage = Usd.Stage.CreateInMemory()
    stage.GetRootLayer().subLayerPaths.append(asset.identifier)

    applied = apply_deformable_solver_iterations(stage, "/Asset")

    assert applied == {"/Asset/Links/wall": 128}
    opened = stage.GetRootLayer()
    assert opened.GetAttributeAtPath(f"/Asset/Links/towel.{PAIR_UPDATES}").default == 4
    assert opened.GetAttributeAtPath(f"/Asset/Links/wall.{ITERATIONS}").default == 128


def test_pins_deep_outside_their_tetrahedron_are_dropped() -> None:
    # PhysX's barycentric layout: three coordinates, the fourth is one minus their sum.
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/Asset/Attachments/nori", "Scope")
    pins = stage.DefinePrim("/Asset/Attachments/nori/vtx_tet_0", VTX_TET)
    coords = [(0.25, 0.25, 0.25), (-0.05, 0.5, 0.5), (-0.3, 0.6, 0.6), (0.5, 0.5, 0.15)]
    pins.CreateAttribute("omniphysics:vtxIndicesSrc0", Sdf.ValueTypeNames.IntArray).Set(
        [10, 11, 12, 13]
    )
    pins.CreateAttribute("omniphysics:tetIndicesSrc1", Sdf.ValueTypeNames.IntArray).Set(
        [0, 1, 2, 3]
    )
    pins.CreateAttribute("omniphysics:tetCoordsSrc1", Sdf.ValueTypeNames.Float3Array).Set(
        [Gf.Vec3f(*c) for c in coords]
    )

    assert drop_deep_extrapolation(stage, "/Asset/Attachments/nori") == 2

    assert list(pins.GetAttribute("omniphysics:vtxIndicesSrc0").Get()) == [10, 11]
    assert list(pins.GetAttribute("omniphysics:tetIndicesSrc1").Get()) == [0, 1]
    kept = pins.GetAttribute("omniphysics:tetCoordsSrc1").Get()
    assert [tuple(round(x, 2) for x in c) for c in kept] == [(0.25, 0.25, 0.25), (-0.05, 0.5, 0.5)]
