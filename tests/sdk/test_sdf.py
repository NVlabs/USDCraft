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

from math import pi

import pytest

from sdk import (
    mesh_from_sdf,
    sdf_box,
    sdf_capsule,
    sdf_cylinder,
    sdf_ellipsoid,
    sdf_sphere,
    sdf_torus,
)


def _bounds(geometry):
    xs = [v[0] for v in geometry.vertices]
    ys = [v[1] for v in geometry.vertices]
    zs = [v[2] for v in geometry.vertices]
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def test_sphere_meshes_to_expected_size() -> None:
    geometry = mesh_from_sdf(sdf_sphere(0.05), edge_length=0.004)

    assert len(geometry.faces) > 100
    mins, maxs = _bounds(geometry)
    assert maxs[0] - mins[0] == pytest.approx(0.1, abs=0.005)
    assert maxs[2] - mins[2] == pytest.approx(0.1, abs=0.005)


def test_primitive_distances_have_correct_signs() -> None:
    cases = [
        (sdf_sphere(0.05), (0.0, 0.0, 0.0), (0.1, 0.0, 0.0)),
        (sdf_box((0.1, 0.1, 0.1)), (0.0, 0.0, 0.0), (0.1, 0.0, 0.0)),
        (sdf_cylinder(0.04, 0.1), (0.0, 0.0, 0.0), (0.0, 0.0, 0.1)),
        (sdf_capsule(0.1, 0.02), (0.0, 0.0, 0.0), (0.05, 0.0, 0.0)),
        (sdf_torus(0.05, 0.01), (0.05, 0.0, 0.0), (0.0, 0.0, 0.0)),
        (sdf_ellipsoid((0.05, 0.04, 0.03)), (0.0, 0.0, 0.0), (0.06, 0.0, 0.0)),
    ]
    for field, inside, outside in cases:
        assert field(*inside) < 0.0
        assert field(*outside) > 0.0


def test_smooth_union_bridges_the_seam() -> None:
    a = sdf_sphere(0.03)
    b = sdf_sphere(0.03).translate(0.05, 0.0, 0.0)
    hard = a.union(b)
    soft = a.smooth_union(b, 0.02)

    # At the seam midpoint the smooth blend is fuller (more negative).
    seam = (0.025, 0.0, 0.025)
    assert soft(*seam) < hard(*seam)

    geometry = mesh_from_sdf(soft, edge_length=0.003)
    assert len(geometry.faces) > 100


def test_difference_and_shell() -> None:
    hollow = sdf_sphere(0.05).shell(0.006)
    assert hollow(0.0, 0.0, 0.0) > 0.0  # core removed
    assert hollow(0.05, 0.0, 0.0) < 0.0  # wall is solid

    cut = sdf_box((0.1, 0.1, 0.1)).difference(sdf_sphere(0.04))
    assert cut(0.0, 0.0, 0.0) > 0.0
    assert cut(0.049, 0.049, 0.049) < 0.0


def test_transforms_move_field_and_bounds() -> None:
    moved = sdf_sphere(0.02).translate(0.1, 0.0, 0.0)
    assert moved(0.1, 0.0, 0.0) < 0.0
    assert moved(0.0, 0.0, 0.0) > 0.0
    assert moved.bounds[0][0] == pytest.approx(0.08)

    scaled = sdf_sphere(0.02).scale(2.0)
    assert scaled(0.039, 0.0, 0.0) < 0.0
    assert scaled(0.041, 0.0, 0.0) > 0.0

    rotated = sdf_cylinder(0.01, 0.1).rotate_y(pi / 2.0)
    assert rotated(0.04, 0.0, 0.0) < 0.0  # axis now along X
    assert rotated(0.0, 0.0, 0.04) > 0.0


def test_mesh_from_sdf_rejects_empty_field() -> None:
    nothing = sdf_sphere(0.01).intersection(sdf_sphere(0.01).translate(1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="no solid"):
        mesh_from_sdf(nothing, edge_length=0.005)


def test_parameter_validation() -> None:
    with pytest.raises(ValueError, match="radius"):
        sdf_sphere(0.0)
    with pytest.raises(ValueError, match="radius"):
        sdf_box((0.1, 0.1, 0.1), radius=0.06)
    with pytest.raises(ValueError, match="k"):
        sdf_sphere(0.01).smooth_union(sdf_sphere(0.01), 0.0)
    with pytest.raises(ValueError, match="edge_length"):
        mesh_from_sdf(sdf_sphere(0.01), edge_length=0.0)


def test_vectorised_fields_match_the_scalar_field() -> None:
    import math

    import numpy as np

    from sdk import sdf_box, sdf_capsule, sdf_cylinder, sdf_ellipsoid, sdf_sphere, sdf_torus

    field = (
        sdf_ellipsoid((0.09, 0.05, 0.04))
        .shell(0.003)
        .smooth_union(sdf_torus(0.05, 0.01).rotate_y(0.7).translate(0.01, 0.02, 0.0), 0.01)
        .difference(sdf_box((0.08, 0.05, 0.03), radius=0.005).rotate_x(0.3))
        .smooth_difference(sdf_capsule(0.06, 0.02).rotate_z(1.1), 0.005)
        .round(0.001)
        .scale(1.3)
        .intersection(sdf_sphere(0.1))
        .smooth_intersection(sdf_cylinder(0.06, 0.16).translate(0.0, 0.0, 0.02), 0.004)
    )
    points = np.random.default_rng(0).uniform(-0.12, 0.12, (2000, 3))
    scalar = np.array([field(*p) for p in points])
    assert field._vfn is not None
    np.testing.assert_allclose(field._vfn(points), scalar, atol=1e-12)
    assert not math.isnan(float(field._vfn(points).sum()))


def test_a_field_too_large_to_sample_keeps_the_point_by_point_path(monkeypatch) -> None:
    import sdk._core._mesh.sdf as sdf_module
    from sdk import mesh_from_sdf, sdf_sphere

    sampled = []
    real = sdf_module._sampled_field
    monkeypatch.setattr(sdf_module, "_MAX_SAMPLED_POINTS", 1000)
    monkeypatch.setattr(sdf_module, "_sampled_field", lambda *a: sampled.append(a) or real(*a))
    mesh = mesh_from_sdf(sdf_sphere(0.02), edge_length=0.004)
    assert not sampled and len(mesh.faces) > 0


def test_a_field_too_large_for_finer_grids_samples_at_the_edge_length(monkeypatch) -> None:
    import numpy as np
    import trimesh

    import sdk._core._mesh.sdf as sdf_module
    from sdk import Sdf, mesh_from_sdf, sdf_sphere

    sphere = sdf_sphere(0.02)
    exact = mesh_from_sdf(Sdf(sphere._fn, sphere.bounds), edge_length=0.004)
    spacings = []
    real = sdf_module._sampled_field
    # The 48 mm box holds 1728 points at the 4 mm edge and 13824 at half of it.
    monkeypatch.setattr(sdf_module, "_MAX_SAMPLED_POINTS", 2000)
    monkeypatch.setattr(
        sdf_module, "_sampled_field", lambda vfn, b, s: spacings.append(s) or real(vfn, b, s)
    )
    sampled = mesh_from_sdf(sphere, edge_length=0.004)
    assert spacings == [pytest.approx(0.004)]
    a, b = (
        trimesh.Trimesh(np.asarray(g.vertices), np.asarray(g.faces), process=False)
        for g in (exact, sampled)
    )
    assert b.is_watertight
    assert b.volume == pytest.approx(a.volume, rel=0.03)
