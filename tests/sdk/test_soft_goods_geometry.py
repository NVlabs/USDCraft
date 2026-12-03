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

import math

import numpy as np
import pytest
import trimesh

from sdk import (
    BoxGeometry,
    SphereGeometry,
    boolean_difference,
    boolean_intersection,
    project_uvs,
    rounded_slab_geometry,
    warp_geometry,
)

FOOTPRINT = [
    (0.000, 0.000),
    (0.008, 0.024),
    (0.035, 0.029),
    (0.075, 0.029),
    (0.110, 0.033),
    (0.138, 0.030),
    (0.150, 0.010),
    (0.148, -0.012),
    (0.130, -0.030),
    (0.095, -0.031),
    (0.055, -0.027),
    (0.020, -0.027),
    (0.006, -0.020),
]


def as_trimesh(geometry) -> trimesh.Trimesh:
    return trimesh.Trimesh(np.asarray(geometry.vertices), np.asarray(geometry.faces), process=False)


def test_rounded_slab_is_a_closed_slab_of_the_outline() -> None:
    slab = as_trimesh(rounded_slab_geometry(FOOTPRINT, 0.02, edge_radius=0.005))
    assert slab.is_watertight and slab.is_winding_consistent and slab.volume > 0
    low, high = slab.bounds
    assert high[2] - low[2] == pytest.approx(0.02)
    assert low[0] == pytest.approx(0.0, abs=0.003) and high[0] == pytest.approx(0.15, abs=0.003)
    # Rounded rims take volume off a straight extrusion of the same outline.
    square = [(0.0, 0.0), (0.1, 0.0), (0.1, 0.1), (0.0, 0.1)]
    sharp = as_trimesh(rounded_slab_geometry(square, 0.01, edge_radius=0.0, smooth=False))
    round_ = as_trimesh(rounded_slab_geometry(square, 0.01, edge_radius=0.004, smooth=False))
    assert sharp.volume == pytest.approx(0.1 * 0.1 * 0.01, rel=1e-6)
    assert round_.volume < sharp.volume


def test_rounded_slab_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="at least three"):
        rounded_slab_geometry([(0.0, 0.0), (1.0, 0.0)], 0.01, edge_radius=0.0)
    with pytest.raises(ValueError, match="half the thickness"):
        rounded_slab_geometry(FOOTPRINT, 0.01, edge_radius=0.006)
    tiny = [(0.0, 0.0), (0.004, 0.0), (0.004, 0.004), (0.0, 0.004)]
    with pytest.raises(ValueError, match="tightest corner"):
        rounded_slab_geometry(tiny, 0.01, edge_radius=0.004, smooth=False)


def test_warp_moves_vertices_and_keeps_faces_and_uvs() -> None:
    slab = project_uvs(rounded_slab_geometry(FOOTPRINT, 0.02, edge_radius=0.004), mode="box")
    bent = warp_geometry(slab, lambda x, y, z: (x, y, z + 0.5 * max(0.0, x - 0.1) ** 2))
    assert bent.faces == slab.faces and bent.uvs == slab.uvs
    assert np.asarray(bent.vertices)[:, 2].max() > np.asarray(slab.vertices)[:, 2].max()
    assert as_trimesh(bent).is_watertight
    with pytest.raises(ValueError, match="finite"):
        warp_geometry(slab, lambda x, y, z: (x, y, math.nan))


def test_a_mirroring_warp_keeps_the_mesh_facing_outward() -> None:
    square = [(0.0, 0.0), (0.1, 0.0), (0.1, 0.05), (0.0, 0.05)]
    slab = rounded_slab_geometry(square, 0.02, edge_radius=0.0, smooth=False)
    standing = as_trimesh(warp_geometry(slab, lambda x, y, z: (x, z, y)))
    assert standing.is_winding_consistent and standing.volume > 0
    assert standing.extents == pytest.approx([0.1, 0.02, 0.05])


def test_project_uvs_spans_the_longest_side() -> None:
    sphere = SphereGeometry(0.03).scale(2.0, 1.0, 1.0)
    for mode in ("box", "planar"):
        uvs = np.asarray(project_uvs(sphere, mode=mode).uvs)
        assert uvs.shape == (len(sphere.vertices), 2)
        assert uvs.min() >= 0.0 and uvs.max() <= 1.0 + 1e-9
    assert sphere.uvs is None


def test_booleans_on_curved_meshes_keep_manifold_triangles() -> None:
    outer = SphereGeometry(1.0, width_segments=64, height_segments=32).scale(0.095, 0.08, 0.1)
    inner = SphereGeometry(1.0, width_segments=64, height_segments=32).scale(0.0925, 0.0775, 0.0975)
    below = BoxGeometry((0.4, 0.4, 0.2)).translate(0.0, 0.0, -0.1)
    crown = boolean_difference(
        boolean_difference(outer, inner, merge_planar_faces=False), below, merge_planar_faces=False
    )
    mesh = as_trimesh(crown)
    assert mesh.is_watertight and mesh.volume > 0
    assert np.asarray(crown.vertices)[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    tri = np.asarray(crown.vertices)[np.asarray(crown.faces)]
    areas = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    assert areas.min() > 1e-12
    band = boolean_intersection(crown, BoxGeometry((0.4, 0.4, 0.02)), merge_planar_faces=False)
    assert as_trimesh(band).is_watertight


def _hemisphere_sheet():
    from sdk import MeshGeometry

    sphere = as_trimesh(SphereGeometry(0.05, width_segments=32, height_segments=16))
    keep = sphere.triangles_center[:, 2] > 0
    sheet = trimesh.Trimesh(sphere.vertices, sphere.faces[keep])
    sheet.remove_unreferenced_vertices()
    return MeshGeometry(
        vertices=[tuple(map(float, p)) for p in sheet.vertices],
        faces=[tuple(map(int, f)) for f in sheet.faces],
    )


def test_solidify_closes_an_open_sheet_into_a_shell() -> None:
    from sdk import solidify_geometry

    shell = as_trimesh(solidify_geometry(_hemisphere_sheet(), 0.003))
    shell.merge_vertices()
    assert shell.is_watertight and shell.is_winding_consistent
    assert shell.volume == pytest.approx(2 * math.pi * 0.05**2 * 0.003, rel=0.05)
    outward = as_trimesh(solidify_geometry(_hemisphere_sheet(), 0.003, offset=1.0))
    assert outward.bounds[1][2] == pytest.approx(0.053, abs=5e-4)
    with pytest.raises(ValueError, match="offset"):
        solidify_geometry(_hemisphere_sheet(), 0.003, offset=2.0)


def test_mirror_and_arrays_place_copies() -> None:
    from sdk import array_geometry, mirror_geometry, radial_array_geometry

    stud = BoxGeometry((0.01, 0.01, 0.01)).translate(0.05, 0.0, 0.0)
    both = as_trimesh(mirror_geometry(stud, axis="x"))
    assert both.bounds[0][0] == pytest.approx(-0.055) and both.volume == pytest.approx(2e-6)
    row = array_geometry(stud, 4, step=(0.0, 0.02, 0.0))
    assert np.asarray(row.vertices)[:, 1].max() == pytest.approx(0.065)
    ring = np.asarray(radial_array_geometry(stud, 4).vertices)
    assert ring[:, 0].min() == pytest.approx(-0.055) and ring[:, 1].max() == pytest.approx(0.055)
    arc = np.asarray(radial_array_geometry(stud, 3, angle=math.pi).vertices)
    assert arc[:, 0].min() == pytest.approx(-0.055)  # first and last at the arc's ends


def test_push_moves_only_the_region() -> None:
    from sdk import push_geometry

    sphere = SphereGeometry(0.05, width_segments=32, height_segments=16)
    pushed = np.asarray(
        push_geometry(
            sphere, center=(0.0, 0.0, 0.05), radius=0.03, offset=(0.0, 0.0, 0.01)
        ).vertices
    )
    before = np.asarray(sphere.vertices)
    assert pushed[:, 2].max() == pytest.approx(0.06)
    far = np.linalg.norm(before - [0.0, 0.0, 0.05], axis=1) >= 0.03
    np.testing.assert_allclose(pushed[far], before[far])


def test_pile_sinks_a_closed_body_between_tufts() -> None:
    from sdk import pile_geometry

    body = SphereGeometry(0.03, width_segments=24, height_segments=16)
    piled = as_trimesh(pile_geometry(body, pile=0.0012, edge=0.0015, seed=3))
    radius = np.linalg.norm(piled.vertices, axis=1)
    assert piled.is_watertight
    assert len(piled.faces) > 10 * len(body.faces)  # refined to about 1.5 mm
    assert radius.max() <= 0.0301 and radius.min() >= 0.0301 - 0.0012 - 5e-4
    assert np.std(radius) > 1e-4  # tufts, not a uniform shrink
    with pytest.raises(ValueError, match="triangles"):
        pile_geometry(SphereGeometry(0.5), edge=0.0005)


def test_a_warped_or_pushed_mesh_stays_moved_through_later_booleans() -> None:
    from sdk import boolean_difference, boolean_union, push_geometry

    box = BoxGeometry((0.1, 0.1, 0.1))
    cut = boolean_difference(box, SphereGeometry(0.03), merge_planar_faces=False)
    moved = warp_geometry(cut, lambda x, y, z: (x + 0.5, y, z))
    joined = boolean_union(moved, box, merge_planar_faces=False)
    assert np.asarray(joined.vertices)[:, 0].max() == pytest.approx(0.55)
    pushed = push_geometry(
        SphereGeometry(0.05), center=(0.0, 0.0, 0.05), radius=0.03, offset=(0.0, 0.0, 0.02)
    )
    joined = boolean_union(pushed, BoxGeometry((0.01, 0.01, 0.01)), merge_planar_faces=False)
    assert np.asarray(joined.vertices)[:, 2].max() == pytest.approx(0.07)
