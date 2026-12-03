# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This file is derived from Articraft (https://github.com/mattzh72/articraft),
# copyright the Articraft contributors, licensed under the Apache License, Version 2.0,
# and has been modified by NVIDIA.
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

import hashlib
import logging
from math import pi
from pathlib import Path

import pytest

import sdk
from sdk._core import mesh as mesh_module
from sdk._core._mesh import tube_network as tube_network_module
from sdk._core.assets import AssetSession, activate_asset_session


def _bounds(
    geom: sdk.MeshGeometry,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    xs = [v[0] for v in geom.vertices]
    ys = [v[1] for v in geom.vertices]
    zs = [v[2] for v in geom.vertices]
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def _managed_mesh_suffix(geometry: sdk.MeshGeometry) -> str:
    return hashlib.sha256(geometry.to_obj().encode("utf-8")).hexdigest()[:12]


def _polygon_area(profile: list[tuple[float, float]]) -> float:
    return 0.5 * sum(
        x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(profile, profile[1:] + profile[:1])
    )


def _point_in_triangle_2d(
    point: tuple[float, float],
    triangle: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
) -> bool:
    def cross(
        a: tuple[float, float],
        b: tuple[float, float],
        c: tuple[float, float],
    ) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    a, b, c = triangle
    signs = (cross(a, b, point), cross(b, c, point), cross(c, a, point))
    return all(value >= -1e-12 for value in signs) or all(value <= 1e-12 for value in signs)


def _cap_covers_point(
    geometry: sdk.MeshGeometry,
    point: tuple[float, float],
    z: float,
) -> bool:
    for face in geometry.faces:
        vertices = [geometry.vertices[index] for index in face]
        if not all(vertex[2] == pytest.approx(z, abs=1e-12) for vertex in vertices):
            continue
        triangle = tuple((vertex[0], vertex[1]) for vertex in vertices)
        if _point_in_triangle_2d(point, triangle):
            return True
    return False


def _load_exported_mesh(mesh_path: str | Path):
    import trimesh

    return trimesh.load_mesh(mesh_path, force="mesh")


def _assert_clean_export(
    tmp_path: Path,
    geometry: sdk.MeshGeometry,
    logical_name: str,
):
    session = AssetSession(tmp_path)
    with activate_asset_session(session):
        mesh = sdk.mesh_from_geometry(geometry, logical_name)

    exported = _load_exported_mesh(mesh.materialized_path)
    assert exported.is_watertight
    assert exported.body_count == 1
    assert len(exported.split(only_watertight=False)) == 1
    return exported


def _build_wheel_geometry(*, center: bool = True) -> sdk.MeshGeometry:
    return sdk.WheelGeometry(
        0.080,
        0.026,
        rim=sdk.WheelRim(
            inner_radius=0.056,
            flange_height=0.006,
            flange_thickness=0.003,
        ),
        hub=sdk.WheelHub(
            radius=0.020,
            width=0.020,
            cap_style="protruding",
            bolt_pattern=sdk.BoltPattern(
                count=3,
                circle_diameter=0.026,
                hole_diameter=0.003,
            ),
        ),
        face=sdk.WheelFace(dish_depth=0.003, front_inset=0.002, rear_inset=0.001),
        spokes=sdk.WheelSpokes(
            style="straight",
            count=3,
            thickness=0.003,
            window_radius=0.008,
        ),
        bore=sdk.WheelBore(style="round", diameter=0.010),
        center=center,
    )


def _build_tire_geometry(*, center: bool = True) -> sdk.MeshGeometry:
    return sdk.TireGeometry(
        0.100,
        0.034,
        inner_radius=0.074,
        carcass=sdk.TireCarcass(belt_width_ratio=0.66, sidewall_bulge=0.08),
        tread=sdk.TireTread(
            style="circumferential",
            depth=0.004,
            count=2,
            land_ratio=0.58,
        ),
        grooves=(sdk.TireGroove(center_offset=0.0, width=0.004, depth=0.002),),
        sidewall=sdk.TireSidewall(style="rounded", bulge=0.06),
        shoulder=sdk.TireShoulder(width=0.004, radius=0.003),
        center=center,
    )


def test_dome_geometry_builds_closed_hemisphere() -> None:
    geom = sdk.DomeGeometry(0.4, radial_segments=18, height_segments=9)

    assert len(geom.vertices) > 0
    assert len(geom.faces) > 0

    mins, maxs = _bounds(geom)
    assert mins[0] <= -0.39
    assert maxs[0] >= 0.39
    assert mins[1] <= -0.39
    assert maxs[1] >= 0.39
    assert mins[2] >= -1e-9
    assert maxs[2] >= 0.399


def test_dome_geometry_supports_ellipsoidal_radii() -> None:
    geom = sdk.DomeGeometry((0.30, 0.20, 0.10), radial_segments=16, height_segments=8)

    mins, maxs = _bounds(geom)
    assert mins[0] <= -0.29
    assert maxs[0] >= 0.29
    assert mins[1] <= -0.19
    assert maxs[1] >= 0.19
    assert mins[2] >= -1e-9
    assert maxs[2] >= 0.099


def test_capsule_geometry_builds_sphere_capped_cylinder() -> None:
    geom = sdk.CapsuleGeometry(0.05, 0.20, radial_segments=18, height_segments=8)

    assert len(geom.vertices) > 0
    assert len(geom.faces) > 0

    mins, maxs = _bounds(geom)
    assert mins[0] <= -0.049
    assert maxs[0] >= 0.049
    assert mins[1] <= -0.049
    assert maxs[1] >= 0.049
    assert mins[2] <= -0.149
    assert maxs[2] >= 0.149


def test_rotate_supports_arbitrary_axis_rotation() -> None:
    geom = sdk.BoxGeometry((0.20, 0.10, 0.06)).rotate((0.0, 0.0, 1.0), pi / 2.0)

    mins, maxs = _bounds(geom)
    assert mins[0] == pytest.approx(-0.05, abs=1e-9)
    assert maxs[0] == pytest.approx(0.05, abs=1e-9)
    assert mins[1] == pytest.approx(-0.10, abs=1e-9)
    assert maxs[1] == pytest.approx(0.10, abs=1e-9)
    assert mins[2] == pytest.approx(-0.03, abs=1e-9)
    assert maxs[2] == pytest.approx(0.03, abs=1e-9)


def test_rotate_supports_custom_origin() -> None:
    geom = sdk.MeshGeometry(vertices=[(2.0, 0.0, 0.0)], faces=[])

    geom.rotate((0.0, 0.0, 1.0), pi, origin=(1.0, 0.0, 0.0))

    x, y, z = geom.vertices[0]
    assert x == pytest.approx(0.0, abs=1e-9)
    assert y == pytest.approx(0.0, abs=1e-9)
    assert z == pytest.approx(0.0, abs=1e-9)


def test_lathe_geometry_builds_closed_manifold_solid() -> None:
    geom = sdk.LatheGeometry(
        [
            (0.0, -0.20),
            (0.05, -0.20),
            (0.05, 0.20),
            (0.0, 0.20),
        ],
        segments=24,
    )

    mesh_module._manifold_from_geometry(geom, name="lathe")

    mins, maxs = _bounds(geom)
    assert mins[0] <= -0.049
    assert maxs[0] >= 0.049
    assert mins[1] <= -0.049
    assert maxs[1] >= 0.049
    assert mins[2] == pytest.approx(-0.20, abs=1e-6)
    assert maxs[2] == pytest.approx(0.20, abs=1e-6)


def test_lathe_geometry_supports_boolean_difference() -> None:
    outer = sdk.LatheGeometry(
        [
            (0.0, -0.20),
            (0.06, -0.20),
            (0.06, 0.20),
            (0.0, 0.20),
        ],
        segments=28,
    )
    inner = sdk.LatheGeometry(
        [
            (0.0, -0.16),
            (0.03, -0.16),
            (0.03, 0.16),
            (0.0, 0.16),
        ],
        segments=28,
    )

    shell = sdk.boolean_difference(outer, inner)

    mesh_module._manifold_from_geometry(shell, name="lathe_shell")

    mins, maxs = _bounds(shell)
    assert mins[0] <= -0.059
    assert maxs[0] >= 0.059
    assert mins[2] == pytest.approx(-0.20, abs=1e-6)
    assert maxs[2] == pytest.approx(0.20, abs=1e-6)


def test_lathe_geometry_closed_false_preserves_open_surface_mode() -> None:
    geom = sdk.LatheGeometry(
        [
            (0.04, -0.10),
            (0.04, 0.10),
        ],
        segments=20,
        closed=False,
    )

    with pytest.raises(ValueError, match="not a valid manifold solid"):
        mesh_module._manifold_from_geometry(geom, name="open_lathe")


def test_lathe_geometry_from_shell_profiles_supports_flat_lips() -> None:
    geom = sdk.LatheGeometry.from_shell_profiles(
        [
            (0.02, -0.10),
            (0.05, -0.08),
            (0.09, 0.04),
        ],
        [
            (0.00, -0.09),
            (0.03, -0.07),
            (0.07, 0.04),
        ],
        segments=24,
        start_cap="flat",
        end_cap="flat",
    )

    mesh_module._manifold_from_geometry(geom, name="flat_shell")

    mins, maxs = _bounds(geom)
    assert mins[0] <= -0.089
    assert maxs[0] >= 0.089
    assert mins[2] == pytest.approx(-0.10, abs=1e-6)
    assert maxs[2] == pytest.approx(0.04, abs=1e-6)


def test_lathe_geometry_from_shell_profiles_supports_rounded_lips() -> None:
    flat = sdk.LatheGeometry.from_shell_profiles(
        [
            (0.03, -0.14),
            (0.07, -0.10),
            (0.11, 0.00),
        ],
        [
            (0.00, -0.12),
            (0.04, -0.08),
            (0.08, 0.00),
        ],
        segments=28,
        end_cap="flat",
    )
    rounded = sdk.LatheGeometry.from_shell_profiles(
        [
            (0.03, -0.14),
            (0.07, -0.10),
            (0.11, 0.00),
        ],
        [
            (0.00, -0.12),
            (0.04, -0.08),
            (0.08, 0.00),
        ],
        segments=28,
        end_cap="round",
        lip_samples=8,
    )

    mesh_module._manifold_from_geometry(rounded, name="rounded_shell")

    assert len(rounded.vertices) > len(flat.vertices)
    assert len(rounded.faces) > len(flat.faces)

    flat_max_z = max(z for (_x, _y, z) in flat.vertices)
    rounded_max_z = max(z for (_x, _y, z) in rounded.vertices)
    assert rounded_max_z > flat_max_z


def test_mesh_from_geometry_preserves_general_rotation_transform(tmp_path) -> None:
    mesh = sdk.mesh_from_geometry(
        sdk.BoxGeometry((0.20, 0.10, 0.06)).rotate((0.0, 0.0, 1.0), pi / 2.0),
        tmp_path / "assets" / "meshes" / "rotated_box.obj",
    )

    assert mesh.filename == "assets/meshes/rotated_box.obj"
    assert isinstance(mesh.source_geometry, sdk.Box)
    assert mesh.source_transform is not None

    row0, row1, row2, row3 = mesh.source_transform
    assert row0[0] == pytest.approx(0.0, abs=1e-9)
    assert row0[1] == pytest.approx(-1.0, abs=1e-9)
    assert row1[0] == pytest.approx(1.0, abs=1e-9)
    assert row1[1] == pytest.approx(0.0, abs=1e-9)
    assert row2[2] == pytest.approx(1.0, abs=1e-9)
    assert row3 == (0.0, 0.0, 0.0, 1.0)


def test_mesh_from_geometry_uses_managed_logical_names_without_paths() -> None:
    mesh = sdk.mesh_from_geometry(
        sdk.BoxGeometry((0.20, 0.10, 0.06)),
        "door_panel",
    )

    assert mesh.filename == "assets/meshes/door_panel.obj"
    assert mesh.name == "door_panel"
    assert mesh.materialized_path is not None
    assert Path(mesh.materialized_path).exists()


def test_mesh_from_input_uses_managed_input_catalog(tmp_path) -> None:
    inputs_dir = tmp_path / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    (inputs_dir / "plate.obj").write_text(
        "\n".join(
            [
                "o plate",
                "v 0 0 0",
                "v 1 0 0",
                "v 0 1 0",
                "f 1 2 3",
                "",
            ]
        ),
        encoding="utf-8",
    )

    session = AssetSession(tmp_path, inputs_root=inputs_dir)
    with activate_asset_session(session):
        mesh = sdk.mesh_from_input("plate")

    assert mesh.filename == "assets/meshes/plate.obj"
    assert mesh.materialized_path is not None
    assert Path(mesh.materialized_path).exists()


def test_mesh_from_geometry_dedupes_same_logical_name_and_geometry_in_session(tmp_path) -> None:
    session = AssetSession(tmp_path)
    with activate_asset_session(session):
        first = sdk.mesh_from_geometry(sdk.BoxGeometry((0.20, 0.10, 0.06)), "shared_name")
        second = sdk.mesh_from_geometry(sdk.BoxGeometry((0.20, 0.10, 0.06)), "shared_name")

    assert first.filename == "assets/meshes/shared_name.obj"
    assert second.filename == first.filename
    assert second.materialized_path == first.materialized_path


def test_mesh_from_geometry_allocates_suffix_for_same_name_different_geometry_in_session(
    tmp_path,
) -> None:
    base_geometry = sdk.BoxGeometry((0.20, 0.10, 0.06))
    alternate_geometry = sdk.BoxGeometry((0.30, 0.10, 0.06))
    expected_suffix = _managed_mesh_suffix(alternate_geometry)

    session = AssetSession(tmp_path)
    with activate_asset_session(session):
        base_mesh = sdk.mesh_from_geometry(base_geometry, "shared_name")
        alternate_mesh = sdk.mesh_from_geometry(alternate_geometry, "shared_name")

    assert base_mesh.filename == "assets/meshes/shared_name.obj"
    assert alternate_mesh.filename == f"assets/meshes/shared_name--{expected_suffix}.obj"
    assert alternate_mesh.materialized_path is not None
    assert Path(str(alternate_mesh.materialized_path)).exists()


def test_mesh_from_geometry_dedupes_same_slug_and_geometry_across_logical_names(tmp_path) -> None:
    session = AssetSession(tmp_path)
    with activate_asset_session(session):
        first = sdk.mesh_from_geometry(sdk.BoxGeometry((0.20, 0.10, 0.06)), "door panel")
        second = sdk.mesh_from_geometry(sdk.BoxGeometry((0.20, 0.10, 0.06)), "door-panel")

    assert first.filename == "assets/meshes/door-panel.obj"
    assert second.filename == first.filename
    assert second.materialized_path == first.materialized_path
    assert first.name == "door panel"
    assert second.name == "door-panel"


def test_mesh_from_geometry_allocates_suffix_for_same_slug_different_geometry(tmp_path) -> None:
    alternate_geometry = sdk.BoxGeometry((0.30, 0.10, 0.06))
    expected_suffix = _managed_mesh_suffix(alternate_geometry)

    session = AssetSession(tmp_path)
    with activate_asset_session(session):
        base_mesh = sdk.mesh_from_geometry(sdk.BoxGeometry((0.20, 0.10, 0.06)), "door panel")
        alternate_mesh = sdk.mesh_from_geometry(alternate_geometry, "door-panel")

    assert base_mesh.filename == "assets/meshes/door-panel.obj"
    assert alternate_mesh.filename == f"assets/meshes/door-panel--{expected_suffix}.obj"


def test_mesh_from_geometry_overwrites_stale_managed_mesh_from_prior_session(tmp_path) -> None:
    first_session = AssetSession(tmp_path)
    with activate_asset_session(first_session):
        first_mesh = sdk.mesh_from_geometry(sdk.BoxGeometry((0.20, 0.10, 0.06)), "shared_name")

    mesh_path = Path(str(first_mesh.materialized_path))
    first_bytes = mesh_path.read_bytes()

    second_session = AssetSession(tmp_path)
    with activate_asset_session(second_session):
        second_mesh = sdk.mesh_from_geometry(sdk.BoxGeometry((0.30, 0.10, 0.06)), "shared_name")

    assert second_mesh.filename == "assets/meshes/shared_name.obj"
    assert Path(str(second_mesh.materialized_path)) == mesh_path
    assert mesh_path.read_bytes() != first_bytes


def test_mesh_from_geometry_allocates_deterministic_suffix_for_same_payload(tmp_path) -> None:
    geometry = sdk.BoxGeometry((0.30, 0.10, 0.06))

    first_session = AssetSession(tmp_path / "a")
    with activate_asset_session(first_session):
        sdk.mesh_from_geometry(sdk.BoxGeometry((0.20, 0.10, 0.06)), "shared_name")
        first_conflict = sdk.mesh_from_geometry(geometry, "shared_name")

    second_session = AssetSession(tmp_path / "b")
    with activate_asset_session(second_session):
        sdk.mesh_from_geometry(sdk.BoxGeometry((0.20, 0.10, 0.06)), "shared_name")
        second_conflict = sdk.mesh_from_geometry(geometry, "shared_name")

    assert first_conflict.filename == second_conflict.filename
    assert (
        first_conflict.filename
        == f"assets/meshes/shared_name--{_managed_mesh_suffix(geometry)}.obj"
    )


def test_tube_from_spline_points_supports_bezier_paths() -> None:
    geom = sdk.tube_from_spline_points(
        [
            (0.00, 0.00, 0.00),
            (0.08, 0.00, 0.12),
            (0.16, 0.00, 0.12),
            (0.24, 0.00, 0.00),
        ],
        radius=0.01,
        spline="bezier",
        samples_per_segment=18,
        radial_segments=14,
    )

    assert len(geom.vertices) > 0
    assert len(geom.faces) > 0

    mins, maxs = _bounds(geom)
    assert mins[0] <= 0.001
    assert maxs[0] >= 0.239
    assert maxs[2] >= 0.08


def test_sweep_profile_along_spline_supports_cubic_bezier_alias() -> None:
    geom = sdk.sweep_profile_along_spline(
        [
            (0.00, 0.00, 0.00),
            (0.05, 0.04, 0.08),
            (0.15, -0.04, 0.08),
            (0.20, 0.00, 0.00),
        ],
        profile=sdk.rounded_rect_profile(0.02, 0.01, radius=0.002),
        spline="cubic_bezier",
        samples_per_segment=16,
    )

    assert len(geom.vertices) > 0
    assert len(geom.faces) > 0

    mins, maxs = _bounds(geom)
    assert mins[0] <= 0.001
    assert maxs[0] >= 0.199
    assert maxs[2] >= 0.05


def test_extrude_with_holes_geometry_preserves_square_through_hole() -> None:
    outer = [(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)]
    hole = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
    height = 1.0
    geom = sdk.ExtrudeWithHolesGeometry(outer, [hole], height)

    mesh_module._manifold_from_geometry(geom, name="square_frame")
    report = geom.health()

    expected_volume = (abs(_polygon_area(outer)) - abs(_polygon_area(hole))) * height
    assert report.healthy
    assert report.watertight
    assert report.winding_consistent
    assert report.component_count == 1
    assert report.surface_component_count == 1
    assert report.signed_volume == pytest.approx(expected_volume, rel=1e-10, abs=1e-12)
    assert not _cap_covers_point(geom, (0.0, 0.0), -height / 2.0)
    assert not _cap_covers_point(geom, (0.0, 0.0), height / 2.0)


def test_extrude_with_holes_geometry_preserves_asymmetric_d_shaped_cavity() -> None:
    outer = [
        (-2.0, -1.0),
        (1.0, -1.0),
        (1.65, -0.75),
        (2.0, 0.0),
        (1.65, 0.75),
        (1.0, 1.0),
        (-2.0, 1.0),
    ]
    hole = [
        (-1.4, -0.55),
        (0.8, -0.55),
        (1.25, -0.35),
        (1.45, 0.0),
        (1.25, 0.35),
        (0.8, 0.55),
        (-1.4, 0.55),
    ]
    height = 0.7
    geom = sdk.ExtrudeWithHolesGeometry(outer, [hole], height, center=False)

    mesh_module._manifold_from_geometry(geom, name="d_shaped_shell")
    report = geom.health()

    expected_volume = (abs(_polygon_area(outer)) - abs(_polygon_area(hole))) * height
    assert report.healthy
    assert report.watertight
    assert report.winding_consistent
    assert report.component_count == 1
    assert report.surface_component_count == 1
    assert report.signed_volume == pytest.approx(expected_volume, rel=1e-10, abs=1e-12)
    assert _bounds(geom) == ((-2.0, -1.0, 0.0), (2.0, 1.0, height))
    assert not _cap_covers_point(geom, (0.0, 0.0), 0.0)
    assert not _cap_covers_point(geom, (0.0, 0.0), height)


def test_extrude_with_holes_geometry_preserves_multiple_through_holes() -> None:
    outer = [(-3.0, -2.0), (3.0, -2.0), (3.0, 2.0), (-3.0, 2.0)]
    holes = [
        [(-2.0, -0.5), (-1.0, -0.5), (-1.0, 0.5), (-2.0, 0.5)],
        [(0.75, -0.75), (2.25, -0.75), (2.25, 0.75), (0.75, 0.75)],
    ]
    height = 0.5
    geom = sdk.ExtrudeWithHolesGeometry(outer, holes, height)

    mesh_module._manifold_from_geometry(geom, name="panel_with_two_holes")
    report = geom.health()

    expected_volume = (
        abs(_polygon_area(outer)) - sum(abs(_polygon_area(hole)) for hole in holes)
    ) * height
    assert report.healthy
    assert report.watertight
    assert report.winding_consistent
    assert report.component_count == 1
    assert report.surface_component_count == 1
    assert report.signed_volume == pytest.approx(expected_volume, rel=1e-10, abs=1e-12)
    for point in ((-1.5, 0.0), (1.5, 0.0)):
        assert not _cap_covers_point(geom, point, -height / 2.0)
        assert not _cap_covers_point(geom, point, height / 2.0)


def test_boolean_union_exports_clean_single_body_mesh(tmp_path: Path) -> None:
    import trimesh

    left = sdk.BoxGeometry((1.0, 1.0, 1.0)).translate(-0.2, 0.0, 0.0)
    right = sdk.BoxGeometry((1.0, 1.0, 1.0)).translate(0.2, 0.0, 0.0)

    session = AssetSession(tmp_path)
    with activate_asset_session(session):
        mesh = sdk.mesh_from_geometry(sdk.boolean_union(left, right), "boolean_union_box")

    exported = trimesh.load_mesh(mesh.materialized_path, force="mesh")
    assert exported.is_watertight
    assert exported.body_count == 1
    assert len(exported.split(only_watertight=False)) == 1

    mins, maxs = exported.bounds
    assert mins[0] == pytest.approx(-0.7, abs=1e-3)
    assert maxs[0] == pytest.approx(0.7, abs=1e-3)
    assert mins[1] == pytest.approx(-0.5, abs=1e-3)
    assert maxs[1] == pytest.approx(0.5, abs=1e-3)
    assert mins[2] == pytest.approx(-0.5, abs=1e-3)
    assert maxs[2] == pytest.approx(0.5, abs=1e-3)


def test_boolean_difference_exports_clean_single_body_mesh(tmp_path: Path) -> None:
    import trimesh

    outer = sdk.BoxGeometry((0.18, 0.10, 0.026))
    inner = sdk.BoxGeometry((0.174, 0.094, 0.03))
    shell = sdk.boolean_difference(outer, inner)

    session = AssetSession(tmp_path)
    with activate_asset_session(session):
        mesh = sdk.mesh_from_geometry(shell, "boolean_difference_shell")

    exported = trimesh.load_mesh(mesh.materialized_path, force="mesh")
    assert exported.is_watertight
    assert exported.body_count == 1
    assert len(exported.split(only_watertight=False)) == 1

    mins, maxs = exported.bounds
    assert mins[0] == pytest.approx(-0.09, abs=1e-3)
    assert maxs[0] == pytest.approx(0.09, abs=1e-3)
    assert mins[1] == pytest.approx(-0.05, abs=1e-3)
    assert maxs[1] == pytest.approx(0.05, abs=1e-3)
    assert mins[2] == pytest.approx(-0.013, abs=1e-3)
    assert maxs[2] == pytest.approx(0.013, abs=1e-3)


def test_vent_grille_geometry_requires_at_least_one_slat_row() -> None:
    with pytest.raises(ValueError, match="No slat rows fit panel"):
        sdk.VentGrilleGeometry(
            (0.18, 0.03),
            frame=0.008,
            slat_pitch=0.018,
            slat_width=0.009,
        )


def test_slot_pattern_panel_exports_real_through_slot(tmp_path: Path) -> None:
    geometry = sdk.SlotPatternPanelGeometry(
        (0.10, 0.05),
        0.004,
        slot_size=(0.030, 0.010),
        pitch=(0.20, 0.20),
        frame=0.010,
        corner_radius=0.0,
    )

    exported = _assert_clean_export(tmp_path, geometry, "single_slot_panel")

    assert exported.euler_number == 0
    assert exported.bounds[0] == pytest.approx((-0.05, -0.025, -0.002), abs=1e-6)
    assert exported.bounds[1] == pytest.approx((0.05, 0.025, 0.002), abs=1e-6)


@pytest.mark.parametrize(
    ("builder", "name"),
    [
        pytest.param(_build_wheel_geometry, "WheelGeometry", id="wheel"),
        pytest.param(_build_tire_geometry, "TireGeometry", id="tire"),
    ],
)
def test_new_rotational_geometry_helpers_support_center_false_x0_mount_frames(
    builder, name: str
) -> None:
    geometry = builder(center=False)
    mins, _maxs = _bounds(geometry)
    assert mins[0] == pytest.approx(0.0, abs=1e-6), name


@pytest.mark.parametrize(
    ("builder", "message"),
    [
        pytest.param(
            lambda: sdk.PerforatedPanelGeometry(
                (0.12, 0.08),
                0.004,
                hole_diameter=0.008,
                pitch=0.012,
                frame=0.05,
            ),
            "frame",
            id="perforated-frame-too-large",
        ),
        pytest.param(
            lambda: sdk.PerforatedPanelGeometry(
                (0.12, 0.08),
                0.004,
                hole_diameter=0.008,
                pitch=0.008,
                frame=0.01,
            ),
            "pitch must be greater than hole_diameter",
            id="perforated-pitch-too-small",
        ),
        pytest.param(
            lambda: sdk.PerforatedPanelGeometry(
                (0.12, 0.08),
                0.004,
                hole_diameter=0.050,
                pitch=(0.060, 0.060),
                frame=0.020,
            ),
            "leave no usable perforation area",
            id="perforated-no-rows",
        ),
        pytest.param(
            lambda: sdk.SlotPatternPanelGeometry(
                (0.14, 0.08),
                0.004,
                slot_size=(0.005, 0.006),
                pitch=0.015,
            ),
            "slot_size\\[0\\] must be greater than or equal",
            id="slot-invalid-size",
        ),
        pytest.param(
            lambda: sdk.SlotPatternPanelGeometry(
                (0.14, 0.08),
                0.004,
                slot_size=(0.020, 0.006),
                pitch=(0.020, 0.012),
            ),
            "rotated slot envelope",
            id="slot-pitch-too-small",
        ),
        pytest.param(
            lambda: sdk.SlotPatternPanelGeometry(
                (0.14, 0.05),
                0.004,
                slot_size=(0.040, 0.032),
                pitch=(0.050, 0.050),
                frame=0.01,
            ),
            "leave no usable slot area",
            id="slot-no-rows",
        ),
        pytest.param(
            lambda: sdk.VentGrilleGeometry(
                (0.18, 0.10),
                mounts=sdk.VentGrilleMounts(style="holes", hole_diameter=0.030),
            ),
            "mounts.hole_diameter",
            id="vent-hole-too-large",
        ),
        pytest.param(
            lambda: sdk.VentGrilleGeometry(
                (0.18, 0.10),
                slats=sdk.VentGrilleSlats(divider_count=8, divider_width=0.020),
            ),
            "leave no usable openings",
            id="vent-dividers-too-dense",
        ),
        pytest.param(
            lambda: sdk.VentGrilleGeometry(
                (0.18, 0.10),
                sleeve=sdk.VentGrilleSleeve(style="short", depth=-0.01),
            ),
            "sleeve.depth",
            id="vent-invalid-sleeve-depth",
        ),
    ],
)
def test_new_panel_geometry_helpers_validate_invalid_inputs(builder, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        builder()


@pytest.mark.parametrize(
    ("builder", "message"),
    [
        pytest.param(
            lambda: sdk.ClevisBracketGeometry(
                (0.08, 0.04, 0.06),
                gap_width=0.08,
                bore_diameter=0.012,
                bore_center_z=0.038,
                base_thickness=0.012,
            ),
            "gap_width",
            id="clevis-invalid-gap",
        ),
        pytest.param(
            lambda: sdk.ClevisBracketGeometry(
                (0.08, 0.04, 0.06),
                gap_width=0.032,
                bore_diameter=0.050,
                bore_center_z=0.038,
                base_thickness=0.012,
            ),
            "bore_diameter",
            id="clevis-invalid-bore",
        ),
        pytest.param(
            lambda: sdk.ClevisBracketGeometry(
                (0.08, 0.04, 0.06),
                gap_width=0.032,
                bore_diameter=0.012,
                bore_center_z=0.014,
                base_thickness=0.012,
            ),
            "bore_center_z",
            id="clevis-invalid-bore-center",
        ),
        pytest.param(
            lambda: sdk.PivotForkGeometry(
                (0.08, 0.05, 0.05),
                gap_width=0.08,
                bore_diameter=0.01,
                bore_center_z=0.028,
                bridge_thickness=0.012,
            ),
            "gap_width",
            id="pivot-fork-invalid-gap",
        ),
        pytest.param(
            lambda: sdk.PivotForkGeometry(
                (0.08, 0.05, 0.05),
                gap_width=0.034,
                bore_diameter=0.050,
                bore_center_z=0.028,
                bridge_thickness=0.012,
            ),
            "bore_diameter",
            id="pivot-fork-invalid-bore",
        ),
        pytest.param(
            lambda: sdk.PivotForkGeometry(
                (0.08, 0.05, 0.05),
                gap_width=0.034,
                bore_diameter=0.01,
                bore_center_z=0.004,
                bridge_thickness=0.012,
            ),
            "bore_center_z",
            id="pivot-fork-invalid-bore-center",
        ),
        pytest.param(
            lambda: sdk.TrunnionYokeGeometry(
                (0.12, 0.05, 0.08),
                span_width=0.12,
                trunnion_diameter=0.016,
                trunnion_center_z=0.05,
                base_thickness=0.014,
            ),
            "span_width",
            id="trunnion-yoke-invalid-span",
        ),
        pytest.param(
            lambda: sdk.TrunnionYokeGeometry(
                (0.12, 0.05, 0.08),
                span_width=0.060,
                trunnion_diameter=0.050,
                trunnion_center_z=0.05,
                base_thickness=0.014,
            ),
            "trunnion_diameter",
            id="trunnion-yoke-invalid-diameter",
        ),
        pytest.param(
            lambda: sdk.TrunnionYokeGeometry(
                (0.12, 0.05, 0.08),
                span_width=0.060,
                trunnion_diameter=0.016,
                trunnion_center_z=0.018,
                base_thickness=0.014,
            ),
            "trunnion_center_z",
            id="trunnion-yoke-invalid-center",
        ),
    ],
)
def test_new_bracket_geometry_helpers_validate_invalid_inputs(builder, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        builder()


@pytest.mark.parametrize(
    ("builder", "message"),
    [
        pytest.param(
            lambda: sdk.FanRotorGeometry(0.07, 0.02, 1, thickness=0.01),
            "blade_count",
            id="fan-invalid-blade-count",
        ),
        pytest.param(
            lambda: sdk.FanRotorGeometry(0.07, 0.07, 5, thickness=0.01),
            "hub_radius",
            id="fan-invalid-hub-radius",
        ),
        pytest.param(
            lambda: sdk.FanRotorGeometry(0.07, 0.02, 5, thickness=0.01, blade_root_chord=0.20),
            "blade chords",
            id="fan-invalid-chord",
        ),
        pytest.param(
            lambda: sdk.FanRotorGeometry(
                0.07,
                0.02,
                5,
                thickness=0.01,
                hub=sdk.FanRotorHub(style="domed", bore_diameter=0.04),
            ),
            "hub.bore_diameter",
            id="fan-invalid-bore",
        ),
        pytest.param(
            lambda: sdk.FanRotorGeometry(
                0.07,
                0.02,
                5,
                thickness=0.01,
                blade=sdk.FanRotorBlade(shape="scimitar", tip_clearance=0.003),
                shroud=sdk.FanRotorShroud(thickness=0.004),
            ),
            "tip_clearance cannot be used with shroud",
            id="fan-invalid-tip-clearance-with-shroud",
        ),
        pytest.param(
            lambda: sdk.FanRotorGeometry(
                0.07,
                0.02,
                5,
                thickness=0.01,
                blade=sdk.FanRotorBlade(tip_pitch_deg=86.0),
            ),
            "tip_pitch_deg",
            id="fan-invalid-tip-pitch",
        ),
        pytest.param(
            lambda: sdk.BlowerWheelGeometry(0.08, 0.04, 0.05, 1, blade_thickness=0.004),
            "blade_count",
            id="blower-invalid-blade-count",
        ),
        pytest.param(
            lambda: sdk.BlowerWheelGeometry(0.08, 0.08, 0.05, 18, blade_thickness=0.004),
            "inner_radius",
            id="blower-invalid-inner-radius",
        ),
        pytest.param(
            lambda: sdk.BlowerWheelGeometry(0.08, 0.04, 0.05, 18, blade_thickness=0.050),
            "blade_thickness",
            id="blower-invalid-blade-thickness",
        ),
    ],
)
def test_new_fan_geometry_helpers_validate_invalid_inputs(builder, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        builder()


def test_wheel_and_tire_helpers_can_be_sized_compatibly() -> None:
    wheel = sdk.WheelGeometry(
        0.100,
        0.032,
        rim=sdk.WheelRim(inner_radius=0.072, flange_height=0.008, flange_thickness=0.003),
        hub=sdk.WheelHub(radius=0.023, width=0.022),
        spokes=sdk.WheelSpokes(style="straight", count=6, thickness=0.003),
        bore=sdk.WheelBore(style="round", diameter=0.010),
    )
    tire = sdk.TireGeometry(
        0.126,
        0.038,
        inner_radius=0.101,
        tread=sdk.TireTread(style="circumferential", depth=0.003, count=3),
    )

    wheel_mins, wheel_maxs = _bounds(wheel)
    tire_mins, tire_maxs = _bounds(tire)
    assert abs(tire_mins[0]) >= abs(wheel_mins[0]) - 1e-6
    assert tire_maxs[0] >= wheel_maxs[0] - 1e-6
    assert tire_maxs[1] > wheel_maxs[1]
    assert tire_maxs[2] > wheel_maxs[2]


@pytest.mark.parametrize(
    ("builder", "message"),
    [
        pytest.param(
            lambda: sdk.KnobGeometry(
                0.040,
                0.022,
                grip=sdk.KnobGrip(style="fluted", count=1, depth=0.001),
            ),
            "KnobGrip.count",
            id="knob-invalid-grip-count",
        ),
        pytest.param(
            lambda: sdk.KnobGeometry(
                0.040,
                0.022,
                side_draft_deg=46.0,
            ),
            "side_draft_deg",
            id="knob-invalid-side-draft",
        ),
        pytest.param(
            lambda: sdk.KnobGeometry(
                0.040,
                0.022,
                bore=sdk.KnobBore(style="round", diameter=0.080),
            ),
            "KnobBore diameter",
            id="knob-invalid-bore",
        ),
        pytest.param(
            lambda: sdk.BezelGeometry((0.080, 0.050), (0.070, 0.060), 0.010),
            "opening_size",
            id="bezel-invalid-opening",
        ),
        pytest.param(
            lambda: sdk.BezelGeometry(
                (0.080, 0.050),
                (0.100, 0.070),
                0.010,
                recess=sdk.BezelRecess(depth=0.003, inset=0.030),
            ),
            "recess wall leaves no outer frame material",
            id="bezel-invalid-recess",
        ),
        pytest.param(
            lambda: sdk.WheelGeometry(
                0.100,
                0.030,
                rim=sdk.WheelRim(inner_radius=0.100),
            ),
            "WheelRim.inner_radius",
            id="wheel-invalid-rim-inner-radius",
        ),
        pytest.param(
            lambda: sdk.WheelGeometry(
                0.100,
                0.030,
                hub=sdk.WheelHub(radius=0.096, width=0.020),
            ),
            "WheelHub dimensions",
            id="wheel-invalid-hub-radius",
        ),
        pytest.param(
            lambda: sdk.WheelGeometry(
                0.100,
                0.030,
                hub=sdk.WheelHub(radius=0.020, width=0.020),
                bore=sdk.WheelBore(style="round", diameter=0.050),
            ),
            "WheelBore\\.diameter",
            id="wheel-invalid-bore",
        ),
        pytest.param(
            lambda: sdk.TireGeometry(0.120, 0.040, inner_radius=0.120),
            "inner_radius",
            id="tire-invalid-inner-radius",
        ),
        pytest.param(
            lambda: sdk.TireGeometry(
                0.120,
                0.040,
                grooves=(sdk.TireGroove(center_offset=0.0, width=-0.003, depth=0.002),),
            ),
            "TireGroove",
            id="tire-invalid-groove",
        ),
        pytest.param(
            lambda: sdk.BarrelHingeGeometry(
                0.080,
                leaf_width_a=0.020,
                leaf_thickness=0.002,
                pin_diameter=0.003,
                knuckle_count=2,
            ),
            "knuckle_count",
            id="barrel-hinge-invalid-knuckle-count",
        ),
        pytest.param(
            lambda: sdk.BarrelHingeGeometry(
                0.080,
                leaf_width_a=0.020,
                leaf_thickness=0.002,
                pin_diameter=0.005,
                knuckle_outer_diameter=0.004,
            ),
            "pin_diameter",
            id="barrel-hinge-invalid-pin-diameter",
        ),
        pytest.param(
            lambda: sdk.PianoHingeGeometry(
                0.120,
                leaf_width_a=0.016,
                leaf_thickness=0.0018,
                pin_diameter=0.0025,
                knuckle_pitch=0.0,
            ),
            "knuckle_pitch",
            id="piano-hinge-invalid-pitch",
        ),
    ],
)
def test_new_knob_bezel_wheel_tire_and_hinge_helpers_validate_invalid_inputs(
    builder, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        builder()


def test_closed_bezier_spline_requires_closed_curve() -> None:
    with pytest.raises(ValueError, match="end where it starts"):
        sdk.tube_from_spline_points(
            [
                (0.00, 0.00, 0.00),
                (0.08, 0.00, 0.12),
                (0.16, 0.00, 0.12),
                (0.24, 0.00, 0.00),
            ],
            radius=0.01,
            spline="bezier",
            closed_spline=True,
        )


def test_tube_network_from_paths_logs_visual_mesh_fallback(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    sentinel = sdk.MeshGeometry(
        vertices=[(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0)],
        faces=[(0, 1, 2)],
    )

    def fail_boolean_union(_geometries):
        raise ValueError("geometry[0] is not a valid manifold solid")

    monkeypatch.setattr(tube_network_module, "_boolean_union_many", fail_boolean_union)
    monkeypatch.setattr(
        tube_network_module,
        "_tube_network_visual_mesh_from_paths",
        lambda *args, **kwargs: sentinel,
    )

    with caplog.at_level(logging.WARNING):
        geometry = mesh_module.tube_network_from_paths(
            [[(0.0, 0.0, 0.0), (0.0, 0.0, 0.2)]],
            radius=0.02,
        )

    assert geometry is sentinel
    assert "falling back to visual mesh" in caplog.text
