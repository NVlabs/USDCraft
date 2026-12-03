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

import math
from collections.abc import Callable

import pytest

from sdk import (
    ArticulatedObject,
    Box,
    Cylinder,
    JointDrive,
    Material,
    Mesh,
    MotionLimits,
    NewtonJointSolverTuning,
    PassiveJointSpring,
    PhysicsMaterial,
    PhysxJointFriction,
    PhysxJointFrictionCoefficient,
    Sphere,
    ValidationError,
    estimate_mass_from_density,
)


def _nonfinite_field_cases(*field_names: str) -> list:
    """NaN for every field, plus one +inf and one -inf case for the constructor."""
    cases = [pytest.param(name, float("nan"), id=f"{name}-nan") for name in field_names]
    cases.append(pytest.param(field_names[0], float("inf"), id=f"{field_names[0]}-inf"))
    cases.append(pytest.param(field_names[-1], float("-inf"), id=f"{field_names[-1]}-neg-inf"))
    return cases


def test_part_get_visual_returns_named_visual() -> None:
    model = ArticulatedObject(name="visual_lookup")
    part = model.part("body")
    visual = part.visual(Box((0.1, 0.1, 0.1)), name="shell")

    assert part.get_visual("shell") is visual


def test_part_get_visual_rejects_missing_name() -> None:
    model = ArticulatedObject(name="visual_lookup")
    part = model.part("body")
    part.visual(Box((0.1, 0.1, 0.1)), name="shell")

    with pytest.raises(Exception, match="Unknown visual"):
        part.get_visual("missing")


def test_cylinder_accepts_height_alias() -> None:
    cylinder = Cylinder(radius=0.1, height=0.4)

    assert cylinder.radius == 0.1
    assert cylinder.length == 0.4
    assert cylinder.height == 0.4


def test_cylinder_rejects_length_and_height_together() -> None:
    with pytest.raises(TypeError, match="only one of 'length' or alias 'height'"):
        Cylinder(radius=0.1, length=0.4, height=0.4)


@pytest.mark.parametrize(
    ("geometry", "expected_volume"),
    [
        pytest.param(Box((2.0, 3.0, 4.0)), 24.0, id="box"),
        pytest.param(Cylinder(radius=2.0, length=3.0), 12.0 * math.pi, id="cylinder"),
        pytest.param(Sphere(radius=3.0), 36.0 * math.pi, id="sphere"),
    ],
)
def test_estimate_mass_from_density_uses_primitive_volume(
    geometry: Box | Cylinder | Sphere,
    expected_volume: float,
) -> None:
    assert estimate_mass_from_density(geometry, density=500.0) == pytest.approx(
        expected_volume * 500.0
    )


def test_estimate_mass_from_density_applies_fill_fraction() -> None:
    mass = estimate_mass_from_density(Box((2.0, 3.0, 4.0)), 500.0, fill_fraction=0.25)

    assert mass == pytest.approx(3000.0)


@pytest.mark.parametrize("density", [0.0, -1.0])
def test_estimate_mass_from_density_rejects_nonpositive_density(density: float) -> None:
    with pytest.raises(ValidationError, match="density must be positive"):
        estimate_mass_from_density(Box((1.0, 1.0, 1.0)), density)


@pytest.mark.parametrize(
    ("field_name", "value"), _nonfinite_field_cases("density", "fill_fraction")
)
def test_estimate_mass_from_density_rejects_nonfinite_inputs(field_name: str, value: float) -> None:
    kwargs = {"density": 500.0, "fill_fraction": 1.0, field_name: value}
    with pytest.raises(ValidationError, match=rf"{field_name} must be finite"):
        estimate_mass_from_density(Box((1.0, 1.0, 1.0)), **kwargs)


@pytest.mark.parametrize("fill_fraction", [0.0, -0.1, 1.01])
def test_estimate_mass_from_density_rejects_out_of_range_fill_fraction(
    fill_fraction: float,
) -> None:
    with pytest.raises(ValidationError, match="greater than 0 and at most 1"):
        estimate_mass_from_density(
            Box((1.0, 1.0, 1.0)),
            500.0,
            fill_fraction=fill_fraction,
        )


@pytest.mark.parametrize(
    ("geometry_factory", "message"),
    [
        pytest.param(
            lambda: Box((0.0, 1.0, 1.0)),
            "box.size.x must be positive",
            id="box-zero",
        ),
        pytest.param(
            lambda: Box((1.0, math.inf, 1.0)),
            r"box.size\[1\] must be finite",
            id="box-inf",
        ),
        pytest.param(
            lambda: Cylinder(radius=-1.0, length=1.0),
            "cylinder.radius must be positive",
            id="cylinder-negative",
        ),
        pytest.param(
            lambda: Cylinder(radius=1.0, length=math.nan),
            "cylinder.length must be finite",
            id="cylinder-nan",
        ),
        pytest.param(
            lambda: Sphere(radius=0.0),
            "sphere.radius must be positive",
            id="sphere-zero",
        ),
        pytest.param(
            lambda: Sphere(radius=math.inf),
            "sphere.radius must be finite",
            id="sphere-inf",
        ),
    ],
)
def test_estimate_mass_from_density_rejects_invalid_dimensions(
    geometry_factory: Callable[[], Box | Cylinder | Sphere],
    message: str,
) -> None:
    with pytest.raises(ValidationError, match=message):
        estimate_mass_from_density(geometry_factory(), 500.0)


def test_estimate_mass_from_density_rejects_mesh_explicitly() -> None:
    with pytest.raises(ValidationError, match="Cannot estimate mass from mesh geometry"):
        estimate_mass_from_density(Mesh(name="procedural"), 500.0)


def test_estimate_mass_from_density_rejects_nonfinite_result() -> None:
    with pytest.raises(ValidationError, match="estimated mass must be finite and positive"):
        estimate_mass_from_density(Box((1e308, 1e308, 1.0)), 1.0)


def test_part_visual_accepts_color_alias_as_named_material() -> None:
    model = ArticulatedObject(name="visual_color_alias")
    part = model.part("body")

    visual = part.visual(Box((0.1, 0.1, 0.1)), color="steel_blue", name="shell")

    assert visual.material == "steel_blue"


def test_part_visual_accepts_color_alias_as_rgba_tuple() -> None:
    model = ArticulatedObject(name="visual_color_alias")
    part = model.part("body")

    visual = part.visual(Box((0.1, 0.1, 0.1)), color=(0.1, 0.2, 0.3, 0.4), name="shell")

    assert isinstance(visual.material, Material)
    assert visual.material.rgba == (0.1, 0.2, 0.3, 0.4)


def test_part_visual_rejects_material_and_color_together() -> None:
    model = ArticulatedObject(name="visual_color_alias")
    part = model.part("body")

    with pytest.raises(TypeError, match="only one of 'material' or alias 'color'"):
        part.visual(Box((0.1, 0.1, 0.1)), material="steel", color="blue")


def test_material_accepts_color_alias_with_rgb_tuple() -> None:
    material = Material(name="paint", color=(0.1, 0.2, 0.3))

    assert material.rgba == (0.1, 0.2, 0.3, 1.0)


def test_material_accepts_color_alias_with_rgba_tuple() -> None:
    material = Material(name="paint", color=(0.1, 0.2, 0.3, 0.4))

    assert material.rgba == (0.1, 0.2, 0.3, 0.4)


def test_material_rejects_rgba_and_color_together() -> None:
    with pytest.raises(ValidationError, match="Material cannot set both rgba and color"):
        Material(name="paint", rgba=(0.1, 0.2, 0.3, 1.0), color=(0.2, 0.3, 0.4, 1.0))


def test_material_preserves_positional_rgba_usage() -> None:
    material = Material("paint", (0.1, 0.2, 0.3, 1.0))

    assert material.rgba == (0.1, 0.2, 0.3, 1.0)


def test_material_has_pbr_reflects_pbr_fields() -> None:
    material = Material(
        name="glaze",
        rgba=(0.6, 0.5, 0.4, 1.0),
        metallic=0.0,
        roughness=0.35,
        emissive=(0.1, 0.0, 0.0),
        transmission=0.2,
        ior=1.45,
        clearcoat=0.5,
        clearcoat_roughness=0.25,
    )

    assert material.metallic == 0.0
    assert material.roughness == 0.35
    assert material.emissive == (0.1, 0.0, 0.0)
    assert material.transmission == 0.2
    assert material.ior == 1.45
    assert material.clearcoat == 0.5
    assert material.clearcoat_roughness == 0.25
    assert material.has_pbr()
    assert not Material(name="paint", rgba=(0.1, 0.2, 0.3, 1.0)).has_pbr()


def test_material_normalizes_clearcoat_roughness_to_portable_default() -> None:
    material = Material(name="lacquer", clearcoat=0.4)

    assert material.clearcoat_roughness == pytest.approx(0.2)


def test_material_rejects_out_of_range_pbr_scalars() -> None:
    with pytest.raises(ValidationError, match="material.metallic"):
        Material(name="bad", metallic=1.5)
    with pytest.raises(ValidationError, match="material.roughness"):
        Material(name="bad", roughness=-0.1)
    with pytest.raises(ValidationError, match="material.ior"):
        Material(name="bad", ior=0.9)


def test_material_rejects_bad_emissive() -> None:
    with pytest.raises(ValidationError, match="material.emissive"):
        Material(name="bad", emissive=(0.1, 0.2))
    with pytest.raises(ValidationError, match="material.emissive"):
        Material(name="bad", emissive=(-0.1, 0.0, 0.0))


def test_model_material_passes_pbr_fields_through() -> None:
    model = ArticulatedObject(name="pbr_model")
    material = model.material("steel", rgba=(0.7, 0.7, 0.7, 1.0), metallic=0.95, roughness=0.3)

    assert material.metallic == 0.95
    assert material.roughness == 0.3
    assert model.materials[-1] is material


@pytest.mark.parametrize(
    ("field_name", "value"),
    _nonfinite_field_cases("static_friction", "dynamic_friction", "restitution", "density"),
)
def test_physics_material_rejects_nonfinite_values(
    field_name: str,
    value: float,
) -> None:
    with pytest.raises(ValidationError, match=rf"physics_material\.{field_name} must be finite"):
        PhysicsMaterial(name="invalid", **{field_name: value})


def test_physics_material_requires_static_friction_not_below_dynamic() -> None:
    with pytest.raises(ValidationError, match="dynamic_friction must be <= static_friction"):
        PhysicsMaterial(
            name="invalid_order",
            static_friction=0.2,
            dynamic_friction=0.3,
        )


def test_compliant_contact_warnings_flag_implausible_springs() -> None:
    from sdk import Inertial, RigidBodyProperties
    from sdk._core.articulated_object import compliant_contact_warnings

    def eraser(stiffness: float, damping: float) -> ArticulatedObject:
        model = ArticulatedObject("eraser")
        model.physics_material(
            "felt",
            compliant_contact_stiffness=stiffness,
            compliant_contact_damping=damping,
        )
        pad = model.part(
            "pad",
            inertial=Inertial.from_geometry(Box((0.09, 0.045, 0.006)), mass=0.01),
            rigid_body=RigidBodyProperties(physics_material="felt"),
        )
        pad.visual(Box((0.09, 0.045, 0.006)))
        return model

    assert compliant_contact_warnings(eraser(1000.0, math.sqrt(1000.0 * 0.01))) == []
    assert "outside 100-10000 N/m" in " ".join(compliant_contact_warnings(eraser(5e4, 22.0)))
    assert "far from sqrt" in " ".join(compliant_contact_warnings(eraser(1000.0, 50.0)))


def test_compliant_contact_warns_on_a_whole_soft_body_but_not_a_thin_layer() -> None:
    from sdk import Inertial, RigidBodyProperties
    from sdk._core.articulated_object import compliant_contact_warnings

    def soft(size: tuple[float, float, float]) -> ArticulatedObject:
        model = ArticulatedObject("soft")
        model.physics_material(
            "padding", compliant_contact_stiffness=300.0, compliant_contact_damping=5.5
        )
        body = model.part(
            "body",
            inertial=Inertial.from_geometry(Box(size), mass=0.1),
            rigid_body=RigidBodyProperties(physics_material="padding"),
        )
        body.visual(Box(size))
        return model

    assert compliant_contact_warnings(soft((0.09, 0.045, 0.006))) == []
    (message,) = compliant_contact_warnings(soft((0.2, 0.15, 0.25)))
    assert "200 x 150 x 250 mm RIGID body" in message
    assert "VOLUME_DEFORMABLE" in message


def test_physics_material_compliant_contact_needs_stiffness_and_damping() -> None:
    with pytest.raises(ValidationError, match="set together"):
        PhysicsMaterial(name="plush", compliant_contact_stiffness=300.0)
    with pytest.raises(ValidationError, match="compliant_contact_damping must be finite"):
        PhysicsMaterial(
            name="plush", compliant_contact_stiffness=300.0, compliant_contact_damping=0.0
        )
    material = PhysicsMaterial(
        name="plush", compliant_contact_stiffness=300, compliant_contact_damping=8
    )
    assert material.compliant_contact_stiffness == 300.0


@pytest.mark.parametrize(
    ("field_name", "value"), _nonfinite_field_cases("effort", "velocity", "lower", "upper")
)
def test_motion_limits_reject_nonfinite_values(
    field_name: str,
    value: float,
) -> None:
    with pytest.raises(ValidationError, match=rf"motion_limits\.{field_name} must be finite"):
        MotionLimits(**{field_name: value})


def test_physx_effort_friction_helpers_author_valid_models() -> None:
    stay_put = PhysxJointFriction.stay_put(2.0)
    assert stay_put.dynamic_friction_effort == pytest.approx(2.2)
    assert stay_put.static_friction_effort == pytest.approx(2.42)

    breakaway = PhysxJointFriction.from_breakaway_effort(0.08)
    assert breakaway.static_friction_effort == pytest.approx(0.08)
    assert breakaway.dynamic_friction_effort == pytest.approx(0.064)


def test_physx_effort_friction_rejects_invalid_order_and_all_zero() -> None:
    with pytest.raises(ValidationError, match="dynamic_friction_effort must be <="):
        PhysxJointFriction(
            static_friction_effort=1.0,
            dynamic_friction_effort=1.1,
        )
    with pytest.raises(ValidationError, match="at least one non-zero"):
        PhysxJointFriction(
            static_friction_effort=0.0,
            dynamic_friction_effort=0.0,
        )

    assert PhysxJointFrictionCoefficient(0.0).coefficient == pytest.approx(0.0)


def test_newton_joint_solver_tuning_normalizes_explicit_vectors() -> None:
    tuning = NewtonJointSolverTuning(
        solref_friction=[0.01, 1.0],
        solimp_friction=[0.99, 0.99, 0.001, 0.5, 2.0],
    )
    direct = NewtonJointSolverTuning(solref_friction=(-100.0, -10.0))

    assert tuning.solref_friction == (0.01, 1.0)
    assert tuning.solimp_friction == (0.99, 0.99, 0.001, 0.5, 2.0)
    assert direct.solref_friction == (-100.0, -10.0)


def test_newton_joint_solver_tuning_allows_d0_greater_than_dwidth() -> None:
    tuning = NewtonJointSolverTuning(
        solimp_friction=(0.999, 0.95, 0.001, 0.5, 2.0),
    )

    assert tuning.solimp_friction == (0.999, 0.95, 0.001, 0.5, 2.0)


def test_newton_joint_solver_tuning_requires_at_least_one_vector() -> None:
    with pytest.raises(ValidationError, match="must set solref_friction or solimp_friction"):
        NewtonJointSolverTuning()


@pytest.mark.parametrize(
    "solref",
    [
        pytest.param((0.01,), id="wrong-length"),
        pytest.param((0.01, 0.0), id="mixed-standard-zero"),
        pytest.param((-1.0, 1.0), id="mixed-direct-standard"),
        pytest.param((float("nan"), 1.0), id="nonfinite"),
    ],
)
def test_newton_joint_solver_tuning_rejects_invalid_solref(
    solref: tuple[float, ...],
) -> None:
    with pytest.raises(ValidationError):
        NewtonJointSolverTuning(solref_friction=solref)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("solimp", "message"),
    [
        pytest.param((0.9, 0.95, 0.001, 0.5), "must have 5 elements", id="length"),
        pytest.param((-0.1, 0.95, 0.001, 0.5, 2.0), "between 0 and 1", id="d0"),
        pytest.param((0.9, 1.1, 0.001, 0.5, 2.0), "between 0 and 1", id="dwidth"),
        pytest.param((0.9, 0.95, 0.0, 0.5, 2.0), "width must be > 0", id="width"),
        pytest.param((0.9, 0.95, 0.001, 1.1, 2.0), "between 0 and 1", id="midpoint"),
        pytest.param((0.9, 0.95, 0.001, 0.5, 0.9), "power must be >= 1", id="power"),
        pytest.param(
            (0.9, 0.95, float("inf"), 0.5, 2.0),
            "must be finite",
            id="nonfinite",
        ),
    ],
)
def test_newton_joint_solver_tuning_rejects_invalid_solimp(
    solimp: tuple[float, ...],
    message: str,
) -> None:
    with pytest.raises(ValidationError, match=message):
        NewtonJointSolverTuning(solimp_friction=solimp)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        pytest.param({"stiffness": 0.0}, "stiffness must be > 0", id="zero"),
        pytest.param({"stiffness": -0.1}, "stiffness must be > 0", id="negative"),
        pytest.param({"stiffness": float("nan")}, "stiffness must be finite", id="nan"),
        pytest.param(
            {"stiffness": 1.0, "reference": float("inf")},
            "reference must be finite",
            id="reference-inf",
        ),
    ],
)
def test_passive_joint_spring_rejects_invalid_values(
    kwargs: dict[str, float],
    message: str,
) -> None:
    with pytest.raises(ValidationError, match=message):
        PassiveJointSpring(**kwargs)


@pytest.mark.parametrize(
    ("field_name", "value"),
    _nonfinite_field_cases(
        "target_position", "target_velocity", "stiffness", "damping", "max_force"
    ),
)
def test_joint_drive_rejects_nonfinite_values(
    field_name: str,
    value: float,
) -> None:
    with pytest.raises(ValidationError, match=rf"joint_drive\.{field_name} must be finite"):
        JointDrive(**{field_name: value})


def test_spring_preload_warns_when_nothing_holds_the_spring_at_rest() -> None:
    from sdk import (
        ArticulationType,
        Inertial,
        MotionLimits,
        PassiveJointSpring,
        RigidBodyProperties,
    )
    from sdk._core.articulated_object import spring_preload_warnings

    def tongs(reference: float, lower: float, upper: float, latch: bool = False):
        model = ArticulatedObject("tongs")
        parts = []
        for name in ("fixed_arm", "moving_arm"):
            part = model.part(
                name,
                inertial=Inertial.from_geometry(Box((0.2, 0.01, 0.002)), mass=0.05),
                rigid_body=RigidBodyProperties(),
            )
            part.visual(Box((0.2, 0.01, 0.002)))
            parts.append(part)
        model.articulation(
            "squeeze",
            ArticulationType.REVOLUTE,
            parts[0],
            parts[1],
            axis=(0, 0, 1),
            motion_limits=MotionLimits(lower=lower, upper=upper),
            passive_spring=PassiveJointSpring(stiffness=0.6, reference=reference),
        )
        if latch:
            release = model.part(
                "button",
                inertial=Inertial.from_geometry(Box((0.01, 0.01, 0.01)), mass=0.01),
                rigid_body=RigidBodyProperties(),
            )
            release.visual(Box((0.01, 0.01, 0.01)))
            model.articulation(
                "press",
                ArticulationType.PRISMATIC,
                parts[0],
                release,
                axis=(0, 0, -1),
                motion_limits=MotionLimits(lower=0, upper=0.003),
            )
            model.latch("catch", "squeeze", hold=0.0, release_joint="press", release_at=0.002)
        return model

    # Closed at rest while the spring opens the arms: only a contact could hold it.
    (message,) = spring_preload_warnings(tongs(0.12, 0.0, 0.12))
    assert "Joint 'squeeze'" in message and "upper limit" in message
    # Resting open at the spring's reference, or preloaded against the stop it pulls toward.
    assert spring_preload_warnings(tongs(0.0, -0.12, 0.0)) == []
    assert spring_preload_warnings(tongs(-0.05, 0.0, 0.12)) == []
    # A declared catch holds the joint at rest.
    assert spring_preload_warnings(tongs(0.12, 0.0, 0.12, latch=True)) == []
