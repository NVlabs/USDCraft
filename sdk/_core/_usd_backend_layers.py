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

"""PhysX and Newton/MuJoCo backend layers and the Asset Structure interface layer."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, Vt

from ._sdf_remesh import SDF_MAX_DEVIATION_M, fan_triangles, remesh_collider, tessellation
from ._usd_common import _MJC_PARAMETER_COUNT, _apply_api_schema_token, _joint_type
from ._usd_validate import _resolve_native_articulation_root_bindings
from .articulated_object import ArticulatedObject
from .errors import ValidationError
from .rod import rod_self_contact
from .spherical_armature import hinge_chain_armature_floors, spherical_armature_floors
from .types import (
    Articulation,
    ArticulationType,
    PhysicsMaterial,
    PhysxJointFriction,
    PhysxJointFrictionCoefficient,
)

# One note per kind, aggregated over joints. Each kind is a fixed capability boundary of the Newton
# (MuJoCo) or PhysX layer that the SDK documentation already states; the affected values always
# stay available in the exported customData. Because every conforming joint triggers them, they are
# not warnings an Author or user can act on, so they are reported as informational notes and kept
# out of the compile warnings.
_BACKEND_NOTE_TEMPLATES: dict[str, str] = {
    "mimic": (
        "Mimic articulations are preserved as portable customData `usdcraft:mimic`; the Newton "
        "layer also authors NewtonMimicAPI and the PhysX layer PhysxMimicJointAPI, which PhysX "
        "enforces only when both joints are bounded (a CONTINUOUS joint's mimic stays metadata "
        "there): {joints}"
    ),
    "loop_joint": (
        "Loop joints close a mechanism outside the articulation tree; PhysX solves them (verified "
        "in Isaac Sim), URDF omits them and Newton import is unverified: {joints}"
    ),
    "acceleration_drive": (
        "Newton/MuJoCo has no verified Isaac Sim 6 MJC equivalent for acceleration-mode drives; "
        "their actuators are emitted for direct force control without static gain/bias "
        "parameters: {joints}"
    ),
    "pure_p_drive": (
        "Newton/MuJoCo cannot use Isaac Sim 6's verified MJC actuator conversion for pure-P "
        "drives; the shared drive properties remain inactive metadata and runtime tuning is "
        "required: {joints}"
    ),
    "target_velocity": (
        "Newton/MuJoCo has no Isaac Sim 6 MJC static mapping for drive target velocity; runtime "
        "control is required: {joints}"
    ),
    "friction_loss": (
        "Newton/MuJoCo keeps one mjc:frictionloss threshold per joint (the absolute static hold "
        "effort); the separate dynamic effort stays in customData `usdcraft:newtonFrictionMapping` "
        "as static/dynamic: {joints}"
    ),
    "velocity_limit": (
        "Newton/MuJoCo has no Isaac Sim 6 MJC mapping for joint velocity limits; the values stay "
        "in usdcraft customData: {joints}"
    ),
    "transmission_opacity": (
        "UsdPreviewSurface has no transmission input; material transmission is approximated by "
        "reducing opacity: {joints}"
    ),
    "non_rigid_body": (
        "Non-rigid body models without dynamic properties are exported as rigid bodies in their "
        "static rest shape, welded to their FIXED parent; runtime deformation is not represented "
        "(part and body model): {joints}"
    ),
    "non_rigid_attachment": (
        "Fixed articulations joining a dynamic surface or volume are PhysX auto deformable "
        "attachments that the loader computes after opening the stage; Newton and URDF keep them "
        "as usdcraft attachment customData only: {joints}"
    ),
    "load_proportional_friction": (
        "Newton/MuJoCo has no load-proportional joint-friction mapping; the coefficient stays in "
        "customData and the joint uses the noted Newton fallback: {joints}"
    ),
    "rod_physx_only": (
        "Rod joints carry their springs as D6 drives in the shared layer and their armature only "
        "in the PhysX layer; rod dynamics are verified in Isaac Sim PhysX only: {joints}"
    ),
    "spherical_static": (
        "Spherical articulations have only static Newton validation; downstream runtime behavior "
        "remains unverified: {joints}"
    ),
}


class _BackendMappingNotes:
    """Collect per-joint backend-mapping facts and render one note per kind."""

    def __init__(self) -> None:
        self._joints: dict[str, list[str]] = {}

    def add(self, kind: str, joint_name: str, detail: str | None = None) -> None:
        if kind not in _BACKEND_NOTE_TEMPLATES:
            raise KeyError(f"Unknown backend note kind {kind!r}")
        entry = f"{joint_name} ({detail})" if detail else str(joint_name)
        self._joints.setdefault(kind, []).append(entry)

    def render(self) -> list[str]:
        return [
            _BACKEND_NOTE_TEMPLATES[kind].format(joints=", ".join(joints))
            for kind, joints in self._joints.items()
        ]


def _author_physx_layer(
    object_model: ArticulatedObject,
    path: Path,
    physics_path: Path,
    joint_paths: dict[str, Sdf.Path],
) -> list[str]:
    stage = _create_backend_layer(path, physics_path, backend="physx")
    rod_joint_members = {
        joint_paths[joint.name]: str(joint.meta.get("usdcraft:flexibleMember"))
        for joint in object_model.articulations
        if "usdcraft:rodJoint" in joint.meta and joint.name in joint_paths
    }
    self_contact_rods = {
        str(part.meta["usdcraft:flexibleMember"])
        for part in object_model.parts
        if rod_self_contact(part)
    }
    warnings: list[str] = []
    for binding in _resolve_native_articulation_root_bindings(stage, path=path):
        root_prim = stage.OverridePrim(binding.api_path)
        _apply_api_schema_token(root_prim, "PhysxArticulationAPI")
        rods = {rod_joint_members[p] for p in binding.joint_paths if p in rod_joint_members}
        # Links collide with each other only in a rod articulation whose rods all ask for it
        # (RodProperties.self_contact); the SDK filters near neighbours. Elsewhere PhysX's
        # default pairs every hull of every two links in the broadphase: a 7 cm padlock and a
        # 6 cm pepper mill (255 and 256 hulls in nested links) overflowed its aggregate pair
        # capacity: the padlock crashed SimReady Bench, and the mill's knob was pushed off its
        # axis by its own body's hulls.
        colliding = bool(rods) and rods <= self_contact_rods
        if rods and not colliding and rods & self_contact_rods:
            warnings.append(
                f"Rods {sorted(rods & self_contact_rods)} set self_contact but share an "
                f"articulation with {sorted(rods - self_contact_rods)}, which do not: their "
                "segments do not collide with each other. Set self_contact on all of them."
            )
        root_prim.CreateAttribute(
            "physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool, custom=False
        ).Set(colliding)
    for joint in object_model.articulations:
        spring = joint.meta.get("usdcraft:rodJoint")
        if not isinstance(spring, dict) or joint.name not in joint_paths:
            continue
        prim = stage.OverridePrim(joint_paths[joint.name])
        _apply_api_schema_token(prim, "PhysxJointAPI")
        prim.CreateAttribute("physxJoint:armature", Sdf.ValueTypeNames.Float, custom=False).Set(
            float(spring["armature_kg_m2"])
        )
        # A load-bearing rod's velocity cap (rod.apply_rod_load_damping), in degrees per second.
        if spring.get("max_joint_velocity_deg_s") is not None:
            prim.CreateAttribute(
                "physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float, custom=False
            ).Set(float(spring["max_joint_velocity_deg_s"]))

    spherical_floors = spherical_armature_floors(object_model)
    hinge_floors = hinge_chain_armature_floors(object_model)
    for joint in object_model.articulations:
        joint_path = joint_paths.get(joint.name)
        if joint_path is None:
            continue
        joint_type = _joint_type(joint)
        angular = joint_type in {
            ArticulationType.REVOLUTE,
            ArticulationType.CONTINUOUS,
        }
        scalar = angular or joint_type == ArticulationType.PRISMATIC
        # A velocity limit caps what drives the joint, a spring or a cable or rod segment. A rigid
        # joint moved only by hand or by contact keeps none: with 0.01 m/s on its screw a C-clamp,
        # and with 0.02 m/s a linear actuator's rod, did not move under SimReady Bench's joint
        # drive; without, both did, and 50 assets gave otherwise unchanged results.
        capped = (
            joint.drive is not None
            or joint.passive_spring is not None
            or "usdcraft:flexibleMember" in joint.meta
            or "usdcraft:rodJoint" in joint.meta
        )
        velocity_limit = (
            joint.motion_limits.velocity
            if scalar and joint.motion_limits is not None and capped
            else None
        )
        friction = (
            joint.motion_properties.friction
            if scalar and joint.motion_properties is not None
            else None
        )
        resistance = joint.physx_joint_resistance if scalar else None
        # A spherical joint has no scalar damping or limits to export, but its joint-space
        # inertia still steadies a light charm swinging on it: a 4 g key, a coin and a star on
        # spherical eyes of a 1.5 g key ring went non-finite in a 3 s lift hold without it and
        # held with 1e-6 kg m2 (PhysX). Without an explicit value the SDK gives it a
        # floor from the inertia it swings (spherical_armature).
        armature = (
            joint.physx_armature if scalar or joint_type == ArticulationType.SPHERICAL else None
        )
        if armature is None and joint_type == ArticulationType.SPHERICAL:
            armature = spherical_floors.get(joint.name)
        # A light link that carries a run of further hinged links (slat mat, sushi mat) needs
        # the same floor: equal neighbours pass the link-ratio screen, yet a 29-slat placemat
        # ran away in every lift hold without it and held 3/3 with it (PhysX).
        if armature is None and angular:
            armature = hinge_floors.get(joint.name)
        if velocity_limit is None and friction is None and resistance is None and armature is None:
            continue

        prim = stage.OverridePrim(joint_path)
        axis_name = "angular" if angular else "linear"
        if isinstance(resistance, PhysxJointFriction):
            prim.SetCustomDataByKey(
                "usdcraft:physxJointResistance",
                {
                    "model": "effort",
                    "staticFrictionEffort": resistance.static_friction_effort,
                    "dynamicFrictionEffort": resistance.dynamic_friction_effort,
                    "viscousFrictionCoefficient": resistance.viscous_friction_coefficient,
                },
            )
            _apply_api_schema_token(prim, f"PhysxJointAxisAPI:{axis_name}")
            namespace = f"physxJointAxis:{axis_name}"
            prim.CreateAttribute(
                f"{namespace}:staticFrictionEffort",
                Sdf.ValueTypeNames.Float,
                custom=False,
            ).Set(float(resistance.static_friction_effort))
            prim.CreateAttribute(
                f"{namespace}:dynamicFrictionEffort",
                Sdf.ValueTypeNames.Float,
                custom=False,
            ).Set(float(resistance.dynamic_friction_effort))
            viscous = float(resistance.viscous_friction_coefficient)
            if angular:
                viscous *= math.pi / 180.0
            prim.CreateAttribute(
                f"{namespace}:viscousFrictionCoefficient",
                Sdf.ValueTypeNames.Float,
                custom=False,
            ).Set(viscous)
            if velocity_limit is not None:
                value = math.degrees(velocity_limit) if angular else float(velocity_limit)
                prim.CreateAttribute(
                    f"{namespace}:maxJointVelocity",
                    Sdf.ValueTypeNames.Float,
                    custom=False,
                ).Set(float(value))
            if armature is not None:
                prim.CreateAttribute(
                    f"{namespace}:armature",
                    Sdf.ValueTypeNames.Float,
                    custom=False,
                ).Set(float(armature))
        else:
            if isinstance(resistance, PhysxJointFrictionCoefficient):
                prim.SetCustomDataByKey(
                    "usdcraft:physxJointResistance",
                    {
                        "model": "load_proportional",
                        "coefficient": resistance.coefficient,
                    },
                )
            _apply_api_schema_token(prim, "PhysxJointAPI")
            if velocity_limit is not None:
                value = math.degrees(velocity_limit) if angular else float(velocity_limit)
                prim.CreateAttribute(
                    "physxJoint:maxJointVelocity",
                    Sdf.ValueTypeNames.Float,
                    custom=False,
                ).Set(float(value))
            coefficient = (
                resistance.coefficient
                if isinstance(resistance, PhysxJointFrictionCoefficient)
                else friction
            )
            if coefficient is not None:
                prim.CreateAttribute(
                    "physxJoint:jointFriction",
                    Sdf.ValueTypeNames.Float,
                    custom=False,
                ).Set(float(coefficient))
            if armature is not None:
                prim.CreateAttribute(
                    "physxJoint:armature",
                    Sdf.ValueTypeNames.Float,
                    custom=False,
                ).Set(float(armature))
        if armature is not None:
            prim.SetCustomDataByKey("usdcraft:physxArmature", float(armature))
    joints = {joint.name: joint for joint in object_model.articulations}
    for joint in object_model.articulations:
        leader = joints.get(joint.mimic.joint) if joint.mimic is not None else None
        if leader is None or joint.name not in joint_paths or leader.name not in joint_paths:
            continue
        # PhysX couples q + gearing * q_ref + offset = 0 in USD joint units between two bounded
        # joints; a CONTINUOUS angle wraps every turn, and with one the follower never moved.
        # A gear pair limited to 5 turns and a lead screw driving its nut tracked exactly at
        # 120 and 240 Hz (Isaac Sim 6.2).
        bounded = {ArticulationType.REVOLUTE, ArticulationType.PRISMATIC}
        if _joint_type(joint) not in bounded or _joint_type(leader) not in bounded:
            continue
        multiplier, offset = _usd_mimic_coefficients(joint, leader)
        prim = stage.OverridePrim(joint_paths[joint.name])
        _apply_api_schema_token(prim, "PhysxMimicJointAPI:rotX")
        prim.CreateRelationship("physxMimicJoint:rotX:referenceJoint", custom=False).SetTargets(
            [joint_paths[leader.name]]
        )
        prim.CreateAttribute(
            "physxMimicJoint:rotX:gearing", Sdf.ValueTypeNames.Float, custom=False
        ).Set(-multiplier)
        prim.CreateAttribute(
            "physxMimicJoint:rotX:offset", Sdf.ValueTypeNames.Float, custom=False
        ).Set(-offset)
    stage.GetRootLayer().Save()
    return warnings


def _usd_mimic_coefficients(joint: Articulation, leader: Articulation) -> tuple[float, float]:
    """A mimic's multiplier and offset in USD joint units (degrees or metres)."""

    def scale(articulation: Articulation) -> float:
        linear = _joint_type(articulation) == ArticulationType.PRISMATIC
        return 1.0 if linear else 180.0 / math.pi

    assert joint.mimic is not None
    multiplier = float(joint.mimic.multiplier) * scale(joint) / scale(leader)
    return multiplier, float(joint.mimic.offset) * scale(joint)


def _author_newton_mjc_layer(
    object_model: ArticulatedObject,
    path: Path,
    physics_path: Path,
    joint_paths: dict[str, Sdf.Path],
    *,
    notes: _BackendMappingNotes | None = None,
) -> list[str]:
    stage = _create_backend_layer(path, physics_path, backend="newton")
    warnings: list[str] = []
    notes = notes if notes is not None else _BackendMappingNotes()
    actuator_scope: UsdGeom.Scope | None = None
    for binding in _resolve_native_articulation_root_bindings(stage, path=path):
        root_prim = stage.OverridePrim(binding.api_path)
        _apply_api_schema_token(root_prim, "NewtonArticulationRootAPI")
        root_prim.CreateAttribute(
            "newton:selfCollisionEnabled",
            Sdf.ValueTypeNames.Bool,
            custom=False,
        ).Set(False)

    for joint in object_model.articulations:
        joint_path = joint_paths.get(joint.name)
        if joint_path is None:
            continue
        prim = stage.OverridePrim(joint_path)
        joint_type = _joint_type(joint)
        angular = joint_type in {
            ArticulationType.REVOLUTE,
            ArticulationType.CONTINUOUS,
        }
        scalar = angular or joint_type == ArticulationType.PRISMATIC

        drive_name = UsdPhysics.Tokens.angular if angular else UsdPhysics.Tokens.linear
        has_shared_drive = scalar and prim.HasAPI(UsdPhysics.DriveAPI, drive_name)
        if has_shared_drive:
            shared_drive = UsdPhysics.DriveAPI(prim, drive_name)
            if joint.drive is not None:
                max_force_attr = shared_drive.GetMaxForceAttr()
                # SDK gains use SI/radian units. The shared UsdPhysics angular
                # DriveAPI uses per-degree coefficients, but MJC actuators use
                # radians, so construct Newton gains from the original SDK values.
                stiffness = float(joint.drive.stiffness)
                damping = float(joint.drive.damping)
                acceleration_mode = joint.drive.mode == "acceleration"

                if actuator_scope is None:
                    actuator_scope = UsdGeom.Scope.Define(stage, "/Asset/Physics")
                actuator_path = actuator_scope.GetPath().AppendChild(f"{joint_path.name}_actuator")
                actuator = stage.DefinePrim(actuator_path, "MjcActuator")
                actuator.CreateRelationship("mjc:target", custom=False).SetTargets([joint_path])

                if max_force_attr.HasAuthoredValueOpinion():
                    max_force = float(max_force_attr.Get())
                    if not math.isfinite(max_force) or max_force < 0.0:
                        raise ValidationError(
                            f"Newton actuator {joint.name!r} has an invalid force range"
                        )
                    _create_uniform_attribute(
                        actuator,
                        "mjc:forceRange:min",
                        Sdf.ValueTypeNames.Double,
                        -max_force,
                    )
                    _create_uniform_attribute(
                        actuator,
                        "mjc:forceRange:max",
                        Sdf.ValueTypeNames.Double,
                        max_force,
                    )

                gain_parameters: list[float] | None = None
                bias_parameters: list[float] | None = None
                if acceleration_mode:
                    notes.add("acceleration_drive", joint.name)
                elif stiffness > 0.0 and damping > 0.0:
                    gain_parameters = [stiffness, *([0.0] * (_MJC_PARAMETER_COUNT - 1))]
                    bias_parameters = [
                        0.0,
                        -stiffness,
                        -damping,
                        *([0.0] * (_MJC_PARAMETER_COUNT - 3)),
                    ]
                elif stiffness == 0.0 and damping > 0.0:
                    gain_parameters = [damping, *([0.0] * (_MJC_PARAMETER_COUNT - 1))]
                    bias_parameters = [
                        0.0,
                        0.0,
                        -damping,
                        *([0.0] * (_MJC_PARAMETER_COUNT - 3)),
                    ]
                elif stiffness > 0.0:
                    notes.add("pure_p_drive", joint.name)

                if gain_parameters is not None and bias_parameters is not None:
                    _create_uniform_attribute(
                        actuator,
                        "mjc:gainPrm",
                        Sdf.ValueTypeNames.DoubleArray,
                        Vt.DoubleArray(gain_parameters),
                    )
                    _create_uniform_attribute(
                        actuator,
                        "mjc:biasPrm",
                        Sdf.ValueTypeNames.DoubleArray,
                        Vt.DoubleArray(bias_parameters),
                    )
                    _create_uniform_attribute(
                        actuator,
                        "mjc:gainType",
                        Sdf.ValueTypeNames.Token,
                        "fixed",
                    )
                    _create_uniform_attribute(
                        actuator,
                        "mjc:biasType",
                        Sdf.ValueTypeNames.Token,
                        "affine",
                    )

                target_position_attr = shared_drive.GetTargetPositionAttr()
                if target_position_attr.HasAuthoredValueOpinion():
                    _apply_api_schema_token(prim, "MjcJointAPI")
                    reference = float(target_position_attr.Get())
                    if angular:
                        reference = math.radians(reference)
                    _create_uniform_attribute(
                        prim,
                        "mjc:ref",
                        Sdf.ValueTypeNames.Double,
                        reference,
                    )
                if shared_drive.GetTargetVelocityAttr().HasAuthoredValueOpinion():
                    notes.add("target_velocity", joint.name)

            # Newton uses MjcActuator only for an explicit active JointDrive.
            # Passive damping and passive springs are native joint properties.
            # Remove only the shared API token so its attributes remain inactive
            # traceability metadata in the Newton composition.
            if not prim.RemoveAPI(UsdPhysics.DriveAPI, drive_name):
                raise ValidationError(
                    f"Could not remove shared DriveAPI from Newton articulation {joint.name!r}"
                )

        if scalar:
            resistance = joint.physx_joint_resistance
            motion = joint.motion_properties
            passive_damping = float(motion.damping or 0.0) if motion is not None else 0.0
            damping_authored = motion is not None and motion.damping is not None
            friction: float | None = None
            friction_mapping: dict[str, object] | None = None
            if isinstance(resistance, PhysxJointFriction):
                friction = float(resistance.static_friction_effort)
                passive_damping += float(resistance.viscous_friction_coefficient)
                damping_authored = damping_authored or (
                    resistance.viscous_friction_coefficient != 0.0
                )
                friction_mapping = {
                    "source": "absolute_effort",
                    "staticFrictionEffort": float(resistance.static_friction_effort),
                    "dynamicFrictionEffort": float(resistance.dynamic_friction_effort),
                    "viscousFrictionCoefficient": float(resistance.viscous_friction_coefficient),
                    "frictionLoss": friction,
                }
                notes.add(
                    "friction_loss",
                    joint.name,
                    f"{resistance.static_friction_effort:g}/{resistance.dynamic_friction_effort:g}",
                )
            else:
                if motion is not None and motion.friction is not None:
                    friction = float(motion.friction)
                    friction_mapping = {
                        "source": "legacy_motion_properties",
                        "frictionLoss": friction,
                    }
                if isinstance(resistance, PhysxJointFrictionCoefficient):
                    notes.add(
                        "load_proportional_friction",
                        joint.name,
                        (
                            f"legacy MotionProperties.friction={friction:g}"
                            if friction is not None
                            else "no Newton dry-friction value"
                        ),
                    )

            tuning = joint.newton_joint_solver_tuning
            passive_spring = joint.passive_spring
            if (
                any(value is not None for value in (friction, tuning, passive_spring))
                or damping_authored
            ):
                _apply_api_schema_token(prim, "MjcJointAPI")
            if friction is not None:
                _create_uniform_attribute(
                    prim,
                    "mjc:frictionloss",
                    Sdf.ValueTypeNames.Double,
                    friction,
                )
                # Newton's add_usd reads only newton:* joint attributes unless the caller passes
                # SchemaResolverMjc, so mirror the value natively for the default loader.
                _create_uniform_attribute(
                    prim,
                    "newton:friction",
                    Sdf.ValueTypeNames.Float,
                    friction,
                )
            if friction_mapping is not None:
                prim.SetCustomDataByKey(
                    "usdcraft:newtonFrictionMapping",
                    friction_mapping,
                )
            if damping_authored:
                _create_uniform_attribute(
                    prim,
                    "mjc:damping",
                    Sdf.ValueTypeNames.Double,
                    passive_damping,
                )
                # newton:damping follows USD's per-degree convention for angular DOFs, while
                # mjc:damping is per radian; Newton converts it back to the same SI value.
                _create_uniform_attribute(
                    prim,
                    "newton:damping",
                    Sdf.ValueTypeNames.Float,
                    passive_damping * (math.pi / 180.0) if angular else passive_damping,
                )
                prim.SetCustomDataByKey(
                    "usdcraft:newtonPassiveDamping",
                    passive_damping,
                )
            if tuning is not None:
                if tuning.solref_friction is not None:
                    _create_uniform_attribute(
                        prim,
                        "mjc:solreffriction",
                        Sdf.ValueTypeNames.DoubleArray,
                        Vt.DoubleArray(tuning.solref_friction),
                    )
                if tuning.solimp_friction is not None:
                    _create_uniform_attribute(
                        prim,
                        "mjc:solimpfriction",
                        Sdf.ValueTypeNames.DoubleArray,
                        Vt.DoubleArray(tuning.solimp_friction),
                    )
            if passive_spring is not None:
                _create_uniform_attribute(
                    prim,
                    "mjc:stiffness",
                    Sdf.ValueTypeNames.Double,
                    float(passive_spring.stiffness),
                )
                _create_uniform_attribute(
                    prim,
                    "mjc:springref",
                    Sdf.ValueTypeNames.Double,
                    float(passive_spring.reference),
                )

        if scalar and joint.motion_limits is not None:
            notes.add("velocity_limit", joint.name)
        if "usdcraft:rodJoint" in joint.meta:
            notes.add("rod_physx_only", joint.name)
        elif joint_type == ArticulationType.SPHERICAL:
            notes.add("spherical_static", joint.name)

        if joint.mimic is not None:
            leader_path = joint_paths.get(joint.mimic.joint)
            if leader_path is None:
                raise ValidationError(
                    f"Newton mimic source {joint.mimic.joint!r} has no native USD joint"
                )
            _apply_api_schema_token(prim, "NewtonMimicAPI")
            prim.CreateAttribute(
                "newton:mimicEnabled",
                Sdf.ValueTypeNames.Bool,
                custom=False,
            ).Set(True)
            leader = next(a for a in object_model.articulations if a.name == joint.mimic.joint)
            multiplier, offset = _usd_mimic_coefficients(joint, leader)
            prim.CreateAttribute(
                "newton:mimicCoef0",
                Sdf.ValueTypeNames.Float,
                custom=False,
            ).Set(offset)
            prim.CreateAttribute(
                "newton:mimicCoef1",
                Sdf.ValueTypeNames.Float,
                custom=False,
            ).Set(multiplier)
            prim.CreateRelationship("newton:mimicJoint", custom=False).SetTargets([leader_path])
    stage.GetRootLayer().Save()
    return warnings


# PhysX SDF resolution for receiving and inserted parts. 256 seats nested cups and hangs a mug on a
# hook as 512 does and cooks about 5x faster; 512 also passed a 0.075 mm insertion fit that 256
# failed.
SDF_RESOLUTION = 256

# Explicit PhysX convex decomposition of the other mesh colliders. The PhysX defaults (32 hulls, 10%
# error) bulge into a cup's interior and perch a nested cup 35 mm high.
CONVEX_DECOMPOSITION = {
    "maxConvexHulls": (Sdf.ValueTypeNames.Int, 256),
    "hullVertexLimit": (Sdf.ValueTypeNames.Int, 64),
    "errorPercentage": (Sdf.ValueTypeNames.Float, 1.0),
    "minThickness": (Sdf.ValueTypeNames.Float, 0.001),
    "shrinkWrap": (Sdf.ValueTypeNames.Bool, False),
}

# A non-rigid Part welded in its rest shape is a coarse proxy: hair, a dress or a coiled hose made
# of many mesh pieces cooked into up to 256 hulls each stalled a doll at tens of seconds per step.
WELDED_MAX_CONVEX_HULLS = 8

# A rigid Part shares one budget of hulls among its convexDecomposition meshes: each mesh gets
# min(WELDED_MAX_CONVEX_HULLS, budget // meshes) and the rest of the budget is split by surface
# area, so a Part never asks for more than the budget (beyond one hull per mesh) and a Part with
# one such mesh keeps all of it. PhysX tests every pair of shapes of an articulation's links for
# self-collision in the broadphase, including the shapes of links that never touch: a punching
# bag's hanger (32 interlocked chain links, rings and straps in one rigid Part) at 256 hulls per
# mesh took 2.1 s per step, 153 ms with articulation self-collision off and 36 ms at 8 hulls per
# mesh, with the same motion.
RIGID_PART_MAX_CONVEX_HULLS = 256
# The whole asset shares one budget too, beyond which every decomposition mesh's cap shrinks in
# proportion (to at least one hull). SimReady Bench (Isaac Sim 6.1.0, PhysX): of 11
# assets asking for 1275-3327 hulls, 11 crashed or timed out on the 45 degree slope drop and 3 in
# every test; capped at 512, 8 passed every test and none failed a test it passed before. At 512 a
# mason jar, a violin and a bench grinder still crashed PhysX (its found/lost aggregate pair capacity
# overflowed); at 256 none of 40 sampled assets crashed and none failed a test it passed at 512. SDF
# colliders, which receive and insert Parts use, are outside this budget.
ASSET_MAX_CONVEX_HULLS = 256


def author_newton_armatures(physx_layer_path: Path, newton_layer_path: Path) -> int:
    """Carry the PhysX layer's joint armatures into the Newton layer as ``newton:armature``.

    The PhysX layer gives light parts on stiff joints an armature (rod segments, keyboard keys,
    hinge chains, spherical floors); without it MuJoCo Warp integrates the springs explicitly and
    diverges: a laptop's 1.7 g keys on 650 N/m travel springs went non-finite within 0.1 s at
    1/120 s, and with the same armature as PhysX (9 g) they held. Newton reads one armature per
    joint, applied to every DOF, so a joint with per-axis armatures takes the largest. Returns
    how many joints carry one.
    """

    physx_layer = Sdf.Layer.FindOrOpen(physx_layer_path.as_posix())
    found: dict[Sdf.Path, float] = {}

    def visit(path: Sdf.Path) -> None:
        if not path.IsPropertyPath() or not path.name.endswith(":armature"):
            return
        if not (path.name.startswith("physxJoint:") or path.name.startswith("physxJointAxis:")):
            return
        spec = physx_layer.GetAttributeAtPath(path)
        if spec is None or spec.default is None:
            return
        prim = path.GetPrimPath()
        found[prim] = max(found.get(prim, 0.0), float(spec.default))

    physx_layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    found = {prim: value for prim, value in found.items() if value > 0.0}
    if not found:
        return 0
    stage = Usd.Stage.Open(newton_layer_path.as_posix())
    for prim_path, value in sorted(found.items()):
        prim = stage.OverridePrim(prim_path)
        prim.CreateAttribute("newton:armature", Sdf.ValueTypeNames.Float, custom=False).Set(value)
    stage.GetRootLayer().Save()
    return len(found)


def rigid_part_convex_hull_budgets(stage: Usd.Stage, paths: list[Sdf.Path]) -> dict[Sdf.Path, int]:
    """Split ``RIGID_PART_MAX_CONVEX_HULLS`` among one rigid Part's decomposition meshes."""

    if len(paths) == 1:
        return {paths[0]: RIGID_PART_MAX_CONVEX_HULLS}
    floor = max(1, min(WELDED_MAX_CONVEX_HULLS, RIGID_PART_MAX_CONVEX_HULLS // len(paths)))
    spare = max(0, RIGID_PART_MAX_CONVEX_HULLS - floor * len(paths))
    areas = [_mesh_area_m2(UsdGeom.Mesh(stage.GetPrimAtPath(path))) for path in paths]
    total = sum(areas)
    shares = [area / total if total > 0 else 1.0 / len(paths) for area in areas]
    return {
        path: floor + math.floor(spare * share) for path, share in zip(paths, shares, strict=True)
    }


def asset_convex_hull_budgets(budgets: dict[Sdf.Path, int]) -> dict[Sdf.Path, int]:
    """Scale per-mesh hull caps down so the asset asks for at most ``ASSET_MAX_CONVEX_HULLS``."""

    total = sum(budgets.values())
    if total <= ASSET_MAX_CONVEX_HULLS:
        return dict(budgets)
    return {
        path: max(1, budget * ASSET_MAX_CONVEX_HULLS // total) for path, budget in budgets.items()
    }


# An asset under either size gets no speculative CCD (author_physx_speculative_ccd).
CCD_MIN_EXTENT_M = 0.15
CCD_MIN_MASS_KG = 0.1


def author_physx_speculative_ccd(stage: Usd.Stage, paths: list[Sdf.Path]) -> None:
    """Enable PhysX speculative CCD on these rigid bodies.

    A large asset reaches the foot of SimReady Bench's slope drop, a 45 degree ramp 16 times its
    size, at about 15 m/s, several centimetres per 240 Hz step. Without speculative CCD a 1.8 m carousel bounced 0.21 m
    off the ramp in 7 of 7 runs; with it, 5 of 5 stayed on the ramp (Isaac Sim 6.1.0). At tabletop
    speeds it changes nothing: nested cups lowered into each other
    and a gaiwan lid, a jar lid and a French press plunger at rest and dropped 25 cm
    gave bit-identical results with and without it. Rod and cable segments keep the contact
    behaviour they were verified with. A body with an SDF collider goes without: a mortar whose
    pestle (SDF) lay in its SDF bowl crashed PhysX on the slope drop in every run with it and
    passed without, and 20 other assets with two or more SDF bodies gave the same results either
    way. A small or light asset (under ``CCD_MIN_EXTENT_M`` across or
    ``CCD_MIN_MASS_KG`` in all) goes without too: with it a 21 g squeegee stuck on that ramp and a
    10 g clothespin bounced off it, and without it both passed while the other 102 bench assets
    under those sizes kept every slope and floor drop result.
    """

    box = (
        UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        .ComputeWorldBound(stage.GetDefaultPrim())
        .ComputeAlignedRange()
    )
    extent = 0.0 if box.IsEmpty() else max(box.GetSize()) * UsdGeom.GetStageMetersPerUnit(stage)
    mass = sum(
        prim.GetAttribute("physics:mass").Get() or 0.0
        for prim in stage.Traverse()
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and prim.HasAttribute("physics:mass")
    )
    if (not box.IsEmpty() and extent < CCD_MIN_EXTENT_M) or mass < CCD_MIN_MASS_KG:
        return
    for path in paths:
        prim = stage.OverridePrim(path)
        if any(
            item.GetAttribute("physics:approximation").Get() == "sdf"
            for item in Usd.PrimRange(prim)
            if item.HasAttribute("physics:approximation")
        ):
            continue
        _apply_api_schema_token(prim, "PhysxRigidBodyAPI")
        prim.CreateAttribute(
            "physxRigidBody:enableSpeculativeCCD", Sdf.ValueTypeNames.Bool, custom=False
        ).Set(True)


# PhysX cooks a GPU convex hull only while its largest half extent stays below 100 times the
# distance from its centre of mass to its nearest face. A thinner hull falls back to CPU collision,
# which the GPU pipeline does not pair with the table: a 0.70 x 0.30 m cardboard panel 7 mm thick
# (ratio 100.0) rotated through the 20 cm table plate on its hinge, while a box or SDF collider of
# the same panel rested (Isaac Sim 6.0.1). The margin covers decomposition pieces a
# little thinner than the whole mesh.
OBLONG_HULL_RATIO = 90.0
# A plate whose hull fills its local bounding box this fully collides as that box, exactly and
# without cooking; any other oblong hull (a curved foil envelope) collides through an SDF.
BOX_FILL_FRACTION = 0.95


def oblong_hull_fallback(stage: Usd.Stage, path: Sdf.Path) -> Literal["boundingCube", "sdf"] | None:
    """The PhysX collider for a mesh whose convex hull is too oblong for a GPU hull, else None."""

    from scipy.spatial import ConvexHull, QhullError

    points = np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath(path)).GetPointsAttr().Get() or [])
    if len(points) < 4:
        return None
    try:
        hull = ConvexHull(points.astype(np.float64))
    except (QhullError, ValueError):
        return None  # flat or degenerate: left to PhysX as before
    vertices = hull.points[hull.vertices]
    apex = vertices.mean(axis=0)
    simplices = hull.points[hull.simplices]
    volumes = np.abs(
        np.einsum(
            "ij,ij->i",
            simplices[:, 0] - apex,
            np.cross(simplices[:, 1] - apex, simplices[:, 2] - apex),
        )
    )
    if volumes.sum() <= 0:
        return None
    centre = (volumes[:, None] * (simplices.sum(axis=1) + apex) / 4).sum(axis=0) / volumes.sum()
    inradius = float(np.min(np.abs(hull.equations[:, :3] @ centre + hull.equations[:, 3])))
    size = vertices.max(axis=0) - vertices.min(axis=0)
    if float(np.max(size)) / 2 < OBLONG_HULL_RATIO * inradius:
        return None
    return "boundingCube" if hull.volume >= BOX_FILL_FRACTION * float(np.prod(size)) else "sdf"


def author_physx_bounding_cubes(stage: Usd.Stage, paths: list[Sdf.Path]) -> None:
    """Make PhysX collide these meshes as their bounding boxes."""

    for path in paths:
        UsdPhysics.MeshCollisionAPI(stage.GetPrimAtPath(path)).GetApproximationAttr().Set(
            "boundingCube"
        )


def _mesh_area_m2(mesh: UsdGeom.Mesh) -> float:
    triangles, _ = fan_triangles(
        np.asarray(mesh.GetFaceVertexCountsAttr().Get() or []),
        np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or []),
    )
    if len(triangles) == 0:
        return 0.0
    to_meters = np.array(
        mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64
    ) * UsdGeom.GetStageMetersPerUnit(mesh.GetPrim().GetStage())
    local = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64).reshape(-1, 3)
    points = local @ to_meters[:3, :3] + to_meters[3, :3]
    a, b, c = (points[triangles[:, k]] for k in range(3))
    return float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())


# Isaac Lab disables PhysX custom cylinder geometry, and an SDF body that touches the resulting
# cylinder sinks into it and is ejected. Cylinder colliders become convex hulls of this many sides;
# 32 sides give 64 vertices, the PhysX hull vertex limit.
CYLINDER_HULL_SIDES = 32
_CYLINDER_ONLY_ATTRIBUTES = frozenset({"radius", "height", "axis", "extent"})
# PhysX cooks a convex hull for GPU contact only while its longest internal extent stays under
# 100 times its internal radius (``ConvexHullData::checkExtentRadiusRatio``); a longer hull falls
# back to CPU contact, which cloth, volumes and particles never reach. Cooking also drops every
# point within ``planeTolerance`` (0.0007, times half the summed AABB size when that exceeds 1)
# of the hull, which flattens the prism's sides and shrinks its internal radius.
_PHYSX_GPU_EXTENT_RADIUS_RATIO = 100.0
_PHYSX_COOKING_PLANE_TOLERANCE = 0.0007


def author_physx_sdf_colliders(stage: Usd.Stage, paths: list[Sdf.Path]) -> None:
    """Make PhysX collide these meshes through an SDF of the full triangle mesh.

    The shared layer keeps ``convexDecomposition`` for every other backend.
    """

    for path in paths:
        prim = stage.GetPrimAtPath(path)
        UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Set("sdf")
        _apply_api_schema_token(prim, "PhysxSDFMeshCollisionAPI")
        prim.CreateAttribute(
            "physxSDFMeshCollision:sdfResolution", Sdf.ValueTypeNames.UInt, custom=False
        ).Set(SDF_RESOLUTION)
        _remesh_sdf_collider(UsdGeom.Mesh(prim))


def _remesh_sdf_collider(mesh: UsdGeom.Mesh) -> None:
    """Override a coarse SDF collider with an isotropic remesh of it (see ``_sdf_remesh``).

    The collider is its own invisible guide mesh, so the visual meshes are unchanged. Face
    GeomSubsets follow the nearest source face. The remesh gets area-weighted vertex normals in
    place of the source's corner normals: SimReady VG.027 asks every mesh, guide colliders
    included, for normals or a subdivision scheme. ``usdcraft:sdfRemesh`` customData records the
    decision.
    """

    triangles, triangle_faces = fan_triangles(
        np.asarray(mesh.GetFaceVertexCountsAttr().Get() or []),
        np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or []),
    )
    to_meters = np.array(
        mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64
    ) * UsdGeom.GetStageMetersPerUnit(mesh.GetPrim().GetStage())
    local = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64).reshape(-1, 3)
    points = local @ to_meters[:3, :3] + to_meters[3, :3]
    record: dict[str, object] = {"sourceTriangles": len(triangles), "remeshed": False}
    before = tessellation(points, triangles)
    if not before.coarse:
        record["reason"] = "fine"
    else:
        remeshed = remesh_collider(points, triangles)
        if remeshed is None:
            record["reason"] = "not_edge_manifold"
        elif remeshed.deviation_m > SDF_MAX_DEVIATION_M:
            record["reason"] = "deviation"
            record["deviationM"] = round(remeshed.deviation_m, 6)
        else:
            record.update(
                remeshed=True,
                targetEdgeM=round(remeshed.target_edge_m, 6),
                deviationM=round(remeshed.deviation_m, 6),
            )
            out = (remeshed.points - to_meters[3, :3]) @ np.linalg.inv(to_meters[:3, :3])
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(out.astype(np.float32)))
            mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * len(remeshed.triangles)))
            mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(remeshed.triangles.ravel().tolist()))
            mesh.GetExtentAttr().Set(
                Vt.Vec3fArray.FromNumpy(np.array([out.min(axis=0), out.max(axis=0)], np.float32))
            )
            mesh.GetNormalsAttr().Set(
                Vt.Vec3fArray.FromNumpy(_vertex_normals(out, remeshed.triangles))
            )
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            # Per-point and per-corner primvars (UVs) no longer match the new points; the guide
            # collider is never rendered, so block them rather than resample them.
            for primvar in UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetAuthoredPrimvars():
                primvar.GetAttr().Block()
                if primvar.IsIndexed():
                    primvar.GetIndicesAttr().Block()
            source_faces = triangle_faces[remeshed.source_triangles]
            for subset in UsdGeom.Subset.GetAllGeomSubsets(mesh):
                faces_in = np.asarray(subset.GetIndicesAttr().Get() or [], dtype=np.int64)
                subset.GetIndicesAttr().Set(
                    Vt.IntArray(np.flatnonzero(np.isin(source_faces, faces_in)).tolist())
                )
    mesh.GetPrim().SetCustomDataByKey("usdcraft:sdfRemesh", record)


def _vertex_normals(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Unit area-weighted vertex normals; a point no triangle uses gets +Z."""

    a, b, c = (points[triangles[:, k]] for k in range(3))
    face = np.cross(b - a, c - a)
    normals = np.zeros_like(points, dtype=np.float64)
    for k in range(3):
        np.add.at(normals, triangles[:, k], face)
    lengths = np.linalg.norm(normals, axis=1)
    normals[lengths <= 0.0] = (0.0, 0.0, 1.0)
    lengths[lengths <= 0.0] = 1.0
    return (normals / lengths[:, None]).astype(np.float32)


def author_physx_compliant_contacts(
    stage: Usd.Stage, materials: dict[Sdf.Path, PhysicsMaterial]
) -> None:
    """Give these physics materials force-based PhysX compliant contact springs.

    ``materials`` maps a material prim to its ``PhysicsMaterial``. The force form keeps the
    sink-in proportional to the contact force; the acceleration form would scale it with the
    mass of whatever touches the material, so a light gripper finger would pass through.
    """

    for path, material in materials.items():
        prim = stage.OverridePrim(path)
        _apply_api_schema_token(prim, "PhysxMaterialAPI")
        for name, value in (
            ("compliantContactStiffness", material.compliant_contact_stiffness),
            ("compliantContactDamping", material.compliant_contact_damping),
        ):
            prim.CreateAttribute(
                f"physxMaterial:{name}", Sdf.ValueTypeNames.Float, custom=False
            ).Set(float(value or 0.0))
        prim.CreateAttribute(
            "physxMaterial:compliantContactAccelerationSpring",
            Sdf.ValueTypeNames.Bool,
            custom=False,
        ).Set(False)


def author_physx_convex_decompositions(
    stage: Usd.Stage,
    paths: list[Sdf.Path],
    *,
    max_convex_hulls: int | dict[Sdf.Path, int] | None = None,
) -> None:
    """Give these convexDecomposition mesh colliders explicit PhysX decomposition parameters.

    ``max_convex_hulls`` overrides the hull cap for every path, or per path from a mapping.
    """

    for path in paths:
        parameters = dict(CONVEX_DECOMPOSITION)
        cap = max_convex_hulls.get(path) if isinstance(max_convex_hulls, dict) else max_convex_hulls
        if cap is not None:
            parameters["maxConvexHulls"] = (Sdf.ValueTypeNames.Int, cap)
        prim = stage.GetPrimAtPath(path)
        _apply_api_schema_token(prim, "PhysxConvexDecompositionCollisionAPI")
        for name, (value_type, value) in parameters.items():
            prim.CreateAttribute(
                f"physxConvexDecompositionCollision:{name}", value_type, custom=False
            ).Set(value)


def cylinder_hull_pieces(radius: float, height: float) -> int:
    """Number of equal hull pieces along the axis that keep each PhysX GPU-compatible.

    A piece of length ``l`` has internal extent ``l / 2``. Cooking keeps only the prism points
    more than the plane tolerance outside the hull, so the internal radius stays at least the
    prism's inradius less that tolerance, and at least half the radius (a triangular section).
    Cooked in Isaac Sim 6.0.1, a 6 mm hull reaches ratio 100.2 at 1.12 m and 94.6 at 1.06 m
    (bounds 106 and 101), a 0.75 mm hull 101.1 at 0.18 m (bound 240).
    """

    inradius = radius * math.cos(math.pi / CYLINDER_HULL_SIDES)
    pieces = 1
    while True:
        length = height / pieces
        tolerance = _PHYSX_COOKING_PLANE_TOLERANCE * max((4.0 * radius + length) / 2.0, 1.0)
        internal_radius = max(inradius - tolerance, radius / 2.0)
        if length / 2.0 < _PHYSX_GPU_EXTENT_RADIUS_RATIO * internal_radius:
            return pieces
        pieces += 1


def author_physx_cylinder_hulls(stage: Usd.Stage, paths: list[Sdf.Path]) -> None:
    """Replace these cylinder colliders with convex hull mesh siblings named ``<name>Hull``.

    The cylinder is deactivated; the hull keeps its schemas, attributes and relationships. A
    cylinder too slender for a PhysX GPU hull (`cylinder_hull_pieces`) becomes equal abutting
    pieces along its axis, ``<name>Hull``, ``<name>Hull1``, ...
    """

    for path in paths:
        cylinder = UsdGeom.Cylinder(stage.GetPrimAtPath(path))
        radius = float(cylinder.GetRadiusAttr().Get())
        height = float(cylinder.GetHeightAttr().Get())
        axis = str(cylinder.GetAxisAttr().Get())
        pieces = cylinder_hull_pieces(radius, height)
        cuts = [-height / 2 + height * index / pieces for index in range(pieces)] + [height / 2]
        for index in range(pieces):
            name = f"{path.name}Hull{index or ''}"
            _author_cylinder_hull(stage, path, name, radius, (cuts[index], cuts[index + 1]), axis)
        cylinder.GetPrim().SetActive(False)


def _author_cylinder_hull(
    stage: Usd.Stage,
    path: Sdf.Path,
    name: str,
    radius: float,
    span: tuple[float, float],
    axis: str,
) -> None:
    angles = np.linspace(0.0, 2.0 * math.pi, CYLINDER_HULL_SIDES, endpoint=False)
    ring = np.column_stack((radius * np.cos(angles), radius * np.sin(angles)))
    local = np.vstack(
        (
            np.column_stack((ring, np.full(len(ring), span[0]))),
            np.column_stack((ring, np.full(len(ring), span[1]))),
        )
    )
    # Rotate the local Z axis onto the cylinder axis with a cyclic permutation.
    points = np.roll(local, {"X": 1, "Y": 2, "Z": 0}[axis], axis=1)
    sides = CYLINDER_HULL_SIDES
    faces = [[i, (i + 1) % sides, sides + (i + 1) % sides, sides + i] for i in range(sides)]
    faces += [list(reversed(range(sides))), list(range(sides, 2 * sides))]
    hull = UsdGeom.Mesh.Define(stage, path.GetParentPath().AppendChild(name))
    hull.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    hull.CreateFaceVertexCountsAttr([len(face) for face in faces])
    hull.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
    # Flat face-varying normals: a hull has no smooth surface to render.
    normals = []
    for face in faces:
        a, b, c = points[face[0]], points[face[1]], points[face[2]]
        normal = np.cross(b - a, c - b)
        normals.extend([normal / np.linalg.norm(normal)] * len(face))
    hull.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.array(normals, dtype=np.float32)))
    hull.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    hull.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    hull.CreateExtentAttr([tuple(points.min(axis=0)), tuple(points.max(axis=0))])
    source = stage.GetPrimAtPath(path)
    for schema in source.GetAppliedSchemas():
        _apply_api_schema_token(hull.GetPrim(), schema)
    for attribute in source.GetAuthoredAttributes():
        if attribute.GetName() not in _CYLINDER_ONLY_ATTRIBUTES:
            hull.GetPrim().CreateAttribute(
                attribute.GetName(), attribute.GetTypeName(), custom=attribute.IsCustom()
            ).Set(attribute.Get())
    for relationship in source.GetAuthoredRelationships():
        hull.GetPrim().CreateRelationship(relationship.GetName(), custom=False).SetTargets(
            relationship.GetTargets()
        )
    UsdPhysics.MeshCollisionAPI.Apply(hull.GetPrim()).CreateApproximationAttr("convexHull")


def _create_uniform_attribute(
    prim: Usd.Prim,
    name: str,
    value_type: Sdf.ValueTypeName,
    value: object,
) -> Usd.Attribute:
    attribute = prim.CreateAttribute(
        name,
        value_type,
        custom=False,
        variability=Sdf.VariabilityUniform,
    )
    if not attribute.Set(value):
        raise ValidationError(f"Could not author USD attribute {attribute.GetPath()}")
    return attribute


def _create_backend_layer(
    path: Path,
    physics_path: Path,
    *,
    backend: Literal["physx", "newton"],
) -> Usd.Stage:
    layer = Sdf.Layer.CreateNew(path.as_posix())
    layer.subLayerPaths = [physics_path.name]
    layer.Save()
    stage = Usd.Stage.Open(layer)
    if stage is None:
        raise ValidationError(f"Could not create {backend} USD layer: {path}")
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = stage.GetPrimAtPath("/Asset")
    if not root:
        raise ValidationError(f"Shared physics layer has no /Asset root: {physics_path}")
    stage.SetDefaultPrim(root)
    stage.OverridePrim("/Asset").SetCustomDataByKey("usdcraft:physicsBackend", backend)
    return stage


def _author_asset_interface(
    path: Path,
    *,
    physics_path: Path,
    physx_path: Path,
    newton_mjc_path: Path,
) -> None:
    stage = Usd.Stage.CreateNew(path.as_posix())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Asset")
    stage.SetDefaultPrim(root.GetPrim())
    root.GetPrim().SetCustomDataByKey("usdcraft:assetStructureVersion", "3.0")
    root.GetPrim().SetCustomDataByKey(
        "usdcraft:physicsBackends",
        Vt.StringArray(["physx", "newton"]),
    )
    variants = root.GetPrim().GetVariantSets().AddVariantSet("Physics")
    payloads = (
        ("none", None),
        ("physics", physics_path.name),
        ("physx", physx_path.name),
        ("newton", newton_mjc_path.name),
    )
    for name, payload in payloads:
        variants.AddVariant(name)
        variants.SetVariantSelection(name)
        with variants.GetVariantEditContext():
            if payload is not None:
                root.GetPrim().GetPayloads().AddPayload(payload, "/Asset")
    variants.SetVariantSelection("physx")
    stage.GetRootLayer().Save()
