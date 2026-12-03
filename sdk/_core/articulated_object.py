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
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

from .action_tests import action_test_errors, build_action_tests
from .assets import AssetContext, coerce_asset_context, resolve_asset_context
from .deformable import SurfaceDeformableProperties
from .errors import ValidationError
from .interactions import (
    PINCH_KINDS,
    AssetCategory,
    Extent,
    Feature,
    FeatureFunction,
    FeatureRegion,
    GraspFreedom,
    Interaction,
    InteractionKind,
    Latch,
    RotationalSymmetry,
    build_categories,
    build_feature,
    build_interaction,
    build_latch,
    build_symmetry,
)
from .liquid import Liquid, build_liquid, particles_name
from .types import (
    Articulation,
    ArticulationType,
    BaseMode,
    BodyModel,
    Box,
    CollisionApproximation,
    Cylinder,
    Geometry,
    Inertial,
    JointDrive,
    Material,
    Mesh,
    Mimic,
    MotionLimits,
    MotionProperties,
    NewtonJointSolverTuning,
    Origin,
    Part,
    PassiveJointSpring,
    PhysicsMaterial,
    PhysxJointResistance,
    RigidBodyProperties,
    Sphere,
    TextureInputRef,
    Vec3,
    Visual,
    _coerce_articulation_type,
    _coerce_body_model,
    _normalize_material_rgba,
)
from .volume import VolumeDeformableProperties

_ALLOW_EXPLICIT_COLLISIONS_ATTR = "_sdk_allow_explicit_collisions"
_SCALAR_ARTICULATION_TYPES = {
    ArticulationType.REVOLUTE,
    ArticulationType.PRISMATIC,
    ArticulationType.CONTINUOUS,
}
_AXIS_ARTICULATION_TYPES = _SCALAR_ARTICULATION_TYPES | {ArticulationType.SPHERICAL}
_ANGULAR_ARTICULATION_TYPES = {
    ArticulationType.REVOLUTE,
    ArticulationType.CONTINUOUS,
}


def _part_name_ref(value: Union[str, Part], *, field_name: str) -> str:
    name: object
    if isinstance(value, str):
        name = value
    else:
        name = getattr(value, "name", None)
        if not isinstance(name, str):
            raise ValidationError(f"{field_name} must be a part name or Part instance")
    name = name.strip()
    if not name:
        raise ValidationError(f"{field_name} must be non-empty")
    return name


def _articulation_name_ref(value: Union[str, Articulation], *, field_name: str) -> str:
    name: object
    if isinstance(value, str):
        name = value
    else:
        name = getattr(value, "name", None)
        if not isinstance(name, str):
            raise ValidationError(
                f"{field_name} must be an articulation name or Articulation instance"
            )
    name = name.strip()
    if not name:
        raise ValidationError(f"{field_name} must be non-empty")
    return name


@dataclass
class ArticulatedObject:
    """Root object model for articulated products and assemblies."""

    name: str
    parts: List[Part] = field(default_factory=list)
    articulations: List[Articulation] = field(default_factory=list)
    materials: List[Material] = field(default_factory=list)
    physics_materials: List[PhysicsMaterial] = field(default_factory=list)
    base_mode: BaseMode | str = BaseMode.FLOATING
    meta: Dict[str, object] = field(default_factory=dict)
    assets: Optional[AssetContext] = None
    interactions: List[Interaction] = field(default_factory=list)
    latches: List[Latch] = field(default_factory=list)
    symmetry: Optional[RotationalSymmetry] = None
    categories: List[AssetCategory] = field(default_factory=list)
    features: List[Feature] = field(default_factory=list)
    # Rigid Part name -> what it is mounted on (see ``mount``).
    mounts: Dict[str, str] = field(default_factory=dict)
    # FIXED deformable attachments outside the Part tree (see ``attach``).
    attachments: List[Articulation] = field(default_factory=list)
    # Joints closing a mechanism's loop outside the Part tree (see ``close_loop``).
    loop_joints: List[Articulation] = field(default_factory=list)
    # Liquids held in rigid containers (see ``add_liquid``).
    liquids: List[Liquid] = field(default_factory=list)
    # The declared action test plan (see ``action_tests``); None when none is declared.
    action_test_plan: Optional[tuple[str, ...]] = None
    _part_index: Dict[str, Part] = field(default_factory=dict, init=False, repr=False)
    _articulation_index: Dict[str, Articulation] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        try:
            self.base_mode = (
                self.base_mode
                if isinstance(self.base_mode, BaseMode)
                else BaseMode(str(self.base_mode))
            )
        except ValueError as exc:
            raise ValidationError(f"Unknown base mode: {self.base_mode!r}") from exc
        self.assets = resolve_asset_context(self.assets)
        for part in self.parts:
            part.assets = coerce_asset_context(getattr(part, "assets", None)) or self.assets

    @property
    def links(self) -> List[Part]:
        return self.parts

    @links.setter
    def links(self, value: List[Part]) -> None:
        self.parts = value

    @property
    def joints(self) -> List[Articulation]:
        return self.articulations

    @joints.setter
    def joints(self, value: List[Articulation]) -> None:
        self.articulations = value

    def part(
        self,
        name: str,
        *,
        visuals: Optional[Iterable[Visual]] = None,
        inertial: Optional[Inertial] = None,
        rigid_body: Optional[RigidBodyProperties] = None,
        body_model: BodyModel | str = BodyModel.RIGID,
        surface_deformable: SurfaceDeformableProperties | None = None,
        volume_deformable: VolumeDeformableProperties | None = None,
        meta: Optional[Dict[str, object]] = None,
    ) -> Part:
        part = Part(
            name=name,
            visuals=list(visuals or []),
            collisions=[],
            inertial=inertial,
            rigid_body=rigid_body,
            body_model=body_model,
            surface_deformable=surface_deformable,
            volume_deformable=volume_deformable,
            meta=dict(meta or {}),
            assets=self.assets,
        )
        self.parts.append(part)
        self._part_index[name] = part
        return part

    def link(
        self,
        name: str,
        *,
        visuals: Optional[Iterable[Visual]] = None,
        inertial: Optional[Inertial] = None,
        rigid_body: Optional[RigidBodyProperties] = None,
        body_model: BodyModel | str = BodyModel.RIGID,
        surface_deformable: SurfaceDeformableProperties | None = None,
        volume_deformable: VolumeDeformableProperties | None = None,
        meta: Optional[Dict[str, object]] = None,
    ) -> Part:
        return self.part(
            name,
            visuals=visuals,
            inertial=inertial,
            rigid_body=rigid_body,
            body_model=body_model,
            surface_deformable=surface_deformable,
            volume_deformable=volume_deformable,
            meta=meta,
        )

    def articulation(
        self,
        name: str,
        articulation_type: Union[ArticulationType, str],
        parent: Union[str, Part],
        child: Union[str, Part],
        *,
        origin: Optional[Origin] = None,
        axis: Optional[Vec3] = None,
        cone_deg: Optional[float] = None,
        motion_limits: Optional[MotionLimits] = None,
        motion_properties: Optional[MotionProperties] = None,
        newton_joint_solver_tuning: Optional[NewtonJointSolverTuning] = None,
        passive_spring: Optional[PassiveJointSpring] = None,
        physx_joint_resistance: Optional[PhysxJointResistance] = None,
        physx_armature: Optional[float] = None,
        drive: Optional[JointDrive] = None,
        mimic: Optional[Mimic] = None,
        meta: Optional[Dict[str, object]] = None,
    ) -> Articulation:
        try:
            resolved_type = (
                articulation_type
                if isinstance(articulation_type, ArticulationType)
                else ArticulationType(str(articulation_type))
            )
        except ValueError as exc:
            raise ValidationError(f"Unknown articulation type: {articulation_type}") from exc

        articulation = Articulation(
            name=name,
            articulation_type=resolved_type,
            parent=_part_name_ref(parent, field_name="parent"),
            child=_part_name_ref(child, field_name="child"),
            origin=origin or Origin(),
            axis=axis or (0.0, 0.0, 1.0),
            cone_deg=cone_deg,
            motion_limits=motion_limits,
            motion_properties=motion_properties,
            newton_joint_solver_tuning=newton_joint_solver_tuning,
            passive_spring=passive_spring,
            physx_joint_resistance=physx_joint_resistance,
            physx_armature=physx_armature,
            drive=drive,
            mimic=mimic,
            meta=dict(meta or {}),
        )
        self.articulations.append(articulation)
        self._articulation_index[name] = articulation
        return articulation

    def joint(
        self,
        name: str,
        joint_type: Union[ArticulationType, str],
        parent: Union[str, Part],
        child: Union[str, Part],
        *,
        origin: Optional[Origin] = None,
        axis: Optional[Vec3] = None,
        cone_deg: Optional[float] = None,
        limit: Optional[MotionLimits] = None,
        dynamics: Optional[MotionProperties] = None,
        newton_joint_solver_tuning: Optional[NewtonJointSolverTuning] = None,
        passive_spring: Optional[PassiveJointSpring] = None,
        physx_joint_resistance: Optional[PhysxJointResistance] = None,
        physx_armature: Optional[float] = None,
        drive: Optional[JointDrive] = None,
        mimic: Optional[Mimic] = None,
        meta: Optional[Dict[str, object]] = None,
    ) -> Articulation:
        return self.articulation(
            name,
            articulation_type=joint_type,
            parent=parent,
            child=child,
            origin=origin,
            axis=axis,
            cone_deg=cone_deg,
            motion_limits=limit,
            motion_properties=dynamics,
            newton_joint_solver_tuning=newton_joint_solver_tuning,
            passive_spring=passive_spring,
            physx_joint_resistance=physx_joint_resistance,
            physx_armature=physx_armature,
            drive=drive,
            mimic=mimic,
            meta=meta,
        )

    def interaction(
        self,
        name: str,
        kind: Union[InteractionKind, str],
        part: Union[str, Part, Any],
        *,
        point: Optional[Vec3] = None,
        approach: Vec3,
        at: Optional[float] = None,
        closing: Optional[Vec3] = None,
        width: Optional[float] = None,
        joint: Union[str, Articulation, None] = None,
        start: Optional[float] = None,
        target: Optional[float] = None,
        distance: Optional[float] = None,
        description: str = "",
        extent: Optional[Extent] = None,
        normal: Optional[Vec3] = None,
        depth: Optional[float] = None,
        serves: Union[str, Interaction, Sequence[Union[str, Interaction]], None] = None,
        tilt_axis: Optional[Vec3] = None,
        tilt_angle: Optional[float] = None,
        action: Optional[str] = None,
        freedom: Optional[GraspFreedom] = None,
        drags_body: Optional[bool] = None,
        retracts: Optional[bool] = None,
    ) -> Interaction:
        """Declare one normal-use operation or functional feature on ``part`` and its pose.

        ``point`` is where the operation acts in the part frame and ``approach`` the direction the
        end effector or the other object travels at contact. Joint kinds (pull, rotate, turn,
        press, push, toggle) name the ``joint`` that moves ``part`` and its values ``start``
        (default 0, the authored rest pose) and ``target``, in meters or radians. ``receive`` and
        ``insert`` go in along ``approach``; ``pour`` flows out along ``approach`` with an optional
        ``tilt_axis``/``tilt_angle``; ``support`` is a face approached from outside; ``hang`` hangs
        on along ``approach``. ``extent`` sizes the acting region (required for pour, support and
        insert).

        A ``pull`` without ``joint``, ``start`` or ``target`` draws ``part`` away freely from
        ``point``; ``drags_body`` (required there) is True when the whole object follows (a
        leash's handle) and False when the part extends while the body stays (a badge reel's
        clip). ``stretch`` pulls an elastic part (a dynamic surface or volume, or a rod) long by
        its two ends; ``retracts`` (default True) says it springs back to its length.
        ``turn_page`` turns a dynamic surface leaf over the edge it is bound by to a rigid part.

        On a rod from ``add_rod`` (pass the ``Rod`` or its name as ``part``), ``at`` places
        the operation that many meters along the rod from its start instead of ``point``, with
        ``approach`` in the rod start Part's frame.

        ``pick`` is where a hand takes the asset to lift and carry it, optionally with the
        ``closing`` axis and ``width`` of a two-finger pinch. The remaining parameters
        (``freedom``, ``distance``, ``normal``, ``depth``, ``serves``, ``action``) and the
        ``push_object`` and ``work_surface`` kinds are accepted so existing models rebuild
        unchanged.
        """

        if any(existing.name == name for existing in self.interactions):
            raise ValidationError(f"Duplicate interaction name: {name!r}")
        part_name = _part_name_ref(part, field_name="part")
        member = self._cable_member(part_name)
        resolved_at: Optional[float] = None
        if member is not None:
            from .cable import resolve_cable_hold

            if at is None or point is not None:
                raise ValidationError(
                    f"interaction {name!r} on cable {member!r} takes at= (meters along the "
                    "cable from its start) instead of point="
                )
            hold = resolve_cable_hold(self, member, at, approach, closing)
            part_name, point, approach = hold.segment, hold.point, hold.approach
            resolved_at = float(at)
            if str(getattr(kind, "value", kind)) in {item.value for item in PINCH_KINDS}:
                closing = hold.closing
                width = 2.0 * hold.radius if width is None else width
        elif at is not None:
            raise ValidationError(f"interaction {name!r} at= belongs to a rod from add_rod")
        elif point is None:
            raise ValidationError(f"interaction {name!r} requires point= in the part frame")
        interaction = build_interaction(
            name,
            kind,
            part_name,
            point=point,
            approach=approach,
            closing=closing,
            width=width,
            joint=joint.name if isinstance(joint, Articulation) else joint,
            start=start,
            target=target,
            distance=distance,
            description=description,
            extent=extent,
            normal=normal,
            depth=depth,
            serves=serves,
            tilt_axis=tilt_axis,
            tilt_angle=tilt_angle,
            action=action,
            freedom=freedom,
            drags_body=drags_body,
            retracts=retracts,
        )
        if member is not None:
            interaction = replace(interaction, member=member, at=resolved_at)
        self.interactions.append(interaction)
        return interaction

    def _cable_member(self, name: str) -> Optional[str]:
        """The cable called ``name``, when ``name`` names a cable and no Part."""

        if any(part.name == name for part in self.parts):
            return None
        for part in self.parts:
            if part.meta.get("usdcraft:flexibleMember") == name and isinstance(
                part.meta.get("usdcraft:cable"), dict
            ):
                return name
        return None

    def feature(
        self,
        name: str,
        function: Union[FeatureFunction, str],
        part: Union[str, Part, Any],
        *,
        visuals: Union[str, Sequence[str], None] = None,
        span: Optional[Sequence[float]] = None,
        regions: Union[FeatureRegion, Sequence[FeatureRegion], None] = None,
        graspable: bool = True,
        avoid_reason: Optional[str] = None,
        serves: Union[str, Interaction, Sequence[Union[str, Interaction]], None] = None,
        description: str = "",
    ) -> Feature:
        """Declare a functional piece of ``part``'s geometry, such as its handle or spout.

        ``visuals`` names the visuals the feature consists of; ``regions`` (``FeatureRegion``
        volumes in the part frame) selects the faces inside them on a fused mesh, within
        ``visuals`` when both are given. ``description`` is one sentence on the piece, including
        why a hand should not hold it when that applies; ``serves`` names the interactions it is
        used for. ``graspable``/``avoid_reason`` are accepted so existing models rebuild
        unchanged.
        On a rod from ``add_rod`` (the ``Rod`` or its name as ``part``), ``span`` is the
        stretch it covers, ``(start, end)`` in meters along the cable from its start.
        """

        if any(existing.name == name for existing in self.features):
            raise ValidationError(f"Duplicate feature name: {name!r}")
        part_name = _part_name_ref(part, field_name="part")
        member = self._cable_member(part_name)
        if member is not None and span is not None:
            from .cable import cable_segments

            length = cable_segments(self, member)[-1][2]
            if float(span[1]) > length + 1e-9:
                raise ValidationError(
                    f"feature {name!r} span ends beyond cable {member!r} length {length:.4f} m"
                )
        feature = build_feature(
            name,
            function,
            part_name,
            visuals=visuals,
            regions=regions,
            graspable=graspable,
            avoid_reason=avoid_reason,
            serves=serves,
            description=description,
            member=member,
            span=span,
        )
        self.features.append(feature)
        return feature

    def attach(
        self, name: str, deformable: Union[str, Part], other: Union[str, Part]
    ) -> Articulation:
        """Fasten dynamic surface or volume ``deformable`` to ``other`` as well, outside the
        Part tree: a folding stool's seat sewn to both of its crossed frames, which are already
        joined to each other by their hinge, so the seat cannot be a child of both. It is a FIXED
        deformable attachment like a FIXED articulation's, with the same pairs allowed (a rigid
        Part, a dynamic volume, or a surface to a volume) and no USD joint."""

        attachment = Articulation(
            name=str(name),
            articulation_type=ArticulationType.FIXED,
            parent=_part_name_ref(other, field_name="other"),
            child=_part_name_ref(deformable, field_name="deformable"),
        )
        self.attachments.append(attachment)
        return attachment

    def close_loop(
        self,
        name: str,
        articulation_type: Union[ArticulationType, str],
        parent: Union[str, Part],
        child: Union[str, Part],
        *,
        origin: Optional[Origin] = None,
        axis: Optional[Vec3] = None,
    ) -> Articulation:
        """Join RIGID Part ``child`` to ``parent`` a second way, closing a mechanism's loop: a
        four-bar or scissor linkage, a toggle clamp's link, a strut or ram between a frame and the
        lid or boom it holds. Both Parts are already joined through the Part tree; this joint is
        solved outside it. ``articulation_type`` is REVOLUTE, PRISMATIC or SPHERICAL; it takes no
        limits, drive or resistance, which the tree joints of the loop carry. ``origin`` places
        the joint frame in ``parent``'s frame and ``axis`` is in that frame, as for
        ``articulation``; the child side is the same place at rest, so the loop is closed there."""

        joint = Articulation(
            name=str(name),
            articulation_type=articulation_type,
            parent=_part_name_ref(parent, field_name="parent"),
            child=_part_name_ref(child, field_name="child"),
            origin=origin or Origin(),
            axis=axis if axis is not None else (0.0, 0.0, 1.0),
        )
        self.loop_joints.append(joint)
        return joint

    def mount(self, part: Union[str, Part], *, reason: str) -> None:
        """Declare ``part`` as where the object is installed: the rod, rail, bracket or door hook
        a consuming scene fixes in place so the object hangs at its authored pose (a curtain on
        its rod, a shoe organizer on its door hooks). The asset root stays ``FLOATING``; the scene
        holds the mount. ``part`` is a RIGID Part; ``reason`` says what it is mounted on."""

        name = _part_name_ref(part, field_name="part")
        if not str(reason).strip():
            raise ValidationError(f"mount({name!r}) requires a non-empty reason")
        self.mounts[name] = str(reason).strip()

    def add_liquid(
        self,
        name: str,
        container: Union[str, Part],
        *,
        fill: Optional[float] = None,
        volume: Optional[float] = None,
        liquid: str = "water",
    ) -> Liquid:
        """Fill RIGID Part ``container`` with ``liquid``: a glass of water, a mug of coffee.

        Give ``fill`` (share of the cavity depth, 0 to 0.95) or ``volume`` [m3]. The container's
        collision must keep its hollow; export fills the enclosed cavity with PhysX fluid
        particles that pour out when the container tips. PhysX only: Newton and URDF have no
        liquid."""

        declared = build_liquid(
            name, _part_name_ref(container, field_name="container"), fill, liquid, volume
        )
        self.liquids.append(declared)
        return declared

    def action_tests(self, *names: str) -> tuple[str, ...]:
        """Declare which simulation action tests the asset is meant to pass, by name: ``drop``,
        ``pick``, ``gravity_hold``, ``joint_sweep``, ``rod_root_hold``, ``cloth_drape``,
        ``liquid_carry_pour``, ``squeeze``, ``open_close``, ``stretch``, ``hang``,
        ``place_in``, ``turn_page``, ``fold``. ``drop`` and ``pick`` run for every asset, listed or
        not. Declare the plan once; a test that acts on an interaction or a body needs it (an
        ``open_close`` a joint operation, a ``fold`` a dynamic surface), which ``validate``
        checks."""

        if self.action_test_plan is not None:
            raise ValidationError("action_tests() is declared once, with every test name")
        self.action_test_plan = build_action_tests(names)
        return self.action_test_plan

    def rotational_symmetry(
        self, order: Union[int, str], *, center: Sequence[float] = (0.0, 0.0)
    ) -> RotationalSymmetry:
        """Declare that the asset looks the same after turning ``360/order`` degrees about +Z.

        The axis is the root +Z through ``center`` (x, y in meters). ``order`` is 1 for an asset
        with no such symmetry, 2, 4, ... for a half- or quarter-turn, or ``"continuous"`` for a
        body of revolution.
        """

        self.symmetry = build_symmetry(order, center)
        return self.symmetry

    def categorize(self, *categories: Union[AssetCategory, str]) -> List[AssetCategory]:
        """Record ``AssetCategory`` values; accepted so existing models rebuild unchanged."""

        self.categories = build_categories([*self.categories, *categories])
        return list(self.categories)

    def latch(
        self,
        name: str,
        joint: Union[str, Articulation],
        *,
        hold: float,
        release_joint: Union[str, Articulation],
        release_at: float,
        description: str = "",
    ) -> Latch:
        """Record a catch that holds ``joint`` at ``hold`` until ``release_joint`` frees it.

        Accepted so existing models rebuild unchanged; the joint's own ``passive_spring`` or
        ``drive`` carries the physics of a sprung lid or carriage.

        The catch engages whenever ``joint`` reaches ``hold`` and releases when ``release_joint``
        moves from its rest value to ``release_at`` (a lid release button pressed, a cancel key);
        ``joint`` then moves under its own ``passive_spring`` or ``drive``. Values are meters or
        radians. The consuming simulator enforces the hold and release.
        """

        if any(existing.name == name for existing in self.latches):
            raise ValidationError(f"Duplicate latch name: {name!r}")
        latch = build_latch(
            name,
            joint.name if isinstance(joint, Articulation) else joint,
            hold=hold,
            release_joint=(
                release_joint.name if isinstance(release_joint, Articulation) else release_joint
            ),
            release_at=release_at,
            description=description,
        )
        self.latches.append(latch)
        return latch

    def material(
        self,
        name: str,
        *,
        rgba: Optional[Sequence[float]] = None,
        color: Optional[Sequence[float]] = None,
        texture: Optional[str] = None,
        metallic: Optional[float] = None,
        roughness: Optional[float] = None,
        emissive: Optional[Sequence[float]] = None,
        transmission: Optional[float] = None,
        ior: Optional[float] = None,
        clearcoat: Optional[float] = None,
        clearcoat_roughness: Optional[float] = None,
        base_color_texture: Optional[TextureInputRef] = None,
        metallic_texture: Optional[TextureInputRef] = None,
        roughness_texture: Optional[TextureInputRef] = None,
        normal_texture: Optional[TextureInputRef] = None,
        occlusion_texture: Optional[TextureInputRef] = None,
        emissive_texture: Optional[TextureInputRef] = None,
        opacity_texture: Optional[TextureInputRef] = None,
    ) -> Material:
        if rgba is not None and color is not None:
            raise ValidationError("Material cannot set both rgba and color")
        material = Material(
            name=name,
            rgba=_normalize_material_rgba(
                rgba if rgba is not None else color,
                field_name="Material rgba",
            ),
            texture=texture,
            metallic=metallic,
            roughness=roughness,
            emissive=emissive,
            transmission=transmission,
            ior=ior,
            clearcoat=clearcoat,
            clearcoat_roughness=clearcoat_roughness,
            base_color_texture=base_color_texture,
            metallic_texture=metallic_texture,
            roughness_texture=roughness_texture,
            normal_texture=normal_texture,
            occlusion_texture=occlusion_texture,
            emissive_texture=emissive_texture,
            opacity_texture=opacity_texture,
        )
        self.materials.append(material)
        return material

    def physics_material(
        self,
        name: str,
        *,
        static_friction: float = 0.5,
        dynamic_friction: float = 0.5,
        restitution: float = 0.0,
        density: float | None = None,
        compliant_contact_stiffness: float | None = None,
        compliant_contact_damping: float | None = None,
    ) -> PhysicsMaterial:
        material = PhysicsMaterial(
            name=name,
            static_friction=static_friction,
            dynamic_friction=dynamic_friction,
            restitution=restitution,
            density=density,
            compliant_contact_stiffness=compliant_contact_stiffness,
            compliant_contact_damping=compliant_contact_damping,
        )
        self.physics_materials.append(material)
        return material

    def _rebuild_indices_if_needed(self) -> None:
        self._part_index = {part.name: part for part in self.parts}
        self._articulation_index = {
            articulation.name: articulation for articulation in self.articulations
        }

    def get_part(self, name: Union[str, Part]) -> Part:
        self._rebuild_indices_if_needed()
        key = _part_name_ref(name, field_name="name")
        part = self._part_index.get(key)
        if part is None:
            self._part_index = {p.name: p for p in self.parts}
            part = self._part_index.get(key)
        if part is None:
            raise ValidationError(f"Unknown part: {name!r}")
        return part

    def get_link(self, name: Union[str, Part]) -> Part:
        return self.get_part(name)

    def get_articulation(self, name: Union[str, Articulation]) -> Articulation:
        self._rebuild_indices_if_needed()
        key = _articulation_name_ref(name, field_name="name")
        articulation = self._articulation_index.get(key)
        if articulation is None:
            self._articulation_index = {a.name: a for a in self.articulations}
            articulation = self._articulation_index.get(key)
        if articulation is None:
            raise ValidationError(f"Unknown articulation: {name!r}")
        return articulation

    def get_joint(self, name: Union[str, Articulation]) -> Articulation:
        return self.get_articulation(name)

    def root_parts(self) -> List[Part]:
        child_names = {articulation.child for articulation in self.articulations}
        return [part for part in self.parts if part.name not in child_names]

    def root_links(self) -> List[Part]:
        return self.root_parts()

    def validate(
        self,
        *,
        strict: bool = True,
        strict_mesh_paths: bool = False,
    ) -> None:
        if not self.parts:
            raise ValidationError("Articulated object must contain at least one part")

        part_names = [part.name for part in self.parts]
        if len(set(part_names)) != len(part_names):
            raise ValidationError("Part names must be unique")

        articulation_names = [articulation.name for articulation in self.articulations]
        if len(set(articulation_names)) != len(articulation_names):
            raise ValidationError("Articulation names must be unique")
        articulation_lookup = {
            articulation.name: articulation for articulation in self.articulations
        }

        material_names = [material.name for material in self.materials]
        if len(set(material_names)) != len(material_names):
            raise ValidationError("Material names must be unique")
        material_name_set = set(material_names)
        physics_material_names = [material.name for material in self.physics_materials]
        if len(set(physics_material_names)) != len(physics_material_names):
            raise ValidationError("Physics material names must be unique")
        physics_material_name_set = set(physics_material_names)
        for material in self.materials:
            _validate_material(material, f"material {material.name!r}")
        for physics_material in self.physics_materials:
            _validate_physics_material(
                physics_material, f"physics material {physics_material.name!r}"
            )

        part_name_set = set(part_names)
        part_lookup = {part.name: part for part in self.parts}
        for part in self.parts:
            part.body_model = _coerce_body_model(part.body_model)
        child_to_articulation: Dict[str, Articulation] = {}
        for articulation in self.articulations:
            context = f"articulation {articulation.name!r}"
            _validate_origin(articulation.origin, f"{context} origin")
            _validate_finite_vector(articulation.axis, f"{context} axis", length=3)
            if articulation.cone_deg is not None:
                _require_finite(articulation.cone_deg, f"{context} cone_deg")
            if articulation.motion_limits is not None:
                _validate_optional_finite_fields(
                    articulation.motion_limits,
                    ("effort", "velocity", "lower", "upper"),
                    f"{context} motion_limits",
                )
            if articulation.motion_properties is not None:
                _validate_optional_finite_fields(
                    articulation.motion_properties,
                    ("damping", "friction"),
                    f"{context} motion_properties",
                )
            if articulation.newton_joint_solver_tuning is not None:
                _validate_newton_joint_solver_tuning(
                    articulation.newton_joint_solver_tuning,
                    f"{context} newton_joint_solver_tuning",
                )
            if articulation.passive_spring is not None:
                _validate_passive_joint_spring(
                    articulation.passive_spring,
                    f"{context} passive_spring",
                )
            if articulation.physx_joint_resistance is not None:
                _validate_joint_resistance(
                    articulation.physx_joint_resistance,
                    f"{context} physx_joint_resistance",
                )
            if articulation.physx_armature is not None:
                _require_finite(articulation.physx_armature, f"{context} physx_armature")
            if articulation.drive is not None:
                _validate_optional_finite_fields(
                    articulation.drive,
                    (
                        "target_position",
                        "target_velocity",
                        "stiffness",
                        "damping",
                        "max_force",
                    ),
                    f"{context} drive",
                )
            if articulation.mimic is not None:
                _require_finite(
                    articulation.mimic.multiplier,
                    f"{context} mimic.multiplier",
                )
                _require_finite(articulation.mimic.offset, f"{context} mimic.offset")
            if articulation.parent not in part_name_set:
                raise ValidationError(
                    f"Articulation {articulation.name!r} references missing parent part {articulation.parent!r}"
                )
            if articulation.child not in part_name_set:
                raise ValidationError(
                    f"Articulation {articulation.name!r} references missing child part {articulation.child!r}"
                )
            if articulation.parent == articulation.child:
                raise ValidationError(
                    f"Articulation {articulation.name!r} parent and child cannot be the same"
                )
            nonrigid_part_names = [
                part_name
                for part_name in (articulation.parent, articulation.child)
                if part_lookup[part_name].body_model != BodyModel.RIGID
            ]
            # A static non-rigid Part (a rest shape) is welded to its parent; a dynamic surface
            # or volume is FIXED where it is sewn, moulded or glued (a deformable attachment)
            # and FLOATING where it is a separate loose piece that only touches the others.
            static_part_names = [
                name for name in nonrigid_part_names if part_lookup[name].rigid_in_simulation
            ]
            kind = articulation.articulation_type
            if kind == ArticulationType.FLOATING and static_part_names:
                raise ValidationError(
                    f"Articulation {articulation.name!r} is FLOATING but "
                    f"{', '.join(repr(name) for name in static_part_names)} is a static "
                    "rest-shape part, which is welded to its parent: give it "
                    "SurfaceDeformableProperties or VolumeDeformableProperties to simulate it as "
                    "a separate body, or make it RIGID"
                )
            if nonrigid_part_names and kind not in (
                ArticulationType.FIXED,
                ArticulationType.FLOATING,
            ):
                raise ValidationError(
                    f"Articulation {articulation.name!r} must be fixed because it involves "
                    f"non-rigid part(s): {', '.join(repr(name) for name in nonrigid_part_names)}; "
                    "a dynamic surface or volume takes FIXED where it is sewn, moulded or glued "
                    "to the other part and FLOATING where it is a separate loose piece that only "
                    "touches it (the second sock of a pair, the top half of a split bun)"
                )
            if kind == ArticulationType.FIXED and all(
                part_lookup[part_name].surface_deformable is not None
                for part_name in (articulation.parent, articulation.child)
            ):
                # PhysX 110 auto deformable attachments cover rigid, volume and surface-volume
                # pairs; a surface-surface attachment is not supported and would hold nothing.
                raise ValidationError(
                    f"Articulation {articulation.name!r} joins two dynamic surfaces "
                    f"({articulation.parent!r} and {articulation.child!r}); PhysX cannot attach a "
                    "dynamic surface to another one. Sew cloth panels of the same fabric into one "
                    "SURFACE_DEFORMABLE mesh with sew_panels (or flat_garment for a garment or "
                    "bag laid flat), or make one side a RIGID fitting; two cloths that are "
                    "separate pieces take a FLOATING edge instead"
                )
            for role, part_name in (("parent", articulation.parent), ("child", articulation.child)):
                referenced_part = part_lookup[part_name]
                if (
                    referenced_part.rigid_body is not None
                    and not referenced_part.rigid_body.enabled
                ):
                    raise ValidationError(
                        f"Articulation {articulation.name!r} {role} part {part_name!r} "
                        "cannot disable its rigid body"
                    )
            if articulation.child in child_to_articulation:
                raise ValidationError(
                    f"Part {articulation.child!r} has multiple parent articulations: "
                    f"{child_to_articulation[articulation.child].name!r} and {articulation.name!r}"
                )
            child_to_articulation[articulation.child] = articulation

            if strict and articulation.articulation_type in _AXIS_ARTICULATION_TYPES:
                if len(articulation.axis) != 3:
                    raise ValidationError(
                        f"Articulation {articulation.name!r} axis must have 3 values"
                    )
                if _norm(articulation.axis) == 0.0:
                    raise ValidationError(
                        f"Articulation {articulation.name!r} axis must be non-zero"
                    )

            if articulation.articulation_type == ArticulationType.SPHERICAL:
                if strict and articulation.cone_deg is None:
                    raise ValidationError(
                        f"Spherical articulation {articulation.name!r} must set cone_deg"
                    )
                if articulation.cone_deg is not None and (
                    not math.isfinite(articulation.cone_deg)
                    or not 0.0 < articulation.cone_deg <= 180.0
                ):
                    raise ValidationError(
                        f"Spherical articulation {articulation.name!r} cone_deg must be in (0, 180]"
                    )
            elif articulation.cone_deg is not None:
                raise ValidationError(
                    f"Articulation {articulation.name!r} only supports cone_deg on spherical "
                    "articulations"
                )

            if strict and articulation.articulation_type in {
                ArticulationType.REVOLUTE,
                ArticulationType.PRISMATIC,
            }:
                if articulation.motion_limits is None:
                    raise ValidationError(
                        f"Articulation {articulation.name!r} must include motion limits"
                    )
                if (
                    articulation.motion_limits.lower is None
                    or articulation.motion_limits.upper is None
                ):
                    raise ValidationError(
                        f"Articulation {articulation.name!r} requires lower and upper limits"
                    )

            if strict and articulation.articulation_type == ArticulationType.CONTINUOUS:
                if articulation.motion_limits is None:
                    raise ValidationError(
                        f"Continuous articulation {articulation.name!r} must set "
                        "motion_limits=MotionLimits(effort=..., velocity=...) and "
                        "cannot set lower/upper limits"
                    )
                if (
                    articulation.motion_limits.lower is not None
                    or articulation.motion_limits.upper is not None
                ):
                    raise ValidationError(
                        f"Articulation {articulation.name!r} cannot include lower/upper limits"
                    )

            if (
                articulation.motion_limits
                and articulation.articulation_type not in _SCALAR_ARTICULATION_TYPES
            ):
                raise ValidationError(
                    f"Articulation {articulation.name!r} does not support motion limits"
                )
            if (
                articulation.motion_properties is not None
                and articulation.articulation_type not in _SCALAR_ARTICULATION_TYPES
            ):
                raise ValidationError(
                    f"Articulation {articulation.name!r} does not support motion properties"
                )
            if (
                articulation.newton_joint_solver_tuning is not None
                and articulation.articulation_type not in _SCALAR_ARTICULATION_TYPES
            ):
                raise ValidationError(
                    f"Articulation {articulation.name!r} does not support Newton joint solver "
                    "tuning"
                )
            if (
                articulation.passive_spring is not None
                and articulation.articulation_type not in _SCALAR_ARTICULATION_TYPES
            ):
                raise ValidationError(
                    f"Articulation {articulation.name!r} does not support a passive spring"
                )
            if (
                articulation.physx_joint_resistance is not None
                and articulation.articulation_type not in _SCALAR_ARTICULATION_TYPES
            ):
                raise ValidationError(
                    f"Articulation {articulation.name!r} does not support PhysX joint resistance"
                )
            if (
                articulation.physx_armature is not None
                and articulation.articulation_type not in _SCALAR_ARTICULATION_TYPES
                and articulation.articulation_type != ArticulationType.SPHERICAL
            ):
                raise ValidationError(
                    f"Articulation {articulation.name!r} does not support PhysX armature"
                )

            if articulation.motion_limits:
                if (
                    articulation.motion_limits.effort <= 0
                    or articulation.motion_limits.velocity <= 0
                ):
                    raise ValidationError(
                        f"Articulation {articulation.name!r} limits must be positive"
                    )
                if (
                    articulation.motion_limits.lower is not None
                    and articulation.motion_limits.upper is not None
                    and articulation.motion_limits.lower > articulation.motion_limits.upper
                ):
                    raise ValidationError(
                        f"Articulation {articulation.name!r} lower limit exceeds upper limit"
                    )
                if (
                    articulation.articulation_type
                    in {ArticulationType.REVOLUTE, ArticulationType.PRISMATIC}
                    and articulation.motion_limits.lower is not None
                    and articulation.motion_limits.upper is not None
                    and not (
                        articulation.motion_limits.lower <= 0.0 <= articulation.motion_limits.upper
                    )
                ):
                    raise ValidationError(
                        f"Articulation {articulation.name!r} limits must include q=0 "
                        "as the assembled rest pose"
                    )

        for articulation in self.articulations:
            if articulation.passive_spring is not None and articulation.drive is not None:
                raise ValidationError(
                    f"Articulation {articulation.name!r} cannot set passive_spring with drive; "
                    "one scalar joint cannot carry both passive-spring and active-drive "
                    "reference semantics"
                )
            if (
                articulation.drive is not None
                and _motion_domain(articulation.articulation_type) is None
            ):
                raise ValidationError(
                    f"Articulation {articulation.name!r} only supports drives on "
                    "revolute, continuous, or prismatic articulations"
                )
            mimic = articulation.mimic
            if mimic is None:
                continue
            if _motion_domain(articulation.articulation_type) is None:
                raise ValidationError(
                    f"Articulation {articulation.name!r} only supports mimic on "
                    "revolute, continuous, or prismatic articulations"
                )
            source = articulation_lookup.get(mimic.joint)
            if source is None:
                raise ValidationError(
                    f"Articulation {articulation.name!r} mimic references missing articulation "
                    f"{mimic.joint!r}"
                )
            if source.name == articulation.name:
                raise ValidationError(f"Articulation {articulation.name!r} cannot mimic itself")
            if _motion_domain(source.articulation_type) is None:
                raise ValidationError(
                    f"Articulation {articulation.name!r} mimic source {source.name!r} must be "
                    "revolute, continuous, or prismatic"
                )

        _validate_mimic_cycles(articulation_lookup)

        for part in self.parts:
            if part.surface_deformable is not None:
                if not isinstance(part.surface_deformable, SurfaceDeformableProperties):
                    raise ValidationError("surface_deformable must be SurfaceDeformableProperties")
                if part.body_model != BodyModel.SURFACE_DEFORMABLE:
                    raise ValidationError("surface_deformable requires SURFACE_DEFORMABLE")
                if self.base_mode != BaseMode.FLOATING:
                    raise ValidationError("Dynamic surfaces require BaseMode.FLOATING")
                sheets = [visual for visual in part.visuals if visual.collidable]
                if len(sheets) != 1 or not isinstance(sheets[0].geometry, Mesh):
                    raise ValidationError(
                        "Dynamic surface requires exactly one collidable Mesh visual, its "
                        "simulation surface; decorations that bend with it (a printed label, a "
                        "patch, a decal) are collidable=False Mesh visuals"
                    )
                for visual in part.visuals:
                    if not isinstance(visual.geometry, Mesh):
                        raise ValidationError(
                            f"Dynamic surface decoration {visual.name!r} must be a Mesh visual "
                            "(mesh_from_geometry) so it can bend with the surface"
                        )
            if part.volume_deformable is not None:
                if not isinstance(part.volume_deformable, VolumeDeformableProperties):
                    raise ValidationError("volume_deformable must be VolumeDeformableProperties")
                if part.body_model != BodyModel.VOLUME_DEFORMABLE:
                    raise ValidationError("volume_deformable requires VOLUME_DEFORMABLE")
                if part.surface_deformable is not None:
                    raise ValidationError("A Part is either a dynamic surface or a dynamic volume")
                if self.base_mode != BaseMode.FLOATING:
                    raise ValidationError("Dynamic volumes require BaseMode.FLOATING")
                bodies = [visual for visual in part.visuals if visual.collidable]
                if len(bodies) != 1 or not isinstance(bodies[0].geometry, Mesh):
                    raise ValidationError(
                        "Dynamic volume requires exactly one collidable Mesh visual, its body "
                        "surface; decorations that deform with it are collidable=False Mesh visuals"
                    )
                for visual in part.visuals:
                    if not isinstance(visual.geometry, Mesh):
                        raise ValidationError(
                            f"Dynamic volume decoration {visual.name!r} must be a Mesh visual "
                            "(mesh_from_geometry) so it can deform with the body"
                        )
            if not part.rigid_in_simulation:
                kind = "surface" if part.surface_deformable is not None else "volume"
                if part.inertial is not None:
                    raise ValidationError(
                        f"Dynamic {kind} {part.name!r} cannot define inertial properties"
                    )
                if part.rigid_body is not None:
                    raise ValidationError(
                        f"Dynamic {kind} {part.name!r} cannot define rigid_body properties"
                    )
            if part.inertial:
                _validate_inertial(part.inertial, f"part {part.name!r} inertial")
                if part.inertial.mass <= 0:
                    raise ValidationError(f"Part {part.name!r} inertial mass must be positive")
            if (
                part.rigid_body is not None
                and part.rigid_body.physics_material is not None
                and part.rigid_body.physics_material not in physics_material_name_set
            ):
                raise ValidationError(
                    f"Part {part.name!r} references unknown physics material "
                    f"{part.rigid_body.physics_material!r}"
                )
            for visual in part.visuals:
                _validate_origin(visual.origin, f"part {part.name!r} visual origin")
                if visual.material is not None:
                    if isinstance(visual.material, str):
                        if str(visual.material) not in material_name_set:
                            raise ValidationError(
                                f"Part {part.name!r} visual references unknown material {visual.material!r}"
                            )
                    elif not isinstance(visual.material, Material):
                        raise ValidationError(
                            f"Part {part.name!r} visual material must be a Material or str name"
                        )
                    else:
                        _validate_material(
                            visual.material,
                            f"part {part.name!r} visual material {visual.material.name!r}",
                        )
                _validate_geometry(
                    visual.geometry,
                    f"part {part.name} visual",
                    strict_mesh_paths=strict_mesh_paths,
                )
            if part.collisions and not bool(getattr(self, _ALLOW_EXPLICIT_COLLISIONS_ATTR, False)):
                raise ValidationError(
                    f"Part {part.name!r} defines explicit collisions. "
                    "Source models must express geometry only through visuals and "
                    "primitive provenance instead of "
                    "authoring Part.collisions directly."
                )
            for collision in part.collisions:
                _validate_origin(collision.origin, f"part {part.name!r} collision origin")
                if (
                    collision.physics is not None
                    and collision.physics.physics_material is not None
                    and collision.physics.physics_material not in physics_material_name_set
                ):
                    raise ValidationError(
                        f"Part {part.name!r} collision references unknown physics material "
                        f"{collision.physics.physics_material!r}"
                    )
                _validate_geometry(
                    collision.geometry,
                    f"part {part.name} collision",
                    strict_mesh_paths=strict_mesh_paths,
                )
        names = {articulation.name for articulation in self.articulations}
        tree_pairs = {
            frozenset((a.parent, a.child))
            for a in self.articulations
            if _coerce_articulation_type(a.articulation_type) == ArticulationType.FIXED
        }
        for attachment in self.attachments:
            label = f"Attachment {attachment.name!r}"
            if attachment.name in names:
                raise ValidationError(f"{label} reuses an articulation or attachment name")
            names.add(attachment.name)
            for end in (attachment.parent, attachment.child):
                if end not in part_lookup:
                    raise ValidationError(f"{label} references missing part {end!r}")
            soft, other = part_lookup[attachment.child], part_lookup[attachment.parent]
            if soft.rigid_in_simulation:
                raise ValidationError(
                    f"{label}: {soft.name!r} is not a dynamic surface or volume; join rigid "
                    "Parts with articulations"
                )
            if soft.surface_deformable is not None and other.surface_deformable is not None:
                raise ValidationError(
                    f"{label} joins two dynamic surfaces; PhysX cannot attach a dynamic surface "
                    "to another one"
                )
            if frozenset((soft.name, other.name)) in tree_pairs:
                raise ValidationError(f"{label} repeats the FIXED articulation of that pair")
            tree_pairs.add(frozenset((soft.name, other.name)))
        # Parts joined through the tree by a USD joint: FLOATING placement edges author none.
        component = {part.name: part.name for part in self.parts}

        def find(name: str) -> str:
            while component[name] != name:
                name = component[name]
            return name

        for articulation in self.articulations:
            if (
                _coerce_articulation_type(articulation.articulation_type)
                != ArticulationType.FLOATING
            ):
                component[find(articulation.parent)] = find(articulation.child)
        joined = {frozenset((a.parent, a.child)) for a in self.articulations}
        for loop in self.loop_joints:
            label = f"Loop joint {loop.name!r}"
            if loop.name in names:
                raise ValidationError(f"{label} reuses an articulation or attachment name")
            names.add(loop.name)
            if _coerce_articulation_type(loop.articulation_type) not in {
                ArticulationType.REVOLUTE,
                ArticulationType.PRISMATIC,
                ArticulationType.SPHERICAL,
            }:
                raise ValidationError(f"{label} must be REVOLUTE, PRISMATIC or SPHERICAL")
            for end in (loop.parent, loop.child):
                if end not in part_lookup:
                    raise ValidationError(f"{label} references missing part {end!r}")
                if not part_lookup[end].rigid_in_simulation:
                    raise ValidationError(f"{label}: {end!r} must be a RIGID Part")
            if loop.parent == loop.child:
                raise ValidationError(f"{label} joins {loop.parent!r} to itself")
            if frozenset((loop.parent, loop.child)) in joined:
                raise ValidationError(
                    f"{label} joins {loop.parent!r} and {loop.child!r}, which an articulation "
                    "already joins"
                )
            if find(loop.parent) != find(loop.child):
                raise ValidationError(
                    f"{label}: {loop.parent!r} and {loop.child!r} are not joined through the "
                    "Part tree, so this closes no loop; join them with an articulation"
                )
            _validate_origin(loop.origin, label)
            if _norm(loop.axis) <= 1e-12:
                raise ValidationError(f"{label} axis must be nonzero")
        liquid_names: dict[str, str] = {}
        liquid_containers: dict[str, str] = {}
        for liquid in self.liquids:
            label = f"liquid {liquid.name!r}"
            # Names are compared as the particle prim names they become ("a b" is "a_b").
            prim_name = particles_name(liquid.name)
            if prim_name in liquid_names:
                raise ValidationError(
                    f"{label} reuses a liquid name: it and {liquid_names[prim_name]!r} are both "
                    f"the particle set {prim_name!r}"
                )
            liquid_names[prim_name] = liquid.name
            container = part_lookup.get(liquid.container)
            if container is None:
                raise ValidationError(f"{label} names missing container part {liquid.container!r}")
            # Each liquid is sampled into the whole cavity, so a second one would start inside
            # the first's particles and erupt.
            if liquid.container in liquid_containers:
                raise ValidationError(
                    f"{label}: container {liquid.container!r} already holds liquid "
                    f"{liquid_containers[liquid.container]!r}; a container holds one liquid"
                )
            liquid_containers[liquid.container] = liquid.name
            if container.body_model != BodyModel.RIGID or not container.rigid_in_simulation:
                raise ValidationError(
                    f"{label}: container {container.name!r} must be a RIGID Part; a squeezed "
                    "bottle or bag holding liquid is an inflated volume"
                )
            # Collisions derived at compile take the Part's approximation.
            approximations = {
                collision.physics.approximation
                for collision in container.collisions
                if collision.physics is not None
            }
            if container.rigid_body is not None:
                approximations.add(container.rigid_body.collision_approximation)
            if approximations - {CollisionApproximation.CONVEX_DECOMPOSITION}:
                raise ValidationError(
                    f"{label}: container {container.name!r} collides as "
                    f"{sorted(str(getattr(a, 'value', a)) for a in approximations)}; a liquid "
                    "container keeps the default convexDecomposition, which keeps its hollow "
                    "and holds the particles"
                )
        for name in self.mounts:
            if name not in part_lookup:
                raise ValidationError(f"mount names missing part {name!r}")
            if part_lookup[name].body_model != BodyModel.RIGID:
                raise ValidationError(
                    f"mount part {name!r} must be a RIGID Part (the rod, rail or hook a scene "
                    "fixes); a cloth hangs from it by a FIXED attachment or rings"
                )
        plan_errors = action_test_errors(self)
        if plan_errors:
            raise ValidationError("; ".join(plan_errors))
        if strict:
            self._validate_connectivity(part_name_set)

    def to_urdf(
        self,
        *,
        pretty: bool = True,
        asset_root: Optional[Union[str, Path]] = None,
    ) -> str:
        """
        Compatibility shim for older generated scripts.

        URDF export is intentionally an internal implementation detail; new code
        should let the harness compile `object_model` directly.
        """

        from ._urdf_export import compile_object_to_urdf_xml

        return compile_object_to_urdf_xml(self, pretty=pretty, asset_root=asset_root)

    def _validate_connectivity(self, part_name_set: set[str]) -> None:
        if len(part_name_set) <= 1:
            return

        parent_to_children: Dict[str, List[str]] = {name: [] for name in part_name_set}
        child_set: set[str] = set()
        for articulation in self.articulations:
            parent_to_children.setdefault(articulation.parent, []).append(articulation.child)
            child_set.add(articulation.child)

        roots = sorted(part_name_set - child_set)
        if not roots:
            raise ValidationError(
                "Articulated object has no root part (cycle or every part is a child)"
            )
        if len(roots) > 1:
            raise ValidationError(
                "Articulated object must have exactly one root part; "
                f"found multiple root parts: {roots}"
            )

        visited: set[str] = set()
        queue: List[str] = list(roots)
        while queue:
            current = queue.pop()
            if current in visited:
                continue
            visited.add(current)
            queue.extend(parent_to_children.get(current, []))

        if visited != part_name_set:
            missing = sorted(part_name_set - visited)
            raise ValidationError(
                "Articulated object contains unreachable parts (cycle or broken articulations): "
                f"{missing}"
            )


def _norm(values: Sequence[float]) -> float:
    return sum(float(v) ** 2 for v in values) ** 0.5


def _require_finite(value: Any, context: str) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValidationError(f"{context} must be numeric and finite") from exc
    if not math.isfinite(numeric):
        raise ValidationError(f"{context} must be finite")
    return numeric


def _validate_finite_vector(values: Sequence[float], context: str, *, length: int) -> None:
    if len(values) != length:
        raise ValidationError(f"{context} must have {length} values")
    for index, value in enumerate(values):
        _require_finite(value, f"{context}[{index}]")


def _validate_origin(origin: Origin, context: str) -> None:
    if not isinstance(origin, Origin):
        raise ValidationError(f"{context} must be an Origin")
    _validate_finite_vector(origin.xyz, f"{context}.xyz", length=3)
    _validate_finite_vector(origin.rpy, f"{context}.rpy", length=3)


def _validate_optional_finite_fields(
    value: object,
    field_names: Sequence[str],
    context: str,
) -> None:
    for field_name in field_names:
        field_value = getattr(value, field_name, None)
        if field_value is not None:
            _require_finite(field_value, f"{context}.{field_name}")


def _validate_joint_resistance(value: PhysxJointResistance, context: str) -> None:
    field_names = (
        "static_friction_effort",
        "dynamic_friction_effort",
        "viscous_friction_coefficient",
        "coefficient",
    )
    found = False
    for field_name in field_names:
        if hasattr(value, field_name):
            found = True
            _require_finite(getattr(value, field_name), f"{context}.{field_name}")
    if not found:
        raise ValidationError(f"{context} has an unsupported type")


def _validate_newton_joint_solver_tuning(
    value: NewtonJointSolverTuning,
    context: str,
) -> None:
    if not isinstance(value, NewtonJointSolverTuning):
        raise ValidationError(f"{context} must be a NewtonJointSolverTuning")
    NewtonJointSolverTuning(
        solref_friction=value.solref_friction,
        solimp_friction=value.solimp_friction,
    )


def _validate_passive_joint_spring(value: PassiveJointSpring, context: str) -> None:
    if not isinstance(value, PassiveJointSpring):
        raise ValidationError(f"{context} must be a PassiveJointSpring")
    PassiveJointSpring(stiffness=value.stiffness, reference=value.reference)


def _validate_inertial(inertial: Inertial, context: str) -> None:
    if not isinstance(inertial, Inertial):
        raise ValidationError(f"{context} must be an Inertial")
    _require_finite(inertial.mass, f"{context}.mass")
    inertia = inertial.inertia
    if inertia is None:
        raise ValidationError(f"{context}.inertia is required")
    for field_name in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
        _require_finite(getattr(inertia, field_name, None), f"{context}.inertia.{field_name}")
    _validate_origin(inertial.origin, f"{context}.origin")


def _motion_domain(articulation_type: ArticulationType | str) -> str | None:
    if articulation_type in _ANGULAR_ARTICULATION_TYPES:
        return "angular"
    if articulation_type == ArticulationType.PRISMATIC:
        return "linear"
    return None


def _validate_mimic_cycles(articulation_lookup: Dict[str, Articulation]) -> None:
    visiting: set[str] = set()
    visited: set[str] = set()
    path: list[str] = []

    def visit(name: str) -> None:
        if name in visited:
            return
        if name in visiting:
            cycle_start = path.index(name)
            cycle = path[cycle_start:] + [name]
            raise ValidationError(f"Mimic cycle detected: {' -> '.join(cycle)}")

        visiting.add(name)
        path.append(name)
        mimic = articulation_lookup[name].mimic
        if mimic is not None and mimic.joint in articulation_lookup:
            visit(mimic.joint)
        path.pop()
        visiting.remove(name)
        visited.add(name)

    for name in articulation_lookup:
        visit(name)


def _validate_geometry(
    geometry: Geometry,
    context: str,
    *,
    strict_mesh_paths: bool = False,
) -> None:
    if isinstance(geometry, Box):
        _validate_finite_vector(geometry.size, f"{context} box size", length=3)
        if any(float(value) <= 0 for value in geometry.size):
            raise ValidationError(f"{context} box size must be positive")
    elif isinstance(geometry, Cylinder):
        radius = _require_finite(geometry.radius, f"{context} cylinder radius")
        length = _require_finite(geometry.length, f"{context} cylinder length")
        if radius <= 0 or length <= 0:
            raise ValidationError(f"{context} cylinder radius/length must be positive")
    elif isinstance(geometry, Sphere):
        radius = _require_finite(geometry.radius, f"{context} sphere radius")
        if radius <= 0:
            raise ValidationError(f"{context} sphere radius must be positive")
    elif isinstance(geometry, Mesh):
        if not geometry.filename and not geometry.name:
            raise ValidationError(f"{context} mesh filename or name is required")
        if strict_mesh_paths:
            filename = str(geometry.filename or "")
            if os.path.isabs(filename):
                raise ValidationError(
                    f"{context} mesh filename must be relative (got absolute path): {filename}"
                )
            if ".." in Path(filename).parts:
                raise ValidationError(
                    f"{context} mesh filename must not contain '..' segments: {filename}"
                )
        if geometry.scale is not None:
            _validate_finite_vector(geometry.scale, f"{context} mesh scale", length=3)
            if any(float(value) <= 0 for value in geometry.scale):
                raise ValidationError(f"{context} mesh scale must be positive")
        if geometry.normal_crease_deg is not None:
            crease = _require_finite(
                geometry.normal_crease_deg,
                f"{context} mesh normal_crease_deg",
            )
            if not 0.0 <= crease <= 180.0:
                raise ValidationError(
                    f"{context} mesh normal_crease_deg must be between 0 and 180 degrees"
                )
        if geometry.source_geometry is not None:
            _validate_geometry(
                geometry.source_geometry,
                f"{context} mesh source_geometry",
                strict_mesh_paths=False,
            )
        if geometry.source_transform is not None:
            if len(geometry.source_transform) != 4:
                raise ValidationError(f"{context} mesh source_transform must have 4 rows")
            for row_index, row in enumerate(geometry.source_transform):
                _validate_finite_vector(
                    row,
                    f"{context} mesh source_transform[{row_index}]",
                    length=4,
                )
    else:
        raise ValidationError(f"{context} has unsupported geometry type")


def _validate_material(material: Material, context: str) -> None:
    if not isinstance(material.name, str) or not material.name:
        raise ValidationError(f"{context} name is required")
    if material.rgba is not None:
        if len(material.rgba) not in (3, 4):
            raise ValidationError(f"{context} rgba must have 3 or 4 values")
        _validate_finite_vector(material.rgba, f"{context} rgba", length=len(material.rgba))
    if material.emissive is not None:
        _validate_finite_vector(material.emissive, f"{context} emissive", length=3)
    _validate_optional_finite_fields(
        material,
        (
            "metallic",
            "roughness",
            "transmission",
            "ior",
            "clearcoat",
            "clearcoat_roughness",
        ),
        context,
    )


def _validate_physics_material(material: PhysicsMaterial, context: str) -> None:
    _validate_optional_finite_fields(
        material,
        (
            "static_friction",
            "dynamic_friction",
            "restitution",
            "density",
            "compliant_contact_stiffness",
            "compliant_contact_damping",
        ),
        context,
    )


# A spring reference this close to q=0 (rad or m) counts as the rest pose itself.
_SPRING_REST_TOLERANCE = 1e-6


def spring_preload_warnings(model: ArticulatedObject) -> list[str]:
    """Authoring feedback for a passive spring whose rest pose is not an equilibrium.

    A spring pulls its joint toward ``reference``. At q=0 something must hold that pull: the
    reference itself, or the joint limit on the side the spring pulls toward. Otherwise the
    spring drives the joint at load until a contact stops it, and whatever that contact rests
    on (a lock that slides, a latch that is only friction) is pushed along.
    """

    # A declared catch holding the joint at its rest pose carries the spring at rest.
    latched = {latch.joint for latch in model.latches if abs(latch.hold) <= _SPRING_REST_TOLERANCE}
    messages = []
    for articulation in model.articulations:
        spring = articulation.passive_spring
        if spring is None or spring.stiffness <= 0 or articulation.name in latched:
            continue
        reference = spring.reference
        if abs(reference) <= _SPRING_REST_TOLERANCE:
            continue
        limits = articulation.motion_limits
        stop = None
        if limits is not None:
            stop = limits.upper if reference > 0 else limits.lower
        if stop is not None and abs(stop) <= _SPRING_REST_TOLERANCE:
            continue
        side = "upper" if reference > 0 else "lower"
        messages.append(
            f"Joint {articulation.name!r}: its passive spring pulls toward {reference:.4g}, but "
            f"the rest pose q=0 is neither that reference nor the {side} limit, so nothing in "
            "the joint holds the spring at rest. At load it drives the joint until a contact "
            "stops it, and a part held only by friction (a sliding lock, a latch) is pushed "
            "along. Author the rest pose at the spring's reference, or let the spring preload "
            f"against the {side} joint limit at q=0."
        )
    return messages


# Plausible PhysX compliant-contact stiffness [N/m]: below this a grip pushes fingers centimetres
# in; above it the contact is effectively rigid (Contact and body properties in 20_core_types.md).
_COMPLIANT_STIFFNESS_RANGE = (100.0, 10000.0)
# Damping is about sqrt(stiffness * part mass); outside this factor it rings or creeps.
_COMPLIANT_DAMPING_FACTOR = 5.0
# Compliant contact suits a thin soft layer on a hard body (a felt pad, a rubber grip). A RIGID
# Part with it that is thicker than this in every direction is a whole soft body that a grip
# should deform (Contact and body properties in 20_core_types.md).
_COMPLIANT_BODY_MIN_EXTENT = 0.03


def compliant_contact_warnings(
    model: ArticulatedObject, *, asset_root: Path | None = None
) -> list[str]:
    """Authoring feedback for compliant-contact materials with implausible values or uses."""

    from .placement import part_local_aabb

    messages = []
    compliant = {
        material.name
        for material in model.physics_materials
        if material.compliant_contact_stiffness is not None
    }
    for part in model.parts:
        rigid = part.rigid_body
        if rigid is None or rigid.physics_material not in compliant:
            continue
        try:
            aabb = part_local_aabb(part, asset_root=asset_root, prefer_collisions=False)
        except Exception:
            continue
        if aabb is None:
            continue
        size = [high - low for low, high in zip(aabb[0], aabb[1])]
        if min(size) > _COMPLIANT_BODY_MIN_EXTENT:
            dims = " x ".join(f"{value * 1000:.0f}" for value in size)
            messages.append(
                f"Part {part.name!r} is a {dims} mm RIGID body with compliant contact: a grip "
                "only sinks into its contact, and the body itself never deforms. Compliant contact "
                "suits a thin soft layer on a hard body; a body a normal grip squashes or a filled "
                "body (a stuffed toy, a cushion, a sponge, a punching bag) is a VOLUME_DEFORMABLE, "
                "and fabric goods (a cap crown, a shoe upper, a fabric bag body) are "
                "SURFACE_DEFORMABLE Parts (Contact and body properties in 20_core_types.md). On a "
                "body the request calls soft, stuffed or filled this is a defect to repair, not a "
                "limitation to report."
            )
    for material in model.physics_materials:
        stiffness = material.compliant_contact_stiffness
        damping = material.compliant_contact_damping
        if stiffness is None or damping is None:
            continue
        low, high = _COMPLIANT_STIFFNESS_RANGE
        if not low <= stiffness <= high:
            messages.append(
                f"Physics material {material.name!r}: compliant_contact_stiffness {stiffness:.3g} "
                f"N/m is outside {low:.0f}-{high:.0f} N/m; use about 300 for soft padding, 1000 for "
                "felt or firm foam and 2000-5000 for soft vinyl or rubber skins."
            )
        for part in model.parts:
            rigid = part.rigid_body
            if rigid is None or rigid.physics_material != material.name or part.inertial is None:
                continue
            estimate = math.sqrt(stiffness * part.inertial.mass)
            ratio = damping / estimate
            if not 1 / _COMPLIANT_DAMPING_FACTOR <= ratio <= _COMPLIANT_DAMPING_FACTOR:
                messages.append(
                    f"Part {part.name!r}: compliant_contact_damping {damping:.3g} N*s/m of "
                    f"{material.name!r} is far from sqrt(stiffness * mass) = {estimate:.3g} "
                    "N*s/m for this Part; the contact will ring or creep."
                )
    return messages
