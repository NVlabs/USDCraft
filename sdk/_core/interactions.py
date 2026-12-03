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

"""Declared interactions: how an asset is meant to be used, with the pose of each operation.

An interaction names one normal-use operation or functional feature (press its button, pull its
drawer, pour from its spout, place things on its top), the part it acts on, and its pose in the
part frame: the ``point`` where it acts and the ``approach`` direction at contact. Features add the
``extent`` of the acting region. Articulated operations name the joint and the joint values that
start and complete them. Declarations describe the operation, not any particular robot or
gripper; they are exported with the asset and change no geometry or physics. ``Feature`` marks the
functional pieces of a part's geometry, and the asset-level ``RotationalSymmetry`` describes the
whole asset the same way.

A ``pick`` names the hold a hand lifts and carries the whole asset by; simulation tests lift the
asset there. A ``pull`` with a joint opens a slide (the open_close test); a ``pull`` without one draws the part
away freely and may say with ``drags_body`` whether the rest of the asset follows; it annotates
the use and runs no action test. ``stretch`` pulls an
elastic part long (``retracts`` says whether it springs back), and ``turn_page`` turns a dynamic
paper leaf over the edge it is bound by. The ``push_object``/``work_surface`` kinds, a hold's
``freedom``, ``normal``/``depth``/``action``, ``graspable``/``avoid_reason`` on features,
``AssetCategory`` and ``Latch`` stay accepted and exported so that existing canonical
``model.py`` files rebuild unchanged; the Author documentation does not ask for them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum
from typing import Iterable, Mapping, Optional, Sequence, Union

from .errors import ValidationError
from .types import Vec3


class InteractionKind(str, Enum):
    """The operation. Pinch kinds hold the part between two opposed contacts."""

    PICK = "pick"  # hold a free object at a grip and lift it
    PRESS = "press"  # push a button or plunger along its prismatic joint
    PULL = "pull"  # pull a prismatic joint (open a drawer), or draw a part away with no joint
    PUSH = "push"  # push a prismatic joint (close a drawer)
    ROTATE = "rotate"  # hold a handle and swing a revolute joint (door, lid)
    TURN = "turn"  # hold a knob and turn it about its own revolute axis
    TOGGLE = "toggle"  # tip a rocker or lever revolute joint by pushing one end
    PUSH_OBJECT = "push_object"  # slide a free object by pushing one face
    RECEIVE = "receive"  # an opening or socket that accepts placed or inserted objects
    POUR = "pour"  # an outlet that pours the contents out
    SUPPORT = "support"  # a surface other objects are placed on
    INSERT = "insert"  # a feature that goes into a matching opening, socket or post
    WORK_SURFACE = "work_surface"  # the face a tool applies to other objects
    HANG = "hang"  # where the object hangs from a hook, peg or rail
    STRETCH = "stretch"  # pull an elastic part (a band, a spring) long by its two ends
    TURN_PAGE = "turn_page"  # turn a dynamic paper leaf over the edge it is bound by


# Kinds older records still rebuild with; the Author documentation does not offer them.
_LEGACY_KINDS = frozenset({InteractionKind.PUSH_OBJECT, InteractionKind.WORK_SURFACE})
PINCH_KINDS = frozenset(
    {InteractionKind.PICK, InteractionKind.PULL, InteractionKind.ROTATE, InteractionKind.TURN}
)
JOINT_KINDS = frozenset(
    {
        InteractionKind.PRESS,
        InteractionKind.PULL,
        InteractionKind.PUSH,
        InteractionKind.ROTATE,
        InteractionKind.TURN,
        InteractionKind.TOGGLE,
    }
)
# Kinds that act through a region rather than a point: the region's ``extent`` is required.
EXTENT_KINDS = frozenset(
    {
        InteractionKind.POUR,
        InteractionKind.SUPPORT,
        InteractionKind.INSERT,
        InteractionKind.WORK_SURFACE,
    }
)
DEPTH_KINDS = frozenset({InteractionKind.RECEIVE, InteractionKind.INSERT})
WORK_ACTIONS = frozenset({"stroke", "press", "scoop"})
PRISMATIC_KINDS = frozenset({InteractionKind.PRESS, InteractionKind.PULL, InteractionKind.PUSH})
REVOLUTE_KINDS = frozenset({InteractionKind.ROTATE, InteractionKind.TURN, InteractionKind.TOGGLE})
# A closing axis may lean this far from perpendicular to the approach before it is rejected.
_MAX_CLOSING_TILT_DEG = 10.0


class ExtentShape(str, Enum):
    DISK = "disk"
    RECT = "rect"
    SEGMENT = "segment"


@dataclass(frozen=True)
class Extent:
    """The size of an interaction's acting region, in the plane whose normal is the approach.

    Build one with ``Extent.disk(radius)`` (a round opening, outlet or post), ``Extent.rect(size,
    axis=...)`` (a rectangular face; ``size[0]`` lies along ``axis``) or ``Extent.segment(length,
    axis=...)`` (an edge or bar along ``axis``). ``axis`` is in the part frame and perpendicular to
    the approach.
    """

    shape: ExtentShape
    radius: Optional[float] = None
    size: Optional[tuple[float, float]] = None
    length: Optional[float] = None
    axis: Optional[Vec3] = None

    @classmethod
    def disk(cls, radius: float) -> "Extent":
        return cls(ExtentShape.DISK, radius=_positive(radius, "extent radius"))

    @classmethod
    def rect(cls, size: Sequence[float], *, axis: Sequence[float]) -> "Extent":
        values = tuple(_positive(item, "extent size") for item in size)
        if len(values) != 2:
            raise ValidationError("interaction extent size must be (along axis, across axis)")
        return cls(
            ExtentShape.RECT,
            size=(values[0], values[1]),
            axis=_vector(axis, "extent axis", unit=True),
        )

    @classmethod
    def segment(cls, length: float, *, axis: Sequence[float]) -> "Extent":
        return cls(
            ExtentShape.SEGMENT,
            length=_positive(length, "extent length"),
            axis=_vector(axis, "extent axis", unit=True),
        )

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {"shape": self.shape.value}
        if self.radius is not None:
            payload["radius"] = self.radius
        if self.size is not None:
            payload["size"] = list(self.size)
        if self.length is not None:
            payload["length"] = self.length
        if self.axis is not None:
            payload["axis"] = list(self.axis)
        return payload


@dataclass(frozen=True)
class GraspFreedom:
    """How far a two-contact hold may move from its declared pose and still hold the same way.

    Every vector is in the part frame. ``slide`` moves the point and both contacts along
    ``slide_axis`` by an offset in meters; ``swing`` turns the whole pose (point, approach and
    closing) about ``swing_axis`` through ``swing_origin`` (default: the declared point) by an
    angle in radians; ``roll`` turns the pose about its own approach. Each range is
    ``(lower, upper)`` and contains 0, the declared pose. Declare a range only where the contact
    width stays the same and both contacts stay on the part's surface, such as along and around
    a round handle bar.
    """

    slide_axis: Optional[Vec3] = None
    slide: Optional[tuple[float, float]] = None
    swing_axis: Optional[Vec3] = None
    swing: Optional[tuple[float, float]] = None
    swing_origin: Optional[Vec3] = None
    roll: Optional[tuple[float, float]] = None

    def __post_init__(self) -> None:
        for axis_name, range_name in (("slide_axis", "slide"), ("swing_axis", "swing")):
            axis, bounds = getattr(self, axis_name), getattr(self, range_name)
            if (axis is None) != (bounds is None):
                raise ValidationError(
                    f"grasp freedom {range_name} needs both {axis_name}= and {range_name}="
                )
            if axis is not None:
                object.__setattr__(
                    self, axis_name, _vector(axis, f"freedom {axis_name}", unit=True)
                )
        if self.swing_origin is not None:
            if self.swing is None:
                raise ValidationError("grasp freedom swing_origin needs swing_axis= and swing=")
            object.__setattr__(
                self, "swing_origin", _vector(self.swing_origin, "freedom swing_origin", unit=False)
            )
        for name in ("slide", "swing", "roll"):
            bounds = getattr(self, name)
            if bounds is not None:
                object.__setattr__(self, name, _range(bounds, f"freedom {name}"))
        for name in ("swing", "roll"):
            bounds = getattr(self, name)
            if bounds is not None and (bounds[0] < -math.pi or bounds[1] > math.pi):
                raise ValidationError(f"grasp freedom {name} must stay within [-pi, pi]")
        if self.slide is None and self.swing is None and self.roll is None:
            raise ValidationError("grasp freedom needs at least one of slide, swing or roll")

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {}
        if self.slide is not None and self.slide_axis is not None:
            payload["slide"] = {"axis": list(self.slide_axis), "range": list(self.slide)}
        if self.swing is not None and self.swing_axis is not None:
            payload["swing"] = {
                "axis": list(self.swing_axis),
                "range": list(self.swing),
                "origin": list(self.swing_origin) if self.swing_origin is not None else None,
            }
        if self.roll is not None:
            payload["roll"] = {"range": list(self.roll)}
        return payload


class AssetCategory(str, Enum):
    """What the asset is for; each category names the interactions its normal use relies on."""

    CONTAINER = "container"  # holds contents or placed objects: receive
    VESSEL = "vessel"  # pours its contents out: pour, and a pick that serves it
    SUPPORT = "support"  # other objects are placed on it: support
    STACKABLE = "stackable"  # stacks on its own kind: support on top
    TOOL = "tool"  # acts on other objects through a face or edge: work_surface
    INSERTABLE = "insertable"  # goes into another object: insert
    SOCKET = "socket"  # another object goes into it: receive
    HANGABLE = "hangable"  # hangs from a hook, peg or rail: hang


@dataclass(frozen=True)
class RotationalSymmetry:
    """The asset looks the same after turning ``360/order`` degrees about the vertical axis.

    The axis is the asset-root +Z through ``center`` (x, y in meters). ``order`` is 1 for no
    symmetry, 2 for a half-turn, 4 for a quarter-turn and so on, or ``"continuous"`` for a body
    of revolution.
    """

    order: Union[int, str]
    center: tuple[float, float] = (0.0, 0.0)

    def to_payload(self) -> dict[str, object]:
        return {"order": self.order, "axis": [0.0, 0.0, 1.0], "center": list(self.center)}


def build_symmetry(order: Union[int, str], center: Sequence[float]) -> RotationalSymmetry:
    if isinstance(order, str):
        if order.strip().lower() != "continuous":
            raise ValidationError("symmetry order must be a positive integer or 'continuous'")
        resolved: Union[int, str] = "continuous"
    elif isinstance(order, bool) or not isinstance(order, int) or order < 1:
        raise ValidationError("symmetry order must be a positive integer or 'continuous'")
    else:
        resolved = order
    values = tuple(_finite(item, "symmetry center") for item in center)
    if len(values) != 2:
        raise ValidationError("symmetry center must be (x, y) in the asset root frame")
    return RotationalSymmetry(order=resolved, center=(values[0], values[1]))


def build_categories(categories: Sequence[Union[AssetCategory, str]]) -> list[AssetCategory]:
    resolved: list[AssetCategory] = []
    for item in categories:
        try:
            category = item if isinstance(item, AssetCategory) else AssetCategory(str(item))
        except ValueError as exc:
            choices = ", ".join(entry.value for entry in AssetCategory)
            raise ValidationError(
                f"Unknown asset category {item!r}; use one of: {choices}"
            ) from exc
        if category not in resolved:
            resolved.append(category)
    return resolved


@dataclass(frozen=True)
class Interaction:
    """One declared operation; see ``ArticulatedObject.interaction`` for the fields."""

    name: str
    kind: InteractionKind
    part: str
    point: Vec3
    approach: Vec3
    closing: Optional[Vec3] = None
    width: Optional[float] = None
    joint: Optional[str] = None
    start: Optional[float] = None
    target: Optional[float] = None
    distance: Optional[float] = None
    description: str = ""
    extent: Optional[Extent] = None
    normal: Optional[Vec3] = None
    depth: Optional[float] = None
    serves: tuple[str, ...] = ()
    tilt_axis: Optional[Vec3] = None
    tilt_angle: Optional[float] = None
    action: Optional[str] = None
    freedom: Optional[GraspFreedom] = None
    member: Optional[str] = None
    at: Optional[float] = None
    drags_body: Optional[bool] = None
    retracts: Optional[bool] = None

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "name": self.name,
            "kind": self.kind.value,
            "part": self.part,
            "point": list(self.point),
            "approach": list(self.approach),
            "closing": list(self.closing) if self.closing is not None else None,
            "width": self.width,
            "joint": self.joint,
            "start": self.start,
            "target": self.target,
            "distance": self.distance,
            "description": self.description,
            "extent": self.extent.to_payload() if self.extent is not None else None,
            "normal": list(self.normal) if self.normal is not None else None,
            "depth": self.depth,
            "serves": list(self.serves),
            "tilt_axis": list(self.tilt_axis) if self.tilt_axis is not None else None,
            "tilt_angle": self.tilt_angle,
            "action": self.action,
            "freedom": self.freedom.to_payload() if self.freedom is not None else None,
        }
        if self.member is not None:
            payload["member"] = self.member
            payload["at"] = self.at
        if self.drags_body is not None:
            payload["drags_body"] = self.drags_body
        if self.retracts is not None:
            payload["retracts"] = self.retracts
        return payload


@dataclass(frozen=True)
class Latch:
    """A catch that holds one joint until another joint releases it.

    The latch engages whenever ``joint`` reaches ``hold`` and keeps it there. It releases when
    ``release_joint`` moves from its rest value (0) to ``release_at``; ``joint`` then moves under
    its own authored spring or drive. It can engage again once the release control is back below
    ``release_at``. It starts engaged when the rest pose of ``joint`` is ``hold``. Only a consuming
    simulator can enforce this; the declaration records the mechanism's rule.
    """

    name: str
    joint: str
    hold: float
    release_joint: str
    release_at: float
    description: str = ""

    def to_payload(self) -> dict[str, object]:
        return {
            "name": self.name,
            "joint": self.joint,
            "hold": self.hold,
            "release_joint": self.release_joint,
            "release_at": self.release_at,
            "description": self.description,
        }


class FeatureFunction(str, Enum):
    """What a feature of a part is for. ``other`` needs a description."""

    HANDLE = "handle"  # held to carry or operate the asset
    KNOB = "knob"  # turned or pulled by its own small grip
    RIM = "rim"  # the lip around an opening
    OPENING = "opening"  # where contents or objects go in
    SPOUT = "spout"  # where contents pour out
    LID = "lid"  # covers an opening
    BODY = "body"  # the main shell or vessel wall
    BASE = "base"  # the face or foot the asset stands on
    BUTTON = "button"  # pressed to operate the asset
    BLADE = "blade"  # cutting or scraping edge
    GRIP = "grip"  # a held surface that is not a separate handle
    EDGE = "edge"  # an edge used to act on other objects
    OTHER = "other"


class RegionShape(str, Enum):
    BOX = "box"
    CYLINDER = "cylinder"
    SPHERE = "sphere"


@dataclass(frozen=True)
class FeatureRegion:
    """A volume in the part frame; the faces whose centers lie inside belong to the feature.

    Build one with ``FeatureRegion.box(center, size)``, ``FeatureRegion.cylinder(center, axis,
    radius, length)`` or ``FeatureRegion.sphere(center, radius)``.
    """

    shape: RegionShape
    center: Vec3
    size: Optional[Vec3] = None
    axis: Optional[Vec3] = None
    radius: Optional[float] = None
    length: Optional[float] = None

    @classmethod
    def box(cls, center: Sequence[float], size: Sequence[float]) -> "FeatureRegion":
        sizes = tuple(_positive(item, "region size") for item in size)
        if len(sizes) != 3:
            raise ValidationError("feature region box size must be (x, y, z)")
        return cls(
            RegionShape.BOX,
            center=_vector(center, "region center", unit=False),
            size=(sizes[0], sizes[1], sizes[2]),
        )

    @classmethod
    def cylinder(
        cls, center: Sequence[float], axis: Sequence[float], radius: float, length: float
    ) -> "FeatureRegion":
        return cls(
            RegionShape.CYLINDER,
            center=_vector(center, "region center", unit=False),
            axis=_vector(axis, "region axis", unit=True),
            radius=_positive(radius, "region radius"),
            length=_positive(length, "region length"),
        )

    @classmethod
    def sphere(cls, center: Sequence[float], radius: float) -> "FeatureRegion":
        return cls(
            RegionShape.SPHERE,
            center=_vector(center, "region center", unit=False),
            radius=_positive(radius, "region radius"),
        )

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {"shape": self.shape.value, "center": list(self.center)}
        if self.size is not None:
            payload["size"] = list(self.size)
        if self.axis is not None:
            payload["axis"] = list(self.axis)
        if self.radius is not None:
            payload["radius"] = self.radius
        if self.length is not None:
            payload["length"] = self.length
        return payload


@dataclass(frozen=True)
class Feature:
    """A functional piece of one part's geometry: its visuals, or the faces inside its regions.

    ``visuals`` names whole visuals of ``part`` (their derived colliders follow). ``regions``
    selects the faces whose centers lie inside any region, within ``visuals`` when both are given
    and within every visual of the part otherwise. ``graspable`` is false with an
    ``avoid_reason`` (a blade, an outlet, a hot surface, a fragile spout) for a feature a hand
    should not hold; ``serves`` names the interactions it is used for. A feature of a cable
    (``member``) covers the stretch ``span`` of its length, in meters from the cable start, and
    ``part`` is the cable name.
    """

    name: str
    function: FeatureFunction
    part: str
    visuals: tuple[str, ...] = ()
    regions: tuple[FeatureRegion, ...] = ()
    graspable: bool = True
    avoid_reason: Optional[str] = None
    serves: tuple[str, ...] = ()
    description: str = ""
    member: Optional[str] = None
    span: Optional[tuple[float, float]] = None

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "name": self.name,
            "function": self.function.value,
            "part": self.part,
            "visuals": list(self.visuals),
            "regions": [region.to_payload() for region in self.regions],
            "graspable": self.graspable,
            "avoid_reason": self.avoid_reason,
            "serves": list(self.serves),
            "description": self.description,
        }
        if self.member is not None:
            payload["member"] = self.member
            payload["span"] = list(self.span) if self.span is not None else None
        return payload


def build_feature(
    name: str,
    function: Union[FeatureFunction, str],
    part: str,
    *,
    visuals: Union[str, Sequence[str], None] = None,
    regions: Union[FeatureRegion, Sequence[FeatureRegion], None] = None,
    graspable: bool = True,
    avoid_reason: Optional[str] = None,
    serves: Union[str, Interaction, Sequence[Union[str, Interaction]], None] = None,
    description: str = "",
    member: Optional[str] = None,
    span: Optional[Sequence[float]] = None,
) -> Feature:
    """Validate the arguments that can be checked without the rest of the model."""

    if not isinstance(name, str) or not name.strip():
        raise ValidationError("feature name must be a non-empty string")
    try:
        resolved = (
            function if isinstance(function, FeatureFunction) else FeatureFunction(str(function))
        )
    except ValueError as exc:
        choices = ", ".join(item.value for item in FeatureFunction)
        raise ValidationError(
            f"Unknown feature function {function!r}; use one of: {choices}"
        ) from exc
    label = f"{resolved.value} feature {name!r}"
    if not isinstance(part, str) or not part.strip():
        raise ValidationError(f"{label} part must be a part name")
    visual_names = (visuals,) if isinstance(visuals, str) else tuple(visuals or ())
    if not all(isinstance(item, str) and item.strip() for item in visual_names):
        raise ValidationError(f"{label} visuals must be visual names")
    region_items = (regions,) if isinstance(regions, FeatureRegion) else tuple(regions or ())
    if not all(isinstance(item, FeatureRegion) for item in region_items):
        raise ValidationError(
            f"{label} regions must be built with FeatureRegion.box/cylinder/sphere"
        )
    resolved_span: Optional[tuple[float, float]] = None
    if member is not None:
        if visual_names or region_items:
            raise ValidationError(
                f"{label} on cable {member!r} selects its stretch with span=, not visuals or regions"
            )
        if span is None:
            raise ValidationError(f"{label} on cable {member!r} needs span=(start, end) in meters")
        bounds = tuple(_finite(item, f"{name!r} span") for item in span)
        if len(bounds) != 2 or bounds[0] < 0.0 or bounds[1] <= bounds[0]:
            raise ValidationError(f"{label} span must be (start, end) with 0 <= start < end")
        resolved_span = (bounds[0], bounds[1])
    elif span is not None:
        raise ValidationError(f"{label} span= belongs to a feature of a cable")
    elif not visual_names and not region_items:
        raise ValidationError(
            f"{label} needs visuals= (the visuals it consists of) or regions= (volumes that "
            "select its faces on a fused mesh)"
        )
    if resolved is FeatureFunction.OTHER and not str(description or "").strip():
        raise ValidationError(f"{label} with function 'other' needs a description")
    if not graspable and not str(avoid_reason or "").strip():
        raise ValidationError(f"{label} is not graspable: give avoid_reason= (why not to hold it)")
    if graspable and avoid_reason is not None:
        raise ValidationError(f"{label} avoid_reason belongs to a feature with graspable=False")
    items = (serves,) if isinstance(serves, (str, Interaction)) else tuple(serves or ())
    serve_names = [item.name if isinstance(item, Interaction) else item for item in items]
    if not all(isinstance(item, str) and item.strip() for item in serve_names):
        raise ValidationError(f"{label} serves must name interactions")
    return Feature(
        name=name.strip(),
        function=resolved,
        part=part,
        visuals=tuple(dict.fromkeys(item.strip() for item in visual_names)),
        regions=region_items,
        graspable=bool(graspable),
        avoid_reason=str(avoid_reason).strip() if avoid_reason is not None else None,
        serves=tuple(dict.fromkeys(item.strip() for item in serve_names)),
        description=str(description or ""),
        member=member,
        span=resolved_span,
    )


def feature_diagnostics(object_model: object) -> list[str]:
    """Authoring feedback for declared features: unknown parts, visuals and served interactions.

    Regions that select no face are reported by the USD export, which owns the meshes.
    """

    features: list[Feature] = list(getattr(object_model, "features", ()) or ())
    if not features:
        return []
    parts = {part.name: part for part in getattr(object_model, "parts", ()) or ()}
    declared = {item.name for item in getattr(object_model, "interactions", ()) or ()}
    messages: list[str] = []
    for feature in features:
        label = f"Feature {feature.name!r} ({feature.function.value})"
        part = parts.get(feature.part)
        if part is None and feature.member is None:
            messages.append(f"{label} names part {feature.part!r}, which does not exist.")
            continue
        visual_names = set() if part is None else {v.name for v in part.visuals if v.name}
        for visual in feature.visuals:
            if visual not in visual_names:
                messages.append(
                    f"{label} names visual {visual!r}, which part {feature.part!r} does not have."
                )
        for served in feature.serves:
            if served not in declared:
                messages.append(f"{label} serves {served!r}, which is not a declared interaction.")
    return messages


def build_latch(
    name: str,
    joint: str,
    *,
    hold: float,
    release_joint: str,
    release_at: float,
    description: str = "",
) -> Latch:
    """Validate the arguments that can be checked without the rest of the model."""

    if not isinstance(name, str) or not name.strip():
        raise ValidationError("latch name must be a non-empty string")
    for label, value in (("joint", joint), ("release_joint", release_joint)):
        if not isinstance(value, str) or not value.strip():
            raise ValidationError(f"latch {name!r} {label} must be a joint name")
    if joint == release_joint:
        raise ValidationError(f"latch {name!r} cannot be released by the joint it holds")
    resolved_release = _finite(release_at, f"latch {name!r} release_at")
    if abs(resolved_release) < 1e-9:
        raise ValidationError(
            f"latch {name!r} release_at must differ from the release control's rest value 0"
        )
    return Latch(
        name=name.strip(),
        joint=joint,
        hold=_finite(hold, f"latch {name!r} hold"),
        release_joint=release_joint,
        release_at=resolved_release,
        description=str(description or ""),
    )


def _finite(value: object, label: str) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"interaction {label} must be a number") from exc
    if not math.isfinite(number):
        raise ValidationError(f"interaction {label} must be finite")
    return number


def _positive(value: object, label: str) -> float:
    number = _finite(value, label)
    if number <= 0.0:
        raise ValidationError(f"interaction {label} must be positive")
    return number


def _range(value: Sequence[float], label: str) -> tuple[float, float]:
    bounds = tuple(_finite(item, label) for item in value)
    if len(bounds) != 2 or not bounds[0] <= 0.0 <= bounds[1] or bounds[0] == bounds[1]:
        raise ValidationError(
            f"interaction {label} must be (lower, upper) with lower <= 0 <= upper and "
            "lower < upper; 0 is the declared pose"
        )
    return (bounds[0], bounds[1])


def _vector(value: Sequence[float], label: str, *, unit: bool) -> Vec3:
    values = tuple(_finite(item, label) for item in value)
    if len(values) != 3:
        raise ValidationError(f"interaction {label} must be a 3-vector")
    if not unit:
        return (values[0], values[1], values[2])
    norm = math.sqrt(sum(item * item for item in values))
    if norm < 1e-9:
        raise ValidationError(f"interaction {label} must be a nonzero direction")
    return (values[0] / norm, values[1] / norm, values[2] / norm)


def build_interaction(
    name: str,
    kind: InteractionKind | str,
    part: str,
    *,
    point: Sequence[float],
    approach: Sequence[float],
    closing: Optional[Sequence[float]] = None,
    width: Optional[float] = None,
    joint: Optional[str] = None,
    start: Optional[float] = None,
    target: Optional[float] = None,
    distance: Optional[float] = None,
    description: str = "",
    extent: Optional[Extent] = None,
    normal: Optional[Sequence[float]] = None,
    depth: Optional[float] = None,
    serves: Union[str, Interaction, Sequence[Union[str, Interaction]], None] = None,
    tilt_axis: Optional[Sequence[float]] = None,
    tilt_angle: Optional[float] = None,
    action: Optional[str] = None,
    freedom: Optional[GraspFreedom] = None,
    drags_body: Optional[bool] = None,
    retracts: Optional[bool] = None,
) -> Interaction:
    """Validate the arguments that can be checked without the rest of the model."""

    if not isinstance(name, str) or not name.strip():
        raise ValidationError("interaction name must be a non-empty string")
    try:
        resolved = kind if isinstance(kind, InteractionKind) else InteractionKind(str(kind))
    except ValueError as exc:
        choices = ", ".join(item.value for item in InteractionKind if item not in _LEGACY_KINDS)
        raise ValidationError(
            f"Unknown interaction kind {kind!r}; use one of: {choices}. An operation none of "
            "these names (a lamp's light, a screen, a trackpad, a striking face) is a feature "
            "with a description, not an interaction."
        ) from exc
    label = f"{resolved.value} interaction {name!r}"
    if not isinstance(part, str) or not part.strip():
        raise ValidationError(f"{label} part must be a part name")
    resolved_point = _vector(point, f"{name!r} point", unit=False)
    resolved_approach = _vector(approach, f"{name!r} approach", unit=True)

    resolved_closing: Optional[Vec3] = None
    resolved_width: Optional[float] = None
    if resolved in PINCH_KINDS:
        # A two-contact hold may carry the axis its contacts oppose along and their separation.
        if closing is not None:
            raw = _vector(closing, f"{name!r} closing", unit=True)
            along = sum(a * b for a, b in zip(raw, resolved_approach))
            if abs(along) > math.sin(math.radians(_MAX_CLOSING_TILT_DEG)):
                raise ValidationError(f"{label} closing must be perpendicular to approach")
            # Remove the small approach component so the pose frame is exactly orthonormal.
            orthogonal = tuple(c - along * a for c, a in zip(raw, resolved_approach))
            resolved_closing = _vector(orthogonal, f"{name!r} closing", unit=True)
        if width is not None:
            resolved_width = _finite(width, f"{name!r} width")
            if resolved_width <= 0.0:
                raise ValidationError(f"{label} width must be positive")
    elif closing is not None or width is not None:
        raise ValidationError(f"{label} acts through one contact and takes no closing or width")

    resolved_start: Optional[float] = None
    resolved_target: Optional[float] = None
    # A pull with no joint values draws its part away freely (a leash's handle, a badge reel's
    # clip) instead of opening a slide.
    free_pull = (
        resolved is InteractionKind.PULL and joint is None and start is None and target is None
    )
    resolved_drags: Optional[bool] = None
    if free_pull:
        # Optional since the pull without a joint left the action tests: it
        # annotates the use and runs no test.
        if drags_body is not None and not isinstance(drags_body, bool):
            raise ValidationError(f"{label} drags_body must be True, False or left out")
        resolved_drags = drags_body
    elif drags_body is not None:
        raise ValidationError(
            f"{label} takes no drags_body; drags_body belongs to a pull without a joint"
        )
    if resolved in JOINT_KINDS and not free_pull:
        if not joint:
            raise ValidationError(f"{label} requires joint=")
        if target is None:
            raise ValidationError(
                f"{label} requires target= (the joint value that completes it, in meters or "
                "radians)"
            )
        resolved_target = _finite(target, f"{name!r} target")
        resolved_start = _finite(0.0 if start is None else start, f"{name!r} start")
        if abs(resolved_start - resolved_target) < 1e-9:
            raise ValidationError(
                f"{label} start and target are equal; start is the joint value before the "
                "interaction (default 0, the authored rest pose)"
            )
    elif joint is not None or target is not None or start is not None:
        raise ValidationError(f"{label} takes no joint, start or target")

    resolved_distance: Optional[float] = None
    if distance is not None:
        if resolved is not InteractionKind.PUSH_OBJECT:
            raise ValidationError(f"{label} takes no distance")
        resolved_distance = _finite(distance, f"{name!r} distance")
        if resolved_distance <= 0.0:
            raise ValidationError(f"{label} distance must be positive")

    if extent is None and resolved in EXTENT_KINDS:
        raise ValidationError(
            f"{label} acts through a region: pass extent= (Extent.disk(radius), "
            "Extent.rect(size, axis=...) or Extent.segment(length, axis=...))"
        )
    if extent is not None:
        if not isinstance(extent, Extent):
            raise ValidationError(f"{label} extent must be built with Extent.disk/rect/segment")
        if extent.axis is not None:
            along = sum(a * b for a, b in zip(extent.axis, resolved_approach))
            if abs(along) > math.sin(math.radians(_MAX_CLOSING_TILT_DEG)):
                raise ValidationError(f"{label} extent axis must be perpendicular to approach")
            orthogonal = tuple(c - along * a for c, a in zip(extent.axis, resolved_approach))
            extent = replace(extent, axis=_vector(orthogonal, f"{name!r} extent axis", unit=True))
    resolved_normal = None if normal is None else _vector(normal, f"{name!r} normal", unit=True)

    resolved_depth: Optional[float] = None
    if depth is not None:
        if resolved not in DEPTH_KINDS:
            raise ValidationError(f"{label} takes no depth; depth belongs to receive and insert")
        resolved_depth = _positive(depth, f"{name!r} depth")

    if serves is None:
        resolved_serves: tuple[str, ...] = ()
    else:
        items = (serves,) if isinstance(serves, (str, Interaction)) else tuple(serves)
        names = [item.name if isinstance(item, Interaction) else item for item in items]
        if not all(isinstance(item, str) and item.strip() for item in names):
            raise ValidationError(f"{label} serves must name other interactions")
        resolved_serves = tuple(dict.fromkeys(item.strip() for item in names))
        if name.strip() in resolved_serves:
            raise ValidationError(f"{label} cannot serve itself")

    resolved_tilt_axis: Optional[Vec3] = None
    resolved_tilt_angle: Optional[float] = None
    if tilt_axis is not None or tilt_angle is not None:
        if resolved is not InteractionKind.POUR:
            raise ValidationError(f"{label} takes no tilt_axis or tilt_angle; they belong to pour")
        if tilt_axis is not None:
            resolved_tilt_axis = _vector(tilt_axis, f"{name!r} tilt_axis", unit=True)
        if tilt_angle is not None:
            resolved_tilt_angle = _finite(tilt_angle, f"{name!r} tilt_angle")
            if abs(resolved_tilt_angle) < 1e-9:
                raise ValidationError(f"{label} tilt_angle must be nonzero")

    resolved_action: Optional[str] = None
    if action is not None:
        if resolved is not InteractionKind.WORK_SURFACE:
            raise ValidationError(f"{label} takes no action; action belongs to work_surface")
        resolved_action = str(action).strip().lower()
        if resolved_action not in WORK_ACTIONS:
            choices = ", ".join(sorted(WORK_ACTIONS))
            raise ValidationError(f"{label} action must be one of: {choices}")

    resolved_retracts: Optional[bool] = None
    if resolved is InteractionKind.STRETCH:
        if retracts is not None and not isinstance(retracts, bool):
            raise ValidationError(f"{label} retracts must be True or False")
        resolved_retracts = True if retracts is None else retracts
    elif retracts is not None:
        raise ValidationError(f"{label} takes no retracts; retracts belongs to stretch")

    if freedom is not None:
        if resolved not in PINCH_KINDS:
            raise ValidationError(
                f"{label} takes no freedom; freedom belongs to the two-contact holds "
                "(pick, pull, rotate, turn)"
            )
        if not isinstance(freedom, GraspFreedom):
            raise ValidationError(f"{label} freedom must be a GraspFreedom")

    return Interaction(
        name=name.strip(),
        kind=resolved,
        part=part,
        point=resolved_point,
        approach=resolved_approach,
        closing=resolved_closing,
        width=resolved_width,
        joint=joint,
        start=resolved_start,
        target=resolved_target,
        distance=resolved_distance,
        description=str(description or ""),
        extent=extent,
        normal=resolved_normal,
        depth=resolved_depth,
        serves=resolved_serves,
        tilt_axis=resolved_tilt_axis,
        tilt_angle=resolved_tilt_angle,
        action=resolved_action,
        freedom=freedom,
        drags_body=resolved_drags,
        retracts=resolved_retracts,
    )


_JOINT_TYPES_BY_KIND = {
    **{kind: frozenset({"prismatic"}) for kind in PRISMATIC_KINDS},
    **{kind: frozenset({"revolute", "continuous"}) for kind in REVOLUTE_KINDS},
}
_OPERABLE_JOINT_TYPES = frozenset({"prismatic", "revolute", "continuous"})


def _enum_value(value: object) -> str:
    return str(getattr(value, "value", value)).strip().lower()


@dataclass(frozen=True)
class CarriedLoad:
    """What a hold on one body carries: the total mass, the point its weight acts through and
    the share that hangs from flexible joints."""

    mass: float
    center: Vec3
    hanging_mass: float


Bond = tuple[Optional[str], Optional[str], Optional[Sequence[float]]]


def carried_load(
    body: str,
    bonds: Iterable[Bond],
    bodies: Mapping[str, Optional[tuple[float, Sequence[float]]]],
) -> Optional[CarriedLoad]:
    """The weight a hold on ``body`` carries, with flexible members hanging from it.

    ``bonds`` are the joints as ``(body_a, body_b, anchor)``; ``anchor`` is None for a joint that
    carries the load rigidly and, for a bending joint of a flexible member, the joint position.
    ``bodies`` maps each body to its mass and center of mass, or None when unknown. Everything
    jointed to ``body`` is lifted. Bodies reached only through bending joints hang from their
    first bending joint, so their weight acts at its anchor instead of at their own center: a
    cable hanging from a held plug pulls down at the plug. All points share one frame. Returns
    None when a lifted body has no mass or center, or the lifted mass is not positive.
    """

    edges = list(bonds)

    def grow(start: set[str], allowed: object) -> set[str]:
        members = set(start)
        grown = True
        while grown:
            grown = False
            for a, b, anchor in edges:
                if not allowed(anchor):  # type: ignore[operator]
                    continue
                for x, y in ((a, b), (b, a)):
                    if x in members and y is not None and y not in members:
                        members.add(y)
                        grown = True
        return members

    rigid = grow({body}, lambda anchor: anchor is None)
    lifted = grow({body}, lambda anchor: True)
    total = 0.0
    weighted = [0.0, 0.0, 0.0]
    for name in rigid:
        entry = bodies.get(name)
        if entry is None or name not in bodies:
            return None
        mass, center = entry
        total += float(mass)
        weighted = [w + float(mass) * float(c) for w, c in zip(weighted, center)]
    assigned = set(rigid)
    hanging = 0.0
    for a, b, anchor in edges:
        if anchor is None:
            continue
        for x, y in ((a, b), (b, a)):
            if x not in rigid or y is None or y in assigned:
                continue
            branch = {y}
            grown = True
            while grown:
                grown = False
                for p, q, _ in edges:
                    for u, v in ((p, q), (q, p)):
                        if u in branch and v is not None and v not in branch and v not in assigned:
                            branch.add(v)
                            grown = True
            branch -= assigned
            assigned |= branch
            mass = 0.0
            for name in branch:
                entry = bodies.get(name)
                if entry is None:
                    return None
                mass += float(entry[0])
            hanging += mass
            total += mass
            weighted = [w + mass * float(c) for w, c in zip(weighted, anchor)]
    if lifted - assigned:
        return None
    if total <= 0.0:
        return None
    center = (weighted[0] / total, weighted[1] / total, weighted[2] / total)
    return CarriedLoad(mass=total, center=center, hanging_mass=hanging)


_DEFORMABLE_MODELS = frozenset({"surface_deformable", "volume_deformable"})


def _part_model_messages(
    interaction: Interaction, label: str, part_models: Mapping[str, str], bonds: Sequence[object]
) -> list[str]:
    """Whether a ``stretch`` or ``turn_page`` names a part that can do it."""

    model = part_models[interaction.part]
    if interaction.kind is InteractionKind.STRETCH:
        if interaction.member is None and model not in _DEFORMABLE_MODELS:
            return [
                f"{label} acts on part {interaction.part!r}, which is {model}; stretch belongs "
                "to an elastic part: a dynamic surface or volume (a rubber band, a headband) or "
                "a rod (a coil spring; pass the Rod as part)."
            ]
    elif interaction.kind is InteractionKind.TURN_PAGE:
        if model != "surface_deformable":
            return [
                f"{label} acts on part {interaction.part!r}, which is {model}; turn_page belongs "
                "to a dynamic surface leaf bound along one edge to a rigid part."
            ]
        bound = [
            getattr(bond, "parent", None)
            for bond in bonds
            if getattr(bond, "child", None) == interaction.part
        ] + [
            getattr(bond, "child", None)
            for bond in bonds
            if getattr(bond, "parent", None) == interaction.part
        ]
        if not any(part_models.get(str(other)) == "rigid" for other in bound):
            return [
                f"{label} acts on leaf {interaction.part!r}, which is fastened to no rigid part; "
                "bind its edge FIXED to a rigid part (a book's gutter strip) so it turns over it."
            ]
    return []


def interaction_diagnostics(object_model: object) -> list[str]:
    """Authoring feedback for the model's declared interactions.

    Reports references that do not resolve (parts, joints, served interactions), kinds that do not
    match their joint or part, joint values outside the limits and operable joints nobody
    declared how to operate. A model that declares none gets no feedback here: whether to declare
    them belongs to the product task. These are repair guidance for the Author, not export failures.
    """

    interactions: list[Interaction] = list(getattr(object_model, "interactions", ()) or ())
    if not interactions:
        return []
    part_models = {
        part.name: _enum_value(getattr(part, "body_model", "rigid"))
        for part in getattr(object_model, "parts", ()) or ()
    }
    parts = set(part_models)
    joints = {joint.name: joint for joint in getattr(object_model, "articulations", ()) or ()}
    bonds = [*joints.values(), *(getattr(object_model, "attachments", ()) or ())]
    messages: list[str] = []
    used_joints: set[str] = set()
    declared = {interaction.name for interaction in interactions}
    for interaction in interactions:
        label = f"Interaction {interaction.name!r} ({interaction.kind.value})"
        if interaction.part not in parts:
            messages.append(f"{label} names part {interaction.part!r}, which does not exist.")
        for served in interaction.serves:
            if served not in declared:
                messages.append(f"{label} serves {served!r}, which is not a declared interaction.")
        if interaction.part in parts:
            messages.extend(_part_model_messages(interaction, label, part_models, bonds))
        if interaction.kind not in JOINT_KINDS or interaction.joint is None:
            continue
        used_joints.add(interaction.joint)
        joint = joints.get(interaction.joint)
        if joint is None:
            messages.append(f"{label} names joint {interaction.joint!r}, which does not exist.")
            continue
        joint_type = _enum_value(joint.articulation_type)
        if joint_type not in _JOINT_TYPES_BY_KIND[interaction.kind]:
            expected = " or ".join(sorted(_JOINT_TYPES_BY_KIND[interaction.kind]))
            messages.append(
                f"{label} drives joint {interaction.joint!r} of type {joint_type}; "
                f"{interaction.kind.value} needs a {expected} joint."
            )
        if joint.child != interaction.part:
            messages.append(
                f"{label} acts on part {interaction.part!r}, but joint {interaction.joint!r} "
                f"moves part {joint.child!r}; name the part the joint moves."
            )
        limits = getattr(joint, "motion_limits", None)
        lower = getattr(limits, "lower", None)
        upper = getattr(limits, "upper", None)
        if lower is not None and upper is not None:
            for field_name in ("start", "target"):
                value = getattr(interaction, field_name)
                if value is not None and not lower - 1e-9 <= value <= upper + 1e-9:
                    messages.append(
                        f"{label} {field_name} {value:g} is outside joint "
                        f"{interaction.joint!r} limits [{lower:g}, {upper:g}]."
                    )
    if not any(interaction.kind is InteractionKind.PICK for interaction in interactions):
        messages.append(
            "No pick interaction says where a hand takes the asset to lift and carry it; declare "
            "one on the part it is carried by (a handle, a mug's body, a towel's corner)."
        )
    for name, joint in joints.items():
        if getattr(joint, "mimic", None) is not None:
            continue
        # Passive bending joints of a cable move with its fittings; nobody operates them directly.
        if "usdcraft:flexibleMember" in (getattr(joint, "meta", None) or {}):
            continue
        if (
            _enum_value(joint.articulation_type) in _OPERABLE_JOINT_TYPES
            and name not in used_joints
        ):
            messages.append(
                f"Joint {name!r} moves part {joint.child!r}, but no interaction declares how it "
                "is operated."
            )
    messages.extend(_pour_outlet_messages(object_model, interactions))
    return messages


# The narrowest outlet a liquid pours through: four of liquid.PARTICLE_CONTACT_OFFSET. A teapot
# tilted 63 degrees poured nothing through a 12 mm spout and steadily through a 24 mm one.
POUR_OUTLET_MIN_WIDTH_M = 0.024


def _pour_outlet_messages(object_model: object, interactions: list[Interaction]) -> list[str]:
    """A liquid container's declared pour outlet narrower than POUR_OUTLET_MIN_WIDTH_M."""
    containers = {
        getattr(liquid, "container", None) for liquid in getattr(object_model, "liquids", ()) or ()
    }
    messages: list[str] = []
    for interaction in interactions:
        extent = interaction.extent
        if interaction.kind is not InteractionKind.POUR or interaction.part not in containers:
            continue
        if extent is None or extent.shape not in (ExtentShape.DISK, ExtentShape.RECT):
            continue
        width = 2 * extent.radius if extent.radius is not None else min(extent.size or (0.0,))
        if width < POUR_OUTLET_MIN_WIDTH_M - 1e-9:
            messages.append(
                f"Interaction {interaction.name!r} (pour) declares an outlet {width * 1000:.0f} mm "
                f"across; the liquid's particles jam in an outlet under "
                f"{POUR_OUTLET_MIN_WIDTH_M * 1000:.0f} mm and nothing pours from it. Draw the "
                "spout's bore at least that wide along its whole length and state the "
                "simplification in the asset description."
            )
    return messages
