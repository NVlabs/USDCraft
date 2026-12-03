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

"""The asset's action test plan: which simulation action tests it is meant to pass.

``ArticulatedObject.action_tests(*names)`` declares the plan with names from ``ACTION_TESTS``.
``drop`` and ``pick`` run for every asset whether listed or not. Export writes the plan on the
USD root as ``usdcraft:actionTests``; a model that declares none exports without it.

A test that acts on a declared operation needs that interaction (``open_close`` a joint
operation, ``hang`` a ``hang``, ``place_in`` a ``receive``,
``stretch`` a ``stretch``, ``turn_page`` a ``turn_page``), and a test that acts on a body needs
that body (``liquid_carry_pour`` a liquid, ``squeeze`` a dynamic volume or surface, ``fold`` and
``cloth_drape`` a dynamic surface, ``rod_root_hold`` a rod, ``gravity_hold`` and ``joint_sweep``
a movable joint): ``action_test_errors`` lists what is missing, and ``validate`` rejects it.
``place_in`` also needs its ``receive`` to fit the test's block (``receive_fits``).
``action_test_warnings`` reports the usual tests the plan leaves out for what the asset has.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, Optional

from .errors import ValidationError

# The catalog, in the order the eval runs it, with what each test does.
ACTION_TESTS: dict[str, str] = {
    "drop": "dropped from 25 cm onto the table, it lands and comes to rest (always run)",
    "pick": "lifted 10 cm at its first pick and held, it carries as one piece (always run)",
    "gravity_hold": "root held over the table, its movable joints hold their pose under gravity",
    "joint_sweep": "root held, each movable joint is driven through its range",
    "rod_root_hold": "a hand holds a rod by its root, lifts it level and turns it to hang down",
    "cloth_drape": "a cloth dropped over a sphere drapes over it",
    "liquid_carry_pour": "a container of liquid rests, is carried and swirled, then poured",
    "squeeze": "a soft body is pressed 30 % and gives way and recovers",
    "open_close": "a declared joint operation is carried out and brought back",
    "stretch": "a declared stretch part is pulled long by its ends and let go",
    "hang": "hung on a bar by its declared hang, it stays on",
    "place_in": "a block dropped into the declared receive opening stays inside",
    "turn_page": "the declared turn_page leaf is turned over its bound edge",
    "fold": "a flat cloth is taken by one edge, folded over and laid down",
}
ALWAYS_RUN = ("drop", "pick")

# place_in drops a cube of this edge into a receive opening. The eval takes an opening that faces
# up within RECEIVE_MAX_TILT_DEG and whose narrowest span holds the cube turned any way (its
# diagonal) with RECEIVE_MARGIN_M on each side (usdcraft.simulation.eval.declared._receive_fits).
PLACE_IN_BLOCK_M = 0.04
RECEIVE_MAX_TILT_DEG = 30.0
RECEIVE_MARGIN_M = 0.01
RECEIVE_MIN_SPAN_M = PLACE_IN_BLOCK_M * math.sqrt(2) + 2 * RECEIVE_MARGIN_M
USD_ACTION_TESTS_KEY = "usdcraft:actionTests"

_JOINT_OPERATIONS = frozenset({"pull", "push", "rotate", "turn", "press", "toggle"})
_MOVABLE_JOINT_TYPES = frozenset({"revolute", "continuous", "prismatic"})
# A dynamic surface this flat (height over its largest horizontal extent) and lying on the table
# (its lowest point this close to the asset's), not bonded to a dynamic volume, is a cloth that
# is folded or draped (the eval's rule for which surface it folds).
_FLAT_MAX_HEIGHT_SHARE = 0.15
_FLAT_MAX_LIFT_M = 0.01
# A listed fold acts on a sheet lying open on the table: one standing this tall (height over its
# largest horizontal extent), or lifted this far off the table, is a shell, tube or cover the
# probe's one-handed fold cannot fold (a standing tote at 0.89, camera bellows at
# 0.38 between two rigid frames, a dog bed's hood 4 cm up on its pad; every passing fold of the
# batches was at or below 0.18 and on the table).
_FOLD_MAX_HEIGHT_SHARE = 0.3
# A dynamic volume this soft (or inflated) gives way to a hand's squeeze.
_SOFT_MAX_MODULUS_PA = 200_000.0


def build_action_tests(names: Iterable[object]) -> tuple[str, ...]:
    """The plan's test names, checked against the catalog, in the order given, once each."""

    resolved: list[str] = []
    for name in names:
        if not isinstance(name, str) or name.strip() not in ACTION_TESTS:
            raise ValidationError(
                f"Unknown action test {name!r}; use names from: {', '.join(ACTION_TESTS)}"
            )
        if name.strip() not in resolved:
            resolved.append(name.strip())
    return tuple(resolved)


def _value(item: object) -> str:
    return str(getattr(item, "value", item)).strip().lower()


def _is_rod_part(part: Any) -> bool:
    return bool(part.meta.get("usdcraft:rod"))


def _movable_joints(model: Any) -> list[str]:
    return [
        joint.name
        for joint in model.articulations
        if _value(joint.articulation_type) in _MOVABLE_JOINT_TYPES
        and "usdcraft:flexibleMember" not in (joint.meta or {})
    ]


def _kinds(model: Any) -> dict[str, list[str]]:
    """Declared interaction names by the test they schedule."""

    out: dict[str, list[str]] = {}
    for interaction in model.interactions:
        kind = _value(interaction.kind)
        if kind in _JOINT_OPERATIONS and interaction.joint:
            out.setdefault("open_close", []).append(interaction.name)
        elif kind == "hang":
            out.setdefault("hang", []).append(interaction.name)
        elif kind == "receive":
            out.setdefault("place_in", []).append(interaction.name)
        elif kind == "stretch":
            out.setdefault("stretch", []).append(interaction.name)
        elif kind == "turn_page":
            out.setdefault("turn_page", []).append(interaction.name)
    return out


def _receive_span(interaction: Any) -> Optional[float]:
    """The narrowest span of a receive's extent in meters, or None without one."""

    extent = getattr(interaction, "extent", None)
    if extent is None:
        return None
    if extent.radius is not None:
        return 2 * float(extent.radius)
    if extent.size is not None:
        return float(min(extent.size))
    return None


def receive_fits(interaction: Any) -> bool:
    """Whether place_in can drop its block into this receive: the approach points down within
    RECEIVE_MAX_TILT_DEG (in the part's frame, as the eval reads it) and the extent's narrowest
    span is at least RECEIVE_MIN_SPAN_M."""

    approach = [float(v) for v in (getattr(interaction, "approach", None) or (0.0, 0.0, 0.0))]
    norm = math.sqrt(sum(v * v for v in approach))
    if norm == 0 or -approach[2] / norm < math.cos(math.radians(RECEIVE_MAX_TILT_DEG)):
        return False
    span = _receive_span(interaction)
    return span is not None and span >= RECEIVE_MIN_SPAN_M - 1e-9


def _place_in_error(model: Any) -> Optional[str]:
    """Why no declared receive can take place_in's block, or None when one can."""

    receives = [i for i in model.interactions if _value(i.kind) == "receive"]
    if not receives or any(receive_fits(i) for i in receives):
        return None
    shown = []
    for interaction in receives[:4]:
        span = _receive_span(interaction)
        shown.append(
            f"{interaction.name} ({span * 1000:.0f} mm)" if span is not None else interaction.name
        )
    more = f" and {len(receives) - 4} more" if len(receives) > 4 else ""
    return (
        f"action test 'place_in' drops a {PLACE_IN_BLOCK_M * 1000:.0f} mm block into a receive "
        f"opening facing up (approach within {RECEIVE_MAX_TILT_DEG:.0f} degrees of straight down) "
        f"and at least {RECEIVE_MIN_SPAN_M * 1000:.0f} mm across at its narrowest (extent), but "
        f"no receive fits: {', '.join(shown)}{more}. The test does not apply to this asset: take "
        "'place_in' out of model.action_tests(...). Keep every opening and its extent at the real "
        "object's size; never enlarge them to fit the test"
    )


# The declaration a listed test that acts on a declared operation needs.
_INTERACTION_NEEDS = {
    "open_close": "a joint operation (a pull, push, rotate, turn, press or toggle interaction "
    "with joint=)",
    "hang": "a hang interaction",
    "place_in": "a receive interaction on the opening",
    "stretch": "a stretch interaction",
    "turn_page": "a turn_page interaction",
}


def action_test_errors(model: Any) -> list[str]:
    """What each test in the model's plan is missing: its interaction or the body it acts on.
    Empty when the model declares no plan."""

    plan = getattr(model, "action_test_plan", None)
    if plan is None:
        return []
    parts = list(model.parts)
    surfaces = [p.name for p in parts if p.surface_deformable is not None]
    volumes = [p.name for p in parts if p.volume_deformable is not None]
    rods = [p for p in parts if _is_rod_part(p)]
    kinds = _kinds(model)
    errors = []
    for test in plan:
        missing: Optional[str] = None
        if test in _INTERACTION_NEEDS and not kinds.get(test):
            missing = _INTERACTION_NEEDS[test]
        elif test == "liquid_carry_pour" and not model.liquids:
            missing = "a liquid (model.add_liquid)"
        elif test == "squeeze" and not (volumes or surfaces):
            missing = "a dynamic volume or dynamic surface to squeeze"
        elif test in ("fold", "cloth_drape") and not surfaces:
            missing = "a dynamic surface (a SURFACE_DEFORMABLE cloth)"
        elif test == "rod_root_hold" and not rods:
            missing = "a rod from add_rod"
        elif test in ("gravity_hold", "joint_sweep") and not _movable_joints(model):
            missing = "a movable joint (revolute, continuous or prismatic)"
        if test == "place_in" and missing is None:
            fit_error = _place_in_error(model)
            if fit_error is not None:
                errors.append(fit_error)
                continue
        if missing is not None:
            errors.append(
                f"action test {test!r} needs {missing}, and the asset has none; add it or take "
                f"{test!r} out of model.action_tests(...)"
            )
    return errors


def _world_aabbs(model: Any, asset_root: Optional[Path]) -> dict[str, Any]:
    """Each Part's rest AABB in the asset frame, from its visuals; {} when the tree cannot be
    placed."""

    from .geometry_qc import compute_part_world_transforms, part_world_aabb

    try:
        transforms = compute_part_world_transforms(model, {})
    except Exception:
        return {}
    out = {}
    for part in model.parts:
        transform = transforms.get(part.name)
        if transform is None:
            continue
        try:
            aabb = part_world_aabb(part, transform, asset_root=asset_root, prefer_collisions=False)
        except Exception:
            continue
        if aabb is not None:
            out[part.name] = aabb
    return out


def _bonded(model: Any, name: str) -> set[str]:
    bonds = [*model.articulations, *(getattr(model, "attachments", ()) or ())]
    return {b.parent for b in bonds if b.child == name} | {
        b.child for b in bonds if b.parent == name
    }


def _flat_surfaces(model: Any, aabbs: dict[str, Any]) -> list[str]:
    if not aabbs:
        return []
    floor = min(low[2] for low, _ in aabbs.values())
    volumes = {p.name for p in model.parts if p.volume_deformable is not None}
    out = []
    for part in model.parts:
        if part.surface_deformable is None or part.name not in aabbs:
            continue
        low, high = aabbs[part.name]
        size = [h - lo for lo, h in zip(low, high)]
        if (
            size[2] <= _FLAT_MAX_HEIGHT_SHARE * max(size[0], size[1])
            and low[2] <= floor + _FLAT_MAX_LIFT_M
            and not _bonded(model, part.name) & volumes
        ):
            out.append(part.name)
    return out


def _fold_findings(model: Any, aabbs: dict[str, Any], flat: list[str]) -> list[str]:
    """A listed fold whose sheet is not an open sheet lying on the table: it stands up or rests on
    another body."""
    surfaces = [p for p in model.parts if p.surface_deformable is not None and p.name in aabbs]
    if not surfaces:
        return []
    floor = min(low[2] for low, _ in aabbs.values())

    def area(part: Any) -> float:
        low, high = aabbs[part.name]
        return (high[0] - low[0]) * (high[1] - low[1])

    pool = [p for p in surfaces if p.name in flat] or surfaces
    part = max(pool, key=area)
    low, high = aabbs[part.name]
    size = [h - lo for lo, h in zip(low, high)]
    lead = (
        f"The plan lists fold, which takes {part.name!r} by one edge, lays it over itself on the "
        "table and expects it to stay about half as long"
    )
    if (
        size[2] > _FOLD_MAX_HEIGHT_SHARE * max(size[0], size[1])
        or low[2] > floor + _FLAT_MAX_LIFT_M
    ):
        return [
            f"{lead}; it stands {size[2] * 1000:.0f} mm tall over {max(size[:2]) * 1000:.0f} mm "
            f"and its lowest point is {(low[2] - floor) * 1000:.0f} mm off the table, so it is a "
            "shell, tube or cover rather than an open sheet lying flat, and the fold drags or "
            "tips it. List fold only for a sheet that lies open and flat on the table in its "
            "authored state (a garment, towel, blanket, or a bag or cover laid flat); a standing "
            "bag, a cover shaped over an object, a tube or bellows, or a sheet resting on another "
            "body leaves fold out."
        ]
    return []


def _soft_volumes(model: Any) -> list[str]:
    return [
        part.name
        for part in model.parts
        if part.volume_deformable is not None
        and (
            part.volume_deformable.inflation is not None
            or float(part.volume_deformable.youngs_modulus) <= _SOFT_MAX_MODULUS_PA
        )
    ]


def _long_rods(model: Any, aabbs: dict[str, Any]) -> list[str]:
    """Rods at least as long as the asset's largest rigid Part (a cord, cable or hose, not a
    short loop or handle)."""

    lengths: dict[str, float] = {}
    for part in model.parts:
        if not _is_rod_part(part):
            continue
        info = part.meta.get("usdcraft:cable") or {}
        member = str(part.meta.get("usdcraft:flexibleMember"))
        lengths[member] = lengths.get(member, 0.0) + float(info.get("segment_length_m") or 0.0)
    largest = max(
        (
            max(h - lo for lo, h in zip(*aabbs[part.name]))
            for part in model.parts
            if part.rigid_in_simulation and not _is_rod_part(part) and part.name in aabbs
        ),
        default=0.0,
    )
    return [name for name, length in lengths.items() if length > 0 and length >= largest]


# The stretch test takes the part by both ends along the horizontal direction it is longest in and
# draws one end away by this share of the length between them, whatever the part is made of.
STRETCH_TEST_SHARE = 0.3
# The pull that lengthens a stretch part by STRETCH_TEST_SHARE, at most this many newtons, for a
# part a hand stretches in normal use (``stretch_pull``). Over the records that
# declared stretch on a dynamic surface, fabric hair ties needed 2.0-2.5 N, nitrile gloves 12-14 N
# and terry headbands 13-76 N, and all passed the stretch test; jogger pants that declared it on
# the whole garment needed 556-587 N and ran away (20 m/s) in both runs, since the test lengthens
# the part whatever force that takes. A 0.5 mm latex resistance band 15 cm wide needs about 45 N.
STRETCH_MAX_PULL_N = 100.0


def _section(points: Any, faces: Any, origin: Any, normal: Any) -> tuple[float, float]:
    """The length and enclosed area of a triangle mesh's cut by a plane: the summed length of the
    cut segments, and for a closed consistently wound mesh the area they enclose."""

    import numpy as np

    vertices = np.asarray(points, dtype=float)
    tri = np.asarray(faces, dtype=int).reshape(-1, 3)
    normal = np.asarray(normal, dtype=float)
    side = (vertices - np.asarray(origin, dtype=float)) @ normal
    corners = vertices[tri]
    signs = side[tri]
    length = 0.0
    area = 0.0
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        # The corner alone on its side of the plane: the cut runs across its two edges.
        alone = (signs[:, a] > 0) != (signs[:, b] > 0)
        alone &= (signs[:, a] > 0) != (signs[:, c] > 0)
        if not alone.any():
            continue
        p0, p1, p2 = corners[alone, a], corners[alone, b], corners[alone, c]
        s0, s1, s2 = signs[alone, a], signs[alone, b], signs[alone, c]
        start = p0 + (p1 - p0) * (s0 / (s0 - s1))[:, None]
        end = p0 + (p2 - p0) * (s0 / (s0 - s2))[:, None]
        length += float(np.linalg.norm(end - start, axis=1).sum())
        # Orient each segment along normal x face normal so the cuts of a closed mesh form loops.
        face_normal = np.cross(
            corners[alone, 1] - corners[alone, 0], corners[alone, 2] - corners[alone, 0]
        )
        backward = (np.einsum("ij,ij->i", end - start, np.cross(normal, face_normal)) < 0)[:, None]
        start, end = np.where(backward, end, start), np.where(backward, start, end)
        area += float((np.cross(start, end) @ normal).sum()) / 2
    return length, abs(area)


def stretch_pull(
    points: Any,
    faces: Any,
    *,
    areal_stiffness: Optional[float] = None,
    youngs_modulus: Optional[float] = None,
) -> dict[str, Any]:
    """The pull the stretch test needs to lengthen a part by ``STRETCH_TEST_SHARE``: the part's
    stiffness across its middle cut (perpendicular to the horizontal direction it is longest in,
    as the test takes it) times that strain. A surface passes ``areal_stiffness`` (Young's
    modulus times thickness, N/m) and is cut along a line; a closed volume passes
    ``youngs_modulus`` (Pa) and is cut over its section."""

    import numpy as np

    vertices = np.asarray(points, dtype=float)
    flat = vertices[:, :2] - vertices[:, :2].mean(0)
    direction = np.linalg.svd(flat, full_matrices=False)[2][0]
    along = flat @ direction
    normal = np.array([*direction, 0.0])
    middle = vertices.mean(0) + normal * float((along.max() + along.min()) / 2 - along.mean())
    length, area = _section(vertices, faces, middle, normal)
    if areal_stiffness is not None:
        stiffness = areal_stiffness * length
    else:
        stiffness = float(youngs_modulus or 0.0) * area
    return {
        "length_m": float(along.max() - along.min()),
        "cut_length_m": length,
        "cut_area_m2": area,
        "pull_n": stiffness * STRETCH_TEST_SHARE,
    }


def stretch_pull_findings(name: str, interaction: str, measured: dict[str, Any]) -> list[str]:
    """A stretch declared on a part no hand stretches: its pull exceeds STRETCH_MAX_PULL_N."""

    pull = float(measured["pull_n"])
    if pull <= STRETCH_MAX_PULL_N:
        return []
    return [
        f"Stretch {interaction!r} acts on {name!r}, {measured['length_m'] * 1000:.0f} mm long: "
        f"pulling it {STRETCH_TEST_SHARE:.0%} longer takes about {pull:.0f} N at its modulus and "
        f"cross-section, more than the {STRETCH_MAX_PULL_N:.0f} N a hand uses on an elastic "
        "part. The stretch test lengthens the part whatever force that takes, and so stiff or "
        "wide a part is thrown about. Declare stretch only on a part that is elastic in normal "
        "use (a rubber band, hair tie, headband, resistance band, an elastic waistband or cuff "
        "built as its own part, a spring), not on a whole garment, bag or sheet; otherwise "
        "leave stretch out."
    ]


def action_test_warnings(model: Any, *, asset_root: Optional[Path] = None) -> list[str]:
    """The usual tests the plan leaves out for what the asset has."""

    plan = set(getattr(model, "action_test_plan", None) or ())
    lead = (
        "The action test plan (model.action_tests)"
        if getattr(model, "action_test_plan", None) is not None
        else "The asset declares no action test plan (model.action_tests), so it"
    )
    tail = (
        "If leaving it out is intended, state why in the asset description (the model.py "
        "docstring)."
    )
    messages = []

    def report(have: str, tests: tuple[str, ...]) -> None:
        if plan & set(tests):
            return
        names = " or ".join(tests)
        messages.append(f"{lead} does not list {names}, the usual action test for {have}. {tail}")

    joints = _movable_joints(model)
    if joints:
        report(f"movable joint {joints[0]!r}", ("gravity_hold", "joint_sweep"))
    aabbs = (
        _world_aabbs(model, asset_root)
        if any(p.surface_deformable is not None or _is_rod_part(p) for p in model.parts)
        else {}
    )
    flat = _flat_surfaces(model, aabbs)
    if flat:
        report(f"flat dynamic surface {flat[0]!r}", ("fold", "cloth_drape"))
    if "fold" in plan:
        messages.extend(_fold_findings(model, aabbs, flat))
    if model.liquids:
        report(f"liquid {model.liquids[0].name!r}", ("liquid_carry_pour",))
    soft = _soft_volumes(model)
    if soft:
        report(f"soft dynamic volume {soft[0]!r}", ("squeeze",))
    rods = _long_rods(model, aabbs)
    if rods:
        report(f"rod {rods[0]!r}, as long as the asset's largest rigid part", ("rod_root_hold",))
    for test, names in _kinds(model).items():
        report(f"interaction {names[0]!r}", (test,))
    return messages


__all__ = [
    "ACTION_TESTS",
    "ALWAYS_RUN",
    "USD_ACTION_TESTS_KEY",
    "action_test_errors",
    "action_test_warnings",
    "build_action_tests",
]
