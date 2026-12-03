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

"""Probe definitions and fixed settings shared by every eval runner, whatever the backend."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_RUN = "usdcraft.eval_run.v1"
SCHEMA_TRAJECTORY = "usdcraft.eval_trajectory.v1"

# both backends step at 1/120 s with no substeps, the physics rate of Isaac Lab manager-based
# environments.
DT = 1 / 120
SUBSTEPS = 1
GRAVITY = 9.81

# The reference engine environment for evidence: Isaac Sim 6.2.0 with Isaac Lab.
REFERENCE_ENVIRONMENT = {
    "isaacsim": "6.2.0.0",
    "isaaclab": "44.0.1",
}

# Standard scene. Ground friction is 0.5 for every asset and method.
GROUND_FRICTION = 0.5
GROUND_RESTITUTION = 0.0

# Observation definitions (not pass/fail thresholds): a body or node below this speed is at rest.
REST_SPEED_M_S = 0.01
# A rest probe stops once every rigid body and deformable centroid stayed within 1 mm (a tenth
# of the rest speed) over the whole last second, from 2 s on.
REST_STOP = {"after_s": 2.0, "window_s": 1.0, "com_drift_mm": 1.0}
# A probe that sets the asset on the table without its own clearance_m leaves its lowest point
# this far above it.
TABLE_CLEARANCE_M = 0.001
# Faster than this, a tabletop asset is no longer physical (a 0.25 m drop reaches 2.2 m/s).
RUNAWAY_SPEED_M_S = 50.0

# Asset types, read from USD schemas only (see inventory.py).
RIGID = "rigid"
ARTICULATED = "articulated"
ROD = "rod"
SURFACE = "surface"
VOLUME = "volume"
COMPLIANT = "compliant"
ATTACHMENT = "attachment"
CONTACT_FIT = "contact_fit"
HANG = "hang"
# A liquid: a particle set in a container (PhysX position-based fluid).
LIQUID = "liquid"
ALL_TYPES = "all"
# Probes that run only when asked for by name, never as "every applicable probe".
REQUESTED = "requested"


@dataclass(frozen=True)
class Probe:
    """One protocol: a fixed scene and action whose observations every backend records."""

    id: str
    title: str
    applies_to: str
    duration_s: float
    params: dict[str, Any] = field(default_factory=dict)
    repeats: int = 1

    @property
    def dt(self) -> float:
        """The physics step: DT, or the probe's own ``dt_s``."""
        return float(self.params.get("dt_s", DT))

    @property
    def steps(self) -> int:
        return max(1, round(self.duration_s / self.dt))

    def to_json(self) -> dict[str, Any]:
        return asdict(self) | {"steps": self.steps, "dt_s": self.dt, "substeps": SUBSTEPS}


_PROBES: tuple[Probe, ...] = (
    # drop ends once the asset has rested for a second (_worker_common.RestStop).
    Probe("drop", "drop", ALL_TYPES, 5.0, {"drop_height_m": 0.25, "rest_stop": REST_STOP}),
    # pick holds for what is left of duration_s after the settle and the lift. Its settle is the
    # asset's rest on the table, judged on its own (metrics.rest_observations): 2 s. Every asset
    # runs pick, so its settle is also the check that the asset loads and starts stable
    # (there is no separate load probe; every run records its step cost).
    Probe(
        "pick",
        "pick",
        ALL_TYPES,
        6.0,
        {
            "settle_s": 2.0,
            "lift_m": 0.10,
            "lift_speed_m_s": 0.10,
            "grip": "kinematic",
        },
        repeats=3,
    ),
    # The root is held so that the asset's lowest point, and the lowest any part reaches as each
    # joint moves through its range, stay clearance_m above the table (a drop-down door,
    # run.build_input with actions.joint_swept_lowest).
    Probe("gravity_hold", "gravity_hold", ARTICULATED, 5.0, {"root": "fixed", "clearance_m": 0.05}),
    # joint_sweep runs 5 s per swept joint (the waypoints in _physx_joints.py), at most 12 joints spread
    # through the asset's list; duration_s is unused.
    Probe(
        "joint_sweep",
        "joint_sweep",
        ARTICULATED,
        4.0,
        {"root": "fixed", "drive": "position", "clearance_m": 0.05, "max_swept_joints": 12},
    ),
    # joint_velocity_drive and slope_drop run in SimReady Bench's physics scene: a bare UsdPhysics.Scene whose PhysX settings
    # are the schema's fallbacks (physx_scene), not Isaac Lab's (a 0.5 m/s bounce threshold and
    # GPU pair capacities large enough that the bench's hull-count crashes cannot happen).
    # SimReady Bench's joint_movement (FET004, Isaac Sim 6.1, 240 Hz): the root held, no gravity,
    # each swept joint driven at a velocity target one way, then the other, its drive damping
    # ramped from damping_start to damping_max over each phase (max force 1e7). The asset's own
    # joint friction and velocity limit stay in force, as they do in the bench: a 0.01 m/s limit
    # held a C-clamp's screw, and joint friction a pepper mill's light knob.
    # The swept joints are joint_sweep's; per_phase_s each way (duration_s is unused). dof_target records
    # the velocity target.
    Probe(
        "joint_velocity_drive",
        "joint_velocity_drive",
        REQUESTED,
        6.0,
        {
            "dt_s": 1 / 240,
            "physx_scene": "schema_defaults",
            "root": "fixed",
            "gravity": False,
            "clearance_m": 0.30,
            "max_swept_joints": 12,
            "per_phase_s": 3.0,
            "velocity_deg_s": 45.0,
            "velocity_m_s": 0.05,
            "damping_start": 5.0,
            "damping_max": 1.0e4,
            "max_force": 1.0e7,
            # The bench's movement thresholds, for the moved observation.
            "moved_deg": 1.0,
            "moved_range_share": 0.02,
        },
    ),
    # SimReady Bench's slope_drop (FET003, 240 Hz) on its own scene: a 45 degree ramp 16 times
    # the asset's largest extent, descending toward +y onto a floor at z = 0, the asset set 70 %
    # of the way from the ramp's middle to its high edge and dropped from 1.5 times its height
    # above it (at least 0.1 m). Sliding the long ramp brings a large asset to 10-15 m/s at its
    # foot: without speculative CCD a 1.8 m carousel and an upright vacuum bounced off the ramp,
    # and with it a 21 g squeegee stuck on the ramp. Observations
    # use the collider samples, not a bounding box (a box overshoots a tumbling body by 0.1-0.5 m).
    # The drop above the ramp is the bench's: height_factor x max(height, 5 cm) - height / 2.
    Probe(
        "slope_drop",
        "slope_drop",
        REQUESTED,
        6.0,
        {
            "dt_s": 1 / 240,
            "physx_scene": "schema_defaults",
            "slope_angle_deg": 45.0,
            "slope_static_friction": 0.5,
            "slope_dynamic_friction": 0.4,
            "slope_length_per_extent": 16.0,
            "start_inward": 0.7,
            "height_factor": 2.0,
            "min_drop_m": 0.1,
            # The bench's slope thresholds, for the observations named after them.
            "contact_tolerance_m": 0.02,
            "launch_gap_m": 0.05,
            "launch_s": 0.1,
            "slide_m": 0.01,
        },
    ),
    # rod_root_hold: a hand holds the rod's
    # root (run.rod_root_spec) with the rod turned root-to-tip along +x, lying on the table
    # (run.rod_pose), and lifts it by lift_s to as high as the rod is long plus 5 cm, at most
    # 1 m (run.rod_root_probe). It holds it level for cantilever_s, turns it about +y over turn_s
    # until the rod points straight down, and holds it there: the rod droops as a cantilever,
    # then hangs.
    Probe(
        "rod_root_hold",
        "rod_root_hold",
        ROD,
        20.0,
        {
            "root_x_m": -0.30,
            "lift_s": 4.0,
            "cantilever_s": 5.0,
            "turn_s": 2.0,
            "turn_deg": 90.0,
        },
    ),
    Probe(
        "cloth_drape",
        "cloth_drape",
        SURFACE,
        3.0,
        {"com_height_m": 0.30, "sphere_center_m": [0.0, 0.10, 0.09], "sphere_radius_m": 0.07},
    ),
    # The inserted part (the probe's asset) is held over its receiver (--partner-usd) at the
    # geometric seat of their visual meshes plus 2 cm, then released under gravity alone.
    Probe("insert_seat", "insert_seat", REQUESTED, 3.0, {"start_above_m": 0.02}, 3),
    # The liquid protocol (liquid.py). Copy A of the
    # asset rests on the table for the whole run. Copy B, turned so its declared pour outlet faces
    # the tray on +x, is held by a hidden hand at its container's mid height: it settles, is lifted
    # 12 cm while it slides over the tray's near wall, swirled two 1.5 cm circles at 1 Hz, held,
    # and tilted 115 degrees about +y over 2 s; the liquid then has until the end to land. An asset
    # whose pour interaction declares a tilt_angle is tilted to that angle instead and held there
    # outlet_hold_s, pouring through its outlet rather than tipped out over its mouth. A
    # particle is in its container while it lies inside the container's rest collider bounds
    # (container frame) grown by container_margin_m. The shares are read at phases_s: B at the end
    # of the settle and of the hold, A and the pour at the end.
    Probe(
        "liquid_carry_pour",
        "liquid_carry_pour",
        LIQUID,
        12.5,
        {
            "settle_s": 1.5,
            "clearance_m": 0.0005,
            "lift_m": 0.12,
            "lift_s": 1.0,
            # The slide starts 0.7 s into the lift and takes 1.3 s: lifting and sliding at once
            # ran a wide container into the tray's near wall.
            "slide_start_s": 0.7,
            "slide_s": 1.3,
            "swirl_s": 2.0,
            "swirl_radius_m": 0.015,
            "swirl_hz": 1.0,
            "swirl_ramp_s": 0.25,
            "hold_s": 0.5,
            "tilt_deg": 115.0,
            "tilt_s": 2.0,
            # A declared tilt_angle (clamped to these degrees) is held this long instead.
            "outlet_tilt_min_deg": 20.0,
            "outlet_hold_s": 6.0,
            "phases_s": {"settle": 1.5, "held": 6.0, "pour": 12.5},
            "container_margin_m": 0.003,
            "liquid_sample_hz": 10.0,
            # The tray: its near wall tray_gap_m past the turned container's +x side, 5 cm walls.
            "tray_gap_m": 0.02,
            "tray_size_m": [0.45, 0.5],
            "tray_wall_m": 0.05,
            "tray_sheet_m": 0.004,
            # Copy A stands on -x, at least copy_spacing_min_m (else copy_spacing_per_size times
            # the containers' widest side) from B.
            "copy_spacing_min_m": 0.6,
            "copy_spacing_per_size": 3.0,
        },
    ),
)
# Daily actions, keyed by the action names a GT uses. Each object's GT names the
# actions it gets and the part they act on; the launcher turns them into a path for the grip
# (offsets from where it engages, world frame) or a press, so every method's asset meets the same
# scripted action. Times are seconds from the start; the grip engages at settle_s.
# poke (a spatula poked head-down onto the table, held by its handle) is a squeeze by a
# held part with the asset stood on that part's far end (actions.upend_pose).
DAILY_ACTIONS = {
    "squeeze": "squeeze",
    # A press pushes from above, a squeeze from the sides (only a horizontal squeeze is one).
    "press": "squeeze",
    "poke": "squeeze",
    "open_close": "open_close",
    "pull": "pull",
    "hang": "hang",
    "place_in": "place_in",
    "fold": "fold",
    "turn_page": "turn_page",
    "stretch": "stretch",
}

# Repeats under perturbation: every method runs each action three times with
# the same three set-ups. Repeat 0 is as authored; later repeats turn the asset about the vertical
# through its origin and move the grip by up to PERTURB_GRIP_M in a direction fixed by the seed.
PERTURB_YAW_DEG = (0.0, 15.0, -15.0)
PERTURB_GRIP_M = 0.01
PERTURB_SEED = 20261019


def perturbation(repeat: int) -> dict[str, Any]:
    """The set-up of one perturbed repeat: yaw (degrees) and grip shift (world, metres)."""
    import numpy as np

    if repeat == 0:
        return {"repeat": 0, "yaw_deg": 0.0, "grip_shift_m": [0.0, 0.0, 0.0]}
    rng = np.random.default_rng(PERTURB_SEED + repeat)
    direction = rng.normal(size=3)
    shift = direction / np.linalg.norm(direction) * PERTURB_GRIP_M * rng.uniform() ** (1 / 3)
    return {
        "repeat": repeat,
        "yaw_deg": PERTURB_YAW_DEG[repeat % len(PERTURB_YAW_DEG)],
        "grip_shift_m": shift.round(6).tolist(),
    }


_DAILY = (
    # squeeze (actions.squeeze_spec): planned on the settled asset, a plate over the target part (two
    # across a tall part) presses 30 % of its size, the drive capped at 30 N, holds, lifts off.
    # Any body model: a rigid cookie should not give way, a sponge should.
    Probe(
        "squeeze",
        "squeeze",
        REQUESTED,
        6.0,
        {"compression": 0.30, "gap_m": 0.003, "force_cap_n": 30.0},
    ),
    # open_close: the asset's root is held (the other hand); the grip takes the handle part and moves it
    # along its joint (or straight out when the asset has none) to 80 % of the travel, away from
    # the asset's centre or toward it when the GT closes the part, holds, brings it back and lets
    # go.
    Probe(
        "open_close",
        "open_close",
        REQUESTED,
        8.0,
        {"settle_s": 1.0, "travel_share": 0.8, "free_travel_m": 0.10, "move_s": 2.0, "hold_s": 1.0},
    ),
    # pull: the grip takes the target part and draws it 10 cm straight away from the asset's centre,
    # holds 2 s and lets go. A part declared to drag the asset along is drawn 30 cm at the same
    # speed: a cord lying slack straightens over the first 10 cm before the body moves (pull until
    # taut).
    Probe(
        "pull",
        "pull",
        REQUESTED,
        6.0,
        {
            "settle_s": 1.0,
            "distance_m": 0.10,
            "dragged_distance_m": 0.30,
            "move_s": 1.0,
            "hold_s": 2.0,
        },
    ),
    # stretch: one end of an elastic part (a spring, a bracelet, a wristband) is
    # pinned where it rests; the grip takes the other end, draws it straight away along the part's
    # length by stretch_share of it, holds, brings it back at the same speed and lets go, unless it
    # is declared not to retract (actions.stretch_ends).
    Probe(
        "stretch",
        "stretch",
        REQUESTED,
        7.0,
        {"settle_s": 1.0, "stretch_share": 0.3, "move_s": 1.0, "hold_s": 1.5},
    ),
    # hang (actions.hang_path): the grip lifts the target part clear of a horizontal bar beside the
    # asset and either sets it on the bar from above, as on a hook, or, for a flat cloth or a
    # cord, draws it across the bar from the asset's side (side_share of its size from the bar,
    # within side_m) and lowers it far_side_m beyond the bar by drape_share of what hangs from it; it
    # lets go and the asset has 5 s to stay or fall. A flat cloth is held by its short edge.
    Probe(
        "hang",
        "hang",
        REQUESTED,
        11.0,
        {
            "settle_s": 1.0,
            "bar_offset_m": [0.25, 0.0],
            "bar_radius_m": 0.01,
            "bar_length_m": 0.5,
            "clearance_m": 0.03,
            "side_share": 0.35,
            "side_m": [0.06, 0.30],
            "held_reach_max_m": 0.05,
            "far_side_m": 0.07,
            "drape_share": 0.35,
            "speed_m_s": 0.15,
        },
    ),
    # place_in: an object is carried onto a plate beside it and let go; a container instead receives a
    # 4 cm block dropped into its opening.
    Probe(
        "place_in",
        "place_in",
        REQUESTED,
        8.0,
        {
            "settle_s": 1.0,
            # The plate's edge this far beyond the asset's +x side.
            "plate_gap_m": 0.05,
            "plate_radius_m": 0.12,
            "plate_height_m": 0.015,
            "block_m": 0.04,
            "drop_above_m": 0.05,
            "speed_m_s": 0.15,
        },
    ),
    # turn_page: a page bound along one edge (a book's leaf) is pinched at its free
    # corner, swung up and over its bound edge on a half circle about it, laid down on the other
    # side and let go (actions.turn_page_path).
    Probe(
        "turn_page",
        "turn_page",
        REQUESTED,
        7.0,
        {"settle_s": 1.0, "arc_s": 2.5, "arc_steps": 24, "lay_m": 0.01},
    ),
    # fold: a deformable is taken at the middle of one short edge, lifted, carried over the opposite
    # edge and laid down.
    Probe(
        "fold",
        "fold",
        REQUESTED,
        8.0,
        {
            "settle_s": 1.0,
            "carry_share": 0.9,
            "grip_radius_m": 0.02,
            "speed_m_s": 0.15,
        },
    ),
)
_PROBES = _PROBES + _DAILY
PROBES: dict[str, Probe] = {probe.id: probe for probe in _PROBES}
# The action test catalog an Author plans from with ``model.action_tests``:
# every probe but the control probes, which reproduce SimReady Bench, need a partner asset, or (pull
# without a joint) were retired from the catalog and run only when named.
CONTROL_PROBES = ("joint_velocity_drive", "slope_drop", "insert_seat", "pull")
CATALOG = tuple(probe_id for probe_id in PROBES if probe_id not in CONTROL_PROBES)
# Run for every asset, whether its plan lists them or not.
ALWAYS_RUN = ("drop", "pick")
# The catalog's daily actions, planned from the asset's declarations (declared.py).
DAILY_TESTS = tuple(p.id for p in _DAILY)


def probe_id(name: str) -> str:
    """A probe's id, checked against the catalog (the release takes only the
    current names; the short codes and the probes merged are not accepted)."""
    if name not in PROBES:
        raise ValueError(f"unknown test {name!r}; tests: {', '.join(PROBES)}")
    return name


# Resp%: the direction and size of a daily action's response that counts as the GT's expectation
# (direction and magnitude only, no exact values). Initial values, to be tuned
# on the development set.
RESPONSE = {
    # squeeze: gives way by at least this share of its height; an object's GT may set its own
    # ``min_compression`` (objects differ in softness, the plush toy 5 %).
    "deforms_min_compression": 0.10,
    "recovers_min_share": 0.90,  # ... and comes back to this share after release
    "rigid_max_compression": 0.02,  # squeeze, stays_rigid: gives way by less than this
    "reaches_min_share": 0.70,  # open_close: the part moves this share of the commanded travel
    # open_close on a locked mechanism (GT expect stays_locked, tongs whose collar is
    # closed): the part moves less than this share of the travel it is pushed for
    "locked_max_share": 0.20,
    "base_max_move_m": 0.03,  # open_close: the base part moves less than this
    "springs_back_max_share": 0.20,  # open_close: after release the part keeps less than this share
    "follows_min_share": 0.80,  # pull: the pulled part moves this share of the pull
    "dragged_min_m": 0.02,  # pull, body dragged: the rest of the asset moves at least this
    "joint_max_separation_m": 0.005,  # connections hold
    # turn_page: the page ends turned over its bound edge by at least this share of how far it lay
    # from it (1 lies flat on the other side, 0 stands upright on the edge).
    "turned_min_share": 0.6,
    "ground_penetration_max_mm": 5.0,  # every action: no point sinks further into the table
    # Every action: each volume deformable ends with at most this share of its tetrahedra inverted
    # and its volume within this share of its rest volume (a mesh that tangles
    # or swells is unstable even when it moves slowly).
    "mesh_inverted_max_share": 0.01,
    "mesh_volume_change_max": 0.10,
    # Every action: no rigid body, and no more than 1 % of a deformable's nodes, moves faster
    # than this between samples (metrics.handling_speeds). Handling a tabletop object never
    # does, so a faster run is a runaway; while the asset settles on the table before the
    # action (the first settle_s), a placement pop up to the settle cap is allowed
    # (RUNAWAY_SPEED_M_S stays the bound for the free-fall type probes).
    "max_speed_m_s": 2.0,
    "settle_max_speed_m_s": 10.0,
    # ... for at least this long: one sample over it is a cord or a flap
    # snapping back once let go, not a runaway.
    "max_speed_sustain_s": 0.1,
    # Sinking into the table counts once it lasts this long (a hard landing dips one sample).
    "penetration_sustain_s": 0.1,
    "lift_follow_min_share": 0.80,  # pick: the asset's centre of mass rises with the grip
    # pick: the asset's mass is within this factor of the GT's (empty container) mass, and the
    # grip lifts no more than this many times it.
    "mass_max_share": 2.0,
    # hang: some part of the asset ends within this of the bar (resting on it: a cloth sits its rest
    # offsets away, 5 mm for a coat), and its lowest point this far over the table.
    "stays_on_max_gap_m": 0.01,
    "off_table_min_m": 0.005,
    # hang: still moving faster than this at the end is flagged, not failed.
    "hang_moving_flag_m_s": 0.1,
    # A hanging bar's axis inside the asset's solid material (rigid colliders, volume
    # tetrahedra) in at most this share of samples (a backpack hung impaled).
    "bar_inside_max_share": 0.05,
    "drapes_min_share": 0.10,  # hang, drapes: centre of mass below the bar by this share of size
    # place_in onto a plate: the asset's lowest point ends this far from the plate's top (it may sink
    # into it a little, or rest on a part that stands up to this high).
    "rests_on_plate_min_mm": -5.0,
    "rests_on_plate_max_mm": 30.0,
    # fold: extent along the fold axis after folding (0.65 was stricter than a
    # one-handed fold gets)
    "folded_max_length_share": 0.75,
    # fold is graded: folded up to the share above, partly up to this; only a
    # share over this (not_folded) fails.
    "fold_partly_max_length_share": 0.9,
    # stretch: the part lengthens by at least this share while held, and after release keeps at most
    # this share of what it gained.
    "stretches_min_share": 0.10,
    "retracts_max_share": 0.20,
    # liquid_carry_pour pass rules: at most this share of the liquid
    # leaves the resting copy (A, at the end) and the held copy (B, after the swirl and hold), and
    # an asset that declares a pour outlet pours at least this share into the tray.
    "liquid_rest_leak_max": 0.01,
    "liquid_held_leak_max": 0.02,
    "liquid_pour_in_tray_min": 0.7,
    # A pour at the asset's declared tilt_angle (a teapot's spout) need not empty
    # the vessel: it pours at least this share into the tray while held at that angle.
    "liquid_outlet_pour_in_tray_min": 0.1,
}


def applicable_probes(types: set[str]) -> list[Probe]:
    """Probes that apply to an asset with these schema-derived types, in registry order: the
    type-based set ``--probe applicable`` asks for. An asset's own run takes its declared plan
    instead (declared.py)."""
    return [p for p in _PROBES if p.applies_to == ALL_TYPES or p.applies_to in types]


def finite(value: Any) -> Any:
    """JSON-safe copy: NaN and infinities (a diverged run's speeds) become null."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    return value
