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

"""Resp%: whether a daily action's response matches the object's GT expectation.

This is the evaluation's one judged quantity: it looks only at the direction
and size of the response (does a squeezed sponge give way and come back, does a pulled cable's
plug follow, does a towel stay on the bar), with the thresholds in protocol.RESPONSE. Everything
else in a run stays an observation.
"""

from __future__ import annotations

from typing import Any

from .protocol import RESPONSE


def judge(
    probe_id: str, action: dict[str, Any] | None, obs: dict[str, Any] | None
) -> dict[str, Any] | None:
    """{expect, matched, checks}; None when the run carries no GT action. ``matched`` is None
    when a needed observation is missing."""
    if not action or obs is None:
        return None
    if probe_id == "rod_root_hold":
        # Its hand only holds and turns the root; the run is judged on the shared checks
        # alone, with no response.
        return None
    expect = action.get("expect")
    gt = action.get("gt", {})
    checks: dict[str, bool | None] = {}
    grade: str | None = None
    if obs.get("rest_ok") is False:
        # The asset did not rest on the table (metrics.rest_observations): the action after it
        # is not judged.
        return {
            "expect": expect,
            "matched": False,
            "checks": {"rest_stable": False},
            "rest_failed": obs.get("rest_failed") or [],
            "thresholds": "protocol.RESPONSE",
        }
    if "rest_ok" in obs:
        checks["rest_stable"] = True

    def at_least(key: str, value: Any, limit: float) -> None:
        checks[key] = None if value is None else bool(value >= limit)

    def at_most(key: str, value: Any, limit: float) -> None:
        checks[key] = None if value is None else bool(value <= limit)

    separation = obs.get("joint_separation_max_mm_during_action")
    if separation is not None:
        at_most("connections_hold", separation / 1000, RESPONSE["joint_max_separation_m"])
    # Handling speed, as the video shows it (rigid bodies, the 99th percentile of nodes), under
    # the settle cap while the asset settles and the action cap after (metrics.observe).
    checks["no_runaway"] = not obs.get("runaway", False) and not obs.get("handling_over_cap", False)
    # A response reached by sinking through the table is not the expected one.
    penetration = obs.get(
        "ground_penetration_after_settle_mm", obs.get("ground_penetration_max_mm")
    )
    if penetration is not None:
        at_most("no_penetration", penetration, RESPONSE["ground_penetration_max_mm"])
    inverted = obs.get("mesh_inverted_final_share_max")
    if inverted is not None:
        checks["mesh_intact"] = bool(
            inverted <= RESPONSE["mesh_inverted_max_share"]
            and obs["mesh_volume_change_final_max"] <= RESPONSE["mesh_volume_change_max"]
        )
    # The bar must hang the asset, not run through it.
    if "bar_inside_share" in obs:
        at_most("bar_clear", obs["bar_inside_share"], RESPONSE["bar_inside_max_share"])
    if "parts_apart" in action:
        # Parts the GT joins must be one piece in the asset (actions.parts_apart), whatever the
        # action.
        checks["parts_joined"] = not action["parts_apart"]
    attached = obs.get("attachment_separation_max_mm")
    if attached is not None:
        at_most("attachments_hold", attached / 1000, RESPONSE["joint_max_separation_m"])
    if probe_id == "pick":
        # The held spot rises with the grip; a cloth's centre of mass lags while most of it still
        # lies on the table, and a part that comes off falls with everything else. An asset
        # installed on its mounts stays where the scene holds them, so its lift is not judged
        # (as run.run_problem's "not lifted" exempts it).
        com, top = obs.get("com_lift_to_grip_lift"), obs.get("highest_point_lift_to_grip_lift")
        held = obs.get("held_piece_lift_to_grip_lift")
        lift = None if com is None else max(com, top or 0.0, held or 0.0)
        if not obs.get("mounts"):
            at_least("lifts_with_grip", lift, RESPONSE["lift_follow_min_share"])
        reference, mass = gt.get("reference_mass_kg"), obs.get("asset_mass_kg")
        if reference and mass is not None:
            share = RESPONSE["mass_max_share"]
            low, high = gt.get("reference_mass_range_kg") or (reference, reference)
            checks["mass_plausible"] = bool(low / share <= mass <= high * share)
        joint = obs.get("joint_separation_max_mm")
        if joint is not None:
            at_most("connections_hold", joint / 1000, RESPONSE["joint_max_separation_m"])
    elif probe_id == "squeeze":
        compression = obs.get("squeeze_compression_share")
        if expect == "stays_rigid":
            at_most("does_not_give_way", compression, RESPONSE["rigid_max_compression"])
        else:
            least = gt.get("min_compression", RESPONSE["deforms_min_compression"])
            at_least("gives_way", compression, float(least))
            if checks["gives_way"] is not False:
                at_least(
                    "comes_back", obs.get("squeeze_recovery_share"), RESPONSE["recovers_min_share"]
                )
    elif probe_id == "pull":
        at_least("part_follows", obs.get("pulled_follow_share"), RESPONSE["follows_min_share"])
        rest = obs.get("rest_of_asset_travel_m")
        if gt.get("body") == "dragged":
            at_least("rest_dragged", rest, RESPONSE["dragged_min_m"])
        elif gt.get("body") == "stays":
            at_most("rest_stays", rest, RESPONSE["dragged_min_m"])
    elif probe_id == "open_close":
        if not action.get("bend"):
            # A part the asset folds in two opens by bending it; any other
            # part opens only on a joint.
            joints = obs.get("asset_movable_joints")
            checks["has_joint"] = None if joints is None else bool(joints > 0)
        if expect == "stays_locked":
            at_most("stays_locked", obs.get("operated_reach_share"), RESPONSE["locked_max_share"])
        else:
            at_least(
                "reaches_travel", obs.get("operated_reach_share"), RESPONSE["reaches_min_share"]
            )
        at_most("base_stays", obs.get("base_travel_max_m"), RESPONSE["base_max_move_m"])
        if gt.get("springs_back") and expect != "stays_locked":
            at_most(
                "springs_back", obs.get("operated_final_share"), RESPONSE["springs_back_max_share"]
            )
    elif probe_id == "hang":
        at_most(
            "stays_on_bar", obs.get("hang_asset_bar_gap_final_m"), RESPONSE["stays_on_max_gap_m"]
        )
        at_least("off_table", obs.get("hang_asset_lowest_final_m"), RESPONSE["off_table_min_m"])
        if gt.get("drapes"):
            at_least("drapes", obs.get("hang_com_below_bar_share"), RESPONSE["drapes_min_share"])
    elif probe_id == "place_in":
        if "block_inside_container" in obs:
            checks["block_inside"] = obs["block_inside_container"]
        else:
            receiver = action.get("receiver", {})
            at_most(
                "on_plate",
                obs.get("placed_offset_from_plate_m"),
                float(receiver.get("radius_m", 0.0)),
            )
            lowest = obs.get("placed_lowest_above_plate_mm")
            low, high = RESPONSE["rests_on_plate_min_mm"], RESPONSE["rests_on_plate_max_mm"]
            checks["rests_on_plate"] = None if lowest is None else bool(low <= lowest <= high)
    elif probe_id == "stretch":
        at_least("stretches", obs.get("stretch_share"), RESPONSE["stretches_min_share"])
        kept = obs.get("stretch_kept_share")
        # A GT may leave out the retraction (``retracts: false``): a bead bracelet's cord is
        # judged from the video.
        if (
            gt.get("retracts", True)
            and obs.get("stretch_share") is not None
            and obs["stretch_share"] > 0
        ):
            at_most("retracts", kept, RESPONSE["retracts_max_share"])
    elif probe_id == "turn_page":
        at_least("turned", obs.get("page_turned_share"), RESPONSE["turned_min_share"])
    elif probe_id == "liquid_carry_pour":
        # Pass rules: the resting copy and the held copy keep their
        # liquid, and an asset that declares a pour outlet pours into the tray.
        at_most("stays_in_at_rest", obs.get("settle_leak"), RESPONSE["liquid_rest_leak_max"])
        at_most("stays_in_held", obs.get("held_leak"), RESPONSE["liquid_held_leak_max"])
        if action.get("pour_declared"):
            # Held at its declared tilt_angle the vessel pours from its outlet and need not empty.
            least = (
                RESPONSE["liquid_outlet_pour_in_tray_min"]
                if action.get("outlet_tilt_deg") is not None
                else RESPONSE["liquid_pour_in_tray_min"]
            )
            at_least("pours_into_tray", obs.get("pour_in_tray"), least)
    elif probe_id == "fold":
        # A garment's GT may allow a looser fold (``max_fold_share``, one fold
        # that lays it over itself is enough, the probe's fold line does not suit every garment).
        most = gt.get("max_fold_share", RESPONSE["folded_max_length_share"])
        fold_share = obs.get("fold_length_share")
        grade = fold_grade(fold_share, float(most))
        # Only not_folded fails; a share that was not measured stays unmeasured.
        partly = max(float(most), RESPONSE["fold_partly_max_length_share"])
        at_most("folded", fold_share, partly)
    values = list(checks.values())
    matched = None if any(v is None for v in values) else all(values)
    out = {
        "expect": expect,
        "matched": matched,
        "checks": checks,
        "thresholds": "protocol.RESPONSE",
    }
    if grade is not None:
        out["fold_grade"] = grade
    # A soft part the press could not squeeze enough, with nothing else wrong, is past the
    # probe's range (force cap), not the asset's failure.
    if checks.get("gives_way") is False and all(v for k, v in checks.items() if k != "gives_way"):
        out["range_insufficient"] = True
    return out


def fold_grade(share: Any, folded_most: float) -> str | None:
    """How well a fold held (whether a fold stays is hard to judge, so a partial
    fold passes and only ``not_folded`` fails): ``folded`` at most ``folded_most`` of the rest
    length along the fold axis, ``partly`` at most RESPONSE["fold_partly_max_length_share"], else
    ``not_folded``."""
    if share is None:
        return None
    if float(share) <= folded_most:
        return "folded"
    if float(share) <= RESPONSE["fold_partly_max_length_share"]:
        return "partly"
    return "not_folded"
