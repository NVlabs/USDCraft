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

"""The numbered verdict rules of the action tests.

Every failure and flag a run reports starts with the code of the rule it broke, so a result can be
discussed and tracked by rule. R0 is the run itself; R1-R9 are stability, judged first; R10-R19
are what each action should do; R20-R29 hold the asset to what its Author declared it does. ``run.run_problem`` and ``run.run_flag`` apply them; a response
check (``responses.judge``) belongs to the rule ``CHECK_RULES`` names.
"""

from __future__ import annotations

# code: (name, what it judges)
RULES: dict[str, tuple[str, str]] = {
    "R0": ("run", "the simulation finished and was observed"),
    "R1": ("parts apart", "no closed joint (not a slide) or attachment parts by over 5 mm"),
    "R2": ("penetration", "no node or triangle passes into the asset's parts or the test fixture"),
    "R3": ("past joint limit", "no joint passes its limit by over 2 degrees or 2 mm"),
    "R4": ("sinking", "nothing sinks into the table by over 5 mm"),
    "R5": ("runaway", "nothing reaches 50 m/s"),
    "R6": ("rest", "the asset rests on the table before it is handled, and after a drop"),
    "R7": ("shape", "a deformable keeps its area or volume, a shell its enclosed volume"),
    "R8": ("handling speed", "nothing moves faster than handling speed while handled"),
    "R9": ("placement", "the asset is set down over the table"),
    "R10": ("pick", "the asset rises with the grip and has a plausible mass"),
    "R11": ("squeeze", "a soft part gives way and comes back, a rigid one does not"),
    "R12": ("open_close", "the operated part opens far enough and the base stays"),
    "R13": ("pull", "the pulled part follows, and the rest moves or stays as expected"),
    "R14": ("stretch", "the part lengthens and retracts"),
    "R15": ("hang", "the asset stays on the bar, off the table"),
    "R16": ("place_in", "the asset rests on the plate, or the block lands in the container"),
    "R17": (
        "fold",
        "the cloth ends at least partly folded (fold_grade: folded, partly; not_folded fails)",
    ),
    "R18": ("turn_page", "the page ends turned over"),
    "R19": ("liquid", "the liquid stays in at rest and in the hand, and pours into the tray"),
    # R20-R29: the simulation does what the asset was modeled to do, by the Author's declarations.
    "R20": ("declared hold", "a joint declared gravity_hold=True stays within 2 degrees or 2 mm"),
}

# The rule each response check belongs to. no_runaway fails a response on handling speed (a
# runaway already broke R5).
CHECK_RULES: dict[str, str] = {
    "connections_hold": "R1",
    "attachments_hold": "R1",
    "parts_joined": "R1",
    "bar_clear": "R2",
    "no_penetration": "R4",
    "rest_stable": "R6",
    "mesh_intact": "R7",
    "no_runaway": "R8",
    "lifts_with_grip": "R10",
    "mass_plausible": "R10",
    "gives_way": "R11",
    "does_not_give_way": "R11",
    "comes_back": "R11",
    "has_joint": "R12",
    "reaches_travel": "R12",
    "stays_locked": "R12",
    "base_stays": "R12",
    "springs_back": "R12",
    "part_follows": "R13",
    "rest_dragged": "R13",
    "rest_stays": "R13",
    "stretches": "R14",
    "retracts": "R14",
    "stays_on_bar": "R15",
    "off_table": "R15",
    "drapes": "R15",
    "on_plate": "R16",
    "rests_on_plate": "R16",
    "block_inside": "R16",
    "folded": "R17",
    "turned": "R18",
    "stays_in_at_rest": "R19",
    "stays_in_held": "R19",
    "pours_into_tray": "R19",
}

# The rule each failed part of a rest (metrics.rest_observations) belongs to.
REST_RULES: dict[str, str] = {
    "rest_finite": "R5",
    "rest_penetration_mm": "R4",
    "rest_lowest_m": "R6",
    "rest_joint_separation_mm": "R1",
    "rest_attachment_separation_mm": "R1",
    "rest_attachment_separation_start_mm": "R1",
    "rest_mesh_inverted_share_max": "R7",
}


def rule_order(code: str) -> int:
    return int(code[1:])


def failed_check(checks: dict[str, bool | None]) -> tuple[str, str] | None:
    """The failed (False) response check to report, the one whose rule comes first (stability
    before the action's own), as (rule, check)."""
    bad = [(CHECK_RULES.get(k, "R0"), k) for k, v in checks.items() if v is False]
    return min(bad, key=lambda b: (rule_order(b[0]), b[1])) if bad else None


def unmeasured_checks(checks: dict[str, bool | None]) -> list[str]:
    """Response checks whose observation the run could not measure (None)."""
    return sorted(k for k, v in checks.items() if v is None)
