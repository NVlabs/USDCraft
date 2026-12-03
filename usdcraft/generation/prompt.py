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

import json
import shlex
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Protocol

from usdcraft.generation.contract import GenerationImageRole, GenerationInputKind
from usdcraft.generation.workspace import GenerationWorkspace
from usdcraft.pipeline.policy import (
    render_flexible_member_bullets,
    render_interaction_declaration_bullets,
    render_mechanical_authoring_bullets,
)
from usdcraft.pipeline.sdk_context import (
    render_sdk_document_inventory as _render_sdk_document_inventory,
)

RUN_INPUTS_HEADER = "\nRUN INPUTS\n"


def generation_cache_prefix(prompt: str) -> str:
    """Public task before instance inputs; the Provider marks this exact prefix for caching."""
    prefix, separator, _ = prompt.partition(RUN_INPUTS_HEADER)
    if not separator:
        raise ValueError("Generation task has no run-input boundary")
    return prefix


class GenerationPromptRequest(Protocol):
    """Shared semantic request surface used by Codex and Provider Generation."""

    @property
    def prompt(self) -> str: ...

    @property
    def repo_root(self) -> Path: ...

    @property
    def input_kind(self) -> GenerationInputKind: ...

    @property
    def image_role(self) -> GenerationImageRole | None: ...


def _render_command(command: str | Sequence[str] | None) -> str | None:
    if command is None:
        return None
    if isinstance(command, str):
        rendered = command.strip()
    else:
        rendered = shlex.join(str(item) for item in command)
    return rendered or None


def build_generation_prompt(
    request: GenerationPromptRequest,
    workspace: GenerationWorkspace,
    *,
    check_command: str | Sequence[str] | None = None,
    compile_command: str | Sequence[str] | None = None,
    agent_name: str = "Codex",
    reference_access: Literal["shell", "provider_tools"] = "shell",
    image_observation_text: str | None = None,
    render_command: str | Sequence[str] | None = None,
    turn_budget: int | None = None,
) -> str:
    """Build the shared Generation Author task with in-session candidate inspection."""

    if workspace.repo_root != request.repo_root:
        raise ValueError("Generation workspace and request use different repository roots.")
    normalized_agent_name = str(agent_name).strip()
    if not normalized_agent_name:
        raise ValueError("Generation agent name must not be empty.")
    if reference_access not in {"shell", "provider_tools"}:
        raise ValueError(f"Unsupported Generation reference access mode: {reference_access!r}.")
    if turn_budget is not None and reference_access != "provider_tools":
        raise ValueError("Only the Provider Author runs under a Host turn budget.")
    finish = (
        "Call `finish_generation` with `complete`"
        if reference_access == "provider_tools"
        else "Return the schema-conforming `complete` response"
    )
    budget = (
        f" This run has a fixed budget of {turn_budget} tool turns; `turns_remaining` warns "
        "when the budget is closing. Reserve turns for inspection, repair, validation and finishing."
        if turn_budget is not None
        else ""
    )
    finish_step = (
        f"\n9. {finish} after addressing consequential request, geometry and function defects, "
        "inspecting the latest compiled candidate, and passing check and compile for the current "
        "model. Mechanical success alone does not establish visual or functional correctness. "
        "Use your remaining budget on consequential uncertainty, then summarize assumptions, "
        "remaining limitations and any unavailable diagnostics. Summarize concrete inspected "
        "features and corrections or justified uncertainty, rather than only listing rendered "
        "views. A render failure is a tool "
        "limitation to report, not a reason to discard a valid model. Name every behavior in "
        "`simulation_limitations` among the remaining limitations, as the unsupported-behavior "
        f"rule asks.{budget}"
    )

    check_text = _render_command(check_command)
    compile_text = _render_command(compile_command)
    image_section: str
    if workspace.input_image_path is None:
        image_section = (
            "No reference image is attached. Design from the text and ordinary real-world "
            "knowledge."
        )
    else:
        image_evidence_scope = (
            "For properties the text leaves unspecified, use high-confidence image cues for "
            "parts, counts, arrangement, appearance and motion. Take each material color from "
            "the image: read it where the object is lit, away from shadows, highlights and "
            "reflections, and keep the hue and saturation seen there. For dim or tinted "
            "lighting, scale all three channels together rather than choosing a purer color; "
            "a color word in the request names the hue family, not a saturated swatch."
        )
        if image_observation_text is not None:
            image_evidence_scope += (
                " An external observation inventory is advisory: verify uncertain entries and "
                "revise names, counts, grouping and attachments against the image and the request."
            )
        image_section = (
            "One reference image is attached. The goal is THE object it depicts — the same "
            "individual, not merely a member of its category: match the individual's parts, "
            "proportions, pose, arrangement, and appearance wherever the image shows them with "
            "reasonable confidence. Text overrides "
            f"the image only for properties it explicitly constrains. {image_evidence_scope} "
            "An explicit text count of two overrides three clear image instances, but "
            "a generic category prompt does not erase what the image plainly shows. Matching the "
            "individual never means tracing the picture: do not copy "
            "image-space coordinates, perspective distortion, occlusion, accidental overlaps, or "
            "view-specific silhouettes. Where evidence is hidden, ambiguous, or functionally "
            "implausible, do not chase it — complete the asset with ordinary real-world category "
            "knowledge. Functional usability, sound geometry, unobstructed use paths, and "
            "credible support/load paths remain non-negotiable for the generated asset. "
            "Supply "
            "hidden structure and mechanisms needed for normal use without adding unrelated scene "
            "fixtures or support surfaces."
        )

    verification_lines: list[str] = []
    if reference_access == "provider_tools":
        verification_lines.append(
            "5. Make each substantive edit with `validate: true` on `write_model` or "
            "`apply_patch`. That one call commits the edit and runs the candidate checkpoint on "
            "the new revision: the model-authored tests and semantic diagnostics "
            "(`check_model`), the render-free compile (`compile_model`) and a q=0 candidate "
            "sheet, stopping at the first check or compile failure. The checkpoint returns under "
            "`validation` with the sheet attached. Call `validate_model` to rerun the checkpoint "
            "without an edit. Its check and compile are authoring-only repair feedback, not a "
            "canonical artifact or a second Host acceptance gate."
        )
        verification_lines.append(
            "6. Inspect every failure in context and fix real defects in `model.py`. For a "
            "repairable Python syntax error, SDK/API name or argument error, export error, or USD "
            "write/open error, edit `model.py` from the concrete diagnostic with "
            "`validate: true`; call `check_model` or `compile_model` alone only to rerun that one "
            "stage. Do not stop or report `blocked` while the failure can be repaired in "
            "`model.py`."
        )
    else:
        if check_text is not None:
            verification_lines.append(
                f"5. Run the model-authored tests and semantic diagnostics with: `{check_text}`. "
                "This is an authoring-only repair command: inspect every failure in context, fix "
                "real defects in `model.py`, and rerun it until the intended tests pass. Its "
                "result is not a canonical artifact or a second Host acceptance gate."
            )
        else:
            verification_lines.append(
                "5. Execute `run_tests()` through the repository's documented authoring-check "
                "command when available. Treat the result as repair feedback, never as a canonical "
                "Host gate."
            )
        if compile_text is not None:
            verification_lines.append(
                f"6. Compile without render generation after substantive edits with: "
                f"`{compile_text}`. This authoring compile exists to expose repairable execution, "
                "SDK, export, and USD structural errors before the final Host pass. If it reports "
                "a repairable Python syntax error, SDK/API name or argument error, export error, "
                "or USD write/open error, inspect the concrete diagnostic, edit `model.py`, and "
                "rerun the command. Do not stop or report `blocked` while the failure can be "
                "repaired in `model.py`."
            )
        else:
            verification_lines.append(
                "6. Use the repository's documented model compilation command with rendering "
                "disabled when available; the Host will independently re-execute `model.py` and "
                "verify strict SDK/export structure and static USD artifact integrity. Fix and "
                "retry every repairable Python, SDK/API, export, or USD write/open error before "
                "stopping."
            )

    request_json = json.dumps(
        {
            "text": request.prompt,
            "input_kind": request.input_kind.value,
            "image_role": request.image_role.value if request.image_role is not None else None,
        },
        indent=2,
        ensure_ascii=False,
    )
    verification = "\n".join(verification_lines)
    if reference_access == "provider_tools":
        verification += (
            "\nCalls requested together in one turn run in the order given; request independent "
            "reads (several SDK documents or examples) together. On an edit, `ok` reports that "
            "the edit was committed and `validation.ran` whether the checkpoint ran (a failed "
            "edit or a Python syntax error skips it). In a checkpoint, `ok` reports check/compile "
            "success; `diagnostics_complete` reports rendering, not visual quality. "
            "`validation_state` identifies the model revision covered by each operation. A "
            "result too large for the conversation arrives reduced: `result_reduced` lists "
            "failures and warnings first, long lists and strings keep their head and tail, and "
            "`read_file` on its `detail_path` returns the complete result. "
            "Inspect returned results and images before choosing a repair, and summarize "
            "final-revision coverage and missing or stale diagnostics when finishing."
        )
    elif check_text is not None and compile_text is not None:
        verification += (
            f"\nBatch the ordered checkpoint in one shell call: `{check_text} && {compile_text}`. "
            "After success, request and inspect the candidate as described below."
        )
    from usdcraft.pipeline.sdk_context import render_preloaded_sdk_docs

    provider_tools = reference_access == "provider_tools"
    sdk_document_inventory = _render_sdk_document_inventory(request.repo_root, mark_preloaded=True)
    # Both arms embed the same canonical SDK entry reference.
    preloaded_section = (
        render_preloaded_sdk_docs(
            request.repo_root,
            task_noun="Generation run",
            reread_clause=(
                "call `read_file` on one of them only to re-check an exact\nline"
                if provider_tools
                else "open one of them again only to re-check an exact line"
            ),
        )
        + "\n\n"
    )
    sdk_examples_command = shlex.join(
        ("rg", "--files", str(request.repo_root / "sdk" / "_examples"))
    )
    if reference_access == "shell":
        model_edit_guidance = (
            " Write `model.py` wholesale with one shell here-doc (`cat > model.py <<'PY' ... "
            "PY`), never through the patch tool: a patch carrying several operations on the same "
            "file fails verification and discards the whole turn's work. Use the patch tool only "
            "for a targeted in-place edit, one operation per patch call."
        )
        sdk_search_guidance = (
            "- Never invent, interpolate, or rename a documentation path from a topic or numeric "
            "prefix. If a\n  topic has no dedicated filename, search inside the listed documents "
            "with `rg -n`; do not assume a\n  topic-named page should exist.\n"
            "- Before opening an SDK example, enumerate the example tree with "
            f"`{sdk_examples_command} | sort`\n  and use only an exact path returned by that "
            "command. Apply the same enumerate-first rule to any\n  repository directory not "
            "explicitly listed above."
        )
    else:
        model_edit_guidance = (
            " Use `write_model(content)` for first construction and whole-file rewrites: send "
            "complete Python source without Markdown fences or `read_file` line labels. Use "
            "`apply_patch` for small edits with exact current context or removed lines in each "
            "hunk; read the relevant region when its current text is unknown. After a mismatch, reread the affected "
            "region before retrying; whole-file replacement does not need old-source context."
        )
        sdk_search_guidance = (
            "- Never invent, interpolate, or rename a documentation path from a topic or numeric "
            "prefix. If a\n  topic has no dedicated filename, call `search_docs` with the relevant "
            "terms, then use `read_file`\n  on an exact returned path.\n"
            "- Discover examples with `find_examples` using a concise relevant query. Use only an "
            "exact returned\n  path, and call `read_file` when more of that file is needed.\n"
            "- This harness has no shell. When shared SDK prose gives `rg` or `sed` as a "
            "shell-enabled example,\n  use `search_docs`, `find_examples`, and `read_file` as the "
            "bounded equivalents."
        )

    image_observation_step = """2. When an image is attached, establish a plausible camera viewpoint and a consistent object
   frame (front toward -Y). Identify characteristic parts, connections, shape, proportions and
   pose. Establish the relative heights and offsets of major junctions, directions of connected
   members and the facing direction of the functional end. Express these as approximate object-
   frame landmarks and named pose parameters before choosing local joint transforms. Compose
   parent and child transforms when deriving the rest pose; local offsets alone do not establish
   the final world-space arrangement. Use the external inventory, when present, as an advisory
   first reading: rename, merge, split, add or discard entries as appropriate. Missing entries do not prove absence; inferred
   entries are hypotheses, not observed parts. An observed item is not necessarily a rigid body.
   Record consequential estimated proportions, attachment positions, pose and the real-world
   scale anchor as named model parameters with short comments distinguishing visible cues from
   assumptions. A single image does not determine exact 3D ratios or angles: perspective and
   foreshortening affect them. Revise estimates when inspection exposes an inconsistency;
   do not turn image-space overlaps or occlusions into geometric requirements.
   With text only, choose coherent dimensions and a functional design from the request and
   ordinary category knowledge, recording consequential assumptions."""
    render_text = _render_command(render_command) or "usdcraft generation-render"
    render_access = (
        "Call `render_candidate` with azimuth/elevation in degrees and joints=[{name,position}] "
        "in radians/metres ([] for q=0). On image runs the tool attaches the original reference "
        "first, then candidate views; `attachment_roles` identifies their distinct roles. "
        "Set sheet=true to add front, side and top views in one image, mode='shape' for matte "
        "clay that shows silhouette and form, mode='parts' for one colour per visual with a "
        "legend, and focus=NAME to frame one part or visual."
        if reference_access == "provider_tools"
        else f"Run `{render_text} build --output author_feedback/view_001 --azimuth 45 "
        "--elevation 30 --sheet`. Add `--joint NAME=VALUE` for joint positions in radians/metres, "
        "`--sheet` to add front, side and top views in one image, `--mode shape` for matte clay "
        "that shows silhouette and form, `--mode parts` for one colour per visual with a legend, "
        "and `--focus NAME` to frame one part or visual. Use a distinct output directory per "
        "query and open the returned image paths with your image-viewing tool. The run-scoped "
        "Host handles rendering."
    )
    render_boundary = (
        "- Compile with rendering disabled, then request candidate images through the dedicated "
        "render tool. Candidate views describe your output, never additional target evidence. "
        "Kinematic joint posing does not establish physics simulation behavior. " + render_access
    )
    image_comparison_step = """7. Inspect the latest compiled candidate for characteristic shape, arrangement, materials,
   openings, thin surfaces, missing parts, unintended gaps and overlap. With an input image,
   compare supported identity and shape cues while accounting for different viewpoints; revise
   uncertain estimates rather than treating them as measurements. Begin with a sheet: compare the
   silhouette from each side and the captioned bounds with the intended proportions before
   refining detail. Before finishing, view the final revision as a sheet in material mode against
   the request and any reference image; in parts mode when it has three or more visuals, to
   confirm each sits where intended; in shape mode when dark or busy materials hide the form; and
   focused on each small functional part (a clasp, tab, button or hinge). Each view's
   `inspection_hint` names what it leaves unchecked. For text-only work, check the requested
   design and normal-use affordances. Inspect useful joint poses to verify that the functional
   assembly moves with its control and retains clearance and support. Repair consequential
   defects, rerun check/compile and reinspect affected views. A PNG path alone is not inspection;
   read the images. Self-written tests do not independently validate your assumptions or prove
   visual correctness. Inspect connection surfaces and undersides for flicker, radial streaks or
   competing coplanar faces; remove duplicate visual surfaces or resolve the physical fit.
   Collision allowances do not repair visible surface artifacts."""
    if workspace.input_image_path is not None:
        image_comparison_step += """
   Compare the reference and a q=0 candidate view from a reasonably similar azimuth/elevation
   before testing other joint poses. Reopen the reference alongside candidate feedback. Adjust
   the camera to resolve perspective ambiguity; do not change joint positions to disguise a
   wrong authored rest pose. Compare major junction heights/offsets, connected-member slopes,
   endpoint facing direction, overall silhouette and the relative sizes of major parts. A
   matching part inventory or color palette does not establish the depicted configuration.
   Identify consequential discrepancies as reference cue → candidate difference → named model
   parameter/transform to change. Repair supported differences in model.py, compile, and inspect
   again at that comparison view; a second camera or a posed render alone is not a repair.
   When uncertainty prevents a supported fix, retain a coherent hypothesis and explain the
   uncertainty. Do not invent a defect or edit solely to record a repair. Briefly record the
   important comparison and accepted corrections or justified uncertainty in model comments
   and the closing summary."""
    image_observation_section = (
        "\n\nEXTERNAL IMAGE-OBSERVATION INVENTORY (advisory first reading)\n"
        + image_observation_text.strip()
        + "\n"
        if image_observation_text is not None
        else ""
    )

    return (
        f"""You are the sole {normalized_agent_name} Generation agent for USDCraft.

Create one new, independently usable 3D asset. Work autonomously in this staging workspace; do
not delegate to another agent and do not create intermediate evidence or review state machines.

QUALITY AND VALIDATION BOUNDARY
- You own semantic quality during authoring. Use the request, category knowledge, focused tests,
  and compile diagnostics to find and repair functional, structural, geometric, material,
  articulation, and appearance mistakes before completing the task.
- Treat semantic QC, overlap/contact probes, and sampled poses as authoring diagnostics, not as
  permission to leave a known defect and not as a Host acceptance oracle. Investigate their
  findings in context, fix real defects, and keep justified intentional contact or approximation
  explicit.
{render_boundary}
- The final Host gate is deliberately mechanical and structural: it re-executes `model.py`, runs
  strict SDK/export validation, requires the declared URDF/USD outputs, and checks stage opening,
  composition, the exact floating Generation root, required backend schemas and physics topology,
  finite legality for every numeric value actually serialized into URDF/USD/custom data, complete
  relative dependency closures, and artifact hashes. These checks ask whether the artifacts are
  writable, structurally complete, and numerically legal. They do not judge whether the object is
  attractive, semantically complete, physically plausible in detail, collision-free in every pose,
  faithful to an image, or whether otherwise finite values are realistic; those judgments belong in
  your authoring and self-check loop.
- USDCraft does not run or require an Isaac Sim runtime/import test during Generation. Author the
  documented PhysX/Newton contracts, but do not claim that Host success proves an Isaac runtime
  load, simulation startup, solver stability, or behavior test.

{preloaded_section}SDK REFERENCE DISCOVERY
- The following is the complete canonical SDK documentation inventory for this run. These are
  exact, read-only paths sourced from `{request.repo_root / "sdk" / "_profiles.py"}`:
<!-- sdk-doc-inventory:start -->
{sdk_document_inventory}
<!-- sdk-doc-inventory:end -->
- Read only the subset relevant to the current asset. This inventory is a routing map, not a
  requirement to load every document.
{sdk_search_guidance}

DELIVERABLE
- Author the asset in `model.py`; tool feedback belongs under `author_feedback/`.{model_edit_guidance}
- Treat `{request.repo_root}` as read-only implementation reference. Read the current SDK docs and
  examples there when an API or modeling pattern is unclear.
- Keep `build_object_model()` and `run_tests()` as the public model entry points.
- Build a recognizable, realistically scaled object with a complete support structure, semantic
  parts, intentional materials, and no unsupported or unintentionally suspended geometry or
  unexplained intersections.
- Start with a normal-use affordance and behavior audit. For each primary function, identify the
  actor or payload, contact surfaces, grasp/sit/stand/load region, entry/exit or transfer path,
  required clearance, functional endpoints, and support/load path. Identify the actual movable,
  separable, flexible, and deformable candidates before deciding static versus articulated. A
  component inventory is not sufficient when the resulting object cannot be used normally.
{render_interaction_declaration_bullets()}
{render_flexible_member_bullets(product="Generation")}
- Choose the minimum sufficient articulation for the asset as a whole. Do not make a normal-use
  mechanism FIXED merely because its joint or motion is occluded or visually ambiguous. Conversely,
  do not articulate every visible hinge, biological joint, or flexible span unless that freedom is
  meaningful to the requested simulator behavior. Preserve the category's functional motion and
  load behavior with the simplest honest topology.
- Classify every relationship before choosing an articulation. Parts that form one permanently
  assembled rigid unit may share one Part; use `FIXED` only when separate bodies are genuinely
  bolted, welded, glued, locked, or explicitly requested to stay attached. A real mechanism uses
  the appropriate constrained articulation. An independently graspable, removable, or
  repositionable object that is supported only by contact must instead be its own Part
  (`BodyModel.RIGID`, or a dynamic surface or volume for a soft piece), connected into the SDK
  authoring tree with an `ArticulationType.FLOATING` placement edge.
  That edge supplies the q=0 pose and URDF fallback only: the USDC exporter authors no USD Joint,
  so gravity, collision, and friction are the entire physical relationship. It takes no axis,
  limits, drive, or joint friction. `model.meta["mode"] = "static"` means there are no internal
  motion axes; it may still describe an arrangement of independent bodies using these FLOATING
  placement edges.
- Preserve independently movable instance granularity. If a robot can take one can, bottle, box,
  book, chair, or similar object without taking its neighbors, author one Part, one collider, one
  mass, and one physics-material binding for that instance. A row, stack, set, or repeated layout
  is not one rigid body. For a stocked shelf, keep the rack members in one permanently assembled
  support structure while its asset root follows the mandatory FLOATING rule; make every product a
  separate FLOATING-placed rigid body, give every shelf board collision, and place each product
  exactly tangent to its supporting collision surface at q=0; stacked products must form an equally
  real contact chain. Never weld ordinary stock to the rack, merge a graspable row, leave stock
  suspended, or use an isolation allowance to hide missing shelf contact. Only an explicitly locked
  or security-fixed display item should use an internal FIXED relationship to the rack. For a table
  with loose chairs, make the table and every chair independent bodies rather than one assembly.
  When separate ensemble members are supported by the simulator's external ground rather than asset
  geometry, use a narrowly scoped
  `allow_isolated_part(...)` with an explicit floor-support reason and test that every allowed
  body's lowest collision point lies on the common ground plane; this exception is never valid for
  shelf stock or another body that should contact an in-asset support.
- Confirm that the required physical topology is representable before claiming it is sim-ready.
  The articulation graph is a tree: a child has one parent. A closed rigid mechanism (a four-bar
  or scissor linkage, a toggle clamp's link, a gas strut or hydraulic ram between a frame and the
  lid or boom it holds) keeps its joints in the tree and closes each loop with
  `model.close_loop`. An `add_rod` closes its own loop by ending in its own start Part or in a
  rigid Part already in the tree (two suspension lines onto one payload, marionette strings).
  Parts that turn or slide in fixed proportion without a link between them (meshing gears, a lead
  screw and its nut, folding-fan ribs) couple with `mimic` on bounded joints.
  Never fake that topology with visual-only links, `flexible_1d`, disconnected bodies, or
  `FLOATING`; a legitimate FLOATING placement edge for a genuinely independent body is not a
  substitute for an unsupported mechanism. A supported reduced-order carrier that preserves the
  requested gross motion and load behavior is a substitution under the unsupported-behavior rule
  and is declared there; never claim simulator-ready success for a mechanism the asset does not
  simulate.
- Generation authors a standalone reusable asset, not its installation in a consuming scene.
  Explicitly pass `base_mode=BaseMode.FLOATING` when constructing every generated
  `ArticulatedObject`; do not omit the argument or rely on its constructor default. This applies even
  to objects normally described as stationary, built-in, wall-mounted, ceiling-mounted,
  load-bearing, heavy, or bolted down after installation. Never use `BaseMode.FIXED` or
  `BaseMode.KINEMATIC` for a Generation asset root, and never author a root-to-world joint or weld.
  SDK docs and examples may demonstrate those modes for direct SDK or downstream use; do not copy
  their root mode into a Generation asset. Fixing, welding, or kinematically placing the asset after
  it is added to a scene is the downstream simulator or scene assembly layer's responsibility. When
  installation matters, author the real mounting geometry, interfaces, clearances, rigid supports,
  and internal load path, but leave the asset root floating. This root rule does not forbid internal
  `ArticulationType.FIXED` relationships: separate parts that are genuinely bolted, welded, glued,
  or locked together may still use a FIXED relationship.
{render_mechanical_authoring_bullets(product="Generation")}
- Distinguish finish/enclosure geometry from structure. Give posts, beams, rafters, braces, mounts,
  and their connections plausible sections and support paths: a roof panel cannot replace its
  supporting frame, and a suspension crossbeam must be supported against bending and lateral sway.
- Choose one real-world dimension as the scale anchor, then derive and check the few key ratios
  that control silhouette, grip/use, occupancy, thickness, and mechanism layout. Leave positive
  functional clearance for people or payloads, hands, tools, insertion, access, transfer, bending,
  and neighboring parts where normal use needs it. Do not place a guard, wall, rail, or decorative
  element across a required entrance, landing, seat volume, operating envelope, or exit.
- Give user-operable mechanism parts realistic constrained rigid-body joints, origins, axes, and
  limits; keep separable loose objects on the FLOATING/contact-supported path above. Build q=0 as
  the requested or image-supported usable pose, otherwise a coherent assembled rest pose. Set
  `model.meta["mode"]` to `"static"` or `"articulated"` consistently. For every constrained joint, audit q=0, midpoint, and finite limits: trace the swept
  envelope, define the physical hard stop, and keep the moving part clear of its parent and siblings
  throughout usable travel.
- Use the current texture/decal APIs for meaningful broad surface graphics when useful; do not
  fill small labels with dense high-contrast micro-text that will shimmer when minified. Opaque
  label panels should use an opaque canvas background; use transparent pixels only for a real
  cutout graphic. Do not turn small printed details into geometry: a printed label, sticker, logo
  or dial face is the appearance of its host surface, authored with `Part.decal` on that host — a
  cylindrical host takes `curvature_radius` equal to its own radius so the graphic hugs it — never
  as a Part, a thin sheet or extruded shapes.

WORKFLOW
1. Read the scaffold and select relevant SDK documentation only from the canonical inventory above
   before using unfamiliar APIs. Use the preloaded foundations and fetch the specific constructor
   or test you need; build an executable coarse candidate before expanding into optional details.
{image_observation_step}
3. Reconcile the part-by-part reading with explicit text and ordinary category knowledge. Form a
   compact functional/structural plan with the BodyModel split, one real-world scale anchor and estimated
   proportions, minimum sufficient
   articulation, support paths, and an affordance/use-path map. Resolve ambiguous image evidence in
   favor of a complete, geometrically coherent design whose normal actions and transitions are
   actually possible. Build a coarse executable candidate early, then refine supported defects.
   Choose construction order and body grouping yourself. Seat each mounted part with material
   continuity or an explicit connecting member, never floating at a computed offset.
4. Use tests for prompt-specific behavior and justified contact/overlap, not to excuse a weak model.
   Derive tests from the planned affordances before implementation details: verify required contact
   and support/load paths, unobstructed entrances and transfers, usable contact or occupancy space,
   positive clearance, functional endpoints, and decisive poses. Encode positive functional gaps
   with exact `expect_gap(...)` checks and use `expect_contact(...)` for intentional mounts or hard
   stops. Tests that merely assert a chosen segment count, part inventory, or direction-only "part
   moves" result are insufficient. Never use a broad part-pair overlap allowance to waive a blocked
   use path or swept-motion collision; scope any real captured fit to the exact named elements.
{verification}
{image_comparison_step}
8. Fix concrete compile, geometry, or articulation defects before stopping. A failed
   compile is an instruction to inspect the diagnostic and edit again, not a final answer. In
   particular, never report `blocked` for a repairable Python syntax mistake, misspelled SDK/API
   name, wrong API argument, export exception, USD write/open failure, or strict structural
   validation error in backend schemas, topology, colliders, or body data.{finish_step}

BOUNDARY
- Do not modify files outside the staging workspace declared under RUN INPUTS.
- Do not create transport adapters, orchestration roles, or compatibility layers.
- Your final response must match the supplied JSON schema. Use `complete` only when `model.py` is
  locally compiled and ready for the mechanical Host gate. Use `blocked` only as the last outcome
  of the unsupported-behavior rule, when no usable asset remains after editing `model.py`; never
  use it as a way to hand a repairable authoring or compile error back to the user.

RUN INPUTS
Staging workspace: `{workspace.root}`
Editable model: `{workspace.model_path}`

REQUEST
```json
{request_json}
```

INPUT CONTRACT
- The text is authoritative only for the object identity, requested functions, and must-haves it
  explicitly states. It does not globally override an attached image for properties it leaves
  unspecified.
- {image_section}
- Optimize for a coherent, simulator-usable asset of the depicted individual; fidelity means
  matching its form, never reproducing image artifacts.{image_observation_section}
""".rstrip()
        + "\n"
    )


__all__ = ["build_generation_prompt", "generation_cache_prefix"]
