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

"""Generation's candidate feedback; shared by its Codex and Provider adapters.

These images describe compiled output, never target evidence or a promotion decision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable, Mapping
from xml.etree import ElementTree

# Inspection modes: authored materials, matte clay for shape, one flat colour per part.
MODES = ("material", "shape", "parts")
# The sheet adds front, side and top views to the requested one.
SHEET_VIEWS = (("front", 0.0, 5.0), ("side", 90.0, 5.0), ("top", 0.0, 89.0))
VIEW_SIZE = 768
SHEET_TILE = 640
CAPTION = 30


def _caption(camera: Mapping[str, Any] | None, label: str) -> str:
    text = label
    bounds = (camera or {}).get("bounds")
    if bounds:
        size = [1000 * (hi - lo) for lo, hi in zip(bounds["min"], bounds["max"])]
        text += f"  |  bounds X {size[0]:.0f} x Y {size[1]:.0f} x Z {size[2]:.0f} mm"
    return text


def _with_caption(image: Any, text: str) -> Any:
    """``image`` with a caption strip below it."""
    from PIL import Image, ImageDraw, ImageFont

    out = Image.new("RGB", (image.width, image.height + CAPTION), (32, 36, 40))
    out.paste(image.convert("RGB"), (0, 0))
    try:
        font = ImageFont.load_default(size=16)
    except TypeError:  # Pillow without sized default fonts
        font = ImageFont.load_default()
    ImageDraw.Draw(out).text((8, image.height + 6), text, fill=(235, 238, 240), font=font)
    return out


def _with_legend(image: Any, legend: Mapping[str, str]) -> Any:
    """``image`` with a swatch legend below it: one row per colour, wrapped into columns."""
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.load_default(size=15)
    except TypeError:
        font = ImageFont.load_default()
    column, row = 250, 22
    columns = max(1, image.width // column)
    rows = math.ceil(len(legend) / columns)
    out = Image.new("RGB", (image.width, image.height + rows * row + 8), (32, 36, 40))
    out.paste(image, (0, 0))
    draw = ImageDraw.Draw(out)
    for index, (name, colour) in enumerate(sorted(legend.items())):
        x = 8 + (index % columns) * column
        y = image.height + 4 + (index // columns) * row
        draw.rectangle((x, y + 3, x + 14, y + 17), fill=colour)
        draw.text((x + 20, y + 2), name, fill=(235, 238, 240), font=font)
    return out


def _inspection_hint(visual_count: int, *, mode: str, sheet: bool, focus: str | None) -> str:
    """What this view leaves unchecked, for the Author's next query."""
    hints = []
    if not sheet:
        hints.append("sheet=true compares front, side and top proportions in one image")
    if mode != "parts" and visual_count >= 3:
        hints.append(f"mode='parts' shows where each of the {visual_count} visuals sits")
    if mode == "material":
        hints.append("mode='shape' shows the form when dark or busy materials hide it")
    if focus is None and visual_count >= 3:
        hints.append("focus=NAME frames a small part (clasp, tab, button) at full size")
    return "; ".join(hints)


def inspection_summary(feedback_root: Path) -> dict[str, Any]:
    """Counts of the candidate views an Author requested, from its feedback records."""
    views = []
    for path in sorted(feedback_root.glob("*/feedback.json")):
        try:
            views.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    modes: dict[str, int] = {}
    for view in views:
        mode = str(view.get("mode", "material"))
        modes[mode] = modes.get(mode, 0) + 1
    return {
        "views": len(views),
        "modes": modes,
        "sheets": sum(1 for view in views if view.get("sheet")),
        "focused": sum(1 for view in views if view.get("focus")),
    }


def render_candidate(
    asset_dir: Path,
    *,
    out_dir: Path,
    azimuth: float = 45,
    elevation: float = 30,
    joint_positions: Mapping[str, float] | None = None,
    mode: str = "material",
    sheet: bool = False,
    focus: str | None = None,
    renderer: Callable | None = None,
) -> dict[str, Any]:
    from PIL import Image

    from usdcraft.render.browser import (
        INSPECT_PROFILES,
        RenderRequest,
        render_generated_model_views,
    )

    positions = dict(joint_positions or {})
    if not all(math.isfinite(v) for v in [azimuth, elevation, *positions.values()]):
        raise ValueError("Camera and joint positions must be finite")
    if not -90 <= elevation <= 90:
        raise ValueError("elevation must be within [-90, 90] degrees")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    if focus is not None and not str(focus).strip():
        raise ValueError("focus must name a part or visual")
    urdf = asset_dir / "model.urdf"
    robot = ElementTree.parse(urdf).getroot()
    names = {j.attrib["name"] for j in robot.findall("joint")}
    visual_count = len(robot.findall("link/visual"))
    if set(positions) - names:
        raise ValueError(f"Unknown joints: {sorted(set(positions) - names)}")
    views = (("author", float(azimuth), float(elevation)), *(SHEET_VIEWS if sheet else ()))
    result = (renderer or render_generated_model_views)(
        RenderRequest(
            asset_dir=asset_dir,
            out_dir=out_dir,
            views=views,
            size=VIEW_SIZE,
            profile=INSPECT_PROFILES[mode],
            joint_positions=positions,
            focus=focus,
        )
    )
    shots = {image["name"]: image for image in getattr(result, "images", None) or []}
    if not shots:  # a renderer reporting only paths returns them in view order
        shots = {
            name: {"path": str(path)}
            for (name, _, _), path in zip(views, result.image_paths, strict=False)
        }
    tiles = []
    for name, az, el in views:
        shot = shots.get(name)
        if shot is None:
            raise RuntimeError(f"Renderer returned no {name} view")
        path = Path(shot["path"])
        label = f"{name} az {az:.0f} el {el:.0f}" + (f" focus {focus}" if focus else "")
        tile: Image.Image = Image.open(path).convert("RGB")
        if sheet:
            tile = tile.resize((SHEET_TILE, SHEET_TILE))
        tiles.append(_with_caption(tile, _caption(shot.get("camera"), label)))
    if sheet:
        width, height = tiles[0].size
        image = Image.new("RGB", (2 * width, 2 * height))
        for index, tile in enumerate(tiles):
            image.paste(tile, ((index % 2) * width, (index // 2) * height))
    else:
        image = tiles[0]
    legend = getattr(result, "parts_legend", None) if mode == "parts" else None
    if legend:
        image = _with_legend(image, legend)
    out_dir.mkdir(parents=True, exist_ok=True)
    composed = out_dir / ("sheet.png" if sheet else "author_view.png")
    image.save(composed)
    payload = {
        "ok": True,
        "images": [str(composed.resolve())],
        "backend": result.backend,
        "fallback_reason": getattr(result, "fallback_reason", None),
        "capabilities": result.capabilities,
        "azimuth": azimuth,
        "elevation": elevation,
        "joint_positions": positions,
        "mode": mode,
        "sheet": sheet,
        "focus": focus,
        "views": [
            {
                "name": name,
                "azimuth": az,
                "elevation": el,
                "bounds_m": (shots.get(name, {}).get("camera") or {}).get("bounds"),
            }
            for name, az, el in views
        ],
        "parts_legend": legend,
        "inspection_hint": _inspection_hint(visual_count, mode=mode, sheet=sheet, focus=focus),
        "model_urdf_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(),
        "scope": "compiled visual geometry; posed kinematically, not a physics simulation",
    }
    (out_dir / "feedback.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def run_render_cli(args: argparse.Namespace) -> int:
    """Use the run's Host when launched inside Codex, or render a standalone compiled build."""
    try:
        positions = {}
        for item in args.joint:
            name, value = item.split("=", 1)
            if not name or name in positions:
                raise ValueError("Joint names must be nonempty and unique")
            positions[name] = float(value)
        render: Callable[..., dict[str, Any]] = render_candidate
        if os.environ.get("USDCRAFT_GENERATION_WORKSPACE"):
            from usdcraft.generation.render_service import request_candidate_render

            render = request_candidate_render
        result = render(
            Path(args.asset_dir).expanduser().resolve(),
            out_dir=Path(args.output).expanduser().resolve(),
            azimuth=args.azimuth,
            elevation=args.elevation,
            joint_positions=positions,
            mode=args.mode,
            sheet=args.sheet,
            focus=args.focus,
        )
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0
