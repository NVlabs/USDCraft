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

"""Optional RTX video capture inside an Isaac Lab worker process; Kit must already be running."""

# mypy: disable-error-code="import-not-found,import-untyped"
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

# Control rate of Isaac Lab manager-based environments: sim.dt 1/120 s x decimation 8.
VIDEO_FPS = 15


class VideoRecorder:
    """One fixed camera and dome light; frames are encoded to MP4 when closed.

    Create it before ``sim.reset()`` so the camera sensor initialises with the scene.
    """

    def __init__(
        self,
        path: Path,
        eye: tuple[float, float, float],
        target: tuple[float, float, float],
        *,
        width: int = 960,
        height: int = 720,
        light: bool = True,
    ) -> None:
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import Camera, CameraCfg

        self.path, self.eye, self.target = path, eye, target
        self.frames: list[np.ndarray] = []
        if light:  # a scene that brings its own lights passes light=False
            dome = sim_utils.DomeLightCfg(intensity=1500.0, color=(1.0, 1.0, 1.0))
            dome.func("/World/VideoLight", dome)
        self.camera = Camera(
            CameraCfg(
                prim_path="/World/VideoCamera",
                update_period=0.0,
                height=height,
                width=width,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.01, 20.0)),
            )
        )

    def start(self, sim: Any, warmup: int = 8) -> None:
        """Aim the camera after ``sim.reset()`` and let RTX settle before the first frame."""
        import torch

        self.camera.set_world_poses_from_view(
            torch.tensor([self.eye], device=self.camera.device),
            torch.tensor([self.target], device=self.camera.device),
        )
        for _ in range(warmup):
            sim.render()

    def capture(self, dt: float) -> None:
        """Read the frame rendered by the latest ``sim.step(render=True)`` or ``sim.render()``."""
        import torch
        import warp as wp

        self.camera.update(dt)
        rgb = self.camera.data.output["rgb"]
        rgb = rgb if isinstance(rgb, torch.Tensor) else wp.to_torch(rgb)
        self.frames.append(rgb[0, ..., :3].detach().cpu().numpy().astype(np.uint8))

    def close(self) -> dict[str, Any]:
        """Encode the captured frames; returns a report entry naming the file."""
        import imageio

        if not self.frames:
            return {"video": None, "video_frames": 0}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(self.path, self.frames, fps=VIDEO_FPS, codec="libx264", quality=8)
        return {"video": self.path.name, "video_frames": len(self.frames), "video_fps": VIDEO_FPS}


def frame_stride(dt: float) -> int:
    """Physics steps per video frame at the 15 Hz control rate."""
    return max(1, round(1 / (VIDEO_FPS * dt)))
