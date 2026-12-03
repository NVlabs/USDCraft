// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState, type JSX } from "react";
import { Pause, Play, Repeat, RotateCcw, X } from "lucide-react";

import { PLAYBACK_SPEEDS, type DecodedPlayback, type PlaybackClock } from "@/lib/simulation-playback";
import { formatPlaybackTime } from "@/lib/simulation-view";
import { cn } from "@/lib/utils";

export type SimulationTimelineProps = {
  playback: DecodedPlayback;
  clock: PlaybackClock;
  title: string;
  /** Leave playback and return the model to its rest pose. */
  onClose: () => void;
};

/** Transport controls for a simulation playback: play/pause, scrub, speed, loop, rest pose. */
export function SimulationTimeline({ playback, clock, title, onClose }: SimulationTimelineProps): JSX.Element {
  const [, setRevision] = useState(0);
  const rerender = () => setRevision((value) => value + 1);

  useEffect(() => clock.subscribe(() => rerender()), [clock]);

  useEffect(() => {
    let frame = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const seconds = Math.min((now - last) / 1000, 0.1);
      last = now;
      clock.advance(seconds);
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [clock]);

  const toggle = () => {
    if (!clock.playing && clock.time >= clock.duration) clock.setTime(0);
    clock.playing = !clock.playing;
    rerender();
  };
  const duration = playback.duration;
  const observations = playback.document.observations ?? {};
  const status = playback.document.status;

  return (
    <div
      className="pointer-events-auto absolute inset-x-3 bottom-12 z-[7] rounded-lg border border-[var(--border-default)] bg-[var(--surface-glass)] px-3 py-2 shadow-[0_6px_20px_rgba(0,0,0,0.18)] backdrop-blur-md"
      data-simulation-timeline
    >
      <div className="flex items-center gap-2 text-[10px] text-[var(--text-secondary)]">
        <span className="font-medium text-[var(--text-primary)]">{title}</span>
        <span className="font-mono text-[9px] text-[var(--text-tertiary)]">
          {playback.frameCount} frames · {playback.document.fps.toFixed(0)} fps
          {status && status !== "completed" ? ` · run ${status}` : ""}
          {typeof observations.runaway === "boolean" && observations.runaway ? " · runaway" : ""}
        </span>
        <button
          type="button"
          className="ml-auto rounded p-1 text-[var(--text-tertiary)] hover:bg-[var(--surface-2)] hover:text-[var(--text-primary)]"
          onClick={onClose}
          aria-label="Close simulation playback"
          title="Back to the rest pose"
        >
          <X className="size-3.5" />
        </button>
      </div>
      <div className="mt-1.5 flex items-center gap-2">
        <button
          type="button"
          onClick={toggle}
          className="grid size-7 place-items-center rounded-full bg-[var(--accent)] text-white hover:opacity-90"
          aria-label={clock.playing ? "Pause" : "Play"}
          data-simulation-toggle
        >
          {clock.playing ? <Pause className="size-3.5" /> : <Play className="size-3.5" />}
        </button>
        <button
          type="button"
          onClick={() => {
            clock.playing = false;
            clock.setTime(0);
          }}
          className="rounded p-1 text-[var(--text-tertiary)] hover:bg-[var(--surface-2)] hover:text-[var(--text-primary)]"
          aria-label="Reset to the start"
          title="Reset to the start"
        >
          <RotateCcw className="size-3.5" />
        </button>
        <input
          type="range"
          min={0}
          max={duration}
          step={duration / Math.max(playback.frameCount - 1, 1) || 0.01}
          value={clock.time}
          onChange={(event) => {
            clock.setTime(Number(event.target.value));
          }}
          className="h-1 min-w-0 flex-1 accent-[var(--accent)]"
          aria-label="Playback time"
          data-simulation-scrub
        />
        <span className="w-24 shrink-0 text-right font-mono text-[10px] tabular-nums text-[var(--text-secondary)]">
          {formatPlaybackTime(clock.time)} / {formatPlaybackTime(duration)}
        </span>
        <select
          value={clock.speed}
          onChange={(event) => {
            clock.speed = Number(event.target.value);
            rerender();
          }}
          className="h-6 rounded border border-[var(--border-default)] bg-[var(--surface-0)] px-1 text-[10px]"
          aria-label="Playback speed"
        >
          {PLAYBACK_SPEEDS.map((speed) => (
            <option key={speed} value={speed}>
              {speed}×
            </option>
          ))}
        </select>
        <button
          type="button"
          onClick={() => {
            clock.loop = !clock.loop;
            rerender();
          }}
          className={cn(
            "rounded p-1 hover:bg-[var(--surface-2)]",
            clock.loop ? "text-[var(--accent)]" : "text-[var(--text-quaternary)]",
          )}
          aria-label={clock.loop ? "Loop on" : "Loop off"}
          aria-pressed={clock.loop}
          title="Loop"
        >
          <Repeat className="size-3.5" />
        </button>
      </div>
    </div>
  );
}
