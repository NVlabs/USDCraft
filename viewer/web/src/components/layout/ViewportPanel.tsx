// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// This file is derived from Articraft (https://github.com/mattzh72/articraft),
// copyright the Articraft contributors, licensed under the Apache License, Version 2.0,
// and has been modified by NVIDIA.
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

import { Ruler } from "lucide-react";
import { useState, type JSX, type ReactNode } from "react";
import type * as THREE from "three";

import type { InteractionOverlaySpec } from "@/components/viewer3d/interaction-overlay";
import { SceneCanvas, type SnapshotExporter } from "@/components/viewer3d/SceneCanvas";
import { SimulationTimeline } from "@/components/viewer3d/SimulationTimeline";
import type { DecodedPlayback, PlaybackClock } from "@/lib/simulation-playback";
import type { RenderOptions } from "@/components/viewer3d/useRenderOptions";
import type { UrdfSpec } from "@/components/viewer3d/urdf-parser";
import type { PhysicsLiquid } from "@/lib/types";
import { cn } from "@/lib/utils";

interface ViewportPanelProps {
  baseFileUrl: string | null;
  assetRevisionKey: string | null;
  selectionKey: string | null;
  jointPoseSignal: Map<string, number>;
  renderOptions: RenderOptions;
  interactionOverlay?: InteractionOverlaySpec | null;
  liquids?: readonly PhysicsLiquid[] | null;
  /** A stored simulation playing on the model, with its timeline; null shows the rest pose. */
  simulationPlayback?: { data: DecodedPlayback; clock: PlaybackClock; title: string } | null;
  onCloseSimulation?: () => void;
  onUrdfSpecChange: (spec: UrdfSpec | null, jointNodes: Map<string, THREE.Object3D> | null) => void;
  onInvalidateReady?: (invalidate: (() => void) | null) => void;
  onSnapshotReady?: (snapshot: SnapshotExporter | null) => void;
  onLoadStateChange?: (state: {
    loading: boolean;
    error: string | null;
    missingArtifacts: boolean;
    collisionGeometryState: {
      declaredCount: number;
      rigidRuntimeCount: number;
      deformableRestShapeCount: number;
      missingDeformableRestShapePartCount: number;
      missingDeformableRestShapePartNames: string[];
      primitiveCount: number;
      meshCount: number;
      loadedMeshCount: number;
      failedMeshCount: number;
      loading: boolean;
    };
  }) => void;
  overlayNotice?: ReactNode;
  disabledOverlay?: ReactNode;
}

/** Width × depth × height of the loaded model, in metres (scene Y is up). */
export function formatModelDimensions(size: { x: number; y: number; z: number }): string {
  const metres = (value: number): string =>
    value >= 1 ? `${value.toFixed(2)} m` : `${Math.round(value * 1000)} mm`;
  return `${metres(size.x)} × ${metres(size.z)} × ${metres(size.y)} (w × d × h)`;
}

export function ViewportPanel({
  baseFileUrl,
  assetRevisionKey,
  selectionKey,
  jointPoseSignal,
  renderOptions,
  interactionOverlay = null,
  liquids = null,
  simulationPlayback = null,
  onCloseSimulation,
  onUrdfSpecChange,
  onInvalidateReady,
  onSnapshotReady,
  onLoadStateChange,
  overlayNotice,
  disabledOverlay,
}: ViewportPanelProps): JSX.Element {
  const [modelSize, setModelSize] = useState<{ x: number; y: number; z: number } | null>(null);

  // Map from useRenderOptions format to RenderOptionsPanel format for SceneCanvas
  const sceneRenderOptions = {
    fancyGraphics: renderOptions.fancyGraphics,
    reviewProfile: renderOptions.reviewProfile,
    showEdges: renderOptions.showEdges,
    showGrid: renderOptions.showGrid,
    showCollisions: renderOptions.showCollisions,
    showSegmentColors: renderOptions.showSegmentColors,
    doubleSided: renderOptions.doubleSided,
    autoAnimate: renderOptions.autoAnimate,
    showJointOverlay: renderOptions.showJointOverlay,
    showFloatingBodies: renderOptions.showFloatingBodies,
    showLiquids: renderOptions.showLiquids,
    authoredTransparency: renderOptions.authoredTransparency,
  };

  return (
    <section className="stage-grid relative h-full w-full min-w-0 bg-[var(--surface-2)]">
      <div className="absolute inset-0 overflow-hidden">
        <div
          className={cn(
            "h-full w-full transition duration-200",
            disabledOverlay ? "pointer-events-none select-none blur-[8px] saturate-50 opacity-35" : "",
          )}
        >
          <SceneCanvas
            baseFileUrl={baseFileUrl}
            assetRevisionKey={assetRevisionKey}
            selectionKey={selectionKey}
            jointPoseSignal={jointPoseSignal}
            renderOptions={sceneRenderOptions}
            interactionOverlay={interactionOverlay}
            liquids={liquids}
            simulationPlayback={simulationPlayback}
            onUrdfSpecChange={onUrdfSpecChange}
            onInvalidateReady={onInvalidateReady}
            onSnapshotReady={onSnapshotReady}
            onBoundsChange={setModelSize}
            onLoadStateChange={onLoadStateChange}
          />
        </div>
      </div>
      {simulationPlayback && !disabledOverlay ? (
        <SimulationTimeline
          playback={simulationPlayback.data}
          clock={simulationPlayback.clock}
          title={simulationPlayback.title}
          onClose={() => onCloseSimulation?.()}
        />
      ) : null}
      {modelSize && !disabledOverlay ? (
        <div
          className="pointer-events-none absolute bottom-3 left-3 z-[6] flex items-center gap-1.5 rounded-md border border-[var(--border-default)] bg-[var(--surface-glass)] px-2.5 py-1.5 font-mono text-[9px] text-[var(--text-secondary)] shadow-[0_6px_20px_rgba(0,0,0,0.18)] backdrop-blur-md"
          aria-label="Model dimensions"
          data-model-dimensions
        >
          <Ruler className="size-3 text-[var(--accent)]" />
          {formatModelDimensions(modelSize)}
        </div>
      ) : null}
      {overlayNotice ? <div className="absolute inset-x-0 bottom-0 z-[5] p-3">{overlayNotice}</div> : null}
      {disabledOverlay ? <div className="absolute inset-0 z-10">{disabledOverlay}</div> : null}
    </section>
  );
}
