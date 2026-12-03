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

import { useRef, useEffect, useMemo, useState, useCallback, type JSX } from 'react';
import * as THREE from 'three';
import {
  PartLegend,
  shouldIncludePartInLegend,
  type PartLegendItem,
  type PartLegendSelection,
} from './PartLegend';
import { OverlayLegend } from './OverlayLegend';
import { useThreeScene } from './useThreeScene';
import { ROBOT_GROUP_NAME, useUrdfLoader } from './useUrdfLoader';
import { createEdgeLines } from './materials';
import { attachInteractionOverlay, type InteractionOverlaySpec } from './interaction-overlay';
import { attachJointOverlay, disposeOverlayObjects } from './joint-overlay';
import { classifyFloatingIslands } from './floating-islands';
import {
  attachFloatingBodyOverlay,
  measureFloatingGeometryExtent,
  type FloatingBodyOverlay,
} from './floating-overlay';
import {
  startFloatingPreviewMotion,
  type FloatingPreviewController,
} from './floating-preview-motion';
import type { RenderOptions } from '@/components/viewer3d/useRenderOptions';
import type { PhysicsLiquid } from '@/lib/types';
import { attachLiquidBodies } from './liquid-surface';
import { createPlaybackBinding } from './simulation-player';
import { fitCameraToBox, updateCameraClipping } from './camera-utils';
import type { DecodedPlayback, PlaybackClock } from '@/lib/simulation-playback';
import { applyThinSurfaceTransparency } from './thin-surface';
import { describeLinkVisuals, type UrdfSpec } from './urdf-parser';

const CLICK_MOVE_THRESHOLD_PX = 5;
const SEGMENTATION_PALETTE = [
  '#ff5a36',
  '#00b3ff',
  '#ffd400',
  '#16c47f',
  '#ff2f92',
  '#7c5cff',
  '#ff8a00',
  '#00c2a8',
  '#ff6b6b',
  '#145af2',
  '#c4ff0e',
  '#ff3d77',
] as const;
const SEGMENTATION_SNAPSHOT_KEY = '__usdcraftSegmentColorSnapshot__';
const STUDIO_SHADING_SNAPSHOT_KEY = '__usdcraftStudioShadingSnapshot__';
const PREVIEW_MAX_PIXEL_RATIO = 1.25;
const DEFAULT_MAX_PIXEL_RATIO = 2;

type MaterialWithColor = THREE.Material & {
  color?: THREE.Color;
  emissive?: THREE.Color;
  map?: THREE.Texture | null;
  emissiveMap?: THREE.Texture | null;
  metalness?: number;
  roughness?: number;
  transmission?: number;
  clearcoat?: number;
  envMapIntensity?: number;
  depthWrite?: boolean;
  colorWrite?: boolean;
};

type SegmentMaterialSnapshot = {
  color?: THREE.Color;
  emissive?: THREE.Color;
  map?: THREE.Texture | null;
  emissiveMap?: THREE.Texture | null;
  metalness?: number;
  roughness?: number;
  transparent: boolean;
  opacity: number;
  depthWrite?: boolean;
  colorWrite?: boolean;
};

type StudioMaterialSnapshot = {
  roughness?: number;
  clearcoat?: number;
  envMapIntensity?: number;
  onBeforeCompile: THREE.Material['onBeforeCompile'];
  customProgramCacheKey: THREE.Material['customProgramCacheKey'];
};

type SegmentEmphasis = 'default' | 'selected' | 'dimmed';

type ActiveFloatingPreview = {
  islandId: string;
  controller: FloatingPreviewController;
};

function segmentColorForIndex(index: number): THREE.Color {
  const base = new THREE.Color(SEGMENTATION_PALETTE[index % SEGMENTATION_PALETTE.length]);
  const hueOffset = Math.floor(index / SEGMENTATION_PALETTE.length) * 0.07;
  return base.offsetHSL(hueOffset, 0.06, 0);
}

function storeSegmentMaterialSnapshot(material: MaterialWithColor): void {
  if (material.userData[SEGMENTATION_SNAPSHOT_KEY]) {
    return;
  }

  material.userData[SEGMENTATION_SNAPSHOT_KEY] = {
    color: material.color?.clone(),
    emissive: material.emissive?.clone(),
    map: material.map ?? null,
    emissiveMap: material.emissiveMap ?? null,
    metalness: material.metalness,
    roughness: material.roughness,
    transparent: material.transparent,
    opacity: material.opacity,
    depthWrite: material.depthWrite,
    colorWrite: material.colorWrite,
  } satisfies SegmentMaterialSnapshot;
}

function applySegmentColor(material: MaterialWithColor, color: THREE.Color, emphasis: SegmentEmphasis): void {
  storeSegmentMaterialSnapshot(material);
  const snapshot = material.userData[SEGMENTATION_SNAPSHOT_KEY] as SegmentMaterialSnapshot | undefined;
  if (!snapshot) {
    return;
  }

  if (material.color && snapshot.color) {
    material.color.copy(snapshot.color);
  }
  if (material.emissive) {
    if (snapshot.emissive) {
      material.emissive.copy(snapshot.emissive);
    } else {
      material.emissive.setRGB(0, 0, 0);
    }
  }
  if ('map' in material) {
    material.map = snapshot.map ?? null;
  }
  if ('emissiveMap' in material) {
    material.emissiveMap = snapshot.emissiveMap ?? null;
  }
  if ('metalness' in material && typeof snapshot.metalness === 'number') {
    material.metalness = snapshot.metalness;
  }
  if ('roughness' in material && typeof snapshot.roughness === 'number') {
    material.roughness = snapshot.roughness;
  }
  material.transparent = snapshot.transparent;
  material.opacity = snapshot.opacity;
  if ('depthWrite' in material && typeof snapshot.depthWrite === 'boolean') {
    material.depthWrite = snapshot.depthWrite;
  }
  if ('colorWrite' in material && typeof snapshot.colorWrite === 'boolean') {
    material.colorWrite = snapshot.colorWrite;
  }

  const tint = color.clone();

  if (emphasis === 'dimmed') {
    tint.lerp(new THREE.Color('#d8d8d8'), 0.72);
  }

  if (material.color) {
    material.color.copy(tint);
  }
  if (material.emissive) {
    if (emphasis === 'selected') {
      material.emissive.setRGB(0.09, 0.09, 0.09);
    } else if (emphasis === 'dimmed') {
      material.emissive.setRGB(0.018, 0.018, 0.018);
    } else {
      material.emissive.setRGB(0.06, 0.06, 0.06);
    }
  }
  if ('map' in material) {
    material.map = null;
  }
  if ('emissiveMap' in material) {
    material.emissiveMap = null;
  }
  if ('metalness' in material && typeof material.metalness === 'number') {
    material.metalness = emphasis === 'dimmed' ? 0.02 : 0.14;
  }
  if ('roughness' in material && typeof material.roughness === 'number') {
    material.roughness = emphasis === 'dimmed' ? 0.9 : 0.72;
  }
  material.transparent = emphasis === 'dimmed';
  material.opacity = emphasis === 'dimmed' ? 0.1 : 1;
  if ('depthWrite' in material) {
    material.depthWrite = emphasis !== 'dimmed';
  }
  if ('colorWrite' in material) {
    material.colorWrite = true;
  }
  material.needsUpdate = true;
}

function injectStudioShading(shader: THREE.WebGLProgramParametersWithUniforms): void {
  shader.vertexShader = shader.vertexShader
    .replace(
      '#include <common>',
      `
#include <common>
varying vec3 vUSDCraftWorldPosition;
varying vec3 vUSDCraftWorldNormal;
      `.trim(),
    )
    .replace(
      '#include <beginnormal_vertex>',
      `
#include <beginnormal_vertex>
vUSDCraftWorldNormal = normalize(mat3(modelMatrix) * objectNormal);
      `.trim(),
    )
    .replace(
      '#include <worldpos_vertex>',
      `
#include <worldpos_vertex>
vUSDCraftWorldPosition = worldPosition.xyz;
      `.trim(),
    );

  shader.fragmentShader = shader.fragmentShader
    .replace(
      '#include <common>',
      `
#include <common>
varying vec3 vUSDCraftWorldPosition;
varying vec3 vUSDCraftWorldNormal;
      `.trim(),
    )
    .replace(
      '#include <dithering_fragment>',
      `
vec3 usdcraftNormal = normalize(vUSDCraftWorldNormal);
vec3 usdcraftViewDir = normalize(cameraPosition - vUSDCraftWorldPosition);
float usdcraftKey = max(dot(usdcraftNormal, normalize(vec3(-0.38, 0.78, 0.50))), 0.0);
float usdcraftFill = max(dot(usdcraftNormal, normalize(vec3(0.68, 0.30, -0.44))), 0.0);
float usdcraftUnderside = 1.0 - smoothstep(-0.12, 0.42, usdcraftNormal.y);
float usdcraftRim = pow(1.0 - max(dot(usdcraftNormal, usdcraftViewDir), 0.0), 2.4);
float usdcraftForm = 0.82 + usdcraftKey * 0.16 + usdcraftFill * 0.035 + usdcraftRim * 0.075 - usdcraftUnderside * 0.075;
gl_FragColor.rgb *= clamp(usdcraftForm, 0.66, 1.08);
gl_FragColor.rgb += vec3(0.015) * usdcraftRim;
#include <dithering_fragment>
      `.trim(),
    );
}

function applyStudioShading(material: MaterialWithColor): void {
  if (material.userData[STUDIO_SHADING_SNAPSHOT_KEY]) {
    return;
  }

  if (material.transparent || material.opacity < 0.999 || (material.transmission ?? 0) > 0.01) {
    return;
  }

  material.userData[STUDIO_SHADING_SNAPSHOT_KEY] = {
    roughness: material.roughness,
    clearcoat: material.clearcoat,
    envMapIntensity: material.envMapIntensity,
    onBeforeCompile: material.onBeforeCompile,
    customProgramCacheKey: material.customProgramCacheKey,
  } satisfies StudioMaterialSnapshot;

  const snapshot = material.userData[STUDIO_SHADING_SNAPSHOT_KEY] as StudioMaterialSnapshot;
  if (typeof material.roughness === 'number') {
    material.roughness = Math.max(material.roughness, 0.56);
  }
  if (typeof material.clearcoat === 'number') {
    material.clearcoat = Math.min(material.clearcoat, 0.1);
  }
  if (typeof material.envMapIntensity === 'number') {
    material.envMapIntensity = Math.min(material.envMapIntensity, 0.62);
  }

  material.onBeforeCompile = (shader, renderer) => {
    snapshot.onBeforeCompile.call(material, shader, renderer);
    injectStudioShading(shader);
  };
  material.customProgramCacheKey = () => {
    const previousKey = snapshot.customProgramCacheKey.call(material);
    return `${previousKey}:usdcraft-studio-shading`;
  };
  material.needsUpdate = true;
}

function restoreStudioShading(material: MaterialWithColor): void {
  const snapshot = material.userData[STUDIO_SHADING_SNAPSHOT_KEY] as StudioMaterialSnapshot | undefined;
  if (!snapshot) {
    return;
  }

  if (typeof snapshot.roughness === 'number') {
    material.roughness = snapshot.roughness;
  }
  if (typeof snapshot.clearcoat === 'number') {
    material.clearcoat = snapshot.clearcoat;
  }
  if (typeof snapshot.envMapIntensity === 'number') {
    material.envMapIntensity = snapshot.envMapIntensity;
  }
  material.onBeforeCompile = snapshot.onBeforeCompile;
  material.customProgramCacheKey = snapshot.customProgramCacheKey;
  material.needsUpdate = true;
  delete material.userData[STUDIO_SHADING_SNAPSHOT_KEY];
}

function restoreSegmentMaterial(material: MaterialWithColor): void {
  const snapshot = material.userData[SEGMENTATION_SNAPSHOT_KEY] as SegmentMaterialSnapshot | undefined;
  if (!snapshot) {
    return;
  }

  if (material.color && snapshot.color) {
    material.color.copy(snapshot.color);
  }
  if (material.emissive) {
    if (snapshot.emissive) {
      material.emissive.copy(snapshot.emissive);
    } else {
      material.emissive.setRGB(0, 0, 0);
    }
  }
  if ('map' in material) {
    material.map = snapshot.map ?? null;
  }
  if ('emissiveMap' in material) {
    material.emissiveMap = snapshot.emissiveMap ?? null;
  }
  if ('metalness' in material && typeof snapshot.metalness === 'number') {
    material.metalness = snapshot.metalness;
  }
  if ('roughness' in material && typeof snapshot.roughness === 'number') {
    material.roughness = snapshot.roughness;
  }
  material.transparent = snapshot.transparent;
  material.opacity = snapshot.opacity;
  if ('depthWrite' in material && typeof snapshot.depthWrite === 'boolean') {
    material.depthWrite = snapshot.depthWrite;
  }
  if ('colorWrite' in material && typeof snapshot.colorWrite === 'boolean') {
    material.colorWrite = snapshot.colorWrite;
  }
  material.needsUpdate = true;
  delete material.userData[SEGMENTATION_SNAPSHOT_KEY];
}

function withMeshMaterials(
  mesh: THREE.Mesh,
  visit: (material: MaterialWithColor) => void,
): void {
  const materials = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
  for (const material of materials) {
    if (material) {
      visit(material as MaterialWithColor);
    }
  }
}

function findLinkName(object: THREE.Object3D | null): string | null {
  let current = object;

  while (current) {
    if (current.name.startsWith('link:')) {
      return current.name.slice(5);
    }
    current = current.parent;
  }

  return null;
}

function findVisualKey(object: THREE.Object3D | null): string | null {
  let current = object;

  while (current) {
    const visualKey = current.userData.usdcraftVisualKey;
    if (typeof visualKey === 'string' && visualKey.length > 0) {
      return visualKey;
    }
    current = current.parent;
  }

  return null;
}

function objectMatchesPartSelection(
  object: THREE.Object3D | null,
  selection: PartLegendSelection | null,
): boolean {
  if (!selection) {
    return true;
  }

  const linkName = findLinkName(object);
  if (linkName !== selection.partName) {
    return false;
  }

  if (selection.subpartKey == null) {
    return true;
  }

  return findVisualKey(object) === selection.subpartKey;
}

function forEachOwnLinkVisualMesh(
  linkGroup: THREE.Object3D,
  visit: (mesh: THREE.Mesh) => void,
): void {
  const stack = [...linkGroup.children];

  while (stack.length > 0) {
    const current = stack.pop();
    if (!current) {
      continue;
    }

    if (current.name.startsWith('link:')) {
      continue;
    }

    if (current instanceof THREE.Mesh && current.userData.usdcraftVisual === true) {
      visit(current);
    }

    for (let index = current.children.length - 1; index >= 0; index -= 1) {
      stack.push(current.children[index]);
    }
  }
}

export interface SceneCanvasProps {
  baseFileUrl: string | null;
  assetRevisionKey: string | null;
  selectionKey: string | null;
  jointPoseSignal: Map<string, number>;
  renderOptions: RenderOptions;
  /** The selected training-ready interaction drawn on its link; null hides it. */
  interactionOverlay?: InteractionOverlaySpec | null;
  /** Declared liquids meshed from their rest particles and hung on their container links. */
  liquids?: readonly PhysicsLiquid[] | null;
  /** A stored simulation played on the model; null shows the rest pose. */
  simulationPlayback?: { data: DecodedPlayback; clock: PlaybackClock } | null;
  onUrdfSpecChange?: (spec: UrdfSpec | null, jointNodes: Map<string, THREE.Object3D> | null) => void;
  onInvalidateReady?: (invalidate: (() => void) | null) => void;
  onSnapshotReady?: (snapshot: SnapshotExporter | null) => void;
  /** Axis-aligned size of the loaded model in scene metres (x, y up, z); null when nothing is loaded. */
  onBoundsChange?: (size: { x: number; y: number; z: number } | null) => void;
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
}

export type SnapshotExporter = () => Promise<void>;

function isMissingArtifactsError(error: string | null): boolean {
  if (!error) {
    return false;
  }
  return /404|not found|file not found/i.test(error);
}

function makeSnapshotFileName(selectionKey: string | null): string {
  const baseName = selectionKey?.replace(/[^a-z0-9_-]+/gi, "-").replace(/^-+|-+$/g, "") || "object";
  const timestamp = new Date().toISOString().replace(/[:.]/g, "-");
  return `usdcraft-${baseName}-${timestamp}.png`;
}

function canvasToBlob(canvas: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (!blob) {
        reject(new Error("Snapshot export produced an empty image."));
        return;
      }
      resolve(blob);
    }, "image/png");
  });
}

function downloadBlob(blob: Blob, fileName: string): void {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = fileName;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function setVisibleTemporarily(objects: Array<THREE.Object3D | null | undefined>, visible: boolean): () => void {
  const previousVisibility = new Map<THREE.Object3D, boolean>();

  for (const object of objects) {
    if (!object || previousVisibility.has(object)) {
      continue;
    }
    previousVisibility.set(object, object.visible);
    object.visible = visible;
  }

  return () => {
    for (const [object, wasVisible] of previousVisibility) {
      object.visible = wasVisible;
    }
  };
}

export function SceneCanvas({
  baseFileUrl,
  assetRevisionKey,
  selectionKey,
  jointPoseSignal,
  renderOptions,
  interactionOverlay = null,
  liquids = null,
  simulationPlayback = null,
  onUrdfSpecChange,
  onInvalidateReady,
  onSnapshotReady,
  onBoundsChange,
  onLoadStateChange,
}: SceneCanvasProps): JSX.Element {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const edgeLinesRef = useRef<THREE.LineSegments[]>([]);
  const jointOverlayRef = useRef<THREE.Object3D[]>([]);
  const interactionOverlayRef = useRef<THREE.Object3D[]>([]);
  const liquidMeshesRef = useRef<THREE.Mesh[]>([]);
  const floatingOverlayRef = useRef<FloatingBodyOverlay | null>(null);
  const floatingPreviewRef = useRef<ActiveFloatingPreview | null>(null);
  const partHighlightRef = useRef<THREE.LineSegments[]>([]);
  const shadowPlaneRef = useRef<THREE.Mesh<THREE.PlaneGeometry, THREE.ShadowMaterial> | null>(null);
  const pointerDownRef = useRef<{ x: number; y: number; pointerId: number } | null>(null);
  const [selectedPartSelection, setSelectedPartSelection] = useState<PartLegendSelection | null>(null);
  const [overlayLegendDismissed, setOverlayLegendDismissed] = useState(false);

  const { scene, camera, renderer, controls, gridGroup, axisGroup, invalidate, sceneReady } = useThreeScene(
    containerRef,
    {
      maxPixelRatio: renderOptions.autoAnimate ? PREVIEW_MAX_PIXEL_RATIO : DEFAULT_MAX_PIXEL_RATIO,
      // Scalar and floating preview producers invalidate explicitly on each pose.
      // Keeping the renderer demand-driven avoids an idle 60 FPS loop after a
      // one-shot floating gesture completes.
      continuousRender: false,
      fancyGraphics: renderOptions.fancyGraphics,
    },
  );
  const {
    urdfSpec,
    jointNodes,
    jointFrames,
    floatingNodes,
    loading,
    error,
    collisionGeometryState,
  } = useUrdfLoader(
    baseFileUrl,
    assetRevisionKey,
    jointPoseSignal,
    renderOptions.showCollisions,
    scene,
    camera,
    controls,
    gridGroup,
    axisGroup,
    invalidate,
  );

  const floatingClassification = useMemo(
    () => (urdfSpec ? classifyFloatingIslands(urdfSpec) : null),
    [urdfSpec],
  );
  const selectedFloatingIslandId = selectedPartSelection && floatingClassification
    ? floatingClassification.membershipByPartName.get(selectedPartSelection.partName)?.islandId
      ?? null
    : null;

  const partLegendItems = useMemo<PartLegendItem[]>(
    () => (
      urdfSpec
        ? urdfSpec.links
            .map((link, index) => ({
              name: link.name,
              color: `#${segmentColorForIndex(index).getHexString()}`,
              bodyModel: link.bodyModel ?? 'rigid',
              bodyRealization: link.bodyRealization ?? 'native',
              floatingMembership: floatingClassification?.membershipByPartName.get(link.name) ?? null,
              visualCount: link.visuals.length,
              subparts: describeLinkVisuals(link).map((subpart) => ({
                key: subpart.key,
                name: subpart.label,
                color: `#${segmentColorForIndex(index).getHexString()}`,
              })),
            }))
            .filter((item) => shouldIncludePartInLegend(
              item.visualCount,
              item.floatingMembership,
            ))
            .map(({ name, color, subparts, bodyModel, bodyRealization, floatingMembership }) => ({
              name,
              color,
              subparts,
              bodyModel,
              bodyRealization,
              floatingMembership: floatingMembership
                ? {
                    role: floatingMembership.role,
                    rootPartName: floatingMembership.rootPartName,
                  }
                : null,
            }))
        : []
    ),
    [floatingClassification, urdfSpec],
  );
  const shouldShowPartLegend =
    Boolean(selectionKey) &&
    (
      renderOptions.showFloatingBodies
      || (renderOptions.showSegmentColors && !renderOptions.showCollisions)
    ) &&
    partLegendItems.length > 0 &&
    !loading &&
    !error;

  const handleSnapshot = useCallback(async (): Promise<void> => {
    if (!sceneReady || !scene || !camera || !renderer || loading || error || !selectionKey) {
      throw new Error("Snapshot export is unavailable until the model is loaded.");
    }

    const pausedFloatingPreview = floatingPreviewRef.current?.controller ?? null;
    const previousBackground = scene.background;
    const previousClearColor = renderer.getClearColor(new THREE.Color()).clone();
    const previousClearAlpha = renderer.getClearAlpha();
    const restoreVisibility = setVisibleTemporarily(
      [
        gridGroup,
        axisGroup,
        shadowPlaneRef.current,
        ...jointOverlayRef.current,
        ...interactionOverlayRef.current,
        ...(floatingOverlayRef.current?.objects ?? []),
        ...partHighlightRef.current,
        ...edgeLinesRef.current,
      ],
      false,
    );
    pausedFloatingPreview?.pause();

    try {
      scene.background = new THREE.Color(0xffffff);
      renderer.setClearColor(0xffffff, 1);
      controls?.update();
      renderer.render(scene, camera);

      const blob = await canvasToBlob(renderer.domElement);
      downloadBlob(blob, makeSnapshotFileName(selectionKey));
    } finally {
      restoreVisibility();
      scene.background = previousBackground;
      renderer.setClearColor(previousClearColor, previousClearAlpha);
      renderer.render(scene, camera);
      pausedFloatingPreview?.resume();
      invalidate();
    }
  }, [
    axisGroup,
    camera,
    controls,
    error,
    gridGroup,
    invalidate,
    loading,
    renderer,
    scene,
    sceneReady,
    selectionKey,
  ]);

  useEffect(() => {
    onUrdfSpecChange?.(urdfSpec, jointNodes);
  }, [urdfSpec, jointNodes, onUrdfSpecChange]);

  useEffect(() => {
    if (!onBoundsChange) return;
    const robot = scene && urdfSpec ? scene.getObjectByName(ROBOT_GROUP_NAME) : null;
    if (!robot) {
      onBoundsChange(null);
      return;
    }
    const bounds = new THREE.Box3().setFromObject(robot);
    if (bounds.isEmpty()) {
      onBoundsChange(null);
      return;
    }
    const size = bounds.getSize(new THREE.Vector3());
    onBoundsChange({ x: size.x, y: size.y, z: size.z });
  }, [onBoundsChange, scene, urdfSpec]);

  useEffect(() => {
    onInvalidateReady?.(sceneReady ? invalidate : null);

    return () => {
      onInvalidateReady?.(null);
    };
  }, [invalidate, onInvalidateReady, sceneReady]);

  useEffect(() => {
    onSnapshotReady?.(sceneReady && !loading && !error && selectionKey ? handleSnapshot : null);

    return () => {
      onSnapshotReady?.(null);
    };
  }, [error, handleSnapshot, loading, onSnapshotReady, sceneReady, selectionKey]);

  useEffect(() => {
    onLoadStateChange?.({
      loading,
      error,
      missingArtifacts: isMissingArtifactsError(error),
      collisionGeometryState,
    });
  }, [collisionGeometryState, error, loading, onLoadStateChange]);

  useEffect(() => {
    const activePreview = floatingPreviewRef.current;
    activePreview?.controller.cancel();
    if (floatingPreviewRef.current === activePreview) {
      floatingPreviewRef.current = null;
    }
    setSelectedPartSelection(null);
    setOverlayLegendDismissed(false);
  }, [selectionKey]);

  useEffect(() => {
    setOverlayLegendDismissed(false);
  }, [renderOptions.showFloatingBodies, renderOptions.showJointOverlay]);

  useEffect(() => {
    if (!selectedPartSelection) {
      return;
    }

    const selectedPart = partLegendItems.find((item) => item.name === selectedPartSelection.partName);
    if (!selectedPart) {
      setSelectedPartSelection(null);
      return;
    }

    if (
      selectedPartSelection.subpartKey != null
      && !selectedPart.subparts.some((subpart) => subpart.key === selectedPartSelection.subpartKey)
    ) {
      setSelectedPartSelection({
        partName: selectedPart.name,
        subpartKey: null,
      });
    }
  }, [partLegendItems, selectedPartSelection]);

  useEffect(() => {
    if (
      renderOptions.showFloatingBodies
      || (renderOptions.showSegmentColors && !renderOptions.showCollisions)
    ) {
      return;
    }

    setSelectedPartSelection(null);
  }, [
    renderOptions.showCollisions,
    renderOptions.showFloatingBodies,
    renderOptions.showSegmentColors,
  ]);

  // Show/hide the ground reference: grid and world axes together.
  useEffect(() => {
    if (gridGroup) {
      gridGroup.visible = renderOptions.showGrid;
    }
    if (axisGroup) {
      axisGroup.visible = renderOptions.showGrid;
    }
    invalidate();
  }, [gridGroup, axisGroup, invalidate, renderOptions.showGrid]);

  useEffect(() => {
    if (!scene) {
      return;
    }

    const previousPlane = shadowPlaneRef.current;
    if (previousPlane) {
      previousPlane.parent?.remove(previousPlane);
      previousPlane.geometry.dispose();
      previousPlane.material.dispose();
      shadowPlaneRef.current = null;
    }

    if (!renderOptions.fancyGraphics || !urdfSpec) {
      return;
    }

    const robot = scene.getObjectByName(ROBOT_GROUP_NAME);
    if (!robot) {
      return;
    }

    const bounds = new THREE.Box3().setFromObject(robot);
    if (bounds.isEmpty()) {
      return;
    }

    const size = bounds.getSize(new THREE.Vector3());
    const planeSize = Math.max(size.x, size.z, 1) * 2.6;
    const geometry = new THREE.PlaneGeometry(planeSize, planeSize);
    const material = new THREE.ShadowMaterial({
      color: 0x111827,
      opacity: 0.12,
      transparent: true,
      depthWrite: false,
    });
    const plane = new THREE.Mesh(geometry, material);
    plane.name = '__usdcraft_shadow_catcher__';
    plane.rotation.x = -Math.PI / 2;
    plane.position.y = -0.001;
    plane.receiveShadow = true;
    plane.renderOrder = -10;
    scene.add(plane);
    shadowPlaneRef.current = plane;

    return () => {
      plane.parent?.remove(plane);
      plane.geometry.dispose();
      plane.material.dispose();
      if (shadowPlaneRef.current === plane) {
        shadowPlaneRef.current = null;
      }
    };
  }, [renderOptions.fancyGraphics, scene, urdfSpec]);

  // Show edges
  useEffect(() => {
    if (!scene) return;

    for (const line of edgeLinesRef.current) {
      line.parent?.remove(line);
      line.geometry.dispose();
      (line.material as THREE.Material).dispose();
    }
    edgeLinesRef.current = [];

    if (
      !renderOptions.showEdges ||
      renderOptions.fancyGraphics ||
      renderOptions.showCollisions
    ) return;

    const robot = scene.getObjectByName(ROBOT_GROUP_NAME);
    if (!robot) return;

    const newLines: THREE.LineSegments[] = [];
    robot.traverse((obj) => {
      if (obj instanceof THREE.Mesh && obj.geometry && obj.userData.usdcraftVisual === true && obj.visible) {
        const edges = createEdgeLines(obj.geometry);
        obj.add(edges);
        newLines.push(edges);
      }
    });
    edgeLinesRef.current = newLines;
  }, [
    scene,
    renderOptions.fancyGraphics,
    renderOptions.showEdges,
    renderOptions.showCollisions,
    urdfSpec,
  ]);

  useEffect(() => {
    if (!scene || !urdfSpec) {
      return;
    }

    const robot = scene.getObjectByName(ROBOT_GROUP_NAME);
    if (!robot) {
      return;
    }

    const shouldApplyStudioShading =
      renderOptions.fancyGraphics &&
      !renderOptions.reviewProfile &&
      !renderOptions.showCollisions &&
      !renderOptions.showSegmentColors;

    robot.traverse((obj) => {
      if (!(obj instanceof THREE.Mesh) || obj.userData.usdcraftVisual !== true) {
        return;
      }

      withMeshMaterials(obj, (material) => {
        if (shouldApplyStudioShading) {
          applyStudioShading(material);
        } else {
          restoreStudioShading(material);
        }
      });
    });

    return () => {
      robot.traverse((obj) => {
        if (!(obj instanceof THREE.Mesh) || obj.userData.usdcraftVisual !== true) {
          return;
        }

        withMeshMaterials(obj, (material) => {
          restoreStudioShading(material);
        });
      });
    };
  }, [
    scene,
    renderOptions.fancyGraphics,
    renderOptions.reviewProfile,
    renderOptions.showCollisions,
    renderOptions.showSegmentColors,
    urdfSpec,
  ]);

  // Sheer films and nets: the readability floor, or the exact authored opacity.
  useEffect(() => {
    if (!scene || !urdfSpec) return;
    const robot = scene.getObjectByName(ROBOT_GROUP_NAME);
    if (!robot) return;
    applyThinSurfaceTransparency(robot, renderOptions.authoredTransparency);
    invalidate();
  }, [scene, renderOptions.authoredTransparency, urdfSpec, invalidate]);

  // Double-sided materials
  useEffect(() => {
    if (!scene) return;
    const robot = scene.getObjectByName(ROBOT_GROUP_NAME);
    if (!robot) return;

    robot.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        const mat = obj.material;
        const side = obj.userData.usdcraftCollision === true
          || obj.userData.usdcraftThinSurface === true
          || renderOptions.doubleSided
          ? THREE.DoubleSide
          : THREE.FrontSide;
        if (Array.isArray(mat)) {
          for (const m of mat) {
            m.side = side;
            m.needsUpdate = true;
          }
        } else if (mat) {
          mat.side = side;
          mat.needsUpdate = true;
        }
      }
    });
  }, [scene, renderOptions.doubleSided, urdfSpec]);

  // Show collisions
  useEffect(() => {
    if (!scene) return;
    const robot = scene.getObjectByName(ROBOT_GROUP_NAME);
    if (!robot) return;

    robot.traverse((obj) => {
      if (obj.userData.usdcraftVisual === true) {
        obj.visible = !renderOptions.showCollisions;
      }
      if (obj.userData.usdcraftCollision === true) {
        obj.visible = renderOptions.showCollisions;
      }
    });
  }, [scene, renderOptions.showCollisions, urdfSpec]);

  useEffect(() => {
    if (!scene || !urdfSpec) {
      return;
    }

    const robot = scene.getObjectByName(ROBOT_GROUP_NAME);
    if (!robot) {
      return;
    }

    for (const [index, link] of urdfSpec.links.entries()) {
      const linkGroup = robot.getObjectByName(`link:${link.name}`);
      if (!linkGroup) {
        continue;
      }

      const linkColor = segmentColorForIndex(index);
      forEachOwnLinkVisualMesh(linkGroup, (obj) => {
        const emphasis: SegmentEmphasis =
          selectedPartSelection == null
            ? 'default'
            : objectMatchesPartSelection(obj, selectedPartSelection)
              ? 'selected'
              : 'dimmed';

        withMeshMaterials(obj, (material) => {
          if (renderOptions.showSegmentColors) {
            applySegmentColor(material, linkColor, emphasis);
          } else {
            restoreSegmentMaterial(material);
          }
        });
      });
    }

    return () => {
      for (const link of urdfSpec.links) {
        const linkGroup = robot.getObjectByName(`link:${link.name}`);
        if (!linkGroup) {
          continue;
        }

        forEachOwnLinkVisualMesh(linkGroup, (obj) => {
          withMeshMaterials(obj, (material) => {
            restoreSegmentMaterial(material);
          });
        });
      }
    };
  }, [scene, renderOptions.showSegmentColors, selectedPartSelection, urdfSpec]);

  useEffect(() => {
    for (const highlight of partHighlightRef.current) {
      highlight.parent?.remove(highlight);
      highlight.geometry.dispose();
      (highlight.material as THREE.Material).dispose();
    }
    partHighlightRef.current = [];

    if (!scene || !selectedPartSelection || !shouldShowPartLegend) {
      return;
    }

    const robot = scene.getObjectByName(ROBOT_GROUP_NAME);
    const linkGroup = robot?.getObjectByName(`link:${selectedPartSelection.partName}`);
    if (!linkGroup) {
      return;
    }

    const nextHighlights: THREE.LineSegments[] = [];
    forEachOwnLinkVisualMesh(linkGroup, (obj) => {
      if (!obj.visible || !objectMatchesPartSelection(obj, selectedPartSelection)) {
        return;
      }

      const highlight = createEdgeLines(obj.geometry, 0xffffff);
      const material = highlight.material as THREE.LineBasicMaterial;
      material.opacity = 0.72;
      highlight.renderOrder = 20;
      obj.add(highlight);
      nextHighlights.push(highlight);
    });

    partHighlightRef.current = nextHighlights;

    return () => {
      for (const highlight of nextHighlights) {
        highlight.parent?.remove(highlight);
        highlight.geometry.dispose();
        (highlight.material as THREE.Material).dispose();
      }
      if (partHighlightRef.current === nextHighlights) {
        partHighlightRef.current = [];
      }
    };
  }, [scene, selectedPartSelection, shouldShowPartLegend, urdfSpec]);

  useEffect(() => {
    if (!scene || !camera || !renderer || !shouldShowPartLegend) {
      return;
    }

    const robot = scene.getObjectByName(ROBOT_GROUP_NAME);
    if (!robot) {
      return;
    }

    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();

    const handlePointerDown = (event: PointerEvent): void => {
      pointerDownRef.current = {
        x: event.clientX,
        y: event.clientY,
        pointerId: event.pointerId,
      };
    };

    const clearPointerDown = (): void => {
      pointerDownRef.current = null;
    };

    const handlePointerUp = (event: PointerEvent): void => {
      const start = pointerDownRef.current;
      pointerDownRef.current = null;

      if (!start || start.pointerId !== event.pointerId) {
        return;
      }

      const movement = Math.hypot(event.clientX - start.x, event.clientY - start.y);
      if (movement > CLICK_MOVE_THRESHOLD_PX) {
        return;
      }

      const bounds = renderer.domElement.getBoundingClientRect();
      if (bounds.width <= 0 || bounds.height <= 0) {
        return;
      }

      pointer.x = ((event.clientX - bounds.left) / bounds.width) * 2 - 1;
      pointer.y = -((event.clientY - bounds.top) / bounds.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);

      const intersections = raycaster.intersectObject(robot, true);
      const hit = intersections.find(
        ({ object }) => (
          object instanceof THREE.Mesh
          && object.visible
          && (
            object.userData.usdcraftVisual === true
            || (
              renderOptions.showFloatingBodies
              && object.userData.usdcraftCollision === true
            )
          )
        ),
      );
      const linkName = hit ? findLinkName(hit.object) : null;
      if (!linkName) {
        return;
      }

      setSelectedPartSelection((current) => (
        current?.partName === linkName && current.subpartKey == null
          ? null
          : { partName: linkName, subpartKey: null }
      ));
    };

    renderer.domElement.addEventListener('pointerdown', handlePointerDown);
    renderer.domElement.addEventListener('pointerup', handlePointerUp);
    renderer.domElement.addEventListener('pointercancel', clearPointerDown);
    renderer.domElement.addEventListener('pointerleave', clearPointerDown);
    return () => {
      renderer.domElement.removeEventListener('pointerdown', handlePointerDown);
      renderer.domElement.removeEventListener('pointerup', handlePointerUp);
      renderer.domElement.removeEventListener('pointercancel', clearPointerDown);
      renderer.domElement.removeEventListener('pointerleave', clearPointerDown);
    };
  }, [camera, renderOptions.showFloatingBodies, renderer, scene, shouldShowPartLegend]);

  useEffect(() => {
    disposeOverlayObjects(jointOverlayRef.current);
    jointOverlayRef.current = [];

    if (!renderOptions.showJointOverlay || !urdfSpec || !jointFrames || !scene) {
      return;
    }

    const robot = scene.getObjectByName(ROBOT_GROUP_NAME);
    if (!robot) {
      return;
    }

    const size = new THREE.Box3().setFromObject(robot).getSize(new THREE.Vector3());
    const extent = Math.max(size.x, size.y, size.z, 0.6);
    jointOverlayRef.current = attachJointOverlay(urdfSpec, jointFrames, extent);
    invalidate();

    return () => {
      disposeOverlayObjects(jointOverlayRef.current);
      jointOverlayRef.current = [];
    };
  }, [invalidate, jointFrames, renderOptions.showJointOverlay, scene, urdfSpec]);

  useEffect(() => {
    disposeOverlayObjects(interactionOverlayRef.current);
    interactionOverlayRef.current = [];

    // jointFrames changes whenever the robot graph is rebuilt, so markers re-attach to new links.
    if (!interactionOverlay || !urdfSpec || !jointFrames || !scene) {
      invalidate();
      return;
    }
    const robot = scene.getObjectByName(ROBOT_GROUP_NAME);
    if (!robot) {
      return;
    }
    interactionOverlayRef.current = attachInteractionOverlay(robot, interactionOverlay);
    invalidate();

    return () => {
      disposeOverlayObjects(interactionOverlayRef.current);
      interactionOverlayRef.current = [];
    };
  }, [interactionOverlay, invalidate, jointFrames, scene, urdfSpec]);

  // jointFrames changes whenever the robot graph is rebuilt, so liquids re-attach to new links.
  useEffect(() => {
    disposeOverlayObjects(liquidMeshesRef.current);
    liquidMeshesRef.current = [];
    if (!liquids || liquids.length === 0 || !urdfSpec || !jointFrames || !scene) {
      return;
    }
    const robot = scene.getObjectByName(ROBOT_GROUP_NAME);
    if (!robot) {
      return;
    }
    liquidMeshesRef.current = attachLiquidBodies(robot, urdfSpec, liquids);
    invalidate();

    return () => {
      disposeOverlayObjects(liquidMeshesRef.current);
      liquidMeshesRef.current = [];
    };
  }, [invalidate, jointFrames, liquids, scene, urdfSpec]);

  useEffect(() => {
    const visible = renderOptions.showLiquids && !renderOptions.showCollisions;
    for (const mesh of liquidMeshesRef.current) {
      mesh.visible = visible;
    }
    invalidate();
  }, [invalidate, jointFrames, liquids, renderOptions.showCollisions, renderOptions.showLiquids]);

  // A simulation playback poses links, deformable meshes and liquids from its recorded tracks;
  // ending it (or rebuilding the model) restores the rest pose. Declared after the liquid
  // attachment and visibility effects so the rest liquid it hides stays hidden.
  useEffect(() => {
    if (!simulationPlayback || !urdfSpec || !jointFrames || !scene) {
      return;
    }
    const robot = scene.getObjectByName(ROBOT_GROUP_NAME);
    const root = robot?.children.find((child) => child.name.startsWith('robot:'));
    if (!root) {
      return;
    }
    const { data, clock } = simulationPlayback;
    const binding = createPlaybackBinding(root, urdfSpec, data, liquids);
    if (binding.unmatchedVertices > 0) {
      console.warn(`Simulation playback: ${binding.unmatchedVertices} render vertices kept their rest place.`);
    }
    binding.apply(clock.time);
    // Frame the whole run (a drop leaves the rest view); the view comes back on close.
    const savedView =
      camera && controls ? { position: camera.position.clone(), target: controls.target.clone() } : null;
    if (camera && controls) {
      fitCameraToBox(camera, controls, binding.motionBounds);
    }
    invalidate();
    const unsubscribe = clock.subscribe((time) => {
      binding.apply(time);
      invalidate();
    });
    return () => {
      unsubscribe();
      binding.dispose();
      if (camera && controls && savedView) {
        camera.position.copy(savedView.position);
        controls.target.copy(savedView.target);
        controls.update();
        updateCameraClipping(camera, scene.getObjectByName(ROBOT_GROUP_NAME) ?? scene);
      }
      invalidate();
    };
  }, [camera, controls, invalidate, jointFrames, liquids, scene, simulationPlayback, urdfSpec]);

  useEffect(() => {
    floatingOverlayRef.current?.dispose();
    floatingOverlayRef.current = null;

    if (
      !renderOptions.showFloatingBodies
      || !floatingClassification
      || floatingClassification.islands.length === 0
      || !jointFrames
      || !scene
    ) {
      return;
    }

    const robot = scene.getObjectByName(ROBOT_GROUP_NAME);
    if (!robot) {
      return;
    }

    const fallbackNodes = new Map<string, THREE.Object3D>(jointFrames);
    for (const [name, node] of floatingNodes ?? []) {
      fallbackNodes.set(name, node);
    }
    const overlay = attachFloatingBodyOverlay(
      scene,
      robot,
      fallbackNodes,
      [...floatingClassification.islands],
      selectedFloatingIslandId,
    );
    floatingOverlayRef.current = overlay;
    invalidate();

    return () => {
      overlay.dispose();
      if (floatingOverlayRef.current === overlay) {
        floatingOverlayRef.current = null;
      }
    };
  }, [
    floatingClassification,
    floatingNodes,
    invalidate,
    jointFrames,
    renderOptions.showFloatingBodies,
    scene,
    selectedFloatingIslandId,
  ]);

  useEffect(() => {
    const previous = floatingPreviewRef.current;
    if (previous) {
      previous.controller.cancel();
      if (floatingPreviewRef.current === previous) {
        floatingPreviewRef.current = null;
      }
    }

    if (
      !renderOptions.autoAnimate
      || !renderOptions.showFloatingBodies
      || !selectedFloatingIslandId
      || !floatingNodes
    ) {
      return;
    }

    const node = floatingNodes.get(selectedFloatingIslandId);
    const referenceRoot = node?.parent?.parent ?? null;
    if (!node || !referenceRoot) {
      return;
    }

    const extent = measureFloatingGeometryExtent(node);
    let controller: FloatingPreviewController;
    controller = startFloatingPreviewMotion({
      node,
      referenceRoot,
      extent,
      onUpdate: () => {
        floatingOverlayRef.current?.update();
        invalidate();
      },
      onFinish: () => {
        if (floatingPreviewRef.current?.controller === controller) {
          floatingPreviewRef.current = null;
        }
      },
    });
    const activePreview = { islandId: selectedFloatingIslandId, controller };
    floatingPreviewRef.current = activePreview;

    return () => {
      controller.cancel();
      if (floatingPreviewRef.current === activePreview) {
        floatingPreviewRef.current = null;
      }
    };
  }, [
    floatingNodes,
    invalidate,
    renderOptions.autoAnimate,
    renderOptions.showFloatingBodies,
    selectedFloatingIslandId,
  ]);

  useEffect(() => {
    floatingOverlayRef.current?.update();
  }, [jointPoseSignal]);

  useEffect(() => {
    floatingOverlayRef.current?.refreshGeometry();
    invalidate();
  }, [collisionGeometryState, invalidate]);

  useEffect(() => {
    if (!sceneReady) {
      return;
    }
    invalidate();
  }, [
    invalidate,
    jointPoseSignal,
    renderOptions.doubleSided,
    renderOptions.fancyGraphics,
    renderOptions.showCollisions,
    renderOptions.showEdges,
    renderOptions.showGrid,
    renderOptions.showFloatingBodies,
    renderOptions.showJointOverlay,
    renderOptions.showLiquids,
    renderOptions.authoredTransparency,
    renderOptions.showSegmentColors,
    sceneReady,
    selectedPartSelection,
    shouldShowPartLegend,
    urdfSpec,
  ]);

  return (
    <div className="relative h-full w-full">
      <div ref={containerRef} className="h-full w-full" />

      {(renderOptions.showJointOverlay || renderOptions.showFloatingBodies) && !overlayLegendDismissed ? (
        <OverlayLegend
          showJointOverlay={renderOptions.showJointOverlay}
          showFloatingBodies={renderOptions.showFloatingBodies}
          onClose={() => setOverlayLegendDismissed(true)}
        />
      ) : null}

      {shouldShowPartLegend ? (
        <PartLegend
          items={partLegendItems}
          selection={selectedPartSelection}
          onSelectPart={setSelectedPartSelection}
        />
      ) : null}

      {loading && (
        <div className="absolute inset-0 flex items-center justify-center bg-[#f3f3f3]/70">
          <p className="text-[11px] text-[#999]">Loading…</p>
        </div>
      )}

      {error && !loading && (
        <div className="absolute inset-0 flex items-center justify-center bg-[#f3f3f3]/70">
          <div className="max-w-xs px-3 py-2 text-center">
            <p className="text-[11px] font-medium text-red-600">Failed to load model</p>
            <p className="mt-0.5 font-mono text-[10px] text-red-400">{error}</p>
          </div>
        </div>
      )}

      {!selectionKey && sceneReady && !loading && (
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
          <p className="text-[11px] text-[#bbb]">
            Select a record to view its 3D model
          </p>
        </div>
      )}
    </div>
  );
}
