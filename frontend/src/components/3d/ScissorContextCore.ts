// [DENTRACE CODE MAP] frontend/src/components/3d/ScissorContextCore.ts
//   Role: Shared single-WebGL-context scissor renderer manager for landing 3D slots.
//   Used by: ScissorWebGLCanvas.tsx.
//   Uses: three.

import React, { createContext, useCallback, useContext, useRef, useState } from 'react';
import type * as THREE from 'three';

export type QualityStage = 0 | 1 | 2 | 3;

export interface ScissorSceneController {
  onInit?: (renderer: THREE.WebGLRenderer) => void;
  onRender: (
    renderer: THREE.WebGLRenderer,
    width: number,
    height: number,
    dt: number,
    elapsed: number,
    qualityStage: QualityStage,
    theme: 'light' | 'dark'
  ) => void;
  onPointerMove?: (nx: number, ny: number) => void;
  onPointerClick?: (nx: number, ny: number) => void;
  onDispose?: () => void;
}

export interface RegisteredSlot {
  id: string;
  el: HTMLElement;
  ctrl: ScissorSceneController;
  visible: boolean;
}

export interface ScissorContextValue {
  webglSupported: boolean;
  qualityStage: QualityStage;
  fpsEstimate: number;
  registerSlot: (id: string, el: HTMLElement, ctrl: ScissorSceneController) => () => void;
  requestRender: () => void;
}

export const ScissorContext = createContext<ScissorContextValue>({
  webglSupported: true,
  qualityStage: 0,
  fpsEstimate: 60,
  registerSlot: () => () => {},
  requestRender: () => {},
});

const LazyScissorRenderer = React.lazy(() =>
  import('./ScissorWebGLCanvas').then((m) => ({ default: m.ScissorRendererMount }))
);

/**
 * Zero-Three wrapper context so Vite splits Three.js + GLTFLoader cleanly into
 * an async lazy chunk without remounting landing DOM trees on load.
 */
export const ScissorWebGLProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const slotsRef = useRef<Map<string, RegisteredSlot>>(new Map());
  const observerRef = useRef<IntersectionObserver | null>(null);
  const needsRenderRef = useRef<boolean>(true);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const renderTriggerRef = useRef<(() => void) | null>(null);

  const [webglSupported, setWebglSupported] = useState<boolean>(true);
  const [qualityStage, setQualityStage] = useState<QualityStage>(0);
  const [fpsEstimate, setFpsEstimate] = useState<number>(60);

  const requestRender = useCallback(() => {
    needsRenderRef.current = true;
    renderTriggerRef.current?.();
  }, []);

  const registerSlot = useCallback(
    (id: string, el: HTMLElement, ctrl: ScissorSceneController) => {
      const rect = el.getBoundingClientRect();
      const initiallyVisible =
        rect.bottom > -250 && rect.top < window.innerHeight + 250;
      const entry: RegisteredSlot = { id, el, ctrl, visible: initiallyVisible };
      slotsRef.current.set(id, entry);
      if (rendererRef.current) {
        ctrl.onInit?.(rendererRef.current);
      }
      observerRef.current?.observe(el);
      needsRenderRef.current = true;
      renderTriggerRef.current?.();

      return () => {
        observerRef.current?.unobserve(el);
        slotsRef.current.delete(id);
        ctrl.onDispose?.();
        needsRenderRef.current = true;
        renderTriggerRef.current?.();
      };
    },
    []
  );

  return React.createElement(
    ScissorContext.Provider,
    { value: { webglSupported, qualityStage, fpsEstimate, registerSlot, requestRender } },
    children,
    React.createElement(
      React.Suspense,
      { fallback: null },
      React.createElement(LazyScissorRenderer, {
        slotsRef,
        observerRef,
        needsRenderRef,
        rendererRef,
        renderTriggerRef,
        webglSupported,
        qualityStage,
        setWebglSupported,
        setQualityStage,
        setFpsEstimate,
      })
    )
  );
};

export const useScissorWebGL = () => useContext(ScissorContext);
