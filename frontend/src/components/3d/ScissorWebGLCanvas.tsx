// [DENTRACE CODE MAP] frontend/src/components/3d/ScissorWebGLCanvas.tsx
//   Role: Viewport-synced Three.js canvas wrapper using ScissorContextCore.
//   Used by: HeroSceneSlot.tsx, IntendedArchSceneSlot.tsx, PrivacyComputerSceneSlot.tsx.
//   Uses: ScissorContextCore.ts.

import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { useTheme } from '../../context/ThemeContext';
import { QualityStage, RegisteredSlot } from './ScissorContextCore';

export type { QualityStage, ScissorSceneController } from './ScissorContextCore';
export { ScissorWebGLProvider, useScissorWebGL } from './ScissorContextCore';

interface ScissorRendererMountProps {
  slotsRef: React.MutableRefObject<Map<string, RegisteredSlot>>;
  observerRef: React.MutableRefObject<IntersectionObserver | null>;
  needsRenderRef: React.MutableRefObject<boolean>;
  rendererRef: React.MutableRefObject<THREE.WebGLRenderer | null>;
  renderTriggerRef: React.MutableRefObject<(() => void) | null>;
  webglSupported: boolean;
  qualityStage: QualityStage;
  setWebglSupported: React.Dispatch<React.SetStateAction<boolean>>;
  setQualityStage: React.Dispatch<React.SetStateAction<QualityStage>>;
  setFpsEstimate: React.Dispatch<React.SetStateAction<number>>;
}

export const ScissorRendererMount: React.FC<ScissorRendererMountProps> = ({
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
}) => {
  const { theme } = useTheme();
  const themeRef = useRef<'light' | 'dark'>(theme);
  themeRef.current = theme;

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const qualityStageRef = useRef<QualityStage>(qualityStage);
  qualityStageRef.current = qualityStage;
  const fpsRef = useRef<number>(60);

  useEffect(() => {
    needsRenderRef.current = true;
    renderTriggerRef.current?.();
  }, [theme, needsRenderRef, renderTriggerRef]);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const canvas = canvasRef.current;
    if (!canvas) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        canvas,
        antialias: true,
        alpha: true,
        powerPreference: 'high-performance',
        preserveDrawingBuffer: false,
      });
    } catch {
      setWebglSupported(false);
      setQualityStage(3);
      qualityStageRef.current = 3;
      return;
    }

    const baseDpr = Math.min(window.devicePixelRatio || 1, 1.75);
    renderer.setPixelRatio(baseDpr);
    renderer.setSize(window.innerWidth, window.innerHeight, false);
    renderer.setClearColor(0x000000, 0);
    renderer.setScissorTest(true);
    rendererRef.current = renderer;

    slotsRef.current.forEach((slot) => {
      slot.ctrl.onInit?.(renderer);
    });

    const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let rafId = 0;

    const scheduleOnce = () => {
      needsRenderRef.current = true;
      if (prefersReduced && rafId === 0) {
        rafId = requestAnimationFrame(tick);
      }
    };
    renderTriggerRef.current = scheduleOnce;

    const handleResize = () => {
      const stage = qualityStageRef.current;
      const dpr = stage >= 1 ? 1.0 : Math.min(window.devicePixelRatio || 1, 1.75);
      renderer.setPixelRatio(dpr);
      renderer.setSize(window.innerWidth, window.innerHeight, false);
      scheduleOnce();
    };
    window.addEventListener('resize', handleResize);

    observerRef.current = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          slotsRef.current.forEach((slot) => {
            if (slot.el === entry.target) {
              slot.visible = entry.isIntersecting;
              if (entry.isIntersecting) scheduleOnce();
            }
          });
        }
      },
      { rootMargin: '250px 0px' }
    );

    slotsRef.current.forEach((slot) => observerRef.current?.observe(slot.el));

    const frameWindow: number[] = [];
    let lastTime = performance.now();
    const startTime = lastTime;

    (window as any).__DENTRACE_WEBGL__ = {
      getQualityStage: () => qualityStageRef.current,
      getActiveSlots: () =>
        Array.from(slotsRef.current.values())
          .filter((s) => s.visible)
          .map((s) => s.id),
      getFpsEstimate: () => fpsRef.current,
    };

    const tick = (now: number) => {
      rafId = 0;
      const dt = Math.min((now - lastTime) / 1000, 0.05);
      const frameMs = now - lastTime;
      lastTime = now;
      const elapsed = (now - startTime) / 1000;

      if (!prefersReduced && qualityStageRef.current < 2 && !document.hidden && frameMs <= 120) {
        frameWindow.push(frameMs);
        if (frameWindow.length > 90) frameWindow.shift();
        if (frameWindow.length === 90) {
          const avgMs = frameWindow.reduce((a, b) => a + b, 0) / 90;
          const fps = Math.round(1000 / Math.max(avgMs, 1));
          fpsRef.current = fps;
          setFpsEstimate(fps);
          if (avgMs > 45 && qualityStageRef.current < 2) {
            const nextStage = (qualityStageRef.current + 1) as QualityStage;
            qualityStageRef.current = nextStage;
            setQualityStage(nextStage);
            if (nextStage === 1) {
              renderer.setPixelRatio(1.0);
              renderer.setSize(window.innerWidth, window.innerHeight, false);
            } else if (nextStage === 2) {
              renderer.setPixelRatio(0.85);
              renderer.setSize(window.innerWidth, window.innerHeight, false);
            }
            frameWindow.length = 0;
          }
        }
      }

      if (qualityStageRef.current < 3 && (!prefersReduced || needsRenderRef.current)) {
        needsRenderRef.current = false;
        const vw = window.innerWidth;
        const vh = window.innerHeight;

        renderer.setScissorTest(false);
        renderer.clear(true, true, true);
        renderer.setScissorTest(true);

        slotsRef.current.forEach((slot) => {
          if (!slot.visible) return;
          const rect = slot.el.getBoundingClientRect();
          if (rect.width < 4 || rect.height < 4) return;
          if (rect.bottom <= 0 || rect.top >= vh || rect.right <= 0 || rect.left >= vw) return;

          const left = Math.max(0, Math.floor(rect.left));
          const right = Math.min(vw, Math.ceil(rect.right));
          const top = Math.max(0, Math.floor(rect.top));
          const bottom = Math.min(vh, Math.ceil(rect.bottom));
          const cw = right - left;
          const ch = bottom - top;
          if (cw <= 0 || ch <= 0) return;

          const positiveYUpBottom = vh - bottom;
          renderer.setViewport(rect.left, vh - rect.bottom, rect.width, rect.height);
          renderer.setScissor(left, positiveYUpBottom, cw, ch);

          slot.ctrl.onRender(
            renderer,
            rect.width,
            rect.height,
            dt,
            elapsed,
            qualityStageRef.current,
            themeRef.current
          );
        });
      }

      if (!prefersReduced) {
        rafId = requestAnimationFrame(tick);
      }
    };

    rafId = requestAnimationFrame(tick);

    const onScroll = () => {
      if (prefersReduced) scheduleOnce();
    };
    window.addEventListener('scroll', onScroll, { passive: true });

    return () => {
      cancelAnimationFrame(rafId);
      renderTriggerRef.current = null;
      window.removeEventListener('resize', handleResize);
      window.removeEventListener('scroll', onScroll);
      observerRef.current?.disconnect();
      slotsRef.current.forEach((slot) => slot.ctrl.onDispose?.());
      renderer.dispose();
      rendererRef.current = null;
      delete (window as any).__DENTRACE_WEBGL__;
    };
  }, [slotsRef, observerRef, needsRenderRef, rendererRef, renderTriggerRef, setWebglSupported, setQualityStage, setFpsEstimate]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      data-testid="shared-scissor-canvas"
      style={{
        position: 'fixed',
        inset: 0,
        width: '100vw',
        height: '100vh',
        pointerEvents: 'none',
        zIndex: 2,
        display: webglSupported && qualityStage < 3 ? 'block' : 'none',
      }}
    />
  );
};
