// [DENTRACE CODE MAP] frontend/src/components/3d/scenes/PrivacyComputerSceneSlot.tsx
//   Role: Landing Privacy & Offline Localhost 3D visual slot.
//   Used by: ValidationTrustSections.tsx.
//   Uses: ScissorWebGLCanvas.tsx.

import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { useTheme } from '../../../context/ThemeContext';
import { useScissorWebGL } from '../ScissorContextCore';
import { StaticPosterFallback } from './StaticPosterFallback';

export interface PrivacyComputerSceneSlotProps {
  bounceTrigger: number;
  onBounceImpact?: () => void;
  className?: string;
}

/**
 * Section 09 Privacy: Thin-line isometric architectural wireframe inside a
 * "127.0.0.1" boundary showing local data tokens cycling smoothly between
 * Browser -> FastAPI -> ONNX / SQLite / Ollama, blocked from a dashed cloud edge.
 */
export const PrivacyComputerSceneSlot: React.FC<PrivacyComputerSceneSlotProps> = ({
  bounceTrigger,
  onBounceImpact,
  className = '',
}) => {
  const hostRef = useRef<HTMLDivElement>(null);
  const { theme } = useTheme();
  const { registerSlot, webglSupported, qualityStage, requestRender } = useScissorWebGL();
  const bounceClockRef = useRef(-1);
  const impactSentRef = useRef(false);
  const impactCbRef = useRef(onBounceImpact);
  impactCbRef.current = onBounceImpact;

  useEffect(() => {
    if (bounceTrigger > 0) {
      bounceClockRef.current = 0;
      impactSentRef.current = false;
      requestRender();
    }
  }, [bounceTrigger, requestRender]);

  useEffect(() => {
    const el = hostRef.current;
    if (!el || !webglSupported || qualityStage >= 3) return;

    const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(
      32,
      Math.max(el.clientWidth, 1) / Math.max(el.clientHeight, 1),
      0.1,
      40
    );
    camera.position.set(0.45, 1.55, 5.4);
    camera.lookAt(0.1, 0, 0);

    // Outer local host boundary box ("127.0.0.1")
    const chassisEdges = new THREE.EdgesGeometry(new THREE.BoxGeometry(3.1, 1.48, 1.48));
    const chassisMat = new THREE.LineBasicMaterial({ color: 0x0c5c63, transparent: true, opacity: 0.72 });
    const chassis = new THREE.LineSegments(chassisEdges, chassisMat);
    chassis.position.set(-0.42, 0, 0);
    scene.add(chassis);

    // 4 local runtime stations: Browser, FastAPI, ONNX Runtime, SQLite + Ollama
    const stationX = [-1.52, -0.80, -0.08, 0.64];
    const stationEdgeMats: THREE.LineBasicMaterial[] = [];
    const stationFloorMats: THREE.MeshBasicMaterial[] = [];

    stationX.forEach((x) => {
      const box = new THREE.BoxGeometry(0.54, 0.94, 0.94);
      const em = new THREE.LineBasicMaterial({ color: 0x11222b, transparent: true, opacity: 0.55 });
      stationEdgeMats.push(em);
      const wire = new THREE.LineSegments(new THREE.EdgesGeometry(box), em);
      wire.position.set(x, -0.04, 0);
      scene.add(wire);

      const fm = new THREE.MeshBasicMaterial({ color: 0x0c5c63, transparent: true, opacity: 0.08 });
      stationFloorMats.push(fm);
      const plate = new THREE.Mesh(new THREE.PlaneGeometry(0.48, 0.88), fm);
      plate.rotation.x = -Math.PI / 2;
      plate.position.set(x, -0.49, 0);
      scene.add(plate);
      box.dispose();
    });

    // Subtle hairline connecting bus inside local host
    const busGeom = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-1.52, -0.02, 0),
      new THREE.Vector3(0.64, -0.02, 0),
    ]);
    const busMat = new THREE.LineBasicMaterial({ color: 0x0c5c63, transparent: true, opacity: 0.45 });
    scene.add(new THREE.Line(busGeom, busMat));

    // Calm local packet octahedra orbiting smoothly inside 127.0.0.1
    const tokenMat = new THREE.MeshBasicMaterial({ color: 0x0c5c63, wireframe: true });
    const internalTokens: THREE.Mesh[] = [];
    for (let i = 0; i < 3; i++) {
      const tokMesh = new THREE.Mesh(
        new THREE.OctahedronGeometry(0.11, 0),
        tokenMat
      );
      scene.add(tokMesh);
      internalTokens.push(tokMesh);
    }

    // Dashed CSP / external egress boundary wall at x = 1.52
    const barrierMat = new THREE.MeshBasicMaterial({ color: 0xb3361f, transparent: true, opacity: 0.85 });
    const barrierBars: THREE.Mesh[] = [];
    for (let k = 0; k < 6; k++) {
      const bar = new THREE.Mesh(new THREE.BoxGeometry(0.028, 0.16, 1.48), barrierMat);
      bar.position.set(1.52, -0.58 + k * 0.23, 0);
      scene.add(bar);
      barrierBars.push(bar);
    }

    // Blocked outbound probe packet
    const testMat = new THREE.MeshBasicMaterial({ color: 0xb3361f });
    const testToken = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.12, 0.12), testMat);
    testToken.visible = false;
    scene.add(testToken);

    let lastTheme = '';

    const unregister = registerSlot('privacy-3d', el, {
      onRender: (renderer, width, height, dt, elapsed, _stage, renderTheme) => {
        if (renderTheme !== lastTheme) {
          lastTheme = renderTheme;
          const isDark = renderTheme === 'dark';
          chassisMat.color.set(isDark ? '#5CCBC6' : '#0C5C63');
          busMat.color.set(isDark ? '#5CCBC6' : '#0C5C63');
          tokenMat.color.set(isDark ? '#5CCBC6' : '#0C5C63');
          stationEdgeMats.forEach((m) => m.color.set(isDark ? '#9DB0B2' : '#4A5D66'));
          stationFloorMats.forEach((m) => m.color.set(isDark ? '#5CCBC6' : '#0C5C63'));
          barrierMat.color.set(isDark ? '#FF8F70' : '#B3361F');
          testMat.color.set(isDark ? '#FF8F70' : '#B3361F');
        }

        if (camera.aspect !== width / height) {
          camera.aspect = width / height;
          camera.updateProjectionMatrix();
        }

        // Gentle isometric breathing on camera
        const camBob = prefersReduced ? 0 : Math.sin(elapsed * 0.55) * 0.12;
        camera.position.set(0.42 + camBob, 1.52, 5.25);
        camera.lookAt(0.05, 0, 0);

        // Pulse station floor pads as packets pass overhead
        stationFloorMats.forEach((fm, sIdx) => {
          const sx = stationX[sIdx];
          let active = 0;
          internalTokens.forEach((tok) => {
            const d = Math.abs(tok.position.x - sx);
            if (d < 0.32) active = Math.max(active, 1 - d / 0.32);
          });
          fm.opacity = 0.08 + active * 0.32;
        });

        internalTokens.forEach((tok, idx) => {
          const t = prefersReduced ? idx / 3 : (elapsed * 0.24 + idx / 3) % 1;
          const x = THREE.MathUtils.lerp(stationX[0], stationX[3], t);
          const arcY = 0.06 + Math.sin(t * Math.PI * 3) * 0.14;
          const arcZ = Math.cos(t * Math.PI * 2 + idx) * 0.18;
          tok.position.set(x, arcY, arcZ);
          tok.rotation.y = elapsed * 1.4 + idx;
          tok.rotation.x = elapsed * 0.9;
        });

        // Subtle barrier pulse when outbound probe hits
        let barrierPulse = 0.82;
        if (bounceClockRef.current >= 0) {
          bounceClockRef.current += dt;
          const b = bounceClockRef.current;
          testToken.visible = true;
          testToken.rotation.y = b * 8;
          if (b < 0.34) {
            const p = b / 0.34;
            testToken.position.set(THREE.MathUtils.lerp(0.64, 1.40, p * p), 0.12 + Math.sin(p * Math.PI) * 0.15, 0);
          } else if (b < 0.88) {
            if (!impactSentRef.current) {
              impactSentRef.current = true;
              impactCbRef.current?.();
            }
            const p = (b - 0.34) / 0.54;
            const easeOut = 1 - Math.pow(1 - p, 2);
            barrierPulse = 0.82 + (1 - p) * 0.18;
            testToken.position.set(THREE.MathUtils.lerp(1.40, 0.64, easeOut), 0.12 + Math.sin(p * Math.PI) * 0.12, 0);
          } else {
            testToken.visible = false;
            bounceClockRef.current = -1;
          }
        }
        barrierMat.opacity = barrierPulse;

        renderer.render(scene, camera);
      },
      onDispose: () => {
        chassisEdges.dispose();
        chassisMat.dispose();
        busGeom.dispose();
        busMat.dispose();
        stationEdgeMats.forEach((m) => m.dispose());
        stationFloorMats.forEach((m) => m.dispose());
        tokenMat.dispose();
        internalTokens.forEach((t) => t.geometry.dispose());
        barrierMat.dispose();
        barrierBars.forEach((b) => b.geometry.dispose());
        testMat.dispose();
        testToken.geometry.dispose();
      },
    });

    return unregister;
  }, [registerSlot, webglSupported, qualityStage]);

  return (
    <div
      ref={hostRef}
      className={className}
      aria-hidden="true"
      style={{ width: '100%', height: '100%', position: 'relative', zIndex: 2 }}
    >
      {!webglSupported && (
        <StaticPosterFallback kind="privacy" theme={theme} />
      )}
    </div>
  );
};
