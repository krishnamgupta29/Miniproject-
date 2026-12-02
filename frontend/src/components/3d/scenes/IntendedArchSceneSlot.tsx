// [DENTRACE CODE MAP] frontend/src/components/3d/scenes/IntendedArchSceneSlot.tsx
//   Role: Landing Intended-Scope 3D arch scene slot.
//   Used by: StatementAndIntendedSections.tsx.
//   Uses: ScissorWebGLCanvas.tsx.

import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { useTheme } from '../../../context/ThemeContext';
import { useScissorWebGL } from '../ScissorContextCore';
import { loadTeethBlueprints } from '../teethAssetCache';

export type IntendedClassKey = 'caries' | 'deep_caries' | 'periapical_lesion' | 'impacted_tooth';

interface FocusPreset {
  fdis: number[];
  tint: string;
  camPos: [number, number, number];
  lookAt: [number, number, number];
}

const PRESETS: Record<IntendedClassKey, FocusPreset> = {
  caries: {
    fdis: [16, 17, 26, 27],
    tint: '#E69F00',
    camPos: [0.35, 0.55, 4.35],
    lookAt: [0.0, 0.25, -0.25],
  },
  deep_caries: {
    fdis: [47, 46],
    tint: '#D55E00',
    camPos: [-1.55, -0.15, 3.85],
    lookAt: [-0.85, -0.22, -0.35],
  },
  periapical_lesion: {
    fdis: [36, 37],
    tint: '#56B4E9',
    camPos: [1.55, -0.35, 3.85],
    lookAt: [0.85, -0.28, -0.35],
  },
  impacted_tooth: {
    fdis: [28, 38, 48],
    tint: '#CC79A7',
    camPos: [1.85, 0.22, 4.15],
    lookAt: [0.95, 0.0, -0.65],
  },
};

export interface IntendedArchSceneSlotProps {
  activeClass: IntendedClassKey;
  className?: string;
}

export const IntendedArchSceneSlot: React.FC<IntendedArchSceneSlotProps> = ({
  activeClass,
  className = '',
}) => {
  const hostRef = useRef<HTMLDivElement>(null);
  const { theme } = useTheme();
  const { registerSlot, webglSupported, qualityStage, requestRender } = useScissorWebGL();
  const activeRef = useRef<IntendedClassKey>(activeClass);
  activeRef.current = activeClass;

  useEffect(() => {
    requestRender();
  }, [activeClass, requestRender]);

  useEffect(() => {
    const el = hostRef.current;
    if (!el || !webglSupported || qualityStage >= 3) return;

    const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(
      34,
      Math.max(el.clientWidth, 1) / Math.max(el.clientHeight, 1),
      0.1,
      50
    );
    camera.position.set(0.35, 0.55, 4.35);

    scene.add(new THREE.HemisphereLight(0xffffff, 0x263840, 1.2));
    const key = new THREE.DirectionalLight(0xfffaf0, 1.75);
    key.position.set(2.2, 3.6, 3.4);
    scene.add(key);
    const fill = new THREE.DirectionalLight(0xd7ebed, 0.65);
    fill.position.set(-2.5, 0.6, 2.0);
    scene.add(fill);

    const archGroup = new THREE.Group();
    scene.add(archGroup);

    const baseColor = new THREE.Color('#E8E2D7');
    const mutedDark = new THREE.Color('#7B898C');
    const toothMeshes: { fdi: number; mat: THREE.MeshPhysicalMaterial }[] = [];

    let disposed = false;
    loadTeethBlueprints()
      .then((blueprints) => {
        if (disposed) return;
        blueprints.forEach((bp) => {
          const mat = new THREE.MeshPhysicalMaterial({
            color: baseColor,
            roughness: 0.36,
            metalness: 0,
            clearcoat: 0.25,
            clearcoatRoughness: 0.35,
          });
          const mesh = new THREE.Mesh(bp.geometry, mat);
          mesh.position.copy(bp.archPos);
          archGroup.add(mesh);
          toothMeshes.push({ fdi: bp.fdi, mat });
        });
        requestRender();
      })
      .catch(() => {});

    const curCamPos = new THREE.Vector3(0.35, 0.55, 4.35);
    const curLook = new THREE.Vector3(0, 0, 0);
    const tgtCamPos = new THREE.Vector3();
    const tgtLook = new THREE.Vector3();
    const tintColor = new THREE.Color();

    const unregister = registerSlot('intended-arch-3d', el, {
      onRender: (renderer, width, height, dt, _elapsed, _stage, renderTheme) => {
        if (camera.aspect !== width / height) {
          camera.aspect = width / height;
          camera.updateProjectionMatrix();
        }
        const preset = PRESETS[activeRef.current] || PRESETS.caries;
        tgtCamPos.set(...preset.camPos);
        tgtLook.set(...preset.lookAt);

        const alpha = prefersReduced ? 1 : Math.min(1, dt * 4.5);
        curCamPos.lerp(tgtCamPos, alpha);
        curLook.lerp(tgtLook, alpha);
        camera.position.copy(curCamPos);
        camera.lookAt(curLook);

        tintColor.set(preset.tint);
        const neutral = renderTheme === 'dark' ? mutedDark : baseColor;
        for (const item of toothMeshes) {
          const hit = preset.fdis.includes(item.fdi);
          item.mat.color.lerp(hit ? tintColor : neutral, alpha);
          item.mat.emissive.set(hit ? preset.tint : '#000000');
          item.mat.emissiveIntensity = hit ? 0.22 : 0.0;
        }

        renderer.render(scene, camera);
      },
      onDispose: () => {
        disposed = true;
        toothMeshes.forEach((m) => m.mat.dispose());
      },
    });

    return unregister;
  }, [registerSlot, webglSupported, qualityStage, requestRender]);

  return (
    <div
      ref={hostRef}
      className={className}
      aria-hidden="true"
      style={{ width: '100%', height: '100%', position: 'relative' }}
    >
      {(!webglSupported || qualityStage >= 3) && (
        <svg viewBox="0 0 420 260" className="slot-fallback-svg" role="img" aria-label="32-tooth dental arch poster">
          {/* Upper & Lower 16-tooth schematic crowns matching real arch geometry */}
          {Array.from({ length: 16 }).map((_, i) => {
            const t = (i / 15) * Math.PI;
            const cx = 210 - Math.cos(t) * 145;
            const cyU = 112 - Math.sin(t) * 68;
            const cyL = 148 + Math.sin(t) * 68;
            const fdiU = [18,17,16,15,14,13,12,11,21,22,23,24,25,26,27,28][i];
            const fdiL = [48,47,46,45,44,43,42,41,31,32,33,34,35,36,37,38][i];
            const hitU = PRESETS[activeClass].fdis.includes(fdiU);
            const hitL = PRESETS[activeClass].fdis.includes(fdiL);
            const baseFill = theme === 'dark' ? '#33464B' : '#E8E2D7';
            const baseStroke = theme === 'dark' ? '#7B898C' : '#6A767A';
            return (
              <g key={`arch-poster-${i}`}>
                <rect
                  x={cx - 7}
                  y={cyU - 9}
                  width="14"
                  height="18"
                  rx="4"
                  fill={hitU ? PRESETS[activeClass].tint : baseFill}
                  stroke={hitU ? PRESETS[activeClass].tint : baseStroke}
                  strokeWidth={hitU ? '2' : '1'}
                />
                <rect
                  x={cx - 7}
                  y={cyL - 9}
                  width="14"
                  height="18"
                  rx="4"
                  fill={hitL ? PRESETS[activeClass].tint : baseFill}
                  stroke={hitL ? PRESETS[activeClass].tint : baseStroke}
                  strokeWidth={hitL ? '2' : '1'}
                />
              </g>
            );
          })}
        </svg>
      )}
    </div>
  );
};
