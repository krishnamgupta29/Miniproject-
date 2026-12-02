// [DENTRACE CODE MAP] frontend/src/components/3d/scenes/HeroSceneSlot.tsx
//   Role: Landing Hero 3D arch scene slot.
//   Used by: HeroSectionExact.tsx.
//   Uses: HeroTooth3D.tsx, StaticPosterFallback.tsx.

import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { useTheme } from '../../../context/ThemeContext';
import { useScissorWebGL } from '../ScissorContextCore';
import { CachedToothBlueprint, loadTeethBlueprints } from '../teethAssetCache';
import { StaticPosterFallback } from './StaticPosterFallback';

export interface ProjectedMarker {
  fdi: number;
  xPct: number;
  yPct: number;
  isUpper: boolean;
  indexOrder: number;
  isSuspected: boolean;
  isLeaderFdi: boolean;
  visible: boolean;
}

export interface UnrollOverlayState {
  unrollProgress: number;
  upperRowYPct: number;
  lowerRowYPct: number;
  leftXPct: number;
  rightXPct: number;
}

export interface HeroSceneSlotProps {
  className?: string;
  scrollProgressRef: React.MutableRefObject<number>;
  onMarkersUpdate?: (markers: ProjectedMarker[], unrollState: UnrollOverlayState) => void;
  onScanYUpdate?: (yPct: number) => void;
  onReady?: () => void;
}

const FDI_LEADERS = [16, 26, 36, 46];
const SUSPECTED_RINGS = [47, 37, 28];

const HERO_VERT = `
  varying vec3 vWorldPos;
  varying vec3 vWorldNormal;
  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    vWorldNormal = normalize(mat3(modelMatrix) * normal);
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const HERO_FRAG = `
  uniform vec3 uIvoryBase;
  uniform vec3 uIvoryShadow;
  uniform vec3 uSpecularTint;
  uniform vec3 uPrimary;
  uniform vec3 uXrayInk;
  uniform float uScanY;
  uniform float uUnroll;
  uniform float uOpacity;
  varying vec3 vWorldPos;
  varying vec3 vWorldNormal;

  void main() {
    vec3 N = normalize(vWorldNormal);
    vec3 V = normalize(cameraPosition - vWorldPos);
    vec3 L1 = normalize(vec3(0.42, 0.78, 0.62));
    vec3 L2 = normalize(vec3(-0.65, 0.25, 0.45));

    float diff1 = max(dot(N, L1), 0.0);
    float diff2 = max(dot(N, L2), 0.0) * 0.35;
    float wrapDiff = clamp(0.28 + diff1 * 0.68 + diff2, 0.0, 1.0);

    vec3 H = normalize(L1 + V);
    float spec = pow(max(dot(N, H), 0.0), 42.0) * 0.34;
    float fresnelRim = pow(1.0 - max(dot(N, V), 0.0), 2.4);

    // Satin warm ivory porcelain
    vec3 porcelain = mix(uIvoryShadow, uIvoryBase, wrapDiff);
    porcelain += uSpecularTint * spec;
    porcelain += uPrimary * fresnelRim * 0.14;

    // Smooth single-surface Fresnel X-ray glass below scan plane
    vec3 xrayCol = mix(uXrayInk * 0.42, uPrimary, clamp(0.18 + fresnelRim * 1.10, 0.0, 1.0));
    float xrayAlpha = clamp(0.20 + fresnelRim * 0.58, 0.20, 0.76);

    float planeDist = vWorldPos.y - uScanY;
    float isAbove = smoothstep(-0.015, 0.015, planeDist);
    float beamCore = 1.0 - smoothstep(0.0, 0.010, abs(planeDist));
    float beamAura = (1.0 - smoothstep(0.0, 0.14, abs(planeDist))) * 0.26;

    // During unroll, cleanly resolve all 32 teeth to clear high-contrast ivory porcelain
    float solidMix = max(isAbove, smoothstep(0.12, 0.45, uUnroll));
    float beamMask = (1.0 - smoothstep(0.08, 0.32, uUnroll));

    vec3 col = mix(xrayCol, porcelain, solidMix);
    col = mix(col, uPrimary, clamp((beamCore * 0.85 + beamAura) * beamMask, 0.0, 1.0));

    float alpha = mix(xrayAlpha, 0.99, solidMix);
    alpha = max(alpha, (beamCore * 0.90 + beamAura) * beamMask) * uOpacity;

    gl_FragColor = vec4(col, alpha);
  }
`;

export const HeroSceneSlot: React.FC<HeroSceneSlotProps> = ({
  className = '',
  scrollProgressRef,
  onMarkersUpdate,
  onScanYUpdate,
  onReady,
}) => {
  const hostRef = useRef<HTMLDivElement>(null);
  const { theme } = useTheme();
  const { registerSlot, webglSupported, qualityStage, requestRender } = useScissorWebGL();
  const pointerRef = useRef({ tx: 0, ty: 0, cx: 0, cy: 0 });
  const markersCbRef = useRef(onMarkersUpdate);
  markersCbRef.current = onMarkersUpdate;
  const scanYCbRef = useRef(onScanYUpdate);
  scanYCbRef.current = onScanYUpdate;
  const readyCbRef = useRef(onReady);
  readyCbRef.current = onReady;

  useEffect(() => {
    const el = hostRef.current;
    if (!el || !webglSupported || qualityStage >= 3) return;

    const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(
      31,
      Math.max(el.clientWidth, 1) / Math.max(el.clientHeight, 1),
      0.1,
      100
    );
    camera.position.set(0.28, 0.14, 7.75);
    camera.lookAt(0, 0, 0);

    const archGroup = new THREE.Group();
    scene.add(archGroup);

    // Subtle horizontal scan plane during resting hero scan
    const scanPlaneMat = new THREE.ShaderMaterial({
      uniforms: {
        uColor: { value: new THREE.Color('#0C5C63') },
        uOpacity: { value: 1.0 },
      },
      vertexShader: `
        varying vec2 vUv;
        void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }
      `,
      fragmentShader: `
        uniform vec3 uColor;
        uniform float uOpacity;
        varying vec2 vUv;
        void main() {
          float dist = abs(vUv.y - 0.5) * 2.0;
          float core = 1.0 - smoothstep(0.0, 0.055, dist);
          float fade = pow(1.0 - dist, 2.6) * 0.22;
          float edgeFade = smoothstep(0.0, 0.14, vUv.x) * smoothstep(1.0, 0.86, vUv.x);
          gl_FragColor = vec4(uColor, (core * 0.85 + fade) * edgeFade * uOpacity);
        }
      `,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const scanPlane = new THREE.Mesh(new THREE.PlaneGeometry(4.4, 0.28), scanPlaneMat);
    scanPlane.position.set(0, -0.4, 0.65);
    scene.add(scanPlane);

    // Subtle soft floor contact shadow
    const floorGeom = new THREE.CircleGeometry(1.65, 48);
    const floorMat = new THREE.ShaderMaterial({
      uniforms: {
        uColor: { value: new THREE.Color('#11222B') },
        uOpacity: { value: 0.14 },
      },
      vertexShader: `varying vec2 vUv; void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
      fragmentShader: `
        uniform vec3 uColor; uniform float uOpacity; varying vec2 vUv;
        void main() { float r = length(vUv - vec2(0.5)) * 2.0; gl_FragColor = vec4(uColor, smoothstep(1.0, 0.15, r) * uOpacity); }
      `,
      transparent: true,
      depthWrite: false,
    });
    const floorShadow = new THREE.Mesh(floorGeom, floorMat);
    floorShadow.rotation.x = -Math.PI / 2;
    floorShadow.position.set(0, -1.48, -0.1);
    floorShadow.scale.set(1.3, 0.7, 1.0);
    scene.add(floorShadow);

    const sharedUniforms = {
      uIvoryBase: { value: new THREE.Color('#EFEAE1') },
      uIvoryShadow: { value: new THREE.Color('#ADA496') },
      uSpecularTint: { value: new THREE.Color('#FFFFFF') },
      uPrimary: { value: new THREE.Color('#0C5C63') },
      uXrayInk: { value: new THREE.Color('#284F55') },
      uScanY: { value: 0.0 },
      uUnroll: { value: 0.0 },
      uOpacity: { value: 1.0 },
    };

    const toothMat = new THREE.ShaderMaterial({
      uniforms: sharedUniforms,
      vertexShader: HERO_VERT,
      fragmentShader: HERO_FRAG,
      transparent: true,
      depthWrite: true,
      side: THREE.FrontSide,
    });

    interface ToothRuntime {
      bp: CachedToothBlueprint;
      group: THREE.Group;
      openPos: THREE.Vector3;
    }

    const teethList: ToothRuntime[] = [];
    let isLoaded = false;

    loadTeethBlueprints()
      .then((blueprints) => {
        blueprints.forEach((bp) => {
          const g = new THREE.Group();
          const mesh = new THREE.Mesh(bp.geometry, toothMat);
          g.add(mesh);

          // Compact closed/slightly-parted arch behind the wordmark (matches video hero)
          const jawSign = bp.isUpper ? 1 : -1;
          const openPos = bp.archPos.clone().add(new THREE.Vector3(0, jawSign * 0.14, 0));

          g.position.copy(openPos);
          archGroup.add(g);
          teethList.push({ bp, group: g, openPos });
        });
        isLoaded = true;
        readyCbRef.current?.();
        requestRender();
      })
      .catch(() => {
        readyCbRef.current?.();
      });

    let introClock = prefersReduced ? 2.0 : 0;
    const introDur = 0.95;
    let lastFrameTheme = '';
    const tempV = new THREE.Vector3();
    const rowProj = new THREE.Vector3();

    const unregister = registerSlot('hero-3d', el, {
      onRender: (renderer, width, height, dt, elapsed, _stage, renderTheme) => {
        if (renderTheme !== lastFrameTheme) {
          lastFrameTheme = renderTheme;
          if (renderTheme === 'dark') {
            sharedUniforms.uIvoryBase.value.set('#E9E4DB');
            sharedUniforms.uIvoryShadow.value.set('#7E8B8A');
            sharedUniforms.uPrimary.value.set('#5CCBC6');
            sharedUniforms.uXrayInk.value.set('#8EDCD8');
            scanPlaneMat.uniforms.uColor.value.set('#5CCBC6');
            floorMat.uniforms.uColor.value.set('#020608');
          } else {
            sharedUniforms.uIvoryBase.value.set('#EFEAE1');
            sharedUniforms.uIvoryShadow.value.set('#ACA394');
            sharedUniforms.uPrimary.value.set('#0C5C63');
            sharedUniforms.uXrayInk.value.set('#284F55');
            scanPlaneMat.uniforms.uColor.value.set('#0C5C63');
            floorMat.uniforms.uColor.value.set('#11222B');
          }
        }

        if (camera.aspect !== width / height) {
          camera.aspect = width / height;
          camera.updateProjectionMatrix();
        }

        introClock = Math.min(introClock + dt, 2.5);
        const introT = THREE.MathUtils.clamp(introClock / introDur, 0, 1);
        const easeIntro = 1 - Math.pow(1 - introT, 3);

        const scrollP = prefersReduced ? 0 : Math.max(0, Math.min(1, scrollProgressRef.current));
        sharedUniforms.uUnroll.value = scrollP;
        sharedUniforms.uOpacity.value = easeIntro;

        // Resting vertical scan sweep
        const scanCycle = prefersReduced ? 0.35 : (elapsed * 0.111) % 1;
        const scanY = -1.25 + scanCycle * 2.50;
        sharedUniforms.uScanY.value = scanY;
        scanPlane.position.y = scanY;
        scanPlane.visible = !prefersReduced && scrollP < 0.18;
        scanPlaneMat.uniforms.uOpacity.value = easeIntro * (1.0 - THREE.MathUtils.clamp(scrollP / 0.18, 0, 1));
        if (scanYCbRef.current) {
          scanYCbRef.current(((scanY + 1.25) / 2.50) * 100);
        }

        floorShadow.visible = scrollP < 0.35;
        floorMat.uniforms.uOpacity.value =
          (renderTheme === 'dark' ? 0.36 : 0.14) * easeIntro * (1.0 - THREE.MathUtils.clamp(scrollP / 0.32, 0, 1));

        // Camera smoothly flattens frontal view for dead-on 32-tooth row layout
        // On narrow mobile viewports, scale arch proportionally and widen jaw split so teeth clear center typography
        const aspect = width / Math.max(height, 1);
        const isMobileHero = width < 900;
        const archMobileScale = width < 640 ? 0.50 : isMobileHero ? 0.72 : 1.0;
        archGroup.scale.setScalar(archMobileScale);

        const aspectBoost = !isMobileHero && aspect < 1.25 ? 1.4 : 0;
        const camFlattening = THREE.MathUtils.smoothstep(scrollP, 0.12, 0.72);
        const camX = THREE.MathUtils.lerp(isMobileHero ? 0.0 : 0.18, 0.0, camFlattening);
        const camY = 0.0;
        const camZ = THREE.MathUtils.lerp(7.55 + aspectBoost, 8.35 + aspectBoost, camFlattening);
        camera.position.set(camX, camY, camZ);
        camera.lookAt(0, 0, 0);

        const p = pointerRef.current;
        p.cx += (p.tx - p.cx) * 0.07;
        p.cy += (p.ty - p.cy) * 0.07;
        const idleYaw = prefersReduced ? -0.06 : Math.sin(elapsed * 0.38) * 0.12;
        const motionDampen = 1.0 - camFlattening;
        archGroup.rotation.y = (idleYaw + p.cx * 0.06) * motionDampen;
        archGroup.rotation.x = p.cy * 0.035 * motionDampen;

        // Intro scale assemble -> Two-stage staggered arch fall-apart & straighten into 2 rows
        if (isLoaded) {
          const introScale = THREE.MathUtils.lerp(0.92, 1.0, easeIntro);
          const extraMobileGap = width < 640 ? 1.15 : isMobileHero ? 0.48 : 0;
          for (const tr of teethList) {
            const jawSign = tr.bp.isUpper ? 1 : -1;
            // Stagger delay by index across row (0 .. 0.24 window inside 0.10 .. 0.88 scroll)
            const stagger = (tr.bp.indexOrder / 15) * 0.20 + (tr.bp.isUpper ? 0.0 : 0.05);
            const localP = THREE.MathUtils.clamp((scrollP - 0.10 - stagger) / 0.62, 0, 1);

            if (localP <= 0) {
              tr.group.position.set(
                tr.openPos.x,
                tr.openPos.y + jawSign * extraMobileGap,
                tr.openPos.z
              );
              tr.group.rotation.set(0, 0, 0);
              tr.group.scale.setScalar(introScale);
            } else {
              // Phase 1 (0..0.42): separate outward along radial explode axis
              const burstT = THREE.MathUtils.smoothstep(localP, 0.0, 0.42);
              // Phase 2 (0.28..1.0): settle upright cleanly into separated straight slot
              const slotT = THREE.MathUtils.smoothstep(localP, 0.28, 1.0);

              tempV.lerpVectors(tr.openPos, tr.bp.explodePos, burstT);
              tempV.y += jawSign * extraMobileGap * (1.0 - localP);
              tempV.lerp(tr.bp.rowPos, slotT);
              tr.group.position.copy(tempV);

              const rotAmp = Math.sin(burstT * Math.PI) * (1.0 - slotT);
              tr.group.rotation.set(
                tr.bp.explodeRot.x * rotAmp,
                tr.bp.explodeRot.y * rotAmp,
                tr.bp.explodeRot.z * rotAmp
              );

              const s = THREE.MathUtils.lerp(introScale, tr.bp.rowScale, slotT);
              tr.group.scale.setScalar(s);
            }
          }
        }

        renderer.render(scene, camera);

        // Project all 32 teeth markers + baseline Y rails to DOM for crisp mono FDI ticks & suspected rings
        if (isLoaded && markersCbRef.current) {
          const markers: ProjectedMarker[] = [];
          for (const tr of teethList) {
            const isLeader = FDI_LEADERS.includes(tr.bp.fdi);
            const isSusp = SUSPECTED_RINGS.includes(tr.bp.fdi);
            tr.group.getWorldPosition(tempV);
            tempV.project(camera);
            const visibleResting = scrollP < 0.16 && (isLeader || isSusp);
            const visibleUnrolled = scrollP >= 0.48;
            markers.push({
              fdi: tr.bp.fdi,
              isUpper: tr.bp.isUpper,
              indexOrder: tr.bp.indexOrder,
              isSuspected: isSusp,
              isLeaderFdi: isLeader,
              xPct: (tempV.x * 0.5 + 0.5) * 100,
              yPct: (-tempV.y * 0.5 + 0.5) * 100,
              visible: (visibleResting || visibleUnrolled) && tempV.z < 1,
            });
          }

          rowProj.set(-2.65, 0.56, 0).project(camera);
          const upperRowYPct = (-rowProj.y * 0.5 + 0.5) * 100;
          const leftXPct = (rowProj.x * 0.5 + 0.5) * 100;

          rowProj.set(2.65, -0.56, 0).project(camera);
          const lowerRowYPct = (-rowProj.y * 0.5 + 0.5) * 100;
          const rightXPct = (rowProj.x * 0.5 + 0.5) * 100;

          markersCbRef.current(markers, {
            unrollProgress: scrollP,
            upperRowYPct,
            lowerRowYPct,
            leftXPct,
            rightXPct,
          });
        }
      },
      onDispose: () => {
        toothMat.dispose();
        scanPlaneMat.dispose();
        scanPlane.geometry.dispose();
        floorMat.dispose();
        floorGeom.dispose();
      },
    });

    const onMove = (e: PointerEvent) => {
      if (e.pointerType === 'touch') return;
      const rect = el.getBoundingClientRect();
      pointerRef.current.tx = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * 2 - 1;
      pointerRef.current.ty = ((e.clientY - rect.top) / Math.max(rect.height, 1)) * 2 - 1;
    };
    window.addEventListener('pointermove', onMove, { passive: true });

    return () => {
      window.removeEventListener('pointermove', onMove);
      unregister();
    };
  }, [registerSlot, webglSupported, qualityStage, scrollProgressRef, requestRender]);

  return (
    <div
      ref={hostRef}
      className={className}
      aria-hidden="true"
      style={{ position: 'absolute', inset: 0, pointerEvents: 'none', zIndex: 2 }}
    >
      {!webglSupported && (
        <StaticPosterFallback kind="hero" theme={theme} />
      )}
    </div>
  );
};
