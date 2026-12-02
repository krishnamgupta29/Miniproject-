// [DENTRACE CODE MAP] frontend/src/components/3d/teethAssetCache.ts
//   Role: Singleton GLTF loader cache for teeth.glb and tooth-cutaway.glb.
//   Used by: DentalArchGLTF.tsx, ToothCutaway3D.tsx.
//   Uses: three/examples/jsm/loaders/GLTFLoader.

import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { TOOTH_MAPPING, NON_TOOTH_STRUCTURES, isToothMesh } from './fdiMapping';

export const UPPER_ORDER = [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28];
export const LOWER_ORDER = [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38];

const WISDOM_SPECS = [
  { fdi: 18, parentMeshId: 'upper-right-second-molar', offset: new THREE.Vector3(-0.01, 0.06, -0.105) },
  { fdi: 28, parentMeshId: 'upper-left-second-molar', offset: new THREE.Vector3(0.002, 0.08, -0.1) },
  { fdi: 38, parentMeshId: 'lower-left-second-molar', offset: new THREE.Vector3(0.029, 0.105, -0.12) },
  { fdi: 48, parentMeshId: 'lower-right-second-molar', offset: new THREE.Vector3(-0.009, -0.004, -0.15) },
];

export interface CachedToothBlueprint {
  fdi: number;
  geometry: THREE.BufferGeometry;
  edgesGeometry: THREE.EdgesGeometry;
  archPos: THREE.Vector3;
  rowPos: THREE.Vector3;
  explodePos: THREE.Vector3;
  explodeRot: THREE.Euler;
  rowScale: number;
  isUpper: boolean;
  indexOrder: number;
}

let cachedPromise: Promise<CachedToothBlueprint[]> | null = null;

/**
 * Loads /models/teeth.glb once and builds centered, pivot-normalized tooth blueprints
 * for all 32 FDI teeth (28 native meshes + 4 offset third molars).
 * Computes individual rowScale caps so every tooth renders in its own clean slot
 * with guaranteed whitespace gaps when unrolled into two straight rows.
 */
export function loadTeethBlueprints(): Promise<CachedToothBlueprint[]> {
  if (cachedPromise) return cachedPromise;

  cachedPromise = new Promise((resolve, reject) => {
    const loader = new GLTFLoader();
    loader.load(
      '/models/teeth.glb',
      (gltf) => {
        const meshes: { fdi: number; meshId: string; geom: THREE.BufferGeometry }[] = [];
        const rawByMeshId = new Map<string, THREE.BufferGeometry>();

        const teethBox = new THREE.Box3();
        gltf.scene.traverse((obj) => {
          if (!(obj as THREE.Mesh).isMesh) return;
          const mesh = obj as THREE.Mesh;
          const name = mesh.name.toLowerCase();
          const nonTooth = [...NON_TOOTH_STRUCTURES.gums, ...NON_TOOTH_STRUCTURES.bones];
          if (nonTooth.includes(name) || !isToothMesh(name)) return;
          mesh.updateWorldMatrix(true, false);
          const geom = mesh.geometry.clone();
          geom.applyMatrix4(mesh.matrixWorld);
          geom.computeVertexNormals();
          teethBox.expandByObject(mesh);
          rawByMeshId.set(name, geom);

          const meta = TOOTH_MAPPING[name];
          if (meta) {
            meshes.push({ fdi: meta.fdi, meshId: name, geom });
          }
        });

        for (const w of WISDOM_SPECS) {
          const parentGeom = rawByMeshId.get(w.parentMeshId);
          if (parentGeom) {
            const cloned = parentGeom.clone();
            cloned.translate(w.offset.x, w.offset.y, w.offset.z);
            meshes.push({ fdi: w.fdi, meshId: `wisdom-${w.fdi}`, geom: cloned });
          }
        }

        const center = teethBox.getCenter(new THREE.Vector3());
        const size = teethBox.getSize(new THREE.Vector3());
        const archScale = 2.95 / Math.max(size.x, size.y, size.z, 0.001);

        const blueprints: CachedToothBlueprint[] = [];

        for (const item of meshes) {
          item.geom.translate(-center.x, -center.y, -center.z);
          item.geom.scale(archScale, archScale, archScale);
          item.geom.computeBoundingBox();
          const tBox = item.geom.boundingBox!;
          const tCenter = tBox.getCenter(new THREE.Vector3());
          const tSize = tBox.getSize(new THREE.Vector3());

          // Re-center local vertices at centroid so each tooth pivots around its own center
          item.geom.translate(-tCenter.x, -tCenter.y, -tCenter.z);

          const isUpper = UPPER_ORDER.includes(item.fdi);
          const orderList = isUpper ? UPPER_ORDER : LOWER_ORDER;
          const idx = orderList.indexOf(item.fdi);
          const indexOrder = idx >= 0 ? idx : 0;

          // 16 columns spanning -2.55 .. +2.55 (0.340 slot pitch) -> max tooth width <= 0.215 guarantees crisp air gaps
          const rowX = -2.55 + (indexOrder / 15) * 5.10;
          const rowY = isUpper ? 0.56 : -0.56;
          const rowPos = new THREE.Vector3(rowX, rowY, 0.0);

          const maxSpanXZ = Math.max(tSize.x, tSize.z, 0.05);
          const maxSpanY = Math.max(tSize.y, 0.05);
          // Uniform per-tooth scale clamping width <= 0.215 and height <= 0.64 so molars & incisors sit evenly separated
          const rowScale = Math.min(0.215 / maxSpanXZ, 0.64 / maxSpanY, 1.0);

          // Outward radial explosion direction from jaw core so arch dramatically separates first
          const radial = new THREE.Vector3(
            tCenter.x * 1.45 + (rowX - tCenter.x) * 0.35,
            (isUpper ? 0.85 : -0.85) + tCenter.y * 0.55,
            tCenter.z * 0.75 + 0.35
          );
          const explodeRot = new THREE.Euler(
            (isUpper ? -1 : 1) * 0.24,
            ((indexOrder - 7.5) / 7.5) * 0.35,
            ((indexOrder % 2 === 0 ? 1 : -1) * 0.14)
          );

          blueprints.push({
            fdi: item.fdi,
            geometry: item.geom,
            edgesGeometry: new THREE.EdgesGeometry(item.geom, 28),
            archPos: tCenter.clone(),
            rowPos,
            explodePos: radial,
            explodeRot,
            rowScale,
            isUpper,
            indexOrder,
          });
        }

        blueprints.sort((a, b) => a.fdi - b.fdi);
        resolve(blueprints);
      },
      undefined,
      (err) => reject(err)
    );
  });

  return cachedPromise;
}
