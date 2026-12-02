// [DENTRACE CODE MAP] frontend/src/components/landing/AnatomyAtlasPlate.tsx
//   Role: Interactive anatomical & pathology reference plate with real DENTEX sample crops.
//   Used by: LandingView.tsx.
//   Uses: public/assets/screenshots/crop_*.webp.

import React, { useEffect, useRef, useState } from 'react';
import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import resultsData from '../../data/results.json';

gsap.registerPlugin(ScrollTrigger);

export type ConditionKey = 'caries' | 'deep_caries' | 'periapical_lesion' | 'impacted_tooth';

interface ConditionSpec {
  key: ConditionKey;
  title: string;
  cdt: string;
  color: string;
  locus: string;
  cropUrl: string | null;
  map50: string;
  n: number;
  summary: string;
}

const CONDITIONS: ConditionSpec[] = [
  {
    key: 'caries',
    title: 'Dental caries',
    cdt: 'CDT D2391 / D2392 (suspected)',
    color: '#E69F00',
    locus: 'Outer enamel and coronal proximal surface',
    cropUrl: '/assets/screenshots/crop_caries.webp',
    map50: resultsData.pathology_segmentation.per_class_mask_map50.caries,
    n: resultsData.pathology_segmentation.per_class_instances.caries,
    summary: 'Demineralized radiolucency confined to enamel or outer dentin boundary. Requires bitewing or clinical tactile correlation.',
  },
  {
    key: 'deep_caries',
    title: 'Deep caries',
    cdt: 'CDT D3330 / D2940 evaluation',
    color: '#D55E00',
    locus: 'Inner dentin encroaching pulp chamber roof',
    cropUrl: '/assets/screenshots/crop_deep_caries.webp',
    map50: resultsData.pathology_segmentation.per_class_mask_map50.deep_caries,
    n: resultsData.pathology_segmentation.per_class_instances.deep_caries,
    summary: 'Extensive coronal radiolucency approaching the pulp chamber; may warrant endodontic evaluation, the dentist decides.',
  },
  {
    key: 'periapical_lesion',
    title: 'Periapical lesion',
    cdt: 'CDT D3410 / D3330 evaluation',
    color: '#56B4E9',
    locus: 'Apical root tip and surrounding lamina dura',
    cropUrl: null,
    map50: resultsData.pathology_segmentation.per_class_mask_map50.periapical_lesion,
    n: resultsData.pathology_segmentation.per_class_instances.periapical_lesion,
    summary: 'Low validation sensitivity (0.1402 Mask mAP50, n=32 val instances). Small radiolucencies at root apices are easily missed on OPG alone.',
  },
  {
    key: 'impacted_tooth',
    title: 'Impacted tooth',
    cdt: 'CDT D7210 / D7220 / D7240',
    color: '#CC79A7',
    locus: 'Retained/angulated crown beneath bone crest',
    cropUrl: '/assets/screenshots/crop_impacted_tooth.webp',
    map50: resultsData.pathology_segmentation.per_class_mask_map50.impacted_tooth,
    n: resultsData.pathology_segmentation.per_class_instances.impacted_tooth,
    summary: 'Highest validation segmentation accuracy (0.8423 Mask mAP50, n=109). Flagged for surgical proximity & inferior alveolar canal check.',
  },
];

export const AnatomyAtlasPlate: React.FC = () => {
  const [selected, setSelected] = useState<ConditionKey>('deep_caries');
  const plateRef = useRef<SVGSVGElement>(null);

  const active = CONDITIONS.find((c) => c.key === selected) || CONDITIONS[1];

  useEffect(() => {
    const svg = plateRef.current;
    if (!svg) return;
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced) return;

    const lines = svg.querySelectorAll<SVGGeometryElement>('.draw-path');
    const ctx = gsap.context(() => {
      lines.forEach((p) => {
        const len = p.getTotalLength();
        gsap.set(p, { strokeDasharray: len, strokeDashoffset: len });
        gsap.to(p, {
          strokeDashoffset: 0,
          duration: 1.0,
          ease: 'power2.out',
          scrollTrigger: {
            trigger: svg,
            start: 'top 82%',
            once: true,
          },
        });
      });
    }, svg);

    return () => ctx.revert();
  }, []);

  return (
    <div className="atlas-layout">
      {/* Left: Single Clean Medical Textbook SVG Anatomy Plate */}
      <div className="atlas-plate-card">
        <div className="atlas-plate-header">
          <span className="mono-meta">FIG. 2 &middot; ANATOMICAL LANDMARK PLATE</span>
          <span className="mono-meta">{active.locus}</span>
        </div>

        <svg
          ref={plateRef}
          viewBox="0 0 560 400"
          className="atlas-svg"
          aria-hidden="true"
        >
          {/* Reference guide lines (CEJ & Alveolar Crest) */}
          <line x1="48" y1="158" x2="368" y2="158" stroke="var(--rule)" strokeWidth="1" strokeDasharray="3 4" />
          <line x1="48" y1="184" x2="512" y2="184" stroke="var(--border-ui)" strokeWidth="1" strokeDasharray="6 4" />

          {/* Alveolar Bone Crest Contour */}
          <path
            className="draw-path"
            d="M 52,184 L 138,184 C 145,260 155,320 205,320 C 255,320 265,260 272,184 L 372,184 C 384,210 388,248 418,266 C 455,288 492,260 510,214"
            fill="none"
            stroke="var(--muted)"
            strokeWidth="1.2"
          />

          {/* Primary Mandibular Molar (#47) Outer Enamel Silhouette */}
          <path
            className="draw-path"
            d="M 140,158 C 122,126 126,72 152,62 C 176,54 192,68 205,68 C 218,68 234,54 258,62 C 284,72 288,126 270,158 C 266,216 256,286 240,308 C 231,316 218,292 205,232 C 192,292 179,316 170,308 C 154,286 144,216 140,158 Z"
            fill="var(--surface-2)"
            fillOpacity="0.45"
            stroke="var(--ink)"
            strokeWidth="1.5"
          />

          {/* Dentin-Enamel Junction (DEJ) hairline */}
          <path
            className="draw-path"
            d="M 146,148 C 138,118 142,84 162,78 C 180,74 195,86 205,86 C 215,86 230,74 248,78 C 268,84 272,118 264,148"
            fill="none"
            stroke="var(--muted)"
            strokeWidth="1"
          />

          {/* Pulp Chamber & Bifurcated Root Canals */}
          <path
            className="draw-path"
            d="M 176,122 C 176,104 192,102 205,108 C 218,102 234,104 234,122 C 234,158 242,238 235,296 M 176,122 C 176,158 168,238 175,296"
            fill="none"
            stroke="var(--primary)"
            strokeWidth="1.25"
          />

          {/* Adjacent Distal Angulated / Impacted Third Molar (#48) */}
          <g transform="translate(425, 224) rotate(-42)">
            <path
              className="draw-path"
              d="M -38,-48 C -46,-18 -40,20 -26,48 C -18,74 -8,82 -2,64 C 4,82 14,74 24,48 C 38,20 44,-18 36,-48 C 24,-64 10,-52 0,-52 C -10,-52 -24,-64 -38,-48 Z"
              fill={selected === 'impacted_tooth' ? 'rgba(204, 121, 167, 0.22)' : 'var(--surface-2)'}
              fillOpacity={selected === 'impacted_tooth' ? 1 : 0.35}
              stroke={selected === 'impacted_tooth' ? '#CC79A7' : 'var(--ink)'}
              strokeWidth={selected === 'impacted_tooth' ? '2' : '1.15'}
            />
          </g>

          {/* Highlighted Condition Loci on the Plate (Okabe-Ito allowed ONLY on radiograph/anatomy locus) */}
          <g onClick={() => setSelected('caries')} style={{ cursor: 'pointer' }}>
            <path
              d="M 134,88 C 142,84 148,96 144,112 C 136,112 128,100 134,88 Z"
              fill="#E69F00"
              fillOpacity={selected === 'caries' ? 0.85 : 0.25}
              stroke="#E69F00"
              strokeWidth={selected === 'caries' ? 2 : 1}
            />
          </g>

          <g onClick={() => setSelected('deep_caries')} style={{ cursor: 'pointer' }}>
            <path
              d="M 224,68 C 248,72 264,96 254,118 C 240,124 224,116 218,104 C 216,90 218,74 224,68 Z"
              fill="#D55E00"
              fillOpacity={selected === 'deep_caries' ? 0.82 : 0.25}
              stroke="#D55E00"
              strokeWidth={selected === 'deep_caries' ? 2 : 1}
            />
          </g>

          <g onClick={() => setSelected('periapical_lesion')} style={{ cursor: 'pointer' }}>
            <circle
              cx="173"
              cy="318"
              r="20"
              fill="#56B4E9"
              fillOpacity={selected === 'periapical_lesion' ? 0.35 : 0.10}
              stroke="#56B4E9"
              strokeWidth={selected === 'periapical_lesion' ? 2 : 1.1}
              strokeDasharray="4 3"
            />
          </g>

          {/* Hairline Leaders & Labels */}
          <g fontFamily="var(--font-mono)" fontSize="10.5" fill="var(--muted)">
            <line x1="134" y1="98" x2="64" y2="74" stroke="var(--border-ui)" strokeWidth="0.9" />
            <text x="58" y="68">Enamel caries</text>

            <line x1="252" y1="88" x2="322" y2="62" stroke="var(--border-ui)" strokeWidth="0.9" />
            <text x="326" y="65">Deep caries &rarr; pulp</text>

            <text x="48" y="153" fontSize="9.5">CEJ</text>
            <text x="48" y="179" fontSize="9.5">Alveolar crest</text>

            <line x1="173" y1="318" x2="94" y2="342" stroke="var(--border-ui)" strokeWidth="0.9" />
            <text x="48" y="356">Periapical space</text>

            <line x1="428" y1="212" x2="462" y2="146" stroke="var(--border-ui)" strokeWidth="0.9" />
            <text x="404" y="138">Impacted crown (#48)</text>
          </g>
        </svg>

        <div className="atlas-plate-footer mono-meta">
          Click a condition locus on the diagram or select from the index &rarr;
        </div>
      </div>

      {/* Right: 4 Selectors + Real Sample Validation Crop */}
      <div className="atlas-detail-col">
        <div className="atlas-selector-list" role="tablist" aria-label="Detected conditions">
          {CONDITIONS.map((cond) => {
            const isSelected = cond.key === selected;
            return (
              <button
                key={cond.key}
                type="button"
                role="tab"
                aria-selected={isSelected}
                className={`atlas-tab-btn ${isSelected ? 'is-active' : ''}`}
                onClick={() => setSelected(cond.key)}
              >
                <span className="atlas-swatch" style={{ backgroundColor: cond.color }} aria-hidden="true" />
                <span className="atlas-tab-main">
                  <span className="atlas-tab-title">{cond.title}</span>
                  <span className="atlas-tab-meta mono">
                    mAP50 {cond.map50} &middot; n={cond.n} val
                  </span>
                </span>
              </button>
            );
          })}
        </div>

        <div className="atlas-crop-card" role="tabpanel">
          <div className="atlas-crop-viewer">
            {active.cropUrl ? (
              <img
                src={active.cropUrl}
                alt={`Real DENTEX sample crop illustrating ${active.title}`}
                className="atlas-crop-img"
              />
            ) : (
              <div className="atlas-crop-empty">
                <span className="mono">No example in these samples</span>
                <span>0 / 3 bundled demo radiographs contain a validated periapical lesion annotation.</span>
              </div>
            )}
            <div className="atlas-crop-caption mono">
              <span>{active.title.toUpperCase()}</span>
              <span>{active.cdt}</span>
            </div>
          </div>

          <div className="atlas-crop-body">
            <p>{active.summary}</p>
            <div className="atlas-stat-row mono">
              <span>Val Mask mAP50 (INT8): <strong>{active.map50}</strong></span>
              <span>Instances: <strong>n={active.n}</strong></span>
            </div>
          </div>
        </div>

        <details className="disclosure-box">
          <summary className="disclosure-summary">
            Unsupported or partial conditions (outside 4-class model scope)
          </summary>
          <div className="disclosure-body">
            <ul>
              <li>
                <strong>Alveolar bone loss:</strong> Not automatically detected. The DENTEX dataset provides no CEJ or crestal bone annotations.
              </li>
              <li>
                <strong>Root canal failure (OPG):</strong> Rule-based suspected flag only on co-occurring OPG findings.
              </li>
            </ul>
          </div>
        </details>
      </div>
    </div>
  );
};
