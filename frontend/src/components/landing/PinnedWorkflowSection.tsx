// [DENTRACE CODE MAP] frontend/src/components/landing/PinnedWorkflowSection.tsx
//   Role: Scroll-pinned 4-step workflow showcase (Intake -> Studio -> Review -> Claim Pack).
//   Used by: LandingView.tsx.
//   Uses: public/assets/screenshots/story_*.webp.

import React, { useEffect, useRef, useState } from 'react';
import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { useTheme } from '../../context/ThemeContext';
import resultsData from '../../data/results.json';

gsap.registerPlugin(ScrollTrigger);

interface HotspotSpec {
  xPct: number;
  yPct: number;
  label: string;
}

interface WorkflowStepSpec {
  num: string;
  headerSlug: string;
  title: string;
  desc: string;
  timing: string;
  lightImg: string;
  darkImg: string;
  hotspots: HotspotSpec[];
}

const OPG_STEPS: WorkflowStepSpec[] = [
  {
    num: '01',
    headerSlug: 'STEP 01 / INTAKE',
    title: 'Patient intake & local DICOM scrubbing',
    desc: 'Stage a panoramic OPG (PNG, JPG, TIFF, or DICOM) on localhost. DICOM upload strips private tags, overwrites 18 standard header tags to ANONYMIZED, and checks BurnedInAnnotation metadata while keeping image pixels untouched.',
    timing: `Measured upload & staging: ${resultsData.case_timings.upload_ms.toFixed(0)} ms (sample_opg_1 CPU run)`,
    lightImg: '/assets/screenshots/story_intake_light.webp',
    darkImg: '/assets/screenshots/story_intake_dark.webp',
    hotspots: [
      { xPct: 28, yPct: 36, label: 'Anonymized / local demographics' },
      { xPct: 78, yPct: 82, label: 'OPG preview + clinical boundary' },
    ],
  },
  {
    num: '02',
    headerSlug: 'STEP 02 / SEGMENTATION & FDI',
    title: 'Segmentation & deterministic FDI indexing',
    desc: 'Static QDQ INT8 YOLOv8n-Seg detects 4 candidate lesion classes while YOLOv8s maps anatomical tooth numbers (94.87% exact FDI on DENTEX test split). Detections map directly onto the dark clinical viewer.',
    timing: `Measured vision analysis: ${(resultsData.case_timings.analysis_ms / 1000).toFixed(2)} s (${resultsData.segmenter_latency.value} segmenter forward pass)`,
    lightImg: '/assets/screenshots/story_studio_light.webp',
    darkImg: '/assets/screenshots/story_studio_dark.webp',
    hotspots: [
      { xPct: 30, yPct: 52, label: 'Dark OPG viewer & mask overlays' },
      { xPct: 76, yPct: 38, label: '3D anatomical spatial reference' },
    ],
  },
  {
    num: '03',
    headerSlug: 'STEP 03 / CLINICIAN REVIEW',
    title: 'Practitioner triage & FDI verification',
    desc: 'Every candidate begins unverified. The attending dentist confirms true findings, dismisses false positives, or reassigns tooth numbers. Only confirmed items enter the Claim Pack; actions log locally to feedback_events.',
    timing: 'Clinician review: human-gated step (required before sign-off & PDF export)',
    lightImg: '/assets/screenshots/story_review_light.webp',
    darkImg: '/assets/screenshots/story_review_dark.webp',
    hotspots: [
      { xPct: 48, yPct: 52, label: 'Editable clinical necessity narrative' },
      { xPct: 72, yPct: 76, label: 'Confirm / Dismiss / Attestation lock' },
    ],
  },
  {
    num: '04',
    headerSlug: 'STEP 04 / CLAIM PACK PDF',
    title: 'Pre-authorization PDF Claim Pack',
    desc: 'Deterministic CDT rules lock factual candidates while local Ollama qwen2.5:3b drafts Sections 5 & 7 JSON prose checked by deterministic completeness gates before exporting the offline ReportLab PDF.',
    timing: `Measured narrative + PDF: ${(resultsData.case_timings.narrative_ms / 1000).toFixed(2)} s CPU LLM + ${resultsData.case_timings.pdf_ms.toFixed(0)} ms PDF`,
    lightImg: '/assets/screenshots/story_pdf_light.webp',
    darkImg: '/assets/screenshots/story_pdf_dark.webp',
    hotspots: [
      { xPct: 32, yPct: 34, label: 'Mandatory non-diagnostic banner' },
      { xPct: 68, yPct: 56, label: 'Verified CDT evidence pages' },
    ],
  },
];

const IOPA_STEPS: WorkflowStepSpec[] = [
  {
    num: '01',
    headerSlug: 'IOPA 01 / INTAKE',
    title: 'Periapical intake & SHA-256 verification',
    desc: 'Enable the Intraoral Periapical (IOPA) card only after verifying SHA-256 checksums of all 3 FP32 ONNX weights. No automatic tooth numbering, caries, or periapical-lesion detection on IOPA.',
    timing: `Measured upload: ${resultsData.iopa.full_pipeline_latency_cpu.upload_median_ms} ms (n=10 test IOPAs, CPU)`,
    lightImg: '/assets/screenshots/iopa_step1_intake_light.webp',
    darkImg: '/assets/screenshots/iopa_step1_intake_dark.webp',
    hotspots: [
      { xPct: 48, yPct: 56, label: 'IOPA modality card verified' },
    ],
  },
  {
    num: '02',
    headerSlug: 'IOPA 02 / MEASURED OVERLAY',
    title: 'Bone-level landmarks & RCT polygon masks',
    desc: 'DenPAR pose detects CEJ, crest, and apex keypoints for suspected RBL% (axis-projection formula, 5.882% MAE on DenPAR test); RCT-PEARL segments treated teeth & root fillings (0.9058 / 0.9110 Mask mAP50) and surfaces only validated obturation-length & borderline voids advisories.',
    timing: `Measured analysis: ${resultsData.iopa.full_pipeline_latency_cpu.analysis_median_ms} ms median (pose + seg + crops + classifier)`,
    lightImg: '/assets/screenshots/iopa_step2_measured_light.webp',
    darkImg: '/assets/screenshots/iopa_step2_measured_dark.webp',
    hotspots: [
      { xPct: 36, yPct: 44, label: 'demo: tooth number chosen manually' },
      { xPct: 72, yPct: 54, label: 'Radiographic bone level (suspected)' },
    ],
  },
  {
    num: '03',
    headerSlug: 'IOPA 03 / ABSTENTION & FDI GUARD',
    title: 'Abstention & dentist FDI assignment',
    desc: 'Sides below 0.65 keypoint confidence abstain; teeth with all sides abstained appear only as a neutral note. Dentist must pick the FDI number manually before confirming any finding.',
    timing: `Measured abstention: ${resultsData.iopa.bone_level.abstention_rate_pct}% (45/644 valid DenPAR test sides)`,
    lightImg: '/assets/screenshots/iopa_step3_abstained_light.webp',
    darkImg: '/assets/screenshots/iopa_step3_abstained_dark.webp',
    hotspots: [
      { xPct: 68, yPct: 48, label: 'Bone level not measurable (neutral note)' },
    ],
  },
  {
    num: '04',
    headerSlug: 'IOPA 04 / CLAIM PACK PDF',
    title: 'IOPA Claim Pack with clinical probing caveat',
    desc: 'Confirmed findings with dentist-chosen FDI export into the offline Claim Pack PDF with "suspected radiographic bone level, requires clinical probing, not a periodontal diagnosis" (demo: tooth number chosen manually).',
    timing: `Full IOPA CPU pipeline: ${(resultsData.iopa.full_pipeline_latency_cpu.full_pipeline_median_ms / 1000).toFixed(2)} s median (upload to PDF)`,
    lightImg: '/assets/screenshots/iopa_step4_pdf_light.webp',
    darkImg: '/assets/screenshots/iopa_step4_pdf_dark.webp',
    hotspots: [
      { xPct: 42, yPct: 40, label: 'demo: tooth number chosen manually' },
    ],
  },
];

export const PinnedWorkflowSection: React.FC = () => {
  const { theme } = useTheme();
  const pinRef = useRef<HTMLElement>(null);
  const [activeStep, setActiveStep] = useState(0);
  const [modalityMode, setModalityMode] = useState<'opg' | 'iopa'>('opg');

  useEffect(() => {
    const sec = pinRef.current;
    if (!sec) return;
    const mqReduced = window.matchMedia('(prefers-reduced-motion: reduce)');
    const mqMobile = window.matchMedia('(max-width: 899px)');
    if (mqReduced.matches || mqMobile.matches) return;

    const ctx = gsap.context(() => {
      ScrollTrigger.create({
        trigger: sec,
        start: 'top 62px',
        end: '+=240%',
        pin: true,
        scrub: 0.25,
        snap: {
          snapTo: [0, 0.3333, 0.6667, 1],
          duration: { min: 0.18, max: 0.38 },
          ease: 'power1.inOut',
        },
        onUpdate: (self) => {
          const p = self.progress;
          const idx = Math.min(3, Math.floor(p * 3.99));
          setActiveStep((prev) => (prev === idx ? prev : idx));
        },
      });
    }, sec);

    return () => ctx.revert();
  }, []);

  const steps = modalityMode === 'opg' ? OPG_STEPS : IOPA_STEPS;
  const current = steps[activeStep] || steps[0];
  const progressPct = ((activeStep + 1) / steps.length) * 100;

  return (
    <section ref={pinRef} id="workflow" className="band band-surface workflow-pin-band">
      <div className="container-v4">
        <div className="section-head" style={{ marginBottom: '24px', display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', flexWrap: 'wrap', gap: '12px' }}>
          <div>
            <span className="section-kicker mono">&sect; 04 &middot; CLINICAL WORKFLOW</span>
            <h2>Four sequential stages on this computer</h2>
          </div>
          <div className="intended-selectors" role="tablist" aria-label="Workflow modality switch">
            <button
              type="button"
              role="tab"
              aria-selected={modalityMode === 'opg'}
              className={`intended-sel-btn ${modalityMode === 'opg' ? 'is-active' : ''}`}
              onClick={() => { setModalityMode('opg'); setActiveStep(0); }}
            >
              OPG
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={modalityMode === 'iopa'}
              className={`intended-sel-btn ${modalityMode === 'iopa' ? 'is-active' : ''}`}
              onClick={() => { setModalityMode('iopa'); setActiveStep(0); }}
            >
              IOPA
            </button>
          </div>
        </div>

        <div className="workflow-v5-grid">
          {/* Left Rail: Active expands cleanly, inactive collapses to mono number + title */}
          <div className="workflow-rail" role="tablist" aria-label="Clinical workflow steps">
            {steps.map((st, idx) => {
              const isAct = idx === activeStep;
              return (
                <button
                  key={st.num}
                  type="button"
                  role="tab"
                  aria-selected={isAct}
                  className={`workflow-rail-item ${isAct ? 'is-active' : 'is-collapsed'}`}
                  onClick={() => setActiveStep(idx)}
                >
                  <div className="workflow-rail-head">
                    <span className="workflow-rail-num mono">{st.num}</span>
                    <span className="workflow-rail-title">{st.title}</span>
                  </div>
                  {isAct && (
                    <div className="workflow-rail-expand">
                      <p>{st.desc}</p>
                      <div className="workflow-rail-timing mono">{st.timing}</div>
                    </div>
                  )}
                </button>
              );
            })}
          </div>

          {/* Right Frame: Typing header + thin progress line + hotspots with hairline leaders */}
          <div className="workflow-frame-shell">
            <div className="workflow-frame-header mono">
              <span key={current.headerSlug} className="typing-step-slug">
                {current.headerSlug}
              </span>
              <span>{modalityMode === 'opg' ? 'Panoramic OPG' : 'Periapical IOPA'} &middot; Offline</span>
            </div>
            <div className="workflow-frame-progress-track" aria-hidden="true">
              <div className="workflow-frame-progress-fill" style={{ width: `${progressPct}%` }} />
            </div>

            <div className="workflow-frame-stage">
              <img
                key={`${current.num}-${theme}`}
                src={theme === 'dark' ? current.darkImg : current.lightImg}
                alt={`${current.headerSlug}: ${current.title}`}
                className="workflow-frame-img"
              />
            </div>
            {current.hotspots.length > 0 && (
              <div className="workflow-frame-footer mono">
                {current.hotspots.map((hs) => (
                  <span key={hs.label} className="workflow-footer-chip">
                    <span className="hotspot-dot" aria-hidden="true" />
                    <span>{hs.label}</span>
                  </span>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
};
