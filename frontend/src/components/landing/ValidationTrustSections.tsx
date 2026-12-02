// [DENTRACE CODE MAP] frontend/src/components/landing/ValidationTrustSections.tsx
//   Role: Validation metrics, Wilson CIs, latency heatmaps, IOPA benchmarks, and FAQ sections.
//   Used by: LandingView.tsx.
//   Uses: data/results.json, PrivacyComputerSceneSlot.tsx.

import React, { Suspense, useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import resultsData from '../../data/results.json';
import { useTheme } from '../../context/ThemeContext';

const LazyPrivacyComputerSceneSlot = React.lazy(() =>
  import('../3d/scenes/PrivacyComputerSceneSlot').then((m) => ({
    default: m.PrivacyComputerSceneSlot,
  }))
);

interface NetLogRow {
  url: string;
  initiator: string;
  durationMs: string;
  hostClass: 'localhost' | 'external';
}

const VALIDATION_ROWS = [
  {
    task: 'Exact FDI Tooth Numbering',
    metric: 'End-to-End Exact FDI Accuracy',
    value: resultsData.fdi_numbering.value,
    ci: resultsData.fdi_numbering.wilson_ci_95,
    split: resultsData.fdi_numbering.dataset_split,
    method: 'YOLOv8s (960x960) + duplicate suppression',
    caveat: resultsData.fdi_numbering.caveat,
  },
  {
    task: 'Tooth Detection Recall',
    metric: 'Recall @ IoU >= 0.4',
    value: resultsData.fdi_numbering.recall_iou_04,
    ci: 'Matched: 95.29% (Quad 99.74%)',
    split: 'DENTEX test split (96 OPGs, n=2,729)',
    method: 'IoU >= 0.4 matching vs ground truth',
    caveat: 'Measured on DENTEX test split only.',
  },
  {
    task: 'Pathology Segmentation (Primary)',
    metric: 'Static QDQ INT8 Mask mAP50',
    value: resultsData.pathology_segmentation.value,
    ci: `${resultsData.pathology_segmentation.ci_status} (${resultsData.pathology_segmentation.map_drop} vs ONNX FP32 ${resultsData.pathology_segmentation.baseline_fp32_onnx_map50})`,
    split: resultsData.pathology_segmentation.dataset_split,
    method: 'Static QDQ INT8 (excluded seg head)',
    caveat: resultsData.pathology_segmentation.caveat,
  },
  {
    task: 'Segmenter Forward Pass (CPU)',
    metric: 'Median CPU Latency (i5-13420H)',
    value: resultsData.segmenter_latency.value,
    ci: `p95 ${resultsData.segmenter_latency.p95}`,
    split: 'ONNX Runtime CPUExecutionProvider',
    method: '30 runs after 5 warmups',
    caveat: resultsData.segmenter_latency.caveat,
  },
  {
    task: 'Full Case End-to-End CPU Run',
    metric: 'Upload + Vision + LLM + PDF',
    value: `${(resultsData.case_timings.total_ms / 1000).toFixed(2)} s`,
    ci: `LLM ${(resultsData.case_timings.narrative_ms / 1000).toFixed(2)} s | Vision ${(resultsData.case_timings.analysis_ms / 1000).toFixed(2)} s`,
    split: `${resultsData.case_timings.representative_case} (${resultsData.case_timings.measured_date})`,
    method: 'CPU-only ONNX + CPU qwen2.5:3b',
    caveat: resultsData.case_timings.source,
  },
  {
    task: 'Narrative Completeness Rule Gate',
    metric: 'First-Attempt Pass (qwen2.5:3b)',
    value: resultsData.narrative_synthesis.value,
    ci: resultsData.narrative_synthesis.wilson_ci_95,
    split: resultsData.narrative_synthesis.dataset_split,
    method: 'Deterministic regex + entity gate',
    caveat: resultsData.narrative_synthesis.caveat,
  },
];

const MODEL_CARDS = [
  {
    name: 'dentex_yolov8n_seg_static_qdq_int8.onnx',
    role: 'Primary Pathology Instance Segmenter',
    format: 'ONNX Static QDQ INT8',
    size: '6.89 MB (7,229,174 B)',
    licence: 'AGPL-3.0 training codebase / DENTEX CC BY 4.0',
    sha256: 'b91e74c837d7773f87de7b258813b4f290b36d4d5938d3c670a91333f3f91675',
    metric: '0.4253 Mask mAP50 vs ONNX FP32 baseline 0.4420 (-0.0167) on n=689 val instances',
    notes: 'Seg head excluded from QDQ quantization to prevent dynamic-INT8 mask collapse (0.0820). FP32 fallback (dentex_yolov8n_seg_best.onnx, 13.16 MB) retained for comparison.',
  },
  {
    name: 'dentex_fdi_yolov8s_best.onnx',
    role: 'Anatomical Tooth Indexer (FDI 11–48)',
    format: 'ONNX FP32 · 960×960',
    size: '42.92 MB (45,004,985 B)',
    licence: 'AGPL-3.0 training codebase / DENTEX CC BY 4.0',
    sha256: '6d3f87d15e8fb2e588c404b24936c90a88f52d45488cdcff423dc86152e04f6d',
    metric: '94.87% Exact FDI Accuracy (95% Wilson CI: 93.98% – 95.64%, n=2,729 teeth)',
    notes: 'Paired with deterministic quadrant deduplication post-processing. Lowest per-position accuracy occurs on 2nd molars (91.33%).',
  },
  {
    name: 'qwen2.5:3b (via Local Ollama)',
    role: 'Pre-Authorization Narrative Drafter (Sections 5 & 7)',
    format: 'GGUF · 127.0.0.1:11434',
    size: '~1.93 GB',
    licence: 'Qwen Research License Agreement (Non-Commercial; ollama show qwen2.5:3b --license)',
    sha256: 'Verified locally via Ollama daemon manifest',
    metric: '86.0% first-attempt checker pass (95% Wilson CI: 73.81% – 93.05%, n=50); 100.0% post-gate completeness',
    notes: 'Academic/non-commercial licence. Commercial clinical deployment requires re-licensing or replacement with a permissive weight. CPU median latency 25.95 s (3.16 s GPU).',
  },
];

const IOPA_MODEL_CARDS = [
  {
    name: 'denpar_yolov8n_pose_960_fp32.onnx',
    role: 'IOPA Bone-Level Keypoint Pose Model',
    format: 'ONNX FP32 · 960×960',
    size: '12.40 MB (13,003,359 B)',
    licence: 'DenPAR CC BY 4.0 (Rasnayaka et al., Scientific Data 12, 1615, 2025) / Ultralytics AGPL-3.0',
    sha256: 'b41ee3e1dd22d24457d7aa926bb8c20aef73a67fa873d0c8885de4fe62106428',
    metric: '5.882% MAE (clustered 95% CI 5.185–6.662%), 76.63% stage acc (n=599 DenPAR test sides)',
    notes: '5 keypoints (CEJ L/R, crest L/R, apex); abstains below 0.65 conf (6.99% abstention).',
  },
  {
    name: 'rct_pearl_yolov8n_seg_640_fp32.onnx',
    role: 'IOPA Root Canal Instance Segmenter',
    format: 'ONNX FP32 · 640×640',
    size: '13.16 MB (13,796,567 B)',
    licence: 'RCT-PEARL CC BY 4.0 (Zenodo 24033967) / Ultralytics AGPL-3.0',
    sha256: '1d61639b4a62f7f217fa6ad0edeb8077474440bcdb3c58a04fae2b3cc26f0f77',
    metric: '0.9058 (.pt) / 0.9110 (FP32 ONNX) Mask mAP50 (n=196 RCT-PEARL test images)',
    notes: 'Selected on validation Mask mAP50 (0.9528 vs 0.9441 s-seg). Outputs real polygons for treated_tooth and root_filling.',
  },
  {
    name: 'rct_filling_quality_resnet18_fp32.onnx',
    role: 'IOPA Filling Quality Attribute Classifier',
    format: 'ONNX FP32 · 224×224',
    size: '42.63 MB (44,702,699 B)',
    licence: 'torchvision code BSD-3-Clause; weights initialised from ImageNet-pretrained weights, ImageNet terms: non-commercial research; RCT-PEARL CC BY 4.0',
    sha256: '801101701f682e852567f2868b92b93b080645d1225fc47e7ac901675540e890',
    metric: 'E2E n-seg: obturation_length_inadequate F1 0.7596 (lift +0.1442); voids_present F1 0.5477 (borderline, n=315)',
    notes: 'Lateral adaptation and coronal restoration failed the end-to-end display gate and are not shown.',
  },
];

const FAQ_ITEMS = [
  {
    q: 'Is DENTRACE cleared or certified as a medical device?',
    a: 'No. DENTRACE is an academic research prototype developed by Team XYNPASE at GLA University. It has no FDA 510(k)/De Novo clearance, CE mark, or EU MDR certification. All outputs must carry "Draft for dentist review. Not a diagnosis." and require sign-off by a licensed dentist.',
  },
  {
    q: 'Does any radiograph, patient name, or clinical text leave this machine?',
    a: 'No. Static files, FastAPI API endpoints, ONNX Runtime inference, SQLite persistence, and the Ollama language model all execute on 127.0.0.1. Response headers enforce Content-Security-Policy connect-src \'self\'.',
  },
  {
    q: 'What does DICOM anonymization modify on upload?',
    a: 'In backend/storage/file_manager.py, DICOM uploads run remove_private_tags() and overwrite 18 standard identity tags (PatientName, PatientID, PatientBirthDate, OperatorsName, ReferringPhysicianName, etc.) to ANONYMIZED. It also checks the BurnedInAnnotation header tag to warn if embedded pixels may contain text, while preserving pixel buffers.',
  },
  {
    q: 'How do Mask mAP50 scores relate between PyTorch and ONNX checkpoints?',
    a: 'Evaluating the exact same 141 DENTEX validation images (689 instances) yields 0.4431 Mask mAP50 in PyTorch FP32, 0.4420 in exported ONNX FP32 baseline, and 0.4253 in Static QDQ INT8 (-0.0167 drop vs ONNX FP32). Epoch 25 during training had logged 0.4460 before export.',
  },
  {
    q: 'Why does periapical lesion sensitivity stay at 0.1402 Mask mAP50?',
    a: 'Only 32 validation instances existed in the DENTEX 4-class split for periapical lesions, and subtle root-apex radiolucencies are hard to isolate at OPG resolution. Additionally, 0 of the 3 bundled sample radiographs include a periapical example.',
  },
  {
    q: 'Does DENTRACE ever retrain itself automatically from clinician feedback?',
    a: 'No. Confirming, dismissing, or correcting findings records local entries in feedback_events only. Exporting anonymized YOLO data and running candidate fine-tuning with the DENTEX regression gate are manual offline CLI steps documented in docs/FEEDBACK_LOOP.md.',
  },
  {
    q: 'Why are alveolar bone loss and root-canal detection not part of the OPG headline metric?',
    a: 'DENTEX lacks CEJ and crestal bone annotations, so bone loss is not detected on OPG (root-canal flags on OPG are rule-based only). Dedicated bone-level and root-canal models are provided in the optional IOPA module.',
  },
  {
    q: 'What happens if the local SQLite database or hard drive needs clearing?',
    a: 'Calling DELETE /api/v1/studies/{study_id}?hard_delete=true cascade-deletes SQLite child findings, feedback_events, and reports and removes stored radiograph files on disk. Note that data/dentrace.db is not encrypted at rest by default — OS-level BitLocker/FileVault disk encryption is recommended.',
  },
  {
    q: 'Can this run on commercial hospital networks under the bundled model licences?',
    a: 'Not without re-licensing. Both qwen2.5:3b (Qwen Research License Agreement, non-commercial) and the Ultralytics training pipeline (AGPL-3.0) carry non-commercial or copyleft terms. See /licences for full inventory.',
  },
];

/* -------------------------------------------------------------------------
   Subcomponent A: 2,729-Square Dot Mosaic Canvas (One-shot fill on enter)
   ------------------------------------------------------------------------- */
const DotMosaicChart: React.FC = () => {
  const { theme } = useTheme();
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [entered, setEntered] = useState(false);

  useEffect(() => {
    const c = canvasRef.current;
    if (!c) return;
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced) {
      setEntered(true);
      return;
    }
    const obs = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          setEntered(true);
          obs.disconnect();
        }
      },
      { threshold: 0.25 }
    );
    obs.observe(c);
    return () => obs.disconnect();
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const total = resultsData.fdi_numbering.n; // 2,729
    const exact = resultsData.fdi_numbering.exact_count; // 2,589
    const cols = 78;
    const rows = Math.ceil(total / cols); // 35
    const cell = 10;
    const gap = 3;
    const w = cols * (cell + gap);
    const h = rows * (cell + gap);

    canvas.width = w;
    canvas.height = h;

    const isDark = theme === 'dark';
    const primary = isDark ? '#5CCBC6' : '#0C5C63';
    const signal = isDark ? '#FF8F70' : '#B3361F';
    const idleCol = isDark ? '#1A2D33' : '#DCE5E6';

    const drawGrid = (limit: number) => {
      ctx.clearRect(0, 0, w, h);
      for (let i = 0; i < total; i++) {
        const col = i % cols;
        const row = Math.floor(i / cols);
        const x = col * (cell + gap) + 1;
        const y = row * (cell + gap) + 1;

        if (i >= limit) {
          ctx.fillStyle = idleCol;
          ctx.fillRect(x, y, cell - 2, cell - 2);
        } else if (i < exact) {
          ctx.fillStyle = primary;
          ctx.fillRect(x, y, cell - 2, cell - 2);
        } else {
          ctx.strokeStyle = signal;
          ctx.lineWidth = 1.6;
          ctx.strokeRect(x + 0.8, y + 0.8, cell - 3.6, cell - 3.6);
        }
      }
    };

    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (!entered) {
      drawGrid(0);
      return;
    }
    if (reduced) {
      drawGrid(total);
      return;
    }

    let start: number | null = null;
    let raf = 0;
    const dur = 900;
    const step = (ts: number) => {
      if (start === null) start = ts;
      const t = Math.min(1, (ts - start) / dur);
      const eased = 1 - Math.pow(1 - t, 2);
      drawGrid(Math.round(eased * total));
      if (t < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [entered, theme]);

  return (
    <figure className="validation-hero-mosaic card-surface">
      <div className="mosaic-top-row">
        <div>
          <span className="mono-meta">HELD-OUT DENTEX FDI ACCURACY &middot; N=2,729 TEETH</span>
          <h3 className="mosaic-headline">
            2,589 of 2,729 teeth numbered correctly ({resultsData.fdi_numbering.value}, 95% CI 93.98 to 95.64)
          </h3>
        </div>
        <div className="mosaic-key mono">
          <span className="mosaic-key-item">
            <span className="mosaic-dot-solid" /> Exact FDI ({resultsData.fdi_numbering.exact_count})
          </span>
          <span className="mosaic-key-item">
            <span className="mosaic-dot-outline" /> Misnumbered ({resultsData.fdi_numbering.n - resultsData.fdi_numbering.exact_count})
          </span>
        </div>
      </div>

      <canvas
        ref={canvasRef}
        className="mosaic-canvas"
        aria-label="Dot mosaic of 2,729 ground-truth test teeth: 2,589 filled squares indicate exact FDI match (94.87%, 95% CI 93.98 to 95.64) and 140 outlined squares indicate mismatches."
      />

      <figcaption className="mosaic-caption">
        <div className="how-to-read">
          <strong>How to read this:</strong> Each square represents one annotated tooth across 96 test radiographs; solid teal blocks were assigned the exact right two-digit FDI number, while the final 140 hollow frames were shifted or missed.
        </div>
        <div className="mono-meta" style={{ marginTop: '6px' }}>
          {resultsData.fdi_numbering.dataset_split}. {resultsData.fdi_numbering.caveat}
        </div>
      </figcaption>
    </figure>
  );
};

/* -------------------------------------------------------------------------
   Subcomponent B: 32-Tooth Odontogram Heat Map Shaded by Position P1..P8
   ------------------------------------------------------------------------- */
const UPPER_ARCH = [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28];
const LOWER_ARCH = [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38];

const PositionOdontogramHeatmap: React.FC = () => {
  const { theme } = useTheme();
  const isDark = theme === 'dark';
  const posAcc = resultsData.fdi_numbering.per_position_accuracy;

  const getPosAcc = (fdi: number): number => {
    const posIdx = (fdi % 10) - 1;
    return posAcc[posIdx]?.accuracy ?? 95;
  };

  // Map 91.0% .. 99.0% into distinct visible opacity steps on primary teal
  const accToFillOpacity = (acc: number): number => {
    const norm = Math.max(0, Math.min(1, (acc - 91.0) / 8.0));
    return 0.16 + norm * 0.78;
  };

  return (
    <figure className="chart-card">
      <div className="chart-head">
        <div>
          <h3>Odontogram Heat Map by Tooth Position (P1&ndash;P8)</h3>
          <span className="mono-meta">Per tooth position across 96 OPGs, not per individual tooth</span>
        </div>
        <div className="heat-scale mono">
          <span>91.3% (P7)</span>
          <span className="heat-ramp" aria-hidden="true" />
          <span>98.9% (P1)</span>
        </div>
      </div>

      <svg
        viewBox="0 0 640 198"
        className="clinical-chart-svg"
        role="img"
        aria-label="32-tooth schematic odontogram shaded by FDI numbering accuracy per position P1 through P8. Weakest positions are P6 first molars (92.36%) and P7 second molars (91.33%)."
      >
        {UPPER_ARCH.map((fdi, i) => {
          const acc = getPosAcc(fdi);
          const pos = fdi % 10;
          const isWeak = pos === 6 || pos === 7;
          const x = 18 + i * 38;
          return (
            <g key={`hm-u-${fdi}`}>
              <rect
                x={x}
                y="24"
                width="30"
                height="48"
                rx="4"
                fill="var(--primary)"
                fillOpacity={accToFillOpacity(acc)}
                stroke={isWeak ? 'var(--signal)' : 'var(--border-ui)'}
                strokeWidth={isWeak ? '1.8' : '1'}
              />
              <text x={x + 15} y="16" textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill={isWeak ? 'var(--signal)' : 'var(--muted)'}>
                {fdi}
              </text>
              <text x={x + 15} y="53" textAnchor="middle" fontSize="9.5" fontWeight="600" fontFamily="var(--font-mono)" fill={acc > 96 && !isDark ? '#FFFFFF' : 'var(--ink)'}>
                {acc.toFixed(0)}%
              </text>
            </g>
          );
        })}

        {LOWER_ARCH.map((fdi, i) => {
          const acc = getPosAcc(fdi);
          const pos = fdi % 10;
          const isWeak = pos === 6 || pos === 7;
          const x = 18 + i * 38;
          return (
            <g key={`hm-l-${fdi}`}>
              <rect
                x={x}
                y="98"
                width="30"
                height="48"
                rx="4"
                fill="var(--primary)"
                fillOpacity={accToFillOpacity(acc)}
                stroke={isWeak ? 'var(--signal)' : 'var(--border-ui)'}
                strokeWidth={isWeak ? '1.8' : '1'}
              />
              <text x={x + 15} y="162" textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill={isWeak ? 'var(--signal)' : 'var(--muted)'}>
                {fdi}
              </text>
              <text x={x + 15} y="126" textAnchor="middle" fontSize="9.5" fontWeight="600" fontFamily="var(--font-mono)" fill={acc > 96 && !isDark ? '#FFFFFF' : 'var(--ink)'}>
                {acc.toFixed(0)}%
              </text>
            </g>
          );
        })}

        <text x="18" y="186" fontSize="10" fontFamily="var(--font-mono)" fill="var(--signal)">
          Outlined = weakest positions: P6 1st molars (92.36%), P7 2nd molars (91.33%)
        </text>
      </svg>

      <figcaption className="how-to-read">
        <strong>How to read this:</strong> Higher saturation / brighter primary teal on the ramp indicates higher accuracy (P1 centrals 98.93% vs P7 second molars 91.33%); orange outlines flag first and second molars (P6/P7) where adjacent crowns are easiest to swap. Definition: exact FDI accuracy among matched ground-truth teeth at each position P1&ndash;P8 across 96 DENTEX test OPGs (n=2,729 teeth).
      </figcaption>
    </figure>
  );
};

/* -------------------------------------------------------------------------
   Main Validation Section § 07
   ------------------------------------------------------------------------- */
export const Section07Validation: React.FC = () => {
  const secRef = useRef<HTMLElement>(null);
  const [animReady, setAnimReady] = useState(false);

  useEffect(() => {
    const el = secRef.current;
    if (!el) return;
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced) {
      setAnimReady(true);
      return;
    }
    const obs = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          setAnimReady(true);
          obs.disconnect();
        }
      },
      { threshold: 0.12 }
    );
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  const segClasses = [
    { name: 'Impacted Tooth', n: resultsData.pathology_segmentation.per_class_instances.impacted_tooth, val: 0.8423, weak: false },
    { name: 'Deep Caries', n: resultsData.pathology_segmentation.per_class_instances.deep_caries, val: 0.3997, weak: false },
    { name: 'Caries', n: resultsData.pathology_segmentation.per_class_instances.caries, val: 0.3189, weak: true },
    { name: 'Periapical Lesion', n: resultsData.pathology_segmentation.per_class_instances.periapical_lesion, val: 0.1402, weak: true },
  ];

  const ct = resultsData.case_timings;
  const uploadPct = (ct.upload_ms / ct.total_ms) * 100;
  const analysisPct = (ct.analysis_ms / ct.total_ms) * 100;
  const narrativePct = (ct.narrative_ms / ct.total_ms) * 100;
  const pdfPct = (ct.pdf_ms / ct.total_ms) * 100;

  return (
    <section ref={secRef} id="validation" className="band band-bg">
      <div className="container-v4">
        <div className="section-head">
          <span className="section-kicker mono">&sect; 07 &middot; VALIDATION &amp; MEASURED BENCHMARKS</span>
          <h2>Benchmarks mapped onto tooth &amp; arch anatomy</h2>
          <p className="section-lead">
            Measured on held-out DENTEX, DenPAR, and RCT-PEARL splits on localhost CPU. Prospective clinic validation is pending.
          </p>
        </div>

        <div className="charts-grid" style={{ alignItems: 'stretch' }}>
          {/* 1. Panoramic Dental Arch Validation Graphic (OPG) */}
          <figure className="chart-card" style={{ display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
            <div className="chart-head">
              <div>
                <h3>Panoramic Arch Benchmarks (OPG)</h3>
                <span className="mono-meta">DENTEX test (2,729 teeth) &amp; val (141 OPGs, 689 instances)</span>
              </div>
            </div>

            <svg
              viewBox="0 0 560 300"
              className="clinical-chart-svg"
              role="img"
              aria-label="Panoramic dental arch graphic showing 94.87% exact FDI indexing across 32 teeth and per-class INT8 Mask mAP50 mapped onto tooth anatomy."
            >
              {/* Upper & Lower Arch Baseline Arcs */}
              <path d="M 48,118 Q 280,26 512,118" fill="none" stroke="var(--rule)" strokeWidth="1.2" strokeDasharray="4 3" />
              <path d="M 56,164 Q 280,256 504,164" fill="none" stroke="var(--rule)" strokeWidth="1.2" strokeDasharray="4 3" />

              {/* 16 Upper + 16 Lower Stylized Teeth */}
              {Array.from({ length: 16 }).map((_, i) => {
                const t = i / 15;
                const x = 58 + t * 444;
                const arcOffset = Math.sin(t * Math.PI) * 42;
                const uY = 108 - arcOffset;
                const lY = 166 + arcOffset;
                const isImpacted = i === 15; // #28
                const isDeepCaries = i === 1; // #47
                const isCaries = i === 13; // #36
                const isPeriapical = i === 3; // #45
                return (
                  <g key={i}>
                    <rect
                      x={x - 9}
                      y={uY - 14}
                      width="18"
                      height="26"
                      rx="6"
                      fill={isImpacted ? 'rgba(204, 121, 167, 0.25)' : 'var(--tint)'}
                      stroke={isImpacted ? '#CC79A7' : 'var(--primary)'}
                      strokeWidth={isImpacted ? '1.8' : '1.1'}
                      transform={isImpacted ? `rotate(-24 ${x} ${uY})` : undefined}
                    />
                    <rect
                      x={x - 9}
                      y={lY - 12}
                      width="18"
                      height="26"
                      rx="6"
                      fill={
                        isDeepCaries
                          ? 'rgba(213, 94, 0, 0.22)'
                          : isCaries
                          ? 'rgba(230, 159, 0, 0.22)'
                          : isPeriapical
                          ? 'rgba(86, 180, 233, 0.24)'
                          : 'var(--tint)'
                      }
                      stroke={
                        isDeepCaries
                          ? '#D55E00'
                          : isCaries
                          ? '#E69F00'
                          : isPeriapical
                          ? '#56B4E9'
                          : 'var(--primary)'
                      }
                      strokeWidth={isDeepCaries || isCaries || isPeriapical ? '1.8' : '1.1'}
                    />
                  </g>
                );
              })}

              {/* Center FDI Callout Badge */}
              <rect x="170" y="108" width="220" height="62" rx="8" fill="var(--surface)" stroke="var(--primary)" strokeWidth="1.4" />
              <text x="280" y="131" textAnchor="middle" fontSize="18" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--primary)">
                {resultsData.fdi_numbering.value} FDI
              </text>
              <text x="280" y="148" textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--ink)">
                2,589 / 2,729 teeth (CI 93.98–95.64%)
              </text>
              <text x="280" y="162" textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--muted)">
                Recall {resultsData.fdi_numbering.recall_iou_04} @ IoU&ge;0.4 &middot; 4.49 s CPU
              </text>

              {/* 4 Anatomical Class Callout Pills */}
              <rect x="14" y="226" width="124" height="58" rx="6" fill="var(--surface)" stroke="#CC79A7" strokeWidth="1.2" />
              <text x="76" y="246" textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--ink)">Impacted Tooth</text>
              <text x="76" y="263" textAnchor="middle" fontSize="13" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--primary)">0.8423</text>
              <text x="76" y="276" textAnchor="middle" fontSize="8.5" fontFamily="var(--font-mono)" fill="var(--muted)">mAP50 &middot; n=109</text>

              <rect x="148" y="226" width="124" height="58" rx="6" fill="var(--surface)" stroke="#D55E00" strokeWidth="1.2" />
              <text x="210" y="246" textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--ink)">Deep Caries</text>
              <text x="210" y="263" textAnchor="middle" fontSize="13" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--primary)">0.3997</text>
              <text x="210" y="276" textAnchor="middle" fontSize="8.5" fontFamily="var(--font-mono)" fill="var(--muted)">mAP50 &middot; n=121</text>

              <rect x="282" y="226" width="124" height="58" rx="6" fill="var(--surface)" stroke="#E69F00" strokeWidth="1.2" />
              <text x="344" y="246" textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--ink)">Caries</text>
              <text x="344" y="263" textAnchor="middle" fontSize="13" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--signal)">0.3189</text>
              <text x="344" y="276" textAnchor="middle" fontSize="8.5" fontFamily="var(--font-mono)" fill="var(--muted)">mAP50 &middot; n=427</text>

              <rect x="416" y="226" width="130" height="58" rx="6" fill="var(--surface)" stroke="#56B4E9" strokeWidth="1.2" />
              <text x="481" y="246" textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--ink)">Periapical Lesion</text>
              <text x="481" y="263" textAnchor="middle" fontSize="13" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--signal)">0.1402</text>
              <text x="481" y="276" textAnchor="middle" fontSize="8.5" fontFamily="var(--font-mono)" fill="var(--muted)">mAP50 &middot; n=32</text>
            </svg>

            <figcaption className="how-to-read">
              Overall INT8 Mask mAP50: <strong>{resultsData.pathology_segmentation.value}</strong> (FP32 ONNX: {resultsData.pathology_segmentation.baseline_fp32_onnx_map50}, {ct.segmenter_forward_ms} ms forward pass) &middot; Narrative checker: <strong>{resultsData.narrative_synthesis.value}</strong> first-attempt, <strong>100%</strong> post-gate (n=50).
            </figcaption>
          </figure>

          {/* 2. Periapical Tooth Cross-Section Validation Graphic (IOPA) */}
          <figure className="chart-card" style={{ display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
            <div className="chart-head">
              <div>
                <h3>Periapical Tooth Benchmarks (IOPA)</h3>
                <span className="mono-meta">DenPAR (n=599 sides) &amp; RCT-PEARL (n=196 imgs) &middot; CPU FP32</span>
              </div>
            </div>

            <svg
              viewBox="0 0 560 300"
              className="clinical-chart-svg"
              role="img"
              aria-label="Anatomical tooth cross-section showing CEJ, bone crest, and apex landmarks with 5.882% bone-level MAE, 76.63% stage accuracy, 0.9110 RCT Mask mAP50, and 0.7596 obturation-length F1."
            >
              {/* Alveolar Bone Background */}
              <path d="M 40,152 L 154,152 L 154,280 L 40,280 Z" fill="var(--tint)" stroke="var(--rule)" strokeWidth="1" />
              <path d="M 278,158 L 368,158 L 368,280 L 278,280 Z" fill="var(--tint)" stroke="var(--rule)" strokeWidth="1" />

              {/* Anatomical Molar / Premolar Cross-Section */}
              <path
                d="M 164,56 C 164,34 268,34 268,56 C 276,82 272,110 264,122 L 266,246 C 266,262 246,262 240,240 L 222,172 L 210,172 L 192,240 C 186,262 166,262 166,246 L 168,122 C 160,110 156,82 164,56 Z"
                fill="var(--surface)"
                stroke="var(--ink)"
                strokeWidth="1.6"
              />
              {/* Root Canal Filling Polygons (RCT-PEARL) */}
              <path d="M 184,110 L 200,110 L 184,238 L 176,238 Z" fill="rgba(230, 159, 0, 0.45)" stroke="#E69F00" strokeWidth="1.4" />
              <path d="M 232,110 L 248,110 L 256,238 L 248,238 Z" fill="rgba(230, 159, 0, 0.45)" stroke="#E69F00" strokeWidth="1.4" />

              {/* CEJ, Crest & Apex Landmarks */}
              <circle cx="168" cy="122" r="5" fill="#22C55E" stroke="var(--ink)" strokeWidth="1.2" />
              <circle cx="164" cy="152" r="5" fill="#F97316" stroke="var(--ink)" strokeWidth="1.2" />
              <line x1="150" y1="122" x2="150" y2="152" stroke="var(--primary)" strokeWidth="2.4" />
              <circle cx="179" cy="248" r="5" fill="#D946EF" stroke="var(--ink)" strokeWidth="1.2" />

              {/* Landmark Legend inside SVG */}
              <circle cx="54" cy="46" r="4" fill="#22C55E" />
              <text x="64" y="50" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--ink)">CEJ</text>
              <circle cx="54" cy="64" r="4" fill="#F97316" />
              <text x="64" y="68" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--ink)">Bone crest</text>
              <circle cx="54" cy="82" r="4" fill="#D946EF" />
              <text x="64" y="86" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--ink)">Root apex</text>

              {/* Right-Side Clinical Metric Cards */}
              <rect x="368" y="24" width="184" height="74" rx="7" fill="var(--surface)" stroke="var(--primary)" strokeWidth="1.3" />
              <text x="378" y="43" fontSize="10" fontWeight="700" fill="var(--ink)">Bone-Level MAE</text>
              <text x="378" y="65" fontSize="16" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--primary)">
                {resultsData.iopa.bone_level.test_mae_pct}%
              </text>
              <text x="378" y="80" fontSize="8.2" fontFamily="var(--font-mono)" fill="var(--muted)">
                CI {resultsData.iopa.bone_level.test_mae_ci95_clustered.join('–')}% &middot; {resultsData.iopa.bone_level.stage_accuracy_pct}% stage
              </text>
              <text x="378" y="92" fontSize="8.2" fontFamily="var(--font-mono)" fill="var(--muted)">
                {resultsData.iopa.bone_level.abstention_rate_pct}% abstained (n=599)
              </text>

              <rect x="368" y="110" width="184" height="68" rx="7" fill="var(--surface)" stroke="#E69F00" strokeWidth="1.3" />
              <text x="378" y="129" fontSize="10" fontWeight="700" fill="var(--ink)">RCT Polygon Mask</text>
              <text x="378" y="151" fontSize="16" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--primary)">
                {resultsData.iopa.rct_segmentation.mask_map50_onnx_fp32}
              </text>
              <text x="378" y="167" fontSize="8.2" fontFamily="var(--font-mono)" fill="var(--muted)">
                Mask mAP50 (FP32 &middot; .pt {resultsData.iopa.rct_segmentation.mask_map50_pt})
              </text>

              <rect x="368" y="190" width="184" height="84" rx="7" fill="var(--surface)" stroke="var(--border-ui)" strokeWidth="1.2" />
              <text x="378" y="209" fontSize="10" fontWeight="700" fill="var(--ink)">Advisory Display Gate</text>
              <text x="378" y="226" fontSize="8.8" fontFamily="var(--font-mono)" fill="var(--primary)">
                Obturation F1: {resultsData.iopa.filling_quality_advisory_e2e.obturation_length_inadequate.e2e_f1} (+0.14)
              </text>
              <text x="378" y="241" fontSize="8.5" fontFamily="var(--font-mono)" fill="var(--muted)">
                Voids F1: {resultsData.iopa.filling_quality_advisory_e2e.voids_present.e2e_f1} (borderline)
              </text>
              <text x="378" y="256" fontSize="8.2" fontFamily="var(--font-mono)" fill="var(--signal)">
                Lateral &amp; coronal: gated off
              </text>
              <text x="378" y="268" fontSize="8.2" fontFamily="var(--font-mono)" fill="var(--muted)">
                CPU pipeline: {(resultsData.iopa.full_pipeline_latency_cpu.full_pipeline_median_ms / 1000).toFixed(2)} s
              </text>
            </svg>

            <figcaption className="how-to-read">
              Abstains below 0.65 keypoint confidence ({resultsData.iopa.bone_level.abstention_rate_pct}% test sides). Only obturation-length &amp; borderline voids advisories pass the display gate.
            </figcaption>
          </figure>
        </div>
      </div>
    </section>
  );
};

export const Section08ModelCards: React.FC = () => {
  return (
    <section id="models" className="band band-surface">
      <div className="container-v4">
        <div className="section-head">
          <span className="section-kicker mono">&sect; 08 &middot; MODEL INVENTORY</span>
          <h2>Shipped default models &amp; optional IOPA module</h2>
          <p className="section-lead">
            Exact weights verified locally via SHA-256. Click any model specification to inspect checksums, licences, and training caveats.
          </p>
        </div>

        <div className="models-grid">
          {MODEL_CARDS.map((m) => (
            <details key={m.name} className="model-card">
              <summary className="model-card-summary">
                <div className="model-card-top">
                  <span className="model-role mono">{m.role}</span>
                  <span className="model-size mono">{m.size}</span>
                </div>
                <h3 className="model-name mono">{m.name}</h3>
                <p className="model-metric">{m.metric}</p>
                <span className="model-expand-hint mono">Inspect SHA-256 &amp; licence &darr;</span>
              </summary>
              <div className="model-card-body">
                <dl className="model-dl">
                  <div><dt>Format</dt><dd className="mono">{m.format}</dd></div>
                  <div><dt>Licence</dt><dd className="mono">{m.licence}</dd></div>
                  <div><dt>SHA-256</dt><dd className="mono break-all">{m.sha256}</dd></div>
                  <div><dt>Engineering Note</dt><dd>{m.notes}</dd></div>
                </dl>
              </div>
            </details>
          ))}
        </div>

        <h3 style={{ marginTop: '28px', marginBottom: '12px', fontSize: '15px', fontWeight: 700 }}>
          IOPA module (optional download)
        </h3>
        <div className="models-grid">
          {IOPA_MODEL_CARDS.map((m) => (
            <details key={m.name} className="model-card">
              <summary className="model-card-summary">
                <div className="model-card-top">
                  <span className="model-role mono">{m.role}</span>
                  <span className="model-size mono">{m.size}</span>
                </div>
                <h3 className="model-name mono">{m.name}</h3>
                <p className="model-metric">{m.metric}</p>
                <span className="model-expand-hint mono">Inspect SHA-256 &amp; licence &darr;</span>
              </summary>
              <div className="model-card-body">
                <dl className="model-dl">
                  <div><dt>Format</dt><dd className="mono">{m.format}</dd></div>
                  <div><dt>Licence</dt><dd className="mono">{m.licence}</dd></div>
                  <div><dt>SHA-256</dt><dd className="mono break-all">{m.sha256}</dd></div>
                  <div><dt>Engineering Note</dt><dd>{m.notes}</dd></div>
                </dl>
              </div>
            </details>
          ))}
        </div>

        <details className="disclosure-box" style={{ marginTop: '20px' }}>
          <summary className="disclosure-summary">
            Secondary checkpoint in repository (best.onnx box screener)
          </summary>
          <div className="disclosure-body">
            <ul>
              <li>
                <strong><code>best.onnx</code> (10.11 MB, YOLO11n `liodon` screener):</strong> Secondary bounding-box detector used for multi-model recall support. Outputs bounding boxes only &mdash; explicitly tagged <code>has_mask: false</code> and never presented as pixel masks.
              </li>
            </ul>
            <p style={{ marginTop: '10px' }}>
              See full technical specifications on <Link to="/models" className="text-link">Model Cards (/models)</Link>.
            </p>
          </div>
        </details>
      </div>
    </section>
  );
};

export const Section09PrivacySecurity: React.FC = () => {
  const [bounceCount, setBounceCount] = useState(0);
  const [outboundResult, setOutboundResult] = useState<string>(
    'No outbound test run yet. Local static assets load from 127.0.0.1 only.'
  );
  const [netRows, setNetRows] = useState<NetLogRow[]>([]);

  const refreshPerformanceLog = () => {
    if (typeof performance === 'undefined') return;
    const entries = performance.getEntriesByType('resource') as PerformanceResourceTiming[];
    const parsed: NetLogRow[] = entries.slice(-10).map((e) => {
      let hostClass: 'localhost' | 'external' = 'localhost';
      let displayUrl = e.name;
      try {
        const u = new URL(e.name);
        hostClass = u.hostname === '127.0.0.1' || u.hostname === 'localhost' ? 'localhost' : 'external';
        displayUrl = `${u.host}${u.pathname}`;
      } catch {
        hostClass = 'localhost';
      }
      return {
        url: displayUrl,
        initiator: e.initiatorType || 'fetch',
        durationMs: `${Math.round(e.duration)} ms`,
        hostClass,
      };
    });
    setNetRows(parsed.reverse());
  };

  useEffect(() => {
    refreshPerformanceLog();
    if (typeof PerformanceObserver === 'undefined') return;
    const obs = new PerformanceObserver(() => refreshPerformanceLog());
    try {
      obs.observe({ entryTypes: ['resource'] });
    } catch {
      // Ignore browser variants
    }
    return () => obs.disconnect();
  }, []);

  const handleTestOutbound = async () => {
    setBounceCount((c) => c + 1);
    try {
      await fetch('https://example.com/dentrace-egress-probe', { mode: 'no-cors' });
      setOutboundResult('Unexpected network path allowed — inspect CSP configuration.');
    } catch {
      setOutboundResult('Blocked by Content-Security-Policy (connect-src \'self\') at boundary — 0 bytes sent.');
    }
    refreshPerformanceLog();
  };

  return (
    <section id="privacy" className="band band-bg">
      <div className="container-v4">
        <div className="section-head">
          <span className="section-kicker mono">&sect; 09 &middot; PRIVACY &amp; LOCALHOST ARCHITECTURE</span>
          <h2>Offline execution on 127.0.0.1</h2>
          <p className="section-lead">
            All inference, storage, and drafting run locally on loopback with Content-Security-Policy blocking external egress.
          </p>
        </div>

        <div className="privacy-grid">
          <div className="privacy-diagram-card">
            <div className="privacy-boundary-head mono">
              <span>THIS COMPUTER (127.0.0.1) &mdash; BROWSER &rarr; FASTAPI (:8000) &rarr; ONNX / SQLITE / OLLAMA (:11434)</span>
            </div>
            <div className="privacy-canvas-wrap">
              <Suspense fallback={null}>
                <LazyPrivacyComputerSceneSlot
                  bounceTrigger={bounceCount}
                  onBounceImpact={() => refreshPerformanceLog()}
                />
              </Suspense>
            </div>
            <div className="privacy-diagram-controls">
              <button type="button" className="btn-secondary btn-sm" onClick={handleTestOutbound}>
                Test outbound request (CSP probe)
              </button>
              <span className="mono privacy-probe-msg">{outboundResult}</span>
            </div>
          </div>

          <div className="privacy-log-card">
            <div className="privacy-log-head">
              <span className="mono-meta">LIVE SESSION RESOURCE LOG (<code>PerformanceObserver</code>)</span>
              <span className="mono-meta">
                External calls: {netRows.filter((r) => r.hostClass === 'external').length}
              </span>
            </div>
            <div className="table-scroll-wrap" tabIndex={0} role="region" aria-label="Live PerformanceObserver browser network entries">
              <table className="clinical-table compact-table">
                <thead>
                  <tr>
                    <th>Host &amp; Resource Path</th>
                    <th>Type</th>
                    <th>Time</th>
                  </tr>
                </thead>
                <tbody>
                  {netRows.length === 0 ? (
                    <tr><td colSpan={3} className="mono">No subresources recorded yet.</td></tr>
                  ) : (
                    netRows.map((row, idx) => (
                      <tr key={`${row.url}-${idx}`}>
                        <td className="mono break-all">{row.url}</td>
                        <td className="mono">{row.initiator}</td>
                        <td className="mono">{row.durationMs}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '12px', marginTop: '18px' }}>
          <div className="card-surface" style={{ padding: '14px 16px', borderRadius: '8px', border: '1px solid var(--rule)' }}>
            <div className="mono-meta" style={{ color: 'var(--primary)' }}>LOCAL STORAGE</div>
            <p style={{ margin: '6px 0 0', fontSize: '0.88rem', color: 'var(--ink)' }}>
              SQLite <code>data/dentrace.db</code> (enable OS disk encryption) &amp; <code>hard_delete=true</code> purge.
            </p>
          </div>
          <div className="card-surface" style={{ padding: '14px 16px', borderRadius: '8px', border: '1px solid var(--rule)' }}>
            <div className="mono-meta" style={{ color: 'var(--primary)' }}>DICOM PRIVACY</div>
            <p style={{ margin: '6px 0 0', fontSize: '0.88rem', color: 'var(--ink)' }}>
              Strips private tags &amp; overwrites 18 identity headers to <code>ANONYMIZED</code>.
            </p>
          </div>
          <div className="card-surface" style={{ padding: '14px 16px', borderRadius: '8px', border: '1px solid var(--primary)' }}>
            <div className="mono-meta" style={{ color: 'var(--primary)' }}>NETWORK BOUNDARY</div>
            <p style={{ margin: '6px 0 0', fontSize: '0.88rem', color: 'var(--ink)' }}>
              Loopback <code>127.0.0.1:8000</code> only; CSP enforces <code>connect-src 'self'</code>.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
};

export const Section10Regulatory: React.FC = () => (
  <section id="regulatory" className="band band-surface">
    <div className="container-v4">
      <div className="section-head">
        <span className="section-kicker mono">&sect; 10 &middot; REGULATORY &amp; ACADEMIC BOUNDARY</span>
        <h2>Regulatory and compliance statement</h2>
      </div>
      <div className="reg-grid">
        <div className="reg-card">
          <h3>Academic Decision-Support Status</h3>
          <p>
            DENTRACE is developed exclusively as an academic engineering prototype at GLA University (Team XYNPASE). It has not undergone clinical trials, FDA 510(k)/De Novo review, CE conformity assessment, or EU MDR Class IIa/IIb Software as a Medical Device (SaMD) certification.
          </p>
        </div>
        <div className="reg-card">
          <h3>Mandatory Clinician Authority</h3>
          <p>
            <strong>Draft for dentist review. Not a diagnosis.</strong> No radiographic overlay, FDI tooth assignment, CDT candidate code, or local language model justification constitutes a medical diagnosis, treatment prescription, or payer pre-authorization determination.
          </p>
        </div>
      </div>
    </div>
  </section>
);

export const Section11Faq: React.FC = () => (
  <section id="faq" className="band band-bg">
    <div className="container-v4">
      <div className="section-head">
        <span className="section-kicker mono">&sect; 11 &middot; QUESTIONS &amp; DOCUMENTATION</span>
        <h2>Frequently asked technical &amp; clinical questions</h2>
      </div>
      <div className="faq-list">
        {FAQ_ITEMS.map((item) => (
          <details key={item.q} className="faq-item">
            <summary className="faq-question">{item.q}</summary>
            <div className="faq-answer">{item.a}</div>
          </details>
        ))}
      </div>
    </div>
  </section>
);

export const Section12ClosingCta: React.FC<{ onStartExam: (e?: React.MouseEvent) => void }> = ({
  onStartExam,
}) => (
  <section id="get-started" className="band band-tint">
    <div className="container-v4 closing-cta-inner">
      <div className="closing-copy">
        <span className="section-kicker mono">&sect; 12 &middot; LOCAL WORKSPACE</span>
        <h2>Stage an offline radiograph examination: panoramic or periapical</h2>
        <p>
          Runs locally on <code>127.0.0.1</code> with sample DENTEX / DenPAR / RCT-PEARL radiographs or your own anonymized scans. Every exported Claim Pack requires clinician review.
        </p>
      </div>
      <div className="closing-actions">
        <button type="button" className="btn-primary" onClick={onStartExam}>
          Start examination
        </button>
        <Link to="/clinical-notice" className="btn-secondary">
          Clinical &amp; legal notice
        </Link>
        <Link to="/models" className="btn-secondary">
          Read model cards
        </Link>
      </div>
    </div>
  </section>
);
