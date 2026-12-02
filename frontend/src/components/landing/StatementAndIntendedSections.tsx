// [DENTRACE CODE MAP] frontend/src/components/landing/StatementAndIntendedSections.tsx
//   Role: Clinical scope statement and interactive OPG/IOPA/Bitewing capability matrix.
//   Used by: LandingView.tsx.
//   Uses: data/capability_matrix.json, IntendedArchSceneSlot.tsx.

import React, { Suspense, useEffect, useRef, useState } from 'react';
import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import resultsData from '../../data/results.json';
import capabilityMatrix from '../../data/capability_matrix.json';
import type { IntendedClassKey } from '../3d/scenes/IntendedArchSceneSlot';

gsap.registerPlugin(ScrollTrigger);

const LazyIntendedArchSceneSlot = React.lazy(() =>
  import('../3d/scenes/IntendedArchSceneSlot').then((m) => ({
    default: m.IntendedArchSceneSlot,
  }))
);

type CellState = 'filled' | 'half' | 'empty';

interface MatrixCell {
  state: CellState;
  metric: string;
  source: string;
}

interface MatrixRow {
  key: string;
  label: string;
  opg: MatrixCell;
  iopa: MatrixCell;
  bitewing: MatrixCell;
}

const INTENDED_CLASSES: {
  key: IntendedClassKey;
  label: string;
  map50: string;
  n: number;
  color: string;
}[] = [
  {
    key: 'caries',
    label: 'Caries',
    map50: resultsData.pathology_segmentation.per_class_mask_map50.caries,
    n: resultsData.pathology_segmentation.per_class_instances.caries,
    color: '#E69F00',
  },
  {
    key: 'deep_caries',
    label: 'Deep caries',
    map50: resultsData.pathology_segmentation.per_class_mask_map50.deep_caries,
    n: resultsData.pathology_segmentation.per_class_instances.deep_caries,
    color: '#D55E00',
  },
  {
    key: 'periapical_lesion',
    label: 'Periapical lesion',
    map50: resultsData.pathology_segmentation.per_class_mask_map50.periapical_lesion,
    n: resultsData.pathology_segmentation.per_class_instances.periapical_lesion,
    color: '#56B4E9',
  },
  {
    key: 'impacted_tooth',
    label: 'Impacted tooth',
    map50: resultsData.pathology_segmentation.per_class_mask_map50.impacted_tooth,
    n: resultsData.pathology_segmentation.per_class_instances.impacted_tooth,
    color: '#CC79A7',
  },
];

const MatrixCellIcon: React.FC<{ state: CellState; rowLabel: string; colLabel: string }> = ({
  state,
  rowLabel,
  colLabel,
}) => {
  const statusText =
    state === 'filled'
      ? 'Supported and measured on held-out split'
      : state === 'half'
      ? 'Partial, rule-based, or clinician-entered'
      : 'Not supported';
  return (
    <svg
      width="18"
      height="18"
      viewBox="0 0 18 18"
      aria-label={`${rowLabel} (${colLabel}): ${statusText}`}
      style={{ display: 'block', margin: '0 auto' }}
    >
      {state === 'filled' && (
        <circle cx="9" cy="9" r="6.5" fill="var(--primary)" stroke="var(--primary)" strokeWidth="1.5" />
      )}
      {state === 'half' && (
        <>
          <circle cx="9" cy="9" r="6.5" fill="none" stroke="var(--primary)" strokeWidth="1.5" />
          <path d="M 9,2.5 A 6.5,6.5 0 0,0 9,15.5 Z" fill="var(--primary)" />
        </>
      )}
      {state === 'empty' && (
        <circle cx="9" cy="9" r="6.5" fill="none" stroke="var(--border-ui)" strokeWidth="1.4" />
      )}
    </svg>
  );
};

/* =========================================================================
   01. STATEMENT: Choreographed letter-by-letter serif reveal + swipe + circle
   ========================================================================= */
const STATEMENT_WORDS = [
  { text: 'One', group: 'p1' },
  { text: 'panoramic', group: 'p1' },
  { text: 'X-ray.', group: 'p1' },
  { text: 'Thirty-two', group: 'p1' },
  { text: 'teeth.', group: 'p1' },
  { text: 'DENTRACE', group: 'hl1' },
  { text: 'marks', group: 'hl1' },
  { text: 'what', group: 'hl1' },
  { text: 'it', group: 'hl1' },
  { text: 'finds,', group: 'hl1' },
  { text: 'numbers', group: 'p2' },
  { text: 'every', group: 'p2' },
  { text: 'tooth', group: 'p2' },
  { text: 'and', group: 'p2' },
  { text: 'drafts', group: 'hl2' },
  { text: 'the', group: 'hl2' },
  { text: 'claim', group: 'hl2' },
  { text: 'note.', group: 'hl2' },
];

const DECIDE_WORDS = ['The', 'dentist', 'decides.'];

const renderAnimatedWord = (word: string, keyPrefix: string, charClass: string) => (
  <span className="stmt-word" key={keyPrefix}>
    {word.split('').map((ch, ci) => (
      <span className="stmt-char-clip" key={`${keyPrefix}-c${ci}`}>
        <span className={`stmt-char ${charClass}`}>{ch}</span>
      </span>
    ))}
  </span>
);

export const Section01Statement: React.FC = () => {
  const secRef = useRef<HTMLElement>(null);
  const paraRef = useRef<HTMLParagraphElement>(null);
  const caretRef = useRef<HTMLSpanElement>(null);
  const circlePathRef = useRef<SVGPathElement>(null);

  useEffect(() => {
    const sec = secRef.current;
    const para = paraRef.current;
    const caret = caretRef.current;
    if (!sec || !para) return;

    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const bodyChars = Array.from(sec.querySelectorAll<HTMLElement>('.stmt-char-body'));
    const decideChars = Array.from(sec.querySelectorAll<HTMLElement>('.stmt-char-decide'));
    const allChars = [...bodyChars, ...decideChars];
    const hlSpans = Array.from(sec.querySelectorAll<HTMLElement>('.stmt-hl-bg'));
    const circlePath = circlePathRef.current;

    if (reduced) {
      allChars.forEach((c) => {
        c.style.opacity = '1';
        c.style.transform = 'none';
      });
      hlSpans.forEach((h) => (h.style.transform = 'scaleX(1)'));
      if (circlePath) {
        circlePath.style.strokeDashoffset = '0';
      }
      if (caret) {
        caret.style.opacity = '0';
      }
      return;
    }

    const totalLen = circlePath ? circlePath.getTotalLength() : 460;
    if (circlePath) {
      circlePath.style.strokeDasharray = `${totalLen}`;
      circlePath.style.strokeDashoffset = `${totalLen}`;
    }

    const BODY_STEP = 0.022;
    const DECIDE_STEP = 0.032;
    const bodyDuration = bodyChars.length * BODY_STEP;
    const decideStart = bodyDuration + 0.14;
    const decideDuration = decideChars.length * DECIDE_STEP;
    const circleStart = decideStart + decideDuration + 0.06;

    // Highlight intervals matched directly to typed word spans
    const hl1Start = 33 * BODY_STEP; // "DENTRACE marks what it finds," starts after char index 32
    const hl1Dur = 25 * BODY_STEP;
    const hl2Start = 76 * BODY_STEP; // "drafts the claim note." starts after char index 75
    const hl2Dur = 19 * BODY_STEP;

    let lastCaretIdx = -1;
    const positionCaretAtChar = (idx: number) => {
      if (!caret) return;
      if (idx < 0 || idx >= allChars.length) {
        caret.style.opacity = '0';
        return;
      }
      const chEl = allChars[idx];
      const pRect = para.getBoundingClientRect();
      const cRect = chEl.getBoundingClientRect();
      const x = cRect.right - pRect.left + 2;
      const y = cRect.top - pRect.top + cRect.height * 0.14;
      const h = Math.max(18, cRect.height * 0.72);
      caret.style.height = `${h}px`;
      caret.style.transform = `translate3d(${x}px, ${y}px, 0)`;
    };

    const ctx = gsap.context(() => {
      gsap.set(allChars, { opacity: 0, y: 3, scale: 0.96 });
      gsap.set(hlSpans, { scaleX: 0 });
      if (caret) gsap.set(caret, { opacity: 0 });

      const tl = gsap.timeline({
        scrollTrigger: {
          trigger: sec,
          start: 'top 80%',
          toggleActions: 'play none none reverse',
        },
        onStart: () => {
          lastCaretIdx = -1;
          if (caret) caret.style.opacity = '1';
        },
        onUpdate: () => {
          let activeIdx = -1;
          for (let i = allChars.length - 1; i >= 0; i--) {
            const op = parseFloat(allChars[i].style.opacity || '0');
            if (op > 0.35) {
              activeIdx = i;
              break;
            }
          }
          if (activeIdx !== lastCaretIdx) {
            lastCaretIdx = activeIdx;
            if (activeIdx >= 0) {
              if (caret && tl.time() < circleStart + 0.1) caret.style.opacity = '1';
              positionCaretAtChar(activeIdx);
            } else if (caret) {
              caret.style.opacity = '0';
            }
          }
        },
        onReverseComplete: () => {
          lastCaretIdx = -1;
          if (caret) caret.style.opacity = '0';
        },
      });

      // Sequential letter-by-letter typing for body copy
      tl.to(
        bodyChars,
        {
          opacity: 1,
          y: 0,
          scale: 1,
          duration: 0.04,
          stagger: BODY_STEP,
          ease: 'power1.out',
        },
        0
      );

      // Synced teal highlight behind "DENTRACE marks what it finds,"
      if (hlSpans[0]) {
        tl.to(hlSpans[0], { scaleX: 1, duration: hl1Dur, ease: 'power1.inOut' }, hl1Start);
      }

      // Synced teal highlight behind "drafts the claim note."
      if (hlSpans[1]) {
        tl.to(hlSpans[1], { scaleX: 1, duration: hl2Dur, ease: 'power1.inOut' }, hl2Start);
      }

      // Deliberate typing finish on bold "The dentist decides."
      tl.to(
        decideChars,
        {
          opacity: 1,
          y: 0,
          scale: 1,
          duration: 0.055,
          stagger: DECIDE_STEP,
          ease: 'power2.out',
        },
        decideStart
      );

      // Caret hides cleanly once the final period finishes typing
      if (caret) {
        tl.to(caret, { opacity: 0, duration: 0.18, ease: 'power1.out' }, circleStart);
      }

      // Hand-drawn ink ellipse circles "The dentist decides."
      if (circlePath) {
        tl.to(
          circlePath,
          { strokeDashoffset: 0, duration: 0.56, ease: 'power2.inOut' },
          circleStart
        );
      }
    }, sec);

    return () => ctx.revert();
  }, []);

  return (
    <section ref={secRef} id="statement" className="band band-surface">
      <div className="container-v4 statement-wrap">
        <span className="section-kicker mono">&sect; 01 &middot; CLINICAL ROLE</span>
        <p
          ref={paraRef}
          className="statement-serif"
          aria-label="One panoramic X-ray. Thirty-two teeth. DENTRACE marks what it finds, numbers every tooth and drafts the claim note. The dentist decides."
        >
          <span ref={caretRef} className="stmt-caret" aria-hidden="true" />
          <span aria-hidden="true">
            {STATEMENT_WORDS.slice(0, 5).map((w, i) => (
              <React.Fragment key={`p1-${i}`}>
                {renderAnimatedWord(w.text, `p1-${i}`, 'stmt-char-body')}{' '}
              </React.Fragment>
            ))}
            <span className="stmt-highlight">
              <span className="stmt-hl-bg" aria-hidden="true" />
              {STATEMENT_WORDS.slice(5, 10).map((w, i) => (
                <React.Fragment key={`hl1-${i}`}>
                  {renderAnimatedWord(w.text, `hl1-${i}`, 'stmt-char-body')}
                  {i < 4 ? ' ' : ''}
                </React.Fragment>
              ))}
            </span>{' '}
            {STATEMENT_WORDS.slice(10, 14).map((w, i) => (
              <React.Fragment key={`p2-${i}`}>
                {renderAnimatedWord(w.text, `p2-${i}`, 'stmt-char-body')}{' '}
              </React.Fragment>
            ))}
            <span className="stmt-highlight">
              <span className="stmt-hl-bg" aria-hidden="true" />
              {STATEMENT_WORDS.slice(14, 18).map((w, i) => (
                <React.Fragment key={`hl2-${i}`}>
                  {renderAnimatedWord(w.text, `hl2-${i}`, 'stmt-char-body')}
                  {i < 3 ? ' ' : ''}
                </React.Fragment>
              ))}
            </span>{' '}
            <span className="stmt-decide-wrap">
              <span className="stmt-decide-text">
                {DECIDE_WORDS.map((w, i) => (
                  <React.Fragment key={`dec-${i}`}>
                    {renderAnimatedWord(w, `dec-${i}`, 'stmt-char-decide')}
                    {i < DECIDE_WORDS.length - 1 ? ' ' : ''}
                  </React.Fragment>
                ))}
              </span>
              <svg
                className="stmt-circle-svg"
                viewBox="0 0 400 80"
                preserveAspectRatio="none"
                fill="none"
                aria-hidden="true"
              >
                <path
                  ref={circlePathRef}
                  d="M 8,42 C 8,10 100,4 200,4 C 300,4 392,10 392,40 C 392,70 296,76 198,76 C 98,76 8,68 10,36"
                  stroke="var(--primary)"
                  strokeWidth="2.2"
                  strokeLinecap="round"
                  vectorEffect="non-scaling-stroke"
                />
              </svg>
            </span>
          </span>
        </p>
      </div>
    </section>
  );
};

/* =========================================================================
   02. INTENDED USE: 3D Focused Arch + Generated Capability Matrix
   ========================================================================= */
export const Section02IntendedUse: React.FC = () => {
  const [activeClass, setActiveClass] = useState<IntendedClassKey>('deep_caries');
  const rows = capabilityMatrix.rows as MatrixRow[];
  const [inspectedCell, setInspectedCell] = useState<{
    rowLabel: string;
    colLabel: string;
    cell: MatrixCell;
  }>({
    rowLabel: rows[0].label,
    colLabel: 'Panoramic (OPG)',
    cell: rows[0].opg,
  });

  const activeSpec =
    INTENDED_CLASSES.find((c) => c.key === activeClass) || INTENDED_CLASSES[1];

  return (
    <section id="intended-use" className="band band-bg">
      <div className="container-v4">
        <div className="section-head">
          <span className="section-kicker mono">&sect; 02 &middot; INTENDED USE &amp; CAPABILITY MATRIX</span>
          <h2>Calibrated scope by pathology and modality</h2>
          <p className="section-lead">
            Intended as chairside decision support for licensed dentists. Inspect any class on the 3D arch or hover/focus cells in the modality capability matrix.
          </p>
        </div>

        <div className="intended-visual-grid">
          {/* Left: Interactive 3D Focused Arch + Class Selectors */}
          <div className="intended-3d-panel">
            <div className="intended-selectors" role="tablist" aria-label="Focus 3D arch condition">
              {INTENDED_CLASSES.map((c) => {
                const isSel = c.key === activeClass;
                return (
                  <button
                    key={c.key}
                    type="button"
                    role="tab"
                    aria-selected={isSel}
                    className={`intended-sel-btn ${isSel ? 'is-active' : ''}`}
                    onClick={() => setActiveClass(c.key)}
                  >
                    <span className="marker-dot" style={{ backgroundColor: c.color }} aria-hidden="true" />
                    <span>{c.label}</span>
                  </button>
                );
              })}
            </div>

            <div className="intended-3d-viewport">
              <Suspense fallback={null}>
                <LazyIntendedArchSceneSlot activeClass={activeClass} />
              </Suspense>
            </div>

            <div className="intended-3d-caption mono">
              <span>
                {activeSpec.label} &middot; Mask mAP50 <strong>{activeSpec.map50}</strong> (n={activeSpec.n} val)
              </span>
              <span style={{ color: 'var(--signal)' }}>suspected</span>
            </div>
          </div>

          {/* Right: Generated Capability Matrix */}
          <div className="intended-matrix-panel">
            <div
              className="table-scroll-wrap card-surface"
              tabIndex={0}
              role="region"
              aria-label="Clinical modality capability matrix"
            >
              <table className="clinical-table capability-matrix-table">
                <thead>
                  <tr>
                    <th>Clinical Task / Condition</th>
                    <th className="matrix-col-head">Panoramic (OPG)</th>
                    <th className="matrix-col-head">Periapical (IOPA)</th>
                    <th className="matrix-col-head">Bitewing</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((row) => (
                    <tr key={row.key}>
                      <td className="cell-strong">{row.label}</td>
                      {(
                        [
                          ['opg', 'Panoramic (OPG)'],
                          ['iopa', 'Periapical (IOPA)'],
                          ['bitewing', 'Bitewing'],
                        ] as const
                      ).map(([colKey, colLabel]) => {
                        const cell = row[colKey];
                        return (
                          <td key={colKey} className="matrix-cell-td">
                            <button
                              type="button"
                              className="matrix-cell-btn"
                              aria-label={`${row.label} on ${colLabel}: ${cell.metric}`}
                              onMouseEnter={() => setInspectedCell({ rowLabel: row.label, colLabel, cell })}
                              onFocus={() => setInspectedCell({ rowLabel: row.label, colLabel, cell })}
                              onClick={() => setInspectedCell({ rowLabel: row.label, colLabel, cell })}
                            >
                              <MatrixCellIcon state={cell.state} rowLabel={row.label} colLabel={colLabel} />
                            </button>
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>

              <div className="matrix-inspector mono" aria-live="polite">
                <strong>{inspectedCell.rowLabel} &middot; {inspectedCell.colLabel}:</strong>{' '}
                <span>{inspectedCell.cell.metric}</span>{' '}
                <span className="matrix-source">({inspectedCell.cell.source})</span>
              </div>
            </div>

            <div className="matrix-legend mono">
              <span className="legend-item">
                <MatrixCellIcon state="filled" rowLabel="Legend" colLabel="Filled" /> Supported &amp; measured on held-out split
              </span>
              <span className="legend-item">
                <MatrixCellIcon state="half" rowLabel="Legend" colLabel="Half" /> Partial: rule-based or clinician-entered
              </span>
              <span className="legend-item">
                <MatrixCellIcon state="empty" rowLabel="Legend" colLabel="Empty" /> Not supported
              </span>
            </div>

            <p className="out-of-scope-line mono">
              Out of scope: diagnosis, treatment decisions, paediatric dentition.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
};
