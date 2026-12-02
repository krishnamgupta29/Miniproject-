// [DENTRACE CODE MAP] frontend/src/components/landing/ClinicianFlowAndClaimPack.tsx
//   Role: Clinician-in-control flow and 6-page Claim Pack PDF preview carousel.
//   Used by: LandingView.tsx.
//   Uses: data/claim_pack_manifest.json.

import React, { useEffect, useRef, useState } from 'react';
import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import claimManifest from '../../data/claim_pack_manifest.json';

gsap.registerPlugin(ScrollTrigger);

const CLAIM_PAGE_ANNOTATIONS = [
  {
    page: 1,
    heading: 'Patient & Coverage Record',
    tags: ['Patient ID', 'Study Metadata', 'Mandatory Non-Diagnostic Header'],
    detail:
      'Documents chairside/anonymized identifiers, acquisition date, payer context, chief complaint, and prints "Draft for dentist review. Not a diagnosis."',
  },
  {
    page: 2,
    heading: 'Panoramic OPG & Mask Evidence',
    tags: ['Original + Annotated OPG', 'Mask vs BBox Legend', 'FDI Overlay'],
    detail:
      'Pairs the native panoramic film with deterministic tooth designations and candidate pathology masks so reviewers can inspect lesion contours.',
  },
  {
    page: 3,
    heading: 'Verified Findings & CDT Mapping',
    tags: ['CDT codes for dentist verification', 'Confirmed Only', 'Urgency Tier'],
    detail:
      'Lists only clinician-confirmed findings (dismissed items are omitted), urgency level, and candidate CDT procedure codes for dentist verification.',
  },
  {
    page: 4,
    heading: '3D Spatial Arch Reference',
    tags: ['FDI 11–48 Reference', 'Quadrant Mapping', 'Affected Teeth'],
    detail:
      'Includes an anatomical dental arch view showing involved tooth indices to anchor multi-tooth pre-authorization plans.',
  },
  {
    page: 5,
    heading: 'Medical Necessity Justification Narrative',
    tags: ['Local Ollama qwen2.5:3b', 'Section 5 & 7 JSON', 'Rule-Checked'],
    detail:
      'Editable necessity draft generated locally on 127.0.0.1 and checked by deterministic completeness validators against confirmed facts.',
  },
  {
    page: 6,
    heading: 'Licensed Practitioner Attestation',
    tags: ['Dentist Sign-off Required', 'Audit Summary', 'Final Boundary'],
    detail:
      'Concludes with an explicit practitioner signature block, chronological review ledger counts, and academic non-diagnostic notice.',
  },
];

/* =========================================================================
   05. CLINICIAN IN CONTROL: Honest Offline Feedback & Manual Gate
   ========================================================================= */
export const Section05ClinicianControl: React.FC = () => (
  <section id="clinician-control" className="band band-bg">
    <div className="container-v4">
      <div className="section-head">
        <span className="section-kicker mono">&sect; 05 &middot; CLINICIAN IN CONTROL</span>
        <h2>Dentist review &amp; offline-only feedback loop</h2>
      </div>

      <div className="clinician-loop-grid">
        <div className="clinician-loop-copy">
          <p className="clinician-exact-prose">
            Every finding starts as a suggestion. The dentist confirms it, corrects the tooth number, or dismisses it. Only confirmed findings enter the claim pack. Dismissed and corrected findings are saved locally as feedback. They are never used automatically: the clinic can export them as a local training set and fine-tune a new model version offline, which must pass the fixed DENTEX test split before it can replace the current one. The application never retrains itself and never sends data anywhere.
          </p>
          <div className="clinician-refs mono">
            <span>Ledger: <code>feedback_events</code> (SQLite / Alembic rev <code>9b1c2d3e4f5a</code>)</span>
            <span>Scripts: <code>export_feedback_dataset.py</code> &middot; <code>finetune_from_feedback.py</code></span>
          </div>
        </div>

        <figure className="clinician-diagram-card">
          <svg
            viewBox="0 0 660 276"
            className="clinician-flow-svg"
            role="img"
            aria-label="Dental-style odontogram triage and offline feedback diagram: tooth #46 candidate reviewed by dentist, branching to Claim Pack PDF on confirm or local feedback_events plus offline DENTEX gate on dismiss or FDI correction."
          >
            {/* Left Dental Odontogram Panel */}
            <rect x="10" y="14" width="166" height="246" rx="8" fill="var(--surface)" stroke="var(--border-ui)" strokeWidth="1.2" />
            <text x="93" y="34" textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--muted)" letterSpacing="0.8">DENTAL ARCH TRIAGE</text>
            {/* Upper arch curve of 8 stylized teeth */}
            {[-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5].map((idx, i) => {
              const cx = 93 + idx * 17;
              const cy = 68 + Math.abs(idx) * 3.2;
              return (
                <rect
                  key={`u-${i}`}
                  x={cx - 6.5}
                  y={cy - 10}
                  width="13"
                  height="20"
                  rx="4"
                  fill="var(--bg)"
                  stroke="var(--border-ui)"
                  strokeWidth="1.1"
                />
              );
            })}
            <text x="93" y="102" textAnchor="middle" fontSize="8.5" fontFamily="var(--font-mono)" fill="var(--muted)">MAXILLA 18–28</text>
            {/* Lower arch curve of 8 stylized teeth with #46 flagged */}
            {[-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5].map((idx, i) => {
              const cx = 93 + idx * 17;
              const cy = 148 - Math.abs(idx) * 3.2;
              const isFlagged = i === 1; // #46
              const isDone = i === 6; // #37
              return (
                <g key={`l-${i}`}>
                  <rect
                    x={cx - 6.5}
                    y={cy - 10}
                    width="13"
                    height="20"
                    rx="4"
                    fill={isFlagged ? 'rgba(179, 54, 31, 0.16)' : isDone ? 'var(--tint)' : 'var(--bg)'}
                    stroke={isFlagged ? 'var(--signal)' : isDone ? 'var(--primary)' : 'var(--border-ui)'}
                    strokeWidth={isFlagged || isDone ? '1.6' : '1.1'}
                  />
                  {isFlagged && (
                    <circle cx={cx} cy={cy} r="2.8" fill="var(--signal)" />
                  )}
                </g>
              );
            })}
            <text x="93" y="176" textAnchor="middle" fontSize="8.5" fontFamily="var(--font-mono)" fill="var(--muted)">MANDIBLE 48–38</text>

            {/* Selected tooth status pill inside odontogram */}
            <rect x="22" y="192" width="142" height="54" rx="6" fill="var(--tint)" stroke="var(--primary)" strokeWidth="1" />
            <text x="93" y="211" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--ink)">FDI #46 · Candidate</text>
            <text x="93" y="227" textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--primary)">Awaiting dentist review</text>
            <text x="93" y="240" textAnchor="middle" fontSize="8.5" fontFamily="var(--font-mono)" fill="var(--muted)">Never auto-approved</text>

            {/* Connector from Odontogram to Dentist Review */}
            <line x1="176" y1="68" x2="210" y2="68" stroke="var(--primary)" strokeWidth="1.4" />
            <polygon points="210,64 218,68 210,72" fill="var(--primary)" />

            {/* Dentist Review Node */}
            <rect x="220" y="42" width="128" height="52" rx="7" fill="var(--tint)" stroke="var(--primary)" strokeWidth="1.5" />
            <text x="284" y="64" textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--ink)">Dentist Review</text>
            <text x="284" y="81" textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--primary)">Confirm · Edit FDI · Dismiss</text>

            {/* Confirm -> Claim Pack PDF */}
            <line x1="348" y1="68" x2="438" y2="68" stroke="var(--primary)" strokeWidth="1.4" />
            <polygon points="438,64 446,68 438,72" fill="var(--primary)" />
            <text x="394" y="59" textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fontWeight="600" fill="var(--primary)">Confirm</text>

            <rect x="448" y="42" width="194" height="52" rx="7" fill="var(--surface)" stroke="var(--primary)" strokeWidth="1.4" />
            <text x="545" y="64" textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--ink)">Claim Pack PDF</text>
            <text x="545" y="81" textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--muted)">Confirmed teeth only</text>

            {/* Branch down: Dismiss or Correct FDI -> feedback_events -> Manual Export */}
            <path d="M 284,94 L 284,142 L 320,142" fill="none" stroke="var(--signal)" strokeWidth="1.3" />
            <polygon points="320,138 328,142 320,146" fill="var(--signal)" />
            <text x="206" y="132" fontSize="9.5" fontFamily="var(--font-mono)" fontWeight="600" fill="var(--signal)">Dismiss / Edit FDI</text>

            <rect x="330" y="118" width="148" height="48" rx="6" fill="var(--surface)" stroke="var(--border-ui)" strokeWidth="1.2" />
            <text x="404" y="139" textAnchor="middle" fontSize="11" fontWeight="600" fill="var(--ink)">feedback_events</text>
            <text x="404" y="154" textAnchor="middle" fontSize="9" fontFamily="var(--font-mono)" fill="var(--muted)">Local SQLite store</text>

            <line x1="478" y1="142" x2="510" y2="142" stroke="var(--border-ui)" strokeWidth="1.2" strokeDasharray="3 3" />
            <polygon points="510,138 518,142 510,146" fill="var(--muted)" />
            <text x="498" y="133" textAnchor="middle" fontSize="8.5" fontFamily="var(--font-mono)" fill="var(--muted)">manual</text>

            <rect x="520" y="118" width="122" height="48" rx="6" fill="var(--surface)" stroke="var(--border-ui)" strokeWidth="1.2" />
            <text x="581" y="139" textAnchor="middle" fontSize="11" fontWeight="600" fill="var(--ink)">Manual Export</text>
            <text x="581" y="154" textAnchor="middle" fontSize="9" fontFamily="var(--font-mono)" fill="var(--muted)">IDs stripped</text>

            {/* Bottom offline training + DENTEX evaluation gate */}
            <path d="M 581,166 L 581,192 L 266,192 L 266,208" fill="none" stroke="var(--border-ui)" strokeWidth="1.1" />

            <rect x="196" y="210" width="138" height="46" rx="6" fill="var(--surface)" stroke="var(--border-ui)" strokeWidth="1.2" />
            <text x="265" y="231" textAnchor="middle" fontSize="11" fontWeight="600" fill="var(--ink)">Offline Fine-Tune</text>
            <text x="265" y="246" textAnchor="middle" fontSize="9" fontFamily="var(--font-mono)" fill="var(--muted)">Local weights only</text>

            <line x1="334" y1="233" x2="366" y2="233" stroke="var(--primary)" strokeWidth="1.2" />
            <polygon points="366,229 374,233 366,237" fill="var(--primary)" />

            <rect x="376" y="210" width="146" height="46" rx="6" fill="var(--tint)" stroke="var(--primary)" strokeWidth="1.4" />
            <text x="449" y="231" textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--ink)">Fixed DENTEX Gate</text>
            <text x="449" y="246" textAnchor="middle" fontSize="9" fontFamily="var(--font-mono)" fill="var(--primary)">Must pass held-out test</text>

            <line x1="522" y1="233" x2="546" y2="233" stroke="var(--primary)" strokeWidth="1.2" />
            <polygon points="546,229 554,233 546,237" fill="var(--primary)" />

            <rect x="556" y="210" width="86" height="46" rx="6" fill="var(--surface)" stroke="var(--primary)" strokeWidth="1.2" />
            <text x="599" y="231" textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--ink)">Promote</text>
            <text x="599" y="246" textAnchor="middle" fontSize="8.5" fontFamily="var(--font-mono)" fill="var(--muted)">v+1 local</text>
          </svg>
          <figcaption className="clinician-diagram-caption mono">
            Dental arch triage &amp; feedback loop &middot; No automatic retraining &middot; Zero network egress
          </figcaption>
        </figure>
      </div>
    </div>
  </section>
);

/* =========================================================================
   06. CLAIM PACK: Fanned Stacked PDF Cards on Scroll + Clickable Page Chips
   ========================================================================= */
export const Section06ClaimPack: React.FC = () => {
  const secRef = useRef<HTMLElement>(null);
  const [activePage, setActivePage] = useState(1);
  const [fanSpread, setFanSpread] = useState(1);
  const totalPages = claimManifest.page_count || claimManifest.pages.length;

  useEffect(() => {
    const sec = secRef.current;
    if (!sec) return;
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced) {
      setFanSpread(1);
      return;
    }

    const ctx = gsap.context(() => {
      ScrollTrigger.create({
        trigger: sec,
        start: 'top 75%',
        end: 'bottom 65%',
        scrub: true,
        onUpdate: (self) => {
          setFanSpread(self.progress);
        },
      });
    }, sec);
    return () => ctx.revert();
  }, []);

  const meta =
    CLAIM_PAGE_ANNOTATIONS.find((a) => a.page === activePage) || CLAIM_PAGE_ANNOTATIONS[0];

  return (
    <section ref={secRef} id="claim-pack" className="band band-surface">
      <div className="container-v4">
        <div className="section-head">
          <div className="section-head-row">
            <div>
              <span className="section-kicker mono">&sect; 06 &middot; PRE-AUTHORIZATION DELIVERABLE</span>
              <h2>Real {totalPages}-page PDF Claim Pack</h2>
            </div>
            <span className="demo-label-pill mono">
              Sample packet ({claimManifest.study_id}) &middot; Not a real patient
            </span>
          </div>
          <p className="section-lead">
            Compiled locally by ReportLab from <code>{claimManifest.source_radiograph}</code>. Scroll fans the {totalPages} document pages; click any page chip below to lift and inspect that sheet.
          </p>
        </div>

        <div className="claim-fan-layout">
          {/* Left: Stacked Fanned Card Deck */}
          <div className="claim-deck-stage" aria-label={`Interactive stack of ${totalPages} Claim Pack pages`}>
            {claimManifest.pages.map((p, idx) => {
              const isAct = p.page === activePage;
              const relIdx = p.page - activePage;
              // Fan spread transitions cleanly from stacked -> fanned across scroll, never looping on hover
              const spreadX = (idx - (totalPages - 1) / 2) * (14 + fanSpread * 20);
              const spreadY = Math.abs(idx - (totalPages - 1) / 2) * (6 + fanSpread * 8);
              const rotDeg = (idx - (totalPages - 1) / 2) * (2.5 + fanSpread * 3.8);
              const zIndex = isAct ? 25 : Math.max(1, 18 - Math.abs(relIdx) * 2);

              return (
                <button
                  key={p.page}
                  type="button"
                  onClick={() => setActivePage(p.page)}
                  aria-label={`Select Claim Pack page ${p.page} of ${totalPages}`}
                  aria-pressed={isAct}
                  className={`claim-fan-card ${isAct ? 'is-active' : ''}`}
                  style={{
                    zIndex,
                    transform: isAct
                      ? 'translate3d(0, -14px, 42px) scale(1.03) rotateZ(0deg)'
                      : `translate3d(${spreadX.toFixed(1)}px, ${spreadY.toFixed(1)}px, 0px) rotateZ(${rotDeg.toFixed(2)}deg) rotateY(-4deg) scale(0.91)`,
                  }}
                >
                  <img
                    src={p.url}
                    alt={`Claim Pack Page ${p.page} preview`}
                    className="claim-fan-img"
                  />
                  <span className="claim-fan-badge mono">Page 0{p.page}</span>
                </button>
              );
            })}
          </div>

          {/* Mobile Carousel Strip (< 900px) */}
          <div className="claim-mobile-strip">
            <img
              src={(claimManifest.pages.find((p) => p.page === activePage) || claimManifest.pages[0]).url}
              alt={`Claim Pack Page ${activePage} preview`}
              className="claim-mobile-img"
            />
          </div>

          {/* Right: Page Chips 1..6 + Per-Page Clinical Specification Callout */}
          <div className="claim-inspector-col">
            <div className="claim-chip-row" role="tablist" aria-label="Claim Pack page selector">
              {claimManifest.pages.map((p) => {
                const isAct = p.page === activePage;
                return (
                  <button
                    key={p.page}
                    type="button"
                    role="tab"
                    aria-selected={isAct}
                    className={`claim-page-chip mono ${isAct ? 'is-active' : ''}`}
                    onClick={() => setActivePage(p.page)}
                  >
                    Page {p.page}
                  </button>
                );
              })}
            </div>

            <div className="claim-notes-card" role="tabpanel">
              <span className="mono-meta">PAGE 0{activePage} OF 0{totalPages}</span>
              <h3>{meta.heading}</h3>
              <p>{meta.detail}</p>
              <div className="claim-tag-list">
                {meta.tags.map((t) => (
                  <span key={t} className="spec-item mono">{t}</span>
                ))}
              </div>
            </div>

            <div className="claim-notes-card">
              <span className="mono-meta">DETERMINISTIC SEPARATION</span>
              <p>
                CDT candidate codes and urgency classifications are computed by backend rule engines purely for dentist verification. Local <code>qwen2.5:3b</code> writes only Sections 5 &amp; 7 under strict Pydantic validation.
              </p>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
