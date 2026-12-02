// [DENTRACE CODE MAP] frontend/src/views/LandingView.tsx
//   Role: Public landing & evidence page (/) — 3D Hero, Statement, Capability Matrix, Workflow, Validation Charts, FAQ.
//   Used by: App.tsx route '/'.
//   Uses: components/hero/*, components/landing/*, data/results.json.

import React, { Suspense, useEffect, useRef, useState } from 'react';
import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import Lenis from 'lenis';
import { useTheme } from '../context/ThemeContext';
import { useIrisTransition } from '../context/TransitionContext';
import { ScissorWebGLProvider } from '../components/3d/ScissorContextCore';
import type { ProjectedMarker, UnrollOverlayState } from '../components/3d/scenes/HeroSceneSlot';
import { SiteHeader } from '../components/layout/SiteHeader';
import { SiteFooter } from '../components/layout/SiteFooter';
import { AnatomyAtlasPlate } from '../components/landing/AnatomyAtlasPlate';
import { HeroCariesWordmark } from '../components/landing/HeroCariesWordmark';
import {
  Section01Statement,
} from '../components/landing/StatementAndIntendedSections';
import { PinnedWorkflowSection } from '../components/landing/PinnedWorkflowSection';
import {
  Section05ClinicianControl,
  Section06ClaimPack,
} from '../components/landing/ClinicianFlowAndClaimPack';
import {
  Section07Validation,
  Section09PrivacySecurity,
  Section10Regulatory,
  Section11Faq,
  Section12ClosingCta,
} from '../components/landing/ValidationTrustSections';
import '../styles/landing.css';

gsap.registerPlugin(ScrollTrigger);

const LazyHeroSceneSlot = React.lazy(() =>
  import('../components/3d/scenes/HeroSceneSlot').then((m) => ({ default: m.HeroSceneSlot }))
);

const DEFAULT_UNROLL_STATE: UnrollOverlayState = {
  unrollProgress: 0,
  upperRowYPct: 35,
  lowerRowYPct: 65,
  leftXPct: 14,
  rightXPct: 86,
};

const LandingViewContent: React.FC = () => {
  const { navigateWithIris } = useIrisTransition();
  const { theme } = useTheme();
  const scrollProgressRef = useRef(0);
  const heroTriggerRef = useRef<HTMLDivElement>(null);
  const wordmarkGroupRef = useRef<HTMLDivElement>(null);
  const wordmarkTitleRef = useRef<HTMLHeadingElement>(null);

  const [markers, setMarkers] = useState<ProjectedMarker[]>([]);
  const [unrollState, setUnrollState] = useState<UnrollOverlayState>(DEFAULT_UNROLL_STATE);
  const [scanYPct, setScanYPct] = useState(35);
  const [prefersReduced, setPrefersReduced] = useState(false);

  useEffect(() => {
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const check = () => setPrefersReduced(mq.matches);
    check();
    mq.addEventListener('change', check);
    return () => mq.removeEventListener('change', check);
  }, []);

  // Gentle Lenis smooth scroll & ScrollTrigger sync
  useEffect(() => {
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced) return;

    const lenis = new Lenis({
      duration: 1.0,
      easing: (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
      smoothWheel: true,
    });
    const onRaf = (time: number) => lenis.raf(time * 1000);
    lenis.on('scroll', ScrollTrigger.update);
    gsap.ticker.add(onRaf);
    gsap.ticker.lagSmoothing(0);

    return () => {
      gsap.ticker.remove(onRaf);
      lenis.destroy();
    };
  }, []);

  // Pinned ~260vh Hero timeline (one scrubbed ScrollTrigger): fades wordmark -> unrolls 32 teeth
  useEffect(() => {
    const el = heroTriggerRef.current;
    if (!el) return;
    const mqMobile = window.matchMedia('(max-width: 899px)');
    const mqReduced = window.matchMedia('(prefers-reduced-motion: reduce)');

    if (mqReduced.matches || mqMobile.matches) {
      scrollProgressRef.current = 0;
      if (wordmarkGroupRef.current) wordmarkGroupRef.current.style.opacity = '1';
      return;
    }

    const tl = gsap.timeline({
      scrollTrigger: {
        trigger: el,
        start: 'top 52px',
        end: 'bottom bottom',
        scrub: 0.35,
        onUpdate: (self) => {
          scrollProgressRef.current = self.progress;
        },
      },
    });

    if (wordmarkGroupRef.current) {
      tl.to(
        wordmarkGroupRef.current,
        { opacity: 0, y: -26, duration: 0.16, ease: 'power1.out' },
        0.0
      );
    }
    // Hold timeline length strictly 0..1 across 260vh so self.progress drives the 32-tooth unroll cleanly
    tl.to({}, { duration: 0.84 }, 0.16);

    return () => {
      tl.scrollTrigger?.kill();
      tl.kill();
    };
  }, []);

  const handleScrollToStatement = () => {
    const target = document.getElementById('statement');
    if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  const isResting = unrollState.unrollProgress < 0.16;
  const isUnrolled = unrollState.unrollProgress >= 0.48;
  const unrollOpacity = isUnrolled
    ? Math.min(1, (unrollState.unrollProgress - 0.48) / 0.25)
    : 0;

  return (
    <div className="landing-v4-root" data-theme={theme}>
      <SiteHeader />

      <main id="overview">
        {/* =================================================================
            00. PINNED HERO (~260vh): SplitText Open Jaw -> 32 Upright Teeth
            ================================================================= */}
        <section
          ref={heroTriggerRef}
          className="hero-pin-track-v5"
          aria-label="DENTRACE Clinical Radiograph Hero"
        >
          <div className="hero-sticky-frame">
            <Suspense fallback={null}>
              <LazyHeroSceneSlot
                scrollProgressRef={scrollProgressRef}
                onMarkersUpdate={(m, st) => {
                  setMarkers(m);
                  setUnrollState(st);
                }}
                onScanYUpdate={setScanYPct}
              />
            </Suspense>

            {/* Resting Scan Telemetry Readout (clean, no overlapping pills over wordmark/CTA) */}
            {isResting && (
              <div className="hero-markers-layer" aria-hidden="true">
                {!prefersReduced && (
                  <div className="hero-scan-readout mono" style={{ top: `${Math.min(86, Math.max(14, scanYPct))}%` }}>
                    Illustrative scan &middot; {Math.min(100, Math.max(0, Math.round(scanYPct)))}%
                  </div>
                )}
                <div className="hero-illustrative-caption mono">
                  Illustrative scan, not patient data
                </div>
              </div>
            )}

            {/* Unrolled 32-Tooth Row Baselines, Ticks, Mono FDI Numbers & Caption (z=5) */}
            {!prefersReduced && isUnrolled && (
              <div className="hero-unroll-layer" style={{ opacity: unrollOpacity }} aria-hidden="true">
                <div
                  className="unroll-row-baseline mono"
                  style={{
                    top: `${Math.max(6, unrollState.upperRowYPct - 11.5)}%`,
                    left: `${Math.max(4, unrollState.leftXPct - 2)}%`,
                    width: `${Math.min(92, unrollState.rightXPct - unrollState.leftXPct + 4)}%`,
                  }}
                >
                  <span className="row-rail-label">MAXILLA &middot; 18&ndash;28</span>
                </div>

                <div
                  className="unroll-row-baseline is-lower mono"
                  style={{
                    top: `${Math.min(91, unrollState.lowerRowYPct + 11.2)}%`,
                    left: `${Math.max(4, unrollState.leftXPct - 2)}%`,
                    width: `${Math.min(92, unrollState.rightXPct - unrollState.leftXPct + 4)}%`,
                  }}
                >
                  <span className="row-rail-label">MANDIBLE &middot; 48&ndash;38</span>
                </div>

                {markers
                  .filter((m) => m.visible)
                  .map((m) => (
                    <React.Fragment key={`unroll-${m.fdi}`}>
                      <div
                        className={`unroll-fdi-tick mono ${m.isUpper ? 'is-upper' : 'is-lower'}`}
                        style={{
                          left: `${m.xPct}%`,
                          top: `${m.isUpper ? Math.max(11, m.yPct - 10.5) : Math.min(88, m.yPct + 10.5)}%`,
                        }}
                      >
                        <span className="unroll-tick-stem" />
                        <span className="unroll-tick-num">{m.fdi}</span>
                      </div>

                      {m.isSuspected && (
                        <div
                          className="hero-suspected-ring is-unrolled"
                          style={{ left: `${m.xPct}%`, top: `${m.yPct}%` }}
                        >
                          <span className="hero-ring-label mono">suspected #{m.fdi}</span>
                        </div>
                      )}
                    </React.Fragment>
                  ))}

                <div className="unroll-center-caption">
                  <p>A panoramic radiograph is the jaw, unrolled.</p>
                </div>
              </div>
            )}

            {/* Centered Hero Wordmark & Controls strictly ABOVE 3D Canvas (z=6) */}
            <div ref={wordmarkGroupRef} className="hero-foreground">
              <div className="hero-wordmark-band">
                <HeroCariesWordmark headingRef={wordmarkTitleRef} />
                <p className="hero-mono-sub mono">
                  dental radiograph examination workspace &amp; pre-authorization
                </p>
                <div className="hero-cta-row">
                  <button
                    type="button"
                    className="btn-primary"
                    onClick={(e) => navigateWithIris('/intake', e)}
                  >
                    Start examination
                  </button>
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={handleScrollToStatement}
                  >
                    How it works
                  </button>
                </div>
              </div>

              <div className="hero-bottom-strip mono">
                <span>Runs offline on this computer</span>
                <span className="strip-sep" aria-hidden="true">&middot;</span>
                <span>FDI 11&ndash;48</span>
                <span className="strip-sep" aria-hidden="true">&middot;</span>
                <span className="strip-notice">Draft for dentist review. Not a diagnosis.</span>
              </div>
            </div>
          </div>
        </section>

        {/* § 01 Statement */}
        <Section01Statement />

        {/* § 03 What It Detects (Preserved v4 Hairline Anatomy Atlas Plate) */}
        <section id="what-it-detects" className="band band-surface">
          <div className="container-v4">
            <div className="section-head">
              <span className="section-kicker mono">&sect; 03 &middot; DETECTED PATHOLOGY TAXONOMY</span>
              <h2>Four annotated classes mapped onto tooth anatomy</h2>
              <p className="section-lead">
                Inspect each class across the anatomical plate and compare against held-out DENTEX validation performance and sample crops.
              </p>
            </div>
            <AnatomyAtlasPlate />
          </div>
        </section>

        {/* § 04 Pinned Workflow (One Step Per Scroll) */}
        <PinnedWorkflowSection />

        {/* § 05 Clinician in Control & § 06 Claim Pack Fanned Cards */}
        <Section05ClinicianControl />
        <Section06ClaimPack />

        {/* § 07 Validation, § 09 Privacy, § 10 Regulatory, § 11 FAQ, § 12 CTA */}
        <Section07Validation />
        <Section09PrivacySecurity />
        <Section10Regulatory />
        <Section11Faq />
        <Section12ClosingCta onStartExam={(e) => navigateWithIris('/intake', e)} />
      </main>

      <SiteFooter />
    </div>
  );
};

export const LandingView: React.FC = () => (
  <ScissorWebGLProvider>
    <LandingViewContent />
  </ScissorWebGLProvider>
);
