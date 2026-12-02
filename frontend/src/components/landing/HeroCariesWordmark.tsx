// [DENTRACE CODE MAP] frontend/src/components/landing/HeroCariesWordmark.tsx
//   Role: Animated 'dentrace' typographic wordmark in the landing hero.
//   Used by: HeroSectionExact.tsx.
//   Uses: CSS/GSAP motion.

import React, { useEffect, useRef } from 'react';
import gsap from 'gsap';

interface CavitySpec {
  id: string;
  /** Center X/Y as % of character box (targeted directly onto glyph ink strokes) */
  cx: number;
  cy: number;
  /** Max eroded pit radius in % of character box */
  maxR: number;
  /** Jagged SVG fissure path in 0..100 glyph viewBox around (cx, cy) */
  fissurePath: string;
  rimColor: string;
  coreColor: string;
}

interface LetterDecayConfig {
  ch: string;
  cavities: CavitySpec[];
  delayOffset: number;
}

const WORDMARK_LETTERS: LetterDecayConfig[] = [
  {
    ch: 'd',
    delayOffset: 0.0,
    cavities: [],
  },
  {
    ch: 'e',
    delayOffset: 0.0,
    cavities: [
      {
        id: 'e1-bar',
        cx: 32,
        cy: 56,
        maxR: 15,
        fissurePath: 'M25,51 L32,56 L27,63 M32,56 L40,54',
        rimColor: '#B45309',
        coreColor: '#261207',
      },
    ],
  },
  {
    ch: 'n',
    delayOffset: 0.0,
    cavities: [],
  },
  {
    ch: 't',
    delayOffset: 0.55,
    cavities: [
      {
        id: 't-cross',
        cx: 46,
        cy: 43,
        maxR: 14,
        fissurePath: 'M39,40 L46,44 L53,41 M46,44 L44,53',
        rimColor: '#C2590A',
        coreColor: '#261207',
      },
    ],
  },
  {
    ch: 'r',
    delayOffset: 0.0,
    cavities: [],
  },
  {
    ch: 'a',
    delayOffset: 1.05,
    cavities: [
      {
        id: 'a-bowl',
        cx: 34,
        cy: 67,
        maxR: 15,
        fissurePath: 'M27,63 L34,67 L29,74 M34,67 L42,65',
        rimColor: '#B45309',
        coreColor: '#261207',
      },
      {
        id: 'a-hood',
        cx: 65,
        cy: 44,
        maxR: 11,
        fissurePath: 'M59,41 L65,44 L70,48',
        rimColor: '#C2590A',
        coreColor: '#2E1509',
      },
    ],
  },
  {
    ch: 'c',
    delayOffset: 1.55,
    cavities: [
      {
        id: 'c-spine',
        cx: 26,
        cy: 58,
        maxR: 15,
        fissurePath: 'M21,52 L27,57 L22,65 M27,57 L34,55',
        rimColor: '#C2590A',
        coreColor: '#261207',
      },
    ],
  },
  {
    ch: 'e',
    delayOffset: 2.0,
    cavities: [],
  },
];

export const HeroCariesWordmark: React.FC<{
  headingRef?: React.RefObject<HTMLHeadingElement>;
}> = ({ headingRef }) => {
  const localRef = useRef<HTMLHeadingElement>(null);
  const h1Ref = headingRef || localRef;
  const dispMapRef = useRef<SVGFEDisplacementMapElement>(null);
  const turbRef = useRef<SVGFETurbulenceElement>(null);

  useEffect(() => {
    const h1 = h1Ref.current;
    if (!h1) return;

    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const glyphEls = Array.from(h1.querySelectorAll<HTMLElement>('.hero-wm-glyph'));
    const charWrapEls = Array.from(h1.querySelectorAll<HTMLElement>('.hero-wm-char'));
    const fissureEls = Array.from(h1.querySelectorAll<SVGElement>('.hero-caries-overlay'));
    const fleckEls = Array.from(h1.querySelectorAll<SVGElement>('.hero-caries-fleck'));
    const scanBand = h1.querySelector<HTMLElement>('.hero-caries-scanbeam');

    if (reduced) {
      glyphEls.forEach((g) => {
        g.style.opacity = '1';
        g.style.transform = 'none';
      });
      return;
    }

    const ctx = gsap.context(() => {
      // 1. Clean masked character entrance (~0.9s)
      gsap.set(glyphEls, { yPercent: 115, opacity: 0 });
      gsap.to(glyphEls, {
        yPercent: 0,
        opacity: 1,
        duration: 0.88,
        ease: 'expo.out',
        stagger: 0.045,
      });

      // Reset decay states cleanly
      charWrapEls.forEach((w) => {
        w.style.setProperty('--pit-0', '0%');
        w.style.setProperty('--pit-1', '0%');
        w.style.setProperty('--hole-0', '1');
        w.style.setProperty('--hole-1', '1');
      });
      gsap.set(fissureEls, { opacity: 0, scale: 0.6 });
      gsap.set(fleckEls, { opacity: 0, y: 0, scale: 0.4 });
      if (scanBand) gsap.set(scanBand, { opacity: 0, left: '-14%' });

      // 2. Continuous Tooth-Caries ("Kida") Erosion & Diagnostic Scan Cycle
      const cycle = gsap.timeline({
        delay: 1.05,
        repeat: -1,
        repeatDelay: 0.4,
      });

      // Helper proxy for SVG displacement scale & organic jitter
      const erodeProxy = { scale: 0, freq: 0.09 };
      cycle.to(
        erodeProxy,
        {
          scale: 4.1,
          freq: 0.13,
          duration: 2.2,
          ease: 'power2.inOut',
          onUpdate: () => {
            if (dispMapRef.current) {
              dispMapRef.current.setAttribute('scale', erodeProxy.scale.toFixed(2));
            }
            if (turbRef.current) {
              turbRef.current.setAttribute(
                'baseFrequency',
                `${erodeProxy.freq.toFixed(3)} ${(erodeProxy.freq * 1.45).toFixed(3)}`
              );
            }
          },
        },
        0.2
      );

      // Spread carious pits + fissure lesions letter-by-letter across 'd e n t r a c e'
      WORDMARK_LETTERS.forEach((cfg, idx) => {
        const wrapEl = charWrapEls[idx];
        const glyphEl = glyphEls[idx];
        const ovEls = Array.from(wrapEl?.querySelectorAll<SVGElement>('.hero-caries-overlay') || []);
        const flEls = Array.from(wrapEl?.querySelectorAll<SVGElement>('.hero-caries-fleck') || []);
        if (!wrapEl || !glyphEl) return;

        if (cfg.cavities.length > 0) {
          const pitState = { p0: 0, p1: 0 };
          const max0 = cfg.cavities[0]?.maxR ?? 0;
          const max1 = cfg.cavities[1]?.maxR ?? 0;

          // Enable organic SVG enamel fracture on affected letter while cavity eats in
          cycle.call(() => {
            glyphEl.classList.add('is-caries-eroding');
            wrapEl.style.setProperty('--hole-0', '0');
            if (max1 > 0) wrapEl.style.setProperty('--hole-1', '0');
          }, [], cfg.delayOffset);

          cycle.to(
            pitState,
            {
              p0: max0,
              p1: max1,
              duration: 1.6,
              ease: 'power2.inOut',
              onUpdate: () => {
                wrapEl.style.setProperty('--pit-0', `${pitState.p0.toFixed(1)}%`);
                wrapEl.style.setProperty('--pit-1', `${pitState.p1.toFixed(1)}%`);
              },
            },
            cfg.delayOffset
          );

          // Tiny dark-amber necrotic color shift + jagged organic micro-corruption tremor
          cycle.to(
            glyphEl,
            {
              color: '#2A1810',
              keyframes: [
                { x: idx % 2 === 0 ? 0.9 : -0.9, skewX: idx % 2 === 0 ? -1.8 : 1.6, duration: 0.35 },
                { x: idx % 2 === 0 ? -0.6 : 0.6, skewX: idx % 2 === 0 ? 1.1 : -1.1, duration: 0.45 },
                { x: idx % 2 === 0 ? 0.5 : -0.5, skewX: idx % 2 === 0 ? -1.0 : 0.9, duration: 0.55 },
              ],
              ease: 'power1.inOut',
            },
            cfg.delayOffset + 0.1
          );

          // Carious cracks + amber halo appear around eroded pit edge
          if (ovEls.length > 0) {
            cycle.to(
              ovEls,
              {
                opacity: 0.96,
                scale: 1,
                duration: 0.9,
                stagger: 0.14,
                ease: 'power2.out',
              },
              cfg.delayOffset + 0.25
            );
          }

          // Micro enamel debris flecks flaking downward from eaten cavity
          if (flEls.length > 0) {
            cycle.fromTo(
              flEls,
              { opacity: 0, y: 0, x: 0, scale: 0.5 },
              {
                opacity: 0.85,
                y: 12,
                x: idx % 2 === 0 ? -3 : 3,
                scale: 1,
                duration: 1.2,
                stagger: 0.18,
                ease: 'power1.out',
              },
              cfg.delayOffset + 0.45
            );
            cycle.to(
              flEls,
              { opacity: 0, y: 20, duration: 0.6, ease: 'power1.in' },
              cfg.delayOffset + 1.55
            );
          }
        }
      });

      // 3. Diagnostic Teal Scan Beam sweeps across 'dentrace' (~4.5s) -> detects & heals enamel back
      const healAt = 4.65;
      if (scanBand) {
        cycle.fromTo(
          scanBand,
          { opacity: 0, left: '-14%' },
          { opacity: 0.9, duration: 0.22, ease: 'power1.out' },
          healAt
        );
        cycle.to(
          scanBand,
          { left: '96%', duration: 1.25, ease: 'power2.inOut' },
          healAt
        );
        cycle.to(
          scanBand,
          { opacity: 0, duration: 0.25, ease: 'power1.in' },
          healAt + 1.05
        );
      }

      // Restore crisp typography & seal cavities right behind the teal sweep
      cycle.to(
        erodeProxy,
        {
          scale: 0,
          freq: 0.08,
          duration: 0.85,
          ease: 'power2.out',
          onUpdate: () => {
            if (dispMapRef.current) {
              dispMapRef.current.setAttribute('scale', erodeProxy.scale.toFixed(2));
            }
          },
        },
        healAt + 0.35
      );

      WORDMARK_LETTERS.forEach((cfg, idx) => {
        const wrapEl = charWrapEls[idx];
        const glyphEl = glyphEls[idx];
        const ovEls = Array.from(wrapEl?.querySelectorAll<SVGElement>('.hero-caries-overlay') || []);
        if (!wrapEl || !glyphEl || cfg.cavities.length === 0) return;

        const charHealDelay = healAt + 0.25 + idx * 0.09;
        const resetProxy = {
          p0: cfg.cavities[0]?.maxR ?? 0,
          p1: cfg.cavities[1]?.maxR ?? 0,
        };
        cycle.to(
          resetProxy,
          {
            p0: 0,
            p1: 0,
            duration: 0.55,
            ease: 'power2.out',
            onUpdate: () => {
              wrapEl.style.setProperty('--pit-0', `${resetProxy.p0.toFixed(1)}%`);
              wrapEl.style.setProperty('--pit-1', `${resetProxy.p1.toFixed(1)}%`);
            },
            onComplete: () => {
              glyphEl.classList.remove('is-caries-eroding');
              wrapEl.style.setProperty('--hole-0', '1');
              wrapEl.style.setProperty('--hole-1', '1');
            },
          },
          charHealDelay
        );
        cycle.to(
          glyphEl,
          { color: 'var(--ink)', x: 0, skewX: 0, duration: 0.55, ease: 'power2.out' },
          charHealDelay
        );
        if (ovEls.length > 0) {
          cycle.to(ovEls, { opacity: 0, scale: 0.5, duration: 0.45 }, charHealDelay);
        }
      });

      // Brief clean resting beat before next cavity cycle begins
      cycle.to({}, { duration: 0.85 });
    }, h1);

    return () => ctx.revert();
  }, [h1Ref]);

  return (
    <div className="hero-wordmark-stage">
      {/* Hidden SVG turbulence displacement filter creating realistic pitted enamel fractures */}
      <svg className="hero-caries-defs" width="0" height="0" aria-hidden="true">
        <defs>
          <filter id="dentrace-caries-erode" x="-12%" y="-12%" width="124%" height="124%">
            <feTurbulence
              ref={turbRef}
              type="fractalNoise"
              baseFrequency="0.09 0.13"
              numOctaves={3}
              seed={11}
              result="cariesNoise"
            />
            <feDisplacementMap
              ref={dispMapRef}
              in="SourceGraphic"
              in2="cariesNoise"
              scale={0}
              xChannelSelector="R"
              yChannelSelector="G"
            />
          </filter>
        </defs>
      </svg>

      <h1 ref={h1Ref} className="hero-wordmark" aria-label="dentrace">
        {/* Moving teal radiographic scan beam during the restoration sweep */}
        <span className="hero-caries-scanbeam" aria-hidden="true" />
        <span className="hero-wm-row" aria-hidden="true">
          {WORDMARK_LETTERS.map((item, idx) => {
            const hasCav0 = item.cavities[0];
            const hasCav1 = item.cavities[1];
            const maskVars = {
              '--pit-0': '0%',
              '--pit-1': '0%',
              '--hole-0': '1',
              '--hole-1': '1',
              '--c0-x': `${hasCav0?.cx ?? 50}%`,
              '--c0-y': `${hasCav0?.cy ?? 50}%`,
              '--c1-x': `${hasCav1?.cx ?? 50}%`,
              '--c1-y': `${hasCav1?.cy ?? 50}%`,
            } as React.CSSProperties;

            return (
              <span
                key={`${item.ch}-${idx}`}
                className={`hero-wm-char ${item.cavities.length > 0 ? 'has-caries-sites' : ''}`}
                style={maskVars}
              >
                <span className="hero-wm-clip">
                  <span className="hero-wm-glyph">{item.ch}</span>
                </span>

                {item.cavities.length > 0 && (
                  <svg
                    className="hero-caries-svg"
                    viewBox="0 0 100 100"
                    preserveAspectRatio="none"
                    aria-hidden="true"
                  >
                    {item.cavities.map((cav, cIdx) => (
                      <g
                        key={cav.id}
                        className="hero-caries-overlay"
                        style={{ transformOrigin: `${cav.cx}% ${cav.cy}%` }}
                      >
                        {/* Subtle demineralized enamel halo & dark necrotic pit rim */}
                        <ellipse
                          cx={cav.cx}
                          cy={cav.cy}
                          rx={cav.maxR * 0.88}
                          ry={cav.maxR * 0.76}
                          fill={cav.coreColor}
                          fillOpacity="0.16"
                          stroke={cav.rimColor}
                          strokeWidth="1.6"
                          strokeOpacity="0.48"
                        />
                        {/* Radiating dark-brown caries fissures */}
                        <path
                          d={cav.fissurePath}
                          fill="none"
                          stroke={cav.coreColor}
                          strokeWidth="1.7"
                          strokeOpacity="0.88"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                        />
                        {/* Flaking enamel/decay crumbs breaking away */}
                        {cIdx === 0 && (
                          <>
                            <circle
                              className="hero-caries-fleck"
                              cx={cav.cx - 4}
                              cy={cav.cy + 6}
                              r="1.9"
                              fill={cav.coreColor}
                            />
                            <circle
                              className="hero-caries-fleck"
                              cx={cav.cx + 5}
                              cy={cav.cy + 4}
                              r="1.4"
                              fill={cav.rimColor}
                            />
                          </>
                        )}
                      </g>
                    ))}
                  </svg>
                )}
              </span>
            );
          })}
        </span>
      </h1>
    </div>
  );
};
