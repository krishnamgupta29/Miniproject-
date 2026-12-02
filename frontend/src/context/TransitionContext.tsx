// [DENTRACE CODE MAP] frontend/src/context/TransitionContext.tsx
//   Role: Smooth page-transition state provider between Landing, Intake, and Studio.
//   Used by: App.tsx and navigation actions.
//   Uses: React Router.

import React, { createContext, useCallback, useContext, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import gsap from 'gsap';

interface TransitionContextValue {
  navigateWithIris: (to: string, e?: { clientX?: number; clientY?: number }) => void;
}

const TransitionContext = createContext<TransitionContextValue>({
  navigateWithIris: () => {},
});

/**
 * Calm clinical route transition: single subtle opacity curtain matching --bg (~360ms total).
 * Falls back to instant navigation when prefers-reduced-motion is enabled.
 */
export const TransitionProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const navigate = useNavigate();
  const overlayRef = useRef<HTMLDivElement>(null);
  const [isActive, setIsActive] = useState(false);

  const navigateWithIris = useCallback(
    (to: string, _e?: { clientX?: number; clientY?: number }) => {
      const prefersReduced =
        typeof window !== 'undefined' &&
        window.matchMedia('(prefers-reduced-motion: reduce)').matches;

      const el = overlayRef.current;
      if (prefersReduced || !el) {
        navigate(to);
        window.scrollTo(0, 0);
        return;
      }

      setIsActive(true);
      gsap.killTweensOf(el);

      const tl = gsap.timeline({
        onComplete: () => setIsActive(false),
      });

      tl.fromTo(
        el,
        { opacity: 0 },
        { opacity: 1, duration: 0.16, ease: 'power2.inOut' }
      )
        .add(() => {
          navigate(to);
          window.scrollTo(0, 0);
        })
        .to(el, { opacity: 0, duration: 0.2, ease: 'power2.out' });
    },
    [navigate]
  );

  return (
    <TransitionContext.Provider value={{ navigateWithIris }}>
      {children}
      <div
        ref={overlayRef}
        aria-hidden="true"
        style={{
          position: 'fixed',
          inset: 0,
          zIndex: 10000,
          pointerEvents: isActive ? 'all' : 'none',
          backgroundColor: 'var(--bg)',
          opacity: 0,
        }}
      />
    </TransitionContext.Provider>
  );
};

export const useIrisTransition = () => useContext(TransitionContext);
