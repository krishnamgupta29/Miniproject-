// [DENTRACE CODE MAP] frontend/src/components/layout/SiteHeader.tsx
//   Role: Top navigation bar, theme toggle, and Start Examination CTA.
//   Used by: LandingView.tsx, DocPageLayout.tsx.
//   Uses: ThemeContext.

import React, { useEffect, useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { useTheme } from '../../context/ThemeContext';
import { useIrisTransition } from '../../context/TransitionContext';

export interface SiteHeaderProps {
  compactOnScroll?: boolean;
  showProgress?: boolean;
}

const NAV_LINKS = [
  { label: 'Overview', href: '/#overview' },
  { label: 'Workflow', href: '/#workflow' },
  { label: 'Validation', href: '/#validation' },
  { label: 'Privacy & security', href: '/#privacy' },
  { label: 'Resources', href: '/#resources' },
];

export const SiteHeader: React.FC<SiteHeaderProps> = ({
  compactOnScroll = true,
  showProgress = true,
}) => {
  const { theme, toggleTheme } = useTheme();
  const { navigateWithIris } = useIrisTransition();
  const navigate = useNavigate();
  const location = useLocation();
  const [isCompact, setIsCompact] = useState(false);
  const [scrollPct, setScrollPct] = useState(0);
  const [drawerOpen, setDrawerOpen] = useState(false);

  useEffect(() => {
    const handleScroll = () => {
      const y = window.scrollY || 0;
      if (compactOnScroll) {
        setIsCompact(y > 42);
      }
      if (showProgress) {
        const docH = document.documentElement.scrollHeight - window.innerHeight;
        setScrollPct(docH > 0 ? Math.max(0, Math.min(100, (y / docH) * 100)) : 0);
      }
    };
    handleScroll();
    window.addEventListener('scroll', handleScroll, { passive: true });
    return () => window.removeEventListener('scroll', handleScroll);
  }, [compactOnScroll, showProgress]);

  useEffect(() => {
    if (!drawerOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setDrawerOpen(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [drawerOpen]);

  const handleNavClick = (e: React.MouseEvent<HTMLAnchorElement>, href: string) => {
    setDrawerOpen(false);
    const [, hash] = href.split('#');
    if (location.pathname === '/' && hash) {
      e.preventDefault();
      if (hash === 'overview') {
        window.scrollTo({ top: 0, behavior: 'smooth' });
        return;
      }
      const target = document.getElementById(hash);
      if (target) {
        target.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
      return;
    }
    e.preventDefault();
    navigate(href);
  };

  return (
    <header className={`site-header ${isCompact ? 'is-compact' : ''}`} role="banner">
      <div className="site-header-inner">
        <a
          href="/"
          className="site-brand"
          aria-label="DENTRACE Home"
          onClick={(e) => {
            e.preventDefault();
            setDrawerOpen(false);
            if (location.pathname === '/') {
              window.scrollTo({ top: 0, behavior: 'smooth' });
            } else {
              navigate('/');
            }
          }}
        >
          <span className="site-brand-mark">dentrace</span>
          <span className="site-brand-sub">OPG Decision Support</span>
        </a>

        <nav className="site-nav-desktop" aria-label="Primary navigation">
          {NAV_LINKS.map((item) => (
            <a
              key={item.label}
              href={item.href}
              className="site-nav-link link-draw"
              onClick={(e) => handleNavClick(e, item.href)}
            >
              {item.label}
            </a>
          ))}
        </nav>

        <div className="site-header-actions">
          <button
            type="button"
            className="btn-primary site-header-cta"
            onClick={(e) => navigateWithIris('/intake', e)}
          >
            Start examination
          </button>

          <button
            type="button"
            className="site-drawer-toggle"
            aria-expanded={drawerOpen}
            aria-controls="mobile-nav-drawer"
            aria-label={drawerOpen ? 'Close menu' : 'Open navigation menu'}
            onClick={() => setDrawerOpen((v) => !v)}
          >
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
              {drawerOpen ? (
                <>
                  <line x1="18" y1="6" x2="6" y2="18" />
                  <line x1="6" y1="6" x2="18" y2="18" />
                </>
              ) : (
                <>
                  <line x1="3" y1="7" x2="21" y2="7" />
                  <line x1="3" y1="12" x2="21" y2="12" />
                  <line x1="3" y1="17" x2="21" y2="17" />
                </>
              )}
            </svg>
          </button>
        </div>
      </div>

      {showProgress && (
        <div className="site-scroll-track" aria-hidden="true">
          <div className="site-scroll-fill" style={{ width: `${scrollPct.toFixed(1)}%` }} />
        </div>
      )}

      {drawerOpen && (
        <nav id="mobile-nav-drawer" className="site-nav-drawer" aria-label="Mobile navigation">
          {NAV_LINKS.map((item) => (
            <a
              key={item.label}
              href={item.href}
              className="site-drawer-link"
              onClick={(e) => handleNavClick(e, item.href)}
            >
              {item.label}
            </a>
          ))}
          <button
            type="button"
            className="btn-primary"
            style={{ width: '100%', marginTop: '8px' }}
            onClick={(e) => {
              setDrawerOpen(false);
              navigateWithIris('/intake', e);
            }}
          >
            Start examination
          </button>
        </nav>
      )}
    </header>
  );
};
