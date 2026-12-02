// [DENTRACE CODE MAP] frontend/src/App.tsx
//   Role: Client-side React Router routes (/, /intake, /workstation, /studio, /privacy, /terms, /licences, /models, /security).
//   Used by: main.tsx.
//   Uses: views/*.tsx, ThemeContext, TransitionContext.

import React, { Suspense } from 'react';
import { BrowserRouter, Routes, Route } from 'react-router-dom';
import { ThemeProvider } from './context/ThemeContext';
import { TransitionProvider } from './context/TransitionContext';
import { LandingView } from './views/LandingView';
import './styles/landing.css';

const IntakeView = React.lazy(() => import('./views/IntakeView').then((m) => ({ default: m.IntakeView })));
const DentraceStudioView = React.lazy(() =>
  import('./views/DentraceStudioView').then((m) => ({ default: m.DentraceStudioView }))
);

const PrivacyPage = React.lazy(() => import('./views/DocPages').then((m) => ({ default: m.PrivacyPage })));
const TermsPage = React.lazy(() => import('./views/DocPages').then((m) => ({ default: m.TermsPage })));
const LicencesPage = React.lazy(() => import('./views/DocPages').then((m) => ({ default: m.LicencesPage })));
const AccessibilityPage = React.lazy(() =>
  import('./views/DocPages').then((m) => ({ default: m.AccessibilityPage }))
);
const SecurityPage = React.lazy(() => import('./views/DocPages').then((m) => ({ default: m.SecurityPage })));
const ChangelogPage = React.lazy(() => import('./views/DocPages').then((m) => ({ default: m.ChangelogPage })));
const ModelsDocPage = React.lazy(() => import('./views/DocPages').then((m) => ({ default: m.ModelsDocPage })));
const ClinicalNoticePage = React.lazy(() =>
  import('./views/DocPages').then((m) => ({ default: m.ClinicalNoticePage }))
);

const AppRoutes: React.FC = () => {
  return (
    <Suspense
      fallback={
        <div style={{ minHeight: '100vh', background: 'var(--bg)', color: 'var(--ink)' }} />
      }
    >
      <Routes>
        <Route path="/" element={<LandingView />} />
        <Route path="/intake" element={<IntakeView />} />
        <Route path="/studio" element={<DentraceStudioView />} />
        <Route path="/workstation" element={<DentraceStudioView />} />
        <Route path="/privacy" element={<PrivacyPage />} />
        <Route path="/terms" element={<TermsPage />} />
        <Route path="/licences" element={<LicencesPage />} />
        <Route path="/accessibility" element={<AccessibilityPage />} />
        <Route path="/security" element={<SecurityPage />} />
        <Route path="/changelog" element={<ChangelogPage />} />
        <Route path="/models" element={<ModelsDocPage />} />
        <Route path="/clinical-notice" element={<ClinicalNoticePage />} />
      </Routes>
    </Suspense>
  );
};

export const App: React.FC = () => (
  <ThemeProvider>
    <BrowserRouter>
      <TransitionProvider>
        <AppRoutes />
      </TransitionProvider>
    </BrowserRouter>
  </ThemeProvider>
);

export default App;
