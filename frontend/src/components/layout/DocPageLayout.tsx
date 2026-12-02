// [DENTRACE CODE MAP] frontend/src/components/layout/DocPageLayout.tsx
//   Role: Shared layout wrapper for documentation/legal routes.
//   Used by: views/DocPages.tsx.
//   Uses: SiteHeader.tsx, SiteFooter.tsx.

import React from 'react';
import { SiteHeader } from './SiteHeader';
import { SiteFooter } from './SiteFooter';
import buildMeta from '../../data/build_meta.json';

export interface DocTocItem {
  id: string;
  label: string;
}

export interface DocPageLayoutProps {
  kicker: string;
  title: string;
  subtitle: string;
  lastUpdated?: string;
  isLegalNotice?: boolean;
  toc: DocTocItem[];
  children: React.ReactNode;
}

export const DocPageLayout: React.FC<DocPageLayoutProps> = ({
  kicker,
  title,
  subtitle,
  lastUpdated = buildMeta.build_date,
  isLegalNotice = true,
  toc,
  children,
}) => {
  return (
    <div className="landing-v4-root">
      <SiteHeader />

      <main className="doc-page-main">
        <div className="container-v4 doc-grid">
          <aside className="doc-toc no-print" aria-label="On this page">
            <span className="mono-meta">CONTENTS</span>
            <ul className="doc-toc-list">
              {toc.map((item) => (
                <li key={item.id}>
                  <a href={`#${item.id}`}>{item.label}</a>
                </li>
              ))}
            </ul>
          </aside>

          <article className="doc-article">
            <header className="doc-article-header">
              <span className="section-kicker mono">{kicker}</span>
              <h1>{title}</h1>
              <p className="section-lead">{subtitle}</p>
              <div className="mono-meta" style={{ marginTop: '12px' }}>
                Last updated: {lastUpdated} &middot; Version {buildMeta.version} (Commit {buildMeta.commit_hash})
              </div>
            </header>

            {isLegalNotice && (
              <div className="doc-legal-notice" role="note">
                <strong>Scope Notice:</strong> This text describes the behaviour of this academic software and is not legal advice. Outputs remain <strong>Draft for dentist review. Not a diagnosis.</strong>
              </div>
            )}

            {children}
          </article>
        </div>
      </main>

      <SiteFooter />
    </div>
  );
};
