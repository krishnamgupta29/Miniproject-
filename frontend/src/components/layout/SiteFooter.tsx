// [DENTRACE CODE MAP] frontend/src/components/layout/SiteFooter.tsx
//   Role: Clinical boundary notice bar, navigation links, build metadata, and third-party dataset/mesh attributions.
//   Used by: LandingView.tsx, DocPageLayout.tsx.
//   Uses: data/build_meta.json.

import React from 'react';
import { Link } from 'react-router-dom';
import buildMeta from '../../data/build_meta.json';

export const SiteFooter: React.FC = () => {
  const contactEmail =
    (import.meta as unknown as { env?: Record<string, string | undefined> }).env?.VITE_CONTACT_EMAIL ||
    buildMeta.contact_email;

  return (
    <footer id="resources" className="site-footer" role="contentinfo">
      <div className="site-footer-notice-bar">
        <div className="container-v4 footer-notice-inner">
          <span className="footer-notice-badge">CLINICAL BOUNDARY</span>
          <p>
            Draft for dentist review. Not a diagnosis. Academic prototype — not cleared or certified by FDA, CE, or EU MDR.
          </p>
        </div>
      </div>

      <div className="container-v4 site-footer-grid">
        <div className="footer-col">
          <h3 className="footer-col-title">PRODUCT</h3>
          <ul className="footer-links">
            <li><Link to="/intake">Start examination</Link></li>
            <li><Link to="/studio">Open examination studio</Link></li>
            <li><a href="/#workflow">Clinical workflow</a></li>
            <li><a href="/#claim-pack">Pre-auth Claim Pack</a></li>
            <li><Link to="/changelog">Changelog &amp; versions</Link></li>
          </ul>
        </div>

        <div className="footer-col">
          <h3 className="footer-col-title">CLINICAL AND SAFETY</h3>
          <ul className="footer-links">
            <li><a href="/#statement">Statement &amp; intended scope</a></li>
            <li><Link to="/clinical-notice">Clinical &amp; legal notice</Link></li>
            <li><a href="/#clinician-control">Clinician in control</a></li>
            <li><a href="/#validation">Validation benchmarks</a></li>
            <li><Link to="/models">Model &amp; system cards</Link></li>
          </ul>
        </div>

        <div className="footer-col">
          <h3 className="footer-col-title">LEGAL</h3>
          <ul className="footer-links">
            <li><Link to="/privacy">Privacy &amp; data handling</Link></li>
            <li><Link to="/terms">Terms &amp; disclaimers</Link></li>
            <li><Link to="/licences">Open-source &amp; model licences</Link></li>
            <li><Link to="/accessibility">Accessibility statement</Link></li>
            <li><Link to="/security">Security architecture</Link></li>
          </ul>
        </div>

        <div className="footer-col">
          <h3 className="footer-col-title">RESOURCES</h3>
          <ul className="footer-links">
            {buildMeta.repo_url && (
              <li>
                <a href={buildMeta.repo_url} target="_blank" rel="noreferrer">
                  Source repository (GitHub)
                </a>
              </li>
            )}
            {buildMeta.issues_url && (
              <li>
                <a href={buildMeta.issues_url} target="_blank" rel="noreferrer">
                  Issue tracker (GitHub Issues)
                </a>
              </li>
            )}
            {contactEmail && (
              <li>
                <a href={`mailto:${contactEmail}`}>{contactEmail}</a>
              </li>
            )}
            <li>
              <Link to="/licences">Open-source &amp; model licences</Link>
            </li>
            <li>
              <Link to="/accessibility">Keyboard shortcuts &amp; accessibility notes</Link>
            </li>
            <li>
              <a href="/#faq">Frequently asked questions</a>
            </li>
          </ul>
        </div>
      </div>

      <div className="container-v4 site-footer-bottom">
        <div className="footer-build-meta mono">
          <span>{buildMeta.app_name} v{buildMeta.version}</span>
          <span aria-hidden="true">&middot;</span>
          <span>Commit {buildMeta.commit_hash}</span>
          <span aria-hidden="true">&middot;</span>
          <span>Build {buildMeta.build_date}</span>
          <span aria-hidden="true">&middot;</span>
          <span>127.0.0.1 Offline Mode</span>
        </div>
        <div className="footer-copyright">
          &copy; 2026 {buildMeta.team}. BodyParts3D mesh CC-BY-SA-2.1-JP. DENTEX: Zenodo record 7812323 lists CC BY 4.0; some project pages list CC BY-NC-SA; this project follows the stricter terms: attribution, non-commercial use, share-alike. DenPAR CC BY 4.0 (Rasnayaka et al., Scientific Data 12, 1615, 2025). RCT-PEARL CC BY 4.0 (Zenodo 24033967).
        </div>
      </div>
    </footer>
  );
};
