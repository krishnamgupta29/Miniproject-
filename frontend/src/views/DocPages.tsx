// [DENTRACE CODE MAP] frontend/src/views/DocPages.tsx
//   Role: Documentation & legal pages (/privacy, /terms, /licences, /accessibility, /security, /changelog, /models, /clinical-notice).
//   Used by: App.tsx.
//   Uses: data/licences.json, data/build_meta.json, DocPageLayout.tsx.

import React from 'react';
import { Link } from 'react-router-dom';
import { DocPageLayout } from '../components/layout/DocPageLayout';
import buildMeta from '../data/build_meta.json';
import licencesData from '../data/licences.json';
import resultsData from '../data/results.json';

/* =========================================================================
   1. /privacy — Truthful Local-First Privacy & Data Handling
   ========================================================================= */
export const PrivacyPage: React.FC = () => (
  <DocPageLayout
    kicker="DOCUMENTATION &middot; PRIVACY NOTICE"
    title="Privacy & Local Data Handling"
    subtitle="How DENTRACE stores radiographs, patient intake metadata, DICOM headers, logs, and deletion requests on this computer."
    toc={[
      { id: 'execution-boundary', label: '1. Loopback Execution Boundary' },
      { id: 'data-collected', label: '2. Clinical Data Stored Locally' },
      { id: 'dicom-scrub', label: '3. DICOM Tag Scrubber' },
      { id: 'at-rest', label: '4. Encryption & Storage Advisory' },
      { id: 'deletion', label: '5. Deleting Stored Studies' },
    ]}
  >
    <section id="execution-boundary" className="doc-section">
      <h2>1. Loopback Execution Boundary (127.0.0.1)</h2>
      <p>
        DENTRACE runs completely on your local host: Vite production bundles are served by FastAPI on <code>127.0.0.1:8000</code>, neural screening models run locally on ONNX Runtime, and narrative drafting runs locally via Ollama at <code>127.0.0.1:11434</code>. HTTP responses set <code>Content-Security-Policy: connect-src &apos;self&apos;</code> so browser scripts cannot send data to remote servers.
      </p>
    </section>

    <section id="data-collected" className="doc-section">
      <h2>2. Clinical Data Stored Locally</h2>
      <p>When a study is staged on <code>/intake</code>, optional and structural metadata stored in the local SQLite database (<code>data/dentrace.db</code> or <code>%LOCALAPPDATA%\DENTRACE\data</code>) covers:</p>
      <ul>
        <li><code>patient_anonymous_id</code>, <code>patient_name</code>, <code>patient_age</code>, <code>patient_sex</code></li>
        <li><code>referring_dentist</code>, <code>insurer</code>, <code>policy_number</code>, <code>acquisition_date</code></li>
        <li><code>clinical_indication</code>, <code>chief_complaint</code>, <code>symptoms</code></li>
        <li>Uploaded radiograph file buffers, computed findings, review states, and exported Claim Pack PDF references.</li>
      </ul>
    </section>

    <section id="dicom-scrub" className="doc-section">
      <h2>3. DICOM Anonymization Behaviour</h2>
      <p>
        For uploaded DICOM files (<code>.dcm</code>), <code>backend/storage/file_manager.py</code> executes <code>remove_private_tags()</code> and overwrites 18 standard DICOM header attributes (including <code>PatientName</code>, <code>PatientID</code>, <code>PatientBirthDate</code>, <code>OperatorsName</code>, and <code>ReferringPhysicianName</code>) with <code>"ANONYMIZED"</code>.
      </p>
      <p>
        The loader also checks the <code>BurnedInAnnotation</code> header flag (<code>"YES"</code> or <code>"Y"</code>) to issue an intake warning when text may appear in pixel data. <strong>Diagnostic pixels themselves are not OCR-scanned or masked.</strong>
      </p>
    </section>

    <section id="at-rest" className="doc-section">
      <h2>4. At-Rest Storage &amp; Logging</h2>
      <ul>
        <li><strong>Database encryption:</strong> <code>data/dentrace.db</code> and image directories are <strong>not encrypted at rest by default</strong> in SQLite. Use OS full-disk encryption (BitLocker on Windows, FileVault on macOS, LUKS on Linux) when staging identifiable patient scans.</li>
        <li><strong>Server request logs:</strong> <code>backend/main.py</code> logs only the HTTP method, path (without query strings), status code, duration in milliseconds, and Python exception class names. Patient names, policy numbers, image filenames, and request bodies are excluded.</li>
      </ul>
    </section>

    <section id="deletion" className="doc-section">
      <h2>5. Deleting Stored Studies</h2>
      <p>
        Issuing <code>DELETE /api/v1/studies/{'{study_id}'}?hard_delete=true</code> removes the SQLite study record, cascade-deletes child findings and pre-authorization reports, and deletes associated radiograph files on disk.
      </p>
    </section>
  </DocPageLayout>
);

/* =========================================================================
   2. /terms — Academic Status & Source Code Terms
   ========================================================================= */
export const TermsPage: React.FC = () => (
  <DocPageLayout
    kicker="DOCUMENTATION &middot; TERMS OF USE"
    title="Terms &amp; Academic Disclaimers"
    subtitle="Conditions governing academic demonstration, repository code usage, and liability boundaries."
    toc={[
      { id: 'repo-licence-gap', label: '1. Repository Source Licence' },
      { id: 'academic-boundary', label: '2. Academic Non-Clinical Status' },
      { id: 'warranty', label: '3. No Warranty' },
      { id: 'third-party-terms', label: '4. Third-Party Weight Restrictions' },
    ]}
  >
    <section id="repo-licence-gap" className="doc-section">
      <h2>1. Repository Source Licence</h2>
      <p>
        Licence terms for the DENTRACE source code are to be specified by the authors (no top-level <code>LICENSE</code> file is present in commit <code>{buildMeta.commit_hash}</code>). Authored by {buildMeta.team}.
      </p>
    </section>

    <section id="academic-boundary" className="doc-section">
      <h2>2. Academic Non-Clinical Status</h2>
      <p>
        DENTRACE is built solely as an academic prototype for software engineering and computer vision coursework. It must not be represented as a cleared medical device or substituted for independent clinical assessment by a licensed dentist.
      </p>
    </section>

    <section id="warranty" className="doc-section">
      <h2>3. No Warranty</h2>
      <p>
        The software, sample weights, and documentation are provided &ldquo;AS IS&rdquo;, without warranty of any kind, express or implied, including fitness for clinical triage, diagnostic accuracy, or payer reimbursement approval.
      </p>
    </section>

    <section id="third-party-terms" className="doc-section">
      <h2>4. Third-Party Weight Restrictions</h2>
      <p>
        Included sample assets and model weights remain subject to their upstream terms, including non-commercial restrictions on DENTEX (<code>CC-BY-NC-SA</code>), Qwen2.5-3B (<code>Qwen Research License Agreement</code>), and copyleft obligations under Ultralytics YOLOv8 (<code>AGPL-3.0</code>). Review <Link to="/licences" className="text-link">Open-Source &amp; Model Licences</Link>.
      </p>
    </section>
  </DocPageLayout>
);

/* =========================================================================
   3. /licences — Third-Party Software, Fonts, Meshes & Weights
   ========================================================================= */
export const LicencesPage: React.FC = () => (
  <DocPageLayout
    kicker="ATTRIBUTION &middot; OPEN SOURCE &amp; WEIGHTS"
    title="Open-Source, Font &amp; Model Licences"
    subtitle={`Complete attribution inventory generated directly from frontend/package-lock.json (${licencesData.npm_lock_total_packages} total npm nodes), Python virtual environment (${licencesData.python_installed_total} installed distributions), docs/MODELS.md, and OFL fonts.`}
    toc={[
      { id: 'datasets-models', label: '1. Models, Meshes & Datasets' },
      { id: 'fonts', label: '2. Bundled Offline Fonts' },
      { id: 'npm-deps', label: '3. Frontend NPM Direct Packages' },
      { id: 'python-deps', label: '4. Backend Python Core Libraries' },
    ]}
  >
    <section id="datasets-models" className="doc-section">
      <h2>1. Models, Meshes &amp; Datasets</h2>
      <div className="table-scroll-wrap card-surface" tabIndex={0} role="region" aria-label="Models and assets licences table" style={{ marginTop: '12px' }}>
        <table className="clinical-table" aria-label="Models and Anatomical Assets Licence Table">
          <thead>
            <tr>
              <th>Component / Asset</th>
              <th>Source / Upstream</th>
              <th>Licence</th>
              <th>Notes</th>
            </tr>
          </thead>
          <tbody>
            {licencesData.models_and_assets.map((m) => (
              <tr key={m.name}>
                <td><strong>{m.name}</strong></td>
                <td>{m.source}</td>
                <td className="mono">{m.license}</td>
                <td>{m.notes}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>

    <section id="fonts" className="doc-section">
      <h2>2. Bundled Offline Fonts (<code>@fontsource</code>)</h2>
      <div className="table-scroll-wrap card-surface" tabIndex={0} role="region" aria-label="Bundled fonts licence table" style={{ marginTop: '12px' }}>
        <table className="clinical-table" aria-label="Bundled Fonts Table">
          <thead>
            <tr>
              <th>Typeface</th>
              <th>Package</th>
              <th>Licence</th>
              <th>Role</th>
            </tr>
          </thead>
          <tbody>
            {licencesData.fonts.map((f) => (
              <tr key={f.package}>
                <td><strong>{f.family}</strong></td>
                <td className="mono">{f.package}</td>
                <td className="mono">{f.license}</td>
                <td>{f.usage}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>

    <section id="npm-deps" className="doc-section">
      <h2>3. Frontend Direct Dependencies ({licencesData.npm_direct.length} listed &middot; {licencesData.npm_lock_total_packages} total in lockfile)</h2>
      <div className="table-scroll-wrap card-surface" tabIndex={0} role="region" aria-label="Frontend npm dependencies table" style={{ marginTop: '12px' }}>
        <table className="clinical-table compact-table" aria-label="Frontend NPM Packages">
          <thead>
            <tr>
              <th>Package</th>
              <th>Version</th>
              <th>SPDX Licence</th>
              <th>Scope</th>
            </tr>
          </thead>
          <tbody>
            {licencesData.npm_direct.map((pkg) => (
              <tr key={pkg.name}>
                <td className="mono">{pkg.name}</td>
                <td className="mono">{pkg.version}</td>
                <td className="mono">{pkg.license}</td>
                <td className="mono">{pkg.role}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>

    <section id="python-deps" className="doc-section">
      <h2>4. Backend Core Python Packages &amp; Dataset Credits</h2>
      <p style={{ marginBottom: '12px' }}>
        <strong>IOPA Dataset Credits:</strong> DenPAR (CC BY 4.0 &mdash; Rasnayaka et al., <em>Scientific Data</em> 12, 1615, 2025) and RCT-PEARL (CC BY 4.0 &mdash; Zenodo record 24033967). ResNet18 uses torchvision code (BSD-3-Clause) with weights initialised from ImageNet-pretrained weights (ImageNet terms: non-commercial research).
      </p>
      <div className="table-scroll-wrap card-surface" tabIndex={0} role="region" aria-label="Backend Python packages table" style={{ marginTop: '12px' }}>
        <table className="clinical-table compact-table" aria-label="Backend Python Packages">
          <thead>
            <tr>
              <th>Distribution</th>
              <th>Version</th>
              <th>Declared Licence Metadata</th>
            </tr>
          </thead>
          <tbody>
            {licencesData.python_core.map((py) => (
              <tr key={py.name}>
                <td className="mono">{py.name}</td>
                <td className="mono">{py.version}</td>
                <td>{py.license}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  </DocPageLayout>
);

/* =========================================================================
   4. /accessibility — WCAG 2.1 AA, Keyboard & Motion Access
   ========================================================================= */
export const AccessibilityPage: React.FC = () => (
  <DocPageLayout
    kicker="CONFORMANCE &middot; ACCESSIBILITY"
    title="Accessibility Statement"
    subtitle="Design and verification steps taken against WCAG 2.1 Level AA across Light (Clinic) and Dark (Operatory) themes."
    toc={[
      { id: 'contrast', label: '1. Contrast & Theme Palettes' },
      { id: 'keyboard', label: '2. Keyboard Operation' },
      { id: 'motion', label: '3. Reduced Motion Fallbacks' },
      { id: 'limits-a11y', label: '4. Known Scope Boundaries' },
    ]}
  >
    <section id="contrast" className="doc-section">
      <h2>1. Contrast &amp; Theme Verification</h2>
      <p>
        Every body text, heading, button state (default, hover, focus ring, disabled), and interactive UI border pair across both Light &ldquo;Clinic&rdquo; (<code>#F4F7F7</code> / <code>#FFFFFF</code>) and Dark &ldquo;Operatory&rdquo; (<code>#0A1418</code> / <code>#101C22</code>) modes is checked programmatically via <code>scripts/ui/check_contrast.py</code> (minimum 4.5:1 normal text, 3.0:1 UI controls and focus rings).
      </p>
    </section>

    <section id="keyboard" className="doc-section">
      <h2>2. Keyboard Operation &amp; Landmarks</h2>
      <ul>
        <li>Standard semantic regions (<code>header</code>, <code>nav</code>, <code>main</code>, <code>section</code>, <code>footer</code>) and native interactive controls (<code>button</code>, <code>a</code>, <code>details/summary</code>, <code>select</code>, <code>input</code>).</li>
        <li>2 px solid high-contrast focus outlines (<code>:focus-visible</code>) across navigation, audit triage tables, page switcher thumbnails, and Studio viewer panels.</li>
        <li>Responsive navigation drawer under 900 px supports <code>Escape</code> key dismissal.</li>
      </ul>
    </section>

    <section id="motion" className="doc-section">
      <h2>3. Reduced Motion Support</h2>
      <p>
        Enabling <code>prefers-reduced-motion: reduce</code> disables smooth Lenis wheel inertia, unpins the scroll-driven hero animation, disables route curtain transitions, pauses scan sweeps, and stops loading tooth rotation.
      </p>
    </section>

    <section id="limits-a11y" className="doc-section">
      <h2>4. Known Limitations</h2>
      <p>
        Radiograph zoom/pan canvas tools inside <code>/studio</code> remain visually oriented for dental radiographic interpretation; all tabular findings and audit confirmations remain operable via keyboard controls.
      </p>
    </section>
  </DocPageLayout>
);

/* =========================================================================
   5. /security — Localhost Threat Model & Backend Controls
   ========================================================================= */
export const SecurityPage: React.FC = () => (
  <DocPageLayout
    kicker="ARCHITECTURE &middot; SECURITY"
    title="Security Model &amp; Verification"
    subtitle="Audited HTTP headers, optional local authentication, input validation, and known operational caveats."
    toc={[
      { id: 'threat-boundary', label: '1. Localhost Trust Boundary' },
      { id: 'csp-headers', label: '2. HTTP CSP & CORS Headers' },
      { id: 'input-validation', label: '3. Upload & Input Controls' },
      { id: 'known-gaps', label: '4. Explicit Security Gaps' },
      { id: 'reporting', label: '5. Reporting Security Issues' },
    ]}
  >
    <section id="threat-boundary" className="doc-section">
      <h2>1. Localhost Trust Boundary</h2>
      <p>
        The backend binds solely to <code>127.0.0.1:8000</code> and communicates only with local SQLite storage and the local Ollama daemon on <code>127.0.0.1:11434</code>.
      </p>
    </section>

    <section id="csp-headers" className="doc-section">
      <h2>2. HTTP CSP &amp; CORS Headers</h2>
      <p>All FastAPI responses emit the security header set configured in <code>backend/main.py</code>:</p>
      <pre className="trace-pre mono">
{`Content-Security-Policy:
  default-src 'self';
  script-src 'self' 'unsafe-inline';
  style-src 'self' 'unsafe-inline';
  img-src 'self' data: blob:;
  connect-src 'self'

CORS allowed origins: restricted strictly to loopback 127.0.0.1 and localhost origins`}
      </pre>
    </section>

    <section id="input-validation" className="doc-section">
      <h2>3. Upload &amp; Input Controls</h2>
      <ul>
        <li>Maximum upload size enforced at <code>50 MB</code> (<code>MAX_UPLOAD_SIZE_BYTES</code>).</li>
        <li>Accepted extensions strictly filtered to <code>.png</code>, <code>.jpg</code>, <code>.jpeg</code>, <code>.tif</code>, <code>.tiff</code>, <code>.dcm</code> with minimum resolution <code>900 &times; 450</code> and OPG aspect bounds <code>1.35&ndash;3.20</code>.</li>
        <li>Optional <code>LOCAL_API_KEY</code> environment variable gates <code>/api/v1/*</code> endpoints (excluding <code>/api/v1/health</code>) behind <code>X-DENTRACE-TOKEN</code> / Bearer auth.</li>
      </ul>
    </section>

    <section id="known-gaps" className="doc-section">
      <h2>4. Explicit Security Caveats</h2>
      <ul>
        <li><strong>No Python-level rate limiting:</strong> Relies on <code>127.0.0.1</code> loopback binding and upload size bounds.</li>
        <li><strong>No default database encryption:</strong> SQLite storage relies on host OS full-disk encryption.</li>
        <li><strong>Standalone defaults:</strong> Running uvicorn without setting <code>DENTRACE_API_KEY</code> leaves <code>LOCAL_API_KEY</code> unset for local chairside evaluation.</li>
      </ul>
    </section>

    <section id="reporting" className="doc-section">
      <h2>5. Reporting Security Issues</h2>
      <p>
        {buildMeta.issues_url ? (
          <>
            Please open an issue on the project repository (<a href={buildMeta.issues_url} target="_blank" rel="noreferrer" className="text-link">GitHub Issues</a>) or consult <code>SECURITY.md</code> at the repository root.
          </>
        ) : (
          <>
            Consult <code>SECURITY.md</code> at the repository root or contact maintainers via the repository issue tracker (configure <code>VITE_REPO_URL</code> to link the hosted repository directly).
          </>
        )}
      </p>
    </section>
  </DocPageLayout>
);

/* =========================================================================
   6. /changelog — Version History & Measured Releases
   ========================================================================= */
export const ChangelogPage: React.FC = () => (
  <DocPageLayout
    kicker="RELEASE LOG &middot; VERSION HISTORY"
    title="Changelog &amp; Build Provenance"
    subtitle="Reconciled commit timeline and benchmark milestones recorded directly from git history."
    isLegalNotice={false}
    toc={[
      { id: 'current-build', label: '1. Active Build' },
      { id: 'git-commits', label: '2. Repository Commits' },
      { id: 'v4-update', label: '3. v4 Clinical Documentation Update' },
    ]}
  >
    <section id="current-build" className="doc-section">
      <h2>1. Active Build Metadata</h2>
      <ul>
        <li><strong>Version:</strong> <code>v{buildMeta.version}</code> (<code>backend/config.py</code>)</li>
        <li><strong>HEAD Commit:</strong> <code>{buildMeta.commit_hash}</code></li>
        <li><strong>Generated Date:</strong> <code>{buildMeta.build_date}</code></li>
      </ul>
    </section>

    <section id="git-commits" className="doc-section">
      <h2>2. Repository Commits</h2>
      <div className="table-scroll-wrap card-surface" tabIndex={0} role="region" aria-label="Git commit changelog table" style={{ marginTop: '12px' }}>
        <table className="clinical-table compact-table" aria-label="Git commit changelog">
          <thead>
            <tr>
              <th>Commit</th>
              <th>Date</th>
              <th>Summary</th>
            </tr>
          </thead>
          <tbody>
            {buildMeta.commits.map((c) => (
              <tr key={c.hash}>
                <td className="mono">{c.hash}</td>
                <td className="mono">{c.date}</td>
                <td>{c.subject}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>

    <section id="v4-update" className="doc-section">
      <h2>3. v4 Clinical Documentation &amp; Production Serving Update</h2>
      <ul>
        <li>Replaced prototype landing tokens with adult Clinic Light / Operatory Dark medical documentation typography (Source Serif 4, Source Sans 3, IBM Plex Mono).</li>
        <li>Served built frontend directly through FastAPI at <code>127.0.0.1:8000</code> and verified live network requests free of Vite development artifacts.</li>
        <li>Added 95% Wilson confidence intervals for exact FDI accuracy (<code>{resultsData.fdi_numbering.wilson_ci_95}</code>) and first-attempt checker pass (<code>{resultsData.narrative_synthesis.wilson_ci_95}</code>) alongside explicit ONNX FP32 baseline reconciliation (<code>0.4420</code>).</li>
      </ul>
    </section>
  </DocPageLayout>
);

/* =========================================================================
   7. /models — Technical Model & System Cards
   ========================================================================= */
export const ModelsDocPage: React.FC = () => (
  <DocPageLayout
    kicker="TECHNICAL DOCUMENTATION &middot; MODELS"
    title="Model Inventory &amp; Evaluation Cards"
    subtitle="Checkpoint checksums, quantization notes, ONNX FP32 vs INT8 baseline reconciliation, and known performance bounds."
    isLegalNotice={false}
    toc={[
      { id: 'seg-card', label: '1. Primary Pathology Segmenter' },
      { id: 'fdi-card', label: '2. FDI Anatomical Numbering' },
      { id: 'slm-card', label: '3. Local SLM Narrative Drafter' },
      { id: 'optional-card', label: '4. Secondary & Optional Weights' },
    ]}
  >
    <section id="seg-card" className="doc-section">
      <h2>1. Primary Pathology Segmenter (<code>dentex_yolov8n_seg_static_qdq_int8.onnx</code>)</h2>
      <ul>
        <li><strong>Architecture &amp; Format:</strong> YOLOv8n-Seg Static QDQ INT8 (segmentation head excluded from quantization), 6.89 MB.</li>
        <li><strong>Validation Benchmark:</strong> <code>0.4253</code> Mask mAP50 vs exported ONNX FP32 baseline <code>0.4420</code> (<code>-0.0167</code> drop across 141 DENTEX validation OPGs, <code>n=689</code> instances). PyTorch checkpoint evaluates to <code>0.4431</code> on the same split; Epoch 25 training logged <code>0.4460</code>.</li>
        <li><strong>Per-Class Validation:</strong> Impacted tooth <code>0.8423</code> (n=109), deep caries <code>0.3997</code> (n=121), caries <code>0.3189</code> (n=427), periapical lesion <code>0.1402</code> (n=32).</li>
      </ul>
    </section>

    <section id="fdi-card" className="doc-section">
      <h2>2. FDI Tooth Indexer (<code>dentex_fdi_yolov8s_best.onnx</code>)</h2>
      <ul>
        <li><strong>Format:</strong> ONNX FP32, 960&times;960 input, 42.92 MB, paired with deterministic duplicate-suppression post-processing.</li>
        <li><strong>Test Benchmark:</strong> <code>94.87%</code> exact end-to-end FDI accuracy (95% Wilson CI: <code>{resultsData.fdi_numbering.wilson_ci_95}</code>; <code>2,589 / 2,729</code> teeth across 96 DENTEX test radiographs).</li>
        <li><strong>Per-Position Range:</strong> Highest on central incisors (<code>98.93%</code>) and third molars (<code>98.67%</code>); lowest on second molars (<code>91.33%</code>).</li>
      </ul>
    </section>

    <section id="slm-card" className="doc-section">
      <h2>3. Local Narrative Synthesizer (<code>qwen2.5:3b</code> via Ollama)</h2>
      <ul>
        <li><strong>Licence:</strong> <code>Qwen Research License Agreement</code> (Non-Commercial; verified via <code>ollama show qwen2.5:3b --license</code>).</li>
        <li><strong>Role Boundary:</strong> Never determines diagnoses, FDI numbers, or CDT codes. Reformats verified deterministic JSON findings into Sections 5 &amp; 7 strings validated by Python completeness checks.</li>
      </ul>
    </section>

    <section id="optional-card" className="doc-section">
      <h2>4. Secondary Checkpoints</h2>
      <ul>
        <li><code>best.onnx</code> (10.11 MB, YOLO11n): Secondary box screener explicitly tagged <code>has_mask: false</code>.</li>
        <li><code>denpar_yolov8n_pose_960_fp32.onnx</code> (12.40 MB), <code>rct_pearl_yolov8n_seg_640_fp32.onnx</code> (13.16 MB), <code>rct_filling_quality_resnet18_fp32.onnx</code> (42.63 MB): Optional IOPA module (DenPAR CC BY 4.0, RCT-PEARL CC BY 4.0, Ultralytics AGPL-3.0, torchvision BSD-3-Clause / ImageNet non-commercial research weights).</li>
      </ul>
    </section>
  </DocPageLayout>
);

/* =========================================================================
   8. /clinical-notice — Mandatory Clinical Boundary & Intended Use
   ========================================================================= */
export const ClinicalNoticePage: React.FC = () => (
  <DocPageLayout
    kicker="REGULATORY &amp; SAFETY &middot; CLINICAL NOTICE"
    title="Clinical Notice &amp; Intended Use Boundary"
    subtitle="Draft for dentist review. Not a diagnosis."
    toc={[
      { id: 'regulatory-status', label: '1. Regulatory Status' },
      { id: 'dentist-duty', label: '2. Dentist Responsibility' },
      { id: 'failure-modes', label: '3. Known Clinical Risks' },
    ]}
  >
    <section id="regulatory-status" className="doc-section">
      <h2>1. Regulatory Status</h2>
      <p>
        DENTRACE is not cleared, approved, or certified by the U.S. FDA, European CE/MDR, CDSCO, or any other medical-device authority. It is distributed purely for academic research and technical demonstration.
      </p>
    </section>

    <section id="dentist-duty" className="doc-section">
      <h2>2. Dentist Review Authority</h2>
      <p>
        Every radiograph examination, lesion confirmation, FDI tooth correction, urgency rating, and pre-authorization CDT justification requires independent clinical evaluation of original uncompressed imaging, patient history, and intraoral examination by a licensed dental practitioner.
      </p>
    </section>

    <section id="failure-modes" className="doc-section">
      <h2>3. Known Diagnostic Boundaries</h2>
      <ul>
        <li><strong>False negatives:</strong> Small enamel caries (<code>0.3189</code> Mask mAP50) and periapical lesions (<code>0.1402</code> Mask mAP50) are frequently missed on panoramic films.</li>
        <li><strong>Excluded anatomies:</strong> Alveolar bone loss and mixed pediatric dentitions are outside model calibration.</li>
        <li><strong>Omissions by SLM:</strong> In 7 of 50 CPU benchmark runs (<code>14.0%</code>), initial generative strings omitted a verified finding before being caught by the rule checker.</li>
      </ul>
    </section>
  </DocPageLayout>
);
