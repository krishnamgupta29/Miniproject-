import React, { useState, useRef, useEffect } from 'react';
import { api } from '../api/client';
import { useTheme } from '../context/ThemeContext';
import { useIrisTransition } from '../context/TransitionContext';
import '../styles/intake.css';

interface PatientFormState {
  patientAnonymousId: string;
  patientName: string;
  patientAge: string;
  patientSex: string;
  acquisitionDate: string;
  referringDentist: string;
  insurer: string;
  policyNumber: string;
  chiefComplaint: string;
  symptoms: string[];
  modality: string;
}

export const IntakeView: React.FC = () => {
  const { navigateWithIris } = useIrisTransition();
  const { theme, toggleTheme } = useTheme();
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Auto-generate anonymous patient ID
  const generateAnonId = () => {
    const d = new Date().toISOString().slice(0, 10).replace(/-/g, '');
    const rand = Math.random().toString(36).substring(2, 6).toUpperCase();
    return `PT-${d}-${rand}`;
  };

  const [formData, setFormData] = useState<PatientFormState>({
    patientAnonymousId: generateAnonId(),
    patientName: '',
    patientAge: '',
    patientSex: 'unspecified',
    acquisitionDate: new Date().toISOString().slice(0, 10),
    referringDentist: '',
    insurer: '',
    policyNumber: '',
    chiefComplaint: '',
    symptoms: [],
    modality: 'panoramic_opg',
  });

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [imageMeta, setImageMeta] = useState<{ width: number; height: number; sizeKb: number } | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [iopaAvailable, setIopaAvailable] = useState(false);

  useEffect(() => {
    api.getIopaAvailability()
      .then((res: { available?: boolean }) => setIopaAvailable(Boolean(res?.available)))
      .catch(() => setIopaAvailable(false));
  }, []);

  const availableSymptoms = [
    { id: 'pain', label: 'Pain / Throbbing' },
    { id: 'swelling', label: 'Tissue Swelling' },
    { id: 'sensitivity', label: 'Thermal Sensitivity' },
    { id: 'bleeding', label: 'Gingival Bleeding' },
    { id: 'asymptomatic', label: 'Asymptomatic / Screening' },
  ];

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement | HTMLTextAreaElement>) => {
    const { name, value } = e.target;
    setFormData((prev) => ({ ...prev, [name]: value }));
  };

  const handleSymptomToggle = (symptomId: string) => {
    setFormData((prev) => {
      const exists = prev.symptoms.includes(symptomId);
      const updated = exists ? prev.symptoms.filter((s) => s !== symptomId) : [...prev.symptoms, symptomId];
      return { ...prev, symptoms: updated };
    });
  };

  const handleFile = (file: File) => {
    setErrorMsg(null);
    if (!file.type.startsWith('image/') && !file.name.endsWith('.dcm')) {
      setErrorMsg('Unsupported file format. Please upload a panoramic radiograph (PNG, JPG, TIFF, DICOM).');
      return;
    }

    setSelectedFile(file);
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);

    const img = new Image();
    img.onload = () => {
      setImageMeta({
        width: img.naturalWidth,
        height: img.naturalHeight,
        sizeKb: Math.round(file.size / 1024),
      });
      // Aspect ratio check: Panoramic OPGs are generally wider than 1.6:1
      const aspect = img.naturalWidth / img.naturalHeight;
      if (aspect < 1.4) {
        setErrorMsg('Notice: Image aspect ratio is narrow (< 1.4). DENTRACE AI models are calibrated for panoramic OPG views.');
      }
    };
    img.src = url;
  };

  const handleFileDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0]);
    }
  };

  const handleLoadSample = async () => {
    try {
      setErrorMsg(null);
      const res = await fetch('/assets/sample_opg_1.png');
      const blob = await res.blob();
      const file = new File([blob], 'sample_opg_1.png', { type: 'image/png' });
      handleFile(file);
    } catch (err) {
      setErrorMsg('Failed to load sample radiograph.');
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile) {
      setErrorMsg('Please upload a radiograph before continuing.');
      return;
    }

    setIsSubmitting(true);
    setErrorMsg(null);

    const data = new FormData();
    data.append('file', selectedFile);
    data.append('patient_anonymous_id', formData.patientAnonymousId);
    if (formData.patientName) data.append('patient_name', formData.patientName);
    if (formData.patientAge) data.append('patient_age', formData.patientAge);
    data.append('patient_sex', formData.patientSex);
    data.append('acquisition_date', formData.acquisitionDate);
    if (formData.referringDentist) data.append('referring_dentist', formData.referringDentist);
    if (formData.insurer) data.append('insurer', formData.insurer);
    if (formData.policyNumber) data.append('policy_number', formData.policyNumber);
    if (formData.chiefComplaint) data.append('chief_complaint', formData.chiefComplaint);
    if (formData.symptoms.length > 0) data.append('symptoms', formData.symptoms.join(', '));
    data.append('modality', formData.modality);

    try {
      const response = await fetch('/api/v1/studies/upload', {
        method: 'POST',
        body: data,
      });

      if (!response.ok) {
        const errJson = await response.json().catch(() => null);
        throw new Error(errJson?.detail || `Upload failed with HTTP ${response.status}`);
      }

      const resData = await response.json();
      const studyId = resData.study_id;
      setIsSubmitting(false);
      navigateWithIris(`/workstation?studyId=${studyId}`);
    } catch (err: any) {
      setIsSubmitting(false);
      setErrorMsg(err.message || 'Network error connecting to local DENTRACE backend.');
    }
  };

  return (
    <div className="intake-container">
      {/* Top Navigation */}
      <header className="intake-nav" role="banner">
        <button type="button" className="intake-back-btn" onClick={(e) => navigateWithIris('/', e)}>
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M19 12H5" />
            <path d="m12 19-7-7 7-7" />
          </svg>
          <span>Back to Overview</span>
        </button>

        <div className="nav-actions">
        </div>
      </header>

      <main className="intake-main">
        <div className="intake-header-block">
          <span className="intake-eyebrow">Chairside Intake &bull; New Examination</span>
          <h1 className="intake-title">Patient Intake &amp; Radiograph Staging</h1>
          <p className="intake-subtitle">
            Configure examination context and upload the panoramic radiograph. All fields are stored strictly in your local database.
          </p>
        </div>

        {errorMsg && (
          <div style={{ padding: '12px 16px', background: 'var(--tint)', border: '1px solid var(--signal)', borderRadius: '6px', marginBottom: '24px', fontSize: '14px', color: 'var(--ink)' }}>
            <strong style={{ color: 'var(--signal)' }}>Notice:</strong> {errorMsg}
          </div>
        )}

        <form onSubmit={handleSubmit} className="intake-grid">
          {/* Left Column: Intake Fields */}
          <div className="intake-form-col">
            {/* Fieldset 1: Patient Identity */}
            <fieldset className="form-fieldset">
              <legend className="fieldset-legend">
                <span>01 / Patient Demographics</span>
                <span className="legend-tag">PHI Stored Locally Only</span>
              </legend>

              <div className="form-row">
                <div className="form-group">
                  <label htmlFor="patientAnonymousId" className="form-label">
                    <span>Patient Anonymous ID</span>
                    <span className="label-note">Authoritative</span>
                  </label>
                  <input
                    id="patientAnonymousId"
                    name="patientAnonymousId"
                    type="text"
                    required
                    value={formData.patientAnonymousId}
                    onChange={handleInputChange}
                    className="form-input font-mono"
                  />
                </div>

                <div className="form-group">
                  <label htmlFor="patientName" className="form-label">
                    <span>Patient Full Name</span>
                    <span className="label-note">Optional &bull; PHI</span>
                  </label>
                  <input
                    id="patientName"
                    name="patientName"
                    type="text"
                    placeholder="e.g. Eleanor Vance"
                    value={formData.patientName}
                    onChange={handleInputChange}
                    className="form-input"
                  />
                </div>
              </div>

              <div className="form-row">
                <div className="form-group">
                  <label htmlFor="patientAge" className="form-label">
                    <span>Age / DOB</span>
                  </label>
                  <input
                    id="patientAge"
                    name="patientAge"
                    type="text"
                    placeholder="e.g. 42"
                    value={formData.patientAge}
                    onChange={handleInputChange}
                    className="form-input"
                  />
                </div>

                <div className="form-group">
                  <label htmlFor="patientSex" className="form-label">
                    <span>Biological Sex</span>
                  </label>
                  <select
                    id="patientSex"
                    name="patientSex"
                    value={formData.patientSex}
                    onChange={handleInputChange}
                    className="form-select"
                  >
                    <option value="unspecified">Unspecified</option>
                    <option value="female">Female</option>
                    <option value="male">Male</option>
                    <option value="other">Other</option>
                  </select>
                </div>
              </div>

              <div className="form-row">
                <div className="form-group">
                  <label htmlFor="acquisitionDate" className="form-label">
                    <span>Examination Date</span>
                  </label>
                  <input
                    id="acquisitionDate"
                    name="acquisitionDate"
                    type="date"
                    required
                    value={formData.acquisitionDate}
                    onChange={handleInputChange}
                    className="form-input font-mono"
                  />
                </div>

                <div className="form-group">
                  <label htmlFor="referringDentist" className="form-label">
                    <span>Referring Dentist</span>
                  </label>
                  <input
                    id="referringDentist"
                    name="referringDentist"
                    type="text"
                    placeholder="e.g. Dr. Sarah Lin"
                    value={formData.referringDentist}
                    onChange={handleInputChange}
                    className="form-input"
                  />
                </div>
              </div>
            </fieldset>

            {/* Fieldset 2: Payer & Clinical Context */}
            <fieldset className="form-fieldset">
              <legend className="fieldset-legend">
                <span>02 / Payer &amp; Clinical Context</span>
                <span className="legend-tag">Pre-Authorization</span>
              </legend>

              <div className="form-row">
                <div className="form-group">
                  <label htmlFor="insurer" className="form-label">
                    <span>Dental Insurer / Payer</span>
                  </label>
                  <input
                    id="insurer"
                    name="insurer"
                    type="text"
                    placeholder="e.g. Delta Dental Premier"
                    value={formData.insurer}
                    onChange={handleInputChange}
                    className="form-input"
                  />
                </div>

                <div className="form-group">
                  <label htmlFor="policyNumber" className="form-label">
                    <span>Policy / Member #</span>
                    <span className="label-note">PHI Protected</span>
                  </label>
                  <input
                    id="policyNumber"
                    name="policyNumber"
                    type="text"
                    placeholder="e.g. POL-987654321"
                    value={formData.policyNumber}
                    onChange={handleInputChange}
                    className="form-input font-mono"
                  />
                </div>
              </div>

              <div className="form-group">
                <label htmlFor="chiefComplaint" className="form-label">
                  <span>Chief Complaint</span>
                </label>
                <textarea
                  id="chiefComplaint"
                  name="chiefComplaint"
                  placeholder="e.g. Persistent dull throbbing on lower right jaw, worse with mastication."
                  value={formData.chiefComplaint}
                  onChange={handleInputChange}
                  className="form-textarea"
                />
              </div>

              <div className="form-group">
                <label className="form-label">
                  <span>Reported Symptoms</span>
                </label>
                <div className="symptoms-grid">
                  {availableSymptoms.map((sym) => (
                    <label key={sym.id} className="symptom-label">
                      <input
                        type="checkbox"
                        checked={formData.symptoms.includes(sym.id)}
                        onChange={() => handleSymptomToggle(sym.id)}
                      />
                      <span>{sym.label}</span>
                    </label>
                  ))}
                </div>
              </div>
            </fieldset>

            {/* Fieldset 3: Modality Selection */}
            <fieldset className="form-fieldset">
              <legend className="fieldset-legend">
                <span>03 / Radiographic Modality</span>
                <span className="legend-tag">Safety Guard</span>
              </legend>

              <div className="modality-cards">
                <div
                  className={`modality-card ${formData.modality === 'panoramic_opg' ? 'selected' : ''}`}
                  onClick={() => setFormData((prev) => ({ ...prev, modality: 'panoramic_opg' }))}
                >
                  <div className="modality-header">
                    <span className="modality-name">Panoramic Radiograph (OPG)</span>
                    <span className="modality-status-tag active">SUPPORTED</span>
                  </div>
                  <p className="modality-note">
                    Full AI pipeline enabled: 4-class instance segmentation, 32-tooth FDI numbering, and ADA claim pack drafting.
                  </p>
                </div>

                <div
                  className={`modality-card ${iopaAvailable ? (formData.modality === 'intraoral_periapical' ? 'selected' : '') : 'disabled'}`}
                  title={iopaAvailable ? 'IOPA analysis enabled (SHA-256 verified)' : 'IOPA models not installed or SHA-256 mismatch'}
                  onClick={() => iopaAvailable && setFormData((prev) => ({ ...prev, modality: 'intraoral_periapical' }))}
                >
                  <div className="modality-header">
                    <span className="modality-name">Intraoral Periapical (IOPA)</span>
                    <span className={`modality-status-tag ${iopaAvailable ? 'active' : 'blocked'}`}>
                      {iopaAvailable ? 'SUPPORTED' : 'UNAVAILABLE'}
                    </span>
                  </div>
                  <p className="modality-note">
                    {iopaAvailable
                      ? 'Bone level (suspected), root-canal-treated tooth & filling segmentation, obturation length & voids (advisory). No automatic tooth numbering, no caries, no periapical-lesion detection.'
                      : 'IOPA ONNX checkpoints missing or failed SHA-256 verification.'}
                  </p>
                </div>

                <div className="modality-card disabled" title="Bitewing radiographs are currently restricted">
                  <div className="modality-header">
                    <span className="modality-name">Bitewing Radiograph</span>
                    <span className="modality-status-tag blocked">RESTRICTED</span>
                  </div>
                  <p className="modality-note">
                    Blocked by modality safety guard: DENTRACE detection models are trained strictly on panoramic OPGs.
                  </p>
                </div>
              </div>
            </fieldset>

            {/* Fieldset 4: Radiograph Upload */}
            <fieldset className="form-fieldset">
              <legend className="fieldset-legend">
                <span>04 / Radiograph Staging</span>
                <span className="legend-tag">PNG, JPEG, TIFF, DICOM</span>
              </legend>

              <div
                className={`upload-dropzone ${isDragOver ? 'drag-over' : ''}`}
                onDragOver={(e) => { e.preventDefault(); setIsDragOver(true); }}
                onDragLeave={() => setIsDragOver(false)}
                onDrop={handleFileDrop}
                onClick={() => fileInputRef.current?.click()}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*,.dcm"
                  style={{ display: 'none' }}
                  onChange={(e) => e.target.files && e.target.files[0] && handleFile(e.target.files[0])}
                />
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="var(--accent)" strokeWidth="2">
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                  <polyline points="17 8 12 3 7 8" />
                  <line x1="12" y1="3" x2="12" y2="15" />
                </svg>
                <div className="dropzone-text">
                  <strong>Click to browse</strong> or drag &amp; drop dental radiograph
                </div>
                <div className="dropzone-sub">
                  Local processing only &bull; Up to 50 MB
                </div>
              </div>

              {selectedFile && imageMeta && (
                <div className="file-preview-card">
                  <div className="file-meta-row">
                    {previewUrl && (
                      <img src={previewUrl} alt="Thumbnail preview" className="file-thumbnail" />
                    )}
                    <div className="file-details">
                      <span className="file-name">{selectedFile.name}</span>
                      <span className="file-specs">
                        {imageMeta.width} &times; {imageMeta.height} px &bull; {imageMeta.sizeKb} KB
                      </span>
                    </div>
                  </div>
                  <button
                    type="button"
                    className="file-remove-btn"
                    onClick={() => { setSelectedFile(null); setPreviewUrl(null); setImageMeta(null); }}
                    aria-label="Remove attached image"
                  >
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                      <line x1="18" y1="6" x2="6" y2="18" />
                      <line x1="6" y1="6" x2="18" y2="18" />
                    </svg>
                  </button>
                </div>
              )}

              <div className="sample-load-row">
                <span style={{ fontSize: '12px', color: 'var(--muted)' }}>No radiograph file on hand?</span>
                <button type="button" className="sample-load-btn" onClick={handleLoadSample}>
                  Load Sample OPG 1
                </button>
              </div>
            </fieldset>
          </div>

          {/* Right Column: Live Summary Card */}
          <div className="intake-summary-col">
            <div className="summary-card">
              <div className="summary-header">
                <span className="summary-title">Case Summary</span>
                <span className="summary-status-pill">DRAFT</span>
              </div>

              <div className="summary-section">
                <span className="summary-sec-title">Patient Identifier</span>
                <span className="summary-sec-val mono">{formData.patientAnonymousId}</span>
              </div>

              {formData.patientName && (
                <div className="summary-section">
                  <span className="summary-sec-title">Patient Name</span>
                  <span className="summary-sec-val">{formData.patientName}</span>
                </div>
              )}

              <div className="summary-section">
                <span className="summary-sec-title">Demographics &amp; Date</span>
                <span className="summary-sec-val">
                  {formData.patientAge ? `${formData.patientAge} y/o` : 'Age unspec.'} &bull; {formData.patientSex} &bull; {formData.acquisitionDate}
                </span>
              </div>

              <div className="summary-section">
                <span className="summary-sec-title">Payer / Policy</span>
                <span className={`summary-sec-val ${!formData.insurer ? 'empty' : ''}`}>
                  {formData.insurer || 'No insurer specified'}
                  {formData.policyNumber ? ` (${formData.policyNumber})` : ''}
                </span>
              </div>

              <div className="summary-section">
                <span className="summary-sec-title">Chief Complaint</span>
                <span className={`summary-sec-val ${!formData.chiefComplaint ? 'empty' : ''}`}>
                  {formData.chiefComplaint || 'None provided'}
                </span>
              </div>

              <div className="summary-section">
                <span className="summary-sec-title">Reported Symptoms</span>
                <span className={`summary-sec-val ${formData.symptoms.length === 0 ? 'empty' : ''}`}>
                  {formData.symptoms.length > 0 ? formData.symptoms.join(', ') : 'None selected'}
                </span>
              </div>

              <div className="summary-section">
                <span className="summary-sec-title">Attached Radiograph</span>
                {selectedFile && previewUrl ? (
                  <div>
                    <span className="summary-sec-val mono" style={{ fontSize: '11px' }}>
                      {selectedFile.name} ({imageMeta?.width} &times; {imageMeta?.height} px)
                    </span>
                    <div className="summary-preview-thumb">
                      <img src={previewUrl} alt="Attached radiograph thumbnail" />
                    </div>
                  </div>
                ) : (
                  <span className="summary-sec-val empty">No image attached</span>
                )}
              </div>

              <div className="summary-mandatory-notice">
                <strong>NOTICE:</strong> Draft for dentist review. Not a diagnosis. All AI segmentations and FDI tooth numbers require physical clinician sign-off.
              </div>

              <button
                type="submit"
                className="submit-btn"
                disabled={!selectedFile || isSubmitting}
              >
                <span>{isSubmitting ? 'Opening...' : 'Open in Studio'}</span>
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                  <path d="M5 12h14" />
                  <path d="m12 5 7 7-7 7" />
                </svg>
              </button>
            </div>
          </div>
        </form>
      </main>
    </div>
  );
};
