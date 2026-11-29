# Keshav — Backend API, Clinical Rule Layer, Local LLM & Database

## Plain-Language Folder Overview
- `backend/` (`api/`, `clinical/`, `database/`, `reporting/`, `schemas/`, `services/`, `storage/`, `config.py`, `main.py`): FastAPI server exposing all `/api/v1/*` routes, separating AI guesses from dentist-verified facts, generating faithful pre-authorization drafts via local Ollama (`qwen2.5:3b`), writing 5-page ReportLab Claim Pack PDFs, scrubbing DICOM PHI headers, and persisting everything in SQLite (`127.0.0.1` only).
- `alembic/` (+ `alembic.ini`): Canonical SQLite database migrations (`ec4d280c3836` initial schema -> `7a8b9c1d2e3f` patient intake fields -> `9b1c2d3e4f5a` `feedback_events` table; honors `DENTRACE_DB_URL`).
- `tests/`: Complete backend, clinical safety, FDI rules, IOPA integration, PDF, security, and API regression `pytest` suite (`tests/helpers/api_client.py` provides in-process FastAPI test client fallback without legacy Streamlit code).
- `config/`: Runtime app settings (`settings.json`) and illustrative ADA CDT demo code mapping (`cdt_demo.json`).
- `scripts/launcher/` & `scripts/verify_dependencies.py`: Desktop preflight supervisor (`launcher.py`) that checks Python 3.11, disk space, port `8000`, Alembic migrations, ONNX SHA-256 hashes, Ollama connectivity, and starts `uvicorn`.
- Root files: `requirements.txt` (minimal ONNX-only Python runtime packages, zero PyTorch/Ultralytics), `.env.example`, `SECURITY.md`, `docs/FEEDBACK_LOOP.md`.

## Top 10 Most Important Files in Your Area
1. `backend/main.py` — FastAPI app initialization, Alembic lifespan hook, security headers (CSP/XFO/no-cache), loopback CORS (`80`, `5173`, `8000`), error envelopes, and static React SPA mount.
2. `backend/services/study_service.py` — Orchestrates study upload/validation, OPG vs IOPA routing, ONNX model selection, FDI association, and DB persistence.
3. `backend/services/clinical_service.py` — Manages clinician reviews (`confirmed`, `dismissed`, `corrected`), writes `feedback_events`, compiles evidence packages, triggers drafting, and exports PDFs.
4. `backend/clinical/cdt_coding.py` — Deterministic ADA CDT suggestion engine; suppresses periodontal `D4341` on OPG unless clinician `probing_depth_mm >= 4.0`.
5. `backend/clinical/faithfulness.py` — Bidirectional claim-to-evidence validator checking tooth FDIs, pathology names, completeness, and forbidden unhedged wording before accepting LLM output.
6. `backend/services/ollama_service.py` — Local loopback Ollama (`127.0.0.1:11434`, `qwen2.5:3b`) structured JSON drafting with automatic fallback to `DeterministicNarrativeGenerator`.
7. `backend/reporting/pdf_generator.py` — Builds multi-page clinical Claim Pack PDFs with `"Draft for dentist review. Not a diagnosis."` watermarks, overlays, and dentist signature blocks.
8. `backend/storage/file_manager.py` — Validates uploads (`<= 50 MB`, extension & magic-byte checks), prevents path traversal, strips 18 DICOM PHI tags + private tags, and saves previews.
9. `backend/database/migrations.py` & `alembic/env.py` — Programmatic + CLI SQLite migration manager supporting `DENTRACE_DB_URL`.
10. `scripts/launcher/launcher.py` — Single-instance lockfile supervisor (`dentrace.lock`) launching FastAPI on `127.0.0.1:8000`.

*(Judgement call: shared `docs/FEEDBACK_LOOP.md`, `SECURITY.md`, `.env.example`, `config/settings.json`, `config/cdt_demo.json`, and `tests/` were placed in `keshav\` because they belong primarily to backend clinical storage, API security, DB ledger, and Python test harnesses.)*

## How to Run or Test Your Part Alone
> **Order note:** On an isolated branch before `krishnam\` and `hariom\` push, unit tests for clinical logic, database migrations, security, and API routes run standalone; full inference and UI regression tests require Krishnam's `backend/ml/` and Hariom's `frontend/src/data/results.json`.
```powershell
py -3.11 -m venv .venv
.\.venv\Scriptsctivate
pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/verify_dependencies.py

# Test Alembic on a temporary DB using DENTRACE_DB_URL
$env:DENTRACE_DB_URL="sqlite:///C:/temp_keshav_check.db"
alembic upgrade head
Remove-Item Env:DENTRACE_DB_URL

# Run pure backend/clinical/security unit tests cleanly:
.\.venv\Scripts\python.exe -m pytest tests/test_database.py tests/test_storage_and_security.py tests/test_cdt_mapping_audit.py tests/test_bone_loss_probing.py tests/test_level_4_clinical.py tests/test_narrative_completeness.py tests/test_narrative_quality.py tests/test_pathology_pairings.py -q
```

## 8 Viva Questions & Short Answers
1. **Why use SQLite + Alembic instead of bare `CREATE TABLE` SQL?**
   Alembic gives repeatable schema version history (`ec4d280c3836 -> 7a8b9c1d2e3f -> 9b1c2d3e4f5a`), safe SQLite batch alterations (`render_as_batch=True`), and keeps existing clinic records intact across upgrades.
2. **How does DENTRACE stop the local 3B LLM (`qwen2.5:3b`) from hallucinating teeth or diagnoses?**
   `FaithfulnessChecker` checks every sentence bidirectionally against verified database findings (rejecting unmentioned FDIs, unsupported pathologies, omitted findings, or forbidden definitive terms) and switches automatically to `DeterministicNarrativeGenerator` on failure (`86.0%` first-attempt pass, `100%` completeness, `0` undetected hallucinations).
3. **Why is periodontal CDT code `D4341` suppressed on OPG images?**
   DENTEX OPG data lacks CEJ and crestal bone ground truth, so OPG bone loss is `"Not automatically detected"`. `CDTCodingService` emits `D4341` only when a dentist records `probing_depth_mm >= 4.0` or on validated IOPA bone-loss findings.
4. **How is patient privacy protected during DICOM upload?**
   `file_manager.py` calls `remove_private_tags()`, overwrites 18 standard DICOM identity attributes (PatientName, ID, BirthDate, Institution, etc.) to `"ANONYMIZED"`, inspects `BurnedInAnnotation`, never logs request bodies or patient strings, and binds strictly to `127.0.0.1`.
5. **What happens if the local Ollama service is stopped or offline?**
   `OllamaService` catches connection timeouts/failures cleanly and activates `DeterministicNarrativeGenerator`, filling structured rule-based prose while marking `model_used="deterministic_template_generator"` truthfully.
6. **What is stored in the `feedback_events` table and does the app auto-retrain?**
   Every clinician `confirm`, `dismiss`, or `correct` action writes an immutable event row to `feedback_events` (including `original_class`, `original_fdi`, `corrected_fdi`, `geometry_ref`), which cascade-deletes on `hard_delete=true`. No automatic retraining occurs; export and fine-tuning require manual CLI confirmation (`ml/export_feedback_dataset.py`).
7. **How does the single-port architecture improve offline security?**
   FastAPI serves the pre-built React bundle directly at `127.0.0.1:8000` with strict CSP headers (`default-src 'self'`, `connect-src 'self'`) and localhost CORS, preventing unapproved external network requests (`0` external requests verified).
8. **Why does the launcher remove `streamlit` and PyTorch from `requirements.txt`?**
   Runtime inference runs completely via ONNX Runtime (`CPUExecutionProvider`) in ~4.5 s end-to-end on CPU, reducing package size and setup complexity for clinical laptops (`torch`/`ultralytics` live separately in `requirements-train.txt`).
