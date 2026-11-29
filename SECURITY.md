# Security Policy — DENTRACE

## Supported Scope & Academic Boundary

DENTRACE is an academic dental radiograph (OPG & IOPA) decision-support prototype developed by Team XYNPASE at GLA University.

**Important:** This software is not a certified medical device (FDA, CE, or EU MDR) and must always be operated under **"Draft for dentist review. Not a diagnosis."**

---

## Architecture & Audited Controls

| Area | Implemented Control | Caveat / Operational Advisory | Source File |
| :--- | :--- | :--- | :--- |
| **Network Binding** | Loopback `127.0.0.1:8000` (FastAPI) & `127.0.0.1:11434` (Ollama) | Keep bound strictly to loopback for single-workstation use | `backend/config.py` |
| **Content Security Policy** | `default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'` | Blocks external cloud requests (`0` external requests verified) | `backend/main.py` |
| **CORS Origins** | Restricted to `127.0.0.1` and `localhost` ports (`80`, `5173`, `8000`) | — | `backend/main.py` |
| **Local API Key** | Optional `LOCAL_API_KEY` (`DENTRACE_API_KEY` / `DENTRACE_LOCAL_TOKEN`) gating `/api/v1/*` via `X-DENTRACE-TOKEN` or Bearer token | Unset by default in local workstation/dev launches | `backend/config.py`, `backend/main.py` |
| **Upload Validation** | `MAX_UPLOAD_SIZE_BYTES = 50 MB`; extension filtering (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`, `.dcm`); min OPG dim `900x450`; aspect ratio `1.35–3.20` | — | `backend/config.py` |
| **DICOM Anonymization** | `remove_private_tags()`, overwrites 18 standard header tags to `"ANONYMIZED"`, and checks `BurnedInAnnotation` metadata header | Does **not** perform optical pixel masking (OCR) inside radiograph raster buffers | `backend/storage/file_manager.py` |
| **SQLite Storage** | `data/dentrace.db` (or `%LOCALAPPDATA%\DENTRACE\data`) | **Not encrypted at rest by default.** Use OS full-disk encryption (BitLocker / FileVault / LUKS) | `backend/config.py` |
| **Request Logging** | Logs method, path (without query strings), status, elapsed ms, exception class name | Never logs request bodies, filenames, patient names, or policy numbers | `backend/main.py` |
| **Rate Limiting** | **None implemented in Python** | Protected by `127.0.0.1` binding and 50 MB upload cap | `backend/main.py` |
| **Hard Deletion** | `DELETE /api/v1/studies/{study_id}?hard_delete=true` removes SQLite child rows and stored files on disk | Default (`hard_delete=false`) soft-archives studies | `backend/api/routes/studies.py` |

---

## Reporting a Vulnerability

Because this repository is an academic project with no dedicated security disclosure mailbox configured:
- Open a non-sensitive issue or contact maintainers via the repository's GitHub Issues page. Do not upload protected health information (PHI), real patient radiographs, or exploit payloads in public issue threads.
