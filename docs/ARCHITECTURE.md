# DENTRACE — System Architecture & Technical Specification

> **Regulatory Boundary:** *"Draft for dentist review. Not a diagnosis."* Academic prototype — not cleared or certified by FDA, CE, or EU MDR.

---

## 1. High-Level System Architecture

DENTRACE is organized as a local-first clinical decision-support system running strictly on localhost (`127.0.0.1`) with zero external cloud egress. Inference runs purely in ONNX Runtime (`CPUExecutionProvider`), narrative synthesis runs against a local Ollama daemon (`127.0.0.1:11434`), and the single FastAPI service on port `8000` serves both the `/api/v1/*` REST API and the built React + Vite + Three.js workstation (`frontend/dist/`).

```
                              LOCAL HOST WORKSTATION (127.0.0.1 ONLY, ZERO CLOUD EGRESS)
 ┌────────────────────────────────────────────────────────────────────────────────────────┐
 │                                                                                        │
 │  [Radiograph Upload: OPG or IOPA (PNG / JPG / DICOM)]                                 │
 │            │                                                                           │
 │            ▼                                                                           │
 │  ┌─────────────────────────────────────┐                                               │
 │  │ 1. Intake, Validation & PHI Scrub   │ ──► Strips DICOM identity/private tags        │
 │  └─────────────────────────────────────┘                                               │
 │            │                                                                           │
 │     ┌──────┴──────────────────────────┐                                                │
 │     ▼ (panoramic_opg)                 ▼ (intraoral_periapical)                         │
 │  ┌──────────────────────────────┐  ┌────────────────────────────────────────────┐      │
 │  │ 2A. OPG ONNX Pipeline        │  │ 2B. IOPA ONNX Pipeline (IOPAEngine)        │      │
 │  │ - DENTEX YOLOv8n-seg INT8    │  │ - DenPAR Pose-960 FP32 (5 keypoints, RBL%) │      │
 │  │ - Liodon YOLO11n Screener    │  │ - RCT-PEARL Seg-640 FP32 (polygon masks)   │      │
 │  │ - DENTEX FDI YOLOv8s-960     │  │ - ResNet18 Filling Quality + Display Gate  │      │
 │  └──────────────────────────────┘  └────────────────────────────────────────────┘      │
 │            │                                   │                                       │
 │            ▼                                   ▼                                       │
 │  ┌─────────────────────────────────────────────────────────────────┐                   │
 │  │ 3. Deterministic Rule Layer (Authoritative Clinical Facts)       │                   │
 │  │    - Separates AI observations, clinician confirmations, claims  │                   │
 │  │    - OPG Bone Loss blocked unless probing_depth_mm >= 4.0 mm     │                   │
 │  │    - IOPA requires dentist-entered FDI before confirming finding │                   │
 │  │    - IOPA display gate hides unvalidated attributes (not shown)  │                   │
 │  └─────────────────────────────────────────────────────────────────┘                   │
 │            │                                                                           │
 │            ▼                                                                           │
 │  ┌─────────────────────────────────────────────────────────────────┐                   │
 │  │ 4. Local Ollama Engine + Bidirectional Faithfulness Checker     │                   │
 │  │    - Local Ollama (`qwen2.5:3b` at 127.0.0.1:11434)             │                   │
 │  │    - Completeness & hallucination gate -> deterministic fallback │                   │
 │  └─────────────────────────────────────────────────────────────────┘                   │
 │            │                                                                           │
 │            ▼                                                                           │
 │  ┌─────────────────────────────────────────────────────────────────┐                   │
 │  │ 5. FastAPI + React SPA (127.0.0.1:8000) & ReportLab PDF Export  │                   │
 │  │    - React 18 / Three.js 3D Dental Arch & Cutaway Viewer        │                   │
 │  │    - SQLite + Alembic (WAL mode) + `feedback_events` ledger     │                   │
 │  │    - Multi-page Claim Pack PDF with signature attestation       │                   │
 │  └─────────────────────────────────────────────────────────────────┘                   │
 │                                                                                        │
 └────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Pipeline & Subsystem Breakdown

### Step 1: Radiograph Intake & Metadata Scrub (`backend/storage/file_manager.py`)
- Accepts `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`, and `.dcm` uploads up to 50 MB.
- Overwrites 18 standard DICOM identity headers to `"ANONYMIZED"`, calls `remove_private_tags()`, checks `BurnedInAnnotation`, and generates a unique study ID (`CASE-[UUID8]`).
- Performs OPG quality checks (`width >= 900`, `height >= 450`, aspect ratio `1.35–3.20`, Laplacian blur variance) and records modality (`panoramic_opg` or `intraoral_periapical`; bitewing explicitly returns unsupported).

### Step 2: ONNX Runtime Vision Pipelines (`backend/ml/`)
- **Runtime Constraint:** Inference executes purely via `onnxruntime` (`CPUExecutionProvider`) plus `opencv-python` and `numpy` — no `torch` or `ultralytics` runtime installation required (`requirements.txt`).
- **OPG Default Flow (`backend/services/study_service.py`, `backend/ml/segmentation_engine.py`, `backend/ml/inference_engine.py`, `backend/ml/fdi_numbering.py`):**
  - Primary Segmenter: `dentex_yolov8n_seg_static_qdq_int8.onnx` (`0.4253` Mask mAP50, `35.99 ms` CPU median forward pass in `ml/benchmark_onnx_opt.py` / `44.98 ms` in `ml/evaluate_static_int8_quantization.py`). Produces genuine polygon contours (`instance_segmentation`).
  - Secondary Screener: `best.onnx` (`liodon-panoramic-screener`, bbox-only fusion where primary masks do not already overlap — never falsifies boxes as masks).
  - FDI Localization: `dentex_fdi_yolov8s_best.onnx` (`94.87%` end-to-end exact FDI accuracy, `99.56%` recall @ IoU $\ge 0.4$ on DENTEX test split `n=2,729` teeth).
  - Optional RCT Specialist: `8024.onnx` (`nsitnov-8024-seg`, omitted from default flow due to CPU latency).
  - Blocked Model: `boneloss-pan769-baseline` remains explicitly blocked (`UNSUPPORTED_MISSING_LANDMARKS` on 2D OPG).
- **IOPA Flow (`backend/ml/iopa_engine.py`):**
  - Bone-Level Pose (`denpar_yolov8n_pose_960_fp32.onnx`): 5 keypoints per tooth (`cej_left`, `cej_right`, `crest_left`, `crest_right`, `apex`), abstains when keypoint confidence `< 0.65`, computes radiographic bone loss % via `axis_proj` (`5.882%` MAE, `76.63%` stage accuracy on `n=599` test sides).
  - RCT Segmentation (`rct_pearl_yolov8n_seg_640_fp32.onnx`): Real polygon masks for `treated_tooth` and `root_filling` (`0.9110` FP32 ONNX Mask mAP50 on RCT-PEARL test).
  - Filling Quality Advisory (`rct_filling_quality_resnet18_fp32.onnx`): Filtered strictly by `config/iopa_display_gate.json` (`obturation_length_inadequate` PASS, `voids_present` PASS-borderline; `lateral_adaptation_incorrect` & `coronal_restoration_inadequate` suppressed as `not validated, not shown`).

### Step 3: Authoritative Deterministic Clinical Layer (`backend/clinical/`)
- Maintains strict 3-way separation: AI observations vs clinician confirmations (`dentist_confirmations`, `feedback_events`) vs claim procedures.
- Suppresses OPG alveolar bone loss & CDT `D4341` unless chairside probing depth (`probing_depth_mm >= 4.0`) is entered (`cdt_coding.py`).
- Tracks missing clinical documentation (`detective.py`) and enforces OPG-to-IOPA modality rules (`evidence_engine.py`).

### Step 4: Schema-Constrained Local Ollama + Faithfulness Gate (`backend/services/ollama_service.py`, `backend/clinical/faithfulness.py`)
- Calls local Ollama (`qwen2.5:3b` at `127.0.0.1:11434`) to draft 10 structured pre-authorization sections.
- Bidirectional `FaithfulnessChecker` verifies every finding, FDI tooth number, and hedged clinical phrasing (`86.0%` first-attempt faithful on CPU `n=50` scenarios; `100%` completeness with automatic deterministic fallback).

### Step 5: Persistence, Single-Port React SPA & PDF Export
- **Backend & DB (`backend/database/`, `alembic/`):** SQLite in WAL mode managed canonically via `alembic upgrade head` (revisions `ec4d280c3836` -> `7a8b9c1d2e3f` -> `9b1c2d3e4f5a`; honors `DENTRACE_DB_URL`).
- **Frontend (`frontend/`):** React 18 + TypeScript + Vite + Three.js (`teeth.glb` BodyParts3D mesh & `tooth-cutaway.glb`), bundled to `frontend/dist/` and served directly from FastAPI at `http://127.0.0.1:8000`.
- **Launcher (`launch_dentrace.bat` -> `scripts/launcher/launcher.py`):** Performs single-instance locking, Alembic DB preflight, manifest SHA-256 checks, Ollama probing, and launches `uvicorn backend.main:app` on `127.0.0.1:8000`.
