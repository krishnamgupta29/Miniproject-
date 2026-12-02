# DENTRACE — Local-First Dental Radiograph Analysis & Pre-Authorization Engine

> **CLINICAL & REGULATORY NOTICE**
> **"Draft for dentist review. Not a diagnosis."**
> DENTRACE is an academic decision-support prototype developed at GLA University (Team XYNPASE). It is **not a certified medical device** (FDA, CE, or EU MDR) and must never be used for autonomous clinical diagnosis, treatment determination, or automated insurance claim approval. All AI findings, tooth numbers, and drafted narratives require verification and physical sign-off by a licensed dentist.

---

## 1. Overview

DENTRACE runs strictly offline on localhost (`127.0.0.1`) with zero external cloud egress:
- **Panoramic OPG Pipeline:** Uses ONNX Runtime (`CPUExecutionProvider`) for 4-class pathology instance segmentation (`caries`, `deep_caries`, `periapical_lesion`, `impacted_tooth`), secondary box screening, and 32-class FDI tooth numbering (`11–48`).
- **Intraoral Periapical (IOPA) Sub-Track:** Estimates radiographic periodontal bone loss % (`axis_proj` from 5 anatomical keypoints with confidence abstention), segments root-treated teeth and fillings, and gates filling quality advisories per [`config/iopa_display_gate.json`](config/iopa_display_gate.json).
- **Clinical Evidence & Local SLM Drafting:** Separates AI observations from clinician confirmations in SQLite (`alembic`), generates 10-section pre-authorization drafts through local Ollama (`qwen2.5:3b`) validated by a bidirectional deterministic faithfulness checker, and exports 6-page ReportLab Claim Pack PDFs.
- **Workstation UI:** Single-port React 18 + Three.js (`teeth.glb` / `tooth-cutaway.glb`) application served directly by FastAPI on `http://127.0.0.1:8000`.

---

## 2. Quickstart (Fresh Clone)

### Prerequisites
- **Windows 10/11 (x64)** with **Python 3.11.9** (`py -3.11`)
- **Node.js 18+** & `npm`
- **Git**
- **Ollama** (optional for LLM drafting; deterministic fallback activates automatically if offline)

### Step 1: Clone & Install Runtime Dependencies (ONNX-Only)
Runtime execution requires only **ONNX Runtime + OpenCV** (`requirements.txt` — no PyTorch or Ultralytics required):
```powershell
git clone https://github.com/krishnamgupta29/Miniproject-.git
cd Miniproject-
py -3.11 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```
*(Optional: for offline training, quantization, or evaluation scripts under `ml/`, also run `pip install -r requirements-train.txt`.)*

### Step 2: Build React Frontend
```powershell
cd frontend
npm install
npm run build
cd ..
```
`npm run build` runs the asset allowlist verification (`scripts/check_asset_allowlist.py`), compiles TypeScript, and bundles static assets into `frontend/dist/`.

### Step 3: Unpack Pre-Packaged ONNX Model Archives
Binary ONNX weights (`*.onnx`) are excluded from Git and distributed as release zip archives on the repository's [GitHub Releases page](https://github.com/krishnamgupta29/Miniproject-/releases):
```powershell
# Download the archives from https://github.com/krishnamgupta29/Miniproject-/releases
# Required default OPG pipeline models (61.74 MB zip):
Expand-Archive -Path "dentrace_models_default_v1.0.zip" -DestinationPath "." -Force
.\.venv\Scripts\python.exe scripts/verify_fresh_clone_with_zip.py

# Optional IOPA models (bone-level pose, RCT seg, filling quality ResNet18):
Expand-Archive -Path "dentrace_models_optional_iopa_v1.0.zip" -DestinationPath "." -Force

# Optional specialist OPG root-canal model (8024.onnx):
Expand-Archive -Path "dentrace_models_optional_rct_v1.0.zip" -DestinationPath "." -Force
```
Full SHA-256 checksums and provenance details are documented in [`docs/MODELS.md`](docs/MODELS.md).

### Step 4: Initialize Database & Local LLM (Optional)
```powershell
alembic upgrade head

# Optional: pull & serve local SLM for narrative rewriting
ollama pull qwen2.5:3b
ollama serve
```

### Step 5: Launch Workstation or Run Test Suite
```powershell
# Launch FastAPI + React SPA at http://127.0.0.1:8000
.\launch_dentrace.bat

# Or execute automated tests
.\.venv\Scripts\python.exe -m pytest tests/ -q
```

---

## 3. Repository Structure

```
├── backend/                  # FastAPI API routes, clinical rule engine, schemas, PDF & SQLite/Alembic
│   └── ml/                   # Pure ONNX Runtime inference engines, FDI solver & IOPA engine
├── alembic/                  # Canonical SQLite database migrations (head: 9b1c2d3e4f5a)
├── frontend/                 # React 18 + Vite + Three.js workstation (bundled into frontend/dist/)
├── ml/                       # Offline training, quantization, OPG/IOPA evaluation scripts & notebooks
│   ├── iopa/                 # DenPAR & RCT-PEARL dataset audit, training & benchmark scripts
│   └── notebooks/            # Colab reference training notebooks
├── scripts/                  # Desktop launcher supervisor, asset allowlist, metadata & UI verification
│   ├── launcher/             # Python launcher (invoked by launch_dentrace.bat)
│   └── ui/                   # Playwright capture, accessibility & story screenshot scripts
├── config/                   # Model manifest, class mappings, IOPA display gate & demo CDT codes
├── docs/                     # Empirical benchmarks, model inventory, architecture & feedback docs
├── samples/                  # Permitted public sample OPG PNGs & IOPA JPGs with LICENSE files
├── tests/                    # Automated pytest verification suite
├── launch_dentrace.bat       # Canonical Windows launcher
├── requirements.txt          # Minimal ONNX-only runtime Python requirements
├── requirements-train.txt    # PyTorch / Ultralytics / scientific training extras
├── NOTICE.md                 # Third-party weight, dataset, mesh & font licensing notices
└── SECURITY.md               # Localhost threat boundary, DICOM privacy & storage notes
```

---

## 4. Measured Benchmarks

Full methodology, hardware configuration (`Intel Core i5-13420H` CPU, `ONNX Runtime CPUExecutionProvider`), per-class tables, and confidence intervals live in [`docs/RESULTS.md`](docs/RESULTS.md) and [`docs/RESULTS_IOPA.md`](docs/RESULTS_IOPA.md).

### Panoramic OPG Models (`docs/RESULTS.md`)

| Task / Model | Evaluation Split | Headline Metric | Latency (CPU) | Reproduction Script |
| :--- | :--- | :--- | :--- | :--- |
| **FDI Numbering** (`dentex_fdi_yolov8s_best.onnx`) | DENTEX test (`96` OPGs, `2,729` teeth, seed 42) | **94.87%** exact FDI (**99.56%** recall @ IoU $\ge 0.4$) | ~2.7 s FDI stage | [`ml/eval_current_fdi_checkpoint.py`](ml/eval_current_fdi_checkpoint.py) |
| **Pathology Seg INT8** (`dentex_yolov8n_seg_static_qdq_int8.onnx`) | DENTEX val (`141` OPGs, `689` instances) | **0.4253** Mask mAP50 (`0.4420` FP32; `-0.0167` delta) | **35.99 ms** / **44.98 ms** median forward pass | [`ml/evaluate_static_int8_quantization.py`](ml/evaluate_static_int8_quantization.py) |
| **OPG Full Pipeline** (`n=10` real OPGs) | Real OPG CPU bench | Preprocess + Seg + Screener + FDI + Overlay | **4.49 s** median (**4.69 s** p95) | [`ml/benchmark_task8_pipeline_latency.py`](ml/benchmark_task8_pipeline_latency.py) |
| **Local SLM Narrative** (`qwen2.5:3b`) | `50` clinical scenarios (CPU `OLLAMA_NUM_GPU=0`) | **86.0%** first-attempt pass (**100%** completeness) | **25.95 s** median (**33.76 s** p95) | [`ml/eval_task4_ollama_50_scenarios.py`](ml/eval_task4_ollama_50_scenarios.py) |

### Intraoral Periapical (IOPA) Sub-Track (`docs/RESULTS_IOPA.md`)

| Task / Model | Held-Out Test Split (Seed 42) | Headline Metric | Baseline / Gate Outcome | Reproduction Script |
| :--- | :--- | :--- | :--- | :--- |
| **Bone Level Pose** (`denpar_yolov8n_pose_960_fp32.onnx`, `axis_proj`) | DenPAR test (`n=599` sides / `148` imgs, `6.99%` abstained) | **5.882%** RBL MAE, **76.63%** stage accuracy | Beats median MAE `11.225%` (`+5.343 pp`) & majority `56.09%`; median **214.70 ms** | [`ml/iopa/part1_audit_and_eval.py`](ml/iopa/part1_audit_and_eval.py) |
| **RCT Segmentation** (`rct_pearl_yolov8n_seg_640_fp32.onnx`) | RCT-PEARL test (`n=196` imgs) | **0.9110** FP32 ONNX Mask mAP50 (`0.9058` `.pt`) | VAL-selected over `s-seg`; median **120.99 ms** | [`ml/iopa/export_and_bench_iopa.py`](ml/iopa/export_and_bench_iopa.py) |
| **Filling Attributes** (`rct_filling_quality_resnet18_fp32.onnx`) | RCT-PEARL E2E (`n=315` matched fillings) | `obturation_length_inadequate` F1 **0.7596** (lift `+0.1442`); `voids_present` F1 **0.5477** (lift `+0.1227`) | `obturation_length` **PASS**; `voids` **PASS (borderline)**; `lateral_adaptation` & `coronal_restoration` **FAIL (`not validated, not shown`)** | [`ml/iopa/part2_cluster_and_controlled_bench.py`](ml/iopa/part2_cluster_and_controlled_bench.py) |
| **IOPA Full Pipeline** (`n=10` test IOPAs) | DenPAR + RCT-PEARL test (`5+5`) | Upload + Pose + Seg + Crops + Classifier + DB + PDF | **3,630.78 ms** median (**4,326.34 ms** p95) | [`ml/iopa/bench_iopa_pipeline_latency.py`](ml/iopa/bench_iopa_pipeline_latency.py) |

---

## 5. Known Limitations

1. **No Clinical Diagnosis / Clearance:** Academic prototype only (`Draft for dentist review. Not a diagnosis.`). Not cleared under FDA, CE, or EU MDR.
2. **OPG Bone Loss Unsupported:** Alveolar bone loss is **not automatically detected** on panoramic OPGs (no CEJ/crestal bone truth in DENTEX). CDT `D4341` stays suppressed unless clinician chairside probing depth (`probing_depth_mm >= 4.0`) is recorded.
3. **OPG Root Canal Scope:** OPG root-canal alerting is a rule-based composite suspicion flag; optional `8024.onnx` is omitted from default runs due to `+4.9s` CPU latency and unmeasured precision/recall.
4. **IOPA Scope & Patient Clustering:** Neither DenPAR nor RCT-PEARL provides per-tooth FDI annotations, so clinicians must assign tooth FDI numbers before confirming IOPA findings. Furthermore, because neither dataset includes patient identifiers, splits were grouped by image similarity clusters (`987` DenPAR / `1,232` RCT-PEARL), meaning films from the same patient may appear across splits.
5. **Bitewing Unsupported:** Bitewing uploads are explicitly marked unsupported (`No bitewing training data or validated models`).
6. **OPG Lesion Sensitivity & SQLite At-Rest Storage:** OPG periapical lesion mask sensitivity is low (`0.1402` Mask mAP50, `n=32`), and local `data/dentrace.db` is unencrypted SQLite by default (enable OS full-disk encryption and review DICOM burned-in pixel regions manually).

---

## 6. Licensing & Documentation Index

- **Source Code Licence:** Source code: AGPL-3.0; model weights, datasets and samples keep their own licences; several are non-commercial; not legal advice. See [`LICENSE`](LICENSE).
- **Third-Party Licences:** Model weights and datasets keep their upstream terms — see [`NOTICE.md`](NOTICE.md) and [`docs/MODELS.md`](docs/MODELS.md). Key terms:
  - **DENTEX** (OPG training data & sample OPGs): Zenodo record 7812323 lists CC BY 4.0; some project pages list CC BY-NC-SA; this project follows the stricter terms: attribution, non-commercial use, share-alike.
  - **DenPAR** (IOPA bone-level pose data): CC BY 4.0 — Rasnayaka et al., "DenPAR: Annotated Intra-Oral Periapical Radiographs Dataset for Machine Learning", Scientific Data (2025); Zenodo record 16645076.
  - **RCT-PEARL** (IOPA root canal data): CC BY 4.0 — Zenodo record 24033967.
  - **Liodon screener**: CC BY-NC 4.0. **Nsitnov 8024**: Apache-2.0. **Qwen2.5-3B**: Qwen Research License Agreement (Non-Commercial). **3D mesh**: CC BY-SA 2.1 Japan. **Fonts**: OFL-1.1.
- **Citations:**
  - Hamamci et al. (2023). DENTEX. *arXiv:2305.19112* & *arXiv:2303.06500*. Zenodo: https://zenodo.org/record/7812323
  - Rasnayaka et al., "DenPAR: Annotated Intra-Oral Periapical Radiographs Dataset for Machine Learning", Scientific Data (2025); Zenodo record 16645076.
  - RCT-PEARL. Zenodo record 24033967. https://zenodo.org/record/24033967
- **Further Reading:**
  - [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
  - [`docs/RESULTS.md`](docs/RESULTS.md) & [`docs/RESULTS_IOPA.md`](docs/RESULTS_IOPA.md)
  - [`docs/FEEDBACK_LOOP.md`](docs/FEEDBACK_LOOP.md)
  - [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md)
  - [`docs/PAGE_CLAIMS.md`](docs/PAGE_CLAIMS.md)
  - [`docs/DATASETS_IOPA_BONELOSS.md`](docs/DATASETS_IOPA_BONELOSS.md)
  - [`SECURITY.md`](SECURITY.md)
