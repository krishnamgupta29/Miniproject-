# DENTRACE — Third-Party Notices and Attributions

## 1. Project Authorship

DENTRACE was created as an academic prototype by **Team XYNPASE** at GLA University, Mathura:
- **Krishnam Gupta** (ML engineering, model training and evaluation)
- **Keshav Pundhir** (backend and AI integration)
- **Hariom** (frontend, testing and documentation)

Source code: AGPL-3.0; model weights, datasets and samples keep their own licences; several are non-commercial; not legal advice. See [`LICENSE`](LICENSE).

---

## 2. Non-Commercial Use Notice

> **IMPORTANT:** All model weights that were trained on or derived from non-commercial datasets (DENTEX — stricter CC BY-NC-SA terms; Liodon — CC BY-NC 4.0; Qwen — Qwen Research License Agreement) are made available by DENTRACE for **non-commercial academic use only**. Any commercial use of these weights requires separate authorisation from the upstream rights holders. This notice is not legal advice; consult qualified legal counsel.

---

## 3. Third-Party Model and Dataset Licence Table

| Asset | Role | Upstream | Licence | Source URL | Date Checked |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DENTEX Dataset & Sample OPGs** (`samples/sample_opg_*.png`, `dentex_yolov8n_seg*`, `dentex_fdi_yolov8s_best.onnx`) | OPG 4-class segmentation & 32-class FDI training/samples | Hamamci et al. / MICCAI 2023 DENTEX Challenge | Zenodo record 7812323 lists CC BY 4.0; some project pages list CC BY-NC-SA; this project follows the stricter terms: attribution, non-commercial use, share-alike. | https://zenodo.org/record/7812323 | 2026-11-29 (licence taken from project notes, unverified offline) |
| **Liodon Panoramic Screener** (`models/checkpoints/best.onnx`) | Secondary OPG bbox detector | liodon-ai/dental-panoramic-detector | CC BY-NC 4.0 | https://huggingface.co/liodon-ai/dental-panoramic-detector | 2026-11-29 (licence taken from project notes, unverified offline) |
| **Nsitnov 8024 Seg** (`models/checkpoints/8024.onnx`, `8024_int8.onnx`) | Optional OPG root-canal segmenter | nsitnov/8024-yolov8-model | Apache-2.0 | https://huggingface.co/nsitnov/8024-yolov8-model | 2026-11-29 (licence taken from project notes, unverified offline) |
| **abychkov FDI Detector** (`dental_fdi.onnx` — not in release; MODEL_UNAVAILABLE) | 32-tooth FDI localization (unused fallback) | abychkov/dental-fdi-detection | Open Community / Educational (licence taken from project notes, unverified offline) | https://huggingface.co/abychkov/dental-fdi-detection | 2026-11-29 |
| **BoneLoss-PAN769** (`boneloss_pan769.onnx` — not in release; UNSUPPORTED) | Alveolar bone loss — blocked/unsupported | academic-dental/BoneLoss-PAN769 | Academic Research Only (licence taken from project notes, unverified offline) | https://github.com/academic-dental/BoneLoss-PAN769 | 2026-11-29 |
| **DenPAR Dataset & Sample IOPAs** (`samples/iopa/denpar_test_*.jpg`, `denpar_yolov8n_pose_960_fp32.onnx`) | IOPA periodontal bone-level keypoint pose | Rasnayaka et al., "DenPAR: Annotated Intra-Oral Periapical Radiographs Dataset for Machine Learning", Scientific Data (2025); Zenodo record 16645076 | CC BY 4.0 | https://zenodo.org/record/16645076 | 2026-11-29 (licence taken from project notes, unverified offline) |
| **RCT-PEARL Dataset & Models** (`samples/iopa/rct_pearl_test_*.jpg`, `rct_pearl_yolov8n_seg_640_fp32.onnx`) | IOPA root canal segmentation | Zenodo record 24033967 | CC BY 4.0 | https://zenodo.org/record/24033967 | 2026-11-29 (licence taken from project notes, unverified offline) |
| **Filling Quality Classifier** (`rct_filling_quality_resnet18_fp32.onnx`) | IOPA obturation quality advisory | torchvision ResNet18 (IMAGENET1K_V1) + RCT-PEARL fine-tune | BSD-3-Clause (torchvision code); ImageNet non-commercial research terms (pretraining weights); CC BY 4.0 (RCT-PEARL fine-tune data) | https://github.com/pytorch/vision | 2026-11-29 (licence taken from project notes, unverified offline) |
| **Local SLM Narrative Engine** (`qwen2.5:3b`) | Pre-authorization narrative drafting via Ollama | Alibaba Cloud / Qwen | Qwen Research License Agreement (Non-Commercial — verified offline via `ollama show qwen2.5:3b --license` on 2026-11-29) | https://huggingface.co/Qwen/Qwen2.5-3B | 2026-11-29 ✓ verified offline |
| **BodyParts3D Dental Arch Mesh** (`frontend/public/models/teeth.glb`) | 3D interactive arch viewer | BodyParts3D / Anatomography v4.3 (FMA 3.0), adapted by OrganUI | CC BY-SA 2.1 Japan | https://github.com/olivercase/body_parts_3d_api | 2026-11-29 (licence taken from project notes, unverified offline) |

---

## 4. Dataset & Model Citations

**DENTEX Challenge (OPG segmentation & FDI training data):**
- Hamamci, I. E., et al. (2023). DENTEX: An Abnormal Tooth Detection with Dental Enumeration and Diagnosis Benchmark for Panoramic X-rays. *arXiv:2305.19112*.
- Hamamci, I. E., et al. (2023). Diffusion-based Hierarchical Multi-label Object Detection to Analyze Panoramic Dental X-rays. *arXiv:2303.06500*.
- Zenodo record: https://zenodo.org/record/7812323

**DenPAR (IOPA periapical bone-level pose):**
- Rasnayaka et al., "DenPAR: Annotated Intra-Oral Periapical Radiographs Dataset for Machine Learning", Scientific Data (2025); Zenodo record 16645076. https://zenodo.org/record/16645076

**RCT-PEARL (IOPA root canal segmentation):**
- Zenodo record 24033967. https://zenodo.org/record/24033967

---

## 5. Open-Source Frameworks

Key open-source packages used by DENTRACE (non-exhaustive; full list generated into `frontend/src/data/licences.json`):

| Package | Licence |
| :--- | :--- |
| Ultralytics YOLOv8 (training codebase only; ONNX runtime in production) | AGPL-3.0 |
| ONNX Runtime | MIT |
| FastAPI | MIT |
| React | MIT |
| Three.js / React Three Fiber | MIT |
| ReportLab | BSD |
| pypdfium2 | Apache-2.0 / BSD |
| Source Serif 4 / Source Sans 3 / IBM Plex Mono (fonts) | OFL-1.1 |

Full npm and Python package inventory is generated by `scripts/generate_v4_metadata.py`.

---

*This notice was last updated: 2026-11-29. It is not legal advice.*
