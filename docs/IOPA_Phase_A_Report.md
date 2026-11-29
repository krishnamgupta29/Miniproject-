# DENTRACE — IOPA Sub-Track Phase A Report

> [!CAUTION]
> **Draft for dentist review. Not a diagnosis.**
> All outputs from DENTRACE are decision-support annotations intended for review by a licensed dentist. DENTRACE is not a certified medical device (FDA/CE/MDR) and must never be used as the sole basis for a clinical decision, treatment plan, or insurance determination.

---

**Report date:** 2026-11-27  
**Environment:** NVIDIA GeForce RTX 2050 · 4 GB VRAM · Python 3.11.9 · Ultralytics 8.x · ONNX Runtime 1.31.0 · CPUExecutionProvider (4 threads, 10 warmup + 100 runs × 3 controlled sets)  
**Seed:** 42 everywhere  
**Status:** Reconciled with `docs/RESULTS_IOPA.md`. All metrics are measured on held-out test splits; no metrics are fabricated.

---

## 1. Executive Summary

Phase A of the DENTRACE IOPA sub-track is complete.

**Selected production models (CPU FP32 defaults):**

| Task | Model | Format | Measured Test Performance | Controlled CPU Median (3-set) |
|------|-------|--------|---------------------------|-------------------------------|
| Periodontal bone loss | `denpar_yolov8n_pose_960` | FP32 ONNX | `axis_proj` MAE **5.882%** (95% clustered CI 5.185–6.662%) · stage acc **76.63%** (`n=599`, abstention **6.99%**) | **214.70 ms** |
| RCT segmentation | `rct_pearl_yolov8n_seg_640` | FP32 ONNX | Mask mAP50 **0.9058** (`.pt`) / **0.9110** (FP32 ONNX), `n=196` | **120.99 ms** |
| Filling quality (3-head) | `rct_filling_quality_resnet18` | FP32 ONNX | E2E `n-seg`: `obturation_length_inadequate` F1 **0.7596** (PASS); `voids_present` F1 **0.5477** (PASS); `lateral_adaptation_incorrect` F1 **0.4545** (FAIL, not shown) | **29.70 ms** |

**Key findings:**
- `960 px` beats `640 px` on DenPAR VAL (stage acc 81.06% vs 77.49%; MAE 5.509% vs 5.522%).
- Selecting strictly on VAL `mask_mAP50` chooses `rct_pearl_yolov8n_seg_640` (0.9528 vs 0.9441 for `s-seg`).
- INT8 QDQ is slower than FP32 on CPUExecutionProvider across all tested models; FP32 is the CPU default for all models.
- `avx_vnni` support is marked **`avx_vnni support unverified`** (`py-cpuinfo` reported `False`, direct x86 CPUID reported `True`).

---

## 2. Dataset Audit & Limitations

- **DenPAR:** 1,000 images, 700/150/150 split, 3,108 train bboxes, 10,701 train keypoints, valid GT sides: **2,980 train / 632 val / 644 test (4,256 total)**.
- **RCT-PEARL:** 1,311 images, 918/197/196 split; `treated_tooth` (0), `root_filling` (1); attribute crops 1,564/334/343 (filling) and 1,097/246/242 (tooth).
- **Patient Grouping Limitation:** No patient identifiers exist in DenPAR or RCT-PEARL; splits were grouped by image similarity (MD5 and perceptual hash: 987 clusters for 1,000 DenPAR images, 1,232 clusters for 1,311 RCT-PEARL images), so films of the same patient may appear in both train and test; reported numbers may be optimistic.

---

## 3. Training Overview

| Run ID | Architecture | Input | Epochs | Early Stop | Wall time | Peak VRAM | Peak Temp |
|--------|-------------|-------|--------|------------|-----------|-----------|-----------|
| `denpar_yolov8n_pose_640` | YOLOv8n-pose | 640 px | 76 | @56 | 2,352 s | 1,489 MB | 52 °C |
| `denpar_yolov8n_pose_960` | YOLOv8n-pose | 960 px | 100 | — | 2,850 s | 1,631 MB | 61 °C |
| `rct_yolov8n_seg_640` | YOLOv8n-seg | 640 px | 73 | @53 | 2,091 s | 1,723 MB | 60 °C |
| `rct_yolov8s_seg_640` | YOLOv8s-seg | 640 px | 60 | @40 | 2,522 s | 2,493 MB | 61 °C |
| `rct_filling_quality_resnet18` | ResNet18 (3-head) | 224 px | 25 | best@15 | 328 s | 841 MB | 49 °C |
| `rct_coronal_quality_resnet18` | ResNet18 (1-head) | 224 px | 15 | best@5 | 139 s | 851 MB | 48 °C |

---

## 4. DenPAR — Periodontal Bone Loss Estimation

### 4.1 Architecture & Metric Definitions

Radiographic bone loss (RBL %) is computed using the VAL-selected **`axis_proj`** formula (projecting `CEJ -> crest` onto `CEJ -> apex`, clamped to `[0, 100]`). Sides with `min(cej_conf, crest_conf, apex_conf) < 0.65` abstain (`"insufficient landmark confidence, manual measurement required"`).

**Stage mapping:** `<15%`, `15–33%`, `>33%` — **radiographic bone-loss bands as used in the 2017 AAP/EFP classification; clinical staging needs more than a radiograph.**

### 4.2 Held-Out Test Performance (`axis_proj`, `denpar_yolov8n_pose_960`)

- **Test MAE:** **5.882%** (Naive CI: 5.351–6.432%; Clustered CI: 5.185–6.662%) vs train-median baseline **11.225%** (**5.343 pp** improvement).
- **Stage Accuracy:** **76.63%** (459/599; Naive CI: 73.29–79.80%; Clustered CI: 72.74–80.73%) vs majority-class **56.09%** (**+20.54 pp**).
- **Abstention:** 45 / 644 valid sides (**6.99%**).

### 4.3 Per-Band F1 (`axis_proj`, test set, n=599)

| Stage | Support (sides) | F1 | Precision | Recall |
|-------|----------------:|:--:|:---------:|:------:|
| `< 15%` | 336 | 0.8592 | 0.8306 | 0.8899 |
| `15–33%` | 169 | 0.5882 | 0.6169 | 0.5621 |
| `> 33%` | 94 | 0.7263 | 0.7647 | 0.6915 |
| **Macro** | **599** | **0.7246** | — | — |

### 4.4 Landmark Accuracy (`denpar_yolov8n_pose_960`, test set)

| Landmark | Median error (px) | p90 (px) | Median (% tooth height) | p90 (% tooth height) |
|----------|------------------:|---------:|------------------------:|---------------------:|
| `cej_left` | 18.58 | 42.26 | 4.07% | 9.53% |
| `cej_right` | 17.19 | 39.55 | 3.89% | 8.74% |
| `crest_left` | 17.25 | 52.75 | 4.13% | 12.65% |
| `crest_right` | 17.63 | 50.72 | 4.20% | 12.37% |
| `apex` | 22.43 | 61.78 | 5.01% | 15.04% |

---

## 5. RCT-PEARL — Root Canal Treatment Quality

### 5.2 Segmentation Model Selection & Metrics

**Selected model:** **`rct_pearl_yolov8n_seg_640` FP32 ONNX** (selected strictly on VAL `mask_mAP50`: **0.9528** vs 0.9441 for `s-seg`).
- Test Mask mAP50: **0.9058** (PyTorch `.pt`, `eval_rct_pearl.py`) / **0.9110** (FP32 ONNX, `export_and_bench_iopa.py`); `treated_tooth` 0.9720 (`.pt`) / 0.9733 (ONNX); `root_filling` 0.8396 (`.pt`) / 0.8488 (ONNX).

### 5.3 Attribute Classifier Results — End-to-End Display Gate (`n-seg` FP32, Test Split)

| Attribute | n (imgs) | E2E F1 | All-Pos F1 | Lift | PR-AUC (Clustered 95% CI) | Display Gate |
|-----------|---:|---:|---:|---:|---|---|
| `obturation_length_inadequate` | 315 (196) | **0.7596** | 0.6154 | **+0.1442** | 0.7268 (0.6484–0.8126) | **PASS (`advisory`)** |
| `voids_present` | 315 (196) | **0.5477** | 0.4250 | **+0.1227** | 0.5283 (0.4138–0.6514) | **PASS (`advisory`)** |
| `lateral_adaptation_incorrect` | 315 (196) | **0.4545** | 0.3636 | +0.0909 | 0.3310 (0.2513–0.4448) | **FAIL (`not validated, not shown`)** |
| `coronal_restoration_inadequate` | 238 (195) | **0.7516** | 0.7507 | +0.0009 | 0.7790 (0.7044–0.8540) | **FAIL (`not validated, not shown`)** |

*Not measured (< 30 test positives):* `preparation_irregularities` (27), `separated_instruments` (7), `missed_canals` (3), `overfilled_only` (24).

---

## 6. Controlled CPU Latency Benchmark & CPU Flags

- **CPU:** `13th Gen Intel(R) Core(TM) i5-13420H` (`avx2=True`, `avx512_vnni=False`, **`avx_vnni support unverified`**).
- **Controlled runs (AC, High Performance, Ollama stopped, 3 sets × 100 runs, 4 threads, `ORT_ENABLE_ALL`):**

| Model | Size (MB) | Median of Medians (ms) | Median p95 (ms) | Spread (ms) |
|---|---:|---:|---:|---:|
| `denpar_pose_960_fp32` (default) | 12.401 | **214.70** | 268.73 | 4.28 |
| `denpar_pose_960_int8_qdq` | 8.643 | 338.91 | 400.76 | 4.41 |
| `denpar_pose_640_fp32` | 12.080 | **88.25** | 107.78 | 2.17 |
| `denpar_pose_640_int8_qdq` | 8.323 | 143.11 | 177.26 | 1.72 |
| `denpar_pose_640_int8_qop` | 8.271 | 87.86 | 109.37 | 1.15 |
| `rct_nseg_640_fp32` (default) | 13.157 | **120.99** | 155.60 | 2.73 |
| `rct_nseg_640_int8_qdq` | 9.400 | 177.52 | 227.64 | 2.06 |
| `rct_sseg_640_fp32` (optional) | 45.182 | 359.68 | 418.21 | 15.81 |
| `rct_sseg_640_int8_qdq` | 29.846 | 528.38 | 848.35 | 47.62 |
| `filling_resnet18_fp32` (default) | 42.632 | **29.70** | 45.01 | 0.50 |
| `filling_resnet18_int8_qdq` | 10.772 | 36.08 | 63.20 | 4.03 |

---

## 9. Deployment & Clinical Rules

### 9.1 Production Deployment
- **All CPU models default to FP32 ONNX:** `denpar_yolov8n_pose_960_fp32.onnx`, `rct_pearl_yolov8n_seg_640_fp32.onnx`, and `rct_filling_quality_resnet18_fp32.onnx`.

### 9.2 Clinical Display Rules (Runtime Gate: `config/iopa_display_gate.json`)
1. **Bone level (`axis_proj`):** Labelled `"suspected radiographic bone level, requires clinical probing, not a periodontal diagnosis"`. Abstained sides show `"insufficient landmark confidence, manual measurement required"`.
2. **Obturation length & voids:** Only `obturation_length_inadequate` and `voids_present` passed the end-to-end display gate and are displayed as raw advisory probabilities (`0–100%`) with validation status.
3. **Lateral adaptation & coronal restoration:** Failed the end-to-end display gate (`not validated, not shown`) and are **not shown anywhere** (API, narrative, Studio, PDF).
4. **Tooth numbering:** Never inferred on IOPA; dentist selects FDI in Studio before confirmation or PDF export.

### 9.3 Tilted-Film Subset & Future Work
- Tilted-film subset (`tooth axis angle > 20°`, `n=65` evaluated / 67 valid, MAE 4.736%): **subset too small to conclude**.

---

## 11. DENTRACE Level Gate — Phase A Status

| Gate criterion | Requirement | Measured | Status |
|---|---|---|---|
| DenPAR MAE vs median baseline | Beat by ≥ 2.0 pp | 5.882% vs 11.225% (**5.343 pp**) | **PASS** |
| DenPAR stage acc vs majority class | Beat majority-class acc | 76.63% vs 56.09% (**+20.54 pp**) | **PASS** |
| RCT-PEARL segmentation | Unchanged within 0.01 | `n-seg` 0.9058 (`.pt`) / 0.9110 (ONNX) | **PASS** |
| `obturation_length_inadequate` (E2E) | Lift ≥ 0.10 AND PR-AUC CI_lo > prev | Lift +0.1442 · CI_lo 0.6484 > 0.4444 | **PASS** |
| `voids_present` (E2E) | Lift ≥ 0.10 AND PR-AUC CI_lo > prev | Lift +0.1227 · CI_lo 0.4138 > 0.2698 | **PASS** |
| `lateral_adaptation_incorrect` (E2E) | Lift ≥ 0.10 AND PR-AUC CI_lo > prev | Lift +0.0909 (< 0.10) | **FAIL (`not shown`)** |
| `coronal_restoration_inadequate` (E2E) | Lift ≥ 0.10 AND PR-AUC CI_lo > prev | Lift +0.0009 (< 0.10) | **FAIL (`not shown`)** |
| GPU peak temp | < 87 °C | 61 °C (0 thermal pauses) | **PASS** |
| Disclaimer present | Required | `"Draft for dentist review. Not a diagnosis."` | **PASS** |
