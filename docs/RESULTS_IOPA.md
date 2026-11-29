# DENTRACE — IOPA Phase A Results & Audit (`RESULTS_IOPA.md`)

> **Draft for dentist review. Not a diagnosis.**
> All metrics below are **measured** on held-out splits (seed 42) unless explicitly marked otherwise. No test-set tuning was performed.

---

## 1. Attribute Classifiers — Baselines, Naive vs Clustered CIs, and Display Gate (Test Split)

**Display Gate Rule:** An attribute may be shown in the UI as an advisory **only if**:
1. Its F1 beats the "predict all positive" baseline (`2 * prev / (1 + prev)`) by at least **0.10** absolute, **AND**
2. Its PR-AUC 95% bootstrap lower CI bound (1,000 resamples, seed 42; stricter of naive vs image-clustered) is **above its prevalence**.

Otherwise: **`not validated, not shown`**.

### 1.1 Ground-Truth Crops (Test Split)

| Attribute | n (imgs) | Pos | Prev | F1 (95% Naive CI / Clustered CI) | All-Pos F1 | Lift | PR-AUC (95% Naive CI / Clustered CI) | Gate (Naive / Clustered) |
|-----------|---:|---:|---:|---|---:|---:|---|---|
| `obturation_length_inadequate` | 343 (196) | 157 | 0.4577 | **0.8535** ([0.8125–0.8932] / [0.8052–0.8941]) | 0.6280 | **+0.2255** | 0.9139 ([0.8612–0.9621] / [0.8519–0.9602]) | **PASS / PASS (`advisory`)** |
| `lateral_adaptation_incorrect` | 343 (196) | 74 | 0.2157 | **0.3763** ([0.2839–0.4600] / [0.2857–0.4624]) | 0.3549 | **+0.0214** | 0.2859 ([0.2168–0.3835] / [0.2162–0.3940]) | **FAIL / FAIL (`not validated, not shown`)** |
| `voids_present` | 343 (196) | 87 | 0.2536 | **0.5545** ([0.4737–0.6326] / [0.4744–0.6387]) | 0.4047 | **+0.1499** | 0.5403 ([0.4405–0.6528] / [0.4470–0.6668]) | **PASS / PASS (`advisory`)** |
| `coronal_restoration_inadequate` | 242 (196) | 146 | 0.6033 | **0.7669** ([0.7143–0.8140] / [0.7107–0.8199]) | 0.7526 | **+0.0143** | 0.7787 ([0.7045–0.8560] / [0.6971–0.8572]) | **FAIL / FAIL (`not validated, not shown`)** |

*Not measured (< 30 test positives):* `preparation_irregularities` (27), `separated_instruments` (7), `missed_canals` (3), `overfilled_only` (24).

### 1.2 End-to-End Pipeline Evaluation (RCT-PEARL Test Split, VAL-Selected `rct_pearl_yolov8n_seg_640_fp32.onnx`)

Using `rct_pearl_yolov8n_seg_640_fp32.onnx` masks matched to GT masks at IoU >= 0.30 (Hungarian assignment):
- **Treated teeth:** 238 / 242 matched (**4 unmatched GT teeth**)
- **Root fillings:** 315 / 343 matched (**28 unmatched GT fillings**)

| Attribute | n (imgs) | Pos | Prev | F1 (95% Naive CI / Clustered CI) | All-Pos F1 | Lift | PR-AUC (95% Naive CI / Clustered CI) | Gate (Naive / Clustered) |
|-----------|---:|---:|---:|---|---:|---:|---|---|
| `obturation_length_inadequate` | 315 (196) | 140 | 0.4444 | **0.7596** ([0.6956–0.8130] / [0.6978–0.8096]) | 0.6154 | **+0.1442** | 0.7268 ([0.6419–0.8159] / [0.6484–0.8126]) | **PASS / PASS (`advisory`)** |
| `lateral_adaptation_incorrect` | 315 (196) | 70 | 0.2222 | **0.4545** ([0.3711–0.5400] / [0.3689–0.5368]) | 0.3636 | **+0.0909** | 0.3310 ([0.2480–0.4435] / [0.2513–0.4448]) | **FAIL / FAIL (`not validated, not shown`)** |
| `voids_present` | 315 (196) | 85 | 0.2698 | **0.5477** ([0.4710–0.6210] / [0.4622–0.6278]) | 0.4250 | **+0.1227** | 0.5283 ([0.4273–0.6359] / [0.4138–0.6514]) | **PASS / PASS (`advisory`)** |
| `coronal_restoration_inadequate` | 238 (195) | 143 | 0.6008 | **0.7516** ([0.6951–0.7988] / [0.6941–0.8050]) | 0.7507 | **+0.0009** | 0.7790 ([0.7074–0.8491] / [0.7044–0.8540]) | **FAIL / FAIL (`not validated, not shown`)** |

> **Runtime Gate (`config/iopa_display_gate.json`):** Uses the **END-TO-END (`rct_pearl_yolov8n_seg_640_fp32.onnx`)** numbers with clustered 95% CIs. Zero gate decisions flipped between naive and clustered CIs. `obturation_length_inadequate` and `voids_present` are surfaced as advisory raw probabilities (`voids_present` marked **"borderline: gate result depends on the segmentation model"**); `lateral_adaptation_incorrect` and `coronal_restoration_inadequate` are **`not validated, not shown`** everywhere (API, narrative, Studio, PDF).

### 1.3 Voids Sensitivity (`voids_present` E2E: `n-seg` vs `s-seg`)

| Segmenter | n (imgs) | Prev | E2E F1 | All-Pos F1 | Lift | PR-AUC | Naive 95% CI | Clustered 95% CI | Gate Result |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `rct_pearl_yolov8n_seg_640_fp32.onnx` (default) | 315 (196) | 0.2698 | **0.5477** | 0.4250 | **+0.1227** | 0.5283 | [0.4273–0.6359] | [0.4138–0.6514] | **PASS** |
| `rct_pearl_yolov8s_seg_640` (`.pt`) | 305 (195) | 0.2557 | **0.4563** | 0.4073 | **+0.0490** | 0.4570 | [0.3573–0.5722] | [0.3586–0.5765] | **FAIL** |

Because `voids_present` passes under `n-seg` (`+0.1227`) but fails under `s-seg` (`+0.0490`), it is labelled **`borderline: gate result depends on the segmentation model`** in the gate config, Studio chip, PDF line, and capability matrix.

---

## 2. DenPAR Bone-Level Estimation — Formulas, Baselines, Clustered CIs & Confusion Matrix

### 2.1 Bone-Level Formula Selection (Strictly on VAL Split, n=632 valid sides)

Three formulas were evaluated on the **VAL split** (`denpar_yolov8n_pose_960`, `box_conf=0.25`, `kpt_conf=0.65`):

| Formula | Definition | Val GT Sides | Val Eval Sides | Val Abstention | Val MAE (95% Naive CI) | Val Stage Acc |
|---|---|---:|---:|---:|---:|---:|
| (a) `y_coord` | `clip(\|cej_y - crest_y\| / \|cej_y - apex_y\| * 100, 0, 100)` | 631 | 586 | 7.13% | 5.820% (5.323–6.355) | 78.84% |
| (b) `euclidean` | `min(100, \|\|crest - cej\|\| / \|\|apex - cej\|\| * 100)` (coronal clamp) | 632 | 586 | 7.28% | 5.509% (5.025–6.035) | 81.06% |
| (c) `axis_proj` | `clip(dot(crest - cej, apex - cej) / \|\|apex - cej\|\|^2 * 100, 0, 100)` | 632 | 586 | 7.28% | **5.524%** (5.055–6.051) | **81.06%** |

- **Chosen formula (selected on VAL):** **`axis_proj`** — tied for highest VAL stage accuracy (81.06%), within 0.015 pp of best VAL MAE, and geometrically invariant to tooth/film tilt.
- Stage bands (`<15%`, `15–33%`, `>33%`) represent radiographic bone-loss bands as used in the 2017 AAP/EFP classification; clinical staging needs more than a radiograph.

### 2.2 Held-Out Test Split Results (`axis_proj`, n=644 valid sides, 599 evaluated across 148 images, 45 abstained = 6.99%)

- **Test MAE (`axis_proj`):** **5.882%** (Naive 95% CI: **5.351% – 6.432%**; **Clustered 95% CI: 5.185% – 6.662%**)
- **Training-set median RBL% (`axis_proj`):** **13.489%**
- **Median baseline MAE on same 599 test sides:** **11.225%** (95% CI: **10.201% – 12.220%**)
- **MAE improvement over median baseline:** **5.343 percentage points** (holds even under worst-case clustered CI upper bound)
- **Test stage accuracy:** **76.63%** (459 / 599; Naive 95% CI: **73.29% – 79.80%**; **Clustered 95% CI: 72.74% – 80.73%**)
- **Majority-class baseline (`<15%` from train):** **56.09%** (336 / 599)
- **Stage accuracy gain over majority baseline:** **+20.54 percentage points**

**Exact 3×3 Confusion Matrix (`axis_proj`, 599 evaluated test sides; rows = GT, cols = Pred):**

| GT \ Pred | `<15%` | `15–33%` | `>33%` | Exact Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `<15%` | 299 | 34 | 3 | **336** | 0.8306 | 0.8899 | 0.8592 |
| `15–33%` | 57 | 95 | 17 | **169** | 0.6169 | 0.5621 | 0.5882 |
| `>33%` | 4 | 25 | 65 | **94** | 0.7647 | 0.6915 | 0.7263 |
| **Total** | 360 | 154 | 85 | **599** | — | — | Macro: 0.7246 |

### 2.3 Tilted-Film Subset (`tooth axis angle > 20° from vertical`, `axis_proj`, Test Split)

- **n (valid GT sides):** 67 (**65 evaluated**, 2 abstained = 2.99%)
- **Test MAE:** **4.736%** (95% CI: **3.844% – 5.738%**)
- **Test stage accuracy:** **84.62%** (55 / 65)
- *Note:* Subset too small (`n=65`) to draw conclusions on tilted-film superiority; no retraining recommendation is made from this subset.

### 2.4 Per-Landmark Test Errors (`denpar_yolov8n_pose_960`, Test Split)

| Keypoint | n (px) | Median (px) | p90 (px) | n (% height) | Median (% tooth height) | p90 (% tooth height) |
|---|---:|---:|---:|---:|---:|---:|
| `cej_left` | 455 | 18.58 | 42.26 | 393 | 4.07% | 9.53% |
| `cej_right` | 444 | 17.19 | 39.55 | 384 | 3.89% | 8.74% |
| `crest_left` | 437 | 17.25 | 52.75 | 373 | 4.13% | 12.65% |
| `crest_right` | 441 | 17.63 | 50.72 | 373 | 4.20% | 12.37% |
| `apex` | 493 | 22.43 | 61.78 | 466 | 5.01% | 15.04% |

---

## 3. Model Selection & Metric Reconciliation

- **DenPAR `640` vs `960`:** Selected on **VAL** (`960` beat `640` on VAL stage accuracy `81.06%` vs `77.49%`, VAL MAE `5.509%` vs `5.522%`, VAL abstention `7.28%` vs `9.34%`). Choice (`960`) **unchanged**.
- **RCT-PEARL `yolov8n-seg` vs `yolov8s-seg`:** Selected strictly on **VAL** `mask_mAP50` (`0.9528` vs `0.9441`), making **`rct_pearl_yolov8n_seg_640_fp32.onnx`** the production default (`s-seg` is not in the default flow).
- **Reconciliation of the two `n-seg` test Mask mAP50 values (`0.9058` vs `0.9110`):**
  - **0.9058:** PyTorch `.pt` weights (`best.pt`) evaluated in `eval_rct_pearl.py` (`conf=0.001, iou=0.6, imgsz=640`).
  - **0.9110:** Exported FP32 ONNX (`rct_pearl_yolov8n_seg_640_fp32.onnx`) evaluated in `export_and_bench_iopa.py` (`conf=0.001, iou=0.6, imgsz=640`; minor numerical difference from ONNX export / float32 graph).

---

## 4. Limitations & Licences

- **Patient Grouping Limitation:** No patient identifiers exist in DenPAR or RCT-PEARL; splits were grouped by image similarity (MD5 and perceptual hash: 987 clusters for 1,000 DenPAR images, 1,232 clusters for 1,311 RCT-PEARL images), so films of the same patient may appear in both train and test; reported numbers may be optimistic.
- **Licences & Citations:**
  - **DenPAR:** CC BY 4.0 — Rasnayaka et al., *Scientific Data* **12**, 1615 (2025).
  - **RCT-PEARL:** CC BY 4.0 — Zenodo record `24033967`.
  - **Ultralytics YOLOv8:** AGPL-3.0.
  - **ImageNet-pretrained ResNet18 (`torchvision` `IMAGENET1K_V1`):** BSD-3-Clause (torchvision package licence; ImageNet dataset terms apply to pretraining images).

---

## 5. Controlled CPU Latency Benchmark & CPU Flags

- **Controlled conditions:** Laptop on AC power, High Performance power scheme (`44e3109d-5e1f-429a-bf00-cdd938a41a68`), Ollama stopped, 4 intra-op threads, `ORT_ENABLE_ALL`, 3 repeated sets × (10 warmup + 100 runs) per model.
- **CPU:** `13th Gen Intel(R) Core(TM) i5-13420H`
  - `avx2`: `True` (`py-cpuinfo` and Windows `IsProcessorFeaturePresent(40)` and direct CPUID)
  - `avx512_vnni`: `False` (`py-cpuinfo` and direct CPUID)
  - **`avx_vnni`:** **`avx_vnni support unverified`** (`py-cpuinfo` reported `False`, whereas direct x86 CPUID leaf 7 subleaf 1 EAX bit 4 reported `True`). No untested causal explanations for INT8 speed are claimed.
- **Earlier discrepancy (`denpar_pose_640` FP32: `98.22 ms` vs `59.46 ms` vs `88.25 ms`):** Script comparison (`export_and_bench_iopa.py`, `part1_audit_and_eval.py`, `part2_cluster_and_controlled_bench.py`) confirms identical input shape `(1, 3, 640, 640)`, `intra_op_num_threads=4`, `inter_op_num_threads=1`, `ORT_ENABLE_ALL`, `CPUExecutionProvider`, `warmup=10`, and `runs=100` across all three scripts; power/thermal state was not logged in the first two runs, so the `98.22 ms` vs `59.46 ms` difference is **unexplained**.

### 5.1 Full 10-Image IOPA CPU Pipeline Benchmark (Per-Stage Medians)

Measured `2026-11-27T05:21:36Z` on 10 held-out test IOPAs (5 DenPAR + 5 RCT-PEARL) with `denpar_yolov8n_pose_960_fp32.onnx` (`b41ee3e1…`), `rct_pearl_yolov8n_seg_640_fp32.onnx` (`1d61639b…`), and `rct_filling_quality_resnet18_fp32.onnx` (`80110170…`):

| Stage | Median (ms) | p95 (ms) |
|---|---:|---:|
| Upload | 694.26 | 846.94 |
| Pose (`denpar_yolov8n_pose_960_fp32`) | 311.56 | 593.25 |
| Segmentation (`rct_pearl_yolov8n_seg_640_fp32`) | 429.33 | 593.52 |
| Crops (224×224 anatomical context) | 7.60 | 29.00 |
| Classifier (`rct_filling_quality_resnet18_fp32`) | 67.80 | 231.90 |
| Overlay & DB persistence | 894.81 | 1,484.33 |
| **Analysis total** | **1,745.09** | **2,364.58** |
| PDF export | 1,089.06 | 1,329.64 |
| **Full pipeline (upload → PDF)** | **3,630.78** | **4,326.34** |

| Model | Size (MB) | Set Medians (ms) | Median of Medians (ms) | Median p95 (ms) | Spread (ms) |
|---|---:|---|---:|---:|---:|
| `denpar_pose_960_fp32` (default) | 12.401 | 214.82, 214.70, 210.54 | **214.70** | 268.73 | 4.28 |
| `denpar_pose_960_int8_qdq` | 8.643 | 338.91, 336.31, 340.72 | 338.91 | 400.76 | 4.41 |
| `denpar_pose_640_fp32` | 12.080 | 86.94, 88.25, 89.11 | **88.25** | 107.78 | 2.17 |
| `denpar_pose_640_int8_qdq` | 8.323 | 143.11, 143.66, 141.94 | 143.11 | 177.26 | 1.72 |
| `denpar_pose_640_int8_qop` | 8.271 | 88.00, 87.86, 86.85 | 87.86 | 109.37 | 1.15 |
| `rct_nseg_640_fp32` (default) | 13.157 | 123.12, 120.99, 120.39 | **120.99** | 155.60 | 2.73 |
| `rct_nseg_640_int8_qdq` | 9.400 | 175.54, 177.60, 177.52 | 177.52 | 227.64 | 2.06 |
| `rct_sseg_640_fp32` (optional) | 45.182 | 359.68, 354.19, 370.00 | 359.68 | 418.21 | 15.81 |
| `rct_sseg_640_int8_qdq` | 29.846 | 528.38, 490.26, 537.88 | 528.38 | 848.35 | 47.62 |
| `filling_resnet18_fp32` (default) | 42.632 | 29.70, 29.23, 29.73 | **29.70** | 45.01 | 0.50 |
| `filling_resnet18_int8_qdq` | 10.772 | 36.00, 40.03, 36.08 | 36.08 | 63.20 | 4.03 |
| `coronal_resnet18_fp32` (not used) | 42.628 | 27.17, 29.45, 30.39 | 29.45 | 37.27 | 3.22 |
| `coronal_resnet18_int8_qdq` | 10.771 | 34.62, 33.99, 34.13 | 34.13 | 48.57 | 0.63 |

All CPU defaults remain **FP32**.

---

## 6. Part 1 Gate Verification

| Gate | Requirement | Measured (Naive / Clustered) | Status |
|---|---|---|---|
| (a) Bone level MAE vs median baseline | Beat by >= 2.0 pp | 5.882% ([5.351–6.432] / [5.185–6.662]) vs 11.225% (**5.343 pp** improvement) | **PASS** |
| (b) Stage accuracy vs majority class | Beat majority-class acc | 76.63% ([73.29–79.80%] / [72.74–80.73%]) vs 56.09% (**+20.54 pp** gain) | **PASS** |
| (c) Segmentation numbers unchanged | Within 0.01 | `n-seg` 0.9058 (`.pt`) / 0.9110 (ONNX FP32); `s-seg` 0.9205 (delta 0.0000) | **PASS** |

---

## 7. Change Log (`IOPA_Phase_A_Report.md` Reconciliation)

1. **Executive Summary & Key Findings:** Updated DenPAR metrics to `axis_proj` (`MAE 5.882%`, `stage acc 76.63%`, `n=599`, `abstention 6.99%`), switched selected RCT segmenter to VAL-selected `rct_pearl_yolov8n_seg_640` FP32 ONNX, and switched ResNet18 CPU default to FP32.
2. **Section 4.1:** Replaced `"ADA-compatible"` with `"radiographic bone-loss bands as used in the 2017 AAP/EFP classification; clinical staging needs more than a radiograph"`.
3. **Sections 1, 4.2, 6.2:** Removed untested causal VNNI explanations; recorded `avx_vnni support unverified` (`py-cpuinfo` False vs direct CPUID True) and controlled 3-set benchmark numbers.
4. **Section 5.2:** Updated selected model to `rct_pearl_yolov8n_seg_640` FP32 ONNX (`0.9058` `.pt` vs `0.9110` FP32 ONNX reconciled).
5. **Section 5.3:** Replaced `"Deploy/Advisory"` statuses with END-TO-END (`n-seg` FP32) display-gate results (`obturation_length_inadequate` PASS, `voids_present` PASS, `lateral_adaptation_incorrect` FAIL `not validated, not shown`, `coronal_restoration_inadequate` FAIL `not validated, not shown`).
6. **Section 9.1 & 9.2:** Set attribute classifiers to FP32 on CPU and aligned display rules strictly with the E2E display gate.
7. **Section 9.3:** Rewrote tilted-film recommendation as `"subset too small to conclude"` (`n=65` eval / `67` valid, MAE `4.736%`).
8. **Section 11:** Replaced gate table with user's gates (lift ≥ 0.10 over all-positive baseline AND PR-AUC lower CI bound above prevalence; removed `Coronal F1 > 0.70 pass`).
