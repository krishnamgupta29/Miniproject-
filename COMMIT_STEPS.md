# Krishnam — Git Push Steps (PUSH 2ND, AFTER KESHAV)

Run in **PowerShell** inside a fresh workspace after **Keshav** has pushed 1st. Do **NOT** use `--author` for anyone else's commits, and use your GitHub `noreply` email.

## 1. Clone Fresh Copy (or Pull Latest `main`) & Configure Identity
```powershell
git clone <REPO_URL> dentrace_krishnam
cd dentrace_krishnam
git config user.name "<KRISHNAM_FULL_NAME>"
git config user.email "<ID+krishnam-username@users.noreply.github.com>"
git pull --rebase origin main
```

## 2. Remove Obsolete/Moved ML Files & Copy Hand-Off Files
```powershell
# Remove superseded docs, evaluator.py, old notebook, and moved ML scripts in scripts/:
$legacyFiles = @(
  "MODELS.md"
  "backend/ml/evaluator.py"
  "docs/DATASET_READINESS.md"
  "docs/DATASET_RESEARCH.md"
  "docs/LEVEL_2_BASELINE_RESULTS.md"
  "docs/LEVEL_2_MODEL_AUDIT.md"
  "docs/LEVEL_2_TEST_REPORT.md"
  "docs/LEVEL_2_VISUAL_ERROR_ANALYSIS.md"
  "docs/LEVEL_3_ANNOTATION_AUDIT.md"
  "docs/LEVEL_3_CORRECTED_METRICS.md"
  "docs/LEVEL_3_CORRECTION_AUDIT.md"
  "docs/LEVEL_3_ERROR_ANALYSIS.md"
  "docs/LEVEL_3_FDI_EVALUATION.md"
  "docs/LEVEL_3_FDI_FAILURE_ANALYSIS.md"
  "docs/LEVEL_3_MODEL_COMPARISON.md"
  "docs/LEVEL_3_ONNX_PARITY.md"
  "docs/LEVEL_3_REPAIR_TEST_REPORT.md"
  "docs/LEVEL_3_SEGMENTATION_RESULTS.md"
  "docs/LEVEL_3_TEST_REPORT.md"
  "docs/LEVEL_6_1_CLINICAL_LIMITATIONS.md"
  "docs/LEVEL_6_1_FDI_COMPARISON.md"
  "docs/LEVEL_6_1_QUANTIZATION_BENCHMARK.md"
  "docs/LEVEL_6_1_QUANTIZATION_DATA.json"
  "docs/LEVEL_6_1_TEST_REPORT.md"
  "docs/LEVEL_6_1_TRAINING_RESULTS.md"
  "docs/LEVEL_6_1_TRAINING_RESULTS_DATA.json"
  "docs/LEVEL_6_BONE_LOSS_AUDIT.md"
  "docs/LEVEL_6_ENDODONTIC_ASSESSMENT.md"
  "docs/LEVEL_6_FDI_IMPROVEMENT.md"
  "docs/LEVEL_6_MODEL_COMPARISON.md"
  "docs/LEVEL_6_QUANTIZATION_REPORT.md"
  "docs/LEVEL_6_TEST_REPORT.md"
  "docs/LEVEL_6_TRAINING_REPORT.md"
  "docs/PRETRAINED_MODEL_AUDIT.md"
  "docs/level_2_baseline_benchmark.csv"
  "docs/level_2_baseline_benchmark.json"
  "docs/level_6_1_quantization_benchmark.json"
  "docs/level_6_fdi_benchmark.json"
  "docs/level_6_quantization_benchmark.json"
  "docs/model_benchmark_results.json"
  "docs/visual_inspection/visual_inspection_report.json"
  "ml/weights/.gitkeep"
  "models/README.md"
  "notebooks/train_yolov8_seg_colab.ipynb"
  "scripts/analyze_fdi_failures.py"
  "scripts/audit_fdi_evaluation.py"
  "scripts/audit_polygon_semantics.py"
  "scripts/audit_subsets.py"
  "scripts/benchmark_fdi_and_association.py"
  "scripts/benchmark_fdi_calibration.py"
  "scripts/benchmark_models.py"
  "scripts/benchmark_onnx_opt.py"
  "scripts/benchmark_quantization_and_parity.py"
  "scripts/benchmark_sample.py"
  "scripts/benchmark_task2_latency.py"
  "scripts/benchmark_task8_pipeline_latency.py"
  "scripts/benchmark_task_g2_demo_timing.py"
  "scripts/benchmark_true_association.py"
  "scripts/download_checkpoints.py"
  "scripts/eval_current_fdi_checkpoint.py"
  "scripts/eval_dentex_seg.py"
  "scripts/eval_task4_ollama_50_scenarios.py"
  "scripts/eval_task6_predicted_fdi_accuracy.py"
  "scripts/eval_task_a_comparison.py"
  "scripts/eval_task_f3_rct_and_added_latency.py"
  "scripts/evaluate_final_model.py"
  "scripts/generate_colab_notebook.py"
  "scripts/generate_visual_inspection.py"
  "scripts/inspect_dentex.py"
  "scripts/inspect_fdi_classes.py"
  "scripts/inspect_models.py"
  "scripts/measure_pt_onnx_parity.py"
  "scripts/prepare_and_train_fdi_yolov8n.py"
  "scripts/prepare_yolo_seg_dataset.py"
  "scripts/quantize_static_qdq_head_excluded.py"
  "scripts/run_baseline_evaluation.py"
  "scripts/safe_extract_dentex.py"
  "scripts/test_fdi_arch_baseline.py"
  "scripts/test_fdi_improvements.py"
  "scripts/test_onnx_parity_quantitative.py"
  "scripts/train_improved_fdi_detector.py"
  "scripts/train_yolov8_seg_4class.py"
  "scripts/tune_fdi.py"
)
git rm -q -f --ignore-unmatch -- $legacyFiles

# Copy C:\handoff\krishnam\ contents (excluding the 3 instruction files) into repo root:
Get-ChildItem "C:\handoff\krishnam" -Force |
  Where-Object { $_.Name -notin @("WHAT_THIS_DOES.md", "COMMIT_STEPS.md", "CHECKLIST.txt") } |
  ForEach-Object { Copy-Item $_.FullName -Destination "." -Recurse -Force }
```

## 3. Create 4 Logical Commits (NO `git add .` — Explicit Paths Only)

### Commit 1: Pure ONNX Runtime inference engines, FDI solver, and IOPA engine
```powershell
git add backend/ml/ config/model_manifest.json config/class_mapping.json config/iopa_display_gate.json
git commit -m "feat(ml): convert DentalSegmentationEngine to pure ONNX Runtime and add IOPA contracts"
```

### Commit 2: Offline training, quantization, evaluation, IOPA pipeline & notebooks in `ml/`
```powershell
git add ml/ requirements-train.txt
git commit -m "refactor(ml): organize training, quantization, benchmark, and IOPA scripts under ml/"
```

### Commit 3: Empirical benchmark docs, dataset notes, split manifests & model cards
```powershell
git add docs/MODELS.md docs/RESULTS.md docs/RESULTS_IOPA.md docs/IOPA_Phase_A_Report.md docs/DATASETS_IOPA_BONELOSS.md docs/denpar_splits_seed42.json docs/rct_pearl_splits_seed42.json docs/dataset_inventory.json docs/LEVEL_3_ONNX_PARITY.json
git commit -m "docs(ml): update benchmark reproduction paths and reconcile ONNX/IOPA results"
```

### Commit 4: Model archive packager and zip SHA-256 verification helper
```powershell
git add scripts/package_release.ps1 scripts/verify_fresh_clone_with_zip.py
git commit -m "chore(release): add ONNX model release zip packager and fresh-clone verifier"
```

## 4. Verify Clean Status, Rebase & Push (2nd)
```powershell
git status
git pull --rebase origin main
git push -u origin main
```
Notify **Hariom** immediately so Hariom can pull and push 3rd.
