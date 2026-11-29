"""Generate frontend/src/data/results.json directly from measured benchmarks in docs/RESULTS.md."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_JSON = ROOT / "frontend" / "src" / "data" / "results.json"

DATA = {
    "generated_from": "docs/RESULTS.md",
    "evaluated_date": "2026-11-26",
    "fdi_numbering": {
        "metric": "End-to-End Exact FDI Accuracy",
        "value": "94.87%",
        "numeric_value": 94.87,
        "unit": "%",
        "recall_iou_04": "99.56%",
        "matched_accuracy": "95.29%",
        "quadrant_accuracy": "99.74%",
        "position_accuracy": "95.55%",
        "per_position_accuracy": [
            {"position": "Pos 1 (Central)", "accuracy": 98.93},
            {"position": "Pos 2 (Lateral)", "accuracy": 97.84},
            {"position": "Pos 3 (Canine)", "accuracy": 96.55},
            {"position": "Pos 4 (1st Premolar)", "accuracy": 94.20},
            {"position": "Pos 5 (2nd Premolar)", "accuracy": 94.81},
            {"position": "Pos 6 (1st Molar)", "accuracy": 92.36},
            {"position": "Pos 7 (2nd Molar)", "accuracy": 91.33},
            {"position": "Pos 8 (3rd Molar)", "accuracy": 98.67},
        ],
        "n": 2729,
        "exact_count": 2589,
        "radiographs": 96,
        "wilson_ci_95": "93.98% – 95.64%",
        "wilson_ci_low": 93.98,
        "wilson_ci_high": 95.64,
        "ci_note": "95% Wilson score CI on 2,589 / 2,729 teeth (z = 1.96).",
        "dataset_split": "DENTEX quadrant_enumeration test split (96 radiographs, n=2,729 teeth, seed 42)",
        "caveat": "Measured on DENTEX test split; not measured on clinic data or pediatric/heavily restored dentition.",
        "reproduction": ".venv\\Scripts\\python.exe ml/eval_current_fdi_checkpoint.py",
    },
    "pathology_segmentation": {
        "metric": "Static QDQ INT8 Mask mAP50",
        "value": "0.4253",
        "numeric_value": 0.4253,
        "unit": "",
        "baseline_fp32_onnx_map50": "0.4420",
        "baseline_fp32_pytorch_map50": "0.4431",
        "training_epoch25_map50": "0.4460",
        "map_drop": "-0.0167",
        "ci_status": "CI not computed",
        "ci_note": "CI not computed for Mask mAP50 (requires image-level bootstrap over PR curves).",
        "n": 689,
        "radiographs": 141,
        "dataset_split": "DENTEX 4-class validation split (141 radiographs, n=689 instances; measured 2026-11-26)",
        "caveat": "Held-out DENTEX val split: ONNX Static QDQ INT8 = 0.4253, ONNX FP32 = 0.4420, PyTorch FP32 = 0.4431 (training epoch 25 logged 0.4460). Selected on validation split.",
        "per_class_instances": {
            "impacted_tooth": 109,
            "caries": 427,
            "periapical_lesion": 32,
            "deep_caries": 121,
        },
        "per_class_mask_map50": {
            "impacted_tooth": "0.8423",
            "deep_caries": "0.3997",
            "caries": "0.3189",
            "periapical_lesion": "0.1402",
        },
        "reproduction": ".venv\\Scripts\\python.exe ml/evaluate_static_int8_quantization.py",
    },
    "segmenter_latency": {
        "metric": "INT8 Segmentation Median CPU Latency",
        "value": "35.99 ms",
        "numeric_value": 35.99,
        "unit": " ms",
        "p95": "48.72 ms",
        "measured_2026_11_26_median_ms": "44.98 ms",
        "measured_2026_11_26_p95_ms": "50.61 ms",
        "hardware": "Intel Core i5-13420H CPU (ONNX Runtime CPUExecutionProvider)",
        "caveat": "Forward-pass inference only on CPU; 35.99 ms in benchmark_onnx_opt.py, 44.98 ms on 2026-11-26 during evaluate_static_int8_quantization.py.",
        "reproduction": ".venv\\Scripts\\python.exe ml/benchmark_onnx_opt.py",
    },
    "pipeline_latency": {
        "metric": "End-to-End Pipeline Median Latency (CPU)",
        "value": "4.49 s",
        "numeric_value": 4.49,
        "unit": " s",
        "p95": "4.69 s",
        "n": 10,
        "dataset_split": "10 real OPG radiographs (CPU-only)",
        "caveat": "Covers image preprocessing, pathology detection, FDI numbering, and overlay rendering on CPU.",
        "reproduction": ".venv\\Scripts\\python.exe ml/benchmark_task8_pipeline_latency.py",
    },
    "case_timings": {
        "machine": "13th Gen Intel Core i5-13420H (CPU-only ONNX + CPU Ollama qwen2.5:3b)",
        "measured_date": "2026-11-24",
        "source": "docs/RESULTS.md §5B (scratch/task_g2_timings.json)",
        "representative_case": "sample_opg_1.png (CASE-F0E8C0F8, 6 findings)",
        "upload_ms": 454.61,
        "analysis_ms": 2190.08,
        "segmenter_forward_ms": 35.99,
        "narrative_ms": 27523.99,
        "pdf_ms": 979.47,
        "total_ms": 31148.15,
        "all_samples": [
            {"filename": "sample_opg_1.png", "study_id": "CASE-F0E8C0F8", "findings_count": 6, "upload_ms": 454.61, "analysis_ms": 2190.08, "narrative_ms": 27523.99, "pdf_ms": 979.47, "total_ms": 31148.15},
            {"filename": "sample_opg_2.png", "study_id": "CASE-6517D197", "findings_count": 9, "upload_ms": 555.53, "analysis_ms": 3679.56, "narrative_ms": 39094.88, "pdf_ms": 1182.00, "total_ms": 44511.98},
            {"filename": "sample_opg_3.png", "study_id": "CASE-0E30302A", "findings_count": 7, "upload_ms": 660.53, "analysis_ms": 2978.62, "narrative_ms": 33830.19, "pdf_ms": 1293.84, "total_ms": 38763.18},
        ],
    },
    "narrative_synthesis": {
        "metric": "Narrative Checker First-Attempt Pass (CPU)",
        "value": "86.0%",
        "numeric_value": 86.0,
        "unit": "%",
        "first_attempt_count": "43 / 50",
        "exact_count": 43,
        "wilson_ci_95": "73.81% – 93.05%",
        "wilson_ci_low": 73.81,
        "wilson_ci_high": 93.05,
        "ci_note": "95% Wilson score CI on 43 / 50 scenarios (z = 1.96).",
        "completeness_rate": "100.0%",
        "undetected_hallucinations": "0 (0.0%)",
        "fallback_count": "7 / 50 (14.0%)",
        "median_latency_cpu": "25.95 s",
        "median_latency_gpu": "3.16 s",
        "n": 50,
        "dataset_split": "50 clinical test scenarios (Ollama qwen2.5:3b, CPU)",
        "caveat": "7/50 triggered safe deterministic fallback due to omissions; 0 undetected hallucinations caught by rule checker; every claim needs the dentist.",
        "reproduction": ".venv\\Scripts\\python.exe ml/eval_task4_ollama_50_scenarios.py",
    },
    "limits": [
        "Bone loss is not automatically detected; DENTEX contains no CEJ or alveolar crestal bone annotations.",
        "Root canal is a rule-based suspected-failure flag only; optional RCT detector is not in the default flow and its accuracy is not measured.",
        "Trained on DENTEX panoramic radiographs only; variations in clinic sensors or pediatric dentition are untested.",
        "Periapical lesion mask sensitivity is low (0.1402 Mask mAP50, n=32 val instances); caries is 0.3189 (n=427). Chairside confirmation required.",
        "Accuracy is measured on the DENTEX splits, not on prospective clinic data; validation split used to select best epoch.",
        "Narrative is drafted by a 3B local language model (qwen2.5:3b) with a rule-based checker; every claim needs the dentist.",
        "Local SQLite database (data/dentrace.db) is not encrypted by default.",
        "Academic prototype, not a certified medical device (FDA, CE, or EU MDR).",
    ],
}


def build_capability_matrix(results_data: dict) -> dict:
    manifest_path = ROOT / "config" / "model_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_id = {m["model_id"]: m for m in manifest.get("models", [])}

    seg = by_id.get("dentex-yolov8n-seg-static-qdq-int8", {})
    seg_classes = set(seg.get("supported_classes", []))
    per_cls = results_data["pathology_segmentation"]["per_class_mask_map50"]
    per_n = results_data["pathology_segmentation"]["per_class_instances"]

    fdi = by_id.get("dentex-fdi-yolov8s", {})
    has_fdi = len(fdi.get("supported_classes", [])) == 32
    fdi_res = results_data["fdi_numbering"]

    boneloss = by_id.get("boneloss-pan769-baseline", {})
    boneloss_blocked = "BLOCKED" in boneloss.get("redistribution_rationale", "")
    rct_mod = by_id.get("nsitnov-8024-seg", {})
    llm_mod = by_id.get("ollama-qwen25-3b", {})
    narr_res = results_data["narrative_synthesis"]

    iopa_reason = "Not supported: active models are calibrated strictly on Panoramic OPG geometry."
    bw_reason = "Not supported: no bitewing dataset annotations or checkpoints in manifest."

    rows = [
        {
            "key": "caries",
            "label": "Caries",
            "opg": {
                "state": "filled" if "caries" in seg_classes else "empty",
                "metric": f"Mask mAP50 {per_cls['caries']} (n={per_n['caries']} val)",
                "source": f"{seg.get('model_id')} + results.json",
            },
            "iopa": {"state": "empty", "metric": iopa_reason, "source": "Modality gate"},
            "bitewing": {"state": "empty", "metric": bw_reason, "source": "Modality gate"},
        },
        {
            "key": "deep_caries",
            "label": "Deep caries",
            "opg": {
                "state": "filled" if "deep_caries" in seg_classes else "empty",
                "metric": f"Mask mAP50 {per_cls['deep_caries']} (n={per_n['deep_caries']} val)",
                "source": f"{seg.get('model_id')} + results.json",
            },
            "iopa": {"state": "empty", "metric": iopa_reason, "source": "Modality gate"},
            "bitewing": {"state": "empty", "metric": bw_reason, "source": "Modality gate"},
        },
        {
            "key": "periapical_lesion",
            "label": "Periapical lesion",
            "opg": {
                "state": "filled" if "periapical_lesion" in seg_classes else "empty",
                "metric": f"Mask mAP50 {per_cls['periapical_lesion']} (n={per_n['periapical_lesion']} val; low recall)",
                "source": f"{seg.get('model_id')} + results.json",
            },
            "iopa": {"state": "empty", "metric": iopa_reason, "source": "Modality gate"},
            "bitewing": {"state": "empty", "metric": bw_reason, "source": "Modality gate"},
        },
        {
            "key": "impacted_tooth",
            "label": "Impacted tooth",
            "opg": {
                "state": "filled" if "impacted_tooth" in seg_classes else "empty",
                "metric": f"Mask mAP50 {per_cls['impacted_tooth']} (n={per_n['impacted_tooth']} val)",
                "source": f"{seg.get('model_id')} + results.json",
            },
            "iopa": {"state": "empty", "metric": iopa_reason, "source": "Modality gate"},
            "bitewing": {"state": "empty", "metric": bw_reason, "source": "Modality gate"},
        },
        {
            "key": "tooth_numbering",
            "label": "Tooth numbering (FDI 11–48)",
            "opg": {
                "state": "filled" if has_fdi else "empty",
                "metric": f"Exact FDI {fdi_res['value']} (CI {fdi_res['wilson_ci_95']}, n={fdi_res['n']})",
                "source": f"{fdi.get('model_id')} + results.json",
            },
            "iopa": {"state": "empty", "metric": iopa_reason, "source": "Modality gate"},
            "bitewing": {"state": "empty", "metric": bw_reason, "source": "Modality gate"},
        },
        {
            "key": "root_canal",
            "label": "Root canal (rule-based flag)",
            "opg": {
                "state": "half",
                "metric": f"Rule-based suspected-failure flag only; optional {rct_mod.get('model_id')} (+4.9s) unmeasured",
                "source": "docs/RESULTS.md §10 + model_manifest.json",
            },
            "iopa": {"state": "empty", "metric": iopa_reason, "source": "Modality gate"},
            "bitewing": {"state": "empty", "metric": bw_reason, "source": "Modality gate"},
        },
        {
            "key": "alveolar_bone_loss",
            "label": "Alveolar bone loss",
            "opg": {
                "state": "half" if boneloss_blocked else "empty",
                "metric": "Not auto-detected (boneloss baseline blocked); clinician-entered probing_depth_mm >= 4.0 only",
                "source": "boneloss-pan769-baseline (BLOCKED) + RESULTS.md §11",
            },
            "iopa": {"state": "empty", "metric": iopa_reason, "source": "Modality gate"},
            "bitewing": {"state": "empty", "metric": bw_reason, "source": "Modality gate"},
        },
        {
            "key": "claim_pack",
            "label": "Claim pack & narrative",
            "opg": {
                "state": "half",
                "metric": f"Rule-checked ({narr_res['value']}, CI {narr_res['wilson_ci_95']}, n={narr_res['n']}); requires dentist confirmation",
                "source": f"{llm_mod.get('model_id')} + results.json",
            },
            "iopa": {"state": "empty", "metric": iopa_reason, "source": "Modality gate"},
            "bitewing": {"state": "empty", "metric": bw_reason, "source": "Modality gate"},
        },
    ]

    return {
        "generated_from": ["config/model_manifest.json", "frontend/src/data/results.json"],
        "rows": rows,
    }


def main():
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(DATA, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {OUTPUT_JSON} ({OUTPUT_JSON.stat().st_size} bytes)")

    matrix_out = OUTPUT_JSON.parent / "capability_matrix.json"
    matrix = build_capability_matrix(DATA)
    matrix_out.write_text(json.dumps(matrix, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {matrix_out} ({matrix_out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
