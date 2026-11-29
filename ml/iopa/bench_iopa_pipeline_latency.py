"""Measure full IOPA pipeline latency on 10 test images (CPU only) with per-stage medians:
upload -> pose -> segmentation -> crops -> classifier -> overlay -> PDF.
Saves timestamp and SHA-256 of every loaded ONNX model file.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.ml.iopa_engine import check_iopa_models_available, iopa_engine
from backend.schemas.evidence import ClinicianReviewRequest, ReviewDecision
from backend.services.clinical_service import clinical_service
from backend.services.study_service import study_service


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def main() -> None:
    assert not iopa_engine.is_loaded, "IOPA engine must be lazy-loaded"
    avail = check_iopa_models_available()
    assert avail["available"] is True

    ckpt_dir = Path(r"D:\mini\models\checkpoints")
    loaded_models = {
        "pose": {
            "file": "models/checkpoints/denpar_yolov8n_pose_960_fp32.onnx",
            "sha256": sha256_file(ckpt_dir / "denpar_yolov8n_pose_960_fp32.onnx"),
        },
        "segmentation": {
            "file": "models/checkpoints/rct_pearl_yolov8n_seg_640_fp32.onnx",
            "sha256": sha256_file(ckpt_dir / "rct_pearl_yolov8n_seg_640_fp32.onnx"),
        },
        "classifier": {
            "file": "models/checkpoints/rct_filling_quality_resnet18_fp32.onnx",
            "sha256": sha256_file(ckpt_dir / "rct_filling_quality_resnet18_fp32.onnx"),
        },
    }

    # Pre-warm lazy load once before per-image timing? No: measure real cold-or-warm; let's load once first?
    # Wait: study_service.analyze_study loads lazily on image 1; let's measure per-stage on all 10 images cleanly.
    iopa_engine._ensure_loaded()

    denpar_test = sorted(Path(r"C:\dentrace_runs\datasets\denpar_pose\images\test").glob("*.jpg"))[:5]
    rct_test = sorted(Path(r"C:\dentrace_runs\datasets\rct_pearl_seg\images\test").glob("*.jpg"))[:5]
    imgs = denpar_test + rct_test
    assert len(imgs) == 10

    samples = []
    for p in imgs:
        raw_bytes = p.read_bytes()
        t_all0 = time.perf_counter()

        # 1. Upload
        t0 = time.perf_counter()
        study = study_service.create_study(
            raw_bytes=raw_bytes,
            original_filename=p.name,
            patient_anonymous_id=f"BENCH-{p.stem}",
            modality="intraoral_periapical",
        )
        upload_ms = (time.perf_counter() - t0) * 1000.0

        # 2-5. Per-stage inference (pose, seg, crops, classifier)
        img_bgr = cv2.imread(str(p))
        tp0 = time.perf_counter()
        pose_teeth = iopa_engine._run_pose(img_bgr, conf_thresh=0.25)
        pose_ms = (time.perf_counter() - tp0) * 1000.0

        ts0 = time.perf_counter()
        treated_teeth, root_fillings = iopa_engine._run_seg(img_bgr, conf_thresh=0.25)
        seg_ms = (time.perf_counter() - ts0) * 1000.0

        # Crops + classifier timing separately
        from backend.ml.iopa_engine import _crop_context_patch
        tc0 = time.perf_counter()
        patches = []
        for rf in root_fillings:
            parent_poly, parent_bbox = [], rf["bbox"]
            best_ov = 0
            for tt in treated_teeth:
                ov = int(np.sum((rf["mask"] > 0) & (tt["mask"] > 0)))
                if ov > best_ov:
                    best_ov = ov
                    parent_poly, parent_bbox = tt["polygon"], tt["bbox"]
            patches.append(_crop_context_patch(img_bgr, parent_poly, parent_bbox, rf["polygon"], size=224))
        crops_ms = (time.perf_counter() - tc0) * 1000.0

        tcl0 = time.perf_counter()
        if patches:
            in_name = iopa_engine._fill_sess.get_inputs()[0].name
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
            for patch in patches:
                rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
                x = np.expand_dims((rgb - mean) / std, axis=0)
                _ = iopa_engine._fill_sess.run(None, {in_name: x})[0][0]
        classifier_ms = (time.perf_counter() - tcl0) * 1000.0

        # 6. Full study_service.analyze_study (includes overlay/DB persistence)
        ta0 = time.perf_counter()
        anal = study_service.analyze_study(study_id=study.study_id, model_id="iopa-periapical-screener", conf_threshold=0.25)
        overlay_and_persist_ms = max(0.0, (time.perf_counter() - ta0) * 1000.0 - (pose_ms + seg_ms + crops_ms + classifier_ms))

        if anal.findings:
            clinical_service.record_clinician_review(
                study.study_id,
                anal.findings[0].finding_id,
                ClinicianReviewRequest(
                    reviewer_name="Dr. Bench",
                    license_number="LIC-BENCH",
                    decision=ReviewDecision.MODIFIED,
                    confirmed_fdi=46,
                ),
            )

        # 7. PDF export
        tpdf0 = time.perf_counter()
        pdf_bytes = clinical_service.export_claim_pack_pdf(study.study_id)
        pdf_ms = (time.perf_counter() - tpdf0) * 1000.0

        analysis_total_ms = pose_ms + seg_ms + crops_ms + classifier_ms + overlay_and_persist_ms
        total_ms = upload_ms + analysis_total_ms + pdf_ms

        samples.append({
            "image": p.name,
            "findings_count": anal.findings_count,
            "upload_ms": round(upload_ms, 2),
            "pose_ms": round(pose_ms, 2),
            "seg_ms": round(seg_ms, 2),
            "crops_ms": round(crops_ms, 2),
            "classifier_ms": round(classifier_ms, 2),
            "overlay_ms": round(overlay_and_persist_ms, 2),
            "analysis_ms": round(analysis_total_ms, 2),
            "pdf_ms": round(pdf_ms, 2),
            "total_ms": round(total_ms, 2),
            "pdf_bytes": len(pdf_bytes),
        })
        study_service.delete_study(study.study_id, hard_delete=True)

    def med_p95(key: str) -> tuple[float, float]:
        arr = np.array([s[key] for s in samples], dtype=np.float64)
        return round(float(np.median(arr)), 2), round(float(np.percentile(arr, 95)), 2)

    stages = ["upload_ms", "pose_ms", "seg_ms", "crops_ms", "classifier_ms", "overlay_ms", "analysis_ms", "pdf_ms", "total_ms"]
    stage_summary = {k: {"median_ms": med_p95(k)[0], "p95_ms": med_p95(k)[1]} for k in stages}

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n": len(samples),
        "provider": "CPUExecutionProvider",
        "loaded_models": loaded_models,
        "stage_summary": stage_summary,
        "analysis_median_ms": stage_summary["analysis_ms"]["median_ms"],
        "analysis_p95_ms": stage_summary["analysis_ms"]["p95_ms"],
        "full_pipeline_median_ms": stage_summary["total_ms"]["median_ms"],
        "full_pipeline_p95_ms": stage_summary["total_ms"]["p95_ms"],
        "samples": samples,
    }
    out_p = Path(r"C:\dentrace_runs\iopa_pipeline_latency_10imgs.json")
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
