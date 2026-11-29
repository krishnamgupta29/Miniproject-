"""Tests for clinician feedback ledger, anonymized export, and offline candidate gate."""

import json
import sqlite3
import uuid
from pathlib import Path
from PIL import Image
import pytest

from backend.config import settings
from backend.database.connection import get_db
from backend.database.migrations import run_migrations
from backend.schemas.clinician import ReviewDecision
from backend.schemas.evidence import ClinicianReviewRequest
from backend.schemas.finding import PathologyClass
from backend.services.clinical_service import clinical_service
from ml.export_feedback_dataset import export_feedback_dataset
from ml.finetune_from_feedback import (
    assert_safe_candidate_path,
    evaluate_promotion_gate,
)


def _seed_study_with_findings(tmp_path: Path, patient_name: str, policy_num: str) -> tuple[str, list[str]]:
    run_migrations()
    study_id = f"CASE-{uuid.uuid4().hex[:8].upper()}"
    finding_ids = [
        f"FND-{uuid.uuid4().hex[:6].upper()}",
        f"FND-{uuid.uuid4().hex[:6].upper()}",
        f"FND-{uuid.uuid4().hex[:6].upper()}",
    ]
    rel_img = f"test_fb_{study_id}.png"
    img_path = settings.STORAGE_DIR / rel_img
    img_path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (1200, 600), (40, 40, 40))
    im.save(img_path, format="PNG")

    from datetime import datetime
    now_iso = datetime.utcnow().isoformat()
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO studies (
                study_id, patient_anonymous_id, patient_name, policy_number,
                status, created_at, updated_at, archived
            )
            VALUES (?, ?, ?, ?, 'analyzed', ?, ?, 0);
            """,
            (study_id, "PT-SECRET-999", patient_name, policy_num, now_iso, now_iso),
        )
        conn.execute(
            """
            INSERT INTO radiographs (
                study_id, original_filename, storage_rel_path, preview_rel_path,
                file_size_bytes, sha256_hash, mime_type, width_px, height_px, aspect_ratio,
                is_dicom, metadata_sanitized, aspect_ratio_valid, resolution_valid, modality
            ) VALUES (?, ?, ?, ?, 1024, 'abc', 'image/png', 1200, 600, 2.0, 0, 1, 1, 1, 'panoramic_opg');
            """,
            (study_id, f"{patient_name}_panoramic.png", rel_img, rel_img),
        )
        for idx, (fid, cls_name, fdi) in enumerate(
            [
                (finding_ids[0], "caries", 16),
                (finding_ids[1], "deep_caries", 47),
                (finding_ids[2], "impacted_tooth", 38),
            ]
        ):
            bbox = [100.0 + idx * 150, 120.0, 220.0 + idx * 150, 260.0]
            poly = [[bbox[0], bbox[1]], [bbox[2], bbox[1]], [bbox[2], bbox[3]], [bbox[0], bbox[3]]]
            conn.execute(
                """
                INSERT INTO findings (
                    finding_id, study_id, tooth_fdi, pathology_class, annotation_modality,
                    confidence, urgency, geometry_type, bbox_json, polygon_json, review_status
                ) VALUES (?, ?, ?, ?, 'panoramic_opg', 0.65, 'routine', 'polygon', ?, ?, 'pending');
                """,
                (fid, study_id, fdi, cls_name, json.dumps(bbox), json.dumps(poly)),
            )

    return study_id, finding_ids


def test_feedback_events_logged_and_anonymized_export(tmp_path: Path, monkeypatch):
    secret_name = "Alice Confidential Patient"
    secret_policy = "POL-SECRET-7788"
    study_id, finding_ids = _seed_study_with_findings(tmp_path, secret_name, secret_policy)

    try:
        # 1. Confirm F-0 unchanged
        clinical_service.record_clinician_review(
            study_id,
            finding_ids[0],
            ClinicianReviewRequest(
                reviewer_name="Dr. Confidential Reviewer",
                license_number="DDS-101",
                decision=ReviewDecision.CONFIRMED,
            ),
        )
        # 2. Correct F-1 FDI number 47 -> 46
        clinical_service.record_clinician_review(
            study_id,
            finding_ids[1],
            ClinicianReviewRequest(
                reviewer_name="Dr. Confidential Reviewer",
                license_number="DDS-101",
                decision=ReviewDecision.CONFIRMED,
                confirmed_fdi=46,
            ),
        )
        # 3. Dismiss F-2
        clinical_service.record_clinician_review(
            study_id,
            finding_ids[2],
            ClinicianReviewRequest(
                reviewer_name="Dr. Confidential Reviewer",
                license_number="DDS-101",
                decision=ReviewDecision.REJECTED,
            ),
        )

        # Verify rows persisted in feedback_events
        with get_db() as conn:
            rows = conn.execute(
                "SELECT * FROM feedback_events WHERE study_id = ? ORDER BY finding_id;",
                (study_id,),
            ).fetchall()
            decisions = {r["finding_id"]: r["decision"] for r in rows}
            assert decisions[finding_ids[0]] == "confirmed"
            assert decisions[finding_ids[1]] == "corrected"
            assert decisions[finding_ids[2]] == "dismissed"
            corr_row = [r for r in rows if r["finding_id"] == finding_ids[1]][0]
            assert corr_row["original_fdi"] == 47
            assert corr_row["corrected_fdi"] == 46

        # Export gate MUST refuse without explicit confirmation
        export_dir = tmp_path / "exported_yolo"
        monkeypatch.setattr("builtins.input", lambda _="": "no")
        with pytest.raises(RuntimeError, match="confirmation"):
            export_feedback_dataset(export_dir, confirmed=False)

        # Confirmed export strips ALL identifiers
        manifest = export_feedback_dataset(export_dir, confirmed=True)
        assert manifest["sample_count"] >= 1
        assert "burned" in manifest["burned_in_text_warning"].lower()

        raw_manifest = (export_dir / "manifest.json").read_text(encoding="utf-8")
        assert secret_name not in raw_manifest
        assert secret_policy not in raw_manifest
        assert "PT-SECRET-999" not in raw_manifest
        assert study_id not in raw_manifest
        assert "Dr. Confidential Reviewer" not in raw_manifest
    finally:
        with get_db() as conn:
            conn.execute("DELETE FROM studies WHERE study_id = ?;", (study_id,))
        leftover = settings.STORAGE_DIR / f"test_fb_{study_id}.png"
        if leftover.exists():
            leftover.unlink()


def test_finetune_promotion_gate_and_protection():
    # Cannot overwrite protected production weights
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        assert_safe_candidate_path(
            Path("models/checkpoints/dentex_yolov8n_seg_static_qdq_int8.onnx")
        )

    # Gate passes within 0.01 absolute drop & FDI preserved
    ok = evaluate_promotion_gate(
        baseline_mask_map50=0.4431,
        candidate_mask_map50=0.4360,
        candidate_fdi_accuracy=0.9487,
    )
    assert ok["gate_passed"] is True
    assert ok["promotion_mode"] == "manual_only"

    # Gate fails if Mask mAP50 loses > 0.01
    bad_mask = evaluate_promotion_gate(
        baseline_mask_map50=0.4431,
        candidate_mask_map50=0.4290,
        candidate_fdi_accuracy=0.9487,
    )
    assert bad_mask["gate_passed"] is False

    # Gate fails if FDI accuracy regresses > 0.01
    bad_fdi = evaluate_promotion_gate(
        baseline_mask_map50=0.4431,
        candidate_mask_map50=0.4450,
        candidate_fdi_accuracy=0.9200,
    )
    assert bad_fdi["gate_passed"] is False
