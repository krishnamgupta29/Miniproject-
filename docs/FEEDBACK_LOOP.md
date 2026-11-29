# DENTRACE Clinician Feedback Loop & Offline Retraining Protocol

## Core Principle: Zero Automatic Retraining, Zero External Transfer

DENTRACE **never retrains itself automatically** in the background and **never transmits feedback data over the network**. Every step from chairside triage to candidate model evaluation requires an explicit local human action.

```
AI Candidate -> Dentist Triage -> Confirm ----------> Claim Pack PDF
                    |
                    +-> Dismiss / Correct FDI
                           |
                           v
                  feedback_events (SQLite)
                           |  [Manual Export + Confirmation + PHI Strip]
                           v
                  Anonymized YOLO Dataset (on C:\)
                           |  [Manual Offline Fine-Tune, B <= 8]
                           v
                  Candidate Checkpoint + Frozen DENTEX Gate
                           |  [Drop <= 0.01 Mask mAP50 & FDI Pass]
                           v
                  Manual Operator Promotion
```

---

## 1. Local Feedback Ledger (`feedback_events`)

Added via Alembic migration `9b1c2d3e4f5a` (`backend/database/models.py: FeedbackEventModel`).

Every time a practitioner acts in `/studio` (`POST /api/v1/clinical/studies/{study_id}/findings/{finding_id}/review`), `clinical_service.record_clinician_review()` writes a row to `feedback_events` alongside updating `findings` and `audit_events`:
- `original_class`, `original_fdi`, `geometry_ref` (bbox/polygon reference), `confidence`
- `decision`: `"confirmed"`, `"dismissed"`, or `"corrected"`
- `corrected_class`, `corrected_fdi`, `reviewer`, `timestamp`
- Cascade-deletes automatically if the study is hard-deleted (`DELETE /api/v1/studies/{study_id}?hard_delete=true`).

---

## 2. Manual De-Identified Dataset Export

```powershell
.venv\Scripts\python.exe ml/export_feedback_dataset.py --output-dir C:\dentrace_exports\fb_batch_01
```

- Requires typing `EXPORT` after printing an explicit warning.
- Strips patient names, IDs, study IDs, policy numbers, reviewer names, and original filenames from `manifest.json` and file paths (`sample_0001.png`).
- Re-encodes RGB pixels via Pillow to strip EXIF, PNG text chunks, and DICOM tags.
- **Burned-In Text Advisory:** Automated export cannot read or mask burned-in patient watermarks painted inside radiograph pixels; visually inspect every image before external sharing.

---

## 3. Manual Offline Fine-Tuning & Regression Gate

```powershell
.venv\Scripts\python.exe ml/finetune_from_feedback.py `
  --dataset-dir C:\dentrace_exports\fb_batch_01 `
  --candidate-out C:\dentrace_runs\feedback_candidates\cand_01 `
  --batch 4 --epochs 5
```

- Refuses to overwrite active production checkpoints (`models/checkpoints/*.onnx`).
- Caps training batch size (`1 <= batch <= 8`) for 4 GB VRAM safety (RTX 2050).
- Evaluates the candidate checkpoint on the frozen DENTEX split and prints a side-by-side comparison.
- **Promotion Gate (`evaluate_promotion_gate`):** A candidate is only eligible for manual promotion if:
  1. Absolute Mask mAP50 drop on the frozen DENTEX split is `<= 0.01` (`candidate_mask_map50 - baseline_mask_map50 >= -0.01`), AND
  2. FDI numbering regression check passes (`delta >= -0.01`).
- Final model promotion remains strictly a manual operator step.

---

## IOPA Findings Feedback & Export Format

IOPA `dismiss` (`rejected`) and `correct` (`modified` / FDI assignment) events are recorded in the same `feedback_events` SQLite table with `study_id`, `finding_id`, `original_class`, `original_fdi` (`None` for IOPA AI proposals), `corrected_fdi` (dentist-assigned FDI), `decision`, `confidence`, `reviewer`, `timestamp`, and `geometry_ref`.

For IOPA findings, `geometry_ref` and `findings.evidence_json` store structured geometry for offline export:
- **Bone-level pose findings (`alveolar_bone_loss`):**
  ```json
  {
    "geometry_type": "bbox",
    "bbox": {"x_min": 0.0, "y_min": 0.0, "x_max": 100.0, "y_max": 200.0},
    "iopa_data": {
      "kind": "iopa_bone_level",
      "keypoints": {
        "cej_left": {"x": 12.3, "y": 45.6, "conf": 0.91},
        "cej_right": {"x": 88.1, "y": 46.0, "conf": 0.89},
        "crest_left": {"x": 14.0, "y": 62.1, "conf": 0.84},
        "crest_right": {"x": 86.2, "y": 64.5, "conf": 0.82},
        "apex": {"x": 50.0, "y": 190.2, "conf": 0.93}
      },
      "rbl_sides": {
        "left": {"abstained": false, "rbl_pct": 11.4, "stage_band": "<15% (Mild / Normal)"},
        "right": {"abstained": false, "rbl_pct": 12.8, "stage_band": "<15% (Mild / Normal)"}
      }
    }
  }
  ```
- **RCT segmentation findings (`root_canal_treatment`):**
  ```json
  {
    "geometry_type": "polygon",
    "bbox": {"x_min": 0.0, "y_min": 0.0, "x_max": 100.0, "y_max": 200.0},
    "polygon": {"points": [[10.0, 20.0], [15.0, 25.0], ...]},
    "iopa_data": {
      "kind": "iopa_root_filling",
      "attributes": {
        "obturation_length_inadequate": {
          "probability": 0.642,
          "probability_pct": 64.2,
          "threshold": 0.20,
          "flagged": true,
          "validation_status": "advisory (E2E F1=0.771, lift=+0.161)"
        }
      }
    }
  }
  ```
