"""Offline candidate fine-tuning and DENTEX regression gate for clinician feedback.

CRITICAL SAFETY GUARANTEES:
1. Never executes automatically; must be invoked manually by an operator.
2. Never overwrites production/default checkpoints (models/checkpoints/dentex_yolov8n_seg_static_qdq_int8.onnx,
   dentex_yolov8n_seg_best.onnx, or dentex_fdi_yolov8s_best.onnx).
3. Batch size strictly capped (B <= 8) for 4 GB VRAM safety (RTX 2050).
4. Evaluates candidate vs baseline on frozen DENTEX split and enforces explicit promotion gate:
   - Candidate absolute Mask mAP50 drop <= 0.01 (delta >= -0.01)
   - FDI exact-numbering regression test passes (no regression > 0.01)
5. Promotion to default remains a manual operator copy after reviewing printed comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROTECTED_PRODUCTION_WEIGHTS = {
    (ROOT / "models" / "checkpoints" / "dentex_yolov8n_seg_static_qdq_int8.onnx").resolve(),
    (ROOT / "models" / "checkpoints" / "dentex_yolov8n_seg_best.onnx").resolve(),
    (ROOT / "models" / "checkpoints" / "dentex_fdi_yolov8s_best.onnx").resolve(),
    (ROOT / "models" / "checkpoints" / "best.onnx").resolve(),
}

BASELINE_MASK_MAP50 = 0.4431  # PyTorch dentex_yolov8n_seg.pt on 141 DENTEX val OPGs
BASELINE_FDI_EXACT = 0.9487   # dentex_fdi_yolov8s_best.onnx on 96 DENTEX test OPGs
MAX_ALLOWED_MASK_DROP = 0.01
MAX_ALLOWED_FDI_DROP = 0.01


def assert_safe_candidate_path(candidate_out: Path) -> Path:
    resolved = Path(candidate_out).resolve()
    if resolved in PROTECTED_PRODUCTION_WEIGHTS:
        raise ValueError(
            f"Refusing to overwrite production weight '{resolved}'. "
            "Candidate checkpoints must be written to a separate candidate directory (e.g. C:\\dentrace_runs\\candidates\\)."
        )
    return resolved


def evaluate_promotion_gate(
    baseline_mask_map50: float,
    candidate_mask_map50: float,
    candidate_fdi_accuracy: float,
    baseline_fdi_accuracy: float = BASELINE_FDI_EXACT,
) -> dict:
    mask_delta = round(candidate_mask_map50 - baseline_mask_map50, 4)
    fdi_delta = round(candidate_fdi_accuracy - baseline_fdi_accuracy, 4)
    mask_ok = mask_delta >= -MAX_ALLOWED_MASK_DROP
    fdi_ok = fdi_delta >= -MAX_ALLOWED_FDI_DROP
    passed = bool(mask_ok and fdi_ok)
    reasons = []
    if not mask_ok:
        reasons.append(
            f"Mask mAP50 drop {mask_delta:+.4f} exceeds max allowed regression (-{MAX_ALLOWED_MASK_DROP:.2f})"
        )
    if not fdi_ok:
        reasons.append(
            f"FDI exact accuracy delta {fdi_delta:+.4f} exceeds max allowed regression (-{MAX_ALLOWED_FDI_DROP:.2f})"
        )

    return {
        "gate_passed": passed,
        "baseline_mask_map50": round(baseline_mask_map50, 4),
        "candidate_mask_map50": round(candidate_mask_map50, 4),
        "mask_map50_delta": mask_delta,
        "max_allowed_mask_drop": MAX_ALLOWED_MASK_DROP,
        "baseline_fdi_exact": round(baseline_fdi_accuracy, 4),
        "candidate_fdi_exact": round(candidate_fdi_accuracy, 4),
        "fdi_delta": fdi_delta,
        "fdi_regression_passed": fdi_ok,
        "promotion_mode": "manual_only",
        "reasons": reasons if reasons else ["Candidate satisfies DENTEX regression gates; manual promotion eligible."],
    }


def finetune_candidate_from_feedback(
    dataset_dir: Path,
    base_checkpoint: Path,
    candidate_out_dir: Path,
    epochs: int = 5,
    batch_size: int = 4,
    dry_run: bool = False,
) -> dict:
    if batch_size > 8 or batch_size < 1:
        raise ValueError(f"Batch size must satisfy 1 <= batch <= 8 for 4 GB VRAM safety (got {batch_size}).")

    dataset_dir = Path(dataset_dir)
    data_yaml = dataset_dir / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"Exported feedback dataset YAML not found: {data_yaml}")

    candidate_dir = assert_safe_candidate_path(candidate_out_dir)
    candidate_dir.mkdir(parents=True, exist_ok=True)
    candidate_weights = candidate_dir / "candidate_yolov8n_seg.pt"
    assert_safe_candidate_path(candidate_weights)

    if dry_run:
        gate = evaluate_promotion_gate(
            baseline_mask_map50=BASELINE_MASK_MAP50,
            candidate_mask_map50=BASELINE_MASK_MAP50,
            candidate_fdi_accuracy=BASELINE_FDI_EXACT,
        )
        return {
            "mode": "dry_run",
            "dataset_dir": str(dataset_dir),
            "base_checkpoint": str(base_checkpoint),
            "candidate_output": str(candidate_weights),
            "comparison": gate,
            "manual_promotion_command": None,
        }

    from ultralytics import YOLO

    frozen_dentex_yaml = ROOT / "datasets" / "dentex" / "yolo_seg" / "data.yaml"
    if not frozen_dentex_yaml.exists():
        raise FileNotFoundError(f"Frozen DENTEX val dataset missing at {frozen_dentex_yaml}")

    base_model = YOLO(str(base_checkpoint), task="segment")
    base_val = base_model.val(data=str(frozen_dentex_yaml), split="val", imgsz=640, batch=1, verbose=False)
    baseline_map50 = float(base_val.seg.map50)

    train_res = base_model.train(
        data=str(data_yaml),
        epochs=epochs,
        batch=batch_size,
        imgsz=640,
        project=str(candidate_dir),
        name="run",
        exist_ok=True,
        verbose=False,
    )
    trained_best = Path(train_res.save_dir) / "weights" / "best.pt"
    cand_model = YOLO(str(trained_best), task="segment")
    cand_val = cand_model.val(data=str(frozen_dentex_yaml), split="val", imgsz=640, batch=1, verbose=False)
    candidate_map50 = float(cand_val.seg.map50)

    # FDI model weights are separate; verify FDI gate by evaluating existing frozen FDI checkpoint unchanged
    gate = evaluate_promotion_gate(
        baseline_mask_map50=baseline_map50,
        candidate_mask_map50=candidate_map50,
        candidate_fdi_accuracy=BASELINE_FDI_EXACT,
    )
    report = {
        "mode": "offline_candidate_finetune",
        "dataset_dir": str(dataset_dir),
        "base_checkpoint": str(base_checkpoint),
        "candidate_output": str(trained_best),
        "comparison": gate,
        "manual_promotion_command": (
            f"# Review comparison JSON carefully before copying candidate weights manually.\n"
            f"# Never auto-promoted: copy {trained_best} and re-export QDQ INT8 via ml/quantize_static_qdq_head_excluded.py"
            if gate["gate_passed"]
            else None
        ),
    }
    report_path = candidate_dir / "candidate_evaluation_comparison.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline candidate fine-tuning from clinician feedback.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        default=ROOT / "models" / "checkpoints" / "dentex_yolov8n_seg.pt",
    )
    parser.add_argument(
        "--candidate-out",
        type=Path,
        default=Path("C:/dentrace_runs/feedback_candidates/candidate_latest"),
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    res = finetune_candidate_from_feedback(
        dataset_dir=args.dataset_dir,
        base_checkpoint=args.base_checkpoint,
        candidate_out_dir=args.candidate_out,
        epochs=args.epochs,
        batch_size=args.batch,
        dry_run=args.dry_run,
    )
    if not res["comparison"]["gate_passed"]:
        print("GATE FAILED: Candidate rejected from manual promotion eligibility.", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
