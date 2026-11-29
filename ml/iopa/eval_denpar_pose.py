"""
Phase A — Step 2 Evaluation: Evaluate trained YOLOv8-pose model on DenPAR val (to tune
box conf & keypoint abstention threshold) and ONCE on the held-out test split (150 imgs).

Computes:
  - Landmark error in pixels and % of tooth length (mean, median, p90)
  - Val-tuned keypoint abstention threshold sweep & resulting test abstention rate
  - Radiographic Bone Loss (RBL %) MAE (per valid side & per tooth max side)
  - Stage-band agreement (<15%, 15-33%, >33%) accuracy, macro-F1, 3x3 confusion matrix
  - 15 test overlays (GT vs prediction) in C:\\temp_iopa\\denpar_test_overlays\\
  - 10 worst test cases in C:\\temp_iopa\\denpar_worst\\ for failure analysis
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("YOLO_CONFIG_DIR", "C:/dentrace_runs/ultralytics_cfg")

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

KPT_NAMES = ["cej_left", "cej_right", "crest_left", "crest_right", "apex"]


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0][None, :], boxes_b[:, 1][None, :], boxes_b[:, 2][None, :], boxes_b[:, 3][None, :]
    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = np.maximum(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = np.maximum(0.0, (bx2 - bx1) * (by2 - by1))
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def stage_band(pct: float) -> int:
    if pct < 15.0:
        return 0  # <15%
    if pct <= 33.0:
        return 1  # 15-33%
    return 2      # >33%


def compute_rbl_from_pts(cej: np.ndarray, crest: np.ndarray, apex: np.ndarray, clamp_coronal: bool = True) -> float | None:
    d_apex = float(np.hypot(cej[0] - apex[0], cej[1] - apex[1]))
    if d_apex <= 5.0:
        return None
    if clamp_coronal:
        v_ap = apex[:2] - cej[:2]
        v_cr = crest[:2] - cej[:2]
        proj = float(np.dot(v_cr, v_ap) / d_apex)
        if proj <= 0.0:
            return 0.0
    d_crest = float(np.hypot(cej[0] - crest[0], cej[1] - crest[1]))
    return min(100.0, (d_crest / d_apex) * 100.0) if clamp_coronal else (d_crest / d_apex) * 100.0


def run_inference(model: YOLO, records: list[dict[str, Any]], imgsz: int, conf: float = 0.25) -> list[dict[str, Any]]:
    preds_all = []
    for rec in records:
        res = model.predict(source=rec["image_path"], imgsz=imgsz, conf=conf, iou=0.55, verbose=False, device=0)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            p_boxes = res.boxes.xyxy.cpu().numpy()
            p_scores = res.boxes.conf.cpu().numpy()
            p_kpts = res.keypoints.data.cpu().numpy()  # (M, 5, 3) -> x, y, conf
        else:
            p_boxes = np.zeros((0, 4), dtype=np.float64)
            p_scores = np.zeros((0,), dtype=np.float64)
            p_kpts = np.zeros((0, 5, 3), dtype=np.float64)
        preds_all.append({"rec": rec, "boxes": p_boxes, "scores": p_scores, "kpts": p_kpts})
    return preds_all


def evaluate_predictions(preds_all: list[dict[str, Any]], kpt_conf_thresh: float = 0.0, box_conf_thresh: float = 0.25) -> dict[str, Any]:
    kpt_err_px: list[float] = []
    kpt_err_pct_tl: list[float] = []
    kpt_err_by_type: dict[str, list[float]] = {k: [] for k in KPT_NAMES}

    gt_sides_total = 0
    matched_gt_sides_total = 0
    eval_sides_n = 0
    abstained_sides_n = 0

    side_gt_vals: list[float] = []
    side_pred_vals: list[float] = []
    side_pred_raw_vals: list[float] = []

    tooth_gt_vals: list[float] = []
    tooth_pred_vals: list[float] = []

    n_gt_teeth = 0
    n_matched_teeth = 0
    per_image_errors: list[dict[str, Any]] = []

    for item in preds_all:
        rec = item["rec"]
        gt_teeth = rec["teeth"]
        n_gt_teeth += len(gt_teeth)

        keep = item["scores"] >= box_conf_thresh
        p_boxes = item["boxes"][keep]
        p_scores = item["scores"][keep]
        p_kpts = item["kpts"][keep]

        gt_boxes = np.array([t["bbox"] for t in gt_teeth], dtype=np.float64) if gt_teeth else np.zeros((0, 4))
        ious = box_iou_matrix(gt_boxes, p_boxes)

        matched_pairs: list[tuple[int, int]] = []
        if ious.size > 0:
            row_ind, col_ind = linear_sum_assignment(-ious)
            for r, c in zip(row_ind, col_ind):
                if ious[r, c] >= 0.30:
                    matched_pairs.append((int(r), int(c)))
        n_matched_teeth += len(matched_pairs)

        gt_to_pred = dict(matched_pairs)
        img_side_abs_errs = []

        for gi, gt_t in enumerate(gt_teeth):
            # Count valid non-coronal GT sides (<= 100%, proj >= 0) across all GT teeth
            valid_gt_sides_for_tooth = []
            for sk, ci, cri in [("left", 0, 2), ("right", 1, 3)]:
                if sk in gt_t["rbl_sides"] and gt_t["rbl_sides"][sk]["proj_pct"] >= 0 and gt_t["rbl_sides"][sk]["pct"] <= 100.0:
                    valid_gt_sides_for_tooth.append((sk, ci, cri, gt_t["rbl_sides"][sk]["pct"]))
            gt_sides_total += len(valid_gt_sides_for_tooth)

            if gi not in gt_to_pred:
                abstained_sides_n += len(valid_gt_sides_for_tooth)
                continue

            matched_gt_sides_total += len(valid_gt_sides_for_tooth)
            pi = gt_to_pred[gi]
            pk = p_kpts[pi]  # (5, 3)

            # Tooth length if GT apex & >=1 CEJ exist
            gt_ap = gt_t.get("apex")
            gt_cejs = [gt_t.get("cej_left"), gt_t.get("cej_right")]
            gt_cejs = [p for p in gt_cejs if p is not None]
            tooth_len = None
            if gt_ap is not None and gt_cejs:
                tooth_len = max(float(np.hypot(c[0] - gt_ap[0], c[1] - gt_ap[1])) for c in gt_cejs)
                if tooth_len < 10.0:
                    tooth_len = None

            # Landmark errors across visible GT keypoints
            for ki, kn in enumerate(KPT_NAMES):
                gt_pt = gt_t.get(kn)
                if gt_pt is None:
                    continue
                err = float(np.hypot(pk[ki, 0] - gt_pt[0], pk[ki, 1] - gt_pt[1]))
                kpt_err_px.append(err)
                kpt_err_by_type[kn].append(err)
                if tooth_len is not None:
                    kpt_err_pct_tl.append((err / tooth_len) * 100.0)

            # Evaluate RBL predictions per valid GT side (checking confidence abstention)
            tooth_gt_list = []
            tooth_pred_list = []
            for sk, ci, cri, gt_rbl in valid_gt_sides_for_tooth:
                min_kpt_conf = float(min(pk[ci, 2], pk[cri, 2], pk[4, 2]))
                if min_kpt_conf < kpt_conf_thresh:
                    abstained_sides_n += 1
                    continue
                pred_rbl = compute_rbl_from_pts(pk[ci, :2], pk[cri, :2], pk[4, :2], clamp_coronal=True)
                pred_rbl_raw = compute_rbl_from_pts(pk[ci, :2], pk[cri, :2], pk[4, :2], clamp_coronal=False)
                if pred_rbl is None or pred_rbl_raw is None:
                    abstained_sides_n += 1
                    continue
                eval_sides_n += 1
                side_gt_vals.append(gt_rbl)
                side_pred_vals.append(pred_rbl)
                side_pred_raw_vals.append(pred_rbl_raw)
                tooth_gt_list.append(gt_rbl)
                tooth_pred_list.append(pred_rbl)
                img_side_abs_errs.append(abs(pred_rbl - gt_rbl))

            if tooth_gt_list:
                tooth_gt_vals.append(max(tooth_gt_list))
                tooth_pred_vals.append(max(tooth_pred_list))

        per_image_errors.append({
            "id": rec["id"],
            "image_path": rec["image_path"],
            "n_gt_teeth": len(gt_teeth),
            "n_matched_teeth": len(matched_pairs),
            "n_eval_sides": len(img_side_abs_errs),
            "mean_abs_err": float(np.mean(img_side_abs_errs)) if img_side_abs_errs else 999.0,
            "max_abs_err": float(np.max(img_side_abs_errs)) if img_side_abs_errs else 999.0,
            "gt_teeth": gt_teeth,
            "pred_boxes": p_boxes,
            "pred_scores": p_scores,
            "pred_kpts": p_kpts,
            "matched_pairs": matched_pairs,
        })

    def stats(arr: list[float]) -> dict[str, float]:
        if not arr:
            return {"n": 0, "mean": 0.0, "median": 0.0, "p90": 0.0}
        a = np.asarray(arr, dtype=np.float64)
        return {"n": int(len(a)), "mean": round(float(np.mean(a)), 3), "median": round(float(np.median(a)), 3), "p90": round(float(np.percentile(a, 90)), 3)}

    # Confusion matrix & stage-band accuracy (0:<15%, 1:15-33%, 2:>33%)
    def stage_metrics(gts: list[float], preds: list[float]) -> dict[str, Any]:
        cm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        for g, p in zip(gts, preds):
            cm[stage_band(g)][stage_band(p)] += 1
        total = len(gts)
        correct = cm[0][0] + cm[1][1] + cm[2][2]
        f1s = []
        for c in range(3):
            tp = cm[c][c]
            fp = sum(cm[r][c] for r in range(3) if r != c)
            fn = sum(cm[c][r] for r in range(3) if r != c)
            f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            f1s.append(round(f1, 4))
        mae = float(np.mean(np.abs(np.array(gts) - np.array(preds)))) if gts else 0.0
        return {
            "n": total,
            "mae_pct": round(mae, 3),
            "stage_accuracy": round(correct / total, 4) if total > 0 else 0.0,
            "stage_macro_f1": round(float(np.mean(f1s)), 4),
            "per_band_f1": {"lt15": f1s[0], "b15_33": f1s[1], "gt33": f1s[2]},
            "confusion_matrix_lt15_15to33_gt33": cm,
        }

    abs_rate = (abstained_sides_n / gt_sides_total) if gt_sides_total > 0 else 0.0
    raw_mae = float(np.mean(np.abs(np.array(side_gt_vals) - np.array(side_pred_raw_vals)))) if side_gt_vals else 0.0

    return {
        "n_images": len(preds_all),
        "n_gt_teeth": n_gt_teeth,
        "n_matched_teeth": n_matched_teeth,
        "box_recall_at_iou030": round(n_matched_teeth / max(n_gt_teeth, 1), 4),
        "box_conf_thresh": box_conf_thresh,
        "kpt_conf_thresh": kpt_conf_thresh,
        "gt_valid_sides": gt_sides_total,
        "matched_gt_valid_sides": matched_gt_sides_total,
        "evaluable_sides": eval_sides_n,
        "abstained_sides": abstained_sides_n,
        "abstention_rate": round(abs_rate, 4),
        "landmark_error_px": stats(kpt_err_px),
        "landmark_error_pct_tooth_length": stats(kpt_err_pct_tl),
        "landmark_error_px_by_type": {k: stats(v) for k, v in kpt_err_by_type.items()},
        "side_level_rbl": stage_metrics(side_gt_vals, side_pred_vals),
        "side_level_rbl_raw_unclamped_mae_pct": round(raw_mae, 3),
        "tooth_level_worst_side_rbl": stage_metrics(tooth_gt_vals, tooth_pred_vals),
        "_per_image_details": per_image_errors,
    }


def draw_test_comparison(item: dict[str, Any], out_path: Path, box_conf_thresh: float, kpt_conf_thresh: float) -> None:
    img = cv2.imread(item["image_path"])
    if img is None:
        return
    # GT boxes (light gray) & GT landmarks (green CEJ, orange crest, magenta apex)
    for t in item["gt_teeth"]:
        x1, y1, x2, y2 = [int(round(v)) for v in t["bbox"]]
        cv2.rectangle(img, (x1, y1), (x2, y2), (170, 170, 170), 1)
        ap = t.get("apex")
        if ap:
            cv2.circle(img, (int(round(ap[0])), int(round(ap[1]))), 5, (255, 0, 220), -1)
        for sk in ["left", "right"]:
            cp = t.get(f"cej_{sk}")
            bp = t.get(f"crest_{sk}")
            if cp:
                cv2.circle(img, (int(round(cp[0])), int(round(cp[1]))), 4, (0, 220, 0), -1)
            if bp:
                cv2.circle(img, (int(round(bp[0])), int(round(bp[1]))), 4, (0, 140, 255), -1)
            if cp and bp:
                cv2.line(img, (int(round(cp[0])), int(round(cp[1]))), (int(round(bp[0])), int(round(bp[1]))), (0, 220, 0), 2)

    # Pred boxes (cyan) & Pred keypoints (yellow crosses / cyan line)
    for pi, (b, pk) in enumerate(zip(item["pred_boxes"], item["pred_kpts"])):
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 220, 0), 1)
        if pk[4, 2] >= kpt_conf_thresh:
            cv2.drawMarker(img, (int(round(pk[4, 0])), int(round(pk[4, 1]))), (0, 255, 255), cv2.MARKER_CROSS, 10, 2)
        for ci, cri in [(0, 2), (1, 3)]:
            if min(pk[ci, 2], pk[cri, 2], pk[4, 2]) >= kpt_conf_thresh:
                p1 = (int(round(pk[ci, 0])), int(round(pk[ci, 1])))
                p2 = (int(round(pk[cri, 0])), int(round(pk[cri, 1])))
                cv2.drawMarker(img, p1, (0, 255, 255), cv2.MARKER_TILTED_CROSS, 8, 2)
                cv2.drawMarker(img, p2, (255, 255, 0), cv2.MARKER_TILTED_CROSS, 8, 2)
                cv2.line(img, p1, p2, (255, 255, 0), 1)

    cv2.putText(
        img,
        f"DenPAR Test #{item['id']} matched={item['n_matched_teeth']}/{item['n_gt_teeth']} MAE={item['mean_abs_err']:.1f}%",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--val_gt", default="C:/dentrace_runs/datasets/denpar_pose/val_gt.json")
    parser.add_argument("--test_gt", default="C:/dentrace_runs/datasets/denpar_pose/test_gt.json")
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--save_overlays", action="store_true")
    args = parser.parse_args()

    model = YOLO(args.weights)
    with open(args.val_gt, "r", encoding="utf-8") as f:
        val_recs = json.load(f)
    with open(args.test_gt, "r", encoding="utf-8") as f:
        test_recs = json.load(f)

    # 1. Run inference on VAL first and tune keypoint confidence abstention threshold STRICTLY on VAL
    val_preds = run_inference(model, val_recs, args.imgsz, conf=0.20)
    val_sweep = []
    for box_c in [0.25, 0.35]:
        for kpt_c in [0.0, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75]:
            m = evaluate_predictions(val_preds, kpt_conf_thresh=kpt_c, box_conf_thresh=box_c)
            m.pop("_per_image_details", None)
            val_sweep.append(m)

    # Select threshold on VAL: maximize stage accuracy with abstention_rate <= 0.35 (and best MAE tiebreak)
    candidates = [v for v in val_sweep if v["abstention_rate"] <= 0.35 and v["evaluable_sides"] >= 100]
    if not candidates:
        candidates = val_sweep
    best_val = min(candidates, key=lambda v: (v["side_level_rbl"]["mae_pct"], -v["side_level_rbl"]["stage_accuracy"]))
    sel_box_c = best_val["box_conf_thresh"]
    sel_kpt_c = best_val["kpt_conf_thresh"]

    # Also record VAL baseline with kpt_conf=0.0 at same box_conf
    val_baseline = evaluate_predictions(val_preds, kpt_conf_thresh=0.0, box_conf_thresh=sel_box_c)
    val_baseline.pop("_per_image_details", None)

    # 2. Evaluate ONCE on held-out TEST split using val-selected thresholds AND un-abstained baseline
    test_preds = run_inference(model, test_recs, args.imgsz, conf=0.20)
    test_unabstained = evaluate_predictions(test_preds, kpt_conf_thresh=0.0, box_conf_thresh=sel_box_c)
    test_unabstained.pop("_per_image_details", None)

    test_res = evaluate_predictions(test_preds, kpt_conf_thresh=sel_kpt_c, box_conf_thresh=sel_box_c)
    per_img = test_res.pop("_per_image_details")

    if args.save_overlays:
        ov_dir = Path(r"C:\temp_iopa\denpar_test_overlays")
        worst_dir = Path(r"C:\temp_iopa\denpar_worst")
        # Sort deterministically by ID and sample 15 evenly spaced test overlays
        step = max(1, len(per_img) // 15)
        for i, item in enumerate(per_img[::step][:15], start=1):
            draw_test_comparison(item, ov_dir / f"denpar_test_{i:02d}_id{item['id']}.png", sel_box_c, sel_kpt_c)
        # Save worst 10 among images that actually have evaluated sides (plus list unmatched if any)
        worst = sorted(per_img, key=lambda x: (-x["mean_abs_err"] if x["n_eval_sides"] > 0 else 1000.0))[:10]
        for i, item in enumerate(worst, start=1):
            draw_test_comparison(item, worst_dir / f"denpar_worst_{i:02d}_id{item['id']}.png", sel_box_c, sel_kpt_c)

    out_payload = {
        "weights": args.weights,
        "imgsz": args.imgsz,
        "val_selected_thresholds": {"box_conf": sel_box_c, "kpt_conf": sel_kpt_c},
        "val_baseline_no_abstention": val_baseline,
        "val_selected_metrics": best_val,
        "val_threshold_sweep": val_sweep,
        "test_unabstained_metrics": test_unabstained,
        "test_metrics_at_val_threshold": test_res,
        "worst_10_test_cases": [
            {
                "id": x["id"],
                "n_gt_teeth": x["n_gt_teeth"],
                "n_matched_teeth": x["n_matched_teeth"],
                "n_eval_sides": x["n_eval_sides"],
                "mean_abs_err_pct": round(x["mean_abs_err"], 2),
                "max_abs_err_pct": round(x["max_abs_err"], 2),
            }
            for x in sorted(per_img, key=lambda x: (-x["mean_abs_err"] if x["n_eval_sides"] > 0 else 1000.0))[:10]
        ],
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(json.dumps({
        "weights": args.weights,
        "imgsz": args.imgsz,
        "val_selected": {"box_conf": sel_box_c, "kpt_conf": sel_kpt_c},
        "val_selected_mae": best_val["side_level_rbl"]["mae_pct"],
        "val_selected_stage_acc": best_val["side_level_rbl"]["stage_accuracy"],
        "test_at_val_thresh": {k: v for k, v in test_res.items()},
        "test_unabstained_mae": test_unabstained["side_level_rbl"]["mae_pct"],
        "test_unabstained_stage_acc": test_unabstained["side_level_rbl"]["stage_accuracy"],
    }, indent=2))


if __name__ == "__main__":
    main()
