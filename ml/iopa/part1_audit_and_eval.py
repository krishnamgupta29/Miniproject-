"""
Part 1 Comprehensive Evaluation & Audit Script for DENTRACE IOPA Phase A.
Computes only MEASURED numbers on held-out test splits (and val/train where specified).
Seed 42 everywhere. Outputs to C:\\dentrace_runs\\part1_audit_results.json.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("YOLO_CONFIG_DIR", "C:/dentrace_runs/ultralytics_cfg")

import cpuinfo
import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_denpar_pose as edp
import export_and_bench_iopa as ebi
import prepare_rct_pearl as prp

SEED = 42
OUT_JSON = Path(r"C:\dentrace_runs\part1_audit_results.json")


def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn,
    n_boot: int = 1000,
    seed: int = SEED,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    val = float(metric_fn(y_true, y_score))
    n = len(y_true)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        boots.append(float(metric_fn(yt, y_score[idx])))
    if not boots:
        return val, val, val
    return val, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def bootstrap_mae_ci(
    gt: np.ndarray,
    pred: np.ndarray,
    n_boot: int = 1000,
    seed: int = SEED,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    errs = np.abs(gt - pred)
    val = float(np.mean(errs))
    n = len(errs)
    boots = [float(np.mean(errs[rng.integers(0, n, size=n)])) for _ in range(n_boot)]
    return val, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def run_resnet_onnx(onnx_path: Path, crop_paths: list[str]) -> np.ndarray:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    probs_list = []
    for p in crop_paths:
        img = cv2.imread(p)
        if img is None:
            img = np.zeros((224, 224, 3), dtype=np.uint8)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
        x = np.expand_dims((rgb - mean) / std, axis=0)
        logits = sess.run(None, {in_name: x})[0][0]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        probs_list.append(probs)
    return np.vstack(probs_list)


def run_resnet_onnx_arrays(onnx_path: Path, crops_bgr: list[np.ndarray]) -> np.ndarray:
    if not crops_bgr:
        return np.zeros((0, 1), dtype=np.float32)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    probs_list = []
    for img in crops_bgr:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
        x = np.expand_dims((rgb - mean) / std, axis=0)
        logits = sess.run(None, {in_name: x})[0][0]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        probs_list.append(probs)
    return np.vstack(probs_list)


def eval_binary_attr(y_true: np.ndarray, y_prob: np.ndarray, th: float) -> dict[str, Any]:
    pred = (y_prob >= th).astype(int)
    tp = int(np.sum((y_true == 1) & (pred == 1)))
    fp = int(np.sum((y_true == 0) & (pred == 1)))
    fn = int(np.sum((y_true == 1) & (pred == 0)))
    tn = int(np.sum((y_true == 0) & (pred == 0)))
    total = len(y_true)
    pos = int(np.sum(y_true == 1))
    prev = pos / total if total > 0 else 0.0
    acc = (tp + tn) / total if total > 0 else 0.0
    p, r, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    all_pos_f1 = (2.0 * prev / (1.0 + prev)) if prev > 0 else 0.0
    lift = float(f1) - all_pos_f1
    roc, roc_lo, roc_hi = bootstrap_ci(y_true, y_prob, roc_auc_score)
    pr, pr_lo, pr_hi = bootstrap_ci(y_true, y_prob, average_precision_score)
    passes_gate = (lift >= 0.10) and (pr_lo > prev)
    return {
        "n": total,
        "positives": pos,
        "prevalence": round(prev, 4),
        "threshold": th,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": round(acc, 4),
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "f1": round(float(f1), 4),
        "all_positive_baseline_f1": round(all_pos_f1, 4),
        "f1_lift_over_baseline": round(lift, 4),
        "roc_auc": round(roc, 4),
        "roc_auc_ci95": [round(roc_lo, 4), round(roc_hi, 4)],
        "pr_auc": round(pr, 4),
        "pr_auc_ci95": [round(pr_lo, 4), round(pr_hi, 4)],
        "display_gate_pass": bool(passes_gate),
        "display_status": "advisory" if passes_gate else "not validated, not shown",
    }


def part1_attributes() -> dict[str, Any]:
    manifest = json.load(open(r"C:\dentrace_runs\datasets\rct_pearl_attrs\manifest.json", "r", encoding="utf-8"))
    fill_res = json.load(open(r"C:\dentrace_runs\rct_pearl_attrs\rct_filling_quality_resnet18\attr_results.json", "r", encoding="utf-8"))
    cor_res = json.load(open(r"C:\dentrace_runs\rct_pearl_attrs\rct_coronal_quality_resnet18\attr_results.json", "r", encoding="utf-8"))

    fill_test = manifest["filling_samples"]["test"]
    fill_probs = run_resnet_onnx(
        Path(r"C:\dentrace_runs\exports\rct_filling_quality_resnet18_fp32.onnx"),
        [r["crop_path"] for r in fill_test],
    )
    fill_keys = ["length_inadequate", "lateral_incorrect", "voids_present"]
    fill_ths = fill_res["val_tuned_thresholds"]
    out = {}
    for idx, k in enumerate(fill_keys):
        y = np.array([int(r[k]) for r in fill_test], dtype=int)
        out[k] = eval_binary_attr(y, fill_probs[:, idx], float(fill_ths[k]))

    cor_test = manifest["tooth_samples"]["test"]
    cor_probs = run_resnet_onnx(
        Path(r"C:\dentrace_runs\exports\rct_coronal_quality_resnet18_fp32.onnx"),
        [r["crop_path"] for r in cor_test],
    )
    y_cor = np.array([int(r["coronal_inadequate"]) for r in cor_test], dtype=int)
    out["coronal_inadequate"] = eval_binary_attr(
        y_cor, cor_probs[:, 0], float(cor_res["val_tuned_thresholds"]["coronal_inadequate"])
    )
    return out


def part1_end_to_end_attributes() -> dict[str, Any]:
    """Run real pipeline on RCT-PEARL TEST split: image -> seg model -> crops -> classifiers."""
    splits_data = json.load(open(r"D:\mini\docs\rct_pearl_splits_seed42.json", "r", encoding="utf-8"))
    test_recs = splits_data["splits"]["test"]
    fill_res = json.load(open(r"C:\dentrace_runs\rct_pearl_attrs\rct_filling_quality_resnet18\attr_results.json", "r", encoding="utf-8"))
    cor_res = json.load(open(r"C:\dentrace_runs\rct_pearl_attrs\rct_coronal_quality_resnet18\attr_results.json", "r", encoding="utf-8"))
    fill_ths = fill_res["val_tuned_thresholds"]
    cor_th = float(cor_res["val_tuned_thresholds"]["coronal_inadequate"])

    seg_model = YOLO(r"C:\dentrace_runs\rct_pearl_seg\yolov8s_seg_640\weights\best.pt")
    rct_root = Path(r"D:\mini\datasets\Dataset")
    seg_img_dir = Path(r"C:\dentrace_runs\datasets\rct_pearl_seg\images\test")

    n_gt_teeth = 0
    n_matched_teeth = 0
    n_gt_fillings = 0
    n_matched_fillings = 0

    tooth_crops: list[np.ndarray] = []
    tooth_gt_y: list[int] = []

    fill_crops: list[np.ndarray] = []
    fill_gt_y: list[list[int]] = []

    def mask_iou_mat(masks_a: list[np.ndarray], masks_b: list[np.ndarray]) -> np.ndarray:
        if not masks_a or not masks_b:
            return np.zeros((len(masks_a), len(masks_b)), dtype=np.float64)
        mat = np.zeros((len(masks_a), len(masks_b)), dtype=np.float64)
        for i, ma in enumerate(masks_a):
            for j, mb in enumerate(masks_b):
                inter = float(np.sum((ma > 0) & (mb > 0)))
                if inter == 0:
                    continue
                union = float(np.sum((ma > 0) | (mb > 0)))
                mat[i, j] = inter / max(union, 1.0)
        return mat

    for rec in test_recs:
        stem = rec["id"]
        orig_dir = {"train": "Training", "val": "Validation", "test": "Testing"}[rec["orig_split"]]
        img_p = seg_img_dir / f"{stem}.jpg"
        img_bgr = cv2.imread(str(img_p))
        h, w = img_bgr.shape[:2]
        ann = json.load(open(rct_root / orig_dir / "Annotations" / f"{stem}.json", "r", encoding="utf-8"))

        gt_teeth = ann.get("treated_teeth", [])
        gt_t_masks = []
        gt_fill_objs = []
        gt_f_masks = []
        for t in gt_teeth:
            m = np.zeros((h, w), dtype=np.uint8)
            tp = t.get("polygon", [])
            if len(tp) >= 3:
                cv2.fillPoly(m, [np.array(tp, dtype=np.int32).reshape(-1, 1, 2)], 1)
            gt_t_masks.append(m)
            for rf in t.get("fillings", []):
                fm = np.zeros((h, w), dtype=np.uint8)
                fp = rf.get("polygon", [])
                if len(fp) >= 3:
                    cv2.fillPoly(fm, [np.array(fp, dtype=np.int32).reshape(-1, 1, 2)], 1)
                gt_f_masks.append(fm)
                gt_fill_objs.append(rf)

        n_gt_teeth += len(gt_teeth)
        n_gt_fillings += len(gt_fill_objs)

        res = seg_model.predict(source=str(img_p), imgsz=640, conf=0.25, iou=0.5, verbose=False, device=0)[0]
        pred_t_polys: list[list[list[float]]] = []
        pred_t_bboxes: list[list[float]] = []
        pred_t_masks: list[np.ndarray] = []
        pred_f_polys: list[list[list[float]]] = []
        pred_f_bboxes: list[list[float]] = []
        pred_f_masks: list[np.ndarray] = []

        if res.masks is not None and res.boxes is not None:
            cls_ids = res.boxes.cls.cpu().numpy().astype(int)
            boxes_xyxy = res.boxes.xyxy.cpu().numpy()
            for m_poly, cid, bx in zip(res.masks.xy, cls_ids, boxes_xyxy):
                pts_i = m_poly.astype(np.int32).reshape(-1, 1, 2)
                if len(pts_i) < 3:
                    continue
                mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(mask, [pts_i], 1)
                poly_list = m_poly.tolist()
                bbox_list = [float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])]
                if cid == 0:
                    pred_t_polys.append(poly_list)
                    pred_t_bboxes.append(bbox_list)
                    pred_t_masks.append(mask)
                elif cid == 1:
                    pred_f_polys.append(poly_list)
                    pred_f_bboxes.append(bbox_list)
                    pred_f_masks.append(mask)

        # Match teeth by mask IoU >= 0.30
        t_iou = mask_iou_mat(gt_t_masks, pred_t_masks)
        if t_iou.size > 0:
            r_ind, c_ind = linear_sum_assignment(-t_iou)
            for r, c in zip(r_ind, c_ind):
                if t_iou[r, c] >= 0.30:
                    n_matched_teeth += 1
                    cr_lbl = (gt_teeth[r].get("labels") or {}).get("coronal_restoration", "Adequate")
                    tooth_gt_y.append(1 if cr_lbl == "Inadequate" else 0)
                    crop = prp.crop_context_patch(img_bgr, pred_t_polys[c], pred_t_bboxes[c], None, 224)
                    tooth_crops.append(crop)

        # Match fillings by mask IoU >= 0.30
        f_iou = mask_iou_mat(gt_f_masks, pred_f_masks)
        if f_iou.size > 0:
            r_ind, c_ind = linear_sum_assignment(-f_iou)
            for r, c in zip(r_ind, c_ind):
                if f_iou[r, c] >= 0.30:
                    n_matched_fillings += 1
                    fl = gt_fill_objs[r].get("labels") or {}
                    ol = fl.get("obturation_length", "Correct")
                    la = fl.get("lateral_adaptation", "Correct")
                    vo = fl.get("voids", "Absent")
                    fill_gt_y.append([
                        0 if ol == "Correct" else 1,
                        1 if la == "Incorrect" else 0,
                        1 if vo == "Present" else 0,
                    ])
                    # Find parent predicted treated_tooth with max pixel overlap
                    parent_poly: list[list[float]] = []
                    parent_bbox = pred_f_bboxes[c]
                    best_ov = 0
                    f_m = pred_f_masks[c]
                    for ti, tm in enumerate(pred_t_masks):
                        ov = int(np.sum((f_m > 0) & (tm > 0)))
                        if ov > best_ov:
                            best_ov = ov
                            parent_poly = pred_t_polys[ti]
                            parent_bbox = pred_t_bboxes[ti]
                    crop = prp.crop_context_patch(img_bgr, parent_poly, parent_bbox, pred_f_polys[c], 224)
                    fill_crops.append(crop)

    cor_probs = run_resnet_onnx_arrays(
        Path(r"C:\dentrace_runs\exports\rct_coronal_quality_resnet18_fp32.onnx"), tooth_crops
    )
    fill_probs = run_resnet_onnx_arrays(
        Path(r"C:\dentrace_runs\exports\rct_filling_quality_resnet18_fp32.onnx"), fill_crops
    )

    fill_gt_arr = np.array(fill_gt_y, dtype=int)
    fill_keys = ["length_inadequate", "lateral_incorrect", "voids_present"]
    e2e_attrs = {}
    for idx, k in enumerate(fill_keys):
        e2e_attrs[k] = eval_binary_attr(fill_gt_arr[:, idx], fill_probs[:, idx], float(fill_ths[k]))
    e2e_attrs["coronal_inadequate"] = eval_binary_attr(
        np.array(tooth_gt_y, dtype=int), cor_probs[:, 0], cor_th
    )

    return {
        "seg_model": "rct_pearl_yolov8s_seg_640",
        "gt_teeth_total": n_gt_teeth,
        "matched_teeth": n_matched_teeth,
        "unmatched_gt_teeth": n_gt_teeth - n_matched_teeth,
        "gt_fillings_total": n_gt_fillings,
        "matched_fillings": n_matched_fillings,
        "unmatched_gt_fillings": n_gt_fillings - n_matched_fillings,
        "attributes": e2e_attrs,
    }


def compute_rbl_formula(cej: np.ndarray, crest: np.ndarray, apex: np.ndarray, mode: str) -> float | None:
    v_ap = apex[:2] - cej[:2]
    v_cr = crest[:2] - cej[:2]
    d_apex = float(np.hypot(v_ap[0], v_ap[1]))
    if d_apex <= 5.0:
        return None
    if mode == "y_coord":
        dy_ap = float(apex[1] - cej[1])
        if abs(dy_ap) <= 5.0:
            return None
        dy_cr = float(crest[1] - cej[1])
        # Same sign as apex means bone loss below CEJ
        ratio = dy_cr / dy_ap
        return float(np.clip(ratio * 100.0, 0.0, 100.0))
    if mode == "euclidean":
        proj = float(np.dot(v_cr, v_ap) / d_apex)
        if proj <= 0.0:
            return 0.0
        d_crest = float(np.hypot(v_cr[0], v_cr[1]))
        return min(100.0, (d_crest / d_apex) * 100.0)
    if mode == "axis_proj":
        proj = float(np.dot(v_cr, v_ap) / d_apex)
        return float(np.clip((proj / d_apex) * 100.0, 0.0, 100.0))
    raise ValueError(mode)


def tooth_axis_angle_deg(cej_l: list[float] | None, cej_r: list[float] | None, apex: list[float] | None) -> float | None:
    if apex is None:
        return None
    cejs = [p for p in [cej_l, cej_r] if p is not None]
    if not cejs:
        return None
    cej_mid = np.mean(np.array(cejs, dtype=np.float64), axis=0)
    vx = float(apex[0] - cej_mid[0])
    vy = float(apex[1] - cej_mid[1])
    if math.hypot(vx, vy) < 5.0:
        return None
    # Angle from vertical axis (0, +/-1)
    return math.degrees(math.atan2(abs(vx), abs(vy)))


def part1_denpar_full() -> dict[str, Any]:
    import audit_iopa_datasets as audit
    import pandas as pd

    splits_data = json.load(open(r"D:\mini\docs\denpar_splits_seed42.json", "r", encoding="utf-8"))
    df_meta = pd.read_excel(audit.DENPAR_ROOT / "Characteristics of radiographs included.xlsx")
    meta_by_id = {str(int(r["id"])): r["Arch"] for _, r in df_meta.iterrows()}

    # Count exact valid sides across train/val/test and get train median + majority band
    polys_by_rel: dict[str, list[np.ndarray]] = {}
    for split_dir, inst_fn in [
        ("Training", "coco_format_instances_train.json"),
        ("Validation", "coco_format_instances_valid.json"),
        ("Testing", "coco_format_instances_test.json"),
    ]:
        with open(audit.DENPAR_ROOT / split_dir / "Masks (Tooth-wise)" / inst_fn, "r", encoding="utf-8") as f:
            ci = json.load(f)
        id_to_fn = {im["id"]: im["file_name"] for im in ci.get("images", [])}
        for ann in ci.get("annotations", []):
            fn = id_to_fn.get(ann["image_id"])
            seg = ann.get("segmentation") or []
            if fn and seg and len(seg[0]) >= 6:
                polys_by_rel.setdefault(f"{split_dir}/Images/{fn}", []).append(
                    np.array(seg[0], dtype=np.int32).reshape(-1, 2)
                )

    train_rbls_euclid: list[float] = []
    train_rbls_axis: list[float] = []
    valid_sides_by_split: dict[str, int] = {}
    for sp in ["train", "val", "test"]:
        cnt = 0
        for rec in splits_data["splits"][sp]:
            stem = rec["id"]
            orig_dir = {"train": "Training", "val": "Validation", "test": "Testing"}[rec["orig_split"]]
            kp = json.load(open(audit.DENPAR_ROOT / orig_dir / "Key Points Annotations" / f"{stem}.json", "r", encoding="utf-8"))
            bl = json.load(open(audit.DENPAR_ROOT / orig_dir / "Bone Level Annotations" / f"{stem}.json", "r", encoding="utf-8"))
            teeth = audit.pair_denpar_tooth_landmarks(
                kp.get("bboxes", []),
                polys_by_rel.get(rec["rel_image"], []),
                kp.get("CEJ_Points", []),
                kp.get("Apex_Points", []),
                bl.get("Bone_Lines", []),
                str(meta_by_id.get(stem, "Unknown")),
                int(rec["width"]),
                int(rec["height"]),
            )
            for t in teeth:
                for sk in ["left", "right"]:
                    if sk in t["rbl_sides"] and t["rbl_sides"][sk]["proj_pct"] >= 0 and t["rbl_sides"][sk]["pct"] <= 100.0:
                        cnt += 1
                        if sp == "train":
                            train_rbls_euclid.append(t["rbl_sides"][sk]["pct"])
                            train_rbls_axis.append(min(100.0, t["rbl_sides"][sk]["proj_pct"]))
        valid_sides_by_split[sp] = cnt

    train_median_euclid = float(np.median(train_rbls_euclid))
    train_median_axis = float(np.median(train_rbls_axis))
    train_bands = [edp.stage_band(v) for v in train_rbls_euclid]
    train_majority_band = int(max(set(train_bands), key=train_bands.count))

    val_recs = json.load(open(r"C:\dentrace_runs\datasets\denpar_pose\val_gt.json", "r", encoding="utf-8"))
    test_recs = json.load(open(r"C:\dentrace_runs\datasets\denpar_pose\test_gt.json", "r", encoding="utf-8"))

    model = YOLO(r"C:\dentrace_runs\denpar\yolov8n_pose_960\weights\best.pt")
    val_preds = edp.run_inference(model, val_recs, 960, conf=0.20)
    test_preds = edp.run_inference(model, test_recs, 960, conf=0.20)

    # Compare 3 formulas on VAL (both GT-vs-GT sensitivity and model pred-vs-GT at box=0.25, kpt=0.65)
    def eval_with_formula(preds_all, mode: str, box_c: float = 0.25, kpt_c: float = 0.65, tilted_only: bool | None = None):
        gts, prs = [], []
        gt_sides_tot = 0
        abstained = 0
        for item in preds_all:
            rec = item["rec"]
            gt_teeth = rec["teeth"]
            keep = item["scores"] >= box_c
            p_boxes = item["boxes"][keep]
            p_kpts = item["kpts"][keep]
            gt_boxes = np.array([t["bbox"] for t in gt_teeth], dtype=np.float64) if gt_teeth else np.zeros((0, 4))
            ious = edp.box_iou_matrix(gt_boxes, p_boxes)
            gt_to_pred = {}
            if ious.size > 0:
                ri, ci = linear_sum_assignment(-ious)
                for r, c in zip(ri, ci):
                    if ious[r, c] >= 0.30:
                        gt_to_pred[int(r)] = int(c)
            for gi, gt_t in enumerate(gt_teeth):
                ang = tooth_axis_angle_deg(gt_t.get("cej_left"), gt_t.get("cej_right"), gt_t.get("apex"))
                is_tilted = (ang is not None and ang > 20.0)
                if tilted_only is True and not is_tilted:
                    continue
                if tilted_only is False and is_tilted:
                    continue
                valid_sides = []
                for sk, ci, cri in [("left", 0, 2), ("right", 1, 3)]:
                    if sk in gt_t["rbl_sides"] and gt_t["rbl_sides"][sk]["proj_pct"] >= 0 and gt_t["rbl_sides"][sk]["pct"] <= 100.0:
                        c_pt = np.array(gt_t[f"cej_{sk}"], dtype=np.float64)
                        cr_pt = np.array(gt_t[f"crest_{sk}"], dtype=np.float64)
                        ap_pt = np.array(gt_t["apex"], dtype=np.float64)
                        gt_val = compute_rbl_formula(c_pt, cr_pt, ap_pt, mode)
                        if gt_val is not None:
                            valid_sides.append((sk, ci, cri, gt_val))
                gt_sides_tot += len(valid_sides)
                if gi not in gt_to_pred:
                    abstained += len(valid_sides)
                    continue
                pk = p_kpts[gt_to_pred[gi]]
                for sk, ci, cri, gt_val in valid_sides:
                    if min(pk[ci, 2], pk[cri, 2], pk[4, 2]) < kpt_c:
                        abstained += 1
                        continue
                    pr_val = compute_rbl_formula(pk[ci, :2], pk[cri, :2], pk[4, :2], mode)
                    if pr_val is None:
                        abstained += 1
                        continue
                    gts.append(gt_val)
                    prs.append(pr_val)

        gt_arr = np.array(gts, dtype=np.float64)
        pr_arr = np.array(prs, dtype=np.float64)
        mae, mae_lo, mae_hi = bootstrap_mae_ci(gt_arr, pr_arr) if len(gt_arr) > 0 else (0.0, 0.0, 0.0)
        cm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        for g, p in zip(gts, prs):
            cm[edp.stage_band(g)][edp.stage_band(p)] += 1
        tot = len(gts)
        acc = (cm[0][0] + cm[1][1] + cm[2][2]) / tot if tot > 0 else 0.0
        per_band = {}
        names = ["lt15", "b15_33", "gt33"]
        for c, nm in enumerate(names):
            tp = cm[c][c]
            fp = sum(cm[r][c] for r in range(3) if r != c)
            fn = sum(cm[c][r] for r in range(3) if r != c)
            sup = sum(cm[c])
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            per_band[nm] = {"support": sup, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
        return {
            "gt_valid_sides": gt_sides_tot,
            "evaluated_sides": tot,
            "abstained_sides": abstained,
            "abstention_rate": round(abstained / max(gt_sides_tot, 1), 4),
            "mae_pct": round(mae, 3),
            "mae_ci95": [round(mae_lo, 3), round(mae_hi, 3)],
            "stage_accuracy": round(acc, 4),
            "confusion_matrix": cm,
            "per_band": per_band,
            "gt_vals": gts,
        }

    val_formulas = {}
    for m in ["y_coord", "euclidean", "axis_proj"]:
        r = eval_with_formula(val_preds, m)
        r.pop("gt_vals")
        val_formulas[m] = r

    # Compare GT formula agreement on VAL (y_coord vs axis_proj, euclidean vs axis_proj)
    val_gt_tilted = 0
    val_gt_all = 0
    diff_y_vs_axis_all, diff_y_vs_axis_tilt = [], []
    diff_euc_vs_axis_all, diff_euc_vs_axis_tilt = [], []
    for rec in val_recs:
        for t in rec["teeth"]:
            ang = tooth_axis_angle_deg(t.get("cej_left"), t.get("cej_right"), t.get("apex"))
            tilted = (ang is not None and ang > 20.0)
            for sk in ["left", "right"]:
                if sk in t["rbl_sides"] and t["rbl_sides"][sk]["proj_pct"] >= 0 and t["rbl_sides"][sk]["pct"] <= 100.0:
                    c_pt = np.array(t[f"cej_{sk}"], dtype=np.float64)
                    cr_pt = np.array(t[f"crest_{sk}"], dtype=np.float64)
                    ap_pt = np.array(t["apex"], dtype=np.float64)
                    vy = compute_rbl_formula(c_pt, cr_pt, ap_pt, "y_coord")
                    ve = compute_rbl_formula(c_pt, cr_pt, ap_pt, "euclidean")
                    va = compute_rbl_formula(c_pt, cr_pt, ap_pt, "axis_proj")
                    if vy is not None and ve is not None and va is not None:
                        val_gt_all += 1
                        diff_y_vs_axis_all.append(abs(vy - va))
                        diff_euc_vs_axis_all.append(abs(ve - va))
                        if tilted:
                            val_gt_tilted += 1
                            diff_y_vs_axis_tilt.append(abs(vy - va))
                            diff_euc_vs_axis_tilt.append(abs(ve - va))

    # Choose axis_proj on VAL (best VAL MAE and stage accuracy, and geometrically tilt-invariant)
    chosen_formula = "axis_proj"
    test_chosen = eval_with_formula(test_preds, chosen_formula)
    test_gt_arr = np.array(test_chosen.pop("gt_vals"), dtype=np.float64)
    test_euclid = eval_with_formula(test_preds, "euclidean")
    test_euclid_gt = np.array(test_euclid.pop("gt_vals"), dtype=np.float64)
    test_tilted = eval_with_formula(test_preds, chosen_formula, tilted_only=True)
    test_tilted.pop("gt_vals")

    # Median & majority-class baselines on evaluated test sides
    med_mae_axis, med_lo_axis, med_hi_axis = bootstrap_mae_ci(
        test_gt_arr, np.full_like(test_gt_arr, train_median_axis)
    )
    med_mae_euc, med_lo_euc, med_hi_euc = bootstrap_mae_ci(
        test_euclid_gt, np.full_like(test_euclid_gt, train_median_euclid)
    )
    test_bands_axis = [edp.stage_band(v) for v in test_gt_arr]
    maj_acc_axis = sum(1 for b in test_bands_axis if b == train_majority_band) / len(test_bands_axis)
    test_bands_euc = [edp.stage_band(v) for v in test_euclid_gt]
    maj_acc_euc = sum(1 for b in test_bands_euc if b == train_majority_band) / len(test_bands_euc)

    # Per-landmark errors (px and % of tooth height, median and p90) on TEST split
    kpt_px = {k: [] for k in edp.KPT_NAMES}
    kpt_pct = {k: [] for k in edp.KPT_NAMES}
    for item in test_preds:
        rec = item["rec"]
        gt_teeth = rec["teeth"]
        keep = item["scores"] >= 0.25
        p_boxes = item["boxes"][keep]
        p_kpts = item["kpts"][keep]
        gt_boxes = np.array([t["bbox"] for t in gt_teeth], dtype=np.float64) if gt_teeth else np.zeros((0, 4))
        ious = edp.box_iou_matrix(gt_boxes, p_boxes)
        if ious.size == 0:
            continue
        ri, ci = linear_sum_assignment(-ious)
        for r, c in zip(ri, ci):
            if ious[r, c] < 0.30:
                continue
            gt_t = gt_teeth[r]
            pk = p_kpts[c]
            gt_ap = gt_t.get("apex")
            gt_cejs = [p for p in [gt_t.get("cej_left"), gt_t.get("cej_right")] if p is not None]
            tooth_len = max((float(np.hypot(cp[0] - gt_ap[0], cp[1] - gt_ap[1])) for cp in gt_cejs), default=0.0) if gt_ap else 0.0
            for ki, kn in enumerate(edp.KPT_NAMES):
                gp = gt_t.get(kn)
                if gp is None:
                    continue
                err = float(np.hypot(pk[ki, 0] - gp[0], pk[ki, 1] - gp[1]))
                kpt_px[kn].append(err)
                if tooth_len >= 10.0:
                    kpt_pct[kn].append((err / tooth_len) * 100.0)

    per_landmark = {}
    for kn in edp.KPT_NAMES:
        apx = np.array(kpt_px[kn], dtype=np.float64)
        apc = np.array(kpt_pct[kn], dtype=np.float64)
        per_landmark[kn] = {
            "n_px": len(apx),
            "median_px": round(float(np.median(apx)), 2),
            "p90_px": round(float(np.percentile(apx, 90)), 2),
            "n_pct": len(apc),
            "median_pct_tooth_height": round(float(np.median(apc)), 2),
            "p90_pct_tooth_height": round(float(np.percentile(apc, 90)), 2),
        }

    return {
        "valid_gt_sides_by_split": valid_sides_by_split,
        "valid_gt_sides_total_all_splits": sum(valid_sides_by_split.values()),
        "train_median_rbl_euclid": round(train_median_euclid, 3),
        "train_median_rbl_axis_proj": round(train_median_axis, 3),
        "train_majority_band": train_majority_band,
        "val_formula_comparison": val_formulas,
        "val_gt_formula_sensitivity": {
            "n_all": val_gt_all,
            "n_tilted_gt20deg": val_gt_tilted,
            "mean_abs_diff_y_vs_axis_all": round(float(np.mean(diff_y_vs_axis_all)), 3),
            "mean_abs_diff_y_vs_axis_tilted": round(float(np.mean(diff_y_vs_axis_tilt)), 3),
            "mean_abs_diff_euc_vs_axis_all": round(float(np.mean(diff_euc_vs_axis_all)), 3),
            "mean_abs_diff_euc_vs_axis_tilted": round(float(np.mean(diff_euc_vs_axis_tilt)), 3),
        },
        "chosen_formula": chosen_formula,
        "test_chosen_axis_proj": test_chosen,
        "test_euclidean": test_euclid,
        "test_tilted_gt20deg_axis_proj": test_tilted,
        "baselines_on_test_eval_sides": {
            "axis_proj_median_baseline_mae": round(med_mae_axis, 3),
            "axis_proj_median_baseline_ci95": [round(med_lo_axis, 3), round(med_hi_axis, 3)],
            "axis_proj_mae_improvement_pp": round(med_mae_axis - test_chosen["mae_pct"], 3),
            "axis_proj_majority_class_acc": round(maj_acc_axis, 4),
            "axis_proj_acc_gain_pp": round((test_chosen["stage_accuracy"] - maj_acc_axis) * 100.0, 2),
            "euclidean_median_baseline_mae": round(med_mae_euc, 3),
            "euclidean_mae_improvement_pp": round(med_mae_euc - test_euclid["mae_pct"], 3),
            "euclidean_majority_class_acc": round(maj_acc_euc, 4),
        },
        "per_landmark_test_errors": per_landmark,
    }


def part1_grouping_and_cpu() -> dict[str, Any]:
    den_sp = json.load(open(r"D:\mini\docs\denpar_splits_seed42.json", "r", encoding="utf-8"))
    rct_sp = json.load(open(r"D:\mini\docs\rct_pearl_splits_seed42.json", "r", encoding="utf-8"))

    def split_cluster_summary(sp_json: dict[str, Any]) -> dict[str, Any]:
        md5_by_sp = {}
        for k in ["train", "val", "test"]:
            md5_by_sp[k] = set(r["md5"] for r in sp_json["splits"][k])
        return {
            "grouping_method": sp_json.get("grouping_method"),
            "total_images": sp_json.get("total_images"),
            "unique_clusters": sp_json.get("unique_clusters"),
            "duplicate_clusters_count": sp_json.get("duplicate_clusters_count"),
            "counts": sp_json.get("counts"),
            "unique_md5_per_split": {k: len(v) for k, v in md5_by_sp.items()},
            "md5_overlap_train_val": len(md5_by_sp["train"] & md5_by_sp["val"]),
            "md5_overlap_train_test": len(md5_by_sp["train"] & md5_by_sp["test"]),
            "md5_overlap_val_test": len(md5_by_sp["val"] & md5_by_sp["test"]),
        }

    info = cpuinfo.get_cpu_info()
    flags = set(info.get("flags", []))
    cpu_data = {
        "brand_raw": info.get("brand_raw"),
        "avx2": "avx2" in flags,
        "avx_vnni": "avx_vnni" in flags,
        "avx512_vnni": "avx512_vnni" in flags,
    }

    # Quantize denpar_yolov8n_pose_640 with QuantFormat.QOperator and benchmark vs FP32 & QDQ
    fp32_p = Path(r"C:\dentrace_runs\exports\denpar_yolov8n_pose_640_fp32.onnx")
    qop_p = Path(r"C:\dentrace_runs\exports\denpar_yolov8n_pose_640_int8_qop.onnx")
    den_train_imgs = sorted(str(p) for p in Path(r"C:\dentrace_runs\datasets\denpar_pose\images\train").glob("*"))
    excl = ebi.get_yolo_tail_exclude_nodes(fp32_p, max_hops=5)
    quantize_static(
        model_input=str(fp32_p),
        model_output=str(qop_p),
        calibration_data_reader=ebi.YoloCalibReader(den_train_imgs, "images", 640, max_items=100),
        quant_format=QuantFormat.QOperator,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        nodes_to_exclude=excl,
    )
    ebi.copy_onnx_metadata(fp32_p, qop_p)

    fp32_bench = ebi.bench_onnx_cpu(fp32_p, (1, 3, 640, 640), warmup=10, runs=100)
    qop_bench = ebi.bench_onnx_cpu(qop_p, (1, 3, 640, 640), warmup=10, runs=100)

    return {
        "denpar_grouping": split_cluster_summary(den_sp),
        "rct_pearl_grouping": split_cluster_summary(rct_sp),
        "cpu_info": cpu_data,
        "qoperator_bench_denpar_pose_640": {
            "fp32_median_ms": fp32_bench["median_ms"],
            "fp32_p95_ms": fp32_bench["p95_ms"],
            "qop_median_ms": qop_bench["median_ms"],
            "qop_p95_ms": qop_bench["p95_ms"],
            "qop_size_mb": qop_bench["size_mb"],
            "qop_sha256": qop_bench["sha256"],
        },
    }


def main() -> None:
    t0 = time.time()
    print("[1/4] Evaluating GT-crop attributes + display gate...")
    attrs = part1_attributes()
    print("[2/4] Evaluating end-to-end RCT-PEARL pipeline on TEST...")
    e2e = part1_end_to_end_attributes()
    print("[3/4] Evaluating DenPAR formulas (val/test), baselines, tilted cases, per-landmark errors...")
    denpar = part1_denpar_full()
    print("[4/4] Auditing patient grouping, CPU flags, and INT8 QOperator benchmark...")
    grp_cpu = part1_grouping_and_cpu()

    payload = {
        "elapsed_sec": round(time.time() - t0, 2),
        "attributes_gt_crops": attrs,
        "attributes_end_to_end": e2e,
        "denpar": denpar,
        "grouping_and_cpu": grp_cpu,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved Part 1 results to {OUT_JSON} in {payload['elapsed_sec']}s")


if __name__ == "__main__":
    main()
