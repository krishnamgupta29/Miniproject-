"""
Part 2 Audit & Controlled Benchmark:
1. Cluster bootstrap CIs (1000 image-level resamples, seed 42) vs naive CIs for:
   - DenPAR bone-level MAE & stage accuracy (axis_proj)
   - RCT-PEARL attributes (GT crops + End-to-End with VAL-selected rct_pearl_yolov8n_seg_640_fp32.onnx)
2. Controlled CPU latency benchmark (3 sets x (10 warmup + 100 runs), 4 threads, ORT_ENABLE_ALL)
   for all IOPA models (FP32, INT8 QDQ, INT8 QOperator).
Outputs to C:\\dentrace_runs\\part2_cluster_and_bench.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("YOLO_CONFIG_DIR", "C:/dentrace_runs/ultralytics_cfg")

import cv2
import numpy as np
import onnxruntime as ort
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import eval_denpar_pose as edp
import part1_audit_and_eval as p1
import prepare_rct_pearl as prp
from backend.ml.iopa_engine import iopa_engine

SEED = 42
OUT_JSON = Path(r"C:\dentrace_runs\part2_cluster_and_bench.json")


def naive_and_cluster_attr_ci(
    img_ids: list[str],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    th: float,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    pred = (y_prob >= th).astype(int)
    prev = float(np.mean(y_true))
    all_pos_f1 = (2.0 * prev / (1.0 + prev)) if prev > 0 else 0.0
    _, _, f1_obs, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    pr_obs = float(average_precision_score(y_true, y_prob))
    lift = float(f1_obs) - all_pos_f1

    # Naive bootstrap (sample-level)
    rng_n = np.random.default_rng(seed)
    n = len(y_true)
    n_f1s, n_prs = [], []
    for _ in range(n_boot):
        idx = rng_n.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        _, _, f, _ = precision_recall_fscore_support(yt, pred[idx], average="binary", zero_division=0)
        n_f1s.append(float(f))
        n_prs.append(float(average_precision_score(yt, y_prob[idx])))

    # Cluster bootstrap (image-level)
    by_img: dict[str, list[int]] = defaultdict(list)
    for i, iid in enumerate(img_ids):
        by_img[iid].append(i)
    clusters = list(by_img.values())
    k = len(clusters)
    rng_c = np.random.default_rng(seed)
    c_f1s, c_prs = [], []
    for _ in range(n_boot):
        c_idx = rng_c.integers(0, k, size=k)
        idx = np.array([i for ci in c_idx for i in clusters[ci]], dtype=int)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        _, _, f, _ = precision_recall_fscore_support(yt, pred[idx], average="binary", zero_division=0)
        c_f1s.append(float(f))
        c_prs.append(float(average_precision_score(yt, y_prob[idx])))

    naive_pr_lo, naive_pr_hi = float(np.percentile(n_prs, 2.5)), float(np.percentile(n_prs, 97.5))
    clust_pr_lo, clust_pr_hi = float(np.percentile(c_prs, 2.5)), float(np.percentile(c_prs, 97.5))
    naive_f1_lo, naive_f1_hi = float(np.percentile(n_f1s, 2.5)), float(np.percentile(n_f1s, 97.5))
    clust_f1_lo, clust_f1_hi = float(np.percentile(c_f1s, 2.5)), float(np.percentile(c_f1s, 97.5))

    gate_naive = (lift >= 0.10) and (naive_pr_lo > prev)
    gate_clust = (lift >= 0.10) and (clust_pr_lo > prev)

    return {
        "n_samples": int(n),
        "n_images": int(k),
        "positives": int(np.sum(y_true == 1)),
        "prevalence": round(prev, 4),
        "f1": round(float(f1_obs), 4),
        "all_positive_baseline_f1": round(all_pos_f1, 4),
        "f1_lift": round(lift, 4),
        "pr_auc": round(pr_obs, 4),
        "f1_ci95_naive": [round(naive_f1_lo, 4), round(naive_f1_hi, 4)],
        "f1_ci95_clustered": [round(clust_f1_lo, 4), round(clust_f1_hi, 4)],
        "pr_auc_ci95_naive": [round(naive_pr_lo, 4), round(naive_pr_hi, 4)],
        "pr_auc_ci95_clustered": [round(clust_pr_lo, 4), round(clust_pr_hi, 4)],
        "gate_naive": bool(gate_naive),
        "gate_clustered": bool(gate_clust),
        "gate_flipped": bool(gate_naive != gate_clust),
    }


def eval_denpar_clustered() -> dict[str, Any]:
    test_recs = json.load(open(r"C:\dentrace_runs\datasets\denpar_pose\test_gt.json", "r", encoding="utf-8"))
    model = YOLO(r"C:\dentrace_runs\denpar\yolov8n_pose_960\weights\best.pt")
    preds_all = edp.run_inference(model, test_recs, 960, conf=0.20)

    img_ids, gts, prs = [], [], []
    for item in preds_all:
        rec = item["rec"]
        gt_teeth = rec["teeth"]
        keep = item["scores"] >= 0.25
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
            if gi not in gt_to_pred:
                continue
            pk = p_kpts[gt_to_pred[gi]]
            for sk, ci, cri in [("left", 0, 2), ("right", 1, 3)]:
                if sk in gt_t["rbl_sides"] and gt_t["rbl_sides"][sk]["proj_pct"] >= 0 and gt_t["rbl_sides"][sk]["pct"] <= 100.0:
                    if min(pk[ci, 2], pk[cri, 2], pk[4, 2]) < 0.65:
                        continue
                    gt_v = p1.compute_rbl_formula(np.array(gt_t[f"cej_{sk}"]), np.array(gt_t[f"crest_{sk}"]), np.array(gt_t["apex"]), "axis_proj")
                    pr_v = p1.compute_rbl_formula(pk[ci, :2], pk[cri, :2], pk[4, :2], "axis_proj")
                    if gt_v is not None and pr_v is not None:
                        img_ids.append(str(rec["id"]))
                        gts.append(gt_v)
                        prs.append(pr_v)

    gt_arr = np.array(gts, dtype=np.float64)
    pr_arr = np.array(prs, dtype=np.float64)
    errs = np.abs(gt_arr - pr_arr)
    hits = np.array([1.0 if edp.stage_band(g) == edp.stage_band(p) else 0.0 for g, p in zip(gts, prs)], dtype=np.float64)

    # Naive CIs
    rng_n = np.random.default_rng(SEED)
    n = len(errs)
    n_maes = [float(np.mean(errs[rng_n.integers(0, n, size=n)])) for _ in range(1000)]
    n_accs = [float(np.mean(hits[rng_n.integers(0, n, size=n)])) for _ in range(1000)]

    # Cluster CIs (image-level)
    by_img: dict[str, list[int]] = defaultdict(list)
    for i, iid in enumerate(img_ids):
        by_img[iid].append(i)
    clusters = list(by_img.values())
    k = len(clusters)
    rng_c = np.random.default_rng(SEED)
    c_maes, c_accs = [], []
    for _ in range(1000):
        c_idx = rng_c.integers(0, k, size=k)
        idx = np.array([i for ci in c_idx for i in clusters[ci]], dtype=int)
        c_maes.append(float(np.mean(errs[idx])))
        c_accs.append(float(np.mean(hits[idx])))

    return {
        "n_sides": int(n),
        "n_images_with_eval_sides": int(k),
        "mae_pct": round(float(np.mean(errs)), 3),
        "mae_ci95_naive": [round(float(np.percentile(n_maes, 2.5)), 3), round(float(np.percentile(n_maes, 97.5)), 3)],
        "mae_ci95_clustered": [round(float(np.percentile(c_maes, 2.5)), 3), round(float(np.percentile(c_maes, 97.5)), 3)],
        "stage_accuracy": round(float(np.mean(hits)), 4),
        "stage_acc_ci95_naive": [round(float(np.percentile(n_accs, 2.5)), 4), round(float(np.percentile(n_accs, 97.5)), 4)],
        "stage_acc_ci95_clustered": [round(float(np.percentile(c_accs, 2.5)), 4), round(float(np.percentile(c_accs, 97.5)), 4)],
    }


def eval_attrs_gt_and_e2e_nseg() -> dict[str, Any]:
    manifest = json.load(open(r"C:\dentrace_runs\datasets\rct_pearl_attrs\manifest.json", "r", encoding="utf-8"))
    fill_res = json.load(open(r"C:\dentrace_runs\rct_pearl_attrs\rct_filling_quality_resnet18\attr_results.json", "r", encoding="utf-8"))
    cor_res = json.load(open(r"C:\dentrace_runs\rct_pearl_attrs\rct_coronal_quality_resnet18\attr_results.json", "r", encoding="utf-8"))
    fill_ths = fill_res["val_tuned_thresholds"]
    cor_th = float(cor_res["val_tuned_thresholds"]["coronal_inadequate"])

    # 1. GT crops with clustered CIs
    fill_test = manifest["filling_samples"]["test"]
    fill_probs = p1.run_resnet_onnx(Path(r"C:\dentrace_runs\exports\rct_filling_quality_resnet18_fp32.onnx"), [r["crop_path"] for r in fill_test])
    fill_img_ids = [str(r["image_id"]) for r in fill_test]
    gt_out = {}
    for idx, k in enumerate(["length_inadequate", "lateral_incorrect", "voids_present"]):
        y = np.array([int(r[k]) for r in fill_test], dtype=int)
        gt_out[k] = naive_and_cluster_attr_ci(fill_img_ids, y, fill_probs[:, idx], float(fill_ths[k]))

    cor_test = manifest["tooth_samples"]["test"]
    cor_probs = p1.run_resnet_onnx(Path(r"C:\dentrace_runs\exports\rct_coronal_quality_resnet18_fp32.onnx"), [r["crop_path"] for r in cor_test])
    gt_out["coronal_inadequate"] = naive_and_cluster_attr_ci(
        [str(r["image_id"]) for r in cor_test],
        np.array([int(r["coronal_inadequate"]) for r in cor_test], dtype=int),
        cor_probs[:, 0],
        cor_th,
    )

    # 2. End-to-End using VAL-selected default ONNX: rct_pearl_yolov8n_seg_640_fp32.onnx
    iopa_engine._ensure_loaded()
    splits_data = json.load(open(r"D:\mini\docs\rct_pearl_splits_seed42.json", "r", encoding="utf-8"))
    test_recs = splits_data["splits"]["test"]
    rct_root = Path(r"D:\mini\datasets\Dataset")
    seg_img_dir = Path(r"C:\dentrace_runs\datasets\rct_pearl_seg\images\test")

    n_gt_teeth = 0
    n_matched_teeth = 0
    n_gt_fillings = 0
    n_matched_fillings = 0

    tooth_crops, tooth_gt_y, tooth_img_ids = [], [], []
    fill_crops, fill_gt_y, fill_img_ids_e2e = [], [], []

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
        stem = str(rec["id"])
        orig_dir = {"train": "Training", "val": "Validation", "test": "Testing"}[rec["orig_split"]]
        img_p = seg_img_dir / f"{stem}.jpg"
        img_bgr = cv2.imread(str(img_p))
        h, w = img_bgr.shape[:2]
        ann = json.load(open(rct_root / orig_dir / "Annotations" / f"{stem}.json", "r", encoding="utf-8"))

        gt_teeth = ann.get("treated_teeth", [])
        gt_t_masks, gt_fill_objs, gt_f_masks = [], [], []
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

        pred_tt, pred_rf = iopa_engine._run_seg(img_bgr, conf_thresh=0.25)
        pred_t_masks = [x["mask"] for x in pred_tt]
        pred_f_masks = [x["mask"] for x in pred_rf]

        t_iou = mask_iou_mat(gt_t_masks, pred_t_masks)
        if t_iou.size > 0:
            ri, ci = linear_sum_assignment(-t_iou)
            for r, c in zip(ri, ci):
                if t_iou[r, c] >= 0.30:
                    n_matched_teeth += 1
                    cr_lbl = (gt_teeth[r].get("labels") or {}).get("coronal_restoration", "Adequate")
                    tooth_gt_y.append(1 if cr_lbl == "Inadequate" else 0)
                    tooth_img_ids.append(stem)
                    tooth_crops.append(prp.crop_context_patch(img_bgr, pred_tt[c]["polygon"], pred_tt[c]["bbox"], None, 224))

        f_iou = mask_iou_mat(gt_f_masks, pred_f_masks)
        if f_iou.size > 0:
            ri, ci = linear_sum_assignment(-f_iou)
            for r, c in zip(ri, ci):
                if f_iou[r, c] >= 0.30:
                    n_matched_fillings += 1
                    fl = gt_fill_objs[r].get("labels") or {}
                    ol = fl.get("obturation_length", "Correct")
                    la = fl.get("lateral_adaptation", "Correct")
                    vo = fl.get("voids", "Absent")
                    fill_gt_y.append([0 if ol == "Correct" else 1, 1 if la == "Incorrect" else 0, 1 if vo == "Present" else 0])
                    fill_img_ids_e2e.append(stem)

                    parent_poly: list[list[float]] = []
                    parent_bbox = pred_rf[c]["bbox"]
                    best_ov = 0
                    fm_p = pred_rf[c]["mask"]
                    for tt in pred_tt:
                        ov = int(np.sum((fm_p > 0) & (tt["mask"] > 0)))
                        if ov > best_ov:
                            best_ov = ov
                            parent_poly = tt["polygon"]
                            parent_bbox = tt["bbox"]
                    fill_crops.append(prp.crop_context_patch(img_bgr, parent_poly, parent_bbox, pred_rf[c]["polygon"], 224))

    cor_probs_e2e = p1.run_resnet_onnx_arrays(Path(r"C:\dentrace_runs\exports\rct_coronal_quality_resnet18_fp32.onnx"), tooth_crops)
    fill_probs_e2e = p1.run_resnet_onnx_arrays(Path(r"C:\dentrace_runs\exports\rct_filling_quality_resnet18_fp32.onnx"), fill_crops)

    fill_gt_arr = np.array(fill_gt_y, dtype=int)
    e2e_attrs = {}
    for idx, k in enumerate(["length_inadequate", "lateral_incorrect", "voids_present"]):
        e2e_attrs[k] = naive_and_cluster_attr_ci(fill_img_ids_e2e, fill_gt_arr[:, idx], fill_probs_e2e[:, idx], float(fill_ths[k]))
    e2e_attrs["coronal_inadequate"] = naive_and_cluster_attr_ci(
        tooth_img_ids, np.array(tooth_gt_y, dtype=int), cor_probs_e2e[:, 0], cor_th
    )

    return {
        "gt_crops_clustered": gt_out,
        "end_to_end_nseg_fp32": {
            "seg_model": "rct_pearl_yolov8n_seg_640_fp32.onnx",
            "gt_teeth_total": n_gt_teeth,
            "matched_teeth": n_matched_teeth,
            "unmatched_gt_teeth": n_gt_teeth - n_matched_teeth,
            "gt_fillings_total": n_gt_fillings,
            "matched_fillings": n_matched_fillings,
            "unmatched_gt_fillings": n_gt_fillings - n_matched_fillings,
            "attributes": e2e_attrs,
        },
    }


def controlled_latency_bench() -> dict[str, Any]:
    models = [
        ("denpar_pose_960_fp32", r"C:\dentrace_runs\exports\denpar_yolov8n_pose_960_fp32.onnx", (1, 3, 960, 960)),
        ("denpar_pose_960_int8_qdq", r"C:\dentrace_runs\exports\denpar_yolov8n_pose_960_int8.onnx", (1, 3, 960, 960)),
        ("denpar_pose_640_fp32", r"C:\dentrace_runs\exports\denpar_yolov8n_pose_640_fp32.onnx", (1, 3, 640, 640)),
        ("denpar_pose_640_int8_qdq", r"C:\dentrace_runs\exports\denpar_yolov8n_pose_640_int8.onnx", (1, 3, 640, 640)),
        ("denpar_pose_640_int8_qop", r"C:\dentrace_runs\exports\denpar_yolov8n_pose_640_int8_qop.onnx", (1, 3, 640, 640)),
        ("rct_nseg_640_fp32", r"C:\dentrace_runs\exports\rct_pearl_yolov8n_seg_640_fp32.onnx", (1, 3, 640, 640)),
        ("rct_nseg_640_int8_qdq", r"C:\dentrace_runs\exports\rct_pearl_yolov8n_seg_640_int8.onnx", (1, 3, 640, 640)),
        ("rct_sseg_640_fp32", r"C:\dentrace_runs\exports\rct_pearl_yolov8s_seg_640_fp32.onnx", (1, 3, 640, 640)),
        ("rct_sseg_640_int8_qdq", r"C:\dentrace_runs\exports\rct_pearl_yolov8s_seg_640_int8.onnx", (1, 3, 640, 640)),
        ("filling_resnet18_fp32", r"C:\dentrace_runs\exports\rct_filling_quality_resnet18_fp32.onnx", (1, 3, 224, 224)),
        ("filling_resnet18_int8_qdq", r"C:\dentrace_runs\exports\rct_filling_quality_resnet18_int8.onnx", (1, 3, 224, 224)),
        ("coronal_resnet18_fp32", r"C:\dentrace_runs\exports\rct_coronal_quality_resnet18_fp32.onnx", (1, 3, 224, 224)),
        ("coronal_resnet18_int8_qdq", r"C:\dentrace_runs\exports\rct_coronal_quality_resnet18_int8.onnx", (1, 3, 224, 224)),
    ]

    results = {}
    rng = np.random.default_rng(SEED)
    for key, path_str, shape in models:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(path_str, sess_options=opts, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        dummy = rng.random(shape, dtype=np.float32)

        set_medians, set_p95s = [], []
        for _ in range(3):
            for _ in range(10):
                sess.run(None, {in_name: dummy})
            lats = []
            for _ in range(100):
                t0 = time.perf_counter()
                sess.run(None, {in_name: dummy})
                lats.append((time.perf_counter() - t0) * 1000.0)
            arr = np.asarray(lats, dtype=np.float64)
            set_medians.append(round(float(np.median(arr)), 2))
            set_p95s.append(round(float(np.percentile(arr, 95)), 2))

        results[key] = {
            "size_mb": round(Path(path_str).stat().st_size / (1024 * 1024), 3),
            "set_medians_ms": set_medians,
            "set_p95s_ms": set_p95s,
            "median_of_medians_ms": round(float(np.median(set_medians)), 2),
            "median_p95_ms": round(float(np.median(set_p95s)), 2),
            "spread_median_ms": round(float(max(set_medians) - min(set_medians)), 2),
        }
        print(f"  {key}: medians={set_medians} (spread={results[key]['spread_median_ms']} ms), p95s={set_p95s}")
    return results


def main() -> None:
    t0 = time.time()
    print("[1/3] DenPAR clustered CIs...")
    denpar_c = eval_denpar_clustered()
    print("[2/3] RCT-PEARL GT + E2E (n-seg FP32) clustered CIs...")
    attrs_c = eval_attrs_gt_and_e2e_nseg()
    print("[3/3] Controlled CPU latency benchmark (3 sets x 100 runs per model)...")
    bench_c = controlled_latency_bench()

    payload = {
        "elapsed_sec": round(time.time() - t0, 2),
        "denpar_clustered": denpar_c,
        "attrs": attrs_c,
        "controlled_latency": bench_c,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON} in {payload['elapsed_sec']}s")


if __name__ == "__main__":
    main()
