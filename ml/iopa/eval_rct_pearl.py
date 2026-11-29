"""
Phase A — Step 3A Evaluation: Evaluate trained YOLOv8-seg model on RCT-PEARL val & held-out test.
Reports box & mask mAP50, mAP50-95, precision, recall, n per class (treated_tooth, root_filling),
saves 12 test comparison overlays in C:\\temp_iopa\\rct_test_overlays\\ and worst 10 cases in C:\\temp_iopa\\rct_worst\\.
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
from ultralytics import YOLO

RCT_ROOT = Path(r"D:\mini\datasets\Dataset")
SPLITS_JSON = Path(r"D:\mini\docs\rct_pearl_splits_seed42.json")
DATA_YAML = Path(r"C:\dentrace_runs\datasets\rct_pearl_seg\data.yaml")


def poly_mask(polys: list[list[list[float]]], h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    for p in polys:
        if len(p) >= 3:
            cv2.fillPoly(m, [np.array(p, dtype=np.int32).reshape(-1, 1, 2)], 1)
    return m


def evaluate_and_draw_test(model: YOLO, imgsz: int) -> list[dict[str, Any]]:
    with open(SPLITS_JSON, "r", encoding="utf-8") as f:
        test_recs = json.load(f)["splits"]["test"]

    ov_dir = Path(r"C:\temp_iopa\rct_test_overlays")
    worst_dir = Path(r"C:\temp_iopa\rct_worst")
    ov_dir.mkdir(parents=True, exist_ok=True)
    worst_dir.mkdir(parents=True, exist_ok=True)

    per_img = []
    for rec in test_recs:
        orig_dir = {"train": "Training", "val": "Validation", "test": "Testing"}[rec["orig_split"]]
        img_p = Path(r"C:\dentrace_runs\datasets\rct_pearl_seg\images\test") / f"{rec['id']}.jpg"
        with open(RCT_ROOT / orig_dir / "Annotations" / f"{rec['id']}.json", "r", encoding="utf-8") as f:
            ann = json.load(f)
        h, w = int(rec["height"]), int(rec["width"])

        gt_t_polys = [t.get("polygon", []) for t in ann.get("treated_teeth", [])]
        gt_f_polys = [rf.get("polygon", []) for t in ann.get("treated_teeth", []) for rf in t.get("fillings", [])]
        gt_t_mask = poly_mask(gt_t_polys, h, w)
        gt_f_mask = poly_mask(gt_f_polys, h, w)

        res = model.predict(source=str(img_p), imgsz=imgsz, conf=0.25, iou=0.5, verbose=False, device=0)[0]
        pred_t_mask = np.zeros((h, w), dtype=np.uint8)
        pred_f_mask = np.zeros((h, w), dtype=np.uint8)
        n_pt, n_pf = 0, 0
        if res.masks is not None and res.boxes is not None:
            cls_ids = res.boxes.cls.cpu().numpy().astype(int)
            for m_poly, cid in zip(res.masks.xy, cls_ids):
                pts = m_poly.astype(np.int32).reshape(-1, 1, 2)
                if len(pts) < 3:
                    continue
                if cid == 0:
                    cv2.fillPoly(pred_t_mask, [pts], 1)
                    n_pt += 1
                elif cid == 1:
                    cv2.fillPoly(pred_f_mask, [pts], 1)
                    n_pf += 1

        def iou_bin(a: np.ndarray, b: np.ndarray) -> float:
            inter = float(np.sum((a > 0) & (b > 0)))
            union = float(np.sum((a > 0) | (b > 0)))
            return inter / union if union > 0 else 1.0

        t_iou = iou_bin(gt_t_mask, pred_t_mask)
        f_iou = iou_bin(gt_f_mask, pred_f_mask)
        per_img.append({
            "id": rec["id"],
            "image_path": str(img_p),
            "n_gt_tooth": len(gt_t_polys),
            "n_pred_tooth": n_pt,
            "n_gt_fill": len(gt_f_polys),
            "n_pred_fill": n_pf,
            "tooth_union_iou": round(t_iou, 4),
            "filling_union_iou": round(f_iou, 4),
            "mean_union_iou": round(0.5 * (t_iou + f_iou), 4),
            "gt_t_polys": gt_t_polys,
            "gt_f_polys": gt_f_polys,
            "res": res,
        })

    def draw_ov(item: dict[str, Any], out_p: Path) -> None:
        img = cv2.imread(item["image_path"])
        for tp in item["gt_t_polys"]:
            if len(tp) >= 3:
                cv2.polylines(img, [np.array(tp, dtype=np.int32).reshape(-1, 1, 2)], True, (0, 220, 0), 2)
        for fp in item["gt_f_polys"]:
            if len(fp) >= 3:
                cv2.polylines(img, [np.array(fp, dtype=np.int32).reshape(-1, 1, 2)], True, (0, 255, 255), 1)
        res = item["res"]
        if res.masks is not None and res.boxes is not None:
            for m_poly, cid in zip(res.masks.xy, res.boxes.cls.cpu().numpy().astype(int)):
                pts = m_poly.astype(np.int32).reshape(-1, 1, 2)
                if len(pts) >= 3:
                    col = (255, 160, 0) if cid == 0 else (255, 0, 220)
                    cv2.polylines(img, [pts], True, col, 2)
        cv2.putText(
            img,
            f"RCT Test #{item['id']} T_IoU={item['tooth_union_iou']:.2f} F_IoU={item['filling_union_iou']:.2f} (GT:green Pred:blue/mag)",
            (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2,
        )
        cv2.imwrite(str(out_p), img)

    step = max(1, len(per_img) // 12)
    for idx, it in enumerate(per_img[::step][:12], start=1):
        draw_ov(it, ov_dir / f"rct_test_{idx:02d}_id{it['id']}.png")

    worst = sorted(per_img, key=lambda x: x["mean_union_iou"])[:10]
    for idx, it in enumerate(worst, start=1):
        draw_ov(it, worst_dir / f"rct_worst_{idx:02d}_id{it['id']}.png")

    return [{k: v for k, v in x.items() if k not in ("gt_t_polys", "gt_f_polys", "res")} for x in worst]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--save_overlays", action="store_true")
    args = parser.parse_args()

    model = YOLO(args.weights)
    res_dict = {}
    for split_name in ["val", "test"]:
        metrics = model.val(data=str(DATA_YAML), split=split_name, imgsz=args.imgsz, batch=8, conf=0.001, iou=0.6, device=0, plots=False, verbose=False, project="C:/dentrace_runs/eval_tmp", name=f"eval_{split_name}", exist_ok=True)
        names = metrics.names
        per_cls = {}
        # Extract class-wise box & mask metrics from ultralytics Metrics
        for idx, cname in names.items():
            bp, br, b50, b5095 = metrics.box.class_result(idx)
            mp, mr, m50, m5095 = metrics.seg.class_result(idx)
            per_cls[cname] = {
                "box_precision": round(float(bp), 4),
                "box_recall": round(float(br), 4),
                "box_mAP50": round(float(b50), 4),
                "box_mAP50_95": round(float(b5095), 4),
                "mask_precision": round(float(mp), 4),
                "mask_recall": round(float(mr), 4),
                "mask_mAP50": round(float(m50), 4),
                "mask_mAP50_95": round(float(m5095), 4),
            }
        res_dict[split_name] = {
            "box_all_mAP50": round(float(metrics.box.map50), 4),
            "box_all_mAP50_95": round(float(metrics.box.map), 4),
            "mask_all_mAP50": round(float(metrics.seg.map50), 4),
            "mask_all_mAP50_95": round(float(metrics.seg.map), 4),
            "per_class": per_cls,
        }

    worst_list = evaluate_and_draw_test(model, args.imgsz) if args.save_overlays else []
    payload = {
        "weights": args.weights,
        "imgsz": args.imgsz,
        "val": res_dict["val"],
        "test": res_dict["test"],
        "worst_10_test_cases": worst_list,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
