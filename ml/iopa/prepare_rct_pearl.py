"""
Phase A — Step 3 Data Prep: Prepare RCT-PEARL datasets on C:\\dentrace_runs\\datasets\\:
  1) YOLOv8-seg dataset (C:\\dentrace_runs\\datasets\\rct_pearl_seg) with 2 classes:
       0: treated_tooth
       1: root_filling
     (separated_instruments & missed_canals omitted due to <30 test positives: not measured)
  2) Anatomical ROI multi-attribute crop manifest (C:\\dentrace_runs\\datasets\\rct_pearl_attrs)
     for qualifying attributes (>= 30 positives in BOTH train and test):
       - tooth_coronal_inadequate     (Inadequate vs Adequate on treated_tooth crop)
       - filling_length_inadequate    (!= Correct vs Correct on target-masked tooth crop)
       - filling_lateral_incorrect    (Incorrect vs Correct on target-masked tooth crop)
       - filling_voids_present        (Present vs Absent on target-masked tooth crop)
     Note: preparation_irregularities (27 test < 30), separated_instruments (7 test < 30),
     and missed_canals (4 train / 3 test < 30) are explicitly skipped / recorded as not measured.
  Also saves 6 augmentation verification overlays to C:\\temp_iopa\\rct_aug_check\\.
"""

from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SEED = 42
RCT_ROOT = Path(r"D:\mini\datasets\Dataset")
SPLITS_JSON = Path(r"D:\mini\docs\rct_pearl_splits_seed42.json")
SEG_DIR = Path(r"C:\dentrace_runs\datasets\rct_pearl_seg")
ATTR_DIR = Path(r"C:\dentrace_runs\datasets\rct_pearl_attrs")
AUG_CHECK_DIR = Path(r"C:\temp_iopa\rct_aug_check")


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except Exception:
        shutil.copy2(src, dst)


def poly_to_yolo_seg(cls_id: int, poly: list[list[float]], w: int, h: int) -> str | None:
    if not poly or len(poly) < 3:
        return None
    coords = []
    for pt in poly:
        x = min(1.0, max(0.0, float(pt[0]) / w))
        y = min(1.0, max(0.0, float(pt[1]) / h))
        coords.append(f"{x:.6f} {y:.6f}")
    return f"{cls_id} " + " ".join(coords)


def crop_context_patch(
    img: np.ndarray,
    tooth_poly: list[list[float]],
    tooth_bbox: list[float],
    target_fill_poly: list[list[float]] | None,
    size: int = 224,
) -> np.ndarray:
    """
    Create a 3-channel anatomical context patch centered around the treated tooth (so apex,
    coronal crown, and canal walls remain visible).
      Channel 0 (R/B): grayscale radiograph
      Channel 1: grayscale radiograph softly tinted with target root-filling mask (+35 intensity)
      Channel 2: grayscale radiograph softly tinted with parent treated-tooth mask (+20 intensity)
    Retains ImageNet 3-channel compatibility while disambiguating individual canals in multi-canal molars.
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    x1, y1, x2, y2 = [float(v) for v in tooth_bbox]
    bw, bh = max(x2 - x1, 20.0), max(y2 - y1, 20.0)
    mx, my = 0.14 * bw, 0.10 * bh
    cx1 = max(0, int(round(x1 - mx)))
    cy1 = max(0, int(round(y1 - my)))
    cx2 = min(w, int(round(x2 + mx)))
    cy2 = min(h, int(round(y2 + my)))

    tooth_mask = np.zeros((h, w), dtype=np.uint8)
    if len(tooth_poly) >= 3:
        cv2.fillPoly(tooth_mask, [np.array(tooth_poly, dtype=np.int32).reshape(-1, 1, 2)], 1)

    fill_mask = np.zeros((h, w), dtype=np.uint8)
    if target_fill_poly and len(target_fill_poly) >= 3:
        cv2.fillPoly(fill_mask, [np.array(target_fill_poly, dtype=np.int32).reshape(-1, 1, 2)], 1)

    g_crop = gray[cy1:cy2, cx1:cx2]
    t_crop = tooth_mask[cy1:cy2, cx1:cx2]
    f_crop = fill_mask[cy1:cy2, cx1:cx2]

    # Letterbox to square size x size (preserves apex-to-crown proportions without squashing)
    ch, cw = g_crop.shape
    scale = min(size / max(ch, 1), size / max(cw, 1))
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    g_res = cv2.resize(g_crop, (nw, nh), interpolation=cv2.INTER_AREA)
    t_res = cv2.resize(t_crop, (nw, nh), interpolation=cv2.INTER_NEAREST)
    f_res = cv2.resize(f_crop, (nw, nh), interpolation=cv2.INTER_NEAREST)

    pad_g = np.zeros((size, size), dtype=np.uint8)
    pad_t = np.zeros((size, size), dtype=np.uint8)
    pad_f = np.zeros((size, size), dtype=np.uint8)
    ox = (size - nw) // 2
    oy = (size - nh) // 2
    pad_g[oy:oy + nh, ox:ox + nw] = g_res
    pad_t[oy:oy + nh, ox:ox + nw] = t_res
    pad_f[oy:oy + nh, ox:ox + nw] = f_res

    c0 = pad_g
    c1 = np.clip(pad_g.astype(np.int16) + pad_f.astype(np.int16) * 45, 0, 255).astype(np.uint8)
    c2 = np.clip(pad_g.astype(np.int16) + pad_t.astype(np.int16) * 25, 0, 255).astype(np.uint8)
    return cv2.merge([c0, c1, c2])


def main() -> None:
    shutil.rmtree(SEG_DIR / "labels", ignore_errors=True)
    for sp in ["train", "val", "test"]:
        (SEG_DIR / "images" / sp).mkdir(parents=True, exist_ok=True)
        (SEG_DIR / "labels" / sp).mkdir(parents=True, exist_ok=True)
        (ATTR_DIR / "tooth_crops" / sp).mkdir(parents=True, exist_ok=True)
        (ATTR_DIR / "filling_crops" / sp).mkdir(parents=True, exist_ok=True)

    with open(SPLITS_JSON, "r", encoding="utf-8") as f:
        splits_data = json.load(f)

    seg_stats: dict[str, dict[str, int]] = {}
    tooth_samples: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    fill_samples: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    aug_pool: list[tuple[np.ndarray, list[dict[str, Any]], int, int, str]] = []

    for split_name in ["train", "val", "test"]:
        recs = splits_data["splits"][split_name]
        cnt_t = 0
        cnt_f = 0
        for rec in recs:
            stem = rec["id"]
            orig_dir = {"train": "Training", "val": "Validation", "test": "Testing"}[rec["orig_split"]]
            img_src = RCT_ROOT / rec["rel_image"]
            img_dst = SEG_DIR / "images" / split_name / f"{stem}{img_src.suffix.lower()}"
            link_or_copy(img_src, img_dst)

            with open(RCT_ROOT / orig_dir / "Annotations" / f"{stem}.json", "r", encoding="utf-8") as f:
                ann = json.load(f)
            w, h = int(rec["width"]), int(rec["height"])
            img_bgr = cv2.imread(str(img_src))

            seg_lines = []
            for ti, t in enumerate(ann.get("treated_teeth", [])):
                sline = poly_to_yolo_seg(0, t.get("polygon", []), w, h)
                if sline:
                    seg_lines.append(sline)
                    cnt_t += 1

                # Tooth-level coronal restoration crop
                cr_lbl = (t.get("labels") or {}).get("coronal_restoration", "Adequate")
                cr_y = 1 if cr_lbl == "Inadequate" else 0
                t_crop = crop_context_patch(img_bgr, t.get("polygon", []), t.get("bbox", [0, 0, w, h]), None, 224)
                t_crop_path = ATTR_DIR / "tooth_crops" / split_name / f"{stem}_t{ti+1}.png"
                cv2.imwrite(str(t_crop_path), t_crop)
                tooth_samples[split_name].append({
                    "image_id": stem,
                    "tooth_id": int(t.get("tooth_id", ti + 1)),
                    "crop_path": str(t_crop_path),
                    "coronal_inadequate": cr_y,
                })

                # Filling-level segmentation + quality crops
                for fi, rf in enumerate(t.get("fillings", [])):
                    fline = poly_to_yolo_seg(1, rf.get("polygon", []), w, h)
                    if fline:
                        seg_lines.append(fline)
                        cnt_f += 1

                    fl = rf.get("labels") or {}
                    ol = fl.get("obturation_length", "Correct")
                    la = fl.get("lateral_adaptation", "Correct")
                    vo = fl.get("voids", "Absent")
                    f_crop = crop_context_patch(img_bgr, t.get("polygon", []), t.get("bbox", [0, 0, w, h]), rf.get("polygon", []), 224)
                    f_crop_path = ATTR_DIR / "filling_crops" / split_name / f"{stem}_t{ti+1}_f{fi+1}.png"
                    cv2.imwrite(str(f_crop_path), f_crop)
                    fill_samples[split_name].append({
                        "image_id": stem,
                        "tooth_id": int(t.get("tooth_id", ti + 1)),
                        "filling_id": int(rf.get("filling_id", fi + 1)),
                        "crop_path": str(f_crop_path),
                        "length_inadequate": 0 if ol == "Correct" else 1,
                        "underfilled": 1 if ol == "Underfilled" else 0,
                        "lateral_incorrect": 1 if la == "Incorrect" else 0,
                        "voids_present": 1 if vo == "Present" else 0,
                        "raw_obturation_length": ol,
                    })

            with open(SEG_DIR / "labels" / split_name / f"{stem}.txt", "w", encoding="utf-8") as f:
                f.write("\n".join(seg_lines))

            if split_name == "train" and len(aug_pool) < 40:
                aug_pool.append((img_bgr, ann.get("treated_teeth", []), w, h, stem))

        seg_stats[split_name] = {"images": len(recs), "treated_tooth": cnt_t, "root_filling": cnt_f}

    yaml_text = f"""path: {SEG_DIR.as_posix()}
train: images/train
val: images/val
test: images/test

names:
  0: treated_tooth
  1: root_filling
"""
    with open(SEG_DIR / "data.yaml", "w", encoding="utf-8") as f:
        f.write(yaml_text)

    with open(ATTR_DIR / "manifest.json", "w", encoding="utf-8") as f:
        json.dump({"tooth_samples": tooth_samples, "filling_samples": fill_samples}, f, indent=2)

    # Save 6 augmentation check overlays (hflip + mild brightness/contrast for seg polygons)
    AUG_CHECK_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    for idx, (img_bgr, teeth, w, h, stem) in enumerate(rng.sample(aug_pool, min(6, len(aug_pool))), start=1):
        v_orig = img_bgr.copy()
        v_flip = cv2.convertScaleAbs(cv2.flip(img_bgr, 1), alpha=1.10, beta=-8)
        for t in teeth:
            tp = np.array(t["polygon"], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(v_orig, [tp], True, (255, 190, 60), 2)
            tp_f = tp.copy()
            tp_f[:, :, 0] = w - tp_f[:, :, 0]
            cv2.polylines(v_flip, [tp_f], True, (255, 190, 60), 2)
            for rf in t.get("fillings", []):
                fp = np.array(rf["polygon"], dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(v_orig, [fp], True, (0, 230, 120), 2)
                fp_f = fp.copy()
                fp_f[:, :, 0] = w - fp_f[:, :, 0]
                cv2.polylines(v_flip, [fp_f], True, (0, 230, 120), 2)
        cv2.putText(v_orig, f"RCT-PEARL #{stem}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(v_flip, "H-Flip + Brightness/Contrast", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.imwrite(str(AUG_CHECK_DIR / f"rct_aug_verify_{idx:02d}_id{stem}.png"), np.hstack([v_orig, v_flip]))

    print("RCT-PEARL seg dataset ready:", SEG_DIR, json.dumps(seg_stats))
    print("RCT-PEARL attribute crops ready:", ATTR_DIR,
          {k: len(v) for k, v in tooth_samples.items()},
          {k: len(v) for k, v in fill_samples.items()})


if __name__ == "__main__":
    main()
