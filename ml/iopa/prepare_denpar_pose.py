"""
Phase A — Step 2 Data Prep: Convert DenPAR grouped seed-42 splits into a 5-keypoint
YOLOv8-pose dataset on C:\\dentrace_runs\\datasets\\denpar_pose and verify horizontal-flip
& brightness/contrast augmentations visually.

Keypoints per tooth (kpt_shape: [5, 3]):
  0: cej_left   (x <= tooth_centroid_x)
  1: cej_right  (x >  tooth_centroid_x)
  2: crest_left
  3: crest_right
  4: apex
Symmetric horizontal flip index: flip_idx = [1, 0, 3, 2, 4]
Missing side landmarks use v=0 (x=0, y=0) so YOLOv8-pose masks them in loss computation.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_iopa_datasets as audit  # noqa: E402

SEED = 42
DENPAR_ROOT = audit.DENPAR_ROOT
SPLITS_JSON = Path(r"D:\mini\docs\denpar_splits_seed42.json")
OUT_DS_DIR = Path(r"C:\dentrace_runs\datasets\denpar_pose")
AUG_CHECK_DIR = Path(r"C:\temp_iopa\denpar_aug_check")

KPT_NAMES = ["cej_left", "cej_right", "crest_left", "crest_right", "apex"]
FLIP_IDX = [1, 0, 3, 2, 4]


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except Exception:
        shutil.copy2(src, dst)


def load_coco_polys() -> dict[str, list[np.ndarray]]:
    polys_by_rel: dict[str, list[np.ndarray]] = {}
    for split_dir, inst_fn in [
        ("Training", "coco_format_instances_train.json"),
        ("Validation", "coco_format_instances_valid.json"),
        ("Testing", "coco_format_instances_test.json"),
    ]:
        with open(DENPAR_ROOT / split_dir / "Masks (Tooth-wise)" / inst_fn, "r", encoding="utf-8") as f:
            ci = json.load(f)
        id_to_fn = {im["id"]: im["file_name"] for im in ci.get("images", [])}
        for ann in ci.get("annotations", []):
            fn = id_to_fn.get(ann["image_id"])
            seg = ann.get("segmentation") or []
            if fn and seg and len(seg[0]) >= 6:
                arr = np.array(seg[0], dtype=np.int32).reshape(-1, 2)
                polys_by_rel.setdefault(f"{split_dir}/Images/{fn}", []).append(arr)
    return polys_by_rel


def draw_kpt_overlay(img: np.ndarray, teeth: list[dict[str, Any]], title: str) -> np.ndarray:
    vis = img.copy()
    colors = {
        "cej_left": (0, 220, 0),
        "cej_right": (0, 180, 120),
        "crest_left": (0, 120, 255),
        "crest_right": (255, 160, 0),
        "apex": (255, 0, 220),
    }
    tags = {"cej_left": "CL", "cej_right": "CR", "crest_left": "BL", "crest_right": "BR", "apex": "AP"}
    for t in teeth:
        x1, y1, x2, y2 = [int(round(v)) for v in t["bbox"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (200, 200, 200), 1)
        for kn in KPT_NAMES:
            pt = t.get(kn)
            if pt is not None:
                px, py = int(round(pt[0])), int(round(pt[1]))
                cv2.circle(vis, (px, py), 5, colors[kn], -1)
                cv2.putText(vis, tags[kn], (px + 4, max(14, py - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, colors[kn], 1)
    cv2.putText(vis, title, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return vis


def main() -> None:
    if OUT_DS_DIR.exists():
        shutil.rmtree(OUT_DS_DIR / "labels", ignore_errors=True)
    for split in ["train", "val", "test"]:
        (OUT_DS_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DS_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    with open(SPLITS_JSON, "r", encoding="utf-8") as f:
        splits_data = json.load(f)

    df_meta = pd.read_excel(DENPAR_ROOT / "Characteristics of radiographs included.xlsx")
    meta_by_id = {str(int(r["id"])): r["Arch"] for _, r in df_meta.iterrows()}
    polys_by_rel = load_coco_polys()

    test_gt_records: list[dict[str, Any]] = []
    val_gt_records: list[dict[str, Any]] = []
    split_stats: dict[str, dict[str, int]] = {}
    sample_for_aug: list[tuple[Path, list[dict[str, Any]], int, int, str]] = []

    for split_name in ["train", "val", "test"]:
        recs = splits_data["splits"][split_name]
        n_teeth = 0
        n_vis_kpts = 0
        n_valid_sides = 0
        for rec in recs:
            stem = rec["id"]
            orig_dir = {"train": "Training", "val": "Validation", "test": "Testing"}[rec["orig_split"]]
            img_src = DENPAR_ROOT / rec["rel_image"]
            img_dst = OUT_DS_DIR / "images" / split_name / f"{stem}{img_src.suffix.lower()}"
            link_or_copy(img_src, img_dst)

            with open(DENPAR_ROOT / orig_dir / "Key Points Annotations" / f"{stem}.json", "r", encoding="utf-8") as f:
                kp = json.load(f)
            with open(DENPAR_ROOT / orig_dir / "Bone Level Annotations" / f"{stem}.json", "r", encoding="utf-8") as f:
                bl = json.load(f)

            w, h = int(rec["width"]), int(rec["height"])
            arch = str(meta_by_id.get(stem, "Unknown"))
            polys = polys_by_rel.get(rec["rel_image"], [])
            teeth = audit.pair_denpar_tooth_landmarks(
                kp.get("bboxes", []), polys, kp.get("CEJ_Points", []), kp.get("Apex_Points", []),
                bl.get("Bone_Lines", []), arch, w, h
            )

            lines_out = []
            for t in teeth:
                x1, y1, x2, y2 = t["bbox"]
                x1c, y1c = max(0.0, min(float(w), x1)), max(0.0, min(float(h), y1))
                x2c, y2c = max(0.0, min(float(w), x2)), max(0.0, min(float(h), y2))
                bw, bh = x2c - x1c, y2c - y1c
                if bw < 2.0 or bh < 2.0:
                    continue
                cx = ((x1c + x2c) * 0.5) / w
                cy = ((y1c + y2c) * 0.5) / h
                nw = bw / w
                nh = bh / h

                kpt_parts = []
                for kn in KPT_NAMES:
                    pt = t.get(kn)
                    if pt is not None and 0.0 <= pt[0] <= w and 0.0 <= pt[1] <= h:
                        kpt_parts.append(f"{pt[0]/w:.6f} {pt[1]/h:.6f} 2")
                        n_vis_kpts += 1
                    else:
                        kpt_parts.append("0.000000 0.000000 0")
                lines_out.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f} " + " ".join(kpt_parts))
                n_teeth += 1
                n_valid_sides += sum(1 for sd in t["rbl_sides"].values() if sd["proj_pct"] >= 0 and sd["pct"] <= 100.0)

            lbl_path = OUT_DS_DIR / "labels" / split_name / f"{stem}.txt"
            with open(lbl_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines_out))

            if split_name == "val":
                val_gt_records.append({"id": stem, "image_path": str(img_dst), "width": w, "height": h, "arch": arch, "teeth": teeth})
            elif split_name == "test":
                test_gt_records.append({"id": stem, "image_path": str(img_dst), "width": w, "height": h, "arch": arch, "teeth": teeth})
            if split_name == "train" and len(sample_for_aug) < 40:
                sample_for_aug.append((img_dst, teeth, w, h, stem))

        split_stats[split_name] = {"images": len(recs), "teeth_boxes": n_teeth, "visible_keypoints": n_vis_kpts, "valid_gt_sides": n_valid_sides}

    with open(OUT_DS_DIR / "val_gt.json", "w", encoding="utf-8") as f:
        json.dump(val_gt_records, f, indent=2)
    with open(OUT_DS_DIR / "test_gt.json", "w", encoding="utf-8") as f:
        json.dump(test_gt_records, f, indent=2)

    yaml_text = f"""path: {OUT_DS_DIR.as_posix()}
train: images/train
val: images/val
test: images/test

kpt_shape: [5, 3]
flip_idx: {FLIP_IDX}

names:
  0: tooth
"""
    with open(OUT_DS_DIR / "data.yaml", "w", encoding="utf-8") as f:
        f.write(yaml_text)

    # Save 6 visual augmentation check overlays (orig + horizontal flip w/ swapped keypoints + brightness/contrast)
    AUG_CHECK_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    aug_picks = rng.sample(sample_for_aug, min(6, len(sample_for_aug)))
    for idx, (img_p, teeth, w, h, stem) in enumerate(aug_picks, start=1):
        img = cv2.imread(str(img_p))
        vis_orig = draw_kpt_overlay(img, teeth, f"Original #{stem}")

        # Apply exact horizontal flip with FLIP_IDX = [1, 0, 3, 2, 4] and mild brightness/contrast
        img_flip = cv2.flip(img, 1)
        img_flip = cv2.convertScaleAbs(img_flip, alpha=1.10, beta=-8)
        flipped_teeth = []
        for t in teeth:
            x1, y1, x2, y2 = t["bbox"]
            # Un-swapped horizontal coordinates
            raw_kpts = [t.get(kn) for kn in KPT_NAMES]
            mirrored = [(w - p[0], p[1]) if p is not None else None for p in raw_kpts]
            swapped = {KPT_NAMES[k_i]: mirrored[FLIP_IDX[k_i]] for k_i in range(len(KPT_NAMES))}
            swapped["bbox"] = [w - x2, y1, w - x1, y2]
            flipped_teeth.append(swapped)

        vis_flip = draw_kpt_overlay(img_flip, flipped_teeth, f"H-Flip + Brightness (swapped CL<->CR, BL<->BR)")
        combined = np.hstack([vis_orig, vis_flip])
        cv2.imwrite(str(AUG_CHECK_DIR / f"denpar_aug_verify_{idx:02d}_id{stem}.png"), combined)

    print("DenPAR YOLO-pose dataset ready at:", OUT_DS_DIR)
    print(json.dumps(split_stats, indent=2))
    print("Augmentation verification overlays saved to:", AUG_CHECK_DIR)


if __name__ == "__main__":
    main()
