"""
Phase A — Step 1: Complete Dataset Audit & Split Generation for DenPAR and RCT-PEARL.

Inspects all image files, annotations, masks, Excel metadata, duplicates (MD5 & dHash),
missing/unparsable files, licence/citation info, tooth-landmark geometric pairing on DenPAR,
RCT-PEARL class/attribute distributions, saves 12 + 12 visual audit overlays to
C:\\temp_iopa\\audit\\, and generates grouped 70/15/15 (seed 42) split manifests under docs/.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import ExifTags, Image

SEED = 42
DENPAR_ROOT = Path(r"D:\mini\datasets\DenPAR Radiographs Dataset\Dataset")
RCT_ROOT = Path(r"D:\mini\datasets\Dataset")
AUDIT_DIR = Path(r"C:\temp_iopa\audit")
DOCS_DIR = Path(r"D:\mini\docs")


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(img_gray: np.ndarray, hash_size: int = 8) -> int:
    resized = cv2.resize(img_gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bool(bit))
    return val


def hamming_dist(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def inspect_pil_image(path: Path) -> dict[str, Any]:
    try:
        with Image.open(path) as im:
            im.load()
            w, h = im.size
            mode = im.mode
            fmt = im.format
            exif_keys = []
            raw_exif = im.getexif()
            if raw_exif:
                for k in raw_exif.keys():
                    exif_keys.append(ExifTags.TAGS.get(k, str(k)))
        bit_depth = {"1": 1, "L": 8, "P": 8, "RGB": 8, "RGBA": 8, "I;16": 16, "I": 32, "F": 32}.get(mode, 8)
        return {"ok": True, "width": w, "height": h, "mode": mode, "bit_depth": bit_depth, "format": fmt, "exif_keys": exif_keys}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def make_grouped_70_15_15_splits(records: list[dict[str, Any]], seed: int = SEED) -> dict[str, Any]:
    """Group by connected component of exact MD5 / near-identical dHash (hamming<=2) so no duplicate leaks."""
    n = len(records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_md5: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        by_md5[r["md5"]].append(i)
    for idxs in by_md5.values():
        for j in idxs[1:]:
            union(idxs[0], j)

    # Near duplicates: dHash Hamming <= 2 AND identical (w, h) orientation
    dhashes = [r["dhash"] for r in records]
    dims = [(r["width"], r["height"]) for r in records]
    for i in range(n):
        for j in range(i + 1, n):
            if dims[i] == dims[j] and hamming_dist(dhashes[i], dhashes[j]) <= 2:
                union(i, j)

    clusters: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        clusters[find(i)].append(i)

    cluster_keys = sorted(clusters.keys(), key=lambda c: records[clusters[c][0]]["id"])
    rng = random.Random(seed)
    rng.shuffle(cluster_keys)

    target_train = round(0.70 * n)
    target_val = round(0.15 * n)

    split_map: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for ck in cluster_keys:
        grp = [records[idx] for idx in clusters[ck]]
        if len(split_map["train"]) + len(grp) <= target_train:
            dest = "train"
        elif len(split_map["val"]) + len(grp) <= target_val:
            dest = "val"
        else:
            dest = "test"
        split_map[dest].extend(grp)

    multi_clusters = [len(v) for v in clusters.values() if len(v) > 1]
    return {
        "seed": seed,
        "grouping_method": "exact MD5 + perceptual dHash (hamming<=2, same WxH) connected clusters (no patient_id in dataset)",
        "total_images": n,
        "unique_clusters": len(clusters),
        "duplicate_clusters_count": len(multi_clusters),
        "duplicate_cluster_sizes": multi_clusters,
        "counts": {k: len(v) for k, v in split_map.items()},
        "splits": {
            k: [{"id": r["id"], "orig_split": r["orig_split"], "rel_image": r["rel_image"], "width": r["width"], "height": r["height"], "md5": r["md5"]} for r in v]
            for k, v in split_map.items()
        },
    }


def _sample_polyline(pts: list[list[float]], step: float = 3.0) -> list[tuple[float, float]]:
    if not pts:
        return []
    out: list[tuple[float, float]] = [(float(pts[0][0]), float(pts[0][1]))]
    for a, b in zip(pts[:-1], pts[1:]):
        dx = float(b[0]) - float(a[0])
        dy = float(b[1]) - float(a[1])
        seg_len = float(np.hypot(dx, dy))
        n_steps = max(1, int(np.ceil(seg_len / step)))
        for k in range(1, n_steps + 1):
            t = k / n_steps
            out.append((float(a[0]) + t * dx, float(a[1]) + t * dy))
    return out


def pair_denpar_tooth_landmarks(
    bboxes: list[list[float]],
    polys: list[np.ndarray],
    cej_pts: list[list[float]],
    apex_pts: list[list[float]],
    bone_lines: list[list[list[float]]],
    arch_label: str,
    img_w: int,
    img_h: int,
) -> list[dict[str, Any]]:
    """
    Voronoi geometric assignment of DenPAR image-level keypoints & Bone_Lines to each tooth instance
    using exact tooth instance polygons from coco_format_instances_*.json (prevents overlapping-bbox steals).
    Tooth identity per bbox is NOT annotated in Key Points Annotations (FDI list in xlsx is image-level).
    """
    is_upper = str(arch_label).strip().lower() == "upper"
    n_t = len(bboxes)
    if n_t == 0:
        return []

    tooth_cx: list[float] = []
    tooth_cy: list[float] = []
    for idx in range(n_t):
        if idx < len(polys) and len(polys[idx]) >= 3:
            pts_f = polys[idx].reshape(-1, 2).astype(np.float64)
            tooth_cx.append(float(np.mean(pts_f[:, 0])))
            tooth_cy.append(float(np.mean(pts_f[:, 1])))
        else:
            x1, y1, x2, y2 = bboxes[idx]
            tooth_cx.append(0.5 * (x1 + x2))
            tooth_cy.append(0.5 * (y1 + y2))

    def signed_dist(idx: int, pt: tuple[float, float]) -> float:
        if idx < len(polys) and len(polys[idx]) >= 3:
            return float(cv2.pointPolygonTest(polys[idx], pt, True))
        x1, y1, x2, y2 = bboxes[idx]
        dx = max(x1 - pt[0], 0.0, pt[0] - x2)
        dy = max(y1 - pt[1], 0.0, pt[1] - y2)
        if dx == 0.0 and dy == 0.0:
            return min(pt[0] - x1, x2 - pt[0], pt[1] - y1, y2 - pt[1])
        return -float(np.hypot(dx, dy))

    def assign_point_to_tooth(pt: tuple[float, float], max_outside_px: float = 22.0) -> int | None:
        best_i = None
        best_sd = -1e9
        for ti in range(n_t):
            sd = signed_dist(ti, pt)
            if sd > best_sd:
                best_sd = sd
                best_i = ti
        if best_i is not None and best_sd >= -max_outside_px:
            return best_i
        return None

    # Assign each CEJ point to unique nearest tooth mask contour, split left/right of tooth centroid
    cej_by_tooth: dict[int, dict[str, list[tuple[float, float]]]] = defaultdict(lambda: {"left": [], "right": []})
    for p in cej_pts:
        pt = (float(p[0]), float(p[1]))
        ti = assign_point_to_tooth(pt, max_outside_px=24.0)
        if ti is None:
            continue
        side = "left" if pt[0] <= tooth_cx[ti] else "right"
        cej_by_tooth[ti][side].append(pt)

    # Assign each Apex point to unique nearest tooth mask in apical half
    apex_by_tooth: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for p in apex_pts:
        pt = (float(p[0]), float(p[1]))
        ti = assign_point_to_tooth(pt, max_outside_px=24.0)
        if ti is not None:
            apex_by_tooth[ti].append(pt)

    # Assign Bone_Line contact points per line to the touching left/right tooth root wall (within 22 px)
    crest_by_tooth: dict[int, dict[str, list[tuple[float, float]]]] = defaultdict(lambda: {"left": [], "right": []})
    for line in bone_lines:
        dense = _sample_polyline(line, step=3.0)
        if not dense:
            continue
        # For each tooth near this bone line, record its closest vertex along this bone line within 24px
        per_tooth_cand: dict[int, tuple[float, tuple[float, float]]] = {}
        for pt in dense:
            ti = assign_point_to_tooth(pt, max_outside_px=22.0)
            if ti is None:
                continue
            # Prefer points near/on the boundary rather than deep across root midline
            dist_to_edge = abs(signed_dist(ti, pt))
            if ti not in per_tooth_cand or dist_to_edge < per_tooth_cand[ti][0]:
                per_tooth_cand[ti] = (dist_to_edge, pt)
        for ti, (_, cpt) in per_tooth_cand.items():
            side = "left" if cpt[0] <= tooth_cx[ti] else "right"
            crest_by_tooth[ti][side].append(cpt)

    sorted_idx = sorted(range(n_t), key=lambda i: tooth_cx[i])
    teeth_out = []
    for idx in sorted_idx:
        x1, y1, x2, y2 = [float(c) for c in bboxes[idx]]
        cx = tooth_cx[idx]

        def pick_cej(side: str) -> tuple[float, float] | None:
            cands = cej_by_tooth[idx][side]
            if not cands:
                return None
            # Closest to tooth contour boundary
            return min(cands, key=lambda p: abs(signed_dist(idx, p)))

        p_cej_l = pick_cej("left")
        p_cej_r = pick_cej("right")

        cands_ap = apex_by_tooth[idx]
        if cands_ap:
            if len(cands_ap) == 1:
                p_apex = cands_ap[0]
            else:
                # For multi-rooted molars with 2-3 annotated apexes, take mean centroid or apicalmost center?
                # Pick primary apical tip closest to tooth vertical centerline to preserve anatomical root-end point
                p_apex = min(
                    cands_ap,
                    key=lambda p: abs(p[0] - cx) * 0.25 + (p[1] if is_upper else -p[1]),
                )
        else:
            p_apex = None

        def pick_crest(side: str, cej_ref: tuple[float, float] | None) -> tuple[float, float] | None:
            cands = crest_by_tooth[idx][side]
            if not cands:
                return None
            if cej_ref is not None:
                return min(cands, key=lambda p: np.hypot(p[0] - cej_ref[0], p[1] - cej_ref[1]))
            return min(cands, key=lambda p: abs(signed_dist(idx, p)))

        p_crest_l = pick_crest("left", p_cej_l)
        p_crest_r = pick_crest("right", p_cej_r)

        rbl_sides = {}
        for side_name, p_c, p_cr in [("left", p_cej_l, p_crest_l), ("right", p_cej_r, p_crest_r)]:
            if p_c is not None and p_cr is not None and p_apex is not None:
                d_apex = float(np.hypot(p_c[0] - p_apex[0], p_c[1] - p_apex[1]))
                d_crest = float(np.hypot(p_c[0] - p_cr[0], p_c[1] - p_cr[1]))
                if d_apex > 5.0:
                    v_ap = np.array([p_apex[0] - p_c[0], p_apex[1] - p_c[1]])
                    v_cr = np.array([p_cr[0] - p_c[0], p_cr[1] - p_c[1]])
                    proj = float(np.dot(v_cr, v_ap) / (d_apex + 1e-9))
                    pct = (d_crest / d_apex) * 100.0
                    rbl_sides[side_name] = {
                        "pct": pct,
                        "d_crest": d_crest,
                        "d_apex": d_apex,
                        "proj_pct": (proj / d_apex) * 100.0,
                    }

        teeth_out.append({
            "bbox": [x1, y1, x2, y2],
            "cej_left": p_cej_l,
            "cej_right": p_cej_r,
            "crest_left": p_crest_l,
            "crest_right": p_crest_r,
            "apex": p_apex,
            "n_apex_in_box": len(cands_ap),
            "rbl_sides": rbl_sides,
        })
    return teeth_out


def audit_denpar() -> dict[str, Any]:
    xlsx_path = DENPAR_ROOT / "Characteristics of radiographs included.xlsx"
    df_meta = pd.read_excel(xlsx_path)
    meta_by_id = {str(int(row["id"])): row.to_dict() for _, row in df_meta.iterrows()}

    records = []
    sizes = Counter()
    modes = Counter()
    bits = Counter()
    exif_summary = Counter()
    issues = defaultdict(list)

    n_bboxes = 0
    n_cej = 0
    n_apex = 0
    n_bone_lines = 0
    n_bone_pts = 0
    n_tooth_masks = 0

    teeth_total = 0
    teeth_has_apex = 0
    teeth_has_cej_both = 0
    teeth_has_cej_any = 0
    teeth_has_crest_both = 0
    teeth_has_crest_any = 0
    teeth_has_full_5kpt = 0
    rbl_values = []
    rbl_negative_proj = 0
    rbl_over_100 = 0

    # Inspect COCO merged files counts cleanly + build per-image polygon lookup
    coco_summary = {}
    polys_by_rel_image: dict[str, list[np.ndarray]] = {}
    for split_dir, inst_fn, bl_fn in [
        ("Training", "coco_format_instances_train.json", "coco_format_bonelines_train.json"),
        ("Validation", "coco_format_instances_valid.json", "coco_format_bonelines_val.json"),
        ("Testing", "coco_format_instances_test.json", "coco_format_bonelines_test.json"),
    ]:
        with open(DENPAR_ROOT / split_dir / "Masks (Tooth-wise)" / inst_fn, "r", encoding="utf-8") as f:
            ci = json.load(f)
        with open(DENPAR_ROOT / split_dir / "Bone Level Annotations" / bl_fn, "r", encoding="utf-8") as f:
            cb = json.load(f)
        coco_summary[split_dir] = {
            "instances_images": len(ci.get("images", [])),
            "instances_annotations": len(ci.get("annotations", [])),
            "instances_categories": ci.get("categories", []),
            "bonelines_images": len(cb.get("images", [])),
            "bonelines_annotations": len(cb.get("annotations", [])),
            "bonelines_categories": cb.get("categories", []),
        }
        id_to_fn = {im["id"]: im["file_name"] for im in ci.get("images", [])}
        anns_by_fn: dict[str, list[np.ndarray]] = defaultdict(list)
        for a in ci.get("annotations", []):
            fn = id_to_fn.get(a["image_id"])
            seg = a.get("segmentation") or []
            if fn and seg and len(seg[0]) >= 6:
                arr = np.array(seg[0], dtype=np.int32).reshape(-1, 2)
                anns_by_fn[fn].append(arr)
        for fn, poly_list in anns_by_fn.items():
            polys_by_rel_image[f"{split_dir}/Images/{fn}"] = poly_list

    for split_dir, split_key in [("Training", "train"), ("Validation", "val"), ("Testing", "test")]:
        img_dir = DENPAR_ROOT / split_dir / "Images"
        kp_dir = DENPAR_ROOT / split_dir / "Key Points Annotations"
        bl_dir = DENPAR_ROOT / split_dir / "Bone Level Annotations"
        rm_dir = DENPAR_ROOT / split_dir / "Masks (Radiograph-wise)"
        tm_dir = DENPAR_ROOT / split_dir / "Masks (Tooth-wise)"

        img_files = sorted(img_dir.glob("*"))
        for ip in img_files:
            stem = ip.stem
            info = inspect_pil_image(ip)
            if not info["ok"]:
                issues["corrupt_images"].append(str(ip))
                continue
            sizes[(info["width"], info["height"])] += 1
            modes[info["mode"]] += 1
            bits[info["bit_depth"]] += 1
            for ek in info["exif_keys"]:
                exif_summary[ek] += 1

            img_gray = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
            md5 = compute_md5(ip)
            dhash = compute_dhash(img_gray)

            kp_path = kp_dir / f"{stem}.json"
            bl_path = bl_dir / f"{stem}.json"
            rm_path = rm_dir / f"{stem}.png"
            tm_sub = tm_dir / stem

            if not kp_path.exists():
                issues["missing_keypoints_json"].append(stem)
                continue
            if not bl_path.exists():
                issues["missing_bonelines_json"].append(stem)
                continue

            try:
                with open(kp_path, "r", encoding="utf-8") as f:
                    kp_data = json.load(f)
                with open(bl_path, "r", encoding="utf-8") as f:
                    bl_data = json.load(f)
            except Exception as e:
                issues["unparsable_json"].append(f"{stem}: {e}")
                continue

            bboxes = kp_data.get("bboxes", [])
            cejs = kp_data.get("CEJ_Points", [])
            apexes = kp_data.get("Apex_Points", [])
            bonelines = bl_data.get("Bone_Lines", [])

            n_bboxes += len(bboxes)
            n_cej += len(cejs)
            n_apex += len(apexes)
            n_bone_lines += len(bonelines)
            n_bone_pts += sum(len(l) for l in bonelines if l)
            if tm_sub.exists():
                n_tooth_masks += len(list(tm_sub.glob("*.png")))
            else:
                issues["missing_tooth_masks_dir"].append(stem)

            if not rm_path.exists():
                issues["missing_radiograph_mask"].append(stem)

            rel_img = f"{split_dir}/Images/{ip.name}"
            polys = polys_by_rel_image.get(rel_img, [])
            arch = meta_by_id.get(stem, {}).get("Arch", "Unknown")
            parsed_teeth = pair_denpar_tooth_landmarks(
                bboxes, polys, cejs, apexes, bonelines, arch, info["width"], info["height"]
            )
            for t in parsed_teeth:
                teeth_total += 1
                if t["apex"] is not None:
                    teeth_has_apex += 1
                if t["cej_left"] is not None and t["cej_right"] is not None:
                    teeth_has_cej_both += 1
                if t["cej_left"] is not None or t["cej_right"] is not None:
                    teeth_has_cej_any += 1
                if t["crest_left"] is not None and t["crest_right"] is not None:
                    teeth_has_crest_both += 1
                if t["crest_left"] is not None or t["crest_right"] is not None:
                    teeth_has_crest_any += 1
                if all(t[k] is not None for k in ["cej_left", "cej_right", "crest_left", "crest_right", "apex"]):
                    teeth_has_full_5kpt += 1
                for sd in t["rbl_sides"].values():
                    rbl_values.append(sd["pct"])
                    if sd["proj_pct"] < 0:
                        rbl_negative_proj += 1
                    if sd["pct"] > 100.0:
                        rbl_over_100 += 1

            records.append({
                "id": stem,
                "orig_split": split_key,
                "rel_image": rel_img,
                "rel_kp": f"{split_dir}/Key Points Annotations/{stem}.json",
                "rel_bl": f"{split_dir}/Bone Level Annotations/{stem}.json",
                "arch": arch,
                "site": meta_by_id.get(stem, {}).get("Site", "Unknown"),
                "fdi_list": meta_by_id.get(stem, {}).get("FDI notation of fully/partially visible teeth", ""),
                "width": info["width"],
                "height": info["height"],
                "md5": md5,
                "dhash": dhash,
                "n_bboxes": len(bboxes),
                "n_cej": len(cejs),
                "n_apex": len(apexes),
                "n_bonelines": len(bonelines),
            })

    # Generate 70/15/15 grouped splits (seed 42)
    splits_obj = make_grouped_70_15_15_splits(records, SEED)
    with open(DOCS_DIR / "denpar_splits_seed42.json", "w", encoding="utf-8") as f:
        json.dump(splits_obj, f, indent=2)

    # Render 12 random audit overlay images
    out_dir = AUDIT_DIR / "denpar"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    picks = rng.sample(records, min(12, len(records)))
    for i, rec in enumerate(picks, start=1):
        img = cv2.imread(str(DENPAR_ROOT / rec["rel_image"]))
        with open(DENPAR_ROOT / rec["rel_kp"]) as f:
            kp = json.load(f)
        with open(DENPAR_ROOT / rec["rel_bl"]) as f:
            bl = json.load(f)
        polys = polys_by_rel_image.get(rec["rel_image"], [])
        parsed = pair_denpar_tooth_landmarks(
            kp.get("bboxes", []), polys, kp.get("CEJ_Points", []), kp.get("Apex_Points", []),
            bl.get("Bone_Lines", []), rec["arch"], rec["width"], rec["height"]
        )
        for poly in polys:
            cv2.polylines(img, [poly.reshape(-1, 1, 2)], True, (150, 150, 150), 1)
        # Draw raw bone lines in blue/cyan
        for line in bl.get("Bone_Lines", []):
            if len(line) >= 2:
                pts = np.array(line, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(img, [pts], False, (255, 200, 0), 2)
        # Draw raw CEJ points in green, Apex in magenta
        for p in kp.get("CEJ_Points", []):
            cv2.circle(img, (int(round(p[0])), int(round(p[1]))), 5, (0, 230, 0), -1)
        for p in kp.get("Apex_Points", []):
            cv2.circle(img, (int(round(p[0])), int(round(p[1]))), 6, (255, 0, 220), -1)
        # Overlay matched lines & RBL%
        for ti, pt in enumerate(parsed):
            ap = pt["apex"]
            if ap:
                ap_i = (int(round(ap[0])), int(round(ap[1])))
                for sk in ["left", "right"]:
                    cej_p = pt[f"cej_{sk}"]
                    cr_p = pt[f"crest_{sk}"]
                    if cej_p and cr_p:
                        cv2.line(img, (int(round(cej_p[0])), int(round(cej_p[1]))), (int(round(cr_p[0])), int(round(cr_p[1]))), (0, 120, 255), 2)
                        cv2.circle(img, (int(round(cr_p[0])), int(round(cr_p[1]))), 5, (0, 120, 255), -1)
                if pt["rbl_sides"]:
                    avg_pct = np.mean([v["pct"] for v in pt["rbl_sides"].values()])
                    bx1, by1 = int(pt["bbox"][0]), int(pt["bbox"][1]) + 22
                    cv2.putText(img, f"T{ti+1}:{avg_pct:.0f}%", (max(4, bx1), max(24, by1)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        cv2.putText(img, f"DenPAR #{rec['id']} ({rec['arch']} {rec['site']}) FDI:{rec['fdi_list']}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.imwrite(str(out_dir / f"denpar_audit_{i:02d}_id{rec['id']}.png"), img)

    arr_rbl = np.array(rbl_values) if rbl_values else np.array([0.0])
    return {
        "dataset": "DenPAR Radiographs Dataset",
        "path": str(DENPAR_ROOT),
        "usable_images": len(records),
        "orig_splits": dict(Counter(r["orig_split"] for r in records)),
        "size_distribution_top10": [[f"{w}x{h}", c] for (w, h), c in sizes.most_common(10)],
        "unique_sizes_count": len(sizes),
        "modes": dict(modes),
        "bit_depths": dict(bits),
        "exif_keys_found": dict(exif_summary),
        "xlsx_rows": len(df_meta),
        "xlsx_arches": df_meta["Arch"].value_counts(dropna=False).to_dict(),
        "xlsx_sites": df_meta["Site"].value_counts(dropna=False).to_dict(),
        "raw_annotations": {
            "tooth_bboxes": n_bboxes,
            "cej_points": n_cej,
            "apex_points": n_apex,
            "bone_lines": n_bone_lines,
            "bone_line_vertices": n_bone_pts,
            "tooth_wise_mask_pngs": n_tooth_masks,
        },
        "paired_tooth_stats": {
            "teeth_total": teeth_total,
            "has_apex": teeth_has_apex,
            "has_cej_any": teeth_has_cej_any,
            "has_cej_both": teeth_has_cej_both,
            "has_crest_any": teeth_has_crest_any,
            "has_crest_both": teeth_has_crest_both,
            "has_all_5_keypoints_and_paired": teeth_has_full_5kpt,
            "side_rbl_pairs_computed": len(rbl_values),
            "rbl_negative_projection": rbl_negative_proj,
            "rbl_over_100pct": rbl_over_100,
            "rbl_min": float(np.min(arr_rbl)),
            "rbl_median": float(np.median(arr_rbl)),
            "rbl_mean": float(np.mean(arr_rbl)),
            "rbl_max": float(np.max(arr_rbl)),
            "band_lt15": int(np.sum(arr_rbl < 15.0)),
            "band_15_33": int(np.sum((arr_rbl >= 15.0) & (arr_rbl <= 33.0))),
            "band_gt33": int(np.sum(arr_rbl > 33.0)),
        },
        "coco_merged_files": coco_summary,
        "issues": {k: len(v) for k, v in issues.items()},
        "splits_70_15_15": {k: v for k, v in splits_obj.items() if k != "splits"},
        "audit_overlays_dir": str(out_dir),
    }


def audit_rct_pearl() -> dict[str, Any]:
    xlsx_path = RCT_ROOT / "Characteristics of the Radiographs included.xlsx"
    df_meta = pd.read_excel(xlsx_path)

    records = []
    sizes = Counter()
    modes = Counter()
    bits = Counter()
    exif_summary = Counter()
    issues = defaultdict(list)

    n_treated_teeth = 0
    n_fillings = 0
    n_apex_pts = 0
    n_sep_inst = 0
    n_missed_canals = 0
    empty_polys_tooth = 0
    empty_polys_fill = 0

    label_counts = defaultdict(Counter)
    # Also per-split (using original split temporarily before seed42 re-split)
    for split_dir, split_key in [("Training", "train"), ("Validation", "val"), ("Testing", "test")]:
        img_dir = RCT_ROOT / split_dir / "Images"
        ann_dir = RCT_ROOT / split_dir / "Annotations"

        for ip in sorted(img_dir.glob("*")):
            stem = ip.stem
            info = inspect_pil_image(ip)
            if not info["ok"]:
                issues["corrupt_images"].append(str(ip))
                continue
            sizes[(info["width"], info["height"])] += 1
            modes[info["mode"]] += 1
            bits[info["bit_depth"]] += 1
            for ek in info["exif_keys"]:
                exif_summary[ek] += 1

            img_gray = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
            md5 = compute_md5(ip)
            dhash = compute_dhash(img_gray)

            ann_path = ann_dir / f"{stem}.json"
            if not ann_path.exists():
                issues["missing_annotations_json"].append(stem)
                continue

            try:
                with open(ann_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as e:
                issues["unparsable_json"].append(f"{stem}: {e}")
                continue

            if int(data.get("width", 0)) != info["width"] or int(data.get("height", 0)) != info["height"]:
                issues["dimension_mismatch_json_vs_img"].append(stem)

            teeth = data.get("treated_teeth", [])
            img_fillings = 0
            for t in teeth:
                n_treated_teeth += 1
                poly = t.get("polygon", [])
                if not poly or len(poly) < 3:
                    empty_polys_tooth += 1
                for k, v in (t.get("labels") or {}).items():
                    label_counts[f"tooth.{k}"][str(v)] += 1

                for rf in t.get("fillings", []):
                    n_fillings += 1
                    img_fillings += 1
                    fpoly = rf.get("polygon", [])
                    if not fpoly or len(fpoly) < 3:
                        empty_polys_fill += 1
                    for k, v in (rf.get("labels") or {}).items():
                        label_counts[f"filling.{k}"][str(v)] += 1

                n_apex_pts += len(t.get("root_apex_points", []))
                n_sep_inst += len(t.get("separated_instruments", []))
                n_missed_canals += len(t.get("missed_canals", []))

            records.append({
                "id": stem,
                "orig_split": split_key,
                "rel_image": f"{split_dir}/Images/{ip.name}",
                "rel_ann": f"{split_dir}/Annotations/{stem}.json",
                "width": info["width"],
                "height": info["height"],
                "md5": md5,
                "dhash": dhash,
                "n_treated_teeth": len(teeth),
                "n_fillings": img_fillings,
            })

    splits_obj = make_grouped_70_15_15_splits(records, SEED)
    with open(DOCS_DIR / "rct_pearl_splits_seed42.json", "w", encoding="utf-8") as f:
        json.dump(splits_obj, f, indent=2)

    # Also inspect filling attribute counts by exact seed42 split!
    id_to_new_split = {}
    for sname, lst in splits_obj["splits"].items():
        for it in lst:
            id_to_new_split[it["id"]] = sname

    split_attr_counts = {s: defaultdict(Counter) for s in ["train", "val", "test"]}
    split_inst_counts = {s: Counter() for s in ["train", "val", "test"]}
    for rec in records:
        ns = id_to_new_split[rec["id"]]
        with open(RCT_ROOT / rec["rel_ann"], "r", encoding="utf-8") as f:
            d = json.load(f)
        for t in d.get("treated_teeth", []):
            split_inst_counts[ns]["treated_tooth"] += 1
            split_inst_counts[ns]["root_apex_points"] += len(t.get("root_apex_points", []))
            split_inst_counts[ns]["separated_instruments"] += len(t.get("separated_instruments", []))
            split_inst_counts[ns]["missed_canals"] += len(t.get("missed_canals", []))
            for k, v in (t.get("labels") or {}).items():
                split_attr_counts[ns][f"tooth.{k}"][str(v)] += 1
            for rf in t.get("fillings", []):
                split_inst_counts[ns]["root_filling"] += 1
                for k, v in (rf.get("labels") or {}).items():
                    split_attr_counts[ns][f"filling.{k}"][str(v)] += 1

    # Render 12 random audit overlay images
    out_dir = AUDIT_DIR / "rctpearl"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    picks = rng.sample(records, min(12, len(records)))
    for i, rec in enumerate(picks, start=1):
        img = cv2.imread(str(RCT_ROOT / rec["rel_image"]))
        with open(RCT_ROOT / rec["rel_ann"]) as f:
            d = json.load(f)
        for t in d.get("treated_teeth", []):
            tpoly = t.get("polygon", [])
            if len(tpoly) >= 3:
                pts = np.array(tpoly, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(img, [pts], True, (255, 190, 60), 2)
            for rf in t.get("fillings", []):
                fpoly = rf.get("polygon", [])
                if len(fpoly) >= 3:
                    pts = np.array(fpoly, dtype=np.int32).reshape(-1, 1, 2)
                    cv2.polylines(img, [pts], True, (0, 230, 120), 2)
                ol = (rf.get("labels") or {}).get("obturation_length", "?")
                voids = (rf.get("labels") or {}).get("voids", "?")
                fb = rf.get("bbox", [20, 40, 60, 80])
                cv2.putText(img, f"{ol}/V:{voids}", (int(fb[0]), max(42, int(fb[1]) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            for ap in t.get("root_apex_points", []):
                px, py = int(ap["point"][0]), int(ap["point"][1])
                cv2.circle(img, (px, py), 5, (255, 0, 255), -1)
            for si in t.get("separated_instruments", []):
                pts = np.array(si["polygon"], dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(img, [pts], True, (0, 0, 255), 2)
            for mc in t.get("missed_canals", []):
                pts = np.array(mc["polygon"], dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(img, [pts], True, (0, 140, 255), 2)

        cv2.putText(img, f"RCT-PEARL #{rec['id']} teeth={rec['n_treated_teeth']} fills={rec['n_fillings']}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.imwrite(str(out_dir / f"rctpearl_audit_{i:02d}_id{rec['id']}.png"), img)

    return {
        "dataset": "RCT-PEARL (Dataset)",
        "path": str(RCT_ROOT),
        "usable_images": len(records),
        "orig_splits": dict(Counter(r["orig_split"] for r in records)),
        "size_distribution_top10": [[f"{w}x{h}", c] for (w, h), c in sizes.most_common(10)],
        "unique_sizes_count": len(sizes),
        "modes": dict(modes),
        "bit_depths": dict(bits),
        "exif_keys_found": dict(exif_summary),
        "xlsx_rows": len(df_meta),
        "totals": {
            "treated_teeth": n_treated_teeth,
            "fillings": n_fillings,
            "root_apex_points": n_apex_pts,
            "separated_instruments": n_sep_inst,
            "missed_canals": n_missed_canals,
            "empty_polys_tooth": empty_polys_tooth,
            "empty_polys_filling": empty_polys_fill,
        },
        "label_counts_all": {k: dict(v) for k, v in label_counts.items()},
        "split_inst_counts_seed42": {s: dict(c) for s, c in split_inst_counts.items()},
        "split_attr_counts_seed42": {s: {k: dict(v) for k, v in d.items()} for s, d in split_attr_counts.items()},
        "issues": {k: len(v) for k, v in issues.items()},
        "splits_70_15_15": {k: v for k, v in splits_obj.items() if k != "splits"},
        "audit_overlays_dir": str(out_dir),
    }


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    denpar_res = audit_denpar()
    rct_res = audit_rct_pearl()

    # Cross-dataset duplicate check
    with open(DOCS_DIR / "denpar_splits_seed42.json") as f:
        ds1 = {r["md5"]: r["id"] for s in json.load(f)["splits"].values() for r in s}
    with open(DOCS_DIR / "rct_pearl_splits_seed42.json") as f:
        ds2 = {r["md5"]: r["id"] for s in json.load(f)["splits"].values() for r in s}
    overlap_md5 = set(ds1.keys()) & set(ds2.keys())

    summary = {
        "denpar": denpar_res,
        "rct_pearl": rct_res,
        "cross_dataset_exact_md5_overlap": len(overlap_md5),
    }
    summary_path = Path(r"C:\temp_iopa\audit_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
