# [DENTRACE CODE MAP] backend/ml/iopa_engine.py
#   Role: IOPA sub-track ONNX engine — DenPAR bone-level 5-keypoint pose (abstains <0.65), RCT-PEARL seg, and gated ResNet18 filling quality.
#   Used by: backend/services/study_service.py when modality == 'intraoral_periapical'.
#   Reads: config/iopa_display_gate.json and models/checkpoints/{denpar,rct_pearl,rct_filling_quality}*.onnx.

"""Lazy-loaded CPU ONNX inference engine for Intraoral Periapical (IOPA) radiographs.

Models (FP32 defaults per Part 1 CPU benchmark):
  1. denpar_yolov8n_pose_960_fp32.onnx (DenPAR 5-keypoint bone-level pose)
  2. rct_pearl_yolov8n_seg_640_fp32.onnx (RCT-PEARL treated_tooth + root_filling seg)
  3. rct_filling_quality_resnet18_fp32.onnx (Filling quality attribute classifier)

Strict clinical & statistical boundaries:
  - Never infers FDI tooth numbers (tooth_fdi=None; dentist selects in Studio).
  - RBL% uses the VAL-selected axis-projection formula.
  - Sides with min keypoint confidence < 0.65 abstain with:
    "insufficient landmark confidence, manual measurement required".
  - Only attributes passing the end-to-end display gate (F1 lift >= 0.10 over
    all-positive baseline AND PR-AUC 95% CI lower bound > prevalence) are surfaced.
  - Never emits "failure" or "periodontitis diagnosis".
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from backend.config import settings

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Keypoint indices for DenPAR YOLOv8n-pose
IOPA_KPT_NAMES = ["cej_left", "cej_right", "crest_left", "crest_right", "apex"]
IOPA_KPT_CONF_THRESH = 0.65
IOPA_POSE_IMGSZ = 960
IOPA_SEG_IMGSZ = 640
IOPA_ABSTENTION_MSG = "insufficient landmark confidence, manual measurement required"

# Runtime display gate loaded from config/iopa_display_gate.json (END-TO-END n-seg FP32 results)
_GATE_CFG_PATH = PROJECT_ROOT / "config" / "iopa_display_gate.json"
IOPA_ATTRIBUTE_GATES: dict[str, dict[str, Any]] = json.loads(
    _GATE_CFG_PATH.read_text(encoding="utf-8")
)["attributes"]


def passes_display_gate(f1: float, prevalence: float, pr_auc_ci_low: float) -> bool:
    """Return True iff F1 beats all-positive baseline by >= 0.10 AND PR-AUC lower CI > prevalence."""
    if prevalence <= 0.0:
        return False
    all_pos_f1 = (2.0 * prevalence) / (1.0 + prevalence)
    return (f1 - all_pos_f1 >= 0.10) and (pr_auc_ci_low > prevalence)


def get_validated_iopa_attributes() -> list[str]:
    """Return attribute keys that pass the display gate."""
    return [
        k
        for k, v in IOPA_ATTRIBUTE_GATES.items()
        if passes_display_gate(
            v["f1"],
            v["prevalence"],
            v.get("pr_auc_ci_low_clustered", v.get("pr_auc_ci_low", 0.0)),
        )
    ]


def compute_rbl_axis_proj(
    cej: tuple[float, float] | np.ndarray,
    crest: tuple[float, float] | np.ndarray,
    apex: tuple[float, float] | np.ndarray,
) -> Optional[float]:
    """Compute RBL% by projecting CEJ->crest onto CEJ->apex axis, clamped to [0, 100]."""
    c = np.asarray(cej[:2], dtype=np.float64)
    cr = np.asarray(crest[:2], dtype=np.float64)
    ap = np.asarray(apex[:2], dtype=np.float64)
    v_ap = ap - c
    d_apex = float(np.hypot(v_ap[0], v_ap[1]))
    if d_apex <= 5.0:
        return None
    v_cr = cr - c
    proj = float(np.dot(v_cr, v_ap) / d_apex)
    pct = (proj / d_apex) * 100.0
    return float(max(0.0, min(100.0, pct)))


def rbl_stage_band(rbl_pct: float) -> str:
    """Map RBL% to stage band."""
    if rbl_pct < 15.0:
        return "<15% (Mild / Normal)"
    if rbl_pct <= 33.0:
        return "15-33% (Moderate)"
    return ">33% (Severe)"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def check_iopa_models_available() -> dict[str, Any]:
    """Verify all 3 IOPA FP32 ONNX files exist and match SHA-256 in config/model_manifest.json."""
    manifest_path = PROJECT_ROOT / "config" / "model_manifest.json"
    required_ids = [
        "iopa-denpar-pose-960",
        "iopa-rct-pearl-seg-n-640",
        "iopa-rct-filling-quality-resnet18",
    ]
    if not manifest_path.exists():
        return {"available": False, "reason": "config/model_manifest.json missing", "models": {}}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_id = {m["model_id"]: m for m in manifest.get("models", [])}

    details: dict[str, Any] = {}
    all_ok = True
    for mid in required_ids:
        entry = by_id.get(mid)
        if not entry:
            all_ok = False
            details[mid] = {"exists": False, "sha256_ok": False, "error": "Not in manifest"}
            continue
        rel = entry.get("local_file_location", "")
        fpath = PROJECT_ROOT / rel
        if not fpath.exists():
            all_ok = False
            details[mid] = {"exists": False, "sha256_ok": False, "path": str(fpath)}
            continue
        expected_sha = (entry.get("sha256") or "").lower()
        actual_sha = _sha256_file(fpath)
        sha_ok = bool(expected_sha) and (actual_sha == expected_sha)
        if not sha_ok:
            all_ok = False
        details[mid] = {
            "exists": True,
            "sha256_ok": sha_ok,
            "sha256": actual_sha,
            "path": str(fpath),
        }

    return {
        "available": all_ok,
        "validated_attributes": get_validated_iopa_attributes(),
        "models": details,
    }


def _letterbox(img_bgr: np.ndarray, imgsz: int) -> tuple[np.ndarray, float, int, int]:
    h, w = img_bgr.shape[:2]
    r = min(imgsz / h, imgsz / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    top = (imgsz - nh) // 2
    left = (imgsz - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.expand_dims(rgb, axis=0), r, left, top


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-9)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


def _crop_context_patch(
    img_bgr: np.ndarray,
    tooth_poly: list[list[float]],
    tooth_bbox: list[float],
    target_fill_poly: list[list[float]],
    size: int = 224,
) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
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
    if len(target_fill_poly) >= 3:
        cv2.fillPoly(fill_mask, [np.array(target_fill_poly, dtype=np.int32).reshape(-1, 1, 2)], 1)

    g_crop = gray[cy1:cy2, cx1:cx2]
    t_crop = tooth_mask[cy1:cy2, cx1:cx2]
    f_crop = fill_mask[cy1:cy2, cx1:cx2]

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
    pad_g[oy : oy + nh, ox : ox + nw] = g_res
    pad_t[oy : oy + nh, ox : ox + nw] = t_res
    pad_f[oy : oy + nh, ox : ox + nw] = f_res

    c0 = pad_g
    c1 = np.clip(pad_g.astype(np.int16) + pad_f.astype(np.int16) * 45, 0, 255).astype(np.uint8)
    c2 = np.clip(pad_g.astype(np.int16) + pad_t.astype(np.int16) * 25, 0, 255).astype(np.uint8)
    return cv2.merge([c0, c1, c2])


class IOPAEngine:
    """Lazy-loaded CPU ONNX engine for IOPA bone-level pose + RCT seg + filling quality."""

    def __init__(self) -> None:
        self._pose_sess: Optional[ort.InferenceSession] = None
        self._seg_sess: Optional[ort.InferenceSession] = None
        self._fill_sess: Optional[ort.InferenceSession] = None

    @property
    def is_loaded(self) -> bool:
        return self._pose_sess is not None and self._seg_sess is not None and self._fill_sess is not None

    def _ensure_loaded(self) -> None:
        if self.is_loaded:
            return
        status = check_iopa_models_available()
        if not status["available"]:
            raise RuntimeError(f"IOPA models unavailable or SHA-256 mismatch: {status}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        ckpt_dir = PROJECT_ROOT / "models" / "checkpoints"
        self._pose_sess = ort.InferenceSession(
            str(ckpt_dir / "denpar_yolov8n_pose_960_fp32.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._seg_sess = ort.InferenceSession(
            str(ckpt_dir / "rct_pearl_yolov8n_seg_640_fp32.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._fill_sess = ort.InferenceSession(
            str(ckpt_dir / "rct_filling_quality_resnet18_fp32.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def _run_pose(self, img_bgr: np.ndarray, conf_thresh: float = 0.25) -> list[dict[str, Any]]:
        assert self._pose_sess is not None
        h, w = img_bgr.shape[:2]
        x, r, pad_x, pad_y = _letterbox(img_bgr, IOPA_POSE_IMGSZ)
        in_name = self._pose_sess.get_inputs()[0].name
        pred = self._pose_sess.run(None, {in_name: x})[0][0].T  # (18900, 20)
        scores = pred[:, 4]
        mask = scores >= conf_thresh
        pred = pred[mask]
        scores = scores[mask]
        if len(pred) == 0:
            return []

        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        boxes = np.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], axis=1)
        keep = _nms_xyxy(boxes, scores, iou_thresh=0.55)

        teeth_out: list[dict[str, Any]] = []
        for idx in keep:
            bx1 = float(max(0.0, min(float(w), float(boxes[idx, 0] - pad_x) / r)))
            by1 = float(max(0.0, min(float(h), float(boxes[idx, 1] - pad_y) / r)))
            bx2 = float(max(0.0, min(float(w), float(boxes[idx, 2] - pad_x) / r)))
            by2 = float(max(0.0, min(float(h), float(boxes[idx, 3] - pad_y) / r)))
            if bx2 <= bx1 + 1.0 or by2 <= by1 + 1.0:
                continue

            raw_kpts = pred[idx, 5:].reshape(5, 3)
            kpts: dict[str, dict[str, float]] = {}
            for ki, kn in enumerate(IOPA_KPT_NAMES):
                kx = max(0.0, min(float(w), (float(raw_kpts[ki, 0]) - pad_x) / r))
                ky = max(0.0, min(float(h), (float(raw_kpts[ki, 1]) - pad_y) / r))
                kc = float(raw_kpts[ki, 2])
                kpts[kn] = {"x": round(kx, 2), "y": round(ky, 2), "conf": round(kc, 4)}

            ap = kpts["apex"]
            sides: dict[str, dict[str, Any]] = {}
            for side_name, cej_k, crest_k in [
                ("left", "cej_left", "crest_left"),
                ("right", "cej_right", "crest_right"),
            ]:
                cp = kpts[cej_k]
                crp = kpts[crest_k]
                min_c = min(cp["conf"], crp["conf"], ap["conf"])
                if min_c < IOPA_KPT_CONF_THRESH:
                    sides[side_name] = {
                        "abstained": True,
                        "reason": IOPA_ABSTENTION_MSG,
                        "min_conf": round(min_c, 4),
                        "rbl_pct": None,
                        "stage_band": None,
                    }
                    continue
                rbl = compute_rbl_axis_proj((cp["x"], cp["y"]), (crp["x"], crp["y"]), (ap["x"], ap["y"]))
                if rbl is None:
                    sides[side_name] = {
                        "abstained": True,
                        "reason": IOPA_ABSTENTION_MSG,
                        "min_conf": round(min_c, 4),
                        "rbl_pct": None,
                        "stage_band": None,
                    }
                else:
                    sides[side_name] = {
                        "abstained": False,
                        "reason": None,
                        "min_conf": round(min_c, 4),
                        "rbl_pct": round(rbl, 1),
                        "stage_band": rbl_stage_band(rbl),
                    }

            teeth_out.append({
                "bbox": [round(bx1, 2), round(by1, 2), round(bx2, 2), round(by2, 2)],
                "confidence": round(float(scores[idx]), 4),
                "keypoints": kpts,
                "rbl_sides": sides,
            })
        return teeth_out

    def _run_seg(self, img_bgr: np.ndarray, conf_thresh: float = 0.25) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        assert self._seg_sess is not None
        h, w = img_bgr.shape[:2]
        x, r, pad_x, pad_y = _letterbox(img_bgr, IOPA_SEG_IMGSZ)
        in_name = self._seg_sess.get_inputs()[0].name
        outs = self._seg_sess.run(None, {in_name: x})
        det = outs[0][0].T  # (8400, 38): 4 box + 2 cls + 32 mask coeff
        protos = outs[1][0]  # (32, 160, 160)

        cls_scores = det[:, 4:6]
        cls_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(det)), cls_ids]
        keep_mask = scores >= conf_thresh
        det = det[keep_mask]
        cls_ids = cls_ids[keep_mask]
        scores = scores[keep_mask]
        if len(det) == 0:
            return [], []

        cx, cy, bw, bh = det[:, 0], det[:, 1], det[:, 2], det[:, 3]
        boxes = np.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], axis=1)

        treated_teeth: list[dict[str, Any]] = []
        root_fillings: list[dict[str, Any]] = []

        proto_flat = protos.reshape(32, -1)
        mh, mw = protos.shape[1], protos.shape[2]

        for cid in (0, 1):
            c_idx = np.where(cls_ids == cid)[0]
            if len(c_idx) == 0:
                continue
            keep = _nms_xyxy(boxes[c_idx], scores[c_idx], iou_thresh=0.50)
            for k in keep:
                di = int(c_idx[k])
                bx1_c, by1_c, bx2_c, by2_c = [float(v) for v in boxes[di]]
                bx1 = float(max(0.0, min(float(w), (bx1_c - pad_x) / r)))
                by1 = float(max(0.0, min(float(h), (by1_c - pad_y) / r)))
                bx2 = float(max(0.0, min(float(w), (bx2_c - pad_x) / r)))
                by2 = float(max(0.0, min(float(h), (by2_c - pad_y) / r)))
                if bx2 <= bx1 + 1.0 or by2 <= by1 + 1.0:
                    continue

                coeffs = det[di, 6:]  # (32,)
                m_logits = (coeffs @ proto_flat).reshape(mh, mw)
                m_prob = 1.0 / (1.0 + np.exp(-np.clip(m_logits, -30.0, 30.0)))
                m_full = cv2.resize(m_prob.astype(np.float32), (IOPA_SEG_IMGSZ, IOPA_SEG_IMGSZ), interpolation=cv2.INTER_LINEAR)
                # Crop out letterbox padding and resize to original image
                nh_lb = int(round(h * r))
                nw_lb = int(round(w * r))
                m_unpad = m_full[pad_y : pad_y + nh_lb, pad_x : pad_x + nw_lb]
                if m_unpad.size == 0:
                    continue
                m_orig = cv2.resize(m_unpad, (w, h), interpolation=cv2.INTER_LINEAR)
                bin_mask = (m_orig >= 0.5).astype(np.uint8)
                # Restrict mask to predicted bounding box
                box_mask = np.zeros((h, w), dtype=np.uint8)
                box_mask[int(by1) : int(np.ceil(by2)), int(bx1) : int(np.ceil(bx2))] = 1
                bin_mask = bin_mask & box_mask

                contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not contours:
                    continue
                largest = max(contours, key=cv2.contourArea)
                if len(largest) < 3 or cv2.contourArea(largest) < 10.0:
                    continue
                poly = [[round(float(pt[0][0]), 2), round(float(pt[0][1]), 2)] for pt in largest]

                item = {
                    "class_name": "treated_tooth" if cid == 0 else "root_filling",
                    "confidence": round(float(scores[di]), 4),
                    "bbox": [round(bx1, 2), round(by1, 2), round(bx2, 2), round(by2, 2)],
                    "polygon": poly,
                    "mask": bin_mask,
                }
                if cid == 0:
                    treated_teeth.append(item)
                else:
                    root_fillings.append(item)

        return treated_teeth, root_fillings

    def _run_filling_quality(
        self,
        img_bgr: np.ndarray,
        treated_teeth: list[dict[str, Any]],
        root_fillings: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        assert self._fill_sess is not None
        if not root_fillings:
            return []

        in_name = self._fill_sess.get_inputs()[0].name
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
        validated = set(get_validated_iopa_attributes())

        results = []
        for rf in root_fillings:
            parent_poly: list[list[float]] = []
            parent_bbox = rf["bbox"]
            best_ov = 0
            for tt in treated_teeth:
                ov = int(np.sum((rf["mask"] > 0) & (tt["mask"] > 0)))
                if ov > best_ov:
                    best_ov = ov
                    parent_poly = tt["polygon"]
                    parent_bbox = tt["bbox"]

            patch = _crop_context_patch(img_bgr, parent_poly, parent_bbox, rf["polygon"], size=224)
            rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
            x = np.expand_dims((rgb - mean) / std, axis=0)
            logits = self._fill_sess.run(None, {in_name: x})[0][0]
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

            # Head 0: obturation_length_inadequate; Head 2: voids_present (only if validated)
            # Head 1 (lateral_adaptation_incorrect) & coronal_restoration_inadequate failed -> NOT SHOWN.
            attrs: dict[str, Any] = {}
            for head_idx, attr_key in [(0, "obturation_length_inadequate"), (2, "voids_present")]:
                if attr_key in validated:
                    p_val = float(probs[head_idx])
                    gate = IOPA_ATTRIBUTE_GATES[attr_key]
                    attrs[attr_key] = {
                        "probability": round(p_val, 4),
                        "probability_pct": round(p_val * 100.0, 1),
                        "threshold": gate["threshold"],
                        "flagged": bool(p_val >= gate["threshold"]),
                        "validation_status": gate["validation_status"],
                    }
            results.append(attrs)
        return results

    def run(self, image_path: Path, conf_threshold: float = 0.25) -> dict[str, Any]:
        """Run full IOPA pipeline on a radiograph image (CPU only)."""
        t0 = time.perf_counter()
        self._ensure_loaded()
        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            with Image.open(image_path) as im:
                img_bgr = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR)

        pose_teeth = self._run_pose(img_bgr, conf_thresh=conf_threshold)
        treated_teeth, root_fillings = self._run_seg(img_bgr, conf_thresh=conf_threshold)
        filling_attrs = self._run_filling_quality(img_bgr, treated_teeth, root_fillings)

        # Strip binary mask arrays before returning JSON-serializable payload
        for tt in treated_teeth:
            tt.pop("mask", None)
        for rf, attrs in zip(root_fillings, filling_attrs):
            rf.pop("mask", None)
            rf["attributes"] = attrs

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "status": "completed",
            "execution_provider": "CPUExecutionProvider",
            "latency_ms": latency_ms,
            "pose_teeth": pose_teeth,
            "treated_teeth": treated_teeth,
            "root_fillings": root_fillings,
            "validated_attributes": get_validated_iopa_attributes(),
        }


iopa_engine = IOPAEngine()
