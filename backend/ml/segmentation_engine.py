# [DENTRACE CODE MAP] backend/ml/segmentation_engine.py
#   Role: ONNX Runtime instance segmentation engine for Static QDQ INT8 / FP32 DENTEX OPG models.
#   Used by: backend/services/study_service.py for 4-class OPG pathology masks.
#   Uses: onnxruntime, preprocessor.py, postprocessor.py.

"""
Instance Segmentation Inference Engine for Dental Panoramic Radiographs.

Supports:
- ONNX Runtime execution (FP32 and Static QDQ INT8) without PyTorch/Ultralytics runtime dependency
- Optional PyTorch (.pt) fallback when ultralytics/torch training extras are installed
- Extraction of genuine polygon masks (unletterboxed to original image coordinates)
- Strict clinical truthfulness: never invents masks for detection-only models
"""

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import time
from typing import Any, Optional
import cv2
import numpy as np
from PIL import Image

from backend.config import settings
from backend.schemas.provenance import ModelAvailabilityStatus, ModelProvenance, PredictionSource
from .postprocessor import nms_boxes


@dataclass
class InstanceSegmentationResult:
    """Detection and genuine instance segmentation mask in original image coordinates."""
    class_id: int
    class_name: str
    confidence: float
    bbox_orig: list[float]  # [x1, y1, x2, y2] in original image pixels
    mask_polygon: Optional[list[list[float]]] = None  # [[x, y], ...] in original image pixels
    has_mask: bool = False
    area_px: Optional[float] = None


class DentalSegmentationEngine:
    """Inference engine for dental instance segmentation models (ONNX Runtime primary)."""

    def __init__(
        self,
        model_id: str = "nsitnov-8024-seg",
        model_name: str = "Dental Restorations & Lesions Segmenter",
        version: str = "1.0.0",
        checkpoint_rel_path: str = "models/checkpoints/8024.onnx",
        class_names: Optional[list[str]] = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.40,
        input_size: int = 640,
    ):
        self.model_id = model_id
        self.model_name = model_name
        self.version = version
        self.checkpoint_rel_path = checkpoint_rel_path
        self.class_names = class_names or [
            "Caries",
            "Crown",
            "Filling",
            "Implant",
            "Missing-tooth-between",
            "Periapical-lesion",
            "Root Piece",
            "Root-Canal-Treatment",
        ]
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size

        self._ort_session: Any = None
        self._yolo_model: Any = None
        self._weights_hash: Optional[str] = None
        self._device: str = "cpu"
        self._execution_provider: str = "CPUExecutionProvider"

    @property
    def checkpoint_path(self) -> Path:
        return settings.PROJECT_ROOT / self.checkpoint_rel_path

    def is_available(self) -> bool:
        return self.checkpoint_path.exists() and self.checkpoint_path.is_file()

    def compute_sha256(self) -> Optional[str]:
        if not self.is_available():
            return None
        if self._weights_hash:
            return self._weights_hash
        sha = hashlib.sha256()
        with open(self.checkpoint_path, "rb") as f:
            while chunk := f.read(1024 * 1024):
                sha.update(chunk)
        self._weights_hash = sha.hexdigest()
        return self._weights_hash

    @property
    def _is_onnx(self) -> bool:
        return self.checkpoint_path.suffix.lower() == ".onnx"

    def load_model(self) -> bool:
        if not self.is_available():
            self._ort_session = None
            self._yolo_model = None
            return False

        if self._is_onnx:
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._ort_session = ort.InferenceSession(
                    str(self.checkpoint_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self._execution_provider = self._ort_session.get_providers()[0]
                self._device = "cpu"
                return True
            except Exception as exc:
                print(f"[DentalSegmentationEngine] Error loading ONNX session: {exc}")
                self._ort_session = None
                return False

        try:
            os.environ["YOLO_AUTOINSTALL"] = "0"
            from ultralytics import YOLO
            import torch

            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            self._yolo_model = YOLO(str(self.checkpoint_path))
            self._device = device
            self._execution_provider = f"PyTorch_{device.upper()}"
            return True
        except ImportError:
            print("[DentalSegmentationEngine] ultralytics/torch not installed for .pt weights; use .onnx weights.")
            self._yolo_model = None
            return False
        except Exception as exc:
            print(f"[DentalSegmentationEngine] Error loading weights: {exc}")
            self._yolo_model = None
            return False

    def _predict_onnx(
        self,
        image: Image.Image,
        conf_th: float,
        iou_th: float,
    ) -> list[InstanceSegmentationResult]:
        assert self._ort_session is not None
        arr = np.array(image.convert("RGB"))
        orig_h, orig_w = arr.shape[:2]
        imgsz = self.input_size

        r = min(imgsz / orig_h, imgsz / orig_w)
        nw, nh = max(1, int(round(orig_w * r))), max(1, int(round(orig_h * r)))
        dw, dh = (imgsz - nw) / 2.0, (imgsz - nh) / 2.0
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))

        resized = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        tensor = np.expand_dims(np.ascontiguousarray(padded.transpose(2, 0, 1)), 0).astype(np.float32) / 255.0

        in_name = self._ort_session.get_inputs()[0].name
        outs = self._ort_session.run(None, {in_name: tensor})

        det = outs[0][0].T  # (N_proposals, 4 + num_classes + num_protos)
        protos = outs[1][0] if len(outs) > 1 else None
        num_protos = protos.shape[0] if protos is not None else 0
        nc = det.shape[1] - 4 - num_protos
        if nc <= 0:
            return []

        cls_scores = det[:, 4 : 4 + nc]
        cls_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(det)), cls_ids]
        keep_mask = scores >= conf_th
        det = det[keep_mask]
        cls_ids = cls_ids[keep_mask]
        scores = scores[keep_mask]
        if len(det) == 0:
            return []

        cx, cy, bw, bh = det[:, 0], det[:, 1], det[:, 2], det[:, 3]
        boxes = np.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], axis=1)

        # Class-aware NMS matching Ultralytics non_max_suppression(agnostic=False)
        cls_offset = cls_ids.astype(np.float32) * 7680.0
        keep = nms_boxes(boxes + cls_offset[:, None], scores, iou_threshold=iou_th)

        proto_flat = protos.reshape(num_protos, -1) if protos is not None else None
        mh, mw = (protos.shape[1], protos.shape[2]) if protos is not None else (0, 0)

        detections: list[InstanceSegmentationResult] = []
        for idx in keep:
            cls_id = int(cls_ids[idx])
            conf = float(scores[idx])
            cls_name = self.class_names[cls_id] if cls_id < len(self.class_names) else f"class_{cls_id}"

            bx1_c, by1_c, bx2_c, by2_c = [float(v) for v in boxes[idx]]
            ox1 = max(0.0, min(float(orig_w), (bx1_c - left) / r))
            oy1 = max(0.0, min(float(orig_h), (by1_c - top) / r))
            ox2 = max(0.0, min(float(orig_w), (bx2_c - left) / r))
            oy2 = max(0.0, min(float(orig_h), (by2_c - top) / r))
            if ox2 <= ox1 + 1.0 or oy2 <= oy1 + 1.0:
                continue

            poly_coords: Optional[list[list[float]]] = None
            area_px: Optional[float] = None
            if proto_flat is not None and num_protos > 0:
                coeffs = det[idx, 4 + nc : 4 + nc + num_protos]
                m_logits = (coeffs @ proto_flat).reshape(mh, mw)
                m_prob = 1.0 / (1.0 + np.exp(-np.clip(m_logits, -30.0, 30.0)))
                m_full = cv2.resize(m_prob.astype(np.float32), (padded.shape[1], padded.shape[0]), interpolation=cv2.INTER_LINEAR)
                m_unpad = m_full[top : top + nh, left : left + nw]
                if m_unpad.size > 0:
                    m_orig = cv2.resize(m_unpad, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
                    bin_mask = (m_orig >= 0.5).astype(np.uint8)
                    box_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
                    box_mask[int(oy1) : int(np.ceil(oy2)), int(ox1) : int(np.ceil(ox2))] = 1
                    bin_mask &= box_mask
                    cnts, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if cnts:
                        largest = max(cnts, key=cv2.contourArea)
                        contour_area = float(cv2.contourArea(largest))
                        if len(largest) >= 3 and contour_area > 0.0:
                            approx = cv2.approxPolyDP(largest, epsilon=1.0, closed=True)
                            pts = approx.reshape(-1, 2) if len(approx) >= 3 else largest.reshape(-1, 2)
                            if len(pts) >= 3:
                                poly_coords = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in pts]
                                area_px = round(contour_area, 1)

            detections.append(
                InstanceSegmentationResult(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=round(conf, 4),
                    bbox_orig=[round(ox1, 1), round(oy1, 1), round(ox2, 1), round(oy2, 1)],
                    mask_polygon=poly_coords,
                    has_mask=poly_coords is not None,
                    area_px=area_px,
                )
            )
        return detections

    def predict_image(
        self,
        image: Image.Image,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
    ) -> dict[str, Any]:
        """
        Execute instance segmentation on PIL Image.

        Extracts both bounding boxes and genuine polygon masks scaled back to original image space.
        """
        if not self.is_available():
            return {
                "status": ModelAvailabilityStatus.MODEL_UNAVAILABLE.value,
                "error": f"Segmentation checkpoint missing at {self.checkpoint_rel_path}",
                "findings": [],
                "latency_ms": None,
                "provenance": self.get_provenance().model_dump(),
            }

        is_loaded = (self._ort_session is not None) if self._is_onnx else (self._yolo_model is not None)
        if not is_loaded and not self.load_model():
            return {
                "status": ModelAvailabilityStatus.ERROR.value,
                "error": f"Failed to initialize segmentation model engine for {self.checkpoint_rel_path}",
                "findings": [],
                "latency_ms": None,
                "provenance": self.get_provenance().model_dump(),
            }

        conf_th = conf_threshold if conf_threshold is not None else self.conf_threshold
        iou_th = iou_threshold if iou_threshold is not None else self.iou_threshold

        try:
            t0 = time.perf_counter()
            if self._is_onnx:
                detections = self._predict_onnx(image, conf_th=conf_th, iou_th=iou_th)
                t1 = time.perf_counter()
                latency_ms = round((t1 - t0) * 1000.0, 2)
            else:
                results = self._yolo_model.predict(
                    source=image,
                    conf=conf_th,
                    iou=iou_th,
                    device=self._device,
                    verbose=False,
                )
                t1 = time.perf_counter()
                latency_ms = round((t1 - t0) * 1000.0, 2)

                detections = []
                if results and len(results) > 0:
                    res = results[0]
                    boxes = res.boxes
                    masks = res.masks
                    has_masks = masks is not None and len(masks) > 0
                    for i in range(len(boxes)):
                        box_xyxy = boxes.xyxy[i].cpu().numpy().tolist()
                        conf = float(boxes.conf[i].cpu().numpy())
                        cls_id = int(boxes.cls[i].cpu().numpy())
                        cls_name = self.class_names[cls_id] if cls_id < len(self.class_names) else f"class_{cls_id}"

                        poly_coords = None
                        area_px = None
                        if has_masks and i < len(masks.xy):
                            poly_pts = masks.xy[i]
                            if len(poly_pts) >= 3:
                                poly_coords = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in poly_pts]
                                x = poly_pts[:, 0]
                                y = poly_pts[:, 1]
                                area_px = round(0.5 * float(np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))), 1)

                        detections.append(
                            InstanceSegmentationResult(
                                class_id=cls_id,
                                class_name=cls_name,
                                confidence=round(conf, 4),
                                bbox_orig=[round(c, 1) for c in box_xyxy],
                                mask_polygon=poly_coords,
                                has_mask=poly_coords is not None,
                                area_px=area_px,
                            )
                        )

            return {
                "status": ModelAvailabilityStatus.AVAILABLE.value,
                "findings": detections,
                "total_findings": len(detections),
                "latency_ms": latency_ms,
                "execution_provider": self._execution_provider,
                "provenance": self.get_provenance().model_dump(),
            }

        except Exception as exc:
            return {
                "status": ModelAvailabilityStatus.ERROR.value,
                "error": f"Segmentation forward pass failed: {str(exc)}",
                "findings": [],
                "latency_ms": None,
                "provenance": self.get_provenance().model_dump(),
            }

    def get_provenance(self) -> ModelProvenance:
        return ModelProvenance(
            model_id=self.model_id,
            model_name=self.model_name,
            model_version=self.version,
            weights_hash_sha256=self.compute_sha256(),
            availability_status=(
                ModelAvailabilityStatus.AVAILABLE
                if self.is_available()
                else ModelAvailabilityStatus.MODEL_UNAVAILABLE
            ),
            execution_provider=self._execution_provider,
            source_type=PredictionSource.AI_MODEL,
        )
