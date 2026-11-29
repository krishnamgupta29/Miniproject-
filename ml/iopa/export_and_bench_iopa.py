"""
Phase A — Step 4: Export final selected & comparison IOPA models to ONNX (FP32 + candidate Static INT8 QDQ),
measure CPU latency (CPUExecutionProvider, 4 threads, 10 warmup + 100 timed runs: median & p95),
record model file sizes and SHA-256 checksums, and apply strict INT8 retention gates on TEST split:
  - Seg / Classifier: retain INT8 ONLY if test metric drop <= 0.03 mAP50 (or <= 0.03 macro-F1).
  - DenPAR Pose RBL:  retain INT8 ONLY if test bone-loss MAE increase <= 0.5 percentage points.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

os.environ.setdefault("YOLO_CONFIG_DIR", "C:/dentrace_runs/ultralytics_cfg")

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from sklearn.metrics import precision_recall_fscore_support
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_denpar_pose as edp  # noqa: E402
import train_rct_attrs as tra  # noqa: E402

EXPORT_DIR = Path(r"C:\dentrace_runs\exports")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_onnx_metadata(src_path: Path, dst_path: Path) -> None:
    """Copy Ultralytics metadata_props from FP32 ONNX onto quantized INT8 ONNX."""
    src_m = onnx.load(str(src_path), load_external_data=False)
    dst_m = onnx.load(str(dst_path))
    if src_m.metadata_props:
        del dst_m.metadata_props[:]
        dst_m.metadata_props.extend(src_m.metadata_props)
        onnx.save(dst_m, str(dst_path))


def bench_onnx_cpu(onnx_path: Path, input_shape: tuple[int, ...], warmup: int = 10, runs: int = 100) -> dict[str, Any]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    rng = np.random.default_rng(42)
    dummy = rng.random(input_shape, dtype=np.float32)

    for _ in range(warmup):
        sess.run(None, {in_name: dummy})

    lat_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {in_name: dummy})
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(lat_ms, dtype=np.float64)
    size_bytes = onnx_path.stat().st_size
    return {
        "file": str(onnx_path),
        "size_mb": round(size_bytes / (1024 * 1024), 3),
        "sha256": sha256_file(onnx_path),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "threads": 4,
        "warmup": warmup,
        "runs": runs,
        "provider": "CPUExecutionProvider",
    }


class YoloCalibReader(CalibrationDataReader):
    def __init__(self, image_paths: list[str], input_name: str, imgsz: int, max_items: int = 100):
        self.input_name = input_name
        self.imgsz = imgsz
        self.paths = image_paths[:max_items]
        self.idx = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self.idx >= len(self.paths):
            return None
        p = self.paths[self.idx]
        self.idx += 1
        img = cv2.imread(p)
        if img is None:
            return self.get_next()
        h, w = img.shape[:2]
        r = min(self.imgsz / h, self.imgsz / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        res = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        top = (self.imgsz - nh) // 2
        left = (self.imgsz - nw) // 2
        canvas[top:top + nh, left:left + nw] = res
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
        return {self.input_name: np.expand_dims(rgb, axis=0)}


class AttrCalibReader(CalibrationDataReader):
    def __init__(self, crop_paths: list[str], input_name: str, max_items: int = 100):
        self.input_name = input_name
        self.paths = crop_paths[:max_items]
        self.idx = 0
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self.idx >= len(self.paths):
            return None
        p = self.paths[self.idx]
        self.idx += 1
        img = cv2.imread(p)
        if img is None:
            return self.get_next()
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
        norm = (rgb - self.mean) / self.std
        return {self.input_name: np.expand_dims(norm, axis=0)}


def get_yolo_tail_exclude_nodes(onnx_path: Path, max_hops: int = 5) -> list[str]:
    """Identify Detect/Segment/Pose head nodes via name tokens + backward BFS from outputs."""
    m = onnx.load(str(onnx_path), load_external_data=False)
    prod_map: dict[str, Any] = {}
    for n in m.graph.node:
        for o in n.output:
            prod_map[o] = n

    visited_names: set[str] = set()
    q: deque[tuple[Any, int]] = deque()
    for out_v in m.graph.output:
        if out_v.name in prod_map:
            q.append((prod_map[out_v.name], 0))

    while q:
        node, depth = q.popleft()
        if node.name and node.name not in visited_names:
            visited_names.add(node.name)
        if depth < max_hops:
            for inp in node.input:
                if inp in prod_map:
                    pn = prod_map[inp]
                    if not pn.name or pn.name not in visited_names:
                        q.append((pn, depth + 1))

    for n in m.graph.node:
        nm = n.name or ""
        if any(tok in nm.lower() for tok in ["/model.22/", "dfl", "cv2", "cv3", "cv4", "proto"]):
            if nm:
                visited_names.add(nm)
    return sorted(visited_names)


def run_yolo_onnx_denpar_test(onnx_path: Path, imgsz: int, test_gt_path: Path, box_conf: float, kpt_conf: float) -> dict[str, Any]:
    with open(test_gt_path, "r", encoding="utf-8") as f:
        test_recs = json.load(f)
    m = YOLO(str(onnx_path), task="pose")
    preds_all = []
    for rec in test_recs:
        res = m.predict(source=rec["image_path"], imgsz=imgsz, conf=0.20, iou=0.55, verbose=False, device="cpu")[0]
        if res.boxes is not None and len(res.boxes) > 0:
            p_boxes = res.boxes.xyxy.cpu().numpy()
            p_scores = res.boxes.conf.cpu().numpy()
            p_kpts = res.keypoints.data.cpu().numpy()
        else:
            p_boxes = np.zeros((0, 4), dtype=np.float64)
            p_scores = np.zeros((0,), dtype=np.float64)
            p_kpts = np.zeros((0, 5, 3), dtype=np.float64)
        preds_all.append({"rec": rec, "boxes": p_boxes, "scores": p_scores, "kpts": p_kpts})
    ev = edp.evaluate_predictions(preds_all, kpt_conf_thresh=kpt_conf, box_conf_thresh=box_conf)
    ev.pop("_per_image_details", None)
    return ev


def run_yolo_onnx_seg_test(onnx_path: Path, imgsz: int, data_yaml: Path) -> dict[str, Any]:
    m = YOLO(str(onnx_path), task="segment")
    metrics = m.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        batch=1,
        conf=0.001,
        iou=0.6,
        device="cpu",
        plots=False,
        verbose=False,
        project="C:/dentrace_runs/eval_tmp",
        name="onnx_seg_val",
        exist_ok=True,
    )
    per_cls = {}
    for idx, cname in metrics.names.items():
        bp, br, b50, b5095 = metrics.box.class_result(idx)
        mp, mr, m50, m5095 = metrics.seg.class_result(idx)
        per_cls[cname] = {
            "box_mAP50": round(float(b50), 4),
            "mask_mAP50": round(float(m50), 4),
            "mask_precision": round(float(mp), 4),
            "mask_recall": round(float(mr), 4),
        }
    return {
        "box_all_mAP50": round(float(metrics.box.map50), 4),
        "mask_all_mAP50": round(float(metrics.seg.map50), 4),
        "mask_all_mAP50_95": round(float(metrics.seg.map), 4),
        "per_class": per_cls,
    }


def eval_attr_onnx_test(onnx_path: Path, test_samples: list[dict[str, Any]], label_keys: list[str], ths: list[float]) -> dict[str, Any]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

    probs_list = []
    targets_list = []
    for rec in test_samples:
        img = cv2.imread(rec["crop_path"])
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
        inp = np.expand_dims((rgb - mean) / std, axis=0)
        logits = sess.run(None, {in_name: inp})[0][0]
        probs = 1.0 / (1.0 + np.exp(-logits))
        probs_list.append(probs)
        targets_list.append([float(rec[k]) for k in label_keys])

    probs_arr = np.vstack(probs_list)
    y_arr = np.vstack(targets_list)
    res = {}
    f1s = []
    for k, lk in enumerate(label_keys):
        yk = y_arr[:, k].astype(int)
        pred = (probs_arr[:, k] >= ths[k]).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(yk, pred, average="binary", zero_division=0)
        f1s.append(float(f1))
        res[lk] = {"precision": round(float(p), 4), "recall": round(float(r), 4), "f1": round(float(f1), 4)}
    res["macro_f1"] = round(float(np.mean(f1s)), 4)
    return res


def try_static_int8_qdq(fp32_onnx: Path, int8_onnx: Path, reader_factory: Any, exclude_nodes: list[str] | None = None) -> Path:
    prep_onnx = fp32_onnx.with_name(fp32_onnx.stem + "_prep.onnx")
    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process
        quant_pre_process(str(fp32_onnx), str(prep_onnx), skip_symbolic_shape=False)
        src_for_q = prep_onnx
    except Exception:
        src_for_q = fp32_onnx

    sess_tmp = ort.InferenceSession(str(src_for_q), providers=["CPUExecutionProvider"])
    in_name = sess_tmp.get_inputs()[0].name
    del sess_tmp

    quantize_static(
        model_input=str(src_for_q),
        model_output=str(int8_onnx),
        calibration_data_reader=reader_factory(in_name),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        nodes_to_exclude=exclude_nodes or [],
    )
    copy_onnx_metadata(fp32_onnx, int8_onnx)
    if prep_onnx.exists():
        prep_onnx.unlink(missing_ok=True)
    return int8_onnx


def benchmark_denpar_pose(name: str, weights_path: Path, imgsz: int, eval_json: Path) -> dict[str, Any]:
    with open(eval_json, "r", encoding="utf-8") as f:
        deval = json.load(f)
    box_c = deval["val_selected_thresholds"]["box_conf"]
    kpt_c = deval["val_selected_thresholds"]["kpt_conf"]

    yolo_m = YOLO(str(weights_path))
    exported = Path(yolo_m.export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False, half=False))
    fp32_onnx = EXPORT_DIR / f"{name}_fp32.onnx"
    shutil.copy2(exported, fp32_onnx)

    fp32_b = bench_onnx_cpu(fp32_onnx, (1, 3, imgsz, imgsz))
    fp32_t = run_yolo_onnx_denpar_test(fp32_onnx, imgsz, Path("C:/dentrace_runs/datasets/denpar_pose/test_gt.json"), box_c, kpt_c)

    train_imgs = sorted(str(p) for p in Path("C:/dentrace_runs/datasets/denpar_pose/images/train").glob("*.jpg"))
    excl = get_yolo_tail_exclude_nodes(fp32_onnx)
    int8_onnx = EXPORT_DIR / f"{name}_int8.onnx"
    try_static_int8_qdq(fp32_onnx, int8_onnx, lambda in_nm: YoloCalibReader(train_imgs, in_nm, imgsz, 100), exclude_nodes=excl)
    int8_b = bench_onnx_cpu(int8_onnx, (1, 3, imgsz, imgsz))
    int8_t = run_yolo_onnx_denpar_test(int8_onnx, imgsz, Path("C:/dentrace_runs/datasets/denpar_pose/test_gt.json"), box_c, kpt_c)

    mae_delta = round(int8_t["side_level_rbl"]["mae_pct"] - fp32_t["side_level_rbl"]["mae_pct"], 3)
    kept = (mae_delta <= 0.5 and int8_t["abstention_rate"] <= fp32_t["abstention_rate"] + 0.05)
    if not kept:
        int8_onnx.unlink(missing_ok=True)
    return {
        "fp32": {
            **fp32_b,
            "test_side_mae_pct": fp32_t["side_level_rbl"]["mae_pct"],
            "test_stage_acc": fp32_t["side_level_rbl"]["stage_accuracy"],
            "test_abstention": fp32_t["abstention_rate"],
            "test_landmark_median_px": fp32_t["landmark_error_px"]["median"],
        },
        "int8_candidate": {
            **int8_b,
            "test_side_mae_pct": int8_t["side_level_rbl"]["mae_pct"],
            "test_stage_acc": int8_t["side_level_rbl"]["stage_accuracy"],
            "test_abstention": int8_t["abstention_rate"],
            "mae_delta_pp": mae_delta,
            "excluded_tail_nodes": len(excl),
            "retained": kept,
        },
        "selected_format": "INT8 (QDQ backbone)" if kept else f"FP32 (INT8 MAE delta {mae_delta:+.3f} pp > 0.5 pp or abstention drift)",
    }


def benchmark_rct_seg(name: str, weights_path: Path, imgsz: int) -> dict[str, Any]:
    yolo_m = YOLO(str(weights_path))
    exported = Path(yolo_m.export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False, half=False))
    fp32_onnx = EXPORT_DIR / f"{name}_fp32.onnx"
    shutil.copy2(exported, fp32_onnx)

    fp32_b = bench_onnx_cpu(fp32_onnx, (1, 3, imgsz, imgsz))
    fp32_t = run_yolo_onnx_seg_test(fp32_onnx, imgsz, Path("C:/dentrace_runs/datasets/rct_pearl_seg/data.yaml"))

    train_imgs = sorted(str(p) for p in Path("C:/dentrace_runs/datasets/rct_pearl_seg/images/train").glob("*.jpg"))
    excl = get_yolo_tail_exclude_nodes(fp32_onnx)
    int8_onnx = EXPORT_DIR / f"{name}_int8.onnx"
    try_static_int8_qdq(fp32_onnx, int8_onnx, lambda in_nm: YoloCalibReader(train_imgs, in_nm, imgsz, 100), exclude_nodes=excl)
    int8_b = bench_onnx_cpu(int8_onnx, (1, 3, imgsz, imgsz))
    int8_t = run_yolo_onnx_seg_test(int8_onnx, imgsz, Path("C:/dentrace_runs/datasets/rct_pearl_seg/data.yaml"))

    mask_drop = round(fp32_t["mask_all_mAP50"] - int8_t["mask_all_mAP50"], 4)
    box_drop = round(fp32_t["box_all_mAP50"] - int8_t["box_all_mAP50"], 4)
    kept = (mask_drop <= 0.03 and box_drop <= 0.03)
    if not kept:
        int8_onnx.unlink(missing_ok=True)
    return {
        "fp32": {**fp32_b, **fp32_t},
        "int8_candidate": {**int8_b, **int8_t, "mask_mAP50_drop": mask_drop, "box_mAP50_drop": box_drop, "excluded_tail_nodes": len(excl), "retained": kept},
        "selected_format": "INT8 (QDQ backbone)" if kept else f"FP32 (INT8 drop mask={mask_drop:.4f} box={box_drop:.4f} > 0.03)",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_json", default="C:/dentrace_runs/exports/export_benchmark_results.json")
    args = parser.parse_args()

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}

    report["denpar_pose_960"] = benchmark_denpar_pose(
        "denpar_yolov8n_pose_960",
        Path("C:/dentrace_runs/denpar/yolov8n_pose_960/weights/best.pt"),
        960,
        Path("C:/dentrace_runs/denpar/yolov8n_pose_960/eval_results.json"),
    )
    report["denpar_pose_640"] = benchmark_denpar_pose(
        "denpar_yolov8n_pose_640",
        Path("C:/dentrace_runs/denpar/yolov8n_pose_640/weights/best.pt"),
        640,
        Path("C:/dentrace_runs/denpar/yolov8n_pose_640/eval_results.json"),
    )
    report["rct_pearl_seg_s_640"] = benchmark_rct_seg(
        "rct_pearl_yolov8s_seg_640",
        Path("C:/dentrace_runs/rct_pearl_seg/yolov8s_seg_640/weights/best.pt"),
        640,
    )
    report["rct_pearl_seg_n_640"] = benchmark_rct_seg(
        "rct_pearl_yolov8n_seg_640",
        Path("C:/dentrace_runs/rct_pearl_seg/yolov8n_seg_640/weights/best.pt"),
        640,
    )

    with open("C:/dentrace_runs/datasets/rct_pearl_attrs/manifest.json", "r", encoding="utf-8") as f:
        attr_manifest = json.load(f)
    with open("C:/dentrace_runs/rct_pearl_attrs/all_attr_results.json", "r", encoding="utf-8") as f:
        attr_res = json.load(f)

    for key_id, run_key, sample_key, label_keys, out_stem in [
        ("rct_filling_quality", "filling_quality", "filling_samples", ["length_inadequate", "lateral_incorrect", "voids_present"], "rct_filling_quality_resnet18"),
        ("rct_coronal_restoration", "coronal_restoration", "tooth_samples", ["coronal_inadequate"], "rct_coronal_quality_resnet18"),
    ]:
        info = attr_res[run_key]
        ths = [info["val_tuned_thresholds"][k] for k in label_keys]
        pt_m = tra.build_resnet18(len(label_keys))
        ckpt = torch.load(info["best_checkpoint"], map_location="cpu", weights_only=True)
        pt_m.load_state_dict(ckpt["state_dict"])
        pt_m.eval()

        fp32_attr = EXPORT_DIR / f"{out_stem}_fp32.onnx"
        dummy_t = torch.randn(1, 3, 224, 224, dtype=torch.float32)
        torch.onnx.export(pt_m, dummy_t, str(fp32_attr), input_names=["input"], output_names=["logits"], opset_version=17, do_constant_folding=True)
        fp32_b = bench_onnx_cpu(fp32_attr, (1, 3, 224, 224))
        fp32_t = eval_attr_onnx_test(fp32_attr, attr_manifest[sample_key]["test"], label_keys, ths)

        calib_crops = [r["crop_path"] for r in attr_manifest[sample_key]["train"][:100]]
        int8_attr = EXPORT_DIR / f"{out_stem}_int8.onnx"
        try_static_int8_qdq(fp32_attr, int8_attr, lambda in_nm, c=calib_crops: AttrCalibReader(c, in_nm, 100), exclude_nodes=[])
        int8_b = bench_onnx_cpu(int8_attr, (1, 3, 224, 224))
        int8_t = eval_attr_onnx_test(int8_attr, attr_manifest[sample_key]["test"], label_keys, ths)
        f1_drop = round(fp32_t["macro_f1"] - int8_t["macro_f1"], 4)
        kept = (f1_drop <= 0.03)
        if not kept:
            int8_attr.unlink(missing_ok=True)
        report[key_id] = {
            "fp32": {**fp32_b, **fp32_t},
            "int8_candidate": {**int8_b, **int8_t, "macro_f1_drop": f1_drop, "retained": kept},
            "selected_format": "INT8 (QDQ)" if kept else f"FP32 (INT8 macro_f1 drop {f1_drop:.4f} > 0.03)",
        }

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
