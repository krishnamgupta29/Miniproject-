"""Evaluate FP32 vs Static QDQ INT8 DENTEX 4-class YOLOv8n-Seg on 141 held-out validation images.

Measures exact Ultralytics val() Box/Mask mAP50 (overall and per class via ap50)
plus single-image ONNX Runtime CPU forward-pass latency (30 runs after 5 warmup runs).
"""

import json
import time
from collections import Counter
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT / "datasets" / "dentex" / "yolo_seg" / "data.yaml"
VAL_LABELS = ROOT / "datasets" / "dentex" / "yolo_seg" / "labels" / "val"
SAMPLE_IMG = ROOT / "samples" / "sample_opg_1.png"
OUT_JSON = ROOT / "scratch" / "static_int8_eval_measured.json"

MODELS = [
    ("fp32", ROOT / "models" / "checkpoints" / "dentex_yolov8n_seg_best.onnx"),
    ("static_qdq_int8", ROOT / "models" / "checkpoints" / "dentex_yolov8n_seg_static_qdq_int8.onnx"),
    ("pytorch_fp32", ROOT / "models" / "checkpoints" / "dentex_yolov8n_seg.pt"),
]

CLASS_NAMES = ["impacted_tooth", "caries", "periapical_lesion", "deep_caries"]


def count_val_instances():
    cnt = Counter()
    files = list(VAL_LABELS.glob("*.txt"))
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                cnt[int(line.split()[0])] += 1
    return len(files), sum(cnt.values()), {CLASS_NAMES[k]: cnt[k] for k in range(len(CLASS_NAMES))}


def measure_ort_cpu_latency(model_path: Path, n_runs: int = 30):
    img = Image.open(SAMPLE_IMG).convert("RGB").resize((640, 640))
    arr = np.transpose(np.array(img, dtype=np.float32) / 255.0, (2, 0, 1))[None, ...]
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    for _ in range(5):
        sess.run(None, {in_name: arr})
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(None, {in_name: arr})
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.median(times)), 2), round(float(np.percentile(times, 95)), 2)


def main():
    n_images, total_inst, per_class_n = count_val_instances()
    report = {
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "val_images": n_images,
        "total_instances": total_inst,
        "per_class_instances": per_class_n,
        "models": {},
    }

    for key, path in MODELS:
        if not path.exists():
            print(f"[SKIP] Missing: {path}")
            continue
        m = YOLO(str(path), task="segment")
        res = m.val(data=str(DATA_YAML), split="val", imgsz=640, batch=1, device="cpu", verbose=False)
        box_ap50 = {CLASS_NAMES[i]: round(float(res.box.ap50[i]), 4) for i in range(len(CLASS_NAMES))}
        mask_ap50 = {CLASS_NAMES[i]: round(float(res.seg.ap50[i]), 4) for i in range(len(CLASS_NAMES))}
        entry = {
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "size_mb": round(path.stat().st_size / 1_000_000, 2),
            "size_mib": round(path.stat().st_size / (1024 * 1024), 2),
            "box_mAP50": round(float(res.box.map50), 4),
            "box_mAP50_95": round(float(res.box.map), 4),
            "mask_mAP50": round(float(res.seg.map50), 4),
            "mask_mAP50_95": round(float(res.seg.map), 4),
            "per_class_box_mAP50": box_ap50,
            "per_class_mask_mAP50": mask_ap50,
        }
        if path.suffix == ".onnx":
            med, p95 = measure_ort_cpu_latency(path)
            entry["cpu_median_ms"] = med
            entry["cpu_p95_ms"] = p95
        report["models"][key] = entry
        print(f"[{key}] Box mAP50={entry['box_mAP50']} Mask mAP50={entry['mask_mAP50']} per_class_mask={mask_ap50}")

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved measured report -> {OUT_JSON}")


if __name__ == "__main__":
    main()
