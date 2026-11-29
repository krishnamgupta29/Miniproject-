"""
Phase A — Step 3A: Resumable YOLOv8-seg training on RCT-PEARL (RTX 2050 4GB safe).
Classes: 0 = treated_tooth, 1 = root_filling.
Logs GPU telemetry every 30s to CSV, pauses 120s if temp > 87 C, time box 60 min.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", "C:/dentrace_runs/ultralytics_cfg")
os.environ.setdefault("ULTRALYTICS_CACHE_DIR", "C:/dentrace_runs/ultralytics_cache")

import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_monitor import GpuTelemetryMonitor  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="D:/mini/yolov8n-seg.pt")
    parser.add_argument("--data", default="C:/dentrace_runs/datasets/rct_pearl_seg/data.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--name", default="yolov8n_seg_640")
    parser.add_argument("--project", default="C:/dentrace_runs/rct_pearl_seg")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--time_box_sec", type=float, default=3600.0)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    Path("C:/dentrace_runs/pretrained").mkdir(parents=True, exist_ok=True)
    run_dir = Path(args.project) / args.name
    run_dir.mkdir(parents=True, exist_ok=True)

    weights_path = Path(args.weights)
    if not args.resume and not weights_path.exists():
        prev_cwd = os.getcwd()
        os.chdir(weights_path.parent)
        try:
            _m = YOLO(weights_path.name)
            del _m
        finally:
            os.chdir(prev_cwd)

    model = YOLO(str(weights_path))
    monitor = GpuTelemetryMonitor(
        csv_path=run_dir / "gpu_telemetry.csv",
        sample_interval_sec=30.0,
        temp_limit_c=87.0,
        time_box_sec=args.time_box_sec,
    )
    monitor.attach_to_yolo(model)

    print(f"Starting RCT-PEARL Seg training: name={args.name}, weights={weights_path}, imgsz={args.imgsz}, batch={args.batch}")
    monitor.start()
    t0 = time.time()
    try:
        model.train(
            data=args.data,
            epochs=args.epochs,
            patience=args.patience,
            imgsz=args.imgsz,
            batch=args.batch,
            amp=True,
            device=0 if torch.cuda.is_available() else "cpu",
            workers=args.workers,
            cache=False,
            seed=42,
            deterministic=True,
            project=args.project,
            name=args.name,
            exist_ok=True,
            resume=args.resume,
            save=True,
            save_period=1,
            # Anatomical constraints: NO vertical flip; mild brightness/contrast + horizontal flip
            flipud=0.0,
            fliplr=0.5,
            hsv_h=0.0,
            hsv_s=0.0,
            hsv_v=0.15,
            degrees=8.0,
            translate=0.06,
            scale=0.12,
            shear=2.0,
            perspective=0.0,
            mosaic=0.0,
            mixup=0.0,
            copy_paste=0.0,
            plots=True,
            val=True,
        )
    finally:
        elapsed = round(time.time() - t0, 2)
        gpu_summary = monitor.stop()
        summary = {"run": args.name, "elapsed_sec": elapsed, "gpu_summary": gpu_summary}
        with open(run_dir / "run_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print("TRAIN SUMMARY:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
