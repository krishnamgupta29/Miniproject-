"""
Shared GPU telemetry logger & thermal/time-box guard for Ultralytics training on RTX 2050.
Samples nvidia-smi every 30s into a CSV file, pauses 120s if temperature stays > 87 C,
and stops gracefully at the end of an epoch if elapsed exceeds time_box_sec (default 3600s).
"""

from __future__ import annotations

import csv
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import torch


class GpuTelemetryMonitor:
    def __init__(self, csv_path: Path, sample_interval_sec: float = 30.0, temp_limit_c: float = 87.0, time_box_sec: float = 3600.0):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.sample_interval_sec = sample_interval_sec
        self.temp_limit_c = temp_limit_c
        self.time_box_sec = time_box_sec
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._pause_requested = False
        self._consecutive_hot = 0
        self.pauses_triggered = 0
        self.start_time = time.time()
        self.samples: list[dict[str, float]] = []

    def _query_gpu(self) -> dict[str, Any] | None:
        cmd = [
            "nvidia-smi",
            "--query-gpu=timestamp,temperature.gpu,clocks.current.graphics,clocks.current.memory,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw",
            "--format=csv,noheader,nounits",
        ]
        try:
            out = subprocess.check_output(cmd, text=True, timeout=5).strip()
            if not out:
                return None
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) < 9:
                return None
            def pf(s: str) -> float:
                try:
                    return float(s)
                except ValueError:
                    return 0.0
            return {
                "ts": parts[0],
                "elapsed_s": round(time.time() - self.start_time, 1),
                "temp_c": pf(parts[1]),
                "clock_gr_mhz": pf(parts[2]),
                "clock_mem_mhz": pf(parts[3]),
                "util_gpu_pct": pf(parts[4]),
                "util_mem_pct": pf(parts[5]),
                "vram_used_mb": pf(parts[6]),
                "vram_total_mb": pf(parts[7]),
                "power_w": pf(parts[8]),
            }
        except Exception:
            return None

    def _run(self) -> None:
        write_header = not self.csv_path.exists()
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow([
                    "timestamp", "elapsed_s", "temp_c", "clock_gr_mhz", "clock_mem_mhz",
                    "util_gpu_pct", "util_mem_pct", "vram_used_mb", "vram_total_mb", "power_w", "event"
                ])
                f.flush()
            while not self._stop_evt.is_set():
                row = self._query_gpu()
                if row:
                    self.samples.append(row)
                    evt = "OK"
                    if row["temp_c"] > self.temp_limit_c:
                        self._consecutive_hot += 1
                        if self._consecutive_hot >= 2:
                            self._pause_requested = True
                            evt = "THERMAL_OVER_87C"
                    else:
                        self._consecutive_hot = 0
                    writer.writerow([
                        row["ts"], row["elapsed_s"], row["temp_c"], row["clock_gr_mhz"],
                        row["clock_mem_mhz"], row["util_gpu_pct"], row["util_mem_pct"],
                        row["vram_used_mb"], row["vram_total_mb"], row["power_w"], evt
                    ])
                    f.flush()
                self._stop_evt.wait(self.sample_interval_sec)

    def start(self) -> None:
        self.start_time = time.time()
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if not self.samples:
            return {"samples": 0, "peak_temp_c": 0.0, "avg_util_pct": 0.0, "peak_vram_mb": 0.0, "pauses": self.pauses_triggered}
        return {
            "samples": len(self.samples),
            "peak_temp_c": max(s["temp_c"] for s in self.samples),
            "avg_util_pct": round(sum(s["util_gpu_pct"] for s in self.samples) / len(self.samples), 2),
            "peak_vram_mb": max(s["vram_used_mb"] for s in self.samples),
            "pauses": self.pauses_triggered,
            "csv_path": str(self.csv_path),
        }

    def attach_to_yolo(self, model: Any) -> None:
        def on_epoch_end(trainer: Any) -> None:
            # 1. Thermal protection: if GPU stays > 87 C, pause 2 minutes and continue
            if self._pause_requested:
                self._pause_requested = False
                self._consecutive_hot = 0
                self.pauses_triggered += 1
                print(f"[THERMAL GUARD] GPU > {self.temp_limit_c}C — pausing 120s to cool down (pause #{self.pauses_triggered})...")
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(["PAUSE", round(time.time() - self.start_time, 1), "", "", "", "", "", "", "", "", "THERMAL_PAUSE_120S"])
                time.sleep(120.0)

            # 2. Time box guard (default 60 min)
            if (time.time() - self.start_time) >= self.time_box_sec:
                print(f"[TIME BOX] Reached {self.time_box_sec}s limit — stopping gracefully at epoch {getattr(trainer, 'epoch', '?')}.")
                trainer.stop = True

        model.add_callback("on_train_epoch_end", on_epoch_end)
