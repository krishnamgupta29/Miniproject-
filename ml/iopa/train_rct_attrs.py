"""
Phase A — Step 3B: Train anatomical-context quality classifiers on RCT-PEARL.
Trains ONLY attributes with >= 30 positive instances in BOTH train and test splits:
  1) Filling quality multi-label ResNet18 (3 heads):
       - obturation_length_inadequate (!= Correct) -> "suspected inadequate obturation (obturation length)"
       - lateral_adaptation_incorrect (Incorrect)  -> "suspected inadequate obturation (lateral adaptation)"
       - voids_present (Present)                   -> "suspected inadequate obturation (voids)"
  2) Tooth coronal restoration ResNet18 (1 binary head):
       - coronal_restoration_inadequate            -> "suspected inadequate obturation (coronal restoration)"

Explicitly NOT measured (too few positives in train/test):
  - preparation_irregularities (27 positives in test < 30)
  - separated_instruments (7 positives in test < 30)
  - missed_canals (4 train, 3 test < 30)
  - Overfilled alone (24 positives in test < 30)

Uses 30s GPU telemetry CSV + thermal/time guards, AMP, seed 42, deterministic splits,
tunes classification thresholds strictly on val, evaluates ONCE on held-out test.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TORCH_HOME", "C:/dentrace_runs/torch_cache")

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_monitor import GpuTelemetryMonitor  # noqa: E402

SEED = 42
MANIFEST_PATH = Path(r"C:\dentrace_runs\datasets\rct_pearl_attrs\manifest.json")
OUT_ROOT = Path(r"C:\dentrace_runs\rct_pearl_attrs")


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class CropDataset(Dataset):
    def __init__(self, items: list[dict[str, Any]], label_keys: list[str], augment: bool = False):
        self.items = items
        self.label_keys = label_keys
        self.augment = augment
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rec = self.items[idx]
        img = cv2.imread(rec["crop_path"])
        if img is None:
            img = np.zeros((224, 224, 3), dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.augment:
            # Horizontal flip ONLY (no vertical flip)
            if random.random() < 0.5:
                img = np.fliplr(img).copy()
            # Mild brightness/contrast jitter
            if random.random() < 0.7:
                alpha = random.uniform(0.88, 1.12)
                beta = random.uniform(-12.0, 12.0)
                img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        arr = img.transpose(2, 0, 1).astype(np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        y = np.array([float(rec[k]) for k in self.label_keys], dtype=np.float32)
        return torch.from_numpy(arr), torch.from_numpy(y)


def build_resnet18(num_outputs: int) -> nn.Module:
    try:
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    except Exception:
        m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, num_outputs)
    return m


def eval_probs(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_all, y_all = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(xb)
                probs = torch.sigmoid(logits)
            probs_all.append(probs.cpu().numpy())
            y_all.append(yb.numpy())
    return np.vstack(probs_all), np.vstack(y_all)


def tune_thresholds_on_val(probs: np.ndarray, targets: np.ndarray, label_keys: list[str]) -> list[float]:
    ths = []
    for k in range(len(label_keys)):
        yk = targets[:, k].astype(int)
        pk = probs[:, k]
        best_th, best_f1 = 0.5, -1.0
        for th in np.linspace(0.20, 0.80, 25):
            pred = (pk >= th).astype(int)
            _, _, f1, _ = precision_recall_fscore_support(yk, pred, average="binary", zero_division=0)
            if f1 > best_f1:
                best_f1 = float(f1)
                best_th = float(round(th, 3))
        ths.append(best_th)
    return ths


def compute_attr_metrics(probs: np.ndarray, targets: np.ndarray, ths: list[float], label_keys: list[str], vocab_names: dict[str, str]) -> dict[str, Any]:
    out = {}
    for k, lk in enumerate(label_keys):
        yk = targets[:, k].astype(int)
        pk = probs[:, k]
        pred = (pk >= ths[k]).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(yk, pred, average="binary", zero_division=0)
        pos_sup = int(np.sum(yk == 1))
        neg_sup = int(np.sum(yk == 0))
        tp = int(np.sum((yk == 1) & (pred == 1)))
        fp = int(np.sum((yk == 0) & (pred == 1)))
        fn = int(np.sum((yk == 1) & (pred == 0)))
        out[lk] = {
            "output_label": vocab_names[lk],
            "threshold": ths[k],
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f1), 4),
            "support_positive": pos_sup,
            "support_negative": neg_sup,
            "support_total": int(len(yk)),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    return out


def train_head(
    run_name: str,
    samples: dict[str, list[dict[str, Any]]],
    label_keys: list[str],
    vocab_names: dict[str, str],
    epochs: int = 35,
    batch_size: int = 32,
    patience: int = 10,
) -> dict[str, Any]:
    seed_everything(SEED)
    run_dir = OUT_ROOT / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ds_tr = CropDataset(samples["train"], label_keys, augment=True)
    ds_va = CropDataset(samples["val"], label_keys, augment=False)
    ds_te = CropDataset(samples["test"], label_keys, augment=False)

    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    dl_te = DataLoader(ds_te, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    # Class-imbalance positive weights computed ONLY from train split
    tr_y = np.array([[float(r[k]) for k in label_keys] for r in samples["train"]], dtype=np.float32)
    pos_cnt = np.maximum(tr_y.sum(axis=0), 1.0)
    neg_cnt = np.maximum(len(tr_y) - pos_cnt, 1.0)
    pos_weight = torch.tensor(np.clip(neg_cnt / pos_cnt, 1.0, 5.0), dtype=torch.float32, device=device)

    model = build_resnet18(len(label_keys)).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    monitor = GpuTelemetryMonitor(run_dir / "gpu_telemetry.csv", sample_interval_sec=30.0, temp_limit_c=87.0, time_box_sec=3600.0)
    monitor.start()

    best_val_macro_f1 = -1.0
    best_epoch = -1
    no_improve = 0
    best_ckpt = run_dir / "best.pt"
    last_ckpt = run_dir / "last.pt"
    history = []

    t0 = time.time()
    try:
        for ep in range(1, epochs + 1):
            model.train()
            ep_loss = 0.0
            n_items = 0
            for xb, yb in dl_tr:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                ep_loss += float(loss.item()) * xb.size(0)
                n_items += xb.size(0)
            scheduler.step()

            val_probs, val_y = eval_probs(model, dl_va, device)
            val_ths = tune_thresholds_on_val(val_probs, val_y, label_keys)
            val_m = compute_attr_metrics(val_probs, val_y, val_ths, label_keys, vocab_names)
            macro_f1 = float(np.mean([val_m[k]["f1"] for k in label_keys]))
            history.append({"epoch": ep, "train_loss": round(ep_loss / max(n_items, 1), 4), "val_macro_f1": round(macro_f1, 4)})

            torch.save({"epoch": ep, "state_dict": model.state_dict(), "val_ths": val_ths}, last_ckpt)
            if macro_f1 > best_val_macro_f1:
                best_val_macro_f1 = macro_f1
                best_epoch = ep
                no_improve = 0
                torch.save({"epoch": ep, "state_dict": model.state_dict(), "val_ths": val_ths}, best_ckpt)
            else:
                no_improve += 1

            # Thermal pause guard
            if monitor._pause_requested:
                monitor._pause_requested = False
                monitor.pauses_triggered += 1
                time.sleep(120.0)
            if no_improve >= patience or (time.time() - t0) >= 3500.0:
                break
    finally:
        gpu_summary = monitor.stop()

    # Load best checkpoint, compute final VAL thresholds, and evaluate ONCE on TEST
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    val_probs, val_y = eval_probs(model, dl_va, device)
    final_ths = tune_thresholds_on_val(val_probs, val_y, label_keys)
    val_metrics = compute_attr_metrics(val_probs, val_y, final_ths, label_keys, vocab_names)

    test_probs, test_y = eval_probs(model, dl_te, device)
    test_metrics = compute_attr_metrics(test_probs, test_y, final_ths, label_keys, vocab_names)

    res = {
        "run_name": run_name,
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_macro_f1, 4),
        "elapsed_sec": round(time.time() - t0, 2),
        "best_checkpoint": str(best_ckpt),
        "last_checkpoint": str(last_ckpt),
        "gpu_summary": gpu_summary,
        "val_tuned_thresholds": dict(zip(label_keys, final_ths)),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "history": history,
    }
    with open(run_dir / "attr_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    filling_res = train_head(
        run_name="rct_filling_quality_resnet18",
        samples=manifest["filling_samples"],
        label_keys=["length_inadequate", "lateral_incorrect", "voids_present"],
        vocab_names={
            "length_inadequate": "suspected inadequate obturation (obturation length)",
            "lateral_incorrect": "suspected inadequate obturation (lateral adaptation)",
            "voids_present": "suspected inadequate obturation (voids)",
        },
        epochs=args.epochs,
        batch_size=args.batch,
    )

    coronal_res = train_head(
        run_name="rct_coronal_quality_resnet18",
        samples=manifest["tooth_samples"],
        label_keys=["coronal_inadequate"],
        vocab_names={"coronal_inadequate": "suspected inadequate obturation (coronal restoration)"},
        epochs=args.epochs,
        batch_size=args.batch,
    )

    not_measured = {
        "preparation_irregularities": "not measured (too few positives: 127 train, 27 test < 30 threshold)",
        "obturation_length_overfilled_only": "not measured separately (24 test positives < 30; combined with Underfilled into obturation length)",
        "separated_instruments": "not measured (too few positives: 30 train, 7 test < 30 threshold)",
        "missed_canals": "not measured (too few positives: 4 train, 3 test < 30 threshold)",
    }

    combined = {"filling_quality": filling_res, "coronal_restoration": coronal_res, "not_measured": not_measured}
    with open(OUT_ROOT / "all_attr_results.json", "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)
    print(json.dumps({
        "filling_test_metrics": filling_res["test_metrics"],
        "coronal_test_metrics": coronal_res["test_metrics"],
        "not_measured": not_measured,
    }, indent=2))


if __name__ == "__main__":
    main()
