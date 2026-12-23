"""
Trains the Stage-2 GYU-DET Multi-Label Crop Verifier (`ConvNeXt-Tiny`).

Saves `checkpoints/gyu_det_verifier_best.pth` containing:
  - model_state_dict
  - backbone, classes, img_size, context_ratio
  - class_thresholds (tuned per class for max F1 on val)
  - val_metrics (per-class Precision / Recall / F1 / Support)
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.models.verifier import (
    GYU_VERIFIER_CLASSES,
    build_verifier_model,
    preprocess_crop,
)


class GYUCropDataset(Dataset):
    def __init__(
        self,
        manifest_path: Path,
        data_root: Path,
        split: str,
        classes: List[str],
        img_size: int = 224,
        is_train: bool = False,
    ):
        self.data_root = data_root
        self.classes = list(classes)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.img_size = img_size
        self.is_train = is_train
        self.records: List[Dict] = []

        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("split") == split:
                    self.records.append(rec)

    def __len__(self) -> int:
        return len(self.records)

    def class_positive_counts(self) -> np.ndarray:
        counts = np.zeros(len(self.classes), dtype=np.float64)
        for rec in self.records:
            for lbl in rec.get("labels", []):
                if lbl in self.class_to_idx:
                    counts[self.class_to_idx[lbl]] += 1.0
        return counts

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        img_p = self.data_root / rec["crop_path"]
        img_bgr = cv2.imread(str(img_p))
        if img_bgr is None:
            img_rgb = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        else:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        if self.is_train:
            if np.random.rand() < 0.5:
                img_rgb = np.ascontiguousarray(img_rgb[:, ::-1, :])
            if np.random.rand() < 0.3:
                img_rgb = np.ascontiguousarray(img_rgb[::-1, :, :])
            if np.random.rand() < 0.5:
                alpha = float(np.random.uniform(0.85, 1.15))
                beta = float(np.random.uniform(-15.0, 15.0))
                img_rgb = np.clip(img_rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        x = preprocess_crop(img_rgb, img_size=self.img_size)
        y = np.zeros(len(self.classes), dtype=np.float32)
        for lbl in rec.get("labels", []):
            if lbl in self.class_to_idx:
                y[self.class_to_idx[lbl]] = 1.0
        return x, torch.from_numpy(y)


def compute_metrics_and_thresholds(
    probs: np.ndarray,
    targets: np.ndarray,
    classes: List[str],
    fixed_thresholds: Dict[str, float] | None = None,
) -> Tuple[float, Dict[str, float], Dict[str, Dict[str, float]]]:
    thresholds: Dict[str, float] = {}
    per_class: Dict[str, Dict[str, float]] = {}
    f1s: List[float] = []

    grid = np.linspace(0.25, 0.90, 14)
    for idx, cls_name in enumerate(classes):
        y_true = targets[:, idx] >= 0.5
        y_prob = probs[:, idx]
        support = int(y_true.sum())

        if fixed_thresholds is not None and cls_name in fixed_thresholds:
            best_t = float(fixed_thresholds[cls_name])
            pred = y_prob >= best_t
            tp = float((pred & y_true).sum())
            fp = float((pred & ~y_true).sum())
            fn = float((~pred & y_true).sum())
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            best_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        else:
            best_t, best_f1, prec, rec = 0.5, -1.0, 0.0, 0.0
            for t in grid:
                pred = y_prob >= t
                tp = float((pred & y_true).sum())
                fp = float((pred & ~y_true).sum())
                fn = float((~pred & y_true).sum())
                p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
                if f1 > best_f1:
                    best_f1 = f1
                    best_t = float(round(float(t), 2))
                    prec, rec = p, r

        thresholds[cls_name] = best_t
        per_class[cls_name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(max(0.0, best_f1), 4),
            "threshold": best_t,
            "support": support,
        }
        if support > 0:
            f1s.append(max(0.0, best_f1))

    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    return macro_f1, thresholds, per_class


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, classes: List[str], fixed_thresholds=None):
    model.eval()
    all_probs, all_targets = [], []
    use_amp = device.type == "cuda"
    for x, y in tqdm(loader, desc="Eval", leave=False):
        x = x.to(device, non_blocking=use_amp)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        all_probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        all_targets.append(y.numpy())
    probs = np.concatenate(all_probs, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    return compute_metrics_and_thresholds(probs, targets, classes, fixed_thresholds=fixed_thresholds)


def main():
    parser = argparse.ArgumentParser(description="Train Stage-2 GYU-DET multi-label crop verifier")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--backbone", type=str, default="convnext_tiny.fb_in22k_ft_in1k")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--context-ratio", type=float, default=0.35)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--checkpoint-name", type=str, default="gyu_det_verifier_best.pth")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = list(GYU_VERIFIER_CLASSES)
    manifest_p = Path(args.manifest)
    data_root = Path(args.data_root)
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / args.checkpoint_name

    train_ds = GYUCropDataset(manifest_p, data_root, "train", classes, args.img_size, is_train=True)
    val_ds = GYUCropDataset(manifest_p, data_root, "val", classes, args.img_size, is_train=False)
    test_ds = GYUCropDataset(manifest_p, data_root, "test", classes, args.img_size, is_train=False)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError(f"Empty GYU-DET splits: train={len(train_ds)}, val={len(val_ds)}")

    pos_counts = train_ds.class_positive_counts()
    neg_counts = len(train_ds) - pos_counts
    pos_weight = np.clip(neg_counts / np.maximum(pos_counts, 1.0), 1.0, 12.0).astype(np.float32)
    print(f"=== Training GYU-DET Verifier ({args.backbone} | {device}) ===")
    print(f"Samples: train={len(train_ds)} | val={len(val_ds)} | test={len(test_ds)}")
    print(f"Train positives: {dict(zip(classes, pos_counts.astype(int).tolist()))}")
    print(f"pos_weight:      {dict(zip(classes, [round(float(x), 2) for x in pos_weight]))}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"), drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda")) if len(test_ds) > 0 else None

    model = build_verifier_model(backbone=args.backbone, num_classes=len(classes), pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.from_numpy(pos_weight).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_f1 = -1.0
    best_thresholds: Dict[str, float] = {}
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            x = x.to(device, non_blocking=(device.type == "cuda"))
            y = y.to(device, non_blocking=(device.type == "cuda"))
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())
        scheduler.step()

        val_f1, thresholds, per_class = evaluate(model, val_loader, device, classes)
        avg_loss = running_loss / max(1, len(train_loader))
        print(f"Epoch {epoch} ({time.time() - t0:.1f}s) | loss={avg_loss:.4f} | val_macro_F1={val_f1:.4f}")
        for cls_name, m in per_class.items():
            print(f"  {cls_name:14s}: F1={m['f1']:.4f} | Prec={m['precision']:.4f} | Rec={m['recall']:.4f} | thr={m['threshold']:.2f} (n={m['support']})")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_thresholds = thresholds
            torch.save({
                "epoch": epoch,
                "backbone": args.backbone,
                "classes": classes,
                "img_size": args.img_size,
                "context_ratio": args.context_ratio,
                "threshold": 0.5,
                "class_thresholds": thresholds,
                "val_macro_f1": val_f1,
                "val_metrics": per_class,
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            }, best_path)
            print(f"[Verifier] Saved new best checkpoint (val_macro_F1={best_f1:.4f}) -> {best_path}")

    if test_loader is not None and best_path.exists():
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        test_f1, _, test_per_class = evaluate(model, test_loader, device, classes, fixed_thresholds=best_thresholds)
        print(f"\n=== Held-Out Test Split Evaluation (macro_F1={test_f1:.4f}) ===")
        for cls_name, m in test_per_class.items():
            print(f"  {cls_name:14s}: F1={m['f1']:.4f} | Prec={m['precision']:.4f} | Rec={m['recall']:.4f} | thr={m['threshold']:.2f} (n={m['support']})")


if __name__ == "__main__":
    main()
