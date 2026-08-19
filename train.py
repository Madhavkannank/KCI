import os
import sys
import time
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset.dacl_dataset import DACL10kDataset
from src.models.segmentor import DefectSegmentorFPN, CombinedFocalDiceLoss
from src.models.metrics import SegmentationMetrics
from src.dataset import TARGET_CLASSES

def parse_args():
    parser = argparse.ArgumentParser(description="Train FPN + EfficientNet-B4 for Infrastructure Defect Segmentation")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Physical batch size per GPU step")
    parser.add_argument("--accum-steps", type=int, default=2, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--img-size", type=int, default=512, help="Input resolution (height/width)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--checkpoint-name", type=str, default="fpn_efficientnet_b4_best.pth", help="Checkpoint filename")
    parser.add_argument("--masks-root", type=str, default="data/masks", help="Masks root directory")
    parser.add_argument("--ignore-index", type=int, default=255, help="Ignore index for loss computation")
    return parser.parse_args()

def train_epoch(model, dataloader, criterion, optimizer, scaler, device, accum_steps):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()

    pbar = tqdm(dataloader, desc="Training")
    for step, batch in enumerate(pbar):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        with torch.cuda.amp.autocast():
            logits = model(images)
            loss = criterion(logits, masks)
            loss = loss / accum_steps

        scaler.scale(loss).backward()

        if (step + 1) % accum_steps == 0 or (step + 1) == len(dataloader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += loss.item() * accum_steps
        pbar.set_postfix({"Loss": f"{total_loss / (step + 1):.4f}"})

    return total_loss / len(dataloader)

@torch.no_grad()
def validate(model, dataloader, criterion, metrics_calc, device):
    model.eval()
    total_loss = 0.0
    metrics_calc.reset()

    pbar = tqdm(dataloader, desc="Validation")
    for batch in pbar:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        with torch.cuda.amp.autocast():
            logits = model(images)
            loss = criterion(logits, masks)

        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        metrics_calc.update(preds, masks)

    metrics = metrics_calc.compute()
    metrics["val_loss"] = total_loss / len(dataloader)
    return metrics

def main():
    args = parse_args()
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    device = torch.device(args.device)

    print(f"=== Starting Training (Device: {device}) ===")
    print(f"Params: Epochs={args.epochs}, Batch={args.batch_size}, LR={args.lr}, Res={args.img_size}x{args.img_size}")
    print(f"Config: Masks={args.masks_root}, Checkpoint={args.checkpoint_name}, IgnoreIndex={args.ignore_index}")

    train_ds = DACL10kDataset(masks_root=args.masks_root, split="train", image_size=(args.img_size, args.img_size), is_train=True)
    val_ds = DACL10kDataset(masks_root=args.masks_root, split="validation", image_size=(args.img_size, args.img_size), is_train=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    print(f"Dataset Loaded: Train={len(train_ds)} samples | Val={len(val_ds)} samples")

    model = DefectSegmentorFPN(num_classes=5).to(device)
    criterion = CombinedFocalDiceLoss(num_classes=5, ignore_index=args.ignore_index).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler()
    metrics_calc = SegmentationMetrics(num_classes=5, ignore_index=args.ignore_index)

    best_miou = 0.0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, args.epochs + 1):
        print(f"\n--- Epoch {epoch}/{args.epochs} ---")
        start_time = time.time()
        
        train_loss = train_epoch(model, train_loader, criterion, optimizer, scaler, device, args.accum_steps)
        val_metrics = validate(model, val_loader, criterion, metrics_calc, device)
        scheduler.step()

        elapsed = time.time() - start_time
        val_miou = val_metrics["mIoU"]
        run_peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if torch.cuda.is_available() else 0.0
        run_peak_vram_gb = run_peak_vram_mb / 1024.0

        print(f"Epoch {epoch} finished in {elapsed:.1f}s | Run Peak VRAM: {run_peak_vram_gb:.2f} GB ({run_peak_vram_mb:.1f} MB) | Train Loss: {train_loss:.4f} | Val Loss: {val_metrics['val_loss']:.4f} | Val mIoU: {val_miou:.4f}")
        for cls_name in TARGET_CLASSES:
            print(f"  {cls_name:15s}: IoU={val_metrics[f'{cls_name}_IoU']:.4f} | Prec={val_metrics[f'{cls_name}_Precision']:.4f} | Rec={val_metrics[f'{cls_name}_Recall']:.4f}")

        # Checkpoint saving
        if val_miou > best_miou:
            best_miou = val_miou
            checkpoint_path = os.path.join(args.checkpoint_dir, args.checkpoint_name)
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_miou": best_miou,
                "val_metrics": val_metrics,
                "peak_vram_gb": run_peak_vram_gb
            }, checkpoint_path)
            print(f"[Checkpoint] Saved new best model (mIoU: {best_miou:.4f}) to {checkpoint_path}")

    print(f"\n=== Training Complete. Best Validation mIoU: {best_miou:.4f} ===")

if __name__ == "__main__":
    main()
