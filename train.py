import os
import sys
import gc
import time
import shutil
import argparse
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import get_target_classes
from src.dataset.dacl_dataset import DACL10kDataset
from src.dataset.unified_dataset import UnifiedDefectDataset, build_balanced_sampler
from src.models.segmentor import (
    DefectSegmentorFPN,
    DefectSegmentor,
    CombinedFocalDiceLoss,
    PartialMultiLabelLoss,
)
from src.models.metrics import SegmentationMetrics, MultiLabelSegmentationMetrics
from src.models.thresholds import PerClassThresholdTuner

try:
    import torch_xla.core.xla_model as xm
    HAS_TORCH_XLA = True
except ImportError:
    xm = None
    HAS_TORCH_XLA = False


def resolve_device(requested: str = "auto") -> Tuple[torch.device, str]:
    """
    Resolves compute backend:
      - 'tpu': Native TorchTPU (PyTorch 2.x+)
      - 'xla': Legacy torch_xla TPU
      - 'cuda': NVIDIA GPU
      - 'cpu': CPU fallback
    """
    req = (requested or "auto").lower()
    if req == "auto":
        if hasattr(torch, "tpu") and torch.tpu.is_available():
            return torch.device("tpu"), "tpu"
        if HAS_TORCH_XLA:
            try:
                return xm.xla_device(), "xla"
            except Exception:
                pass
        if torch.cuda.is_available():
            return torch.device("cuda"), "cuda"
        return torch.device("cpu"), "cpu"

    if req == "xla":
        if not HAS_TORCH_XLA:
            raise RuntimeError("Requested --device xla, but torch_xla is not installed.")
        return xm.xla_device(), "xla"
    if req == "tpu":
        return torch.device("tpu"), "tpu"
    if req == "cuda":
        return torch.device("cuda"), "cuda"
    return torch.device("cpu"), "cpu"


def parse_args():
    parser = argparse.ArgumentParser(description="Train KCI Infrastructure Defect Segmentation")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML training config")
    parser.add_argument("--manifest", type=str, default=None, help="Path to unified_manifest.jsonl")
    parser.add_argument("--data-root", type=str, default=None, help="Optional root directory for relative manifest paths")
    parser.add_argument("--architecture", type=str, default="FPN", help="Segformer, UPerNet, DPT, FPN, UnetPlusPlus, DeepLabV3Plus, Unet, MAnet")
    parser.add_argument("--encoder", type=str, default="efficientnet-b4", help="Backbone encoder name (e.g. mit_b5, tu-convnext_base.fb_in22k_ft_in1k_384)")
    parser.add_argument("--class-mode", type=str, default="4cls", choices=["4cls", "15cls", "20cls"], help="4cls (legacy), 15cls (defects), or 20cls (Option 1: defects + components)")
    parser.add_argument("--multi-label", action="store_true", help="Enable multi-label sigmoid training with partial-label masking")
    parser.add_argument("--balanced-sampler", action="store_true", help="Use inverse-sqrt class/dataset balanced sampler")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--warmup-epochs", type=int, default=2, help="Linear LR warmup epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Physical batch size per step")
    parser.add_argument("--accum-steps", type=int, default=2, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate")
    parser.add_argument("--img-size", type=int, default=512, help="Input resolution (height/width)")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker count")
    parser.add_argument("--threshold", type=float, default=0.45, help="Default probability threshold for multi-label metrics")
    parser.add_argument("--tta", action="store_true", help="Enable horizontal-flip TTA during validation")
    parser.add_argument("--tune-thresholds", action="store_true", help="Sweep per-class thresholds on validation after training")
    parser.add_argument("--device", type=str, default="auto", help="auto, tpu, xla, cuda, or cpu")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--checkpoint-name", type=str, default="fpn_efficientnet_b4_best.pth")
    parser.add_argument("--drive-backup-dir", type=str, default=None, help="Optional Google Drive folder to mirror checkpoints")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from")
    parser.add_argument("--masks-root", type=str, default="data/masks", help="Legacy masks root directory")
    parser.add_argument("--ignore-index", type=int, default=255, help="Ignore index for legacy single-label loss")
    return parser.parse_args()


def apply_yaml_config(args: argparse.Namespace) -> argparse.Namespace:
    if not args.config:
        return args
    with open(args.config, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f) or {}

    argv_str = " ".join(sys.argv[1:])
    def _cli_set(flag: str) -> bool:
        return flag in argv_str

    ds_cfg = cfg.get("dataset", {})
    mdl_cfg = cfg.get("model", {})
    trn_cfg = cfg.get("training", {})

    if not _cli_set("--manifest"):
        args.manifest = ds_cfg.get("manifest", args.manifest)
    if not _cli_set("--data-root"):
        args.data_root = ds_cfg.get("data_root", args.data_root)
    if not _cli_set("--class-mode"):
        args.class_mode = ds_cfg.get("class_mode", args.class_mode)
    if not _cli_set("--multi-label"):
        args.multi_label = bool(ds_cfg.get("multi_label", args.multi_label))
    if not _cli_set("--balanced-sampler"):
        args.balanced_sampler = bool(ds_cfg.get("balanced_sampler", args.balanced_sampler))
    if not _cli_set("--masks-root"):
        args.masks_root = ds_cfg.get("masks_root", args.masks_root)
    if not _cli_set("--ignore-index"):
        args.ignore_index = int(ds_cfg.get("ignore_index", args.ignore_index))

    if not _cli_set("--architecture"):
        args.architecture = mdl_cfg.get("architecture", args.architecture)
    if not _cli_set("--encoder"):
        args.encoder = mdl_cfg.get("encoder", args.encoder)

    if not _cli_set("--epochs"):
        args.epochs = int(trn_cfg.get("epochs", args.epochs))
    if not _cli_set("--warmup-epochs"):
        args.warmup_epochs = int(trn_cfg.get("warmup_epochs", args.warmup_epochs))
    if not _cli_set("--batch-size"):
        args.batch_size = int(trn_cfg.get("batch_size", args.batch_size))
    if not _cli_set("--accum-steps"):
        args.accum_steps = int(trn_cfg.get("accum_steps", args.accum_steps))
    if not _cli_set("--lr"):
        args.lr = float(trn_cfg.get("learning_rate", args.lr))
    if not _cli_set("--img-size"):
        img_sz = trn_cfg.get("image_size", args.img_size)
        args.img_size = int(img_sz[0] if isinstance(img_sz, (list, tuple)) else img_sz)
    if not _cli_set("--num-workers"):
        args.num_workers = int(trn_cfg.get("num_workers", args.num_workers))
    if not _cli_set("--threshold"):
        args.threshold = float(trn_cfg.get("threshold", args.threshold))
    if not _cli_set("--tta"):
        args.tta = bool(trn_cfg.get("tta", args.tta))
    if not _cli_set("--tune-thresholds"):
        args.tune_thresholds = bool(trn_cfg.get("tune_thresholds", args.tune_thresholds))
    if not _cli_set("--checkpoint-dir"):
        args.checkpoint_dir = trn_cfg.get("checkpoint_dir", args.checkpoint_dir)
    if not _cli_set("--checkpoint-name"):
        args.checkpoint_name = trn_cfg.get("checkpoint_name", args.checkpoint_name)
    if not _cli_set("--drive-backup-dir"):
        args.drive_backup_dir = trn_cfg.get("drive_backup_dir", args.drive_backup_dir)
    return args


def _make_scheduler(optimizer, epochs: int, warmup_epochs: int):
    warmup = max(0, min(warmup_epochs, epochs - 1))
    if warmup == 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    def lr_lambda(epoch_idx: int) -> float:
        if epoch_idx < warmup:
            return float(epoch_idx + 1) / float(warmup)
        progress = float(epoch_idx - warmup) / float(max(1, epochs - warmup))
        return 0.5 * (1.0 + float(np.cos(np.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _autocast_ctx(backend: str):
    if backend == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16, enabled=True)
    if backend in ("tpu", "xla"):
        return torch.amp.autocast(backend, dtype=torch.bfloat16, enabled=True)
    return torch.amp.autocast("cpu", enabled=False)


def train_epoch(model, dataloader, criterion, optimizer, scaler, device, backend: str, accum_steps: int, multi_label: bool):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    use_scaler = (backend == "cuda")

    pbar = tqdm(dataloader, desc="Training")
    for step, batch in enumerate(pbar):
        images = batch["image"].to(device, non_blocking=(backend == "cuda"))
        masks = batch["mask"].to(device, non_blocking=(backend == "cuda"))
        valid_mask = batch.get("valid_mask")
        if valid_mask is not None:
            valid_mask = valid_mask.to(device, non_blocking=(backend == "cuda"))

        with _autocast_ctx(backend):
            logits = model(images)
            if multi_label:
                loss = criterion(logits, masks, valid_mask=valid_mask)
            else:
                loss = criterion(logits, masks)
            loss = loss / accum_steps

        if use_scaler:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % accum_steps == 0 or (step + 1) == len(dataloader):
            if use_scaler:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            elif backend == "xla":
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                xm.optimizer_step(optimizer, barrier=True)
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        elif backend == "xla":
            xm.mark_step()

        total_loss += loss.item() * accum_steps
        pbar.set_postfix({"Loss": f"{total_loss / (step + 1):.4f}"})

    return total_loss / max(1, len(dataloader))


@torch.no_grad()
def validate(
    model,
    dataloader,
    criterion,
    metrics_calc,
    device,
    backend: str,
    multi_label: bool,
    use_tta: bool = False,
    tuner: Optional[PerClassThresholdTuner] = None,
):
    model.eval()
    total_loss = 0.0
    metrics_calc.reset()

    pbar = tqdm(dataloader, desc="Validation")
    for batch in pbar:
        images = batch["image"].to(device, non_blocking=(backend == "cuda"))
        masks = batch["mask"].to(device, non_blocking=(backend == "cuda"))
        valid_mask = batch.get("valid_mask")
        if valid_mask is not None:
            valid_mask = valid_mask.to(device, non_blocking=(backend == "cuda"))

        with _autocast_ctx(backend):
            logits = model(images)
            if use_tta:
                flipped_logits = model(torch.flip(images, dims=[3]))
                logits = 0.5 * (logits + torch.flip(flipped_logits, dims=[3]))

            if multi_label:
                loss = criterion(logits, masks, valid_mask=valid_mask)
            else:
                loss = criterion(logits, masks)

        total_loss += loss.item()
        if multi_label:
            probs = torch.sigmoid(logits.float())
            metrics_calc.update(probs, masks, valid_mask=valid_mask)
            if tuner is not None:
                tuner.update(probs, masks, valid_mask=valid_mask)
        else:
            preds = torch.argmax(logits, dim=1)
            metrics_calc.update(preds, masks)

        if backend == "xla":
            xm.mark_step()

    metrics = metrics_calc.compute()
    metrics["val_loss"] = total_loss / max(1, len(dataloader))
    return metrics


def _mirror_to_drive(src_path: Path, drive_dir: Optional[str]):
    if not drive_dir:
        return
    dst_dir = Path(drive_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_path, dst_dir / src_path.name)


def _cpu_state_dict(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    return {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in state_dict.items()}


def main():
    args = apply_yaml_config(parse_args())
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    device, backend = resolve_device(args.device)
    target_classes = get_target_classes(args.class_mode)

    print(f"=== Starting KCI Training (Device: {device} | Backend: {backend}) ===")
    print(
        f"Model: {args.architecture} + {args.encoder} | Classes={len(target_classes)} ({args.class_mode}) | "
        f"MultiLabel={args.multi_label} | Res={args.img_size}x{args.img_size}"
    )
    print(
        f"Params: Epochs={args.epochs}, Batch={args.batch_size}x{args.accum_steps}, "
        f"LR={args.lr}, TTA={args.tta}, TuneThresholds={args.tune_thresholds}"
    )

    is_tpu = backend in ("tpu", "xla")
    pin_mem = (backend == "cuda")

    if args.manifest:
        train_ds = UnifiedDefectDataset(
            manifest_path=args.manifest,
            split="train",
            target_classes=target_classes,
            image_size=(args.img_size, args.img_size),
            is_train=True,
            data_root=args.data_root,
        )
        val_ds = UnifiedDefectDataset(
            manifest_path=args.manifest,
            split="val",
            target_classes=target_classes,
            image_size=(args.img_size, args.img_size),
            is_train=False,
            data_root=args.data_root,
        )
        if len(train_ds) == 0:
            raise RuntimeError(f"No training samples found in manifest: {args.manifest}")
        if len(val_ds) == 0:
            raise RuntimeError(f"No validation samples found in manifest: {args.manifest}")
        sampler = build_balanced_sampler(train_ds.records, target_classes) if args.balanced_sampler else None
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=pin_mem,
            drop_last=is_tpu,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_mem,
            drop_last=False,
        )
    else:
        train_ds = DACL10kDataset(
            masks_root=args.masks_root,
            split="train",
            image_size=(args.img_size, args.img_size),
            is_train=True,
            use_multi_label=args.multi_label,
        )
        val_ds = DACL10kDataset(
            masks_root=args.masks_root,
            split="validation",
            image_size=(args.img_size, args.img_size),
            is_train=False,
            use_multi_label=args.multi_label,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=pin_mem,
            drop_last=is_tpu,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_mem,
        )

    print(f"Dataset Loaded: Train={len(train_ds)} samples | Val={len(val_ds)} samples")

    num_out_channels = len(target_classes) if args.multi_label else (len(target_classes) + 1)
    if args.architecture == "FPN" and args.encoder == "efficientnet-b4" and not args.multi_label and args.class_mode == "4cls":
        model = DefectSegmentorFPN(num_classes=num_out_channels).to(device)
    else:
        model = DefectSegmentor(
            architecture=args.architecture,
            encoder_name=args.encoder,
            encoder_weights="imagenet",
            in_channels=3,
            num_classes=num_out_channels,
        ).to(device)

    if args.multi_label:
        criterion = PartialMultiLabelLoss(num_classes=num_out_channels).to(device)
        metrics_calc = MultiLabelSegmentationMetrics(class_names=target_classes, threshold=args.threshold)
    else:
        criterion = CombinedFocalDiceLoss(num_classes=num_out_channels, ignore_index=args.ignore_index).to(device)
        metrics_calc = SegmentationMetrics(num_classes=num_out_channels, ignore_index=args.ignore_index)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = _make_scheduler(optimizer, args.epochs, args.warmup_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(backend == "cuda"))

    start_epoch = 1
    best_miou = 0.0
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_miou = float(ckpt.get("best_miou", 0.0))
        del ckpt
        gc.collect()
        print(f"[Resume] Resumed from {args.resume} at epoch {start_epoch} (best_miou={best_miou:.4f})")

    if backend == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_ckpt_path = Path(args.checkpoint_dir) / args.checkpoint_name
    last_ckpt_path = Path(args.checkpoint_dir) / f"last_{args.checkpoint_name}"

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"\n--- Epoch {epoch}/{args.epochs} ---")
        start_time = time.time()

        train_loss = train_epoch(model, train_loader, criterion, optimizer, scaler, device, backend, args.accum_steps, args.multi_label)
        val_metrics = validate(model, val_loader, criterion, metrics_calc, device, backend, args.multi_label, use_tta=args.tta)
        scheduler.step()

        elapsed = time.time() - start_time
        val_miou = val_metrics["mIoU"]
        run_peak_vram_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if backend == "cuda" else 0.0

        print(
            f"Epoch {epoch} finished in {elapsed:.1f}s | Peak VRAM: {run_peak_vram_gb:.2f} GB | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_metrics['val_loss']:.4f} | Val mIoU: {val_miou:.4f}"
        )
        for cls_name in target_classes:
            print(
                f"  {cls_name:15s}: IoU={val_metrics[f'{cls_name}_IoU']:.4f} | "
                f"Prec={val_metrics[f'{cls_name}_Precision']:.4f} | Rec={val_metrics[f'{cls_name}_Recall']:.4f}"
            )

        best_payload = {
            "epoch": epoch,
            "model_state_dict": _cpu_state_dict(model.state_dict()),
            "best_miou": max(best_miou, val_miou),
            "val_metrics": val_metrics,
            "peak_vram_gb": run_peak_vram_gb,
            "architecture": args.architecture,
            "encoder_name": args.encoder,
            "classes": target_classes,
            "img_size": args.img_size,
            "multi_label": args.multi_label,
            "threshold": args.threshold,
        }
        last_payload = {
            **best_payload,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }

        torch.save(last_payload, last_ckpt_path)
        _mirror_to_drive(last_ckpt_path, args.drive_backup_dir)
        del last_payload

        if val_miou > best_miou:
            best_miou = val_miou
            best_payload["best_miou"] = best_miou
            torch.save(best_payload, best_ckpt_path)
            _mirror_to_drive(best_ckpt_path, args.drive_backup_dir)
            print(f"[Checkpoint] Saved new best model (mIoU: {best_miou:.4f}) to {best_ckpt_path}")

        del best_payload
        gc.collect()
        if backend == "cuda":
            torch.cuda.empty_cache()

    if args.multi_label and args.tune_thresholds and best_ckpt_path.exists():
        print("\n=== Tuning Per-Class Thresholds on Best Checkpoint ===")
        best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])
        tuner = PerClassThresholdTuner(class_names=target_classes)
        validate(model, val_loader, criterion, metrics_calc, device, backend, True, use_tta=args.tta, tuner=tuner)
        class_thresholds = tuner.compute_best_thresholds(default_threshold=args.threshold)
        best_ckpt["class_thresholds"] = class_thresholds
        torch.save(best_ckpt, best_ckpt_path)
        _mirror_to_drive(best_ckpt_path, args.drive_backup_dir)
        print("Tuned per-class thresholds:", class_thresholds)

    print(f"\n=== Training Complete. Best Validation mIoU: {best_miou:.4f} ===")


if __name__ == "__main__":
    main()
