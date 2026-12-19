import os
import sys
import gc
import time
import datetime
import shutil
import subprocess
import argparse
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import yaml
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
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
    parser.add_argument("--encoder", type=str, default="efficientnet-b4", help="Backbone encoder name")
    parser.add_argument("--class-mode", type=str, default="4cls", choices=["4cls", "15cls", "20cls"])
    parser.add_argument("--multi-label", action="store_true", help="Enable multi-label sigmoid training with partial-label masking")
    parser.add_argument("--balanced-sampler", action="store_true", help="Use inverse-sqrt class/dataset balanced sampler")
    parser.add_argument("--epochs", type=int, default=5, help="Total target epochs")
    parser.add_argument("--max-epochs-this-run", type=int, default=0, help="Stop cleanly after N epochs in this session (0 = run to --epochs)")
    parser.add_argument("--warmup-epochs", type=int, default=2, help="Linear LR warmup epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Physical batch size per step")
    parser.add_argument("--accum-steps", type=int, default=2, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate")
    parser.add_argument("--img-size", type=int, default=512, help="Input resolution (height/width)")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker count")
    parser.add_argument("--threshold", type=float, default=0.45, help="Default probability threshold for multi-label metrics")
    parser.add_argument("--tta", action="store_true", help="Enable horizontal-flip TTA during validation")
    parser.add_argument("--tta-every", type=int, default=5, help="Run TTA + threshold tuning every N epochs (and on final epoch)")
    parser.add_argument("--tune-thresholds", action="store_true", help="Sweep per-class thresholds on validation")
    parser.add_argument("--device", type=str, default="auto", help="auto, tpu, xla, cuda, or cpu")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--checkpoint-name", type=str, default="fpn_efficientnet_b4_best.pth")
    parser.add_argument("--drive-backup-dir", type=str, default=None, help="Optional Google Drive folder to mirror checkpoints")
    parser.add_argument("--rclone-remote", type=str, default=None, help="Optional rclone remote (e.g. gdrive:KCI_Checkpoints) for Kaggle/cloud sync")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from")
    parser.add_argument("--reset-optimizer", action="store_true", help="Load model weights only from --resume and start fresh optimizer/scheduler at epoch 1")
    parser.add_argument("--masks-root", type=str, default="data/masks", help="Legacy masks root directory")
    parser.add_argument("--ignore-index", type=int, default=255, help="Ignore index for legacy single-label loss")
    return parser.parse_args()


def apply_yaml_config(args: argparse.Namespace) -> argparse.Namespace:
    if not args.config:
        return args
    with open(args.config, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f) or {}

    argv_tokens = sys.argv[1:]

    def _cli_set(flag: str) -> bool:
        return any(a == flag or a.startswith(flag + "=") for a in argv_tokens)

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
    if not _cli_set("--ignore-index") and ds_cfg.get("ignore_index") is not None:
        args.ignore_index = int(ds_cfg["ignore_index"])

    if not _cli_set("--architecture"):
        args.architecture = mdl_cfg.get("architecture", args.architecture)
    if not _cli_set("--encoder"):
        args.encoder = mdl_cfg.get("encoder", args.encoder)

    if not _cli_set("--epochs"):
        args.epochs = int(trn_cfg.get("epochs", args.epochs))
    if not _cli_set("--max-epochs-this-run"):
        args.max_epochs_this_run = int(trn_cfg.get("max_epochs_this_run", args.max_epochs_this_run))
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
    if not _cli_set("--tta-every"):
        args.tta_every = int(trn_cfg.get("tta_every", args.tta_every))
    if not _cli_set("--tune-thresholds"):
        args.tune_thresholds = bool(trn_cfg.get("tune_thresholds", args.tune_thresholds))
    if not _cli_set("--checkpoint-dir"):
        args.checkpoint_dir = trn_cfg.get("checkpoint_dir", args.checkpoint_dir)
    if not _cli_set("--checkpoint-name"):
        args.checkpoint_name = trn_cfg.get("checkpoint_name", args.checkpoint_name)
    if not _cli_set("--drive-backup-dir"):
        args.drive_backup_dir = trn_cfg.get("drive_backup_dir", args.drive_backup_dir)
    if not _cli_set("--rclone-remote"):
        args.rclone_remote = trn_cfg.get("rclone_remote", args.rclone_remote)
    return args


def _make_scheduler(optimizer, epochs: int, warmup_epochs: int):
    warmup = max(0, min(warmup_epochs, epochs - 1))
    if warmup == 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    def lr_lambda(epoch_idx: int) -> float:
        if epoch_idx < warmup:
            return float(epoch_idx + 1) / float(warmup)
        progress = min(1.0, max(0.0, float(epoch_idx - warmup) / float(max(1, epochs - warmup))))
        return 0.5 * (1.0 + float(np.cos(np.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _autocast_ctx(backend: str):
    if backend == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16, enabled=True)
    if backend in ("tpu", "xla"):
        try:
            return torch.amp.autocast("xla" if backend == "xla" else "tpu", dtype=torch.bfloat16, enabled=True)
        except (RuntimeError, ValueError):
            return torch.amp.autocast("cpu", enabled=False)
    return torch.amp.autocast("cpu", enabled=False)


def _strip_state_dict_prefixes(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    cleaned = {}
    for k, v in state_dict.items():
        nk = k
        for prefix in ("module.", "_orig_mod."):
            if nk.startswith(prefix):
                nk = nk[len(prefix):]
        cleaned[nk] = v
    return cleaned


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def _cpu_state_dict(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    return {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in state_dict.items()}


def _auto_adjust_vram_budget(
    batch_size: int,
    accum_steps: int,
    img_size: int,
    backend: str,
    num_gpus: int,
    total_vram_gb: Optional[float] = None,
) -> Tuple[int, int]:
    """
    Prevents CUDA OOM on 15-16 GB GPUs (Colab 1x T4 / Kaggle 2x T4) by clamping
    per-GPU batch size at high resolutions and scaling accum_steps to preserve
    effective batch size.
    """
    if backend != "cuda":
        return batch_size, accum_steps
    if total_vram_gb is None:
        if not torch.cuda.is_available():
            return batch_size, accum_steps
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

    gpus = max(1, num_gpus)
    if total_vram_gb <= 16.5:
        max_per_gpu = 1 if img_size >= 896 else (2 if img_size >= 768 else 4)
        max_total = max_per_gpu * gpus
        if batch_size > max_total:
            eff = batch_size * accum_steps
            new_bs = max_total
            new_accum = max(1, int(np.ceil(eff / float(new_bs))))
            print(
                f"[VRAM Guard] GPU VRAM={total_vram_gb:.2f} GB ({gpus}x GPU) at {img_size}x{img_size}: "
                f"clamping batch_size {batch_size}->{new_bs}, accum_steps {accum_steps}->{new_accum} "
                f"(effective batch={new_bs * new_accum})"
            )
            return new_bs, new_accum
    return batch_size, accum_steps


def train_epoch(model, dataloader, criterion, optimizer, scaler, device, backend: str, accum_steps: int, multi_label: bool, is_main: bool = True):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    use_scaler = (backend == "cuda")

    pbar = tqdm(dataloader, desc="Training", disable=not is_main)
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
            elif backend in ("xla", "tpu") and xm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                xm.optimizer_step(optimizer, barrier=True)
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        elif backend in ("xla", "tpu") and xm is not None:
            xm.mark_step()

        if backend not in ("xla", "tpu") or (step + 1) % accum_steps == 0 or (step + 1) == len(dataloader):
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
            if multi_label:
                loss = criterion(logits, masks, valid_mask=valid_mask)
            else:
                loss = criterion(logits, masks)

        if multi_label:
            probs = torch.sigmoid(logits.float())
            del logits
            if use_tta:
                with _autocast_ctx(backend):
                    flipped_logits = model(torch.flip(images, dims=[3]))
                probs = 0.5 * (probs + torch.flip(torch.sigmoid(flipped_logits.float()), dims=[3]))
                del flipped_logits
            metrics_calc.update(probs, masks, valid_mask=valid_mask)
            if tuner is not None:
                tuner.update(probs, masks, valid_mask=valid_mask)
        else:
            if use_tta:
                with _autocast_ctx(backend):
                    flipped_logits = model(torch.flip(images, dims=[3]))
                logits = 0.5 * (logits + torch.flip(flipped_logits, dims=[3]))
                del flipped_logits
            preds = torch.argmax(logits, dim=1)
            metrics_calc.update(preds, masks)

        if backend in ("xla", "tpu") and xm is not None:
            xm.mark_step()
        total_loss += loss.item()

    metrics = metrics_calc.compute()
    metrics["val_loss"] = total_loss / max(1, len(dataloader))
    return metrics


def _mirror_checkpoint(src_path: Path, drive_dir: Optional[str], rclone_remote: Optional[str]):
    if drive_dir:
        dst_dir = Path(drive_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst_dir / src_path.name)
    if rclone_remote:
        try:
            subprocess.run(["rclone", "copy", str(src_path), rclone_remote], check=True)
        except Exception as e:
            print(f"[Sync] Warning: rclone copy failed for {src_path.name}: {e}")


def main():
    args = apply_yaml_config(parse_args())
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_ddp = world_size > 1 and local_rank >= 0 and torch.cuda.is_available()

    if is_ddp:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "cuda"
        rank = dist.get_rank()
        is_main = rank == 0
    else:
        device, backend = resolve_device(args.device)
        rank = 0
        is_main = True

    try:
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        target_classes = get_target_classes(args.class_mode)
        num_gpus = world_size if is_ddp else (torch.cuda.device_count() if backend == "cuda" else 0)
        if backend == "cuda":
            torch.backends.cudnn.benchmark = True

        if not is_ddp:
            args.batch_size, args.accum_steps = _auto_adjust_vram_budget(
                args.batch_size, args.accum_steps, args.img_size, backend, num_gpus
            )
        args.num_workers = min(args.num_workers, os.cpu_count() or 2)
        val_batch_size = max(1, args.batch_size // 2) if (backend == "cuda" and args.img_size >= 768) else args.batch_size
        if not is_ddp and num_gpus > 1:
            val_batch_size = max(num_gpus, val_batch_size)

        if is_main:
            print(f"=== Starting KCI Training (Device: {device} | Backend: {backend} | GPUs: {num_gpus} | DDP: {is_ddp}) ===")
            print(
                f"Model: {args.architecture} + {args.encoder} | Classes={len(target_classes)} ({args.class_mode}) | "
                f"MultiLabel={args.multi_label} | Res={args.img_size}x{args.img_size}"
            )
            print(
                f"Params: Epochs={args.epochs}, MaxThisRun={args.max_epochs_this_run or 'all'}, "
                f"Batch={args.batch_size}x{args.accum_steps}, LR={args.lr}, TTA={args.tta} (every {args.tta_every})"
            )

        pin_mem = (backend == "cuda")
        train_sampler = None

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
            if is_ddp:
                train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
                sampler = train_sampler
            else:
                sampler = build_balanced_sampler(train_ds.records, target_classes) if args.balanced_sampler else None
            dl_kwargs = {"prefetch_factor": 2} if args.num_workers > 0 else {}
            train_loader = DataLoader(
                train_ds,
                batch_size=args.batch_size,
                shuffle=(sampler is None),
                sampler=sampler,
                num_workers=args.num_workers,
                pin_memory=pin_mem,
                drop_last=(len(train_ds) >= args.batch_size),
                **dl_kwargs,
            )
            val_loader = DataLoader(
                val_ds,
                batch_size=val_batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=pin_mem,
                drop_last=False,
                **dl_kwargs,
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
            if len(train_ds) == 0 or len(val_ds) == 0:
                raise RuntimeError(
                    f"DACL10k dataset in {args.masks_root} has train={len(train_ds)}, val={len(val_ds)} samples. "
                    "Provide --manifest or valid masks."
                )
            if is_ddp:
                train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
            train_loader = DataLoader(
                train_ds,
                batch_size=args.batch_size,
                shuffle=(train_sampler is None),
                sampler=train_sampler,
                num_workers=args.num_workers,
                pin_memory=pin_mem,
                drop_last=(len(train_ds) >= args.batch_size),
            )
            val_loader = DataLoader(
                val_ds,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=pin_mem,
            )

        if is_main:
            print(f"Dataset Loaded: Train={len(train_ds)} samples | Val={len(val_ds)} samples")

        num_out_channels = len(target_classes) if args.multi_label else (len(target_classes) + 1)
        if args.architecture == "FPN" and args.encoder == "efficientnet-b4" and not args.multi_label and args.class_mode == "4cls":
            base_model = DefectSegmentorFPN(num_classes=num_out_channels).to(device)
        else:
            base_model = DefectSegmentor(
                architecture=args.architecture,
                encoder_name=args.encoder,
                encoder_weights="imagenet",
                in_channels=3,
                num_classes=num_out_channels,
            ).to(device)

        start_epoch = 1
        best_miou = 0.0
        saved_thresholds: Dict[str, float] = {}
        resume_ckpt = None
        if args.resume and Path(args.resume).exists():
            resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
            base_model.load_state_dict(_strip_state_dict_prefixes(resume_ckpt["model_state_dict"]))
            saved_thresholds = dict(resume_ckpt.get("class_thresholds", {}))
            if not args.reset_optimizer:
                start_epoch = int(resume_ckpt.get("epoch", 0)) + 1
                best_miou = float(resume_ckpt.get("best_miou", 0.0))
            if is_main:
                print(
                    f"[Resume] Loaded weights from {args.resume} | "
                    f"start_epoch={start_epoch} | best_miou={best_miou:.4f} | reset_optimizer={args.reset_optimizer}"
                )

        if is_ddp:
            model = torch.nn.parallel.DistributedDataParallel(base_model, device_ids=[local_rank], output_device=local_rank)
        elif num_gpus > 1:
            model = torch.nn.DataParallel(base_model)
        else:
            model = base_model

        if args.multi_label:
            criterion = PartialMultiLabelLoss(num_classes=num_out_channels).to(device)
            metrics_calc = MultiLabelSegmentationMetrics(class_names=target_classes, threshold=args.threshold)
        else:
            criterion = CombinedFocalDiceLoss(num_classes=num_out_channels, ignore_index=args.ignore_index).to(device)
            metrics_calc = SegmentationMetrics(num_classes=num_out_channels, ignore_index=args.ignore_index, class_names=target_classes)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
        scheduler = _make_scheduler(optimizer, args.epochs, args.warmup_epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=(backend == "cuda"))

        if resume_ckpt is not None and not args.reset_optimizer:
            if "optimizer_state_dict" in resume_ckpt:
                optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in resume_ckpt:
                scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
        if resume_ckpt is not None:
            del resume_ckpt
            gc.collect()

        if backend == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        best_ckpt_path = Path(args.checkpoint_dir) / args.checkpoint_name
        last_ckpt_path = Path(args.checkpoint_dir) / f"last_{args.checkpoint_name}"

        end_epoch = args.epochs
        if args.max_epochs_this_run > 0:
            end_epoch = min(args.epochs, start_epoch + args.max_epochs_this_run - 1)

        if start_epoch > args.epochs:
            if is_main:
                print(f"Already reached target epochs ({start_epoch - 1}/{args.epochs}). Nothing to train.")
            return

        for epoch in range(start_epoch, end_epoch + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            if is_main:
                print(f"\n--- Epoch {epoch}/{args.epochs} (Session target: {end_epoch}) ---")
            start_time = time.time()

            train_loss = train_epoch(model, train_loader, criterion, optimizer, scaler, device, backend, args.accum_steps, args.multi_label, is_main=is_main)

            is_milestone = (args.tta_every <= 1) or (epoch % args.tta_every == 0) or (epoch == end_epoch)
            run_tta = bool(args.tta and is_milestone)

            if is_ddp:
                dist.barrier()

            if is_main:
                tuner = PerClassThresholdTuner(class_names=target_classes) if (args.multi_label and args.tune_thresholds and is_milestone) else None
                val_model = _unwrap_model(model) if is_ddp else model
                val_metrics = validate(
                    val_model,
                    val_loader,
                    criterion,
                    metrics_calc,
                    device,
                    backend,
                    args.multi_label,
                    use_tta=run_tta,
                    tuner=tuner,
                )
                if tuner is not None:
                    saved_thresholds = tuner.compute_best_thresholds(default_threshold=args.threshold)

                elapsed = time.time() - start_time
                val_miou = val_metrics["mIoU"]
                run_peak_vram_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if backend == "cuda" else 0.0

                print(
                    f"Epoch {epoch} finished in {elapsed:.1f}s | TTA={run_tta} | Peak VRAM: {run_peak_vram_gb:.2f} GB | "
                    f"Train Loss: {train_loss:.4f} | Val Loss: {val_metrics['val_loss']:.4f} | Val mIoU: {val_miou:.4f}"
                )
                for cls_name in target_classes:
                    print(
                        f"  {cls_name:15s}: IoU={val_metrics[f'{cls_name}_IoU']:.4f} | "
                        f"Prec={val_metrics[f'{cls_name}_Precision']:.4f} | Rec={val_metrics[f'{cls_name}_Recall']:.4f}"
                    )

                raw_sd = _cpu_state_dict(_unwrap_model(model).state_dict())
                best_payload = {
                    "epoch": epoch,
                    "model_state_dict": raw_sd,
                    "best_miou": max(best_miou, val_miou),
                    "val_metrics": val_metrics,
                    "peak_vram_gb": run_peak_vram_gb,
                    "architecture": args.architecture,
                    "encoder_name": args.encoder,
                    "classes": target_classes,
                    "img_size": args.img_size,
                    "multi_label": args.multi_label,
                    "threshold": args.threshold,
                    "class_thresholds": saved_thresholds,
                }
                last_payload = {
                    **best_payload,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                }

                torch.save(last_payload, last_ckpt_path)
                _mirror_checkpoint(last_ckpt_path, args.drive_backup_dir, args.rclone_remote)
                del last_payload

                if val_miou > best_miou:
                    best_miou = val_miou
                    best_payload["best_miou"] = best_miou
                    torch.save(best_payload, best_ckpt_path)
                    _mirror_checkpoint(best_ckpt_path, args.drive_backup_dir, args.rclone_remote)
                    print(f"[Checkpoint] Saved new best model (mIoU: {best_miou:.4f}) to {best_ckpt_path}")

                del best_payload, raw_sd

            scheduler.step()
            if is_ddp:
                dist.barrier()
            gc.collect()
            if backend == "cuda":
                torch.cuda.empty_cache()

        if is_main:
            print(f"\n=== Session Complete (Epoch {end_epoch}/{args.epochs}). Best Validation mIoU: {best_miou:.4f} ===")
    finally:
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
