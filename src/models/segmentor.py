import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from typing import Optional, Sequence

from src.dataset import IGNORE_INDEX


class DefectSegmentorFPN(nn.Module):
    """
    Legacy Feature Pyramid Network (FPN) with EfficientNet-B4 backbone.
    Kept for backward compatibility with EXP-001..EXP-004 checkpoints.
    """

    def __init__(
        self,
        encoder_name: str = "efficientnet-b4",
        encoder_weights: Optional[str] = "imagenet",
        in_channels: int = 3,
        num_classes: int = 5,
    ):
        super().__init__()
        self.model = smp.FPN(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class DefectSegmentor(nn.Module):
    """
    Config-driven segmentation model supporting SegFormer (MiT-B3/B4), FPN (ConvNeXt / EfficientNet),
    UnetPlusPlus, DeepLabV3Plus, Unet, and MAnet via segmentation_models_pytorch.
    """

    SUPPORTED_ARCHS = {
        "Segformer": "Segformer",
        "segformer": "Segformer",
        "UPerNet": "UPerNet",
        "upernet": "UPerNet",
        "DPT": "DPT",
        "dpt": "DPT",
        "FPN": "FPN",
        "fpn": "FPN",
        "UnetPlusPlus": "UnetPlusPlus",
        "unetplusplus": "UnetPlusPlus",
        "Unet": "Unet",
        "unet": "Unet",
        "DeepLabV3Plus": "DeepLabV3Plus",
        "deeplabv3plus": "DeepLabV3Plus",
        "MAnet": "MAnet",
        "manet": "MAnet",
    }

    def __init__(
        self,
        architecture: str = "Segformer",
        encoder_name: str = "mit_b3",
        encoder_weights: Optional[str] = "imagenet",
        in_channels: int = 3,
        num_classes: int = 15,
    ):
        super().__init__()
        arch_attr = self.SUPPORTED_ARCHS.get(architecture)
        if arch_attr is None or not hasattr(smp, arch_attr):
            raise ValueError(
                f"Unsupported architecture '{architecture}' in installed segmentation_models_pytorch "
                f"({getattr(smp, '__version__', 'unknown')})."
            )
        arch_cls = getattr(smp, arch_attr)
        self.architecture = arch_attr
        self.encoder_name = encoder_name
        self.num_classes = num_classes
        self.model = arch_cls(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class CombinedFocalDiceLoss(nn.Module):
    """
    Combined Focal Loss + Dice Loss with ignore_index support for single-label multi-class segmentation.
    """

    def __init__(self, num_classes: int = 5, ignore_index: int = IGNORE_INDEX):
        super().__init__()
        self.focal_loss = smp.losses.FocalLoss(mode="multiclass", ignore_index=ignore_index)
        self.dice_loss = smp.losses.DiceLoss(mode="multiclass", ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        f_loss = self.focal_loss(logits, targets)
        d_loss = self.dice_loss(logits, targets)
        return 0.5 * f_loss + 0.5 * d_loss


class PartialMultiLabelLoss(nn.Module):
    """
    Partial-label multi-label segmentation loss (BCE + Focal BCE + Soft Dice).

    For each sample in the batch, `valid_mask` [B, C] specifies which defect channels are
    annotated in that sample's source dataset. Unannotated channels (`valid_mask[b, c] == 0`)
    contribute ZERO loss and ZERO gradient, preventing false-negative penalties when merging
    dacl10k, S2DS, VT Corrosion, CrackSeg9k, CConCrack, etc.
    """

    def __init__(
        self,
        num_classes: int = 15,
        bce_weight: float = 0.35,
        focal_weight: float = 0.30,
        dice_weight: float = 0.35,
        focal_gamma: float = 2.0,
        pos_weight: Optional[Sequence[float]] = None,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.bce_weight = bce_weight
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.focal_gamma = focal_gamma
        self.eps = eps
        if pos_weight is not None:
            self.register_buffer("pos_weight", torch.tensor(pos_weight, dtype=torch.float32).view(1, -1, 1, 1))
        else:
            self.pos_weight = None

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            logits: [B, C, H, W] raw logits
            targets: [B, C, H, W] binary float targets in {0, 1}
            valid_mask: [B, C] float mask in {0, 1}; if None, all channels are treated as valid.
        """
        logits = logits.float()
        targets = targets.float()
        b, c, h, w = logits.shape
        if valid_mask is None:
            vm = torch.ones((b, c), device=logits.device, dtype=torch.float32)
        else:
            vm = valid_mask.to(device=logits.device, dtype=torch.float32)

        vm_4d = vm.view(b, c, 1, 1)
        valid_pixels = vm_4d.sum() * (h * w)
        if valid_pixels <= 0:
            return logits.sum() * 0.0

        # 1. Masked BCEWithLogits
        bce_map = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=self.pos_weight,
            reduction="none",
        )
        bce_loss = (bce_map * vm_4d).sum() / (valid_pixels + self.eps)

        # 2. Masked Focal BCE (helps thin cracks & rare classes)
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        focal_factor = (1.0 - pt).clamp(min=0.0, max=1.0) ** self.focal_gamma
        focal_loss = (focal_factor * bce_map * vm_4d).sum() / (valid_pixels + self.eps)

        # 3. Masked Soft Dice per (batch, channel)
        probs_flat = probs.view(b, c, -1)
        targets_flat = targets.view(b, c, -1)
        intersection = (probs_flat * targets_flat).sum(dim=-1)
        denom = probs_flat.sum(dim=-1) + targets_flat.sum(dim=-1)
        dice_per_bc = 1.0 - (2.0 * intersection + self.eps) / (denom + self.eps)
        # Only average over valid (b, c) pairs
        dice_loss = (dice_per_bc * vm).sum() / (vm.sum() + self.eps)

        return (
            self.bce_weight * bce_loss
            + self.focal_weight * focal_loss
            + self.dice_weight * dice_loss
        )
