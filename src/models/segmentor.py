import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from typing import Tuple, Dict, Any, Optional

from src.dataset import IGNORE_INDEX

class DefectSegmentorFPN(nn.Module):
    """
    Feature Pyramid Network (FPN) with EfficientNet-B4 backbone for infrastructure defect segmentation.
    Outputs logits for 5 classes: 0: Background, 1: Crack, 2: Rust, 3: Spalling, 4: ExposedRebars.
    """

    def __init__(
        self,
        encoder_name: str = "efficientnet-b4",
        encoder_weights: str = "imagenet",
        in_channels: int = 3,
        num_classes: int = 5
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

class CombinedFocalDiceLoss(nn.Module):
    """
    Combined Focal Loss + Dice Loss with ignore_index support for multi-class semantic segmentation.
    """

    def __init__(self, num_classes: int = 5, ignore_index: int = IGNORE_INDEX):
        super().__init__()
        self.focal_loss = smp.losses.FocalLoss(mode="multiclass", ignore_index=ignore_index)
        self.dice_loss = smp.losses.DiceLoss(mode="multiclass", ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        f_loss = self.focal_loss(logits, targets)
        d_loss = self.dice_loss(logits, targets)
        return 0.5 * f_loss + 0.5 * d_loss
