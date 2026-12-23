"""
Stage-2 Crop-Level Defect Verifier (trained on GYU-DET 11,123 real bridge images).

Purpose:
  Verifies candidate defect regions segmented by SegFormer (especially high-impact
  false-positive-prone classes like ExposedRebars, Cavity, Rockpocket, Wetspot,
  Spalling, and Crack) by inspecting a context-padded RGB crop around each region.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

GYU_VERIFIER_CLASSES: List[str] = [
    "Crack",
    "Spalling",
    "Wetspot",
    "Rockpocket",
    "ExposedRebars",
    "Cavity",
]

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def extract_context_crop(
    img_rgb: np.ndarray,
    bbox: Dict[str, int],
    context_ratio: float = 0.35,
    min_side: int = 64,
) -> np.ndarray:
    """
    Extracts an RGB crop around `bbox` ({x, y, width, height}) with symmetric context margin,
    clamped safely to image bounds. Ensures small defects keep surrounding concrete/rebar context.
    """
    img_h, img_w = img_rgb.shape[:2]
    x = float(bbox.get("x", 0))
    y = float(bbox.get("y", 0))
    w = max(1.0, float(bbox.get("width", 1)))
    h = max(1.0, float(bbox.get("height", 1)))

    cx = x + 0.5 * w
    cy = y + 0.5 * h
    pad_w = max(w * (1.0 + 2.0 * context_ratio), float(min_side))
    pad_h = max(h * (1.0 + 2.0 * context_ratio), float(min_side))

    x0 = max(0, int(round(cx - 0.5 * pad_w)))
    y0 = max(0, int(round(cy - 0.5 * pad_h)))
    x1 = min(img_w, int(round(cx + 0.5 * pad_w)))
    y1 = min(img_h, int(round(cy + 0.5 * pad_h)))

    if x1 <= x0 or y1 <= y0:
        return img_rgb.copy()
    return img_rgb[y0:y1, x0:x1]


def preprocess_crop(crop_rgb: np.ndarray, img_size: int = 224) -> torch.Tensor:
    resized = cv2.resize(crop_rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    norm = (resized.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
    return torch.from_numpy(norm.transpose(2, 0, 1)).float()


def build_verifier_model(
    backbone: str = "convnext_tiny.fb_in22k_ft_in1k",
    num_classes: int = len(GYU_VERIFIER_CLASSES),
    pretrained: bool = True,
    drop_rate: float = 0.2,
) -> nn.Module:
    import timm

    return timm.create_model(
        backbone,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=drop_rate,
    )


class CropDefectVerifier:
    """
    Wraps a trained multi-label crop verifier checkpoint for backend inference.
    """

    def __init__(
        self,
        checkpoint_path: Path,
        device: Optional[torch.device] = None,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.classes: List[str] = list(ckpt.get("classes", GYU_VERIFIER_CLASSES))
        self.class_to_idx: Dict[str, int] = {c: i for i, c in enumerate(self.classes)}
        self.backbone: str = ckpt.get("backbone", "convnext_tiny.fb_in22k_ft_in1k")
        self.img_size: int = int(ckpt.get("img_size", 224))
        self.context_ratio: float = float(ckpt.get("context_ratio", 0.35))
        self.thresholds: Dict[str, float] = dict(ckpt.get("class_thresholds", {}))
        self.default_threshold: float = float(ckpt.get("threshold", 0.5))

        self.model = build_verifier_model(
            backbone=self.backbone,
            num_classes=len(self.classes),
            pretrained=False,
            drop_rate=0.0,
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

    @torch.no_grad()
    def predict_probs(self, img_rgb: np.ndarray, bbox: Dict[str, int]) -> Dict[str, float]:
        crop = extract_context_crop(img_rgb, bbox, context_ratio=self.context_ratio)
        tensor_in = preprocess_crop(crop, img_size=self.img_size).unsqueeze(0).to(self.device)
        logits = self.model(tensor_in)
        probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
        return {cls_name: float(probs[idx]) for idx, cls_name in enumerate(self.classes)}

    def verify(self, img_rgb: np.ndarray, defect_type: str, bbox: Dict[str, int]) -> Tuple[bool, Optional[float]]:
        """
        Returns (keep, probability). Classes outside the verifier's taxonomy pass through as (True, None).
        """
        if defect_type not in self.class_to_idx:
            return True, None
        probs = self.predict_probs(img_rgb, bbox)
        p = probs[defect_type]
        thresh = float(self.thresholds.get(defect_type, self.default_threshold))
        return (p >= thresh), p
