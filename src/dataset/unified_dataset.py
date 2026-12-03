"""
Unified Multi-Dataset PyTorch Dataset & Balanced Sampler for KCI (Option 2: 15 Defect Classes).

Supports partial-label multi-dataset training:
- Each sample returns `image` [3, H, W], `mask` [C, H, W], and `valid_mask` [C].
- `valid_mask[c] == 1.0` iff the source dataset actually annotates class `c`.
- Supports packed bitmask `.npz` (compact for Google Drive), standard `.npz`,
  binary `.png` masks (e.g. CrackSeg9k), nonzero masks (e.g. VT Corrosion),
  indexed `.png` masks with `pixel_to_class`, and RGB color masks with `rgb_to_class`.
"""

import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from src.dataset import DEFECT_15_CLASSES

try:
    import albumentations as A
    HAS_ALBUMENTATIONS = True
except ImportError:
    HAS_ALBUMENTATIONS = False


def pack_multilabel_mask(mask: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """Packs a binary [C, H, W] uint8 mask into bit-packed bytes (~8x smaller on disk)."""
    binary = (mask > 0).astype(np.uint8)
    packed = np.packbits(binary, axis=None)
    return packed, binary.shape


def unpack_multilabel_mask(packed: np.ndarray, shape: Tuple[int, int, int]) -> np.ndarray:
    """Unpacks bit-packed bytes back into [C, H, W] uint8 binary mask."""
    total = int(np.prod(shape))
    bits = np.unpackbits(packed)[:total]
    return bits.reshape(shape).astype(np.uint8)


def _build_albumentations_pipeline(image_size: Tuple[int, int], is_train: bool):
    h, w = image_size
    # Version-safe RandomResizedCrop (Albumentations 1.4+ uses size=(h,w), older uses height/width)
    try:
        rrc = A.RandomResizedCrop(size=(h, w), scale=(0.5, 1.0), ratio=(0.75, 1.33), p=0.75)
    except TypeError:
        rrc = A.RandomResizedCrop(height=h, width=w, scale=(0.5, 1.0), ratio=(0.75, 1.33), p=0.75)

    pad = A.PadIfNeeded(min_height=h, min_width=w, border_mode=cv2.BORDER_CONSTANT, p=1.0)

    if is_train:
        return A.Compose([
            rrc,
            A.LongestMaxSize(max_size=max(h, w), p=1.0),
            pad,
            A.Resize(height=h, width=w, p=1.0),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(scale=(0.9, 1.1), rotate=(-15, 15), translate_percent=(-0.05, 0.05), p=0.4),
            A.CLAHE(clip_limit=2.5, p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=15, val_shift_limit=15, p=0.3),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        ])
    return A.Compose([
        A.LongestMaxSize(max_size=max(h, w), p=1.0),
        pad,
        A.Resize(height=h, width=w, p=1.0),
    ])


def _opencv_augment(
    img: np.ndarray,
    mask_hwc: np.ndarray,
    image_size: Tuple[int, int],
    is_train: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Aspect-ratio-preserving resize/pad + spatial/photometric augmentations without albumentations."""
    target_h, target_w = image_size
    orig_h, orig_w = img.shape[:2]

    if is_train and np.random.rand() < 0.65 and orig_h >= 64 and orig_w >= 64:
        scale = np.random.uniform(0.55, 1.0)
        crop_h = max(32, int(orig_h * scale))
        crop_w = max(32, int(orig_w * scale))
        y0 = np.random.randint(0, max(1, orig_h - crop_h + 1))
        x0 = np.random.randint(0, max(1, orig_w - crop_w + 1))
        img = img[y0:y0 + crop_h, x0:x0 + crop_w]
        mask_hwc = mask_hwc[y0:y0 + crop_h, x0:x0 + crop_w]

    cur_h, cur_w = img.shape[:2]
    ratio = min(target_w / max(1, cur_w), target_h / max(1, cur_h))
    new_w = max(1, int(round(cur_w * ratio)))
    new_h = max(1, int(round(cur_h * ratio)))
    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    mask_hwc = cv2.resize(mask_hwc, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    if mask_hwc.ndim == 2:
        mask_hwc = mask_hwc[:, :, None]

    pad_h = target_h - new_h
    pad_w = target_w - new_w
    if pad_h > 0 or pad_w > 0:
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        mask_hwc = cv2.copyMakeBorder(mask_hwc, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
        if mask_hwc.ndim == 2:
            mask_hwc = mask_hwc[:, :, None]

    if not is_train:
        return img, mask_hwc

    if np.random.rand() > 0.5:
        img = cv2.flip(img, 1)
        mask_hwc = cv2.flip(mask_hwc, 1)
        if mask_hwc.ndim == 2:
            mask_hwc = mask_hwc[:, :, None]

    if np.random.rand() > 0.5:
        img = cv2.flip(img, 0)
        mask_hwc = cv2.flip(mask_hwc, 0)
        if mask_hwc.ndim == 2:
            mask_hwc = mask_hwc[:, :, None]

    k = np.random.randint(0, 4)
    if k > 0 and target_h == target_w:
        img = np.rot90(img, k).copy()
        mask_hwc = np.rot90(mask_hwc, k).copy()

    if np.random.rand() < 0.3:
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    if np.random.rand() < 0.5:
        alpha = 1.0 + (np.random.rand() - 0.5) * 0.35
        beta = (np.random.rand() - 0.5) * 32.0
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    if np.random.rand() < 0.2:
        img = cv2.GaussianBlur(img, (3, 3), 0)

    return img, mask_hwc


class UnifiedDefectDataset(Dataset):
    """
    Multi-dataset, multi-label segmentation dataset driven by a JSONL manifest.
    """

    def __init__(
        self,
        manifest_path: str,
        split: str = "train",
        target_classes: Optional[List[str]] = None,
        image_size: Tuple[int, int] = (640, 640),
        is_train: bool = True,
        data_root: Optional[str] = None,
        use_albumentations: bool = True,
    ):
        super().__init__()
        self.manifest_path = Path(manifest_path)
        self.split = split
        self.target_classes = list(target_classes) if target_classes is not None else list(DEFECT_15_CLASSES)
        self.class_to_idx = {c: i for i, c in enumerate(self.target_classes)}
        self.num_classes = len(self.target_classes)
        self.image_size = tuple(image_size)
        self.is_train = is_train
        self.data_root = Path(data_root) if data_root else self.manifest_path.parent

        self.records: List[Dict[str, Any]] = []
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("split", "train") == split:
                    self.records.append(rec)

        self.aug = (
            _build_albumentations_pipeline(self.image_size, is_train)
            if (use_albumentations and HAS_ALBUMENTATIONS)
            else None
        )

    def __len__(self) -> int:
        return len(self.records)

    def _resolve_path(self, p: str) -> Path:
        path = Path(p)
        if not path.is_absolute():
            return self.data_root / path
        if path.exists():
            return path
        # Portable fallback when moving manifests between Colab (/content/kci_data) and Kaggle (/kaggle/working/kci_data)
        p_str = str(path).replace("\\", "/")
        for marker in ("/kci_data/", "/content/kci_data/", "/kaggle/working/kci_data/"):
            if marker in p_str:
                rel = p_str.split(marker, 1)[1]
                cand = self.data_root / rel
                if cand.exists():
                    return cand
        return path

    def _load_mask_and_valid(self, rec: Dict[str, Any], img_h: int, img_w: int) -> Tuple[np.ndarray, np.ndarray]:
        """Returns mask [H, W, C] uint8 and valid_mask [C] float32."""
        valid_classes = rec.get("valid_classes", self.target_classes)
        valid_mask = np.array(
            [1.0 if c in valid_classes else 0.0 for c in self.target_classes],
            dtype=np.float32,
        )

        mask_rel = rec.get("mask_path")
        if not mask_rel:
            return np.zeros((img_h, img_w, self.num_classes), dtype=np.uint8), valid_mask

        mask_path = self._resolve_path(mask_rel)
        mask_format = rec.get("mask_format", "auto")

        if mask_path.suffix == ".npz" or mask_format == "npz":
            with np.load(str(mask_path)) as npz:
                if "packed_mask" in npz:
                    raw = unpack_multilabel_mask(npz["packed_mask"], tuple(int(x) for x in npz["shape"]))
                else:
                    raw = npz["mask"]
            src_classes = rec.get("mask_classes", self.target_classes)
            if src_classes == self.target_classes and raw.shape[0] == self.num_classes:
                mask_hwc = np.transpose(raw, (1, 2, 0)).astype(np.uint8)
            else:
                mask_hwc = np.zeros((raw.shape[1], raw.shape[2], self.num_classes), dtype=np.uint8)
                for src_i, cls_name in enumerate(src_classes):
                    if cls_name in self.class_to_idx and src_i < raw.shape[0]:
                        mask_hwc[:, :, self.class_to_idx[cls_name]] = (raw[src_i] > 0).astype(np.uint8)
            return mask_hwc, valid_mask

        raw_img = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if raw_img is None:
            raise RuntimeError(f"Failed to read mask at {mask_path}")

        # RGB color-coded mask support (e.g. S2DS RGB masks)
        rgb_to_class = rec.get("rgb_to_class")
        if rgb_to_class and raw_img.ndim == 3:
            rgb = cv2.cvtColor(raw_img[:, :, :3], cv2.COLOR_BGR2RGB)
            mask_hwc = np.zeros((rgb.shape[0], rgb.shape[1], self.num_classes), dtype=np.uint8)
            for rgb_key, cls_name in rgb_to_class.items():
                if cls_name in self.class_to_idx:
                    r, g, b = [int(x) for x in rgb_key.split(",")]
                    match = (rgb[:, :, 0] == r) & (rgb[:, :, 1] == g) & (rgb[:, :, 2] == b)
                    mask_hwc[:, :, self.class_to_idx[cls_name]] = match.astype(np.uint8)
            return mask_hwc, valid_mask

        # Nonzero mask support (e.g. VT Corrosion RGB/grayscale masks where any pixel > threshold is Rust)
        nonzero_class = rec.get("nonzero_class")
        if nonzero_class:
            thresh = int(rec.get("binary_threshold", 10))
            gray = raw_img.max(axis=2) if raw_img.ndim == 3 else raw_img
            mask_hwc = np.zeros((gray.shape[0], gray.shape[1], self.num_classes), dtype=np.uint8)
            if nonzero_class in self.class_to_idx:
                mask_hwc[:, :, self.class_to_idx[nonzero_class]] = (gray > thresh).astype(np.uint8)
            return mask_hwc, valid_mask

        if raw_img.ndim == 3:
            raw_img = raw_img[:, :, 0]

        mask_hwc = np.zeros((raw_img.shape[0], raw_img.shape[1], self.num_classes), dtype=np.uint8)
        pixel_to_class = rec.get("pixel_to_class")
        if pixel_to_class:
            for pix_val_str, cls_name in pixel_to_class.items():
                if cls_name in self.class_to_idx:
                    pix_val = int(pix_val_str)
                    mask_hwc[:, :, self.class_to_idx[cls_name]] = (raw_img == pix_val).astype(np.uint8)
        else:
            binary_class = rec.get("binary_class", "Crack")
            if binary_class in self.class_to_idx:
                if raw_img.max() <= 1:
                    mask_hwc[:, :, self.class_to_idx[binary_class]] = (raw_img > 0).astype(np.uint8)
                else:
                    threshold = int(rec.get("binary_threshold", 127))
                    mask_hwc[:, :, self.class_to_idx[binary_class]] = (raw_img > threshold).astype(np.uint8)

        return mask_hwc, valid_mask

    def _load_single_item(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        img_path = self._resolve_path(rec["image_path"])
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise RuntimeError(f"Failed to read image at {img_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_h, img_w = img_rgb.shape[:2]

        mask_hwc, valid_mask = self._load_mask_and_valid(rec, img_h, img_w)
        if mask_hwc.shape[:2] != (img_h, img_w):
            mask_hwc = cv2.resize(mask_hwc, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
            if mask_hwc.ndim == 2:
                mask_hwc = mask_hwc[:, :, None]

        if self.aug is not None:
            transformed = self.aug(image=img_rgb, mask=mask_hwc)
            img_aug = transformed["image"]
            mask_aug = transformed["mask"]
            if mask_aug.ndim == 2:
                mask_aug = mask_aug[:, :, None]
        else:
            img_aug, mask_aug = _opencv_augment(img_rgb, mask_hwc, self.image_size, self.is_train)

        img_float = img_aug.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img_norm = (img_float - mean) / std

        img_tensor = torch.from_numpy(img_norm.transpose(2, 0, 1)).float()
        mask_tensor = torch.from_numpy((mask_aug > 0).astype(np.float32).transpose(2, 0, 1))
        valid_tensor = torch.from_numpy(valid_mask).float()

        return {
            "image": img_tensor,
            "mask": mask_tensor,
            "valid_mask": valid_tensor,
            "dataset": rec.get("dataset", "unknown"),
            "sample_id": rec.get("sample_id", img_path.stem),
        }

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        last_err = None
        n = len(self.records)
        for attempt in range(3):
            cur_idx = (idx + attempt) % n
            try:
                return self._load_single_item(cur_idx)
            except Exception as e:
                last_err = e
                print(f"[Dataset] Warning: skipping corrupt sample idx={cur_idx} ({e})")
        raise RuntimeError(f"Failed to load sample after 3 attempts (last error: {last_err})")


def build_balanced_sampler(
    records: List[Dict[str, Any]],
    target_classes: Optional[List[str]] = None,
    power: float = 0.5,
) -> WeightedRandomSampler:
    """
    Builds an inverse-frequency (square-root smoothed) WeightedRandomSampler so rare defect
    classes and smaller datasets (S2DS, VT Corrosion) are sampled fairly alongside large crack datasets.
    """
    if not records:
        raise ValueError("Cannot build balanced sampler from empty records list.")

    classes = list(target_classes) if target_classes is not None else list(DEFECT_15_CLASSES)
    class_counts = {c: 0 for c in classes}
    dataset_counts: Dict[str, int] = {}

    for rec in records:
        ds = rec.get("dataset", "unknown")
        dataset_counts[ds] = dataset_counts.get(ds, 0) + 1
        for c in rec.get("present_classes", []):
            if c in class_counts:
                class_counts[c] += 1

    weights = []
    for rec in records:
        ds = rec.get("dataset", "unknown")
        ds_w = 1.0 / (max(1, dataset_counts[ds]) ** power)
        present = [c for c in rec.get("present_classes", []) if c in class_counts]
        if present:
            cls_w = max(1.0 / (max(1, class_counts[c]) ** power) for c in present)
        else:
            cls_w = 0.25 * ds_w
        weights.append(0.5 * ds_w + 0.5 * cls_w)

    weights_tensor = torch.DoubleTensor(weights)
    return WeightedRandomSampler(weights=weights_tensor, num_samples=len(records), replacement=True)
