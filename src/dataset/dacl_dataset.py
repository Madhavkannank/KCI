import os
import glob
from pathlib import Path
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from typing import Optional, Tuple, Dict, Any, List

from src.dataset import TARGET_CLASSES, CLASS_TO_IDX, IGNORE_INDEX

class DACL10kDataset(Dataset):
    """
    PyTorch Dataset for dacl10k derived 4-class infrastructure defect segmentation.
    Target Classes: Crack (1), Rust (2), Spalling (3), ExposedRebars (4)
    """

    def __init__(
        self,
        data_root: str = "data/dacl10k_v2_devphase",
        masks_root: str = "data/masks",
        split: str = "train",
        image_size: Tuple[int, int] = (512, 512),
        is_train: bool = True,
        use_multi_label: bool = False,
    ):
        super().__init__()
        self.data_root = Path(data_root)
        self.masks_root = Path(masks_root) / split
        self.split = split
        self.image_size = image_size
        self.is_train = is_train
        self.use_multi_label = use_multi_label

        self.images_dir = self.data_root / "images" / split
        
        # Match images and masks
        self.image_paths = sorted(list(self.images_dir.glob("*.jpg")) + list(self.images_dir.glob("*.png")))
        
        # Verify valid samples
        self.valid_samples = []
        for img_p in self.image_paths:
            stem = img_p.stem
            mask_p = self.masks_root / f"{stem}_mask.png"
            multi_p = self.masks_root / f"{stem}_multi.npz"
            if mask_p.exists():
                self.valid_samples.append((img_p, mask_p, multi_p))

    def __len__(self) -> int:
        return len(self.valid_samples)

    def _apply_augmentations(
        self, img: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Applies conservative spatial & photometric augmentations for structural defects.
        """
        # Resize first to target size
        img = cv2.resize(img, (self.image_size[1], self.image_size[0]), interpolation=cv2.INTER_LINEAR)
        
        if mask.ndim == 2:
            mask = cv2.resize(mask, (self.image_size[1], self.image_size[0]), interpolation=cv2.INTER_NEAREST)
        else:
            # 4-channel mask
            resized_channels = []
            for c in range(mask.shape[0]):
                rc = cv2.resize(mask[c], (self.image_size[1], self.image_size[0]), interpolation=cv2.INTER_NEAREST)
                resized_channels.append(rc)
            mask = np.stack(resized_channels, axis=0)

        if not self.is_train:
            return img, mask

        # Random Horizontal Flip
        if np.random.rand() > 0.5:
            img = cv2.flip(img, 1)
            if mask.ndim == 2:
                mask = cv2.flip(mask, 1)
            else:
                mask = np.stack([cv2.flip(mask[c], 1) for c in range(mask.shape[0])], axis=0)

        # Random Vertical Flip
        if np.random.rand() > 0.5:
            img = cv2.flip(img, 0)
            if mask.ndim == 2:
                mask = cv2.flip(mask, 0)
            else:
                mask = np.stack([cv2.flip(mask[c], 0) for c in range(mask.shape[0])], axis=0)

        # Random Brightness & Contrast Adjustment
        if np.random.rand() > 0.5:
            alpha = 1.0 + (np.random.rand() - 0.5) * 0.3 # 0.85 to 1.15
            beta = (np.random.rand() - 0.5) * 30.0
            img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

        return img, mask

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_path, mask_path, multi_path = self.valid_samples[idx]

        # Load RGB image
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise RuntimeError(f"Failed to read image at {img_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        if self.use_multi_label and multi_path.exists():
            with np.load(str(multi_path)) as npz_data:
                mask = npz_data["mask"]  # Shape [4, H, W]
        else:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)  # Shape [H, W]
            if mask is None:
                raise RuntimeError(f"Failed to read mask at {mask_path}")
            if self.use_multi_label:
                # Convert indexed 2D mask (1..4) into [4, H, W] multi-label binary channels
                mh, mw = mask.shape
                ml = np.zeros((4, mh, mw), dtype=np.uint8)
                for c in range(4):
                    ml[c] = (mask == (c + 1)).astype(np.uint8)
                mask = ml

        # Augment & Resize
        img_aug, mask_aug = self.apply_augmentations(img_rgb, mask) if hasattr(self, 'apply_augmentations') else self._apply_augmentations(img_rgb, mask)

        # Image Normalization (ImageNet mean & std)
        img_float = img_aug.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img_norm = (img_float - mean) / std

        # Convert to PyTorch Tensors
        img_tensor = torch.from_numpy(img_norm.transpose(2, 0, 1)) # [3, H, W]
        
        if self.use_multi_label:
            mask_tensor = torch.from_numpy(mask_aug).float() # [4, H, W]
        else:
            mask_tensor = torch.from_numpy(mask_aug).long() # [H, W]

        return {
            "image": img_tensor,
            "mask": mask_tensor,
            "image_path": str(img_path),
            "sample_id": img_path.stem
        }
