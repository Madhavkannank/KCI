import json
import numpy as np
import cv2
from typing import Dict, Any, Tuple, List, Optional
from src.dataset import CLASS_TO_IDX, TARGET_CLASSES, RASTER_PRIORITY, IGNORE_INDEX

def rasterize_shapes(
    json_data: Dict[str, Any],
    ignore_nontarget: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rasterizes Labelme JSON polygon shapes into segmentation masks.

    Args:
        json_data: Parsed Labelme JSON annotation dictionary.
        ignore_nontarget: If True, non-target dacl10k classes are mapped to IGNORE_INDEX (255).
                          If False, non-target classes are collapsed to Background (0).

    Returns:
        semantic_mask: Single channel np.ndarray [H, W] with class indices 0..4 (and 255 for ignore).
        multi_mask: 4-channel np.ndarray [4, H, W] binary masks for [Crack, Rust, Spalling, ExposedRebars].
    """
    height = json_data.get("imageHeight", 0)
    width = json_data.get("imageWidth", 0)

    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid image dimensions: height={height}, width={width}")

    # Single-channel semantic mask (default background = 0)
    semantic_mask = np.zeros((height, width), dtype=np.uint8)
    
    # 4-channel multi-label binary mask
    multi_mask = np.zeros((4, height, width), dtype=np.uint8)

    shapes = json_data.get("shapes", [])

    # Step 1: Handle non-target classes first if ignore_nontarget is enabled
    if ignore_nontarget:
        for s in shapes:
            label = s.get("label", "")
            if label not in TARGET_CLASSES:
                points = s.get("points", [])
                if len(points) >= 3:
                    pts = np.array(points, dtype=np.int32)
                    cv2.fillPoly(semantic_mask, [pts], IGNORE_INDEX)

    # Step 2: Rasterize target classes in defined priority order
    for target_class in RASTER_PRIORITY:
        class_idx = CLASS_TO_IDX[target_class]
        target_channel_idx = TARGET_CLASSES.index(target_class)

        for s in shapes:
            label = s.get("label", "")
            if label == target_class:
                points = s.get("points", [])
                if len(points) >= 3:
                    pts = np.array(points, dtype=np.int32)
                    # Fill single channel semantic mask with target class index
                    cv2.fillPoly(semantic_mask, [pts], class_idx)
                    # Fill binary mask for this target class channel
                    cv2.fillPoly(multi_mask[target_channel_idx], [pts], 1)

    return semantic_mask, multi_mask
