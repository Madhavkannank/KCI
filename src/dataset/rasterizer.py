import numpy as np
import cv2
from typing import Dict, Any, Tuple, List, Optional
from src.dataset import (
    CLASS_TO_IDX,
    TARGET_CLASSES,
    RASTER_PRIORITY,
    IGNORE_INDEX,
    ALL_20_CLASSES,
    DACL10K_19_CLASSES,
)


def rasterize_shapes(
    json_data: Dict[str, Any],
    ignore_nontarget: bool = True,
    target_classes: Optional[List[str]] = None,
    raster_priority: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rasterizes Labelme JSON polygon shapes into segmentation masks.
    """
    height = json_data.get("imageHeight", 0)
    width = json_data.get("imageWidth", 0)

    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid image dimensions: height={height}, width={width}")

    classes = list(target_classes) if target_classes is not None else list(TARGET_CLASSES)
    if target_classes is None:
        class_to_idx = CLASS_TO_IDX
        priority = list(raster_priority) if raster_priority is not None else list(RASTER_PRIORITY)
    else:
        class_to_idx = {name: idx + 1 for idx, name in enumerate(classes)}
        priority = list(raster_priority) if raster_priority is not None else list(classes)

    num_targets = len(classes)
    semantic_mask = np.zeros((height, width), dtype=np.uint8)
    multi_mask = np.zeros((num_targets, height, width), dtype=np.uint8)

    shapes = json_data.get("shapes", [])
    target_set = set(classes)

    if ignore_nontarget:
        for s in shapes:
            label = s.get("label", "")
            if label not in target_set:
                points = s.get("points", [])
                if len(points) >= 3:
                    pts = np.array(points, dtype=np.int32)
                    cv2.fillPoly(semantic_mask, [pts], IGNORE_INDEX)

    for target_class in priority:
        if target_class not in target_set:
            continue
        class_idx = class_to_idx[target_class]
        target_channel_idx = classes.index(target_class)

        for s in shapes:
            label = s.get("label", "")
            if label == target_class:
                points = s.get("points", [])
                if len(points) >= 3:
                    pts = np.array(points, dtype=np.int32)
                    cv2.fillPoly(semantic_mask, [pts], class_idx)
                    cv2.fillPoly(multi_mask[target_channel_idx], [pts], 1)

    return semantic_mask, multi_mask


def rasterize_dacl10k_multilabel(
    json_data: Dict[str, Any],
    target_classes: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rasterizes dacl10k Labelme JSON into overlap-preserving multi-label binary masks [C, H, W]
    plus a per-class validity vector [C] (1 for all 19 dacl10k classes, 0 for external-only
    classes such as Vegetation).
    """
    classes = list(target_classes) if target_classes is not None else list(ALL_20_CLASSES)
    _, multi_mask = rasterize_shapes(
        json_data,
        ignore_nontarget=False,
        target_classes=classes,
        raster_priority=classes,
    )
    dacl_set = set(DACL10K_19_CLASSES)
    valid_mask = np.array([1.0 if c in dacl_set else 0.0 for c in classes], dtype=np.float32)
    return multi_mask, valid_mask
