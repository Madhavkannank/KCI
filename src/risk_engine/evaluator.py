import numpy as np
import cv2
from typing import Dict, Any, List, Optional
from src.dataset import TARGET_CLASSES, CLASS_TO_IDX, DEFECT_15_CLASSES
from src.risk_engine.rules import SEVERITY_WEIGHTS, COMPOUND_MUTIPLIER, get_condition_state


def evaluate_defect_risk(
    mask: np.ndarray,
    confidences: Optional[Dict[str, float]] = None,
    min_area_pixels: int = 50,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Evaluates segmented defect mask to compute deterministic risk scores, condition state, and defect priority.

    Supports both:
      - 2D single-label mask [H, W] with class indices (0: BG, 1..C: target classes)
      - 3D multi-label binary mask [C, H, W] where overlapping defects are preserved per channel

    Single Linear Weighting Model:
    - Unweighted Extent Index: S_i = min(100.0, Confidence_i * sqrt(Area_Ratio_i) * 1000.0)
    - Region Risk Score: R_i = S_i * Severity_Weight_i (Linear weight applied ONCE)
    - Composite Risk Score: R_comp = min(100.0, sum(R_i) * Compounding_Factor)
    """
    is_multilabel = (mask.ndim == 3)
    if class_names is None:
        active_classes = list(DEFECT_15_CLASSES) if is_multilabel else list(TARGET_CLASSES)
    else:
        active_classes = list(class_names)

    if confidences is None:
        confidences = {cls: 0.85 for cls in active_classes}

    if is_multilabel:
        height, width = mask.shape[1], mask.shape[2]
    else:
        height, width = mask.shape[:2]
    total_image_pixels = float(height * width)

    defects = []
    detected_classes = set()

    for idx, cls_name in enumerate(active_classes):
        if is_multilabel:
            if idx >= mask.shape[0]:
                continue
            binary_mask = (mask[idx] > 0).astype(np.uint8)
        else:
            cls_idx = CLASS_TO_IDX.get(cls_name, idx + 1)
            binary_mask = (mask == cls_idx).astype(np.uint8)

        pixel_count = int(np.sum(binary_mask))
        if pixel_count < min_area_pixels:
            continue

        detected_classes.add(cls_name)
        confidence = float(confidences.get(cls_name, 0.85))
        severity_weight = SEVERITY_WEIGHTS.get(cls_name, 0.20)

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(binary_mask)

        for i in range(1, num_labels):
            comp_area = int(stats[i, cv2.CC_STAT_AREA])
            if comp_area < min_area_pixels:
                continue

            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            cx, cy = float(centroids[i][0]), float(centroids[i][1])

            comp_ratio = comp_area / total_image_pixels
            extent_index = float(np.clip(confidence * np.sqrt(comp_ratio) * 1000.0, 1.0, 100.0))
            comp_risk = float(np.clip(extent_index * severity_weight, 0.1, 100.0))

            defects.append({
                "defect_type": cls_name,
                "area_pixels": comp_area,
                "area_percentage": round(comp_ratio * 100.0, 3),
                "confidence": round(confidence, 3),
                "severity_weight": severity_weight,
                "extent_index": round(extent_index, 1),
                "bounding_box": {"x": x, "y": y, "width": w, "height": h},
                "centroid": {"x": round(cx, 1), "y": round(cy, 1)},
                "risk_score": round(comp_risk, 1),
            })

    has_co_occurrence = len(detected_classes) >= 2
    compounding_factor = COMPOUND_MUTIPLIER if has_co_occurrence else 1.00

    raw_score = sum(d["risk_score"] for d in defects) * compounding_factor
    overall_risk_score = round(float(np.clip(raw_score, 0.0, 100.0)), 1)
    condition_info = get_condition_state(overall_risk_score)

    prioritized_defects = sorted(defects, key=lambda d: d["risk_score"], reverse=True)

    for rank, d in enumerate(prioritized_defects, 1):
        d["inspection_priority"] = rank
        d["priority_rationale"] = (
            f"Rank #{rank}: {d['defect_type']} covering {d['area_percentage']}% of area "
            f"with confidence {d['confidence']*100:.0f}% (Severity Weight {d['severity_weight']})."
        )

    return {
        "overall_risk_score": overall_risk_score,
        "condition_state": condition_info["state"],
        "condition_rating": condition_info["rating"],
        "priority_level": condition_info["priority"],
        "co_occurrence_detected": has_co_occurrence,
        "compounding_factor": compounding_factor,
        "total_defects_found": len(prioritized_defects),
        "defects": prioritized_defects,
        "disclaimer": "Standards-informed prototype condition/risk assessment. Not an official engineering certification."
    }
