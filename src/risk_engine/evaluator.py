import numpy as np
import cv2
from typing import Dict, Any, List
from src.dataset import TARGET_CLASSES, CLASS_TO_IDX, IDX_TO_CLASS
from src.risk_engine.rules import SEVERITY_WEIGHTS, COMPOUND_MUTIPLIER, get_condition_state

def evaluate_defect_risk(
    mask: np.ndarray,
    confidences: Dict[str, float] = None,
    min_area_pixels: int = 50
) -> Dict[str, Any]:
    """
    Evaluates segmented defect mask to compute deterministic risk scores, condition state, and defect priority.

    Single Linear Weighting Model:
    - Unweighted Extent Index: S_i = min(100.0, Confidence_i * sqrt(Area_Ratio_i) * 1000.0)
    - Region Risk Score: R_i = S_i * Severity_Weight_i (Linear weight applied ONCE)
    - Composite Risk Score: R_comp = min(100.0, sum(R_i) * Compounding_Factor)

    Args:
        mask: np.ndarray [H, W] containing predicted class indices (0: BG, 1: Crack, 2: Rust, 3: Spalling, 4: ExposedRebars).
        confidences: Optional dict mapping class names to mean confidence scores (0.0 to 1.0).
        min_area_pixels: Minimum pixel area to filter out noise predictions.

    Returns:
        Structured dictionary containing overall risk score, condition rating, prioritized defect list, and summary stats.
    """
    if confidences is None:
        confidences = {cls: 0.85 for cls in TARGET_CLASSES}

    height, width = mask.shape[:2]
    total_image_pixels = float(height * width)

    defects = []
    detected_classes = set()

    for cls_name in TARGET_CLASSES:
        cls_idx = CLASS_TO_IDX[cls_name]
        binary_mask = (mask == cls_idx).astype(np.uint8)
        pixel_count = int(np.sum(binary_mask))

        if pixel_count < min_area_pixels:
            continue

        detected_classes.add(cls_name)
        confidence = float(confidences.get(cls_name, 0.85))
        severity_weight = SEVERITY_WEIGHTS.get(cls_name, 0.20)

        # Region Bounding Box & Centroid
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask)
        
        for i in range(1, num_labels): # Skip background component 0
            comp_area = int(stats[i, cv2.CC_STAT_AREA])
            if comp_area < min_area_pixels:
                continue

            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            cx, cy = float(centroids[i][0]), float(centroids[i][1])

            comp_ratio = comp_area / total_image_pixels
            
            # Unweighted Extent Index: S_i = min(100.0, Confidence * sqrt(Area Ratio) * 1000.0)
            extent_index = float(np.clip(confidence * np.sqrt(comp_ratio) * 1000.0, 1.0, 100.0))
            
            # Region Risk Score: R_i = S_i * Severity Weight (Single linear weighting applied ONCE)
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

    # Co-occurrence check (compounding structural defects when 2+ target defect classes present)
    has_co_occurrence = len(detected_classes) >= 2
    compounding_factor = COMPOUND_MUTIPLIER if has_co_occurrence else 1.00

    # Calculate Composite Overall Risk Score (0 - 100): Direct sum of single-weighted region risk scores * C_mult
    raw_score = sum(d["risk_score"] for d in defects) * compounding_factor
    overall_risk_score = round(float(np.clip(raw_score, 0.0, 100.0)), 1)
    condition_info = get_condition_state(overall_risk_score)

    # Sort defects by risk score descending to form prioritized inspection list
    prioritized_defects = sorted(defects, key=lambda d: d["risk_score"], reverse=True)

    # Attach rank and human-readable priority rationale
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
