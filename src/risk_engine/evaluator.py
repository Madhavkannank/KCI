import numpy as np
import cv2
from typing import Dict, Any, List, Optional, Callable, Tuple
from src.dataset import TARGET_CLASSES, CLASS_TO_IDX, ALL_20_CLASSES
from src.risk_engine.rules import (
    SEVERITY_WEIGHTS,
    COMPONENT_CLASSES,
    COMPONENT_MULTIPLIERS,
    COSMETIC_CLASSES,
    COSMETIC_CLASS_CAP,
    COMPOUND_MUTIPLIER,
    get_condition_state,
)


def evaluate_defect_risk(
    mask: np.ndarray,
    confidences: Optional[Dict[str, float]] = None,
    min_area_pixels: int = 50,
    class_names: Optional[List[str]] = None,
    probs: Optional[np.ndarray] = None,
    verifier_fn: Optional[Callable[[str, Dict[str, int]], Tuple[bool, Optional[float]]]] = None,
) -> Dict[str, Any]:
    """
    Evaluates segmented defect mask to compute deterministic risk scores, condition state, and defect priority.

    Supports:
      - 2D single-label mask [H, W] (legacy 4-class mode)
      - 3D multi-label binary mask [C, H, W] (15-class defect-only or 20-class component-aware mode)

    In 3D multi-label mode:
      - Bridge component channels (Bearing, EJoint, Drainage, JTape, PEquipment) are NOT scored as defects;
        instead, overlapping defects inherit a component criticality multiplier and `affected_component`.
      - Per-class diminishing-returns aggregation + cosmetic class cap prevents 15-30 minor regions
        from saturating every weathered bridge at CS4 (100.0).
    """
    is_multilabel = (mask.ndim == 3)
    if class_names is None:
        active_classes = list(ALL_20_CLASSES) if is_multilabel else list(TARGET_CLASSES)
    else:
        active_classes = list(class_names)

    if confidences is None:
        confidences = {cls: 0.85 for cls in active_classes}

    if is_multilabel:
        height, width = mask.shape[1], mask.shape[2]
    else:
        height, width = mask.shape[:2]
    total_image_pixels = float(height * width)

    # Extract component masks if present in 3D multi-label mask
    component_masks: Dict[str, np.ndarray] = {}
    if is_multilabel:
        for idx, cls_name in enumerate(active_classes):
            if cls_name in COMPONENT_CLASSES and idx < mask.shape[0]:
                comp_bin = (mask[idx] > 0)
                if np.any(comp_bin):
                    component_masks[cls_name] = comp_bin

    defects = []
    detected_defect_classes = set()

    for idx, cls_name in enumerate(active_classes):
        if cls_name in COMPONENT_CLASSES:
            continue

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

        class_confidence = float(confidences.get(cls_name, 0.85))
        severity_weight = SEVERITY_WEIGHTS.get(cls_name, 0.20)
        prob_ch = idx if is_multilabel else CLASS_TO_IDX.get(cls_name, idx + 1)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask)

        for i in range(1, num_labels):
            comp_area = int(stats[i, cv2.CC_STAT_AREA])
            if comp_area < min_area_pixels:
                continue

            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            cx, cy = float(centroids[i][0]), float(centroids[i][1])
            bbox = {"x": x, "y": y, "width": w, "height": h}

            # Optional Stage-2 crop verifier (e.g. GYU-DET ConvNeXt-Tiny)
            verifier_score = None
            if verifier_fn is not None:
                keep, verifier_score = verifier_fn(cls_name, bbox)
                if not keep:
                    continue

            detected_defect_classes.add(cls_name)
            region_slice = (labels[y:y + h, x:x + w] == i)

            # Per-region confidence from probability map when available
            if probs is not None and probs.ndim == 3 and prob_ch < probs.shape[0]:
                confidence = float(probs[prob_ch, y:y + h, x:x + w][region_slice].mean())
            else:
                confidence = class_confidence

            # Check overlap with bridge components (Bearing, EJoint, Drainage, etc.)
            affected_component = None
            comp_mult = 1.0
            if component_masks:
                best_overlap = 0
                for comp_name, comp_bin in component_masks.items():
                    overlap = int(np.sum(region_slice & comp_bin[y:y + h, x:x + w]))
                    if overlap > best_overlap:
                        best_overlap = overlap
                        affected_component = comp_name
                if affected_component is not None:
                    comp_mult = COMPONENT_MULTIPLIERS.get(affected_component, 1.0)

            comp_ratio = comp_area / total_image_pixels
            extent_index = float(np.clip(confidence * np.sqrt(comp_ratio) * 1000.0, 1.0, 100.0))
            comp_risk = float(np.clip(extent_index * severity_weight * comp_mult, 0.1, 100.0))

            item: Dict[str, Any] = {
                "defect_type": cls_name,
                "area_pixels": comp_area,
                "area_percentage": round(comp_ratio * 100.0, 3),
                "confidence": round(confidence, 3),
                "severity_weight": severity_weight,
                "extent_index": round(extent_index, 1),
                "bounding_box": bbox,
                "centroid": {"x": round(cx, 1), "y": round(cy, 1)},
                "risk_score": round(comp_risk, 1),
                "affected_component": affected_component,
            }
            if verifier_score is not None:
                item["verifier_score"] = round(float(verifier_score), 3)
            defects.append(item)

    structural_detected = [c for c in detected_defect_classes if c not in COSMETIC_CLASSES]
    has_co_occurrence = len(structural_detected) >= 2 if is_multilabel else (len(detected_defect_classes) >= 2)
    compounding_factor = COMPOUND_MUTIPLIER if has_co_occurrence else 1.00

    if is_multilabel:
        # Per-class diminishing-returns aggregation + cosmetic cap to prevent CS4 saturation
        by_class: Dict[str, List[float]] = {}
        for d in defects:
            by_class.setdefault(d["defect_type"], []).append(d["risk_score"])
        raw_score = 0.0
        for cls_name, scores in by_class.items():
            scores_sorted = sorted(scores, reverse=True)
            cls_total = scores_sorted[0] + 0.25 * sum(scores_sorted[1:])
            if cls_name in COSMETIC_CLASSES:
                cls_total = min(cls_total, COSMETIC_CLASS_CAP)
            raw_score += cls_total
        raw_score *= compounding_factor
    else:
        raw_score = sum(d["risk_score"] for d in defects) * compounding_factor

    overall_risk_score = round(float(np.clip(raw_score, 0.0, 100.0)), 1)
    condition_info = get_condition_state(overall_risk_score)

    prioritized_defects = sorted(defects, key=lambda d: d["risk_score"], reverse=True)

    for rank, d in enumerate(prioritized_defects, 1):
        d["inspection_priority"] = rank
        comp_note = f" on {d['affected_component']}" if d.get("affected_component") else ""
        d["priority_rationale"] = (
            f"Rank #{rank}: {d['defect_type']}{comp_note} covering {d['area_percentage']}% of area "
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
