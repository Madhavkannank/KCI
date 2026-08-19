import torch
import numpy as np
from typing import Dict, Any, List
from src.dataset import TARGET_CLASSES, CLASS_TO_IDX, IGNORE_INDEX

class SegmentationMetrics:
    """
    Computes per-class IoU, mean IoU (mIoU), Precision, and Recall for 4 target defect classes.
    """

    def __init__(self, num_classes: int = 5, ignore_index: int = IGNORE_INDEX):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        self.total_intersection = np.zeros(self.num_classes, dtype=np.float64)
        self.total_union = np.zeros(self.num_classes, dtype=np.float64)
        self.total_tp = np.zeros(self.num_classes, dtype=np.float64)
        self.total_fp = np.zeros(self.num_classes, dtype=np.float64)
        self.total_fn = np.zeros(self.num_classes, dtype=np.float64)

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """
        Args:
            preds: Tensor of predicted class indices [B, H, W]
            targets: Tensor of ground truth class indices [B, H, W]
        """
        preds = preds.detach().cpu().numpy().flatten()
        targets = targets.detach().cpu().numpy().flatten()

        # Mask out ignore index
        valid_mask = (targets != self.ignore_index)
        preds = preds[valid_mask]
        targets = targets[valid_mask]

        for cls_idx in range(1, self.num_classes):
            pred_cls = (preds == cls_idx)
            target_cls = (targets == cls_idx)

            intersection = np.logical_and(pred_cls, target_cls).sum()
            union = np.logical_or(pred_cls, target_cls).sum()
            
            tp = intersection
            fp = np.logical_and(pred_cls, np.logical_not(target_cls)).sum()
            fn = np.logical_and(np.logical_not(pred_cls), target_cls).sum()

            self.total_intersection[cls_idx] += intersection
            self.total_union[cls_idx] += union
            self.total_tp[cls_idx] += tp
            self.total_fp[cls_idx] += fp
            self.total_fn[cls_idx] += fn

    def compute(self) -> Dict[str, Any]:
        results = {}
        ious = []
        precisions = []
        recalls = []

        for cls_name in TARGET_CLASSES:
            cls_idx = CLASS_TO_IDX[cls_name]
            intersection = self.total_intersection[cls_idx]
            union = self.total_union[cls_idx]
            tp = self.total_tp[cls_idx]
            fp = self.total_fp[cls_idx]
            fn = self.total_fn[cls_idx]

            iou = (intersection / union) if union > 0 else 0.0
            precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0

            results[f"{cls_name}_IoU"] = float(iou)
            results[f"{cls_name}_Precision"] = float(precision)
            results[f"{cls_name}_Recall"] = float(recall)

            ious.append(iou)
            precisions.append(precision)
            recalls.append(recall)

        results["mIoU"] = float(np.mean(ious))
        results["Mean_Precision"] = float(np.mean(precisions))
        results["Mean_Recall"] = float(np.mean(recalls))

        return results
