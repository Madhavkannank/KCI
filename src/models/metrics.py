import torch
import numpy as np
from typing import Dict, Any, List, Optional
from src.dataset import TARGET_CLASSES, CLASS_TO_IDX, IGNORE_INDEX, DEFECT_15_CLASSES


class SegmentationMetrics:
    """
    Computes per-class IoU, mean IoU (mIoU), Precision, and Recall for legacy single-label segmentation.
    """

    def __init__(self, num_classes: int = 5, ignore_index: int = IGNORE_INDEX, class_names: Optional[List[str]] = None):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.class_names = list(class_names) if class_names is not None else list(TARGET_CLASSES)
        self.reset()

    def reset(self):
        self.total_intersection = np.zeros(self.num_classes, dtype=np.float64)
        self.total_union = np.zeros(self.num_classes, dtype=np.float64)
        self.total_tp = np.zeros(self.num_classes, dtype=np.float64)
        self.total_fp = np.zeros(self.num_classes, dtype=np.float64)
        self.total_fn = np.zeros(self.num_classes, dtype=np.float64)

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        preds = preds.detach().cpu().numpy().flatten()
        targets = targets.detach().cpu().numpy().flatten()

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

        for offset, cls_name in enumerate(self.class_names):
            cls_idx = CLASS_TO_IDX.get(cls_name, offset + 1)
            if cls_idx >= self.num_classes:
                continue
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


class MultiLabelSegmentationMetrics:
    """
    Computes per-class IoU, Precision, Recall, F1, and mIoU for multi-label segmentation
    directly on GPU/torch tensors (avoiding large CPU numpy allocations) while respecting
    per-sample `valid_mask` [B, C].
    """

    def __init__(self, class_names: Optional[List[str]] = None, threshold: float = 0.5):
        self.class_names = list(class_names) if class_names is not None else list(DEFECT_15_CLASSES)
        self.num_classes = len(self.class_names)
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.tp = np.zeros(self.num_classes, dtype=np.float64)
        self.fp = np.zeros(self.num_classes, dtype=np.float64)
        self.fn = np.zeros(self.num_classes, dtype=np.float64)
        self.valid_samples = np.zeros(self.num_classes, dtype=np.int64)

    @torch.no_grad()
    def update(
        self,
        probs: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ):
        preds = (probs >= self.threshold)
        targs = (targets > 0.5)
        b, c, _, _ = preds.shape

        if valid_mask is None:
            vm = torch.ones((b, c), dtype=torch.bool, device=preds.device)
        else:
            vm = (valid_mask.to(device=preds.device) > 0.5)

        # Reduce spatial dims on device in float32 (TPU/XLA safe) -> [B, C] tiny tensors
        tp_bc = (preds & targs).sum(dim=(2, 3)).to(torch.float32)
        fp_bc = (preds & (~targs)).sum(dim=(2, 3)).to(torch.float32)
        fn_bc = ((~preds) & targs).sum(dim=(2, 3)).to(torch.float32)

        vm_f = vm.to(torch.float32)
        self.tp += (tp_bc * vm_f).sum(dim=0).cpu().numpy().astype(np.float64)
        self.fp += (fp_bc * vm_f).sum(dim=0).cpu().numpy().astype(np.float64)
        self.fn += (fn_bc * vm_f).sum(dim=0).cpu().numpy().astype(np.float64)
        self.valid_samples += vm.sum(dim=0).cpu().numpy().astype(np.int64)

    def compute(self) -> Dict[str, Any]:
        results: Dict[str, Any] = {}
        ious = []
        precisions = []
        recalls = []
        f1s = []

        for cls_idx, cls_name in enumerate(self.class_names):
            tp = self.tp[cls_idx]
            fp = self.fp[cls_idx]
            fn = self.fn[cls_idx]
            union = tp + fp + fn

            iou = (tp / union) if union > 0 else 0.0
            precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

            results[f"{cls_name}_IoU"] = float(iou)
            results[f"{cls_name}_Precision"] = float(precision)
            results[f"{cls_name}_Recall"] = float(recall)
            results[f"{cls_name}_F1"] = float(f1)

            if self.valid_samples[cls_idx] > 0 and union > 0:
                ious.append(iou)
                precisions.append(precision)
                recalls.append(recall)
                f1s.append(f1)

        results["mIoU"] = float(np.mean(ious)) if ious else 0.0
        results["Mean_Precision"] = float(np.mean(precisions)) if precisions else 0.0
        results["Mean_Recall"] = float(np.mean(recalls)) if recalls else 0.0
        results["Mean_F1"] = float(np.mean(f1s)) if f1s else 0.0
        return results
