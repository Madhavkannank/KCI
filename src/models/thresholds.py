"""
Per-class probability threshold tuning for multi-label segmentation.
Sweeps candidate thresholds on validation predictions (respecting `valid_mask`)
to maximize per-class IoU instead of using a single global threshold.
"""

from typing import Dict, List, Optional, Sequence
import numpy as np
import torch


class PerClassThresholdTuner:
    """Accumulates TP/FP/FN across candidate thresholds on device with minimal RAM."""

    def __init__(
        self,
        class_names: List[str],
        candidates: Sequence[float] = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75),
    ):
        self.class_names = list(class_names)
        self.candidates = [float(t) for t in candidates]
        self.num_classes = len(self.class_names)
        self.num_thresh = len(self.candidates)
        self.tp = np.zeros((self.num_thresh, self.num_classes), dtype=np.float64)
        self.fp = np.zeros((self.num_thresh, self.num_classes), dtype=np.float64)
        self.fn = np.zeros((self.num_thresh, self.num_classes), dtype=np.float64)

    @torch.no_grad()
    def update(
        self,
        probs: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ):
        b, c, _, _ = probs.shape
        targs = (targets > 0.5)
        if valid_mask is None:
            vm = torch.ones((b, c), dtype=torch.float32, device=probs.device)
        else:
            vm = (valid_mask.to(device=probs.device) > 0.5).to(torch.float32)

        for t_idx, thresh in enumerate(self.candidates):
            preds = (probs >= thresh)
            tp_bc = (preds & targs).sum(dim=(2, 3)).to(torch.float32)
            fp_bc = (preds & (~targs)).sum(dim=(2, 3)).to(torch.float32)
            fn_bc = ((~preds) & targs).sum(dim=(2, 3)).to(torch.float32)

            self.tp[t_idx] += (tp_bc * vm).sum(dim=0).cpu().numpy().astype(np.float64)
            self.fp[t_idx] += (fp_bc * vm).sum(dim=0).cpu().numpy().astype(np.float64)
            self.fn[t_idx] += (fn_bc * vm).sum(dim=0).cpu().numpy().astype(np.float64)

    def compute_best_thresholds(self, default_threshold: float = 0.45) -> Dict[str, float]:
        best: Dict[str, float] = {}
        for c_idx, cls_name in enumerate(self.class_names):
            best_iou = -1.0
            best_t = default_threshold
            for t_idx, thresh in enumerate(self.candidates):
                tp = self.tp[t_idx, c_idx]
                union = tp + self.fp[t_idx, c_idx] + self.fn[t_idx, c_idx]
                iou = (tp / union) if union > 0 else 0.0
                if iou > best_iou:
                    best_iou = iou
                    best_t = thresh
            best[cls_name] = float(best_t) if best_iou > 0 else float(default_threshold)
        return best
